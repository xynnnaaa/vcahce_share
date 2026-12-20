"""Merge UCloud ID_Set values using answer/response similarity and an API judge.

Pipeline: encode responses -> retrieve cross-ID top-k neighbors -> ask an
OpenAI-compatible model whether the pair is truly equivalent -> union accepted
edges -> rewrite all rows with the component's canonical ID_Set.
The source CSV is never modified. Decisions are JSONL-cached for resuming.
"""
from __future__ import annotations
import argparse, csv, json, os, re, time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm

SYSTEM = ("你是客服语义缓存数据审核员。判断两个 ID_Set 是否可以完整合并。"
          "必须同时满足：1) 两个idset当前问题的用户意图和主题基本相同；"
          "2) 客服回答针对同一个问题，内容和处理结论可以互相替代；"
          "3) 合并后不会把不同业务意图混在一起。"
          "例如‘网速是否很慢’与‘能否访问外网’是不同问题，即使回答都提到香港线路维修，也必须 REJECT。"
          "如果问题意图不明确、回答只部分重叠、或存在任何业务属性差异，选择 REJECT。"
          "只输出一个单词：MERGE 或 REJECT，不要解释。")

def clean(x: Any) -> str:
    return "" if x is None else str(x).strip()

def key(x: str):
    try: return (0, int(x))
    except ValueError: return (1, x)

class DSU:
    def __init__(self, values): self.p = {x: x for x in values}
    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]; x = self.p[x]
        return x
    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b: self.p[max(a, b, key=key)] = min(a, b, key=key)

def load_rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def embed(texts, model_name, device):
    try:
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(model_name, device=device)
        return np.asarray(m.encode(texts, batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=True), dtype=np.float32)
    except ImportError:
        from transformers import AutoTokenizer, AutoModel
        import torch
        tok, mdl = AutoTokenizer.from_pretrained(model_name), AutoModel.from_pretrained(model_name).to(device)
        out = []
        for i in tqdm(range(0, len(texts), 64), desc="Embedding responses"):
            batch = tok(texts[i:i+64], padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            with torch.no_grad():
                h = mdl(**batch).last_hidden_state; mask = batch["attention_mask"].unsqueeze(-1)
                v = (h * mask).sum(1) / mask.sum(1).clamp_min(1)
                out.append(torch.nn.functional.normalize(v, dim=1).cpu().numpy())
        return np.concatenate(out)

def examples(rows, indexes, limit):
    result = []
    for i in indexes[:limit]:
        r = rows[i]; result.append({"pair_index": clean(r.get("pair_index")),
          "question": clean(r.get("prompt")), "response": clean(r.get("response"))})
    return result

def api_client(args):
    import httpx
    from openai import OpenAI
    kwargs = {"timeout": args.timeout, "trust_env": False}
    if args.proxy:
        try: hc = httpx.Client(proxy=args.proxy, **kwargs)
        except TypeError: hc = httpx.Client(proxies=args.proxy, **kwargs)
    else: hc = httpx.Client(**kwargs)
    return OpenAI(api_key=args.api_key, base_url=args.base_url.rstrip("/"),
                  http_client=hc, timeout=args.timeout, max_retries=0)

def judge(client, args, payload):
    for attempt in range(args.retries + 1):
        try:
            r = client.chat.completions.create(model=args.model, max_completion_tokens=8,
              messages=[{"role":"system","content":SYSTEM},
                        {"role":"user","content":json.dumps(payload, ensure_ascii=False)}])
            text = re.sub(r"[^A-Z]", "", (r.choices[0].message.content or "").upper())
            if text in {"MERGE", "REJECT"}: return text
            raise ValueError(text)
        except Exception:
            if attempt >= args.retries: raise
            time.sleep(min(2 ** attempt, 8))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True); p.add_argument("--output", required=True)
    p.add_argument("--max-samples", type=int, default=0,
                   help="最多处理多少条原始样本；0 表示全部")
    p.add_argument("--audit", required=True); p.add_argument("--decision-cache", required=True)
    p.add_argument("--embedding-model", required=True); p.add_argument("--device", default="cpu")
    p.add_argument("--top-k", type=int, default=5); p.add_argument("--max-candidates", type=int, default=0)
    p.add_argument("--examples-per-idset", type=int, default=3); p.add_argument("--min-similarity", type=float, default=0.55)
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "")); p.add_argument("--base-url", default="https://api.openai.com/v1")
    p.add_argument("--model", default="gpt-5.4"); p.add_argument("--proxy", default=None); p.add_argument("--timeout", type=float, default=120); p.add_argument("--retries", type=int, default=3)
    args = p.parse_args()
    rows = load_rows(args.source)
    if args.max_samples > 0:
        rows = rows[:args.max_samples]
    groups = defaultdict(list)
    for i, r in enumerate(rows): groups[clean(r.get("ID_Set"))].append(i)
    ids = [x for x in groups if x]; texts = [clean(rows[i].get("response")) for i in range(len(rows))]
    vectors = embed(texts, args.embedding_model, args.device)
    # For each response, retain closest row from each other ID_Set.
    candidates = {}
    candidate_details = defaultdict(list)
    for i in tqdm(range(len(rows)), desc="Building response candidates"):
        sims = vectors @ vectors[i]
        order = np.argsort(-sims)
        seen = set()
        for j in order:
            if j == i or clean(rows[j].get("ID_Set")) == clean(rows[i].get("ID_Set")): continue
            s = float(sims[j])
            if s < args.min_similarity: break
            pair = tuple(sorted((clean(rows[i].get("ID_Set")), clean(rows[j].get("ID_Set"))), key=key))
            if pair not in seen:
                candidates[pair] = max(candidates.get(pair, -1), s)
                candidate_details[pair].append({
                    "source_pair_index": clean(rows[i].get("pair_index")),
                    "source_id_set": clean(rows[i].get("ID_Set")),
                    "source_prompt": clean(rows[i].get("prompt")),
                    "source_response": clean(rows[i].get("response")),
                    "neighbor_pair_index": clean(rows[j].get("pair_index")),
                    "neighbor_id_set": clean(rows[j].get("ID_Set")),
                    "neighbor_prompt": clean(rows[j].get("prompt")),
                    "neighbor_response": clean(rows[j].get("response")),
                    "response_similarity": s,
                })
                seen.add(pair)
            if len(seen) >= args.top_k: break
    ordered = sorted(candidates, key=lambda q: candidates[q], reverse=True)
    if args.max_candidates > 0: ordered = ordered[:args.max_candidates]
    cache = Path(args.decision_cache); cache.parent.mkdir(parents=True, exist_ok=True)
    decisions = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            try:
                x = json.loads(line); decisions[x["pair"]] = x
            except Exception: pass
    cached_pairs = []
    uncached_pairs = []
    for a, b in ordered:
        pair = f"{a}||{b}"
        if pair in decisions:
            cached_pairs.append((a, b))
        else:
            uncached_pairs.append((a, b))
    print(
        f"Candidate ID_Set pairs={len(ordered)}, "
        f"cached_decisions={len(cached_pairs)}, "
        f"need_api_judging={len(uncached_pairs)}"
    )
    client = api_client(args) if args.api_key else None
    dsu = DSU(ids); audit = []
    for a, b in tqdm(cached_pairs, desc="Applying cached decisions"):
        pair = f"{a}||{b}"
        x = decisions[pair]
        # Normalize old cached records too, so resuming an earlier run
        # does not reintroduce reverse duplicate neighbors in the audit.
        if (a, b) in candidates and isinstance(x.get("payload"), dict):
            cached_details = sorted(candidate_details[(a, b)],
                                    key=lambda z: z["response_similarity"], reverse=True)
            unique_details, seen_samples = [], set()
            for item in cached_details:
                sp = tuple(sorted((item.get("source_pair_index", ""),
                                   item.get("neighbor_pair_index", ""))))
                if sp in seen_samples: continue
                seen_samples.add(sp); unique_details.append(item)
                if len(unique_details) >= args.top_k: break
            x["payload"]["top_k_response_neighbors"] = unique_details
        if x["decision"] == "MERGE": dsu.union(a, b)
        audit.append(x)
    with cache.open("a", encoding="utf-8") as cf:
        for a, b in tqdm(uncached_pairs, desc="API judging uncached pairs"):
            pair = f"{a}||{b}"
            if pair in decisions: x = decisions[pair]
            else:
                ia, ib = groups[a][0], groups[b][0]
                # A pair is undirected: do not expose both A->B and B->A as
                # two separate neighbors in the audit record.
                raw_details = sorted(candidate_details[(a, b)],
                                     key=lambda z: z["response_similarity"], reverse=True)
                details, detail_seen = [], set()
                for item in raw_details:
                    sample_pair = tuple(sorted((item.get("source_pair_index", ""),
                                                item.get("neighbor_pair_index", ""))))
                    if sample_pair in detail_seen:
                        continue
                    detail_seen.add(sample_pair)
                    details.append(item)
                    if len(details) >= args.top_k:
                        break
                payload = {"id_set_a": a, "id_set_b": b, "response_similarity": candidates[(a,b)],
                           "top_k_response_neighbors": details,
                           "samples_a": examples(rows, groups[a], args.examples_per_idset),
                           "samples_b": examples(rows, groups[b], args.examples_per_idset)}
                if client is None: raise RuntimeError("缺少 --api-key 或 OPENAI_API_KEY")
                x = {"pair": pair, "decision": judge(client, args, payload), "similarity": candidates[(a,b)], "payload": payload}
                cf.write(json.dumps(x, ensure_ascii=False) + "\n"); cf.flush(); decisions[pair] = x
            # Normalize old cached records too, so resuming an earlier run
            # does not reintroduce reverse duplicate neighbors in the audit.
            if pair in candidates and isinstance(x.get("payload"), dict):
                cached_details = sorted(candidate_details[(a, b)],
                                        key=lambda z: z["response_similarity"], reverse=True)
                unique_details, seen_samples = [], set()
                for item in cached_details:
                    sp = tuple(sorted((item.get("source_pair_index", ""),
                                       item.get("neighbor_pair_index", ""))))
                    if sp in seen_samples: continue
                    seen_samples.add(sp); unique_details.append(item)
                    if len(unique_details) >= args.top_k: break
                x["payload"]["top_k_response_neighbors"] = unique_details
            if x["decision"] == "MERGE": dsu.union(a, b)
            audit.append(x)
    out = []
    for r in rows:
        q = dict(r); old = clean(r.get("ID_Set")); q["ID_Set"] = dsu.find(old) if old in dsu.p else old; out.append(q)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
    with open(args.audit, "w", encoding="utf-8-sig", newline="") as f:
        fields = ["pair", "rank", "current_id_set", "current_pair_index",
                  "current_prompt", "current_response", "candidate_id_set",
                  "candidate_pair_index", "candidate_prompt", "candidate_response",
                  "response_similarity", "decision", "top_k_candidate_id_sets",
                  "payload"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        for x in audit:
            payload = x.get("payload", {})
            details = payload.get("top_k_response_neighbors", [])
            top_k_ids = [d.get("neighbor_id_set", "") for d in details]
            if not details:
                details = [{"source_id_set": payload.get("id_set_a", ""),
                            "source_pair_index": "", "source_prompt": "", "source_response": "",
                            "neighbor_id_set": payload.get("id_set_b", ""),
                            "neighbor_pair_index": "", "neighbor_prompt": "", "neighbor_response": "",
                            "response_similarity": x.get("similarity", "")}]
            for rank, d in enumerate(details, 1):
                w.writerow({
                    "pair": x.get("pair", ""), "rank": rank,
                    "current_id_set": d.get("source_id_set", payload.get("id_set_a", "")),
                    "current_pair_index": d.get("source_pair_index", ""),
                    "current_prompt": d.get("source_prompt", ""),
                    "current_response": d.get("source_response", ""),
                    "candidate_id_set": d.get("neighbor_id_set", payload.get("id_set_b", "")),
                    "candidate_pair_index": d.get("neighbor_pair_index", ""),
                    "candidate_prompt": d.get("neighbor_prompt", ""),
                    "candidate_response": d.get("neighbor_response", ""),
                    "response_similarity": d.get("response_similarity", x.get("similarity", "")),
                    "decision": x.get("decision", ""),
                    "top_k_candidate_id_sets": json.dumps(top_k_ids, ensure_ascii=False),
                    "payload": json.dumps(payload, ensure_ascii=False),
                })
    print(f"rows={len(rows)}, idsets={len(ids)}, candidates={len(ordered)}, merged_components={len({dsu.find(x) for x in ids})}")

if __name__ == "__main__": main()
