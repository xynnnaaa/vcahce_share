"""BCE pseudo-label search on a fixed, balanced sample of prompt pairs.

Loss = sum(edge BCE)/mean_degree - eta * sum(selection sizes).
Each directed sample contributes once and affects both endpoints. The scaling
keeps the per-token tradeoff comparable across different dataset sizes.
"""
import argparse
import heapq
import json
import random
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path

import numpy as np

from keyword_maxsim import KeywordTable


def pairs(rows, pools, rng):
    by_id = defaultdict(list)
    lookup = {}
    for i, row in enumerate(rows):
        by_id[row["ID_Set"]].append(i)
        lookup[str(row["pair_index"])] = i
    if len(lookup) != len(rows) or len(by_id) < 2:
        raise ValueError("Need unique pair_index values and at least two classes")
    edges = []
    for label, group in by_id.items():
        neg = [j for y, ids in by_id.items() if y != label for j in ids]
        for i in group:
            row = rows[i]
            pos = [j for j in group if rows[j]["prompt"] != row["prompt"]]
            if not pos:
                raise ValueError(f"No distinct positive for {i}")
            if pools is not None:
                hard = [lookup[str(k)] for k in pools[str(row["pair_index"])]]
                if any(rows[j]["ID_Set"] == label for j in hard):
                    raise ValueError("Hard pool contains a positive")
            else:
                hard = [j for j in neg if rows[j].get("dataset_name") == row.get("dataset_name")]
            hard = list(dict.fromkeys(hard))
            k = min(4, len(pos), len(neg))
            chosen = rng.sample(hard, min(k // 2, len(hard)))
            while len(chosen) < k:
                j = rng.choice(neg)
                if j not in chosen:
                    chosen.append(j)
            edges.extend((i, j, 1) for j in rng.sample(pos, k))
            edges.extend((i, j, 0) for j in chosen)
    return edges


class Vectors:
    def __init__(self, path, device, batch_size):
        import torch
        from model import FrozenSegmentEncoder
        self.encoder = FrozenSegmentEncoder(path).to(device).eval()
        self.device = torch.device(device)
        self.batch = batch_size
        self.cache = OrderedDict()

    def __call__(self, texts):
        missing = sorted(dict.fromkeys(t for t in texts if t not in self.cache), key=len)
        for start in range(0, len(missing), self.batch):
            chunk = missing[start:start + self.batch]
            v = self.encoder.encode_flat(chunk, self.device).cpu().numpy()
            self.cache.update((t, a.copy()) for t, a in zip(chunk, v))
        result = np.stack([self.cache[t] for t in texts])
        for t in texts:
            self.cache.move_to_end(t)
        while len(self.cache) > 1200000:
            self.cache.popitem(last=False)
        return result


class Search:
    def __init__(self, rows, edges, encode, eta, seed, minimum, cap, required_field=None,
                 similarity_mode="concatenated_cosine"):
        self.maxsim = similarity_mode == "maxsim"
        self.rows, self.edges, self.encode, self.eta = rows, edges, encode, eta
        self.minimum, self.cap = minimum, cap
        self.tokens = [r["segments"] for r in rows]
        self.keys = [[' '.join(t.casefold().split()) for t in ts] for ts in self.tokens]
        if any(len(set(ts)) < minimum or '' in ts for ts in self.keys):
            raise ValueError("Too few distinct nonempty candidates")
        self.required = [set(r[required_field]) if required_field else set() for r in rows]
        for i, indices in enumerate(self.required):
            if required_field and (not indices or not indices.issubset(range(len(self.tokens[i])))):
                raise ValueError(f"Invalid required keyword indices for row {i}")
        self.order = list(range(len(rows)))
        random.Random(seed).shuffle(self.order)
        self.rank = {i: rank for rank, i in enumerate(self.order)}
        adj = [[] for _ in rows]
        for i, j, y in edges:
            adj[i].append((j, 1 - 2*y))
            adj[j].append((i, 1 - 2*y))
        self.adj = []
        for neighbors in adj:
            indices, signs = zip(*neighbors)
            self.adj.append((np.array(indices), np.array(signs)))
        self.scale = 2 * len(edges) / len(rows)
        self.moves = Counter()
        self.selected = [() for _ in rows]

    def text(self, i, choice):
        return ' '.join(self.tokens[i][j] for j in choice)

    def options(self, i, local):
        # Enforce question coverage even during singleton initialization and swaps.
        required = self.required[i]
        for op, choice in self._options(i, local):
            if not required or not required.isdisjoint(choice):
                yield op, choice

    def _options(self, i, local):
        s = self.selected[i]
        keys = self.keys[i]
        used = {keys[j] for j in s}
        if len(s) < self.cap:
            for j, key in enumerate(keys):
                if key not in used:
                    yield 'add', tuple(sorted((*s, j)))
        if not local:
            return
        if len(s) > self.minimum:
            for j in s:
                yield 'drop', tuple(k for k in s if k != j)
        for j in s:
            for k, key in enumerate(keys):
                if k not in s and (key not in used or key == keys[j]):
                    yield 'swap', tuple(sorted((set(s) - {j}) | {k}))

    def costs(self, i, v):
        ids, sign = self.adj[i]
        similarity = self.table.cross(v, self.v[ids]) if self.maxsim else v @ self.v[ids].T
        logits = 10.0 * (similarity - 0.5)
        return np.logaddexp(0., logits * sign).sum(axis=-1) / self.scale

    def pick(self, i, local=False, force=False):
        opts = list(self.options(i, local))
        if not opts:
            return None
        if self.maxsim:
            v = self.table.pack(i, [s for _, s in opts])
        else:
            v = self.encode([self.text(i, s) for _, s in opts])
        # Use the same matrix product for the current selection and proposals.
        loss = self.costs(i, np.vstack([self.v[i], v]))
        gains = loss[0] - loss[1:] + self.eta * (
            np.array([len(s) for _, s in opts]) - len(self.selected[i]))
        if local:
            valid = np.flatnonzero(gains > 1e-6)
            if not len(valid):
                return None
            k = int(valid[0])
        else:
            k = int(gains.argmax())
            if not force and gains[k] <= 1e-6:
                return None
        return float(gains[k]), opts[k][0], opts[k][1], v[k].copy()

    def prefetch_additions(self):
        if self.maxsim:
            return
        # Before the first change every prompt has a known candidate list.
        # Only scores, not embeddings, depend on the neighboring selections.
        for start in range(0, len(self.rows), 128):
            batch = [self.text(i, s) for i in self.order[start:start+128]
                     for _, s in self.options(i, False)]
            if batch:
                self.encode(batch)
            if start % 2048 == 0:
                print('prefetch additions', start, '/', len(self.rows), flush=True)

    def initialize(self):
        # At the first singleton decision there are no other selections yet.
        # Hold the other endpoints at their full-prompt embeddings for this pass.
        if self.maxsim:
            refs = [r['prompt'] for r in self.rows]
            self.table = KeywordTable(self.tokens, self.encode, self.cap, refs)
            self.v = np.full((len(refs), self.cap), -1, dtype=np.int64)
            self.v[:, 0] = [self.table.index[t] for t in refs]
        else:
            self.v = self.encode([r['prompt'] for r in self.rows])
            for start in range(0, len(self.rows), 256):
                self.encode([t for ts in self.tokens[start:start+256] for t in ts])
        single = [self.pick(i, force=True) for i in range(len(self.rows))]
        for i, (_, _, choice, v) in enumerate(single):
            self.selected[i], self.v[i] = choice, v
        for _ in range(1, self.minimum):
            self.prefetch_additions()
            for i in self.order:
                _, _, choice, v = self.pick(i, force=True)
                self.selected[i], self.v[i] = choice, v

    def stats(self):
        i, j, y = np.array(self.edges).T
        if self.maxsim:
            s = np.concatenate([self.table.paired(self.v[i[k:k+512]], self.v[j[k:k+512]])
                                for k in range(0, len(i), 512)])
        else:
            s = np.concatenate([np.einsum('ij,ij->i', self.v[a], self.v[b])
                                for a,b in zip(np.array_split(i,64),np.array_split(j,64))])
        loss = np.logaddexp(0., (1-2*y) * 10 * (s-.5))
        sizes = list(map(len, self.selected))
        return dict(bce=float(loss.mean()), regularized=float(loss.sum()/self.scale-self.eta*sum(sizes)),
                    positive=float(s[y==1].mean()), negative=float(s[y==0].mean()),
                    mean_k=float(np.mean(sizes)), counts=dict(Counter(sizes)), moves=dict(self.moves))

    def optimize(self, local, log):
        # A move only changes gains at its endpoints and adjacent prompts.
        # Phase I uses global best gain. Phase II restarts at the earliest
        # potentially improving prompt after every accepted operation.
        heap, pending, versions = [], set(), Counter()
        def schedule(i):
            if local:
                if i not in pending:
                    heapq.heappush(heap, (self.rank[i], i))
                    pending.add(i)
            else:
                versions[i] += 1
                move = self.pick(i)
                if move:
                    heapq.heappush(heap, (-move[0], self.rank[i], versions[i], i, move))
        if not local:
            self.prefetch_additions()
        for i in self.order:
            schedule(i)
        while heap:
            if local:
                _, i = heapq.heappop(heap)
                pending.remove(i)
                move = self.pick(i, local=True)
                if not move:
                    continue
            else:
                _, _, version, i, move = heapq.heappop(heap)
                if version != versions[i]:
                    continue
            gain, op, s, v = move
            before = self.selected[i]
            self.selected[i], self.v[i] = s, v
            self.moves[op] += 1
            log(dict(phase=2 if local else 1, pair_index=self.rows[i]['pair_index'],
                     op=op, before=before, after=s, gain=gain))
            if sum(self.moves.values()) % 1000 == 0:
                print('progress', self.moves, flush=True)
            schedule(i)
            for j in sorted(set(self.adj[i][0].tolist())):
                schedule(j)


def main():
    p = argparse.ArgumentParser()
    for name in ['input','output','pools']:
        p.add_argument('--'+name, type=Path, required=name!='pools')
    p.add_argument('--embedding-model', required=True)
    p.add_argument('--required-indices-field', help='At least one selected index must belong to this list.')
    p.add_argument('--device', default='cuda')
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--eta', type=float, default=.01)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--min-keywords', type=int, default=1)
    p.add_argument('--max-keywords', type=int, default=4)
    p.add_argument('--similarity-mode', choices=('concatenated_cosine', 'maxsim'),
                   default='concatenated_cosine')
    args = p.parse_args()
    if not 1 <= args.min_keywords <= args.max_keywords or not 0 <= args.eta < float('inf'):
        p.error("Invalid keyword budget or eta")
    # Unicode line separators can be part of a JSON string.
    with args.input.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    pools = json.loads(args.pools.read_text()) if args.pools else None
    edges = pairs(rows, pools, random.Random(args.seed))
    print('rows', len(rows), 'edges',len(edges),'eta',args.eta,flush=True)
    state = Search(rows, edges, Vectors(args.embedding_model,args.device,args.batch_size),
                   args.eta,args.seed,args.min_keywords,args.max_keywords,args.required_indices_field,
                   args.similarity_mode)
    audit = dict(config=vars(args), edges=len(edges))
    state.initialize()
    audit['initial'] = state.stats()
    print('initial',audit['initial'],flush=True)
    with args.output.with_suffix('.moves.jsonl').open('w') as history:
        for local, phase in [(False,'forward'),(True,'local')]:
            state.optimize(local,lambda event: print(json.dumps(event),file=history))
            history.flush()
            audit[phase] = state.stats()
            print(phase,audit[phase],flush=True)
    with args.output.with_suffix('.partial').open('w') as out:
        for row,s in zip(rows,state.selected):
            row.update(llm_prompt_keyword_indices=list(s),
                       llm_prompt_keywords=[row['segments'][j] for j in s],
                       heuristic_label_source='bce_specificity',heuristic_keyword_budget=min(args.max_keywords,len(row['segments'])))
            print(json.dumps(row,ensure_ascii=False),file=out)
    args.output.with_suffix('.audit.json').write_text(json.dumps(audit,default=str,indent=2))
    args.output.with_suffix('.partial').replace(args.output)


if __name__ == '__main__':
    main()
