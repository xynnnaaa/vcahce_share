"""DistilBART-only Classification REINFORCE, no selector or SFT."""
import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F
from generation_augmented_selector import SummaryPolicy
from model import FrozenSegmentEncoder, SigmoidCalibrator


def repeat(text):
    words = re.findall(r"\w+", text.casefold())
    grams = list(zip(words, words[1:], words[2:]))
    return 1 - len(set(grams)) / len(grams) if grams else 0.


def main():
    parser = argparse.ArgumentParser()
    for key in ("data", "output", "generator", "embedding"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    rng = random.Random(42)
    torch.manual_seed(42)
    device = torch.device("cuda")
    groups = defaultdict(list)
    texts, ids = {}, {}
    for line in (args.data / "train_specificity_labeled.jsonl").open():
        row = json.loads(line)
        key = str(row["pair_index"])
        texts[key], ids[key] = row["prompt"], str(row["ID_Set"])
        groups[ids[key]].append(key)
    pool = json.loads((args.data / "train_hard_negative_pools.json").read_text())
    keys = list(texts)
    hard = {k: [str(i) for i in pool[k] if str(i) in ids and ids[str(i)] != ids[k]] for k in keys}
    anchors = sorted(k for k in keys if hard[k] and any(texts[i] != texts[k] for i in groups[ids[k]]))
    val = [json.loads(line) for line in (args.data / "validation_pairs_unique.jsonl").open()]
    prompts = list(dict.fromkeys(r["prompt_"+s] for r in val for s in "ab"))
    print("train, anchors, val prompts, pairs", len(keys), len(anchors), len(prompts), len(val))
    policy = SummaryPolicy(str(args.generator), 32).to(device)
    ref = SummaryPolicy(str(args.generator), 32).model.requires_grad_(False).eval().to(device)
    encoder = FrozenSegmentEncoder(str(args.embedding)).to(device)
    cal = SigmoidCalibrator().to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-6)
    cal_opt = torch.optim.Adam(cal.parameters(), lr=1e-5)
    best, start, baseline = -float("inf"), 1, None
    if (out / "last.ckpt").exists():
        state = torch.load(out / "last.ckpt", map_location="cpu", weights_only=False)
        for name, obj in [('generator',policy.model),('calibrator',cal),('optimizer',opt),('cal_optimizer',cal_opt)]:
            obj.load_state_dict(state[name])
        rng.setstate(state["random"])
        torch.cuda.set_rng_state(state["cuda"])
        start, best, baseline = state["epoch"]+1, state["best"], state["baseline"]
        del state

    @torch.no_grad()
    def validate(epoch):
        summaries = {}
        for i in range(0, len(prompts), 8):
            batch = prompts[i:i+8]
            summaries.update(zip(batch, policy(batch, sample=False)[0]))
        vec = torch.cat([encoder.encode_flat([summaries[p] for p in prompts[i:i+32]], device)
                         for i in range(0, len(prompts), 32)])
        index = dict(zip(prompts, vec))
        a,b = [torch.stack([index[r["prompt_"+s]] for r in val]) for s in "ab"]
        logits = cal((a*b).sum(-1))
        y = logits.new_tensor([float(r["correct"]) for r in val])
        reward = -F.binary_cross_entropy_with_logits(logits,y).item()
        with (out / "validation_samples.jsonl").open("a") as f:
            for p in prompts[:10]:
                print(json.dumps(dict(epoch=epoch,prompt=p,summary=summaries[p])), file=f)
        return reward, ((logits>=0)==y.bool()).float().mean().item(), len(set(summaries.values()))

    def save(name, state):
        path = out / (name+".partial")
        torch.save(state,path)
        path.replace(out / (name+".ckpt"))

    for epoch in range(start,2001):
        nhard = 0
        for step in range(250):
            batch = []
            for a in rng.choices(anchors,k=4):
                p = rng.choice(groups[ids[a]])
                while texts[p] == texts[a]:
                    p = rng.choice(groups[ids[a]])
                use_hard = rng.random()<.5
                nhard += use_hard
                n = rng.choice(hard[a] if use_hard else keys)
                while ids[n]==ids[a]:
                    n = rng.choice(keys)
                batch.extend([texts[a],texts[p],texts[n]])
            if step%4==0:
                opt.zero_grad(set_to_none=True)
                cal_opt.zero_grad(set_to_none=True)
            z, logp, kl = policy.rollout(batch,sample=True,reference=ref)
            v = encoder.encode_flat(z,device).reshape(4,3,-1)
            logits = cal((v[:,:1]*v[:,1:]).sum(-1))
            bce = F.binary_cross_entropy_with_logits(logits, logits.new_tensor([[1.,0.]]*4), reduction="none")
            rep = logits.new_tensor([repeat(t) for t in z]).reshape(4,3)
            rewards = -bce.detach() - .1*(rep[:,:1]+rep[:,1:])/2
            ll = logp.reshape(4,3)
            advantage = rewards - (baseline if baseline is not None else 0.)
            loss = -(advantage*(ll[:,:1]+ll[:,1:])).mean()+.02*kl+bce.mean()
            (loss/4).backward()
            current = rewards.mean().item()
            baseline = current if baseline is None else .95*baseline+.05*current
            if step%4==3 or step==249:
                if step==249:
                    for param in list(policy.parameters())+list(cal.parameters()):
                        if param.grad is not None:
                            param.grad.mul_(2)
                torch.nn.utils.clip_grad_norm_(policy.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                cal_opt.step()
                if step==3 or step%20==19 or step==249:
                    print(f"epoch={epoch} batch={step+1}/250 hard={nhard} bce={bce.mean().item():.5f} kl={kl.item():.5f} sample={z[0]!r}")
        reward, accuracy, unique = validate(epoch)
        metrics = dict(epoch=epoch,validation_reward=reward,accuracy=accuracy,unique=unique,hard=nhard)
        print(metrics)
        with (out/"metrics.jsonl").open("a") as f:
            print(json.dumps(metrics),file=f)
        state = dict(epoch=epoch,generator=policy.model.state_dict(),calibrator=cal.state_dict(),config=vars(args))
        if reward>best:
            best = reward
            save("best",state)
        save("last",dict(state,optimizer=opt.state_dict(),cal_optimizer=cal_opt.state_dict(),
                         best=best,baseline=baseline,random=rng.getstate(),cuda=torch.cuda.get_rng_state()))


if __name__ == "__main__":
    main()
