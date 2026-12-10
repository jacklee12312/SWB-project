"""Locate paired PPO divergence relative to the first time policy supports actually differ."""
from collections import Counter
import json
from pathlib import Path
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    out={}
    for seed in (191,307):
        paths=[RAW/f"fusion-ppo-{seed}-{mode}" for mode in ("control","guarded")]
        if not all((p/"summary.json").exists() for p in paths):continue
        updates=[[json.loads(l) for l in (p/"updates.jsonl").read_text().splitlines()] for p in paths]
        assert all(len(x)==256 for x in updates)
        keys=("learner_decisions","episodes","zero_reward_ends","opponent_handoffs","loss","grad_norm","entropy","approx_kl","optimizer_steps")
        divergence={k:next((l["update"] for l,r in zip(*updates) if l[k]!=r[k]),None) for k in keys}
        details=[]
        for run in updates:
            metric=Counter()
            for row in run:metric.update(row["fusion_workflow"])
            first=next((r["update"] for r in run if r["fusion_workflow"].get("eligible_visits",0)),None)
            details.append(dict(first_eligible_update=first,counts=metric,episodes=sum(r["episodes"] for r in run),cuts=sum(r["zero_reward_ends"] for r in run),
                decisions=sum(r["decisions"] for r in run),learner=sum(r["learner_decisions"] for r in run)))
        first=min(v for v in divergence.values() if v is not None)
        out[str(seed)]=dict(first_divergence_by_metric=divergence,identical_logged_prefix_updates=first-1,control=details[0],guarded=details[1])
    atomic_json(RAW/"fusion-training-divergence.json",dict(seeds=out,
        scope="Equality uses serialized per-update losses, entropy, approximate KL, gradient norm, optimizer and environment summary counts, excluding wall time. Identical logs do not prove bitwise equality of every weight or trajectory; the first observed difference bounds divergence. Eligibility concerns confirmed return to an identical visible decision after voluntary cancellation."))


if __name__=="__main__":run()
