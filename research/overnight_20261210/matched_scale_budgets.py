"""Recover the actual PPO workload behind equal-decision Tiny/Small comparisons."""
import json
from pathlib import Path
import torch
from runtime import sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def run():
    design=json.loads((RAW/"matched-scale-design.json").read_bytes())
    evaluated=json.loads((RAW/"matched-scale-results.json").read_bytes())
    small0=(LAB/design["pairs"]["1M"][0]).parent
    chains={"Small":[small0,*sorted(RAW.glob("swb-research-*/results/scale-learn"))],
            "Tiny":[RAW/"tiny-1m-local",RAW/"tiny-extended"]}
    out={}
    for model,paths in chains.items():
        updates={};sources=[];last=None
        for p in paths:
            meta=json.loads((p/"run.json").read_bytes())
            resumed=meta.get("resumed_at_update",0)
            if resumed:
                # A failed/disconnected segment can contain unexported updates. Follow the checkpoint actually restored.
                assert resumed in updates
                updates={u:r for u,r in updates.items() if u<=resumed}
            with (p/"updates.jsonl").open(encoding="utf-8") as group:
                for row in group:
                    if row.strip():
                        record=json.loads(row);updates[record["update"]]=record
            sources.append(p.relative_to(LAB).as_posix())
            last=meta
        steps={}
        for tag,results in evaluated["results"].items():
            cp=LAB/design["pairs"][tag][0 if model=="Small" else 1]
            trained=torch.load(cp,map_location="cpu",mmap=True,weights_only=False)
            n=trained["update"];prefix=[updates[t] for t in range(1,n+1)]
            sums={k:sum(r[k] for r in prefix) for k in ("decisions","learner_decisions","optimizer_steps","episodes","zero_reward_ends","seconds")}
            expected=results["plans"]["greedy"]["checkpoint" if model=="Small" else "opponent"]
            assert sums["optimizer_steps"]==trained["optimizer_steps"] and sums["decisions"]==results["decisions_each"] and expected==sha(cp)
            steps[tag]=dict(**sums,rollout_updates=n,parameters=last["parameters"],minibatch=trained["spec"]["minibatch"],
                epochs=trained["spec"]["epochs"],precision=trained["spec"]["precision"],historical_opponent_fraction=trained["spec"]["opponent_fraction"],
                actor_input_deck_view=trained["spec"].get("deck_view","initial"),checkpoint=expected)
            del trained
        out[model]=dict(chain=sources,levels=steps)
    atomic_json(RAW/"matched-scale-budgets.json",dict(results=out,
        scope="Per milestone follow the actual resumed checkpoint ancestry, discard superseded updates, sum recorded counters, and match cumulative optimizer count and checksum against the physical binary tested in both arena protocols. Wall times sum timed training updates on different hardware and exclude setup and evaluation."))


if __name__=="__main__":run()
