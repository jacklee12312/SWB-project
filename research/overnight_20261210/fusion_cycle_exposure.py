"""Count reversible fusion commands and exact model-view loops on independently recorded complete games."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from fusion_cycle_policy import FusionCycleMemory
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from train import atomic_json


def run(trace,out):
    root=core_root();core=load_engine();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    with np.load(trace) as bank:
        steps=bank["actions"];trials=int(bank["trials"]);seed=int(bank["seed"]);model=str(bank["agent"])
        original=str(bank["baseline_binding"])
    assert sha(root/"python/swb_core.pyd")==original
    pairs=[(i,j) for i in range(7) for j in range(7)];n=len(pairs)
    rows=[]
    for col,(a,b) in enumerate(pairs):
        index=0
        for trial in range(trials):
            chance=seed*100003+col+trial*n
            g=normal(core,decks,a,b,chance)
            mem=[FusionCycleMemory(),FusionCycleMemory()]
            last=None;flags=Counter();by_seat=[0,0]
            for action in steps[index:,col]:
                action=int(action);actor=g.decision_player;view=g.observation_v6();mask=g.mask()
                assert mask[action]
                blocked=mem[actor].considered(view,mask)
                kind=view[1808+action*8]
                desc=None
                if kind in (8,12) or last is not None:
                    desc=json.loads(core.describe_action(g,action))
                if desc is None:desc={"type":"other"}
                is_begin=desc["type"]=="begin_fusion"
                is_cancel=(desc.get("option") or {}).get("option_id")=="fusion:cancel"
                flags["commands"]+=1
                flags["multi_legal"]+=sum(mask)>1
                if is_begin:flags["begin"]+=1
                if is_cancel:flags["cancel"]+=1
                repeated=action in blocked and is_begin
                if last is not None and last[0]==actor and is_cancel:
                    flags["immediate_begin_cancel_pairs"]+=1
                    if last[1]:
                        flags["immediate_repeated_pairs_exact_view"]+=1
                        by_seat[actor]+=1
                mem[actor].observe_own_move(view,mask,action,desc)
                last=(actor,repeated) if is_begin else None
                _,terminal,cut=g.step(action);index+=1
                if terminal or cut:
                    rows.append(dict(a=a,b=b,seed=chance,trial=trial,flags=dict(flags),truncated=bool(cut),
                                     terminal_winner=g.winner,repeated_pairs_by_seat=by_seat))
                    break
            else:raise ValueError(("unfinished trace",col,trial,index))
    total=Counter()
    for r in rows:total.update(r["flags"])
    exact=total["immediate_repeated_pairs_exact_view"]
    n=sum(r["truncated"] for r in rows)
    atomic_json(out,dict(behavior=model,trace_sha=sha(trace),binding=original,games=len(rows),truncated=n,
        counts=dict(total),fraction_of_commands_immediate=2*total["immediate_begin_cancel_pairs"]/total["commands"],
        fraction_of_commands_exact_repeat=2*exact/total["commands"],games_with_exact_repeat=sum(r["flags"].get("immediate_repeated_pairs_exact_view",0)>0 for r in rows),
        episodes_with_immediate_cancel=sum(r["flags"].get("immediate_begin_cancel_pairs",0)>0 for r in rows),
        command_quantiles=np.quantile([r["flags"]["commands"] for r in rows],[0,.5,.9,.95,.99,1]).tolist(),cases=rows,
        scope="All eight finished or natively truncated episodes per ordered pair, following the saved sampled trajectories including repeated actions. Both commands count for a begin immediately cancelled by the same player. An exact repeat additionally requires the same earlier immediate cancellation to return to the same full 2,988-byte view and legal mask. This deliberately conservative definition ignores repeats with a changed history window."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--trace",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.trace,a.out)
