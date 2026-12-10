"""Compare equal-cost event selection rules at natural decision intervals using entitled histories."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path

import numpy as np

from runtime import core_root,load_engine,sha
from train import atomic_json

BUDGETS={"H16":(16,0,0),"H24":(24,0,0),"H32":(32,0,0),"H16_A4_P4":(16,4,4),
         "H16_A8":(16,8,0),"H16_P8":(16,0,8),"H8_A8_P8":(8,8,8)}
KIND={"attack_declared":"attack","card_played":"play","follower_evolved":"evolution","follower_super_evolved":"evolution",
      "card_fused":"fusion","amulet_activated":"activation","extra_pp_used":"extra_pp","follower_summoned":"summon",
      "spell_resolved":"resolved_spell","card_added_to_hand":"added_hand","card_returned_to_hand":"returned_hand",
      "card_banished":"banish","follower_destroyed":"death","card_drawn":"draw","damage_applied":"damage"}


def tally(history,since,count,hit):
    # Most recent eligible attack/play reservations are occupied even if already in
    # the chronological prefix; this matches a fixed trained token allocation.
    rank_a=rank_p=0
    for age,e in enumerate(reversed(history[since:]),start=1):
        if e["owner"]!=1:continue
        k=KIND.get(e["kind"])
        if k is None:continue
        rank_a+=k=="attack";rank_p+=k=="play"
        count[k]+=1
        for label,(h,ka,kp) in BUDGETS.items():
            if age<=h or (k=="attack" and rank_a<=ka) or (k=="play" and rank_p<=kp):
                hit[label][k]+=1


def run(bank_path,out):
    bank=np.load(bank_path);actions=bank["actions"];n=actions.shape[1];trials=int(bank["trials"])
    core=load_engine();ds=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    total=Counter();counts=Counter();hits=defaultdict(Counter);per=[];intervals=Counter()
    for col,(i,j) in enumerate((i,j) for i in range(7) for j in range(7)):
        seed=int(bank["seed"])*100003+col
        x,y=ds[i],ds[j];g=core.Game(x["card_ids"],x["class_id"],y["card_ids"],y["class_id"],seed)
        g.set_pov_recording(True);g.reset(seed)
        latest=[0,0];completed=0;seen_actor=[False,False]
        c=Counter();h=defaultdict(Counter)
        for action in actions[:,col]:
            a=int(action);actor=g.decision_player;mask=g.mask();assert mask[a];total["decisions"]+=1
            if sum(mask)>1:
                history=json.loads(g.player_information(actor))["observed_events"]
                if seen_actor[actor]:
                    tally(history,latest[actor],c,h);intervals[len(history)-latest[actor]]+=1
                    total["eligible_intervals"]+=1
                latest[actor]=len(history);seen_actor[actor]=True
            _,done,truncated=g.step(a)
            if done or truncated:
                per.append(dict(pair=[i,j],seed=seed+completed*n,counts=dict(c),hits={k:dict(v) for k,v in h.items()}))
                for name,v in h.items():hits[name].update(v)
                counts.update(c);c.clear();h.clear()
                total["games"]+=1;completed+=1;latest=[0,0];seen_actor=[False,False]
                if completed>=trials:break
                g.reset(seed+completed*n)
        assert completed==trials
    for name in BUDGETS:
        assert all(hits[name][k]<=v for k,v in counts.items())
    def summarize(c,h):
        picked=sum(h.values());overall=sum(c.values())
        return dict(retained=picked,total=overall,micro=picked/overall,
                    macro_present_kinds=float(np.mean([h[k]/v for k,v in c.items() if v])),
                    by_kind={k:dict(total=v,retained=h[k],rate=h[k]/v) for k,v in sorted(c.items()) if v})
    summary={k:summarize(counts,hits[k]) for k in BUDGETS}
    atomic_json(out,dict(behavior=str(bank["agent"]),trace_sha=sha(bank_path),binding=sha(core_root()/"python/swb_core.pyd"),
        totals=dict(total),budgets=BUDGETS,summary=summary,interval_events=dict(sorted(intervals.items())),by_episode=per,
        scope="Between consecutive non-forced decisions of a given observer, count labelled events emitted by the opponent's seat (including its attributed effects). Excludes events after the observer's last opportunity or before their first. Source-owner attribution is the engine's per-event owner, not necessarily the initiator of an effect. H is all disclosed events including self and private; A/P reserve most recent enemy attack/card-play records. Duplicate records across slots receive only one credit. Recall measures transmission through a token allocation, not strategy value."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    args=p.parse_args();run(args.data,args.out)
