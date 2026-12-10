"""Split old sampled commands by actual episode, then compare frozen rules on each episode independently."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
from barrier_exposure import digest
from natural_tactics import normal
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def split():
    path=RAW/"hand-exposure-small4m.npz"
    with np.load(path) as z:
        moves=z["actions"];seed=int(z["seed"]);n=int(z["trials"]);expected=str(z["legal_actors_terminals_rewards_sha256"])
    pairs=[(i,j) for i in range(7) for j in range(7)]
    e=Matches(seed,49,3,pairs=pairs,observation_version=6)
    sig=hashlib.sha256();starts=[0]*49;trials=np.zeros(49,int);rows=[]
    for t,acts in enumerate(moves):
        seeds=e.seeds.copy();sig.update(e.mask.tobytes());sig.update(e.seat.tobytes());actors=e.seat.copy()
        e.step(acts.astype(np.int64));sig.update(e.done.tobytes());sig.update(e.reward.tobytes())
        for i in np.flatnonzero(e.done):
            if trials[i]<n:
                r=e.reward[i];score=.5 if r==0 else float((r>0)==(actors[i]==0))
                rows.append(dict(own=pairs[i][0],opp=pairs[i][1],trial=int(trials[i]),seed=seeds[i],score=score,start=starts[i],
                    actions=moves[starts[i]:t+1,i].tolist()))
            starts[i]=t+1;trials[i]+=1
    assert sig.hexdigest()==expected and len(rows)==392
    atomic_json(RAW/"small4m-split-episodes.json",dict(cases=rows,source=sha(path),signature=expected,commands=sum(len(r["actions"]) for r in rows)))


def replay(label):
    core=load_engine();decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    src=json.loads((RAW/"small4m-split-episodes.json").read_bytes());cases=[]
    for r in src["cases"]:
        g=normal(core,decks,r["own"],r["opp"],r["seed"]);all_states=hashlib.sha256();masks=hashlib.sha256();fusions=[]
        for t,a in enumerate(r["actions"]):
            raw=g.observation_v6();mask=g.mask();seat=g.decision_player
            all_states.update(raw);masks.update(mask);masks.update(bytes([seat]))
            if not mask[a]:
                state="illegal";score=None;break
            if raw[1808+8*a]==8 and raw[978]&2:
                op=json.loads(core.describe_action(g,a)).get("option") or {}
                record=op.get("option_id")=="fusion:confirm"
            else:record=False
            reward,end,cut=g.step(a)
            if record:
                v=json.loads(g.player_information(seat))
                event=next((e for e in reversed(v["observed_events"]) if e["kind"]=="card_fused"),None)
                if event:fusions.append(dict(step=t,source=event["card"],result=event["target_card"]))
            if end or cut:
                score=.5 if reward==0 else float((reward>0)==(seat==0));state="terminal" if t+1==len(r["actions"]) else "early_end";break
        else:state="no_terminal";score=None
        cases.append(dict(seed=r["seed"],own=r["own"],opp=r["opp"],trial=r["trial"],status=state,prefix=t+1,score=score,old_score=r["score"],
            v6_sha=all_states.hexdigest(),mask_actor_sha=masks.hexdigest(),fusions=fusions))
    atomic_json(RAW/f"artifact-trace-{label}.json",dict(cases=cases,binding=sha(core.__file__),status=dict(Counter(r["status"] for r in cases))))


def compare():
    read=lambda n:json.loads((RAW/n).read_bytes())
    a,b=[read(f"artifact-trace-{k}.json") for k in ("rules64","rules65")]
    changes=[]
    for x,y in zip(a["cases"],b["cases"],strict=True):
        assert x["seed"]==y["seed"]
        if x!=y:changes.append(dict(old=x,new=y))
    v0,v1=[read(f"rules{k}-parity.json") for k in (64,65)]
    atomic_json(RAW/"artifact-trace-shift.json",dict(archived_sampled_games=len(a["cases"]),rule64_status=a["status"],rule65_status=b["status"],
        changed_episodes=len(changes),examples=changes[:5],reference=read("small4m-split-episodes.json")["source"],bindings=[a["binding"],b["binding"]],
        paired_uniform_same_input_action_digest=v0["trajectory_sha256"]==v1["trajectory_sha256"],paired_uniform_games=v0["games"],
        scope="Replayed each archived sampled 4M episode in a separate normal reset. A branch stops at the first illegal recorded action or early terminal, preserving later episodes. Compare only the two corrected-barrier builds r64 vs r65 along these archived prefixes. The original sampled policy ran before several engine patches."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("split","rules64","rules65","compare"));a=p.parse_args()
    if a.stage=="split":split()
    elif a.stage=="compare":compare()
    else:replay(a.stage)
