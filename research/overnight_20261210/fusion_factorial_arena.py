"""Cross deployment of the cancellation rule separately for both already-trained policies."""
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from fusion_cycle_policy import FusionCycleMemory
from fusion_workflow import action_description
from model import card_features
from natural_tactics import normal
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run(training_seed):
    torch.set_num_threads(2);root=core_root();core=load_engine()
    ds=json.loads((root/"data/decks/fixtures.json").read_bytes());printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    files=[RAW/f"fusion-ppo-{training_seed}-{m}/update-0000256.pt" for m in ("guarded","control")]
    nets=[load_weights(f,printed,"cpu")[0] for f in files];widths=[observation_width(m) for m in nets]
    base_seed=28681193
    jobs=[(i,j,base_seed+t*10007+i*97+j,s,t) for t in range(4) for i in range(7) for j in range(i,7) for s in (0,1)]
    archive=json.loads((RAW/f"fusion-ppo-{training_seed}-direct.json").read_bytes())
    assert archive["checkpoint_sha256"]==sha(files[0]) and archive["opponent_sha256"]==sha(files[1])
    old={(r["deck_a"],r["deck_b"],r["seed"],r["agent_seat"]):r for r in archive["cases"]}
    output=RAW/f"fusion-factorial-{training_seed}.json";records=[]
    for start in range(0,len(jobs),28):
        tasks=[(spec,flags) for spec in jobs[start:start+28] for flags in range(4)]
        games=[normal(core,ds,s[0],s[1],s[2]) for s,_ in tasks];mem=[[FusionCycleMemory(),FusionCycleMemory()] for _ in games]
        stats=[[Counter(),Counter()] for _ in games];cache=[{},{}];ends={};active=list(range(len(games)))
        for tick in range(1,2001):
            if not active:break
            needed=[{},{}];prepared=[]
            for i in active:
                spec,flag=tasks[i];g=games[i];actor=g.decision_player;role=int(actor!=spec[3])
                view=g.observation_v6();mask=g.mask();key=view[:widths[role]]
                if key not in cache[role]:needed[role][key]=None
                prepared.append((i,role,view,mask,key))
            for role in (0,1):
                keys=list(needed[role])
                for off in range(0,len(keys),56):
                    chunk=keys[off:off+56]
                    x=np.stack([np.frombuffer(k,np.uint8) for k in chunk])
                    with torch.no_grad():logits=nets[role](torch.from_numpy(x))[0].numpy()
                    cache[role].update(zip(chunk,logits))
            next_active=[]
            for i,role,view,mask,key in prepared:
                spec,flags=tasks[i];g=games[i];memory=mem[i][role];counts=stats[i][role]
                blocked=memory.considered(view,mask);legal=np.flatnonzero(np.frombuffer(mask,np.uint8))
                values=cache[role][key];original=int(legal[values[legal].argmax()]);move=original
                counts["decisions"]+=1
                if original in blocked:
                    counts["raw_would_repeat"]+=1
                    if flags&(1<<role):
                        allowed=[a for a in legal if a not in blocked]
                        if allowed:
                            move=int(allowed[values[allowed].argmax()]);counts["replaced"]+=1
                counts["began_fusion"]+=view[1808+8*move]==12
                memory.observe_own_move(view,mask,move,action_description(view,mask,move))
                previous=g.decision_player;r,d,c=g.step(move)
                if d or c:
                    score=.5 if r==0 else float((r>0)==(previous==spec[3]))
                    ends[i]=dict(score=score,steps=tick,cut=bool(c),activity=[dict(v) for v in stats[i]])
                else:next_active.append(i)
            active=next_active
        assert not active
        for n,s in enumerate(jobs[start:start+28]):
            variants=[ends[4*n+i] for i in range(4)]
            for v in variants[1:]:
                if not sum(c.get("replaced",0) for c in v["activity"]):assert (v["score"],v["steps"])==(variants[0]["score"],variants[0]["steps"])
            past=old[s[:4]]
            records.append(dict(own=s[0],opponent=s[1],seed=s[2],seat=s[3],trial=s[4],variants=variants,
                archived_raw_same=(past["score"],past["steps"])==(variants[0]["score"],variants[0]["steps"])))
        print(training_seed,len(records),flush=True)
    cells=np.zeros((28,4,2,4));keys={(i,j):n for n,(i,j) in enumerate(( (i,j) for i in range(7) for j in range(i,7) ))}
    totals=[]
    for v in range(4):
        hist=Counter()
        for r in records:
            x=r["variants"][v];cells[keys[r["own"],r["opponent"]],r["trial"],r["seat"],v]=x["score"]
            hist["decisions"]+=x["steps"];hist["cuts"]+=x["cut"]
            for role in (0,1):hist[f"replacements_{role}"]+=x["activity"][role].get("replaced",0)
        totals.append(dict(score=float(cells[:,:,:,v].mean()),**hist))
    means=cells.mean(2);idx=np.random.default_rng(79310).integers(0,4,(5000,28,4))
    boot=means[np.arange(28)[None,:,None],idx].mean((1,2))
    effects={}
    for name,coeff in (("guarded_model_deploys",[-.5,.5,-.5,.5]),("control_model_deploys",[-.5,-.5,.5,.5]),("both_minus_neither",[-1,0,0,1])):
        effects[name]=dict(delta=float(means.mean((0,1))@coeff),paired_95=np.quantile(boot@coeff,[.025,.975]).tolist())
    atomic_json(output,dict(training_seed=training_seed,binding=sha(core.__file__),models=[sha(f) for f in files],cases=records,
        totals=totals,effects=effects,archived_raw_same=sum(r["archived_raw_same"] for r in records),
        scope="Post-hoc 2x2 deployment diagnostic; four fixed chance seeds per unordered pairing, both seat assignments, 224 openings for each cell. Bit0 enables confirmed-cancellation guard for the guarded-trained model, bit1 for the control-trained model. Score from guarded-trained model. Rules, initialization per game and checkpoints held fixed. Cache only identical visible inputs per model; two trained policies reevaluated across all four choices. Paired interval resamples opportunities within matchup, conditional on that training seed."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);run(p.parse_args().seed)
