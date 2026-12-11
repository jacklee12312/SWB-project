"""Continuous natural-game sampling for the public end-of-turn critic."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from end_value import features
from experiment import Player,save_json
from natural_batch import NaturalBatch
from runtime import core_root,sha
ROOT=Path(__file__).resolve().parent

def run(args):
    torch.set_num_threads(2)
    model=Player(args.parent,args.device,False)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    count=len(decks)**2
    total=count*args.rounds
    games_per_batch=count*args.parallel_cycles
    n=min(total,games_per_batch)
    base=512340000
    seen={int(p.stem.split("-")[1]) for p in args.out.glob("batch-*.npz")}
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"bank.json").exists():raise FileExistsError("Existing completed end-state bank")
    slots=np.arange(n)
    game=NaturalBatch(1,n,2,pairs=[divmod(i%count,len(decks)) for i in slots.tolist()],seeds=(base+slots).tolist())
    cursor=slots.copy()
    def rng_for(s):return np.random.default_rng(np.random.SeedSequence([937733,base+int(s),0]))
    rngs=[rng_for(s) for s in cursor]
    rows=[[] for _ in slots]
    finished=defaultdict(list)
    steps=0
    while len(seen)<args.rounds:
        active=np.flatnonzero((cursor<total) & ~np.isin(cursor//count,list(seen)))
        if not len(active) and not (cursor<total).any():break
        # Completed rounds have files on disk. Slots may still need to traverse
        # those same games to reach a later unfinished round with the same seed.
        live=np.flatnonzero(cursor<total)
        obs=game.obs[live];mask=game.mask[live].astype(bool)
        with torch.inference_mode(),torch.autocast(model.device.type,dtype=torch.float16,enabled=model.device.type=="cuda"):
            logits,_=model.net(torch.as_tensor(obs,device=model.device))
            probs=logits.float().masked_fill(~torch.as_tensor(mask,device=model.device),-1e9).softmax(-1).cpu().numpy()
        moves=game.mask.argmax(1).astype(np.int64)
        p0=game.seat.copy()
        for i,pp in zip(live,probs):
            dist=pp.astype(np.float64)
            a=int(rngs[i].choice(112,p=dist/dist.sum()))
            moves[i]=a
            if a==0 and cursor[i]//count not in seen:
                rows[i].append((int(p0[i]),features(game.obs[i])))
        game.step(moves)
        steps+=len(live)
        for i in np.flatnonzero(game.done & (cursor<total)):
            r=float(game.reward[i])
            winner=int(p0[i]) if r>0 else (1-int(p0[i]) if r<0 else -1)
            batch=int(cursor[i]//count)
            if batch not in seen:
                finished[batch].append((int(cursor[i])+base,winner,rows[i]))
                if len(finished[batch])==count:
                    ordered=sorted(finished.pop(batch),key=lambda v:v[0])
                    items=[(v,int(seat==w),gid) for gid,w,history in ordered if w in (0,1) for seat,v in history]
                    dest=args.out/f"batch-{batch:03d}.npz";tmp=dest.with_suffix(".writing.npz")
                    np.savez_compressed(tmp,x=np.stack([v for v,y,k in items]),y=np.array([y for v,y,k in items],np.uint8),ids=np.array([k for v,y,k in items],np.int64))
                    tmp.replace(dest);seen.add(batch)
                    print("batch",batch,"turns",len(items),"terminated",sum(w!=-1 for _,w,_ in ordered),"total_steps",steps,flush=True)
            rows[i]=[]
            cursor[i]+=n
            rngs[i]=rng_for(cursor[i])
    if len(seen)!=args.rounds:raise RuntimeError("Missing complete game batches")
    save_json(args.out/"bank.json",dict(complete=True,dealt_games=total,formal_decisions=steps,parent_sha=sha(args.parent),
              source="native continuous BatchEnv, natural chance seeds, all keep, frozen stochastic 10M, true terminal outcome, excluded truncations"))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",type=Path,default=ROOT/"raw/parent.pt")
    p.add_argument("--out",type=Path,default=ROOT/"raw/end-critic");p.add_argument("--device",default="cuda")
    p.add_argument("--rounds",type=int,default=36);p.add_argument("--parallel-cycles",type=int,default=3)
    run(p.parse_args())

