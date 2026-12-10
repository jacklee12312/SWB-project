"""Execute each first action followed by the frozen learner and compare with existence of any short win."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine,sha
from tactical_teacher_bank import root_label,no_new_random_or_draw
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


class Greedy:
    def __init__(self,net):
        self.net=net;self.width=observation_width(net);self.chunks={}
    def choices(self,worlds):
        keys=[];needed={}
        for g in worlds:
            mask=g.mask();obs=g.observation_v8()[:self.width];key=(obs,mask);keys.append(key)
            if key not in self.chunks:
                if sum(mask)==1:self.chunks[key]=mask.index(1)
                else:needed[key]=None
        unique=list(needed)
        for start in range(0,len(unique),48):
            group=unique[start:start+48]
            obs=np.stack([np.frombuffer(k[0],np.uint8) for k in group]);m=np.stack([np.frombuffer(k[1],np.uint8) for k in group])
            with torch.no_grad():
                z=self.net(torch.from_numpy(obs))[0];acts=z.masked_fill(~torch.from_numpy(m).bool(),-torch.inf).argmax(1).tolist()
            self.chunks.update(zip(group,acts))
        return [self.chunks[k] for k in keys]


def run(split):
    root=core_root();core=load_engine();torch.set_num_threads(2)
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes());printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");net,_=load_weights(parent,printed,"cpu");greedy=Greedy(net)
    rows=[]
    for behavior in ("uniform","board"):
        bank=RAW/f"continuation-bank-{split}-{behavior}.json";source=json.loads(bank.read_bytes())
        assert source["binding"]==sha(core.__file__)
        rows.extend(r|dict(behavior=behavior) for r in source["cases"])
    size=len(rows);x=np.zeros((size,3172),np.uint8);mask=np.zeros((size,112),np.uint8);parent_a=np.zeros(size,np.uint8)
    q=np.full((size,112),-2,np.int8);exist=q.copy();qs=np.zeros((size,112),np.uint8);es=qs.copy()
    stats=Counter()
    for start in range(0,size,12):
        pending=[];roots={};base=[]
        for index in range(start,min(size,start+12)):
            r=rows[index];g=game(core,[decks[r["own"]],decks[r["opponent"]]],r["seed"]);actor=r["actor"]
            for a in r["prefix"]:assert g.mask()[a];g.step(a)
            assert g.decision_player==actor
            x[index]=np.frombuffer(g.observation_v8(),np.uint8);mask[index]=np.frombuffer(g.mask(),np.uint8)
            base.append(g);state=json.loads(g.fingerprint())["rng_state"];ev=len(json.loads(g.player_information(actor))["observed_events"])
            roots[index]=(g,state,ev)
            for a in g.legal_actions():
                tag,line,visits=root_label(g,actor,a,320);stats["teacher_edges"]+=visits
                if a==r["witness"][0] and tag!=1:
                    assert tag==-1;tag=1;line=r["witness"]
                exist[index,a]=tag
                if tag==1:es[index,a]=no_new_random_or_draw(g,actor,line,state,ev)
                w=g.clone_game();_,d,c=w.step(a);stats["policy_edges"]+=1
                if d or c or a==0 or w.decision_player!=actor:
                    won=w.winner==actor;q[index,a]=won
                    if won:qs[index,a]=no_new_random_or_draw(g,actor,[a],state,ev)
                else:pending.append((index,a,w,[a]))
        parent_a[start:start+len(base)]=greedy.choices(base)
        for depth in range(1,8):
            if not pending:break
            actions=greedy.choices([w for i,a,w,path in pending]);next_pending=[]
            for (index,a,w,path),move in zip(pending,actions):
                _,d,c=w.step(move);stats["policy_edges"]+=1;path.append(move);actor=rows[index]["actor"]
                if d or c or move==0 or w.decision_player!=actor or depth==7:
                    won=w.winner==actor;q[index,a]=won
                    if won:
                        g,state,ev=roots[index];qs[index,a]=no_new_random_or_draw(g,actor,path,state,ev)
                else:next_pending.append((index,a,w,path))
            pending=next_pending
        assert not pending
        greedy.chunks.clear()
        if start%96==0:print(split,start,size,flush=True)
    assert np.array_equal(q>=0,mask.astype(bool));base_wins=q[np.arange(size),parent_a]>0;best=(q==1).any(1)
    stats.update(dict(roots=size,nominal_parent_wins=int(base_wins.sum()),one_move_ceiling=int(best.sum()),recoverable=int((~base_wins&best).sum()),
        no_one_move_recovery=int((~best).sum()),stable_behavior_options=int((qs.any(1)).sum()),stable_search_options=int(es.any(1).sum())))
    file=RAW/f"continuation-{split}.npz";np.savez_compressed(file,obs=x,mask=mask,parent_action=parent_a,q=q,exist=exist,qstable=qs,estable=es)
    info=[{k:r[k] for k in ("trial","own","opponent","seed","actor","behavior","witness")} for r in rows]
    atomic_json(RAW/f"continuation-{split}.json",dict(binding=sha(core.__file__),parent=sha(parent),dataset=sha(file),stats=dict(stats),cases=info,
        scope="Q(a) forces each legal first action in its original normally reachable world, then runs the same frozen, view-only greedy parent for up to seven more own commands, stopping at END, handoff or terminal. A label of one means the branch actually won. Existence labels independently search depth four per candidate. Stability filter checks no RNG consumption or recorded private draw / selected deck-change events on the witness. Conditional outcomes are offline labels, not observable card identities. Both fitting variants use identical source positions and uncertainty rules."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--split",choices=("train","development","heldout"),required=True);run(p.parse_args().split)
