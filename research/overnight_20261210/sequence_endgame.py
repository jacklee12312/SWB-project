"""Solve a two-world native SWB endgame using perfect-recall sequence-form linear programs."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from belief_endgame import position,BANISH,SWEEP
from runtime import core_root,load_engine,sha
from train import atomic_json


class PlayerSequences:
    def __init__(self):
        self.blocks={};self.nodes=[];self.count=1

    def choices(self,parent,view,legal,packed):
        # Parent sequence encodes all the player's own earlier information sets and choices.
        key=(parent,view,tuple(legal))
        if key not in self.blocks:
            moves={a:self.count+i for i,a in enumerate(legal)}
            self.count+=len(moves);self.blocks[key]=moves
            self.nodes.append((parent,moves,packed))
        return self.blocks[key]

    def flow(self):
        m=sparse.lil_matrix((len(self.nodes)+1,self.count),dtype=float);m[0,0]=1
        for row,(parent,moves,_) in enumerate(self.nodes,1):
            m[row,parent]=-1
            for seq in moves.values():m[row,seq]=1
        return m.tocsr(),np.eye(1,m.shape[0]).ravel()


class NativeTree:
    def __init__(self,core):
        self.players=[PlayerSequences(),PlayerSequences()]
        self.leaves=[];self.root={};self.visits=0
        for world,card in enumerate((BANISH,SWEEP)):
            g,_=position(core,card,114739)
            self.walk(g,world,(0,0),0,0,0)
        self.E,self.e=self.players[0].flow()
        self.F,self.f=self.players[1].flow()

    def walk(self,g,world,seq,steps,handoffs,turns):
        if steps>35:raise RuntimeError("native tree escaped the terminal fixture")
        self.visits+=1
        if g.terminated:
            assert g.winner in (0,1)
            self.leaves.append((world,*seq,1 if g.winner==0 else -1,steps-1,handoffs,turns))
            return
        who=g.decision_player;content=g.player_information(who)
        before=json.loads(content)["turn"];legal=tuple(g.legal_actions());packed=bytes(g.observation_v6())
        view=hashlib.sha256(content.encode("utf8")).digest()
        moves=self.players[who].choices(seq[who],view,legal,packed)
        if steps==0:
            if self.root:assert self.root==moves
            else:self.root=moves
        for action,childseq in moves.items():
            child=g.clone_game();child.step(action)
            s=list(seq);s[who]=childseq
            handoff=turn=0
            if not child.terminated:
                handoff=int(child.decision_player!=who);turn=json.loads(child.player_information(who))["turn"]-before
                assert turn in (0,1)
            self.walk(child,world,tuple(s),steps+1,handoffs+handoff,turns+turn)

    def payoff(self,prior,clock):
        w=np.array(self.leaves,dtype=int)
        power=np.zeros(len(w),dtype=int) if clock=="win" else w[:,{"command":4,"handoff":5,"turn":6}[clock]]
        val=np.where(w[:,0]==0,prior,1-prior)*w[:,3]*(.99**power)
        return sparse.coo_matrix((val,(w[:,1],w[:,2])),shape=(self.E.shape[1],self.F.shape[1])).tocsr()


def maximizing(A,E,e,F,f,forced=None):
    n=A.shape[0];m=len(f)
    # max f.v subject to E x=e and F^T v <= A^T x.
    bounds=[(0,None)]*n+[(None,None)]*m
    if forced is not None:bounds[forced]=(1,1)
    sol=linprog(np.r_[np.zeros(n),-f],A_ub=sparse.hstack([-A.T,F.T],format="csr"),b_ub=np.zeros(A.shape[1]),
        A_eq=sparse.hstack([E,sparse.csr_matrix((len(e),m))],format="csr"),b_eq=e,bounds=bounds,method="highs")
    assert sol.success,sol.message
    return -float(sol.fun),sol.x[:n]


def min_response(A,x,F,f):
    sol=linprog(np.asarray(A.T@x).ravel(),A_eq=F,b_eq=f,bounds=(0,None),method="highs")
    assert sol.success,sol.message
    return float(sol.fun)


def equilibrium(tree,p,clock):
    A=tree.payoff(p,clock)
    high,x=maximizing(A,tree.E,tree.e,tree.F,tree.f)
    negative,y=maximizing(-A.T,tree.F,tree.f,tree.E,tree.e)
    gap=abs(high+negative);assert gap<1e-7
    assert abs(min_response(A,x,tree.F,tree.f)-high)<1e-7
    assert abs(min_response(-A.T,y,tree.E,tree.e)+high)<1e-7
    fixed={str(a):maximizing(A,tree.E,tree.e,tree.F,tree.f,seq)[0] for a,seq in tree.root.items()}
    assert max(fixed.values())<=high+1e-7
    return dict(value=high,primal_dual_gap=gap,root={str(a):float(x[seq]) for a,seq in tree.root.items()},fixed_root=fixed)


def frozen_plan(player,net,temperature):
    import torch
    from evaluate import observation_width
    x=np.zeros(player.count);x[0]=1
    for start in range(0,len(player.nodes),48):
        part=player.nodes[start:start+48]
        obs=np.stack([np.frombuffer(p,np.uint8) for _,_,p in part])
        with torch.inference_mode():logits,_=net(torch.from_numpy(obs[:,:observation_width(net)]))
        for (parent,moves,_),row in zip(part,logits.numpy()):
            aa=list(moves);v=row[aa].astype(float)
            prob=np.zeros(len(v))
            if temperature==0:prob[np.argmax(v)]=1
            else:
                s=np.exp((v-v.max())/temperature);prob=s/s.sum()
            for a,chance in zip(aa,prob):x[moves[a]]=x[parent]*chance
    M,m=player.flow();assert np.max(np.abs(M@x-m))<1e-8
    return x


def read_policy(tree,cp):
    import torch
    from evaluate import load_weights
    from model import card_features
    torch.set_num_threads(2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    net,update=load_weights(cp,printed,"cpu");rows={}
    for t in (0,1):
        x,y=[frozen_plan(player,net,t) for player in tree.players];results={}
        for p in (.1,.5,.9):
            A=tree.payoff(p,"win")
            root_value=max(p,1-p)*2-1
            guarantee=min_response(A,x,tree.F,tree.f)
            best=-min_response(-A.T,y,tree.E,tree.e)
            assert guarantee<=root_value+1e-7 and best>=root_value-1e-7
            results[str(p)]=dict(policy_vs_itself_win=float((x@(A@y)+1)/2),worst_case_win=(guarantee+1)/2,
                optimal_win=(root_value+1)/2,deficit=(root_value-guarantee)/2,
                best_observer_win_vs_frozen_opponent=(best+1)/2)
        rows[str(t)]=dict(root={str(a):float(x[seq]) for a,seq in tree.root.items()},priors=results)
    return dict(update=update,sha=sha(cp),source=str(cp),rows=rows)


def run(out,weights):
    tree=NativeTree(load_engine())
    priors=[0.,.1,.49,.498,.499,.5,.501,.502,.51,.9,1.]
    clocks={}
    for clock in ("win","command","handoff","turn"):
        clocks[clock]={str(p):equilibrium(tree,p,clock) for p in priors}
        if clock=="win":
            assert all(abs(clocks[clock][str(p)]["value"]-(2*max(p,1-p)-1))<1e-7 for p in priors)
    # Locate the action-1 / action-2 indifference prior without assuming affine continuation values.
    cut={}
    for clock in clocks:
        low,high=.48,.52
        def diff(p):
            A=tree.payoff(p,clock)
            v=[maximizing(A,tree.E,tree.e,tree.F,tree.f,tree.root[a])[0] for a in (1,2)]
            return v[0]-v[1]
        assert diff(low)<0<diff(high)
        for _ in range(23):
            middle=(low+high)/2
            if diff(middle)>0:high=middle
            else:low=middle
        cut[clock]=[low,high]
    atomic_json(out,dict(nodes=tree.visits,leaves=len(tree.leaves),infosets=[len(p.nodes) for p in tree.players],
        sequences=[p.count for p in tree.players],equilibria=clocks,indifference_prior=cut,policies=[read_policy(tree,p) for p in weights],
        binding=sha(core_root()/"python/swb_core.pyd"),solver="SciPy HiGHS sequence-form max-min LP, independent dual and best responses checked to 1e-7",
        scope="Two deterministic native reply worlds at seed 114739, hypothetical chance prior p. A player's view is its own full disclosed audit plus recalled own choices. Utilities are finite terminal +/-1. Conditional probabilities concern this fixture, not a measured frequency in matchmaking. Ties in root mixtures need not have unique equilibria. Frozen best response is evaluated at both seats, not learned in self-play."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--checkpoint",action="append",type=Path,default=[])
    a=p.parse_args();run(a.out,a.checkpoint)
