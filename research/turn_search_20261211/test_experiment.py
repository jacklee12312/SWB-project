import hashlib
import json
from collections import Counter
from pathlib import Path
import unittest
import numpy as np
import torch
from experiment import Group, Row, Player, make_row, opening, jobs_for, returns, joint_sum
from runtime import core_root, load_engine
from turn_search import generate, observe, legal, public_worlds, signature, fallback

ROOT=Path(__file__).resolve().parent
class Contract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core=load_engine()
        cls.decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())

    def test_external_keep_all_matches_scalar_and_native(self):
        from runtime import Matches
        pairs=[(0,1),(2,3),(1,6),(4,2)]
        seeds=[732,733,734,735]
        env=Matches(1,len(pairs),2,pairs=pairs,seeds=seeds)
        for epoch in range(2):
            self.assertTrue((env.obs[:,978]&1).all())
            env.step(np.full(len(pairs),45,np.int64))
        for i,((a,b),s) in enumerate(zip(pairs,seeds)):
            g=opening(self.core,self.decks,a,b,s)
            np.testing.assert_array_equal(observe(g),env.obs[i])
            self.assertEqual(g.mask(),env.mask[i].tobytes())
            self.assertEqual(g.decision_player,env.seat[i])
        pairs=jobs_for(7,900,49,paired=True)
        self.assertEqual(len({(a,b) for a,b,s,seat in pairs}),49)
        self.assertTrue(all(p[:3]==q[:3] and p[3]!=q[3] for p,q in zip(pairs[::2],pairs[1::2])))

    def test_signed_group_credit(self):
        row=make_row(np.zeros(2816,np.uint8),fallback([0,1],"test"))
        row.value=.375
        for seats, targets in [([0,0,1],(1,1,-1)),([1,0,1],(-1,1,-1))]:
            groups=[Group(s,i,[row,row]) for i,s in enumerate(seats)]
            returns(groups,0,gamma=1.,lam=1.)
            self.assertEqual(tuple(g.target for g in groups),targets)
        gs=[Group(0,0,[row]),Group(1,1,[row])]
        returns(gs,None,gamma=1.,lam=1.)
        self.assertEqual([g.target for g in gs],[0,0])

    def test_native_autoreset_keeps_both_hands_and_previous_outcome(self):
        from natural_batch import NaturalBatch
        pairs=[(0,1),(3,4),(6,2)]
        n=len(pairs);seeds=[7180+i for i in range(n)]
        env=NaturalBatch(0,n,2,pairs=pairs,seeds=seeds)
        games=[opening(self.core,self.decks,a,b,s) for (a,b),s in zip(pairs,seeds)]
        rng=np.random.default_rng(739);ends=np.zeros(n,int)
        for _ in range(1000):
            actions=np.array([int(rng.choice(legal(g))) for g in games],np.int64)
            outcomes=[g.step(int(act)) for g,act in zip(games,actions)]
            env.step(actions)
            for i,(re,done,cut) in enumerate(outcomes):
                self.assertEqual(bool(env.done[i]),done or cut)
                self.assertEqual(env.reward[i],re)
                if done or cut:
                    seeds[i]+=n;ends[i]+=1
                    games[i]=opening(self.core,self.decks,*pairs[i],seeds[i])
                self.assertEqual(games[i].mask(),env.mask[i].tobytes())
                np.testing.assert_array_equal(observe(games[i]),env.obs[i])
            if min(ends)>=2:break
        self.assertGreaterEqual(min(ends),2)
        restored=NaturalBatch(0,n,2,pairs=pairs,replay=env.state())
        self.assertEqual(restored.digest(),env.digest())

    def test_tactical_order_and_determinism(self):
        unit=lambda card,atk,hp,**kw:dict(kind="unit",card=card,atk=atk,hp=hp,can_attack=True,leader_attack=True,**kw)
        spec=dict(seed=817,turn=12,me=dict(class_id=2,pp=0,evo=0,super_evo=0,
                         board=[unit(10001110,5,5),unit(10002120,2,2)],deck=[10002120]*4,deck_unknown=0,deck_count=4),
                  opp=dict(class_id=4,hp=5,board=[unit(10001110,0,2,kw=["守护"])],deck_count=5,deck_unknown=5))
        g=self.core.live_position(json.dumps(spec))
        g.set_pov_recording(True)
        fingerprint=g.fingerprint()
        def search():
            return generate(self.core,g,observe(g),legal(g),Counter(),width=30,depth=6,cap=300,keep=40,worlds=2)
        a,b=search(),search()
        self.assertEqual([(p.actions,p.reason,p.features.tobytes()) for p in a],[(p.actions,p.reason,p.features.tobytes()) for p in b])
        self.assertTrue(any(p.actions[:2]==(17,10) and p.features[0]==1 for p in a))
        self.assertFalse(any(p.actions[0]==11 and p.features[0]==1 for p in a))
        self.assertEqual(g.fingerprint(),fingerprint)
        from exact_mode import solve
        class Flat:
            def predict(self,x):return np.zeros(len(x),np.float32)
        tally=Counter()
        exact=solve(self.core,g,observe(g),legal(g),Flat(),tally,cap=256,depth=10)
        self.assertGreater(tally["exact_leaves"],1)
        self.assertEqual(tally["exact_complete"],1)
        self.assertTrue(all(p.features[0]==1 and p.actions[:2]==(17,10) for p in exact))
        clipped=Counter()
        self.assertIsNone(solve(self.core,g,observe(g),legal(g),Flat(),clipped,cap=1,depth=10))
        self.assertEqual(clipped["exact_node_limit"],1)
        win=next(p for p in a if p.actions[:2]==(17,10))
        prior=observe(g)
        g.step(17)
        self.assertEqual(signature(observe(g),legal(g),prior),win.expected[0])

    def test_chance_uses_only_public_input(self):
        g=opening(self.core,self.decks,0,1,7142)
        public=self.core.live_view(g,g.decision_player,0,include_redraw_counts=True)
        a,b=[public_worlds(self.core,public,2) for _ in range(2)]
        self.assertEqual([x.fingerprint() for x in a],[x.fingerprint() for x in b])
        self.assertEqual(observe(a[0]).tobytes(),observe(a[1]).tobytes())
        self.assertNotEqual(a[0].fingerprint(),a[1].fingerprint())

    def test_joint_plan_probability_and_duplicate_prior(self):
        moves=torch.tensor([.2,.4,.8])
        old=torch.tensor([.1,.5,.8])
        combined=joint_sum(moves.log()-old.log(),torch.tensor([0,0,1]),2).exp()
        torch.testing.assert_close(combined,torch.tensor([1.6,1.]))
        row=make_row(np.zeros(2816,np.uint8),fallback([3,3,4],"duplicate"))
        p=torch.as_tensor(row.offset).softmax(0)
        torch.testing.assert_close(p,torch.tensor([.25,.25,.5]))

    def test_retry_memory_only_blocks_an_identically_cancelled_menu_until_action(self):
        from fusion_retry import Memory
        g=opening(self.core,self.decks,4,6,674201034)
        for action in [2,0,111,1,0,2,0,11,6,0,10,4,17,0]:g.step(action)
        memory=Memory()
        original=legal(g)
        for n in range(2):
            self.assertFalse(memory.blocked(self.core,g))
            memory.apply(self.core,g,94)
            self.assertFalse(memory.blocked(self.core,g))
            memory.apply(self.core,g,46)
        self.assertEqual(memory.blocked(self.core,g),{94})
        self.assertEqual(legal(g),original)
        memory.apply(self.core,g,0)
        self.assertFalse(memory.blocked(self.core,g))

    def test_sampled_arena_randomness_follows_physical_seats(self):
        from experiment import collect
        class Uniform:
            def distributions(self, rows):
                logits=torch.full((len(rows),max(len(r.first) for r in rows)),-1e8)
                for i,r in enumerate(rows):logits[i,:len(r.first)]=0.
                return torch.distributions.Categorical(logits=logits),torch.zeros(len(rows))
        model=Uniform()
        jobs=jobs_for(7,712723,3,paired=True)
        def play(stream_seed):
            _,games,_,_=collect([model,model],["action","action"],jobs,self.decks,True,stream_seed,{},False,max_commands=50)
            return [r["trace"] for r in games]
        traces=play(3349)
        self.assertEqual(traces[::2],traces[1::2])
        self.assertEqual(traces,play(3349))
        self.assertNotEqual(traces,play(3350))

    def test_rematerialized_joint_groups_retain_values_and_gradients(self):
        from experiment import policy_terms
        class Tiny(torch.nn.Module):
            device=torch.device("cpu")
            def __init__(self):
                super().__init__()
                self.weight=torch.nn.Parameter(torch.tensor([.2,-.8,.6]))
            def distributions(self,rows):
                cue=torch.tensor([r.value for r in rows])[:,None]
                logits=cue*self.weight[None,:]
                return torch.distributions.Categorical(logits=logits),logits.sum(1)
        actor=Tiny()
        rows=[Row(None,None,None,None,chosen=i%3,value=(i-2)/8) for i in range(9)]
        membership=torch.tensor([0,0,0,0,0,1,1,1,2])
        def check(limit):
            actor.zero_grad()
            logp,entropy,vs=policy_terms(actor,rows,direct_limit=limit,chunk_size=2)
            loss=joint_sum(logp,membership,3).square().mean()+entropy.mean()+vs[[0,5,8]].square().mean()
            loss.backward()
            return loss.detach(),actor.weight.grad.clone()
        a,b=check(20),check(1)
        torch.testing.assert_close(a,b)

    def test_secret_fusion_branches_do_not_change_plans(self):
        from fusion_retry import visible_key
        source=ROOT/"privacy-fixture.json"
        if not source.exists():
            source=ROOT.parent/"overnight_20261210/raw/fusion-constructed-v63.json"
        bank=json.loads(source.read_bytes())
        for case in bank["cases"]:
            pair=[]
            for branch in case["private_branches"]:
                from fusion_constructed import game
                g=game(self.core,bank["decks"],case["seed"])
                for act in case["common"]+branch:g.step(act)
                self.assertEqual(g.decision_player,1)
                plans=generate(self.core,g,observe(g),legal(g),Counter())
                pair.append((g.player_information(0),g.player_information(1),g.mask(),visible_key(self.core,g),
                             [(p.actions,p.expected,p.features.tobytes(),p.reason) for p in plans]))
            self.assertNotEqual(pair[0][0],pair[1][0])
            self.assertEqual(pair[0][1:],pair[1][1:])

    def test_guided_forecast_keeps_legal_root_and_reproducible_lines(self):
        from guided import propose
        class Guide:
            device=torch.device("cpu")
            def net(self,x):
                z=torch.zeros((len(x),112));z[:,0]=-1
                return z,torch.zeros(len(x))
        class Value:
            def predict(self,x):return np.zeros(len(x))
        games=[opening(self.core,self.decks,0,1,s) for s in (8932,8933,8934,8935)]
        roots=[]
        for g in games:
            for _ in range(5):
                if len(legal(g))>1:break
                g.step(legal(g)[0])
            roots.append((g,observe(g),legal(g)))
        cfg=dict(width=3,depth=6,cap=40,keep=7,worlds=2)
        p=propose(self.core,roots,Guide(),Value(),Counter(),cfg)
        q=propose(self.core,roots,Guide(),Value(),Counter(),cfg)
        for (_,_,mask),left,right in zip(roots,p,q):
            self.assertEqual(set(mask),{x.actions[0] for x in left})
            self.assertEqual([(x.actions,x.expected,x.features.tobytes()) for x in left],[(x.actions,x.expected,x.features.tobytes()) for x in right])

if __name__=="__main__": unittest.main()

