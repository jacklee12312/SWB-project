"""Paired frozen-opponent arena. Both assignments start with identical decks and chance seeds."""
import argparse
import collections
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from model import EntityPolicy,ModelConfig,card_features
from runtime import core_root,load_engine,Matches,sha
from train import atomic_json,clock


def load_weights(path,printed,device):
    state=torch.load(path,map_location="cpu",weights_only=False)
    spec=state["spec"]
    from policy_input import policy_class
    factory=policy_class(spec.get("deck_view","initial"),spec.get("rule_memory","none"))
    if spec.get("board_order","none")!="none":
        from ordered_board import ordered_factory
        factory=ordered_factory(factory,spec["board_order"])
    if spec.get("leader_modifiers","none")!="none":
        from leader_policy import leader_factory
        factory=leader_factory(factory,spec["leader_modifiers"])
    if spec.get("attack_target_slots","none")!="none":
        from target_slot_policy import target_slot_factory
        factory=target_slot_factory(factory,spec["attack_target_slots"])
    if spec.get("recipe_memory","none")!="none":
        from recipe_policy import recipe_factory
        bundle_path=core_root()/"data/bundle.json"
        if sha(bundle_path)!=spec["bundle"]:raise ValueError("Recipe template mapping changed")
        factory=recipe_factory(factory,spec["recipe_memory"],json.loads(bundle_path.read_bytes()))
    if spec.get("board_clock","none")!="none":
        from board_clock_policy import clock_factory
        factory=clock_factory(factory,spec["board_clock"])
    if spec.get("archetype_aux","none")!="none":
        from archetype_aux import factory as archetype_factory
        factory=archetype_factory(factory)
    if spec.get("tactical_residual")=="low_hp":
        from tactical_overlay import tactical_factory
        factory=tactical_factory(factory)
    model=factory(printed,ModelConfig(**spec["model"])).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model"])
    if spec.get("board_clock_gate")=="own_public_listener":
        from board_clock_deployment import OnlyWithClock
        model=OnlyWithClock(model,json.loads((core_root()/"data/bundle.json").read_bytes())).to(device).eval()
    return model,state["update"]


def observation_for(game,model):
    return getattr(game,f"observation_v{getattr(model,'observation_version',4)}")()

def observation_width(model):
    return {4:2816,5:2956,6:2988,7:3060,8:3172}[getattr(model,"observation_version",4)]

def tactical(model,device):
    core=load_engine()
    unit=lambda card,atk,hp,**kw:dict(card=card,atk=atk,hp=hp,**kw)
    cases=[
        ("direct lethal",{"board":[unit(10001110,4,4)]},{"hp":4,"board":[unit(10002120,1,6)]},{10}),
        ("second slot lethal",{"board":[unit(10001110,0,3),unit(10002120,5,5)]},{"hp":5},{16}),
        ("select the surviving attacker",{"board":[unit(10001110,4,4),unit(10002120,1,1)]},{"hp":4,"board":[unit(10001110,0,1,kw=["守护"])]},{17}),
        ("attack after ward falls",{"board":[unit(10001110,5,5),unit(10002120,2,2)]},{"hp":5,"board":[unit(10001110,0,2,kw=["守护"])]},{17}),
    ]
    rows=[]
    for name,me,opp,answers in cases:
        spec={"seed":51,"turn":12,"me":dict(class_id=2,pp=0,evo=0,super_evo=0,**me),"opp":dict(class_id=4,**opp)}
        game=core.scenario(json.dumps(spec));game.set_pov_recording(True)
        legal=game.legal_actions()
        # Independently solve the deterministic attack-only continuation. No hidden draws.
        def wins(g):
            if g.terminated: return g.winner==0
            if g.decision_player!=0: return False
            for a in g.legal_actions():
                if not 10<=a<40: continue
                n=g.clone_game();n.step(a)
                if wins(n): return True
            return False
        solved=set()
        for a in legal:
            if 10<=a<40:
                n=game.clone_game();n.step(a)
                if wins(n): solved.add(a)
        if not solved or not answers.issubset(solved): raise ValueError((name,answers,solved))
        ob=torch.tensor(np.frombuffer(observation_for(game,model),np.uint8).copy(),device=device)[None]
        with torch.inference_mode(): logits,_=model(ob)
        values=logits[0].cpu().numpy();best=max(legal,key=lambda a:float(values[a]))
        rows.append({"case":name,"legal":legal,"winning_first_actions":sorted(solved),"choice":best,"correct":best in solved})
    return rows


def arena(args):
    torch.set_num_threads(2)
    core=load_engine()
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes())
    printed=card_features(bundle)
    model,update=load_weights(args.checkpoint,printed,args.device)
    frozen=None
    if args.opponent not in ("random","face","board"):
        frozen,_=load_weights(Path(args.opponent),printed,args.device)
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    if any(getattr(net,"requires_attack_positions",False) for net in (model,frozen)):
        from target_slot_policy import require_attack_positions
        require_attack_positions(core)
    scenarios=[]
    for trial in range(args.seeds):
        for i in range(len(decks)):
            for j in range(i,len(decks)):
                seed=args.seed+trial*10007+i*97+j
                for target in (0,1): scenarios.append((i,j,seed,target))
    rows=[]
    from behavior_counts import BehaviorCounts
    behavior=BehaviorCounts() if args.behavior else None
    caches={}
    if getattr(args,"cache_greedy",False) and str(args.device)=="cpu":
        from frozen_cache import FrozenGreedyCache
        caches={role:FrozenGreedyCache() for role,net,temp in (
            (True,model,getattr(args,"temperature",0.)),(False,frozen,getattr(args,"opponent_temperature",0.)))
            if net is not None and temp==0}
    start=time.monotonic()
    for k in range(0,len(scenarios),args.batch):
        jobs=scenarios[k:k+args.batch];n=len(jobs)
        version=max(getattr(m,"observation_version",4) for m in (model,frozen))
        e=Matches(args.seed,n,min(n,args.threads),pairs=[(a,b) for a,b,s,t in jobs],seeds=[s for a,b,s,t in jobs],anti_loop=args.anti_loop,observation_version=version)
        target=np.array([t for a,b,s,t in jobs])
        # Separate streams prevent a slower game from shifting another game's opponent actions.
        rng=[np.random.default_rng(s+9301) for _,_,s,_ in jobs]
        temps={True:getattr(args,"temperature",0.),False:getattr(args,"opponent_temperature",0.)}
        streams={own:[np.random.default_rng(np.random.SeedSequence([s,729037 if own else 317803])) for _,_,s,_ in jobs]
                 for own in temps if temps[own]!=0}
        active=np.ones(n,bool)
        for step in range(1,2001):
            if not active.any(): break
            moves=np.argmax(e.mask,axis=1).astype(np.int64)
            whose=e.seat.copy()
            for own,net in ((True,model),(False,frozen)):
                ids=np.flatnonzero(active&((whose==target)==own))
                if not len(ids): continue
                if net is not None:
                    with torch.inference_mode():
                        if own in caches:
                            def decide(inputs,masks):
                                logits,_=net(torch.tensor(inputs,device=args.device))
                                mask=torch.tensor(masks,device=args.device).bool()
                                return logits.masked_fill(~mask,-1e9).argmax(-1).cpu().numpy()
                            moves[ids]=caches[own].action(e.obs[ids,:observation_width(net)],e.mask[ids],decide)
                            continue
                        x=torch.tensor(e.obs[ids,:observation_width(net)],device=args.device)
                        logits,_=net(x)
                        mask=torch.tensor(e.mask[ids],device=args.device).bool()
                        if temps[own]==0:
                            moves[ids]=logits.masked_fill(~mask,-1e9).argmax(-1).cpu().numpy()
                        else:
                            from action_sampling import select
                            moves[ids]=select(logits,mask,temps[own],[streams[own][i] for i in ids])
                else:
                    for i in ids:
                        legal=np.flatnonzero(e.mask[i])
                        if args.opponent=="board":
                            from scripted import board_move
                            moves[i]=board_move(e.obs[i],legal,rng[i]);continue
                        if args.opponent=="face":
                            face=[a for a in legal if 10<=a<40 and (a-10)%6==0]
                            play=[a for a in legal if 1<=a<10]
                            other=[a for a in legal if a!=0 and a not in (61,62)]
                            legal=face or play or other or legal
                        moves[i]=rng[i].choice(legal)
            if behavior:
                own=active&(whose==target)
                behavior.observe(e.mask[own],moves[own])
            e.step(moves)
            for i in np.flatnonzero(active&e.done.astype(bool)):
                a,b,seed,agent=jobs[i]
                score=.5 if e.reward[i]==0 else float((e.reward[i]>0)==(whose[i]==agent))
                rows.append(dict(deck_a=a,deck_b=b,seed=seed,agent_seat=agent,steps=step,score=score,zero_reward_end=bool(e.reward[i]==0)))
                active[i]=False
        if active.any(): raise RuntimeError("Evaluation failed to finish at 2000 decisions")
    pairs=collections.defaultdict(list)
    matrix=collections.defaultdict(list)
    for row in rows:
        a,b=row["deck_a"],row["deck_b"]
        pairs[a,b,row["seed"]].append(row["score"])
        own,opp=(a,b) if row["agent_seat"]==0 else (b,a)
        matrix[own,opp].append(row["score"])
    values=np.array([np.mean(v) for v in pairs.values()])
    if not all(len(v)==2 for v in pairs.values()): raise RuntimeError("Unpaired results")
    # Resample matched pairs within deck strata; for one trial report point estimates only.
    ci=None
    if args.seeds>=2:
        strata=np.array([[np.mean(pairs[i,j,args.seed+t*10007+i*97+j]) for t in range(args.seeds)] for i in range(7) for j in range(i,7)])
        gen=np.random.default_rng(908)
        samples=[]
        for _ in range(2000):
            indexes=gen.integers(0,args.seeds,size=strata.shape)
            samples.append(np.take_along_axis(strata,indexes,axis=1).mean())
        ci=np.quantile(samples,[.025,.975]).tolist()
    result={"utc":clock(),"update":update,"checkpoint_sha256":sha(args.checkpoint),"opponent":args.opponent,
            "torch":torch.__version__,"device":str(args.device),"agent_policy":"greedy legal argmax",
            "opponent_sha256":sha(args.opponent) if frozen is not None else (sha(Path(__file__).with_name("scripted.py")) if args.opponent=="board" else None),
            "seed":args.seed,"paired_scenarios":len(pairs),"games":len(rows),"score":float(values.mean()),"paired_95_interval":ci,
            "wins":sum(r["score"]==1 for r in rows),"draws_or_truncations":sum(r["zero_reward_end"] for r in rows),
            "losses":sum(r["score"]==0 for r in rows),"seconds":time.monotonic()-start,
            "deck_names":[d["name"] for d in decks],"matrix":[[float(np.mean(matrix[i,j])) for j in range(7)] for i in range(7)],
            "tactical":tactical(model,args.device),"cases":rows,"anti_loop":args.anti_loop}
    if temps[True] or temps[False]:
        result.update(agent_policy=("greedy legal argmax" if not temps[True] else "seeded legal categorical"),
                      agent_temperature=temps[True],opponent_temperature=temps[False],tactical_policy="greedy legal argmax",
                      action_rng="Independent per model role and scenario seed. Mirrored seats share the corresponding role stream; singleton legal masks consume no RNG.")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    if caches:result["exact_cpu_cache"]={str(role):dict(hits=c.hits,misses=c.misses,capacity=c.capacity) for role,c in caches.items()}
    if behavior:result['behavior']=dict(behavior.counts)
    atomic_json(args.out,result)
    print(result["games"],result["wins"],result["losses"],result["draws_or_truncations"],result["score"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True,type=Path);p.add_argument("--opponent",default="face")
    p.add_argument("--threads",type=int,default=4);p.add_argument("--batch",type=int,default=56)
    p.add_argument("--seeds",type=int,default=2);p.add_argument("--seed",type=int,default=8083901)
    p.add_argument("--device",default="cuda");p.add_argument("--out",required=True,type=Path)
    p.add_argument("--behavior",action="store_true")
    p.add_argument("--cache-greedy",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--temperature",type=float,default=0.)
    p.add_argument("--opponent-temperature",type=float,default=0.)
    p.add_argument("--anti-loop",action="store_true");arena(p.parse_args())
