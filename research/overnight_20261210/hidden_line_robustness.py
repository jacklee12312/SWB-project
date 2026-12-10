"""Test seeded lethal witnesses in normally reachable worlds with identical actor-visible prefixes."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from fusion_constructed import game
from natural_mixed_lethals import find_line
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def walk(g,actor,path):
    applied=[]
    for move in path:
        if g.terminated or g.truncated or g.decision_player!=actor or not g.mask()[move]:break
        g.step(move);applied.append(move)
    return dict(won=g.winner==actor,applied=applied,terminal=bool(g.terminated or g.truncated))


def draw_probe(g,actor):
    branch=g.clone_game()
    old=len(json.loads(branch.player_information(actor))["observed_events"])
    for _ in range(4):
        if branch.terminated or branch.truncated or not branch.mask()[0]:break
        branch.step(0)
    new=json.loads(branch.player_information(actor))["observed_events"][old:]
    return tuple(e["card"] for e in new if e["kind"]=="card_drawn" and e["owner"]==0 and e["card"] is not None)[:2]


def private_diagnostic(g,actor,kind):
    if kind=="own_draw":return draw_probe(g,actor)
    return tuple(sorted(c["card"] for c in json.loads(g.player_information(1-actor))["self"]["hand"]))


def reference(g,r):
    actor=r["actor"];raw=[];audits=[];masks=[]
    for a in [*r["prefix"],None]:
        raw.append(g.observation_v8(actor));audits.append(g.player_information(actor))
        masks.append(g.mask() if g.decision_player==actor else None)
        if a is not None:
            assert g.mask()[a]
            g.step(a)
    return raw,audits,masks


def reproduce(core,decks,r,states,audits,masks,strict):
    actor=r["actor"];g=game(core,decks,r["seed"])
    for i,a in enumerate([*r["prefix"],None]):
        if g.terminated or g.truncated:return None
        if g.observation_v8(actor)!=states[i]:return None
        if (masks[i] is None)!=(g.decision_player!=actor):return None
        if masks[i] is not None and masks[i]!=g.mask():return None
        if (strict or a is None) and g.player_information(actor)!=audits[i]:return None
        if a is not None:
            if not g.mask()[a]:return None
            g.step(a)
    return g


def run(args):
    core=load_engine();root=core_root()
    fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bank=RAW/f"mixed-lethal-bank-{args.behavior}.json";cases=json.loads(bank.read_bytes())["cases"][:args.limit]
    out=RAW/f"hidden-lethals-{args.behavior}-{args.kind}{args.suffix}.json"
    design=dict(binding=sha(core.__file__),source=sha(bank),requested=len(cases),max_proposals=args.max_proposals,target=args.target,kind=args.kind,behavior=args.behavior)
    saved=json.loads(out.read_bytes()) if out.exists() else dict(design=design,complete=False,cases=[])
    assert saved["design"]==design
    for index,r in enumerate(cases):
        if index<len(saved["cases"]):continue
        decks=[fixtures[r["own"]],fixtures[r["opponent"]]];actor=r["actor"]
        g=game(core,decks,r["seed"]);states,audits,masks=reference(g,r)
        original=walk(g.clone_game(),actor,r["witness"])
        result=dict(index=index,seed=r["seed"],actor=actor,trial=r["trial"],own=r["own"],opponent=r["opponent"],
            witness=r["witness"],original=original,original_v6_sha_same=hashlib.sha256(g.observation_v6()).hexdigest()==r["view_sha"],
            root_public_sha=hashlib.sha256(audits[-1].encode()).hexdigest(),proposals=0,equal_final=0,variants=[])
        if original["won"]:
            diag=private_diagnostic(g,actor,args.kind);seen={diag};result["diagnostic_original"]=diag
            changed=actor if args.kind=="own_draw" else 1-actor
            base=decks[changed]["card_ids"]
            pairs=[(a,b) for a in range(40) for b in range(a+1,40) if base[a]!=base[b]]
            rng=random.Random(r["seed"]*17+actor*3+changed)
            rng.shuffle(pairs)
            for i,j in pairs[:args.max_proposals]:
                result["proposals"]+=1
                alt=base.copy();alt[i],alt[j]=alt[j],alt[i]
                modified=decks.copy();modified[changed]=dict(modified[changed],card_ids=alt)
                w=reproduce(core,modified,r,states,audits,masks,False)
                if w is None:continue
                result["equal_final"]+=1
                key=private_diagnostic(w,actor,args.kind)
                if key in seen or (args.kind=="own_draw" and (not key or len(key)!=len(diag))):continue
                verified=reproduce(core,modified,r,states,audits,masks,True)
                if verified is None:continue
                assert w.fingerprint()==verified.fingerprint()
                seen.add(key)
                actual=walk(w.clone_game(),actor,r["witness"])
                variant=dict(swap=[i,j],changed_seat=changed,diagnostic=key,outcome=actual,verified_prefix_boundaries=len(states))
                if not actual["won"]:
                    line,n,cap=find_line(w,actor,4,2000,False)
                    variant["replacement"]=dict(witness=line,nodes=n,cap=cap)
                result["variants"].append(variant)
                if len(result["variants"])>=args.target:break
        saved["cases"].append(result)
        if (index+1)%4==0 or index+1==len(cases):
            saved["complete"]=len(saved["cases"])==len(cases)
            totals=Counter()
            for z in saved["cases"]:
                v=z["variants"];totals["roots"]+=1;totals["roots_with_variant"]+=bool(v)
                totals["variants"]+=len(v);totals["wins"]+=sum(q["outcome"]["won"] for q in v)
                totals["failed_roots"]+=any(not q["outcome"]["won"] for q in v)
                totals["old_witness_survives_rule_upgrade"]+=z["original"]["won"]
            saved["summary"]=dict(totals);atomic_json(out,saved)
            print(index+1,dict(totals),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--behavior",choices=("board","uniform"),required=True)
    p.add_argument("--kind",choices=("opp_hand","own_draw"),required=True);p.add_argument("--limit",type=int,default=1000)
    p.add_argument("--max-proposals",type=int,default=48);p.add_argument("--target",type=int,default=2)
    p.add_argument("--suffix",default="")
    run(p.parse_args())
