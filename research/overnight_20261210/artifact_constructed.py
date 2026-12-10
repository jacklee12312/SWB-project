"""Replay a complete staged Artifact recipe from normal shuffled lists, with both native adapters."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from artifact_stages import ALPHA,BETA,GAMMA,OMEGA,STRIKER
from fusion_information import actions
from fusion_constructed import game
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

ISAAC=10471130
ONE=(90071130,90071140)
THREE=(90071150,90071160,90074150)
ONE_PRODUCERS=(10771310,10874120,10772110)
THREE_PRODUCER=10872120
DRAGON_BODIES=(10403120,10741110,10644120,10304120,10444120,10444110,10644110)
FILLERS=(10673110,10304120,10574120,10573310,10773110,10774120,10874110,10674110,10774110,10072210)


def fixtures(third):
    root=core_root()
    all_decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    mine=dict(next(d for d in all_decks if "portal_myuu" in d["name"]))
    mine["card_ids"]=list(mine["card_ids"])
    if third:mine["card_ids"][mine["card_ids"].index(10673110)]=ISAAC
    assert len(mine["card_ids"])==40 and max(Counter(mine["card_ids"]).values())<=3
    return [mine,next(d for d in all_decks if d["class_id"]==4)]


def attempt(core,decks,seed,third):
    g=game(core,decks,seed)
    prefix=[];fusions=[];queue=[];requested=None;single_done=False
    def choose(aa,pred):return next((a for a,d in aa if pred(d)),None)
    for t in range(380):
        if g.terminated or g.truncated:return None
        actor=g.decision_player
        view=json.loads(g.player_information(actor));own=view["self"];enemy=view["opponent"]
        hand=[c["card"] for c in own["hand"]]
        aa=actions(core,g);selected=None
        def play(ids):
            for card in ids:
                a=choose(aa,lambda d:d["type"]=="play" and d["card"]==card)
                if a is not None:return a
        if t<2:selected=45
        elif queue:
            want=queue.pop(0)
            if want=="confirm":
                selected=choose(aa,lambda d:(d.get("option") or {}).get("option_id")=="fusion:confirm")
            else:
                selected=choose(aa,lambda d:((d.get("option") or {}).get("target") or {}).get("slot")==want)
            assert selected is not None,(want,queue,aa)
        elif not g.mask()[0]:
            selected=aa[0][0]
        elif actor==1:
            # No face attacks. Clear the laboratory player's board, prioritizing Isaac's Last Words.
            hits=[(a,d) for a,d in aa if d["type"]=="attack" and d["target"]["zone"]=="board"]
            hits.sort(key=lambda z:(z[1]["target"]["card"]!=ISAAC,-enemy["board"][z[1]["target"]["slot"]].get("attack",0)))
            if hits:selected=hits[0][0]
            elif len(own["board"])<3:selected=play(DRAGON_BODIES)
        else:
            one=[i for i,c in enumerate(hand) if c in ONE]
            three=[i for i,c in enumerate(hand) if c in THREE]
            source=None;slots=[]
            if ALPHA in hand and ((third and BETA in hand and GAMMA in hand) or (not third and GAMMA in hand)):
                source=ALPHA;slots=[hand.index(c) for c in ((BETA,GAMMA) if third else (GAMMA,))]
            elif STRIKER in hand:
                if ALPHA not in hand and one:source=STRIKER;slots=one[:1]
                elif ALPHA in hand and GAMMA not in hand and three:source=STRIKER;slots=three[:1]
                elif third and ALPHA in hand and BETA not in hand and len(one)>=2:source=STRIKER;slots=one[:2]
            if source is not None:
                selected=choose(aa,lambda d:d["type"]=="begin_fusion" and d["card"]==source)
                if selected is not None:
                    requested=dict(source=source,source_slot=hand.index(source),materials=[hand[i] for i in slots],before=len(prefix))
                    queue=[*slots,"confirm"]
            if selected is None:
                selected=play([ISAAC])
            if selected is None:
                hits=[(a,d) for a,d in aa if d["type"]=="attack" and d["target"]["zone"]=="board"]
                hits.sort(key=lambda z:(z[1]["attacker"]!=ISAAC,-enemy["board"][z[1]["target"]["slot"]].get("attack",0)))
                if hits:selected=hits[0][0]
            if selected is None and GAMMA not in hand and not three:selected=play([THREE_PRODUCER])
            desired_ones=0 if ALPHA in hand else 1
            if third and BETA not in hand:desired_ones+=2
            if selected is None and len(one)<desired_ones:selected=play(ONE_PRODUCERS)
            if selected is None and len(hand)>=6:
                selected=play([*FILLERS,*(ONE_PRODUCERS if len(one)>=desired_ones+1 else [])])
                if selected is None and len(one)>desired_ones:
                    selected=play([hand[one[-1]]])
        if selected is None:selected=0
        assert g.mask()[selected]
        desc=dict(aa)[selected];prefix.append(int(selected));g.step(selected)
        if requested is not None and (desc.get("option") or {}).get("option_id")=="fusion:confirm":
            info=json.loads(g.player_information(0));last=[e for e in info["observed_events"] if e["kind"]=="card_fused"][-1]
            result=last["target_card"] if last["target_card"] else last["card"]
            requested.update(after=len(prefix),result=result);fusions.append(requested);requested=None
            if fusions[-1]["source"]==ALPHA:
                return dict(seed=seed,actions=prefix,fusions=fusions,final_form=result,turn=info["self"]["turns_started"])
    return None


def replay(core,decks,row):
    g=game(core,decks,row["seed"])
    env=Matches(0,1,1,pairs=[(0,1)],seeds=[row["seed"]],observation_version=6,deck_definitions=decks)
    for a in row["actions"]:
        assert g.decision_player==env.seat[0] and g.mask()==env.mask[0].tobytes() and g.observation_v6()==env.obs[0].tobytes()
        assert g.mask()[a];r,done,cut=g.step(a);env.step(np.array([a],np.int64))
        assert (done or cut)==bool(env.done[0]) and r==env.reward[0]
    assert g.observation_v6()==env.obs[0].tobytes()
    v=json.loads(g.player_information(0))
    forms=[c["card"] for c in v["self"]["hand"] if c["card"] in (ALPHA,OMEGA)]
    assert len(forms)==1
    return forms[0]


def run(out,third,count,reuse):
    core=load_engine();decks=fixtures(third);rows=[]
    if reuse:
        prev=json.loads(reuse.read_bytes());assert prev["decks"]==decks
        for r in prev["cases"]:
            form=replay(core,decks,r)
            rows.append(dict(seed=r["seed"],actions=r["actions"],earlier_form=r["final_form"],final_form=form))
    else:
        for seed in range(8711000,8711800):
            row=attempt(core,decks,seed,third)
            if row is not None:
                assert replay(core,decks,row)==row["final_form"]
                rows.append(row);print(seed,row["turn"],len(row["actions"]),row["final_form"],flush=True)
                if len(rows)==count:break
    assert len(rows)==count
    atomic_json(out, dict(binding=sha(core.__file__),decks=decks,third_isaac=third,cases=rows,
        expected_final_form=OMEGA if third else ALPHA,both_entry_points=True,
        scope="Legal normal resets, fixed cooperative Dragoncraft opponent, never attacks face. Full seeded command prefixes, matched Game and BatchEnv. One extra Isaac replaces one 10673110 only in the three-ingredient control deck. Existence proof conditional on the constructed policies, not prevalence."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--third",action="store_true");p.add_argument("--count",type=int,default=6);p.add_argument("--reuse",type=Path)
    a=p.parse_args();run(a.out,a.third,a.count,a.reuse)
