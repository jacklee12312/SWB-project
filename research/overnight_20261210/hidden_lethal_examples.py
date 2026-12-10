"""Trace what actually changes on an original lethal and a physically different hidden order."""
import json
from pathlib import Path
from fusion_constructed import game
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def trace(g,actor,cmds):
    state=json.loads(g.player_information(actor));rows=[]
    for action in cmds:
        if g.terminated or g.truncated or g.decision_player!=actor or not g.mask()[action]:
            rows.append(dict(action=action,legal=False));break
        info=json.loads(g.player_information(actor));before=len(info["observed_events"])
        desc=json.loads(load_engine().describe_action(g,action));g.step(action);after=json.loads(g.player_information(actor))
        events=[{k:e[k] for k in ("kind","owner","card","target_card","amount","target_zone")} for e in after["observed_events"][before:]
                if e["kind"]!="own_action"]
        rows.append(dict(action=action,legal=True,description=desc,events=events,hp=[info["opponent"]["hp"],after["opponent"]["hp"]]))
    return dict(steps=rows,terminal=bool(g.terminated or g.truncated),winner=g.winner,starting_hand=[h["card"] for h in state["self"]["hand"]],
        known_deck=state["deck_knowledge"][0])


def run():
    core=load_engine();root=core_root();fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    out=[];cards={c["card_id"]:c for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    for name in ("board","uniform"):
        bank=json.loads((RAW/f"mixed-lethal-bank-{name}.json").read_bytes())["cases"]
        for kind in ("own_draw","opp_hand"):
            file=RAW/f"hidden-lethals-{name}-{kind}.json"
            if not file.exists():continue
            result=json.loads(file.read_bytes())
            for r in result["cases"]:
                failures=[v for v in r["variants"] if not v["outcome"]["won"]]
                if not failures:continue
                s=bank[r["index"]];decks=[fixtures[s["own"]],fixtures[s["opponent"]]];actor=s["actor"]
                log=[];collected=set()
                for v in [None,*failures]:
                    ds=decks.copy()
                    if v:
                        which=v["changed_seat"];lst=ds[which]["card_ids"].copy();i,j=v["swap"];lst[i],lst[j]=lst[j],lst[i];ds[which]=dict(ds[which],card_ids=lst)
                    g=game(core,ds,s["seed"])
                    for a in s["prefix"]:assert g.mask()[a];g.step(a)
                    row=trace(g,actor,s["witness"]);log.append(dict(swap=v["swap"] if v else None,trace=row))
                    for step in row["steps"]:
                        for e in step.get("events",[]):
                            collected.update(id_ for id_ in (e["card"],e["target_card"]) if id_ in cards)
                out.append(dict(behavior=name,kind=kind,seed=s["seed"],actor=actor,prefix_length=len(s["prefix"]),worlds=log,
                    cards={str(cid):{k:v for k,v in cards[cid].items() if k in ("name_zh","name","card_name","cost","card_type")} for cid in sorted(collected)}))
    atomic_json(RAW/"hidden-lethal-examples.json",dict(binding=sha(core.__file__),cases=out))


if __name__=="__main__":run()
