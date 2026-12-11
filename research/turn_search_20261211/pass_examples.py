"""Decode prematurely ended, naturally dealt lines using only the deciding player's public card view."""
import json
from pathlib import Path
from experiment import opening,save_json
from runtime import load_engine,core_root
from turn_search import legal,observe
ROOT=Path(__file__).resolve().parent
def run():
    raw=ROOT/"raw"
    bank=json.loads((raw/"natural-exact-800.json").read_bytes())
    diagnosed=json.loads((raw/"natural-plan-diagnosis.json").read_bytes())
    source={(r["seed"],r["turn"]):r for r in bank["rows"]}
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    cards={r["card_id"]:r for r in json.loads((core_root()/"data/bundle.json").read_bytes())["cards"]}
    core=load_engine();cases=[]
    for r in diagnosed["records"]:
        if not any(s["action"]==0 and s["actor"]!=0 for s in r["committed"]):continue
        q=source[r["seed"],r["turn"]]
        g=opening(core,decks,q["a"],q["b"],q["seed"])
        for action in q["prefix"]:g.step(action)
        line=[]
        for s in r["committed"]:
            a,b=s["action"],s["actor"]
            assert a in legal(g) and b in legal(g)
            chosen=json.loads(core.describe_action(g,a));base=json.loads(core.describe_action(g,b))
            for d in (chosen,base):
                cid=d.get("card");c=cards.get(cid,{})
                d["name"]=c.get("name") or c.get("card_name")
            line.append(dict(actual=chosen,actor=base,pp=int(observe(g)[6])))
            g.step(a)
        cases.append(dict(seed=q["seed"],turn=q["turn"],deck_pair=[q["a"],q["b"]],line=line))
    save_json(raw/"pass-examples.json",dict(cases=cases))
    for c in cases:
        if any(v["actual"]["type"]=="use_extra_pp" for v in c["line"]):print(c)
if __name__=="__main__":run()

