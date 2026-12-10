"""Check public-history compression in held-out Reanimate decisions under two window conventions."""
from collections import Counter, deque
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen
import numpy as np
from fusion_constructed import game
from recurrent_rule_bank import project,walk
from runtime import core_root,load_engine,sha
from train import atomic_json,clock

RAW=Path(__file__).resolve().parent/"raw"


def source_receipt():
    uri="https://shadowverse-wb.com/web/System/helpList"
    req=Request(uri,headers={"Lang":"en","User-Agent":"Mozilla/5.0"})
    with urlopen(req,timeout=20) as r:data=json.load(r)["data"]["help_list"]
    battle=next(c["topics"] for c in data if c["name"]=="Battle")
    topics={t["topic"]:t["description"] for t in battle}
    checks={"Battle Log":["60 actions","Played","Destroyed","Stats","both your own and your opponent"],
            "Training Mode":["Players can see each other's hands","Reveal your opponent's redraw screen"]}
    for name,strings in checks.items():
        for string in strings:assert string in topics[name],(name,string)
    return dict(public_page="https://shadowverse-wb.com/en/help/",public_data_url=uri,language="en",retrieved=clock(),
        english_topic_sha256={k:hashlib.sha256(topics[k].encode()).hexdigest() for k in checks},
        checked_meaning=["Visual log is capped at 60 actions.","Played and destroyed cards can be looked up for both sides.","Stats exposes information used by certain ability conditions for both sides.","Training Mode provides specific hand/redraw disclosure options. Ordinary redraw timing and burned-card identity require independent confirmation."])


def run():
    receipt=source_receipt();atomic_json(RAW/"official-history-contract.json",receipt)
    root=core_root();core=load_engine()
    prior=json.loads((RAW/"recurrent-rule-bank.json").read_bytes())
    assert sha(core.__file__)==prior["native"]
    p=RAW/"reanimate-probe-v5.npz";old=np.load(p);a=np.load(RAW/"recurrent-rule-bank.npz")
    rows=np.flatnonzero(old["split"]==2);seeds=np.unique(old["games"][rows])
    decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((root/"data/bundle.json").read_bytes());cards=[None]+bundle["cards"]
    ids={c["card_id"]:i for i,c in enumerate(cards) if c};vocab=old["vocab"]
    columns={int(v):i for i,v in enumerate(vocab) if i}
    candidates={ids[r["card_id"]] for r in bundle["rules"] if any(n.get("kind")=="reanimate" and n["amount"]==2 for n in walk(r))}
    costs=a["costs"]
    def law(events):
        hist=Counter(t-2 for t in project(events,ids,columns) if t>=2)
        out=np.zeros(len(vocab));best=max((costs[k] for k in hist),default=-1)
        for v,n in hist.items():
            if costs[v]==best:out[v]=n
        if best<0:out[0]=1
        return out/out.sum()
    output=[];live_commands=0
    for seed in seeds:
        rr=rows[old["games"][rows]==seed];i,j=old["decks"][rr[0]];rng=np.random.default_rng(seed)
        g=game(core,[decks[i],decks[j]],int(seed));seen=0
        lengths=[deque(maxlen=61),deque(maxlen=61)]
        while not (g.terminated or g.truncated):
            player=g.decision_player;legal=g.legal_actions();obs=np.frombuffer(g.observation_v5(),np.uint8)
            streams=[json.loads(g.player_information(side))["observed_events"] for side in (0,1)]
            for side in (0,1):lengths[side].append(len(streams[side]))
            def is_query(act):
                if not 1<=act<=9:return False
                pos=32+(act-1)*8
                return int(obs[pos])+256*int(obs[pos+1]) in candidates
            if any(map(is_query,legal)):
                r=rr[seen];seen+=1;assert np.array_equal(obs,old["obs"][r])
                events=streams[player];y=old["labels"][r]
                by_command=events if len(lengths[player])<61 else events[lengths[player][0]:]
                windows={**{str(w)+"_events":events[-w:] for w in (24,60,128,256)},
                         "60_engine_commands":by_command,"entire_disclosed_history":events}
                err={name:float(np.abs(law(ev)-y).sum()/2) for name,ev in windows.items()}
                assert err["entire_disclosed_history"]<1e-6
                output.append(dict(seed=int(seed),row=int(r),visible_events=len(events),visible_in_last_60_commands=len(by_command),tv=err))
            g.step(int(rng.choice(legal)));live_commands+=1
        assert seen==len(rr)
    assert len(output)==len(rows)==1735
    results={}
    for k in output[0]["tv"]:
        x=np.array([r["tv"][k] for r in output])
        results[k]=dict(wrong=int(sum(x>1e-6)),total=len(x),mean_total_variation=x.mean(),max_total_variation=x.max())
    atomic_json(RAW/"official-history-window.json",dict(official_topic_hashes=receipt["english_topic_sha256"],native=prior["native"],source=sha(p),
        games=len(seeds),replayed_engine_commands=live_commands,heldout_opportunities=len(output),results=results,cases=output,
        scope="Visual Battle Log actions, engine commands, and individual emitted events have no verified one-to-one mapping. The two compression conventions are counterfactual comparators. Full visible history is justified by player recall and the Played/Destroyed/Stats views. No inference about unseen enemy cards."))
    print(len(seeds),len(output),results,flush=True)


if __name__=="__main__":run()
