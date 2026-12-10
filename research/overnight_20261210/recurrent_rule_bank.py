"""Reconstruct the complete disclosed event stream at independently labelled Reanimate opportunities."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from fusion_constructed import game
from rule_audit import walk
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def project(events,card_ids,columns):
    out=[]
    for e in events:
        if e["owner"]==0 and e["kind"]=="follower_destroyed":
            card=card_ids[e["card"]]
            out.append(columns.get(card,-1)+2)
    return out


def run():
    core=load_engine();p=RAW/"reanimate-probe-v5.npz";old=np.load(p)
    ids=old["games"];obs=old["obs"];y=old["labels"];vocab=old["vocab"]
    ds=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    bundle=json.loads((core_root()/"data/bundle.json").read_bytes());cards=[None]+bundle["cards"]
    card_ids={c["card_id"]:i for i,c in enumerate(cards) if c};columns={int(v):i for i,v in enumerate(vocab) if i}
    rule_cards=set()
    for rule in bundle["rules"]:
        if any(n.get("kind")=="reanimate" and n["amount"]==2 for n in walk(rule)):rule_cards.add(card_ids[rule["card_id"]])
    costs=np.array([-1]+[cards[int(i)]["cost"] for i in vocab[1:]])
    full={};recent={};registry={};coverage=Counter();events_per=[]
    for k,seed in enumerate(np.unique(ids)):
        rows=np.flatnonzero(ids==seed);i,j=old["decks"][rows[0]];rng=np.random.default_rng(seed)
        g=game(core,[ds[i],ds[j]],int(seed));seen=0
        while not (g.terminated or g.truncated):
            legal=g.legal_actions();ob=np.frombuffer(g.observation_v5(),np.uint8)
            def query(a):
                off=32+(a-1)*8
                return 1<=a<=9 and int(ob[off])+256*int(ob[off+1]) in rule_cards
            if any(query(a) for a in legal):
                r=rows[seen];seen+=1
                assert np.array_equal(ob,obs[r]),(int(seed),int(r),"replay mismatch")
                info=json.loads(g.player_information(g.decision_player))
                hist=info["observed_events"];all_deaths=project(hist,card_ids,columns);window=project(hist[-24:],card_ids,columns)
                full[r]=[0]+all_deaths;recent[r]=[0]+window
                deaths=Counter(el-2 for el in all_deaths if el>=2)
                # Decode a second implementation of public death counts directly from the native v5 output.
                known=Counter()
                for a,b,lo,hi in ob[2822:2886].reshape(-1,4):
                    cid=int(a)+256*int(b);count=int(lo)+256*int(hi)
                    if count and cid in columns:known[columns[cid]]+=count
                registry[r]=known
                def law(h):
                    out=np.zeros(len(vocab));best=max((costs[x] for x in h),default=-1)
                    for c,n in h.items():
                        if costs[c]==best:out[c]=n
                    if best==-1:out[0]=1
                    return out/out.sum()
                assert np.allclose(law(deaths),y[r],atol=1e-6)
                coverage["native_registry_law_matches"]+=int(np.allclose(law(known),y[r],atol=1e-6))
                coverage["native_registry_exact"]+=int(known==deaths)
                coverage["recent_window_law_differs"]+=int(not np.allclose(law(Counter(el-2 for el in window if el>=2)),y[r],atol=1e-6))
                events_per.append(len(hist))
            g.step(int(rng.choice(legal)))
        assert seen==len(rows)
        if (k+1)%100==0:print("replayed",k+1,flush=True)
    assert len(full)==len(obs) and len(recent)==len(registry)==len(obs)
    def pad(rows):
        lengths=np.asarray([len(rows[r]) for r in range(len(obs))],np.int16)
        data=np.zeros((len(rows),max(lengths)),np.int16)
        for r,seq in rows.items():data[r,:len(seq)]=seq
        return data,lengths
    a,al=pad(full);b,bl=pad(recent);counts=np.zeros(y.shape,np.int16)
    for r,h in registry.items():
        for j,n in h.items():counts[r,j]=n
    out=RAW/"recurrent-rule-bank.npz"
    np.savez_compressed(out,full=a,full_lengths=al,recent=b,recent_lengths=bl,registered=counts,costs=costs,
                        y=y,split=old["split"],games=ids,original_sha=sha(p))
    atomic_json(out.with_suffix(".json"),dict(native=sha(core.__file__),original_sha=sha(p),artifact=sha(out),games=len(np.unique(ids)),
        rows=len(ids),coverage=dict(coverage),mean_visible_events=np.mean(events_per),mean_death_tokens=float(al.mean()-1),max_death_tokens=int(al.max()-1),
        scope="Each original state, legal opportunity and complete normalized target law is independently reconstructed before extracting histories. History models receive only the observer's own publicly destroyed followers, with card identities outside the printed cost cutoff mapped to a shared symbol. The 24-event comparator truncates BEFORE filtering. Native register decoded independent of the complete event labels."))


if __name__=="__main__":run()
