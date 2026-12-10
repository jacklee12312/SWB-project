"""Which fixture cards and generated identities actually enter player decisions on frozen traces?"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from barrier_exposure import digest
from natural_tactics import normal
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
KINDS={2:"play",3:"attack",4:"evolve",5:"activate",6:"special_play",7:"super_evolve",12:"begin_fusion"}


class Census:
    def __init__(self):
        self.counts=defaultdict(Counter);self.games=defaultdict(lambda:defaultdict(set));self.opportunities=defaultdict(set)
        self.d=0

    def add(self,view,legal,chosen,game,actor):
        self.d+=1
        hand=view[32:104].reshape(9,8);board=view[104:224].reshape(10,12)
        def ids(a):return a[:,0].astype(np.int32)+256*a[:,1].astype(np.int32)
        h=ids(hand);b=ids(board);refs=np.concatenate(([0,0,0],h,b))
        for label,names in (("hand",h),("public_board",b)):
            for cid in set(names)-{0}:self.games[int(cid)][label].add(game)
        f=view[1808:2704].reshape(112,8)
        options={(int(f[a,0]),int(refs[f[a,1]])) for a in legal if int(f[a,0]) in KINDS}
        turn=int(view[21])+int(view[22])
        for (kind,cid) in options:
            assert cid
            self.counts[cid]["eligible_decisions_"+KINDS[kind]]+=1
            self.games[cid]["eligible_"+KINDS[kind]].add(game)
            self.opportunities[cid].add((game,actor,turn,KINDS[kind]))
        kind,ref=int(f[chosen,0]),int(f[chosen,1])
        if kind in KINDS:
            cid=int(refs[ref]);assert cid
            tag="chosen_"+KINDS[kind];self.counts[cid][tag]+=1;self.games[cid][tag].add(game)

    def finish(self,by):
        return {str(by[idx]):dict(counts=dict(self.counts[idx]),games={k:len(v) for k,v in self.games[idx].items()},
                    distinct_game_seat_turn_action_kinds=len(self.opportunities[idx])) for idx in sorted(self.games)}


def run(kind,out):
    core=load_engine();root=core_root();decks=json.loads((root/"data/decks/fixtures.json").read_bytes())
    by=[0]+[r["card_id"] for r in json.loads((root/"data/bundle.json").read_bytes())["cards"]]
    c=Census()
    if kind=="small4m":
        path=RAW/"hand-exposure-small4m.npz"
        with np.load(path) as d:
            acts=d["actions"];trials=int(d["trials"]);seed=int(d["seed"]);expected=str(d["legal_actors_terminals_rewards_sha256"])
        pairs=[(i,j) for i in range(7) for j in range(7)];env=Matches(seed,49,3,pairs=pairs,observation_version=6)
        completed=np.zeros(49,int);checksum=hashlib.sha256()
        for moves in acts:
            checksum.update(env.mask.tobytes());checksum.update(env.seat.tobytes())
            for i in np.flatnonzero(completed<trials):
                c.add(env.obs[i],np.flatnonzero(env.mask[i]),moves[i],(int(i),int(completed[i])),int(env.seat[i]))
            env.step(moves.astype(np.int64));checksum.update(env.done.tobytes());checksum.update(env.reward.tobytes());completed+=env.done
        assert checksum.hexdigest()==expected and np.all(completed>=trials)
        n=49*trials;checks="Full archived signature of every seat, legal mask, end flag and reward"
    else:
        path=RAW/f"barrier-rules64-{kind}.npz"
        with np.load(path) as d:
            games=d["cases"];steps=d["steps"];assert str(d["binding"])==sha(core.__file__)
        k=0
        for game,r in enumerate(games):
            g=normal(core,decks,int(r["own"]),int(r["opp"]),int(r["seed"]))
            for step in range(int(r["length"])):
                sample=steps[k];k+=1;v=g.observation_v6()
                assert game==sample["case"] and step==sample["index"] and g.decision_player==sample["actor"] and digest(g.mask())==sample["mask"]
                move=int(sample["action"]);c.add(np.frombuffer(v,np.uint8),g.legal_actions(),move,game,g.decision_player)
                actor=g.decision_player;reward,term,cut=g.step(move)
                if step+1==r["length"]:
                    score=.5 if reward==0 else float((reward>0)==(actor==0))
                    assert (term or cut) and cut==r["cut"] and score==r["score"]
                else:assert not term and not cut
        assert k==len(steps);n=len(games);checks="Every archived masked decision, actor, command index, final score and truncation"
    atomic_json(out,dict(behavior=kind,games=n,commands=c.d,cards=c.finish(by),source=path.name,source_sha=sha(path),binding=sha(core.__file__),
        verification=checks,scope="Owner's hand is read only on their own decision. Public boards include both sides. Source eligibility uses documented entity references on raw native legal candidates. Choosing a play, attack, fusion or evolution is evidence of contact, not proof that its printed abilities are correct."))


def combine(out):
    audit=json.loads((RAW/"rule-audit.json").read_bytes());carddefs={r["id"]:r for r in audit["cards"]};root=core_root()
    allcards={c["card_id"]:c["name"] for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    parts={k:json.loads((RAW/f"card-contact-{k}.json").read_bytes()) for k in ("uniform","board","small4m")}
    all_ids=set(carddefs)
    for x in parts.values():all_ids.update(map(int,x["cards"]))
    rows={}
    for cid in sorted(all_ids):
        static=carddefs.get(cid,{});rows[cid]=dict(name=allcards[cid],scope=("initial" if static.get("initial") else "explicit" if static else "dynamic"),
            sections=static.get("sections",[]),history_reads=static.get("rule_history_reads",[]),amount_sources=static.get("amount_sources",[]),
            behavior={k:x["cards"].get(str(cid),{}) for k,x in parts.items()})
    summary={}
    for scope in ("initial","explicit","dynamic"):
        subset={cid:r for cid,r in rows.items() if r["scope"]==scope}
        summary[scope]={"cards":len(subset)}
        for behavior in (*parts.keys(),"any"):
            def count(field):
                if field=="seen":return sum(any(r["behavior"][k] for k in parts if behavior=="any" or k==behavior) for r in subset.values())
                return sum(any(r["behavior"][k].get("games",{}).get(field,0)>0 for k in parts if behavior=="any" or k==behavior) for r in subset.values())
            summary[scope][behavior]={k:count(k) for k in ("seen","hand","public_board","eligible_play","chosen_play","chosen_special_play","chosen_evolve","chosen_super_evolve","chosen_begin_fusion")}
    atomic_json(out,dict(summary=summary,cards=rows,trace={k:{f:v[f] for f in ("games","commands","source_sha","binding")} for k,v in parts.items()},
        source="rule-audit.json",scope="Initial card identity coverage derives from the current fixture deck lists. Explicit means an additional literal reachable reference. Dynamic means observed outside that closure. Variants of a card are one identity here; passive, fanfare and condition correctness require dedicated scenario tests."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("kind",choices=("uniform","board","small4m","combine"));p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.kind=="combine":combine(a.out)
    else:run(a.kind,a.out)
