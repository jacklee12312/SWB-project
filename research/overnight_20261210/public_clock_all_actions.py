"""Enumerate all legal four-command plans at the public clock ambiguity, including END."""
from collections import defaultdict
import json
from pathlib import Path

from public_clock_decision import build
from runtime import load_engine,sha
from topdeck_information_game import Tree
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    core=load_engine();rows=[]
    for order in (True,False):
        for seed in range(738500,738570):
            matched=build(core,seed,order,spend=True)
            if matched:break
        assert matched
        roots,setup=matched
        roots_info=[json.loads(w.player_information(0)) for w in roots]
        assert all(v["self"]["pp"]==1 and w.observation_v8()[6]==1 for w,v in zip(roots,roots_info))
        descriptions={i:json.loads(core.describe_action(roots[0],i)) for i in roots[0].legal_actions()}
        assert descriptions=={i:json.loads(core.describe_action(roots[1],i)) for i in roots[1].legal_actions()}
        worlds=[(w.diagnostic_future_chance_clone(t),1) for w in roots for t in range(982031,982095)]
        data={}
        for encoding in ("v7","v8"):
            groups=defaultdict(list);tree=Tree(0,include_end=True,encoding=encoding)
            for w,n in worlds:groups[(tree.observation(w),w.mask())].append((w,n))
            assert len(groups)==(1 if encoding=="v7" else 2)
            values=[]
            for group in groups.values():
                value,actions=tree.solve(group,4,all_roots=True)
                values.append(dict(mass=len(group),best=value,action_wins=actions))
            data[encoding]=dict(groups=values,transitions=tree.nodes,winning_weight=sum(v["best"] for v in values),
                                weighted_probability=sum(v["best"] for v in values)/len(worlds))
            print(order,encoding,data[encoding]["weighted_probability"],tree.nodes,flush=True)
        rows.append(dict(ward_first=order,setup=setup,legal_descriptions=descriptions,results=data))
    v={enc:sum(r["results"][enc]["weighted_probability"] for r in rows)/2 for enc in ("v7","v8")}
    atomic_json(RAW/"public-clock-all-actions.json",dict(binding=sha(core.__file__),cases=rows,
        future_tapes_per_board_order=64,horizon=4,mean=v,value_of_published_clock=v["v8"]-v["v7"],
        scope="After three legal 3-PP draws the owner has one PP. Enumerate every legal own command including END, stop at loss, handoff or four commands; count a native win before handoff. From the shared root onwards, each policy retains its successive observations, masks and chosen actions. The initial v7 policy cannot consult earlier truncated history. v8 sees the public clock. Probabilities are exact on the finite study prior, with two stages, two ward placements and identical 64 future chance tapes in each cell. Full-game scores against a legal immediate-finishing opponent for two explicit plans are reported separately."))


if __name__=="__main__":run()
