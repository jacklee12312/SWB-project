"""Same-name public attack order and perfect recall, with exact game-ending certificates."""
import argparse
from collections import Counter
import json
from pathlib import Path

from belief_endgame import BANISH,SWEEP
from history_signal_game import position,solve
from runtime import load_engine
from train import atomic_json


def run(out):
    core=load_engine();seen={};cert={}
    for hidden in (BANISH,SWEEP):
        for reverse in (False,True):
            frames=[];g,_=position(core,hidden,reverse,matching=True,trace_out=frames)
            view=json.loads(g.player_information(0))
            order=[frame["action"]["source"]["slot"] for frame in frames if (frame.get("action") or {}).get("type")=="public_attack"]
            assert order==([1,0] if reverse else [0,1])
            observed=[r for r in view["observed_events"] if r["kind"]=="attack_declared"]
            assert len(observed)==2 and observed[0]["card"]==observed[1]["card"]
            seen[(hidden,reverse)]=(view,g.observation_v6(0),g.mask(),frames,g.observation_v3(0))
            rows={}
            for a in g.legal_actions():
                g1=g.clone_game();g1.step(a)
                final={}
                for fixed in (False,True):
                    count=Counter();v,line=solve(g1,fixed,count)
                    h=g.clone_game()
                    for x in [a,*line]:
                        assert h.mask()[x];h.step(x)
                    assert h.terminated and float(h.winner==0)==v
                    final["shared_visible" if fixed else "oracle"]=dict(value=v,line=[int(a),*line],**count)
                assert final["shared_visible"]["value"]==final["oracle"]["value"]
                rows[str(a)]=final
            expected={"0":0,"1":int(hidden==BANISH),"2":int(hidden==SWEEP)}
            assert {a:r["oracle"]["value"] for a,r in rows.items()}==expected
            cert[f"{hidden}_{'rl' if reverse else 'lr'}"]=dict(public_source_slots=order,events=observed,actions=rows)
    for reverse in (False,True):
        assert seen[(BANISH,reverse)]==seen[(SWEEP,reverse)]
    left,right=seen[(SWEEP,False)],seen[(SWEEP,True)]
    audit0,z0,m0,frames0,v30=left;audit1,z1,m1,frames1,v31=right
    assert m0==m1 and frames0!=frames1
    offsets=[k for k,(a,b) in enumerate(zip(z0,z1)) if a!=b]
    atomic_json(out,dict(certificate=cert,legals_equal=m0==m1,decision_audits_equal=audit0==audit1,
        v3_equal=v30==v31,v6_equal=z0==z1,different_packed_offsets=offsets,full_player_trace_sees_order=True,
        fixed_50_50_prior=dict(optimal_with_order_if_truthful=1.,optimal_without_order=.5,
                               optimal_with_order_if_accuracy_80_pct=.8,optimal_without_order_if_accuracy_80_pct=.5),
        scope="Previously observed attacks have the same named source, damage and target. Different physical slots are public at attack time. The two opposing private removals have identical public input for a fixed signal. The strength of the signal is stipulated and is not an empirical claim about real opponents."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);run(p.parse_args().out)
