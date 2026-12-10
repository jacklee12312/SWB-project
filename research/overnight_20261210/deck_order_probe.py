"""Can a public bulk banish reconstruct the old physical order of a concealed deck?"""
import argparse
import json
from pathlib import Path
from runtime import load_engine

def probe():
    core=load_engine()
    worlds=[]
    for deck in ((10001110,10002120,10001110,10002120),(10002120,10001110,10002120,10001110)):
        spec={"seed":113,"turn":15,"me":{"class_id":2,"pp":10,"max_pp":10,"turns_started":8,"hand":[10303210],"deck":deck,"deck_list":sorted(deck)},
              "opp":{"class_id":1,"turns_started":7,"deck_count":12}}
        g=core.live_position(json.dumps(spec));g.set_pov_recording(True)
        before=g.observation_v4();mask=g.mask()
        assert 1 in g.legal_actions()
        g.step(1)
        audit=json.loads(g.player_information(0))
        events=[e["card"] for e in audit["observed_events"] if e["kind"]=="card_banished"]
        worlds.append((before,mask,g.observation_v4(),audit,events))
    a,b=worlds
    return dict(same_start=a[:2]==b[:2],same_end=a[2]==b[2],same_audit=a[3]==b[3],shown_banish_order=[a[4],b[4]],size=[w[3]["self"]["deck_count"] for w in worlds])
if __name__=="__main__":
    import sys
    result=probe();print(json.dumps(result));Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n")
