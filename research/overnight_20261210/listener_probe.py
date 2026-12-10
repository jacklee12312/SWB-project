"""Matched live positions straddling the sixth experimental subject summon."""
import json
from pathlib import Path
import sys
from runtime import load_engine
core=load_engine()
worlds=[]
for count in (4,5):
    g=core.live_position(json.dumps({"turn":10,"seed":7,"me":{"class_id":3,"pp":10,"max_pp":10,"hand":[10931110],"entered":[10931110]*count},"opp":{"class_id":4,"deck_count":10}}))
    g.set_pov_recording(True);prior=g.observation_v4();g.step(1)
    unit=json.loads(core.live_view(g,0))["me"]["board"][0]
    worlds.append((prior,unit["atk"],unit["hp"]))
result={"same_observation":worlds[0][0]==worlds[1][0],"stats":[list(w[1:]) for w in worlds]}
Path(sys.argv[1]).write_text(json.dumps(result,indent=2)+"\n");print(result)
