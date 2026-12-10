"""Local evidence for admitting the v4b paired study. No allocation is made here."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime,timezone
from runtime import core_root,sha

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def check(name,argv):
    with (RAW/(name+".log")).open("w",encoding="utf8") as output:
        return subprocess.run([sys.executable,"-B",*map(str,argv)],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT).returncode==0
def main():
    core=core_root()
    gates={}
    jobs=[
        ("native-python-qualified",["-m","unittest","discover","-s",core/"tests","-p","test*.py","-v"]),
        ("training-qualified",["test_training.py"]),
        ("listener-qualified",["listener_probe.py",RAW/"listener-after.json"]),
        ("bulk-order-qualified",["deck_order_probe.py",RAW/"deck-order-post.json"]),
        ("paired-1000-qualified",["verify_matches.py","--out",RAW/"v4b-1000-games.json"]),
        ("knowledge-bounds-qualified",["verify_deck_bounds.py","--out",RAW/"deck-bounds-196.json"]),
    ]
    for label,cmd in jobs:
        gates[label]=check(label,cmd)
    after=json.loads((RAW/"listener-after.json").read_bytes())
    order=json.loads((RAW/"deck-order-post.json").read_bytes())
    gates["listener_effect_and_input"]=after=={"same_observation":False,"stats":[[2,2],[5,5]]}
    gates["concealed_batch_order"]=all(order[k] for k in ["same_start","same_end","same_audit"])
    data=dict(utc=datetime.now(timezone.utc).isoformat(),ready=all(gates.values()),checks=gates,
              binding=sha(core/"python/swb_core.pyd"),query_registry=sha(core/"data/observation_queries.json"),
              deck_knowledge=sha(core/"src/deck_knowledge.rs"),observation_intake=sha(core/"src/knowledge.rs"))
    tmp=RAW/"study-ready.part";tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(RAW/"study-ready.json")
    if not data["ready"]:raise SystemExit(1)
if __name__=="__main__":main()
