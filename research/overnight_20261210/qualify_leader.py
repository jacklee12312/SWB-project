"""Run the complete single/batch, rights and behavior checks against the isolated v6 binary."""
import json
import os
from pathlib import Path
import subprocess
import sys

from runtime import core_root,sha
from train import atomic_json


if __name__=="__main__":
    root=Path(__file__).resolve().parent
    raw=root/"raw"
    core=core_root()
    jobs=[
        ("v6-python-tests",["-m","unittest","discover","-s",core/"tests","-p","test*.py","-v"]),
        ("v6-training-compat",["test_training.py"]),
        ("v6-repro-zoe",["zoe_protection.py","--constrained","--out",raw/"zoe-v6-constructed.json"]),
        ("v6-hidden",["privacy_interventions.py","--observation-version",6,"--out",raw/"hidden-world-interventions-v6.json"]),
        ("v6-paired-1000",["verify_matches.py","--observation-version",6,"--games",1000,"--out",raw/"v6-1000-games.json"]),
    ]
    status={}
    for label,cmd in jobs:
        with (raw/(label+".log")).open("w",encoding="utf8") as output:
            proc=subprocess.run([sys.executable,"-B",*map(str,cmd)],cwd=root,env=dict(os.environ),stdout=output,stderr=subprocess.STDOUT)
        status[label]=proc.returncode
    receipt=dict(checks=status,binding_sha256=sha(core/"python/swb_core.pyd"),complete=not any(status.values()))
    atomic_json(raw/"v6-validation.json",receipt)
    if not receipt["complete"]:
        raise SystemExit(1)
