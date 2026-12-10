"""Test ordinary-game transfer of the fixed retained-clock readout against neural opponents."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from paired_progress import score_changes
from runtime import load_engine,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:18:00+08:00").timestamp()


def evaluate(job):
    model,tag,weights,opponent=job
    dest=RAW/f"clock-rehearsal-neural-{model}-{tag}.json"
    if not dest.exists():
        with dest.with_suffix(".log").open("w") as out:
            subprocess.run([sys.executable,"-B","evaluate.py","--checkpoint",str(weights),"--opponent",str(opponent),
                            "--device","cpu","--threads","2","--batch","56","--seeds","4","--seed","83373961","--out",str(dest)],
                           cwd=LAB,stdout=out,stderr=subprocess.STDOUT,timeout=max(1,END-time.time()),check=True)
    r=json.loads(dest.read_bytes())
    assert r["games"]==224 and r["checkpoint_sha256"]==sha(weights) and r["opponent_sha256"]==sha(opponent)
    return r


def run():
    source=json.loads((RAW/"clock-rehearsal-results.json").read_bytes())
    visible=RAW/source["weights"]["visible"]["path"]
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    original=LAB/json.loads((RAW/"scale-admission.json").read_bytes())["parent"]
    opponents={"Small-1M":original,"Small-10M":parent}
    weights={"parent":parent,"visible":visible}
    design=dict(registered_utc=datetime.now().astimezone().isoformat(),fixture_seeds=4,games_per_arm=224,seed=83373961,
                policies={k:sha(v) for k,v in weights.items()},opponents={k:sha(v) for k,v in opponents.items()},
                native=sha(Path(load_engine().__file__)),
                estimand="Per named frozen opponent, normal whole-game greedy seat-swapped score of fixed rehearsal visible policy minus frozen 10M parent, 28 class matchups times four independent opportunity seeds. Identical legal action protocol, chance, engine and no fusion guard. Estimate paired interval stratified by fixture; draw or truncation counts as one half. Both groups must finish.")
    path=RAW/"clock-rehearsal-frozen-design.json"
    if not path.exists():atomic_json(path,design)
    changes={};outputs={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for tag,opp in opponents.items():
            jobs=[(model,tag,w,opp) for model,w in weights.items()]
            a,b=pool.map(evaluate,jobs)
            changes[tag]=score_changes(a,b)
            outputs[tag]={job[0]:f"clock-rehearsal-neural-{job[0]}-{tag}.json" for job in jobs}
            atomic_json(RAW/"clock-rehearsal-frozen-opponents.json",dict(changes=changes,files=outputs,complete=len(changes)==len(opponents),design=path.name))


if __name__=="__main__":run()
