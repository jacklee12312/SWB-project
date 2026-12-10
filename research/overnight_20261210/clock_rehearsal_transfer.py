"""Re-evaluate regularized public-clock policies on independent normal full games."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from paired_progress import score_changes
from runtime import sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:17:00+08:00").timestamp()


def run_case(item):
    name,ckpt=item;dest=RAW/f"clock-rehearsal-arena-{name}.json"
    if not dest.exists():
        with dest.with_suffix(".log").open("w") as log:
            subprocess.run([sys.executable,"-B","evaluate.py","--checkpoint",str(ckpt),"--opponent","board","--device","cpu","--threads","2",
                            "--batch","56","--seeds","8","--seed","82531519","--out",str(dest)],cwd=LAB,stdout=log,
                            stderr=subprocess.STDOUT,timeout=max(1,END-time.time()),check=True)
    result=json.loads(dest.read_bytes());assert result["games"]==448 and result["checkpoint_sha256"]==sha(ckpt)
    return name,result


def main():
    result=RAW/"clock-rehearsal-results.json"
    while not result.exists() and time.time()<END-1800:time.sleep(25)
    if not result.exists():return
    bench=json.loads(result.read_bytes());parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    policies={"parent":parent}|{k:RAW/v["path"] for k,v in bench["weights"].items()}
    with ThreadPoolExecutor(max_workers=2) as pool:results=dict(pool.map(run_case,policies.items()))
    diffs={k:score_changes(results["parent"],results[k]) for k in ("masked","visible")}
    diffs["visible_minus_masked"]=score_changes(results["masked"],results["visible"])
    atomic_json(RAW/"clock-rehearsal-transfer.json",dict(changes=diffs,source={k:f"clock-rehearsal-arena-{k}.json" for k in results},
        frozen_hashes={k:r["checkpoint_sha256"] for k,r in results.items()},seed=82531519,scope="Common 448 ordinary full games per model versus fixed board. The two reported fit arms and the parent are evaluated under shared seat-swapped opportunities; intervals resample seeds within each deck pair."))


if __name__=="__main__":main()
