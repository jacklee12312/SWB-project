"""Measure a frozen cross-seed match on the local GPU and pair it with the CPU arena when present."""
import json
from datetime import datetime
from pathlib import Path
import os
import subprocess
import sys
import time
from train import atomic_json,clock
from runtime import sha
from paired_progress import score_changes

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:20:30+08:00").timestamp()
SEED=70139567


def compare():
    out={}
    for tag in ("647-vs-983","983","647"):
        local=RAW/("replica-cuda-"+tag+".json")
        other=RAW/("independent-strength-"+tag+".json")
        if not local.is_file():continue
        g=json.loads(local.read_bytes())
        entry=dict(source=local.name,checkpoint=g["checkpoint_sha256"],opponent=g["opponent_sha256"],games=g["games"],score=g["score"],
                   ci=g["paired_95_interval"],seconds=g["seconds"])
        if other.is_file():
            c=json.loads(other.read_bytes())
            for k in ("checkpoint_sha256","opponent_sha256","agent_policy","seed","games","deck_names"):assert g[k]==c[k]
            entry.update(cpu=other.name,cpu_seconds=c["seconds"],gpu_minus_cpu=score_changes(c,g))
        out[tag]=entry
    if out:atomic_json(RAW/"replica-deployment.json",dict(local_gpu="RTX 3050",rows=out,design=sha(RAW/"replica-deployment-design.json")))


def main():
    parent,=RAW.glob("swb-research-*/results/study-remaining/update-0000128.pt")
    pts={seed:next(RAW.glob(f"swb-research-*/results/replica-{seed}/update-0000128.pt")) for seed in (647,983)}
    plan=dict(registered=clock(),orders=["647-vs-983","983-vs-prior1m","647-vs-prior1m"],seed=SEED,n=224,
              cpu_reference="identical policy IDs, chance/decks and seats from replica-strength-design.json",
              native=sha(RAW/"pov9-runtime/python/swb_core.pyd"),seed_weights={k:sha(v) for k,v in pts.items()},reference=sha(parent),
              protocol="Deployment crosscheck on local CUDA FP32 policy evaluation. Same v9 binary, two frozen network roles, same greedy legal selection and same 224 paired-seat games as CPU reference. Batched GPU 224, CPU cached evaluation 56. Compare actual outcomes without assuming numerical parity. Independent of paid T4. Start only after the matched current-batch PPO trial is over, finish before 08:20:30 Beijing.")
    atomic_json(RAW/"replica-deployment-design.json",plan)
    while time.time()<END-240:
        f=RAW/"current-batch-results.json"
        if f.exists() and json.loads(f.read_bytes()).get("complete"):break
        time.sleep(8)
    else:return
    for tag,pilot,enemy in (("647-vs-983",pts[647],pts[983]),("983",pts[983],parent),("647",pts[647],parent)):
        if END-time.time()<120:break
        dest=RAW/("replica-cuda-"+tag+".json")
        args=[sys.executable,"-B","evaluate.py","--checkpoint",str(pilot),"--opponent",str(enemy),"--seed",str(SEED),
              "--seeds","4","--device","cuda","--batch","224","--threads","3","--out",str(dest)]
        with dest.with_suffix(".log").open("w",encoding="utf8") as handle:
            try:
                trial=subprocess.run(args,cwd=LAB,env=dict(os.environ,SWB_CORE_ROOT=str(RAW/"pov9-runtime")),
                    stdout=handle,stderr=subprocess.STDOUT,timeout=max(1,END-time.time()))
            except subprocess.TimeoutExpired:break
        if trial.returncode:break
        compare()
    compare()


if __name__=="__main__":
    if "--collect-only" in sys.argv:compare()
    else:main()
