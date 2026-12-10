"""Matched-experience direct comparison of the existing Tiny and Small training trajectories."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from runtime import load_engine,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
END=datetime.fromisoformat("2026-12-10T08:18:00+08:00").timestamp()
ADMIT=datetime.fromisoformat("2026-12-10T07:55:00+08:00").timestamp()


def evaluate(job):
    level,cp,tiny,temp=job;mode="greedy" if temp=="0" else "sampled"
    dest=RAW/f"matched-scale-{level}-{mode}.json"
    if not dest.exists():
        with dest.with_suffix(".log").open("w") as out:
            subprocess.run([sys.executable,"-B","evaluate.py","--checkpoint",str(cp),"--opponent",str(tiny),"--device","cpu",
                    "--threads","1","--batch","56","--seeds","4","--seed","87914213","--temperature",temp,
                    "--opponent-temperature",temp,"--out",str(dest)],cwd=LAB,stdout=out,stderr=subprocess.STDOUT,
                    timeout=max(1,END-time.time()),check=True)
    r=json.loads(dest.read_bytes());assert r["games"]==224 and r["checkpoint_sha256"]==sha(cp) and r["opponent_sha256"]==sha(tiny)
    return mode,dict(file=dest.name,score=r["score"],ci=r["paired_95_interval"],games=r["games"],zero_reward=r["draws_or_truncations"],checkpoint=r["checkpoint_sha256"],opponent=r["opponent_sha256"])


def run():
    base,=RAW.glob("swb-research-*/results/scale-learn/update-0000736.pt")
    one=LAB/json.loads((RAW/"scale-admission.json").read_bytes())["parent"]
    pairs={"1M":(one,RAW/"tiny-1m-local/update-0001024.pt"),"6M":(base,RAW/"tiny-extended/update-0005888.pt"),
           "8M":(base.parent/"update-0000992.pt",RAW/"tiny-extended/update-0007936.pt")}
    design=dict(utc=datetime.now(timezone.utc).isoformat(),native=sha(load_engine().__file__),eligibility="1M and 6M frozen now; 8M only if both precise checkpoints exist by 07:55 Beijing.",
        pairs={k:[str(a.relative_to(LAB)),str(b.relative_to(LAB))] for k,(a,b) in pairs.items()},
        protocol="Each Small vs each contemporaneous Tiny at exactly equal total environment decisions. Four common seeds per unordered deck pairing, both seat assignments on fixed newest native, greedy and categorical(T=1). Caller is always Small. Draw or truncation half. Within-matchup paired chance intervals are conditional on this one trajectory per configuration. Architectures, optimizer batches, earlier engines, history and precision may differ. This tests deployed configurations, not a size-only causal effect.")
    plan=RAW/"matched-scale-design.json"
    if not plan.exists():atomic_json(plan,design)
    results={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        for label,(small,tiny) in pairs.items():
            while not tiny.exists() and time.time()<ADMIT:time.sleep(25)
            if not small.exists() or not tiny.exists() or time.time()>=ADMIT:break
            sa=json.loads((small.parent/"run.json").read_bytes())["spec"];ta=json.loads((tiny.parent/"run.json").read_bytes())["spec"]
            exposure=lambda p,s:int(p.stem[7:])*s["envs"]*s["horizon"]
            steps=exposure(small,sa);assert steps==exposure(tiny,ta)
            evaluated=dict(pool.map(evaluate,[(label,small,tiny,t) for t in ("0","1")]))
            results[label]=dict(decisions_each=steps,plans=evaluated)
            atomic_json(RAW/"matched-scale-results.json",dict(native=design["native"],results=results,scope=design["protocol"],design=plan.name))


if __name__=="__main__":run()
