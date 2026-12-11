"""Replicate the selective tactical-search result on independent models and independent boards."""
from collections import Counter
import json
from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time

from summarize import paired, score

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
OUT=RAW/"independent-tactical"
END=datetime.fromisoformat("2026-12-11T08:19:00+08:00").timestamp()

def run():
    OUT.mkdir(exist_ok=True)
    weights={}
    for seed in (1901,2501):
        matches=[p for p in RAW.glob(f"swb-research-*/results/s{seed}-action/weights-0012.pt")
                 if json.loads((p.parents[2]/"contract.json").read_bytes())["mode"]=="paired_replica"]
        if len(matches)!=1:raise ValueError("Expected one verified deployment checkpoint")
        weights[seed]=matches[0]
    for label,n in (("same-weight",392),("cross-plain",196),("cross-tactical",196)):
        for seed,other in ((1901,2501),(2501,1901)):
            dest=OUT/f"s{seed}-{label}"
            path=dest/"arena.json"
            if path.exists() and json.loads(path.read_bytes())["complete"]:continue
            if time.time()>=END or (RAW/"stop-study").exists():return
            anchor=981000000+seed*1000+(0 if label=="same-weight" else 400000)
            main=weights[seed];rival=weights[seed if label=="same-weight" else other]
            cmd=[sys.executable,"-B","-u","experiment.py","eval","--mode","action" if label=="cross-plain" else "certificate",
                 "--rival-mode","action","--parent",str(main),"--rival",str(rival),"--out",str(dest),
                 "--seed",str(anchor),"--games",str(n),"--device","cpu","--threads","1","--batch","32"]
            with (OUT/(dest.name+".log")).open("a") as log:
                proc=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
                while proc.poll() is None:
                    if time.time()>=END or (RAW/"stop-study").exists():
                        proc.terminate()
                        try:proc.wait(timeout=10)
                        except subprocess.TimeoutExpired:proc.kill();proc.wait()
                        return
                    time.sleep(4)
                if proc.returncode:raise RuntimeError(f"{dest.name} exited with {proc.returncode}")
            write_summary()

def write_summary():
    from report import hierarchical
    results={}
    for label in ("same-weight","cross-plain","cross-tactical"):
        groups=[]
        attempts=wins=censored=games=0
        for file in sorted(OUT.glob(f"s*-{label}/arena.json")):
            d=json.loads(file.read_bytes())
            if not d["complete"]:continue
            groups.append(paired(d["records"]))
            attempts+=sum(r.get("tactical_turns",0) for r in d["records"])
            wins+=sum(r.get("tactical_win_same_turn",False) for r in d["records"])
            censored+=sum(r["truncated"] for r in d["records"]);games+=len(d["records"])
        if groups:results[label]=dict(**hierarchical(groups),tactical_turns=attempts,realized_wins=wins,censored=censored,games=games)
    deltas=[];changes=Counter();score_changes_without_gate=0;trace_changes_without_gate=0
    for seed in (1901,2501):
        files=[OUT/f"s{seed}-{label}/arena.json" for label in ("cross-tactical","cross-plain")]
        if not all(p.exists() for p in files):continue
        data=[json.loads(p.read_bytes()) for p in files]
        if not all(d["complete"] for d in data):continue
        obs=[{(r["a"],r["b"],r["seed"],r["seat"]):r["opening"] for r in d["records"]} for d in data]
        if obs[0]!=obs[1]:raise ValueError("Cross-opponent comparison lost its matched openings")
        ordered=[{(r["a"],r["b"],r["seed"],r["seat"]):r for r in d["records"]} for d in data]
        from paired_effects import outcome
        for key,gate in ordered[0].items():
            plain=ordered[1][key]
            changes[outcome(plain)+"_to_"+outcome(gate)]+=1
            if not gate["tactical_turns"]:
                score_changes_without_gate+=score(plain)!=score(gate)
                trace_changes_without_gate+=plain["trace"]!=gate["trace"]
        a,b=[paired(d["records"]) for d in data]
        deltas.append({k:a[k]-b[k] for k in a})
    if deltas:results["cross-paired-change"]=dict(**hierarchical(deltas),outcome_transitions=dict(changes),
        score_changes_without_gate=score_changes_without_gate,trace_changes_without_gate=trace_changes_without_gate)
    if results:(OUT/"summary.json").write_text(json.dumps(results,indent=2)+"\n")
    return results

if __name__=="__main__":run()

