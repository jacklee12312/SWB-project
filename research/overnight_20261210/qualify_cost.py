"""Qualify v6.3 cost projections on real plays, hidden worlds and both native APIs."""
from pathlib import Path
import json
import re
import subprocess
import sys

from runtime import core_root, sha
from train import atomic_json

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"


def read(name):
    return json.loads((RAW/(name+".json")).read_bytes())


def main():
    core=core_root()
    assert core.name=="v63-runtime"
    checks={
        "all-python":["-m","unittest","discover","-s",core/"tests","-p","test*.py","-v"],
        "cost-horizon":["cost_horizon.py","--out",RAW/"cost-horizon-v63.json"],
        "cost-constructed":["cost_constructed.py","--out",RAW/"cost-constructed-v63.json"],
        "same-name":["identical_attacker_signal.py","--out",RAW/"identical-attacker-v63.json"],
        "fusion":["fusion_constructed.py","--out",RAW/"fusion-constructed-v63.json"],
        "hidden-worlds":["privacy_interventions.py","--observation-version",6,"--out",RAW/"hidden-world-v63.json"],
        "interfaces":["verify_matches.py","--observation-version",6,"--games",1000,"--out",RAW/"v63-1000-games.json"]}
    for tag,command in checks.items():
        with (RAW/("v63-"+tag+".log")).open("w",encoding="utf8") as output:
            subprocess.run([sys.executable,"-B",*map(str,command)],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
    rust=(RAW/"v63-rust-final.log").read_text(encoding="utf8")
    suites=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed",rust)
    assert suites and all(int(f)==0 for _,f in suites) and "test result: FAILED" not in rust
    py=(RAW/"v63-all-python.log").read_text(encoding="utf8")
    passed=int(re.search(r"Ran (\d+) tests",py).group(1));assert passed>=53 and py.rstrip().endswith("OK")
    new=read("cost-horizon-v63");old=read("cost-horizon-v62")
    assert old["differing_actor_input_bytes"]==[] and new["differing_actor_input_bytes"]==[1162,1163]
    assert new["identical_actor_mask_at_match"] and new["identical_opponent_all_views"]
    assert [r["final_legal"] for r in old["rows"]]==[r["final_legal"] for r in new["rows"]]
    pre=read("cost-constructed-v62")["cases"];cur=read("cost-constructed-v63")["cases"]
    assert len(pre)==len(cur)==8 and {r["mode"] for r in cur}=={"subtract","half"}
    for x,y in zip(pre,cur):
        assert x["prefix"]==y["prefix"] and x["seed"]==y["seed"] and x["after_end"]==y["after_end"]
        assert x["packed_forecast_at_zero"]==[0,0] and y["packed_forecast_at_zero"]==([2,2] if y["mode"]=="half" else [0,0])
    h=read("hidden-world-v63")["counts"];assert len(h)==5 and all(v==1176 for v in h.values())
    parity=read("v63-1000-games");assert parity["games"]>=1000 and not parity["paired_observation_mask_seat_reward_mismatches"]
    assert read("fusion-constructed-v63")["same_full_observer"]==8
    assert read("identical-attacker-v63")["different_packed_offsets"]==read("attack62-validation")["source_slot_offsets"]
    atomic_json(RAW/"cost63-validation.json",dict(complete=True,checks=list(checks),binding=sha(core/"python/swb_core.pyd"),
        rust_passed=sum(int(n) for n,_ in suites),python_passed=passed,coverage=read("attack62-validation")["coverage"],
        constructed=8,hidden_pairs=h["hidden_pairs"],games=parity["games"],decisions=parity["decisions"],
        differing_offsets=new["differing_actor_input_bytes"],scope="Static expiry of already disclosed cost effects. No future play, new triggers or unknown draws are predicted. Two projections compress ordered modifiers; the entitled audit retains their full order."))
    

if __name__=="__main__":main()
