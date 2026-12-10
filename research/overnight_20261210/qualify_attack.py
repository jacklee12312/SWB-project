"""Certify slot provenance and information-set payoffs on the same frozen native build."""
from pathlib import Path
import json
import os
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
    assert core.name=="v62-runtime"
    checks=[("all-python",["-m","unittest","discover","-s",core/"tests","-p","test*.py","-v"]),
            ("same-name",["identical_attacker_signal.py","--out",RAW/"identical-attacker-v62.json"]),
            ("different-names",["history_signal_game.py","--out",RAW/"history-signal-v62.json"]),
            ("hidden-value",["belief_endgame.py","--out",RAW/"belief-endgame-v62.json"]),
            ("fusion",["fusion_constructed.py","--out",RAW/"fusion-constructed-v62.json"]),
            ("hidden-worlds",["privacy_interventions.py","--observation-version",6,"--out",RAW/"hidden-world-v62.json"]),
            ("interfaces",["verify_matches.py","--observation-version",6,"--games",1000,"--out",RAW/"v62-1000-games.json"])]
    for tag,command in checks:
        with (RAW/("v62-"+tag+".log")).open("w",encoding="utf8") as output:
            subprocess.run([sys.executable,"-B",*map(str,command)],cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,check=True)
    rust=(RAW/"v62-rust-tests.log").read_text(encoding="utf8");py=(RAW/"v62-all-python.log").read_text(encoding="utf8")
    suites=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed",rust)
    assert suites and all(int(f)==0 for _,f in suites) and "test result: FAILED" not in rust and "error[E" not in rust
    assert py.rstrip().endswith("OK")
    passed=int(re.search(r"Ran (\d+) tests",py).group(1));assert passed>=52
    old=read("identical-attacker-v61");new=read("identical-attacker-v62")
    assert old["v6_equal"] and old["decision_audits_equal"] and old["v3_equal"]
    assert not new["v6_equal"] and not new["decision_audits_equal"] and new["v3_equal"] and new["legals_equal"]
    offsets=new["different_packed_offsets"]
    assert len(offsets)==2 and all(1408<=i<1696 and (i-1408)%12==10 for i in offsets)
    assert new["fixed_50_50_prior"]==old["fixed_50_50_prior"]
    hidden=read("hidden-world-v62")["counts"]
    assert all(n==1176 for n in hidden.values()) and len(hidden)==5
    parity=read("v62-1000-games");assert parity["games"]>=1000 and not parity["paired_observation_mask_seat_reward_mismatches"]
    fusion=read("fusion-constructed-v62");assert fusion["same_full_observer"]==fusion["paired_histories"]==8
    assert read("belief-endgame-v62")["payoffs"]=={"0":[0,0],"1":[1,0],"2":[0,1]}
    atomic_json(RAW/"attack62-validation.json",dict(complete=True,checks=[k for k,_ in checks],binding_sha=sha(core/"python/swb_core.pyd"),
        rust_passed=sum(int(n) for n,_ in suites),python_passed=passed,previous_binding=read("hand61-validation")["binding"],
        coverage=read("hand61-validation")["coverage"],source_slot_offsets=offsets,privacy_pairs=hidden["hidden_pairs"],
        games=parity["games"],decisions=parity["decisions"],fusion_pairs=fusion["paired_histories"],
        scope="Native public positions at attack declaration and paired information-set samples. Other public actions and older-than-window events require separate tests."))


if __name__=="__main__":main()
