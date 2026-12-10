"""Qualify the first rules-changing build separately from the frozen observation-only builds."""
import json
from pathlib import Path
import re
import subprocess
import sys

from runtime import core_root, sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def run():
    root=core_root()
    assert root.name=="rules64-runtime"
    for label,cmd in {
        "privacy":["privacy_interventions.py","--observation-version",6,"--out",RAW/"rules64-hidden.json"],
        "parity":["verify_matches.py","--games",1000,"--observation-version",6,"--out",RAW/"rules64-parity.json"],
        "fusion":["fusion_constructed.py","--out",RAW/"rules64-fusion.json"],
        "cost":["cost_horizon.py","--out",RAW/"rules64-cost.json"],
        "attack":["identical_attacker_signal.py","--out",RAW/"rules64-attack.json"],
    }.items():
        with (RAW/f"rules64-{label}.run.log").open("w",encoding="utf8") as f:
            subprocess.run([sys.executable,"-B",*map(str,cmd)],check=True,stdout=f,stderr=subprocess.STDOUT,cwd=LAB)
    before,after=[json.loads((RAW/f"barrier-{v}.json").read_bytes()) for v in ("before","after")]
    assert len(before["cases"])==len(after["cases"])==8 and before["deck_sha"]==after["deck_sha"]
    for a,b in zip(before["cases"],after["cases"]):
        assert a["actions"]==b["actions"] and a["seed"]==b["seed"]
        assert a["points"]["grant"]["after"]["charge"]==2 and b["points"]["grant"]["after"]["charge"]==1
        assert a["points"]["hit1"]["after"]["charge"]==1 and b["points"]["hit1"]["after"]==dict(hp=1,charge=0,keyword=False)
        assert a["points"]["hit2"]["after"]==dict(hp=1,charge=0,keyword=True) and b["points"]["hit2"]["after"] is None
    tests=(RAW/"rules64-all-python.log").read_text(encoding="utf8")
    rust=(RAW/"rules64-rust.log").read_text(encoding="utf8")
    assert tests.rstrip().endswith("OK")
    assert "test_initial_cards_and_tokens" in tests and "test_pack_effects.PackCardEffects" in tests
    py_pass=int(re.search(r"Ran (\d+) tests",tests).group(1))
    suites=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed",rust)
    assert suites and all(int(f)==0 for _,f in suites) and "test result: FAILED" not in rust
    sys.path.insert(0,str(root/"tests"))
    from card_effect_cases.initial_cases import cases as initial
    from card_effect_cases.set9_cases import cases as nine
    from card_effect_cases.set10_cases import cases as ten
    original=initial();packs=nine()+ten()
    coverage=dict(cards=len({r["card"] for r in original}|{r["id"] for r in packs}),
                  scenarios=len(original)+len(packs),executions=len(original)+len(packs)*3)
    assert coverage==dict(cards=156,scenarios=270,executions=732)
    read=lambda n:json.loads((RAW/(n+".json")).read_bytes())
    games=read("rules64-parity");counts=read("rules64-hidden")["counts"]
    assert games["games"]>=1000 and games["paired_observation_mask_seat_reward_mismatches"]==0
    assert len(counts)==5 and set(counts.values())=={1176} and read("rules64-fusion")["same_full_observer"]==8
    assert read("rules64-cost")["differing_actor_input_bytes"]==[1162,1163] and len(read("rules64-attack")["different_packed_offsets"])==2
    atomic_json(RAW/"rules64-validation.json",dict(complete=True,binding=sha(root/"python/swb_core.pyd"),previous_binding=before["binding"],
        python_passed=py_pass,rust_passed=sum(int(n) for n,_ in suites),coverage=coverage,constructed_games=8,hidden_pairs=1176,
        games=games["games"],decisions=games["decisions"],source_files={"rules":"engine/rules-v64/core.patch","before":"raw/barrier-before.json","after":"raw/barrier-after.json"},
        references=["https://shadowverse-wb.com/en/help/","https://gamewith.net/shadowverse-wb/69078"],
        scope="This version changes actual Barrier resolution for all cards. On each of eight unchanged Forestcraft–Swordcraft fixture paths, Lyria with printed Barrier receives another from Michelle. First damage fully consumes Barrier, second hit destroys her; this differs from the frozen training engine. No model configuration or current training run was silently migrated."))


if __name__=="__main__":run()
