"""Run acceptance on one immutable fusion candidate and verify its archived rule witnesses."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from runtime import core_root,sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def run(version,tag=None):
    core=core_root();tag=tag or {6:"rules65",7:"pov7",8:"pov8"}[version]
    assert tag in ("rules65","pov7","pov8","oracle81","live82","pov9","pov91")
    assert core.name==tag+"-runtime"
    binding=core/"python/swb_core.pyd"
    for _ in range(480):
        if binding.exists():break
        time.sleep(2)
    assert binding.exists()
    cmdset=[
        ("all-python",["-m","unittest","discover","-s",core/"tests","-p","test*.py","-v"]),
        ("directed",["artifact_stages.py","--out",RAW/(tag+"-stages.json"),"--strict"]),
        ("replay",["artifact_constructed.py","--out",RAW/(tag+"-unchanged-decks.json"),"--reuse",RAW/"artifact-constructed-before.json"]),
        ("memory",["artifact_memory.py","--out",RAW/(tag+"-memory.json")]),
        ("hidden",["privacy_interventions.py","--observation-version",version,"--out",RAW/(tag+"-hidden.json")]),
        ("interfaces",["verify_matches.py","--observation-version",version,"--games",1000,"--out",RAW/(tag+"-parity.json")]),
        ("secret-fusion",["fusion_constructed.py","--out",RAW/(tag+"-secret-fusion.json")]),
        ("trainer",["-m","unittest","-v","test_training","test_ordered_board","test_leader_policy","test_archetype_aux","test_memory_policy","test_target_slot_policy"]),
    ]
    if version>=8:cmdset.append(("babelon",["babelon_memory.py","--out",RAW/(tag+"-babelon.json")]))
    if tag in ("oracle81","live82","pov9","pov91"):cmdset.append(("draw-order",["oracle_draw_order.py","--out",RAW/(tag+"-draw-order.json"),"--strict"]))
    if tag=="pov91":
        cmdset.append(("private-menu",["private_menu_clock.py","--out",RAW/(tag+"-private-menu.json"),"--strict"]))
    if tag=="pov9":
        cmdset.extend((("redraw",["redraw_count_pairs.py","--new-api","--out",RAW/"redraw-count-after.json"]),
                       ("v8-parity",["verify_matches.py","--observation-version",8,"--games",1000,"--out",RAW/"pov9-prefix-parity.json"])))
    if tag=="live82":
        cmdset.extend((("fusion-export",["live_export_audit.py","--out",RAW/"live-export-after.json"]),
                       ("normal-export",["live_export_histories.py","--out",RAW/"live-export-history-after.json"])))
    for label,cmd in cmdset:
        with (RAW/(tag+"-"+label+".log")).open("w",encoding="utf8") as f:
            subprocess.run([sys.executable,"-B",*map(str,cmd)],stdout=f,stderr=subprocess.STDOUT,cwd=LAB,check=True)
    def read(which):return json.loads((RAW/(tag+"-"+which+".json")).read_bytes())
    sys.path.insert(0,str(core/"tests"))
    from card_effect_cases.initial_cases import cases as initial
    from card_effect_cases.set9_cases import cases as nine
    from card_effect_cases.set10_cases import cases as ten
    i,p=initial(),nine()+ten()
    coverage=[len(set(r["card"] for r in i)|set(r["id"] for r in p)),len(i)+len(p),len(i)+3*len(p)]
    assert coverage==[156,270,732]
    py=(RAW/(tag+"-all-python.log")).read_text(encoding="utf8")
    assert py.rstrip().endswith("OK") and "test_initial_cards_and_tokens" in py and "test_pack_effects.PackCardEffects" in py
    rust_path=RAW/(tag+"-rust.log")
    for _ in range(480):
        if rust_path.exists() and "Doc-tests" in rust_path.read_text(encoding="utf8",errors="replace"):break
        time.sleep(2)
    rust=rust_path.read_text(encoding="utf8",errors="replace");suites=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed",rust)
    assert "artifact_transforms_keep_provenance_and_start_new_recipes ... ok" in rust and "Doc-tests" in rust and "FAILED" not in rust and all(int(n)==0 for _,n in suites)
    before=json.loads((RAW/"artifact-stages-before.json").read_bytes())
    assert before["passed"]==7 and read("stages")["passed"]==12 and not read("stages")["failures"]
    unchanged=read("unchanged-decks")
    assert len(unchanged["cases"])==6 and all(r["earlier_form"]==90074110 and r["final_form"]==90073110 for r in unchanged["cases"])
    eq=read("memory")["predecision"];assert eq["same_mask"] and not eq["different_model_bytes"]
    assert read("secret-fusion")["same_full_observer"]==8
    assert set(read("hidden")["counts"].values())=={1176}
    parity=read("parity");assert parity["games"]>=1000 and parity["paired_observation_mask_seat_reward_mismatches"]==0
    if tag in ("oracle81","live82"):
        parent=json.loads((RAW/"pov8-parity.json").read_bytes())
        assert parent["trajectory_sha256"]==parity["trajectory_sha256"]
    if tag=="pov9":
        parent=json.loads((RAW/"live82-parity.json").read_bytes())
        old=json.loads((RAW/"pov9-prefix-parity.json").read_bytes())
        for key in ("games","decisions","matchup_counts","terminal_actor_reward","trajectory_sha256"):assert old[key]==parent[key]
        for key in ("games","decisions","matchup_counts","terminal_actor_reward"):assert old[key]==parity[key]
        match=json.loads((RAW/"redraw-count-after.json").read_bytes())["stats"]
        assert match["branches"]==6272 and match["old_complete_collision"]==392
    if tag=="live82":
        assert json.loads((RAW/"live-export-after.json").read_bytes())["differing_exports"]==0
        natural=json.loads((RAW/"live-export-history-after.json").read_bytes())["results"]
        assert sum(r["pairs"] for r in natural.values())==1240 and not any(r["exports_differ"] for r in natural.values())
    if tag=="pov91":
        original=json.loads((RAW/"pov9-parity.json").read_bytes())
        for key in ("games","decisions","matchup_counts","terminal_actor_reward","trajectory_sha256"):assert original[key]==parity[key]
        assert "test_opponent_cannot_see_open_select_or_cancel" in py and read("private-menu")["pairs"]==8
    trainer=(RAW/(tag+"-trainer.log")).read_text(encoding="utf8");assert trainer.rstrip().endswith("OK")
    atomic_json(RAW/(tag+"-validation.json"),dict(complete=True,binding=sha(binding),version=version,
        test_commands={k:list(map(str,args)) for k,args in cmdset},python_passed=int(re.search(r"Ran (\d+) tests",py)[1]),
        rust_passed=sum(int(n) for n,_ in suites),trainer_passed=int(re.search(r"Ran (\d+) tests",trainer)[1]),
        coverage=dict(zip(("cards","scenarios","executions"),coverage)),hidden_pairs=1176,secret_fusion_pairs=8,
        directed_cases=12,prior_directed_failures=5,ordinary_witnesses=len(unchanged["cases"]),
        games=parity["games"],decisions=parity["decisions"],memory=eq,patch="engine/"+{"rules65":"rules-v65","pov7":"pov-v7","pov8":"pov-v8","oracle81":"oracle-v81","live82":"live-v82","pov9":"pov-v9","pov91":"pov-v91"}[tag]+"/core.patch"))


if __name__=="__main__":run(int(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else None)
