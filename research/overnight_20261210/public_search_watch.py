"""Paired frozen evaluation versus the qualified public-information search opponent."""
import argparse
import json
import time
from math import ceil

from learning_watch import END, PILOT, RAW, ROOT, at_least, launch


def score(name,checkpoint):
    if checkpoint is not None and checkpoint.is_file():
        launch(prefix+"-arena-"+name,["public_arena.py","--agent",checkpoint,"--trials",4,"--seed",9813401],runtime)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--corrected",action="store_true")
    flags=parser.parse_args()
    runtime="v61-runtime" if flags.corrected else "v6-runtime"
    prefix="public61" if flags.corrected else "public"
    board=RAW/(prefix+"-arena-board.json")
    while not board.is_file() and time.time()<END-150:time.sleep(30)
    if not board.is_file():raise SystemExit(0)
    qualification=json.loads(board.read_bytes())
    contract=json.loads((RAW/(prefix+"-search-contract.json")).read_bytes())
    assert qualification["paired_95"][1]<.5 and contract["counts"]["identical_input_projection_and_move"]==49
    parent=ROOT/json.loads((RAW/"scale-admission.json").read_bytes())["parent"]
    while time.time()<END-150:
        score("small-1m",parent);score("tiny-1m",at_least(PILOT,1024))
        for m in (4,10):
            score(f"tiny-{m}m",at_least(RAW/"tiny-extended",ceil(m*1e6/1024)))
            candidates=[p for folder in RAW.glob("swb-research-*/results/scale-learn")
                        if (p:=at_least(folder,ceil(m*1e6/8192)))]
            if candidates:score(f"small-{m}m",min(candidates,key=lambda p:int(p.stem[7:])))
        time.sleep(50)
