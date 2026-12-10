"""Use a common independent out-of-roster arena on both policy milestones and optional auxiliary arms."""
import json
import time
from learning_watch import END,RAW,ROOT,launch


def evaluate(tag,cp,reference=None):
    args=["mixed_portal_arena.py","--checkpoint",cp]
    if reference:args+=["--reference",reference]
    launch("mixed-portal-"+tag,args,"v62-runtime")


if __name__=="__main__":
    parent=ROOT/json.loads((RAW/"scale-admission.json").read_bytes())["parent"]
    evaluate("small-1m",parent)
    parent_eval=RAW/"mixed-portal-small-1m.json"
    while time.time()<END-600 and parent_eval.is_file():
        finished=next(iter(RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")),None)
        if finished:evaluate("small-10m",finished,parent_eval)
        ctrl=next(iter(RAW.glob("swb-research-*/results/belief-control/update-0000128.pt")),None)
        if ctrl and (ctrl.parent/"summary.json").is_file():evaluate("belief-control",ctrl,parent_eval)
        learned=next(iter(RAW.glob("swb-research-*/results/belief-learned/update-0000128.pt")),None)
        if learned and (learned.parent/"summary.json").is_file() and (RAW/"mixed-portal-belief-control.json").is_file():
            evaluate("belief-learned",learned,RAW/"mixed-portal-belief-control.json")
            break
        time.sleep(55)
