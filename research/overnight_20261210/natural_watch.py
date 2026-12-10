"""Evaluate saved models on the same ordinary-game attack opportunities."""
from math import ceil
import time
from learning_watch import END, RAW, ROOT, PILOT, at_least, launch


def score(label,cp):
    if cp and cp.is_file():
        launch("natural-"+label,["natural_tactics.py","--checkpoint",cp,"--data",RAW/"natural-attack-opportunities.json"],"v6-runtime")


if __name__=="__main__":
    import json
    while time.time()<END-150:
        score("tiny-init",PILOT/"update-0000000.pt")
        score("tiny-1m",PILOT/"update-0001024.pt")
        admission=RAW/"scale-admission.json"
        if admission.is_file():
            score("scale-parent",ROOT/json.loads(admission.read_bytes())["parent"])
        for m in (2,4,6,8,10):
            score(f"tiny-{m}m",at_least(RAW/"tiny-extended",ceil(m*1e6/1024)))
            for folder in RAW.glob("swb-research-*/results/scale-learn"):
                score(f"scale-{m}m",at_least(folder,ceil(m*1e6/8192)))
        for folder in RAW.glob("swb-research-*/results"):
            for name,update in (("memory-masked",512),("memory-visible",512),("order-113-visible",128),
                                ("order-113-masked",128),("order-229-visible",128),("order-229-masked",128),
                                ("leader-masked",256),("leader-visible",256)):
                phase=folder/name
                if (phase/"summary.json").exists():
                    files=sorted(phase.glob("update-*.pt"))
                    if files:
                        score(name,files[-1])
        time.sleep(50)
