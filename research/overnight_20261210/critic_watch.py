"""Schedule independent perspective-value readouts for durable replication milestones."""
import json
import math
import time

from learning_watch import RAW, END, ROOT, launch, at_least


def score(label, cp):
    if cp and cp.is_file():
        launch("critic-" + label, ["critic_evaluation.py", "--checkpoint", cp], "v5-runtime")


if __name__ == "__main__":
    while time.time() < END - 150:
        for label, path in (("tiny-1m", "tiny-1m-local/update-0001024.pt"),
                            ("small-1m", "swb-research-1209-131759/results/learn/update-0000512.pt"),
                            ("tiny-initial", "tiny-1m-local/update-0000000.pt"),
                            ("tiny-h0-1m", "tiny-h0-1m/update-0001024.pt")):
            score(label, RAW / path)
        for name, folder in [("tiny",RAW/"tiny-extended"), *(("scale",p) for p in RAW.glob("swb-research-*/results/scale-learn"))]:
            run=folder/"run.json"
            if run.is_file():
                cfg=json.loads(run.read_bytes())["spec"]
                for million in (4,10):
                    score(f"{name}-{million}m",at_least(folder,math.ceil(million*1_000_000/(cfg["envs"]*cfg["horizon"]))))
        time.sleep(60)
