"""Apply the archived Haven transfer task to frozen baseline and expansion checkpoints."""
import json
import math
import time

from learning_watch import END, RAW, ROOT, at_least, launch


def score(label, weights):
    if weights and weights.is_file():
        launch("heldout-haven-" + label, ["heldout_haven.py", "--checkpoint", weights], "v5-runtime")


def expansion(label, folder):
    run = folder / "run.json"
    if not run.is_file():
        return
    config = json.loads(run.read_bytes())["spec"]
    decisions_per_update = config["envs"] * config["horizon"]
    for million in (4, 10):
        score(f"{label}-{million}m", at_least(folder, math.ceil(million * 1_000_000 / decisions_per_update)))


if __name__ == "__main__":
    while time.time() < END - 150:
        score("small-initial", RAW / "swb-research-1209-124559/results/learn/update-0000000.pt")
        score("tiny-h0-1m", RAW / "tiny-h0-1m/update-0001024.pt")
        expansion("tiny", RAW / "tiny-extended")
        admission = RAW / "scale-admission.json"
        if admission.is_file():
            score("scale-parent", ROOT / json.loads(admission.read_bytes())["parent"])
            for folder in sorted(RAW.glob("swb-research-*/results/scale-learn")):
                expansion("scale", folder)
        time.sleep(60)
