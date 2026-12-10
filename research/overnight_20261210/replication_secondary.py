"""Locally score opportunistic fresh training seeds on preregistered common board opponents."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from paired_progress import score_changes

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw"
STOP = datetime.fromisoformat("2026-12-10T08:22:00+08:00").timestamp()


def evaluate(seed, update, checkpoint):
    destination = RAW / f"seed-replica-{seed}-{update}-board.json"
    if destination.is_file():
        return True
    remaining = STOP - time.time()
    if remaining < 150:
        return False
    command = [sys.executable, "-B", str(ROOT / "evaluate.py"), "--checkpoint", str(checkpoint),
               "--opponent", "board", "--device", "cpu", "--threads", "2", "--batch", "56",
               "--seed", "86173019", "--seeds", "4", "--out", str(destination)]
    env = os.environ | {"SWB_CORE_ROOT": str(RAW / "rules65-runtime")}
    with destination.with_suffix(".log").open("a", encoding="utf-8") as log:
        try:
            outcome = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                     stderr=subprocess.STDOUT, timeout=remaining)
            return outcome.returncode == 0 and destination.is_file()
        except subprocess.TimeoutExpired:
            return False


def main():
    submitted = {}
    compared = set()
    with ThreadPoolExecutor(max_workers=2) as executor:
        while time.time() < STOP:
            for seed in (647, 983):
                for update in (0, 128):
                    key = seed, update
                    checkpoint = next(RAW.glob(f"swb-research-*/results/replica-{seed}/update-{update:07}.pt"), None)
                    if key not in submitted and checkpoint is not None and time.time() < STOP - 150:
                        submitted[key] = executor.submit(evaluate, seed, update, checkpoint)
                if seed in compared or not all((seed, u) in submitted and submitted[seed, u].done() for u in (0, 128)):
                    continue
                if all(submitted[seed, u].result() for u in (0, 128)):
                    paths = [RAW / f"seed-replica-{seed}-{u}-board.json" for u in (0, 128)]
                    result = score_changes(*(json.loads(p.read_bytes()) for p in paths))
                    target = RAW / f"seed-replica-{seed}-board-change.json"
                    temp = target.with_suffix(".tmp")
                    temp.write_text(json.dumps(dict(training_seed=seed, source=[p.name for p in paths],
                                                    **result), indent=2), encoding="utf-8")
                    temp.replace(target)
                compared.add(seed)
            if len(compared) == 2:
                return
            admission = RAW / "seed-replication-admission.jsonl"
            if admission.is_file():
                events = [json.loads(s)["event"] for s in admission.read_text().splitlines() if s]
                if "insufficient_window" in events or "not_admitted" in events:
                    return
                if "owner_returned" in events and all(f.done() for f in submitted.values()):
                    return
            time.sleep(min(30, max(0, STOP - time.time())))


if __name__ == "__main__":
    main()
