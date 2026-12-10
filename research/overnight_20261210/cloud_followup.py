"""Conditional, sequential allocation for the v5 matched trial after evidence and idle-account verification."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from cloud_queue import run

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-10T08:15:00+08:00").timestamp()
def read(path):return json.loads(path.read_bytes())
def log(stage,**kwargs):
    with (RAW/"memory-admission.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kwargs))+"\n")

def main():
    log("waiting_for_completed_lower_cost_studies")
    while time.time()<END-6000:
        studies=[p.parent for p in RAW.glob("swb-research-*/contract.json") if read(p).get("mode")=="obsstudy"]
        frozen=RAW/"small-1m-vs-frozen-init.json"
        if studies and (studies[-1]/"released.json").exists() and frozen.exists():
            last=studies[-1]
            if not (last/"finish.json").exists() or read(last/"finish.json")["code"]!=0:
                log("skip_after_incomplete_deck_trial");return
            overlap=read(RAW/"rule-decoder-holdout.json")["metrics"]
            physics=read(RAW/"value-collision.json")["worlds"]
            measure=read(RAW/"death-encoding-overhead.json")
            gate=dict(small_beats_frozen=read(frozen)["paired_95_interval"][0]>.5,
                      full_projection_alias=physics[0]["observation_v4"]==physics[1]["observation_v4"],
                      different_value=bool(physics[0]["winning_lines"])!=bool(physics[1]["winning_lines"]),
                      direct_rule_improves=overlap["public_deaths"]["mismatch"]<overlap["current_grave_typed"]["mismatch"],
                      projected_env_time_in_range=measure["median_ratio"]<1.25,
                      native_qualified=(RAW/"v5-1000-games.json").is_file(),
                      training_qualified=(RAW/"v5-visible-cpu-smoke/summary.json").is_file())
            log("review",criteria=gate)
            if all(gate.values()):
                log("complete",succeeded=run("memory_study",RAW/"v5-runtime",5.0))
            return
        time.sleep(40)
    log("insufficient_remaining_time")
if __name__=="__main__":main()
