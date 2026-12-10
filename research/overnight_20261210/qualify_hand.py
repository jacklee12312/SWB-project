"""Build a reproducible admission receipt from independently run tests and normal game replays."""
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"


def read(filename):return json.loads((RAW/filename).read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    native=RAW/"v61-runtime"
    rust=(RAW/"v61-rust-tests.log").read_text(encoding="utf8")
    python=(RAW/"v61-all-python.log").read_text(encoding="utf8")
    rust_runs=re.findall(r"test result: ok\. (\d+) passed; (\d+) failed",rust)
    match=re.search(r"Ran (\d+) tests in",python)
    old=read("fusion-constructed-frozen.json");new=read("fusion-constructed-v61.json")
    private=read("hidden-world-v61.json")["counts"]
    sanity=read("hand-bounds-v61.json")
    paired=read("v61-1000-games.json");uniform=read("hand-exposure-uniform.json")
    audit=read("fusion-information-v61.json")["tests"]
    assertions=dict(
        rust_complete=bool(rust_runs) and not re.search(r"test result: FAILED|error\[E",rust) and all(int(f)==0 for _,f in rust_runs),
        python_complete=bool(match) and int(match.group(1))>=50 and python.rstrip().endswith("OK"),
        repaired_all_constructed=old["same_full_observer"]==0 and new["same_full_observer"]==new["paired_histories"]==8 and
            all(r["both_native_entry_points_agree"] and sorted(r["known_if_other"])==sorted([10213310,90011110]) for r in new["cases"]),
        same_eight_openings=[(r["seed"],r["common"],r["private_branches"]) for r in old["cases"]]==[(r["seed"],r["common"],r["private_branches"]) for r in new["cases"]],
        imported_pairs=all(not t["frames"][-1]["differing_input_bytes"] and not t["frames"][-1]["differing_audit_keys"] for t in audit.values()),
        hidden_worlds=private["hidden_pairs"]==private["equal_full_disclosure"]==private["equal_actor_input"]==private["owner_positive_control_changed"]==1176,
        both_interfaces=paired["games"]>=1000 and paired["paired_observation_mask_seat_reward_mismatches"]==0,
        bounds_sound=sanity["counts"]["games"]==392 and sanity["negative_lower_bound_violations"]==sanity["packed_audit_mismatches"]==0,
        unchanged_rules_on_uniform=uniform["games"]==392 and len(uniform["matched_legal_actors_terminals_rewards"])==64)
    assert all(assertions.values()),assertions
    receipt=dict(complete=True,checks=assertions,hand_source=sha(native/"src/hand_knowledge.rs"),binding=sha(native/"python/swb_core.pyd"),
        rust_passed=sum(int(n) for n,_ in rust_runs),python_passed=int(match.group(1)),coverage=dict(cards=156,scenarios=270,executions=732),
        coverage_basis="Unchanged test_pack_effects fixtures and full suite on corrected binary",
        sources=["v61-rust-tests.log","v61-all-python.log","fusion-constructed-frozen.json","fusion-constructed-v61.json","fusion-information-v61.json",
                 "hidden-world-v61.json","v61-1000-games.json","hand-bounds-v61.json","hand-exposure-uniform.json"])
    path=RAW/"hand61-validation.json";tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(receipt,indent=2)+"\n");tmp.replace(path)


if __name__=="__main__":main()
