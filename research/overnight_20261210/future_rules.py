"""Verify frozen rule source hashes before staging previously unstarted matched studies."""
import hashlib
import json
from pathlib import Path


def source_digest(core):
    h=hashlib.sha256()
    paths=sorted(p for p in (core/"src").rglob("*.rs"))
    paths+= [core/rel for rel in ("Cargo.toml","Cargo.lock","data/bundle.json","data/observation_queries.json","data/decks/fixtures.json",
                                  "tests/test_barrier_ruling.py")]
    for path in paths:
        name=path.relative_to(core).as_posix().encode()
        h.update(name+b"\0"+hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def study_core(raw):
    core=raw/"rules64-runtime"
    validation=json.loads((raw/"rules64-validation.json").read_bytes())
    migration=json.loads((raw/"rules64-policy-contract.json").read_bytes())
    if not validation["complete"] or not migration["complete"] or migration["binding"]!=validation["binding"]:
        raise RuntimeError("Corrected rules did not pass native and policy contracts")
    if migration["source"]!=source_digest(core):
        raise RuntimeError("Proposed source differs from the locally validated rule snapshot")
    return core


def paid_study_core(raw, mode):
    if mode not in ("leader_study","belief_study","seed_replication"):
        return study_core(raw)
    core=raw/"rules65-runtime"
    evidence=json.loads((raw/"rules65-validation.json").read_bytes())
    plan=json.loads((raw/"rules65-paid-binding.json").read_bytes())
    if (not evidence["complete"] or evidence["binding"]!=plan["binding"] or
        plan["source"]!=source_digest(core) or evidence["trainer_passed"]<15):
        raise RuntimeError("Staged artifact rules or matched policy preflight differs from the qualified build")
    return core


if __name__=="__main__":
    import subprocess
    import sys
    from runtime import core_root,sha
    from train import atomic_json
    lab=Path(__file__).resolve().parent
    raw=lab/"raw";core=core_root()
    assert core.name=="rules64-runtime"
    with (raw/"rules64-policy-contract.log").open("w",encoding="utf8") as f:
        subprocess.run([sys.executable,"-B","-m","unittest","-v","test_training","test_ordered_board","test_leader_policy",
                        "test_archetype_aux","test_memory_policy","test_target_slot_policy"],stdout=f,stderr=subprocess.STDOUT,check=True)
    atomic_json(raw/"rules64-policy-contract.json",dict(complete=True,binding=sha(core/"python/swb_core.pyd"),source=source_digest(core),
        changes="Future matched board, leader and belief arms now use identical corrected rules within each study; the ongoing public-death experiment and previously trained checkpoints remain versioned.",
        reference="rules64-validation.json"))
    assert study_core(raw)==core
