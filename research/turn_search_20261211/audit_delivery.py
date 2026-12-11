"""Check the local bytes of final checkpoints and pairing of all completed paid arenas."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from model_index import index
from summarize import paired

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"

def sha(path):
    with path.open("rb") as stream:return hashlib.file_digest(stream,"sha256").hexdigest()

def audit():
    models=index()
    receipts={}
    completed=partial=games=boards=0
    phases=Counter();failures=[]
    for contract in sorted(RAW.glob("swb-research-*/contract.json")):
        job=contract.parent
        c=json.loads(contract.read_bytes())
        if (job/"finish.json").is_file() and json.loads((job/"finish.json").read_bytes())["code"]:
            failures.append(job.name)
        for events in job.glob("*.jsonl"):
            for line in events.read_text().splitlines():
                try:ev=json.loads(line)
                except ValueError:continue
                if ev.get("stage")=="restorable_checkpoint":
                    receipts[str((job/"results"/ev["path"]).resolve())]=ev
        for p in (job/"results").glob("s*-eval-*/arena.json"):
            d=json.loads(p.read_bytes())
            if not d["complete"]:partial+=1;continue
            rows=d["records"];pairs=paired(rows)
            if len(pairs)*2!=len(rows):raise ValueError(f"Unmatched board or seat in {p}")
            if any(len(r["trace"])!=64 or len(r["opening"])!=64 for r in rows):
                raise ValueError(f"Malformed opening or action digest in {p}")
            completed+=1;games+=len(rows);boards+=len(pairs)
    weights=optimizers=bytes_checked=0
    for model in models:
        for key in ("weights","optimizer_checkpoint"):
            if not model.get(key):continue
            path=(ROOT/model[key]).resolve()
            rec=receipts[str(path)]
            digest=sha(path)
            if digest!=rec["sha256"] or path.stat().st_size!=rec["bytes"]:
                raise ValueError(f"Checkpoint mismatch: {path}")
            if key=="weights":
                weights+=1;phases[model["stage"]]+=1
                if digest!=model["sha256"]:raise ValueError("Model index digest does not match file bytes")
            else:optimizers+=1
            bytes_checked+=rec["bytes"]
    report=dict(verified_deployment_weights=weights,verified_optimizer_checkpoints=optimizers,
                total_checkpoint_bytes_hashed=bytes_checked,models_by_phase=dict(phases),
                completed_paid_arenas=completed,partial_paid_arenas=partial,paired_boards=boards,
                paid_arena_games=games,failed_allocation_attempts=failures)
    (RAW/"delivery-audit.json").write_text(json.dumps(report,indent=2)+"\n")
    return report

if __name__=="__main__":print(json.dumps(audit(),indent=2))

