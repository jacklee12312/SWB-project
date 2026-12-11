"""Complete the same frozen tactical suite for each delivered model and its deployed policy."""
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import json
import time

from model_index import index
from tactical_eval import run as evaluate
from experiment import save_json

ROOT=Path(__file__).resolve().parent
def run():
    cutoff=datetime.fromisoformat("2026-12-11T08:18:00+08:00").timestamp()
    source=ROOT.parent/"overnight_20261210/raw/tactical-stress-suite.json"
    rows=[]
    for m in index():
        if time.time()>=cutoff:raise TimeoutError("Local closeout")
        cp=ROOT/m["weights"];cfg=json.loads((cp.parent/"config.json").read_bytes())
        deployed=cfg["mode"]
        if deployed=="turn_clock":deployed="action"
        if cfg.get("limit_fusion_retries"):deployed="retry_"+deployed
        label=f"tactic-{m['stage']}-{m['agent']}-{m['update']}.json"
        dest=ROOT/"raw/followup"/label
        data=json.loads(dest.read_bytes()) if dest.exists() else {}
        if data.get("model_sha256")!=m["sha256"] or deployed not in data.get("modes",{}):
            evaluate(SimpleNamespace(suite=source,checkpoint=cp,device="cpu",out=dest))
            data=json.loads(dest.read_bytes())
        if data["model_sha256"]!=m["sha256"] or data["verified_labels"]!=240:
            raise ValueError("Frozen benchmark or checkpoint identity mismatch")
        rows.append(dict(stage=m["stage"],agent=m["agent"],updates=m["update"],deployment=deployed,
                         actor_solved=data["modes"]["action"]["solved"],deployed_solved=data["modes"][deployed]["solved"],
                         suite_sha256=data["suite_sha256"],model_sha256=m["sha256"],results=str(dest.relative_to(ROOT))))
    if len({r["suite_sha256"] for r in rows})!=1:raise ValueError("Tactical suite changed between models")
    save_json(ROOT/"raw/final-tactical-index.json",dict(models=len(rows),cases_per_model=240,rows=rows))
    print("audited",len(rows),"models")
if __name__=="__main__":run()

