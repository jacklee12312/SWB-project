"""Index verified complete model exports without duplicating large checkpoint files."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def index():
    rows=[]
    for folder in sorted((ROOT/"raw").glob("swb-research-*")):
        contract=folder/"contract.json"
        if not contract.is_file():continue
        phase=json.loads(contract.read_bytes())["mode"]
        receipts={}
        for f in folder.glob("*.jsonl"):
            for line in f.read_text().splitlines():
                try:r=json.loads(line)
                except ValueError:continue
                if r.get("stage")=="restorable_checkpoint":receipts[r["path"]]=r
        for path in sorted((folder/"results").glob("s*/weights-*.pt")):
            update=int(path.stem.split("-")[-1])
            cfg=path.parent/"config.json"
            metadata=json.loads(cfg.read_bytes()) if cfg.is_file() else {}
            target=metadata.get("updates",48 if phase=="longitudinal" else 12)
            if update!=target:continue
            rel=path.relative_to(folder/"results").as_posix()
            receipt=receipts.get(rel)
            if not receipt or path.stat().st_size!=receipt["bytes"]:continue
            restart=path.with_name(f"restart-{update:04d}.pt")
            restart_receipt=receipts.get(restart.relative_to(folder/"results").as_posix())
            rows.append(dict(stage=phase,agent=path.parent.name,update=update,gamma=metadata.get("gamma",.99),gae_lambda=metadata.get("gae_lambda",.95),limit_fusion_retries=metadata.get("limit_fusion_retries",False),
                             weights=path.relative_to(ROOT).as_posix(),sha256=receipt["sha256"],bytes=receipt["bytes"],
                             optimizer_checkpoint=restart.relative_to(ROOT).as_posix() if restart_receipt and restart.exists() else None))
    dest=ROOT/"MODELS.json";tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows,indent=2)+"\n");tmp.replace(dest)
    return rows
if __name__=="__main__":print(len(index()),"completed models")

