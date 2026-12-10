import json
from pathlib import Path
import subprocess
from datetime import datetime,timezone
root=Path("/content/swb-overnight")
log=root/"results/learn/updates.jsonl"
row=json.loads(log.read_text().splitlines()[-1]) if log.exists() else {}
gpu=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=6)
print("SWB_HEALTH",dict(utc=datetime.now(timezone.utc).isoformat(),update=row.get("update"),last_utc=row.get("utc"),gpu=gpu.stdout.strip(),
          finish=(root/"finish.json").exists(),checkpoints=[p.name for p in sorted((root/"results/learn").glob("*.pt"))]))
