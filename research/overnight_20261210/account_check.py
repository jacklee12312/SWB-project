"""Independent account meter read; never allocates or stops an assignment."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from colab_cli.common import state

root=Path(__file__).resolve().parent
v=state.client.get_consumption_user_info()
account=dict(utc=datetime.now(timezone.utc).isoformat(),balance=v.paid_compute_units_balance,
             rate=v.consumption_rate_hourly,active=v.assignments_count)
p=subprocess.run([str(Path.home()/".local/bin/colab"),"--no-public-api","sessions"],capture_output=True,text=True,timeout=30)
account["cli_sessions_status"]=p.returncode
account["local_session_count"]=len(state.store.list())
phase=sys.argv[1] if len(sys.argv)>1 else "independent"
ledger=root/"CU_LEDGER.json";data=json.loads(ledger.read_bytes())
data["events"].append(dict(phase=phase,account=account))
data["total_from_baseline"]=data["events"][0]["account"]["balance"]-account["balance"]
tmp=ledger.with_suffix(".check.tmp");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(ledger)
print(json.dumps(account))
if phase.startswith("final") and (account["active"] or account["rate"] or p.returncode):raise SystemExit(2)
