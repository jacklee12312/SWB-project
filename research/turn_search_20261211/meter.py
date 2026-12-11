"""Read the independent Colab account meter in WSL. This command never allocates."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
PREV = ROOT.parent / "overnight_20261210"
sys.path.insert(0, str(PREV))
from cloud_owner import atomic, meter
from colab_cli.common import state

def main(phase):
    account = meter()
    account["local_sessions"] = len(state.store.list())
    ledger_path = ROOT / "CU_LEDGER.json"
    ledger = json.loads(ledger_path.read_bytes()) if ledger_path.exists() else {"hard_limit_cu": 50, "events": []}
    ledger["events"].append({"phase": phase, "account": account})
    ledger["total_from_baseline"] = ledger["events"][0]["account"]["balance"] - account["balance"]
    atomic(ledger_path, ledger)
    print(json.dumps(account))
    if phase in ("initial", "final") and (account["active"] or account["rate"] or account["local_sessions"]):
        raise RuntimeError("Account is not idle")

if __name__ == "__main__":
    main(sys.argv[1])
