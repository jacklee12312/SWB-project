"""One bounded Small continuation after the independent memory study has released its T4."""
from datetime import datetime,timezone
import json
import time

from cloud_owner import meter
from cloud_queue import RAW,ROOT,run


def read(path):return json.loads(path.read_bytes())
def record(phase,**data):
    with (RAW/"scale-recovery-admission.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**data))+"\n")


if __name__=="__main__":
    deadline=datetime.fromisoformat("2026-12-10T08:12:00+08:00").timestamp()
    receipt=read(RAW/"small-scale-recovery.json")
    assert receipt["ready"] and (ROOT/receipt["checkpoint"]).is_file()
    record("waiting_for_other_releases",checkpoint_sha256=receipt["sha256"])
    while deadline-time.time()>7200:
        contracts=[(p.parent,read(p)) for p in RAW.glob("swb-research-*/contract.json")]
        if any(c.get("mode")=="scale_small_resume" for p,c in contracts):
            record("existing_recovery_allocation");break
        if any(not (p/"released.json").exists() for p,c in contracts):
            time.sleep(45);continue
        admitted=read(RAW/"scale-admission.json")
        account=meter()
        spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*1.35+5:
            record("account_not_eligible",account=account,spent=spent);break
        record("admitted",account=account,spent=spent,target=admitted["target"],maximum_rate=1.35,job_limit_cu=4.4)
        success=run("scale_small_resume",RAW/admitted["runtime"],4.4,decisions=admitted["target"],
                    resume=ROOT/receipt["checkpoint"],max_rate=1.35)
        record("owner_returned",success=success);break
    else:
        record("insufficient_wall_time")
