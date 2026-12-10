"""One bounded retry of the unstarted memory study once the already active scale study releases."""
from datetime import datetime,timezone
import json
import time

from cloud_queue import RAW,ROOT,run
from cloud_owner import meter


def read(p):return json.loads(p.read_bytes())
def record(phase,**kwargs):
    with (RAW/"memory-retry.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**kwargs))+"\n")

if __name__=="__main__":
    end=datetime.fromisoformat("2026-12-10T08:12:00+08:00").timestamp()
    record("waiting_for_scale_release")
    while end-time.time()>6600:
        contracts=[(p.parent,read(p)) for p in RAW.glob("swb-research-*/contract.json")]
        memory=[p for p,c in contracts if c.get("mode","pilot")=="memory_study"]
        scale=[p for p,c in contracts if c.get("mode","pilot") in ("scale_small","scale_small_resume")]
        if len(memory)!=1:
            record("existing_retry_or_missing_first_attempt",attempts=len(memory));break
        if (memory[0]/"finish.json").is_file() and read(memory[0]/"finish.json")["code"]==0:
            record("already_completed");break
        if not scale or any(not (p/"released.json").is_file() for p,c in contracts):
            time.sleep(45);continue
        admission=read(ROOT/"CU_LEDGER.json")
        a=meter()
        spend=admission["events"][0]["account"]["balance"]-a["balance"]
        if a["active"] or a["rate"] or spend>=40 or 50-spend<24*1.35+5:
            record("not_admitted",account=a,cu_spent=spend);break
        record("retry_after_cold_start_timeout",account=a,spend=spend,local_startup_timeout_s=180)
        ok=run("memory_study",RAW/"v5-runtime",5.,retry_after=memory[0].name,max_rate=1.35)
        record("owner_returned",success=ok)
        break
    else:
        record("insufficient_time")
