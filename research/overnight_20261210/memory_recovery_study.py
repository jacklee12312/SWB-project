"""One fresh matched public-death study after repaired T4 scale and corrected hand-information qualification."""
import json
import time
from datetime import datetime,timezone

from cloud_owner import meter
from cloud_queue import RAW,ROOT,run


def read(path):return json.loads(path.read_bytes())
def record(phase,**kw):
    with (RAW/"memory-corrected-admission.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**kw))+"\n")


if __name__=="__main__":
    cutoff=datetime.fromisoformat("2026-12-10T08:12:00+08:00").timestamp()
    failed=("swb-research-1209-151715","swb-research-1209-163811")
    record("preregistered_fresh_paired_study",failed=failed,seed=73,steps_per_arm=1048576,
           engine="v61-runtime",max_rate=1.35,primary_seed=9173123,primary_games=448)
    while cutoff-time.time()>6800:
        studies=[(p.parent,read(p).get("mode")) for p in RAW.glob("swb-research-*/contract.json")]
        attempts={p.name for p,m in studies if m=="memory_study"}
        if attempts!=set(failed):
            record("existing_or_missing_attempt",attempts=sorted(attempts));break
        if any(not (p/"released.json").is_file() for p,m in studies):
            time.sleep(45);continue
        if not all((RAW/n/"released.json").is_file() for n in failed):
            time.sleep(45);continue
        recovery=[p for p,m in studies if m=="scale_small_resume"]
        if not recovery or not (recovery[0]/"finish.json").exists():
            time.sleep(45);continue
        if read(recovery[0]/"finish.json")["code"] or not (recovery[0]/"results/scale-learn/summary.json").is_file():
            record("numerical_recovery_unqualified");break
        if not (RAW/"hand61-validation.json").is_file():
            time.sleep(45);continue
        assert read(RAW/"hand61-validation.json")["complete"]
        account=meter();spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*1.35+5:
            record("account_not_admitted",spent=spent,account=account);break
        record("admitted_fresh_pair",account=account,spent=spent,job_cu=3.4)
        ok=run("memory_study",RAW/"v61-runtime",3.4,retry_after=failed,max_rate=1.35)
        record("owner_returned",success=ok);break
    else:record("insufficient_time")
