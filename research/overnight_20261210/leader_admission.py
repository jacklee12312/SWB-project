"""Admit the integrated v6 policy trial once all earlier paid work is complete."""
from datetime import datetime, timezone
import json
import time

from cloud_owner import meter
from cloud_queue import RAW, ROOT, run


def read(path):
    return json.loads(path.read_bytes())


def record(stage, **extra):
    with (RAW/"leader-admission.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**extra))+"\n")


if __name__=="__main__":
    latest=datetime.fromisoformat("2026-12-10T05:47:00+08:00").timestamp()
    record("waiting",seed=137,decisions_per_arm=2097152,latest_admission_beijing="05:47")
    while time.time()<latest:
        contracts=[(p.parent,read(p)["mode"]) for p in RAW.glob("swb-research-*/contract.json") if "mode" in read(p)]
        if any(mode=="leader_study" for _,mode in contracts):
            record("prior_leader_contract");break
        board=[p for p,mode in contracts if mode=="board_study"]
        if not board or not (board[-1]/"released.json").exists():
            time.sleep(55);continue
        if not (board[-1]/"finish.json").exists() or read(board[-1]/"finish.json")["code"]!=0:
            record("prior_order_study_incomplete");break
        if any(not (p/"released.json").exists() for p,_ in contracts):
            time.sleep(55);continue
        if not read(RAW/"v6-validation.json")["complete"] or read(RAW/"leader-integrated-cross-version.json")["games"]!=56:
            record("v6_contract_failed");break
        visits=[read(RAW/f"leader-focused-{label}.json") for label in ("tiny","small")]
        if any(r["totals"]["opponent_protected"]==0 or r["totals"]["opponent_additive_positive"]==0 for r in visits):
            record("no_on_policy_exposure");break
        account=meter()
        spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*1.35+5:
            record("account_declined",account=account,spent=spent);break
        record("admit",account=account,spent=spent,job_cu=3.45,max_rate=1.35)
        success=run("leader_study",RAW/"v6-runtime",3.45,max_rate=1.35)
        record("owner_returned",success=success)
        break
    else:
        record("insufficient_time")
