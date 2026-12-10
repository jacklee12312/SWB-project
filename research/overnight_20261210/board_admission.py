"""Admit one preregistered two-seed PPO study after scale, the memory retry, and isolated tests."""
from datetime import datetime,timezone
import json
import time

from cloud_owner import meter
from cloud_queue import RAW,ROOT,run


def read(path):
    return json.loads(path.read_bytes())


def record(phase,**fields):
    with (RAW/"board-admission.jsonl").open("a") as log:
        log.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**fields))+"\n")


if __name__=="__main__":
    end=datetime.fromisoformat("2026-12-10T08:12:00+08:00").timestamp()
    record("waiting_for_memory_retry_and_scale",seeds=[113,229],paired_eval_seed=9473137)
    while time.time()<end-7200:
        studies=[(p.parent,read(p).get("mode","pilot")) for p in RAW.glob("swb-research-*/contract.json")]
        if any(mode=="board_study" for _,mode in studies):
            record("prior_order_study");break
        complete_memory=[p for p,m in studies if m=="memory_study" and (p/"finish.json").exists() and read(p/"finish.json")["code"]==0]
        complete_scale=[p for p,m in studies if m.startswith("scale_small") and (p/"results/scale-learn/summary.json").exists()]
        probe=RAW/"board-order-readout.json"
        if not complete_memory or not complete_scale or not probe.exists() or not read(probe)["complete"] or any(not (p/"released.json").exists() for p,m in studies):
            time.sleep(55);continue
        rows=read(probe)["results"]
        improved=sum(next(r for r in rows if r["mode"]=="visible" and r["seed"]==seed)["heldout"]["bce"]+.1 <
                     next(r for r in rows if r["mode"]=="masked" and r["seed"]==seed)["heldout"]["bce"] for seed in (41,73,107))
        if improved<2 or not read(RAW/"v6-validation.json")["complete"]:
            record("no_admission",improved_readout_seeds=improved);break
        account=meter()
        spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*1.35+5:
            record("insufficient_account_headroom",spent=spent,account=account);break
        record("admit",account=account,spent=spent,job_cu=4.5,max_rate=1.35,improved_readout_seeds=improved)
        success=run("board_study",RAW/"validation-runtime",4.5,max_rate=1.35)
        record("owner_returned",success=success)
        break
    else:
        record("insufficient_time")
