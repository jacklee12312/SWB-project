"""Only admit the registered auxiliary PPO experiment after all earlier paid studies and local checks."""
import json
from datetime import datetime,timezone
import time

from cloud_owner import meter
from cloud_queue import RAW,ROOT,run


def read(p):return json.loads(p.read_bytes())


def record(phase,**details):
    with (RAW/"belief-admission.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),phase=phase,**details))+"\n")


def main():
    latest=datetime.fromisoformat("2026-12-10T07:08:00+08:00").timestamp()
    record("registered",seed=271,primary_opportunity_seed=9917119,decisions_per_arm=1048576,
           mode="same 10M parameters; new optimizer and game states",deadline="07:08",job_cu=2.1,max_rate=1.35)
    while time.time()<latest:
        runs=[(p.parent,read(p)["mode"]) for p in RAW.glob("swb-research-*/contract.json") if "mode" in read(p)]
        if any(m=="belief_study" for _,m in runs):record("already_has_attempt");return
        if any(not (p/"released.json").is_file() for p,_ in runs):
            time.sleep(50);continue
        def successful(mode):
            return [p for p,m in runs if m==mode and (p/"finish.json").is_file() and read(p/"finish.json")["code"]==0]
        leader=successful("leader_study");scale=successful("scale_small_resume")
        if not leader or not scale:
            time.sleep(50);continue
        parent=scale[-1]/"results/scale-learn/update-0001221.pt"
        if not parent.is_file() or not read(RAW/"belief-qualification.json")["complete"]:
            record("missing_parent_or_local_qualification");return
        account=meter();spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*1.35+5:
            record("insufficient_worst_case_budget",account=account,spent=spent);return
        record("admitted",account=account,spent=spent,parent=parent.relative_to(ROOT).as_posix())
        ok=run("belief_study",RAW/"v62-runtime",2.1,resume=parent,max_rate=1.35)
        record("owner_returned",success=ok);return
    record("no_admission_before_cutoff")


if __name__=="__main__":main()
