"""Conditionally replicate the first million decisions after the two already registered paid studies."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from cloud_owner import meter
from cloud_queue import RAW,ROOT,run
from future_rules import paid_study_core


def read(path):return json.loads(path.read_bytes())


def note(event,**meta):
    with (RAW/"seed-replication-admission.jsonl").open("a",encoding="utf8") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),event=event,**meta))+"\n")


def main():
    reserve=datetime.fromisoformat("2026-12-10T08:22:00+08:00").timestamp()
    note("registered",training_seeds=[647,983],mode="independent initialization",fallback="one complete seed with at least 34:30 remaining",per_seed=1048576)
    while time.time()<reserve-2070:
        contracts=[(p.parent,read(p).get("mode","pilot")) for p in RAW.glob("swb-research-*/contract.json")]
        if any(m=="seed_replication" for _,m in contracts):return
        if not all(any(m==needed and (p/"released.json").is_file() and (p/"finish.json").is_file() and read(p/"finish.json")["code"]==0 for p,m in contracts) for needed in ("leader_study","belief_study")):
            time.sleep(45);continue
        if any(not (p/"released.json").exists() for p,m in contracts):time.sleep(25);continue
        core=paid_study_core(RAW,"seed_replication");account=meter()
        spent=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"]-account["balance"]
        rate_limit=1.32
        if account["active"] or account["rate"] or spent>=40 or 50-spent<24*rate_limit+5:
            note("not_admitted",account=account,spent=spent,reason="require idle account and full 24-hour worst-case headroom plus 5 CU");return
        window=reserve-time.time();seeds=2 if window>=3450 else 1
        cap=1.66 if seeds==2 else 1.04
        note("admitted",account=account,spent=spent,seeds=seeds,budget=cap,window_seconds=window)
        ok=run("seed_replication",core,cap,decisions=seeds*1048576,max_rate=rate_limit)
        note("owner_returned",success=ok);return
    note("insufficient_window")


if __name__=="__main__":main()
