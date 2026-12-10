"""Choose one measured Small parent and extend it subject to the account, time and evaluation gates."""
from datetime import datetime,timezone
import json
from pathlib import Path
import time
from cloud_queue import run
from cloud_owner import meter, atomic
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-10T08:15:00+08:00").timestamp()
def read(path):return json.loads(path.read_bytes())
def source(mode):
    paths=[p.parent for p in RAW.glob("swb-research-*/contract.json") if read(p).get("mode")==mode]
    return paths[-1] if paths else None
def arena(session,label):
    for p in [session/"results"/(label+".json"),RAW/(label+".json")]:
        if p.exists():return read(p)
    return None
def record(stage,**kw):
    with (RAW/"scale-admission.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw))+"\n")
def main():
    record("waiting_for_observation_and_memory_trials")
    while time.time()<END-4000:
        m=source("memory_study");d=source("obsstudy")
        if not m or not d or not (m/"released.json").exists() or not (d/"released.json").exists():
            time.sleep(40);continue
        if not (d/"finish.json").exists() or read(d/"finish.json")["code"]!=0:
            record("no_completed_deck_parent");return
        init=arena(d,"initial-deck-vs-face");rem=arena(d,"remaining-vs-face");deck=arena(d,"remaining-vs-initial-deck")
        if not all((init,rem,deck)):
            time.sleep(35);continue
        use_remaining=deck["paired_95_interval"][0]>=.45 and rem["score"]>=init["score"]-.05
        session=d;label="study-remaining" if use_remaining else "study-initial";runtime="validation-runtime"
        memory=None
        if (m/"finish.json").exists() and read(m/"finish.json")["code"]==0:
            memory=arena(m,"memory-visible-vs-masked")
            b1=arena(m,"memory-visible-vs-board");b0=arena(m,"memory-masked-vs-board")
            if not all((memory,b1,b0)):
                time.sleep(35);continue
            lb=memory["paired_95_interval"][0]
            if lb>.5 or (lb>=.45 and b1["score"]>=b0["score"]+.05):
                session=m;label="memory-visible";runtime="v5-runtime"
        frozen=RAW/"small-1m-vs-frozen-init.json"
        if not frozen.exists():
            time.sleep(35);continue
        f=read(frozen)
        if f["paired_95_interval"][0]<=.5:record("no_verified_learning");return
        folder=session/"results"/label
        weights=sorted(folder.glob("update-*.pt"))
        if not weights or not (folder/"summary.json").exists():record("missing_parent");return
        cp=weights[-1];speed=read(folder/"summary.json")["full_ppo_decisions_per_s"]
        cfg=read(folder/"run.json")["spec"];steps=int(cp.stem[7:])*cfg["envs"]*cfg["horizon"]
        headroom=END-time.time()-800
        if headroom*speed*.72<2_000_000:record("insufficient_for_2m_increment",measured_speed=speed);return
        # The outer owner independently checks every hard budget condition against the live account.
        initial=read(ROOT/"CU_LEDGER.json")["events"][0]["account"]["balance"];account=meter()
        remaining=50-(initial-account["balance"])
        if account["active"] or account["rate"] or remaining<24*1.6+5:
            record("no_safe_allocation",account=account,remaining_cu=remaining);return
        target=min(10_000_000,steps+int(headroom*speed*.8))
        contract=dict(selected=label,parent=cp.relative_to(ROOT).as_posix(),runtime=runtime,mode=session.name,
                      target=target,from_decisions=steps,measured_ppo_decisions_per_s=speed,
                      forecast_h=(target-steps)/speed/3600,account=account,deck_primary=deck["score"],
                      deck_interval=deck["paired_95_interval"],memory_primary=memory["score"] if memory else None,
                      memory_interval=memory["paired_95_interval"] if memory else None)
        atomic(RAW/"scale-admission.json",contract);record("selected",**contract)
        ok=run("scale_small",RAW/runtime,7.5,decisions=target,resume=cp)
        record("owner_returned",success=ok);return
    record("not_enough_time")
if __name__=="__main__":main()
