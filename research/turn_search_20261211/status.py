"""Read local evidence for the current one-off study without contacting the paid service."""
from datetime import datetime,timezone,timedelta
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def load(p):
    try:return json.loads(p.read_bytes())
    except (ValueError,OSError):return {}
def tail(p,n=1):
    if not p.exists():return []
    with p.open("rb") as f:
        f.seek(0,2);size=f.tell();f.seek(max(0,size-16384))
        return f.read().decode("utf8",errors="replace").splitlines()[-n:]
def status():
    data=[]
    for p in sorted(RAW.glob("swb-research-*/contract.json")):
        d=p.parent;c=load(p)
        stages=tail(d/"work.log",12)
        stage=next((x[10:] for x in reversed(stages) if x.startswith("SWB_STAGE ")),"setup")
        if (d/"released.json").exists():stage="released"
        account=load(d/"released.json")
        if not account:
            for f in d.glob("*.jsonl"):
                for line in tail(f,5):
                    try:r=json.loads(line);a=r.get("account",{})
                    except ValueError:continue
                    if a.get("utc","")>account.get("utc",""):account=a
        stage_result=d/"results"/stage
        progress=None
        t=tail(stage_result/"learning.jsonl")
        if t:
            try:progress="update "+str(json.loads(t[-1])["update"])
            except ValueError:pass
        arena=load(stage_result/"arena.json")
        if arena:progress=str(len(arena["records"]))+" games"
        data.append(dict(mode=c.get("mode"),session=d.name,stage=stage,progress=progress,
                         before=c.get("before"),balance=account.get("balance"),active=account.get("active"),
                         meter_utc=account.get("utc"),finish_code=load(d/"finish.json").get("code"),
                         release=(d/"released.json").exists()))
    return dict(beijing=datetime.now(timezone(timedelta(hours=8))).strftime("%m-%d %H:%M"),
                allocations=data,supervisor=tail(RAW/"supervisor.jsonl"),guided=load(RAW/"guided-admission.json").get("admitted"),
                guided_dev=len(load(RAW/"dev-guided/arena.json").get("records",[])),endvalue=(RAW/"end-critic-stream/fit.json").is_file())
if __name__=="__main__":print(json.dumps(status(),ensure_ascii=False))

