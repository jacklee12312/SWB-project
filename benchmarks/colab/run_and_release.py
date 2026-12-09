"""Own one named T4 from preflight through verified release; keep only non-sensitive receipts."""
import base64
import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zlib
from colab_cli.common import state

WORKLOAD=Path(__file__).resolve().with_name("colab_workload.py")
CLI=shutil.which("colab") or str(Path.home()/".local/bin/colab")
NAME="swb-t4-"+datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
ROOT=Path.cwd()/NAME
BILL=ROOT/"billing.json"
REPORT=ROOT/"t4-ppo.json"
def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
data={"session":NAME,"events":[]}
def save():
    tmp=BILL.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(BILL)
def meter(label):
    for attempt in range(3):
        try:
            v=state.client.get_consumption_user_info()
            row=dict(phase=label,time_utc=now(),balance=v.paid_compute_units_balance,cu_per_hour=v.consumption_rate_hourly,active=v.assignments_count)
            data["events"].append(row)
            save()
            print("METER",row,flush=True)
            return row
        except Exception as e:
            if attempt==2: raise
            time.sleep(2)
def call(*args,timeout=90):
    return subprocess.run([CLI,"--no-public-api",*args],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",timeout=timeout)
def sanitize(s):
    s=re.sub(r"https?://[^\s]+","[URL]",s)
    return re.sub(r"(?i)(token|authorization)[=:]\S+",r"\1=[omitted]",s)
def acquire_result(line):
    raw=re.search(r"SWB_RAW=([A-Za-z0-9+/=]+)",line)
    if raw:
        (ROOT/"t4-raw.json").write_bytes(zlib.decompress(base64.b64decode(raw[1])))
        return True
    m=re.search(r"SWB_REPORT=([A-Za-z0-9+/=]+)",line)
    if m:
        report=json.loads(zlib.decompress(base64.b64decode(m[1])))
        if report["totals"]["decisions"]!=65536 or report["totals"]["optimizer_steps"]!=256: raise ValueError("Incomplete result")
        REPORT.write_text(json.dumps(report,indent=2)+"\n")
        return True
    return False


def main():
    ROOT.mkdir(exist_ok=False)
    before=meter("before")
    allocated=False
    issued=False
    try:
        print("REQUEST T4",NAME,flush=True)
        issued=True
        start=call("new","-s",NAME,"--gpu","T4",timeout=150)
        if start.returncode: raise RuntimeError("Provisioning failed: "+sanitize(start.stdout[-1400:]))
        allocated=True
        data["allocated_utc"]=now()
        save()
        meter("allocated")
        with (ROOT/"run.log").open("w",encoding="utf8") as logfile:
            proc=subprocess.Popen([CLI,"--no-public-api","exec","-s",NAME,"--timeout","1250","-f",str(WORKLOAD)],
                                  stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors="replace",
                                  env={**os.environ,"PYTHONUNBUFFERED":"1","NO_COLOR":"1","TERM":"dumb"})
            try:
                for line in proc.stdout:
                    if acquire_result(line):
                        print("Local report recovered.",flush=True)
                        continue
                    safe=sanitize(line)
                    logfile.write(safe);logfile.flush()
                    if "SWB_STAGE" in safe or any(s in safe for s in ["Error","Traceback","failed","status code"]):
                        print(safe.rstrip()[-550:],flush=True)
                proc.wait(timeout=30)
            finally:
                if proc.poll() is None:
                    proc.terminate()
        if not REPORT.exists():
            for path in ("swb-t4-report.json","/content/swb-t4-report.json","swb-t4-work/benchmark.json","/content/swb-t4-work/benchmark.json"):
                recovered=call("download","-s",NAME,path,str(REPORT),timeout=40)
                if recovered.returncode==0 and REPORT.exists() and json.loads(REPORT.read_bytes()).get("totals",{}).get("decisions")==65536: break
            else:
                raise RuntimeError("Benchmark result unavailable; see run.log.")
    finally:
        if allocated or issued and NAME in state.store.list():
            data["release_requested_utc"]=now()
            save()
            for attempt in range(3):
                stop=call("stop","-s",NAME,timeout=90)
                if stop.returncode==0:
                    print("RELEASE",sanitize(stop.stdout.strip())[-200:],flush=True)
                    data["stop_succeeded"]=True
                    break
                if "not found" in stop.stdout.lower():
                    break
                time.sleep(2)
            save()
        after=meter("after_stop")
        for _ in range(10):
            if after["active"]<=before["active"] and after["cu_per_hour"]<=before["cu_per_hour"]: break
            time.sleep(5)
            after=meter("after_stop_check")
        data["observed_delta_cu"]=before["balance"]-after["balance"]
        save()
        if after["active"]!=before["active"]:
            print("Account assignment count changed; verify session separately.",flush=True)



if __name__ == "__main__":
    main()
