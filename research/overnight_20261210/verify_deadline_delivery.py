"""Second local one-shot verifier for the account balance, zero resources and delivered artifacts."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from closeout import BRIDGE,DEADLINE,SUITE

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
WORKTREE=Path.home()/".codex/worktrees/overnight-20261210/swb-core"


def wait_until(at):
    while time.time()<at:time.sleep(min(30,at-time.time()))


def call(args,timeout):
    p=subprocess.run(args,cwd=LAB,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding="utf-8",errors="replace",
                     timeout=max(1,min(timeout,DEADLINE-time.time()-1)))
    with (RAW/"delivery-closeout.log").open("a",encoding="utf-8") as f:
        f.write(datetime.now(timezone.utc).isoformat()+" "+("OK" if p.returncode==0 else f"EXIT {p.returncode}")+" "+p.stdout[-1100:]+"\n")
    return p.returncode==0


def final():
    wait_until(DEADLINE-180)
    try:preflight=call(BRIDGE+[SUITE+"/account_check.py","independent_0827"],40)
    except (OSError,subprocess.TimeoutExpired):preflight=False
    latest=json.loads((LAB/"CU_LEDGER.json").read_bytes())["events"][-1]["account"]
    if not preflight or latest["active"] or latest["rate"]:
        for folder in RAW.glob("swb-research-*"):
            if (folder/"contract.json").is_file() and not (folder/"released.json").exists():(folder/"terminate").touch()
    wait_until(DEADLINE-60)
    while time.time()<DEADLINE-18:
        if call(BRIDGE+[SUITE+"/account_check.py","final_independent_0829"],30):
            a=json.loads((LAB/"CU_LEDGER.json").read_bytes())["events"][-1]["account"]
            if a["active"]==a["rate"]==a["local_session_count"]==a["cli_sessions_status"]==0:
                if call([sys.executable,"-B","summarize.py","--final"],25):
                    if call([sys.executable,"-B","final_quality.py","--final","--worktree",str(WORKTREE)],20):return
        time.sleep(min(8,max(0,DEADLINE-17-time.time())))


if __name__=="__main__":final()
