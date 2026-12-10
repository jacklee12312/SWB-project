"""Deadline fallback. Persist current evidence and make a fresh account-side final check."""
from datetime import datetime,timezone
import json
from pathlib import Path
import subprocess
import sys
import time
def assemble(final):
    # Read the checked-in working script anew at each evidence snapshot.
    args=[sys.executable,"-B",str(Path(__file__).with_name("summarize.py"))]
    if final:args.append("--final")
    subprocess.run(args,check=True,timeout=90)

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
DEADLINE=datetime.fromisoformat("2026-12-10T08:30:00+08:00").timestamp()
BRIDGE=["wsl.exe","-d","Ubuntu","--exec","env","PYTHONPATH=/home/lenovo/.local/share/swb-tools/colab-windows-keyring",
        "PYTHON_KEYRING_BACKEND=swb_colab_keyring.WindowsUserKeyring","/home/lenovo/.local/share/swb-tools/colab-cli/bin/python","-u"]
SUITE="/mnt/d/SWB project/research/overnight_20261210"
def log(stage,**kw):
    with (RAW/"closeout.jsonl").open("a") as f:
        f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),stage=stage,**kw))+"\n")
def final_account(label):
    with (RAW/"final-account.log").open("a") as log_file:
        return subprocess.run(BRIDGE+[SUITE+"/account_check.py",label],timeout=50,stdout=log_file,stderr=subprocess.STDOUT).returncode==0
def main():
    next_write=0
    while time.time()<DEADLINE-420:
        if time.time()>next_write:
            try:assemble(False)
            except Exception as e:log("snapshot_retry",cause=type(e).__name__)
            next_write=time.time()+240
        time.sleep(min(35,max(0,DEADLINE-420-time.time())))
    for file in RAW.glob("*/run.json"):
        if not (file.parent/"summary.json").exists():
            (file.parent/"STOP").touch();log("requested_trainer_checkpoint",run=file.parent.name)
    for folder in RAW.glob("swb-research-*"):
        if (folder/"contract.json").exists() and not (folder/"released.json").exists():
            (folder/"terminate").touch();log("requested_owned_vm_release",session=folder.name)
    ok=False
    while time.time()<DEADLINE-40:
        try:
            if final_account("final_deadline_check"):
                ok=True;break
        except (OSError,subprocess.TimeoutExpired):pass
        time.sleep(12)
    if ok:
        assemble(True);log("final_report_saved")
    else:
        assemble(False);log("final_account_unverified")
if __name__=="__main__":main()
