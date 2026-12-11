"""Run once in the allocated Colab kernel using the owner-supplied constants."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time

def arm(end):
    if not os.environ.get("TBE_RUNTIME_ADDR"):
        raise RuntimeError("Runtime release endpoint unavailable")
    from google.colab import runtime
    assert callable(runtime.unassign)
    code = """import sys,time
from google.colab import runtime
time.sleep(max(0,float(sys.argv[1])-time.time()))
for attempt in range(6):
    try: runtime.unassign()
    except Exception: time.sleep(3)
"""
    subprocess.Popen([sys.executable, "-c", code, str(end)], stdin=subprocess.DEVNULL,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    print("SWB_GUARD_ARMED", flush=True)

def await_payload(root, ticket, deadline, poll=1):
    root=Path(root)
    marker=root/"swb-research-marker"
    marker.write_text(ticket)
    ready=root/"swb-research-ready"
    while time.time()<deadline:
        if ready.exists():
            if ready.read_text()!=ticket:
                raise RuntimeError("Payload confirmation does not match this allocation")
            return
        time.sleep(min(poll,max(0,deadline-time.time())))
    raise TimeoutError("Project payload transfer missed its deadline")


def launch(archive, end, mode, decisions):
    root=Path("/content/swb-overnight")
    root.mkdir(exist_ok=True)
    with tarfile.open(archive) as f:
        f.extractall(root, filter="data")
    wrapper="""import json,os,subprocess,sys,time,traceback
from pathlib import Path
root=Path('/content/swb-overnight')
code=1
try:
    with (root/'work.log').open('w') as log:
        code=subprocess.call([sys.executable,'-u',str(root/'suite/cloud_job.py')],stdout=log,stderr=subprocess.STDOUT)
finally:
    tmp=root/'finish.tmp';tmp.write_text(json.dumps(dict(code=code,time=time.time())));tmp.replace(root/'finish.json')
"""
    env=dict(os.environ,SWB_JOB_END=str(end),SWB_JOB_MODE=mode,SWB_DECISIONS=str(decisions),PYTHONUNBUFFERED="1")
    print("SWB_RESEARCH_STARTED", flush=True)
    (root/"started.json").write_text(json.dumps({"time":time.time(),"mode":mode}))
    # This notebook cell owns the actual computation. It returns when the workload returns.
    result=subprocess.run([sys.executable, "-c", wrapper], cwd=root, env=env, stdin=subprocess.DEVNULL)
    if result.returncode:raise RuntimeError("Research process failed; see work.log")
