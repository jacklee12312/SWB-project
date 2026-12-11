"""Reload only this study's idle supervisor, leaving the separately owned primary T4 live."""
import os
from pathlib import Path
import signal
import time
ROOT=Path(__file__).resolve().parent
def procfile(p,name):
    try:return (p/name).read_bytes()
    except (FileNotFoundError,PermissionError,ProcessLookupError):return b""
procs=[p for p in Path("/proc").glob("[0-9]*") if p.is_dir()]
target=os.fsencode(str(ROOT/"overnight.py"))
matches=[p for p in procs if target in procfile(p,"cmdline").split(b"\0")]
if len(matches)!=1:raise RuntimeError("Expected one study supervisor")
p=matches[0]
children=procfile(p/"task"/p.name,"children").strip()
if children:raise RuntimeError("The supervisor currently owns a child process")
os.kill(int(p.name),signal.SIGTERM)
for _ in range(40):
    if not p.exists():break
    time.sleep(.1)
print("Idle study supervisor reloaded; primary allocation owner is independent")
os.execv(os.sys.executable,[os.sys.executable,"-B","-u",str(ROOT/"overnight.py")])

