"""Diagnose pre-existing frozen-report/asset failures on exact Git blob bytes."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[2]
LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
def main():
    log=(RAW/"legacy-unittest.log").read_text(encoding="utf8",errors="replace")
    failed=[]
    for kind,label in re.findall(r"^(ERROR|FAIL): [^\n]+? \(([^)]+)\)",log,re.M):
        if not label.startswith("unittest.loader"):failed.append(label)
    base=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    with tempfile.TemporaryDirectory(prefix="swb-legacy-frozen-") as scratch:
        tmp=Path(scratch);checkout=tmp/"tree";checkout.mkdir()
        archive=tmp/"base.tar"
        subprocess.run(["git","-C",ROOT,"archive",base,"--output",archive],check=True)
        with tarfile.open(archive) as f:f.extractall(checkout,filter="data")
        env=dict(os.environ,PYTHONUTF8="1",PYTHONPATH=os.pathsep.join([str(checkout),str(checkout/"tests"),os.environ.get("PYTHONPATH","")]))
        with (RAW/"legacy-exact-blob-tests.log").open("w",encoding="utf8") as out:
            result=subprocess.run([sys.executable,"-B","-m","unittest","-v",*failed],env=env,cwd=checkout,stdout=out,stderr=subprocess.STDOUT)
        lines=(RAW/"legacy-exact-blob-tests.log").read_text(errors="replace")
        status=[m.group(1) for m in re.finditer(r"^(Ran [^\n]+|FAILED \([^\n]+|OK)$",lines,re.M)]
        (RAW/"legacy-exact-blob.json").write_text(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),commit=base,
             test_ids=failed,returncode=result.returncode,summary=status,scope="Only earlier failing test IDs. Tracked bytes from git archive; optional assets absent."),indent=2)+"\n")
if __name__=="__main__":main()
