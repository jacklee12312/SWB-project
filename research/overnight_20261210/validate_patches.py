"""Check that both research snapshots apply against the pinned, unmodified Git tree."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
core=Path(sys.argv[1])
results={}
for directory in sorted((ROOT/"engine").iterdir()):
    manifest=json.loads((directory/"manifest.json").read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        env=dict(os.environ,GIT_INDEX_FILE=str(Path(tmp)/"index"))
        subprocess.run(["git","-C",core,"read-tree",manifest["base"]],env=env,check=True)
        subprocess.run(["git","-C",core,"apply","--cached","--check",str((directory/"core.patch").resolve())],env=env,check=True)
    results[directory.name]={"base":manifest["base"],"applies_cleanly":True,"sha256":manifest["patch_sha256"]}
(ROOT/"raw/patch-verification.json").write_text(json.dumps(results,indent=2)+"\n")
