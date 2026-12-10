"""Export a binary-safe patch and manifest without modifying the project's real index."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

def snapshot(core,out):
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        env={**os.environ,"GIT_INDEX_FILE":str(Path(scratch)/"index")}
        def git(*args):
            return subprocess.check_output(["git","-C",str(core),*args],env=env)
        base=git("rev-parse","HEAD").decode().strip()
        paths=git("ls-files","--modified","--others","--exclude-standard","-z").decode("utf8").strip("\0").split("\0")
        paths=[p for p in paths if p and (p.startswith("src/") or p.startswith("tests/") or p=="data/observation_queries.json")]
        git("read-tree","HEAD")
        git("add","--",*paths)
        patch=git("diff","--cached","--no-ext-diff","--binary","HEAD")
        file=out/"core.patch"
        file.write_bytes(patch)
        manifest={"base":base,"branch":git("branch","--show-current").decode().strip(),"patch_sha256":hashlib.sha256(patch).hexdigest(),
                  "files":{p:hashlib.sha256((core/p).read_bytes()).hexdigest() for p in sorted(paths)}}
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--core",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();snapshot(a.core,a.out)
