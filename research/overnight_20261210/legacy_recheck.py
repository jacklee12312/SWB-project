"""Rerun previously red archived Python tests from immutable Git bytes in an isolated directory."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
RAW=ROOT/"raw"


def main():
    baseline=subprocess.check_output(["git","-C",REPO,"rev-parse","HEAD"],text=True).strip()
    old=(RAW/"legacy-unittest-with-deps.log").read_text(encoding="utf8",errors="replace")
    red=re.findall(r"^(ERROR|FAIL): (\w+) \(([\w.]+)\)$",old,re.M)
    assert len(red)==18
    tests=[case for _,name,case in red]
    assert all(case.endswith("."+name) for _,name,case in red)
    with tempfile.TemporaryDirectory(prefix="swb-archived-regression-") as stage:
        folder=Path(stage)/"archive";folder.mkdir();tar=Path(stage)/"source.tar"
        subprocess.run(["git","-C",REPO,"-c","core.autocrlf=false","archive","--format=tar","-o",tar,baseline],check=True)
        with tarfile.open(tar,"r") as src:src.extractall(folder,filter="data")
        hashes={}
        for f in ("swb/engine/state.py","data/rules/basic_fanfares.json","scripts/card_bug_repro_package.py"):
            local=(REPO/f).read_bytes();archived=(folder/f).read_bytes()
            hashes[f]=dict(worktree_sha=hashlib.sha256(local).hexdigest(),git_sha=hashlib.sha256(archived).hexdigest(),
                equal_after_lf_normalization=local.replace(b"\r\n",b"\n")==archived)
        gitdir=subprocess.check_output(["git","-C",REPO,"rev-parse","--absolute-git-dir"],text=True).strip()
        extra=Path(tempfile.gettempdir())/"swb-overnight-py312-deps"
        env=dict(os.environ,PYTHONPATH=os.pathsep.join([str(folder/"tests"),str(folder),str(extra),os.environ.get("PYTHONPATH","")]),
            GIT_DIR=gitdir,GIT_WORK_TREE=str(folder),GIT_INDEX_FILE=str(Path(stage)/"isolated.index"),GIT_OPTIONAL_LOCKS="0")
        subprocess.run(["git","read-tree",baseline],cwd=folder,env=env,check=True)
        log=RAW/"legacy-frozen-red-tests.log"
        with log.open("w",encoding="utf8") as file:
            trial=subprocess.run([sys.executable,"-B","-m","unittest","-v",*tests],cwd=folder,env=env,
                stdout=file,stderr=subprocess.STDOUT,timeout=2400)
        result=log.read_text(encoding="utf8",errors="replace")
        rows={}
        for kind,name,case in red:
            identity=case
            if re.search(r"^(ERROR|FAIL): "+re.escape(name+" ("+case+")"),result,re.M):
                rows[identity]="still_failed"
            else:
                lines=[s for s in result.splitlines() if s.startswith(name+" ("+case+")")]
                if any("... ok" in s for s in lines):
                    rows[identity]="passed"
                elif any("... skipped" in s for s in lines):
                    rows[identity]="skipped_without_assets"
                else:
                    parents=case.split(".")
                    assert f"setUpClass ({'.'.join(parents[:-1])}) ... ERROR" in result or f"unittest.loader._FailedTest.{parents[0]}" in result,(identity,lines)
                    rows[identity]="setup_failed"
        items=dict(commit=baseline,worktree_count=len(red),rows=rows,raw_log=log.name,exit_code=trial.returncode,
            sample_file_hashes=hashes,working_tree_autocrlf=subprocess.check_output(["git","-C",REPO,"config","--get","core.autocrlf"],text=True).strip(),
            scope="The complete earlier run used the working tree. This follow-up reruns exactly its eighteen failing/error test IDs from identical committed Git blobs with LF checked out in a disposable directory, on the same Windows Python interpreter and dependency path. It does not change the historical reports or restore untracked binary assets.")
        tmp=RAW/"legacy-frozen-diagnosis.tmp";tmp.write_text(json.dumps(items,indent=2)+"\n");tmp.replace(RAW/"legacy-frozen-diagnosis.json")


if __name__=="__main__":main()
