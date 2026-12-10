"""Check whether the old Python reproduction's immutable rulebook digest still names its historical inputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
from io import BytesIO

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]


def git(*args):
    return subprocess.check_output(["git","-C",REPO,*args])


def digest(files):
    h=hashlib.sha256()
    for name,body in sorted(files.items()):
        key=name.encode("utf8")
        h.update(len(key).to_bytes(4,"big"));h.update(key);h.update(len(body).to_bytes(8,"big"));h.update(body)
    return h.hexdigest()


def tree(commit):
    archive=git("-c","core.autocrlf=false","archive",commit,"data/rules")
    files={}
    with tarfile.open(fileobj=BytesIO(archive)) as t:
        for obj in t:
            if obj.isfile() and obj.name.endswith(".json"):files[obj.name.removeprefix("data/rules/")]=t.extractfile(obj).read()
    return files


def main():
    report="data/reports/card_bug_audit/repros/checkpoint_impact.json"
    item=json.loads((REPO/report).read_bytes())
    report_commit=git("log","-1","--format=%H","--",report).decode().strip()
    commits=[report_commit,item["fix"]["commit"],git("rev-parse","HEAD").decode().strip()]
    files=tree(commits[0]);rows={}
    for c in commits:
        ds=tree(c);rows[c]=dict(files=len(ds),lf=digest(ds),crlf=digest({p:v.replace(b"\r\n",b"\n").replace(b"\n",b"\r\n") for p,v in ds.items()}),
            changed_or_added_from_report=[k for k,v in ds.items() if files.get(k)!=v],removed_from_report=sorted(set(files)-set(ds)))
    actual={f.relative_to(REPO/"data/rules").as_posix():f.read_bytes() for f in (REPO/"data/rules").rglob("*.json")}
    expected=item["fix"]["current_rulebook_sha256"]
    out=dict(expected=expected,report=report,commits=rows,worktree=digest(actual),
             worktree_normalized=digest({k:v.replace(b"\r\n",b"\n") for k,v in actual.items()}),
             dated_matches=[(k,c) for k,entry in rows.items() for c in ("lf","crlf") if entry[c]==expected],
             scope="Replays the documented hash of relative rule paths and bytes at the audited commits. Missing binary checkpoints and image assets are separate issues.")
    target=ROOT/"raw/legacy-rulehash-provenance.json"
    target.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":main()
