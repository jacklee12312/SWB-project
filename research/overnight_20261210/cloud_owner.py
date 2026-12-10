"""Own one named paid allocation from admission through metered, verified release (WSL)."""
import argparse
import base64
import concurrent.futures
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import time
from colab_cli.common import state
from colab_cli.contents import ContentsClient
import colab_cli.contents as contents
contents.REQUEST_TIMEOUT = (10,45)

ROOT = Path(__file__).resolve().parent
CLI = str(Path.home()/".local/bin/colab")
DEADLINE = datetime.fromisoformat("2026-12-10T08:25:00+08:00").timestamp()
def now():
    return datetime.now(timezone.utc).isoformat()
def atomic(path,data):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    os.replace(tmp,path)
def meter():
    value=state.client.get_consumption_user_info()
    return dict(utc=now(),balance=value.paid_compute_units_balance,rate=value.consumption_rate_hourly,active=value.assignments_count)
def event(out,stage,**kw):
    with (out/(str(os.getpid())+".jsonl")).open("a") as f:
        f.write(json.dumps(dict(utc=now(),stage=stage,**kw))+"\n")
def cli(*argv,timeout=60):
    return subprocess.run([CLI,"--no-public-api",*argv],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,errors="replace",timeout=timeout,env={**os.environ,"NO_COLOR":"1","TERM":"dumb"})
def safe(text):
    return re.sub(r"(?i)(token|authorization)[=:]\S+",r"\1=[redacted]",re.sub(r"https?://\S+","[URL]",text))[-1100:]
def stop(name,out):
    for attempt in range(5):
        try:
            res=cli("stop","-s",name,timeout=45)
            event(out,"stop",status=res.returncode,message=safe(res.stdout))
            a=meter()
            event(out,"release_check",account=a)
            if a["active"]==0 and a["rate"]==0: return a
        except Exception as e: event(out,"stop_retry",error=type(e).__name__)
        time.sleep(4)
    raise RuntimeError("Independent idle check failed")
def guard(name,out):
    c=json.loads((out/"contract.json").read_text())
    allocated_once=False
    while not (out/"released.json").exists():
        if time.time()>=c["deadline"] or (out/"terminate").exists():
            break
        try:
            account=meter()
            event(out,"meter",account=account)
            if allocated_once and not account["active"] and not account["rate"]:
                event(out,"assignment_disappeared",account=account)
                (out/"terminate").touch()
                break
            allocated_once=allocated_once or bool(account["active"])
            used=max(c["baseline"]-account["balance"],(time.time()-c["start"])*account["rate"]/3600)
            if (account["rate"]>c["max_rate"] or account["active"]>1 or used>=44
                    or c["before"]-account["balance"]>=c["job_cu"]-0.20):
                break
            try: os.kill(c["owner_pid"],0)
            except ProcessLookupError: break
        except Exception as e:
            event(out,"meter_failed",error=type(e).__name__)
            break
        time.sleep(18)
    if not (out/"released.json").exists():
        (out/"terminate").touch()
        checked=stop(name,out)
        atomic(out/"guardian-released.json",checked)
def kernel(name,out,code,marker,timeout=75):
    scratch=out/"cell.py"
    scratch.write_text(code)
    result=cli("exec","-s",name,"--timeout",str(timeout-8),"-f",str(scratch),timeout=timeout)
    if result.returncode or marker not in result.stdout:
        raise RuntimeError("Kernel operation failed: "+safe(result.stdout))
def bundle(out,core):
    archive=out/"source.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for p in [core/"Cargo.toml",core/"Cargo.lock",core/"src",core/"data/bundle.json",core/"data/observation_queries.json",
                  core/"data/decks/fixtures.json",core/"tests/test_observation_v4.py"]:
            tar.add(p,"core/"+p.relative_to(core).as_posix())
        if (core/"tests/test_deck_knowledge.py").exists():
            tar.add(core/"tests/test_deck_knowledge.py","core/tests/test_deck_knowledge.py")
        if (core/"tests/test_public_deaths.py").exists():
            tar.add(core/"tests/test_public_deaths.py","core/tests/test_public_deaths.py")
        if (core/"tests/test_leader_observation.py").exists():
            tar.add(core/"tests/test_leader_observation.py","core/tests/test_leader_observation.py")
        if (core/"tests/test_hand_knowledge.py").exists():
            tar.add(core/"tests/test_hand_knowledge.py","core/tests/test_hand_knowledge.py")
        if (core/"tests/test_barrier_ruling.py").is_file():
            tar.add(core/"tests/test_barrier_ruling.py","core/tests/test_barrier_ruling.py")
        for name in ["cloud_job.py","cloud_export.py","train.py","amp_step.py","test_amp_recovery.py","model.py","runtime.py","test_training.py","evaluate.py","timing_probe.py","policy_input.py","memory_policy.py","ordered_board.py","test_ordered_board.py","scripted.py","test_memory_policy.py","leader_policy.py","test_leader_policy.py","zoe_protection.py","value_collision.py","gpu_replay_probe.py","behavior_counts.py","target_slot_policy.py","archetype_aux.py","test_archetype_aux.py"]:
            tar.add(ROOT/name,"suite/"+name)
        for name in ("artifact_stages.py","fusion_information.py","recipe_policy.py","frozen_cache.py"):
            tar.add(ROOT/name,"suite/"+name)
    return archive
def retrieve(client,prefix,out,entry):
    relative=entry["path"]
    dest=out/"results"/relative
    dest.parent.mkdir(parents=True,exist_ok=True)
    if "chunks" not in entry:
        tmp=dest.with_suffix(".receiving")
        client.download(prefix+"swb-overnight/results/"+relative,str(tmp))
        os.replace(tmp,dest)
        return
    if dest.exists() and dest.stat().st_size==entry["size"]:
        with dest.open("rb") as previous:
            if hashlib.file_digest(previous,"sha256").hexdigest()==entry["sha256"]:return
    parts=out/"parts"/relative
    parts.mkdir(parents=True,exist_ok=True)
    def download(chunk):
        part=parts/Path(chunk["path"]).name
        if part.exists() and hashlib.sha256(part.read_bytes()).hexdigest()==chunk["sha256"]: return part
        for _ in range(3):
            client.download(prefix+"swb-overnight/results/"+chunk["path"],str(part))
            if hashlib.sha256(part.read_bytes()).hexdigest()==chunk["sha256"]:return part
        raise IOError("Chunk integrity failed")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        paths=list(pool.map(download,entry["chunks"]))
    tmp=dest.with_suffix(".receiving")
    digest=hashlib.sha256()
    with tmp.open("wb") as f:
        for part in paths:
            b=part.read_bytes();digest.update(b);f.write(b)
    if digest.hexdigest()!=entry["sha256"] or tmp.stat().st_size!=entry["size"]:
        raise IOError("Checkpoint integrity failed")
    os.replace(tmp,dest)
    for part in paths:part.unlink()
    event(out,"restorable_checkpoint",path=relative,bytes=entry["size"],sha256=entry["sha256"])
def owner(args):
    name="swb-research-"+datetime.now(timezone.utc).strftime("%m%d-%H%M%S")
    out=ROOT/"raw"/name
    out.mkdir(parents=True)
    for path in ROOT.glob("*.py"):
        compile(path.read_bytes(),str(path),"exec")
    requested_core=Path(args.core)
    core=requested_core
    if args.mode in ("board_study","leader_study","belief_study","seed_replication"):
        from future_rules import paid_study_core
        core=paid_study_core(ROOT/"raw",args.mode)
        if args.mode=="belief_study" and not json.loads((ROOT/"raw/belief-qualification.json").read_bytes())["complete"]:
            raise RuntimeError("Auxiliary trainer did not pass its matched optimizer and replay checks")
    elif core.name=="v61-runtime":
        qualification=json.loads((ROOT/"raw/hand61-validation.json").read_bytes())
        if not qualification["complete"]:raise RuntimeError("Corrected public-hand projection did not qualify")
        core=ROOT/"raw/v61-runtime"
        if hashlib.sha256((core/"src/hand_knowledge.rs").read_bytes()).hexdigest()!=qualification["hand_source"]:
            raise RuntimeError("Public-hand implementation changed after qualification")
    archive=bundle(out,core)
    ledger_path=ROOT/"CU_LEDGER.json"
    ledger=json.loads(ledger_path.read_text());baseline=ledger["events"][0]["account"]["balance"]
    before=meter();start=time.time()
    # Reserve beyond normal shutdown in case a host fails before it can arm the VM.
    remaining=50-(baseline-before["balance"])
    if before["active"] or before["rate"] or remaining<=5 or baseline-before["balance"]>=40 or 24*args.max_rate+5>remaining:
        raise RuntimeError("Admission rejected by idle-account, contingency or review threshold")
    end=min(DEADLINE,start+3600*(args.job_cu-0.2)/args.max_rate)
    if end-start<600:raise RuntimeError("Insufficient time for setup and shutdown")
    contract=dict(start=start,deadline=end,owner_pid=os.getpid(),max_rate=args.max_rate,job_cu=args.job_cu,
                  baseline=baseline,before=before["balance"],gpu="T4",session=name,mode=args.mode,requested_decisions=args.decisions,
                  requested_runtime=requested_core.name,actual_runtime=core.name)
    atomic(out/"contract.json",contract)
    ledger["events"].append(dict(phase="requested",session=name,account=before,contract=contract))
    atomic(ledger_path,ledger)
    watcher=subprocess.Popen([sys.executable,__file__,"--guard",name,str(out)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL,start_new_session=True)
    foreground=None
    kernel_log=None
    try:
        r=cli("new","-s",name,"--gpu","T4",timeout=150)
        if r.returncode:raise RuntimeError("Allocation failed: "+safe(r.stdout))
        boot=(ROOT/"cloud_boot.py").read_text()
        a=meter();event(out,"allocated",account=a)
        if a["active"]!=1 or not 0<a["rate"]<=args.max_rate:raise RuntimeError("Unverified price")
        actual_deadline=min(end,start+3600*(args.job_cu-0.2)/a["rate"])
        archive_digest=hashlib.sha256(archive.read_bytes()).hexdigest()
        command=f"\nimport hashlib\nfile='/content/swb-research-source.tar.gz'\nassert hashlib.sha256(Path(file).read_bytes()).hexdigest()=={archive_digest!r}\nlaunch(file,{actual_deadline-80},{args.mode!r},{args.decisions})"
        prelude=""
        chunks=[]
        if args.resume:
            cp=Path(args.resume)
            previous=json.loads((cp.parent/"run.json").read_bytes())
            resume_cfg={"config":previous["config"],"update":int(cp.stem.split("-")[-1]),"bytes":cp.stat().st_size}
            digest=hashlib.sha256()
            with cp.open("rb") as f:
                while block:=f.read(4*1024*1024):
                    label=f"swb-resume-{len(chunks):04d}.bin"
                    local=out/label
                    local.write_bytes(block);digest.update(block);chunks.append((label,local))
            resume_cfg["sha256"]=digest.hexdigest()
            atomic(out/"resume-receipt.json",resume_cfg)
            prelude="\nfrom pathlib import Path\nimport hashlib,json\nroot=Path('/content/swb-overnight');root.mkdir(exist_ok=True)\n"
            prelude+=f"pieces={[label for label,path in chunks]!r}\nh=hashlib.sha256()\nwith (root/'resume.pt').open('wb') as dest:\n    for piece in pieces:\n        b=(Path('/content')/piece).read_bytes();h.update(b);dest.write(b)\nassert h.hexdigest()=={digest.hexdigest()!r}\n(root/'resume.json').write_text({json.dumps(resume_cfg)!r})\n"
        ticket=name+"-"+archive_digest
        transfer_deadline=min(actual_deadline-150,time.time()+(480 if chunks else 240))
        stage=f"\narm({end})\nawait_payload('/content',{ticket!r},{transfer_deadline})\n"
        cell=out/"cell.py";cell.write_text(boot+stage+prelude+command)
        kernel_log=(out/"foreground.log").open("w")
        foreground=subprocess.Popen([CLI,"--no-public-api","exec","-s",name,"--timeout",str(max(120,int(actual_deadline-time.time()))),"-f",str(cell)],
                      stdin=subprocess.DEVNULL,stdout=kernel_log,stderr=subprocess.STDOUT,env={**os.environ,"TERM":"dumb","NO_COLOR":"1"})
        # One foreground kernel invocation owns both the release timer and the training.
        # Discover its /content mapping and confirm the timer before transferring the source.
        client=ContentsClient(state.get_session(name))
        prefix=None
        for attempt in range(45):
            for candidate in ("","content/"):
                try:
                    client.download(candidate+"swb-research-marker",str(out/"marker"))
                    if (out/"marker").read_text()==ticket:
                        prefix=candidate;break
                except FileNotFoundError:pass
            if prefix is not None:break
            if foreground.poll() is not None or (out/"terminate").exists():break
            time.sleep(2)
        if prefix is None:raise RuntimeError("Single foreground kernel did not acknowledge its release timer")
        event(out,"foreground_guard_ready",account=meter())
        client.upload(str(archive),prefix+"swb-research-source.tar.gz")
        def upload_piece(pair):
            label,path=pair
            for attempt in range(3):
                try:client.upload(str(path),prefix+label);break
                except Exception:
                    if attempt==2:raise
        if chunks:
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(upload_piece,chunks))
        ready=out/"payload-ready";ready.write_text(ticket)
        client.upload(str(ready),prefix+"swb-research-ready")
        for _,local in chunks:local.unlink()
        acknowledged=False
        for attempt in range(16):
            try:
                client.download(prefix+"swb-overnight/started.json",str(out/"started.json"));acknowledged=True;break
            except FileNotFoundError:pass
            if foreground.poll() is not None:break
            time.sleep(3)
        if not acknowledged:raise RuntimeError("Foreground computation did not start; see foreground.log")
        event(out,"compute_started",source=archive_digest,account=a)
        known={}
        retries=0
        while not (out/"terminate").exists() and time.time()<actual_deadline-50:
            try:
                # CLI session lookup renews the short-lived runtime proxy credential.
                client=ContentsClient(state.get_session(name))
                finished=False
                try:
                    client.download(prefix+"swb-overnight/finish.json",str(out/"finish.json"))
                    finished=True
                except FileNotFoundError:pass
                try:
                    client.download(prefix+"swb-overnight/work.log",str(out/"work.log"))
                    client.download(prefix+"swb-overnight-index.json",str(out/"index.json"))
                except FileNotFoundError:
                    if known:raise ConnectionError("Previously accessible artifact index is missing after credential refresh")
                if (out/"index.json").exists():
                    data=json.loads((out/"index.json").read_text())
                    for entry in sorted(data["files"],key=lambda x:(x["path"].endswith(".pt"),x["path"])):
                        key=entry["path"]
                        version=(entry["size"],entry.get("mtime_ns",data["time"]))
                        if known.get(key)==version:continue
                        retrieve(client,prefix,out,entry);known[key]=version
                if finished:
                    event(out,"worker_exit",result=json.loads((out/"finish.json").read_text()))
                    if json.loads((out/"finish.json").read_text())["code"]:raise ChildProcessError("See collected work.log")
                    break
                retries=0
            except ChildProcessError:raise
            except Exception as e:
                retries+=1;event(out,"export_retry",error=type(e).__name__)
                if retries>=4:raise
            time.sleep(14)
    except Exception as e:
        event(out,"failed",error=safe(str(e)))
        raise
    finally:
        (out/"terminate").touch()
        after=stop(name,out)
        atomic(out/"released.json",after)
        if foreground is not None and foreground.poll() is None:
            foreground.terminate()
        if kernel_log is not None:kernel_log.close()
        ledger=json.loads(ledger_path.read_text())
        ledger["events"].append(dict(phase="released",session=name,account=after,delta=before["balance"]-after["balance"]))
        ledger["total_from_baseline"]=baseline-after["balance"]
        atomic(ledger_path,ledger)
        print("Verified release",name,after,"total CU",ledger["total_from_baseline"],flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--guard",nargs=2);p.add_argument("--core");p.add_argument("--job-cu",type=float,default=4.8)
    p.add_argument("--max-rate",type=float,default=1.6);p.add_argument("--decisions",type=int,default=1048576)
    p.add_argument("--resume")
    p.add_argument("--mode",choices=["profile","pilot","learn","precision","obsstudy","resume_pilot","memory_study","scale_small","scale_small_resume","board_study","leader_study","belief_study","seed_replication"],default="pilot")
    args=p.parse_args()
    if args.guard:guard(args.guard[0],Path(args.guard[1]))
    else:owner(args)
