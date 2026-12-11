"""Run one paid T4 under the existing audited owner, using this study's own budget and cutoff."""
import argparse
from datetime import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parent
PREV=ROOT.parent/"overnight_20261210"
sys.path.insert(0,str(PREV))
import cloud_owner as managed

def bundle(out,core):
    archive=out/"source.tar.gz"
    with tarfile.open(archive,"w:gz") as tar:
        for rel in ("Cargo.toml","Cargo.lock","src","data/bundle.json","data/observation_queries.json","data/decks/fixtures.json","tests/test_observation_v4.py"):
            tar.add(core/rel,"core/"+rel)
        for path in PREV.glob("*.py"):
            if path.name!="cloud_job.py":
                tar.add(path,"suite/"+path.name)
        for name in ("experiment.py","turn_search.py","test_experiment.py","remote_driver.py","guided.py","end_value.py","natural_batch.py","exact_mode.py","gpu_restart.py","fusion_retry.py"):
            tar.add(ROOT/name,"suite/"+name)
        tar.add(PREV/"raw/fusion-constructed-v63.json","suite/privacy-fixture.json")
        if (ROOT/"raw/end-critic-stream/fit.json").is_file():
            tar.add(ROOT/"raw/end-critic-stream/value.npz","suite/value.npz")
        # Reuse the previous verified Colab GPU/CPython probe, locked Rust
        # build, chunked exporter, and subprocess supervisor. Replace only
        # the old experiment schedule after the startup section.
        setup=(PREV/"cloud_job.py").read_text()
        marker='job("contract",'
        assert setup.count(marker)==1
        code=setup.split(marker)[0]+'from remote_driver import launch\nlaunch(job,OUTPUT,ROOT,remaining,index,MODE)\nindex()\nstage("completed")\n'
        data=code.encode()
        info=tarfile.TarInfo("suite/cloud_job.py");info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
    return archive

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--guard",nargs=2)
    p.add_argument("--core",default=str(PREV/"raw/pov91-runtime"))
    p.add_argument("--mode",choices=["paired_primary","paired_replica","credit_control","continuation_study","guided_study","exact_study","longitudinal","tactical_hybrid","retry_control"],default="paired_primary")
    p.add_argument("--job-cu",type=float,default=9.7)
    p.add_argument("--max-rate",type=float,default=1.4)
    p.add_argument("--decisions",type=int,default=0)
    p.add_argument("--resume-credit-from",type=Path)
    args=p.parse_args()
    if args.guard:
        managed.guard(args.guard[0],Path(args.guard[1]))
        return
    for name in ("local-turn-qualified","local-action-smoke"):
        m=json.loads((ROOT/"raw"/name/"learning.jsonl").read_text().splitlines()[-1])
        if not (m["optimizer_steps"] and m["changed_actor"]>0 and not m["truncations"]):
            raise RuntimeError("Local training qualification failed: "+name)
        if "turn" in name and not (m["committed_continuations"]>=20 and m["simulated_steps"]>0):
            raise RuntimeError("Insufficient genuine within-turn executions")
    tests=(ROOT/"raw/contracts-local.log").read_text(encoding="utf8")
    if "OK" not in tests or "FAILED" in tests:raise RuntimeError("Local contracts pending")
    compact=ROOT/"raw/parent.pt"
    manifest=json.loads((ROOT/"parent.json").read_bytes())
    assert hashlib.file_digest(compact.open("rb"),"sha256").hexdigest()==manifest["compact_sha256"]
    transport=ROOT/"raw/transport"
    transport.mkdir(exist_ok=True)
    cp=transport/"update-0001221.pt"
    if not cp.exists():os.link(compact,cp)
    managed.atomic(transport/"run.json",{"config":{"purpose":"weights-only warm start","parent":manifest}})
    args.resume=str(cp)
    staging=None
    if args.mode in ("guided_study","continuation_study","credit_control","exact_study","tactical_hybrid","retry_control"):
        if args.mode=="guided_study":
            admission=json.loads((ROOT/"raw/guided-admission.json").read_bytes())
            if not admission["admitted"]:raise RuntimeError("Guided pilot did not meet its public development criteria")
        elif args.mode=="exact_study":
            smoke=json.loads((ROOT/"raw/local-exact-smoke/learning.jsonl").read_bytes().splitlines()[-1])
            if not (smoke["optimizer_steps"] and smoke["exact_complete"] and smoke["committed_continuations"]):
                raise RuntimeError("Missing exact-turn local qualification")
        elif args.mode=="continuation_study":
            dev=json.loads((ROOT/"raw/dev-no-forced-end/arena.json").read_bytes())
            smoke=json.loads((ROOT/"raw/local-no-forced-end/learning.jsonl").read_bytes().splitlines()[-1])
            if not dev["complete"] or not smoke["optimizer_steps"] or not smoke["committed_continuations"]:
                raise RuntimeError("Missing no-forced-end deployment or training qualification")
        elif args.mode=="tactical_hybrid":
            stages=[json.loads(r) for r in (ROOT/"raw/local-tactical-hybrid/learning.jsonl").read_text().splitlines()]
            if not (sum(r["optimizer_steps"] for r in stages)>0 and sum(r.get("tactical_winning_queries",0) for r in stages)>0):
                raise RuntimeError("The selective-search training smoke did not produce an actual opportunity")
        elif args.mode=="retry_control":
            pilot=json.loads((ROOT/"raw/cancel-intervention.json").read_bytes())["summary"]
            if pilot["guarded"]["completed"]<=pilot["ordinary"]["completed"]:raise RuntimeError("No recovery demonstrated for the retry control")
            for arm in ("action","no_forced_end"):
                row=json.loads((ROOT/f"raw/local-retry-{arm}/learning.jsonl").read_bytes().splitlines()[-1])
                if not row["optimizer_steps"] or not row["changed_actor"]:raise RuntimeError("Retry training smoke did not update the actor")
        selected={"parent.pt":compact}
        budget_map={}
        seed_list=(701,1301,1901,2501) if args.mode=="credit_control" else ((1901,2501) if args.mode=="tactical_hybrid" else (701,1301))
        for seed in seed_list:
            stage="paired_primary" if seed in (701,1301) else "paired_replica"
            for arm in (("action",) if args.mode in ("tactical_hybrid","retry_control") else ("action","turn")):
                files=[]
                for path in (ROOT/"raw").glob(f"swb-research-*/results/s{seed}-{arm}/weights-0012.pt"):
                    if json.loads((path.parents[2]/"contract.json").read_bytes())["mode"]==stage:files.append(path)
                if len(files)!=1:raise RuntimeError("Need the matched primary checkpoint")
                selected[f"s{seed}-{arm}.pt"]=files[0]
            if args.mode=="retry_control":
                matches=[p for p in (ROOT/"raw").glob(f"swb-research-*/results/s{seed}-no_forced_end/weights-0012.pt")
                         if json.loads((p.parents[2]/"contract.json").read_bytes())["mode"]=="continuation_study"]
                if len(matches)!=1:raise RuntimeError("Missing original search checkpoint for retry evaluation")
                selected[f"s{seed}-no_forced_end.pt"]=matches[0]
            if args.mode=="tactical_hybrid":
                matches=[p for p in (ROOT/"raw").glob(f"swb-research-*/results/s{seed}-turn_clock/weights-0012.pt")
                         if json.loads((p.parents[2]/"contract.json").read_bytes())["mode"]=="credit_control"]
                if len(matches)!=1:raise RuntimeError("Missing turn-credit control for selective training")
                selected[f"s{seed}-turn_clock.pt"]=matches[0]
            if args.mode=="credit_control":
                logs={arm:[json.loads(r) for r in (selected[f"s{seed}-{arm}.pt"].parent/"learning.jsonl").read_text().splitlines()] for arm in ("action","turn")}
                def cost(row,metric):
                    return row["commands"] if metric=="commands" else row["rollout_seconds"]+row["optimizer_seconds"]
                budget_map[str(seed)]={}
                for metric in ("commands","seconds"):
                    target=sum(cost(r,metric) for r in logs["turn"][:12])
                    earlier=[(abs(sum(cost(r,metric) for r in logs["action"][:point])-target),point) for point in (1,4,8,12)]
                    _,point=min(earlier)
                    budget_map[str(seed)][metric]={"decision_point":point,"turn_budget":target,"action_budget":sum(cost(r,metric) for r in logs["action"][:point])}
                    if point!=12:selected[f"s{seed}-action-{point}.pt"]=selected[f"s{seed}-action.pt"].parent/f"weights-{point:04d}.pt"
        staging=tempfile.TemporaryDirectory(prefix="swb-paid-transfer-")
        if args.mode=="guided_study":
            for seed in (701,1301):
                for arm,stage in (("turn_clock","credit_control"),("exact","exact_study"),("no_forced_end","continuation_study")):
                    matches=[p for p in (ROOT/"raw").glob(f"swb-research-*/results/s{seed}-{arm}/weights-0012.pt")
                             if json.loads((p.parents[2]/"contract.json").read_bytes())["mode"]==stage]
                    if len(matches)>1:raise ValueError("Ambiguous held-out model weights")
                    if matches:selected[f"s{seed}-{arm}.pt"]=matches[0]
        folder=Path(staging.name)
        packet=folder/"update-0001221.pt"
        if budget_map:
            managed.atomic(folder/"budget-map.json",budget_map)
            selected["budget-map.json"]=folder/"budget-map.json"
        with tarfile.open(packet,"w") as tf:
            for label,path in selected.items():tf.add(path,arcname=label)
        meta={"config":{"purpose":"matched frozen checkpoints","sha256":{
            key:hashlib.file_digest(p.open("rb"),"sha256").hexdigest() for key,p in selected.items()}}}
        if args.resume_credit_from:
            prior=args.resume_credit_from
            if args.mode!="credit_control" or json.loads((prior/"contract.json").read_bytes())["mode"]!=args.mode:
                raise ValueError("Credit recovery requires a matching previous control session")
            complete=[]
            for seed,points in budget_map.items():
                labels=["CvParent","credit-v-action","plan-v-credit-actors","plan-v-credit-same-search"]
                for point in sorted({v["decision_point"] for v in points.values()}-{12}):
                    labels.extend([f"matched-B12-A{point}-actors",f"matched-B12-A{point}-deployed"])
                files=[prior/"results"/f"s{seed}-eval-{label}/arena.json" for label in labels]
                if all(q.exists() and json.loads(q.read_bytes())["complete"] for q in files):
                    net=prior/"results"/f"s{seed}-turn_clock/weights-0012.pt"
                    if not net.is_file():raise ValueError("Complete arenas but missing credit model")
                    complete.append(int(seed))
            if not complete or len(complete)==len(budget_map):raise ValueError("No partial control allocation to recover")
            meta["config"]["completed_credit_seeds"]=complete
            meta["config"]["recovery_of"]=prior.name
        managed.atomic(folder/"run.json",meta)
        managed.atomic(ROOT/"raw"/(args.mode+"-transport.json"),dict(meta,bytes=packet.stat().st_size))
        args.resume=str(packet)
    (ROOT/"cloud_boot.py").write_bytes((PREV/"cloud_boot.py").read_bytes())
    managed.ROOT=ROOT
    managed.__file__=str(Path(__file__).resolve())
    managed.DEADLINE=datetime.fromisoformat("2026-12-11T08:22:00+08:00").timestamp()
    managed.bundle=bundle
    try:managed.owner(args)
    finally:
        if staging is not None:staging.cleanup()

if __name__=="__main__": main()

