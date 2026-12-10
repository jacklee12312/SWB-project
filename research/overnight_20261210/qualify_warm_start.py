"""Run a real new-rules PPO warm start from the final 10M checkpoint and verify exact CPU continuation."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import torch
from runtime import sha
from train import atomic_json,engine_resume_id

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def tree_equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(tree_equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(tree_equal(v,w) for v,w in zip(a,b))
    return a==b


def run(tag="pov9"):
    if tag not in ("pov9","pov91"):raise ValueError(tag)
    label="v9" if tag=="pov9" else "v91"
    parent,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    latest=RAW/(tag+"-runtime");other=RAW/("live82-runtime" if tag=="pov9" else "pov9-runtime")
    params=["--size","small","--history","24","--deck-view","remaining","--device","cpu","--precision","fp32",
            "--envs","16","--horizon","8","--epochs","2","--minibatch","32","--threads","2","--torch-threads","2",
            "--seed","283973","--opponent-fraction","0.25","--history-pool","2","--snapshot-every","2","--warmup","0","--deterministic","--checkpoint"]
    def execute(dest,updates,extra,core=latest,expected=None,log=None):
        if expected is None and (dest/"summary.json").is_file():return
        args=[sys.executable,"-B","train.py","--out",str(dest),"--updates",str(updates),"--save-every",str(updates),*params,*map(str,extra)]
        env=dict(os.environ,SWB_CORE_ROOT=str(core))
        r=subprocess.run(args,cwd=LAB,env=env,text=True,encoding="utf-8",errors="replace",stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=450)
        record=RAW/(log or (dest.name+".log"));record.write_text(r.stdout,encoding="utf-8")
        if expected:assert r.returncode and expected in r.stdout,(r.returncode,r.stdout[-1000:])
        else:assert not r.returncode,(r.returncode,r.stdout[-1000:])
    first=RAW/f"migration-10m-{label}-fresh";resume=RAW/f"migration-10m-{label}-resumed"
    execute(first,2,["--initialize-base",parent,"--keep-initial"])
    def load(path):return torch.load(path,map_location="cpu",weights_only=False)
    initial=load(first/"update-0000000.pt");p=load(parent)
    assert tree_equal(initial["model"],p["model"]) and not initial["optimizer"]["state"] and not initial["pool"] and initial["optimizer_steps"]==0
    assert all(not h for h in initial["env"]["actions"]) and initial["env"]["digest"]!=p["env"]["digest"]
    p_sha=sha(parent);old_steps=p["optimizer_steps"]
    assert initial["spec"]["weights_only_parent"]==p_sha and p["update"]==1221 and initial["engine_resume_id"]==engine_resume_id(latest)
    del initial,p
    cp=first/"update-0000002.pt";execute(resume,1,["--resume",cp])
    with TemporaryDirectory(prefix="swb-warmstart-check-") as temp:
        tmp=Path(temp);continuous=tmp/"continuous";execute(continuous,3,["--initialize-base",parent],log=f"migration-10m-{label}-uninterrupted.log")
        a=load(continuous/"update-0000003.pt");b=load(resume/"update-0000003.pt")
        for k in ("model","optimizer","pool","spec","env","torch_cpu","python_random","np_generator","engine_resume_id"):
            assert tree_equal(a[k],b[k]),k
        for k in ("assignment","learner_seat"):assert (a[k]==b[k]).all()
        assert a["optimizer_steps"]==b["optimizer_steps"]==24
        reject_prefix="migration-10m" if tag=="pov9" else "migration-10m-"+label
        execute(tmp/"reject-rules",1,["--resume",cp],core=other,expected="different engine rules",log=reject_prefix+"-reject-rules.log")
        bad=tmp/"bad-query-map.pt";state=load(parent);torch.save(dict(spec=dict(state["spec"],rule_queries="changed")),bad);del state
        execute(tmp/"reject-mapping",1,["--initialize-base",bad],expected="Incompatible parent rule query mapping",log=reject_prefix+"-reject-mapping.log")
        execute(tmp/"reject-both",1,["--initialize-base",parent,"--resume",cp],expected="either resume or fresh weights-only",log=reject_prefix+"-reject-both.log")
    target=resume/"update-0000003.pt";assert sha(parent)==p_sha
    first_result=json.loads((first/"summary.json").read_bytes());assert first_result["actor_max_weight_change"]>0
    atomic_json(RAW/f"migration-10m-{label}-qualification.json",dict(complete=True,runtime=tag,parent=parent.relative_to(LAB).as_posix(),parent_sha256=p_sha,
        inherited_exposure=10002432,old_optimizer_steps=old_steps,fresh_decisions=384,new_optimizer_steps=24,fresh_environment_count=16,
        preserved_all_model_tensors=True,reset_optimizer_and_inflight_positions=True,exact_cpu_continuation=True,
        matched=["model","optimizer","pool","spec","env","assignment","learner_seat","torch_cpu","python_random","np_generator"],
        early_rejections=["wrong source digest on full resume","different public rule query vocabulary","simultaneous resume and weights-only initialization"],
        engine_source=engine_resume_id(latest),actor_max_weight_change=first_result["actor_max_weight_change"],
        checkpoint=target.relative_to(LAB).as_posix(),checkpoint_sha256=sha(target),training_code=sha(LAB/"train.py"),
        scope="FP32 CPU, fresh legal games under v9 engine, policy retains its v4b 2816B model projection. Three genuine PPO updates with environment rewards and GAE. The new run has its own 384-decision coordinate. No CUDA bitwise parity or strength change claimed."))


if __name__=="__main__":run(*sys.argv[1:])
