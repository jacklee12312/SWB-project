"""Compare an uninterrupted CUDA trajectory with a fresh process restoring its midpoint on the same VM."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import torch
from train import atomic_json

def compare(first,second):
    def state(path):return torch.load(path,map_location="cpu",weights_only=False)
    a,b=state(first),state(second)
    def maxdiff(x,y):return max((float((x[k].float()-y[k].float()).abs().max()) for k in x),default=0.)
    drift=maxdiff(a["model"],b["model"])
    opt_a=a["optimizer"]["state"];opt_b=b["optimizer"]["state"]
    opt=max((maxdiff(opt_a[k],opt_b[k]) for k in opt_a),default=0.)
    ra,rb=a["torch_cuda"],b["torch_cuda"]
    if isinstance(ra,list):gpu_rng=all(torch.equal(x,y) for x,y in zip(ra,rb))
    elif ra is None:gpu_rng=rb is None
    else:gpu_rng=torch.equal(ra,rb)
    return dict(max_weight_absdiff=drift,max_optimizer_tensor_absdiff=opt,
                env_digest_equal=a["env"]["digest"]==b["env"]["digest"],
                cpu_rng_equal=torch.equal(a["torch_cpu"],b["torch_cpu"]),cuda_rng_equal=gpu_rng,
                optimizer_steps_equal=a["optimizer_steps"]==b["optimizer_steps"],updates=[a["update"],b["update"]])

def main(out,device,half):
    rows=[]
    for strict in (False,True):
        with tempfile.TemporaryDirectory() as tmp:
            tmp=Path(tmp);first=tmp/"continuous";second=tmp/"resumed"
            base=[sys.executable,"-B",str(Path(__file__).with_name("train.py")),"--size","tiny","--envs","32",
                  "--horizon","4","--epochs","2","--minibatch","64","--seed","7183","--history","24",
                  "--threads","2","--torch-threads","2","--history-pool","2","--opponent-fraction",".25",
                  "--save-every",str(half),"--snapshot-every",str(max(1,half//2)),"--warmup","0","--checkpoint",
                  "--precision","fp16" if device=="cuda" else "fp32","--device",device]
            if strict:base.append("--deterministic")
            phase="continuous"
            try:
                subprocess.run(base+["--out",str(first),"--updates",str(2*half)],check=True,timeout=320)
                phase="restore"
                subprocess.run(base+["--out",str(second),"--updates",str(half),"--resume",str(first/f"update-{half:07d}.pt")],check=True,timeout=200)
                final=f"update-{2*half:07d}.pt";r=compare(first/final,second/final);r["success"]=True
                fields=("decisions","learner_decisions","episodes","zero_reward_ends","optimizer_steps","loss","entropy","approx_kl","grad_norm")
                u=[json.loads(line) for line in (first/"updates.jsonl").read_text().splitlines()][half:]
                v=[json.loads(line) for line in (second/"updates.jsonl").read_text().splitlines()]
                r["first_divergent_update"]=next((a["update"] for a,b in zip(u,v) if any(a[k]!=b[k] for k in fields)),None)
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
                r=dict(success=False,stage=phase,reason=type(error).__name__)
            rows.append(dict(strict=strict,**r))
            atomic_json(out,dict(device=device,precision="fp16" if device=="cuda" else "fp32",half_updates=half,
                       decisions_per_update=128,rows=rows,scope="Single host and unchanged software stack, separate processes."))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    p.add_argument("--half",type=int,default=24);a=p.parse_args();main(a.out,a.device,a.half)
