"""Verify a saved Adam/AMP state actually produces the same next sampled T4 game update."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import torch
from experiment import save_json
def run(root,parent,out):
    with TemporaryDirectory(prefix="swb-gpu-continue-") as scratch:
        tmp=Path(scratch)
        def update(name,total,resume=None):
            args=[sys.executable,"-B","-u",str(root/"experiment.py"),"train","--mode","turn","--parent",str(parent),
                  "--out",str(tmp/name),"--device","cuda","--games","2","--updates",str(total),"--epochs","1","--minibatches","4",
                  "--seed","701","--threads","2","--restart-every","1"]
            if resume:args+=["--resume-state",str(resume)]
            subprocess.run(args,check=True)
        update("continuous",2);update("split",1);update("restored",2,tmp/"split/restart-0001.pt")
        def load(where,tag):return torch.load(tmp/where/(tag+"-0002.pt"),map_location="cpu",weights_only=False)
        x,y=load("continuous","weights"),load("restored","weights")
        deltas=[float((x["model"][k].float()-v.float()).abs().max()) for k,v in y["model"].items()]
        a,b=load("continuous","restart"),load("restored","restart")
        def games(tag):return [json.loads(s) for s in (tmp/tag/"games.jsonl").read_text().splitlines() if json.loads(s)["update"]==2]
        opts=[float((a["optimizer"]["state"][k][name].float()-av.float()).abs().max())
              for k,v in b["optimizer"]["state"].items() for name,av in v.items() if torch.is_tensor(av)]
        check=dict(tensor_max_delta=max(deltas),optimizer_max_delta=max(opts),plan_max_delta=float((x["plan_weights"]-y["plan_weights"]).abs().max()),
                   paired_trajectories_equal=games("continuous")==games("restored"),scaler_equal=a["scaler"]==b["scaler"],
                   minibatch_rng_equal=a["shuffle_rng"]==b["shuffle_rng"],cuda_rng_equal=torch.equal(a["cuda_rng"],b["cuda_rng"]),
                   opening_cursor_equal=a["next_opening_offset"]==b["next_opening_offset"]==4,device=torch.cuda.get_device_name())
        check["passed"]=all(check[k] for k in ("paired_trajectories_equal","scaler_equal","minibatch_rng_equal","cuda_rng_equal","opening_cursor_equal")) and max(check[k] for k in ("tensor_max_delta","optimizer_max_delta","plan_max_delta"))<1e-5
        save_json(out,check)
        if not check["passed"]:raise RuntimeError("GPU continuation exceeded the audited tolerance")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--parent",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(Path(__file__).resolve().parent,a.parent,a.out)

