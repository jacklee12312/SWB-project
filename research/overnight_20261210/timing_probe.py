"""Fenced diagnostic pass. Its stage times are kept separate from normal throughput."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import EntityPolicy,SIZES,card_features
from runtime import Matches,core_root
from train import atomic_json

def profile(a):
    torch.set_num_threads(2);torch.manual_seed(41)
    device=torch.device("cuda")
    env=Matches(41,a.envs,2)
    printed=card_features(json.loads((core_root()/"data/bundle.json").read_bytes()))
    model=EntityPolicy(printed,SIZES[a.size]).to(device).eval()
    dtype={"fp16":torch.float16,"bf16":torch.bfloat16,"fp32":None}[a.precision]
    stream=torch.cuda.current_stream()
    rows=[]
    def call(name,fun,record):
        start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True)
        stream.synchronize();host=time.perf_counter();start.record(stream)
        result=fun()
        enqueue=time.perf_counter();end.record(stream);end.synchronize();finish=time.perf_counter()
        if record:
            rows.append(dict(stage=name,cpu_call_ms=(enqueue-host)*1000,additional_fence_ms=(finish-enqueue)*1000,
                             wall_ms=(finish-host)*1000,device_event_ms=start.elapsed_time(end)))
        return result
    for it in range(a.steps+4):
        record=it>=4
        with torch.inference_mode():
            ob,mask=call("upload_observation_and_mask",lambda:(torch.as_tensor(env.obs,device=device),torch.as_tensor(env.mask,device=device)),record)
            def act():
                with (torch.autocast("cuda",dtype=dtype) if dtype else nullcontext()):
                    return model(ob)
            logits,_=call("model_forward",act,record)
            chosen=call("legal_mask_and_sample",lambda:torch.distributions.Categorical(logits=logits.masked_fill(~mask.bool(),-1e9),validate_args=False).sample(),record)
            actions=call("download_action",lambda:chosen.cpu().numpy(),record)
        t=time.perf_counter();env.step(actions)
        if record: rows.append(dict(stage="environment",wall_ms=1000*(time.perf_counter()-t)))
    sums={}
    for row in rows:
        values=sums.setdefault(row["stage"],{})
        for name,v in row.items():
            if name!="stage": values[name]=values.get(name,0)+v/a.steps
    atomic_json(a.out,dict(envs=a.envs,steps=a.steps,model=a.size,precision=a.precision,gpu=torch.cuda.get_device_name(),
                    interpretation="Per decision batch; device event and CPU wall overlap. Forced fences alter throughput.",mean_ms=sums,raw=rows))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);p.add_argument("--envs",type=int,default=128)
    p.add_argument("--steps",type=int,default=32);p.add_argument("--size",default="small");p.add_argument("--precision",default="fp16")
    profile(p.parse_args())
