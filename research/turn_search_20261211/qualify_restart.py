"""Check exact optimizer continuation across complete-game update boundaries on CPU."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import sys
import torch
from experiment import save_json
ROOT=Path(__file__).resolve().parent
def equal(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(equal(v,w) for v,w in zip(a,b))
    return a==b
def run():
    with TemporaryDirectory(prefix="swb-turn-restart-") as tmp:
        path=Path(tmp)
        def train(dest,count,*extra):
            cmd=[sys.executable,"-B","-u",str(ROOT/"experiment.py"),"train","--mode","turn","--parent",str(ROOT/"raw/parent.pt"),
                 "--out",str(path/dest),"--device","cpu","--threads","1","--games","2","--updates",str(count),
                 "--seed","701","--epochs","1","--minibatches","4","--restart-every","1",*map(str,extra)]
            with (ROOT/"raw"/("restart-"+dest+".log")).open("w") as f:
                subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
        train("continuous",2)
        train("first",1)
        train("resumed",2,"--resume-state",path/"first/restart-0001.pt")
        def file(label,kind):
            return torch.load(path/label/(kind+"-0002.pt"),map_location="cpu",weights_only=False)
        first,second=file("continuous","weights"),file("resumed","weights")
        assert equal(first,second)
        first,second=file("continuous","restart"),file("resumed","restart")
        for k in ("update","optimizer","scaler","shuffle_rng","cpu_rng","cuda_rng","next_opening_offset","guard","contract"):
            assert equal(first[k],second[k]),k
        games=lambda name:[json.loads(r) for r in (path/name/"games.jsonl").read_text().splitlines() if json.loads(r)["update"]==2]
        assert games("continuous")==games("resumed")
        save_json(ROOT/"raw/restart-qualification.json",dict(complete=True,mode="turn",device="cpu",cases=2,opening_offset=4,
                 compared=["all neural tensors","plan weights","optimizer slots","numpy minibatch RNG","torch RNG","sampled action digests","opening digests","outcomes"]))
if __name__=="__main__":run()

