"""Save deployable fitted clock weights and compare normal constructed game outcomes."""
import json
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
import torch

from board_clock_deployment import listener_ids
from board_clock_policy import BoardClockPolicy
from evaluate import load_weights
from model import card_features
from paired_progress import score_changes
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
LAB=RAW.parent


def run():
    root=core_root();core=load_engine();bundle=json.loads((root/"data/bundle.json").read_bytes())
    printed=card_features(bundle)
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    base,_=load_weights(ref,printed,"cpu")
    source=torch.load(ref,map_location="cpu",weights_only=False)
    allpaths={"parent":ref};receipt={}
    for mode in ("masked","visible"):
        hfile=RAW/f"board-clock-{mode}-readout.pt";head=torch.load(hfile,map_location="cpu",weights_only=True)
        assert head["parent"]==sha(ref)
        net=BoardClockPolicy(base,mode=="visible").eval()
        with torch.no_grad():
            for k,v in net.named_parameters():
                if k in head["weights"]:v.copy_(head["weights"][k])
        net.requires_grad_(False)
        for gate in ([False,True] if mode=="visible" else [False]):
            name=mode+("-gated" if gate else "")
            spec=dict(source["spec"],board_clock=mode,board_clock_source=sha(root/"src/board_history.rs"),
                      board_clock_policy=sha(LAB/"board_clock_policy.py"),weights_only_parent=sha(ref))
            if gate:spec["board_clock_gate"]="own_public_listener"
            path=RAW/f"board-clock-{name}.weights.pt"
            torch.save(dict(spec=spec,update=source["update"],model=net.state_dict(),fitted_head=sha(hfile)),path)
            restored,u=load_weights(path,printed,"cpu");assert u==source["update"]
            if gate:assert set(listener_ids(bundle))
            allpaths[name]=path;receipt[name]=dict(checkpoint=path.name,sha=sha(path),parameters=sum(p.numel() for p in net.parameters()),mode=mode,gate=gate)
    del source
    atomic_json(RAW/"board-clock-transfer-contract.json",dict(native=sha(core.__file__),parameters=receipt,printed_eligible_ids=sorted(listener_ids(bundle)),
        primary="Each of the two learned policies and the deployment gate versus the same frozen board opponent in 448 ordinary games, with a freshly replayed parent baseline. Common fresh seed 43817513. Aggregate matched within normal deck opportunity and seat; these ordinary episodes are independent of the tactical validation."))

    def evaluate(item):
        name,path=item;result=RAW/f"board-clock-arena-{name}.json"
        if not result.is_file():
            command=[sys.executable,"-B","evaluate.py","--checkpoint",str(path),"--opponent","board","--device","cpu",
                     "--seeds","8","--seed","43817513","--threads","2","--batch","56","--behavior","--out",str(result)]
            with result.with_suffix(".log").open("w") as log:
                subprocess.run(command,cwd=LAB,env=os.environ,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=4200)
        return name,json.loads(result.read_bytes())
    with ThreadPoolExecutor(max_workers=2) as pool:results=dict(pool.map(evaluate,allpaths.items()))
    changes={k:score_changes(results["parent"],v) for k,v in results.items() if k!="parent"}
    atomic_json(RAW/"board-clock-transfer.json",dict(native=sha(core.__file__),changes=changes,
        source={k:f"board-clock-arena-{k}.json" for k in results}))


if __name__=="__main__":run()
