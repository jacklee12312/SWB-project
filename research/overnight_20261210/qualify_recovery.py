"""Verify the last durable Small checkpoint against its remote receipt and reproduce all 512 actor views."""
import json
from pathlib import Path

import torch

from runtime import Matches, sha
from train import atomic_json

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"


def main():
    torch.set_num_threads(2)
    phase=RAW/"swb-research-1209-151913"
    folder=phase/"results/scale-learn"
    cp=sorted(folder.glob("update-*.pt"))[-1]
    receipts=[json.loads(line) for p in phase.glob("*.jsonl") for line in p.read_text().splitlines()]
    receipt=next(e for e in receipts if e.get("stage")=="restorable_checkpoint" and e["path"].endswith(cp.name))
    digest=sha(cp)
    assert receipt["sha256"]==digest and receipt["bytes"]==cp.stat().st_size
    payload=torch.load(cp,map_location="cpu",weights_only=False)
    spec=payload["spec"]; count=0
    for group in (payload["model"],*payload["pool"].values(),*payload["optimizer"]["state"].values()):
        for tensor in group.values():
            if torch.is_tensor(tensor):
                assert torch.isfinite(tensor).all()
                count+=1
    assert sha(ROOT/"model.py")==spec["model_source"]
    assert sha(ROOT/"policy_input.py")==spec["input_adapter"]
    updates=[json.loads(line) for line in (folder/"updates.jsonl").read_text().splitlines()]
    batch=spec["envs"]*spec["horizon"];durable=payload["update"]
    assert all(b["update"]==a["update"]+1 for a,b in zip(updates,updates[1:]))
    assert payload["optimizer_steps"]==durable*batch//spec["minibatch"]*spec["epochs"]
    assert "non-finite" in (phase/"results/scale-learn.log").read_text() and json.loads((phase/"finish.json").read_bytes())["code"]==1
    env=Matches(spec["seed"],spec["envs"],2,replay=payload["env"],anti_loop=spec["anti_loop"])
    history=payload["env"]["actions"]
    assert env.digest()==payload["env"]["digest"]
    atomic_json(RAW/"small-scale-recovery.json",dict(ready=True,checkpoint=cp.relative_to(ROOT).as_posix(),sha256=digest,
        bytes=cp.stat().st_size,finite_model_opponent_and_adam_tensors=count,scaler=payload["scaler"],optimizer_steps=payload["optimizer_steps"],
        actor_views_reconstructed=len(history),commands_replayed=sum(map(len,history)),view_digest=env.digest(),batch=batch,
        durable_update=durable,durable_steps=durable*batch,last_logged_update=updates[-1]["update"],last_logged_steps=updates[-1]["update"]*batch,
        last_logged=updates[-1],discarded_completed_updates=updates[-1]["update"]-durable,source=phase.relative_to(ROOT).as_posix(),
        diagnosis="Finite restored model and Adam state, large FP16 loss scale, then nonfinite gradient norm. Original failing minibatch was not retained. The controlled FP16 test reproduces and recovers the scale-overflow mechanism; the historical root cause remains inferred."))


if __name__=="__main__":main()
