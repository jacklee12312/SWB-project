"""Verify one original-configuration PPO update on a different CUDA device only after all registered local GPU work."""
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from runtime import sha
from train import atomic_json

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
LATEST=datetime.fromisoformat("2026-12-10T08:13:00+08:00").timestamp()
STOP=datetime.fromisoformat("2026-12-10T08:20:30+08:00").timestamp()


def is_free():
    p=RAW/"board-clock-ppo-profile.json"
    if not p.exists():return False
    profile=json.loads(p.read_bytes())
    if profile.get("admitted") and profile.get("complete_pairs",0)<4:return False
    return all((RAW/name/"summary.json").is_file() for name in ("tiny-extended","clock-ppo-command","clock-ppo-turn"))


def run():
    source,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");dest=RAW/"small-t4-to-3050"
    design=dict(parent=sha(source),original=source.relative_to(LAB).as_posix(),registered_utc=datetime.now(timezone.utc).isoformat(),
                expected_decisions=8192,expected_successful_adam_steps=32,full_training_exposure=10002432,
                protocol="Restore original v4b T4 10M full checkpoint on local RTX 3050: same seed, optimizer, historical opponents, 512x16 rollout and two PPO epochs of minibatch 512. One true full update. Begin only after Tiny, both discount arms and earlier local profile have finished, by 08:13 (Beijing); stop by 08:20:30. Local only. CUDA numerics need not agree across GPU model/library.")
    atomic_json(RAW/"cross-gpu-restoration-design.json",design)
    while time.time()<LATEST and not is_free():time.sleep(min(25,max(0,LATEST-time.time())))
    report=RAW/"cross-gpu-restoration.json"
    if time.time()>=LATEST or not is_free():
        atomic_json(report,dict(admitted=False,reason="other registered GPU workload did not clear by 08:13",design=design));return
    args=[sys.executable,"-B","train.py","--size","small","--device","cuda","--precision","fp16","--deck-view","remaining",
          "--envs","512","--threads","4","--torch-threads","2","--horizon","16","--epochs","2","--minibatch","512","--history","24",
          "--seed","41","--lr","0.0001","--opponent-fraction","0.2","--history-pool","2","--snapshot-every","64","--warmup","0",
          "--checkpoint","--updates","1","--save-every","1","--resume",str(source),"--out",str(dest)]
    env=dict(os.environ,SWB_CORE_ROOT=str(RAW/"validation-runtime"))
    with (RAW/"cross-gpu-restoration-run.log").open("w",encoding="utf-8") as out:
        try:
            proc=subprocess.run(args,cwd=LAB,env=env,stdout=out,stderr=subprocess.STDOUT,timeout=max(1,STOP-time.time()))
            rc=proc.returncode
        except subprocess.TimeoutExpired:rc=124
    if rc:
        failure=(RAW/"cross-gpu-restoration-run.log").read_text(encoding="utf-8",errors="replace").splitlines()[-6:]
        atomic_json(report,dict(admitted=True,complete=False,status=rc,diagnostic=failure,design=design));return
    run=json.loads((dest/"run.json").read_bytes());summary=json.loads((dest/"summary.json").read_bytes());last=json.loads((dest/"latest.json").read_bytes())
    assert run["resumed_at_update"]==1221 and run["resumed_checkpoint_sha256"]==design["parent"]
    assert last["update"]==1222 and last["decisions"]==10010624
    assert summary["timed"]["decisions"]==8192 and summary["timed"]["optimizer_steps"]==32 and summary["actor_max_weight_change"]>0
    atomic_json(report,dict(admitted=True,complete=True,new_checkpoint=(dest/last["path"]).relative_to(LAB).as_posix(),
        checkpoint_sha256=sha(dest/last["path"]),hardware=run["hardware"],full_rate=summary["full_ppo_decisions_per_s"],
        peak_memory_bytes=summary["peak_allocated_bytes"],optimizer_steps=summary["timed"]["optimizer_steps"],episodes=summary["timed"]["episodes"],
        newer_coordinate=last["decisions"],actor_max_weight_change=summary["actor_max_weight_change"],design=design))


if __name__=="__main__":run()
