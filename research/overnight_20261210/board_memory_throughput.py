"""Paired CPU-native timing for public tracking overhead and for the additional 112 bytes."""
import hashlib
import itertools
import json
import multiprocessing as mp
import os
from pathlib import Path
import time
import numpy as np

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"
ARMS={"v7_binary_v7_input":("pov7",7),"v8_binary_v7_input":("pov8",7),"v8_binary_v8_input":("pov8",8)}


def worker(pipe,arm):
    tag,version=ARMS[arm];os.environ["SWB_CORE_ROOT"]=str(RAW/(tag+"-runtime"))
    from runtime import Matches,load_engine,sha
    engine=load_engine();pipe.send(dict(binding=sha(engine.__file__),size=getattr(engine,f"OBS_V{version}_SIZE")))
    while True:
        task=pipe.recv()
        if task is None:return
        seed,n,horizon=task
        b=Matches(seed,n,4,observation_version=version);gen=np.random.default_rng(seed+701)
        digest=hashlib.sha256();native=host=episodes=0
        for _ in range(horizon):
            begin=time.perf_counter_ns()
            moves=(gen.random(size=b.mask.shape)*b.mask).argmax(1).astype(np.int64)
            host+=time.perf_counter_ns()-begin
            digest.update(b.obs[:,:3060].tobytes());digest.update(b.mask.tobytes());digest.update(b.seat.tobytes());digest.update(moves.tobytes())
            begin=time.perf_counter_ns()
            b.games.step_rl_into(moves,b.obs.ravel(),b.oracle.ravel(),b.mask.ravel(),b.reward,b.done,b.seat,
                anti_loop=False,observation_version=version)
            native+=time.perf_counter_ns()-begin
            digest.update(b.done.tobytes());digest.update(b.reward.tobytes());episodes+=int(b.done.sum())
        b.check()
        pipe.send(dict(native_s=native/1e9,chooser_s=host/1e9,decisions=n*horizon,ends=episodes,digest=digest.hexdigest()))


def run():
    from train import atomic_json
    from runtime import sha
    from statistics import median
    ctx=mp.get_context("spawn");workers={};connections={};bindings={};blocks=[]
    try:
        for arm in ARMS:
            parent,child=ctx.Pipe();proc=ctx.Process(target=worker,args=(child,arm));proc.start();child.close()
            workers[arm]=proc;connections[arm]=parent;bindings[arm]=parent.recv()
            connections[arm].send((392120,196,16));parent.recv()
        # All six operand orders, twice. The three arms in a block have identical trajectories.
        for rep,order in enumerate(list(itertools.permutations(ARMS))*2):
            seed=392220+rep;rows={}
            for arm in order:
                connections[arm].send((seed,196,128));rows[arm]=connections[arm].recv()
            assert len({r["digest"] for r in rows.values()})==1
            blocks.append(dict(seed=seed,order=order,arms=rows));print(rep+1,flush=True)
    finally:
        for p in connections.values():p.send(None)
        for w in workers.values():w.join(10)
    a,b,c=ARMS
    rates={name:sum(z["arms"][name]["decisions"] for z in blocks)/sum(z["arms"][name]["native_s"] for z in blocks) for name in ARMS}
    pairs={}
    for left,right in ((b,a),(c,b),(c,a)):
        ratios=np.array([r["arms"][left]["native_s"]/r["arms"][right]["native_s"] for r in blocks])
        ids=np.random.default_rng(8391).integers(0,len(blocks),(10000,len(blocks)))
        pairs[left+"_over_"+right]=dict(median_time_ratio=median(ratios),paired_block_median_95=np.quantile(np.median(ratios[ids],axis=1),[.025,.975]).tolist())
    atomic_json(RAW/"pov8-native-throughput.json",dict(bindings=bindings,rates_native_decisions_s=rates,relative_native_time=pairs,blocks=blocks,
        scope="Local 196 environments, four native worker threads, 128 commands per environment per block. Separate resident workers per binding, no arms run simultaneously, 12 blocks with all six operand orders twice. Times cover step_rl_into including native resolution, autoreset, encoding and writes to preallocated host buffers. Mask chooser, hashing, Python interface startup, neural inference and optimizer excluded. Background local training and evaluations continued. Within-block 3060-byte prefix, action, mask, turn owner, reward and ending hashes matched."))


if __name__=="__main__":run()
