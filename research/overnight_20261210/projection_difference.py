"""Compare whole actor inputs along held-fixed real games and run the same network on every changed input."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

from runtime import Matches,core_root,sha


def stage(args):
    bank=np.load(args.data);action_trace=bank["actions"]
    n=49;trials=int(bank["trials"]);completed=np.zeros(n,np.int32);dig=hashlib.sha256()
    pairs=[(i,j) for i in range(7) for j in range(7)]
    env=Matches(int(bank["seed"]),n,3,pairs=pairs,observation_version=6)
    tmp=args.temporary
    signatures=tmp/"signature.npy";diff=tmp/"changed.npz"
    sig=np.empty((len(action_trace),n,16),dtype=np.uint8) if args.stage=="baseline" else None
    if args.stage=="revised":sig=np.load(signatures,mmap_mode="r")
    if args.stage=="recover":
        delta=np.load(diff);which={tuple(map(int,p)) for p in delta["indices"]}
    indices=[];inputs=[];masks=[];games=[];nsteps=0
    for t,moves in enumerate(action_trace):
        active=np.flatnonzero(completed<trials);nsteps+=len(active)
        for j in active:
            if args.stage=="recover":
                if (t,int(j)) in which:
                    inputs.append(env.obs[j].copy())
                continue
            h=np.frombuffer(hashlib.blake2b(env.obs[j],digest_size=16).digest(),np.uint8)
            if args.stage=="baseline":
                sig[t,j]=h
            elif not np.array_equal(h,sig[t,j]):
                inputs.append(env.obs[j].copy());masks.append(env.mask[j].copy());indices.append((t,j));games.append((int(j),int(completed[j])))
        dig.update(env.mask.tobytes());dig.update(env.seat.tobytes());env.step(moves.astype(np.int64))
        dig.update(env.done.tobytes());dig.update(env.reward.tobytes());completed+=env.done
    assert dig.hexdigest()==str(bank["legal_actors_terminals_rewards_sha256"])
    if args.stage=="baseline":np.save(signatures,sig)
    elif args.stage=="revised":
        np.savez_compressed(diff,indices=np.asarray(indices,dtype=np.int32).reshape(-1,2),inputs=np.asarray(inputs,dtype=np.uint8).reshape(-1,2988),
            masks=np.asarray(masks,dtype=np.uint8).reshape(-1,112),nsteps=nsteps,games_with_changes=len(set(games)))
    else:
        assert len(inputs)==len(which)
        np.save(tmp/"original.npy",np.asarray(inputs,dtype=np.uint8).reshape(-1,2988))


def compare(args):
    import torch
    from evaluate import load_weights,observation_width
    from model import card_features
    from train import atomic_json
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix="swb-pov-compare-") as directory:
        tmp=Path(directory)
        for label,version in (("baseline","v6-runtime"),("revised","v61-runtime"),("recover","v6-runtime")):
            runtime=Path(__file__).resolve().parent/"raw"/version
            subprocess.run([sys.executable,"-B",__file__,"--stage",label,"--data",str(args.data),"--temporary",str(tmp)],
                env=dict(os.environ,SWB_CORE_ROOT=str(runtime)),check=True)
        old=np.load(tmp/"original.npy");q=np.load(tmp/"changed.npz");new=q["inputs"];masks=q["masks"].astype(bool)
        assert len(old)==len(new) and np.all(np.any(old!=new,axis=1))
        root=Path(__file__).resolve().parent/"raw/v61-runtime"
        printed=card_features(json.loads((root/"data/bundle.json").read_bytes()))
        model,_=load_weights(args.policy,printed,"cpu");width=observation_width(model)
        sections={"globals_entities_options":(0,304),"graveyard_and_legacy_history":(304,832),
                  "leader_areas_starting_list_choice":(832,1024),"guaranteed_enemy_hand":(1024,1056),
                  "rule_counts_and_modifiers":(1056,1408),"newest_24_events":(1408,1696),"last_8_events_and_padding":(1696,1808),
                  "action_semantics":(1808,2704),"current_deck_knowledge":(2704,2816),"death_summary":(2816,2956),"leader_deltas":(2956,2988)}
        frequency={k:int(np.any(old[:,a:b]!=new[:,a:b],axis=1).sum()) for k,(a,b) in sections.items()}
        total_tv=0.;sum_value=0.;max_tv=0.;argmax_changed=0
        with torch.inference_mode():
            for start in range(0,len(new),64):
                stop=start+64;mask=torch.from_numpy(masks[start:stop])
                p,v=model(torch.from_numpy(old[start:stop,:width]));s,w=model(torch.from_numpy(new[start:stop,:width]))
                p=p.masked_fill(~mask,-1e9).softmax(-1);s=s.masked_fill(~mask,-1e9).softmax(-1)
                tv=(p-s).abs().sum(-1)*.5
                total_tv+=tv.sum().item();sum_value+=(v-w).abs().sum().item();max_tv=max(max_tv,tv.max().item())
                argmax_changed+=int((p.argmax(-1)!=s.argmax(-1)).sum())
        baseline=np.load(args.data)
        atomic_json(args.out,dict(behavior=str(baseline["agent"]),policy=str(args.policy),policy_sha=sha(args.policy),policy_width=width,
            games=49*int(baseline["trials"]),decisions=int(q["nsteps"]),changed_inputs=len(new),games_with_changes=int(q["games_with_changes"]),
            changed_by_section=frequency,changed_greedy_actions=argmax_changed,mean_tv_on_changed=total_tv/len(new) if len(new) else None,
            max_tv=max_tv if len(new) else None,mean_abs_value_change_on_changed=sum_value/len(new) if len(new) else None,
            matched_legal_actors_terminals_rewards=str(baseline["legal_actors_terminals_rewards_sha256"]),trace_sha=sha(args.data),
            scope="Both engines replay every action; 128-bit BLAKE2b identifies candidate differences; changed observations are retrieved and compared byte-for-byte. Fixed-policy outputs are local counterfactuals with the legal mask held fixed; downstream wins are unmeasured."))
        q.close()
        baseline.close()


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True);p.add_argument("--out",type=Path)
    p.add_argument("--policy",type=Path);p.add_argument("--temporary",type=Path);p.add_argument("--stage",choices=("baseline","revised","recover"))
    args=p.parse_args()
    if args.stage:stage(args)
    else:compare(args)
