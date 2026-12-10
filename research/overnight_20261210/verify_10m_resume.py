"""Reconstruct in-flight training positions from the final 10M checkpoint across frozen engine versions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights
from model import card_features
from runtime import Matches,core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"
PARENT,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")


def dh(blob):return hashlib.sha256(blob).hexdigest()


def run(mode):
    torch.set_num_threads(1);core=load_engine();cp=torch.load(PARENT,weights_only=False,map_location="cpu")
    root=core_root();spec=cp["spec"];saved=cp["env"];n=spec["envs"];assert n==512 and cp["update"]==1221
    native=sha(core.__file__);ds=json.loads((root/"data/decks/fixtures.json").read_bytes())
    baseline=RAW/"resume-10m-training-frames.npz";reference=np.load(baseline) if mode=="migration" else None
    if mode=="training":
        env=Matches(spec["seed"],n,4,replay=saved,anti_loop=spec["anti_loop"],observation_version=4)
        assert env.digest()==saved["digest"];ends=env.obs.copy();masks=env.mask.copy();seats=env.seat.copy();pairs=env.pairs
        policy,_=load_weights(PARENT,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
        optimizer=torch.optim.AdamW(policy.parameters(),lr=spec["lr"],weight_decay=0.0);optimizer.load_state_dict(cp["optimizer"])
        moments=Counter();step_counts=[]
        for state in optimizer.state.values():
            for key in ("exp_avg","exp_avg_sq"):
                value=state[key];assert torch.isfinite(value).all()
                moments[key]+=value.numel()
            step_counts.append(int(state["step"]))
        assert set(step_counts)=={cp["optimizer_steps"]} and len(cp["pool"])>=1 and cp["torch_cuda"] is not None
        assert cp["scaler"]["scale"]>0
        with torch.inference_mode():
            probes=torch.from_numpy(ends[:32]);logits,values=policy(probes);pred=logits.masked_fill(~torch.from_numpy(masks[:32]).bool(),-torch.inf).argmax(1)
            assert torch.isfinite(values).all() and all(masks[i,int(a)] for i,a in enumerate(pred))
    else:
        ends=reference["ends"];masks=reference["masks"];seats=reference["seats"];pairs=reference["pairs"]
        hist_obs=reference["obs"];hist_masks=reference["legal"];hist_seats=reference["actor"];offsets=reference["offset"]
    views=[];legal_hash=[];actors=[];starts=[];out=Counter();changed_bytes=Counter();changed_slots=Counter();failures=[]
    first_events=Counter()
    for i,((a,b),seed,history) in enumerate(zip(pairs,saved["seeds"],saved["actions"])):
        deck=[ds[a],ds[b]];g=core.Game(deck[0]["card_ids"],deck[0]["class_id"],deck[1]["card_ids"],deck[1]["class_id"],int(seed))
        g.set_pov_recording(True);g.reset(int(seed));starts.append(len(views));seen=set()
        def mark(name,step):
            if name not in seen:
                seen.add(name);changed_slots[name]+=1
                if step>=0:first_events[(name,step)]+=1
        for t in range(len(history)+1):
            if g.terminated or g.truncated:
                if mode=="training":raise AssertionError((i,t,"unexpected terminal"))
                mark("earlier_terminal",t);break
            obs=g.observation_v4();mask=g.mask();actor=g.decision_player
            if mode=="training":
                views.append(bytes.fromhex(dh(obs)));legal_hash.append(bytes.fromhex(dh(mask)));actors.append(actor)
            else:
                j=int(offsets[i])+t
                if bytes.fromhex(dh(obs))!=hist_obs[j].tobytes():mark("ever_changed_actor_obs",t)
                if bytes.fromhex(dh(mask))!=hist_masks[j].tobytes():mark("ever_changed_legal_mask",t)
                if actor!=hist_seats[j]:mark("ever_changed_deciding_seat",t)
            if t==len(history):
                out["completed_action_prefix"]+=1
                same=obs==ends[i].tobytes() and mask==masks[i].tobytes() and actor==seats[i]
                if mode=="training":assert same,(i,t,"scalar end vs original batch")
                out["exact_endpoint_observation_mask_and_seat"]+=int(same)
                if not same:
                    for j in np.flatnonzero(np.frombuffer(obs,np.uint8)!=ends[i]):
                        changed_bytes[int(j)]+=1
                break
            action=history[t]
            if not mask[action]:
                if mode=="training":raise AssertionError((i,t,action))
                mark("illegal_stored_command",t);failures.append(dict(slot=i,step=t,action=action,seed=int(seed)));break
            g.step(action);out["replayed_commands"]+=1
        out["slots"]+=1
    common=dict(checkpoint=sha(PARENT),native=native,slot_total=n,coordinate=cp["update"]*n*spec["horizon"],
                stored_actions=sum(len(h) for h in saved["actions"]),training_batch_digest=saved["digest"],results=dict(out))
    if mode=="training":
        np.savez_compressed(baseline,obs=np.array(views,dtype="V32"),legal=np.array(legal_hash,dtype="V32"),actor=np.asarray(actors,np.uint8),
            offset=np.asarray(starts),pairs=np.asarray(pairs),ends=ends,masks=masks,seats=seats)
        common.update(optimizer_steps=cp["optimizer_steps"],optimizer_moments=dict(moments),min_per_parameter_step=min(step_counts),
            max_per_parameter_step=max(step_counts),opponents=len(cp["pool"]),assigned_frozen_slots=int((cp["assignment"]>=0).sum()),
            amp_scale=cp["scaler"]["scale"],torch_cuda_rng_bytes=len(cp["torch_cuda"]),cpu_inference_check=32,
            archived_boundaries=len(views),frames=sha(baseline),scope="Loaded actual CPU model and Adam moments from full latest CUDA training checkpoint. Independently reproduced saved batch root digest and all 512 scalar roots, including per-slot legal prefix. GPU RNG and scaler are present, no new CUDA update was claimed in this check.")
    else:
        common.update(source_frames=sha(baseline),affected_slot_counts=dict(changed_slots),first_divergent_steps={k:sorted((t,v) for (n,t),v in first_events.items() if n==k) for k in changed_slots},
            changed_final_byte_columns=sorted(changed_bytes.items(),key=lambda z:-z[1])[:40],illegal_prefixes=failures,
            scope="Replay the exact saved v4b in-flight commands against corrected v9 engine while requesting original v4 observation width. Compare with every archived decision boundary, same observer seat, same starting deck choice and seeds. Changes may reflect revised public projection or rules. Does not change the saved checkpoint.")
    atomic_json(RAW/f"resume-10m-{mode}.json",common)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("training","migration"));run(p.parse_args().mode)
