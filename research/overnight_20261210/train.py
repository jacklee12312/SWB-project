"""Complete masked self-play PPO with perspective-correct GAE and recoverable episode histories."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict, replace
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
import subprocess
import tempfile
import threading
import time
import numpy as np
import torch

from amp_step import MAX_BACKOFFS, checked_step
from model import EntityPolicy, ModelConfig, SIZES, card_features
from runtime import Matches, core_root, sha


def atomic_json(path,value):
    temporary=path.with_suffix(path.suffix+".part")
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    os.replace(temporary,path)


def clock():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def engine_resume_id(root):
    """Portable source contract for continuing in-flight games across installations."""
    paths=[*root.joinpath("src").rglob("*.rs"),root/"Cargo.toml",root/"Cargo.lock",
           root/"data/bundle.json",root/"data/observation_queries.json",root/"data/decks/fixtures.json"]
    if (root/"build.rs").is_file():paths.append(root/"build.rs")
    digest=hashlib.sha256()
    for path in sorted(paths,key=lambda p:p.relative_to(root).as_posix()):
        name=path.relative_to(root).as_posix().encode("utf-8")
        content=path.read_bytes().replace(b"\r\n",b"\n")
        digest.update(name+b"\0"+hashlib.sha256(content).digest())
    return digest.hexdigest()


def signed_gae(reward,value,bootstrap,sign,gamma=.99,lam=.95):
    adv=torch.empty_like(value)
    running=torch.zeros_like(bootstrap)
    next_value=bootstrap
    for t in reversed(range(len(value))):
        discount=gamma[t] if isinstance(gamma,torch.Tensor) and gamma.ndim else gamma
        delta=reward[t]+discount*sign[t]*next_value-value[t]
        running=delta+discount*lam*sign[t]*running
        adv[t]=running
        next_value=value[t]
    return adv,adv+value


class Monitor:
    def __init__(self,device):
        self.stop=threading.Event()
        self.rows=[]
        def sample():
            import psutil
            process=psutil.Process()
            process.cpu_percent()
            while not self.stop.wait(1):
                row={"utc":clock(),"process_cpu_percent":process.cpu_percent(),"rss":process.memory_info().rss}
                if device.startswith('cuda'):
                    try:
                        gpu=subprocess.run(["nvidia-smi","--query-gpu=utilization.gpu,memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=4)
                        utilization,memory=map(int,gpu.stdout.splitlines()[0].split(","))
                        row.update(utilization=utilization,gpu_used_mib=memory)
                    except (OSError,ValueError,IndexError,subprocess.TimeoutExpired):
                        pass
                self.rows.append(row)
        self.thread=threading.Thread(target=sample,daemon=True)
        self.thread.start()


def action_opportunities(mask, learner, actions, signs):
    legal = np.count_nonzero(mask,axis=-1)
    if np.any(legal == 0):
        raise ValueError("Each sampled decision needs a legal action")
    multiple = legal > 1
    return dict(multi_action_decisions=int(np.count_nonzero(multiple)),
                learner_multi_action_decisions=int(np.count_nonzero(multiple & learner)),
                forced_end_turns=int(np.count_nonzero(~multiple & (actions==0))),
                forced_other_actions=int(np.count_nonzero(~multiple & (actions!=0))),
                same_actor_continuations=int(np.count_nonzero(signs==1)),
                opponent_handoffs=int(np.count_nonzero(signs==-1)))


def run(args):
    if min(args.envs,args.threads,args.horizon,args.minibatch,args.epochs,args.updates,args.save_every)<=0:
        raise ValueError("Counts must be positive")
    cfg=replace(SIZES[args.size],history=args.history)
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/"run.json").exists():
        if not args.resume:
            raise FileExistsError("Refusing to overwrite an existing run")
        args.out=Path(tempfile.mkdtemp(prefix="resume-from-"+args.resume.stem+"-",dir=args.out))
        print("Continuation directory",args.out,flush=True)
    if args.deterministic:
        # Set before any CUDA context, RNG or BLAS call in this process.
        os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng=np.random.default_rng(args.seed)
    device=torch.device(args.device)
    torch.set_num_threads(args.torch_threads)
    if device.type=="mps":
        if not torch.backends.mps.is_available(): raise ValueError("MPS unavailable on this host")
        if args.precision!="fp32": raise ValueError("Use the FP32 MPS reference until mixed precision is validated on hardware")
        torch.mps.manual_seed(args.seed)
    if device.type=="cuda":
        torch.cuda.set_device(device.index if device.index is not None else 0)
        torch.backends.cuda.matmul.allow_tf32=args.precision=="tf32"
        torch.backends.cudnn.allow_tf32=args.precision=="tf32"
        torch.cuda.reset_peak_memory_stats()
    if args.precision=="bf16" and device.type=="cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("GPU does not support bf16")
    if args.precision=="fp16" and device.type!="cuda":
        raise ValueError("fp16 variant requires CUDA and loss scaling")
    def autocast():
        if args.precision in ("fp16","bf16"):
            return torch.autocast(device.type,dtype=torch.float16 if args.precision=="fp16" else torch.bfloat16)
        return nullcontext()
    def sync():
        if device.type=="cuda": torch.cuda.synchronize(device)
        if device.type=="mps": torch.mps.synchronize()
    def tensor(x):
        return torch.as_tensor(x,device=device)
    def distribution(logits,mask):
        return torch.distributions.Categorical(logits=logits.masked_fill(~mask.bool(),-1e9),validate_args=False)
    def act(model,obs,mask):
        with autocast():
            logits,v=model(obs)
        return distribution(logits,mask),v
    root=core_root()
    engine_id=engine_resume_id(root)
    bundle=json.loads((root/"data/bundle.json").read_bytes())
    printed=card_features(bundle)
    from policy_input import policy_class
    policy_type=policy_class(args.deck_view,args.rule_memory)
    board_order=getattr(args,"board_order","none")
    if board_order!="none":
        from ordered_board import ordered_factory
        policy_type=ordered_factory(policy_type,board_order)
    leader_mode=getattr(args,"leader_modifiers","none")
    if leader_mode!="none":
        from leader_policy import leader_factory
        policy_type=leader_factory(policy_type,leader_mode)
    target_mode=getattr(args,"attack_target_slots","none")
    if target_mode!="none":
        from runtime import load_engine
        from target_slot_policy import require_attack_positions,target_slot_factory
        require_attack_positions(load_engine())
        policy_type=target_slot_factory(policy_type,target_mode)
    if args.deck_view=="remaining" and not (root/"src/deck_knowledge.rs").exists():
        raise ValueError("Remaining counts require the audited v4b engine")
    aux_mode=getattr(args,"archetype_aux","none")
    recipe_mode=getattr(args,"recipe_memory","none")
    if recipe_mode!="none":
        from recipe_policy import recipe_factory
        policy_type=recipe_factory(policy_type,recipe_mode,bundle)
    board_clock=getattr(args,"board_clock","none")
    if board_clock!="none":
        from board_clock_policy import clock_factory
        policy_type=clock_factory(policy_type,board_clock)
    if aux_mode!="none":
        from archetype_aux import auxiliary_loss,deck_classes,factory as archetype_factory,opponent_labels
        policy_type=archetype_factory(policy_type)
    model=policy_type(printed,cfg).to(device)
    optimizer_options={}
    if args.optimizer=="fused":
        if device.type!="cuda":raise ValueError("The fused optimizer comparison requires CUDA")
        optimizer_options["fused"]=True
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=0.0,**optimizer_options)
    scaler=torch.amp.GradScaler("cuda", init_scale=256., enabled=args.precision=="fp16")
    n,h=args.envs,args.horizon
    spec={"model":asdict(cfg),"seed":args.seed,"envs":n,"horizon":h,"epochs":args.epochs,"minibatch":args.minibatch,
          "precision":args.precision,"lr":args.lr,"opponent_fraction":args.opponent_fraction,"history_pool":args.history_pool,
          "snapshot_every":args.snapshot_every,"anti_loop":args.anti_loop,"bundle":sha(root/"data/bundle.json"),
          "decks":sha(root/"data/decks/fixtures.json"),"rule_queries":sha(root/"data/observation_queries.json"),
          "model_source":sha(Path(__file__).with_name("model.py")),"observation_source":sha(root/"src/knowledge.rs")}
    if board_clock!="none":
        spec.update(board_clock=board_clock,board_clock_source=sha(root/"src/board_history.rs"),
                    board_clock_policy=sha(Path(__file__).with_name("board_clock_policy.py")))
    if recipe_mode!="none":
        spec.update(recipe_memory=recipe_mode,recipe_source=sha(root/"src/recipe_observation.rs"),
                    recipe_policy=sha(Path(__file__).with_name("recipe_policy.py")))
    if aux_mode!="none":
        from archetype_aux import DECK_NAMES
        spec.update(archetype_aux=aux_mode,archetypes=list(DECK_NAMES),aux_weight=.1 if aux_mode=="learned" else 0.,
                    aux_source=sha(Path(__file__).with_name("archetype_aux.py")))
    if target_mode!="none":
        spec.update(attack_target_slots=target_mode,target_slot_adapter=sha(Path(__file__).with_name("target_slot_policy.py")))
    if args.deck_view!="initial":
        spec.update(deck_view=args.deck_view,input_adapter=sha(Path(__file__).with_name("policy_input.py")))
    if board_order!="none":
        spec.update(board_order=board_order,board_adapter=sha(Path(__file__).with_name("ordered_board.py")))
    if leader_mode!="none":
        spec.update(leader_modifiers=leader_mode,leader_adapter=sha(Path(__file__).with_name("leader_policy.py")),
                    leader_source=sha(root/"src/leader_observation.rs"))
    if args.deterministic:spec["deterministic"]=True
    if args.optimizer!="auto":spec["optimizer"]=args.optimizer
    if args.rule_memory!="none":
        spec.update(rule_memory=args.rule_memory,memory_source=sha(root/"src/public_deaths.rs"),
                    memory_adapter=sha(Path(__file__).with_name("memory_policy.py")))
    source=torch.load(args.resume,map_location="cpu",weights_only=False) if args.resume else None
    if source and source.get("engine_resume_id",engine_id)!=engine_id:
        raise ValueError("In-flight checkpoint was saved under different engine rules")
    fusion_mode=getattr(args,"fusion_workflow","none")
    clock_mode=getattr(args,"discount_clock","legacy")
    if clock_mode!="legacy":
        from future_rules import source_digest
        from turn_discount import read_clock,elapsed_turns
        spec.update(discount_clock=clock_mode,gamma=.99,lambda_per_command=.95,
                    clock_source=sha(Path(__file__).with_name("turn_discount.py")),native_rules=source_digest(root))
    if fusion_mode!="none":
        from future_rules import source_digest
        from fusion_workflow import FusionMatches
        spec.update(fusion_workflow=fusion_mode,
                    fusion_adapter=sha(Path(__file__).with_name("fusion_workflow.py")),
                    fusion_memory=sha(Path(__file__).with_name("fusion_cycle_policy.py")),
                    native_rules=source_digest(root))
    initial_base=getattr(args,"initialize_base",None)
    if initial_base:
        if source:raise ValueError("Choose either resume or fresh weights-only initialization")
        parent=torch.load(initial_base,map_location="cpu",weights_only=False)
        for name,default in (("model",None),("model_source",None),("bundle",None),("decks",None),("deck_view","initial"),
                             ("rule_memory","none"),("board_order","none"),("leader_modifiers","none"),("attack_target_slots","none")):
            if parent["spec"].get(name,default)!=spec.get(name,default):raise ValueError("Incompatible parent "+name)
        if parent["spec"].get("rule_queries")!=spec.get("rule_queries"):
            raise ValueError("Incompatible parent rule query mapping")
        if args.deck_view!="initial" and parent["spec"].get("input_adapter")!=spec.get("input_adapter"):
            raise ValueError("Incompatible parent deck input adapter")
        base=model if aux_mode=="none" else model.base
        if board_clock!="none" and parent["spec"].get("board_clock","none")=="none":base=base.base
        if recipe_mode!="none" and parent["spec"].get("recipe_memory","none")=="none":base=base.base
        base.load_state_dict(parent["model"]);spec["weights_only_parent"]=sha(initial_base)
        del parent
    elif source and "weights_only_parent" in source["spec"]:
        spec["weights_only_parent"]=source["spec"]["weights_only_parent"]
    if source and source["spec"]!=spec: raise ValueError("Checkpoint training contract changed")
    env_type=Matches if fusion_mode=="none" else FusionMatches
    env_options={} if fusion_mode=="none" else {"workflow":fusion_mode}
    if fusion_mode!="none":env_options["minimum_observation_version"]=getattr(model,"observation_version",4)
    env=env_type(args.seed,n,args.threads,replay=source["env"] if source else None,anti_loop=args.anti_loop,
                 observation_version=getattr(model,"observation_version",4),**env_options)
    optimizer_count=0
    first_update=0
    pool={}
    with torch.no_grad():
        initial_actor=model.score[-1].weight.detach().cpu().clone()
    assignment=np.full(n,-1,np.int64)
    learner_seat=np.zeros(n,np.uint8)
    if source:
        model.load_state_dict(source["model"])
        opt.load_state_dict(source["optimizer"])
        scaler.load_state_dict(source["scaler"])
        first_update=source["update"]
        optimizer_count=source["optimizer_steps"]
        rng.bit_generator.state=source["np_generator"]
        np.random.set_state(source["np_global"])
        random.setstate(source["python_random"])
        assignment,learner_seat=source["assignment"],source["learner_seat"]
        for key,state in source["pool"].items():
            frozen=policy_type(printed,cfg).to(device).eval().requires_grad_(False)
            frozen.load_state_dict(state);pool[key]=frozen
        # Constructing historical opponents initializes modules and consumes the CPU RNG.
        torch.set_rng_state(source["torch_cpu"])
        if device.type=="mps" and source.get("torch_mps") is not None:
            torch.mps.set_rng_state(source["torch_mps"])
        if device.type=="cuda" and source["torch_cuda"] is not None:
            torch.cuda.set_rng_state(source["torch_cuda"],device)
        initial_actor=model.score[-1].weight.detach().cpu().clone()
    def checkpoint(update):
        path=args.out/f"update-{update:07d}.pt"
        if path.exists(): return
        data={"spec":spec,"engine_resume_id":engine_id,"update":update,"optimizer_steps":optimizer_count,"model":model.state_dict(),
              "optimizer":opt.state_dict(),"scaler":scaler.state_dict(),"env":env.state(),"pool":{k:v.state_dict() for k,v in pool.items()},
              "learner_seat":learner_seat,"assignment":assignment,"torch_cpu":torch.get_rng_state(),
              "torch_cuda":torch.cuda.get_rng_state(device) if device.type=="cuda" else None,"python_random":random.getstate(),
              "np_global":np.random.get_state(),"np_generator":rng.bit_generator.state,
              "torch_mps":torch.mps.get_rng_state() if device.type=="mps" else None}
        tmp=path.with_suffix(".tmp")
        torch.save(data,tmp);os.replace(tmp,path)
        atomic_json(args.out/"latest.json",{"path":path.name,"update":update,"decisions":update*n*h})
    meta={"started":clock(),"spec":spec,"engine_resume_id":engine_id,"hardware":torch.cuda.get_device_name(device) if device.type=="cuda" else platform.processor(),
          "device":str(device),"parameters":sum(p.numel() for p in model.parameters()),"torch":torch.__version__,"cuda":torch.version.cuda,
          "resumed_checkpoint_sha256":sha(args.resume) if args.resume else None,"resumed_at_update":first_update,
          "python":platform.python_version(),"platform":platform.platform(),"binding":sha(env.core.__file__),"config":vars(args)|{"out":str(args.out),"resume":str(args.resume) if args.resume else None}}
    meta["optimizer_safety"]={"max_fp16_backoffs_per_minibatch":MAX_BACKOFFS,"source":sha(Path(__file__).with_name("amp_step.py"))}
    if initial_base:meta["config"]["initialize_base"]=str(initial_base)
    atomic_json(args.out/"run.json",meta)
    obs=np.empty((h,n,env.obs.shape[1]),np.uint8)
    mask=np.empty((h,n,112),np.uint8)
    reward=np.empty((h,n),np.float32)
    signs=np.empty((h,n),np.float32)
    if clock_mode!="legacy":turn_ticks=np.empty((h,n),np.uint8)
    choices=np.empty((h,n),np.int64)
    used=np.empty((h,n),np.bool_)
    if aux_mode!="none":
        pair_classes=deck_classes(env.decks)[np.asarray(env.pairs)]
        labels=np.empty((h,n),np.int8)
    monitor=Monitor(args.device)
    started=time.monotonic()
    if args.keep_initial and not source: checkpoint(0)
    rows=[]
    try:
        for update in range(first_update+1,first_update+args.updates+1):
            if update>first_update+1 and ((args.out/"STOP").exists() or time.monotonic()-started>=args.max_seconds):
                break
            model.eval()
            sync();begin=time.perf_counter()
            values=torch.empty((h,n),device=device)
            logp=torch.empty_like(values)
            env_s=sample_s=0.
            episodes=truncated=0
            if fusion_mode!="none":env.metrics.clear()
            with torch.no_grad():
                for t in range(h):
                    obs[t]=env.obs
                    mask[t]=env.mask if fusion_mode=="none" else env.policy_mask
                    previous=env.seat.copy()
                    if clock_mode!="legacy":prior_clock=read_clock(env.obs,previous)
                    used[t]=(assignment==-1)|(previous==learner_seat)
                    if aux_mode!="none":labels[t]=opponent_labels(pair_classes,previous)
                    tick=time.perf_counter()
                    ob=tensor(obs[t]);ma=tensor(mask[t])
                    dist,values[t]=act(model,ob,ma)
                    chosen=dist.sample()
                    for key in np.unique(assignment[~used[t]]):
                        ix=tensor(np.flatnonzero((assignment==key)&~used[t]))
                        fd,_=act(pool[int(key)],ob[ix],ma[ix])
                        chosen[ix]=fd.sample()
                    logp[t]=dist.log_prob(chosen)
                    choices[t]=chosen.cpu().numpy()
                    sample_s+=time.perf_counter()-tick
                    tick=time.perf_counter()
                    env.step(choices[t])
                    env_s+=time.perf_counter()-tick
                    reward[t]=env.reward
                    signs[t]=np.where(env.done,0,np.where(env.seat==previous,1,-1))
                    if clock_mode!="legacy":turn_ticks[t]=elapsed_turns(prior_clock,read_clock(env.obs,env.seat),env.done)
                    finished=np.flatnonzero(env.done)
                    episodes+=len(finished)
                    truncated+=int(np.count_nonzero(env.done & (env.reward==0)))
                    for i in finished:
                        eligible=sorted(pool)[-args.history_pool:]
                        assignment[i]=rng.choice(eligible) if eligible and rng.random()<args.opponent_fraction else -1
                        learner_seat[i]=rng.integers(2)
                with autocast(): _,bootstrap=model(tensor(env.obs))
            sync();collected=time.perf_counter()
            gamma=.99
            if clock_mode!="legacy":
                gamma=tensor(np.where(turn_ticks,.99,1.).astype(np.float32)) if clock_mode=="turn" else torch.full_like(values,.99)
            adv,returns=signed_gae(tensor(reward),values,bootstrap,tensor(signs),gamma=gamma)
            batch=h*n
            ob=tensor(obs.reshape(batch,-1)); ma=tensor(mask.reshape(batch,-1))
            taken=tensor(choices.ravel()); learn=tensor(used.ravel())
            adv=adv.flatten(); ret=returns.flatten(); old=logp.flatten()
            if learn.any():
                normalized=(adv-adv[learn].mean())/(adv[learn].std(unbiased=False)+1e-8)
            else:
                normalized=torch.zeros_like(adv)
            model.train()
            diagnostics=[]
            if aux_mode!="none":
                aux_targets=tensor(labels.ravel()).long()
                aux_diagnostics=[]
            amp_backoffs=0
            for _ in range(args.epochs):
                for ix in torch.randperm(batch,device=device).split(args.minibatch):
                    for attempt in range(MAX_BACKOFFS + 1):
                        if aux_mode=="none":
                            dist,est=act(model,ob[ix],ma[ix])
                        else:
                            with autocast():logits,est,predicted=model.forward_with_belief(ob[ix])
                            dist=distribution(logits,ma[ix])
                            belief_loss=auxiliary_loss(predicted,aux_targets[ix],learn[ix])
                        log_ratio=dist.log_prob(taken[ix])-old[ix]
                        ratio=log_ratio.exp()
                        weights=learn[ix].float()
                        denom=weights.sum().clamp_min(1.)
                        gain=torch.minimum(ratio*normalized[ix],ratio.clamp(.8,1.2)*normalized[ix])
                        policy_loss=-(gain*weights).sum()/denom
                        entropy=(dist.entropy()*weights).sum()/denom
                        loss=policy_loss+.5*(est-ret[ix]).square().mean()-.01*entropy
                        if aux_mode!="none":loss=loss+spec["aux_weight"]*belief_loss
                        grad=checked_step(loss,model,opt,scaler,attempt)
                        if grad is not None:
                            break
                        amp_backoffs+=1
                    optimizer_count+=1
                    if aux_mode!="none":aux_diagnostics.append(belief_loss.detach())
                    diagnostics.append(torch.stack([loss.detach(),entropy.detach(),((ratio-1-log_ratio)*weights).sum().detach()/denom,grad.detach()]))
            diag=torch.stack(diagnostics).mean(0).cpu().tolist()
            sync();end=time.perf_counter()
            opportunities=action_opportunities(mask,used,choices,signs)
            row=dict(update=update,utc=clock(),decisions=batch,learner_decisions=int(used.sum()),**opportunities,seconds=end-begin,rollout_s=collected-begin,
                     env_s=env_s,policy_sample_transfer_sync_s=sample_s,update_s=end-collected,episodes=episodes,zero_reward_ends=truncated,
                     optimizer_steps=len(diagnostics),amp_backoffs=amp_backoffs,amp_scale=scaler.get_scale(),
                     loss=diag[0],entropy=diag[1],approx_kl=diag[2],grad_norm=diag[3],
                     pool_size=len(pool),active_frozen_versions=int(len(np.unique(assignment[assignment>=0]))))
            if aux_mode!="none":
                row.update(belief_bce=float(torch.stack(aux_diagnostics).mean()),belief_eligible=int(np.count_nonzero((labels>=0)&used)))
            if fusion_mode!="none":row["fusion_workflow"]=dict(env.metrics)
            if clock_mode!="legacy":row["nonterminal_turn_starts"]=int(turn_ticks.sum())
            rows.append(row)
            with (args.out/"updates.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            if update%args.log_every==0 or len(rows)==1:
                print(update,round(batch/row["seconds"],1),round(row["loss"],4),flush=True)
            if args.opponent_fraction and update%args.snapshot_every==0:
                frozen=policy_type(printed,cfg).to(device).eval().requires_grad_(False)
                frozen.load_state_dict(model.state_dict());pool[update]=frozen
                retained=set(sorted(pool)[-args.history_pool:])|set(assignment)
                for k in list(pool):
                    if k not in retained: del pool[k]
            if args.checkpoint and update%args.save_every==0: checkpoint(update)
        if args.checkpoint and rows: checkpoint(rows[-1]["update"])
    finally:
        monitor.stop.set();monitor.thread.join(6)
        atomic_json(args.out/"telemetry.json",monitor.rows)
    measured=rows[args.warmup:]
    if not measured: raise RuntimeError("No timed updates after warmup")
    counts={k:sum(row[k] for row in measured) for k in ("seconds","rollout_s","env_s","update_s","policy_sample_transfer_sync_s","decisions","episodes","optimizer_steps","learner_decisions","zero_reward_ends")}
    for key in ("amp_backoffs","multi_action_decisions","learner_multi_action_decisions","forced_end_turns","forced_other_actions","same_actor_continuations","opponent_handoffs"):
        counts[key]=sum(row[key] for row in measured)
    assert counts["multi_action_decisions"]+counts["forced_end_turns"]+counts["forced_other_actions"]==counts["decisions"]
    throughput=counts["decisions"]/counts["seconds"]
    atomic_json(args.out/"summary.json",{"utc":clock(),"parameters":meta["parameters"],"timed":counts,"warmup":args.warmup,
                "all_updates":len(rows),"full_ppo_decisions_per_s":throughput,"rollout_decisions_per_s":counts["decisions"]/counts["rollout_s"],
                "episodes_per_s":counts["episodes"]/counts["seconds"],"optimizer_steps_per_s":counts["optimizer_steps"]/counts["seconds"],
                "actor_max_weight_change":float((model.score[-1].weight.detach().cpu()-initial_actor).abs().max()),
                "peak_allocated_bytes":torch.cuda.max_memory_allocated(device) if device.type=="cuda" else None,"wall_including_io_s":time.monotonic()-started})
    print("finished",round(throughput,1),flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True);p.add_argument("--resume",type=Path)
    p.add_argument("--size",choices=SIZES,default="small");p.add_argument("--device",default="cuda")
    p.add_argument("--deck-view",choices=["initial","remaining"],default="initial")
    p.add_argument("--rule-memory",choices=["none","masked","visible"],default="none")
    p.add_argument("--recipe-memory",choices=["none","masked","visible"],default="none")
    p.add_argument("--board-clock",choices=["none","masked","visible"],default="none")
    p.add_argument("--leader-modifiers",choices=["none","masked","visible"],default="none")
    p.add_argument("--attack-target-slots",choices=["none","masked","visible"],default="none")
    p.add_argument("--archetype-aux",choices=["none","control","learned"],default="none")
    p.add_argument("--fusion-workflow",choices=["none","control","guarded"],default="none")
    p.add_argument("--discount-clock",choices=["legacy","command","turn"],default="legacy")
    p.add_argument("--initialize-base",type=Path)
    p.add_argument("--optimizer",choices=["auto","fused"],default="auto")
    p.add_argument("--deterministic",action="store_true")
    p.add_argument("--precision",choices=["fp32","tf32","bf16","fp16"],default="fp32")
    for name,val in dict(envs=32,threads=4,horizon=16,minibatch=64,epochs=2,updates=8,seed=41,history=24,warmup=1,
                         save_every=128,snapshot_every=128,history_pool=3,torch_threads=2,log_every=16).items():
        p.add_argument("--"+name.replace("_","-"),type=int,default=val)
    p.add_argument("--lr",type=float,default=1e-4);p.add_argument("--opponent-fraction",type=float,default=0.)
    p.add_argument("--max-seconds",type=float,default=1e8)
    p.add_argument("--checkpoint",action="store_true");p.add_argument("--keep-initial",action="store_true")
    p.add_argument("--anti-loop",action="store_true")
    p.add_argument("--board-order",choices=("none","masked","visible"),default="none")
    args=p.parse_args()
    if not 0<=args.opponent_fraction<=1 or args.history_pool<1 or args.warmup>=args.updates: p.error("invalid pool or warmup")
    run(args)


if __name__=="__main__":
    main()
