"""Train/evaluate paired action PPO and within-turn plan PPO on the same natural openings."""
import argparse
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from evaluate import load_weights
from model import card_features
from runtime import core_root, load_engine, sha
from frozen_cache import FrozenGreedyCache
from turn_search import INITIAL_WEIGHTS, fallback, generate, legal, observe, signature

def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False),encoding="utf8")
    tmp.replace(path)

class Player(nn.Module):
    def __init__(self, parent, device, trainable):
        super().__init__()
        bundle = json.loads((core_root()/"data/bundle.json").read_bytes())
        self.net, _ = load_weights(parent, card_features(bundle), device)
        state = torch.load(parent,map_location="cpu",weights_only=False)
        self.spec = state["spec"]
        self.weights = nn.Parameter(torch.as_tensor(state.get("plan_weights",INITIAL_WEIGHTS),device=device).clone().detach())
        self.requires_grad_(trainable)
        self.device = torch.device(device)
        self.eval()

    def distributions(self, rows):
        obs = torch.as_tensor(np.stack([r.obs for r in rows]),device=self.device)
        with torch.autocast(self.device.type,dtype=torch.float16,enabled=self.device.type=="cuda"):
            logits, values = self.net(obs)
        k = max(len(r.first) for r in rows)
        action = np.zeros((len(rows),k), np.int64)
        offset = np.full((len(rows),k), -1e8, np.float32)
        features = np.zeros((len(rows),k,len(INITIAL_WEIGHTS)),np.float32)
        for i,r in enumerate(rows):
            n = len(r.first)
            action[i,:n],offset[i,:n],features[i,:n] = r.first,r.offset,r.features
        scores = logits.float().gather(1,torch.as_tensor(action,device=self.device)) + torch.as_tensor(offset,device=self.device)
        scores = scores + torch.as_tensor(features,device=self.device) @ self.weights.float()
        return torch.distributions.Categorical(logits=scores,validate_args=False),values.float()

    def export(self, path, update):
        tmp = path.with_suffix(".tmp")
        torch.save(dict(model=self.net.state_dict(),spec=self.spec,update=update,plan_weights=self.weights.detach().cpu()),tmp)
        tmp.replace(path)

@dataclass
class Row:
    obs: np.ndarray
    first: np.ndarray
    features: np.ndarray
    offset: np.ndarray
    chosen: int = 0
    logp: float = 0.
    value: float = 0.

def make_row(o, plans):
    first = np.array([p.actions[0] for p in plans],np.int64)
    counts = np.bincount(first,minlength=112)
    # Duplicating a root action via equivalent candidate plans alone should not
    # give that action extra probability mass.
    return Row(o,first,np.stack([p.features for p in plans]),-np.log(counts[first]).astype(np.float32))

def greedy_batch(player,rows,cache):
    inputs=np.stack([r.obs for r in rows])
    # Preserve row order and complete candidate boundaries. Floating point
    # inference is only reused for exactly the same batch and frozen model.
    encoded=np.frombuffer(b"".join(len(r.first).to_bytes(2,"little")+r.first.tobytes()+r.offset.tobytes()+r.features.tobytes()
                                  for r in rows),np.uint8)
    def compute(_,__):
        with torch.inference_mode():
            return player.distributions(rows)[0].logits.argmax(dim=1).cpu().numpy()
    return cache.action(inputs,encoded,compute)

@dataclass
class Group:
    seat: int
    turn: int
    rows: list = field(default_factory=list)
    adv: float = 0.
    target: float = 0.

def returns(groups, winner, gamma=.99, lam=.95):
    running = 0.
    for i in reversed(range(len(groups))):
        g = groups[i]
        v = g.rows[0].value
        if i+1 == len(groups):
            r = 0. if winner not in (0,1) else (1. if g.seat==winner else -1.)
            running = r-v
        else:
            nxt = groups[i+1]
            s = 1. if g.seat==nxt.seat else -1.
            running = gamma*s*nxt.rows[0].value-v + gamma*lam*s*running
        g.adv, g.target = running, running+v

def opening(core, decks, a, b, seed):
    x,y = decks[a],decks[b]
    g = core.Game(x["card_ids"],x["class_id"],y["card_ids"],y["class_id"],seed)
    g.set_pov_recording(True)
    g.reset(seed)
    for _ in range(2):
        assert observe(g)[978]&1 and 45 in legal(g)
        g.step(45)
    assert not observe(g)[978]&1
    return g

def jobs_for(decks, anchor, count, offset=0, paired=False):
    jobs = []
    for i in range(offset,offset+count):
        a,b = divmod(i % (decks*decks),decks)
        seed = anchor + i
        for seat in ((0,1) if paired else (0,)):
            jobs.append((a,b,seed,seat))
    return jobs

def collect(players, modes, jobs, decks, stochastic, draw_seed, search_cfg, training, max_commands=2000, on_end=None, guide=None, audit_pass=False, exact_node_caps=(192,192), discount=(.99,.95), limit_fusion_retries=False, command_observer=None):
    core = load_engine()
    stats = Counter()
    caches=[FrozenGreedyCache(capacity=24),FrozenGreedyCache(capacity=24)] if not training and not stochastic else None
    games = [opening(core,decks,a,b,s) for a,b,s,seat in jobs]
    if limit_fusion_retries and not set(modes)<= {"action","no_forced_end","turn_clock"}:
        raise ValueError("Retry control was qualified for action, turn_credit and replan-on-cutoff")
    from fusion_retry import Memory
    memories=[Memory() for _ in games] if limit_fusion_retries else None
    def execute(i,g,a):
        if command_observer is not None:command_observer(i,g,a)
        if memories is None:g.step(a)
        else:memories[i].apply(core,g,a)
    openings = [hashlib.sha256(observe(g).tobytes()+g.mask()).hexdigest() for g in games]
    traces = [hashlib.sha256() for _ in games]
    groups = [[] for _ in games]
    pass_rows=[]
    tactical_turns=[set() for _ in jobs] if "certificate" in modes else None
    cmds = [0]*len(games)
    queues = [[] for _ in games]
    prior_obs = [None for _ in games]
    active = set(range(len(games)))
    rngs = [np.random.default_rng(np.random.SeedSequence([draw_seed,seed,slot])) for a,b,seed,slot in jobs]
    eval_rngs = None
    if stochastic and not training:
        eval_rngs=[[np.random.default_rng(np.random.SeedSequence([draw_seed,seed,physical_seat])) for physical_seat in (0,1)]
                   for a,b,seed,slot in jobs]
    turns = [set() for _ in games]
    started = time.monotonic()
    while active:
        waiting = [[],[]]
        guided = [[],[]]
        for i in sorted(active):
            g = games[i]
            p,t = g.decision_player,g.turn
            turns[i].add(t)
            k = 0 if training or p==jobs[i][3] else 1
            o = observe(g)
            actions = legal(g)
            blocked=memories[i].blocked(core,g) if memories is not None else set()
            allowed=tuple(a for a in actions if a not in blocked) if blocked else actions
            if not allowed:allowed=actions
            if allowed!=actions:stats["fusion_retry_filtered_roots"]+=1
            assert actions and not o[978]&1
            if queues[i]:
                seat,tick,mark,act = queues[i][0]
                revisit_pass=modes[k]=="guided" and act==0 and len(actions)>1
                if not revisit_pass and (seat,tick)==(p,t) and act in allowed and signature(o,actions,prior_obs[i])==mark:
                    queues[i].pop(0)
                    stats["committed_continuations"] += 1
                    prior_obs[i] = o
                    if act==0 and on_end is not None:on_end(i,p,o)
                    if act==0 and audit_pass and k==0:pass_rows.append((i,True,o,actions))
                    execute(i,g,act)
                    traces[i].update(bytes([act]))
                    cmds[i] += 1
                    continue
                queues[i].clear()
                stats["discarded_continuations"] += 1
                stats["reconsidered_end"] += int(revisit_pass)
            if modes[k]=="guided":
                guided[k].append((i,g,o,actions))
                continue
            if modes[k]=="exact":
                from exact_mode import propose
                plans=propose(core,g,o,actions,stats,guide[1],search_cfg,node_cap=exact_node_caps[k])
            elif modes[k] in ("turn","no_forced_end","certificate"):
                if modes[k]=="certificate" and o[5]>12:
                    plans=fallback(actions,"actor_incumbent")
                else:
                    plans = generate(core,g,o,actions,stats,**search_cfg,finish_pruned=modes[k]!="no_forced_end")
                if modes[k]=="certificate" and plans[0].reason!="actor_incumbent":
                    winning=[p for p in plans if p.reason=="terminal" and p.features[0]>.999]
                    stats.update(tactical_queries=1,tactical_winning_queries=int(bool(winning)))
                    plans=winning or fallback(actions,"actor_incumbent")
            else:
                plans = fallback(actions,"action")
            if allowed!=actions:
                plans=[plan for plan in plans if plan.actions[0] in allowed] or fallback(allowed,"retry_control")
            waiting[k].append((i,plans,make_row(o,plans)))
        for k,requests in enumerate(guided):
            if requests:
                from guided import propose
                choices=propose(core,[(g,o,acts) for _,g,o,acts in requests],*guide,stats,search_cfg)
                for (i,g,o,acts),plans in zip(requests,choices):
                    waiting[k].append((i,plans,make_row(o,plans)))
        for k,batch in enumerate(waiting):
            if not batch: continue
            player = players[k]
            rr = [item[2] for item in batch]
            if caches is not None:
                greedy=greedy_batch(player,rr,caches[k])
            else:
                with torch.inference_mode():
                    dist, vals = player.distributions(rr)
                    log = dist.logits.cpu().numpy()
                    prob = dist.probs.cpu().numpy()
                    val = vals.cpu().numpy()
            for j,(i,plans,r) in enumerate(batch):
                n = len(plans)
                if caches is not None:
                    choice=int(greedy[j])
                elif stochastic:
                    pp = prob[j,:n].astype(np.float64)
                    policy_rng=rngs[i] if eval_rngs is None else eval_rngs[i][games[i].decision_player]
                    choice = int(policy_rng.choice(n,p=pp/pp.sum()))
                else:
                    choice = int(np.argmax(log[j,:n]))
                if training:r.chosen,r.logp,r.value = choice,float(log[j,choice]),float(val[j])
                g,plan = games[i],plans[choice]
                p,t = g.decision_player,g.turn
                if modes[k]=="certificate" and plan.reason=="terminal" and plan.features[0]>.999:
                    tactical_turns[i].add((p,t))
                if training:
                    hist = groups[i]
                    if modes[k]=="action" or not hist or (hist[-1].seat,hist[-1].turn)!=(p,t):
                        hist.append(Group(p,t))
                    hist[-1].rows.append(r)
                if modes[k] in ("turn","no_forced_end","certificate","guided","exact"):
                    stats["selected_"+plan.reason] += 1
                    stats["selected_multistep"] += int(len(plan.actions)>1)
                queues[i] = [(p,t,mark,act) for mark,act in zip(plan.expected,plan.actions[1:])]
                act = plan.actions[0]
                prior_obs[i] = r.obs
                if act==0 and on_end is not None:on_end(i,p,r.obs)
                if act==0 and audit_pass and k==0:pass_rows.append((i,False,r.obs,legal(g)))
                traces[i].update(bytes([act]))
                execute(i,g,act)
                cmds[i] += 1
        active = {i for i in active if not (games[i].terminated or games[i].truncated or cmds[i]>=max_commands)}
    results = []
    for i,((a,b,seed,seat),g) in enumerate(zip(jobs,games)):
        winner = g.winner if g.terminated else None
        if training:
            returns(groups[i],winner,*discount)
        results.append(dict(a=a,b=b,seed=seed,seat=seat,winner=winner,opening=openings[i],trace=traces[i].hexdigest(),
                            turns=len(turns[i]),commands=cmds[i],truncated=not g.terminated))
        if tactical_turns is not None:
            results[-1].update(tactical_turns=len(tactical_turns[i]),tactical_win_same_turn=(winner,g.turn) in tactical_turns[i])
    stats.update(commands=sum(cmds),turns=sum(map(len,turns)),games=len(jobs),mulligan_external=2*len(jobs))
    if caches is not None:stats.update(greedy_batch_hits=sum(c.hits for c in caches),greedy_batch_misses=sum(c.misses for c in caches))
    elapsed=time.monotonic()-started
    if audit_pass:
        for start in range(0,len(pass_rows),64):
            batch=pass_rows[start:start+64]
            rows=[make_row(o,fallback(m,"action")) for _,_,o,m in batch]
            with torch.inference_mode():indices=players[0].distributions(rows)[0].logits.argmax(1).cpu().tolist()
            for (i,queued,o,m),j in zip(batch,indices):
                a=m[j]
                counts=results[i].setdefault("pass_audit",Counter())
                counts.update(passes=1,queued=int(queued),actor_would_continue=int(a!=0),
                              actor_would_play=int(1<=a<=9),actor_would_attack=int(10<=a<=39),
                              actor_continue_after_queue=int(queued and a!=0),unspent_pp=int(o[6]))
        for r in results:
            stats.update({"pass_audit_"+k:v for k,v in r.get("pass_audit",{}).items()})
    return [g for game_groups in groups for g in game_groups],results,dict(stats),elapsed

def joint_sum(commands, membership, count):
    return commands.new_zeros(count).index_add(0,membership,commands)

def policy_terms(player, rows, direct_limit=1024, chunk_size=384):
    actions=torch.tensor([r.chosen for r in rows],device=player.device)
    def evaluate(part, chosen):
        dist,values=player.distributions(part)
        return dist.log_prob(chosen),dist.entropy(),values
    if len(rows)<=direct_limit:
        return evaluate(rows,actions)
    # Long turns stay in the original minibatch and share one joint ratio.
    # Rematerialize activations per slice while retaining only scalar outputs.
    from torch.utils.checkpoint import checkpoint
    outputs=[]
    for start in range(0,len(rows),chunk_size):
        part=rows[start:start+chunk_size]
        def forward(chosen, part=part):
            return evaluate(part,chosen)
        outputs.append(checkpoint(forward,actions[start:start+chunk_size],use_reentrant=False))
    return tuple(torch.cat(parts) for parts in zip(*outputs))

def optimize(player, groups, opt, scaler, rng, bins, epochs):
    adv = np.array([g.adv for g in groups])
    av,sd = adv.mean(),max(adv.std(),1e-6)
    metrics = Counter()
    for epoch in range(epochs):
        for indices in np.array_split(rng.permutation(len(groups)),min(bins,len(groups))):
            batch = [groups[i] for i in indices]
            rows = [r for g in batch for r in g.rows]
            members = torch.as_tensor(np.repeat(np.arange(len(batch)),[len(g.rows) for g in batch]),device=player.device)
            start = torch.as_tensor(np.cumsum([0]+[len(g.rows) for g in batch[:-1]]),device=player.device)
            logp,entropies,vs = policy_terms(player,rows)
            old = torch.tensor([r.logp for r in rows],device=player.device)
            diff = joint_sum(logp-old,members,len(batch))
            ratio = torch.exp(diff.clamp(-20,20))
            ga = torch.tensor([(g.adv-av)/sd for g in batch],device=player.device,dtype=torch.float32)
            targets = torch.tensor([g.target for g in batch],device=player.device,dtype=torch.float32)
            policy = -torch.minimum(ratio*ga,ratio.clamp(.8,1.2)*ga).mean()
            value_loss = .5*(vs[start]-targets).square().mean()
            entropy = joint_sum(entropies,members,len(batch)).mean()
            loss = policy + .5*value_loss - .005*entropy
            if not loss.isfinite(): raise FloatingPointError("Nonfinite PPO objective")
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            norm = nn.utils.clip_grad_norm_(player.parameters(),.5)
            before = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            applied = scaler.get_scale()>=before
            if applied and not norm.isfinite(): raise FloatingPointError("Nonfinite applied gradient")
            metrics.update(optimizer_steps=int(applied),skips=int(not applied),attempts=1,loss=float(loss.detach()),
                           clipped=float(((ratio-1).abs()>.2).float().mean().detach()),kl=float(((ratio-1)-diff).mean().detach()))
    for k in ("loss","clipped","kl"):
        metrics[k] /= metrics["attempts"]
    return dict(metrics)

def jsonline(path, obj):
    with path.open("a",encoding="utf8") as stream:
        stream.write(json.dumps(obj)+"\n")

def continuation_contract(args):
    return {k:getattr(args,k) for k in ("mode","seed","games","epochs","minibatches","width","depth","cap","keep","worlds","threads","lr","device","gamma","gae_lambda","limit_fusion_retries")}

def save_continuation(path, weights, args, update, guard, opt, scaler, rng):
    device=torch.device(args.device)
    state=dict(update=update,contract=continuation_contract(args),guard=guard,weights=weights.name,weights_sha256=sha(weights),
               optimizer=opt.state_dict(),scaler=scaler.state_dict(),shuffle_rng=rng.bit_generator.state,
               cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device) if device.type=="cuda" else None,
               next_opening_offset=update*args.games)
    tmp=path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)

def restore_continuation(path,args,guard,player,opt,scaler,rng):
    state=torch.load(path,map_location="cpu",weights_only=False)
    recorded=state["guard"].copy()
    if "rules" in recorded:recorded.pop("binding",None)
    saved_contract={"gamma":.99,"gae_lambda":.95,"limit_fusion_retries":False,**state["contract"]}
    if any(guard.get(k)!=value for k,value in recorded.items()) or saved_contract!=continuation_contract(args):
        raise ValueError("Parent, native binding or rollout/optimizer configuration changed")
    weights=path.parent/state["weights"]
    if sha(weights)!=state["weights_sha256"]:raise ValueError("Continuation weights mismatch")
    x=torch.load(weights,map_location="cpu",weights_only=False)
    player.net.load_state_dict(x["model"])
    with torch.no_grad():player.weights.copy_(x["plan_weights"])
    opt.load_state_dict(state["optimizer"])
    scaler.load_state_dict(state["scaler"])
    rng.bit_generator.state=state["shuffle_rng"]
    torch.set_rng_state(state["cpu_rng"])
    if state["cuda_rng"] is not None:torch.cuda.set_rng_state(state["cuda_rng"],player.device)
    if state["next_opening_offset"]!=state["update"]*args.games:raise ValueError("Opening cursor mismatch")
    return state["update"]

def run(args):
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    decks = json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    cfg = dict(width=args.width,depth=args.depth,cap=args.cap,keep=args.keep,worlds=args.worlds)
    if not (0<=args.gamma<=1 and 0<=args.gae_lambda<=1):raise ValueError("Discount and GAE lambda must lie in [0,1]")
    args.out.mkdir(parents=True,exist_ok=True)
    main = Player(args.parent,args.device,args.task=="train")
    guide=None
    if "guided" in (args.mode,args.rival_mode):
        from end_value import PublicEndValue
        if not args.guide or not args.end_value:raise ValueError("Guided search requires the frozen proposal model and public end-of-turn critic")
        guide=(Player(args.guide,args.device,False),PublicEndValue(args.end_value))
    elif "exact" in (args.mode,args.rival_mode):
        from end_value import PublicEndValue
        if not args.end_value:raise ValueError("Exact planning requires the public end-of-turn critic")
        guide=(None,PublicEndValue(args.end_value))
    if args.task=="eval":
        rival = Player(args.rival,args.device,False)
        limits=(args.eval_exact_nodes,args.rival_exact_nodes)
        if min(limits)<1:raise ValueError("Exact node budgets must be positive")
        jobs = jobs_for(len(decks),args.seed,args.games,args.offset,paired=True)
        results,stats = [],Counter()
        for start in range(0,len(jobs),args.batch):
            _,records,counts,seconds = collect([main,rival],[args.mode,args.rival_mode],jobs[start:start+args.batch],decks,args.sample_eval,41749 if args.sample_eval else 0,cfg,False,guide=guide,audit_pass=args.audit_pass,exact_node_caps=limits,limit_fusion_retries=args.limit_fusion_retries)
            stats.update(counts)
            stats["elapsed"] += seconds
            results.extend(records)
            save_json(args.out/"arena.json",dict(records=results,stats=dict(stats),mode=args.mode,rival_mode=args.rival_mode,exact_node_caps=limits,limit_fusion_retries=args.limit_fusion_retries,policy_sampling="distribution" if args.sample_eval else "argmax",policy_draw_seed=41749 if args.sample_eval else None,complete=len(results)==len(jobs)))
        return
    if (args.out/"config.json").exists(): raise FileExistsError(args.out)
    save_json(args.out/"config.json",dict(**{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
              parent_sha256=sha(args.parent),deck_count=len(decks),engine_sha256=sha(load_engine().__file__),parameter_count=sum(p.numel() for p in main.parameters())))
    opt = torch.optim.AdamW(main.parameters(),lr=args.lr,weight_decay=0.)
    scaler = torch.amp.GradScaler("cuda",init_scale=128.,enabled=main.device.type=="cuda")
    initial = main.net.score[-1].weight.detach().clone()
    from train import engine_resume_id
    guard=dict(parent=sha(args.parent),binding=sha(load_engine().__file__),rules=engine_resume_id(core_root()))
    if guide:guard.update(guide_sha=sha(args.guide) if args.guide else None,end_value_sha=sha(args.end_value))
    start=restore_continuation(args.resume_state,args,guard,main,opt,scaler,rng) if args.resume_state else 0
    if start>=args.updates:raise ValueError("Total requested updates must exceed completed updates")
    for step in range(start,args.updates):
        jobs = jobs_for(len(decks),args.seed*100000,args.games,offset=step*args.games)
        groups,records,counts,seconds = collect([main,main],[args.mode]*2,jobs,decks,True,args.seed+717,cfg,True,guide=guide,discount=(args.gamma,args.gae_lambda),limit_fusion_retries=args.limit_fusion_retries)
        before = time.monotonic()
        m = optimize(main,groups,opt,scaler,rng,args.minibatches,args.epochs)
        update = step+1
        summary = dict(update=update,**counts,**m,groups=len(groups),rows=sum(len(g.rows) for g in groups),rollout_seconds=seconds,
                       optimizer_seconds=time.monotonic()-before,changed_actor=float((main.net.score[-1].weight-initial).abs().max().detach()),
                       plan_weights=main.weights.detach().cpu().tolist(),truncations=sum(r["truncated"] for r in records))
        jsonline(args.out/"learning.jsonl",summary)
        for r in records: jsonline(args.out/"games.jsonl",dict(update=update,**r))
        print(json.dumps(summary),flush=True)
        save_restart=args.restart_every and (update==args.updates or update%args.restart_every==0)
        if update in (1,args.updates) or update%args.save_every==0 or save_restart:
            weights=args.out/f"weights-{update:04d}.pt"
            main.export(weights,update)
            if save_restart:
                save_continuation(args.out/f"restart-{update:04d}.pt",weights,args,update,guard,opt,scaler,rng)

def parser():
    p = argparse.ArgumentParser()
    p.add_argument("task",choices=["train","eval"])
    p.add_argument("--parent",type=Path,required=True)
    p.add_argument("--rival",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--mode",choices=["action","turn","turn_clock","no_forced_end","certificate","guided","exact"],required=True)
    p.add_argument("--rival-mode",choices=["action","turn","no_forced_end","certificate","guided","exact"],default="action")
    p.add_argument("--guide",type=Path)
    p.add_argument("--end-value",type=Path)
    p.add_argument("--eval-exact-nodes",type=int,default=192)
    p.add_argument("--rival-exact-nodes",type=int,default=192)
    for name,default in dict(seed=701,games=28,updates=8,epochs=2,minibatches=12,batch=32,width=3,depth=6,
                             cap=40,keep=7,worlds=2,threads=2,offset=0).items():
        p.add_argument("--"+name,type=int,default=default)
    p.add_argument("--save-every",type=int,default=16)
    p.add_argument("--restart-every",type=int,default=0)
    p.add_argument("--resume-state",type=Path)
    p.add_argument("--audit-pass",action="store_true")
    p.add_argument("--sample-eval",action="store_true")
    p.add_argument("--limit-fusion-retries",action="store_true")
    p.add_argument("--device",default="cuda")
    p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--gamma",type=float,default=.99)
    p.add_argument("--gae-lambda",type=float,default=.95)
    return p

if __name__=="__main__":
    run(parser().parse_args())
