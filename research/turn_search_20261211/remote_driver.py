"""Low-cost, sequential, checkpointed experiments for one metered allocation."""
from pathlib import Path
import json
import hashlib
import tarfile

def launch(job,out,root,remaining,index,mode):
    parent=root/"resume.pt"
    options=[]
    if mode in ("guided_study","continuation_study","credit_control","exact_study","tactical_hybrid","retry_control"):
        assets=root/"frozen-weights";assets.mkdir(exist_ok=True)
        with tarfile.open(parent) as file:file.extractall(assets,filter="data")
        checks=json.loads((root/"resume.json").read_bytes())["config"]["sha256"]
        for name,value in checks.items():
            assert hashlib.file_digest((assets/name).open("rb"),"sha256").hexdigest()==value
        parent=assets/"parent.pt"
        if mode=="guided_study":options=["--guide",parent,"--end-value",root/"suite/value.npz"]
        if mode=="exact_study":options=["--end-value",root/"suite/value.npz"]
        if mode=="retry_control":options=["--limit-fusion-retries"]
    job("contracts",["-m","unittest","test_experiment","-v"])
    if mode=="paired_replica":
        job("cuda-continuation",["gpu_restart.py","--parent",parent,"--out",out/"cuda-continuation.json"],required=False)
    stages = {
        "paired_primary": ([701,1301], 12, 49),
        "paired_replica": ([1901,2501], 12, 49),
        "credit_control": ([701,1301,1901,2501], 12, 49),
        "guided_study": ([701,1301], 12, 49),
        "continuation_study": ([701,1301], 12, 49),
        "exact_study": ([701,1301], 12, 49),
        "longitudinal": ([3101,3701], 48, 49),
        "tactical_hybrid": ([1901,2501], 12, 49),
        "retry_control": ([701,1301], 12, 49),
    }
    seeds,updates,games = stages[mode]
    if mode=="credit_control":
        completed=json.loads((root/"resume.json").read_bytes())["config"].get("completed_credit_seeds",[])
        seeds=[seed for seed in seeds if seed not in completed]
    def train(seed,arm,rounds=None,extra=()):
        rounds=updates if rounds is None else rounds
        tag=f"s{seed}-{arm}"
        job(tag,["experiment.py","train","--mode",arm,"--parent",parent,"--out",out/tag,
                 "--seed",seed,"--games",games,"--updates",rounds,"--minibatches",18,"--save-every",12 if rounds>12 else 4,"--restart-every",24,*options,*extra])
        return out/tag/f"weights-{rounds:04d}.pt"
    def arena(seed,label,p,r,pm,rm,anchor,count,extra=()):
        tag=f"s{seed}-eval-{label}"
        audit=["--audit-pass"] if label in ("continued-parent","original-parent","guided-parent") else []
        job(tag,["experiment.py","eval","--mode",pm,"--rival-mode",rm,"--parent",p,"--rival",r,"--out",out/tag,
                 "--seed",anchor,"--games",count,"--batch",32,*options,*audit,*extra])
    # Prioritize one complete experiment, including deployed head-to-head,
    # before using extra time for independent replicates or secondary controls.
    for seed in seeds:
        if remaining()<900:break
        if mode=="retry_control":
            arms=("action","no_forced_end") if seed==701 else ("no_forced_end","action")
            nets={arm:train(seed,arm) for arm in arms}
            a,b=nets["action"],nets["no_forced_end"]
            olda,oldb=assets/f"s{seed}-action.pt",assets/f"s{seed}-no_forced_end.pt"
            anchor=800000000+seed*1000
            arena(seed,"retry-deployed",b,a,"no_forced_end","action",anchor,98)
            arena(seed,"retry-actors",b,a,"action","action",anchor,98)
            arena(seed,"retry-old-weights",oldb,olda,"no_forced_end","action",anchor,98)
            arena(seed,"retry-action-v-old-action",a,olda,"action","action",anchor,98)
            arena(seed,"retry-turn-v-old-turn",b,oldb,"no_forced_end","no_forced_end",anchor,98)
            index()
            continue
        if mode=="tactical_hybrid":
            net=train(seed,"certificate");a=assets/f"s{seed}-action.pt";c=assets/f"s{seed}-turn_clock.pt"
            anchor=962100000+seed*1000
            arena(seed,"selective-deployed",net,a,"certificate","action",anchor,196)
            arena(seed,"selective-actors",net,a,"action","action",anchor,196)
            arena(seed,"selective-both",net,a,"certificate","certificate",anchor,196)
            arena(seed,"fixed-A-gate",a,a,"certificate","action",anchor,196)
            arena(seed,"selective-v-credit",net,c,"certificate","certificate",anchor,196)
            index()
            continue
        if mode=="exact_study":
            net=train(seed,"exact");a=assets/f"s{seed}-action.pt"
            anchor=800000000+seed*1000
            arena(seed,"enumerated-deployed",net,a,"exact","action",anchor,98)
            arena(seed,"enumerated-actors",net,a,"action","action",anchor,98)
            arena(seed,"enumerated-both",net,a,"exact","exact",anchor,98)
            arena(seed,"enumerated-parent",parent,parent,"exact","action",anchor,98)
            index()
            continue
        if mode=="continuation_study":
            alternate="no_forced_end"
            net=train(seed,alternate)
            a=assets/f"s{seed}-action.pt";b=assets/f"s{seed}-turn.pt"
            anchor=800000000+seed*1000
            arena(seed,"continued-deployed",net,a,alternate,"action",anchor,98)
            arena(seed,"continued-actors",net,a,"action","action",anchor,98)
            arena(seed,"continued-both",net,a,alternate,alternate,anchor,98)
            arena(seed,"continued-parent",parent,parent,alternate,"action",anchor,98)
            arena(seed,"original-parent",parent,parent,"turn","action",anchor,98)
            arena(seed,"old-weights-new-search",b,a,alternate,"action",anchor,98)
            arena(seed,"training-only-new-search",net,b,alternate,alternate,anchor,98)
            arena(seed,"continued-v-original",net,b,alternate,"turn",anchor,98)
            index()
            continue
        if mode=="guided_study":
            net=train(seed,"guided")
            a=assets/f"s{seed}-action.pt"
            b=assets/f"s{seed}-turn.pt"
            anchor=800000000+seed*1000
            arena(seed,"guided-deployed",net,a,"guided","action",anchor,98)
            arena(seed,"guided-actors",net,a,"action","action",anchor,98)
            arena(seed,"guided-both",net,a,"guided","guided",anchor,98)
            arena(seed,"guided-v-original",net,b,"guided","turn",anchor,98)
            arena(seed,"guided-parent",parent,parent,"guided","action",anchor,98)
            index()
            continue
        if mode=="credit_control":
            c=train(seed,"turn_clock")
            anchor=800000000+seed*1000
            arena(seed,"CvParent",c,parent,"action","action",anchor,98)
            a=assets/f"s{seed}-action.pt";b=assets/f"s{seed}-turn.pt"
            arena(seed,"credit-v-action",c,a,"action","action",anchor,98)
            arena(seed,"plan-v-credit-actors",b,c,"action","action",anchor,98)
            arena(seed,"plan-v-credit-same-search",b,c,"turn","turn",anchor,98)
            budget=json.loads((assets/"budget-map.json").read_bytes())[str(seed)]
            (out/f"s{seed}-matched-budget.json").write_text(json.dumps(budget))
            for point in sorted({v["decision_point"] for v in budget.values()}-{12}):
                acp=assets/f"s{seed}-action-{point}.pt"
                arena(seed,f"matched-B12-A{point}-actors",b,acp,"action","action",anchor,98)
                arena(seed,f"matched-B12-A{point}-deployed",b,acp,"turn","action",anchor,98)
            index()
            continue
        # AB / BA order counterbalances machine warmup across training seeds.
        models={}
        planning="no_forced_end" if mode=="longitudinal" else "turn"
        arms=("action",planning) if seed in (701,1901,3101) else (planning,"action")
        for arm in arms:
            models[arm]=train(seed,arm)
        anchor=800000000+seed*1000
        a,b=models["action"],models[planning]
        arena(seed,"deployed",b,a,planning,"action",anchor,98)
        arena(seed,"actors",b,a,"action","action",anchor,98)
        arena(seed,"search-both",b,a,planning,planning,anchor,98)
        arena(seed,"A-search",a,a,planning,"action",anchor,49)
        arena(seed,"B-search",b,b,planning,"action",anchor,49)
        arena(seed,"AvParent",a,parent,"action","action",anchor,98)
        arena(seed,"BvParent",b,parent,"action","action",anchor,98)
        index()
    if mode=="exact_study":
        for seed in seeds:
            if remaining()<1800:break
            net=out/f"s{seed}-exact/weights-0012.pt"
            a=assets/f"s{seed}-action.pt"
            anchor=800000000+seed*1000
            arena(seed,"enumerated-800-deployed",net,a,"exact","action",anchor,98,("--eval-exact-nodes",800))
            arena(seed,"enumerated-800-v-192",net,net,"exact","exact",anchor,98,("--eval-exact-nodes",800))
            index()
    if mode=="longitudinal":
        for seed in seeds:
            if remaining()<900:break
            a=out/f"s{seed}-action/weights-0012.pt"
            b=out/f"s{seed}-no_forced_end/weights-0012.pt"
            if not (a.is_file() and b.is_file()):continue
            anchor=800000000+seed*1000
            arena(seed,"at12-deployed",b,a,"no_forced_end","action",anchor,98)
            arena(seed,"at12-actors",b,a,"action","action",anchor,98)
            mature_a=out/f"s{seed}-action/weights-0048.pt"
            mature_b=out/f"s{seed}-no_forced_end/weights-0048.pt"
            if mature_a.is_file() and mature_b.is_file() and remaining()>600:
                arena(seed,"sampled-deployed",mature_b,mature_a,"no_forced_end","action",anchor,98,("--sample-eval",))
                arena(seed,"sampled-actors",mature_b,mature_a,"action","action",anchor,98,("--sample-eval",))
            index()
        for seed in (701,1301):
            if remaining()<2100:break
            opts=("--gamma",1,"--gae-lambda",1)
            arms=("action","turn_clock","no_forced_end") if seed==701 else ("no_forced_end","turn_clock","action")
            models={arm:train(seed,arm,12,opts) for arm in arms}
            a,c,b=models["action"],models["turn_clock"],models["no_forced_end"]
            anchor=800000000+seed*1000
            arena(seed,"mc-credit-v-action",c,a,"action","action",anchor,98)
            arena(seed,"mc-deployed",b,a,"no_forced_end","action",anchor,98)
            arena(seed,"mc-actors",b,a,"action","action",anchor,98)
            index()
    if mode=="guided_study":
        for seed,rival_seed in ((701,1301),(1301,701)):
            anchor=934512000+seed*1000
            rival=assets/f"s{rival_seed}-action.pt"
            variants=[
                ("action","action",assets/f"s{seed}-action.pt"),
                ("turn-credit","action",assets/f"s{seed}-turn_clock.pt"),
                ("tactical-only","certificate",assets/f"s{seed}-action.pt"),
                ("continue","no_forced_end",assets/f"s{seed}-no_forced_end.pt"),
                ("exact","exact",assets/f"s{seed}-exact.pt"),
                ("guided","guided",out/f"s{seed}-guided/weights-0012.pt")]
            for label,method,net in variants:
                if remaining()<600:break
                if net.is_file():arena(seed,"reserved-"+label,net,rival,method,"action",anchor,196)
            index()

