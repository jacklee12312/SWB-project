"""Runs inside the allocated VM. Raw logs and restartable checkpoints are indexed for the owner."""
import base64
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time

ROOT=Path("/content/swb-overnight")
SUITE=ROOT/"suite"
ENGINE=ROOT/"core"
OUTPUT=ROOT/"results"
INDEX=Path("/content/swb-overnight-index.json")
TIME_LIMIT=float(os.environ["SWB_JOB_END"])
MODE=os.environ.get("SWB_JOB_MODE","profile")
def remaining():
    return int(TIME_LIMIT-time.time())
def shell(argv,**kw):
    subprocess.run([str(x) for x in argv],check=True,timeout=max(1,min(remaining(),kw.pop("timeout",1800))),**kw)
from cloud_export import publish
exports={}
def index():
    files=[]
    for p in sorted(OUTPUT.rglob("*")):
        if not p.is_file() or p.suffix not in [".json",".jsonl",".pt",".log"]:continue
        stat=p.stat()
        row={"path":p.relative_to(OUTPUT).as_posix(),"size":stat.st_size,"mtime_ns":stat.st_mtime_ns}
        if p.suffix==".pt":
            if p not in exports: exports[p]=publish(p,OUTPUT)
            row.update(exports[p])
        files.append(row)
    tmp=INDEX.with_suffix(".tmp");tmp.write_text(json.dumps({"files":files,"time":time.time()}));os.replace(tmp,INDEX)
def stage(msg):
    print("SWB_STAGE",msg,flush=True)
def job(name,command,required=True):
    if remaining()<100: raise TimeoutError("Time reserved for transfer and release")
    path=OUTPUT/(name+".log")
    stage(name)
    with path.open("w") as f:
        proc=subprocess.Popen([python,"-u","-B",*map(str,command)],cwd=SUITE,env=environment,stdout=f,stderr=subprocess.STDOUT)
        try:
            while proc.poll() is None:
                index()
                if remaining()<65: raise TimeoutError(name)
                time.sleep(3)
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:proc.wait(timeout=12)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
    index()
    if proc.returncode:
        stage(f"{name} failed: {path.read_text(errors='replace')[-550:]}")
        if required:raise RuntimeError(f"{name} failed ({proc.returncode})")
        return False
    return True
def benchmark(name,size,envs,mb,prec,history=24,horizon=16,updates=9,optimizer="auto"):
    return job(name,["train.py","--out",OUTPUT/name,"--size",size,"--precision",prec,"--envs",envs,
        "--minibatch",mb,"--epochs",2,"--horizon",horizon,"--updates",updates,"--warmup",2,
        "--history",history,"--threads",2,"--torch-threads",2,"--optimizer",optimizer],required=False)

OUTPUT.mkdir(parents=True,exist_ok=True)
stage("starting environment preparation")
python=sys.executable
environment={**os.environ,"SWB_CORE_ROOT":str(ENGINE),"PYO3_PYTHON":python,"PATH":str(Path.home()/".cargo/bin")+":"+os.environ["PATH"]}
probe = "import sys,torch,numpy,psutil; assert sys.version_info >= (3,12); assert torch.cuda.is_available(); x=torch.ones(32,32,device='cuda'); assert (x@x)[0,0].item()==32"
if subprocess.run([python,"-c",probe],capture_output=True,timeout=60).returncode:
    if os.environ.get("SWB_STACK_REPLACED"): raise RuntimeError("Pinned Python/T4 stack failed its CUDA probe")
    stage("Installing the previously validated CPython 3.12 / CUDA 12.1 stack")
    uv=shutil.which("uv")
    if not uv:
        shell([python,"-m","pip","install","--quiet","uv"])
        uv=shutil.which("uv") or str(Path(python).with_name("uv"))
    venv=ROOT/"venv"
    shell([uv,"venv","--python","3.12.3",venv])
    py=str(venv/"bin/python")
    wheel="https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp312-cp312-linux_x86_64.whl"
    shell([uv,"pip","install","--python",py,"--index-url","https://pypi.org/simple","numpy","psutil",wheel],timeout=750)
    os.environ["SWB_STACK_REPLACED"]="1"
    os.execv(py,[py,"-u",__file__])
def build():
    if not shutil.which("cargo",path=environment["PATH"]):
        import urllib.request
        p=ROOT/"rustup.sh";urllib.request.urlretrieve("https://sh.rustup.rs",p)
        shell(["sh",p,"-y","--profile","minimal"],env=environment,timeout=360)
    shell(["cargo","build","--locked","--release","--features","python"],cwd=ENGINE,env=environment,timeout=900)
    (ENGINE/"python").mkdir(exist_ok=True)
    shutil.copy2(ENGINE/"target/release/libswb_core.so",ENGINE/"python/swb_core.so")
def python_stack():
    import numpy,torch,psutil
    assert torch.cuda.is_available()
    # Execute a kernel, as the driver may report a GPU outside the wheel's supported architectures.
    x=torch.ones((64,64),device="cuda");assert (x@x)[0,0].item()==64
    return {"python":sys.version,"torch":torch.__version__,"numpy":numpy.__version__,"gpu":torch.cuda.get_device_name(),
        "cuda":torch.version.cuda,"gpu_capability":torch.cuda.get_device_capability(),"bf16":torch.cuda.is_bf16_supported(),
        "native_bf16":torch.cuda.get_device_capability()[0]>=8 and torch.cuda.is_bf16_supported(),
        "cpu_affinity":len(os.sched_getaffinity(0))}
with concurrent.futures.ThreadPoolExecutor() as pool:
    b=pool.submit(build);software=python_stack();b.result()
(OUTPUT/"runtime.json").write_text(json.dumps(software))
stage(str(software))
job("contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_observation_v4.py","-v"])
if MODE in ("board_study","leader_study","belief_study","seed_replication"):
    assert (ENGINE/"tests/test_barrier_ruling.py").is_file()
    job("barrier-contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_barrier_ruling.py","-v"])
if MODE in ("leader_study","belief_study","seed_replication"):
    job("artifact-contract",["artifact_stages.py","--strict","--out",OUTPUT/"artifact-stages.json"])
job("trainer-contract",["test_training.py"])
if MODE in ("profile","pilot"):
    precision="bf16" if software["native_bf16"] else "fp16"
    if not benchmark("small-128", "small",128,128,precision,updates=10):
        if not benchmark("small-fp32","small",64,64,"fp32",updates=7):raise RuntimeError("No Small configuration succeeded")
    benchmark("small-256","small",256,256,precision,updates=8)
    benchmark("base-128","base",128,128,precision,updates=8)
    benchmark("small-h0","small",128,128,precision,history=0,updates=8)
if MODE=="resume_pilot":
    restored=json.loads((ROOT/"resume.json").read_bytes());cfg=restored["config"]
    n,h=cfg["envs"],cfg["horizon"]
    goal=int(os.environ["SWB_DECISIONS"])
    updates=(goal+n*h-1)//(n*h)-restored["update"]
    if updates<=0:raise ValueError("Checkpoint already reached requested decision count")
    path=OUTPUT/"learn"
    command=["train.py","--out",path,"--resume",ROOT/"resume.pt","--updates",updates,"--checkpoint","--save-every",min(32,cfg["save_every"]),"--max-seconds",max(1,remaining()-210)]
    for key in ("size","precision","envs","horizon","minibatch","epochs","seed","history","lr","snapshot_every","history_pool","opponent_fraction","threads","torch_threads"):
        command.extend(["--"+key.replace("_","-"),cfg[key]])
    job("resumed-learning",command)
    (OUTPUT/"resumed-from.json").write_text(json.dumps(restored))
    saved=sorted(path.glob("update-*.pt"))
    if saved and remaining()>200:job("resumed-face",["evaluate.py","--checkpoint",saved[-1],"--opponent","face","--seeds",4,"--seed",9001003,"--device","cuda","--out",OUTPUT/"vs-face.json"],False)
if MODE=="precision":
    benchmark("small-fp16-128","small",128,128,"fp16",updates=6)
    job("fenced-timing",["timing_probe.py","--out",OUTPUT/"fenced-timing.json"],required=False)
    for label,size,envs,mb,precision,optimizer in [
        ("small-fp16-256","small",256,256,"fp16","auto"),("base-fp16-128","base",128,128,"fp16","auto"),
        ("small-fp16-512","small",512,512,"fp16","auto"),("small-fp16-1024","small",1024,512,"fp16","auto"),
        ("small-fp32-128","small",128,128,"fp32","auto"),("small-fp16-128-mb512","small",128,512,"fp16","auto"),
        ("small-fp16-128-fused","small",128,128,"fp16","fused")]:
        if remaining()<480:break
        benchmark(label,size,envs,mb,precision,updates=6,optimizer=optimizer)
    if remaining()>680:
        job("cuda-replay",["gpu_replay_probe.py","--out",OUTPUT/"cuda-replay.json"],required=False)
if MODE=="obsstudy":
    job("deck-contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_deck_knowledge.py","-v"])
    precision="bf16" if software["native_bf16"] else "fp16"
    configurations=[]
    for n,mb in [(128,128),(256,256),(512,512)]:
        name=f"study-profile-{n}"
        if benchmark(name,"small",n,mb,precision,updates=6):
            summary=json.loads((OUTPUT/name/"summary.json").read_bytes())
            configurations.append((summary["full_ppo_decisions_per_s"],n,mb))
    if not configurations:raise RuntimeError("No stable training configuration")
    # 8,192 timed decisions and 128 optimizer steps in all three horizon cases.
    if remaining()>1200:
        benchmark("horizon-8","small",128,128,precision,horizon=8,updates=10)
        benchmark("horizon-32","small",128,128,precision,horizon=32,updates=4)
    speed,n,mb=max(configurations)
    # Equal data per arm with at least 25% allowance for historical opponents, checkpoint transfer and arena.
    desired=int(os.environ.get("SWB_DECISIONS","1048576"))
    count=min(desired//(n*16),int(max(0,remaining()-900)*speed*.36/(n*16)))
    if count<16:raise RuntimeError("Budget cannot support a paired experiment")
    (OUTPUT/"design.json").write_text(json.dumps(dict(seed=41,envs=n,minibatch=mb,updates_per_arm=count,decisions_per_arm=count*n*16,rate_estimate=speed)))
    for view in ("initial","remaining"):
        path=OUTPUT/("study-"+view)
        job("study-"+view,["train.py","--out",path,"--size","small","--envs",n,"--horizon",16,"--minibatch",mb,
            "--precision",precision,"--deck-view",view,"--updates",count,"--warmup",2,"--checkpoint","--keep-initial",
            "--save-every",max(1,count//2),"--snapshot-every",max(1,count//2),"--history-pool",2,"--opponent-fraction",.2,"--seed",41,"--threads",2])
    primary=sorted((OUTPUT/"study-initial").glob("update-*.pt"))[-1]
    alternate=sorted((OUTPUT/"study-remaining").glob("update-*.pt"))[-1]
    for label,agent,oppo in [("remaining-vs-initial-deck",alternate,primary),("remaining-vs-face",alternate,"face"),("initial-deck-vs-face",primary,"face")]:
        if remaining()>140:job(label,["evaluate.py","--checkpoint",agent,"--opponent",oppo,"--seeds",4,"--seed",9103871,"--device","cuda","--out",OUTPUT/(label+".json")],False)
if MODE in ("scale_small","scale_small_resume"):
    restored=json.loads((ROOT/"resume.json").read_bytes());cfg=restored["config"]
    n,h=cfg["envs"],cfg["horizon"];batch=n*h
    target=int(os.environ["SWB_DECISIONS"])
    updates=(target+batch-1)//batch-restored["update"]
    if updates<=0:raise ValueError("The supplied checkpoint already meets target")
    # Limit lost progress to roughly a quarter million decisions. A one-hour
    # lease interruption can be resumed locally from a fully assembled checkpoint.
    path=OUTPUT/"scale-learn"
    command=["train.py","--out",path,"--resume",ROOT/"resume.pt","--updates",updates,"--checkpoint",
             "--save-every",max(1,262144//batch),"--warmup",2,"--max-seconds",max(1,remaining()-260)]
    for key in ("size","precision","envs","horizon","minibatch","epochs","seed","history","lr","snapshot_every",
                "history_pool","opponent_fraction","threads","torch_threads","deck_view","rule_memory","optimizer","board_order","leader_modifiers"):
        if key in cfg:command.extend(["--"+key.replace("_","-"),cfg[key]])
    if cfg.get("deterministic"):command.append("--deterministic")
    if cfg.get("anti_loop"):command.append("--anti-loop")
    (OUTPUT/"scale-design.json").write_text(json.dumps(dict(resumed=restored["update"],target=target,batch=batch,
                 seed=cfg["seed"],size=cfg["size"],deck_view=cfg.get("deck_view"),rule_memory=cfg.get("rule_memory"),
                 board_order=cfg.get("board_order","none"),leader_modifiers=cfg.get("leader_modifiers","none"),
                 chance_evaluation_seed=9318181)))
    if MODE=="scale_small_resume":
        job("amp-recovery-contract",["test_amp_recovery.py"])
    job("scale-learn",command)
    saved=sorted(path.glob("update-*.pt"));assert saved
    if remaining()>180:
        opponent_label="scale-final-vs-recovery-checkpoint" if MODE=="scale_small_resume" else "scale-final-vs-parent"
        job(opponent_label,["evaluate.py","--checkpoint",saved[-1],"--opponent",ROOT/"resume.pt",
                "--seeds",6,"--seed",9318181,"--device","cuda","--out",OUTPUT/(opponent_label+".json")],False)
if (ENGINE/"src/hand_knowledge.rs").is_file() and MODE in ("memory_study","board_study","leader_study"):
    job("public-hand-contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_hand_knowledge.py","-v"])
    job("amp-contract",["test_amp_recovery.py"])
if MODE=="memory_study":
    job("public-death-contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_public_deaths.py","-v"])
    job("memory-actor-contract",["test_memory_policy.py"])
    job("value-collision",["value_collision.py","--out",OUTPUT/"value-collision.json"])
    n,mb,horizon=128,128,16
    common=["--size","small","--envs",n,"--horizon",horizon,"--minibatch",mb,"--precision","fp16","--epochs",2,"--seed",73,"--threads",2]
    speeds=[]
    for arm in ("masked","visible"):
        profile="memory-profile-"+arm
        job(profile,["train.py","--rule-memory",arm,*common,"--updates",6,"--warmup",2,"--out",OUTPUT/profile])
        speeds.append(json.loads((OUTPUT/profile/"summary.json").read_bytes())["full_ppo_decisions_per_s"])
    desired=int(os.environ.get("SWB_DECISIONS",1048576))
    updates=min(desired//(n*horizon),int(max(0,remaining()-700)*min(speeds)/(2.6*n*horizon)))
    if updates<128:raise RuntimeError("Measured time is insufficient for the prespecified two-arm pilot")
    (OUTPUT/"memory-design.json").write_text(json.dumps(dict(seed=73,updates=updates,decisions_per_arm=updates*n*horizon,
                     envs=n,minibatch=mb,epochs=2,horizon=horizon,short_profile_speeds=speeds,order=["masked","visible"],
                     primary="direct paired arena on 8 held-out scenario seeds per unordered deck pair",secondary=["board","face","value on paired public histories"])))
    paths={}
    for arm in ("masked","visible"):
        dest=OUTPUT/("memory-"+arm)
        job("memory-"+arm,["train.py","--rule-memory",arm,*common,"--updates",updates,"--warmup",2,
            "--keep-initial","--checkpoint","--save-every",max(1,updates//2),"--snapshot-every",max(1,updates//2),
            "--history-pool",2,"--opponent-fraction",.2,"--out",dest])
        paths[arm]=sorted(dest.glob("update-*.pt"))[-1]
    trials=[("memory-visible-vs-masked",paths["visible"],paths["masked"],8)]
    for arm in ("masked","visible"):
        for opp in ("board","face"):trials.append(("memory-"+arm+"-vs-"+opp,paths[arm],opp,4))
    for name,learner,opponent,seeds in trials:
        if remaining()>180:
            job(name,["evaluate.py","--checkpoint",learner,"--opponent",opponent,"--seeds",seeds,"--seed",9173123,
                      "--device","cuda","--out",OUTPUT/(name+".json")],False)
if MODE=="board_study":
    job("order-projection-contract",["test_ordered_board.py"])
    seeds=(113,229)
    updates=128
    design=dict(seeds=seeds,updates=updates,envs=512,horizon=16,minibatch=512,deck="remaining",
                decisions_per_arm=1048576,primary_chance_seed=9473137,primary_seeds=8,
                ordering=[["masked","visible"],["visible","masked"]],total_decisions=4194304)
    (OUTPUT/"board-order-design.json").write_text(json.dumps(design))
    for seed,order in zip(seeds,design["ordering"]):
        paths={}
        for mode in order:
            label=f"order-{seed}-{mode}"
            path=OUTPUT/label
            job(label,["train.py","--out",path,"--size","small","--envs",512,"--horizon",16,"--minibatch",512,
                       "--precision","fp16","--epochs",2,"--deck-view","remaining","--board-order",mode,
                       "--updates",updates,"--seed",seed,"--warmup",2,"--checkpoint","--keep-initial","--save-every",64,
                       "--snapshot-every",64,"--history-pool",2,"--opponent-fraction",.2,"--threads",2])
            paths[mode]=path/"update-0000128.pt"
            if not paths[mode].exists():raise RuntimeError("Incomplete board-order arm")
        label=f"order-{seed}-visible-vs-masked"
        job(label,["evaluate.py","--checkpoint",paths["visible"],"--opponent",paths["masked"],"--seeds",8,
                   "--seed",9473137,"--device","cuda","--out",OUTPUT/(label+".json")])
if MODE=="leader_study":
    job("leader-observation-contract",["-m","unittest","discover","-s",ENGINE/"tests","-p","test_leader_observation.py","-v"])
    job("leader-policy-contract",["test_leader_policy.py"])
    common=["--size","small","--envs",512,"--horizon",16,"--minibatch",512,"--precision","fp16","--epochs",2,
            "--deck-view","remaining","--board-order","visible","--rule-memory","visible","--seed",137,"--threads",2]
    speed=[]
    for mode in ("visible","masked"):
        label="leader-profile-"+mode
        job(label,["train.py",*common,"--leader-modifiers",mode,"--updates",6,"--warmup",2,"--out",OUTPUT/label])
        speed.append(json.loads((OUTPUT/label/"summary.json").read_bytes())["full_ppo_decisions_per_s"])
    updates=256
    estimate=2*updates*8192/min(speed)
    if remaining()<1.25*estimate+600:
        raise RuntimeError("Time margin insufficient for both prespecified 2M arms and export")
    design=dict(seed=137,envs=512,horizon=16,minibatch=512,updates=updates,decisions_per_arm=updates*8192,
                measured_profile=speed,training_seconds_estimate=estimate,order=["visible","masked"],
                primary="direct paired arena on eight held-out scenario seeds per unordered deck pair",
                secondary=["board","face","tactical stress","policy response to real public leader modifier"])
    (OUTPUT/"leader-design.json").write_text(json.dumps(design))
    paths={}
    for mode in design["order"]:
        label="leader-"+mode
        dest=OUTPUT/label
        job(label,["train.py",*common,"--leader-modifiers",mode,"--updates",updates,"--warmup",2,"--checkpoint",
                   "--keep-initial","--save-every",64,"--snapshot-every",128,"--history-pool",2,"--opponent-fraction",.2,"--out",dest])
        paths[mode]=dest/f"update-{updates:07d}.pt"
        if not paths[mode].is_file():
            raise RuntimeError("Incomplete leader arm")
    job("leader-visible-vs-masked",["evaluate.py","--checkpoint",paths["visible"],"--opponent",paths["masked"],
                                   "--seeds",8,"--seed",9573149,"--device","cuda","--out",OUTPUT/"leader-visible-vs-masked.json"])
if MODE=="belief_study":
    job("belief-permissions",["test_archetype_aux.py"])
    job("belief-amp-contract",["test_amp_recovery.py"])
    parent=ROOT/"resume.pt"
    receipt=json.loads((ROOT/"resume.json").read_bytes())
    if receipt["update"]!=1221 or not parent.is_file():raise RuntimeError("The registered 10M parent is missing")
    common=["--size","small","--envs",512,"--horizon",16,"--minibatch",512,"--precision","fp16",
            "--epochs",2,"--deck-view","remaining","--seed",271,"--threads",2,"--initialize-base",parent]
    rates=[]
    for arm in ("control","learned"):
        profile="belief-profile-"+arm
        job(profile,["train.py",*common,"--archetype-aux",arm,"--updates",6,"--warmup",2,"--out",OUTPUT/profile])
        rates.append(json.loads((OUTPUT/profile/"summary.json").read_bytes())["full_ppo_decisions_per_s"])
    updates=128;estimate=2*updates*8192/min(rates)
    if remaining()<1.25*estimate+600:raise RuntimeError("Insufficient measured time for the two registered arms and export")
    design=dict(seed=271,updates=updates,decisions_per_arm=updates*8192,labels=["Portal Lishenna","Portal Myuu"],
                coefficient={"control":0,"learned":.1},parent_sha=receipt["sha256"],parent_mode="weights only, fresh optimizer and chance streams",
                measured_rates=rates,estimate_seconds=estimate,primary_opportunity_seed=9917119,
                primary="448 games, matched chance and both seats, learned versus control, all seven training decks")
    (OUTPUT/"belief-design.json").write_text(json.dumps(design))
    paths={}
    for arm in ("control","learned"):
        dest=OUTPUT/("belief-"+arm)
        job("belief-"+arm,["train.py",*common,"--archetype-aux",arm,"--updates",updates,"--warmup",2,"--checkpoint",
                          "--keep-initial","--save-every",64,"--snapshot-every",64,"--history-pool",2,"--opponent-fraction",.2,"--out",dest])
        paths[arm]=dest/f"update-{updates:07d}.pt"
        if not paths[arm].is_file():raise RuntimeError("Incomplete belief arm")
    job("belief-learned-vs-control",["evaluate.py","--checkpoint",paths["learned"],"--opponent",paths["control"],"--seeds",8,
        "--seed",9917119,"--device","cuda","--out",OUTPUT/"belief-learned-vs-control.json"])
if MODE=="seed_replication":
    requested=int(os.environ["SWB_DECISIONS"])//1048576
    if requested not in (1,2):raise ValueError("One or two complete independent seeds required")
    qualified=[s for i,s in enumerate([647,983][:requested]) if remaining()>1550*(i+1)+100]
    if not qualified:raise TimeoutError("Insufficient post-build time for a complete 1M replication")
    (OUTPUT/"replication-design.json").write_text(json.dumps(dict(requested=requested,seeds=qualified,
        fresh_initialization=True,decisions_per_seed=1048576,envs=512,horizon=16,epochs=2,minibatch=512,opportunity_seed=86173011)))
    for seed in qualified:
        name=f"replica-{seed}";dest=OUTPUT/name
        job(name,["train.py","--out",dest,"--size","small","--deck-view","remaining","--envs",512,"--horizon",16,
            "--minibatch",512,"--epochs",2,"--precision","fp16","--seed",seed,"--lr",.0001,"--threads",2,
            "--updates",128,"--warmup",2,"--checkpoint","--keep-initial","--save-every",64,"--snapshot-every",64,
            "--history-pool",2,"--opponent-fraction",.2,"--max-seconds",max(1,remaining()-180)])
        final=dest/"update-0000128.pt";initial=dest/"update-0000000.pt"
        if not final.is_file() or not initial.is_file():raise RuntimeError("Incomplete independent seed")
        job(name+"-vs-init",["evaluate.py","--checkpoint",final,"--opponent",initial,"--seeds",4,"--seed",86173011,
            "--device","cuda","--out",OUTPUT/(name+"-vs-init.json")])
if MODE in ("pilot","learn"):
    configs=[]
    for p in OUTPUT.glob("small*/summary.json"):
        r=json.loads(p.read_text());cfg=json.loads((p.parent/"run.json").read_text())["config"]
        if cfg["history"]==24:configs.append((r["full_ppo_decisions_per_s"],cfg))
    cfg=max(configs,key=lambda c:c[0])[1] if configs else {"envs":128,"minibatch":128,"precision":"bf16" if software["bf16"] else "fp16"}
    n,mb=cfg["envs"],cfg["minibatch"]
    phase=OUTPUT/"learn";h=16
    goal=int(os.environ.get("SWB_DECISIONS","1048576"))
    steps=(goal+n*h-1)//(n*h)
    command=["train.py","--out",phase,"--size","small","--envs",n,"--horizon",h,"--minibatch",mb,"--precision",cfg["precision"],
             "--updates",steps,"--warmup",2,"--checkpoint","--keep-initial","--save-every",max(8,steps//8),
             "--snapshot-every",max(8,steps//4),"--history-pool",2,"--opponent-fraction",.20,"--seed",41,
             "--max-seconds",max(1,remaining()-180),"--threads",2]
    job("learn",command)
    pointers=sorted(phase.glob("update-*.pt"))
    if remaining()>180 and len(pointers)>1:
        job("frozen-eval",["evaluate.py","--checkpoint",pointers[-1],"--opponent",pointers[0],"--seeds",2,"--device","cuda","--out",OUTPUT/"vs-init.json"],False)
        if remaining()>100:
            job("face-eval",["evaluate.py","--checkpoint",pointers[-1],"--opponent","face","--seeds",2,"--device","cuda","--out",OUTPUT/"vs-face.json"],False)
index()
stage("completed")
