"""Run one pinned SWB PPO workload in a fresh Colab kernel."""
import concurrent.futures
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

WORK = Path("/content/swb-t4-work")
REPORT = Path("/content/swb-t4-report.json")
REV = "02597ae86072df062090af6c24d1d3cdf8c92c11"
WORK.mkdir(exist_ok=True)
def run(argv, cwd=WORK, env=None, timeout=600):
    p = subprocess.run(list(map(str, argv)), cwd=cwd, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, text=True, errors="replace", timeout=timeout)
    if p.returncode:
        raise RuntimeError(f"{Path(str(argv[0])).name} failed ({p.returncode}): {p.stdout[-2300:]}")
    return p.stdout.strip()

def stage(label):
    print("SWB_STAGE", label, flush=True)

def main():
    gpu = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
    if "T4" not in gpu or len(gpu.splitlines()) != 1:
        raise RuntimeError(f"Expected one T4, got {gpu}")
    stage(gpu)
    uv = shutil.which("uv")
    if not uv:
        run([sys.executable, "-m", "pip", "install", "--quiet", "uv"])
        uv = shutil.which("uv") or str(Path(sys.executable).with_name("uv"))
    venv = WORK / "venv"
    run([uv, "venv", "--python", "3.12.3", venv])
    py = str(venv / "bin/python")
    env = {**os.environ, "PYO3_PYTHON": py, "PATH": str(Path.home()/".cargo/bin")+":"+os.environ["PATH"]}
    core = WORK / "swb-core"
    def canonical_decks():
        decks=json.loads((core/"data/decks/fixtures.json").read_bytes())
        assert len(decks)==7
        return hashlib.sha256(json.dumps(decks,sort_keys=True,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()

    def build_engine():
        run(["git", "init", "-q", core])
        run(["git", "fetch", "-q", "--depth=1", "https://github.com/jacklee12312/swb-core.git", REV], cwd=core)
        run(["git", "checkout", "--detach", "-q", "FETCH_HEAD"], cwd=core)
        assert run(["git", "rev-parse", "HEAD"], cwd=core) == REV
        assert canonical_decks()=="6f14e13dca5481ce19c3914abd9c7ee6a5876a75619b802741cbc88a3d23572c"
        assert hashlib.sha256((core/"data/bundle.json").read_bytes()).hexdigest()=="83f0b58f53ef8d2ea687d19cbf344eb96dc1407c48b9d67df3fe91a5e53fb7db"
        if not shutil.which("cargo",path=env["PATH"]):
            installer=WORK/"rustup.sh"
            urllib.request.urlretrieve("https://sh.rustup.rs", installer)
            run(["sh", installer, "-y", "--profile", "minimal", "--no-modify-path"],env=env)
        stage("Compiling pinned engine in release mode")
        run(["cargo","build","--release","--locked","--features","python"],cwd=core,env=env,timeout=900)
        shutil.copy2(core/"target/release/libswb_core.so",core/"python/swb_core.so")

    def install_torch():
        stage("Installing Linux PyTorch 2.5.1+cu121 and NumPy")
        wheel = "https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp312-cp312-linux_x86_64.whl"
        run([uv,"pip","install","--python",py,"--index-url","https://pypi.org/simple","numpy==2.5.1",wheel],timeout=850)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        builds = [pool.submit(f) for f in (build_engine,install_torch)]
        for build in concurrent.futures.as_completed(builds):
            build.result()
    info=json.loads(run([py,"-c","import json,numpy,torch; print(json.dumps([torch.__version__,torch.version.cuda,torch.cuda.get_device_name(0),numpy.__version__]))"]))
    assert info[:2]==["2.5.1+cu121","12.1"] and "T4" in info[2]
    stage("Checking Game and BatchEnv")
    smoketest=run([py,"-B","tools/selftest.py"],cwd=core)
    stage("Timing seed 41 with two warmups and 16 measured updates")
    raw=WORK/"benchmark.json"
    measured=run([py,"-B","tools/ppo_bench.py","--device","cuda","--seed","41","--envs","128",
         "--env-threads","8","--torch-threads","4","--horizon","32","--epochs","2","--minibatch","512",
         "--warmup","2","--updates","16","--output",raw],cwd=core,timeout=180)
    b=json.loads(raw.read_text())
    print("SWB_STAGE",measured,flush=True)
    import base64, zlib
    print("SWB_RAW="+base64.b64encode(zlib.compress(raw.read_bytes())).decode("ascii"),flush=True)
    assert b["parameters"]==403425 and b["totals"]["decisions"]==65536 and b["totals"]["optimizer_steps"]==256
    assert b["parameter_delta_max"]>0 and len(b["updates"])==16
    b["decks_canonical_sha256"]=canonical_decks()
    cpu=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name")),None)
    quota=Path("/sys/fs/cgroup/cpu.max")
    b.update(engine_commit=REV, gpu_info=gpu, platform=platform.platform(), cpu=cpu, cpu_affinity=len(os.sched_getaffinity(0)),
             cpu_quota=quota.read_text().strip() if quota.exists() else None, numpy_version=info[-1],
             rust=run(["rustc","--version"],env=env), smoke=smoketest[-350:], build="cargo build --release --locked --features python")
    REPORT.write_text(json.dumps(b, indent=2, allow_nan=False)+"\n")
    print("SWB_REPORT="+base64.b64encode(zlib.compress(REPORT.read_bytes())).decode("ascii"), flush=True)
    stage("Completed")

main()
