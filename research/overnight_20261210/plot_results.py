"""Render the collected checkpoint and throughput evidence into a standalone report figure."""
import json
from pathlib import Path
import re
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT=Path(__file__).resolve().parent
RAW=ROOT/"raw"
def read(path):return json.loads(path.read_bytes())

def figure():
    bench=read(ROOT/"BENCHMARKS.json")
    fig,axes=plt.subplots(1,2,figsize=(11.6,4.6),layout="constrained")
    colors={"tiny":"#086f80","small":"#ba5b29"}
    ax=axes[0]
    for size,factor,label in [("tiny",1024,"Tiny 0.40M"),("small",2048,"Small 6.20M")]:
        series=[]
        for file in RAW.glob(f"stress-{size}-*.json"):
            if not re.fullmatch(r"stress-(tiny|small)-\d+",file.stem):continue
            result=read(file)
            series.append((result["update"]*factor/1e6,result["summary_equal_family"]["complete"]))
        if series:
            xs,ys=zip(*sorted(series))
            ax.plot(xs,ys,"o-",markersize=5,color=colors[size],label=label,linewidth=1.8)
    ax.set(xlabel="Training decisions (millions)",ylabel="Greedy full-turn lethal completion",ylim=(0,1),
           title="Fixed tactical positions");ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(frameon=False,loc="upper left");ax.grid(axis="y",alpha=.16)
    ax=axes[1]
    named=[("small-128","Small / H24 / BF16*"),("small-h0","Small / H0 / BF16*"),("base-128","Base / H24 / BF16*"),
           ("small-fp16-128","Small / H24 / FP16"),("base-fp16-128","Base / H24 / FP16"),("small-fp32-128","Small / H24 / FP32")]
    runs={r["name"]:r for r in bench["transformer_runs"] if r["session"]}
    rows=[(label,runs[k]["full_ppo_decisions_per_s"]) for k,label in named if k in runs]
    if rows:
        names,values=zip(*rows)
        bars=ax.barh(names,values,color=["#51768b" if "BF16" in n else "#417a59" for n in names],height=.61)
        ax.bar_label(bars,fmt="%.0f",padding=4,fontsize=9);ax.set_xlim(0,max(values)*1.20);ax.invert_yaxis()
    ax.set(xlabel="Complete PPO decisions / second",title="Colab T4 throughput, 128 environments")
    for a in axes:
        a.spines[["right","top"]].set_visible(False)
        a.title.set_fontweight("bold")
    fig.suptitle("SWB  ·  self-play research",x=.055,ha="left",size=14,weight="bold")
    fig.text(.055,-.07,"240 solved variants from 12 templates; one training seed per line.    * BF16 on T4 includes software support.",fontsize=9,color="#4b5357")
    temp=ROOT/"research-results.pending.png"
    fig.savefig(temp,dpi=160,bbox_inches="tight",facecolor="white");plt.close(fig);temp.replace(ROOT/"research-results.png")
if __name__=="__main__":figure()
