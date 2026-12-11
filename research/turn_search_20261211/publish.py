"""Keep local results readable during the overnight job; verify the terminal billing receipt."""
from datetime import datetime
import json
from pathlib import Path
import sys
import tempfile
import time
from report import report,secondary_arenas,pay,ROOT
RAW=ROOT/"raw"
END=datetime.fromisoformat("2026-12-11T08:30:00+08:00").timestamp()

def chart(summary,secondary):
    if not summary:return
    cached=Path(tempfile.gettempdir())/"swb-overnight-plotting"
    if cached.is_dir() and str(cached) not in sys.path:sys.path.append(str(cached))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    labels={"deployed":"Turn-search vs action","actors":"Both actors only","search-both":"Both with initial search",
            "A-search":"Action model: search vs actor","B-search":"Turn model: search vs actor",
            "AvParent":"Action actor vs parent","BvParent":"Turn actor vs parent"}
    visual=[(lab,summary[k]) for k,lab in labels.items() if k in summary]
    for key,lab in [("continuation_study/continued-deployed","Continue on cutoff vs action"),("continuation_study/continued-actors","Continue on cutoff: actors only"),
                    ("guided_study/guided-deployed","Policy-guided vs action"),("guided_study/guided-actors","Policy-guided: actors only"),
                    ("exact_study/enumerated-deployed","Exhaustive when feasible vs action"),
                    ("credit_control/credit-v-action","Turn credit only vs action"),
                    ("longitudinal/at12-deployed","New seeds at 12 updates"),
                    ("longitudinal/deployed","New seeds at 48 updates"),
                    ("longitudinal/sampled-deployed","48 updates with policy sampling"),
                    ("retry_control/retry-deployed","Symmetric retraining with retry limit")]:
        if key in secondary:visual.append((lab,secondary[key]))
    font=Path("C:/Windows/Fonts/msyh.ttc")
    chinese=font.is_file()
    if chinese:
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=str(font)).get_name()
        terms={"Turn-search vs action":"回合模型开搜索，对动作模型逐动作","Both actors only":"两组均逐动作","Both with initial search":"两组均开初版搜索",
               "Action model: search vs actor":"同一动作模型，开搜索对关搜索","Turn model: search vs actor":"同一回合模型，开搜索对关搜索",
               "Action actor vs parent":"动作模型逐动作，对冻结父模型","Turn actor vs parent":"回合模型逐动作，对冻结父模型",
               "Continue on cutoff vs action":"截断后继续规划，对动作模型","Continue on cutoff: actors only":"继续规划版，两组均逐动作",
               "Policy-guided vs action":"策略引导搜索，对动作模型","Policy-guided: actors only":"策略引导版，两组均逐动作",
               "Exhaustive when feasible vs action":"小局面穷举，对动作模型",
               "Turn credit only vs action":"仅按回合给回报，对动作模型",
               "New seeds at 12 updates":"新种子，继续规划版，第 12 轮",
               "New seeds at 48 updates":"新种子，继续规划版，第 48 轮",
               "48 updates with policy sampling":"第 48 轮，双方按策略分布采样",
               "Symmetric retraining with retry limit":"双方限制重复取消融合后重训"}
        visual=[(terms[k],r) for k,r in visual]
    fig,ax=plt.subplots(figsize=(8.6,max(3.2,.48*len(visual)+1.6)),layout="constrained")
    ax.axvline(50,color="#999999",lw=1,ls="--")
    for i,(label,r) in enumerate(visual):
        m=100*r["mean"]
        ax.errorbar(m,i,xerr=[[m-100*r["lo95"]],[100*r["hi95"]-m]],fmt="o",capsize=3,color="#134e62")
        ax.text(99,i,f"{m:.1f}%",va="center",ha="right",fontsize=9)
    ax.set(yticks=range(len(visual)),yticklabels=[k for k,_ in visual],xlim=(0,100),
           xlabel="第一方换边得分率（%），线段为 95% 自助法区间" if chinese else "Paired game score (%) with 95% bootstrap interval")
    ax.invert_yaxis();ax.spines[["right","top"]].set_visible(False)
    fig.savefig(ROOT/"paired-results.png",dpi=150);plt.close(fig)
    from paired_effects import effects
    holdout=[r for r in effects() if "/reserved-" in r["first"]]
    if holdout:
        names={"turn-credit":("整回合信用分配","Turn credit only"),"tactical-only":("只在斩杀时采用搜索","Tactical-only search"),
               "continue":("预算用尽时继续规划","Replan on cutoff"),"exact":("限额穷举","Bounded enumeration"),
               "guided":("策略及价值引导","Policy and value guidance")}
        fig,ax=plt.subplots(figsize=(8.4,3.8),layout="constrained")
        ax.axvline(0,color="#888",lw=1,ls="--")
        bound=max(10,max(max(abs(r["lo95"]),abs(r["hi95"]))*100 for r in holdout)+3)
        for i,r in enumerate(holdout):
            m=r["mean"]*100
            ax.errorbar(m,i,xerr=[[m-100*r["lo95"]],[100*r["hi95"]-m]],fmt="o",color="#134e62",capsize=3)
        labs=[names[r["first"].split("/reserved-")[-1]][0 if chinese else 1] for r in holdout]
        ax.set(yticks=range(len(labs)),yticklabels=labs,xlim=(-bound,bound),
               xlabel="相对逐动作基线的得分差（百分点），按相同开局配对，线段为 95% 区间" if chinese else "Difference from action baseline (percentage points), paired 95% interval",
               title="全新发牌，对另一个训练种子的逐动作模型" if chinese else "Fresh deals against an independently trained action opponent")
        ax.invert_yaxis();ax.spines[["right","top"]].set_visible(False)
        fig.savefig(ROOT/"holdout-results.png",dpi=150);plt.close(fig)

def run():
    last=None
    while time.time()<END+60:
        try:
            s=report();ss=secondary_arenas()
            key=[(k,r["mean"],r["pairs"]) for k,r in (s|ss).items()]
            if last!=key:
                try:chart(s,ss)
                except (ImportError,ValueError) as exc:print("plot",exc,flush=True)
                last=key
            _,_,final=pay()
            if final:break
        except (FileNotFoundError,ValueError,PermissionError) as exc:print(type(exc).__name__,str(exc)[:100],flush=True)
        time.sleep(45)
    report()
if __name__=="__main__":run()

