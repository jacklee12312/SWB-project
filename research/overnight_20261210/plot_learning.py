"""Plot held-out scores at actual durable experience, using the same opportunities per series."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def read(p):
    return json.loads(p.read_bytes())


def points(kind,parent_label,step_size):
    rows=[[],[],[]]
    for label in ("parent","2m","4m","6m","8m","10m"):
        if label=="parent":
            arena=None
            board=RAW/(kind+"-parent-vs-board.json")
            stress=RAW/("stress-"+parent_label+".json")
        elif kind=="tiny":
            arena=RAW/(f"tiny-{label}-vs-frozen-1m.json")
            board=RAW/(f"tiny-{label}-vs-board.json")
            stress=RAW/(f"stress-tiny-extended-{label}.json")
        else:
            arena=RAW/(f"scale-{label}-vs-parent.json")
            board=RAW/(f"scale-{label}-vs-board.json")
            stress=RAW/(f"stress-scale-{label}.json")
        for col,path in enumerate((arena,board,stress)):
            if path is None or not path.is_file():
                continue
            d=read(path)
            if col in (0,1):
                if d["games"]!=224:
                    raise ValueError("Unexpected opportunity count for "+str(path))
                y,ci=d["score"],d["paired_95_interval"]
            else:
                y,ci=d["summary_equal_family"]["complete"],None
            x=d["update"]*step_size/1e6
            rows[col].append((x,y,ci))
    return rows


def main():
    font_path=Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    admission=RAW/"scale-admission.json"
    curves=[("Tiny · 40 万参数",points("tiny","tiny-0001024",1024),"#166375","o")]
    if admission.is_file():
        a=read(admission);run=read((LAB/a["parent"]).parent/"run.json")["spec"]
        curves.append(("Small · 620 万参数",points("scale",a["selected"],run["envs"]*run["horizon"]),"#ad512d","s"))
    if not any(x>1.8 for _,series,_,_ in curves for panel in series for x,y,ci in panel):
        return
    fig,axes=plt.subplots(1,3,figsize=(12.4,4.0),sharey=True)
    labels=["与各自冻结的 1M 父模型对战","与相同固定控场策略对战","在限步内完成当回合斩杀"]
    for col,(ax,title) in enumerate(zip(axes,labels)):
        for name,series,color,marker in curves:
            items=sorted(series[col])
            if not items:
                continue
            xs=[it[0] for it in items];ys=[it[1] for it in items]
            if col<2:
                err=[[max(0,v-ci[0]) for _,v,ci in items],[max(0,ci[1]-v) for _,v,ci in items]]
                ax.errorbar(xs,ys,yerr=err,color=color,marker=marker,label=name,capsize=3,linewidth=1.8,markersize=4)
            else:
                ax.plot(xs,ys,color=color,marker=marker,label=name,linewidth=1.8,markersize=4)
        if col==0:
            ax.axhline(.5,color="#555555",linestyle="--",linewidth=.85)
        ax.set(xlabel="累计环境决策（百万）",title=title,ylim=(0,1.02))
        ax.yaxis.set_major_formatter(PercentFormatter(1));ax.grid(axis="y",alpha=.18)
        ax.spines[["top","right"]].set_visible(False)
    handles,leg=axes[2].get_legend_handles_labels()
    if handles:
        fig.legend(handles,leg,loc="upper center",bbox_to_anchor=(.5,1.05),frameon=False,ncol=2)
    fig.subplots_adjust(top=.79,bottom=.23,left=.06,right=.99,wspace=.16)
    fig.text(.055,.025,"对战每个点 224 局，同一开局换边，误差线为按对阵分层的 95% 区间。斩杀使用 12 类共 240 个固定局面。",fontsize=8.5)
    dest=LAB/"learning-curves.png"
    tmp=LAB/"learning-curves.pending.png"
    fig.savefig(tmp,dpi=155,bbox_inches="tight",facecolor="white");plt.close(fig);tmp.replace(dest)


if __name__=="__main__":
    main()
