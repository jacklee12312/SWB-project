"""Plot measured public-memory readout and in-game effects with explicit evaluation populations."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

LAB=Path(__file__).resolve().parent
RAW=LAB/"raw"


def read(stem):return json.loads((RAW/(stem+".json")).read_bytes())


def main():
    font_path=Path("C:/Windows/Fonts/msyh.ttc")
    if font_path.is_file():
        font_manager.fontManager.addfont(font_path)
        plt.rcParams["font.family"]=font_manager.FontProperties(fname=font_path).get_name()
    plt.rcParams["axes.unicode_minus"]=False
    rule=read("recurrent-rule-results");clock=read("clock-rehearsal-results")
    old=read("board-clock-transfer")["changes"];new=read("clock-rehearsal-transfer")["changes"]
    fig=plt.figure(figsize=(12.9,6.0),layout="constrained",facecolor="white")
    gs=fig.add_gridspec(2,3,height_ratios=[1,8])
    head=fig.add_subplot(gs[0,:]);head.axis("off")
    head.text(0,.82,"公开历史怎样影响实际决策",fontsize=21,fontweight="bold",ha="left",color="#142d3d")
    head.text(0,.10,"三项独立检验分别衡量规则分布预测、限时斩杀与完整普通对局。",fontsize=11,color="#3c5160")
    axes=[fig.add_subplot(gs[1,k]) for k in range(3)]
    gray="#74808c";blue="#166482";teal="#09846f";gold="#a85e18"
    for ax in axes:
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0);ax.grid(axis="x",alpha=.17);ax.set_axisbelow(True)
    ax=axes[0];rr=rule["learned"]
    vals=[sum(r["test"]["all"]["ce"] for r in rr[k])/len(rr[k]) for k in ("recent24_GRU","full_GRU","native_register_DeepSets")]
    vals.append(rule["exact_register"]["all"]["ce"])
    ys=[3,2,1,0];ax.barh(ys,vals,color=[gray,blue,teal,"#355546"],height=.48)
    for y,v in zip(ys,vals):ax.text(v+.022,y,f"{v:.3f}",va="center",fontsize=10)
    ax.set_yticks(ys,["24 事件 GRU","整局死亡流 GRU","登记表 + 无循环网络","登记表 + 规则"])
    ax.set(xlim=(0,1.41),ylim=(-.7,3.7),xlabel="复苏身份交叉熵（越低越好）")
    ax.set_title("1　能否还原规则？\n132 场留出牌局，1,735 个机会",loc="left",fontsize=11,pad=15)
    ax=axes[1];result=clock["summary"]["won"];n=result["games"];counts=result["counts"]
    vs=[100*counts[k]/n for k in ("parent","masked","visible")]
    ax.barh([2,1,0],vs,color=[gray,blue,teal],height=.46)
    for y,v,k in zip([2,1,0],vs,("parent","masked","visible")):ax.text(v+1,y,f"{counts[k]}/{n}",va="center",fontsize=10)
    ax.set_yticks([2,1,0],["冻结父模型","阶段遮挡","阶段可见"])
    ax.set(xlim=(0,81),ylim=(-.65,2.65),xlabel="在该窗口完成斩杀（%）")
    ax.set_title("2　能否改变所选打法？\n公开时钟，768 个留出窗口",loc="left",fontsize=11,pad=15)
    ax=axes[2];rs=[old["visible"],old["visible-gated"],new["visible"]]
    for y,r,col in zip([2,1,0],rs,[gold,blue,teal]):
        v=100*r["delta"];lo,hi=[100*x for x in r["paired_95"]]
        ax.errorbar(v,y,xerr=[[max(0,v-lo)],[max(0,hi-v)]],fmt="o",color=col,markersize=7,capsize=4,lw=2)
        ax.text(v,y+.26,f"{v:+.2f}",ha="center",fontsize=10,color=col)
    ax.axvline(0,color="#444444",lw=.8,ls="--");ax.set_yticks([2,1,0],["只练残局","有对应场牌才启用","加入普通局面约束"])
    ax.set(xlim=(-58,7),ylim=(-.65,2.65),xlabel="相对各自父基线的得分差（百分点）")
    ax.set_title("3　能否保留完整对局强度？\n对固定控场，每个模型各 448 局",loc="left",fontsize=11,pad=15)
    for ax in axes:ax.tick_params(labelsize=9);ax.xaxis.label.set_size(9)
    fig.supxlabel("左图取三个拟合种子的平均值，固有目标熵为 0.106。中图只计当回合斩杀。右图为同开局换边差及 95% 配对区间，各实验使用自己的留出种子。",fontsize=9,color="#3c5160")
    fig.savefig(LAB/"observation-results.png",dpi=160,facecolor="white");plt.close(fig)


if __name__=="__main__":main()
