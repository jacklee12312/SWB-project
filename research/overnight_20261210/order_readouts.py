"""Fixed local secondary assessments for the preregistered PPO board-order arms."""
import time

from learning_watch import END, RAW, arena, launch

if __name__=="__main__":
    while time.time()<END-150:
        for session in RAW.glob("swb-research-*/results"):
            for seed in (113,229):
                weights={}
                for mode in ("masked","visible"):
                    label=f"order-{seed}-{mode}"
                    folder=session/label
                    cp=folder/"update-0000128.pt"
                    if not cp.exists() or not (folder/"summary.json").exists():
                        continue
                    weights[mode]=cp
                    launch("stress-"+label,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",cp],"validation-runtime")
                    arena(label+"-vs-board",cp,"board",4,9494129,"validation-runtime")
                    arena(label+"-vs-face",cp,"face",4,9494129,"validation-runtime")
                if len(weights)==2:
                    label=f"order-{seed}-visible-vs-masked"
                    launch("symmetry-"+str(seed),["board_order_pairs.py","--data",RAW/"board-order-pairs.npz",
                           "--checkpoint",weights["masked"],"--checkpoint",weights["visible"]],"validation-runtime")
                    if (session.parent/"released.json").exists() and not (session/(label+".json")).exists():
                        arena(label,weights["visible"],weights["masked"],8,9473137,"validation-runtime")
        time.sleep(55)
