"""Score integrated leader-policy checkpoints on fixed ordinary and tactical opportunities."""
import time

from learning_watch import END, RAW, arena, launch


if __name__=="__main__":
    while time.time()<END-150:
        for results in RAW.glob("swb-research-*/results"):
            weights={}
            for mode in ("visible","masked"):
                label=f"leader-{mode}"
                folder=results/label
                cp=folder/"update-0000256.pt"
                if not cp.exists() or not (folder/"summary.json").exists():
                    continue
                weights[mode]=cp
                launch("effect-"+label,["leader_policy_effect.py","--data",RAW/"leader-policy-visits.npz","--checkpoint",cp],"v6-runtime")
                launch("stress-"+label,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",cp],"v6-runtime")
                arena(label+"-vs-board",cp,"board",4,9594301,"v6-runtime")
                arena(label+"-vs-face",cp,"face",4,9594301,"v6-runtime")
            if len(weights)==2 and (results.parent/"released.json").exists() and not (results/"leader-visible-vs-masked.json").exists():
                arena("leader-visible-vs-masked",weights["visible"],weights["masked"],8,9573149,"v6-runtime")
        time.sleep(55)
