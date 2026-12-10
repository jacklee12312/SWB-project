"""Evaluate trained belief checkpoints on closed-list calibration, scripted opponents and tactics."""
from learning_watch import END,RAW,arena,launch
import time


if __name__=="__main__":
    while time.time()<END-150:
        for results in RAW.glob("swb-research-*/results"):
            weights={}
            for mode in ("control","learned"):
                folder=results/("belief-"+mode)
                cp=folder/"update-0000128.pt"
                if not cp.is_file() or not (folder/"summary.json").is_file():continue
                weights[mode]=cp
                launch("auxiliary-generalization-"+mode,["auxiliary_readout.py","--checkpoint",cp],"v62-runtime")
                launch("stress-belief-"+mode,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",cp],"v62-runtime")
                arena("belief-"+mode+"-vs-board",cp,"board",4,9929217,"v62-runtime")
            if len(weights)==2 and (results.parent/"released.json").is_file() and not (results/"belief-learned-vs-control.json").exists():
                arena("belief-learned-vs-control",weights["learned"],weights["control"],8,9917119,"v62-runtime")
        time.sleep(55)
