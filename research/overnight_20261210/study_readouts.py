"""Evaluate recovered study checkpoints and finish any missing remote arenas on local CPU."""
import json
import time
from learning_watch import RAW,END,launch,arena

def checkpoints(folder):
    if not (folder/"summary.json").is_file():return []
    return sorted(folder.glob("update-*.pt"))

def score(name,path):
    launch("conditional-"+name,["conditional_value_suite.py","--data",RAW/"conditional-value-suite.npz","--checkpoint",path],"v5-runtime")

def main():
    while time.time()<END-150:
        for session in sorted(RAW.glob("swb-research-*")):
            root=session/"results"
            if not root.exists():continue
            cp=checkpoints(root/"learn")
            if cp:score("small-1m",cp[-1])
            for mode,names,runtime in [("deck",("study-initial","study-remaining"),"validation-runtime"),
                                       ("memory",("memory-masked","memory-visible"),"v5-runtime")]:
                left,right=[checkpoints(root/n) for n in names]
                if not left or not right:continue
                for name,files in zip(names,(left,right)):
                    # Historic and current-deck weights are compatible with v5 through their v4 prefix.
                    score(name,files[-1])
                    launch("stress-"+name,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",files[-1]],runtime)
                if not (session/"released.json").exists():continue
                if mode=="deck":
                    tests=[("remaining-vs-initial-deck",right[-1],left[-1]),("remaining-vs-face",right[-1],"face"),("initial-deck-vs-face",left[-1],"face")]
                    size=4;seed=9103871
                else:
                    tests=[("memory-visible-vs-masked",right[-1],left[-1]),*[(name+"-vs-"+op,cp[-1],op) for name,cp in zip(names,(left,right)) for op in ("board","face")]]
                    size=4;seed=9173123
                for label,agent,opp in tests:
                    if not (root/(label+".json")).exists():
                        count=8 if label=="memory-visible-vs-masked" else size
                        arena(label,agent,opp,count,seed,runtime)
        time.sleep(40)
if __name__=="__main__":main()
