"""Frozen, paired evidence for predeclared cumulative exposures of the selected Small parent."""
import json
import math
import time
from learning_watch import END,RAW,ROOT,at_least,arena,tactics,launch

def read(p):return json.loads(p.read_bytes())
def assess(name,cp,parent,runtime,seed=9318181,seeds=4):
    launch("stress-"+name,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",cp],runtime)
    launch("conditional-"+name,["conditional_value_suite.py","--data",RAW/"conditional-value-suite.npz","--checkpoint",cp],"v5-runtime")
    arena(name+"-vs-parent",cp,parent,seeds,seed,runtime)
    arena(name+"-vs-board",cp,"board",seeds,9360187,runtime)
def main():
    while time.time()<END-150:
        admission=RAW/"scale-admission.json"
        if admission.exists():
            record=read(admission);parent=ROOT/record["parent"];runtime=record["runtime"]
            blocks=[]
            for folder in RAW.glob("swb-research-*/results/scale-learn"):
                if (folder/"run.json").exists():blocks.append(folder)
            for million in (2,4,6,8,10):
                for folder in blocks:
                    spec=read(folder/"run.json")["spec"];batch=spec["envs"]*spec["horizon"]
                    cp=at_least(folder,math.ceil(million*1_000_000/batch))
                    if cp:
                        assess(f"scale-{million}m",cp,parent,runtime);break
            for folder in blocks:
                session=folder.parent.parent
                if (folder/"summary.json").exists() and (session/"released.json").exists():
                    files=sorted(folder.glob("update-*.pt"))
                    if files:
                        if not (session/"results/scale-final-vs-parent.json").exists():
                            arena("scale-final-vs-parent",files[-1],parent,6,9318181,runtime)
                        arena("scale-final-vs-face",files[-1],"face",6,9318181,runtime)
        time.sleep(40)
if __name__=="__main__":main()
