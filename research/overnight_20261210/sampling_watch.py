"""Use common unseen chance seeds for stochastic and greedy deployment at 1M and 10M."""
import json
from learning_watch import END,RAW,ROOT,launch
import time


def evaluate(label,cp,opponent,temperature,other):
    launch("deployment-"+label,["evaluate.py","--checkpoint",cp,"--opponent",opponent,"--temperature",temperature,
        "--opponent-temperature",other,"--seed",9922313,"--seeds",4,"--device","cpu"],"v61-runtime")


if __name__=="__main__":
    parent=ROOT/json.loads((RAW/"scale-admission.json").read_bytes())["parent"]
    for t in (0,1):evaluate("small-1m-t"+str(t),parent,"board",t,0)
    while time.time()<END-2400:
        latest=next(iter(sorted(RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt"))),None)
        if latest is not None:
            evaluate("small-10m-vs-1m-t1",latest,parent,1,1)
            for t in (0,1):evaluate("small-10m-t"+str(t),latest,"board",t,0)
            break
        time.sleep(55)
