"""Score immutable checkpoints on a frozen, engine-solved tactical suite."""
import time
from learning_watch import END, PILOT, RAW, launch, at_least

def score(name,checkpoint,runtime="ppo-v4a-runtime"):
    if checkpoint and checkpoint.exists():
        launch("stress-"+name,["tactical_stress.py","--suite",RAW/"tactical-stress-suite.json","--checkpoint",checkpoint],runtime)

def main():
    while time.time()<END-150:
        for it in (0,128,256,512,768,1024):
            score(f"tiny-{it:07d}",PILOT/f"update-{it:07d}.pt")
        for it in (0,64,128,256,384,512):
            for learn in sorted(RAW.glob("swb-research-*/results/learn")):
                score(f"small-{it:07d}",learn/f"update-{it:07d}.pt")
        score("tiny-h0-1m",at_least(RAW/"tiny-h0-1m",1024))
        for million in (2,4,6,8,10):
            score(f"tiny-extended-{million}m",at_least(RAW/"tiny-extended",(million*1000000+1023)//1024))
        for study in RAW.glob("swb-research-*/results"):
            for arm in ("study-initial","study-remaining"):
                folder=study/arm
                files=sorted(folder.glob("update-*.pt"))
                if (folder/"summary.json").exists() and files:
                    score(arm,files[-1],"validation-runtime")
        time.sleep(45)

if __name__=="__main__":main()
