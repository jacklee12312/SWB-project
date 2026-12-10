"""A prespecified checkpoint tournament using the same held-out chance seeds for every edge."""
import itertools
import json
from pathlib import Path
import time
from learning_watch import RAW, END, PILOT, arena, at_least
from train import atomic_json

SEED=9827039
SEEDS=4
ORDER=("tiny-init","tiny-h24-1m","tiny-h0-1m","small-h24-1m","tiny-h24-4m")
def checkpoint_paths():
    choices={ORDER[0]:PILOT/"update-0000000.pt",ORDER[1]:PILOT/"update-0001024.pt",
             ORDER[2]:RAW/"tiny-h0-1m/update-0001024.pt",
             ORDER[4]:at_least(RAW/"tiny-extended",(4_000_000+1023)//1024)}
    for learn in sorted(RAW.glob("swb-research-*/results/learn")):
        cp=at_least(learn,512)
        if cp:choices[ORDER[3]]=cp
    return {name:path for name,path in choices.items() if path and path.exists()}

def update():
    available=checkpoint_paths();rows=[]
    for a,b in itertools.combinations(ORDER,2):
        if a not in available or b not in available:continue
        name=f"tournament-{a}-vs-{b}"
        # Preserve which policy is on which deck through the complete evaluation; reverse cells are complements.
        arena(name,available[a],available[b],SEEDS,SEED)
        result=RAW/(name+".json")
        if not result.exists():continue
        r=json.loads(result.read_bytes())
        rows.append(dict(row=a,col=b,games=r["games"],score=r["score"],interval=r["paired_95_interval"],
                         hashes=[r["checkpoint_sha256"],r["opponent_sha256"]],source=result.name))
    table={a:{b:(.5 if a==b else None) for b in ORDER} for a in ORDER}
    for r in rows:
        table[r["row"]][r["col"]]=r["score"];table[r["col"]][r["row"]]=1-r["score"]
    atomic_json(RAW/"checkpoint-tournament.json",dict(seed=SEED,chance_seeds_per_matchup=SEEDS,
          order=ORDER,available={k:Path(v).name for k,v in available.items()},matrix=table,edges=rows,
          diagonal="By symmetry; reverse cells are complements of the measured paired edge.",
          environment="Frozen PPO v4a; same seven decks, greedy policies and two assignments per seed."))
    return len(rows)==len(ORDER)*(len(ORDER)-1)//2

if __name__=="__main__":
    while time.time()<END-150:
        if update():break
        time.sleep(75)
