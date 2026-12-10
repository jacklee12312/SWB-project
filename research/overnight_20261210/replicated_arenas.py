"""Uncertainty for two trained policy pairs tested on shared chance seeds and swapped seats."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from runtime import sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def summarize(paths):
    runs=[json.loads(p.read_bytes()) for p in paths]
    by_seed=[]
    for run in runs:
        blocks=defaultdict(dict)
        for row in run["cases"]:
            key=row["deck_a"],row["deck_b"]
            blocks[key].setdefault(row["seed"],{})[row["agent_seat"]]=row["score"]
        assert len(blocks)==28 and all(len(a)==8 and all(set(s)=={0,1} for s in a.values()) for a in blocks.values())
        by_seed.append(blocks)
    for key in by_seed[0]:
        assert by_seed[0][key].keys()==by_seed[1][key].keys()
    data=np.array([[[sum(rec[k][seed].values())/2 for seed in sorted(rec[k])] for k in sorted(rec)] for rec in by_seed])
    assert np.allclose(data.mean((1,2)),[r["score"] for r in runs])
    mean=data.mean(0)
    indices=np.random.default_rng(372818).integers(0,8,(10000,28,8))
    sample=mean[np.arange(28)[None,:,None],indices].mean((1,2))
    return dict(fixed_training_seeds=2,opportunity_pairs=224,physical_games=896,score=float(mean.mean()),
        conditional_95=np.quantile(sample,[.025,.975]).tolist(),
        per_seed=[{k:r[k] for k in ("wins","losses","draws_or_truncations","score","paired_95_interval")} for r in runs],
        difference_between_training_pairs=float(data[1].mean()-data[0].mean()),pair_correlation=float(np.corrcoef(data.reshape(2,-1))[0,1]),
        source=[dict(path=str(p.relative_to(RAW)).replace(chr(92),"/"),sha=sha(p)) for p in paths])


def run():
    runs={}
    order=[next(RAW.glob(f"swb-research-*/results/order-{s}-visible-vs-masked.json"),None) for s in (113,229)]
    if all(order):runs["board_order"]=summarize(order)
    fusion=[RAW/f"fusion-ppo-{s}-direct.json" for s in (191,307)]
    if all(p.exists() for p in fusion):runs["fusion"]=summarize(fusion)
    atomic_json(RAW/"replicated-arenas.json",dict(studies=runs,
        scope="Within each unordered deck pairing, resample its eight chance seeds with replacement. Share the index draw across training seeds and across seat swaps. The conditional interval treats the two trained policy pairs as fixed; two training seeds do not give a reliable population interval for future training runs. Draw or decision cap scores one half."))


if __name__=="__main__":run()
