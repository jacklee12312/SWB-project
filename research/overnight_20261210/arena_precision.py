"""Estimate frozen-checkpoint arena size from actual two-seat opportunity variance."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import NormalDist, variance
import numpy as np

RAW=Path(__file__).resolve().parent/"raw"


def study(path):
    r=json.loads(path.read_bytes())
    g=defaultdict(lambda:defaultdict(dict))
    for row in r["cases"]:
        cell=(row["deck_a"],row["deck_b"])
        pair=g[cell][row["seed"]]
        assert row["agent_seat"] not in pair
        pair[row["agent_seat"]]=row["score"]
    assert all(set(v)=={0,1} for s in g.values() for v in s.values())
    pair_scores=[[sum(y.values())/2 for y in x.values()] for x in g.values()]
    assert len(set(map(len,pair_scores)))==1
    n=len(pair_scores[0]);k=len(g)
    v=sum(variance(x) for x in pair_scores)/k
    mean=np.mean(pair_scores)
    assert np.isclose(mean,r["score"]) and 2*k*n==r["games"]
    # Var(uniformly stratified mean) = V / (K*n), V = mean within-stratum opportunity variance.
    se=math.sqrt(v/(k*n));z=NormalDist().inv_cdf(.975);power=NormalDist().inv_cdf(.80)
    options=[]
    for delta in (.02,.03,.05):
        precision=max(2,math.ceil(z*z*v/(k*delta**2)))
        detection=max(2,math.ceil((z+power)**2*v/(k*delta**2)))
        upper=max(2,math.ceil((z+power)**2*.25/(k*delta**2)))
        options.append(dict(difference=delta,ci_precision_games=2*k*precision,
            detection_chances_per_matchup=detection,detection_games=2*k*detection,
            max_variance_detection_games=2*k*upper,estimated_cpu_hours=r["seconds"]*(2*k*detection/r["games"])/3600))
    return dict(source=path.name,source_sha256=sha256(path.read_bytes()).hexdigest(),games=r["games"],score=r["score"],
        strata=k,chances_per_stratum=n,within_pair_variance=v,standard_error=se,empirical_normal_half_width=z*se,
        observed_bootstrap_interval=r["paired_95_interval"],options=options)


def main():
    names=["late-small-10m-vs-8m","late-small-10m-vs-6m","scale-10m-vs-parent","deployment-small-10m-vs-1m-t1"]
    results={n:study(RAW/(n+".json")) for n in names}
    out=dict(results=results,
             scope="Planning approximation for the equal-weight 28 unordered matchups and these fixed checkpoints. A single opportunity is the mean of two sides from the same chance; independent sampling occurs across seeds within each matchup. Two-sided normal critical value, 5% type-I and 80% target power. Values are total game counts for a new schedule, rounded to complete blocks of 56. Maximum variance is 1/4 for a paired score bounded in [0,1]. This bound applied to a normal approximation is not a finite-sample guarantee. Does not model new training seeds, decks, participant selection or multiple testing. Estimated local evaluation time scales the archived CPU wall time and can vary with concurrent jobs.")
    (RAW/"arena-precision.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
    r=results[names[0]];print(r["games"],r["standard_error"],r["options"])


if __name__=="__main__":main()
