"""Reweight paired arena outcomes to explicitly specified seven-deck populations."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np

LAB = Path(__file__).resolve().parent
RAW = LAB / "raw"
TRIALS = {
    "10m_vs_1m_greedy": "scale-10m-vs-parent",
    "10m_vs_1m_sampled": "deployment-small-10m-vs-1m-t1",
    "10m_vs_6m_greedy": "late-small-10m-vs-6m",
    "10m_vs_8m_greedy": "late-small-10m-vs-8m",
}
FIXED_BOARD = {
    "greedy_primary": ("scale-parent-vs-board","scale-10m-vs-board"),
    "greedy_other_openings": ("deployment-small-1m-t0","deployment-small-10m-t0"),
    "sampled_other_openings": ("deployment-small-1m-t1","deployment-small-10m-t1"),
}


def populations(classes):
    n = len(classes)
    uniform = np.full(n, 1/n)
    counts = Counter(classes)
    by_class = np.array([1/(len(counts)*counts[c]) for c in classes])
    arena = np.full((n,n), 1/(n*(n+1)))
    np.fill_diagonal(arena, 2/(n*(n+1)))
    mirror = np.eye(n)/n
    across = (np.ones((n,n))-np.eye(n))/(n*(n-1))
    result = {"scheduled": arena, "uniform_decks": np.outer(uniform,uniform),
              "uniform_represented_classes": np.outer(by_class,by_class),
              "same_deck": mirror, "different_decks": across}
    for name, weights in result.items():
        assert np.isclose(weights.sum(),1) and np.all(weights>=0), name
    return result


def blocks(rows, n):
    groups = defaultdict(lambda:defaultdict(dict))
    for r in rows:
        i,j,seed,seat=(r[key] for key in ("deck_a","deck_b","seed","agent_seat"))
        assert i<=j<n and seat in (0,1) and seat not in groups[i,j][seed]
        groups[i,j][seed][seat]=r["score"]
    keys=[(i,j) for i in range(n) for j in range(i,n)]
    assert set(groups)==set(keys)
    observed=[]
    for pair in keys:
        opportunities=groups[pair]
        assert all(set(x)=={0,1} for x in opportunities.values())
        observed.append([[opportunities[s][0],opportunities[s][1]] for s in sorted(opportunities)])
    return keys,np.asarray(observed,dtype=float)


def summarize_trial(run,classes,difference=False):
    n=len(classes)
    keys,scores=blocks(run["cases"],n)
    mu=scores.mean(axis=1)
    matrix=np.asarray(run["matrix"])
    assert all(np.allclose(mu[k], [matrix[i,j],matrix[j,i]]) if i!=j
               else np.isclose(mu[k].mean(),matrix[i,i]) for k,(i,j) in enumerate(keys))
    rng=np.random.default_rng(20261210)
    reps=12000
    draws=rng.integers(scores.shape[1],size=(reps,len(keys),scores.shape[1]))
    sampled=scores[np.arange(len(keys))[None,:,None],draws].mean(axis=2)

    def stats(weights):
        # A mirror contributes both policy seats equally to the same ordered cell.
        w=np.array([[weights[i,j],weights[j,i]] if i!=j else
                    [weights[i,i]/2,weights[i,i]/2] for i,j in keys])
        assert np.isclose(w.sum(),1.)
        return np.sum(w*mu),np.einsum('kij,ij->k',sampled,w)

    populations_out={}
    laws=populations(classes)
    base,base_draws=stats(laws["scheduled"])
    assert np.isclose(base,run["score"])
    for name,w in laws.items():
        point,draws=stats(w)
        populations_out[name]={"score":point,"paired_95":np.quantile(draws,[.025,.975]).tolist(),
                               "delta_from_scheduled":point-base,"delta_paired_95":np.quantile(draws-base_draws,[.025,.975]).tolist()}
    deck_points=[];deck_draws=[]
    for i in range(n):
        w=np.zeros((n,n));w[i,:]=1/n
        p,d=stats(w)
        deck_points.append(p);deck_draws.append(d)
    max_error=np.max(np.abs(np.stack(deck_draws,axis=1)-np.array(deck_points)),axis=1)
    band=float(np.quantile(max_error,.95))
    lower=-1. if difference else 0.
    return {"weights":populations_out,"games":len(run["cases"]),"seeds_per_matchup":scores.shape[1],
            "decks_vs_uniform_opponents":[dict(deck=deck,score=point,simultaneous_95=[max(lower,point-band),min(1.,point+band)])
                for deck,point in zip(run["deck_names"],deck_points)]}


def progress(parent,trained,classes):
    for key in ("deck_names","opponent","opponent_sha256","agent_policy","seed","games"):
        assert parent[key]==trained[key],key
    def index(row):
        return tuple(row[k] for k in ("deck_a","deck_b","seed","agent_seat"))
    before={index(row):row["score"] for row in parent["cases"]}
    assert len(before)==len(trained["cases"])==len(set(map(index,trained["cases"])))
    differences=[dict(row,score=row["score"]-before[index(row)]) for row in trained["cases"]]
    diff=dict(trained,cases=differences,matrix=np.asarray(trained["matrix"])-parent["matrix"],score=trained["score"]-parent["score"])
    return summarize_trial(diff,classes,difference=True)


def main():
    fixtures=RAW/"pov9-runtime/data/decks/fixtures.json"
    decks=json.loads(fixtures.read_bytes())
    names=[d["name"] for d in decks]
    classes=[d["class_id"] for d in decks]
    trials={}
    for key,name in TRIALS.items():
        p=RAW/(name+".json")
        run=json.loads(p.read_bytes())
        assert run["deck_names"]==names
        trials[key]=dict(**summarize_trial(run,classes),source=p.name,
                         sha256=hashlib.sha256(p.read_bytes()).hexdigest(),agent=run["checkpoint_sha256"],opponent=run["opponent_sha256"])
    fixed={}
    for key,pair in FIXED_BOARD.items():
        files=[RAW/(name+".json") for name in pair]
        parents=[json.loads(f.read_bytes()) for f in files]
        assert parents[0]["checkpoint_sha256"]==trials["10m_vs_1m_greedy"]["opponent"]
        assert parents[1]["checkpoint_sha256"]==trials["10m_vs_1m_greedy"]["agent"]
        fixed[key]=dict(**progress(*parents,classes),sources={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    out=dict(classes=classes,names=names,probabilities={k:v.tolist() for k,v in populations(classes).items()},trials=trials,
             paired_progress_against_fixed_board=fixed,
             estimation="Exploratory sensitivity of the same observed matches. Each policy remains bound to its trained weights and original decision protocol. Resample entire paired chances within each fixed unordered matchup, then weight ordered scores; 12,000 replications. Simultaneous deck bands use a maximum absolute bootstrap deviation across seven decks, descriptive with few chances per matchup. Equal six represented classes means equal conditional probability for the two Portal lists. No prediction for missing classes, new decks, ladder frequencies or training-seed variance.")
    p=RAW/"arena-population.json";p.write_text(json.dumps(out,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
    for key,t in trials.items():
        print(key, {k:round(v["score"],4) for k,v in t["weights"].items()})


if __name__=="__main__":
    main()
