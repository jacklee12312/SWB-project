"""Recover entitled enemy play histories alongside existing, sealed hidden-hand labels."""
import argparse
import json
from pathlib import Path
import numpy as np
from residual_hand_samples import collect
from runtime import load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def chronological(public,mapping):
    return [mapping.get(e["card"],len(mapping))+1 for e in public["observed_events"] if e["kind"]=="card_played" and e["owner"]==1]


def run(behavior):
    prior=RAW/f"residual-hand-{behavior}.npz"
    with np.load(prior) as f:data={k:f[k] for k in f}
    mapping={c:i for i,c in enumerate(data["vocab"])}
    seq=[]
    def recorder(pub):
        seq.append(chronological(pub,mapping))
    native=sha(load_engine().__file__);assert native==str(data["binding"])
    trace=RAW/"hand-exposure-small4m.npz" if behavior=="small4m" else None
    if trace:assert sha(trace)==str(data["trace_sha"])
    records=collect(None,behavior,int(data["repeats"]),trace,public_recorder=recorder)
    assert len(seq)==len(records)==len(data["label"])
    for k in records[0]:assert np.array_equal(np.stack([r[k] for r in records]),data[k]),(behavior,k)
    n=len(seq);lengths=np.array([len(s)+1 for s in seq],np.int32)
    tokens=np.zeros((n,int(lengths.max())),np.int16)
    for i,row in enumerate(seq):
        tokens[i,1:lengths[i]]=row
        assert np.array_equal(np.bincount(row,minlength=len(mapping)+2)[1:],data["plays"][i])
    out=RAW/f"play-sequences-{behavior}.npz"
    np.savez_compressed(out,tokens=tokens,lengths=lengths,original=sha(prior))
    atomic_json(out.with_suffix(".json"),dict(rows=n,games=int(data["games"]),replayed=int(data["decisions"]),
        max_public_enemy_plays=int(lengths.max()-1),sampled_public_enemy_play_occurrences=int((lengths-1).sum()),
        source=sha(prior),sequences=sha(out),native=native,all_rows_and_public_counts_reproduced=True))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("behavior",choices=("uniform","board","small4m"));run(p.parse_args().behavior)
