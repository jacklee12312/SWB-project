"""Validate derived choices, native public counts and actual selected continuations on a separate build."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights
from fit_redraw_response import features,load_bank,pick
from model import card_features
from redraw_response_bank import root,terminal
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    torch.set_num_threads(2);core=load_engine();path=core_root()
    if not hasattr(core.Game,"observation_v9"):raise ValueError("This independent check requires v9")
    result=json.loads((RAW/"redraw-response-results.json").read_bytes());archive=RAW/"redraw-response-heldout.npz"
    bundle=json.loads((path/"data/bundle.json").read_bytes());ds=json.loads((path/"data/decks/fixtures.json").read_bytes())
    cheap={c["card_id"] for c in bundle["cards"] if c["card_type"]=="随从" and c["cost"]<=2}
    ref,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt");net,_=load_weights(ref,card_features(bundle),"cpu")
    with np.load(RAW/"redraw-response-readouts.npz") as w:
        vocab={k:i for i,k in enumerate(w["vocab"])};t=load_bank("heldout",net,torch.from_numpy(w["projection"]),vocab)
        prediction={m:pick(t,features(t,w["scale"],m=="visible")@w[m])[0] for m in ("masked","visible")}
    with np.load(archive) as z:obs=z["obs"]
    n=games=steps=0
    for i,(r,tgt) in enumerate(zip(t["rows"],result["cases"],strict=True)):
        viewer=r["viewer"];seed=r["seed"];decks=[ds[r["own"]],ds[r["enemy"]]]
        if viewer:decks.reverse()
        g,actions,count,first=root(core,decks,viewer,seed,cheap)
        assert actions==r["actions"] and count==r["reported_count"] and first==r["first"]
        packed=g.observation_v9(viewer);assert packed[:-2]==obs[i].tobytes() and packed[-1]==count+1
        assert json.loads(g.player_information(viewer,include_redraw_counts=True))["public_redraw_counts"][1]==count
        wanted={m:actions[p[i]] for m,p in prediction.items()};assert all(tgt["action"][m]==a for m,a in wanted.items())
        for a in set(wanted.values()):
            y,length,cut=terminal(g,viewer,seed,a);assert not cut
            assert y==r["scores"][actions.index(a)] and all(tgt["score"][m]==y for m in wanted if wanted[m]==a)
            games+=1;steps+=length
        n+=1
    atomic_json(RAW/"redraw-response-verification.json",dict(native=sha(core.__file__),old_native=t["raw"]["binding"],
        public_count_root_views=n,reloaded_readouts=2,physical_terminal_replays=games,replay_decisions=steps,
        mismatches=0,source=sha(RAW/"redraw-response-results.json"),weights=sha(RAW/"redraw-response-readouts.npz")))


if __name__=="__main__":run()
