"""Locate where the supervised readout loses a demonstrated win in its actual continuation."""
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine
from tactical_teacher_bank import root_label
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def run():
    core=load_engine();root=core_root();fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    study=json.loads((RAW/"tactical-residual-evaluation.json").read_bytes())
    test=json.loads((RAW/"tactical-teacher-heldout.json").read_bytes())
    # Two roots in the same game can share the same chosen legal identities; align the normal rows by position.
    previous={}
    for behavior in ("uniform","board"):
        for r in json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())["cases"]:
            previous[behavior,r["seed"]]=r
    details=[]
    for index,r in enumerate(study["cases"]):
        if r["parent"]["won"]==r["overlay"]["won"]:continue
        ref=test["cases"][index] if r["source"]=="new" else previous[r["behavior"],r["seed"]]
        g=game(core,[fixtures[r["own"]],fixtures[r["opponent"]]],r["seed"])
        for a in ref["prefix"]:g.step(a)
        paths=[r[n]["actions"] for n in ("parent","overlay")]
        common=0
        while common<min(map(len,paths)) and paths[0][common]==paths[1][common]:
            g.step(paths[0][common]);common+=1
        alternatives=[]
        for path in paths:
            a=path[common]
            tag,line,visits=root_label(g,r["actor"],a,2000)
            alternatives.append(dict(first=a,description=json.loads(core.describe_action(g,a)),following=path[common+1:],
                four_from_divergence=tag,witness=line,expanded=visits))
        details.append(dict(source=r["source"],seed=r["seed"],behavior=r["behavior"],actor=r["actor"],common_commands=common,
            original_prefix=len(ref["prefix"]),parent_won=r["parent"]["won"],overlay_won=r["overlay"]["won"],alternatives=alternatives))
    torch.set_num_threads(2);bundle=json.loads((root/"data/bundle.json").read_bytes());printed=card_features(bundle)
    p,=RAW.glob("swb-research-*/results/scale-learn/update-0001221.pt")
    with np.load(RAW/"tactical-teacher-heldout.npz") as z:
        obs,mask,stable=[torch.tensor(z[k]) for k in ("obs","mask","stable")]
    mm=mask.bool();ss=stable.bool();symbol={}
    for name,file in (("parent",p),("overlay",RAW/"tactical-residual-10m.weights.pt")):
        model,_=load_weights(file,printed,"cpu");chunks=[]
        for b in obs[:,:observation_width(model)].split(48):
            with torch.no_grad():chunks.append(model(b)[0])
        scores=torch.cat(chunks).masked_fill(~mm,-torch.inf)
        prob=scores.softmax(-1);pos=ss.any(1)
        symbol[name]=dict(roots=int(pos.sum()),mean_mass_on_stable=float((prob*ss).sum(-1)[pos].mean()),
            greedy_one_of_stable=int(ss[torch.arange(len(ss)),scores.argmax(-1)][pos].sum()))
    atomic_json(RAW/"tactical-residual-diagnosis.json",dict(disagreements=details,heldout_supervision_proxy=symbol,
        scope="At the first decision where actual parent and overlay paths differ, independently search four more commands from each chosen first action (2,000-node cap). A demonstrated winning suffix may require an action different from either deployed continuation. Probability mass on stable actions is distinct from full-turn completion."))


if __name__=="__main__":run()
