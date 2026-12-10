"""Conditional tactical success under resampled future game randomness and actual observable decisions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from evaluate import load_weights,observation_width
from fusion_constructed import game
from model import card_features
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def qualify(core):
    base=dict(seed=13987,turn=13,me=dict(class_id=3,hp=12,pp=10,max_pp=10,hand=[10703210],deck=[10002120]*8),
              opp=dict(class_id=4,hp=12,board=[dict(card=10002120,atk=1,hp=4),dict(card=10002120,atk=1,hp=4)],deck=[10002120]*8))
    g=core.scenario(json.dumps(base));g.set_pov_recording(True);g.step(1)
    before=json.loads(g.fingerprint());counts=Counter()
    for seed in range(31007,31263):
        w=g.diagnostic_future_chance_clone(seed);after=json.loads(w.fingerprint())
        assert all(before[key]==after[key] for key in before if key!="rng_state") and before["rng_state"]!=after["rng_state"]
        for p in (0,1):
            assert w.player_information(p)==g.player_information(p) and w.observation_v8(p)==g.observation_v8(p)
        assert w.mask()==g.mask()
        duplicate=g.diagnostic_future_chance_clone(seed);w.step(0);duplicate.step(0)
        assert w.fingerprint()==duplicate.fingerprint()
        hp=[u["hp"] for u in json.loads(w.player_information(0))["opponent"]["board"]]
        assert sorted(hp)==[2,4];counts[hp.index(2)]+=1
    assert len(counts)==2 and json.loads(g.fingerprint())==before
    return dict(equal_before=256,paired_seed_reproducible=256,first_city_hit_slot=dict(counts))


class Frozen:
    def __init__(self,model):
        self.model=model;self.width=observation_width(model);self.memo={}
    def __call__(self,g):
        obs=g.observation_v8()[:self.width];mask=g.mask();key=(obs,mask)
        if key not in self.memo:
            with torch.inference_mode():
                logits,_=self.model(torch.from_numpy(np.frombuffer(obs,np.uint8).copy())[None])
                allowed=torch.from_numpy(np.frombuffer(mask,np.uint8).copy()).bool()
                self.memo[key]=int(logits[0].masked_fill(~allowed,-torch.inf).argmax())
        return self.memo[key]


def simulate(g,actor,witness,model):
    path=[]
    for index in range(8 if model is not None else len(witness)):
        if g.decision_player!=actor or g.terminated or g.truncated:break
        a=model(g) if model is not None else witness[index]
        if not g.mask()[a]:break
        path.append(a);g.step(a)
        if a==0:break
    return g.winner==actor,path


def run(kind,repeats):
    core=load_engine();root=core_root();assert root.name=="chance8-runtime"
    torch.set_num_threads(1)
    if kind=="contract":
        atomic_json(RAW/"chance8-contract.json",dict(binding=sha(core.__file__),**qualify(core)));return
    contract=json.loads((RAW/"chance8-contract.json").read_bytes());assert contract["binding"]==sha(core.__file__)
    fixtures=json.loads((root/"data/decks/fixtures.json").read_bytes())
    model=None;checkpoint=None;oldcases={}
    if kind!="witness":
        update={"1m":128,"4m":512,"10m":1221}[kind]
        pattern="swb-research-*/results/"+("study-remaining" if kind=="1m" else "scale-learn")+f"/update-{update:07d}.pt"
        checkpoint,=RAW.glob(pattern)
        weights,_=load_weights(checkpoint,card_features(json.loads((root/"data/bundle.json").read_bytes())),"cpu")
        model=Frozen(weights)
        old=json.loads((RAW/f"mixed-lethal-small-{kind}.json").read_bytes())
        assert old["checkpoint_sha"]==sha(checkpoint)
        oldcases={(c["behavior"],c["seed"]):c for c in old["cases"]}
    records=[]
    for behavior in ("uniform","board"):
        bank=RAW/f"mixed-lethal-bank-{behavior}.json"
        for r in json.loads(bank.read_bytes())["cases"]:
            actor=r["actor"];g=game(core,[fixtures[r["own"]],fixtures[r["opponent"]]],r["seed"])
            for a in r["prefix"]:assert g.mask()[a];g.step(a)
            assert hashlib.sha256(g.observation_v6()).hexdigest()==r["view_sha"]
            start_rng=json.loads(g.fingerprint())["rng_state"]
            nominal=g.clone_game();base_win,base_path=simulate(nominal,actor,r["witness"],model)
            used=json.loads(nominal.fingerprint())["rng_state"]!=start_rng
            # If the entire path never touched game RNG, changing only that tape cannot affect it.
            # Action choices for frozen actors are deterministic functions of disclosed input.
            wins=repeats*int(base_win);different=0
            if used:
                wins=0
                for rep in range(repeats):
                    seed=int.from_bytes(hashlib.sha256(f"future/{r['seed']}/{rep}".encode()).digest()[:8],"little")
                    w=g.diagnostic_future_chance_clone(seed)
                    if not rep:assert g.mask()==w.mask() and g.player_information(actor)==w.player_information(actor)
                    won,path=simulate(w,actor,r["witness"],model);wins+=won;different+=path!=base_path
            oldrow=oldcases.get((behavior,r["seed"]))
            records.append(dict(behavior=behavior,seed=r["seed"],actor=actor,own=r["own"],opponent=r["opponent"],trial=r["trial"],original_win=base_win,
                native_rng_used=used,success_under_future_seed=wins,different_action_path=different,
                historical_result_same=oldrow["won"]==base_win if oldrow else base_win,
                historical_path_same=oldrow["policy_actions"]==base_path if oldrow else True))
            if model is not None:model.memo.clear()
        print(kind,behavior,len(records),flush=True)
    summary={}
    for tag,group in [("all",records)]+[(name,[r for r in records if r["behavior"]==name]) for name in ("uniform","board")]:
        summary[tag]=dict(roots=len(group),nominal_wins=sum(r["original_win"] for r in group),
            touched_future_rng=sum(r["native_rng_used"] for r in group),tapes_simulated=sum(repeats for r in group if r["native_rng_used"]),
            success=sum(r["success_under_future_seed"] for r in group)/(len(group)*repeats),
            heterogeneous_roots=sum(0<r["success_under_future_seed"]<repeats for r in group),
            ever_success_flipped=sum(r["success_under_future_seed"]!=repeats*r["original_win"] for r in group),
            historical_result_differences=sum(not r["historical_result_same"] for r in group),historical_path_differences=sum(not r["historical_path_same"] for r in group))
    atomic_json(RAW/f"chance8-{kind}.json",dict(binding=sha(core.__file__),checkpoint=sha(checkpoint) if checkpoint else None,
        repetitions=repeats,summary=summary,cases=records,scope="Future effect RNG only is replaced in a clone of a real normal-game prefix. Hidden hands and already shuffled deck orders stay fixed. Seeded witness holds its action IDs; frozen actor recomputes from its public/private observation on each decision. Modeled policy uses CPU single-row greedy inference for numerically identical duplicates; original outcomes rechecked against archived evaluation. Paths without RNG consumption have identical outcomes for arbitrary future tapes given the same physical state. Resampled wins are conditional estimates and do not imply adversarial robustness or exact chance probabilities."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--kind",choices=("contract","witness","1m","4m","10m"),required=True)
    p.add_argument("--repeats",type=int,default=128);args=p.parse_args();run(args.kind,args.repeats)
