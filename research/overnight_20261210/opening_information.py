"""Find genuine hidden-state ambiguity at the first decision of ordinary legal matches."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from runtime import core_root,load_engine
from train import atomic_json


def indices(observation):
    return [int.from_bytes(observation[i:i+2],"little") for i in range(32,104,8) if observation[i:i+2]!=b"\0\0"]


def run(out,starts):
    core=load_engine()
    decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    cards=json.loads((core_root()/"data/bundle.json").read_bytes())["cards"]
    by_code={i+1:c["card_id"] for i,c in enumerate(cards)}
    viewer=next(d for d in decks if d["class_id"]==3);hidden=next(d for d in decks if d["class_id"]==4)
    n=len(hidden["card_ids"]);k=hidden["card_ids"].count(10444120)
    game=core.Game(viewer["card_ids"],viewer["class_id"],hidden["card_ids"],hidden["class_id"],7101)
    game.set_pov_recording(True)
    def observe(seed):
        game.reset(seed)
        if game.decision_player!=0:
            return None
        api=game.player_information(0).encode()
        obs=game.observation_v6(0)
        mask=game.mask()
        # Diagnostic label from the other player's entitled observation, accessed after computing the acting view.
        opponent=tuple(by_code[i] for i in indices(game.observation_v6(1)))
        return api,obs,mask,opponent
    groups={};sizes=Counter();examples=[]
    seed_base=31106431
    for seed in range(seed_base,seed_base+starts):
        pair=observe(seed)
        if pair is None:
            continue
        audit,obs,mask,opponent=pair
        key=hashlib.sha256(audit+b"\0"+obs+mask).digest()
        present=10444120 in opponent
        record=groups.setdefault(key,[0,0,None,None])
        record[0]+=1;record[1]+=int(present)
        record[2+present]=seed
        sizes[len(opponent)]+=1
        if len(examples)<6 and record[2] is not None and record[3] is not None and key.hex() not in [p["information_sha256"] for p in examples]:
            absent,has=[observe(s) for s in record[2:]]
            assert absent[:3]==has[:3] and 10444120 not in absent[3] and 10444120 in has[3]
            examples.append(dict(information_sha256=key.hex(),absent_seed=record[2],present_seed=record[3],
                                 own_opening_cards=[by_code[i] for i in indices(has[1])],active_seat=0,
                                 opponent_hand_absent=absent[3],opponent_hand_present=has[3],
                                 complete_audit_bytes=len(audit),training_bytes=len(obs),mask_bytes=len(mask)))
    assert len(sizes)==1 and examples
    h=next(iter(sizes));count=sum(sizes.values());positive=sum(r[1] for r in groups.values())
    conflicting=[r for r in groups.values() if 0<r[1]<r[0]]
    prior=1-math.comb(n-k,h)/math.comb(n,h)
    # Finite-bank conditional optimal squared error. Singleton keys contribute zero even if the true
    # underlying belief is uncertain, so do not interpret it as the Bayes error of all legal games.
    inbank_mse=sum(m*(p/m)*(1-p/m) for m,p,*_ in groups.values())/count
    inbank_error=sum(min(p,m-p) for m,p,*_ in groups.values())/count
    atomic_json(out,dict(seeds_attempted=starts,first_seed=seed_base,eligible_games=count,actor_deck=viewer["name"],
                         opponent_deck=hidden["name"],opponent_deck_size=n,copies=k,opponent_opening_hand=h,
                         unique_information_keys=len(groups),keys_with_both_labels=len(conflicting),
                         games_in_keys_with_both_labels=sum(r[0] for r in conflicting),positive=positive,empirical_rate=positive/count,
                         ideal_uniform_known_list_probability=prior,finite_bank_conditional_minimum_mse=inbank_mse,
                         finite_bank_conditional_minimum_error=inbank_error,examples=examples,
                         scope="Normal constructed openings. Key is entire current recorded player-information JSON, full v6 and legal mask at the first decision. Exact API bytes are rechecked for each witness. Known-list probability presumes the specified deck and a uniform without-replacement opening draw. These labels are never PPO inputs."))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--starts",type=int,default=50000)
    a=p.parse_args();run(a.out,a.starts)
