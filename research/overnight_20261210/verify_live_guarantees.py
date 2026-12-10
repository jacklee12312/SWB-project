"""Check public hand/deck guarantees against true physical zones on both observer paths."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from fusion_constructed import game
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def ids(cards):
    return [c if isinstance(c,int) else c["definition"] for c in cards]


def verify(core,g,tracked,counts,seed,t):
    truth=json.loads(g.fingerprint())["state"]["players"]
    physical=[(ids(s["hand"]),ids(s["deck"]),[entry[0] for entry in s["graveyard"]]) for s in truth]
    for viewer in (0,1):
        live=json.loads(core.live_view(g,viewer,7711))
        for owner in (0,1):
            mine=viewer==owner;v=live["me" if mine else "opp"]
            hand,deck,grave=physical[owner];lower=v["public_hand_lower"] if mine else v["hand"]
            assert not Counter(lower)-Counter(hand),(seed,t,viewer,owner,"hand",lower,hand)
            assert lower==sorted(lower)
            if mine:assert v["hand"]==hand and v["hand_hidden"]==0
            else:assert v["hand_hidden"]==len(hand)-len(lower)
            for known in v.get("known_hand",[]):
                assert known["card"]==hand[known["slot"]] and len(lower)==len(hand) and len(set(lower))==1
            assert not Counter(v["deck"])-Counter(deck),(seed,t,viewer,owner,"deck",v["deck"],deck)
            assert v["deck"]==sorted(v["deck"]) and v["deck_count"]==len(deck) and v["deck_unknown"]==len(deck)-len(v["deck"])
            assert len(v["graveyard"])==len(grave)
            for i,c in enumerate(v["graveyard"]):
                if c is not None:assert c==grave[i]
                else:assert not mine
            if mine:assert v["deck_list"]==sorted(v["deck_list"])
            if not tracked:assert not v["deck"]
            counts["zone_checks"]+=1;counts["hand_guarantees"]+=len(lower)
            counts["deck_guarantees"]+=len(v["deck"]);counts["hidden_grave_slots"]+=sum(c is None for c in v["graveyard"])
            counts["provable_physical_hand_slots"]+=len(v.get("known_hand",[]))


def run():
    core=load_engine();ds=json.loads((core_root()/"data/decks/fixtures.json").read_bytes());counts=Counter()
    for repeat in range(4):
        for i,a in enumerate(ds):
            for j,b in enumerate(ds):
                seed=97466171+19301*repeat+i*173+j;g=game(core,[a,b],seed)
                untracked=core.Game(a["card_ids"],a["class_id"],b["card_ids"],b["class_id"],seed);untracked.reset(seed)
                rng=np.random.default_rng(seed+907)
                for t in range(2001):
                    if t%3==0 or g.terminated or g.truncated:
                        verify(core,g,True,counts,seed,t);verify(core,untracked,False,counts,seed,t)
                    if g.terminated or g.truncated:break
                    assert g.mask()==untracked.mask() and g.decision_player==untracked.decision_player
                    pick=int(rng.choice(g.legal_actions()));assert g.step(pick)==untracked.step(pick);counts["physical_decisions"]+=1
                assert g.terminated or g.truncated;counts["game_pairs"]+=1
        print(repeat+1,counts,flush=True)
    atomic_json(RAW/"live-zone-guarantees.json",dict(binding=sha(core.__file__),counts=dict(counts),
        scope="196 fresh seven-deck opportunity seeds. Tracked and untracked Game instances take identical uniformly sampled legal commands through terminal. For both owners and both viewers every third decision plus terminal, all reported hand/deck lower counts must be subsets of physical truth, guaranteed slots must match the true identities, hand/deck/grave cardinalities must agree, and unrecorded deck composition must remain unknown. Physical identity is used solely by this offline oracle."))


if __name__=="__main__":run()
