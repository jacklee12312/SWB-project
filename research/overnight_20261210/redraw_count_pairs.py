"""Replay every rival redraw subset in normal games, from both relative seats."""
import argparse
import hashlib
import json
from pathlib import Path
from collections import Counter
from fusion_constructed import game
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def receipt(core,g,viewer):
    mask=g.mask() if viewer==g.decision_player else b""
    return tuple(hashlib.sha256(b).hexdigest() for b in (g.player_information(viewer).encode(),g.observation_v8(viewer),mask))


def run(new_api,out):
    core=load_engine();fixtures=json.loads((core_root()/"data/decks/fixtures.json").read_bytes());rows=[];stats=Counter()
    for seed_i in range(4):
        for i in range(7):
            for j in range(7):
                seed=49463551+9119*seed_i+i*101+j
                g=game(core,[fixtures[i],fixtures[j]],seed);first=g.decision_player
                for watcher in (0,1):
                    actor=1-watcher;base=g.clone_game()
                    if watcher==first:base.step(45)
                    assert base.decision_player==actor
                    initial=receipt(core,base,watcher);prefixes=set();starts=set();counts={};owner_views=set()
                    for mask in range(16):
                        w=base.clone_game();assert w.mask()[45+mask]
                        if new_api:assert w.public_redraw_counts(watcher)==[None,None]
                        w.step(45+mask)
                        if watcher!=first:
                            prefixes.add(receipt(core,w,watcher))
                            if new_api:assert w.public_redraw_counts(watcher)==[None,None]
                            w.step(45)
                        starts.add(receipt(core,w,watcher))
                        owner_views.add(w.player_information(actor))
                        if new_api:
                            q=w.public_redraw_counts(watcher)
                            assert q==[0,mask.bit_count()] and w.public_redraw_counts(actor)==q[::-1]
                            full=w.observation_v9(watcher)
                            assert full[:-2]==w.observation_v8(watcher) and list(full[-2:])==[1,1+mask.bit_count()]
                            key=hashlib.sha256(full).hexdigest()
                            counts.setdefault(mask.bit_count(),set()).add(key)
                    assert len(prefixes)<=1 and len(owner_views)==16
                    stats["viewer_roots"]+=1;stats["branches"]+=16
                    stats["old_complete_collision"]+=len(starts)==1
                    stats["no_signal_before_both_lock"]+=int(watcher!=first and len(prefixes)==1)
                    if new_api and len(starts)==1:
                        assert all(len(value)==1 for value in counts.values()) and len(set.union(*counts.values()))==5
                    if len(rows)<8 or len(starts)!=1:
                        rows.append(dict(seed=seed,watcher=watcher,first=first,own=i,opponent=j,
                                         before=initial,old_unique_public_views=len(starts),distinct_pov_bytes_by_count={k:sorted(v) for k,v in counts.items()}))
    atomic_json(out,dict(binding=sha(core.__file__),native_optional_count=new_api,stats=dict(stats),examples=rows,
        scope="196 normal seven-fixture openings, both viewer roles. The viewer always keeps four, the rival takes each of 16 legal masks. Old-information hashes cover audit, entire v8 and actor mask on their decisions. Own private actions and replacement cards remain known only to their owner. Distinct public observations can independently arise if the first player's ordinary draw has a public rule trigger."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--new-api",action="store_true");p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();run(a.new_api,a.out)
