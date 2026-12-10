"""Verify the observer clock survives secret-menu stuttering in real two-seat openings."""
import argparse
import hashlib
import json
from pathlib import Path
from fusion_constructed import choose,game
from runtime import load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def branch(core,decks,row,cycles):
    w=game(core,decks,row["seed"])
    history=lambda:json.loads(w.player_information(1))["observed_events"]
    chunks=[history()];size=len(chunks[0])
    def step(action):
        nonlocal size
        assert action is not None and w.mask()[action]
        w.step(action)
        observed=history()
        assert len(observed)>=size
        chunks.append(observed[size:]);size=len(observed)
    for act in row["common"][:-1]:step(act)
    before=[bytes(w.observation_v4(1)),bytes(w.observation_v9(1))]
    audit0=w.player_information(1);export0=json.loads(core.live_view(w,1,771))
    differences=set();private_audit_changes=0;exports_changed=0;owner_sees=0;empty_private=0
    for _ in range(cycles):
        step(row["common"][-1])
        inspected=[bytes(w.observation_v4(1)),bytes(w.observation_v9(1))]
        for i in range(2):
            differences.update((i,j,a,b) for j,(a,b) in enumerate(zip(before[i],inspected[i])) if a!=b)
        private_audit_changes+=int(w.player_information(1)!=audit0);exports_changed+=int(json.loads(core.live_view(w,1,771))!=export0)
        owner_sees+=int(w.observation_v9(0)[1]==2);empty_private+=int(not chunks[-1])
        cancel=choose(core,w,lambda d:(d.get("option") or {}).get("option_id")=="fusion:cancel")
        step(cancel);empty_private+=int(not chunks[-1])
        assert w.player_information(1)==audit0 and before==[bytes(w.observation_v4(1)),bytes(w.observation_v9(1))]
    step(0);assert w.decision_player==1
    events=history();assert [e for chunk in chunks for e in chunk]==events
    return dict(observer_audit=digest(json.loads(w.player_information(1))),real_input=hashlib.sha256(w.observation_v9(1)).hexdigest(),
        action_semantics=digest([json.loads(core.describe_action(w,a)) for a in w.legal_actions()]),mask=hashlib.sha256(w.mask()).hexdigest(),
        actual_observer_history=digest(events),visible_last_60=digest(events[-60:]),
        by_engine_commands=digest([e for chunk in chunks[-60:] for e in chunk]),all_visible_events=len(events),
        command_window_events=sum(len(chunk) for chunk in chunks[-60:]),owner_sees_private_phase=owner_sees,
        private_audit_changes=private_audit_changes,private_live_view_changes=exports_changed,empty_private_steps=empty_private,
        packed_observer_differences=sorted(differences))


def run(out,strict):
    core=load_engine();source=RAW/"fusion-constructed-v63.json";bank=json.loads(source.read_bytes());rows=[]
    for r in bank["cases"]:
        a,b=[branch(core,bank["decks"],r,n) for n in (0,31)]
        for k in ("observer_audit","real_input","action_semantics","mask","actual_observer_history","visible_last_60"):
            assert a[k]==b[k],k
        assert b["owner_sees_private_phase"]==31 and b["empty_private_steps"]==62
        assert b["private_audit_changes"]==b["private_live_view_changes"]==0
        assert a["by_engine_commands"]!=b["by_engine_commands"]
        if strict:assert not b["packed_observer_differences"]
        rows.append(dict(seed=r["seed"],ordinary=a,hidden_menu=b))
    atomic_json(out,dict(pairs=len(rows),source=sha(source),binding=sha(core.__file__),cycles_per_pair=31,
        leaked_mid_menu=sum(bool(r["hidden_menu"]["packed_observer_differences"]) for r in rows),
        differing_naive_command_windows=len(rows),differing_visible_event_windows=0,root_and_all_legal_semantics_equal=len(rows),cases=rows,
        scope="Normal deck-construction roots. Ending the turn immediately and inserting 31 reversible private open/cancel pairs produce the same complete observer disclosure and identical own decision when control returns. Naive retention by physical command count leaks elapsed hidden steps. Reading packed observation between own decisions can also expose a menu phase on older binaries; actor-only PPO did not read it."))


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,required=True);ap.add_argument("--strict",action="store_true")
    args=ap.parse_args();run(args.out,args.strict)
