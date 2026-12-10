"""Two legal game plans whose terminal payoff depends on a fully public amulet clock."""
from collections import Counter
import hashlib
import json
from pathlib import Path

from artifact_stages import pick
from babelon_memory import CITY, FILL, choose, play
from fusion_information import actions
from runtime import load_engine, sha
from train import atomic_json

RAW = Path(__file__).resolve().parent / "raw"
SPELL = 90074310
FUSER = 11074110
ATTACKER = 10001110
WARD = 10002120
OTHER = 10001110


def position(seed, ward_first):
    ward = dict(card=WARD, atk=8, hp=6, kw=["守护"])
    other = dict(card=OTHER, atk=8, hp=6)
    return dict(seed=seed, turn=13,
                me=dict(class_id=7, hp=1, pp=10, max_pp=10, turns_started=7, evo=0, super_evo=0,
                        hand=[CITY, CITY, FILL, FILL, FUSER, SPELL, 10903210], deck=[FILL]*10,
                        board=[dict(card=ATTACKER, atk=2, hp=1, can_attack=True)]),
                opp=dict(class_id=4, hp=2, pp=10, max_pp=10, turns_started=6, deck=[FILL]*10,
                         board=[ward,other] if ward_first else [other,ward]))


def activate(w,core,slot):
    a=choose(w,core,lambda d:d["type"]=="activate" and d["board_slot"]==slot and d["card"]==CITY)
    b=choose(w,core,lambda d:((d.get("option") or {}).get("target") or {}).get("card")==FILL)
    return [a,b]


def build(core,seed,ward_first,spend=False,geometry=None):
    spec=position(seed,ward_first)
    if geometry is not None:
        spec["me"]["hp"]=geometry["own_hp"]
        spec["opp"]["hp"]=geometry["enemy_hp"]
        spec["turn"]=geometry["turn"]
        spec["me"]["board"][0].update(card=geometry["attacker"],atk=geometry["attack"])
        for follower in spec["opp"]["board"]:
            follower["atk"]=geometry["enemy_attack"]
            if follower["card"]!=WARD:follower["card"]=geometry["other"]
    if spend:
        spec["me"]["hand"]=[CITY, CITY, FILL, FUSER, SPELL, 10903210, 10102310, 10102310, 10102310]
        spec["me"]["deck"]=[FILL]*16
    g=core.scenario(json.dumps(spec));g.set_pov_recording(True)
    prefix=[play(g,core),*activate(g,core,1)]
    for _ in range(2):g.step(0);prefix.append(0)
    prefix.append(play(g,core))
    worlds=[g.clone_game(),g.clone_game()]
    branches=[activate(worlds[0],core,1),activate(worlds[1],core,2)]
    for w in worlds:w.step(0);w.step(0)
    for _ in range(20):
        for allowed in (lambda d:d["type"]=="begin_fusion" and d["card"]==FUSER,
                        lambda d:(d.get("option") or {}).get("option_id")=="fusion:cancel"):
            moves=[pick(core,w,allowed) for w in worlds]
            if moves[0] is None or moves[1]!=moves[0]:raise ValueError(("navigation",moves,actions(core,worlds[0])))
            for w,cmds in zip(worlds,branches):w.step(moves[0]);cmds.append(moves[0])
    spent=[]
    if spend:
        for _ in range(3):
            moves=[choose(w,core,lambda d:d["type"]=="play" and d["card"]==10102310) for w in worlds]
            assert moves[0]==moves[1]
            spent.append(moves[0])
    views=[json.loads(w.player_information(0)) for w in worlds]
    assert all(len(v["opponent"]["board"])==2 for v in views)
    target=next(c for c in views[0]["opponent"]["board"] if c["card"]==WARD)
    if not 0<target["hp"]<=4:return None
    assert worlds[0].observation_v7()==worlds[1].observation_v7() and worlds[0].mask()==worlds[1].mask()
    assert worlds[0].observation_v8()!=worlds[1].observation_v8()
    return worlds,dict(spec=spec,prefix=prefix,branches=branches,common_between_activation_and_navigation=[0,0],
                       packed_v7=hashlib.sha256(worlds[0].observation_v7()).hexdigest(),
                       differences=[i for i,(a,b) in enumerate(zip(*(w.observation_v8() for w in worlds))) if a!=b],
                       own_hp=views[0]["self"]["hp"],target_hp=target["hp"],spent_before_root=spent)


def outcome(core,w,tape,plan):
    w=w.diagnostic_future_chance_clone(tape)
    commands=[]; descriptions=[]
    def use(a):
        assert a is not None and w.mask()[a],(a,actions(core,w))
        descriptions.append(json.loads(core.describe_action(w,a)))
        commands.append(a);w.step(a)
    if plan=="sacrifice":
        use(pick(core,w,lambda d:d["type"]=="play" and d["card"]==SPELL))
        if w.decision_player==0 and not w.terminated:
            use(pick(core,w,lambda d:((d.get("option") or {}).get("target") or {}).get("card")==CITY))
        if not w.terminated and w.mask()[10]:use(10)
    if not w.terminated:use(0)
    if not w.terminated:
        assert w.decision_player==1
        attack=next((a for a in w.legal_actions() if 10<=a<40 and (a-10)%6==0),None)
        use(attack)
    assert w.terminated and w.winner in (0,1),(commands,w.winner)
    return dict(won=w.winner==0,commands=commands,descriptions=descriptions)


def run():
    core=load_engine();records=[];setups=[]
    for order in (True,False):
        for seed in range(738500,738570):
            found=build(core,seed,order)
            if found:break
        assert found
        worlds,setup=found
        setup["ward_first"]=order;setups.append(setup)
        print("qualified",seed,order,setup["target_hp"],setup["differences"],flush=True)
        for tape in range(982031,982287):
            row=dict(ward_first=order,tape=tape,outcomes={})
            for name,w in zip(("third","second"),worlds):
                for plan in ("end","sacrifice"):
                    result=outcome(core,w,tape,plan)
                    row["outcomes"][name+"_"+plan]=result if tape==982031 else result["won"]
            records.append(row)
    totals=Counter()
    for row in records:
        for key,v in row["outcomes"].items():totals[key]+=v["won"] if isinstance(v,dict) else v
    n=len(records);blind=max(totals["third_"+p]+totals["second_"+p] for p in ("end","sacrifice"))/(2*n)
    public=sum(max(totals[k+"_"+p] for p in ("end","sacrifice")) for k in ("third","second"))/(2*n)
    assert totals["third_end"]==n and totals["second_end"]==0
    atomic_json(RAW/"public-clock-decision.json",dict(binding=sha(core.__file__),setups=setups,
        future_tapes_per_board_order=256,orders=2,outcomes_per_cell=n,terminal_rollouts=4*n,
        totals=dict(totals),v7_best_over_two_plans=blind,v8_best_over_two_plans=public,
        information_value=public-blind,rows=records,
        scope="Two legal contingent plans in an imported Portalcraft position; the ability stages come from playing and activating the Cities, not injected counters. Both plans are executed to real terminal outcomes including an immediate enemy face attack if the learner's turn fails to win. Equal priors on the two public histories and board orders. Future chance independent of the actor, with the same 256 tapes across cells. This is the best of these two committed plans; full-game optimality, natural frequency and a general PPO win-rate improvement are separate questions."))


if __name__=="__main__":run()
