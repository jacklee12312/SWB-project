"""Two legal continuations of an identical imported position with different defense timing."""
import argparse
import hashlib
import json
from pathlib import Path

from collections import Counter

from runtime import core_root, load_engine

ZOE = 10444120
HATCHLING = 10241120
INSIGHT = 10031310
MAMMOTH = 10002120
FACE = 10
EXTRA = 111


def view(game, seat):
    return json.loads(game.player_information(seat))


def take(game, action, trace):
    assert game.mask()[action], (action, [a for a,v in enumerate(game.mask()) if v], trace[-3:])
    seat = game.decision_player
    reward, ended, truncated = game.step(action)
    assert not truncated
    trace.append(dict(seat=seat, action=action, reward=reward, terminal=ended))
    return ended


def cast(game, card, trace, enhance=False):
    own = view(game, game.decision_player)["self"]["hand"]
    slot = next(i for i,h in enumerate(own) if h["card"]==card)
    action = 79+3*slot if enhance else 1+slot
    take(game, action, trace)


def strike_card(game, slot, victim, trace):
    board = view(game, game.decision_player)["opponent"]["board"]
    target = next(i for i,b in enumerate(board) if b["card"]==victim)
    take(game, FACE+6*slot+1+target, trace)


def constrained_cards(core):
    fixtures=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
    attacker_hand=[INSIGHT]*3+[10931310]*3+[10031210]*2
    caster_hand=[HATCHLING,ZOE,HATCHLING,ZOE]
    def fill(class_id,used):
        fixture=next(d for d in fixtures if d["class_id"]==class_id)["card_ids"]
        count=Counter(used); remaining=[]
        for card in fixture:
            if count[card]<3 and len(used)+len(remaining)<40:
                remaining.append(card);count[card]+=1
        assert len(used)+len(remaining)==40 and max(count.values())<=3
        return remaining
    used_a=attacker_hand+[MAMMOTH]*3
    deck_a,deck_b=fill(3,used_a),fill(4,caster_hand)
    # Enforce the actual engine's collectible/class/name/copy rules on the implied lists.
    core.Game(used_a+deck_a,3,caster_hand+deck_b,4,91291)
    return attacker_hand,deck_a,caster_hand,deck_b


def position(core, seed, active, constrained=False):
    unit = dict(card=MAMMOTH,atk=9,hp=20,can_attack=True)
    spec = dict(seed=seed,turn=17,
                me=dict(class_id=3,pp=10,max_pp=10,hand=[INSIGHT]*3,deck=[INSIGHT]*40,board=[unit,unit,unit]),
                opp=dict(class_id=4,pp=10,max_pp=10,hand=[HATCHLING,ZOE,HATCHLING,ZOE],deck=[MAMMOTH]*40))
    if constrained:
        own,pile,other,other_pile=constrained_cards(core)
        spec["me"].update(hand=own,deck=pile,board=[dict(card=MAMMOTH,atk=10,hp=10,can_attack=True) for _ in range(3)])
        spec["opp"].update(hand=other,deck=other_pile)
    game = core.scenario(json.dumps(spec))
    game.set_pov_recording(True)
    trace = []
    # Same two printed followers in the same turns. Spend the single extra play point
    # on the first or second Zoe. Both players' cumulative public card lists agree.
    take(game,0,trace)
    for second in (False, True):
        assert game.decision_player==1
        cast(game,HATCHLING,trace)
        enhanced = active==second
        if enhanced:
            take(game,EXTRA,trace)
        cast(game,ZOE,trace,enhanced)
        take(game,0,trace)
        assert game.decision_player==0
        if not second:
            take(game,0,trace)
    strike_card(game,0,ZOE,trace)
    strike_card(game,1,ZOE,trace)
    # Each printed spell draws one card normally. The imported probe deck supplies
    # repeated copies to move the distinguishing public events outside the 32-event window.
    for spell in ([INSIGHT]*3+[10031210]*2+[10931310]*3 if constrained else [INSIGHT]*10):
        cast(game,spell,trace)
    return game,trace


def main(out,constrained):
    core=load_engine()
    active,tr_a=position(core,2843,True,constrained)
    expired,tr_e=position(core,2843,False,constrained)
    va,ve=view(active,0),view(expired,0)
    assert va["opponent"]["hp"]==ve["opponent"]["hp"]==1
    ma,me=va["opponent"]["leader_damage_modifiers"],ve["opponent"]["leader_damage_modifiers"]
    assert ma and not me
    pa,pe=active.observation_v5(),expired.observation_v5()
    native6 = None
    if hasattr(active,"observation_v6"):
        aa,ee=active.observation_v6(),expired.observation_v6()
        assert aa[:len(pa)]==pa and ee[:len(pe)]==pe
        assert aa!=ee and not any(ee[-32:])
        # Observer 0 attacks owner 1; the replacement ends with the observer's turn.
        assert [i for i,v in enumerate(aa[-32:]) if v]==[16+6]
        native6=dict(bytes=len(aa),same=False,changed_offsets=[i for i,(x,y) in enumerate(zip(aa,ee)) if x!=y])
    mask=active.mask()
    differing=[(i,a,b) for i,(a,b) in enumerate(zip(pa,pe)) if a!=b]
    assert mask==expired.mask() and mask[FACE+12]
    a_end=take(active,FACE+12,tr_a)
    e_end=take(expired,FACE+12,tr_e)
    assert not a_end and e_end and view(active,0)["opponent"]["hp"]==1 and tr_e[-1]["reward"]==1
    after_attack=view(active,0)["opponent"]["leader_damage_modifiers"]
    take(active,0,tr_a)
    expiry=view(active,0)["opponent"]["leader_damage_modifiers"]
    assert after_attack and not expiry
    result=dict(seed=2843,card=ZOE,printed_name="世界的伙伴·佐伊",same_root=True,bytes=len(pa),
                same_mask=True,same_v5=not differing,differing_bytes=differing,
                active_observation_sha=hashlib.sha256(pa).hexdigest(),expired_observation_sha=hashlib.sha256(pe).hexdigest(),
                active_effect=ma,expired_effect=me,active_after_attack=after_attack,active_after_turn_end=expiry,
                attack=FACE+12,active_attack=tr_a[-2],expired_attack=tr_e[-1],active_actions=tr_a,expired_actions=tr_e,
                starting_lists_validated=constrained,v6=native6,
                scope=("Identical imported late-game position with two construction-validated 40-card lists and printed starting bodies. Every subsequent command is legal. Natural frequency and reachability of the imported starting position from ordinary opening play are unmeasured." if constrained else
                       "Identical imported position and genuine legal commands in both branches. Draw-pile multiplicities are synthetic and this does not estimate normal matchup frequency."))
    out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print("same v5",not differing,"differences",differing[:18])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--constrained",action="store_true")
    args=p.parse_args()
    main(args.out,args.constrained)
