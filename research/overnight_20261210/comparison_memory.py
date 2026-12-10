"""Remember an inequality learned from one real evolution, then resolve a second copy."""
import argparse
import hashlib
import json
from pathlib import Path
from runtime import core_root,load_engine,sha
from train import atomic_json
from hand_comparison import GENERAL,TOKEN,top,receipt

WIPE=90034310
FUSER=10933110
COMMON=10403120
FILL=10031310


def run(out):
    core=load_engine();root=core_root();cards={c["card_id"]:c for c in json.loads((root/"data/bundle.json").read_bytes())["cards"]}
    hand=[WIPE,FUSER,10634120,10803310]
    own_board=[dict(card=GENERAL,atk=4,hp=5,can_attack=False) for _ in range(2)]
    hidden=[[COMMON,10403120,10644120,10842120],[COMMON,10544110,10544110,10744110]]
    worlds=[]
    for enemy in hidden:
        spec=dict(seed=8581001,turn=11,me=dict(class_id=3,pp=10,max_pp=10,turns_started=6,evo=2,super_evo=0,
                      hand=hand,board=own_board,deck=[FILL]*3),
                  opp=dict(class_id=4,pp=4,max_pp=4,turns_started=5,evo=0,super_evo=0,hand=enemy,deck=[10543310]*3,board=[dict(card=TOKEN,atk=1,hp=1)]))
        g=core.scenario(json.dumps(spec));g.set_pov_recording(True);worlds.append(g)
    def common(act):
        for g in worlds:
            assert act in g.legal_actions(),(act,g.legal_actions())
            _,terminal,cut=g.step(act);assert not terminal and not cut
    def snapshot():
        a,b=(receipt(g,0) for g in worlds)
        av,bv=json.loads(a[0]),json.loads(b[0])
        diff=[n for n,(x,y) in enumerate(zip(a[1],b[1])) if x!=y]
        return dict(identical_packed=not diff,identical_mask=a[2]==b[2],identical_full_view=a[0]==b[0],
                    different_audit_fields=[k for k in av if av[k]!=bv[k]],differing_bytes=diff,
                    audit_hashes=[hashlib.sha256(k[0].encode()).hexdigest() for k in (a,b)],
                    packed_hashes=[hashlib.sha256(k[1]).hexdigest() for k in (a,b)])
    def enemy_boards():return [[c["card"] for c in json.loads(g.player_information(0))["opponent"]["board"]] for g in worlds]
    checkpoints={"before":snapshot()};assert checkpoints["before"]["identical_full_view"] and checkpoints["before"]["identical_packed"]
    common(40);assert enemy_boards()==[[],[TOKEN]]
    checkpoints["after_first_evolution"]=snapshot()
    common(1);assert enemy_boards()==[[],[]]
    checkpoints["after_common_board_clear"]=snapshot()
    first_equal=None;navigation=[]
    while len(navigation)<80:
        if snapshot()["identical_packed"] and first_equal is None:first_equal=len(navigation)
        if len(navigation)>=40 and first_equal is not None:break
        def pick(g,kind):
            for a in g.legal_actions():
                d=json.loads(core.describe_action(g,a))
                if kind=="open" and d["type"]=="begin_fusion" and d["card"]==FUSER:return a
                if kind=="cancel" and (d.get("option") or {}).get("option_id")=="fusion:cancel":return a
            raise AssertionError((kind,g.legal_actions()))
        for kind in ("open","cancel"):
            actions=[pick(g,kind) for g in worlds];assert actions[0]==actions[1]
            common(actions[0]);navigation.append(actions[0])
    checkpoints["after_navigation"]=snapshot()
    assert first_equal is not None and checkpoints["after_navigation"]["identical_mask"],checkpoints
    common(0)
    assert worlds[0].decision_player==worlds[1].decision_player==1
    for g in worlds:
        rx=json.loads(g.player_information(1));assert rx["self"]["hand"][0]["card"]==COMMON
    common(1);common(0)
    assert enemy_boards()==[[COMMON],[COMMON]]
    checkpoints["before_second_evolution"]=snapshot()
    assert checkpoints["before_second_evolution"]["identical_packed"] and checkpoints["before_second_evolution"]["identical_mask"] and not checkpoints["before_second_evolution"]["identical_full_view"],checkpoints
    thresholds=[]
    for g in worlds:
        v=json.loads(g.player_information(0));v1=json.loads(g.player_information(1))
        thresholds.append([top([c["card"] for c in v["self"]["hand"]],cards),top([c["card"] for c in v1["self"]["hand"]],cards)])
    common(41)
    assert enemy_boards()==[[],[COMMON]]
    checkpoints["after_second_evolution"]=snapshot()
    atomic_json(out,dict(own_initial_hand=hand,enemy_initial_hands=hidden,initial_sums=[top(hand,cards),*[top(h,cards) for h in hidden]],
        moves=[40,1,*navigation,0,1,0,41],navigational_commands=len(navigation),first_equal_after_even_navigation_commands=first_equal,checkpoints=checkpoints,
        second_sums=thresholds,second_actual_enemy_boards=enemy_boards(),binding=sha(core.__file__),
        scope="Imported reachable-format test position with two copies of the printed neutral evolution effect, a generated Runecraft board wipe, a Runecraft fuser and a public Fairy. Both worlds execute identical legal commands, with exactly the same visible cards and raw legal mask before each marked evolution. Full histories remember whether the first evolution cleared the Fairy. By the later evolution, the bounded byte inputs coincide; the same action again destroys or spares the common Dragon follower. The supplied two-world model measures proof of insufficiency, not frequency in ordinary play."))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True,type=Path);a=p.parse_args();run(a.out)
