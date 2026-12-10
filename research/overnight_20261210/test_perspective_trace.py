import json
import unittest
from perspective_trace import PerspectiveTrace
from runtime import load_engine

def make(me,opp,seed=43):
    core=load_engine()
    g=core.live_position(json.dumps({"seed":seed,"turn":15,"me":{"class_id":1,"pp":10,"max_pp":10,"turns_started":8,**me},
                                    "opp":{"class_id":4,"turns_started":7,**opp}}))
    return PerspectiveTrace(g)
class TraceTests(unittest.TestCase):
    def test_identical_names_with_different_public_target_slots(self):
        u={"kind":"unit","atk":1,"hp":10,"can_attack":True,"card":10001110}
        enemy={"kind":"unit","atk":0,"hp":12,"card":10002120}
        traces=[]
        for actions in ([11,18],[12,17]):
            t=make({"board":[u,u]},{"board":[enemy,enemy]})
            for a in actions:t.step(a)
            self.assertEqual(t.reconstruct(1),json.loads(t.game.player_information(1)))
            traces.append(t.history(1))
        routes=[[f["action"]["target"]["slot"] for f in tr if f.get("action",{}).get("type")=="public_attack"] for tr in traces]
        self.assertEqual(routes,[[0,1],[1,0]])

    def test_opponent_private_selections_leave_no_identity_or_action_counter(self):
        variants=set();own=set()
        for seed in range(16):
            t=make({"hand":[10912120,10942310,90021120,90011310]},
                   {"hand":[10002120,10001110],"board":[{"kind":"unit","card":90021120,"atk":1,"hp":12}]},seed)
            for cid in (10912120,10942310):
                a=next(x for x in t.game.legal_actions() if json.loads(load_engine().describe_action(t.game,x)).get("card")==cid)
                t.step(a)
            variants.add(json.dumps(t.history(1),sort_keys=True));own.add(json.dumps(t.history(0),sort_keys=True))
            self.assertFalse(any("action" in frame for frame in t.history(1)))
            self.assertEqual(t.reconstruct(0),json.loads(t.game.player_information(0)))
        self.assertEqual(len(variants),1);self.assertGreater(len(own),1)
    def test_menu_labels_and_selection_only_enter_the_deciding_view(self):
        trace=make({"class_id":5,"hand":[10051310],"deck":[10001110]*4},{"deck_count":6})
        trace.step(1)
        actor=trace.game.decision_player
        latest=trace.history(actor)[-1]["visible_choice_labels"]
        self.assertEqual(set(latest),{45,46})
        self.assertTrue(all(x["label"] and x["semantic_id"].startswith("choose_one:") for x in latest.values()))
        self.assertNotEqual(latest[45],latest[46])
        trace.step(46)
        self.assertEqual(trace.history(actor)[-1]["action"]["visible_choice"],latest[46])
        self.assertFalse(any("visible_choice_labels" in frame for frame in trace.history(1-actor)))
        self.assertEqual(trace.reconstruct(actor),json.loads(trace.game.player_information(actor)))
if __name__=="__main__":unittest.main()
