import unittest
import numpy as np
from arena_population import blocks, populations, progress, summarize_trial
from focused_deck_progress import stats


class PopulationTests(unittest.TestCase):
    def test_deck_and_class_mixture_preserve_normalized_mass(self):
        groups=[4,1,5,7,7,3,2]
        p=populations(groups)
        self.assertAlmostEqual(np.trace(p["scheduled"]),.25)
        self.assertAlmostEqual(np.trace(p["uniform_decks"]),1/7)
        weights=p["uniform_represented_classes"].sum(0)
        for c in set(groups):
            self.assertAlmostEqual(sum(weights[k] for k,v in enumerate(groups) if v==c),1/6)

    def test_duplicate_seat_is_not_a_swapped_pair(self):
        r=dict(deck_a=0,deck_b=0,seed=12,agent_seat=0,score=1.)
        with self.assertRaises(AssertionError):
            blocks([r,r],1)

    def test_replacing_pilot_against_fixed_policy_preserves_chance_pairing(self):
        classes=[1,7]
        def run(change):
            rows=[]
            for i,j in ((0,0),(0,1),(1,1)):
                for seed in range(3):
                    for seat in (0,1):
                        own=i if seat==0 else j
                        rows.append(dict(deck_a=i,deck_b=j,seed=seed,agent_seat=seat,score=float(change and own==0)))
            matrix=[[float(change),float(change)],[0.,0.]]
            return dict(cases=rows,deck_names=["d0","d1"],seed=44,opponent="board",opponent_sha256="frozen",
                        agent_policy="greedy",games=len(rows),score=float(change)/2,matrix=matrix)
        old,new=run(False),run(True)
        new["cases"].reverse()
        p=progress(old,new,classes)
        self.assertEqual(p["decks_vs_uniform_opponents"][0]["simultaneous_95"],[1.,1.])
        self.assertEqual(p["decks_vs_uniform_opponents"][1]["simultaneous_95"],[0.,0.])
        self.assertEqual(p["weights"]["scheduled"]["paired_95"],[.5,.5])
        new["opponent_sha256"]="different"
        with self.assertRaises(AssertionError):
            progress(old,new,classes)

    def test_focused_comparison_detects_mismatched_hidden_scenario_root(self):
        cases=[dict(roll=0,opponent_deck=i,pilot_seat=seat,pilot=tag,score=float(tag=="10m"),initial_digest=str(i))
               for i in range(7) for seat in (0,1) for tag in ("1m","10m")]
        self.assertEqual(stats(cases,1)["paired_95"],[1.,1.])
        cases[-1]["initial_digest"]="different"
        with self.assertRaises(AssertionError):
            stats(cases,1)


if __name__=="__main__":
    unittest.main()
