from collections import Counter
from itertools import combinations
import unittest
from public_comparison import ObservedTopCosts,exact_cost_worlds,posterior


class PublicComparisonTests(unittest.TestCase):
    def test_dynamic_counts_equal_exhaustive_physical_hands_including_ties(self):
        cards=[11,11,12,13,13,14];cost={11:5,12:5,13:0,14:3}
        for n in range(7):
            for k in (0,1,3,9):
                ref=Counter()
                for hand in combinations(cards,n):
                    ref[sum(sorted((cost[c] for c in hand),reverse=True)[:k]),12 in hand]+=1
                self.assertEqual(exact_cost_worlds(cards,n,k,cost,12),dict(ref))

    def test_each_role_observes_only_its_own_threshold_and_discriminable_result(self):
        for actor in (False,True):
            for y in (None,False,True):
                obs=ObservedTopCosts(19,3,7,actor,y)
                for candidate in (6,7,8):
                    public_clear=(7>candidate) if actor else (candidate>7)
                    self.assertEqual(obs.compatible(candidate),y is None or y==public_clear)

    def test_no_target_keeps_the_full_prior_and_impossible_observation_is_explicit(self):
        pool={(6,False):2,(7,True):1,(9,True):1}
        self.assertEqual(posterior(pool,ObservedTopCosts(0,3,7,True,None))["probability"],.5)
        self.assertEqual(posterior(pool,ObservedTopCosts(0,3,7,True,True))["probability"],0.)
        with self.assertRaises(ValueError):posterior(pool,ObservedTopCosts(0,3,0,True,True))


if __name__=="__main__":unittest.main()
