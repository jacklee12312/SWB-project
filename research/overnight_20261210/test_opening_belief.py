from itertools import combinations
import unittest

from opening_belief import belief_table


class ExactOpeningBelief(unittest.TestCase):
    def test_matches_exhaustive_hidden_hands(self):
        hands = list(combinations(range(7), 3))
        for rho in (0, 0.5, 1):
            table = belief_table(7, 3, 2, 3, rho)
            for act in ("end", "spend"):
                weights = []
                for h in hands:
                    two = any(i < 3 for i in h)
                    zoe = any(i in (3, 4) for i in h)
                    spend = rho * two
                    weights.append((spend if act == "spend" else 1 - spend, two, zoe))
                mass = sum(r[0] for r in weights)
                if not mass:
                    self.assertIsNone(table[act])
                    continue
                self.assertAlmostEqual(table[act]["mass"], mass / len(hands))
                for j, key in enumerate(("two", "zoe"), 1):
                    self.assertAlmostEqual(table[act][key], sum(r[0] * r[j] for r in weights) / mass)

if __name__ == "__main__":
    unittest.main()
