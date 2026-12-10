import json
import unittest
import numpy as np

from fusion_constructed import decks_and_classes,game,setup
from fusion_workflow import FusionMatches,action_description
from runtime import load_engine


class FusionWorkflowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.core=load_engine()
        cls.decks,cards=decks_and_classes()
        cls.seed=7101004
        cls.prefix,cls.branches,_=setup(cls.core,cls.decks,cards,cls.seed)

    def batch(self,mode,replay=None):
        return FusionMatches(0,1,1,pairs=[(0,1)],seeds=[self.seed],deck_definitions=self.decks,workflow=mode,replay=replay)

    def test_choice_labels_match_public_native_descriptions_before_and_after_selection(self):
        g=game(self.core,self.decks,self.seed)
        for a in self.prefix[:-1]:g.step(a)
        begin=self.prefix[-1]
        self.assertEqual(action_description(g.observation_v6(),g.mask(),begin)["type"],"begin_fusion")
        g.step(begin)
        for pick in (self.branches[0][0],None):
            for a in g.legal_actions():
                actual=json.loads(self.core.describe_action(g,a))
                decoded=action_description(g.observation_v6(),g.mask(),a)
                self.assertEqual((actual.get("option") or {}).get("option_id")=="fusion:cancel",
                                 (decoded.get("option") or {}).get("option_id")=="fusion:cancel")
            if pick is not None:g.step(pick)

    def test_confirmed_return_replay_and_alternative(self):
        raw=self.batch("control");guard=self.batch("guarded");begin=self.prefix[-1]
        def both(a):
            x=np.array([a],np.int64)
            self.assertTrue(raw.policy_mask[0,a] and guard.policy_mask[0,a])
            raw.step(x);guard.step(x)
            np.testing.assert_array_equal(raw.obs,guard.obs)
            np.testing.assert_array_equal(raw.mask,guard.mask)
        for a in self.prefix[:-1]:both(a)
        for _ in range(70):
            both(begin)
            restored=self.batch("guarded",guard.state())
            self.assertEqual(guard.digest(),restored.digest())
            cancel=int(np.flatnonzero(raw.mask[0])[-1]);both(cancel)
            if not guard.policy_mask[0,begin]:break
        self.assertTrue(raw.policy_mask[0,begin] and guard.mask[0,begin])
        self.assertFalse(guard.policy_mask[0,begin])
        self.assertGreater(raw.metrics["confirmed_returns"],0)
        restored=self.batch("guarded",guard.state())
        self.assertEqual(restored.digest(),guard.digest())
        with self.assertRaises(ValueError):guard.step(np.array([begin],np.int64))
        both(0)
        np.testing.assert_array_equal(raw.policy_mask,guard.policy_mask)

    def test_selecting_material_does_not_blacklist_a_fusion(self):
        env=self.batch("guarded")
        for a in self.prefix+[self.branches[0][0]]:env.step(np.array([a],np.int64))
        cancel=int(np.flatnonzero(env.mask[0])[-1])
        env.step(np.array([cancel],np.int64))
        self.assertFalse(env.excluded[0])
        np.testing.assert_array_equal(env.mask,env.policy_mask)
        self.assertEqual(env.metrics["confirmed_returns"],0)


if __name__=="__main__":
    unittest.main()
