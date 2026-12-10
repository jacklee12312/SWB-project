import unittest

from fusion_cycle_policy import FusionCycleMemory


def sample(phase=1,history=0):
    data=bytearray(2988);data[1]=phase;data[1408]=history
    return bytes(data)


class FusionCycleTests(unittest.TestCase):
    def setUp(self):
        self.mem=FusionCycleMemory()
        self.root=sample();self.mask=bytes([1])*112
        self.begin={"type":"begin_fusion"}
        self.cancel={"type":"choose","option":{"option_id":"fusion:cancel"}}

    def close(self):
        self.mem.observe_own_move(self.root,self.mask,85,self.begin)
        self.mem.considered(sample(2),self.mask)
        self.mem.observe_own_move(sample(2),self.mask,46,self.cancel)

    def test_only_exact_complete_revisit_suppresses_that_begin(self):
        self.close()
        self.assertEqual(self.mem.considered(self.root,self.mask),{85})
        self.assertEqual(self.mem.considered(sample(history=1),self.mask),set())

    def test_changed_mask_or_history_allows_fusion(self):
        self.close()
        self.assertFalse(self.mem.considered(self.root,bytes(112)))
        self.close()
        self.assertFalse(self.mem.considered(sample(history=7),self.mask))

    def test_selecting_a_material_is_not_an_immediate_cancel(self):
        self.mem.observe_own_move(self.root,self.mask,85,self.begin)
        self.mem.observe_own_move(sample(2),self.mask,45,{"type":"choose","option":{"option_id":"fusion:material:0"}})
        self.mem.observe_own_move(sample(2),self.mask,46,self.cancel)
        self.assertFalse(self.mem.considered(self.root,self.mask))


if __name__=="__main__":unittest.main()
