"""Board-clock ABI, masking, candidate addressing and padding contracts."""
import unittest
import torch

from board_clock_policy import BoardClockPolicy,clocks
from model import EntityPolicy,ModelConfig


class BoardClockTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(918)
        self.base=EntityPolicy(torch.zeros(8,3),ModelConfig(16,1,4,0)).eval()
        self.obs=torch.zeros(2,3172,dtype=torch.uint8)
        board=self.obs[:,104:224].reshape(2,10,12)
        board[:,0,0]=1;board[:,1,0]=2
        actions=self.obs[:,1808:2704].reshape(2,112,8)
        actions[:,0,0]=1
        actions[:,1,0]=4;actions[:,1,1]=12
        actions[:,2,0]=4;actions[:,2,1]=13
        actions[:,3,0]=4;actions[:,3,2]=12
        row=self.obs[:,3060:3140].reshape(2,10,8)
        row[:,0,0]=1;row[0,0,2]=2;row[1,0,2]=3

    def test_known_zero_unknown_and_overflow(self):
        x=self.obs.clone()
        row=x[:,3060:3140].reshape(2,10,8)
        row[0,0,2]=1;row[1,0,2]=0;row[1,0,6]=7
        fields=clocks(x)
        self.assertEqual(fields.shape,(2,10,15))
        self.assertEqual(fields[0,0,2:6].tolist(),[1.,0.,0.,0.])
        self.assertEqual(fields[1,0,2:6].tolist(),[0.,0.,0.,0.])
        self.assertEqual(fields[1,0,-3:].tolist(),[1.,1.,1.])
        with self.assertRaises(ValueError):clocks(x[:,:3060])

    def test_zero_initialization_and_independent_value(self):
        m=BoardClockPolicy(self.base,True)
        z,v=self.base(self.obs[:,:2816]);actual,value=m(self.obs)
        self.assertTrue(torch.equal(z,actual) and torch.equal(v,value))
        with torch.no_grad():
            m.identity_gate.weight.zero_()
            m.side_readout.weight[16,5]=1
        actual,value=m(self.obs)
        self.assertTrue(torch.equal(z,actual));self.assertNotEqual(value[0].item(),value[1].item())

    def test_slot_addressing_masked_control_and_empty_slots(self):
        for visible in (False,True):
            m=BoardClockPolicy(self.base,visible)
            with torch.no_grad():
                m.identity_gate.weight.zero_()
                m.slot_readout.weight[4,5]=2
                m.slot_readout.weight[20,5]=3
                m.side_readout.weight[1,0]=.25
            d,v=m.adjustment(self.obs)
            self.assertEqual(d[:,0].tolist(),[.5,.5])
            self.assertEqual(d[:,1].tolist(),[0.,2. if visible else 0.])
            self.assertEqual(d[:,2].tolist(),[0.,0.])
            self.assertEqual(d[:,3].tolist(),[0.,3. if visible else 0.])
            empty=self.obs.clone();empty[:,104:224]=0
            self.assertEqual(m.adjustment(empty)[0].abs().max().item(),0.)


if __name__=="__main__":unittest.main()
