"""Bounded reuse of exact whole-batch greedy evaluations for a single frozen stateless CPU model."""
from collections import OrderedDict


class FrozenGreedyCache:
    def __init__(self,capacity=24):
        self.capacity=capacity
        self.storage=OrderedDict()
        self.hits=0
        self.misses=0

    def action(self,inputs,masks,compute):
        # No row is regrouped or deduplicated: batch shape can affect floating-point kernels.
        # Python dictionary keys compare the original bytes even when two hashes collide.
        key=(inputs.shape,inputs.tobytes(),masks.shape,masks.tobytes())
        if key in self.storage:
            self.hits+=1
            self.storage.move_to_end(key)
            return self.storage[key]
        self.misses+=1
        result=compute(inputs,masks)
        result.setflags(write=False)
        self.storage[key]=result
        if len(self.storage)>self.capacity:self.storage.popitem(last=False)
        return result
