"""Unbounded observer-derived sufficient statistic for the current Reanimate rule."""
from collections import Counter
from fractions import Fraction

class PublicRuleMemory:
    def __init__(self,printed_costs,from_opening=False):
        self.costs=printed_costs
        self.from_opening=from_opening
        self.deaths=[Counter(),Counter()]
        self.unidentified=[0,0]

    def observe(self,events):
        for event in events:
            if event["kind"]!="follower_destroyed":continue
            owner=event["owner"];card=event["card"]
            if card is None or card not in self.costs:self.unidentified[owner]+=1
            else:self.deaths[owner][card]+=1

    def reanimate(self,owner,ceiling):
        """Unconditional identity probabilities if the operation resolves with board space."""
        counts=self.deaths[owner]
        candidates={cid:n for cid,n in counts.items() if self.costs[cid]<=ceiling}
        if not candidates:law={}
        else:
            high=max(self.costs[cid] for cid in candidates)
            best={cid:n for cid,n in candidates.items() if self.costs[cid]==high}
            total=sum(best.values())
            law={cid:Fraction(n,total) for cid,n in sorted(best.items())}
        return self.from_opening and self.unidentified[owner]==0,law
