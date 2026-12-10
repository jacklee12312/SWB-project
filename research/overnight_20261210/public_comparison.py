"""A time-stamped inequality learned from a distinguishable public comparison outcome."""
from collections import Counter,defaultdict
from dataclasses import dataclass
from math import comb


@dataclass(frozen=True)
class ObservedTopCosts:
    event_number:int
    k:int
    own_total:int
    owns_evolving_card:bool
    visibly_cleared:bool | None

    def compatible(self,opponent_total):
        if self.visibly_cleared is None:return True
        strictly_greater=self.own_total>opponent_total if self.owns_evolving_card else opponent_total>self.own_total
        return strictly_greater==self.visibly_cleared


def exact_cost_worlds(private_candidates,draw_count,k,by_cost,tracked):
    """Number of equally likely physical hands per (top-k sum, contains tracked identity)."""
    if k<0 or not 0<=draw_count<=len(private_candidates):raise ValueError("Invalid hand or top-k size")
    groups=Counter((by_cost[card],card==tracked) for card in private_candidates)
    mass={(0,0,False):1}
    for (cost,is_target),copies in sorted(groups.items(),reverse=True):
        nxt=defaultdict(int)
        for (held,total,has),ways in mass.items():
            for n in range(min(draw_count-held,copies)+1):
                addition=min(n,max(0,k-held))*cost
                nxt[(held+n,total+addition,has or (n>0 and is_target))]+=ways*comb(copies,n)
        mass=nxt
    result={(total,has):count for (held,total,has),count in mass.items() if held==draw_count}
    if sum(result.values())!=comb(len(private_candidates),draw_count):raise RuntimeError("Physical hand mass was lost")
    return result


def posterior(worlds,evidence):
    possible=sum(v for (total,_),v in worlds.items() if evidence.compatible(total))
    if not possible:raise ValueError("This event has zero support under the specified prior")
    with_target=sum(v for (total,has),v in worlds.items() if has and evidence.compatible(total))
    return dict(compatible_hands=possible,with_tracked=with_target,probability=with_target/possible)
