from collections import Counter
import hashlib
import json

def visible_key(core,g):
    public=core.live_view(g,g.decision_player,0,include_redraw_counts=True)
    return hashlib.blake2b(public.encode()+g.mask(),digest_size=16).digest()

class Memory:
    def __init__(self):
        self.key=None;self.opened=None;self.cancels=Counter()
    def blocked(self,core,g):
        if not self.cancels:return set()
        if self.key!=visible_key(core,g):return set()
        return {a for a,n in self.cancels.items() if n>=2}
    def apply(self,core,g,a):
        d=json.loads(core.describe_action(g,a))
        if d["type"]=="begin_fusion":
            k=visible_key(core,g)
            if k!=self.key:self.cancels.clear()
            self.key=k;self.opened=a;g.step(a);return
        if self.opened is not None and (d.get("option") or {}).get("option_id")=="fusion:cancel":
            start=self.opened;self.opened=None;g.step(a)
            if not g.terminated and not g.truncated and visible_key(core,g)==self.key:
                self.cancels[start]+=1;return
        else:g.step(a)
        self.opened=None;self.key=None;self.cancels.clear()

