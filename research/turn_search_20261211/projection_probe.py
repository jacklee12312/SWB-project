"""Compare original and public reconstruction before/after the same legal action."""
import json
from collections import Counter
from experiment import opening
from runtime import load_engine,core_root
from turn_search import observe,legal,public_worlds
import numpy as np
core=load_engine()
decks=json.loads((core_root()/"data/decks/fixtures.json").read_bytes())
rng=np.random.default_rng(14013)
before,after,disagree,delta=Counter(),Counter(),Counter(),Counter()
for i in range(7):
    g=opening(core,decks,i,(i+1)%7,483+i)
    for k in range(120):
        if g.terminated or g.truncated:break
        p=g.decision_player
        x=observe(g,p)
        moves=legal(g)
        a=int(rng.choice(moves))
        if x[1]!=1 or not x[2] or len(moves)==1:
            g.step(a);continue
        sim,=public_worlds(core,core.live_view(g,p,0,include_redraw_counts=True),1)
        y=observe(sim,0)
        if legal(sim)!=moves or a==0:
            g.step(a);continue
        before.update(map(int,np.flatnonzero(x[:224]!=y[:224])))
        g.step(a);sim.step(a)
        if g.terminated or sim.terminated or p!=g.decision_player or sim.decision_player!=0:continue
        x1,y1=observe(g,p),observe(sim,0)
        after.update(map(int,np.flatnonzero(x1[:224]!=y1[:224])))
        disagree.update({s:int(x1[a:b].tobytes()!=y1[a:b].tobytes()) for s,a,b in [('short',0,32),('hand',32,104),('board',104,224),('v2',816,896),('choice',976,984),('desc',1808,2704)]})
        delta.update({s:int((x1[a:b]^x[a:b]).tobytes()!=(y1[a:b]^y[a:b]).tobytes()) for s,a,b in [('short',0,32),('hand',32,104),('board',104,224),('v2',816,896),('choice',976,984),('desc',1808,2704)]})
        disagree["trials"]+=1
print(before.most_common(20),after.most_common(20),disagree,delta)
