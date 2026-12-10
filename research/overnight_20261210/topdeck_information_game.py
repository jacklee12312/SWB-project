"""Exact finite-horizon information-set search over ordinarily reachable next-draw worlds."""
from collections import Counter,defaultdict
import json
from pathlib import Path
from fusion_constructed import game
from hidden_line_robustness import draw_probe,reference,reproduce,walk
from runtime import core_root,load_engine,sha
from train import atomic_json

RAW=Path(__file__).resolve().parent/"raw"


class Tree:
    def __init__(self,actor,include_end=False,encoding="audit"):
        if encoding not in ("audit","v7","v8"):raise ValueError(encoding)
        self.actor=actor;self.nodes=0;self.include_end=include_end;self.encoding=encoding
    def observation(self,world):
        if self.encoding=="audit":return world.player_information(self.actor)
        return getattr(world,"observation_"+self.encoding)(self.actor)
    def solve(self,worlds,left,first=None,all_roots=False):
        # Each world carries its integer prior mass. Histories within a group are equal by construction.
        if not left or not worlds:return 0,{}
        mask=worlds[0][0].mask()
        assert all(g.decision_player==self.actor and g.mask()==mask for g,n in worlds)
        legal=[a for a,v in enumerate(mask) if v and (self.include_end or a!=0)]
        legal.sort(key=lambda a:(a!=first,not(10<=a<40 and (a-10)%6==0),a))
        values={};total=sum(n for _,n in worlds);best=0
        for a in legal:
            groups=defaultdict(list);won=0
            for g,n in worlds:
                child=g.clone_game();_,ended,cut=child.step(a);self.nodes+=1
                if ended or cut:
                    if child.winner==self.actor:won+=n
                elif a!=0 and left>1 and child.decision_player==self.actor:
                    key=(self.observation(child),child.mask()) if len(worlds)>1 else ""
                    groups[key].append((child,n))
            for group in groups.values():won+=self.solve(group,left-1)[0]
            values[a]=won;best=max(best,won)
            if best==total and not all_roots:break
        return best,values


def run():
    engine=load_engine();root=core_root()
    fixture=json.loads((root/"data/decks/fixtures.json").read_bytes())
    results=[]
    for behavior in ("board","uniform"):
        source=RAW/f"hidden-lethals-{behavior}-own_draw.json";hidden=json.loads(source.read_bytes())
        assert hidden["complete"] and hidden["design"]["binding"]==sha(engine.__file__)
        bank=json.loads((RAW/f"mixed-lethal-bank-{behavior}.json").read_bytes())["cases"]
        for h in hidden["cases"]:
            if not any(not v["outcome"]["won"] for v in h["variants"]):continue
            r=bank[h["index"]];actor=r["actor"]
            ds=[fixture[r["own"]],fixture[r["opponent"]]];g=game(engine,ds,r["seed"])
            states,audits,masks=reference(g,r)
            deck=json.loads(audits[-1])["deck_knowledge"][0];draws=draw_probe(g,actor)
            if not deck["exact"] or not draws:
                results.append(dict(behavior=behavior,seed=r["seed"],eligible=False));continue
            mass={int(i):n for i,n in deck["lower"].items()}
            if draws[0] not in mass:
                results.append(dict(behavior=behavior,seed=r["seed"],eligible=False,reason="pass later drew generated card"));continue
            reps={draws[0]:(g,None)};base=ds[actor]["card_ids"];seen=0
            # Exhaust cross-identity transpositions of 40 input slots (same original deck multiset).
            for i in range(40):
                for j in range(i+1,40):
                    if base[i]==base[j] or reps.keys()==mass.keys():continue
                    modified=ds.copy();cards=base.copy();cards[i],cards[j]=cards[j],cards[i]
                    modified[actor]=dict(ds[actor],card_ids=cards);seen+=1
                    w=reproduce(engine,modified,r,states,audits,masks,False)
                    if w is None:continue
                    key=draw_probe(w,actor)
                    if not key or key[0] in reps or key[0] not in mass:continue
                    if reproduce(engine,modified,r,states,audits,masks,True) is not None:reps[key[0]]=(w,[i,j])
            worlds=[];single=[];clairvoyant=0;openloop=0
            for cid,(w,swap) in sorted(reps.items()):
                tree=Tree(actor);best,values=tree.solve([(w,1)],4,r["witness"][0],True)
                fixed=walk(w.clone_game(),actor,r["witness"])["won"];weight=mass[cid]
                worlds.append((w,weight));clairvoyant+=weight*best;openloop+=weight*fixed
                single.append(dict(next_card=cid,weight=weight,swap=swap,perfect_best=best,fixed_wins=fixed,
                    possible_winning_first_actions=[a for a,v in values.items() if v],transitions=tree.nodes))
            tree=Tree(actor);value,root_values=tree.solve(worlds,4,r["witness"][0],True)
            assert openloop<=value<=clairvoyant
            record=dict(seed=r["seed"],actor=actor,behavior=behavior,eligible=True,prefix_length=len(r["prefix"]),
                old_witness=r["witness"],weight_total=sum(mass.values()),weight_covered=sum(w for _,w in worlds),
                unrepresented=sorted(mass.keys()-reps.keys()),transpositions_probed=seen,states=single,
                clairvoyant_winning_weight=clairvoyant,observation_policy_winning_weight=value,fixed_witness_winning_weight=openloop,
                root_action_winning_weight=root_values,tree_transitions=tree.nodes,public_sha=h["root_public_sha"])
            results.append(record);print(r["seed"],record["weight_covered"],record["weight_total"],openloop,value,clairvoyant,flush=True)
            write(results,engine)
    write(results,engine,True)


def write(rows,engine,finished=False):
    atomic_json(RAW/"topdeck-information-game.json",dict(complete=finished,binding=sha(engine.__file__),cases=rows,
        scope="Finite empirical information game, horizon four non-End-Turn commands with no handoff. Retained one physically reachable order per distinct next own card under a fixed pass probe. All past actor disclosures and at-turn masks agree at every boundary. Weights are remaining own inventory counts, defining a uniform next-card prior with one fixed continuation per identity, not the true posterior over all shuffled decks and opposing policies. Unrepresented mass is reported. Exact maximization over actions common to each information set; observation branches may adapt to new disclosures. The clairvoyant upper bound solves each world independently."))


if __name__=="__main__":run()
