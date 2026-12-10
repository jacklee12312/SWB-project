"""A fixed search opponent that only accepts the active player's disclosed inputs."""
from collections import defaultdict
import json
import numpy as np

from scripted import board_move


class PublicSearch:
    def __init__(self, core, bundle, decks):
        self.core=core
        # Runtime unit keywords accepted by the engine's LiveUnit constructor (src/kw.rs).
        self.runtime_keywords={"疾驰","突进","守护","必杀","潜行","吸血","屏障","威慑","灵气"}
        self.card_at=[0]+[c["card_id"] for c in bundle["cards"]]
        self.prior=defaultdict(list)
        for d in decks:
            self.prior[d["class_id"]].extend(d["card_ids"])
        self.prior={k:sorted(v) for k,v in self.prior.items()}

    def board(self, side, turn):
        out=[]
        for u in side["board"]:
            if u["kind"]=="amulet":
                out.append(dict(kind="amulet",card=u["card"],countdown=u["countdown"],activated=u["activated_turn"]==turn))
                continue
            current=set(u["keywords"]) & self.runtime_keywords
            out.append(dict(kind="unit",card=u["card"],atk=u["attack"],hp=u["hp"],max_hp=u["max_hp"],
                            can_attack=u["can_attack"] and u["attacks"]>0,leader_attack=u["leader_attack"],
                            evolved=u["evolved"],super_evolved=u["super_evolved"],barrier=u["barrier"],
                            kw=sorted(current),kw_removed=sorted(self.runtime_keywords-current)))
        return out

    def projection(self, audit, seed):
        # No Game, seed from the environment, hidden deck, or engine entity IDs are accepted.
        own,opp=audit["self"],audit["opponent"]
        turn=audit["turn"]
        def side(s):
            return dict(class_id=s["class"],hp=s["hp"],max_hp=s["max_hp"],pp=s["pp"],max_pp=s["max_pp"],
                        evo=s["ep"],super_evo=s["sep"],turns_started=s["turns_started"],
                        cards_played_this_turn=s["cards_played_this_turn"],shadows=s["shadows"],
                        extra_pp_available=s["extra_pp"],board=self.board(s,turn))
        me,other=side(own),side(opp)
        inventory=audit["deck_knowledge"][0]
        deck=sorted(int(card) for card,n in inventory["lower"].items() for _ in range(n))
        # Unknown slots have a fixed public approximation. The engine will shuffle this canonical list.
        deck.extend([10002120]*inventory["unknown_slots"])
        me.update(hand=[h["card"] for h in own["hand"]],
                  hand_info=[dict(cost=h["cost"],spellboost=h["spellboost"],ub_bonus=h["union_burst"]-own["turns_started"],
                                  fusion_used=h["fusion_used_turn"]==turn) for h in own["hand"]],
                  deck=deck,deck_list=[self.card_at[i] for i in audit["own_initial_card_indices"] if i])
        known=audit["known_enemy_hand"]
        other.update(hand=known,hand_hidden=opp["hand_count"]-len(known),deck_count=opp["deck_count"])
        return dict(seed=seed,turn=turn,first=int(audit["first_player"]!=audit["observer"]),me=me,opp=other)

    def move(self, audit, observation, legal, rng):
        legal=np.asarray(legal)
        fallback=lambda:board_move(observation,legal,rng)
        if len(legal)==1:
            return int(legal[0]),"forced"
        if audit["pending"] is not None:
            return fallback(),"pending"
        # The public LiveSpec approximates temporary stats and omits some persistent mechanics.
        if any(s["leader_damage_modifiers"] or s["leader_barrier"] for s in (audit["self"],audit["opponent"])):
            return fallback(),"leader_effect"
        if audit["opponent"]["class"] not in self.prior:
            return fallback(),"unknown_class"
        search_seed=int(rng.integers(2**31))
        pos=self.core.live_position(json.dumps(self.projection(audit,search_seed)))
        # A new teacher starts with empty per-turn memory and a separate, policy-owned RNG seed.
        teacher=self.core.Teacher(worlds=2,beam=4,per_root=1,max_depth=5,node_cap=80,reply=False,
                                  lethal_budget=80,threads=1,seed=search_seed)
        teacher.set_belief("pool",self.prior)
        candidate=teacher.act(pos)
        if candidate in legal:
            return int(candidate),"search"
        return fallback(),"action_mismatch"
