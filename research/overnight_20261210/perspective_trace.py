"""Lossless decision-boundary history for the engine's disclosed fields, outside the policy hot path."""
from copy import deepcopy
import json

class PerspectiveTrace:
    def __init__(self,game):
        self.game=game
        game.set_pov_recording(True)
        self._reset_journal()

    def reset(self,seed):
        self.game.reset(seed)
        self._reset_journal()

    def _reset_journal(self):
        self._last=[{},{}]
        self._count=[0,0]
        self._frames=[[],[]]
        self._menus=[{},{}]
        for seat in (0,1):self._capture(seat,None)

    def _capture(self,seat,action):
        # player_information contains only that seat's engine projection. Do not call
        # live_view, inspect the opponent's legal actions, or use internal entity ids.
        snapshot=json.loads(self.game.player_information(seat))
        events=snapshot.pop("observed_events")
        delta=events[self._count[seat]:]
        self._count[seat]=len(events)
        changed={k:v for k,v in snapshot.items() if self._last[seat].get(k,object())!=v}
        # The engine renders rule-mode labels, yes/no and fusion controls to the
        # deciding player. Entity target descriptions may contain internal identifiers;
        # their public card/slot references already come from player_information.
        menu={}
        if snapshot["pending"] is not None:
            import swb_core
            for candidate in snapshot["legal"]:
                a=candidate["action"]
                desc=json.loads(swb_core.describe_action(self.game,a))
                option=desc.get("option") or {}
                key=option.get("option_id","")
                if key.startswith(("choose_one:","optional:","mulligan:")) or key in ("fusion:confirm","fusion:cancel"):
                    menu[a]={"semantic_id":key,"label":option["label"]}
        menu_changed=menu!=self._menus[seat]
        self._menus[seat]=menu
        if delta or changed or action is not None or menu_changed:
            frame={"changes":changed,"events":delta}
            if menu_changed:frame["visible_choice_labels"]=deepcopy(menu)
            if action is not None:frame["action"]=action
            self._frames[seat].append(frame)
        self._last[seat]=snapshot

    @staticmethod
    def public_attack(features,actor,viewer):
        kind,source,target,*_=features
        if kind!=3:return None
        source_owner="self" if actor==viewer else "opponent"
        target_owner="opponent" if actor==viewer else "self"
        destination={"owner":target_owner,"zone":"leader"} if target==2 else {"owner":target_owner,"zone":"board","slot":target-17}
        return {"type":"public_attack","source":{"owner":source_owner,"zone":"board","slot":source-12},"target":destination}

    def step(self,action):
        actor=self.game.decision_player
        legal=self._last[actor]["legal"]
        selected=next((v for v in legal if v["action"]==action),None)
        if selected is None:raise ValueError("Action outside current legal set")
        public=self.public_attack(selected["features"],actor,1-actor)
        decision={"type":"own_decision","action":action,"features":list(selected["features"])}
        if action in self._menus[actor]:decision["visible_choice"]=deepcopy(self._menus[actor][action])
        result=self.game.step(action)
        self._capture(actor,decision)
        self._capture(1-actor,public)
        return result

    def history(self,seat):
        if seat not in (0,1):raise ValueError(seat)
        return deepcopy(self._frames[seat])

    def reconstruct(self,seat):
        state={};events=[]
        for frame in self._frames[seat]:
            state.update(frame["changes"])
            events.extend(frame["events"])
        return deepcopy(state)|{"observed_events":deepcopy(events)}
