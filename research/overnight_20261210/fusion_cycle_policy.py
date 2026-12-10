"""A deployment policy memory for a player's own immediate cancellation of a fusion menu."""


class FusionCycleMemory:
    def __init__(self):
        self.opening=None
        self.cancelled=None
        self.blocked_key=None
        self.blocked=set()

    def considered(self,view,mask):
        key=(view,mask)
        if self.cancelled is not None:
            old,action=self.cancelled
            self.cancelled=None
            if old==key:
                if self.blocked_key!=key:self.blocked.clear()
                self.blocked_key=key
                self.blocked.add(action)
        if self.blocked_key!=key and view[1]==1:
            self.blocked_key=None
            self.blocked.clear()
        return self.blocked.copy() if self.blocked_key==key else set()

    def observe_own_move(self,view,mask,action,description):
        if description["type"]=="begin_fusion":
            self.opening=((view,mask),action)
        else:
            if self.opening is not None and (description.get("option") or {}).get("option_id")=="fusion:cancel":
                self.cancelled=self.opening
            self.opening=None
