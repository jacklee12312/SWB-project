"""Decision-family counts for a fixed actor in paired arena games."""
from collections import Counter
import numpy as np

class BehaviorCounts:
    def __init__(self):self.counts=Counter()
    def observe(self,mask,actions):
        if not len(actions):return
        legal=mask.astype(bool)
        any_play=legal[:,1:10].any(1)
        face=legal[:,10:40:6].any(1)
        target=legal[:,10:40].reshape(-1,5,6)[:,:,1:].any((1,2))
        may_pass=legal[:,0];may_act=legal[:,1:].any(1)
        has_choice=may_pass&may_act
        c=self.counts;c["decisions"]+=len(actions)
        for label,flags in [("main_phase_with_alternative",has_choice),
                ("ended_with_alternative",has_choice&(actions==0)),
                ("had_playable_hand_card",any_play),("ended_with_playable_hand_card",any_play&(actions==0)),
                ("had_face_attack",face),("took_face_attack",face&(actions>=10)&(actions<40)&((actions-10)%6==0)),
                ("had_board_attack",target),("took_board_attack",target&(actions>=10)&(actions<40)&((actions-10)%6!=0)),
                ("played_hand_card",(actions>=1)&(actions<10)),("chose_mode_or_target",(actions>=45)&(actions<79))]:
            c[label]+=int(np.count_nonzero(flags))
