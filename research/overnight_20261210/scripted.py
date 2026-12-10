"""Frozen observation-only opponents. The board heuristic is deliberately short-sighted."""
import numpy as np

def board_move(obs,legal,rng):
    board=obs[104:224].reshape(10,12).astype(int)
    hand=obs[32:104].reshape(9,8).astype(int)
    enemy_hp=int(obs[5]);own_hp=int(obs[4])
    descriptors=obs[1808:2704].reshape(112,8)
    def score(a):
        kind,src,dst,ordinal,*_=map(int,descriptors[a])
        if kind==3:
            atk,hp=board[src-12,2:4]
            if dst==2:
                if atk>=enemy_hp:return 1000
                return 55+atk+(8 if enemy_hp<=8 else 0)
            their_atk,their_hp=board[dst-12,2:4]
            kill=atk>=their_hp and not (board[dst-12,7]&16)
            dies=their_atk>=hp and not (board[src-12,7]&16)
            return 54+9*kill-8*dies+2*their_atk+min(their_hp,atk)-.3*atk
        if kind in (2,6):
            cost,atk,hp=hand[src-3,2:5]
            return 47+2*cost+.15*(atk+hp)
        if kind in (4,7):
            atk,hp=board[src-12,2:4]
            ready=bool(board[src-12,7]&128 and board[src-12,8])
            if ready and any(10<=x<40 and (x-10)%6==0 for x in legal) and atk<enemy_hp<=atk+(3 if kind==7 else 2):
                return 110
            return 42+atk*.4+hp*.2+(6 if ready else 0)+(3 if own_hp<8 else 0)
        if kind==8:
            if obs[978]&1:
                return sum((1 if c[2]>=4 else -1) for i,c in enumerate(hand) if ordinal&(1<<i))
            if dst==2:return 35+(12 if enemy_hp<7 else 0)
            if 17<=dst<22:return 39+board[dst-12,2]+.4*board[dst-12,3]
            if 12<=dst<17:return 32+board[dst-12,2]
            if 3<=dst<12:return 18+hand[dst-3,2]
            return 10
        if kind==9:
            mana=int(obs[6])
            return 52 if any((c[0] or c[1]) and c[2]==mana+1 for c in hand) else -2
        if kind==5:return 45
        if kind in (10,11):return -10
        return 0 if kind==1 else 4
    scores=[score(int(a)) for a in legal]
    candidates=[a for a,s in zip(legal,scores) if s==max(scores)]
    return int(rng.choice(candidates))
