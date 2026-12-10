"""Entity actor-critic for the swb-core research v4 layout. Action/seat ids never encode card strength."""
from dataclasses import dataclass
import torch
from torch import nn
import torch.nn.functional as F


@dataclass(frozen=True)
class ModelConfig:
    width: int
    layers: int
    heads: int
    history: int = 24


SIZES = {
    "tiny": ModelConfig(96, 2, 4),
    "small": ModelConfig(256, 7, 4),
    "base": ModelConfig(448, 8, 7),
    "large": ModelConfig(640, 9, 10),
    "xl": ModelConfig(896, 10, 14),
}


def card_features(bundle):
    cards = bundle["cards"]
    categories = sorted(set(c["card_type"] for c in cards))
    keywords = sorted(set(k for c in cards for k in c["ability_keywords"]))
    tribes = sorted(set(c["tribe_name"] for c in cards if c["tribe_name"]))
    rows = []
    for card in cards:
        row = [(card.get(k) or 0) / 12 for k in ("cost","attack","life")]
        row += [int(card["class_id"] == i) for i in range(8)]
        row += [int(card["card_type"] == t) for t in categories]
        row += [int(k in card["ability_keywords"]) for k in keywords]
        row += [int(card["tribe_name"] == t) for t in tribes]
        rows.append(row)
    return torch.tensor([[0]*len(rows[0])] + rows, dtype=torch.float32)


def card_ids(slots):
    return slots[...,0].long() + 256*slots[...,1].long()


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg.width
        self.heads = cfg.heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3*d)
        self.out = nn.Linear(d,d)
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d,4*d),nn.GELU(approximate="tanh"),nn.Linear(4*d,d))

    def forward(self,x,visible):
        b,n,d = x.shape
        q,k,v = self.qkv(self.norm1(x)).view(b,n,3,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=visible[:,None,None,:])
        x = x + self.out(y.transpose(1,2).reshape(b,n,d))
        return x + self.mlp(self.norm2(x))


class EntityPolicy(nn.Module):
    def __init__(self, printed, cfg):
        super().__init__()
        if cfg.width % cfg.heads or not 0 <= cfg.history <= 32:
            raise ValueError("invalid head width or history budget")
        self.cfg = cfg
        d = cfg.width
        self.register_buffer("printed",printed)
        self.identity = nn.Embedding(len(printed), d, padding_idx=0)
        self.content = nn.Linear(printed.shape[1],d,bias=False)
        self.zone = nn.Embedding(16,d)
        self.global_proj = nn.Linear(32+16+16+8+48,d)
        self.hand_proj = nn.Linear(6+12,d)
        self.board_proj = nn.Linear(10+12,d)
        self.leader_proj = nn.Linear(5,d)
        self.hist_proj = nn.Linear(6,d)
        self.hist_kind = nn.Embedding(64,d)
        self.hist_rank = nn.Embedding(32,d)
        self.choice_proj = nn.Linear(2,d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.output_norm = nn.LayerNorm(d)
        self.action_kind = nn.Embedding(16,d)
        self.action_fields = nn.Linear(3,d)
        self.score = nn.Sequential(nn.Linear(d*4,d),nn.GELU(),nn.Linear(d,1))
        self.value = nn.Sequential(nn.Linear(d,d),nn.Tanh(),nn.Linear(d,1))

    def forward(self,obs):
        b = len(obs)
        # All caller buffers are uint8; no oracle buffer is accepted.
        lookup = self.identity.weight + self.content(self.printed)
        def emb(idx):
            # 65535 is an explicit unmapped reference in the legacy leader slots.
            idx = torch.where(idx < len(lookup),idx,0)
            return F.embedding(idx,lookup)
        def fields(t, count):
            return t.reshape(b,count,-1)
        def numbers(t):
            return t.to(lookup.dtype) / 16
        def group(tokens,valid,kind):
            return tokens+self.zone.weight[kind],valid
        def pooled(ids,kind):
            m = ids!=0
            x = (emb(ids)*m.unsqueeze(-1)).sum(1) / m.sum(1,keepdim=True).clamp_min(1).sqrt()
            return group(x[:,None],m.any(1,keepdim=True),kind)
        def mods(t):
            # First four modifier fields are signed attack/health deltas.
            v=t.float()
            return torch.cat([torch.where(v[...,:4]>127,v[...,:4]-256,v[...,:4]),v[...,4:]],-1)/16
        on = torch.ones((b,1),dtype=torch.bool,device=obs.device)
        counts = obs[:,1056:1152].reshape(b,48,2)
        features = torch.cat([numbers(obs[:,:32]),numbers(obs[:,288:304]),numbers(obs[:,816:832]),
                              numbers(torch.cat([torch.zeros_like(obs[:,976:978]),obs[:,978:984]],1)),card_ids(counts).to(lookup.dtype)/16],1)
        global_token = self.global_proj(features) + emb(card_ids(obs[:,976:978]))
        zones=[group(global_token.unsqueeze(1),on,0)]
        for i,cols in enumerate(((4,7,9,10,17),(5,8,11,12,18))):
            zones.append(group(self.leader_proj(numbers(obs[:,list(cols)])).unsqueeze(1),on,1+i))
        runtime = fields(obs[:,1152:1380],19)
        hand=fields(obs[:,32:104],9)
        ids=card_ids(hand)
        zones.append(group(emb(ids)+self.hand_proj(torch.cat([numbers(hand[...,2:]),mods(runtime[:,:9])],-1)),ids!=0,3))
        board=fields(obs[:,104:224],10)
        ids=card_ids(board)
        board_tokens=emb(ids)+self.board_proj(torch.cat([numbers(board[...,2:]),mods(runtime[:,9:])],-1))
        for i in range(2):
            sl=slice(5*i,5*i+5)
            zones.append(group(board_tokens[:,sl],ids[:,sl]!=0,4+i))
        opts=fields(obs[:,224:288],16)
        ids=card_ids(opts[...,2:4])
        zones.append(group(emb(ids)+self.choice_proj(numbers(opts[...,:2])),opts[...,0]!=0,6))
        zones.append(pooled(card_ids(fields(obs[:,896:976],40)),7))
        zones.append(pooled(card_ids(fields(obs[:,1024:1042],9)),8))
        for i in range(2):
            zones.append(pooled(card_ids(fields(obs[:,304+96*i:400+96*i],32)),9+i))
            # Keep the source card, duration/value and ownership of each active leader effect.
            em=fields(obs[:,832+15*i:847+15*i],5)
            fa=fields(obs[:,862+12*i:874+12*i],4)
            leader_cards=torch.cat([em,fa],1)
            refs=card_ids(leader_cards)
            leader=emb(refs)+self.choice_proj(numbers(torch.stack([leader_cards[...,2],torch.zeros_like(leader_cards[...,2])],-1)))
            m=refs!=0
            summary=(leader*m.unsqueeze(-1)).sum(1)/m.sum(1,keepdim=True).clamp_min(1).sqrt()
            zones.append(group(summary[:,None],m.any(1,keepdim=True),11+i))
        if self.cfg.history:
            hist=fields(obs[:,1408:1792],32)[:,:self.cfg.history]
            hi=hist[...,0].long()
            x=emb(card_ids(hist[...,4:6]))+emb(card_ids(hist[...,6:8]))+self.hist_kind(hi)
            x=x+self.hist_proj(numbers(hist[...,[1,2,3,8,9,10]]))+self.hist_rank.weight[:self.cfg.history]
            zones.append(group(x,hi!=0,13))
        x=torch.cat([part for part,_ in zones],1)
        visible=torch.cat([m for _,m in zones],1)
        for block in self.blocks:
            x=block(x,visible)
        x=self.output_norm(x)
        act=fields(obs[:,1808:2704],112)
        src=act[...,1].long()
        dst=act[...,2].long()
        # Encoded choices may identify a card without a current board or hand slot.
        rows=torch.arange(b,device=x.device)[:,None]
        source=x[rows,src]
        target=x[rows,dst]+emb(card_ids(act[...,4:6]))
        # Mulligan offers subsets of the acting player's initial hand.
        bit=torch.arange(9,device=x.device)
        subset=((act[...,3].long().unsqueeze(-1)>>bit)&1).to(x.dtype)
        mulligan=((obs[:,978]&1)!=0)[:,None] & (act[...,0]==8)
        target=target+torch.bmm(subset,x[:,3:12])*mulligan.unsqueeze(-1)
        meta=self.action_kind(act[...,0].long()) + self.action_fields(numbers(act[...,[3,6,7]]))
        glob=x[:,:1].expand(-1,112,-1)
        logits=self.score(torch.cat([glob,source,target,meta],-1)).squeeze(-1)
        return logits.float(),self.value(x[:,0]).squeeze(-1).float()
