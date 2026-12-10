"""Opt-in board order features for the per-entity projection, shared across both players."""
import torch
from torch import nn
from torch.nn import functional as F


class OrderedBoardProjection(nn.Module):
    def __init__(self, projection, masked):
        super().__init__()
        self.weight = projection.weight
        self.bias = projection.bias
        self.positions = nn.Parameter(self.weight.new_zeros(5,self.weight.shape[0]))
        self.masked = masked

    def forward(self, fields):
        values = F.linear(fields,self.weight,self.bias)
        positions = self.positions.to(values.dtype).repeat(2,1)
        if self.masked:
            positions = torch.zeros_like(positions)
        return values + positions


def add_order(model, mode):
    if mode not in ("visible","masked"):
        raise ValueError("Expected visible or masked board order")
    model.board_proj = OrderedBoardProjection(model.board_proj, mode=="masked")
    return model


def ordered_factory(base, mode):
    def create(printed, cfg):
        return add_order(base(printed,cfg),mode)
    return create
