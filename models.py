import math

import torch
import torch.nn as nn


def t_embed(t, dim):
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t[:, None].float() * 1000 * f[None]
    return torch.cat([a.cos(), a.sin()], -1)


class Block(nn.Module):
    def __init__(self, h, heads):
        super().__init__()
        self.n1 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        self.n2 = nn.LayerNorm(h, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(h, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(approximate='tanh'), nn.Linear(4 * h, h))
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(h, 6 * h))
        nn.init.zeros_(self.ada[1].weight)
        nn.init.zeros_(self.ada[1].bias)

    def forward(self, x, c):
        s1, b1, g1, s2, b2, g2 = self.ada(c)[:, None].chunk(6, -1)
        y = self.n1(x) * (1 + s1) + b1
        x = x + g1 * self.attn(y, y, y, need_weights=False)[0]
        return x + g2 * self.mlp(self.n2(x) * (1 + s2) + b2)


class DiT1D(nn.Module):
    """x: (B,12,L). cond: (B,Dc) vector; rows replaced by a learned null token when dropped."""

    def __init__(self, cond_dim, leads=12, length=1000, patch=10, hidden=384, depth=12, heads=6):
        super().__init__()
        self.patch, self.leads, self.hidden = patch, leads, hidden
        n = length // patch
        self.inp = nn.Linear(leads * patch, hidden)
        self.pos = nn.Parameter(torch.randn(1, n, hidden) * 0.02)
        self.tmlp = nn.Sequential(nn.Linear(256, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.cproj = nn.Sequential(nn.LayerNorm(cond_dim), nn.Linear(cond_dim, hidden), nn.SiLU(),
                                   nn.Linear(hidden, hidden))
        self.null = nn.Parameter(torch.zeros(1, hidden))
        self.blocks = nn.ModuleList([Block(hidden, heads) for _ in range(depth)])
        self.nf = nn.LayerNorm(hidden, elementwise_affine=False, eps=1e-6)
        self.fada = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.out = nn.Linear(hidden, leads * patch)
        for m in (self.fada[1], self.out):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x, t, cond, drop=None):
        B, C, L = x.shape
        h = x.reshape(B, C, L // self.patch, self.patch).permute(0, 2, 1, 3).reshape(B, -1, C * self.patch)
        h = self.inp(h) + self.pos
        c = self.cproj(cond)
        if drop is not None:
            c = torch.where(drop[:, None], self.null.expand(B, -1), c)
        c = c + self.tmlp(t_embed(t, 256))
        for blk in self.blocks:
            h = blk(h, c)
        s, b = self.fada(c)[:, None].chunk(2, -1)
        h = self.out(self.nf(h) * (1 + s) + b)
        return h.reshape(B, L // self.patch, C, self.patch).permute(0, 2, 1, 3).reshape(B, C, L)
