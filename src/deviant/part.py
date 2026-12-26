"""Light Particle Transformer with an explicit pairwise 3D DOCA / R_ij attention bias (configs/stage1b_rules.json
'features_part', 'models.part', frozen).

Per-pair inputs: the standard ParT interaction features ln dR, ln kT, ln z, ln m^2 (massless track 4-vectors) and the
helix geometry ln(DOCA_3D + 1e-4 cm), ln(R_ij + 1e-2 cm), cos2D (src/deviant/pairgeo.py); a pointwise MLP maps them to one
additive attention bias per head in every particle-attention block.  Embedding 64, 8 heads, 4 particle blocks, 2 class
blocks, FFN x4, dropout 0.1; the class-token output is concatenated with the jet features (log pT, eta, log m, n1hp/10)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

NEG = -1e4


def pair_features(kin, geo):
    """kin [B, N, 3] (pt, eta, phi) float32, geo [B, N, N, 3] -> [B, N, N, 7] float32."""
    pt, eta, phi = kin[..., 0].clamp_min(1e-3), kin[..., 1], kin[..., 2]
    px, py, pz, E = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta), pt * torch.cosh(eta)
    deta = eta[:, :, None] - eta[:, None, :]
    dphi = torch.remainder(phi[:, :, None] - phi[:, None, :] + math.pi, 2 * math.pi) - math.pi
    dr = torch.sqrt(deta ** 2 + dphi ** 2)
    ptmin = torch.minimum(pt[:, :, None], pt[:, None, :])
    kt = ptmin * dr
    z = ptmin / (pt[:, :, None] + pt[:, None, :])
    m2 = (E[:, :, None] + E[:, None, :]) ** 2 - (px[:, :, None] + px[:, None, :]) ** 2 - (py[:, :, None] + py[:, None, :]) ** 2 \
        - (pz[:, :, None] + pz[:, None, :]) ** 2
    std = torch.stack([torch.log(dr + 1e-4), torch.log(kt + 1e-4), torch.log(z + 1e-4), torch.log(m2.clamp_min(0) + 1e-4)], -1)
    return torch.cat([std, geo.float()], -1)


class PairEmbed(nn.Module):
    def __init__(self, nin=7, hidden=64, heads=8):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(nin), nn.Linear(nin, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, heads))

    def forward(self, u):                      # [B, N, N, 7] -> [B, H, N, N]
        return self.net(u).permute(0, 3, 1, 2)


class Block(nn.Module):
    def __init__(self, d=64, heads=8, ffn=4, drop=0.1):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn * d, d))
        self.drop = nn.Dropout(drop)
        self.p = drop

    def forward(self, x, bias):                # x [B, N, d], bias [B, H, N, N] (padding included)
        B, N, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, N, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype), dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, N, d)))
        return x + self.drop(self.ffn(self.ln2(x)))


class ClassBlock(nn.Module):
    def __init__(self, d=64, heads=8, ffn=4, drop=0.1):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.ffn = nn.Sequential(nn.Linear(d, ffn * d), nn.GELU(), nn.Dropout(drop), nn.Linear(ffn * d, d))
        self.drop = nn.Dropout(drop)
        self.p = drop

    def forward(self, c, x, pad):              # c [B, 1, d], x [B, N, d], pad [B, 1, 1, N+1] additive
        B, N, d = x.shape
        u = self.ln1(torch.cat([c, x], 1))
        q = self.q(u[:, :1]).view(B, 1, self.h, d // self.h).transpose(1, 2)
        k, v = self.kv(u).view(B, N + 1, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = Fn.scaled_dot_product_attention(q, k, v, attn_mask=pad.to(q.dtype), dropout_p=self.p if self.training else 0.0)
        c = c + self.drop(self.proj(a.transpose(1, 2).reshape(B, 1, d)))
        return c + self.drop(self.ffn(self.ln2(c)))


class ParT(nn.Module):
    def __init__(self, nfeat, njet=4, d=64, heads=8, nblocks=4, ncls=2, drop=0.1):
        super().__init__()
        self.embed = nn.Sequential(nn.LayerNorm(nfeat), nn.Linear(nfeat, 128), nn.GELU(), nn.Linear(128, d))
        self.pair = PairEmbed(7, 64, heads)
        self.blocks = nn.ModuleList([Block(d, heads, 4, drop) for _ in range(nblocks)])
        self.cls_blocks = nn.ModuleList([ClassBlock(d, heads, 4, drop) for _ in range(ncls)])
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(d + njet, 64), nn.GELU(), nn.Dropout(drop), nn.Linear(64, 1))

    def forward(self, x, kin, mask, geo, jet):
        B, N, _ = x.shape
        mask = mask.clone()
        mask[:, 0] |= ~mask.any(1)                         # a jet with no kept track: attend to the padding slot (score unused)
        with torch.autocast(device_type=x.device.type, enabled=False):
            u = pair_features(kin.float(), geo)
        bias = self.pair(u)                                  # [B, H, N, N]
        keymask = torch.where(mask, 0.0, NEG).to(bias.dtype)[:, None, None, :]
        bias = bias + keymask
        h = self.embed(x)
        for blk in self.blocks:
            h = blk(h, bias)
        pad = torch.cat([torch.zeros(B, 1, device=x.device, dtype=keymask.dtype), keymask[:, 0, 0]], 1)[:, None, None, :]
        c = self.cls.expand(B, -1, -1)
        for blk in self.cls_blocks:
            c = blk(c, h, pad)
        return self.head(torch.cat([self.ln(c[:, 0]), jet], 1)).squeeze(1)


def to_dev(T, idx, dev):
    return [torch.from_numpy(np.ascontiguousarray(T[k][idx])).to(dev, non_blocking=True) for k in ("x", "kin", "mask", "geo", "jet")]


@torch.no_grad()
def predict(model, T, dev="cuda", batch=1024):
    """fp32 inference (training used bf16 autocast): bf16 logits are quantised (~0.03 at 5) and tie at the thresholds."""
    model.eval()
    n = len(T["jet"])
    out = np.empty(n, np.float32)
    for s in range(0, n, batch):
        idx = np.arange(s, min(n, s + batch))
        out[idx] = model(*to_dev(T, idx, dev)).float().cpu().numpy()
    return out
