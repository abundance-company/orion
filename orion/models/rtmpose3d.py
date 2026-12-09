"""CSPNeXt-L backbone, GAU blocks, SimCC 2D/3D head, sub-pixel decoder, and root solver."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MEAN, STD = (123.675, 116.28, 103.53), (58.395, 57.12, 57.375)  # RGB 0..255
SIZE, BINS, K = 256, 512, 21
Z_MIN, Z_MAX = -0.25, 0.25  # metres, root-relative depth range for SimCC-z

ARCH_CFGS = {
    "m": dict(ch=(24, 48, 96, 192, 384, 768), blocks=(2, 4, 4, 2)),
    "l": dict(ch=(32, 64, 128, 256, 512, 1024), blocks=(3, 6, 6, 3)),
}


class ConvModule(nn.Module):
    def __init__(self, i: int, o: int, k: int, stride: int = 1, padding: int = 0, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(i, o, k, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(o)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparable(nn.Module):
    def __init__(self, i: int, o: int, k: int):
        super().__init__()
        self.depthwise_conv = ConvModule(i, i, k, padding=k // 2, groups=i)
        self.pointwise_conv = ConvModule(i, o, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPNeXtBlock(nn.Module):
    def __init__(self, c: int, add_identity: bool):
        super().__init__()
        self.conv1 = ConvModule(c, c, 3, padding=1)
        self.conv2 = DepthwiseSeparable(c, c, 5)
        self.add_identity = add_identity

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv2(self.conv1(x))
        return y + x if self.add_identity else y


class ChannelAttention(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.fc = nn.Conv2d(c, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * F.hardsigmoid(self.fc(x.float().mean((2, 3), keepdim=True))).to(x.dtype)


class CSPLayer(nn.Module):
    def __init__(self, c: int, n: int, add_identity: bool):
        super().__init__()
        m = c // 2
        self.main_conv = ConvModule(c, m, 1)
        self.short_conv = ConvModule(c, m, 1)
        self.final_conv = ConvModule(2 * m, c, 1)
        self.blocks = nn.Sequential(*[CSPNeXtBlock(m, add_identity) for _ in range(n)])
        self.attention = ChannelAttention(2 * m)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.final_conv(
            self.attention(torch.cat([self.blocks(self.main_conv(x)), self.short_conv(x)], 1))
        )


class SPPBottleneck(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1 = ConvModule(c, c // 2, 1)
        self.conv2 = ConvModule(c // 2 * 4, c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [F.max_pool2d(x, k, 1, k // 2) for k in (5, 9, 13)], 1))


class CSPNeXt(nn.Module):
    def __init__(self, arch: str = "l"):
        super().__init__()
        c0, c1, c2, c3, c4, c5 = ARCH_CFGS[arch]["ch"]
        b1, b2, b3, b4 = ARCH_CFGS[arch]["blocks"]
        self.stem = nn.Sequential(
            ConvModule(3, c0, 3, 2, 1),
            ConvModule(c0, c0, 3, 1, 1),
            ConvModule(c0, c1, 3, 1, 1),
        )
        self.stage1 = nn.Sequential(ConvModule(c1, c2, 3, 2, 1), CSPLayer(c2, b1, True))
        self.stage2 = nn.Sequential(ConvModule(c2, c3, 3, 2, 1), CSPLayer(c3, b2, True))
        self.stage3 = nn.Sequential(ConvModule(c3, c4, 3, 2, 1), CSPLayer(c4, b3, True))
        self.stage4 = nn.Sequential(ConvModule(c4, c5, 3, 2, 1), SPPBottleneck(c5), CSPLayer(c5, b4, False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))


class ScaleNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.scale = dim**-0.5
        self.eps = eps
        self.g = nn.Parameter(torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = torch.norm(x, dim=-1, keepdim=True) * self.scale
        return x / n.clamp(min=self.eps) * self.g


class Scale(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class GAU(nn.Module):
    def __init__(self, d: int = 256, e: int = 512, qk: int = 128):
        super().__init__()
        self.e, self.qk = e, qk
        self.ln = ScaleNorm(d)
        self.uv = nn.Linear(d, 2 * e + qk, bias=False)
        self.o = nn.Linear(e, d, bias=False)
        self.gamma = nn.Parameter(torch.ones(2, qk))
        self.beta = nn.Parameter(torch.zeros(2, qk))
        self.res_scale = Scale(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v, b = F.silu(self.uv(self.ln(x))).split([self.e, self.e, self.qk], -1)
        q, k = b * self.gamma[0] + self.beta[0], b * self.gamma[1] + self.beta[1]
        a = F.relu(torch.einsum("bid,bjd->bij", q, k) / math.sqrt(self.qk)) ** 2 / x.size(1)
        return self.o(u * torch.einsum("bij,bjd->bid", a, v)) + self.res_scale(x)


class Head3D(nn.Module):
    def __init__(self, in_ch: int = 1024):
        super().__init__()
        self.final_layer = nn.Conv2d(in_ch, K, 7, padding=3)
        self.mlp = nn.Sequential(ScaleNorm(64), nn.Linear(64, 256, bias=False))
        self.gau = GAU()
        self.cls_x = nn.Linear(256, BINS, bias=False)
        self.cls_y = nn.Linear(256, BINS, bias=False)
        self.cls_z = nn.Linear(256, BINS, bias=False)
        self.gau3d = GAU()
        self.pos_enc = nn.Linear(3, 256)
        self.reg3d = nn.Sequential(
            nn.LayerNorm(256),
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Linear(256, 3),
        )
        self.register_buffer("bins_xy", torch.linspace(-1.0, 1.0, BINS), persistent=False)
        self.register_buffer("bins_z", torch.linspace(Z_MIN, Z_MAX, BINS), persistent=False)

    def forward(self, f: torch.Tensor):
        x = self.gau(self.mlp(self.final_layer(f).flatten(2)))  # (B, 21, 256)
        sx = self.cls_x(x)
        sy = self.cls_y(x)
        sz = self.cls_z(x)
        px = (F.softmax(sx.float() * 10.0, dim=-1) * self.bins_xy).sum(-1)
        py = (F.softmax(sy.float() * 10.0, dim=-1) * self.bins_xy).sum(-1)
        pz = (F.softmax(sz.float() * 10.0, dim=-1) * self.bins_z).sum(-1)
        pos = torch.stack([px, py, pz * 4.0], dim=-1).to(x.dtype)
        h = self.gau3d(x + self.pos_enc(pos))
        j3 = self.reg3d(h).float()
        j3 = j3 - j3[:, :1, :]
        return sx, sy, sz, j3


def decode_2d(sx: torch.Tensor, sy: torch.Tensor, beta: float = 10.0, soft: bool = True, rad: int = 8):
    """Decode SimCC x/y logits -> (kp2d in [0, 256], confidence) using local soft-argmax."""
    px, ix = sx.float().max(-1)
    py, iy = sy.float().max(-1)
    conf = torch.minimum(px, py)
    if not soft:
        return torch.stack([ix, iy], -1).float() / (BINS / SIZE), conf
    offs = torch.arange(-rad, rad + 1, device=sx.device, dtype=torch.long)

    def _loc(s, idx):
        b = (idx.unsqueeze(-1) + offs).clamp(0, BINS - 1)
        vals = torch.gather(s.float(), -1, b)
        gap = (vals.max(-1, keepdim=True).values - s.float().median(-1, keepdim=True).values).clamp(min=0.15)
        b_eff = (12.0 / gap).clamp(min=beta, max=80.0)
        w = F.softmax(vals * b_eff, dim=-1)
        return (w * b.float()).sum(-1) / (BINS / SIZE)

    return torch.stack([_loc(sx, ix), _loc(sy, iy)], -1), conf


def ray_rot(u_c: float, v_c: float, K_mat: np.ndarray) -> np.ndarray:
    """Minimal 3x3 rotation R_ray mapping viewing ray of pixel (u_c, v_c) to [0, 0, 1]."""
    r = np.array(
        [(u_c - K_mat[0, 2]) / K_mat[0, 0], (v_c - K_mat[1, 2]) / K_mat[1, 1], 1.0],
        dtype=np.float64,
    )
    r /= np.linalg.norm(r)
    axis = np.array([r[1], -r[0], 0.0], dtype=np.float64)
    s = float(np.linalg.norm(axis))
    c = float(r[2])
    if s < 1e-8:
        return np.eye(3, dtype=np.float64)
    kx, ky, kz = axis / s
    Km = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + s * Km + (1.0 - c) * (Km @ Km)


def solve_root(uv: np.ndarray, j3d_rel: np.ndarray, K_mat: np.ndarray, conf: np.ndarray | None = None, iters: int = 2) -> np.ndarray:
    """Weighted IRLS least-squares camera-frame root translation t (3,) minimizing perspective error."""
    fx, fy, cx, cy = float(K_mat[0, 0]), float(K_mat[1, 1]), float(K_mat[0, 2]), float(K_mat[1, 2])
    xn = (uv[:, 0] - cx) / fx
    yn = (uv[:, 1] - cy) / fy
    X, Y, Z = j3d_rel[:, 0], j3d_rel[:, 1], j3d_rel[:, 2]
    w = np.ones(len(uv), dtype=np.float64) if conf is None else np.clip(np.asarray(conf, np.float64), 0.05, None)
    A = np.zeros((2 * len(uv), 3), dtype=np.float64)
    b = np.zeros(2 * len(uv), dtype=np.float64)
    A[0::2, 0] = 1.0
    A[0::2, 2] = -xn
    b[0::2] = xn * Z - X
    A[1::2, 1] = 1.0
    A[1::2, 2] = -yn
    b[1::2] = yn * Z - Y
    t = np.array([0.0, 0.0, 0.5], dtype=np.float64)
    eye3 = np.diag([1e-6, 1e-6, 1e-6])
    for _ in range(iters):
        ww = np.repeat(w, 2)
        Aw = A * ww[:, None]
        H = Aw.T @ A + eye3
        g = Aw.T @ b
        t = np.linalg.solve(H, g)
        t[2] = max(t[2], 0.08)
        P = j3d_rel + t[None, :]
        z = np.clip(P[:, 2], 0.05, None)
        ru = fx * P[:, 0] / z + cx - uv[:, 0]
        rv = fy * P[:, 1] / z + cy - uv[:, 1]
        err = np.hypot(ru, rv)
        base_w = np.ones_like(err) if conf is None else np.clip(np.asarray(conf, np.float64), 0.05, None)
        w = base_w / np.maximum(1.0, err / 8.0)
    return t.astype(np.float32)


def fuse_conv_bn(module: nn.Module) -> nn.Module:
    """Fold Conv2d + BatchNorm2d weights in-place for eval inference."""
    module.eval()
    for m in module.modules():
        if (
            hasattr(m, "conv")
            and hasattr(m, "bn")
            and isinstance(m.conv, nn.Conv2d)
            and isinstance(m.bn, nn.BatchNorm2d)
        ):
            conv, bn = m.conv, m.bn
            w = conv.weight.data
            b = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
            invstd = torch.rsqrt(bn.running_var + bn.eps)
            scale = bn.weight.data * invstd
            conv.weight.data = w * scale.view(-1, 1, 1, 1)
            new_b = (b - bn.running_mean) * scale + bn.bias.data
            if conv.bias is None:
                conv.bias = nn.Parameter(new_b)
            else:
                conv.bias.data = new_b
            m.bn = nn.Identity()
    return module
