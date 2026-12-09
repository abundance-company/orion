"""Orion 32M Stereo-FTL + Temporal ConvRNN + SimCC 2D/3D hand joint model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rtmpose3d import ARCH_CFGS, MEAN, STD, CSPNeXt, Head3D


def apply_ftl(xf: torch.Tensor, feat: torch.Tensor, nc_ftl: int) -> torch.Tensor:
    """Apply 4x4 affine/rigid transform xf (B, 4, 4) to the first nc_ftl (3-channel grouped) latent coords."""
    if nc_ftl <= 0:
        return feat
    B, C, H, W = feat.shape
    f_geo = feat[:, :nc_ftl].float().reshape(B, 3, -1)
    R = xf[:, :3, :3].float()
    t = xf[:, :3, 3:4].float()
    f_geo = (torch.bmm(R, f_geo) + t).reshape(B, nc_ftl, H, W).to(feat.dtype)
    if nc_ftl < C:
        return torch.cat([f_geo, feat[:, nc_ftl:]], dim=1)
    return f_geo


def make_crop_to_cam_xf(f_crop: torch.Tensor, R_ray: torch.Tensor, f_canon: float = 200.0) -> torch.Tensor:
    """Build 4x4 transform mapping canonical-focal virtual crop 3D features into camera metric axes."""
    B = f_crop.shape[0]
    dev = f_crop.device
    S = torch.eye(3, device=dev, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    S[:, 2, 2] = (f_crop.float() / f_canon).clamp(0.2, 8.0)
    M = torch.bmm(R_ray.float().transpose(1, 2), S)
    xf = torch.eye(4, device=dev, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    xf[:, :3, :3] = M
    return xf


def make_stereo_shift_xf(off_x: torch.Tensor) -> torch.Tensor:
    """Build 4x4 pure X-translation matrix shifting points by +off_x metres along X."""
    B = off_x.shape[0]
    xf = torch.eye(4, device=off_x.device, dtype=torch.float32).unsqueeze(0).repeat(B, 1, 1)
    xf[:, 0, 3] = off_x.float()
    return xf


class StereoFTLFusion(nn.Module):
    """Calibrated Stereo Feature Transform Layer fusion block."""

    def __init__(self, in_ch: int = 1024, ftl_ch: int = 384, nc_ftl: int = 288):
        super().__init__()
        assert nc_ftl % 3 == 0 and nc_ftl <= ftl_ch
        self.ftl_ch = ftl_ch
        self.nc_ftl = nc_ftl
        self.to_ftl = nn.Sequential(
            nn.Conv2d(in_ch, ftl_ch, 1, bias=False),
            nn.GroupNorm(16, ftl_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ftl_ch, ftl_ch, 1),
        )
        self.single_ref = nn.Sequential(
            nn.Conv2d(ftl_ch, ftl_ch, 1, bias=False),
            nn.GroupNorm(16, ftl_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ftl_ch, in_ch, 1),
        )
        self.stereo_fuse = nn.Sequential(
            nn.Conv2d(ftl_ch * 2, ftl_ch, 1, bias=False),
            nn.GroupNorm(16, ftl_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ftl_ch, ftl_ch, 3, padding=1, bias=False),
            nn.GroupNorm(16, ftl_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(ftl_ch, in_ch, 1),
        )

    def forward_single(self, feat: torch.Tensor, f_crop: torch.Tensor, R_ray: torch.Tensor) -> torch.Tensor:
        z = self.to_ftl(feat)
        xf = make_crop_to_cam_xf(f_crop, R_ray)
        z_cam = apply_ftl(xf, z, self.nc_ftl)
        return feat + self.single_ref(z_cam)

    def forward_stereo(
        self,
        feat_L: torch.Tensor,
        feat_R: torch.Tensor,
        f_crop_L: torch.Tensor,
        R_ray_L: torch.Tensor,
        f_crop_R: torch.Tensor,
        R_ray_R: torch.Tensor,
        off_L_from_R: torch.Tensor | None = None,
        T_L_from_R: torch.Tensor | None = None,
        T_R_from_L: torch.Tensor | None = None,
    ):
        zL = self.to_ftl(feat_L)
        zR = self.to_ftl(feat_R)
        xf_L = make_crop_to_cam_xf(f_crop_L, R_ray_L)
        xf_R = make_crop_to_cam_xf(f_crop_R, R_ray_R)

        zL_in_L = apply_ftl(xf_L, zL, self.nc_ftl)
        zR_in_R = apply_ftl(xf_R, zR, self.nc_ftl)

        if T_L_from_R is None:
            T_L_from_R = make_stereo_shift_xf(off_L_from_R)
            T_R_from_L = make_stereo_shift_xf(-off_L_from_R)
        elif T_R_from_L is None:
            R_t = T_L_from_R[:, :3, :3].transpose(1, 2)
            t_v = T_L_from_R[:, :3, 3:4]
            T_R_from_L = (
                torch.eye(4, device=T_L_from_R.device, dtype=T_L_from_R.dtype)
                .unsqueeze(0)
                .repeat(T_L_from_R.shape[0], 1, 1)
            )
            T_R_from_L[:, :3, :3] = R_t
            T_R_from_L[:, :3, 3:4] = -torch.bmm(R_t, t_v)

        zR_in_L = apply_ftl(T_L_from_R, zR_in_R, self.nc_ftl)
        zL_in_R = apply_ftl(T_R_from_L, zL_in_L, self.nc_ftl)

        out_L = feat_L + self.single_ref(zL_in_L) + self.stereo_fuse(torch.cat([zL_in_L, zR_in_L], dim=1))
        out_R = feat_R + self.single_ref(zR_in_R) + self.stereo_fuse(torch.cat([zR_in_R, zL_in_R], dim=1))
        return out_L, out_R


class TemporalFTLConvRNN(nn.Module):
    """Spatial temporal ConvRNN state carried per hand across frames."""

    def __init__(self, in_ch: int = 1024, mem_ch: int = 128, nc_ftl_mem: int = 96):
        super().__init__()
        assert nc_ftl_mem % 3 == 0 and nc_ftl_mem <= mem_ch
        self.mem_ch = mem_ch
        self.nc_ftl_mem = nc_ftl_mem
        self.in_proj = nn.Conv2d(in_ch, mem_ch, 1)
        self.rnn = nn.Sequential(
            nn.Conv2d(mem_ch * 2, mem_ch * 2, 1, bias=False),
            nn.GroupNorm(16, mem_ch * 2),
            nn.SiLU(inplace=True),
            nn.Conv2d(mem_ch * 2, mem_ch * 2, 1),
        )
        self.out_proj = nn.Conv2d(mem_ch, in_ch, 1)

    def forward(
        self,
        feat: torch.Tensor,
        prev_mem: torch.Tensor | None = None,
        use_mem: torch.Tensor | None = None,
        T_cur_from_prev: torch.Tensor | None = None,
    ):
        B, _, H, W = feat.shape
        cur = self.in_proj(feat)
        if prev_mem is None:
            mem_in = torch.zeros(B, self.mem_ch, H, W, device=feat.device, dtype=feat.dtype)
        else:
            mem_in = prev_mem
            if T_cur_from_prev is not None:
                mem_in = apply_ftl(T_cur_from_prev, mem_in, self.nc_ftl_mem)
            if use_mem is not None:
                mem_in = mem_in * use_mem.to(feat.dtype).view(B, 1, 1, 1)
        y = self.rnn(torch.cat([mem_in, cur], dim=1))
        next_mem, delta_m = y[:, : self.mem_ch], y[:, self.mem_ch :]
        if prev_mem is None:
            return feat, next_mem
        if use_mem is not None:
            delta_m = delta_m * use_mem.to(feat.dtype).view(B, 1, 1, 1)
        return feat + self.out_proj(delta_m), next_mem


class StereoFTL3D(nn.Module):
    """Orion 32M Stereo-FTL + Temporal-FTL 2D+3D Hand Model."""

    def __init__(self, backbone_type: str = "cspnext_l"):
        super().__init__()
        if backbone_type != "cspnext_l":
            raise ValueError(f"Unsupported backbone_type: {backbone_type}")
        self.backbone_type = backbone_type
        self.input_size = 256
        in_ch = ARCH_CFGS["l"]["ch"][-1]
        self.backbone = CSPNeXt(arch="l")
        self.ftl = StereoFTLFusion(in_ch=in_ch, ftl_ch=384, nc_ftl=288)
        self.temporal = TemporalFTLConvRNN(in_ch=in_ch, mem_ch=128, nc_ftl_mem=96)
        self.head = Head3D(in_ch=in_ch)
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def extract_features(self, rgb: torch.Tensor) -> torch.Tensor:
        if rgb.shape[-1] != self.input_size:
            rgb = F.interpolate(rgb, size=(self.input_size, self.input_size), mode="bilinear", align_corners=False)
        return self.backbone((rgb - self.mean) / self.std)

    def forward_single(
        self,
        rgb: torch.Tensor,
        f_crop: torch.Tensor,
        R_ray: torch.Tensor,
        prev_mem: torch.Tensor | None = None,
        use_mem: torch.Tensor | None = None,
        T_cur_from_prev: torch.Tensor | None = None,
    ):
        f = self.extract_features(rgb)
        f = self.ftl.forward_single(f, f_crop, R_ray)
        f, next_mem = self.temporal(f, prev_mem=prev_mem, use_mem=use_mem, T_cur_from_prev=T_cur_from_prev)
        return self.head(f), next_mem

    def forward_stereo(
        self,
        rgb_L: torch.Tensor,
        rgb_R: torch.Tensor,
        f_crop_L: torch.Tensor,
        R_ray_L: torch.Tensor,
        f_crop_R: torch.Tensor,
        R_ray_R: torch.Tensor,
        off_L_from_R: torch.Tensor | None = None,
        prev_mem_L: torch.Tensor | None = None,
        prev_mem_R: torch.Tensor | None = None,
        use_mem: torch.Tensor | None = None,
        T_cur_from_prev: torch.Tensor | None = None,
        T_L_from_R: torch.Tensor | None = None,
        T_R_from_L: torch.Tensor | None = None,
    ):
        B = rgb_L.shape[0]
        fLR = self.extract_features(torch.cat([rgb_L, rgb_R], dim=0))
        fL, fR = fLR[:B], fLR[B:]
        fL, fR = self.ftl.forward_stereo(
            fL,
            fR,
            f_crop_L,
            R_ray_L,
            f_crop_R,
            R_ray_R,
            off_L_from_R=off_L_from_R,
            T_L_from_R=T_L_from_R,
            T_R_from_L=T_R_from_L,
        )
        fL, mem_L = self.temporal(fL, prev_mem=prev_mem_L, use_mem=use_mem, T_cur_from_prev=T_cur_from_prev)
        fR, mem_R = self.temporal(fR, prev_mem=prev_mem_R, use_mem=use_mem, T_cur_from_prev=T_cur_from_prev)
        oLR = self.head(torch.cat([fL, fR], dim=0))
        oL = tuple(t[:B] for t in oLR)
        oR = tuple(t[B:] for t in oLR)
        return oL, oR, mem_L, mem_R
