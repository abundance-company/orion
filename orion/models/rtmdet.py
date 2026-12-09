"""Standalone pure-PyTorch RTMDet-s (8.9M) & RTMDet-tiny (4.9M) hand detector (Apache-2.0).

Zero mmcv, mmdet, or ultralytics dependencies.
"""

from __future__ import annotations

import copy
import math
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import batched_nms


class ConvModule(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        k: int = 3,
        s: int = 1,
        p: int | None = None,
        groups: int = 1,
        act: bool = True,
        shared_conv: nn.Conv2d | None = None,
    ):
        super().__init__()
        if p is None:
            p = k // 2
        if shared_conv is not None:
            self.conv = shared_conv
        else:
            self.conv = nn.Conv2d(in_ch, out_ch, k, s, p, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_ch, eps=1e-5, momentum=0.03)
        self.act = nn.SiLU(inplace=True) if act else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class DepthwiseSeparableConvModule(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 5, s: int = 1):
        super().__init__()
        self.depthwise_conv = ConvModule(in_ch, in_ch, k=k, s=s, p=k // 2, groups=in_ch)
        self.pointwise_conv = ConvModule(in_ch, out_ch, k=1, s=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise_conv(self.depthwise_conv(x))


class ChannelAttention(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.global_avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Conv2d(channels, channels, 1, 1, 0, bias=True)
        self.act = nn.Hardsigmoid(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.act(self.fc(self.global_avgpool(x)))


class CSPNeXtBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, add_identity: bool = True, k: int = 5):
        super().__init__()
        self.conv1 = ConvModule(in_ch, out_ch, k=3, s=1, p=1)
        self.conv2 = DepthwiseSeparableConvModule(out_ch, out_ch, k=k, s=1)
        self.add_identity = add_identity and (in_ch == out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv2(self.conv1(x))
        return x + out if self.add_identity else out


class CSPLayer(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        num_blocks: int = 1,
        add_identity: bool = True,
        channel_attention: bool = True,
    ):
        super().__init__()
        mid_ch = out_ch // 2
        self.main_conv = ConvModule(in_ch, mid_ch, k=1, s=1, p=0)
        self.short_conv = ConvModule(in_ch, mid_ch, k=1, s=1, p=0)
        self.final_conv = ConvModule(2 * mid_ch, out_ch, k=1, s=1, p=0)
        self.blocks = nn.Sequential(
            *[CSPNeXtBlock(mid_ch, mid_ch, add_identity=add_identity) for _ in range(num_blocks)]
        )
        self.attention = ChannelAttention(2 * mid_ch) if channel_attention else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_short = self.short_conv(x)
        x_main = self.blocks(self.main_conv(x))
        x_final = torch.cat((x_main, x_short), dim=1)
        if self.attention is not None:
            x_final = self.attention(x_final)
        return self.final_conv(x_final)


class SPPBottleneck(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_sizes=(5, 9, 13)):
        super().__init__()
        mid_ch = in_ch // 2
        self.conv1 = ConvModule(in_ch, mid_ch, k=1, s=1, p=0)
        self.poolings = nn.ModuleList(
            [nn.MaxPool2d(kernel_size=ks, stride=1, padding=ks // 2) for ks in kernel_sizes]
        )
        self.conv2 = ConvModule(mid_ch * (len(kernel_sizes) + 1), out_ch, k=1, s=1, p=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        return self.conv2(torch.cat([x] + [p(x) for p in self.poolings], dim=1))


class CSPNeXt(nn.Module):
    def __init__(self, arch: str = "s"):
        super().__init__()
        if arch == "s":
            chs = [32, 64, 128, 256, 512]
            blks = [1, 2, 2, 1]
        elif arch == "tiny":
            chs = [24, 48, 96, 192, 384]
            blks = [1, 1, 1, 1]
        else:
            raise ValueError(f"Unknown RTMDet arch: {arch}")

        c0, c1, c2, c3, c4 = chs
        self.stem = nn.Sequential(
            ConvModule(3, c0 // 2, k=3, s=2, p=1),
            ConvModule(c0 // 2, c0 // 2, k=3, s=1, p=1),
            ConvModule(c0 // 2, c0, k=3, s=1, p=1),
        )
        self.stage1 = nn.Sequential(
            ConvModule(c0, c1, k=3, s=2, p=1),
            CSPLayer(c1, c1, num_blocks=blks[0], add_identity=True, channel_attention=True),
        )
        self.stage2 = nn.Sequential(
            ConvModule(c1, c2, k=3, s=2, p=1),
            CSPLayer(c2, c2, num_blocks=blks[1], add_identity=True, channel_attention=True),
        )
        self.stage3 = nn.Sequential(
            ConvModule(c2, c3, k=3, s=2, p=1),
            CSPLayer(c3, c3, num_blocks=blks[2], add_identity=True, channel_attention=True),
        )
        self.stage4 = nn.Sequential(
            ConvModule(c3, c4, k=3, s=2, p=1),
            SPPBottleneck(c4, c4, kernel_sizes=(5, 9, 13)),
            CSPLayer(c4, c4, num_blocks=blks[3], add_identity=False, channel_attention=True),
        )
        self.out_channels = [c2, c3, c4]

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)
        p4 = self.stage3(p3)
        p5 = self.stage4(p4)
        return p3, p4, p5


class CSPNeXtPAFPN(nn.Module):
    def __init__(self, in_channels: List[int], out_channels: int):
        super().__init__()
        c3, c4, c5 = in_channels
        self.reduce_layers = nn.ModuleList([
            ConvModule(c5, c4, k=1, s=1, p=0),
            ConvModule(c4, c3, k=1, s=1, p=0),
        ])
        self.top_down_blocks = nn.ModuleList([
            CSPLayer(c4 * 2, c4, num_blocks=1, add_identity=False, channel_attention=False),
            CSPLayer(c3 * 2, c3, num_blocks=1, add_identity=False, channel_attention=False),
        ])
        self.downsamples = nn.ModuleList([
            ConvModule(c3, c3, k=3, s=2, p=1),
            ConvModule(c4, c4, k=3, s=2, p=1),
        ])
        self.bottom_up_blocks = nn.ModuleList([
            CSPLayer(c3 * 2, c4, num_blocks=1, add_identity=False, channel_attention=False),
            CSPLayer(c4 * 2, c5, num_blocks=1, add_identity=False, channel_attention=False),
        ])
        self.out_convs = nn.ModuleList([
            ConvModule(c3, out_channels, k=3, s=1, p=1),
            ConvModule(c4, out_channels, k=3, s=1, p=1),
            ConvModule(c5, out_channels, k=3, s=1, p=1),
        ])

    def forward(self, feats: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        p3, p4, p5 = feats
        r0 = self.reduce_layers[0](p5)
        up0 = F.interpolate(r0, size=p4.shape[-2:], mode="nearest")
        td0 = self.top_down_blocks[0](torch.cat([up0, p4], dim=1))

        r1 = self.reduce_layers[1](td0)
        up1 = F.interpolate(r1, size=p3.shape[-2:], mode="nearest")
        td1 = self.top_down_blocks[1](torch.cat([up1, p3], dim=1))

        d0 = self.downsamples[0](td1)
        bu0 = self.bottom_up_blocks[0](torch.cat([d0, r1], dim=1))

        d1 = self.downsamples[1](bu0)
        bu1 = self.bottom_up_blocks[1](torch.cat([d1, r0], dim=1))

        return (
            self.out_convs[0](td1),
            self.out_convs[1](bu0),
            self.out_convs[2](bu1),
        )


class RTMDetSepBNHead(nn.Module):
    def __init__(self, in_ch: int, feat_ch: int, num_classes: int = 2, num_levels: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.strides = (8, 16, 32)
        self.cls_convs = nn.ModuleList()
        self.reg_convs = nn.ModuleList()
        self.rtm_cls = nn.ModuleList()
        self.rtm_reg = nn.ModuleList()

        for lvl in range(num_levels):
            c_list = nn.ModuleList()
            r_list = nn.ModuleList()
            for i in range(2):
                ic = in_ch if i == 0 else feat_ch
                shared_c = self.cls_convs[0][i].conv if lvl > 0 else None
                shared_r = self.reg_convs[0][i].conv if lvl > 0 else None
                c_list.append(ConvModule(ic, feat_ch, k=3, s=1, p=1, shared_conv=shared_c))
                r_list.append(ConvModule(ic, feat_ch, k=3, s=1, p=1, shared_conv=shared_r))
            self.cls_convs.append(c_list)
            self.reg_convs.append(r_list)
            self.rtm_cls.append(nn.Conv2d(feat_ch, num_classes, 1))
            self.rtm_reg.append(nn.Conv2d(feat_ch, 4, 1))

        self._init_head_bias()

    def _init_head_bias(self):
        prior_prob = 0.01
        bias_init = float(-math.log((1.0 - prior_prob) / prior_prob))
        for m in self.rtm_cls:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, bias_init)
        for m in self.rtm_reg:
            nn.init.normal_(m.weight, std=0.01)
            nn.init.constant_(m.bias, 0.0)

    def forward(self, feats: Tuple[torch.Tensor, ...]):
        cls_scores, bbox_preds = [], []
        for lvl, (x, s) in enumerate(zip(feats, self.strides)):
            cf = x
            rf = x
            for c_conv in self.cls_convs[lvl]:
                cf = c_conv(cf)
            for r_conv in self.reg_convs[lvl]:
                rf = r_conv(rf)
            cls_scores.append(self.rtm_cls[lvl](cf))
            bbox_preds.append(F.relu(self.rtm_reg[lvl](rf)) * float(s))
        return cls_scores, bbox_preds


class RTMDet(nn.Module):
    """Wearer hand detector (classes: 0 = left_hand, 1 = right_hand)."""

    BGR_MEAN = (103.53, 116.28, 123.675)
    BGR_STD = (57.375, 57.12, 58.395)

    def __init__(self, arch: str = "s", num_classes: int = 2):
        super().__init__()
        self.arch = arch
        self.num_classes = num_classes
        feat_ch = 128 if arch == "s" else 96
        self.backbone = CSPNeXt(arch=arch)
        self.neck = CSPNeXtPAFPN(self.backbone.out_channels, feat_ch)
        self.bbox_head = RTMDetSepBNHead(feat_ch, feat_ch, num_classes=num_classes)

    def forward(self, x: torch.Tensor):
        feats = self.neck(self.backbone(x))
        return self.bbox_head(feats)

    @staticmethod
    def get_priors(cls_scores: List[torch.Tensor], strides=(8, 16, 32)):
        pts_list = []
        device = cls_scores[0].device
        dtype = cls_scores[0].dtype
        for cs, s in zip(cls_scores, strides):
            _, _, h, w = cs.shape
            ys = torch.arange(h, device=device, dtype=dtype) * s
            xs = torch.arange(w, device=device, dtype=dtype) * s
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            pts_list.append(torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1))
        return torch.cat(pts_list, dim=0)

    @torch.no_grad()
    def predict(
        self,
        x: torch.Tensor,
        conf_thresh: float = 0.30,
        iou_thresh: float = 0.50,
        max_det: int = 100,
    ):
        """Run inference on normalized BGR tensor [B, 3, H, W]; returns list of (boxes_xyxy, scores, labels)."""
        cls_scores, bbox_preds = self.forward(x)
        B = x.shape[0]
        pts = self.get_priors(cls_scores, self.bbox_head.strides)
        cls_flat = torch.cat(
            [c.permute(0, 2, 3, 1).reshape(B, -1, self.num_classes) for c in cls_scores], dim=1
        ).float().sigmoid()
        reg_flat = torch.cat(
            [r.permute(0, 2, 3, 1).reshape(B, -1, 4) for r in bbox_preds], dim=1
        ).float()

        x1 = pts[None, :, 0] - reg_flat[:, :, 0]
        y1 = pts[None, :, 1] - reg_flat[:, :, 1]
        x2 = pts[None, :, 0] + reg_flat[:, :, 2]
        y2 = pts[None, :, 1] + reg_flat[:, :, 3]
        boxes_all = torch.stack([x1, y1, x2, y2], dim=-1)

        results = []
        for b in range(B):
            scores_b, labels_b = cls_flat[b].max(dim=-1)
            keep = scores_b >= conf_thresh
            if not keep.any():
                results.append((
                    torch.zeros((0, 4), device=x.device),
                    torch.zeros((0,), device=x.device),
                    torch.zeros((0,), dtype=torch.long, device=x.device),
                ))
                continue
            bx = boxes_all[b, keep]
            sc = scores_b[keep]
            lb = labels_b[keep]
            if sc.numel() > 1000:
                topk = sc.topk(1000).indices
                bx, sc, lb = bx[topk], sc[topk], lb[topk]
            idx = batched_nms(bx, sc, lb, iou_thresh)[:max_det]
            results.append((bx[idx], sc[idx], lb[idx]))
        return results


def fuse_rtmdet_conv_bn(module: nn.Module) -> nn.Module:
    """Safely fold Conv2d + BatchNorm2d in RTMDet (cloning shared head convs before folding)."""
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    module.eval()
    for _, child in list(module.named_children()):
        if (
            hasattr(child, "conv")
            and hasattr(child, "bn")
            and isinstance(child.conv, nn.Conv2d)
            and isinstance(child.bn, nn.BatchNorm2d)
        ):
            child.conv = fuse_conv_bn_eval(copy.deepcopy(child.conv), child.bn)
            child.bn = nn.Identity()
        else:
            fuse_rtmdet_conv_bn(child)
    return module
