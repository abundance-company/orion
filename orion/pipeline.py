"""End-to-end Orion-S stereo 3D hand tracking pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from orion.constants import (
    BOX_EXPAND_DX,
    BOX_EXPAND_DY,
    BOX_EXPAND_SH,
    BOX_EXPAND_SW,
    DEFAULT_HF_REPO,
    FINGER_COLORS_BGR,
    HAND_EDGES,
    VARIANT_CONFIGS,
)
from orion.fitter import FitterConfig, fit_stereo_sequence
from orion.geometry import joint_frames, mat_to_quat, one_euro_smooth_episode, project
from orion.models.rtmdet import RTMDet, fuse_rtmdet_conv_bn
from orion.models.rtmpose3d import decode_2d, fuse_conv_bn, ray_rot, solve_root
from orion.models.stereo_ftl import StereoFTL3D


@dataclass
class OrionConfig:
    """Inference and stereo tracking configuration for Orion."""

    variant: str = "orion-s"
    det_conf: float = 0.05
    det_iou: float = 0.50
    batch_size: int = 16
    context: float = 1.25
    max_mem_gap: int = 30
    smooth: bool = True
    smooth_min_cutoff: float = 1.5
    smooth_beta: float = 20.0
    smooth_jump_m: float = 0.05
    fitter: FitterConfig = field(default_factory=FitterConfig)


@dataclass
class TrackResult:
    """Tracked stereo 3D hand pose outputs for a video clip `(N frames)`."""

    joints_3d: np.ndarray  # (N, 2, 21, 3) float32 in left-camera meters [side 0=L, 1=R]
    quat: np.ndarray  # (N, 2, 21, 4) float32 [x, y, z, w]
    joints_2d_left: np.ndarray  # (N, 2, 21, 2) float32 projected into left camera pixels
    joints_2d_right: np.ndarray  # (N, 2, 21, 2) float32 projected into right camera pixels
    conf: np.ndarray  # (N, 2) float32 detector confidence
    valid: np.ndarray  # (N, 2) bool
    stereo: np.ndarray  # (N, 2) bool
    filled: np.ndarray  # (N, 2) bool
    reproj_px: np.ndarray  # (N, 2, 2) float32
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "joints_3d": self.joints_3d,
            "quat": self.quat,
            "joints_2d_left": self.joints_2d_left,
            "joints_2d_right": self.joints_2d_right,
            "conf": self.conf,
            "valid": self.valid,
            "stereo": self.stereo,
            "filled": self.filled,
            "reproj_px": self.reproj_px,
            "stats": self.stats,
        }

    def save_npz(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_path,
            joints_3d=self.joints_3d,
            quat=self.quat,
            joints_2d_left=self.joints_2d_left,
            joints_2d_right=self.joints_2d_right,
            conf=self.conf,
            valid=self.valid,
            stereo=self.stereo,
            filled=self.filled,
            reproj_px=self.reproj_px,
            stats_json=json.dumps(self.stats),
        )
        return out_path


def _pick_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _resolve_weight_file(filename: str, repo_or_dir: str | Path) -> Path:
    """Resolve weight file from explicit dir, `ORION_WEIGHTS_DIR`, `./weights`, the repo root, or Hugging Face."""
    cand_dirs: list[Path] = []
    if repo_or_dir is not None:
        p = Path(repo_or_dir)
        if p.is_dir():
            cand_dirs.append(p)
    env_dir = os.environ.get("ORION_WEIGHTS_DIR")
    if env_dir:
        cand_dirs.append(Path(env_dir))
    cand_dirs.append(Path.cwd() / "weights")
    cand_dirs.append(Path(__file__).resolve().parent.parent / "weights")
    # A clone of the Hugging Face repo keeps the weight files beside the package, at its root.
    cand_dirs.append(Path(__file__).resolve().parent.parent)

    for d in cand_dirs:
        f = d / filename
        if f.is_file():
            return f

    from huggingface_hub import hf_hub_download

    downloaded = hf_hub_download(repo_id=str(repo_or_dir), filename=filename)
    return Path(downloaded)


def _expand_tight_to_v5(
    box: np.ndarray,
    context: float = 1.25,
) -> tuple[float, float, float]:
    """Convert tight RTMDet `[x1, y1, x2, y2]` box to square StereoFTL3D crop `(cx, cy, size)`."""
    x1, y1, x2, y2 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    w = max(2.0, x2 - x1)
    h = max(2.0, y2 - y1)
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w5 = w * BOX_EXPAND_SW
    h5 = h * BOX_EXPAND_SH
    cx5 = cx - BOX_EXPAND_DX * w5
    cy5 = cy - BOX_EXPAND_DY * h5
    crop_size = max(w5, h5) * context
    return cx5, cy5, max(16.0, crop_size)


def _crop_bgr_to_rgb_tensor(
    frame_bgr: np.ndarray,
    cx: float,
    cy: float,
    crop_size: float,
    is_right: bool,
    K: np.ndarray,
    out_size: int = 256,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, np.ndarray, float]:
    """Extract affine square crop matching `eval_stereo_ftl_fast` and return `(rgb_t, M_mir, K_eff, R_ray, f_crop)`."""
    H, W = frame_bgr.shape[:2]
    sc = float(out_size) / float(crop_size)
    cx_m = cx if is_right else (float(W) - 1.0 - cx)
    M_mir = np.array(
        [[sc, 0.0, out_size * 0.5 - sc * cx_m], [0.0, sc, out_size * 0.5 - sc * cy]],
        dtype=np.float32,
    )
    if is_right:
        M_warp = M_mir
    else:
        M_warp = np.array(
            [[-sc, 0.0, sc * (float(W) - 1.0) + M_mir[0, 2]], [0.0, sc, M_mir[1, 2]]],
            dtype=np.float32,
        )
    patch = cv2.warpAffine(
        frame_bgr,
        M_warp,
        (out_size, out_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    rgb = patch[:, :, ::-1].astype(np.float32)  # StereoFTL3D normalizes 0..255 RGB internally via MEAN/STD
    K_eff = K.astype(np.float64).copy()
    if not is_right:
        K_eff[0, 2] = (float(W) - 1.0) - K_eff[0, 2]
    R_ray = ray_rot(cx_m, cy, K_eff).astype(np.float32)
    f_crop = float(K_eff[0, 0] * sc)
    return torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), M_mir, K_eff, R_ray, f_crop


def _box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    return inter / max(1.0, area_a + area_b - inter)


def _fix_short_side_flips(
    dets_per_frame: list[list[dict[str, Any]]],
    max_gap: int = 2,
    iou_thr: float = 0.35,
) -> None:
    """Fix 1-2 frame handedness glitches when flanking frames match by box IoU and share side."""
    n = len(dets_per_frame)
    for f in range(1, n - 1):
        for det in dets_per_frame[f]:
            box = det["box"]
            cur_r = det["is_right"]
            prev_match = None
            next_match = None
            for d_prev in range(1, min(max_gap, f) + 1):
                for cand in dets_per_frame[f - d_prev]:
                    if _box_iou_xyxy(box, cand["box"]) >= iou_thr:
                        prev_match = cand["is_right"]
                        break
                if prev_match is not None:
                    break
            for d_next in range(1, min(max_gap, n - 1 - f) + 1):
                for cand in dets_per_frame[f + d_next]:
                    if _box_iou_xyxy(box, cand["box"]) >= iou_thr:
                        next_match = cand["is_right"]
                        break
                if next_match is not None:
                    break
            if prev_match is not None and next_match is not None and prev_match == next_match and prev_match != cur_r:
                det["is_right"] = prev_match


class OrionTracker:
    """Stereo 2D/3D hand detector + pose tracker (`Orion-S` 40.9M)."""

    def __init__(
        self,
        detector: RTMDet,
        pose_model: StereoFTL3D,
        variant: str = "orion-s",
        device: str | torch.device | None = None,
        config: OrionConfig | None = None,
    ) -> None:
        self.device = _pick_device(device)
        self.variant = variant
        self.var_cfg = VARIANT_CONFIGS[variant]
        self.config = config if config is not None else OrionConfig(variant=variant)

        self.detector = detector.to(self.device).eval()
        self.pose_model = pose_model.to(self.device).eval()

        mean = torch.tensor(RTMDet.BGR_MEAN, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        std = torch.tensor(RTMDet.BGR_STD, dtype=torch.float32, device=self.device).view(1, 3, 1, 1)
        self._det_mean = mean
        self._det_std = std

    @classmethod
    def from_pretrained(
        cls,
        repo_or_dir: str | Path = DEFAULT_HF_REPO,
        variant: str = "orion-s",
        device: str | torch.device | None = None,
        fuse_bn: bool = True,
        config: OrionConfig | None = None,
    ) -> "OrionTracker":
        """Load pretrained `RTMDet` + `StereoFTL3D` `.safetensors` weights cleanly."""
        if variant not in VARIANT_CONFIGS:
            raise ValueError(f"Unknown Orion variant '{variant}'. Expected one of {list(VARIANT_CONFIGS)}.")
        vcfg = VARIANT_CONFIGS[variant]

        det_path = _resolve_weight_file(str(vcfg["det_file"]), repo_or_dir)
        pose_path = _resolve_weight_file(str(vcfg["pose_file"]), repo_or_dir)

        detector = RTMDet(arch=str(vcfg["det_arch"]), num_classes=2)
        det_sd = load_file(str(det_path), device="cpu")
        detector.load_state_dict(det_sd, strict=True)
        if fuse_bn:
            fuse_rtmdet_conv_bn(detector)

        pose_model = StereoFTL3D(backbone_type="cspnext_l")
        pose_sd = load_file(str(pose_path), device="cpu")
        pose_model.load_state_dict(pose_sd, strict=True)
        if fuse_bn:
            fuse_conv_bn(pose_model)

        return cls(detector=detector, pose_model=pose_model, variant=variant, device=device, config=config)

    def _run_detector_eye(self, frames: list[np.ndarray]) -> list[list[dict[str, Any]]]:
        """Run batched RTMDet on one eye's BGR frames `(H, W, 3)` returning raw detections."""
        n = len(frames)
        if n == 0:
            return []
        H, W = frames[0].shape[:2]
        scale = min(640.0 / float(H), 640.0 / float(W))
        nh = int(round(H * scale))
        nw = int(round(W * scale))
        inv_scale = 1.0 / scale

        all_dets: list[list[dict[str, Any]]] = []
        bs = max(1, int(self.config.batch_size))

        with torch.inference_mode():
            for start in range(0, n, bs):
                chunk = frames[start : start + bs]
                batch_np = np.full((len(chunk), 640, 640, 3), 114, dtype=np.uint8)
                for i, im in enumerate(chunk):
                    if im.shape[0] != H or im.shape[1] != W:
                        im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LINEAR)
                    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
                    batch_np[i, :nh, :nw] = resized

                x = torch.from_numpy(batch_np).to(self.device).permute(0, 3, 1, 2).float()
                x = (x - self._det_mean) / self._det_std

                if self.device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        preds = self.detector.predict(
                            x,
                            conf_thresh=float(self.config.det_conf),
                            iou_thresh=float(self.config.det_iou),
                        )
                else:
                    preds = self.detector.predict(
                        x,
                        conf_thresh=float(self.config.det_conf),
                        iou_thresh=float(self.config.det_iou),
                    )

                for boxes_t, scores_t, labels_t in preds:
                    bx = (boxes_t.float().cpu().numpy() * inv_scale)
                    bx[:, [0, 2]] = np.clip(bx[:, [0, 2]], 0.0, float(W - 1))
                    bx[:, [1, 3]] = np.clip(bx[:, [1, 3]], 0.0, float(H - 1))
                    sc = scores_t.float().cpu().numpy()
                    lb = labels_t.long().cpu().numpy()
                    frame_list: list[dict[str, Any]] = []
                    for k in range(len(sc)):
                        x1, y1, x2, y2 = bx[k]
                        if (x2 - x1) < 8.0 or (y2 - y1) < 8.0:
                            continue
                        frame_list.append(
                            {
                                "box": bx[k].astype(np.float32),
                                "score": float(sc[k]),
                                "is_right": bool(int(lb[k]) == 1),
                            }
                        )
                    all_dets.append(frame_list)

        return all_dets

    def _gate_stereo_detections(
        self,
        raw_l: list[list[dict[str, Any]]],
        raw_r: list[list[dict[str, Any]]],
        K_l: np.ndarray,
        baseline: float,
        img_w: int,
        img_h: int,
    ) -> tuple[list[list[dict[str, Any]]], list[list[dict[str, Any]]]]:
        """Apply stereo epipolar boost + border/interior gating + 1-2 frame flip fix."""
        op_thr = float(self.var_cfg["op_thr"])
        pair_min = float(self.var_cfg["pair_min"])
        border_thr = float(self.var_cfg["border_thr"])
        interior_thr = float(self.var_cfg["interior_thr"])
        fx = float(K_l[0, 0])
        max_disp = fx * max(float(baseline), 0.02) / 0.10 + 16.0

        kept_l: list[list[dict[str, Any]]] = []
        kept_r: list[list[dict[str, Any]]] = []
        border_margin = 48.0

        for dl, dr in zip(raw_l, raw_r):
            paired_l: set[int] = set()
            paired_r: set[int] = set()
            cands: list[tuple[float, int, int]] = []

            for il, a in enumerate(dl):
                ba = a["box"]
                cxa = 0.5 * (float(ba[0]) + float(ba[2]))
                cya = 0.5 * (float(ba[1]) + float(ba[3]))
                ha = max(1.0, float(ba[3]) - float(ba[1]))
                for ir, b in enumerate(dr):
                    if min(a["score"], b["score"]) < pair_min:
                        continue
                    if max(a["score"], b["score"]) < op_thr:
                        continue
                    bb = b["box"]
                    cxb = 0.5 * (float(bb[0]) + float(bb[2]))
                    cyb = 0.5 * (float(bb[1]) + float(bb[3]))
                    hb = max(1.0, float(bb[3]) - float(bb[1]))

                    if abs(cya - cyb) > 36.0:
                        continue
                    disp = cxa - cxb
                    if not (-12.0 <= disp <= max_disp):
                        continue
                    hr = ha / hb
                    if not (0.55 <= hr <= 1.85):
                        continue
                    score_sum = a["score"] + b["score"] + (0.2 if a["is_right"] == b["is_right"] else 0.0)
                    cands.append((-score_sum, il, ir))

            cands.sort(key=lambda t: t[0])
            for _, il, ir in cands:
                if il in paired_l or ir in paired_r:
                    continue
                paired_l.add(il)
                paired_r.add(ir)

            def _keep_eye(dets: list[dict[str, Any]], paired_idx: set[int]) -> list[dict[str, Any]]:
                out: list[dict[str, Any]] = []
                for idx, d in enumerate(dets):
                    bx = d["box"]
                    cx = 0.5 * (float(bx[0]) + float(bx[2]))
                    cy = 0.5 * (float(bx[1]) + float(bx[3]))
                    near_border = (
                        cx < border_margin
                        or cx > (img_w - border_margin)
                        or cy < border_margin
                        or cy > (img_h - border_margin)
                    )
                    if idx in paired_idx:
                        if d["score"] >= pair_min:
                            out.append(dict(d))
                    else:
                        thr = border_thr if near_border else interior_thr
                        if d["score"] >= thr:
                            out.append(dict(d))
                return out

            kept_l.append(_keep_eye(dl, paired_l))
            kept_r.append(_keep_eye(dr, paired_r))

        _fix_short_side_flips(kept_l)
        _fix_short_side_flips(kept_r)
        return kept_l, kept_r

    def _infer_pose_crop(
        self,
        frame_bgr: np.ndarray,
        det: dict[str, Any],
        K: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, int]:
        """Prepare mirrored crop tensor and FTL camera intrinsics for a single hand box."""
        cx, cy, crop_sz = _expand_tight_to_v5(det["box"], context=self.config.context)
        is_right = bool(det["is_right"])
        rgb_t, M_mir, K_eff, R_ray, f_crop = _crop_bgr_to_rgb_tensor(
            frame_bgr, cx, cy, crop_sz, is_right=is_right, K=K, out_size=256
        )
        return (
            rgb_t,
            torch.tensor([f_crop], dtype=torch.float32),
            torch.from_numpy(R_ray).float(),
            M_mir,
            K_eff,
            frame_bgr.shape[1],
        )

    def _decode_pose_output(
        self,
        sx: torch.Tensor,
        sy: torch.Tensor,
        j3_out: torch.Tensor,
        R_ray: np.ndarray,
        M_mir: np.ndarray,
        K_eff: np.ndarray,
        img_w: int,
        is_right: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode SimCC 2D + ray-space 3D output back into original image pixels and camera-frame 3D."""
        kp2d_patch, conf2d = decode_2d(sx.float().cpu(), sy.float().cpu())
        uv_c = kp2d_patch[0].numpy()  # (21, 2) in [0, 256]
        cf = conf2d[0].numpy()  # (21,)

        sc_inv = 1.0 / float(M_mir[0, 0])
        uv_f = np.empty_like(uv_c)
        uv_f[:, 0] = (uv_c[:, 0] - float(M_mir[0, 2])) * sc_inv
        uv_f[:, 1] = (uv_c[:, 1] - float(M_mir[1, 2])) * sc_inv

        j3_rel_np = j3_out[0].float().cpu().numpy().astype(np.float64)
        j3_rel = j3_rel_np @ R_ray.astype(np.float64)
        t_root = solve_root(uv_f, j3_rel, K_eff, conf=cf)
        j3_cam = j3_rel + t_root[None, :]
        if not is_right:
            uv_f[:, 0] = (float(img_w) - 1.0) - uv_f[:, 0]
            j3_cam[:, 0] *= -1.0
        j3_cam = (j3_cam - j3_cam[:1] + j3_cam[:1]).astype(np.float32)
        return uv_f.astype(np.float32), j3_cam

    def infer_raw_clip(
        self,
        frames_left: list[np.ndarray] | np.ndarray,
        frames_right: list[np.ndarray] | np.ndarray,
        K_left: np.ndarray,
        K_right: np.ndarray | None = None,
        baseline: float = 0.06,
    ) -> dict[str, np.ndarray]:
        """Run RTMDet + StereoFTL3D on a stereo clip and return raw per-detection arrays."""
        frames_l = [np.asarray(f) for f in frames_left]
        frames_r = [np.asarray(f) for f in frames_right]
        if len(frames_l) != len(frames_r):
            raise ValueError(f"Mismatched stereo frame counts: left={len(frames_l)}, right={len(frames_r)}")
        n_frames = len(frames_l)
        if n_frames == 0:
            raise ValueError("Empty stereo clip.")

        img_h, img_w = frames_l[0].shape[:2]
        K_l = np.asarray(K_left, dtype=np.float64)
        K_r = K_l.copy() if K_right is None else np.asarray(K_right, dtype=np.float64)

        raw_l = self._run_detector_eye(frames_l)
        raw_r = self._run_detector_eye(frames_r)
        kept_l, kept_r = self._gate_stereo_detections(raw_l, raw_r, K_l, baseline, img_w, img_h)

        det_frame: list[int] = []
        det_eye: list[int] = []
        det_right: list[bool] = []
        det_score: list[float] = []
        det_box: list[np.ndarray] = []
        det_kp2d: list[np.ndarray] = []
        det_j3d_cam: list[np.ndarray] = []

        # Per-side [0=left_hand, 1=right_hand] temporal ConvRNN memory states
        mem_state: dict[int, tuple[torch.Tensor | None, torch.Tensor | None, int]] = {
            0: (None, None, -999),
            1: (None, None, -999),
        }

        with torch.inference_mode():
            for f in range(n_frames):
                # Organize detections by side (0=left hand, 1=right hand) on each eye
                for side_bool in (False, True):
                    side_id = 1 if side_bool else 0
                    l_cands = [d for d in kept_l[f] if d["is_right"] == side_bool]
                    r_cands = [d for d in kept_r[f] if d["is_right"] == side_bool]
                    if not l_cands and not r_cands:
                        continue

                    prev_mem_l, prev_mem_r, last_f = mem_state[side_id]
                    if f - last_f > self.config.max_mem_gap:
                        prev_mem_l, prev_mem_r = None, None

                    # Primary pair (highest score per side on left/right eyes) uses stereo FTL + temporal memory
                    l_sorted = sorted(l_cands, key=lambda d: d["score"], reverse=True)
                    r_sorted = sorted(r_cands, key=lambda d: d["score"], reverse=True)

                    used_l0 = False
                    used_r0 = False
                    new_mem_l = prev_mem_l
                    new_mem_r = prev_mem_r

                    if l_sorted and r_sorted:
                        dl0 = l_sorted[0]
                        dr0 = r_sorted[0]
                        cya = 0.5 * (float(dl0["box"][1]) + float(dl0["box"][3]))
                        cyb = 0.5 * (float(dr0["box"][1]) + float(dr0["box"][3]))
                        cxa = 0.5 * (float(dl0["box"][0]) + float(dl0["box"][2]))
                        cxb = 0.5 * (float(dr0["box"][0]) + float(dr0["box"][2]))
                        if abs(cya - cyb) <= 40.0 and cxa - cxb >= -12.0:
                            used_l0 = True
                            used_r0 = True
                            rgb_l, fc_l, Rl_t, Ml, Kel, wl = self._infer_pose_crop(frames_l[f], dl0, K_l)
                            rgb_r, fc_r, Rr_t, Mr, Ker, wr = self._infer_pose_crop(frames_r[f], dr0, K_r)
                            off_val = float(baseline) if side_bool else -float(baseline)
                            off_t = torch.tensor([off_val], dtype=torch.float32, device=self.device)
                            use_m = torch.tensor([prev_mem_l is not None], dtype=torch.float32, device=self.device)

                            oL, oR, mem_l_next, mem_r_next = self.pose_model.forward_stereo(
                                rgb_l.unsqueeze(0).to(self.device),
                                rgb_r.unsqueeze(0).to(self.device),
                                fc_l.to(self.device),
                                Rl_t.unsqueeze(0).to(self.device),
                                fc_r.to(self.device),
                                Rr_t.unsqueeze(0).to(self.device),
                                off_L_from_R=off_t,
                                prev_mem_L=prev_mem_l,
                                prev_mem_R=prev_mem_r,
                                use_mem=use_m,
                            )
                            new_mem_l = mem_l_next.detach()
                            new_mem_r = mem_r_next.detach()
                            mem_state[side_id] = (new_mem_l, new_mem_r, f)

                            uv_l, j3_l = self._decode_pose_output(
                                oL[0], oL[1], oL[3], Rl_t.numpy(), Ml, Kel, wl, side_bool
                            )
                            uv_r, j3_r = self._decode_pose_output(
                                oR[0], oR[1], oR[3], Rr_t.numpy(), Mr, Ker, wr, side_bool
                            )

                            for eye_id, dl_or_r, uv, j3 in ((0, dl0, uv_l, j3_l), (1, dr0, uv_r, j3_r)):
                                det_frame.append(f)
                                det_eye.append(eye_id)
                                det_right.append(side_bool)
                                det_score.append(float(dl_or_r["score"]))
                                det_box.append(dl_or_r["box"])
                                det_kp2d.append(uv)
                                det_j3d_cam.append(j3)

                    # Any remaining unpaired / secondary candidates run through forward_single
                    for eye_id, cand_list, frame_bgr, K_eye, already_used in (
                        (0, l_sorted, frames_l[f], K_l, used_l0),
                        (1, r_sorted, frames_r[f], K_r, used_r0),
                    ):
                        start_idx = 1 if already_used else 0
                        for idx_c, dc in enumerate(cand_list[start_idx:]):
                            rgb, fc, R_t, M_mir, K_eff, w_im = self._infer_pose_crop(frame_bgr, dc, K_eye)
                            is_primary_single = (idx_c == 0) and (not already_used)
                            prev_m = (prev_mem_l if eye_id == 0 else prev_mem_r) if is_primary_single else None
                            use_m = (
                                torch.tensor([prev_m is not None], dtype=torch.float32, device=self.device)
                                if prev_m is not None
                                else None
                            )
                            out, next_m = self.pose_model.forward_single(
                                rgb.unsqueeze(0).to(self.device),
                                fc.to(self.device),
                                R_t.unsqueeze(0).to(self.device),
                                prev_mem=prev_m,
                                use_mem=use_m,
                            )
                            if is_primary_single:
                                if eye_id == 0:
                                    mem_state[side_id] = (next_m.detach(), new_mem_r, f)
                                else:
                                    mem_state[side_id] = (new_mem_l, next_m.detach(), f)
                            uv, j3 = self._decode_pose_output(
                                out[0], out[1], out[3], R_t.numpy(), M_mir, K_eff, w_im, side_bool
                            )
                            det_frame.append(f)
                            det_eye.append(eye_id)
                            det_right.append(side_bool)
                            det_score.append(float(dc["score"]))
                            det_box.append(dc["box"])
                            det_kp2d.append(uv)
                            det_j3d_cam.append(j3)

        m = len(det_frame)
        if m == 0:
            return {
                "det_frame": np.zeros((0,), dtype=np.int64),
                "det_eye": np.zeros((0,), dtype=np.int8),
                "det_right": np.zeros((0,), dtype=bool),
                "det_score": np.zeros((0,), dtype=np.float32),
                "det_box": np.zeros((0, 4), dtype=np.float32),
                "det_kp2d": np.zeros((0, 21, 2), dtype=np.float32),
                "det_j3d_cam": np.zeros((0, 21, 3), dtype=np.float32),
            }

        return {
            "det_frame": np.asarray(det_frame, dtype=np.int64),
            "det_eye": np.asarray(det_eye, dtype=np.int8),
            "det_right": np.asarray(det_right, dtype=bool),
            "det_score": np.asarray(det_score, dtype=np.float32),
            "det_box": np.asarray(det_box, dtype=np.float32),
            "det_kp2d": np.asarray(det_kp2d, dtype=np.float32),
            "det_j3d_cam": np.asarray(det_j3d_cam, dtype=np.float32),
        }

    def track_clip(
        self,
        frames_left: list[np.ndarray] | np.ndarray,
        frames_right: list[np.ndarray] | np.ndarray,
        K_left: np.ndarray,
        K_right: np.ndarray | None = None,
        baseline: float = 0.06,
        fps: float = 30.0,
        smooth: bool | None = None,
        world_R: np.ndarray | None = None,
        world_P: np.ndarray | None = None,
        world_ok: np.ndarray | None = None,
    ) -> TrackResult:
        """Run full stereo detection, pose estimation, stereo sequence fitting, and smoothing."""
        frames_l = [np.asarray(f) for f in frames_left]
        n_frames = len(frames_l)
        if n_frames == 0:
            raise ValueError("Empty clip passed to track_clip.")
        img_h, img_w = frames_l[0].shape[:2]
        K_l = np.asarray(K_left, dtype=np.float64)
        K_r = K_l.copy() if K_right is None else np.asarray(K_right, dtype=np.float64)

        do_smooth = self.config.smooth if smooth is None else bool(smooth)
        use_world = world_R is not None and world_P is not None and world_ok is not None
        fit_cfg = (
            self.config.fitter.with_smooth_window(1)
            if (not do_smooth or use_world)
            else self.config.fitter
        )

        raw = self.infer_raw_clip(frames_l, frames_right, K_l, K_r, baseline=baseline)
        fit = fit_stereo_sequence(
            det_frame=raw["det_frame"],
            det_eye=raw["det_eye"],
            det_right=raw["det_right"],
            det_score=raw["det_score"],
            det_box=raw["det_box"],
            det_kp2d=raw["det_kp2d"],
            det_j3d_cam=raw["det_j3d_cam"],
            K_l=K_l,
            K_r=K_r,
            baseline=float(baseline),
            n_frames=n_frames,
            img_w=img_w,
            img_h=img_h,
            cfg=fit_cfg,
        )

        joints = fit["joints"]
        valid = fit["valid"]
        quat = fit["quat"]
        if do_smooth and use_world:
            joints = one_euro_smooth_episode(
                joints,
                valid,
                fps=fps,
                min_cutoff=self.config.smooth_min_cutoff,
                beta=self.config.smooth_beta,
                jump_m=self.config.smooth_jump_m,
                world_R=world_R,
                world_P=world_P,
                world_ok=world_ok,
                bone_targets=tuple(fit["bone_lengths"]),  # type: ignore[arg-type]
                filled=fit["filled"],
            )
            quat = np.zeros_like(quat)
            for side in range(2):
                is_r = side == 1
                for f_idx in np.where(valid[:, side])[0]:
                    quat[f_idx, side] = mat_to_quat(joint_frames(joints[f_idx, side], is_right=is_r))

        # Recompute 2D projections into left & right eyes for convenience
        j2d_l = np.zeros((n_frames, 2, 21, 2), dtype=np.float32)
        j2d_r = np.zeros((n_frames, 2, 21, 2), dtype=np.float32)
        for side in range(2):
            mask = valid[:, side]
            if not np.any(mask):
                continue
            pts_l = joints[mask, side]
            j2d_l[mask, side] = project(pts_l, K_l).astype(np.float32)
            pts_r = pts_l.copy()
            pts_r[..., 0] -= float(baseline)
            j2d_r[mask, side] = project(pts_r, K_r).astype(np.float32)

        stats = dict(fit["stats"])
        stats["variant"] = self.variant
        stats["n_raw_detections"] = int(raw["det_frame"].shape[0])

        return TrackResult(
            joints_3d=joints.astype(np.float32),
            quat=quat,
            joints_2d_left=j2d_l,
            joints_2d_right=j2d_r,
            conf=fit["conf"],
            valid=valid,
            stereo=fit["stereo"],
            filled=fit["filled"],
            reproj_px=fit["reproj_px"],
            stats=stats,
        )


def load_video_frames(path: str | Path, max_frames: int | None = None) -> tuple[list[np.ndarray], float]:
    """Read BGR frames and nominal FPS from an `.mp4` / video file."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 1.0 or not np.isfinite(fps):
        fps = 30.0
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(frame)
            if max_frames is not None and len(frames) >= max_frames:
                break
    finally:
        cap.release()
    return frames, fps


def load_calib_json(path: str | Path) -> dict[str, Any]:
    """Load camera calibration JSON returning `K_left`, `K_right`, `baseline_m`, and `fps`."""
    data = json.loads(Path(path).read_text())

    def _to_K(val: Any, fallback: dict[str, Any]) -> np.ndarray:
        if val is not None:
            arr = np.asarray(val, dtype=np.float64)
            if arr.shape == (3, 3):
                return arr
        fx = float(fallback["fx"])
        fy = float(fallback.get("fy", fx))
        cx = float(fallback["cx"])
        cy = float(fallback["cy"])
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    K_l = _to_K(data.get("K_left", data.get("K")), data)
    K_r = _to_K(data.get("K_right"), data) if "K_right" in data else K_l.copy()
    baseline = float(data.get("baseline_m", data.get("baseline", 0.06)))
    fps = float(data.get("fps", 30.0))
    return {"K_left": K_l, "K_right": K_r, "baseline_m": baseline, "fps": fps}


def render_overlay(
    frames_left: list[np.ndarray] | np.ndarray,
    result: TrackResult,
    out_path: str | Path | None = None,
    fps: float = 30.0,
) -> list[np.ndarray]:
    """Draw projected 21-joint 3D skeletons onto left-eye frames and optionally save MP4."""
    rendered: list[np.ndarray] = []
    n = len(frames_left)
    writer = None
    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        h, w = frames_left[0].shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_p), fourcc, float(fps), (w, h))

    try:
        for f in range(n):
            canvas = frames_left[f].copy()
            for side, tag in ((0, "L"), (1, "R")):
                if not result.valid[f, side]:
                    continue
                uv = result.joints_2d_left[f, side]
                z_cm = int(round(float(result.joints_3d[f, side, 0, 2]) * 100.0))
                for edge_idx, (a, b) in enumerate(HAND_EDGES):
                    color = FINGER_COLORS_BGR[edge_idx // 4]
                    p1 = (int(round(float(uv[a, 0]))), int(round(float(uv[a, 1]))))
                    p2 = (int(round(float(uv[b, 0]))), int(round(float(uv[b, 1]))))
                    cv2.line(canvas, p1, p2, color, 2, cv2.LINE_AA)
                for j in range(21):
                    pt = (int(round(float(uv[j, 0]))), int(round(float(uv[j, 1]))))
                    cv2.circle(canvas, pt, 3 if j == 0 else 2, (255, 255, 255), -1, cv2.LINE_AA)
                mode = "ST" if result.stereo[f, side] else ("FL" if result.filled[f, side] else "MN")
                tx = int(round(float(np.min(uv[:, 0]))))
                ty = max(24, int(round(float(np.min(uv[:, 1])))) - 10)
                label = f"{tag} {z_cm}cm [{mode}]"
                cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 255, 250), 1, cv2.LINE_AA)
            rendered.append(canvas)
            if writer is not None:
                writer.write(canvas)
    finally:
        if writer is not None:
            writer.release()

    return rendered
