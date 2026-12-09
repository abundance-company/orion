"""Smoke and integration tests for Orion-S."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from orion import FitterConfig, OrionTracker, fit_stereo_sequence, load_calib_json, load_video_frames
from orion.constants import DEFAULT_HF_REPO, HAND_PARENTS, JOINT_NAMES, VARIANT_CONFIGS
from orion.geometry import (
    bone_lengths,
    fit_translation,
    joint_frames,
    mat_to_quat,
    one_euro_smooth_episode,
    project,
    refine_ik,
    restore_bones,
    triangulate,
)
from orion.pipeline import _crop_bgr_to_rgb_tensor
from orion.models.rtmdet import RTMDet
from orion.models.rtmpose3d import decode_2d, solve_root
from orion.models.stereo_ftl import StereoFTL3D


REPO_ROOT = Path(__file__).resolve().parent.parent


def _synthetic_hand(root: np.ndarray, scale: float = 0.09) -> np.ndarray:
    """Create a plausible 21-joint 3D hand skeleton anchored at `root`."""
    pts = np.zeros((21, 3), dtype=np.float64)
    # 5 fingers spread slightly along X, extending along -Y
    x_offsets = [-0.04, -0.02, 0.0, 0.02, 0.04]
    lengths = [0.028, 0.026, 0.020, 0.016]
    for finger in range(5):
        base = finger * 4 + 1
        pts[base] = np.array([x_offsets[finger], -0.5 * scale, 0.005 * abs(finger - 2)])
        for seg in range(1, 4):
            idx = base + seg
            pts[idx] = pts[idx - 1] + np.array([0.1 * x_offsets[finger], -lengths[seg], -0.003])
    return pts + root[None, :]


def test_constants_and_param_counts() -> None:
    assert len(JOINT_NAMES) == 21
    assert len(HAND_PARENTS) == 21

    det_s = RTMDet(arch="s", num_classes=2)
    det_t = RTMDet(arch="tiny", num_classes=2)
    pose = StereoFTL3D(backbone_type="cspnext_l")

    n_det_s = sum(p.numel() for p in det_s.parameters())
    n_det_t = sum(p.numel() for p in det_t.parameters())
    n_pose = sum(p.numel() for p in pose.parameters())

    assert 8_000_000 < n_det_s < 9_500_000
    assert 4_500_000 < n_det_t < 5_500_000
    assert 31_000_000 < n_pose < 33_000_000


def test_model_forward_shapes() -> None:
    det = RTMDet(arch="s", num_classes=2).eval()
    x_det = torch.zeros(1, 3, 640, 640)
    with torch.inference_mode():
        preds = det.predict(x_det, conf_thresh=0.5)
    assert len(preds) == 1
    assert preds[0][0].shape[1] == 4

    pose = StereoFTL3D(backbone_type="cspnext_l").eval()
    rgb = torch.zeros(1, 3, 256, 256)
    f_crop = torch.tensor([600.0])
    R_ray = torch.eye(3).unsqueeze(0)
    off = torch.tensor([0.06])
    with torch.inference_mode():
        oL, oR, mL, mR = pose.forward_stereo(rgb, rgb, f_crop, R_ray, f_crop, R_ray, off_L_from_R=off)
    assert oL[0].shape == (1, 21, 512)
    assert oL[1].shape == (1, 21, 512)
    assert oL[2].shape == (1, 21, 512)
    assert oL[3].shape == (1, 21, 3)
    assert oR[3].shape == (1, 21, 3)
    assert mL.shape[0] == 1 and mR.shape[0] == 1
    kp2d, conf = decode_2d(oL[0], oL[1])
    assert kp2d.shape == (1, 21, 2)
    assert conf.shape == (1, 21)


def test_geometry_and_fitter_roundtrip() -> None:
    K = np.array([[775.2, 0.0, 960.0], [0.0, 775.2, 560.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    baseline = 0.06

    n_frames = 12
    roots_r = np.stack([np.array([0.08 + 0.005 * f, 0.05, 0.45]) for f in range(n_frames)], axis=0)
    pts_gt = np.stack([_synthetic_hand(roots_r[f]) for f in range(n_frames)], axis=0)

    uv_l = project(pts_gt, K)
    pts_r = pts_gt.copy()
    pts_r[..., 0] -= baseline
    uv_r = project(pts_r, K)

    tri, ok = triangulate(uv_l, uv_r, K, K, baseline)
    assert np.all(ok)
    assert float(np.max(np.abs(tri - pts_gt))) < 1e-6

    t_sol, el, er = fit_translation(
        pts_gt[0] - pts_gt[0, :1],
        uv_l[0],
        K,
        rel_r=pts_gt[0] - pts_gt[0, :1],
        uv_r=uv_r[0],
        K_r=K,
        baseline=baseline,
    )
    assert float(np.linalg.norm(t_sol - pts_gt[0, 0])) < 1e-4
    assert el < 0.01 and er < 0.01

    root_est = solve_root(uv_l[0], pts_gt[0] - pts_gt[0, :1], K)
    assert float(np.linalg.norm(root_est - pts_gt[0, 0])) < 1e-3

    # Run full stereo sequence fitter on synthetic clean stereo detections
    M = n_frames * 2
    det_frame = np.repeat(np.arange(n_frames), 2)
    det_eye = np.tile(np.array([0, 1], dtype=np.int8), n_frames)
    det_right = np.ones(M, dtype=bool)
    det_score = np.full(M, 0.9, dtype=np.float32)
    det_kp2d = np.empty((M, 21, 2), dtype=np.float32)
    det_kp2d[0::2] = uv_l.astype(np.float32)
    det_kp2d[1::2] = uv_r.astype(np.float32)
    det_box = np.zeros((M, 4), dtype=np.float32)
    det_box[:, 0] = det_kp2d[:, :, 0].min(axis=1) - 10.0
    det_box[:, 1] = det_kp2d[:, :, 1].min(axis=1) - 10.0
    det_box[:, 2] = det_kp2d[:, :, 0].max(axis=1) + 10.0
    det_box[:, 3] = det_kp2d[:, :, 1].max(axis=1) + 10.0
    det_j3d = np.repeat(pts_gt.astype(np.float32), 2, axis=0)

    out = fit_stereo_sequence(
        det_frame,
        det_eye,
        det_right,
        det_score,
        det_box,
        det_kp2d,
        det_j3d,
        K,
        K,
        baseline,
        n_frames=n_frames,
        img_w=1920,
        img_h=1080,
        cfg=FitterConfig(),
    )
    assert out["valid"][:, 1].all()
    assert out["stereo"][:, 1].all()
    err_3d = np.linalg.norm(out["joints"][:, 1] - pts_gt, axis=-1).mean()
    assert err_3d < 0.005

    # Bone conservation and quaternions
    target_b = bone_lengths(pts_gt[0])
    restored = restore_bones(out["joints"][0, 1], target_b)
    assert float(np.max(np.abs(bone_lengths(restored) - target_b))) < 1e-6

    q = mat_to_quat(joint_frames(restored, is_right=True))
    assert q.shape == (21, 4)
    assert float(np.max(np.abs(np.linalg.norm(q, axis=-1) - 1.0))) < 1e-5

    smoothed = one_euro_smooth_episode(out["joints"], out["valid"], fps=30.0)
    assert smoothed.shape == (n_frames, 2, 21, 3)


def test_crop_pixel_scale_0_255_and_63x63_ik() -> None:
    K = np.array([[600.0, 0.0, 320.0], [0.0, 600.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    frame_bgr = np.full((480, 640, 3), 180, dtype=np.uint8)
    rgb_t, _, _, _, _ = _crop_bgr_to_rgb_tensor(frame_bgr, cx=320.0, cy=240.0, crop_size=128.0, is_right=True, K=K)
    # Must remain in 0..255 scale for StereoFTL3D MEAN/STD normalization (never divided by 255)
    assert float(rgb_t.mean()) > 170.0
    assert float(rgb_t.max()) <= 255.0

    # Verify 63x63 Gauss-Newton IK pulls perturbed phalanges onto stereo 2D keypoints while keeping bone lengths
    pts_gt = _synthetic_hand(np.array([0.04, 0.02, 0.42]))
    target_b = bone_lengths(pts_gt)
    uv_l = project(pts_gt, K)
    pts_r = pts_gt.copy()
    pts_r[:, 0] -= 0.06
    uv_r = project(pts_r, K)

    rng = np.random.default_rng(42)
    perturbed = restore_bones(pts_gt + rng.normal(0.0, 0.006, size=pts_gt.shape), target_b)
    refined = refine_ik(perturbed, uv_l, K, uv_r, K, baseline=0.06, target_bones=target_b, iters=4)
    reproj_err = float(np.median(np.linalg.norm(project(refined, K) - uv_l, axis=1)))
    assert reproj_err < 0.8
    assert float(np.max(np.abs(bone_lengths(refined) - target_b))) < 0.003

    # Verify 1-frame mono depth spike > 5 cm is eliminated by hybrid_mono_depth + hampel_wrist + fill_gaps
    n_f = 16
    seq_gt = np.stack([_synthetic_hand(np.array([0.04 + 0.002 * f, 0.02, 0.42])) for f in range(n_f)], axis=0)
    det_f, det_e, det_r, det_s, det_bx, det_kp, det_j3 = [], [], [], [], [], [], []
    for f in range(n_f):
        eyes = [0] if f == 8 else [0, 1]  # 1-frame single-eye blink at frame 8
        for e in eyes:
            p_eye = seq_gt[f].copy()
            if e == 1:
                p_eye[:, 0] -= 0.06
            uv = project(p_eye, K)
            # Inject a wrong 3D scale/depth guess on the single-eye blink frame
            j3_guess = seq_gt[f].copy() * (1.35 if f == 8 else 1.0)
            det_f.append(f)
            det_e.append(e)
            det_r.append(True)
            det_s.append(0.92)
            det_bx.append([uv[:, 0].min() - 8.0, uv[:, 1].min() - 8.0, uv[:, 0].max() + 8.0, uv[:, 1].max() + 8.0])
            det_kp.append(uv)
            det_j3.append(j3_guess)

    fit_out = fit_stereo_sequence(
        np.asarray(det_f),
        np.asarray(det_e),
        np.asarray(det_r),
        np.asarray(det_s, dtype=np.float32),
        np.asarray(det_bx, dtype=np.float32),
        np.asarray(det_kp, dtype=np.float32),
        np.asarray(det_j3, dtype=np.float32),
        K,
        K,
        baseline=0.06,
        n_frames=n_f,
        img_w=640,
        img_h=480,
    )
    assert fit_out["valid"][:, 1].all()
    wrist_steps = np.linalg.norm(np.diff(fit_out["joints"][:, 1, 0], axis=0), axis=1)
    assert float(wrist_steps.max()) < 0.02


# The weight files sit in weights/ in a development checkout and at the root in the Hugging Face repo.
WEIGHTS_DIR = REPO_ROOT / "weights" if (REPO_ROOT / "weights").is_dir() else REPO_ROOT


@pytest.mark.skipif(
    not (WEIGHTS_DIR / str(VARIANT_CONFIGS["orion-s"]["det_file"])).is_file(),
    reason="Local exported weights not present",
)
def test_handcraft_clip_integration() -> None:
    clip_dir = REPO_ROOT / "examples" / "handcraft"
    frames_l, fps = load_video_frames(clip_dir / "left.mp4", max_frames=24)
    frames_r, _ = load_video_frames(clip_dir / "right.mp4", max_frames=24)
    calib = load_calib_json(clip_dir / "calib.json")

    tracker = OrionTracker.from_pretrained(WEIGHTS_DIR, variant="orion-s")
    res = tracker.track_clip(
        frames_l,
        frames_r,
        K_left=calib["K_left"],
        K_right=calib["K_right"],
        baseline=calib["baseline_m"],
        fps=calib["fps"] or fps,
    )
    assert res.joints_3d.shape == (24, 2, 21, 3)
    # Both hands should be clearly tracked in the bimanual handcraft clip
    assert int(res.valid[:, 0].sum()) >= 15
    assert int(res.valid[:, 1].sum()) >= 15
    assert float(res.stats["median_reproj_px"]) < 10.0
    assert DEFAULT_HF_REPO == "abundancerobots/orion"
