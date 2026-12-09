"""Stereo hand sequence fitter: epipolar pairing, stereo_turn, 63x63 Gauss-Newton IK, and jump-free temporal filtering."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from orion.geometry import (
    bone_lengths,
    depth_join,
    drop_isolated,
    drop_outlier_runs,
    drop_short_far,
    fill_gaps,
    finger_bone_ratios,
    fit_translation,
    fix_swaps,
    hampel_wrist,
    hand_size,
    hybrid_mono_depth,
    joint_frames,
    mano15_size,
    mat_to_quat,
    project,
    refine_ik_batch,
    reject_flips,
    restretch_fingers,
    similarity_fit_residual,
    smooth_runs,
    stereo_turn_pair,
    triangulate,
)


def _px_limit(is_stereo: bool, z: float, cfg: FitterConfig) -> float:
    """Adaptive reprojection threshold (px): `fit_max_px` scaled by `fit_rel_z / z` for stereo."""
    lim = cfg.fit_max_px_stereo if is_stereo else cfg.fit_max_px_mono
    if cfg.fit_rel_z > 0.0 and (is_stereo or not cfg.fit_rel_stereo_only):
        lim = lim * (cfg.fit_rel_z / max(float(z), 0.05))
    return float(lim)


@dataclass
class FitterConfig:
    """Configuration for the stereo sequence fitter."""

    link_gate_m: float = 0.065
    max_link_gap: int = 3
    fit_max_px_stereo: float = 20.0
    fit_max_px_mono: float = 12.0
    fit_rel_z: float = 0.41
    fit_rel_stereo_only: bool = True
    dedup_iou: float = 0.45
    dedup_cont: float = 0.70
    max_epipolar_dy_px: float = 30.0
    min_depth_m: float = 0.12
    max_depth_m: float = 1.85
    fill_max_gap: int = 5
    fill_max_step_m: float = 0.04
    hampel_m: float = 0.05
    size_keep: float = 0.40
    smooth_window: int = 7
    short_far_z: float = 1.25
    short_far_min_len: int = 6
    ik_regs: tuple[float, float, float, float] = (3.0, 0.010, 0.005, 0.002)

    def with_smooth_window(self, window: int) -> FitterConfig:
        return replace(self, smooth_window=window)


def _box_iou_and_cont(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Compute IoU and max-containment `(inter / min(area_a, area_b))` for two `xyxy` boxes."""
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    iw = max(0.0, x2 - x1)
    ih = max(0.0, y2 - y1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0, 0.0
    area_a = max(1.0, (float(a[2]) - float(a[0])) * (float(a[3]) - float(a[1])))
    area_b = max(1.0, (float(b[2]) - float(b[0])) * (float(b[3]) - float(b[1])))
    union = area_a + area_b - inter
    iou = inter / max(union, 1.0)
    cont = inter / min(area_a, area_b)
    return iou, cont


def _dedup_frame_obs(
    obs_list: list[dict[str, Any]],
    iou_thr: float = 0.45,
    cont_thr: float = 0.70,
) -> list[dict[str, Any]]:
    """Suppress duplicate detections after stereo pairing, preferring stereo then higher score."""
    if len(obs_list) <= 1:
        return obs_list

    ordered = sorted(
        obs_list,
        key=lambda ob: (1 if ob["is_stereo"] else 0, float(ob["score"]), -float(ob["err_px"])),
        reverse=True,
    )
    kept: list[dict[str, Any]] = []
    for cand in ordered:
        dup = False
        for k in kept:
            if cand["box_l"] is not None and k["box_l"] is not None:
                iou_l, cont_l = _box_iou_and_cont(cand["box_l"], k["box_l"])
                if iou_l >= iou_thr or cont_l >= cont_thr:
                    dup = True
                    break
            if cand["box_r"] is not None and k["box_r"] is not None:
                iou_r, cont_r = _box_iou_and_cont(cand["box_r"], k["box_r"])
                if iou_r >= iou_thr or cont_r >= cont_thr:
                    dup = True
                    break
        if not dup:
            kept.append(cand)
    return kept


def _match_frame_post_dedup(
    frame_idx: int,
    idx_l: np.ndarray,
    idx_r: np.ndarray,
    det_right: np.ndarray,
    det_score: np.ndarray,
    det_box: np.ndarray,
    det_kp2d: np.ndarray,
    det_j3d_cam: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    baseline: float,
    cfg: FitterConfig,
) -> list[dict[str, Any]]:
    """Pair left-eye and right-eye detections in one frame, apply `stereo_turn`, then deduplicate."""
    pairs: list[tuple[float, int, int]] = []
    rel_cam = det_j3d_cam - det_j3d_cam[:, :1]

    for il in idx_l:
        uv_l = det_kp2d[il].astype(np.float64)
        rl = rel_cam[il].astype(np.float64)
        for ir in idx_r:
            uv_r = det_kp2d[ir].astype(np.float64)
            rr = rel_cam[ir].astype(np.float64)

            dy = float(np.median(np.abs(uv_l[:, 1] - uv_r[:, 1])))
            if dy > cfg.max_epipolar_dy_px:
                continue

            tri_pts, tri_ok = triangulate(uv_l, uv_r, K_l, K_r, baseline)
            if int(np.sum(tri_ok)) < 10:
                continue
            med_z = float(np.median(tri_pts[tri_ok, 2]))
            if not (cfg.min_depth_m <= med_z <= cfg.max_depth_m):
                continue

            rl_t, rr_t = stereo_turn_pair(rl, rr, uv_l, uv_r, K_l, K_r, baseline)
            avg_rel = 0.5 * (rl_t + rr_t)
            sc_fit, _ = similarity_fit_residual(avg_rel[tri_ok], tri_pts[tri_ok])
            sc_fit = float(np.clip(sc_fit, 0.45, 2.2))
            t, el, er = fit_translation(avg_rel * sc_fit, uv_l, K_l, avg_rel * sc_fit, uv_r, K_r, baseline, iters=5)
            err = 0.5 * (el + er)
            if not np.isfinite(err) or err > _px_limit(True, float(t[2]), cfg) * 2.0:
                continue

            same_side = bool(det_right[il]) == bool(det_right[ir])
            cost = err + (0.0 if same_side else 6.0) - 2.0 * float(det_score[il] + det_score[ir])
            pairs.append((cost, int(il), int(ir)))

    pairs.sort(key=lambda x: x[0])
    used_l: set[int] = set()
    used_r: set[int] = set()
    obs_list: list[dict[str, Any]] = []

    for _, il, ir in pairs:
        if il in used_l or ir in used_r:
            continue
        used_l.add(il)
        used_r.add(ir)
        uv_l = det_kp2d[il].astype(np.float64)
        uv_r = det_kp2d[ir].astype(np.float64)
        rl = rel_cam[il].astype(np.float64)
        rr = rel_cam[ir].astype(np.float64)
        rl_t, rr_t = stereo_turn_pair(rl, rr, uv_l, uv_r, K_l, K_r, baseline)
        avg_rel = 0.5 * (rl_t + rr_t)
        tri_pts, tri_ok = triangulate(uv_l, uv_r, K_l, K_r, baseline)
        sc_fit, rms_fit = similarity_fit_residual(avg_rel[tri_ok], tri_pts[tri_ok])
        sc_fit = float(np.clip(sc_fit, 0.45, 2.2))
        s_rel = avg_rel * sc_fit
        t, el, er = fit_translation(s_rel, uv_l, K_l, s_rel, uv_r, K_r, baseline, iters=6)
        j3 = s_rel + t[None, :]
        vote = (1.0 if det_right[il] else -1.0) * float(det_score[il]) + (
            1.0 if det_right[ir] else -1.0
        ) * float(det_score[ir])
        orion_z = 0.5 * (float(det_j3d_cam[il, :, 2].mean()) + float(det_j3d_cam[ir, :, 2].mean()))
        obs_list.append(
            {
                "frame": frame_idx,
                "is_stereo": True,
                "score": 0.5 * (float(det_score[il]) + float(det_score[ir])),
                "vote": vote,
                "is_right": vote >= 0.0,
                "uv_l": uv_l,
                "uv_r": uv_r,
                "rel": avg_rel,
                "pred_mano15": float(mano15_size(avg_rel)),
                "sc_fit": sc_fit,
                "rms_fit": rms_fit,
                "tri_pts": tri_pts,
                "tri_ok": tri_ok,
                "box_l": det_box[il].astype(np.float64),
                "box_r": det_box[ir].astype(np.float64),
                "j3": j3,
                "wrist": j3[0].copy(),
                "orion_cz": orion_z,
                "err_l": float(el),
                "err_r": float(er),
                "err_px": float(0.5 * (el + er)),
            }
        )

    for il in idx_l:
        if int(il) in used_l:
            continue
        uv_l = det_kp2d[il].astype(np.float64)
        rl = rel_cam[il].astype(np.float64)
        orion_z = float(det_j3d_cam[il, :, 2].mean())
        t, el, _ = fit_translation(rl, uv_l, K_l, iters=6)
        if not np.isfinite(el) or el > cfg.fit_max_px_mono * 1.5:
            continue
        z_w = float(t[2])
        if not (cfg.min_depth_m <= z_w <= cfg.max_depth_m):
            continue
        j3 = rl + t[None, :]
        vote = (1.0 if det_right[il] else -1.0) * float(det_score[il])
        obs_list.append(
            {
                "frame": frame_idx,
                "is_stereo": False,
                "score": float(det_score[il]),
                "vote": vote,
                "is_right": bool(det_right[il]),
                "uv_l": uv_l,
                "uv_r": None,
                "rel": rl,
                "pred_mano15": float(mano15_size(rl)),
                "sc_fit": 1.0,
                "rms_fit": 0.0,
                "box_l": det_box[il].astype(np.float64),
                "box_r": None,
                "j3": j3,
                "wrist": j3[0].copy(),
                "orion_cz": orion_z,
                "err_l": float(el),
                "err_r": float("nan"),
                "err_px": float(el),
            }
        )

    for ir in idx_r:
        if int(ir) in used_r:
            continue
        uv_r = det_kp2d[ir].astype(np.float64)
        rr = rel_cam[ir].astype(np.float64)
        orion_z = float(det_j3d_cam[ir, :, 2].mean())
        t, _, er = fit_translation(
            rr,
            None,
            K_l,
            rel_r=rr,
            uv_r=uv_r,
            K_r=K_r,
            baseline=baseline,
            iters=6,
        )
        if not np.isfinite(er) or er > cfg.fit_max_px_mono * 1.5:
            continue
        z_w = float(t[2])
        if not (cfg.min_depth_m <= z_w <= cfg.max_depth_m):
            continue
        j3 = rr + t[None, :]
        vote = (1.0 if det_right[ir] else -1.0) * float(det_score[ir])
        obs_list.append(
            {
                "frame": frame_idx,
                "is_stereo": False,
                "score": float(det_score[ir]),
                "vote": vote,
                "is_right": bool(det_right[ir]),
                "uv_l": None,
                "uv_r": uv_r,
                "rel": rr,
                "pred_mano15": float(mano15_size(rr)),
                "sc_fit": 1.0,
                "rms_fit": 0.0,
                "box_l": None,
                "box_r": det_box[ir].astype(np.float64),
                "j3": j3,
                "wrist": j3[0].copy(),
                "orion_cz": orion_z,
                "err_l": float("nan"),
                "err_r": float(er),
                "err_px": float(er),
            }
        )

    return _dedup_frame_obs(obs_list, iou_thr=cfg.dedup_iou, cont_thr=cfg.dedup_cont)


def _link_tracklets(
    per_frame_obs: list[list[dict[str, Any]]],
    cfg: FitterConfig,
) -> list[list[dict[str, Any]]]:
    """Link per-frame observations into continuous 3D wrist tracklets."""
    tracklets: list[list[dict[str, Any]]] = []
    active_ids: list[int] = []

    for f, obs in enumerate(per_frame_obs):
        if not obs:
            continue
        active_ids = [tid for tid in active_ids if f - tracklets[tid][-1]["frame"] <= cfg.max_link_gap]

        cands: list[tuple[float, int, int]] = []
        for oi, ob in enumerate(obs):
            for tid in active_ids:
                last = tracklets[tid][-1]
                dt = f - last["frame"]
                if dt <= 0:
                    continue
                dist = float(np.linalg.norm(ob["wrist"] - last["wrist"]))
                gate = cfg.link_gate_m * (1.0 + 0.35 * (dt - 1))
                same_side = ob["is_right"] == last["is_right"]
                if not same_side and dist > 0.65 * gate:
                    continue
                if dist <= gate:
                    cost = dist + (0.0 if same_side else 0.02) + 0.008 * (dt - 1)
                    cands.append((cost, oi, tid))

        cands.sort(key=lambda x: x[0])
        matched_o: set[int] = set()
        matched_t: set[int] = set()
        for _, oi, tid in cands:
            if oi in matched_o or tid in matched_t:
                continue
            matched_o.add(oi)
            matched_t.add(tid)
            tracklets[tid].append(obs[oi])

        for oi, ob in enumerate(obs):
            if oi not in matched_o:
                tid = len(tracklets)
                tracklets.append([ob])
                active_ids.append(tid)

    return tracklets


def _tracklet_side(tr: list[dict[str, Any]]) -> bool:
    """Majority confidence-weighted handedness (`True` = right hand) for a tracklet."""
    total_vote = sum(float(ob["vote"]) for ob in tr)
    return total_vote >= 0.0


def _bridge_and_join_tracklets(
    tracklets: list[list[dict[str, Any]]],
    cfg: FitterConfig,
) -> list[list[dict[str, Any]]]:
    """Bridge short gaps and depth-join compatible non-overlapping tracklets."""
    if len(tracklets) <= 1:
        return tracklets

    items = sorted(tracklets, key=lambda t: t[0]["frame"])
    merged = True
    while merged:
        merged = False
        best_pair: tuple[int, int] | None = None
        best_cost = 1e9
        for i in range(len(items)):
            ta = items[i]
            f_end = ta[-1]["frame"]
            w_end = ta[-1]["wrist"]
            sa = _tracklet_side(ta)
            for j in range(i + 1, len(items)):
                tb = items[j]
                f_start = tb[0]["frame"]
                dt = f_start - f_end
                if dt <= 0 or dt > 12:
                    continue
                sb = _tracklet_side(tb)
                if sa != sb:
                    continue
                dist = float(np.linalg.norm(tb[0]["wrist"] - w_end))
                gate = max(cfg.link_gate_m * 1.4, 0.03 * dt)
                if dist <= gate and dist < best_cost:
                    best_cost = dist
                    best_pair = (i, j)
        if best_pair is not None:
            i, j = best_pair
            items[i] = items[i] + items[j]
            items.pop(j)
            merged = True
    return items


def _assign_tracklets(
    tracklets: list[list[dict[str, Any]]],
    n_frames: int,
) -> tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]]:
    """Assign tracklets greedily to `[0=left, 1=right]` hand slots without frame overlaps."""
    slots: tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]] = (
        [None] * n_frames,
        [None] * n_frames,
    )
    ordered = sorted(
        tracklets,
        key=lambda t: (sum(1 for ob in t if ob["is_stereo"]), len(t)),
        reverse=True,
    )

    for tr in ordered:
        is_right = _tracklet_side(tr)
        pref_slot = 1 if is_right else 0
        other_slot = 1 - pref_slot

        frames = [ob["frame"] for ob in tr]
        free_pref = all(slots[pref_slot][f] is None for f in frames)
        if free_pref:
            chosen = pref_slot
        else:
            free_other = all(slots[other_slot][f] is None for f in frames)
            if free_other and abs(sum(float(ob["vote"]) for ob in tr)) < 1.0:
                chosen = other_slot
            else:
                chosen = pref_slot

        for ob in tr:
            f = ob["frame"]
            cur = slots[chosen][f]
            if cur is None or (ob["is_stereo"] and not cur["is_stereo"]) or (ob["score"] > cur["score"]):
                slots[chosen][f] = ob

    return slots


def fit_stereo_sequence(
    det_frame: np.ndarray,
    det_eye: np.ndarray,
    det_right: np.ndarray,
    det_score: np.ndarray,
    det_box: np.ndarray,
    det_kp2d: np.ndarray,
    det_j3d_cam: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray | None,
    baseline: float,
    n_frames: int,
    img_w: int,
    img_h: int,
    cfg: FitterConfig | None = None,
) -> dict[str, Any]:
    """Run stereo epipolar matching, `stereo_turn`, 63x63 Gauss-Newton IK, and temporal filtering."""
    if cfg is None:
        cfg = FitterConfig()
    K_l = np.asarray(K_l, dtype=np.float64)
    K_r = K_l.copy() if K_r is None else np.asarray(K_r, dtype=np.float64)

    det_frame = np.asarray(det_frame, dtype=np.int64)
    det_eye = np.asarray(det_eye, dtype=np.int8)
    det_right = np.asarray(det_right, dtype=bool)
    det_score = np.asarray(det_score, dtype=np.float32)
    det_box = np.asarray(det_box, dtype=np.float32)
    det_kp2d = np.asarray(det_kp2d, dtype=np.float32)
    det_j3d_cam = np.asarray(det_j3d_cam, dtype=np.float32)

    frame_l: list[list[int]] = [[] for _ in range(n_frames)]
    frame_r: list[list[int]] = [[] for _ in range(n_frames)]
    for i in range(det_frame.shape[0]):
        f = int(det_frame[i])
        if 0 <= f < n_frames:
            if det_eye[i] == 0:
                frame_l[f].append(i)
            else:
                frame_r[f].append(i)

    per_frame_obs: list[list[dict[str, Any]]] = []
    for f in range(n_frames):
        obs = _match_frame_post_dedup(
            f,
            np.asarray(frame_l[f], dtype=np.int64),
            np.asarray(frame_r[f], dtype=np.int64),
            det_right,
            det_score,
            det_box,
            det_kp2d,
            det_j3d_cam,
            K_l,
            K_r,
            float(baseline),
            cfg,
        )
        per_frame_obs.append(obs)

    tracklets = _link_tracklets(per_frame_obs, cfg)
    tracklets = _bridge_and_join_tracklets(tracklets, cfg)
    slots = _assign_tracklets(tracklets, n_frames)

    # 1) Robust wearer-pooled MANO-15 scale (`size_keep` best-fitting stereo frames)
    target_mano15: list[float | None] = [None, None]
    n_scale_frames: list[int] = [0, 0]
    for side in range(2):
        st_obs = [ob for ob in slots[side] if ob is not None and ob["is_stereo"]]
        all_obs = [ob for ob in slots[side] if ob is not None]
        if len(st_obs) >= 5:
            sz_arr = np.array([ob["sc_fit"] * max(ob["pred_mano15"], 1e-6) for ob in st_obs], dtype=np.float64)
            res_arr = np.array([ob["rms_fit"] for ob in st_obs], dtype=np.float64) / np.maximum(sz_arr, 1e-6)
            keep = res_arr <= np.quantile(res_arr, cfg.size_keep)
            if not np.any(keep):
                keep = np.ones(len(st_obs), dtype=bool)
            target_mano15[side] = float(np.median(sz_arr[keep]))
            n_scale_frames[side] = int(np.sum(keep))
        elif st_obs:
            sz_arr = np.array([ob["sc_fit"] * max(ob["pred_mano15"], 1e-6) for ob in st_obs], dtype=np.float64)
            target_mano15[side] = float(np.median(sz_arr))
            n_scale_frames[side] = len(st_obs)
        elif all_obs:
            target_mano15[side] = float(np.median([max(ob["pred_mano15"], 1e-6) for ob in all_obs]))
            n_scale_frames[side] = 0

    have_scales = [(x, n) for x, n in zip(target_mano15, n_scale_frames) if x is not None and n >= 5]
    if have_scales:
        pooled = float(np.exp(sum(np.log(x) * n for x, n in have_scales) / sum(n for _, n in have_scales)))
        for side in range(2):
            if target_mano15[side] is not None:
                target_mano15[side] = pooled
    else:
        fallback_sz = next((x for x in target_mano15 if x is not None), None)
        if fallback_sz is not None:
            for side in range(2):
                if target_mano15[side] is None and any(ob is not None for ob in slots[side]):
                    target_mano15[side] = fallback_sz

    # 2) Finger-only `BONE_GROUPS` ratios + placement + batched 63x63 Gauss-Newton IK
    joints = np.zeros((n_frames, 2, 21, 3), dtype=np.float64)
    conf = np.zeros((n_frames, 2), dtype=np.float32)
    valid = np.zeros((n_frames, 2), dtype=bool)
    stereo = np.zeros((n_frames, 2), dtype=bool)
    reproj_px = np.full((n_frames, 2, 2), np.nan, dtype=np.float32)
    orion_cz = np.full((n_frames, 2), np.nan, dtype=np.float64)
    has_orion_z = np.zeros((n_frames, 2), dtype=bool)
    obs_uv = np.full((n_frames, 2, 2, 21, 2), np.nan, dtype=np.float64)
    obs_w = np.zeros((n_frames, 2, 2, 21), dtype=np.float64)
    per_side_bones: list[np.ndarray | None] = [None, None]

    sigma_px, sigma_lat, sigma_z, sigma_bone = cfg.ik_regs

    for side in range(2):
        t_sz = target_mano15[side]
        if t_sz is None:
            continue

        st_obs = [ob for ob in slots[side] if ob is not None and ob["is_stereo"]]
        if len(st_obs) >= 3:
            rel_st = np.stack([ob["rel"] for ob in st_obs], axis=0)
            sc_st = t_sz / np.maximum([ob["pred_mano15"] for ob in st_obs], 1e-6)
            tri_st = np.stack([ob["tri_pts"] for ob in st_obs], axis=0)
            ok_st = np.stack([ob["tri_ok"] for ob in st_obs], axis=0)
            group_ratios = finger_bone_ratios(rel_st, sc_st, tri_st, ok_st)
        else:
            group_ratios = {"proximal": 1.0, "middle": 1.0, "distal": 1.0}

        placed_frames: list[int] = []
        placed_j3: list[np.ndarray] = []
        placed_uv_l: list[np.ndarray] = []
        placed_uv_r: list[np.ndarray] = []
        placed_w_l: list[np.ndarray] = []
        placed_w_r: list[np.ndarray] = []
        placed_ob: list[dict[str, Any]] = []
        placed_tz: list[float] = []

        for f, ob in enumerate(slots[side]):
            if ob is None:
                continue
            # Reject high-confidence opposite-side mono misfires inside a tracklet
            if (not ob["is_stereo"]) and (bool(ob["is_right"]) != bool(side == 1)) and abs(float(ob["vote"])) > 0.55:
                continue

            sh = t_sz / max(float(ob["pred_mano15"]), 1e-6)
            rel = restretch_fingers(ob["rel"] * sh, group_ratios)

            if ob["is_stereo"]:
                t, el, er = fit_translation(
                    rel,
                    ob["uv_l"],
                    K_l,
                    rel_r=rel,
                    uv_r=ob["uv_r"],
                    K_r=K_r,
                    baseline=float(baseline),
                    iters=8,
                )
                err = 0.5 * (el + er)
            elif ob["uv_l"] is not None:
                t, el, er = fit_translation(rel, ob["uv_l"], K_l, iters=8)
                err = el
            else:
                t, el, er = fit_translation(
                    rel,
                    None,
                    K_l,
                    rel_r=rel,
                    uv_r=ob["uv_r"],
                    K_r=K_r,
                    baseline=float(baseline),
                    iters=8,
                )
                err = er

            lim = _px_limit(bool(ob["is_stereo"]), float(t[2]), cfg)
            # Allow slightly wider pre-IK margin so 63x63 IK can snap foreshortened phalanges onto 2D keypoints
            if (not np.isfinite(err)) or err > lim * 1.35 or not (cfg.min_depth_m <= float(t[2]) <= cfg.max_depth_m):
                continue

            placed_frames.append(f)
            placed_j3.append(rel + t[None, :])
            has_l = ob["uv_l"] is not None
            has_r = ob["uv_r"] is not None
            placed_uv_l.append(ob["uv_l"] if has_l else np.zeros((21, 2), dtype=np.float64))
            placed_uv_r.append(ob["uv_r"] if has_r else np.zeros((21, 2), dtype=np.float64))
            placed_w_l.append(np.ones(21, dtype=np.float64) if has_l else np.zeros(21, dtype=np.float64))
            placed_w_r.append(np.ones(21, dtype=np.float64) if has_r else np.zeros(21, dtype=np.float64))
            placed_ob.append(ob)
            placed_tz.append(float(t[2]))

        if not placed_frames:
            continue

        J_init = np.stack(placed_j3, axis=0)
        uvL_b = np.stack(placed_uv_l, axis=0)
        uvR_b = np.stack(placed_uv_r, axis=0)
        wL_b = np.stack(placed_w_l, axis=0)
        wR_b = np.stack(placed_w_r, axis=0)

        st_mask_b = np.array([ob["is_stereo"] for ob in placed_ob], dtype=bool)
        ref_src = J_init[st_mask_b] if np.any(st_mask_b) else J_init
        ref_bones_20 = np.median(bone_lengths(ref_src), axis=0)
        per_side_bones[side] = ref_bones_20

        J_ik = refine_ik_batch(
            J_init,
            uvL_b,
            uvR_b,
            wL_b,
            wR_b,
            K_l,
            K_r,
            float(baseline),
            ref_bones_20,
            sigma_px=sigma_px,
            sigma_lat=sigma_lat,
            sigma_z=sigma_z,
            sigma_bone=sigma_bone,
            iters=4,
            huber_px=6.0,
        )

        # Evaluate post-IK median reprojection error and enforce placement gate
        pL = project(J_ik, K_l)
        ptsR = J_ik.copy()
        ptsR[..., 0] -= float(baseline)
        pR = project(ptsR, K_r)

        for idx_p, f in enumerate(placed_frames):
            ob = placed_ob[idx_p]
            has_l = wL_b[idx_p, 0] > 0
            has_r = wR_b[idx_p, 0] > 0
            el_f = float(np.median(np.linalg.norm(pL[idx_p] - uvL_b[idx_p], axis=1))) if has_l else float("nan")
            er_f = float(np.median(np.linalg.norm(pR[idx_p] - uvR_b[idx_p], axis=1))) if has_r else float("nan")
            err_f = 0.5 * (el_f + er_f) if (has_l and has_r) else (el_f if has_l else er_f)
            z_f = float(J_ik[idx_p, 0, 2])
            if (not np.isfinite(err_f)) or err_f > _px_limit(bool(ob["is_stereo"]), placed_tz[idx_p], cfg):
                continue
            if not (cfg.min_depth_m <= z_f <= cfg.max_depth_m):
                continue

            joints[f, side] = J_ik[idx_p]
            conf[f, side] = float(ob["score"])
            valid[f, side] = True
            stereo[f, side] = bool(ob["is_stereo"])
            reproj_px[f, side, 0] = np.float32(el_f)
            reproj_px[f, side, 1] = np.float32(er_f)
            orion_cz[f, side] = float(ob["orion_cz"])
            has_orion_z[f, side] = bool(np.isfinite(ob["orion_cz"]))
            if has_l:
                obs_uv[f, side, 0] = uvL_b[idx_p]
                obs_w[f, side, 0] = 1.0
            if has_r:
                obs_uv[f, side, 1] = uvR_b[idx_p]
                obs_w[f, side, 1] = 1.0

    # 3) Temporal depth anchoring, jump removal, Savitzky-Golay smoothing, depth-join, and safe gap fill
    for side in range(2):
        joints[:, side] = hybrid_mono_depth(
            joints[:, side],
            valid[:, side],
            stereo[:, side],
            orion_cz[:, side],
            has_orion_z[:, side],
            window=10,
        )

    valid, _ = reject_flips(joints[:, :, 0], valid, min_sep_m=0.06)
    fix_swaps(joints, conf, valid, stereo, reproj_px, margin_m=0.05)

    filled = np.zeros((n_frames, 2), dtype=bool)
    vel_drops = 0
    outlier_drops = 0
    iso_drops = 0
    far_drops = 0

    for side in range(2):
        valid[:, side], vd = hampel_wrist(joints[:, side, 0], valid[:, side], half=3, max_dev_m=cfg.hampel_m)
        valid[:, side], od = drop_outlier_runs(
            joints[:, side],
            valid[:, side],
            stereo[:, side],
            max_z=cfg.max_depth_m,
            min_z=cfg.min_depth_m,
        )
        valid[:, side], idr = drop_isolated(
            valid[:, side],
            stereo[:, side],
            min_len=3,
            wrists=joints[:, side, 0],
            max_len_stranded=6,
            max_gap=10,
            max_step_m=cfg.fill_max_step_m,
        )
        valid[:, side], fd = drop_short_far(
            joints[:, side],
            valid[:, side],
            stereo[:, side],
            far_z=cfg.short_far_z,
            min_len=cfg.short_far_min_len,
        )

        if cfg.smooth_window >= 3:
            joints[:, side] = smooth_runs(joints[:, side], valid[:, side], window=cfg.smooth_window, order=2)

        joints[:, side], _ = depth_join(
            joints[:, side],
            valid[:, side],
            stereo[:, side],
            max_gap=10,
            ramp=15,
            max_dz=0.25,
            max_step_m=cfg.fill_max_step_m,
            link_gate_m=0.05,
        )

        joints[:, side], valid[:, side], filled[:, side] = fill_gaps(
            joints[:, side],
            valid[:, side],
            max_gap=cfg.fill_max_gap,
            bone_target=per_side_bones[side],
            max_step_m=cfg.fill_max_step_m,
            K=K_l,
            img_w=img_w,
            img_h=img_h,
        )
        vel_drops += vd
        outlier_drops += od
        iso_drops += idr
        far_drops += fd

    # Recompute final overlay reprojection error on smoothed joints and local bone quaternions
    for side in range(2):
        m_l = valid[:, side] & (obs_w[:, side, 0, 0] > 0)
        if np.any(m_l):
            p_l = project(joints[m_l, side], K_l)
            reproj_px[m_l, side, 0] = np.median(np.linalg.norm(p_l - obs_uv[m_l, side, 0], axis=-1), axis=-1).astype(np.float32)
        m_r = valid[:, side] & (obs_w[:, side, 1, 0] > 0)
        if np.any(m_r):
            pts_r = joints[m_r, side].copy()
            pts_r[..., 0] -= float(baseline)
            p_r = project(pts_r, K_r)
            reproj_px[m_r, side, 1] = np.median(np.linalg.norm(p_r - obs_uv[m_r, side, 1], axis=-1), axis=-1).astype(np.float32)

    quat = np.zeros((n_frames, 2, 21, 4), dtype=np.float32)
    for side in range(2):
        is_r = side == 1
        for f in np.where(valid[:, side])[0]:
            quat[f, side] = mat_to_quat(joint_frames(joints[f, side], is_right=is_r))

    stereo &= valid
    filled &= valid
    joints[~valid] = 0.0
    conf[~valid] = 0.0
    reproj_px[~valid] = np.nan

    err_vals = reproj_px[valid]
    err_finite = err_vals[np.isfinite(err_vals)]
    stats = {
        "n_frames": int(n_frames),
        "n_valid_left": int(valid[:, 0].sum()),
        "n_valid_right": int(valid[:, 1].sum()),
        "n_stereo_left": int(stereo[:, 0].sum()),
        "n_stereo_right": int(stereo[:, 1].sum()),
        "n_filled_left": int(filled[:, 0].sum()),
        "n_filled_right": int(filled[:, 1].sum()),
        "n_tracklets": int(len(tracklets)),
        "dropped_vel": int(vel_drops),
        "dropped_outlier": int(outlier_drops),
        "dropped_isolated": int(iso_drops),
        "dropped_short_far": int(far_drops),
        "median_reproj_px": float(np.median(err_finite)) if err_finite.size > 0 else float("nan"),
    }

    return {
        "joints": joints.astype(np.float32),
        "quat": quat,
        "conf": conf,
        "valid": valid,
        "stereo": stereo,
        "filled": filled,
        "reproj_px": reproj_px,
        "stats": stats,
        "bone_lengths": per_side_bones,
    }
