"""Vectorized 3D hand geometry, stereo triangulation, 63x63 Gauss-Newton IK, and temporal filtering."""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import savgol_filter

from orion.constants import HAND_PARENTS


BONE_PARENTS = np.asarray(HAND_PARENTS[1:], dtype=np.int64)
BONE_CHILDREN = np.arange(1, 21, dtype=np.int64)
PALM_IDS = np.asarray([0, 1, 5, 9, 13, 17], dtype=np.int64)

# MANO's 15 non-root phalange/thumb bones used for robust stereo hand-scale pooling.
MANO15_BONES: tuple[tuple[int, int], ...] = (
    (1, 2), (2, 3), (3, 4),
    (5, 6), (6, 7), (7, 8),
    (9, 10), (10, 11), (11, 12),
    (13, 14), (14, 15), (15, 16),
    (17, 18), (18, 19), (19, 20),
)

# Finger phalanges grouped by anatomical segment (child joint indices).
# Palm rays and thumb keep the 3D network's proportions so wrist placement stays anchored.
BONE_GROUPS: dict[str, list[int]] = {
    "proximal": [6, 10, 14, 18],
    "middle": [7, 11, 15, 19],
    "distal": [8, 12, 16, 20],
}


def project(pts: np.ndarray, K: np.ndarray, min_z: float = 1e-3) -> np.ndarray:
    """Project 3D camera-space points `(..., 3)` using intrinsics `K` `(3, 3)`."""
    pts = np.asarray(pts, dtype=np.float64)
    z = np.maximum(pts[..., 2], min_z)
    u = K[0, 0] * (pts[..., 0] / z) + K[0, 2]
    v = K[1, 1] * (pts[..., 1] / z) + K[1, 2]
    return np.stack([u, v], axis=-1)


def triangulate(
    uv_l: np.ndarray,
    uv_r: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    baseline: float,
    min_disp: float = 1e-4,
) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate corresponding rectified stereo pixels `(..., 2)` -> `(pts3d, valid)`."""
    uv_l = np.asarray(uv_l, dtype=np.float64)
    uv_r = np.asarray(uv_r, dtype=np.float64)
    xl = (uv_l[..., 0] - K_l[0, 2]) / K_l[0, 0]
    xr = (uv_r[..., 0] - K_r[0, 2]) / K_r[0, 0]
    yl = (uv_l[..., 1] - K_l[1, 2]) / K_l[1, 1]
    yr = (uv_r[..., 1] - K_r[1, 2]) / K_r[1, 1]

    disp_norm = xl - xr
    valid = disp_norm > min_disp
    safe_disp = np.where(valid, disp_norm, 1.0)
    z = baseline / safe_disp
    x = xl * z
    y = 0.5 * (yl + yr) * z
    pts = np.stack([x, y, z], axis=-1)
    pts = np.where(valid[..., None], pts, 0.0)
    return pts, valid


def hand_size(joints: np.ndarray) -> np.ndarray | float:
    """Return wrist-to-middle-MCP scale (`||j[9] - j[0]||`) in meters."""
    joints = np.asarray(joints, dtype=np.float64)
    return np.linalg.norm(joints[..., 9, :] - joints[..., 0, :], axis=-1)


def mano15_size(joints: np.ndarray) -> np.ndarray | float:
    """Return sum of MANO's 15 finger/thumb bone lengths in meters `(..., 21, 3) -> (...)`."""
    joints = np.asarray(joints, dtype=np.float64)
    return sum(np.linalg.norm(joints[..., b, :] - joints[..., a, :], axis=-1) for a, b in MANO15_BONES)


def bone_lengths(joints: np.ndarray) -> np.ndarray:
    """Compute the 20 bone lengths `(..., 20)` ordered by child joint `1..20`."""
    joints = np.asarray(joints, dtype=np.float64)
    return np.linalg.norm(joints[..., BONE_CHILDREN, :] - joints[..., BONE_PARENTS, :], axis=-1)


def bone_ratios(joints: np.ndarray) -> np.ndarray:
    """Return 20 normalized bone ratios `(20,)` relative to `hand_size`."""
    lens = bone_lengths(joints)
    sz = np.maximum(hand_size(joints), 1e-6)
    return lens / np.expand_dims(sz, axis=-1)


def finger_bone_ratios(
    rel_shapes: np.ndarray,
    scales: np.ndarray,
    tri_pts: np.ndarray,
    tri_ok: np.ndarray,
    max_tilt: float = 0.30,
    min_n: int = 30,
) -> dict[str, float]:
    """Measure seen-over-model bone ratio per finger segment group from flat-in-image stereo bones."""
    out: dict[str, float] = {}
    for name, js in BONE_GROUPS.items():
        ratios_list = []
        for j in js:
            p = HAND_PARENTS[j]
            vm = scales[:, None] * (rel_shapes[:, j] - rel_shapes[:, p])
            lm = np.linalg.norm(vm, axis=-1)
            ok = tri_ok[:, j] & tri_ok[:, p]
            seen = np.where(ok, np.linalg.norm(tri_pts[:, j, :2] - tri_pts[:, p, :2], axis=-1), np.nan)
            flat = np.isfinite(seen) & (np.abs(vm[:, 2]) < max_tilt * lm) & (lm > 1e-4)
            if np.any(flat):
                denom = np.maximum(np.linalg.norm(vm[flat, :2], axis=-1), 1e-6)
                ratios_list.append(seen[flat] / denom)
        if ratios_list:
            r_all = np.concatenate(ratios_list)
            out[name] = float(np.clip(np.median(r_all), 0.75, 1.35)) if len(r_all) >= min_n else 1.0
        else:
            out[name] = 1.0
    return out


def restretch_fingers(rel_joints: np.ndarray, group_ratios: dict[str, float]) -> np.ndarray:
    """Scale only the 12 finger phalanges in `BONE_GROUPS` along their directions from the wrist outward."""
    k = np.ones(21, dtype=np.float64)
    for name, js in BONE_GROUPS.items():
        k[js] = float(group_ratios.get(name, 1.0))
    src = np.asarray(rel_joints, dtype=np.float64)
    src = src - src[..., :1, :]
    out = src.copy()
    for j in range(1, 21):
        p = HAND_PARENTS[j]
        out[..., j, :] = out[..., p, :] + k[j] * (src[..., j, :] - src[..., p, :])
    return out


def restretch(rel_joints: np.ndarray, target_bones: np.ndarray) -> np.ndarray:
    """Re-scale relative joint tree `rel_joints (21, 3)` to match `target_bones (20,)`."""
    out = np.asarray(rel_joints, dtype=np.float64).copy()
    out = out - out[:1]
    dirs = np.zeros((20, 3), dtype=np.float64)
    for idx in range(20):
        c = BONE_CHILDREN[idx]
        p = BONE_PARENTS[idx]
        vec = out[c] - out[p]
        nrm = float(np.linalg.norm(vec))
        dirs[idx] = vec / nrm if nrm > 1e-8 else np.array([0.0, 0.0, 0.0], dtype=np.float64)
    for idx in range(20):
        c = BONE_CHILDREN[idx]
        p = BONE_PARENTS[idx]
        out[c] = out[p] + dirs[idx] * float(target_bones[idx])
    return out


def restore_bones(joints: np.ndarray, target_bones: np.ndarray) -> np.ndarray:
    """Keep wrist `joints[0]` and bone directions while enforcing `target_bones (20,)`."""
    joints = np.asarray(joints, dtype=np.float64)
    root = joints[:1].copy()
    rel = restretch(joints - root, target_bones)
    return root + rel


def similarity_fit(
    src: np.ndarray,
    dst: np.ndarray,
    weights: np.ndarray | None = None,
    allow_scale: bool = False,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Weighted Umeyama / Kabsch alignment solving `s * R @ src.T + t ≈ dst.T`."""
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    if weights is None:
        w = np.ones(src.shape[0], dtype=np.float64)
    else:
        w = np.maximum(np.asarray(weights, dtype=np.float64), 0.0)
    w_sum = max(float(w.sum()), 1e-9)
    wn = w / w_sum

    mu_s = (wn[:, None] * src).sum(axis=0)
    mu_d = (wn[:, None] * dst).sum(axis=0)
    sc = src - mu_s
    dc = dst - mu_d

    cov = (sc * wn[:, None]).T @ dc
    U, S, Vt = np.linalg.svd(cov)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0.0 else -1.0])
    R = Vt.T @ D @ U.T

    if allow_scale:
        var_s = float((wn * np.sum(sc * sc, axis=1)).sum())
        scale = float(np.sum(S * np.diag(D)) / max(var_s, 1e-9))
    else:
        scale = 1.0
    t = mu_d - scale * (R @ mu_s)
    return R, scale, t


def similarity_fit_residual(src: np.ndarray, dst: np.ndarray) -> tuple[float, float]:
    """Return `(scale, rms_residual_m)` between `src (N, 3)` and `dst (N, 3)` under Umeyama fit."""
    R, scale, t = similarity_fit(src, dst, allow_scale=True)
    aligned = scale * (src @ R.T) + t[None, :]
    rms = float(np.sqrt(np.mean(np.sum((dst - aligned) ** 2, axis=1))))
    return scale, rms


def stereo_turn_pair(
    rel_l: np.ndarray,
    rel_r: np.ndarray,
    uv_l: np.ndarray,
    uv_r: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    baseline: float,
    max_deg: float = 40.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient left/right 3D relative hands onto their stereo-triangulated 21-joint cloud (`<= max_deg`)."""
    dy_med = float(np.median(np.abs(uv_l[:, 1] - uv_r[:, 1])))
    if dy_med > 12.0:
        return rel_l, rel_r
    tri_pts, tri_ok = triangulate(uv_l, uv_r, K_l, K_r, baseline, min_disp=2.0 / max(float(K_l[0, 0]), 1.0))
    if not np.all(tri_ok):
        return rel_l, rel_r

    out_l = rel_l.copy()
    out_r = rel_r.copy()
    for src, dst_arr in ((rel_l, out_l), (rel_r, out_r)):
        R, _, _ = similarity_fit(src, tri_pts, allow_scale=False)
        cos_ang = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
        deg = float(np.degrees(np.arccos(cos_ang)))
        if deg <= max_deg:
            dst_arr[:] = (src - src[:1]) @ R.T
    return out_l, out_r


def fit_translation(
    rel_l: np.ndarray,
    uv_l: np.ndarray | None,
    K_l: np.ndarray,
    rel_r: np.ndarray | None = None,
    uv_r: np.ndarray | None = None,
    K_r: np.ndarray | None = None,
    baseline: float = 0.0,
    weights: np.ndarray | None = None,
    z_prior: float | None = None,
    z_prior_w: float = 0.0,
    iters: int = 8,
    huber_px: float = 4.0,
) -> tuple[np.ndarray, float, float]:
    """Robust Huber Gauss-Newton fit of camera-space 3D wrist translation.

    Returns `(root_t (3,), left_median_px, right_median_px)`.
    """
    w_base = np.ones(21, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    A_rows = []
    b_rows = []

    def _add_linear(rel: np.ndarray, uv: np.ndarray, K: np.ndarray, cam_dx: float) -> None:
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        for j in range(21):
            wj = max(float(w_base[j]), 0.0)
            if wj <= 0.0:
                continue
            ux = (float(uv[j, 0]) - cx) / fx
            vy = (float(uv[j, 1]) - cy) / fy
            rx, ry, rz = float(rel[j, 0]) - cam_dx, float(rel[j, 1]), float(rel[j, 2])
            A_rows.append([-wj, 0.0, wj * ux])
            b_rows.append(wj * (rx - ux * rz))
            A_rows.append([0.0, -wj, wj * vy])
            b_rows.append(wj * (ry - vy * rz))

    if uv_l is not None:
        _add_linear(rel_l, uv_l, K_l, 0.0)
    if uv_r is not None and rel_r is not None and K_r is not None:
        _add_linear(rel_r, uv_r, K_r, baseline)

    A = np.asarray(A_rows, dtype=np.float64)
    b = np.asarray(b_rows, dtype=np.float64)
    if z_prior is not None and z_prior_w > 0.0:
        zw = z_prior_w
        A = np.vstack([A, [[0.0, 0.0, zw]]])
        b = np.concatenate([b, [zw * float(z_prior)]])

    MtM = A.T @ A + 1e-9 * np.eye(3)
    t = np.linalg.solve(MtM, A.T @ b).astype(np.float64)
    if not np.all(np.isfinite(t)) or t[2] <= 0.05:
        t = np.array([0.0, 0.0, 0.4], dtype=np.float64)
    t[2] = float(np.clip(t[2], 0.05, 4.0))

    h_l = w_base.copy()
    h_r = w_base.copy()

    for _ in range(iters):
        J_parts = []
        r_parts = []

        def _build_eye(rel: np.ndarray, uv: np.ndarray, w_eff: np.ndarray, K: np.ndarray, cam_dx: float) -> None:
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            pts = rel + t[None, :]
            x = pts[:, 0] - cam_dx
            y = pts[:, 1]
            z = np.maximum(pts[:, 2], 1e-4)
            ru = (fx * (x / z) + cx - uv[:, 0]) * w_eff
            rv = (fy * (y / z) + cy - uv[:, 1]) * w_eff
            Ju = np.stack([fx / z, np.zeros(21), -fx * x / (z * z)], axis=-1) * w_eff[:, None]
            Jv = np.stack([np.zeros(21), fy / z, -fy * y / (z * z)], axis=-1) * w_eff[:, None]
            r_parts.append(np.concatenate([ru, rv]))
            J_parts.append(np.vstack([Ju, Jv]))

        if uv_l is not None:
            _build_eye(rel_l, uv_l, h_l, K_l, 0.0)
        if uv_r is not None and rel_r is not None and K_r is not None:
            _build_eye(rel_r, uv_r, h_r, K_r, baseline)

        J_mat = np.vstack(J_parts)
        r_vec = np.concatenate(r_parts)
        if z_prior is not None and z_prior_w > 0.0:
            zw = z_prior_w * 50.0
            J_mat = np.vstack([J_mat, [[0.0, 0.0, zw]]])
            r_vec = np.concatenate([r_vec, [zw * (t[2] - float(z_prior))]])

        H = J_mat.T @ J_mat + 1e-6 * np.eye(3)
        dp = -np.linalg.solve(H, J_mat.T @ r_vec)
        t = t + dp
        t[2] = float(np.clip(t[2], 0.05, 4.0))

        if huber_px > 0.0:
            if uv_l is not None:
                e_l = np.linalg.norm(project(rel_l + t[None, :], K_l) - uv_l, axis=1)
                h_l = w_base * np.sqrt(np.minimum(1.0, huber_px / np.maximum(e_l, 1e-6)))
            if uv_r is not None and rel_r is not None and K_r is not None:
                pts_r = rel_r + t[None, :]
                pts_r[:, 0] -= baseline
                e_r = np.linalg.norm(project(pts_r, K_r) - uv_r, axis=1)
                h_r = w_base * np.sqrt(np.minimum(1.0, huber_px / np.maximum(e_r, 1e-6)))

        if float(np.linalg.norm(dp)) < 1e-6:
            break

    err_l = float("nan")
    if uv_l is not None:
        pl = project(rel_l + t[None, :], K_l)
        mask_l = w_base > 0
        if np.any(mask_l):
            err_l = float(np.median(np.linalg.norm(pl[mask_l] - uv_l[mask_l], axis=1)))

    err_r = float("nan")
    if uv_r is not None and rel_r is not None and K_r is not None:
        pts_r = rel_r + t[None, :]
        pts_r[:, 0] -= baseline
        pr = project(pts_r, K_r)
        mask_r = w_base > 0
        if np.any(mask_r):
            err_r = float(np.median(np.linalg.norm(pr[mask_r] - uv_r[mask_r], axis=1)))

    return t, err_l, err_r


def refine_ik_batch(
    joints_batch: np.ndarray,
    uv_l: np.ndarray,
    uv_r: np.ndarray,
    w_l: np.ndarray,
    w_r: np.ndarray,
    K_l: np.ndarray,
    K_r: np.ndarray,
    baseline: float,
    ref_bones_20: np.ndarray,
    sigma_px: float = 3.0,
    sigma_lat: float = 0.010,
    sigma_z: float = 0.005,
    sigma_bone: float = 0.002,
    iters: int = 4,
    huber_px: float | None = 6.0,
) -> np.ndarray:
    """Coupled 63x63 Gauss-Newton stereo IK batched over `F` frames (`(F, 21, 3)`).

    Moves all 21 joints jointly onto the 2D keypoints in every eye that observed them while
    anchoring each joint near its placed 3D prior (`sigma_lat` laterally, `sigma_z` in depth)
    and preserving bone lengths (`sigma_bone`).
    """
    F = int(joints_batch.shape[0])
    if F == 0:
        return joints_batch.copy()

    M = np.asarray(joints_batch, dtype=np.float64).copy()
    X = M.copy()
    prior = np.tile(np.array([1.0 / (sigma_lat ** 2), 1.0 / (sigma_lat ** 2), 1.0 / (sigma_z ** 2)]), 21)
    inv_bone_var = 1.0 / (sigma_bone ** 2)
    inv_px_var = 1.0 / (sigma_px ** 2)
    diag_idx = np.arange(63)

    eyes = (
        (np.asarray(uv_l, dtype=np.float64), np.asarray(w_l, dtype=np.float64), K_l, 0.0),
        (np.asarray(uv_r, dtype=np.float64), np.asarray(w_r, dtype=np.float64), K_r, float(baseline)),
    )

    for _ in range(iters):
        H = np.zeros((F, 63, 63), dtype=np.float64)
        g = np.zeros((F, 63), dtype=np.float64)

        for uv, w, K, tx in eyes:
            fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
            x = X[..., 0] - tx
            y = X[..., 1]
            z = np.maximum(X[..., 2], 1e-3)
            r = np.stack([fx * (x / z) + cx - uv[..., 0], fy * (y / z) + cy - uv[..., 1]], axis=-1)
            Jac = np.zeros((F, 21, 2, 3), dtype=np.float64)
            Jac[..., 0, 0] = fx / z
            Jac[..., 0, 2] = -fx * x / (z * z)
            Jac[..., 1, 1] = fy / z
            Jac[..., 1, 2] = -fy * y / (z * z)

            wj = np.clip(w, 0.0, 1.0)
            if huber_px is not None and huber_px > 0.0:
                e = np.linalg.norm(r, axis=-1)
                wj = wj * np.minimum(1.0, huber_px / np.maximum(e, 1e-6))
            ww = wj[..., None, None] * inv_px_var
            blk = np.einsum("fjki,fjkl->fjil", Jac * ww, Jac)
            gj = np.einsum("fjki,fjk->fji", Jac * ww, r)
            for j in range(21):
                sl = slice(3 * j, 3 * j + 3)
                H[:, sl, sl] += blk[:, j]
                g[:, sl] += gj[:, j]

        H[:, diag_idx, diag_idx] += prior
        g += (X - M).reshape(F, 63) * prior

        for idx_b in range(20):
            j = int(BONE_CHILDREN[idx_b])
            p = int(BONE_PARENTS[idx_b])
            ref_len = float(ref_bones_20[idx_b])
            d = X[:, j] - X[:, p]
            n = np.maximum(np.linalg.norm(d, axis=1), 1e-9)
            u = d / n[:, None]
            rb = (n - ref_len) * inv_bone_var
            uu = np.einsum("fi,fk->fik", u, u) * inv_bone_var
            jj = slice(3 * j, 3 * j + 3)
            pp = slice(3 * p, 3 * p + 3)
            H[:, jj, jj] += uu
            H[:, pp, pp] += uu
            H[:, jj, pp] -= uu
            H[:, pp, jj] -= uu
            g[:, jj] += u * rb[:, None]
            g[:, pp] -= u * rb[:, None]

        step = np.linalg.solve(H, g[..., None])[..., 0].reshape(F, 21, 3)
        X = X - step

    return X


def refine_ik(
    joints_init: np.ndarray,
    uv_l: np.ndarray | None,
    K_l: np.ndarray,
    uv_r: np.ndarray | None,
    K_r: np.ndarray | None,
    baseline: float,
    target_bones: np.ndarray,
    reg_rot: float = 3.0,
    reg_disp: float = 0.010,
    reg_palm: float = 0.005,
    reg_tip: float = 0.002,
    iters: int = 4,
) -> np.ndarray:
    """Single-frame wrapper around coupled 63x63 Gauss-Newton stereo IK."""
    has_l = uv_l is not None and np.all(np.isfinite(uv_l))
    has_r = uv_r is not None and K_r is not None and np.all(np.isfinite(uv_r))
    if not has_l and not has_r:
        return np.asarray(joints_init, dtype=np.float64).copy()

    uv_l_b = np.asarray(uv_l, dtype=np.float64)[None] if has_l else np.zeros((1, 21, 2), dtype=np.float64)
    uv_r_b = np.asarray(uv_r, dtype=np.float64)[None] if has_r else np.zeros((1, 21, 2), dtype=np.float64)
    w_l_b = np.ones((1, 21), dtype=np.float64) if has_l else np.zeros((1, 21), dtype=np.float64)
    w_r_b = np.ones((1, 21), dtype=np.float64) if has_r else np.zeros((1, 21), dtype=np.float64)
    K_r_eff = K_l if K_r is None else K_r
    return refine_ik_batch(
        np.asarray(joints_init, dtype=np.float64)[None],
        uv_l_b,
        uv_r_b,
        w_l_b,
        w_r_b,
        K_l,
        K_r_eff,
        baseline,
        target_bones,
        sigma_px=reg_rot,
        sigma_lat=reg_disp,
        sigma_z=reg_palm,
        sigma_bone=reg_tip,
        iters=iters,
        huber_px=6.0,
    )[0]


def joint_frames(joints: np.ndarray, is_right: bool = True) -> np.ndarray:
    """Compute local anatomical 3x3 rotation matrices `(21, 3, 3)` for a hand skeleton."""
    joints = np.asarray(joints, dtype=np.float64)
    frames = np.repeat(np.eye(3, dtype=np.float64)[None, ...], 21, axis=0)

    def _safe_norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-8 else fallback

    palm_y = _safe_norm(joints[9] - joints[0], np.array([0.0, 1.0, 0.0]))
    across = joints[5] - joints[17] if is_right else joints[17] - joints[5]
    palm_z = _safe_norm(np.cross(across, palm_y), np.array([0.0, 0.0, 1.0]))
    palm_x = _safe_norm(np.cross(palm_y, palm_z), np.array([1.0, 0.0, 0.0]))
    palm_z = _safe_norm(np.cross(palm_x, palm_y), np.array([0.0, 0.0, 1.0]))
    frames[0] = np.stack([palm_x, palm_y, palm_z], axis=1)

    for j in range(1, 21):
        p = HAND_PARENTS[j]
        if j in (4, 8, 12, 16, 20):
            y_ax = _safe_norm(joints[j] - joints[p], frames[p, :, 1])
        else:
            child = j + 1
            y_ax = _safe_norm(joints[child] - joints[j], joints[j] - joints[p])
        ref_x = frames[0, :, 0]
        z_ax = _safe_norm(np.cross(ref_x, y_ax), frames[0, :, 2])
        x_ax = _safe_norm(np.cross(y_ax, z_ax), ref_x)
        z_ax = _safe_norm(np.cross(x_ax, y_ax), frames[0, :, 2])
        frames[j] = np.stack([x_ax, y_ax, z_ax], axis=1)

    return frames


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """Convert `(..., 3, 3)` rotation matrices to `(..., 4)` unit quaternions `[x, y, z, w]`."""
    R = np.asarray(R, dtype=np.float64)
    shape = R.shape[:-2]
    Rm = R.reshape(-1, 3, 3)
    out = np.zeros((Rm.shape[0], 4), dtype=np.float32)

    for i in range(Rm.shape[0]):
        m = Rm[i]
        tr = m[0, 0] + m[1, 1] + m[2, 2]
        if tr > 0.0:
            s = math.sqrt(tr + 1.0) * 2.0
            w = 0.25 * s
            x = (m[2, 1] - m[1, 2]) / s
            y = (m[0, 2] - m[2, 0]) / s
            z = (m[1, 0] - m[0, 1]) / s
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + m[0, 0] - m[1, 1] - m[2, 2])) * 2.0
            w = (m[2, 1] - m[1, 2]) / s
            x = 0.25 * s
            y = (m[0, 1] + m[1, 0]) / s
            z = (m[0, 2] + m[2, 0]) / s
        elif m[1, 1] > m[2, 2]:
            s = math.sqrt(max(1e-12, 1.0 + m[1, 1] - m[0, 0] - m[2, 2])) * 2.0
            w = (m[0, 2] - m[2, 0]) / s
            x = (m[0, 1] + m[1, 0]) / s
            y = 0.25 * s
            z = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(max(1e-12, 1.0 + m[2, 2] - m[0, 0] - m[1, 1])) * 2.0
            w = (m[1, 0] - m[0, 1]) / s
            x = (m[0, 2] + m[2, 0]) / s
            y = (m[1, 2] + m[2, 1]) / s
            z = 0.25 * s
        q = np.array([x, y, z, w], dtype=np.float64)
        if q[3] < 0.0:
            q = -q
        n = np.linalg.norm(q)
        out[i] = (q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])).astype(np.float32)

    return out.reshape(*shape, 4)


def runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return `(start, end)` index slices of contiguous True intervals in a 1D bool array."""
    mask = np.asarray(mask, dtype=bool)
    n = mask.shape[0]
    if n == 0:
        return []
    padded = np.concatenate([[False], mask, [False]])
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def hampel_wrist(
    wrists: np.ndarray,
    valid: np.ndarray,
    half: int = 3,
    max_dev_m: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Drop frames whose 3D wrist sits > `max_dev_m` from the median of neighboring valid frames."""
    out = valid.copy()
    n = len(wrists)
    dropped = 0
    for i in np.where(valid)[0]:
        lo, hi = max(0, int(i) - half), min(n, int(i) + half + 1)
        nb = [k for k in range(lo, hi) if k != i and valid[k]]
        if len(nb) < 2:
            continue
        med = np.median(wrists[nb], axis=0)
        if float(np.linalg.norm(wrists[i] - med)) > max_dev_m:
            out[i] = False
            dropped += 1
    return out, dropped


def vel_jump_wrist(
    joints: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    max_jump_m: float = 0.05,
    min_run: int = 3,
) -> tuple[np.ndarray, int]:
    """Backwards-compatible jump filter delegating to `hampel_wrist` at `5 cm` threshold."""
    del stereo, min_run
    return hampel_wrist(joints[:, 0], valid, half=3, max_dev_m=max_jump_m)


def hybrid_mono_depth(
    joints: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    orion_cz: np.ndarray | None = None,
    has_orion_z: np.ndarray | None = None,
    window: int = 10,
) -> np.ndarray:
    """Anchor 1-eye frames along their centroid ray to neighboring stereo depth (including 1-2 frame blinks).

    For longer unbracketed 1-eye runs (`> window // 2` from stereo), falls back to wearer-calibrated
    Orion 3D centroid depth anchored smoothly to the nearest stereo boundary.
    """
    out = joints.copy()
    sf = np.where(valid & stereo & np.isfinite(out[:, 0, 2]))[0]
    if len(sf) == 0:
        return out

    cz_st = out[sf].mean(axis=1)[:, 2]

    # Calibrate multiplicative scale ratio for Orion's direct depth on stereo frames
    has_oz = (
        orion_cz is not None
        and has_orion_z is not None
        and np.any(valid & stereo & has_orion_z & np.isfinite(orion_cz) & (orion_cz > 0.08))
    )
    alpha = 1.0
    res_st = np.zeros(len(sf), dtype=np.float64)
    if has_oz:
        assert orion_cz is not None and has_orion_z is not None
        anc = valid & stereo & has_orion_z & np.isfinite(orion_cz) & (orion_cz > 0.08)
        if int(np.sum(anc)) >= 3:
            ratios = out[anc].mean(axis=1)[:, 2] / orion_cz[anc]
            med_r = float(np.median(ratios))
            if 0.5 <= med_r <= 2.0:
                alpha = med_r
        res_st = np.where(np.isfinite(orion_cz[sf]), cz_st - alpha * orion_cz[sf], 0.0)

    for f in np.where(valid & (~stereo))[0]:
        k = int(np.searchsorted(sf, f))
        lo = sf[k - 1] if k > 0 and (f - sf[k - 1]) <= window else None
        hi = sf[k] if k < len(sf) and (sf[k] - f) <= window else None

        z_target: float | None = None
        max_shift = 0.25
        if lo is not None and hi is not None:
            w = (f - lo) / float(hi - lo)
            z_target = float((1.0 - w) * cz_st[k - 1] + w * cz_st[k])
        elif lo is not None and (f - lo) <= (window // 2):
            z_target = float(cz_st[k - 1])
        elif hi is not None and (hi - f) <= (window // 2):
            z_target = float(cz_st[k])
        elif has_oz:
            assert orion_cz is not None and has_orion_z is not None
            if has_orion_z[f] and np.isfinite(orion_cz[f]) and orion_cz[f] > 0.08:
                z_target = float(alpha * orion_cz[f])
                anchor_win = 15
                if k > 0 and (f - sf[k - 1]) <= anchor_win:
                    decay = max(0.0, 1.0 - (f - sf[k - 1]) / float(anchor_win))
                    z_target += decay * float(res_st[k - 1])
                elif k < len(sf) and (sf[k] - f) <= anchor_win:
                    decay = max(0.0, 1.0 - (sf[k] - f) / float(anchor_win))
                    z_target += decay * float(res_st[k])
                max_shift = 0.30

        if z_target is None or z_target <= 0.08 or z_target >= 1.85:
            continue
        c = out[f].mean(axis=0)
        if c[2] <= 0.05 or abs(z_target - c[2]) > max_shift:
            continue
        out[f] = out[f] + (z_target - c[2]) * (c / c[2])

    return out


def drop_outlier_runs_temporal(
    wrists: np.ndarray,
    valid: np.ndarray,
    max_len: int = 45,
    max_gap: int = 30,
    max_step_m: float = 0.04,
) -> tuple[np.ndarray, int]:
    """Drop short tracked runs that jump away from both neighboring runs while those neighbors agree."""
    out = valid.copy()
    dropped = 0
    changed = True
    while changed:
        changed = False
        rs = runs(out)
        for i in range(1, len(rs) - 1):
            (pa, pb), (a, b), (na, nb) = rs[i - 1], rs[i], rs[i + 1]
            if (b - a) > max_len or (b - a) >= min(pb - pa, nb - na) or (a - pb) > max_gap or (na - b) > max_gap:
                continue
            fits_prev = float(np.linalg.norm(wrists[a] - wrists[pb - 1])) <= max_step_m * (a - pb + 1)
            fits_next = float(np.linalg.norm(wrists[na] - wrists[b - 1])) <= max_step_m * (na - b + 1)
            across = float(np.linalg.norm(wrists[na] - wrists[pb - 1])) <= max_step_m * (na - pb + 1)
            if (not fits_prev) and (not fits_next) and across:
                out[a:b] = False
                dropped += b - a
                changed = True
                break
    return out, dropped


def drop_outlier_runs(
    joints: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    max_z: float = 1.85,
    min_z: float = 0.10,
) -> tuple[np.ndarray, int]:
    """Invalidate out-of-range depth frames and short teleport outlier islands."""
    keep = valid.copy()
    z = joints[:, 0, 2]
    bad = keep & ((z < min_z) | (z > max_z) | (~np.isfinite(z)))
    dropped = int(np.sum(bad))
    keep[bad] = False
    for a, b in runs(keep):
        if (b - a) == 1 and not stereo[a]:
            keep[a] = False
            dropped += 1
    keep, d_temp = drop_outlier_runs_temporal(joints[:, 0], keep, max_len=45, max_gap=30, max_step_m=0.04)
    return keep, dropped + d_temp


def drop_isolated(
    valid: np.ndarray,
    stereo: np.ndarray,
    min_len: int = 3,
    wrists: np.ndarray | None = None,
    max_len_stranded: int = 6,
    max_gap: int = 10,
    max_step_m: float = 0.04,
) -> tuple[np.ndarray, int]:
    """Remove isolated short mono flickers and stranded non-stereo islands that cannot bridge to neighbors."""
    keep = valid.copy()
    dropped = 0
    n = len(keep)
    for a, b in runs(keep):
        if (b - a) < min_len and not np.any(stereo[a:b]):
            keep[a:b] = False
            dropped += b - a

    if wrists is not None and n >= 20:
        rs = runs(keep)
        if len(rs) >= 2:
            for i, (a, b) in enumerate(rs):
                # Keep clip-boundary entries/exits and solid stereo runs (>= 3 stereo frames)
                if a == 0 or b == n or (b - a) > max_len_stranded or int(np.sum(stereo[a:b])) >= 3:
                    continue
                ok = False
                if i > 0:
                    _, pb = rs[i - 1]
                    g = a - pb
                    ok |= g <= max_gap and float(np.linalg.norm(wrists[a] - wrists[pb - 1])) <= max_step_m * (g + 1)
                if i + 1 < len(rs):
                    na, _ = rs[i + 1]
                    g = na - b
                    ok |= g <= max_gap and float(np.linalg.norm(wrists[na] - wrists[b - 1])) <= max_step_m * (g + 1)
                if not ok:
                    keep[a:b] = False
                    dropped += b - a
    return keep, dropped


def drop_short_far(
    joints: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    far_z: float = 1.25,
    min_len: int = 6,
) -> tuple[np.ndarray, int]:
    """Remove short far-away islands likely caused by background false positives."""
    keep = valid.copy()
    dropped = 0
    for a, b in runs(keep):
        if (b - a) < min_len and not np.any(stereo[a:b]):
            if float(np.median(joints[a:b, 0, 2])) > far_z:
                keep[a:b] = False
                dropped += b - a
    return keep, dropped


def reject_flips(wrists: np.ndarray, valid: np.ndarray, min_sep_m: float = 0.06) -> tuple[np.ndarray, list[int]]:
    """When both hand slots land within `min_sep_m` of the same physical wrist, drop the jumping duplicate."""
    acc = valid.copy()
    last: list[np.ndarray | None] = [None, None]
    dropped = [0, 0]
    for i in range(len(acc)):
        if acc[i, 0] and acc[i, 1] and float(np.linalg.norm(wrists[i, 0] - wrists[i, 1])) < min_sep_m:
            jumps = [float(np.linalg.norm(wrists[i, h] - last[h])) if last[h] is not None else None for h in (0, 1)]
            if jumps[0] is not None and jumps[1] is not None:
                bad = 0 if jumps[0] > jumps[1] else 1
            elif jumps[0] is None and jumps[1] is None:
                bad = None
            else:
                bad = 0 if jumps[0] is None else 1
            if bad is not None:
                acc[i, bad] = False
                dropped[bad] += 1
        for h in (0, 1):
            if acc[i, h]:
                last[h] = wrists[i, h]
    return acc, dropped


def fix_swaps(
    joints: np.ndarray,
    conf: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    reproj_px: np.ndarray,
    margin_m: float = 0.05,
) -> int:
    """Un-swap frames where left and right hand labels exchanged slots relative to the prior trajectory."""
    n_swaps = 0
    last: list[np.ndarray | None] = [None, None]
    for i in range(len(valid)):
        if valid[i, 0] and valid[i, 1] and last[0] is not None and last[1] is not None:
            keep_d = float(np.linalg.norm(joints[i, 0, 0] - last[0]) + np.linalg.norm(joints[i, 1, 0] - last[1]))
            swap_d = float(np.linalg.norm(joints[i, 1, 0] - last[0]) + np.linalg.norm(joints[i, 0, 0] - last[1]))
            if swap_d + margin_m < keep_d:
                joints[i] = joints[i, ::-1].copy()
                conf[i] = conf[i, ::-1].copy()
                stereo[i] = stereo[i, ::-1].copy()
                reproj_px[i] = reproj_px[i, ::-1].copy()
                n_swaps += 1
        for h in (0, 1):
            if valid[i, h]:
                last[h] = joints[i, h, 0].copy()
    return n_swaps


def smooth_runs(joints: np.ndarray, valid: np.ndarray, window: int = 7, order: int = 2) -> np.ndarray:
    """Zero-phase Savitzky-Golay smoothing on each contiguous valid run of length >= `window`."""
    if window <= 2:
        return joints.copy()
    out = joints.copy()
    for a, b in runs(valid):
        if (b - a) >= window:
            out[a:b] = savgol_filter(joints[a:b], window, order, axis=0, mode="interp")
    return out


def depth_join(
    joints: np.ndarray,
    valid: np.ndarray,
    stereo: np.ndarray,
    max_gap: int = 10,
    ramp: int = 15,
    max_dz: float = 0.25,
    max_step_m: float = 0.04,
    link_gate_m: float = 0.05,
) -> tuple[np.ndarray, int]:
    """Ramp depth smoothly along camera rays across short gaps where 1-eye/2-eye depth steps block gap-fill."""
    Jh = joints.copy()
    rs = runs(valid)
    joined = 0
    for (la, a), (e, rb) in zip(rs[:-1], rs[1:]):
        if (e - a) > max_gap:
            continue
        if float(np.linalg.norm(Jh[e, 0] - Jh[a - 1, 0])) <= max_step_m * (e - a + 1):
            continue
        zl = float(Jh[a - 1].mean(axis=0)[2])
        zr = float(Jh[e].mean(axis=0)[2])
        if zl < 0.05 or zr < 0.05 or abs(zl - zr) > max_dz:
            continue
        mL = (a - la) >= 2
        mR = (rb - e) >= 2
        if stereo[a - 1] != stereo[e]:
            if stereo[a - 1] and mR:
                tl, tr = zl, zl
            elif stereo[e] and mL:
                tl, tr = zr, zr
            else:
                continue
        elif mL and mR:
            tl = tr = 0.5 * (zl + zr)
        elif mL:
            tl, tr = zr, zr
        elif mR:
            tl, tr = zl, zl
        else:
            continue

        if float(np.linalg.norm(Jh[e, 0] * (tr / zr) - Jh[a - 1, 0] * (tl / zl))) > max_step_m * (e - a + 1):
            continue
        lo, hi = max(la, a - ramp - 1), min(rb, e + ramp + 1)
        before = Jh[lo:hi].copy()
        rl = min(ramp, a - la - 1)
        rr = min(ramp, rb - e - 1)
        for fr_arr, z_end, t_end, rm in (
            (np.arange(a - 1, a - 1 - rl, -1), zl, tl, rl),
            (np.arange(e, e + rr), zr, tr, rr),
        ):
            if rm <= 0:
                continue
            dz = t_end - z_end
            for n_i, f_i in enumerate(fr_arr):
                z_cur = float(Jh[f_i].mean(axis=0)[2])
                if z_cur > 0.05:
                    Jh[f_i] *= (z_cur + dz * (1.0 - n_i / float(rm))) / z_cur

        ok = True
        for s0, s1 in ((lo, a), (e, hi)):
            if (s1 - s0) >= 2:
                st_new = np.linalg.norm(np.diff(Jh[s0:s1, 0], axis=0), axis=1)
                st_old = np.linalg.norm(np.diff(before[s0 - lo : s1 - lo, 0], axis=0), axis=1)
                ok &= bool(np.all((st_new <= link_gate_m) | (st_new <= st_old)))
        if not ok:
            Jh[lo:hi] = before
            continue
        joined += 1
    return Jh, joined


def fill_gaps(
    joints: np.ndarray,
    valid: np.ndarray,
    max_gap: int = 5,
    bone_target: np.ndarray | None = None,
    max_step_m: float = 0.04,
    K: np.ndarray | None = None,
    img_w: int | None = None,
    img_h: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate short temporal gaps `<= max_gap` when per-frame step <= `max_step_m`."""
    out = joints.copy()
    new_valid = valid.copy()
    filled = np.zeros(valid.shape[0], dtype=bool)
    n = valid.shape[0]
    for a, b in runs(~valid):
        gap = b - a
        if gap > max_gap or a == 0 or b >= n:
            continue
        if not (valid[a - 1] and valid[b]):
            continue
        p0 = joints[a - 1]
        p1 = joints[b]
        if float(np.linalg.norm(p1[0] - p0[0])) > max_step_m * (gap + 1):
            continue
        w = (np.arange(a, b) - (a - 1)) / float(gap + 1)
        seg = (1.0 - w)[:, None, None] * p0[None] + w[:, None, None] * p1[None]
        if K is not None and img_w is not None and img_h is not None:
            uvw = project(seg, K)
            inside = (
                (uvw[..., 0] >= 0.0)
                & (uvw[..., 0] <= float(img_w))
                & (uvw[..., 1] >= 0.0)
                & (uvw[..., 1] <= float(img_h))
            ).sum(axis=1)
            if np.any(inside < 5):
                continue
        if bone_target is not None:
            for k_i in range(gap):
                seg[k_i] = restore_bones(seg[k_i], bone_target)
        out[a:b] = seg
        new_valid[a:b] = True
        filled[a:b] = True
    return out, new_valid, filled


def _one_euro_alpha(cutoff: float, dt: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-6))


def _one_euro_1d_pass(x: np.ndarray, dt: float, min_cutoff: float, beta: float, d_cutoff: float = 1.0) -> np.ndarray:
    """Single causal One-Euro filter pass over `(T, D)` array."""
    y = np.empty_like(x)
    y[0] = x[0]
    dx_hat = np.zeros_like(x[0])
    a_d = _one_euro_alpha(d_cutoff, dt)
    for i in range(1, x.shape[0]):
        dx = (x[i] - y[i - 1]) / dt
        dx_hat = a_d * dx + (1.0 - a_d) * dx_hat
        cutoff = min_cutoff + beta * np.abs(dx_hat)
        alpha = 1.0 / (1.0 + (1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))) / dt)
        y[i] = alpha * x[i] + (1.0 - alpha) * y[i - 1]
    return y


def _smooth_segment(seg: np.ndarray, dt: float, min_cutoff: float, beta: float) -> np.ndarray:
    """Zero-phase forward-backward One-Euro filter over `(T, 21, 3)`."""
    if seg.shape[0] < 3:
        return seg.copy()
    flat = seg.reshape(seg.shape[0], -1)
    fwd = _one_euro_1d_pass(flat, dt, min_cutoff, beta)
    bwd = _one_euro_1d_pass(flat[::-1], dt, min_cutoff, beta)[::-1]
    return (0.5 * (fwd + bwd)).reshape(seg.shape)


def one_euro_smooth_episode(
    joints: np.ndarray,
    valid: np.ndarray,
    fps: float = 30.0,
    min_cutoff: float = 1.5,
    beta: float = 20.0,
    jump_m: float = 0.05,
    world_R: np.ndarray | None = None,
    world_P: np.ndarray | None = None,
    world_ok: np.ndarray | None = None,
    bone_targets: tuple[np.ndarray | None, np.ndarray | None] = (None, None),
    filled: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth tracked hands `(N, 2, 21, 3)` in world or camera space."""
    out = joints.copy()
    dt = 1.0 / max(float(fps), 1.0)
    use_world = world_R is not None and world_P is not None and world_ok is not None

    for side in range(2):
        v = valid[:, side].copy()
        if not np.any(v):
            continue
        src = out[:, side].astype(np.float64)

        if use_world:
            assert world_R is not None and world_P is not None and world_ok is not None
            vw = v & world_ok
            cam_pts = src.copy()
            w_pts = np.einsum("fij,fkj->fki", world_R, cam_pts) + world_P[:, None, :]
            active_mask = vw
            work_pts = w_pts
        else:
            active_mask = v
            work_pts = src

        for a, b in runs(active_mask):
            if b - a < 2:
                continue
            sub_start = a
            for f in range(a + 1, b):
                if float(np.linalg.norm(work_pts[f, 0] - work_pts[f - 1, 0])) > jump_m:
                    if f - sub_start >= 3:
                        work_pts[sub_start:f] = _smooth_segment(work_pts[sub_start:f], dt, min_cutoff, beta)
                    sub_start = f
            if b - sub_start >= 3:
                work_pts[sub_start:b] = _smooth_segment(work_pts[sub_start:b], dt, min_cutoff, beta)

        if use_world:
            assert world_R is not None and world_P is not None and world_ok is not None
            diff_w = work_pts - world_P[:, None, :]
            sm_cam = np.einsum("fji,fkj->fki", world_R, diff_w)
            out[active_mask, side] = sm_cam[active_mask]
            cam_only = v & (~world_ok)
            for a, b in runs(cam_only):
                if b - a >= 3:
                    out[a:b, side] = _smooth_segment(out[a:b, side], dt, min_cutoff, beta)
        else:
            out[active_mask, side] = work_pts[active_mask]

        # Restore bones only on linearly filled frames when `filled` mask is supplied so 63x63 IK fit is preserved
        target_b = bone_targets[side]
        restore_mask = (v & filled[:, side]) if filled is not None else (v if target_b is not None else np.zeros_like(v))
        if np.any(restore_mask):
            if target_b is None:
                pts_v = out[v, side]
                if pts_v.shape[0] > 0:
                    target_b = np.median(bone_lengths(pts_v), axis=0)
            if target_b is not None:
                for f in np.where(restore_mask)[0]:
                    out[f, side] = restore_bones(out[f, side], target_b)

    return out.astype(np.float32)
