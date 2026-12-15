"""Stage 4: DeepV Graph Merging (Paper Sec. 3.4, Fig. 13) + Vector-Space Rigid Deskew +
All-Length Ink-Verified CAD Orthogonalization + Shared-Vertex L/T/X Junction Snapping.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
from rtree import index as rtree_index


def _sample_q_max3(q_hat: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Sample 3x3 local max of continuous ink field q_hat at floating-point (x, y) coordinates."""
    H, W = q_hat.shape
    xs = np.clip(np.round(pts_xy[:, 0]).astype(int), 0, W - 1)
    ys = np.clip(np.round(pts_xy[:, 1]).astype(int), 0, H - 1)
    out = np.empty(len(pts_xy), dtype=np.float32)
    for k, (x, y) in enumerate(zip(xs, ys)):
        out[k] = float(q_hat[max(0, y - 1) : min(H, y + 2), max(0, x - 1) : min(W, x + 2)].max())
    return out


def _sample_q_bilinear(q_hat: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast bilinear sampling of q_hat at arbitrary sub-pixel coordinates."""
    H, W = q_hat.shape
    x = np.clip(xs, 0.0, W - 1.001)
    y = np.clip(ys, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    dx = x - x0
    dy = y - y0
    v00 = q_hat[y0, x0]
    v10 = q_hat[y0, x0 + 1]
    v01 = q_hat[y0 + 1, x0]
    v11 = q_hat[y0 + 1, x0 + 1]
    return (1 - dx) * (1 - dy) * v00 + dx * (1 - dy) * v10 + (1 - dx) * dy * v01 + dx * dy * v11


def _has_white_valley(
    q_hat: np.ndarray,
    rx0: float,
    ry0: float,
    rux: float,
    ruy: float,
    ox1: float,
    oy1: float,
    ox2: float,
    oy2: float,
    t_ov_start: float,
    t_ov_end: float,
    valley_thresh: float = 0.12,
) -> bool:
    """Return True if a clean white gap (q_hat < valley_thresh) separates two overlapping parallel lines."""
    odx, ody = ox2 - ox1, oy2 - oy1
    oL2 = odx * odx + ody * ody + 1e-9
    valleys = 0
    checks = 0
    for frac in (0.15, 0.35, 0.50, 0.65, 0.85):
        t_m = t_ov_start + frac * (t_ov_end - t_ov_start)
        px_r, py_r = rx0 + t_m * rux, ry0 + t_m * ruy
        s = max(0.0, min(1.0, ((px_r - ox1) * odx + (py_r - oy1) * ody) / oL2))
        px_o, py_o = ox1 + s * odx, oy1 + s * ody
        dist = math.hypot(px_o - px_r, py_o - py_r)
        if dist < 1.6:
            continue
        checks += 1
        n_st = max(5, int(math.ceil(dist * 2.0)))
        xs = np.linspace(px_r, px_o, n_st)
        ys = np.linspace(py_r, py_o, n_st)
        vals = _sample_q_bilinear(q_hat, xs, ys)
        if float(vals.min()) < valley_thresh:
            valleys += 1
    return checks > 0 and valleys >= max(1, (checks + 1) // 2)


def _gap_has_continuous_ink(
    q_hat: np.ndarray,
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    ink_thresh: float = 0.12,
) -> bool:
    """Verify gap between two collinear endpoints is continuous ink (NEVER bridges dashed gaps)."""
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist <= 1.2:
        return True
    n_st = max(4, int(math.ceil(dist * 1.5)))
    pts = np.column_stack([np.linspace(p1[0], p2[0], n_st), np.linspace(p1[1], p2[1], n_st)])
    vals = _sample_q_max3(q_hat, pts)
    consec_zero = 0
    for v in vals:
        if v < ink_thresh:
            consec_zero += 1
            if consec_zero >= 2:
                return False
        else:
            consec_zero = 0
    return float((vals >= ink_thresh).mean()) >= 0.85


def _tls_fit_component(segs: np.ndarray) -> np.ndarray:
    """Fit a single length-weighted Total Least Squares line to a connected component (Paper Fig. 13d)."""
    if len(segs) == 1:
        return segs[0].copy()
    dx = segs[:, 2] - segs[:, 0]
    dy = segs[:, 3] - segs[:, 1]
    lens = np.maximum(np.hypot(dx, dy), 1e-3)
    # Use both endpoints + midpoint weighted by segment length so long segments dominate direction
    pts = np.vstack([segs[:, :2], segs[:, 2:4], 0.5 * (segs[:, :2] + segs[:, 2:4])])
    wts = np.concatenate([lens, lens, lens])
    wsum = float(wts.sum())
    mean = (pts * wts[:, None]).sum(axis=0) / wsum
    cen = pts - mean
    cov = (cen.T * wts) @ cen / wsum
    _, evecs = np.linalg.eigh(cov)
    u = evecs[:, -1]
    # Canonical orientation
    if abs(u[0]) >= abs(u[1]):
        if u[0] < 0:
            u = -u
    elif u[1] < 0:
        u = -u
    end_pts = np.vstack([segs[:, :2], segs[:, 2:4]])
    projs = (end_pts - mean) @ u
    p_start = mean + float(projs.min()) * u
    p_end = mean + float(projs.max()) * u
    w_avg = float(np.average(segs[:, 4], weights=lens))
    return np.array([p_start[0], p_start[1], p_end[0], p_end[1], w_avg], dtype=np.float32)


def merge_collinear_graph(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    max_angle_deg: float = 2.6,
    max_perp: float = 1.6,
    max_gap: float = 4.5,
    coord_to_raw=None,
) -> np.ndarray:
    """Paper Sec. 3.4 / Fig. 13 connected-component collinear line merging with white-valley & gap guards."""
    if len(lines_a) <= 1:
        return lines_a.copy()

    N = len(lines_a)
    idx = rtree_index.Index()
    for i, ln in enumerate(lines_a):
        idx.insert(
            i,
            (
                min(ln[0], ln[2]) - max_gap - 2.0,
                min(ln[1], ln[3]) - max_gap - 2.0,
                max(ln[0], ln[2]) + max_gap + 2.0,
                max(ln[1], ln[3]) + max_gap + 2.0,
            ),
        )

    dx = lines_a[:, 2] - lines_a[:, 0]
    dy = lines_a[:, 3] - lines_a[:, 1]
    L = np.maximum(np.hypot(dx, dy), 1e-6)
    ux, uy = dx / L, dy / L
    cos_t = math.cos(math.radians(max_angle_deg))

    parent = list(range(N))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def to_raw_pt(x: float, y: float) -> Tuple[float, float]:
        if coord_to_raw is None:
            return (x, y)
        rx, ry = coord_to_raw(x, y)
        return (float(rx), float(ry))

    for i in range(N):
        ln_i = lines_a[i]
        bbox = (
            min(ln_i[0], ln_i[2]) - max_gap - 2.0,
            min(ln_i[1], ln_i[3]) - max_gap - 2.0,
            max(ln_i[0], ln_i[2]) + max_gap + 2.0,
            max(ln_i[1], ln_i[3]) + max_gap + 2.0,
        )
        for j in idx.intersection(bbox):
            if j <= i:
                continue
            if abs(ux[i] * ux[j] + uy[i] * uy[j]) < cos_t:
                continue
            w_min = max(0.8, min(float(ln_i[4]), float(lines_a[j, 4])))
            w_max = max(float(ln_i[4]), float(lines_a[j, 4]))
            if w_max / w_min > 3.0:
                continue

            ref, oth = (i, j) if L[i] >= L[j] else (j, i)
            rx0, ry0, rux, ruy, rL = (
                float(lines_a[ref, 0]),
                float(lines_a[ref, 1]),
                float(ux[ref]),
                float(uy[ref]),
                float(L[ref]),
            )
            ox1, oy1, ox2, oy2 = (
                float(lines_a[oth, 0]),
                float(lines_a[oth, 1]),
                float(lines_a[oth, 2]),
                float(lines_a[oth, 3]),
            )

            p1 = abs(-(ox1 - rx0) * ruy + (oy1 - ry0) * rux)
            p2 = abs(-(ox2 - rx0) * ruy + (oy2 - ry0) * rux)
            perp_lim = min(max_perp, max(1.15, 0.52 * w_min))
            if max(p1, p2) > perp_lim:
                continue

            t1 = (ox1 - rx0) * rux + (oy1 - ry0) * ruy
            t2 = (ox2 - rx0) * rux + (oy2 - ry0) * ruy
            tmin, tmax = min(t1, t2), max(t1, t2)

            if tmax < -max_gap or tmin > rL + max_gap:
                continue

            ov_s = max(0.0, tmin)
            ov_e = min(rL, tmax)
            if ov_e > ov_s:
                # Overlapping collinear segments: reject ONLY if a genuine white valley separates parallel flanges
                if max(p1, p2) >= 1.4 and ov_e - ov_s >= 2.0:
                    r_p0 = to_raw_pt(rx0, ry0)
                    r_p1 = to_raw_pt(rx0 + rL * rux, ry0 + rL * ruy)
                    r_dx, r_dy = r_p1[0] - r_p0[0], r_p1[1] - r_p0[1]
                    r_len = math.hypot(r_dx, r_dy) + 1e-9
                    o_p1 = to_raw_pt(ox1, oy1)
                    o_p2 = to_raw_pt(ox2, oy2)
                    if _has_white_valley(
                        q_hat,
                        r_p0[0],
                        r_p0[1],
                        r_dx / r_len,
                        r_dy / r_len,
                        o_p1[0],
                        o_p1[1],
                        o_p2[0],
                        o_p2[1],
                        ov_s,
                        ov_e,
                    ):
                        continue
            else:
                # Non-overlapping gap: MUST verify continuous ink across the gap (protects dashed centerlines!)
                if tmax < 0.0:
                    near_o = (ox1, oy1) if t1 > t2 else (ox2, oy2)
                    near_r = (rx0, ry0)
                else:
                    near_o = (ox1, oy1) if t1 < t2 else (ox2, oy2)
                    near_r = (rx0 + rL * rux, ry0 + rL * ruy)
                if not _gap_has_continuous_ink(q_hat, to_raw_pt(*near_r), to_raw_pt(*near_o)):
                    continue

            ra, rb = find(i), find(j)
            if ra != rb:
                parent[rb] = ra

    groups: Dict[int, List[int]] = {}
    for i in range(N):
        groups.setdefault(find(i), []).append(i)

    merged = [_tls_fit_component(lines_a[members]) for members in groups.values()]
    return np.asarray(merged, dtype=np.float32)


def refine_centerlines_subpixel_bilinear(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    min_len: float = 20.0,
    max_shift: float = 1.2,
) -> np.ndarray:
    """Center merged lines to <0.08 px using median perpendicular profile on continuous q_hat (junction-immune)."""
    if len(lines_a) == 0:
        return lines_a.copy()
    out = lines_a.copy().astype(np.float32)
    offs = np.linspace(-3.0, 3.0, 25, dtype=np.float32)

    for i, ln in enumerate(out):
        x1, y1, x2, y2, ww = [float(v) for v in ln]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < min_len:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux

        n_st = min(180, max(16, int(L * 0.5)))
        ts = np.linspace(min(3.0, 0.1 * L), max(L - 3.0, 0.9 * L), n_st)
        bx = x1 + ts * ux
        by = y1 + ts * uy

        xs = bx[:, None] + offs[None, :] * nx
        ys = by[:, None] + offs[None, :] * ny
        prof_mat = _sample_q_bilinear(q_hat, xs.ravel(), ys.ravel()).reshape(n_st, len(offs))
        # Median across length ignores transversal T/X crossings cleanly!
        med_prof = np.median(prof_mat, axis=0)
        peak = float(med_prof.max())
        if peak < 0.35:
            continue

        # Center around central peak only (stops at local minima so adjacent parallel lines never pull it)
        pk_idx = int(np.argmax(med_prof))
        lo = pk_idx
        while lo > 0 and med_prof[lo - 1] >= 0.15 * peak and med_prof[lo - 1] <= med_prof[lo] + 0.05:
            lo -= 1
        hi = pk_idx
        while hi < len(offs) - 1 and med_prof[hi + 1] >= 0.15 * peak and med_prof[hi + 1] <= med_prof[hi] + 0.05:
            hi += 1
        sub_p = med_prof[lo : hi + 1]
        sub_o = offs[lo : hi + 1]
        w_sum = float(sub_p.sum())
        if w_sum <= 1e-6:
            continue
        shift = float((sub_o * sub_p).sum() / w_sum)
        if abs(shift) <= max_shift:
            out[i, 0] += shift * nx
            out[i, 1] += shift * ny
            out[i, 2] += shift * nx
            out[i, 3] += shift * ny
        # FWHM stroke width estimate
        above_half = sub_o[sub_p >= 0.5 * peak]
        if len(above_half) >= 2:
            fwhm = float(above_half[-1] - above_half[0]) + float(offs[1] - offs[0])
            out[i, 4] = float(np.clip(fwhm, 1.0, 8.0))
    return out


def measure_vector_skew_deg(lines_a: np.ndarray, min_len: float = 60.0) -> float:
    """Measure global scan tilt (degrees) from long near-H/V refined vectors (ZERO raster resampling)."""
    errs, wts = [], []
    for ln in lines_a:
        dx, dy = float(ln[2] - ln[0]), float(ln[3] - ln[1])
        L = math.hypot(dx, dy)
        if L < min_len:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        # Signed error to nearest 0/90/180 axis
        cand = [ang, ang - 90.0, ang - 180.0]
        err = min(cand, key=abs)
        if abs(err) <= 3.0:
            errs.append(err)
            wts.append(L)
    if not errs:
        return 0.0
    order = np.argsort(errs)
    e_s = np.asarray(errs)[order]
    w_s = np.asarray(wts)[order]
    cdf = np.cumsum(w_s) / float(w_s.sum())
    return float(e_s[int(np.searchsorted(cdf, 0.5))])


def rotate_points_2d(pts_xy: np.ndarray, angle_deg: float, center_xy: Tuple[float, float]) -> np.ndarray:
    """Rigidly rotate 2D points around center_xy by angle_deg (positive = CCW in image Y-down? Uses standard trig)."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    cx, cy = center_xy
    dx = pts_xy[:, 0] - cx
    dy = pts_xy[:, 1] - cy
    nx = cx + c * dx - s * dy
    ny = cy + s * dx + c * dy
    return np.column_stack([nx, ny])


def rotate_lines_2d(lines_a: np.ndarray, angle_deg: float, center_xy: Tuple[float, float]) -> np.ndarray:
    """Rigidly rotate (N, 5) lines around center_xy by angle_deg."""
    if len(lines_a) == 0:
        return lines_a.copy()
    out = lines_a.copy().astype(np.float32)
    p1 = rotate_points_2d(out[:, :2], angle_deg, center_xy)
    p2 = rotate_points_2d(out[:, 2:4], angle_deg, center_xy)
    out[:, :2] = p1
    out[:, 2:4] = p2
    return out


def orthogonalize_all_ink_verified(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    coord_to_raw,
) -> Tuple[np.ndarray, int]:
    """Snap near-H/V lines of ALL lengths (even 5-px flange lips!) strictly H/V if ink-verified.

    Protects genuine diagonals (45 deg knee bracings, hatch ticks, clearance chamfers) via both
    length-adaptive angular tolerance and ink-support verification.
    """
    out = lines_a.copy().astype(np.float32)
    snapped = 0
    for i, ln in enumerate(out):
        x1, y1, x2, y2, ww = [float(v) for v in ln]
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 2.0:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        err_h = min(abs(ang), abs(ang - 180.0))
        err_v = abs(ang - 90.0)
        tol = 1.6 if L >= 24.0 else (3.8 if L >= 10.0 else 6.5)

        cand = None
        if err_h <= tol and err_h < err_v:
            cy = 0.5 * (y1 + y2)
            cand = (x1, cy, x2, cy)
        elif err_v <= tol and err_v < err_h:
            cx = 0.5 * (x1 + x2)
            cand = (cx, y1, cx, y2)

        if cand is None:
            continue

        # Verify snapped line stays on real ink in raw coordinates
        n_st = max(5, int(math.ceil(L * 1.2)))
        orig_pts = np.array([coord_to_raw(x, y) for x, y in zip(np.linspace(x1, x2, n_st), np.linspace(y1, y2, n_st))])
        new_pts = np.array(
            [coord_to_raw(x, y) for x, y in zip(np.linspace(cand[0], cand[2], n_st), np.linspace(cand[1], cand[3], n_st))]
        )
        s_orig = float(_sample_q_max3(q_hat, orig_pts).mean())
        s_new = float(_sample_q_max3(q_hat, new_pts).mean())
        if s_new >= max(0.30, s_orig - 0.14):
            out[i, 0], out[i, 1], out[i, 2], out[i, 3] = cand
            snapped += 1
    return out, snapped


def remove_exact_collinear_duplicates(lines_a: np.ndarray, perp_tol: float = 1.35, ang_tol_deg: float = 3.0) -> np.ndarray:
    """Remove strictly redundant shorter segments fully overlapped by a longer collinear line."""
    if len(lines_a) <= 1:
        return lines_a.copy()
    lens = np.hypot(lines_a[:, 2] - lines_a[:, 0], lines_a[:, 3] - lines_a[:, 1])
    order = np.argsort(-lens)
    cos_t = math.cos(math.radians(ang_tol_deg))
    kept: List[np.ndarray] = []

    for idx_i in order:
        ln = lines_a[idx_i]
        L_i = float(lens[idx_i])
        if L_i < 2.0:
            continue
        ux_i = (ln[2] - ln[0]) / L_i
        uy_i = (ln[3] - ln[1]) / L_i
        redundant = False
        for kl in kept:
            L_k = math.hypot(kl[2] - kl[0], kl[3] - kl[1])
            ux_k, uy_k = (kl[2] - kl[0]) / L_k, (kl[3] - kl[1]) / L_k
            if abs(ux_i * ux_k + uy_i * uy_k) < cos_t:
                continue
            p1 = abs(-(ln[0] - kl[0]) * uy_k + (ln[1] - kl[1]) * ux_k)
            p2 = abs(-(ln[2] - kl[0]) * uy_k + (ln[3] - kl[1]) * ux_k)
            if max(p1, p2) > perp_tol:
                continue
            t1 = (ln[0] - kl[0]) * ux_k + (ln[1] - kl[1]) * uy_k
            t2 = (ln[2] - kl[0]) * ux_k + (ln[3] - kl[1]) * uy_k
            if min(t1, t2) >= -1.5 and max(t1, t2) <= L_k + 1.5:
                redundant = True
                break
        if not redundant:
            kept.append(ln)
    return np.asarray(kept, dtype=np.float32) if kept else np.zeros((0, 5), dtype=np.float32)


def snap_cad_junctions_shared_vertex(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    coord_to_raw,
    snap_r: float = 3.8,
    trim_frac: float = 0.08,
    max_trim_px: float = 5.0,
) -> Tuple[np.ndarray, int]:
    """Build exact shared-vertex L/T/X CAD intersections and trim tiny dangling overshoots (Paper Fig. 13e)."""
    if len(lines_a) <= 1:
        return lines_a.copy(), 0

    lines = lines_a.copy().astype(np.float64)
    N = len(lines)
    idx = rtree_index.Index()
    for i, ln in enumerate(lines):
        idx.insert(
            i,
            (
                min(ln[0], ln[2]) - snap_r - 1.0,
                min(ln[1], ln[3]) - snap_r - 1.0,
                max(ln[0], ln[2]) + snap_r + 1.0,
                max(ln[1], ln[3]) + snap_r + 1.0,
            ),
        )

    def path_has_ink(p_a: Tuple[float, float], p_b: Tuple[float, float]) -> bool:
        d = math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1])
        if d <= 2.0:
            return True
        n_st = max(4, int(math.ceil(d * 1.5)))
        pts = np.array([coord_to_raw(x, y) for x, y in zip(np.linspace(p_a[0], p_b[0], n_st), np.linspace(p_a[1], p_b[1], n_st))])
        return float((_sample_q_max3(q_hat, pts) >= 0.08).mean()) >= 0.55

    # Track best (closest) junction candidate per endpoint (i, end_idx in {0, 1}) so snaps are globally consistent
    best_snap: Dict[Tuple[int, int], Tuple[float, float, float]] = {}  # (i, end) -> (dist, ix, iy)

    for i in range(N):
        x1, y1, x2, y2, w1 = lines[i]
        dx1, dy1 = x2 - x1, y2 - y1
        L1 = math.hypot(dx1, dy1)
        if L1 < 2.0:
            continue
        bbox = (
            min(x1, x2) - snap_r - 1.0,
            min(y1, y2) - snap_r - 1.0,
            max(x1, x2) + snap_r + 1.0,
            max(y1, y2) + snap_r + 1.0,
        )
        for j in idx.intersection(bbox):
            if j <= i:
                continue
            x3, y3, x4, y4, w2 = lines[j]
            dx2, dy2 = x4 - x3, y4 - y3
            L2 = math.hypot(dx2, dy2)
            if L2 < 2.0:
                continue
            denom = dx1 * dy2 - dy1 * dx2
            if abs(denom) < 0.22 * L1 * L2:
                continue
            t = ((x3 - x1) * dy2 - (y3 - y1) * dx2) / denom
            u = ((x3 - x1) * dy1 - (y3 - y1) * dx1) / denom
            ix, iy = x1 + t * dx1, y1 + t * dy1

            if not (-snap_r / L1 <= t <= 1.0 + snap_r / L1 and -snap_r / L2 <= u <= 1.0 + snap_r / L2):
                continue

            # Candidate snaps for line i endpoints (extended acute-angle trim for 45-deg gussets/bracings!)
            sin_cross = abs(denom) / max(1e-6, L1 * L2)
            is_acute = 0.35 <= sin_cross <= 0.94  # ~20..70 deg intersection
            trim_lim_1 = min(12.0 if is_acute else max_trim_px, (0.28 if is_acute else trim_frac) * L1)
            d_i0 = abs(t) * L1
            d_i1 = abs(1.0 - t) * L1

            def _tail_is_overhang(px_end: float, py_end: float, ix_: float, iy_: float, tail_len: float) -> bool:
                if tail_len <= max_trim_px:
                    return True
                # For acute overhangs > max_trim_px (up to 12 px), verify outer tail has no continuing ink outside junction
                ux_t = (px_end - ix_) / max(1e-6, tail_len)
                uy_t = (py_end - iy_) / max(1e-6, tail_len)
                # Sample from 2.5 px past intersection to tip
                ts_o = np.linspace(min(2.5, 0.4 * tail_len), tail_len, max(5, int(math.ceil(tail_len))))
                pts_o = np.array([coord_to_raw(ix_ + s * ux_t, iy_ + s * uy_t) for s in ts_o], dtype=np.float32)
                vals_o = _sample_q_bilinear(q_hat, pts_o[:, 0], pts_o[:, 1])
                return float((vals_o >= 0.25).mean()) < 0.65

            if d_i0 <= max(snap_r, trim_lim_1) and (
                (t < 0.0 and d_i0 <= snap_r and path_has_ink((x1, y1), (ix, iy)))
                or (0.0 <= t * L1 <= trim_lim_1 and _tail_is_overhang(x1, y1, ix, iy, t * L1))
            ):
                prev = best_snap.get((i, 0))
                if prev is None or d_i0 < prev[0]:
                    best_snap[(i, 0)] = (d_i0, ix, iy)
            if d_i1 <= max(snap_r, trim_lim_1) and (
                (t > 1.0 and d_i1 <= snap_r and path_has_ink((x2, y2), (ix, iy)))
                or (0.0 <= (1.0 - t) * L1 <= trim_lim_1 and _tail_is_overhang(x2, y2, ix, iy, (1.0 - t) * L1))
            ):
                prev = best_snap.get((i, 1))
                if prev is None or d_i1 < prev[0]:
                    best_snap[(i, 1)] = (d_i1, ix, iy)

            # Candidate snaps for line j endpoints
            trim_lim_2 = min(12.0 if is_acute else max_trim_px, (0.28 if is_acute else trim_frac) * L2)
            d_j0 = abs(u) * L2
            d_j1 = abs(1.0 - u) * L2
            if d_j0 <= max(snap_r, trim_lim_2) and (
                (u < 0.0 and d_j0 <= snap_r and path_has_ink((x3, y3), (ix, iy)))
                or (0.0 <= u * L2 <= trim_lim_2 and _tail_is_overhang(x3, y3, ix, iy, u * L2))
            ):
                prev = best_snap.get((j, 0))
                if prev is None or d_j0 < prev[0]:
                    best_snap[(j, 0)] = (d_j0, ix, iy)
            if d_j1 <= max(snap_r, trim_lim_2) and (
                (u > 1.0 and d_j1 <= snap_r and path_has_ink((x4, y4), (ix, iy)))
                or (0.0 <= (1.0 - u) * L2 <= trim_lim_2 and _tail_is_overhang(x4, y4, ix, iy, (1.0 - u) * L2))
            ):
                prev = best_snap.get((j, 1))
                if prev is None or d_j1 < prev[0]:
                    best_snap[(j, 1)] = (d_j1, ix, iy)

    n_snapped = 0
    for (i, end_idx), (_, ix, iy) in best_snap.items():
        if end_idx == 0:
            lines[i, 0], lines[i, 1] = ix, iy
        else:
            lines[i, 2], lines[i, 3] = ix, iy
        n_snapped += 1

    # Preserve exact H/V coordinates on orthogonal lines where snapping shifted by < 1e-6
    keep = np.hypot(lines[:, 2] - lines[:, 0], lines[:, 3] - lines[:, 1]) >= 2.0
    return lines[keep].astype(np.float32), n_snapped


def absorb_corridor_lint_fragments(
    lines_a: np.ndarray,
    max_short_len: float = 64.0,
    corridor_r: float = 2.25,
    dust_len: float = 5.5,
    dust_iso_r: float = 5.0,
) -> Tuple[np.ndarray, int]:
    """Remove angle-agnostic micro-lint flecks sitting strictly inside longer lines' stroke corridors.

    DeepV's `reinit_excess_lines` occasionally drops 2-8 px seeds onto uncovered 1-px stroke shoulders
    or T/X junction corners at arbitrary angles. A real CAD feature (e.g., 6-10 px plate lip or
    hatch tick) extends OUTSIDE the 2.15-px corridor of longer lines; a shoulder/corner lint speck
    has 100% of its body inside the corridor of longer lines.
    """
    if len(lines_a) <= 1:
        return lines_a.copy(), 0

    lens = np.hypot(lines_a[:, 2] - lines_a[:, 0], lines_a[:, 3] - lines_a[:, 1])
    order = np.argsort(-lens)

    kept: List[np.ndarray] = []
    kept_lens: List[float] = []
    idx = rtree_index.Index()
    removed = 0

    def _pt_to_seg_dist(px: float, py: float, seg: np.ndarray) -> float:
        x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
        dx, dy = x2 - x1, y2 - y1
        l2 = dx * dx + dy * dy + 1e-9
        t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
        return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))

    for orig_i in order:
        ln = lines_a[orig_i]
        L_i = float(lens[orig_i])
        if L_i < 2.0:
            removed += 1
            continue

        if L_i < max_short_len and len(kept) > 0:
            pad = corridor_r + 1.5
            bbox = (
                min(ln[0], ln[2]) - pad,
                min(ln[1], ln[3]) - pad,
                max(ln[0], ln[2]) + pad,
                max(ln[1], ln[3]) + pad,
            )
            near_ids = [k for k in idx.intersection(bbox) if kept_lens[k] >= max(16.0, 2.0 * L_i)]
            if near_ids:
                # Sample 5 points along candidate short segment
                ts = (0.0, 0.25, 0.5, 0.75, 1.0)
                all_inside = True
                for t in ts:
                    px = float(ln[0] + t * (ln[2] - ln[0]))
                    py = float(ln[1] + t * (ln[3] - ln[1]))
                    best_d = 1e9
                    best_lim = corridor_r
                    for k in near_ids:
                        d = _pt_to_seg_dist(px, py, kept[k])
                        lim = max(corridor_r, 0.65 * float(kept[k][4]) + 0.85)
                        if d < best_d:
                            best_d = d
                            best_lim = lim
                    if best_d > best_lim:
                        all_inside = False
                        break
                if all_inside:
                    removed += 1
                    continue

        k_new = len(kept)
        kept.append(ln)
        kept_lens.append(L_i)
        idx.insert(k_new, (min(ln[0], ln[2]), min(ln[1], ln[3]), max(ln[0], ln[2]), max(ln[1], ln[3])))

    # Remove tiny isolated floating scan-dust flecks (both endpoints > dust_iso_r from all other lines)
    final_kept: List[np.ndarray] = []
    for k, ln in enumerate(kept):
        if kept_lens[k] < dust_len:
            bbox = (
                min(ln[0], ln[2]) - dust_iso_r,
                min(ln[1], ln[3]) - dust_iso_r,
                max(ln[0], ln[2]) + dust_iso_r,
                max(ln[1], ln[3]) + dust_iso_r,
            )
            near_other = [j for j in idx.intersection(bbox) if j != k]
            d_min = 1e9
            for j in near_other:
                d_min = min(
                    d_min,
                    _pt_to_seg_dist(float(ln[0]), float(ln[1]), kept[j]),
                    _pt_to_seg_dist(float(ln[2]), float(ln[3]), kept[j]),
                )
            if d_min > dust_iso_r:
                removed += 1
                continue
        final_kept.append(ln)

    out = np.asarray(final_kept, dtype=np.float32) if final_kept else np.zeros((0, 5), dtype=np.float32)
    return out, removed


def split_or_reject_white_gap_chords(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    coord_to_raw=None,
    max_white_run_px: float = 5.5,
    ink_thresh: float = 0.05,
) -> Tuple[np.ndarray, int]:
    """Split or reject erroneous chords that bridge across empty white gaps (e.g., cross-flange diagonals)."""
    if len(lines_a) == 0:
        return lines_a.copy(), 0

    def to_raw(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    out_segs: List[np.ndarray] = []
    modified = 0

    for ln in lines_a:
        x1, y1, x2, y2, ww = [float(v) for v in ln]
        L = math.hypot(x2 - x1, y2 - y1)
        if L < max_white_run_px + 2.0:
            out_segs.append(ln)
            continue

        n_st = max(8, int(math.ceil(L)))
        ts = np.linspace(0.0, 1.0, n_st)
        xs = x1 + ts * (x2 - x1)
        ys = y1 + ts * (y2 - y1)
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        nx, ny = -uy, ux

        # Tight perpendicular sampling: exact 0.0 for non-H/V chords so cross-flange diagonals are caught immediately!
        ang_l = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
        is_hv_l = min(ang_l, abs(ang_l - 90.0), abs(ang_l - 180.0)) <= 2.0
        offs_chk = (-0.85, 0.0, 0.85) if is_hv_l else (0.0,)
        local_max_white = max_white_run_px if is_hv_l else min(max_white_run_px, 3.5)
        vals = np.zeros(n_st, dtype=np.float32)
        for off in offs_chk:
            rpts = np.array([to_raw(x + off * nx, y + off * ny) for x, y in zip(xs, ys)], dtype=np.float32)
            v = _sample_q_bilinear(q_hat, rpts[:, 0], rpts[:, 1])
            vals = np.maximum(vals, v)

        has_ink = vals >= ink_thresh
        # Reject spurious non-H/V diagonals where >=25% of centerline sits in pure empty white air
        if not is_hv_l and float((~has_ink).mean()) >= 0.25:
            modified += 1
            continue
        # Find longest consecutive white run
        if has_ink.all():
            out_segs.append(ln)
            continue

        step_px = L / max(1, n_st - 1)
        white_run_steps = max(3, int(math.ceil(local_max_white / step_px)))

        # Identify contiguous ink runs separated by white voids >= white_run_steps
        runs: List[Tuple[int, int]] = []
        in_run = False
        r_start = 0
        w_cnt = 0
        for k in range(n_st):
            if has_ink[k]:
                if not in_run:
                    in_run = True
                    r_start = k
                w_cnt = 0
            else:
                if in_run:
                    w_cnt += 1
                    if w_cnt >= white_run_steps:
                        r_end = k - w_cnt
                        if r_end > r_start:
                            runs.append((r_start, r_end))
                        in_run = False
                        w_cnt = 0
        if in_run:
            # Trim trailing white samples
            r_end = n_st - 1
            while r_end > r_start and not has_ink[r_end]:
                r_end -= 1
            if r_end > r_start:
                runs.append((r_start, r_end))

        if len(runs) == 1 and runs[0][0] <= 2 and runs[0][1] >= n_st - 3:
            out_segs.append(ln)
        else:
            modified += 1
            for rs, re in runs:
                p_a = (x1 + ts[rs] * (x2 - x1), y1 + ts[rs] * (y2 - y1))
                p_b = (x1 + ts[re] * (x2 - x1), y1 + ts[re] * (y2 - y1))
                if math.hypot(p_b[0] - p_a[0], p_b[1] - p_a[1]) >= 4.0:
                    out_segs.append(np.array([p_a[0], p_a[1], p_b[0], p_b[1], ww], dtype=np.float32))

    out = np.asarray(out_segs, dtype=np.float32) if out_segs else np.zeros((0, 5), dtype=np.float32)
    return out, modified


def fuse_overlapping_diagonals(
    lines_a: np.ndarray,
    q_hat: np.ndarray,
    coord_to_raw=None,
    max_diag_len: float = 65.0,
    short_ang_deg: float = 16.0,
    med_ang_deg: float = 9.0,
    mid_perp_tol: float = 2.8,
    end_perp_tol: float = 4.2,
    min_ov_frac: float = 0.40,
) -> Tuple[np.ndarray, int]:
    """Fuse equal- or similar-length overlapping segments predicting the SAME diagonal/short stroke
    (e.g., 45-deg ground hatch ticks, column chamfers, knee-bracing gussets) with a strict white-valley
    guard so genuinely parallel diagonals (e.g., parallel knee-bracing flanges) NEVER merge!"""
    if len(lines_a) <= 1:
        return lines_a.copy(), 0

    N = len(lines_a)
    dx = lines_a[:, 2] - lines_a[:, 0]
    dy = lines_a[:, 3] - lines_a[:, 1]
    L = np.maximum(np.hypot(dx, dy), 1e-6)
    ux, uy = dx / L, dy / L
    angs = np.abs(np.degrees(np.arctan2(dy, dx))) % 180.0
    is_hv = np.minimum(np.minimum(angs, np.abs(angs - 90.0)), np.abs(angs - 180.0)) <= 2.5

    def to_raw_pt(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    idx = rtree_index.Index()
    for i, ln in enumerate(lines_a):
        idx.insert(i, (min(ln[0], ln[2]) - 5.0, min(ln[1], ln[3]) - 5.0, max(ln[0], ln[2]) + 5.0, max(ln[1], ln[3]) + 5.0))

    parent = list(range(N))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(N):
        if L[i] > max_diag_len and is_hv[i]:
            continue
        ln_i = lines_a[i]
        bbox = (min(ln_i[0], ln_i[2]) - 5.0, min(ln_i[1], ln_i[3]) - 5.0, max(ln_i[0], ln_i[2]) + 5.0, max(ln_i[1], ln_i[3]) + 5.0)
        for j in idx.intersection(bbox):
            if j <= i:
                continue
            # Do not fuse two long orthogonal structural lines here (handled by merge_collinear_graph)
            if is_hv[i] and is_hv[j]:
                continue
            if max(L[i], L[j]) > max_diag_len and min(L[i], L[j]) > 45.0:
                continue

            dot = abs(float(ux[i] * ux[j] + uy[i] * uy[j]))
            ang_lim = short_ang_deg if max(L[i], L[j]) <= 32.0 else med_ang_deg
            if dot < math.cos(math.radians(ang_lim)):
                continue

            ref, oth = (i, j) if L[i] >= L[j] else (j, i)
            rx0, ry0, rux, ruy, rL = (
                float(lines_a[ref, 0]),
                float(lines_a[ref, 1]),
                float(ux[ref]),
                float(uy[ref]),
                float(L[ref]),
            )
            ox1, oy1, ox2, oy2, oL = (
                float(lines_a[oth, 0]),
                float(lines_a[oth, 1]),
                float(lines_a[oth, 2]),
                float(lines_a[oth, 3]),
                float(L[oth]),
            )

            mx_o, my_o = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            p_mid = abs(-(mx_o - rx0) * ruy + (my_o - ry0) * rux)
            p1 = abs(-(ox1 - rx0) * ruy + (oy1 - ry0) * rux)
            p2 = abs(-(ox2 - rx0) * ruy + (oy2 - ry0) * rux)
            if p_mid > mid_perp_tol or max(p1, p2) > end_perp_tol:
                continue

            t1 = (ox1 - rx0) * rux + (oy1 - ry0) * ruy
            t2 = (ox2 - rx0) * rux + (oy2 - ry0) * ruy
            tmin, tmax = min(t1, t2), max(t1, t2)
            ov_s, ov_e = max(0.0, tmin), min(rL, tmax)
            ov_len = ov_e - ov_s
            if ov_len < min_ov_frac * oL:
                continue

            # CRITICAL WHITE-VALLEY GUARD: never merge genuinely parallel diagonals separated by white air!
            r_p0 = to_raw_pt(rx0, ry0)
            r_p1 = to_raw_pt(rx0 + rL * rux, ry0 + rL * ruy)
            r_dx, r_dy = r_p1[0] - r_p0[0], r_p1[1] - r_p0[1]
            r_len = math.hypot(r_dx, r_dy) + 1e-9
            o_p1 = to_raw_pt(ox1, oy1)
            o_p2 = to_raw_pt(ox2, oy2)
            if _has_white_valley(
                q_hat,
                r_p0[0],
                r_p0[1],
                r_dx / r_len,
                r_dy / r_len,
                o_p1[0],
                o_p1[1],
                o_p2[0],
                o_p2[1],
                ov_s,
                ov_e,
                valley_thresh=0.14,
            ):
                continue

            ra, rb = find(i), find(j)
            if ra != rb:
                parent[rb] = ra

    groups: Dict[int, List[int]] = {}
    for i in range(N):
        groups.setdefault(find(i), []).append(i)

    merged: List[np.ndarray] = []
    fused_count = 0
    for members in groups.values():
        if len(members) == 1:
            merged.append(lines_a[members[0]])
        else:
            fused_count += len(members) - 1
            seg = _tls_fit_component(lines_a[members])
            # Sub-pixel ridge + small-angle polish (+-4 deg, +-1.0 px normal) directly on continuous q_hat!
            x1, y1, x2, y2, ww = [float(v) for v in seg]
            Ls = math.hypot(x2 - x1, y2 - y1)
            if Ls >= 5.0:
                cx_m, cy_m = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                base_ang = math.atan2(y2 - y1, x2 - x1)
                n_st = max(9, int(math.ceil(Ls * 1.5)))
                ts = np.linspace(-0.5 * Ls, 0.5 * Ls, n_st)

                def _score_seg(ang_r: float, n_off: float) -> float:
                    ux_, uy_ = math.cos(ang_r), math.sin(ang_r)
                    nx_, ny_ = -uy_, ux_
                    rpts = np.array(
                        [to_raw_pt(cx_m + n_off * nx_ + t * ux_, cy_m + n_off * ny_ + t * uy_) for t in ts],
                        dtype=np.float32,
                    )
                    return float(_sample_q_bilinear(q_hat, rpts[:, 0], rpts[:, 1]).mean())

                best_ang, best_off = base_ang, 0.0
                best_sc = _score_seg(best_ang, best_off)
                for da_deg in (-4.0, -2.5, -1.2, 0.0, 1.2, 2.5, 4.0):
                    for dn in (-1.0, -0.5, 0.0, 0.5, 1.0):
                        sc = _score_seg(base_ang + math.radians(da_deg), dn)
                        if sc > best_sc + 1e-4:
                            best_sc = sc
                            best_ang = base_ang + math.radians(da_deg)
                            best_off = dn
                ux_, uy_ = math.cos(best_ang), math.sin(best_ang)
                nx_, ny_ = -uy_, ux_
                seg = np.array(
                    [
                        cx_m + best_off * nx_ - 0.5 * Ls * ux_,
                        cy_m + best_off * ny_ - 0.5 * Ls * uy_,
                        cx_m + best_off * nx_ + 0.5 * Ls * ux_,
                        cy_m + best_off * ny_ + 0.5 * Ls * uy_,
                        ww,
                    ],
                    dtype=np.float32,
                )
            merged.append(seg)

    return np.asarray(merged, dtype=np.float32), fused_count


def prune_junction_burrs_and_dust_clusters(
    lines_a: np.ndarray,
    arcs: np.ndarray,
    qbeziers: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    q_hat: np.ndarray,
    coord_to_raw=None,
    major_min_len: float = 14.0,
    burr_max_len: float = 11.0,
) -> Tuple[np.ndarray, int]:
    """Prune zero-unique-ink junction corner burrs (<11 px) and tiny isolated paper-dust clusters.

    Renders all verified major CAD geometry (L >= 14 px, arcs, splines, arrowheads) onto a coverage
    mask; any short fragment (<11 px) contributing <=3 unique dark ink pixels outside that mask is
    provably a T/X corner burr rather than a real CAD lip, C-channel clip, hatch tick, or dash.
    """
    if len(lines_a) == 0:
        return lines_a.copy(), 0

    H, W = q_hat.shape

    def to_raw(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    lens = np.hypot(lines_a[:, 2] - lines_a[:, 0], lines_a[:, 3] - lines_a[:, 1])
    major_mask = np.zeros((H, W), dtype=np.uint8)

    for i, ln in enumerate(lines_a):
        if lens[i] >= major_min_len:
            p1, p2 = to_raw(float(ln[0]), float(ln[1])), to_raw(float(ln[2]), float(ln[3]))
            cv2.line(
                major_mask,
                (int(round(p1[0])), int(round(p1[1]))),
                (int(round(p2[0])), int(round(p2[1]))),
                1,
                max(3, int(round(float(ln[4]))) + 2),
            )
    for a in arcs:
        cx, cy, r, a0, a1, ww = [float(v) for v in a]
        angs = np.linspace(a0, a1, max(32, int(abs(a1 - a0) * r * 2)))
        pts = np.array([to_raw(cx + r * math.cos(t), cy + r * math.sin(t)) for t in angs], dtype=np.float32)
        cv2.polylines(major_mask, [np.round(pts).astype(np.int32)], False, 1, max(4, int(round(ww)) + 3))
    for qb in qbeziers:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        ts = np.linspace(0.0, 1.0, 24)
        pts = np.array(
            [to_raw((1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t**2 * x2, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t**2 * y2) for t in ts],
            dtype=np.float32,
        )
        cv2.polylines(major_mask, [np.round(pts).astype(np.int32)], False, 1, max(3, int(round(ww)) + 2))
    for tri in arrows:
        pts = np.array([to_raw(p[0], p[1]) for p in tri], dtype=np.float32)
        cv2.fillPoly(major_mask, [np.round(pts).astype(np.int32)], 1)
        cv2.polylines(major_mask, [np.round(pts).astype(np.int32)], True, 1, 3)

    dark_ink = q_hat >= 0.35
    keep = np.ones(len(lines_a), dtype=bool)
    pruned = 0

    # Precompute unit directions for Topological Degree Guard:
    # NEVER prune any short segment whose BOTH endpoints connect to non-collinear lines (e.g., 6-px base-plate risers!)
    dx_all = lines_a[:, 2] - lines_a[:, 0]
    dy_all = lines_a[:, 3] - lines_a[:, 1]
    L_all = np.maximum(lens, 1e-6)
    ux_all, uy_all = dx_all / L_all, dy_all / L_all

    def _endpoint_has_noncollinear_connection(seg_i: int, px: float, py: float, conn_tol: float = 2.8) -> bool:
        uxi, uyi = float(ux_all[seg_i]), float(uy_all[seg_i])
        for j in range(len(lines_a)):
            if j == seg_i:
                continue
            # Require non-collinear angle (>= 22 deg, i.e., |dot| <= cos(22 deg) ~ 0.927)
            if abs(uxi * float(ux_all[j]) + uyi * float(uy_all[j])) > 0.927:
                continue
            x1, y1, x2, y2 = float(lines_a[j, 0]), float(lines_a[j, 1]), float(lines_a[j, 2]), float(lines_a[j, 3])
            dxj, dyj = x2 - x1, y2 - y1
            l2 = dxj * dxj + dyj * dyj + 1e-9
            t = max(0.0, min(1.0, ((px - x1) * dxj + (py - y1) * dyj) / l2))
            if math.hypot(px - (x1 + t * dxj), py - (y1 + t * dyj)) <= conn_tol:
                return True
        return False

    for i, ln in enumerate(lines_a):
        if lens[i] >= burr_max_len:
            continue
        # TOPOLOGICAL DEGREE GUARD: protect ORTHOGONAL structural bridges / step risers / flange lips connected at BOTH ends!
        # (Non-orthogonal diagonal corner stubs bridging two parallel plates are NOT protected.)
        ang_i = abs(math.degrees(math.atan2(float(dy_all[i]), float(dx_all[i])))) % 180.0
        is_hv_i = min(ang_i, abs(ang_i - 90.0), abs(ang_i - 180.0)) <= 4.0
        if is_hv_i and _endpoint_has_noncollinear_connection(i, float(ln[0]), float(ln[1])) and _endpoint_has_noncollinear_connection(
            i, float(ln[2]), float(ln[3])
        ):
            continue
        p1, p2 = to_raw(float(ln[0]), float(ln[1])), to_raw(float(ln[2]), float(ln[3]))
        bx0 = max(0, int(math.floor(min(p1[0], p2[0]))) - 2)
        by0 = max(0, int(math.floor(min(p1[1], p2[1]))) - 2)
        bx1 = min(W, int(math.ceil(max(p1[0], p2[0]))) + 3)
        by1 = min(H, int(math.ceil(max(p1[1], p2[1]))) + 3)
        if bx1 <= bx0 or by1 <= by0:
            keep[i] = False
            pruned += 1
            continue
        sub = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        cv2.line(
            sub,
            (int(round(p1[0] - bx0)), int(round(p1[1] - by0))),
            (int(round(p2[0] - bx0)), int(round(p2[1] - by0))),
            1,
            max(2, int(round(float(ln[4])))),
        )
        sm = sub > 0
        uniq_dark = int((sm & (major_mask[by0:by1, bx0:bx1] == 0) & dark_ink[by0:by1, bx0:bx1]).sum())
        if uniq_dark <= 3:
            keep[i] = False
            pruned += 1

    # Also drop tiny isolated paper-dust vector clusters (total length < 12 px, far from all major lines)
    kept_lines = lines_a[keep]
    if len(kept_lines) <= 1:
        return kept_lines, pruned

    k_lens = np.hypot(kept_lines[:, 2] - kept_lines[:, 0], kept_lines[:, 3] - kept_lines[:, 1])
    parent = list(range(len(kept_lines)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    idx = rtree_index.Index()
    for i, ln in enumerate(kept_lines):
        idx.insert(i, (min(ln[0], ln[2]) - 6.0, min(ln[1], ln[3]) - 6.0, max(ln[0], ln[2]) + 6.0, max(ln[1], ln[3]) + 6.0))

    for i, ln in enumerate(kept_lines):
        bbox = (min(ln[0], ln[2]) - 6.0, min(ln[1], ln[3]) - 6.0, max(ln[0], ln[2]) + 6.0, max(ln[1], ln[3]) + 6.0)
        for j in idx.intersection(bbox):
            if j <= i:
                continue
            # Connect segments within 6 px
            p_i = ((ln[0], ln[1]), (ln[2], ln[3]))
            p_j = ((kept_lines[j, 0], kept_lines[j, 1]), (kept_lines[j, 2], kept_lines[j, 3]))
            if min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in p_i for b in p_j) <= 6.0:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    comp_lens: Dict[int, float] = {}
    for i in range(len(kept_lines)):
        r = find(i)
        comp_lens[r] = comp_lens.get(r, 0.0) + float(k_lens[i])

    keep2 = np.ones(len(kept_lines), dtype=bool)
    for i in range(len(kept_lines)):
        if comp_lens[find(i)] < 15.0:
            # Verify it is not collinear with a nearby dashed centerline
            p1, p2 = kept_lines[i, :2], kept_lines[i, 2:4]
            ux, uy = (p2[0] - p1[0]) / max(1e-6, k_lens[i]), (p2[1] - p1[1]) / max(1e-6, k_lens[i])
            is_dash = False
            bbox_d = (min(p1[0], p2[0]) - 22.0, min(p1[1], p2[1]) - 22.0, max(p1[0], p2[0]) + 22.0, max(p1[1], p2[1]) + 22.0)
            for j in idx.intersection(bbox_d):
                if find(j) == find(i) or k_lens[j] < 12.0:
                    continue
                uxj = (kept_lines[j, 2] - kept_lines[j, 0]) / max(1e-6, k_lens[j])
                uyj = (kept_lines[j, 3] - kept_lines[j, 1]) / max(1e-6, k_lens[j])
                if abs(ux * uxj + uy * uyj) >= 0.995:
                    perp = abs(-(p1[0] - kept_lines[j, 0]) * uyj + (p1[1] - kept_lines[j, 1]) * uxj)
                    if perp <= 2.5:
                        is_dash = True
                        break
            if not is_dash:
                keep2[i] = False
                pruned += 1

    return kept_lines[keep2].astype(np.float32), pruned
