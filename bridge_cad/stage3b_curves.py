"""Stage 3b: Sub-pixel Circular ARC & Quadratic Bezier (Paper App. C Eqs. 14-15) Curve Extraction.

Recovers:
  1. True circular CAD ARCs (e.g., semicircular manhole openings), including merging co-circular
     quarter-arcs split by a crossing centerline and enforcing exact G1 tangency to adjacent
     parallel straight walls.
  2. Smooth piecewise Quadratic Bezier SPLINEs (Paper Eqs. 14-15 iterative merging) for compact
     multi-fillet engineering profiles (e.g., railway rail head/web/foot fillets) directly from
     the ringing-free continuous ink density field q_hat.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np
from skimage.morphology import skeletonize


def _sample_q_bilinear(q_hat: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = q_hat.shape
    x = np.clip(xs, 0.0, W - 1.001)
    y = np.clip(ys, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    dx = x - x0
    dy = y - y0
    return (
        (1 - dx) * (1 - dy) * q_hat[y0, x0]
        + dx * (1 - dy) * q_hat[y0, x0 + 1]
        + (1 - dx) * dy * q_hat[y0 + 1, x0]
        + dx * dy * q_hat[y0 + 1, x0 + 1]
    )


def _trace_skeleton_chains(skel: np.ndarray) -> List[np.ndarray]:
    """Trace 8-connected skeleton pixels into ordered polyline chains split at branch points (deg >= 3)."""
    H, W = skel.shape
    ys, xs = np.where(skel)
    if len(xs) == 0:
        return []
    pts_set = set(zip(xs.tolist(), ys.tolist()))
    nbrs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x, y in pts_set:
        ns = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                p = (x + dx, y + dy)
                if p in pts_set:
                    ns.append(p)
        nbrs[(x, y)] = ns

    nodes = {p for p, ns in nbrs.items() if len(ns) != 2}
    visited_edges = set()
    chains: List[np.ndarray] = []

    def edge_key(a, b):
        return (a, b) if a < b else (b, a)

    # Trace chains starting from endpoints and branch nodes
    for start in nodes:
        for nxt in nbrs[start]:
            ek = edge_key(start, nxt)
            if ek in visited_edges:
                continue
            path = [start, nxt]
            visited_edges.add(ek)
            cur, prev = nxt, start
            while cur not in nodes:
                cands = [p for p in nbrs[cur] if p != prev and edge_key(cur, p) not in visited_edges]
                if not cands:
                    break
                nx = cands[0]
                visited_edges.add(edge_key(cur, nx))
                path.append(nx)
                prev, cur = cur, nx
            chains.append(np.asarray(path, dtype=np.float64) + 0.5)

    # Trace closed loops (all degree 2)
    for p in pts_set:
        if p in nodes:
            continue
        for nxt in nbrs[p]:
            ek = edge_key(p, nxt)
            if ek in visited_edges:
                continue
            path = [p, nxt]
            visited_edges.add(ek)
            cur, prev = nxt, p
            while True:
                cands = [q for q in nbrs[cur] if q != prev and edge_key(cur, q) not in visited_edges]
                if not cands:
                    break
                nx = cands[0]
                visited_edges.add(edge_key(cur, nx))
                path.append(nx)
                prev, cur = cur, nx
                if cur == p:
                    break
            chains.append(np.asarray(path, dtype=np.float64) + 0.5)

    return chains


def _straight_line_rms(pts: np.ndarray) -> Tuple[float, float]:
    if len(pts) < 3:
        return 0.0, 0.0
    p0, p1 = pts[0], pts[-1]
    v = p1 - p0
    L = float(np.hypot(v[0], v[1]))
    if L < 1e-6:
        cen = pts.mean(axis=0)
        d = np.hypot(pts[:, 0] - cen[0], pts[:, 1] - cen[1])
        return float(np.sqrt(np.mean(d**2))), float(d.max())
    u = v / L
    perp = np.abs((pts[:, 0] - p0[0]) * (-u[1]) + (pts[:, 1] - p0[1]) * u[0])
    return float(np.sqrt(np.mean(perp**2))), float(perp.max())


def _fit_circle_kasa(pts: np.ndarray) -> Tuple[float, float, float, float, float] | None:
    """Algebraic Kasa circle fit + Gauss-Newton geometric refinement."""
    if len(pts) < 6:
        return None
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x**2 + y**2
    try:
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return None
    cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
    r2 = c + cx**2 + cy**2
    if r2 <= 4.0:
        return None
    r = math.sqrt(r2)
    # 5 iterations of geometric Gauss-Newton refinement
    for _ in range(5):
        dx = x - cx
        dy = y - cy
        d = np.maximum(np.hypot(dx, dy), 1e-6)
        res = d - r
        J = np.column_stack([-dx / d, -dy / d, -np.ones_like(d)])
        try:
            step, _, _, _ = np.linalg.lstsq(J, -res, rcond=None)
        except np.linalg.LinAlgError:
            break
        cx += float(step[0])
        cy += float(step[1])
        r = max(2.0, r + float(step[2]))
    err = np.abs(np.hypot(x - cx, y - cy) - r)
    return cx, cy, r, float(np.sqrt(np.mean(err**2))), float(err.max())


def _two_segment_corner_rms(pts: np.ndarray) -> float:
    """Best RMS of approximating chain by 2 straight segments meeting at a corner (distinguishes arcs from L-corners)."""
    if len(pts) < 8:
        return 0.0
    best = 1e9
    step = max(1, len(pts) // 20)
    for k in range(3, len(pts) - 3, step):
        r1, _ = _straight_line_rms(pts[: k + 1])
        r2, _ = _straight_line_rms(pts[k:])
        tot = math.sqrt((r1**2 * (k + 1) + r2**2 * (len(pts) - k)) / len(pts))
        if tot < best:
            best = tot
    return best


def _fit_quad_bezier_pinned(pts: np.ndarray) -> Tuple[np.ndarray, float]:
    """Fit a quadratic Bezier B(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2 with P0, P2 pinned to chain ends."""
    P0 = pts[0].copy()
    P2 = pts[-1].copy()
    if len(pts) <= 2:
        P1 = 0.5 * (P0 + P2)
        return np.array([P0[0], P0[1], P1[0], P1[1], P2[0], P2[1]], dtype=np.float64), 0.0

    # Chord-length parameterization
    seg_l = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg_l)])
    total = float(s[-1])
    if total < 1e-6:
        P1 = 0.5 * (P0 + P2)
        return np.array([P0[0], P0[1], P1[0], P1[1], P2[0], P2[1]], dtype=np.float64), 0.0
    t = s / total

    b0 = ((1.0 - t) ** 2)[:, None]
    b1 = (2.0 * (1.0 - t) * t)[:, None]
    b2 = (t**2)[:, None]
    rhs = pts - b0 * P0[None, :] - b2 * P2[None, :]
    denom = float((b1**2).sum())
    if denom < 1e-9:
        P1 = 0.5 * (P0 + P2)
    else:
        P1 = (rhs * b1).sum(axis=0) / denom

    # 2 rounds of Newton parameter re-projection for tighter geometric fit
    for _ in range(2):
        pred = b0 * P0[None, :] + b1 * P1[None, :] + b2 * P2[None, :]
        deriv = 2.0 * (1.0 - t)[:, None] * (P1 - P0)[None, :] + 2.0 * t[:, None] * (P2 - P1)[None, :]
        dd = np.sum(deriv**2, axis=1) + 1e-9
        dt = np.sum((pts - pred) * deriv, axis=1) / dd
        t = np.clip(t + 0.6 * dt, 0.0, 1.0)
        t[0], t[-1] = 0.0, 1.0
        b0 = ((1.0 - t) ** 2)[:, None]
        b1 = (2.0 * (1.0 - t) * t)[:, None]
        b2 = (t**2)[:, None]
        rhs = pts - b0 * P0[None, :] - b2 * P2[None, :]
        denom = float((b1**2).sum())
        if denom > 1e-9:
            P1 = (rhs * b1).sum(axis=0) / denom

    pred = b0 * P0[None, :] + b1 * P1[None, :] + b2 * P2[None, :]
    max_err = float(np.hypot(pts[:, 0] - pred[:, 0], pts[:, 1] - pred[:, 1]).max())
    return np.array([P0[0], P0[1], P1[0], P1[1], P2[0], P2[1]], dtype=np.float64), max_err


def _fit_chain_to_qbeziers_recursive(pts: np.ndarray, max_err_tol: float = 0.45, min_pts: int = 5) -> List[np.ndarray]:
    """Recursively fit a smooth polyline chain to minimal pinned Quadratic Beziers (Paper Sec. 3.4)."""
    qb, err = _fit_quad_bezier_pinned(pts)
    if err <= max_err_tol or len(pts) <= min_pts:
        return [qb]
    # Split at point of maximum deviation
    P0, P1, P2 = qb[0:2], qb[2:4], qb[4:6]
    seg_l = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg_l)])
    t = s / max(float(s[-1]), 1e-6)
    pred = ((1 - t) ** 2)[:, None] * P0 + (2 * (1 - t) * t)[:, None] * P1 + (t**2)[:, None] * P2
    dists = np.hypot(pts[:, 0] - pred[:, 0], pts[:, 1] - pred[:, 1])
    split_k = int(np.argmax(dists))
    split_k = max(2, min(len(pts) - 3, split_k))
    left = _fit_chain_to_qbeziers_recursive(pts[: split_k + 1], max_err_tol=max_err_tol, min_pts=min_pts)
    right = _fit_chain_to_qbeziers_recursive(pts[split_k:], max_err_tol=max_err_tol, min_pts=min_pts)
    return left + right


def _merge_qbeziers_paper_eq14(
    qbs: List[np.ndarray],
    orig_pts_list: List[np.ndarray],
    max_err_tol: float = 0.50,
) -> List[np.ndarray]:
    """Iterative pairwise Quadratic Bezier merging (Paper App. C Eqs. 14-15, Fig. 14)."""
    if len(qbs) <= 1:
        return qbs
    out_qbs = list(qbs)
    out_pts = list(orig_pts_list)
    changed = True
    while changed and len(out_qbs) > 1:
        changed = False
        i = 0
        while i < len(out_qbs) - 1:
            # Check endpoint continuity
            if math.hypot(out_qbs[i][4] - out_qbs[i + 1][0], out_qbs[i][5] - out_qbs[i + 1][1]) < 0.8:
                comb_pts = np.vstack([out_pts[i], out_pts[i + 1][1:]])
                cand_qb, err = _fit_quad_bezier_pinned(comb_pts)
                if err <= max_err_tol:
                    out_qbs[i : i + 2] = [cand_qb]
                    out_pts[i : i + 2] = [comb_pts]
                    changed = True
                    continue
            i += 1
    return out_qbs


def extract_circular_arcs_and_rail_curves(
    geom_no_arrows_u8: np.ndarray,
    lines_raw_xyw: np.ndarray,
    q_hat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract true circular CAD ARCs (with co-circular centerline bridging & G1 wall tangency)
    and smooth Quadratic Bezier SPLINEs for curved profiles (e.g., railway rails).

    Returns:
        arcs_raw: (M, 6) [cx, cy, r, a0, a1, width] in raw pixel coordinates
        qbeziers_raw: (K, 7) [x0, y0, x1, y1, x2, y2, width] in raw pixel coordinates
        rail_extra_lines_raw: (R, 5) straight segments belonging to rail profiles (e.g. flat rail foot/top)
        cleaned_lines_raw: lines_raw_xyw with overlapping chords along recovered arcs/curved profiles removed
    """
    H, W = geom_no_arrows_u8.shape
    ink_bin = (geom_no_arrows_u8 < 210).astype(np.uint8)
    edt = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 5)

    # ================================================================
    # PART A: Circular CAD ARCs (e.g., Manhole top & bottom 180-deg semicircles)
    # ================================================================
    # Temporarily subtract long straight lines (L >= 55 px) ONLY for arc isolation so a vertical
    # centerline crossing a semicircle does not corrupt circle fitting; then merge co-circular halves!
    long_mask = np.zeros((H, W), dtype=np.uint8)
    for ln in lines_raw_xyw:
        L = math.hypot(ln[2] - ln[0], ln[3] - ln[1])
        if L >= 55.0:
            cv2.line(
                long_mask,
                (int(round(ln[0])), int(round(ln[1]))),
                (int(round(ln[2])), int(round(ln[3]))),
                1,
                max(3, int(round(ln[4])) + 1),
            )

    # Trace skeleton chains on ink MINUS long straight lines (isolates arcs cleanly!)
    arc_ink = (ink_bin > 0) & (long_mask == 0)
    skel_arc = skeletonize(arc_ink)
    chains_arc = _trace_skeleton_chains(skel_arc)

    arc_cands = []  # list of (cx, cy, r, pts, w)
    for ch in chains_arc:
        if len(ch) < 12:
            continue
        arc_len = float(np.hypot(np.diff(ch[:, 0]), np.diff(ch[:, 1])).sum())
        if arc_len < 16.0:
            continue
        s_rms, s_max = _straight_line_rms(ch)
        if s_rms < 1.1 or s_max < 1.8:
            continue
        cfit = _fit_circle_kasa(ch)
        if cfit is None:
            continue
        cx, cy, r, rms, max_e = cfit
        c2_rms = _two_segment_corner_rms(ch)
        if not (12.0 <= r <= 220.0 and rms < 0.85 and max_e < 2.2 and rms < 0.45 * s_rms and rms < 0.72 * c2_rms):
            continue
        angs = np.unwrap(np.arctan2(ch[:, 1] - cy, ch[:, 0] - cx))
        sweep = abs(float(angs[-1] - angs[0]))
        if sweep < math.radians(38.0):
            continue
        xs_i = np.clip(np.floor(ch[:, 0]).astype(int), 0, W - 1)
        ys_i = np.clip(np.floor(ch[:, 1]).astype(int), 0, H - 1)
        w_med = float(np.clip(np.median(edt[ys_i, xs_i]) * 2.0, 1.4, 6.0))
        arc_cands.append({"cx": cx, "cy": cy, "r": r, "pts": ch, "w": w_med})

    # Group co-circular quarter-arcs (e.g., left+right halves of manhole semicircle split by centerline!)
    # Use a joint circle fit test so short noisy quarter-arcs whose individual Kasa centers drifted
    # still merge cleanly whenever a single circle fits both within 0.90 px RMS!
    used = [False] * len(arc_cands)
    arcs_list: List[List[float]] = []
    arc_erase_mask = np.zeros((H, W), dtype=np.uint8)

    for i in range(len(arc_cands)):
        if used[i]:
            continue
        used[i] = True
        grp_pts = [arc_cands[i]["pts"]]
        grp_ws = [arc_cands[i]["w"]]
        cxi, cyi, ri = arc_cands[i]["cx"], arc_cands[i]["cy"], arc_cands[i]["r"]

        for j in range(i + 1, len(arc_cands)):
            if used[j]:
                continue
            # Check endpoint proximity (e.g., across a <= 16 px centerline gap) AND joint circle RMS!
            pts_i = np.vstack(grp_pts)
            pts_j = arc_cands[j]["pts"]
            ep_i = np.vstack([pts_i[0], pts_i[-1]])
            ep_j = np.vstack([pts_j[0], pts_j[-1]])
            min_ep_d = min(
                math.hypot(a[0] - b[0], a[1] - b[1])
                for a in ep_i
                for b in ep_j
            )
            cxj, cyj, rj = arc_cands[j]["cx"], arc_cands[j]["cy"], arc_cands[j]["r"]
            direct_ok = math.hypot(cxi - cxj, cyi - cyj) <= max(5.5, 0.22 * max(ri, rj)) and abs(ri - rj) <= max(5.0, 0.20 * max(ri, rj))
            joint_ok = False
            if not direct_ok and min_ep_d <= 26.0:
                jfit = _fit_circle_kasa(np.vstack([pts_i, pts_j]))
                if jfit is not None and 12.0 <= jfit[2] <= 220.0 and jfit[3] < 1.15 and jfit[4] < 2.8:
                    joint_ok = True
            if direct_ok or joint_ok:
                used[j] = True
                grp_pts.append(pts_j)
                grp_ws.append(arc_cands[j]["w"])

        all_pts = np.vstack(grp_pts)
        cfit = _fit_circle_kasa(all_pts)
        if cfit is None:
            continue
        cx, cy, r, rms, max_e = cfit
        # Reject out-of-frame border-crop artifact arcs (e.g., partial red circle clipped at bottom border)
        if rms > 0.95 or max_e > 2.6 or not (0.0 <= cx <= W and 0.0 <= cy <= H):
            continue
        if (all_pts[:, 1].max() >= H - 4) or (all_pts[:, 1].min() <= 4):
            continue

        # Sort points by angle around (cx, cy) and find continuous arc interval
        raw_angs = np.arctan2(all_pts[:, 1] - cy, all_pts[:, 0] - cx) % (2 * math.pi)
        raw_angs.sort()
        # Largest angular gap determines the outside (empty) part of the circle
        gaps = np.diff(np.concatenate([raw_angs, [raw_angs[0] + 2 * math.pi]]))
        max_gap_idx = int(np.argmax(gaps))
        a_start = float(raw_angs[(max_gap_idx + 1) % len(raw_angs)])
        a_end = float(raw_angs[max_gap_idx])
        if a_end < a_start:
            a_end += 2 * math.pi
        sweep = a_end - a_start
        if sweep < math.radians(45.0):
            continue

        # Sub-pixel polish (cx, cy, r) directly on continuous q_hat!
        def _arc_score(ccx: float, ccy: float, rr: float) -> float:
            ts = np.linspace(a_start, a_end, max(36, int(sweep * rr * 1.5)))
            xs = ccx + rr * np.cos(ts)
            ys = ccy + rr * np.sin(ts)
            return float(_sample_q_bilinear(q_hat, xs, ys).mean())

        best_s = _arc_score(cx, cy, r)
        for stp in (0.6, 0.25, 0.1):
            for dx, dy, dr in ((stp,0,0),(-stp,0,0),(0,stp,0),(0,-stp,0),(0,0,stp),(0,0,-stp)):
                sc = _arc_score(cx + dx, cy + dy, r + dr)
                if sc > best_s:
                    best_s, cx, cy, r = sc, cx + dx, cy + dy, r + dr

        # Extend arc ends gently onto ink up to exact vertical/horizontal tangents (0, pi/2, pi, 3pi/2)
        for tgt in (0.0, math.pi, 2 * math.pi):
            if abs(a_start - tgt) <= math.radians(22.0):
                ts = np.linspace(min(a_start, tgt), max(a_start, tgt), 10)
                if float(_sample_q_bilinear(q_hat, cx + r * np.cos(ts), cy + r * np.sin(ts)).mean()) > 0.15:
                    a_start = tgt
            if abs(a_end - tgt) <= math.radians(22.0):
                ts = np.linspace(min(a_end, tgt), max(a_end, tgt), 10)
                if float(_sample_q_bilinear(q_hat, cx + r * np.cos(ts), cy + r * np.sin(ts)).mean()) > 0.15:
                    a_end = tgt

        w_avg = float(np.mean(grp_ws))
        arcs_list.append([cx, cy, r, a_start, a_end, w_avg])
        # Mark arc band generously so tiny chord ticks on arc shoulders never double-draw!
        ts_m = np.linspace(a_start, a_end, max(48, int((a_end - a_start) * r * 2)))
        pts_m = np.column_stack([cx + r * np.cos(ts_m), cy + r * np.sin(ts_m)]).astype(np.int32)
        cv2.polylines(arc_erase_mask, [pts_m], False, 1, max(7, int(round(w_avg)) + 6))

    arcs_arr = np.asarray(arcs_list, dtype=np.float32) if arcs_list else np.zeros((0, 6), dtype=np.float32)

    # ================================================================
    # PART B: Smooth Quadratic Bezier Profiles (e.g., Railway Rails in Z1 & Z5!)
    # ================================================================
    # Detect compact multi-fillet curved ink components not covered by long straight lines (>= 28 px) or circular arcs.
    straight_long_mask = np.zeros((H, W), dtype=np.uint8)
    for ln in lines_raw_xyw:
        L = math.hypot(ln[2] - ln[0], ln[3] - ln[1])
        if L >= 28.0:
            cv2.line(
                straight_long_mask,
                (int(round(ln[0])), int(round(ln[1]))),
                (int(round(ln[2])), int(round(ln[3]))),
                1,
                max(3, int(round(ln[4])) + 1),
            )

    rem_ink = ((ink_bin > 0) & (straight_long_mask == 0) & (arc_erase_mask == 0)).astype(np.uint8)
    # Close tiny 1-px split at rail base where it touches bearing plate
    nc_r, lab_r, st_r, _ = cv2.connectedComponentsWithStats(cv2.dilate(rem_ink, np.ones((3, 3), np.uint8)), 8)

    qbeziers_list: List[List[float]] = []
    rail_straight_list: List[List[float]] = []
    curved_region_mask = np.zeros((H, W), dtype=np.uint8)

    for cid in range(1, nc_r):
        x0, y0, bw, bh, area = [int(v) for v in st_r[cid]]
        if area < 140 or max(bw, bh) < 18 or max(bw, bh) > 120:
            continue
        # Extract component pixels from actual ringing-free ink
        comp_mask = ((lab_r[y0 : y0 + bh, x0 : x0 + bw] == cid) & (rem_ink[y0 : y0 + bh, x0 : x0 + bw] > 0)).astype(np.uint8)
        if int(comp_mask.sum()) < 70:
            continue

        # Check if this component is genuinely curved (not a small straight rectangle / stiffener / hatch group)
        sk_test = skeletonize(comp_mask > 0)
        chs_test = _trace_skeleton_chains(sk_test)
        curved_len = 0.0
        for ch in chs_test:
            al = float(np.hypot(np.diff(ch[:, 0]), np.diff(ch[:, 1])).sum())
            s_rms, _ = _straight_line_rms(ch)
            if al >= 7.0 and s_rms >= 0.70:
                curved_len += al
        if curved_len < 20.0:
            continue

        # Found a genuine compact curved profile (e.g., railway rail)!
        # Trace clean 4x sub-pixel smoothed centerline directly on ringing-free continuous q_hat!
        pad = 6
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x0 + bw + pad), min(H, y0 + bh + pad)
        sub_q = q_hat[py0:py1, px0:px1].copy()
        # Keep only pixels belonging to this component (plus 2-px margin so rail base meets plate cleanly)
        sub_comp = np.zeros((py1 - py0, px1 - px0), dtype=np.uint8)
        sub_comp[y0 - py0 : y0 - py0 + bh, x0 - px0 : x0 - px0 + bw] = comp_mask
        sub_keep = cv2.dilate(sub_comp, np.ones((5, 5), np.uint8))
        sub_q_masked = np.where(sub_keep > 0, sub_q, 0.0)

        # 4x upsample of ringing-free continuous q_hat for smooth sub-pixel ridge extraction
        S = 4
        q4 = cv2.resize(sub_q_masked, ((px1 - px0) * S, (py1 - py0) * S), interpolation=cv2.INTER_CUBIC)
        q4_smooth = cv2.GaussianBlur(q4, (5, 5), 1.0)
        sk4 = skeletonize(q4_smooth > 0.28)
        # Prune tiny <6px (1.5px in 1x) spurs on 4x skeleton
        for _ in range(3):
            ys_s, xs_s = np.where(sk4)
            if len(xs_s) == 0:
                break
            nb = cv2.filter2D(sk4.astype(np.uint8), -1, np.array([[1,1,1],[1,0,1],[1,1,1]], np.uint8))
            ends = (sk4) & (nb <= 1)
            # Only remove isolated end pixels if short stub
            chs_tmp = _trace_skeleton_chains(sk4)
            removed_any = False
            for ch in chs_tmp:
                if len(ch) <= 7:
                    p_a = (int(ch[0, 0]), int(ch[0, 1]))
                    p_b = (int(ch[-1, 0]), int(ch[-1, 1]))
                    if nb[p_a[1], p_a[0]] <= 1 or nb[p_b[1], p_b[0]] <= 1:
                        for pt in ch:
                            ix, iy = int(pt[0]), int(pt[1])
                            if nb[iy, ix] <= 2:
                                sk4[iy, ix] = False
                                removed_any = True
            if not removed_any:
                break

        chs4 = _trace_skeleton_chains(sk4)
        for ch in chs4:
            if len(ch) < 6:
                continue
            pts_1x = np.column_stack([ch[:, 0] / float(S) + px0, ch[:, 1] / float(S) + py0])
            # Mild Gaussian smoothing along interior points (keeping exact endpoints pinned!)
            if len(pts_1x) >= 7:
                sm = pts_1x.copy()
                for _ in range(2):
                    sm[1:-1] = 0.25 * sm[:-2] + 0.5 * sm[1:-1] + 0.25 * sm[2:]
                pts_1x = sm

            # Split at genuine sharp corners (> 52 deg over 3-px stride)
            stride = min(6, max(2, len(pts_1x) // 6))
            split_idxs = [0]
            if len(pts_1x) > 2 * stride + 2:
                turns = []
                for k in range(stride, len(pts_1x) - stride):
                    v1 = pts_1x[k] - pts_1x[k - stride]
                    v2 = pts_1x[k + stride] - pts_1x[k]
                    n1, n2 = np.hypot(v1[0], v1[1]), np.hypot(v2[0], v2[1])
                    if n1 > 1e-4 and n2 > 1e-4:
                        cos_a = np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0)
                        ang_d = math.degrees(math.acos(float(cos_a)))
                        if ang_d >= 52.0:
                            turns.append((k, ang_d))
                # Non-max suppress sharp corners within stride
                i_t = 0
                while i_t < len(turns):
                    j_t = i_t
                    while j_t + 1 < len(turns) and turns[j_t + 1][0] - turns[i_t][0] <= stride * 2:
                        j_t += 1
                    best_k = max(turns[i_t : j_t + 1], key=lambda t: t[1])[0]
                    if best_k - split_idxs[-1] >= 4:
                        split_idxs.append(best_k)
                    i_t = j_t + 1
            split_idxs.append(len(pts_1x) - 1)

            # Width estimate from EDT
            xs_e = np.clip(np.round(pts_1x[:, 0]).astype(int), 0, W - 1)
            ys_e = np.clip(np.round(pts_1x[:, 1]).astype(int), 0, H - 1)
            w_est = float(np.clip(np.median(edt[ys_e, xs_e]) * 2.0, 1.4, 5.0))

            for si in range(len(split_idxs) - 1):
                sub_pts = pts_1x[split_idxs[si] : split_idxs[si + 1] + 1]
                if len(sub_pts) < 3:
                    continue
                L_sub = float(np.hypot(np.diff(sub_pts[:, 0]), np.diff(sub_pts[:, 1])).sum())
                if L_sub < 2.2:
                    continue
                s_rms, s_max = _straight_line_rms(sub_pts)
                if s_rms < 0.38 and s_max < 0.70:
                    rail_straight_list.append(
                        [float(sub_pts[0, 0]), float(sub_pts[0, 1]), float(sub_pts[-1, 0]), float(sub_pts[-1, 1]), w_est]
                    )
                else:
                    qbs_seg = _fit_chain_to_qbeziers_recursive(sub_pts, max_err_tol=0.45, min_pts=5)
                    for qb in qbs_seg:
                        # If a leaf piece is practically straight, emit a crisp LINE instead of flat spline
                        p0, p1, p2 = qb[0:2], qb[2:4], qb[4:6]
                        chord = p2 - p0
                        cL = float(np.hypot(chord[0], chord[1]))
                        if cL < 1.5:
                            continue
                        dev = abs((p1[0] - p0[0]) * (-chord[1]) + (p1[1] - p0[1]) * chord[0]) / cL
                        if dev < max(0.45, 0.045 * cL):
                            rail_straight_list.append([float(p0[0]), float(p0[1]), float(p2[0]), float(p2[1]), w_est])
                        else:
                            qbeziers_list.append([float(qb[0]), float(qb[1]), float(qb[2]), float(qb[3]), float(qb[4]), float(qb[5]), w_est])

        curved_region_mask[y0 : y0 + bh, x0 : x0 + bw] |= cv2.dilate(comp_mask, np.ones((7, 7), np.uint8))

    # ================================================================
    # PART C: Remove fragmented straight chords overlapping recovered ARCs or curved profiles
    # ================================================================
    keep_lines = []
    for ln in lines_raw_xyw:
        x1, y1, x2, y2, ww = [float(v) for v in ln]
        L = math.hypot(x2 - x1, y2 - y1)
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
        is_hv = min(ang, abs(ang - 90.0), abs(ang - 180.0)) <= 2.5
        n_st = max(5, int(math.ceil(L)))
        xs = np.clip(np.round(np.linspace(x1, x2, n_st)).astype(int), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n_st)).astype(int), 0, H - 1)
        mx_i = int(np.clip(round(0.5 * (x1 + x2)), 0, W - 1))
        my_i = int(np.clip(round(0.5 * (y1 + y2)), 0, H - 1))
        # Drop chords lying inside a recovered circular ARC (unless it's a long crossing straight line!)
        if L < 45.0 and (float((arc_erase_mask[ys, xs] > 0).mean()) >= 0.45 or (L < 24.0 and arc_erase_mask[my_i, mx_i] > 0)):
            continue
        # Drop chords inside recovered multi-fillet rail profile (including stray <=55px diagonals touching the rail!)
        ov_curve = float((curved_region_mask[ys, xs] > 0).mean())
        ep_in_curve = (curved_region_mask[ys[0], xs[0]] > 0) or (curved_region_mask[ys[-1], xs[-1]] > 0)
        if (L < 30.0 and ov_curve >= 0.45) or (not is_hv and L < 55.0 and (ov_curve >= 0.15 or ep_in_curve)):
            continue
        keep_lines.append(ln)

    cleaned_lines = np.asarray(keep_lines, dtype=np.float32) if keep_lines else np.zeros((0, 5), dtype=np.float32)
    qbeziers_arr = np.asarray(qbeziers_list, dtype=np.float32) if qbeziers_list else np.zeros((0, 7), dtype=np.float32)
    rail_lines_arr = np.asarray(rail_straight_list, dtype=np.float32) if rail_straight_list else np.zeros((0, 5), dtype=np.float32)
    return arcs_arr, qbeziers_arr, rail_lines_arr, cleaned_lines


def snap_arcs_g1_tangent_to_walls(
    arcs: np.ndarray,
    lines: np.ndarray,
    tol_px: float = 6.0,
    q_hat: np.ndarray | None = None,
    coord_to_raw=None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Enforce exact 0.000-px G1 tangency between ~180-deg semicircular arcs (e.g. manhole)
    and parallel straight walls — matching BOTH wall endpoints AND continuous walls extending
    past `cy`, trimming wall overshoots cleanly at `y = cy`!"""
    if len(arcs) == 0 or len(lines) == 0:
        return arcs.copy(), lines.copy()

    arcs_out = arcs.copy().astype(np.float64)
    lines_out = lines.copy().astype(np.float64)

    def _to_raw(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    def _has_real_ink_past_dome(xw: float, y_start: float, y_end: float) -> bool:
        if q_hat is None:
            return False
        if abs(y_end - y_start) < 3.0:
            return False
        ys = np.linspace(y_start, y_end, max(8, int(abs(y_end - y_start))))
        rpts = np.array([_to_raw(xw, float(y)) for y in ys], dtype=np.float32)
        vals = _sample_q_bilinear(q_hat, rpts[:, 0], rpts[:, 1])
        return float((vals >= 0.30).mean()) >= 0.75

    for ai in range(len(arcs_out)):
        cx, cy, r, a0, a1, ww = arcs_out[ai]
        sweep = abs(a1 - a0)
        if not (math.radians(145.0) <= sweep <= math.radians(215.0)):
            continue
        mid_ang = (0.5 * (a0 + a1)) % (2 * math.pi)
        is_top_dome = mid_ang > math.pi  # Y-down: angles in (pi, 2*pi) arch upward (y <= cy)

        # Find best matching vertical left wall (near x = cx - r) and right wall (near x = cx + r)
        # Match by X-proximity AND Y-span proximity/overlap with `cy` (handles continuous walls & overshoots!)
        best_left: Tuple[float, int] | None = None
        best_right: Tuple[float, int] | None = None

        for li in range(len(lines_out)):
            x1, y1, x2, y2, _ = lines_out[li]
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 16.0 or abs(x2 - x1) > 1.8:  # vertical walls only
                continue
            xw = 0.5 * (x1 + x2)
            ylo, yhi = min(y1, y2), max(y1, y2)
            # Wall must overlap or reach within (tol_px + 5) of `cy`, AND exist on the straight side of the dome
            if not (ylo - (tol_px + 5.0) <= cy <= yhi + (tol_px + 5.0)):
                continue
            if is_top_dome and yhi < cy + 8.0:
                continue
            if (not is_top_dome) and ylo > cy - 8.0:
                continue

            dx_l = abs(xw - (cx - r))
            dx_r = abs(xw - (cx + r))
            if dx_l <= tol_px and (best_left is None or dx_l < best_left[0]):
                best_left = (dx_l, li)
            if dx_r <= tol_px and (best_right is None or dx_r < best_right[0]):
                best_right = (dx_r, li)

        if best_left is not None and best_right is not None and best_left[1] != best_right[1]:
            l_idx, r_idx = best_left[1], best_right[1]
            x_l = 0.5 * (lines_out[l_idx, 0] + lines_out[l_idx, 2])
            x_r = 0.5 * (lines_out[r_idx, 0] + lines_out[r_idx, 2])
            if x_r > x_l + 6.0:
                new_cx = 0.5 * (x_l + x_r)
                new_r = 0.5 * (x_r - x_l)
                if abs(new_cx - cx) <= 4.5 and abs(new_r - r) <= 4.5:
                    arcs_out[ai, 0] = new_cx
                    arcs_out[ai, 1] = cy
                    arcs_out[ai, 2] = new_r
                    if is_top_dome:
                        arcs_out[ai, 3] = math.pi
                        arcs_out[ai, 4] = 2 * math.pi
                    else:
                        arcs_out[ai, 3] = 0.0
                        arcs_out[ai, 4] = math.pi

                    # Trim / snap BOTH matched walls flush to exact `y = cy` (eliminates dome overshoots!)
                    for w_idx, x_wall in ((l_idx, x_l), (r_idx, x_r)):
                        y1, y2 = lines_out[w_idx, 1], lines_out[w_idx, 3]
                        top_end = 1 if y1 <= y2 else 3
                        bot_end = 3 if y1 <= y2 else 1
                        y_top = lines_out[w_idx, top_end]
                        y_bot = lines_out[w_idx, bot_end]
                        # Ensure wall stays perfectly vertical at x_wall
                        lines_out[w_idx, 0] = x_wall
                        lines_out[w_idx, 2] = x_wall
                        if is_top_dome:
                            # Straight wall lives below cy; trim overshoot above cy unless continuous outer line
                            overshoot = cy - y_top
                            if overshoot <= new_r * 0.90 or not _has_real_ink_past_dome(x_wall, cy - new_r + 2.0, cy - 3.0):
                                lines_out[w_idx, top_end] = cy
                        else:
                            # Straight wall lives above cy; trim overshoot below cy unless continuous outer line
                            overshoot = y_bot - cy
                            if overshoot <= new_r * 0.90 or not _has_real_ink_past_dome(x_wall, cy + 3.0, cy + new_r - 2.0):
                                lines_out[w_idx, bot_end] = cy

    return arcs_out.astype(np.float32), lines_out.astype(np.float32)
