"""Stage 2b/3b (Phase 2): Real DeepV Curve Engine (arXiv:2003.05471v3 Fig. 1, Eqs. 8-11 & 14-15).

Runs:
  1. Official pretrained DeepV curve network (`model_curves.weights`, ResNet18 + 8-layer Transformer,
     8-dim Quadratic Bezier output [x1, y1, x2, y2, x3, y3, w, conf]).
  2. Unmodified 2x scale-matched curved ROI patching (NEVER subtracting touching straight lines
     beforehand, so railway rail crowns and feet stay 100% intact!).
  3. Complementary ridge-seeded Quadratic Beziers on any uncovered ink pixels.
  4. REAL DeepV `QuadraticBezierTensor` + `Adam` analytical physics optimization on GPU (Cardano
     exact closest-point projection + 9-segment Gaussian erf potential + parabolic connected area
     mask + fixed curve-tangent collinearity repulsion + `merge_close`).
  5. Official DeepV `join_quad_beziers` (Paper App. C Eqs. 14-15) merging + watertight C0 CAD
     closure + tiny loop-bubble rejection + ARC vs SPLINE vs LINE classification.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

from bridge_cad.stage3b_curves import (
    _fit_chain_to_qbeziers_recursive,
    _fit_circle_kasa,
    _sample_q_bilinear,
    _straight_line_rms,
    _trace_skeleton_chains,
    _two_segment_corner_rms,
)
from run_pipeline import preprocess_image, serialize
from util_files.optimization.optimizer.adam import Adam
from util_files.optimization.primitives.quadratic_bezier_tensor import QuadraticBezierTensor
from util_files.simplification.join_qb import join_quad_beziers
from util_files.structured_logging import get_pipeline_logger
from vectorization import load_model


def _qbezier_arc_len(qb: np.ndarray, n_steps: int = 16) -> float:
    x0, y0, x1, y1, x2, y2 = [float(v) for v in qb[:6]]
    ts = np.linspace(0.0, 1.0, n_steps)
    xs = (1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * x1 + ts**2 * x2
    ys = (1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * y1 + ts**2 * y2
    return float(np.hypot(np.diff(xs), np.diff(ys)).sum())


def _qbezier_ink_support(qb: np.ndarray, q_field: np.ndarray, n_steps: int = 16) -> float:
    H, W = q_field.shape
    x0, y0, x1, y1, x2, y2 = [float(v) for v in qb[:6]]
    ts = np.linspace(0.0, 1.0, n_steps)
    xs = np.clip((1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * x1 + ts**2 * x2, 0.0, W - 1.001)
    ys = np.clip((1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * y1 + ts**2 * y2, 0.0, H - 1.001)
    # 3x3 max around each sample
    vals = []
    for x, y in zip(xs, ys):
        xi, yi = int(round(x)), int(round(y))
        vals.append(float(q_field[max(0, yi - 1) : min(H, yi + 2), max(0, xi - 1) : min(W, xi + 2)].max()))
    return float(np.mean(vals)) if vals else 0.0


def _prune_tiny_skeleton_spurs_and_loops(skel: np.ndarray, min_spur_len: int = 7, max_loop_bbox: int = 12) -> np.ndarray:
    """Remove tiny <min_spur_len skeleton spurs and tiny corner noise loop bubbles."""
    sk = skel.copy().astype(bool)
    k_nb = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    for _ in range(4):
        if not sk.any():
            break
        nb = cv2.filter2D(sk.astype(np.uint8), -1, k_nb)
        chs = _trace_skeleton_chains(sk)
        changed = False
        for ch in chs:
            p_a = (int(ch[0, 0]), int(ch[0, 1]))
            p_b = (int(ch[-1, 0]), int(ch[-1, 1]))
            bw = float(ch[:, 0].max() - ch[:, 0].min())
            bh = float(ch[:, 1].max() - ch[:, 1].min())
            # Tiny closed corner noise bubble
            is_tiny_loop = (math.hypot(p_a[0] - p_b[0], p_a[1] - p_b[1]) <= 2.2) and (max(bw, bh) <= max_loop_bbox)
            # Tiny 1-end spur
            is_tiny_spur = (len(ch) <= min_spur_len) and (nb[p_a[1], p_a[0]] <= 1 or nb[p_b[1], p_b[0]] <= 1)
            if is_tiny_loop or is_tiny_spur:
                for pt in ch:
                    ix, iy = int(pt[0]), int(pt[1])
                    if nb[iy, ix] <= 2:
                        sk[iy, ix] = False
                        changed = True
        if not changed:
            break
    return sk


def _seed_qbeziers_from_clean_patch(
    patch_u8: np.ndarray,
    neural_qbs: np.ndarray,
    n_slots: int = 10,
    reserve_reinit: int = 1,
) -> Tuple[np.ndarray, int]:
    """Combine confident `model_curves.weights` predictions with clean ridge-fitted Quadratic Bezier
    seeds on any uncovered ink inside a 64x64 2x-scaled curved ROI patch."""
    H, W = patch_u8.shape
    q_patch = np.clip((255.0 - patch_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    ink = (patch_u8 < 200).astype(np.uint8)
    edt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)

    kept: List[np.ndarray] = []
    cov = np.zeros((H, W), dtype=np.uint8)

    def _draw_qb(mask: np.ndarray, qb: np.ndarray, pad_w: int = 3):
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        ts = np.linspace(0.0, 1.0, 20)
        xs = np.round((1 - ts) ** 2 * x0 + 2 * (1 - ts) * ts * x1 + ts**2 * x2).astype(np.int32)
        ys = np.round((1 - ts) ** 2 * y0 + 2 * (1 - ts) * ts * y1 + ts**2 * y2).astype(np.int32)
        pts = np.column_stack([xs, ys])
        cv2.polylines(mask, [pts], False, 1, max(3, int(round(ww)) + pad_w))

    # 1. Accept confident pretrained model_curves predictions verified by ink support
    if neural_qbs is not None and len(neural_qbs) > 0:
        # Sort by confidence descending
        order = np.argsort(-neural_qbs[:, 7])
        for idx in order:
            row = neural_qbs[idx]
            if float(row[7]) < 32.0:  # conf < 0.5 * 64
                continue
            vals = [float(v) for v in row[:7]]
            if not all(math.isfinite(v) for v in vals):
                continue
            x0, y0, x1, y1, x2, y2, ww = vals
            x0, x1, x2 = [float(np.clip(v, 0.5, W - 0.5)) for v in (x0, x1, x2)]
            y0, y1, y2 = [float(np.clip(v, 0.5, H - 0.5)) for v in (y0, y1, y2)]
            ww = float(np.clip(ww, 1.2, 8.0))
            qb = np.array([x0, y0, x1, y1, x2, y2, ww], dtype=np.float32)
            if _qbezier_arc_len(qb) < 4.0:
                continue
            if _qbezier_ink_support(qb, q_patch) < 0.35:
                continue
            # Ensure it covers at least 4 uncovered pixels
            tmp = np.zeros((H, W), dtype=np.uint8)
            _draw_qb(tmp, qb, pad_w=1)
            if int(((tmp > 0) & (ink > 0) & (cov == 0)).sum()) < 4:
                continue
            kept.append(qb)
            _draw_qb(cov, qb, pad_w=2)
            if len(kept) >= n_slots - reserve_reinit:
                break

    # 2. Seed any uncovered curved ink via clean smoothed skeleton -> recursive pinned Quadratic Beziers
    uncovered = (ink > 0) & (cov == 0)
    if len(kept) < n_slots - reserve_reinit and int(uncovered.sum()) >= 8:
        q_sm = cv2.GaussianBlur(q_patch, (3, 3), 0.7)
        sk = _prune_tiny_skeleton_spurs_and_loops(skeletonize(q_sm > 0.28), min_spur_len=5, max_loop_bbox=10)
        chs = _trace_skeleton_chains(sk)
        cands: List[Tuple[float, np.ndarray]] = []
        for ch in chs:
            if len(ch) < 4:
                continue
            # Mild smoothing preserving exact endpoints
            pts = ch.copy()
            if len(pts) >= 7:
                for _ in range(2):
                    pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
            # Split at sharp >50 deg corners so every smooth fillet becomes one clean quadratic Bezier!
            stride = min(5, max(2, len(pts) // 6))
            splits = [0]
            if len(pts) > 2 * stride + 2:
                turns = []
                for k in range(stride, len(pts) - stride):
                    v1 = pts[k] - pts[k - stride]
                    v2 = pts[k + stride] - pts[k]
                    n1, n2 = np.hypot(v1[0], v1[1]), np.hypot(v2[0], v2[1])
                    if n1 > 1e-4 and n2 > 1e-4:
                        ang = math.degrees(math.acos(float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))))
                        if ang >= 50.0:
                            turns.append((k, ang))
                i_t = 0
                while i_t < len(turns):
                    j_t = i_t
                    while j_t + 1 < len(turns) and turns[j_t + 1][0] - turns[i_t][0] <= stride * 2:
                        j_t += 1
                    best_k = max(turns[i_t : j_t + 1], key=lambda t: t[1])[0]
                    if best_k - splits[-1] >= 4:
                        splits.append(best_k)
                    i_t = j_t + 1
            splits.append(len(pts) - 1)

            for si in range(len(splits) - 1):
                sub = pts[splits[si] : splits[si + 1] + 1]
                if len(sub) < 3:
                    continue
                qbs = _fit_chain_to_qbeziers_recursive(sub, max_err_tol=0.65, min_pts=5)
                for qb6 in qbs:
                    xs_i = np.clip(np.round(sub[:, 0]).astype(int), 0, W - 1)
                    ys_i = np.clip(np.round(sub[:, 1]).astype(int), 0, H - 1)
                    ww = float(np.clip(np.median(edt[ys_i, xs_i]) * 2.0, 1.6, 6.0))
                    qb7 = np.array([qb6[0], qb6[1], qb6[2], qb6[3], qb6[4], qb6[5], ww], dtype=np.float32)
                    al = _qbezier_arc_len(qb7)
                    if al < 3.5:
                        continue
                    tmp = np.zeros((H, W), dtype=np.uint8)
                    _draw_qb(tmp, qb7, pad_w=1)
                    unc_hits = int(((tmp > 0) & uncovered).sum())
                    if unc_hits >= 4:
                        cands.append((float(unc_hits) + 0.3 * al, qb7))

        cands.sort(key=lambda t: t[0], reverse=True)
        for _, qb7 in cands:
            if len(kept) >= n_slots - reserve_reinit:
                break
            tmp = np.zeros((H, W), dtype=np.uint8)
            _draw_qb(tmp, qb7, pad_w=1)
            if int(((tmp > 0) & (ink > 0) & (cov == 0)).sum()) < 3:
                continue
            kept.append(qb7)
            _draw_qb(cov, qb7, pad_w=2)

    n_active = len(kept)
    init = np.zeros((n_slots, 7), dtype=np.float32)
    # Default collapsed slots eligible for QuadraticBezierTensor.reinit_collapsed_primitives
    init[:, 0] = 30.0
    init[:, 1] = 32.0
    init[:, 2] = 32.0
    init[:, 3] = 32.0
    init[:, 4] = 34.0
    init[:, 5] = 32.0
    init[:, 6] = 0.05
    for k, qb in enumerate(kept[:n_slots]):
        init[k] = qb
    return init, n_active


def refine_qbeziers_deepv_physics_gpu(
    roi_u8_2x: np.ndarray,
    model_curves: Optional[torch.nn.Module],
    device: torch.device,
    opt_iters: int = 35,
    lr: float = 0.05,
    n_slots: int = 10,
) -> np.ndarray:
    """Single-canvas REAL DeepV `QuadraticBezierTensor` + `Adam` GPU Physics Optimization
    (Cardano projection + 9-segment Gaussian erf + fixed curve-tangent collinearity repulsion)
    + official `join_quad_beziers` (Paper Eqs. 14-15) on an unmodified 2x curved ROI.

    Running the entire 2x curved profile (e.g., 96x96 railway rail) as ONE unified tensor with
    exact 1-to-1 smooth-branch initialization (zero overlapping patch seams, zero spare-slot
    hallucinated web-crossing diagonals!) eliminates internal web spaghetti completely!
    """
    H, W = roi_u8_2x.shape
    q_roi = np.clip((255.0 - roi_u8_2x.astype(np.float32)) / 255.0, 0.0, 1.0)
    ink = (roi_u8_2x < 200).astype(np.uint8)
    if int(ink.sum()) < 20:
        return np.zeros((0, 7), dtype=np.float32)
    edt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)

    # 1. Extract clean 1-px ridge branches on the UNMODIFIED 2x ROI (zero subtracted lines, zero corner loops!)
    q_sm = cv2.GaussianBlur(q_roi, (3, 3), 0.8)
    sk = _prune_tiny_skeleton_spurs_and_loops(skeletonize(q_sm > 0.28), min_spur_len=6, max_loop_bbox=12)
    chs = _trace_skeleton_chains(sk)

    seeds: List[np.ndarray] = []
    for ch in chs:
        if len(ch) < 4:
            continue
        pts = ch.copy()
        if len(pts) >= 7:
            for _ in range(2):
                pts[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        # Split strictly at sharp corners (> 48 deg) so each smooth rail fillet is 1 clean quadratic Bezier!
        stride = min(5, max(2, len(pts) // 6))
        splits = [0]
        if len(pts) > 2 * stride + 2:
            turns = []
            for k in range(stride, len(pts) - stride):
                v1 = pts[k] - pts[k - stride]
                v2 = pts[k + stride] - pts[k]
                n1, n2 = np.hypot(v1[0], v1[1]), np.hypot(v2[0], v2[1])
                if n1 > 1e-4 and n2 > 1e-4:
                    ang = math.degrees(math.acos(float(np.clip((v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2), -1.0, 1.0))))
                    if ang >= 48.0:
                        turns.append((k, ang))
            i_t = 0
            while i_t < len(turns):
                j_t = i_t
                while j_t + 1 < len(turns) and turns[j_t + 1][0] - turns[i_t][0] <= stride * 2:
                    j_t += 1
                best_k = max(turns[i_t : j_t + 1], key=lambda t: t[1])[0]
                if best_k - splits[-1] >= 4:
                    splits.append(best_k)
                i_t = j_t + 1
        splits.append(len(pts) - 1)

        for si in range(len(splits) - 1):
            sub = pts[splits[si] : splits[si + 1] + 1]
            if len(sub) < 3:
                continue
            qbs = _fit_chain_to_qbeziers_recursive(sub, max_err_tol=0.60, min_pts=5)
            xs_i = np.clip(np.round(sub[:, 0]).astype(int), 0, W - 1)
            ys_i = np.clip(np.round(sub[:, 1]).astype(int), 0, H - 1)
            ww = float(np.clip(np.median(edt[ys_i, xs_i]) * 2.0, 1.8, 5.5))
            for qb6 in qbs:
                qb7 = np.array([qb6[0], qb6[1], qb6[2], qb6[3], qb6[4], qb6[5], ww], dtype=np.float32)
                if _qbezier_arc_len(qb7) >= 4.0:
                    seeds.append(qb7)

    # Optionally consult pretrained `model_curves.weights` on center 64x64 crop ONLY for any genuinely uncovered ink
    if model_curves is not None and H >= 64 and W >= 64:
        cov = np.zeros((H, W), dtype=np.uint8)
        for qb in seeds:
            ts = np.linspace(0.0, 1.0, 20)
            xs = np.round((1 - ts) ** 2 * qb[0] + 2 * (1 - ts) * ts * qb[2] + ts**2 * qb[4]).astype(np.int32)
            ys = np.round((1 - ts) ** 2 * qb[1] + 2 * (1 - ts) * ts * qb[3] + ts**2 * qb[5]).astype(np.int32)
            cv2.polylines(cov, [np.column_stack([xs, ys])], False, 1, 5)
        if int(((ink > 0) & (cov == 0)).sum()) >= 16:
            cy0, cx0 = (H - 64) // 2, (W - 64) // 2
            crop64 = roi_u8_2x[cy0 : cy0 + 64, cx0 : cx0 + 64].astype(np.float32)[None, ..., None]
            inp = preprocess_image(crop64)
            with torch.no_grad():
                pred = model_curves(inp.to(device).float(), 8).detach().cpu().numpy()[0] * 64.0
            for row in pred:
                if float(row[7]) < 36.0:
                    continue
                vals = [float(v) for v in row[:7]]
                if not all(math.isfinite(v) for v in vals):
                    continue
                qb = np.array(
                    [vals[0] + cx0, vals[1] + cy0, vals[2] + cx0, vals[3] + cy0, vals[4] + cx0, vals[5] + cy0, np.clip(vals[6], 1.5, 5.5)],
                    dtype=np.float32,
                )
                if _qbezier_arc_len(qb) >= 5.0 and _qbezier_ink_support(qb, q_roi) >= 0.45:
                    tmp = np.zeros((H, W), dtype=np.uint8)
                    ts = np.linspace(0.0, 1.0, 20)
                    xs = np.round((1 - ts) ** 2 * qb[0] + 2 * (1 - ts) * ts * qb[2] + ts**2 * qb[4]).astype(np.int32)
                    ys = np.round((1 - ts) ** 2 * qb[1] + 2 * (1 - ts) * ts * qb[3] + ts**2 * qb[5]).astype(np.int32)
                    cv2.polylines(tmp, [np.column_stack([xs, ys])], False, 1, 3)
                    if int(((tmp > 0) & (ink > 0) & (cov == 0)).sum()) >= 8:
                        seeds.append(qb)
                        cov |= cv2.dilate(tmp, np.ones((3, 3), np.uint8))

    if not seeds:
        return np.zeros((0, 7), dtype=np.float32)

    # 2. REAL DeepV `QuadraticBezierTensor` analytical physics optimization on ONE unified ROI canvas!
    #    ZERO spare reinit slots -> ZERO hallucinated crossing chords inside the rail web!
    init_t = torch.from_numpy(np.asarray(seeds, dtype=np.float32))[None, :, :].to(device)  # [1, K, 7]
    raster_t = torch.from_numpy(q_roi)[None, :, :].to(device)  # [1, H, W]
    p1 = init_t[:, :, 0:2].permute(0, 2, 1).contiguous()
    p2 = init_t[:, :, 2:4].permute(0, 2, 1).contiguous()
    p3 = init_t[:, :, 4:6].permute(0, 2, 1).contiguous()
    w = init_t[:, :, 6:7].permute(0, 2, 1).contiguous().clamp(min=1.0)

    logger = get_pipeline_logger("bridge_cad.curve_physics")
    qbt = QuadraticBezierTensor(p1, p2, p3, w, dtype=torch.float32, device=device)
    aligner = Adam(qbt, raster_t, logger=logger, lr=lr)
    for it in range(opt_iters):
        aligner.step(it, reinit_period=1000000)

    refined = torch.cat(
        [
            aligner.prim_ten.p1.data,
            aligner.prim_ten.p2.data,
            aligner.prim_ten.p3.data,
            aligner.prim_ten._width.data,
        ],
        dim=1,
    ).permute(0, 2, 1)[0].detach().cpu().numpy()

    # Filter collapsed or low-ink curves
    good: List[np.ndarray] = []
    for row in refined:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in row]
        if not all(math.isfinite(v) for v in (x0, y0, x1, y1, x2, y2, ww)) or ww < 0.8:
            continue
        qb = np.array([x0, y0, x1, y1, x2, y2, ww], dtype=np.float32)
        al = _qbezier_arc_len(qb)
        chord = math.hypot(x2 - x0, y2 - y0)
        if al < 4.0 or (chord < 3.0 and al < 14.0):
            continue
        if _qbezier_ink_support(qb, q_roi) >= 0.35:
            good.append(qb)

    if not good:
        return np.zeros((0, 7), dtype=np.float32)

    # 3. Official DeepV `join_quad_beziers` (Paper App. C Eqs. 14-15) with tight fit tolerance so fillets stay crisp!
    arr = np.asarray(good, dtype=np.float32)
    w_med = float(np.clip(np.median(arr[:, 6]), 1.6, 4.5))
    merged = join_quad_beziers(torch.from_numpy(arr), join_tol=max(1.2, 0.45 * w_med), fit_tol=max(0.85, 0.35 * w_med), w_tol=np.inf)
    return merged.detach().cpu().numpy().astype(np.float32)


def _close_and_classify_roi_curves(
    qbs_1x: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    long_lines_raw: np.ndarray,
    q_hat_raw: np.ndarray,
    snap_ep_tol: float = 2.6,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Post-process DeepV-refined Quadratic Beziers inside a curved ROI:
      - Clip out curves lying strictly outside the rail/profile core box.
      - Remove pieces already represented by long horizontal bearing plates / clearance lines,
        while snapping rail foot/crown endpoints flush onto those horizontal lines!
      - Close nearby curve endpoints to exact shared vertices (watertight C0 profile).
      - Drop tiny corner bubbles (chord < 2.2 px).
      - Split into smooth SPLINEs vs crisp straight LINEs.
    """
    if len(qbs_1x) == 0:
        return [], []
    rx0, ry0, rx1, ry1 = roi_box

    # Filter curves belonging to the curved profile itself (exclude outer horizontal plate extensions)
    kept_qbs: List[np.ndarray] = []
    for qb in qbs_1x:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        # Midpoint of curve (t=0.5)
        mx = 0.25 * x0 + 0.5 * x1 + 0.25 * x2
        my = 0.25 * y0 + 0.5 * y1 + 0.25 * y2
        if not (rx0 - 3.5 <= mx <= rx1 + 3.5 and ry0 - 3.5 <= my <= ry1 + 3.5):
            continue
        # Reject tiny closed bubble loops
        chord = math.hypot(x2 - x0, y2 - y0)
        al = _qbezier_arc_len(qb)
        if al < 2.4 or (chord < 2.2 and al < 8.0):
            continue
        # Check if this piece is actually just a straight segment coinciding with an existing long H/V line
        dev = abs((x1 - x0) * (-(y2 - y0)) + (y1 - y0) * (x2 - x0)) / max(chord, 1e-6)
        if dev < 0.7 and chord >= 4.0:
            # Check overlap with any long line (L >= 28 px)
            is_dup_long = False
            for ln in long_lines_raw:
                lx1, ly1, lx2, ly2 = [float(v) for v in ln[:4]]
                lL = math.hypot(lx2 - lx1, ly2 - ly1)
                if lL < 28.0:
                    continue
                ux, uy = (lx2 - lx1) / lL, (ly2 - ly1) / lL
                d0 = abs(-(x0 - lx1) * uy + (y0 - ly1) * ux)
                d2 = abs(-(x2 - lx1) * uy + (y2 - ly1) * ux)
                t0 = (x0 - lx1) * ux + (y0 - ly1) * uy
                t2 = (x2 - lx1) * ux + (y2 - ly1) * uy
                if max(d0, d2) <= 2.2 and min(t0, t2) >= -3.0 and max(t0, t2) <= lL + 3.0:
                    is_dup_long = True
                    break
            if is_dup_long:
                continue
        kept_qbs.append(qb.copy())

    if not kept_qbs:
        return [], []

    qbs = np.asarray(kept_qbs, dtype=np.float64)

    # Deduplicate overlapping refined curves (same endpoints + midpoint within 2.0 px)
    lens = np.array([_qbezier_arc_len(q) for q in qbs])
    order = np.argsort(-lens)
    uniq: List[np.ndarray] = []
    for idx in order:
        q = qbs[idx]
        m = np.array([0.25 * q[0] + 0.5 * q[2] + 0.25 * q[4], 0.25 * q[1] + 0.5 * q[3] + 0.25 * q[5]])
        dup = False
        for u in uniq:
            # Check if q's 3 key points (p0, mid, p2) all lie within 2.0 px of u
            ts = np.linspace(0.0, 1.0, 17)
            uxs = (1 - ts) ** 2 * u[0] + 2 * (1 - ts) * ts * u[2] + ts**2 * u[4]
            uys = (1 - ts) ** 2 * u[1] + 2 * (1 - ts) * ts * u[3] + ts**2 * u[5]
            pts_q = np.array([[q[0], q[1]], [m[0], m[1]], [q[4], q[5]]])
            d_max = max(float(np.hypot(uxs - p[0], uys - p[1]).min()) for p in pts_q)
            if d_max <= 1.8:
                dup = True
                break
        if not dup:
            uniq.append(q)
    qbs = np.asarray(uniq, dtype=np.float64)

    # Watertight C0 endpoint clustering (snap curve endpoints within snap_ep_tol to exact shared vertex)
    K = len(qbs)
    endpoints = []  # list of (k, end_i in {0, 2})
    for k in range(K):
        endpoints.append((k, 0))
        endpoints.append((k, 2))

    # Union-find on endpoints within snap_ep_tol
    M = len(endpoints)
    parent = list(range(M))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def get_pt(idx_e: int) -> np.ndarray:
        k, ei = endpoints[idx_e]
        return qbs[k, 0:2] if ei == 0 else qbs[k, 4:6]

    for a in range(M):
        pa = get_pt(a)
        for b in range(a + 1, M):
            if endpoints[a][0] == endpoints[b][0]:
                continue
            pb = get_pt(b)
            if float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) <= snap_ep_tol:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

    clusters: Dict[int, List[int]] = {}
    for a in range(M):
        clusters.setdefault(find(a), []).append(a)
    for members in clusters.values():
        if len(members) >= 2:
            avg = np.mean([get_pt(m) for m in members], axis=0)
            for m in members:
                k, ei = endpoints[m]
                if ei == 0:
                    qbs[k, 0:2] = avg
                else:
                    qbs[k, 4:6] = avg

    # Snap remaining open endpoints near a long horizontal/vertical support line (e.g., bearing plate!)
    for k in range(K):
        for ei in (0, 2):
            pt = qbs[k, 0:2] if ei == 0 else qbs[k, 4:6]
            best_d, best_proj = 2.8, None
            for ln in long_lines_raw:
                lx1, ly1, lx2, ly2 = [float(v) for v in ln[:4]]
                lL = math.hypot(lx2 - lx1, ly2 - ly1)
                if lL < 28.0:
                    continue
                dx, dy = lx2 - lx1, ly2 - ly1
                t = max(0.0, min(1.0, ((pt[0] - lx1) * dx + (pt[1] - ly1) * dy) / (lL * lL)))
                px, py = lx1 + t * dx, ly1 + t * dy
                d = math.hypot(pt[0] - px, pt[1] - py)
                if d < best_d:
                    best_d, best_proj = d, (px, py)
            if best_proj is not None:
                if ei == 0:
                    qbs[k, 0], qbs[k, 1] = best_proj
                else:
                    qbs[k, 4], qbs[k, 5] = best_proj

    # Classify into crisp LINE vs smooth SPLINE
    out_qbs: List[List[float]] = []
    out_lines: List[List[float]] = []
    for qb in qbs:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        chord = math.hypot(x2 - x0, y2 - y0)
        if chord < 1.8:
            continue
        dev = abs((x1 - x0) * (-(y2 - y0)) + (y1 - y0) * (x2 - x0)) / chord
        if dev < max(0.38, 0.04 * chord):
            out_lines.append([x0, y0, x2, y2, ww])
        else:
            out_qbs.append([x0, y0, x1, y1, x2, y2, ww])
    return out_qbs, out_lines


def extract_curves_with_deepv_physics(
    geom_no_arrows_u8: np.ndarray,
    lines_raw_xyw: np.ndarray,
    q_hat: np.ndarray,
    curve_spec_path: str,
    curve_weights_path: str,
    device: torch.device,
    gen_reg_u8: Optional[np.ndarray] = None,
    opt_iters: int = 40,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, float]]:
    """Phase 2 Full Curve Engine:
      Part A: Co-circular CAD ARCs (e.g., Manhole semicircles) with sub-pixel q_hat polish.
      Part B: Real DeepV `model_curves.weights` + `QuadraticBezierTensor` GPU Physics +
              official `join_quad_beziers` on unmodified 2x curved ROIs (Railway Rails!).
      Part C: Drop overlapping fragmented straight chords inside recovered arcs/curved ROIs.
    """
    H, W = geom_no_arrows_u8.shape
    ink_bin = (geom_no_arrows_u8 < 210).astype(np.uint8)
    edt = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 5)

    # ================================================================
    # PART A: Exact Circular CAD ARCs (e.g., Manhole 180-deg semicircles)
    # ================================================================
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

    arc_ink = (ink_bin > 0) & (long_mask == 0)
    skel_arc = skeletonize(arc_ink)
    chains_arc = _trace_skeleton_chains(skel_arc)

    arc_cands = []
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
        if abs(float(angs[-1] - angs[0])) < math.radians(38.0):
            continue
        xs_i = np.clip(np.floor(ch[:, 0]).astype(int), 0, W - 1)
        ys_i = np.clip(np.floor(ch[:, 1]).astype(int), 0, H - 1)
        w_med = float(np.clip(np.median(edt[ys_i, xs_i]) * 2.0, 1.4, 6.0))
        arc_cands.append({"cx": cx, "cy": cy, "r": r, "pts": ch, "w": w_med})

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
            pts_i = np.vstack(grp_pts)
            pts_j = arc_cands[j]["pts"]
            ep_i = np.vstack([pts_i[0], pts_i[-1]])
            ep_j = np.vstack([pts_j[0], pts_j[-1]])
            min_ep_d = min(math.hypot(a[0] - b[0], a[1] - b[1]) for a in ep_i for b in ep_j)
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
        if rms > 0.95 or max_e > 2.6 or not (0.0 <= cx <= W and 0.0 <= cy <= H):
            continue
        if (all_pts[:, 1].max() >= H - 4) or (all_pts[:, 1].min() <= 4):
            continue

        raw_angs = np.arctan2(all_pts[:, 1] - cy, all_pts[:, 0] - cx) % (2 * math.pi)
        raw_angs.sort()
        gaps = np.diff(np.concatenate([raw_angs, [raw_angs[0] + 2 * math.pi]]))
        max_gap_idx = int(np.argmax(gaps))
        a_start = float(raw_angs[(max_gap_idx + 1) % len(raw_angs)])
        a_end = float(raw_angs[max_gap_idx])
        if a_end < a_start:
            a_end += 2 * math.pi
        sweep = a_end - a_start
        if sweep < math.radians(45.0):
            continue

        def _arc_score(ccx: float, ccy: float, rr: float) -> float:
            ts = np.linspace(a_start, a_end, max(36, int(sweep * rr * 1.5)))
            return float(_sample_q_bilinear(q_hat, ccx + rr * np.cos(ts), ccy + rr * np.sin(ts)).mean())

        best_s = _arc_score(cx, cy, r)
        for stp in (0.6, 0.25, 0.1):
            for dx, dy, dr in ((stp, 0, 0), (-stp, 0, 0), (0, stp, 0), (0, -stp, 0), (0, 0, stp), (0, 0, -stp)):
                sc = _arc_score(cx + dx, cy + dy, r + dr)
                if sc > best_s:
                    best_s, cx, cy, r = sc, cx + dx, cy + dy, r + dr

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
        ts_m = np.linspace(a_start, a_end, max(48, int((a_end - a_start) * r * 2)))
        pts_m = np.column_stack([cx + r * np.cos(ts_m), cy + r * np.sin(ts_m)]).astype(np.int32)
        cv2.polylines(arc_erase_mask, [pts_m], False, 1, max(7, int(round(w_avg)) + 6))

    arcs_arr = np.asarray(arcs_list, dtype=np.float32) if arcs_list else np.zeros((0, 6), dtype=np.float32)

    # ================================================================
    # PART B: Real DeepV Curve Engine (`model_curves.weights` + `QuadraticBezierTensor` + `join_qb`)
    # ================================================================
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

    # Detect curved ROI bounding boxes ONLY using rem_ink; NEVER subtract straight lines from the ROI image itself!
    rem_ink = ((ink_bin > 0) & (straight_long_mask == 0) & (arc_erase_mask == 0)).astype(np.uint8)
    nc_r, lab_r, st_r, _ = cv2.connectedComponentsWithStats(cv2.dilate(rem_ink, np.ones((3, 3), np.uint8)), 8)

    curved_rois: List[Tuple[int, int, int, int, np.ndarray]] = []
    for cid in range(1, nc_r):
        x0, y0, bw, bh, area = [int(v) for v in st_r[cid]]
        if area < 160 or max(bw, bh) < 20 or max(bw, bh) > 120:
            continue
        # Reject border-clipped stamp/title artifacts (e.g., bottom-left red stamp at y > H - 25!)
        if x0 <= 15 or y0 <= 15 or (x0 + bw) >= W - 15 or (y0 + bh) >= H - 25:
            continue
        comp_mask = ((lab_r[y0 : y0 + bh, x0 : x0 + bw] == cid) & (rem_ink[y0 : y0 + bh, x0 : x0 + bw] > 0)).astype(np.uint8)
        if int(comp_mask.sum()) < 80:
            continue
        sk_test = skeletonize(comp_mask > 0)
        chs_test = _trace_skeleton_chains(sk_test)
        curved_len = 0.0
        total_len = 0.0
        smooth_curve_chains = 0
        for ch in chs_test:
            al = float(np.hypot(np.diff(ch[:, 0]), np.diff(ch[:, 1])).sum())
            total_len += al
            s_rms, _ = _straight_line_rms(ch)
            c2_rms = _two_segment_corner_rms(ch)
            # Distinguish genuinely curved profiles (rails!) from sharp straight-sided gusset corners!
            if al >= 10.0 and s_rms >= 1.15 and c2_rms >= 0.72:
                curved_len += al
                smooth_curve_chains += 1
        if smooth_curve_chains < 1 or curved_len < 24.0 or (curved_len / max(total_len, 1e-6)) < 0.30:
            continue
        curved_rois.append((x0, y0, x0 + bw, y0 + bh, comp_mask))

    model_curves = None
    if curved_rois and curve_spec_path and curve_weights_path:
        model_curves = load_model(curve_spec_path).to(device)
        ckpt = serialize(torch.load(curve_weights_path, map_location=device, weights_only=False))
        model_curves.load_state_dict(ckpt["model_state_dict"])
        model_curves.eval()

    qbeziers_list: List[List[float]] = []
    rail_straight_list: List[List[float]] = []
    curved_region_mask = np.zeros((H, W), dtype=np.uint8)
    used_gen_rois = 0

    for (x0, y0, x1, y1, comp_mask) in curved_rois:
        pad = 10
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x1 + pad), min(H, y1 + pad)

        # Decide cleanly whether registered Nano Banana structural crop is pixel-verified (<0.75 px drift)
        use_gen = False
        if gen_reg_u8 is not None:
            raw_b = (geom_no_arrows_u8[py0:py1, px0:px1] < 210).astype(np.uint8)
            gen_b = (gen_reg_u8[py0:py1, px0:px1] < 210).astype(np.uint8)
            if raw_b.any() and gen_b.any():
                dt_r = cv2.distanceTransform(1 - raw_b, cv2.DIST_L2, 5)
                mean_drift = float(dt_r[gen_b > 0].mean())
                if mean_drift <= 0.75:
                    use_gen = True
                    used_gen_rois += 1

        # Crop UNMODIFIED clean source (rail crown + foot 100% intact!)
        roi_src = (gen_reg_u8 if use_gen else geom_no_arrows_u8)[py0:py1, px0:px1].copy()
        # Upscale 2x for DeepV's exact ABC-CAD operating scale (repatch_scale)
        S = 2
        roi_2x = cv2.resize(roi_src, ((px1 - px0) * S, (py1 - py0) * S), interpolation=cv2.INTER_CUBIC)
        # Clean anti-aliased crisp stroke thresholding to eliminate slight resize haze
        roi_2x = np.clip(np.where(roi_2x > 225, 255, roi_2x), 0, 255).astype(np.uint8)

        # Run REAL DeepV `model_curves.weights` + `QuadraticBezierTensor` GPU physics + `join_quad_beziers`!
        qbs_2x = refine_qbeziers_deepv_physics_gpu(
            roi_2x, model_curves=model_curves, device=device, opt_iters=opt_iters, lr=0.08, n_slots=10
        )

        # Map back to 1x global coordinates
        if len(qbs_2x) > 0:
            qbs_1x = qbs_2x.copy()
            qbs_1x[:, 0::2] = qbs_2x[:, 0::2] / float(S) + px0
            qbs_1x[:, 1::2] = qbs_2x[:, 1::2] / float(S) + py0
            qbs_1x[:, 6] = np.clip(qbs_2x[:, 6] / float(S), 1.2, 5.0)
            q_out, l_out = _close_and_classify_roi_curves(
                qbs_1x, (x0, y0, x1, y1), lines_raw_xyw, q_hat, snap_ep_tol=2.6
            )
            qbeziers_list.extend(q_out)
            rail_straight_list.extend(l_out)

        curved_region_mask[y0:y1, x0:x1] |= cv2.dilate(comp_mask, np.ones((7, 7), np.uint8))

    # ================================================================
    # PART C: Remove fragmented straight chords overlapping recovered ARCs / curved ROIs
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
        if L < 45.0 and (float((arc_erase_mask[ys, xs] > 0).mean()) >= 0.45 or (L < 24.0 and arc_erase_mask[my_i, mx_i] > 0)):
            continue
        ov_curve = float((curved_region_mask[ys, xs] > 0).mean())
        ep_in_curve = (curved_region_mask[ys[0], xs[0]] > 0) or (curved_region_mask[ys[-1], xs[-1]] > 0)
        if (L < 30.0 and ov_curve >= 0.45) or (not is_hv and L < 55.0 and (ov_curve >= 0.15 or ep_in_curve)):
            continue
        keep_lines.append(ln)

    cleaned_lines = np.asarray(keep_lines, dtype=np.float32) if keep_lines else np.zeros((0, 5), dtype=np.float32)
    qbeziers_arr = np.asarray(qbeziers_list, dtype=np.float32) if qbeziers_list else np.zeros((0, 7), dtype=np.float32)
    rail_lines_arr = np.asarray(rail_straight_list, dtype=np.float32) if rail_straight_list else np.zeros((0, 5), dtype=np.float32)
    stats = {
        "curved_rois": float(len(curved_rois)),
        "used_gen_verified_rois": float(used_gen_rois),
        "n_arcs": float(len(arcs_arr)),
        "n_qbeziers": float(len(qbeziers_arr)),
        "n_rail_lines": float(len(rail_lines_arr)),
    }
    return arcs_arr, qbeziers_arr, rail_lines_arr, cleaned_lines, stats
