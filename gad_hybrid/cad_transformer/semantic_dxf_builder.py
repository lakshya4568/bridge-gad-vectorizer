"""Semantic-Aware Native AutoCAD DXF Constructor v2 (Draftsman-Grade) powered by Trained CADTransUNet.

v2 Visual-QC Engineered Upgrades:
  1. Automatic Photometric Linen-Weave Pre-Cleaning for heavily aged/yellowed scans (e.g. N.R.H.Q.E.).
  2. Orientation-Guided Sub-Pixel Directional NMS on unified `clean_geo` (keeps 2-px parallel steel
     webs 100% separated with ZERO ladder bridging AND eliminates class-flicker line breaks!).
  3. Whole-Segment Semantic Majority Voting: traces complete unbroken lines first, then assigns each
     continuous entity cleanly to STRUCTURAL_LINES, DIMENSIONS, or CENTERLINES.
  4. Text-Halo Ghost Suppression: eliminates outline fragments inside dilated Transformer TEXT + OCR
     boxes while preserving real long girders passing behind text.
  5. Raw-Ink Verified Arrowheads vs 45-deg Architectural Ticks: measures actual dark-ink thickness &
     solidity so architectural slash ticks stay crisp 45-deg ticks and filled triangles become exact
     3-vertex AutoCAD SOLID arrowheads.
  6. Doubly-Dangling Micro-Stub Pruning + True Closed LWPOLYLINE Box/Flange Extraction + Native
     AutoCAD HATCH, CIRCLE, ARC, SPLINE, continuous CENTER linetype, and guided MTEXT.
"""

from __future__ import annotations

import math
import os
import time
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from gad_hybrid.cad_transformer.dataset_builder import (
    CLS_ARC,
    CLS_ARROW,
    CLS_CENTERLINE,
    CLS_DIMENSION,
    CLS_HATCH,
    CLS_STRUCTURAL,
    CLS_TEXT,
    NUM_CLASSES,
)
from gad_hybrid.cad_transformer.model import CADTransUNet

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

VIS_COLORS = np.array([
    [12, 16, 24],     # 0 BG
    [245, 247, 252],  # 1 STRUCTURAL - white
    [255, 65, 65],    # 2 ARC_CIRCLE - red
    [56, 189, 248],   # 3 CENTERLINE - cyan
    [74, 222, 128],   # 4 DIMENSION - green
    [250, 204, 21],   # 5 ARROW - yellow
    [251, 146, 60],   # 6 HATCH - orange
    [96, 165, 250],   # 7 TEXT - blue
], dtype=np.uint8)


# =====================================================================
# 0. Automatic Photometric Linen-Weave Cleaner (Only for Aged/Noisy Scans!)
# =====================================================================
def preprocess_for_transformer(img_rgb: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Detect aged yellowed / linen-weave scans and photometrically normalize them; pass crisp scans untouched."""
    r_med = float(np.median(img_rgb[:, :, 0]))
    b_med = float(np.median(img_rgb[:, :, 2]))
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)
    # Estimate background fiber noise using high-pass residual on bright paper pixels
    bright = gray > (float(np.percentile(gray, 70)) - 12.0)
    blur3 = cv2.GaussianBlur(gray, (5, 5), 1.2)
    bg_noise = float(np.std((gray.astype(np.float32) - blur3.astype(np.float32))[bright])) if bright.any() else 0.0
    yellowing = r_med - b_med

    if yellowing > 10.0 and bg_noise > 3.2:
        # Aged yellowed linen blueprint (e.g., N.R.H.Q.E.): rolling-ball background division + bilateral weave removal
        den = cv2.bilateralFilter(gray, d=5, sigmaColor=24, sigmaSpace=5)
        bg = cv2.GaussianBlur(den, (51, 51), 0).astype(np.float32)
        norm = np.clip((den.astype(np.float32) / np.maximum(bg, 40.0)) * 252.0, 0, 255)
        # Gentle contrast stretch suppressing faint background weave while keeping faint ink crisp
        norm = np.clip(255.0 - (255.0 - norm) * 1.45, 0, 255).astype(np.uint8)
        norm[norm > 236] = 255
        return np.stack([norm, norm, norm], axis=2), True

    return img_rgb, False


# =====================================================================
# 1. Seamless Full-Resolution Tiled Transformer Inference
# =====================================================================
def _hann_window_2d(size: int) -> np.ndarray:
    w1 = np.hanning(size + 2)[1:-1].astype(np.float32)
    w1 = np.clip(w1, 0.08, 1.0)
    return np.outer(w1, w1)


@torch.no_grad()
def predict_full_image(
    model: CADTransUNet,
    img_rgb: np.ndarray,
    device: torch.device,
    tile_size: int = 512,
    stride: int = 384,
    batch_size: int = 8,
) -> Dict[str, np.ndarray]:
    """Run seamless sliding-window Transformer inference at 1:1 native pixel resolution."""
    model.eval()
    clean_in, was_aged = preprocess_for_transformer(img_rgb)
    H, W = clean_in.shape[:2]
    pad_h = max(0, tile_size - H)
    pad_w = max(0, tile_size - W)
    work = cv2.copyMakeBorder(clean_in, 0, pad_h, 0, pad_w, cv2.BORDER_REPLICATE) if (pad_h or pad_w) else clean_in
    Hp, Wp = work.shape[:2]

    ys = list(range(0, max(1, Hp - tile_size + 1), stride))
    xs = list(range(0, max(1, Wp - tile_size + 1), stride))
    if ys[-1] + tile_size < Hp:
        ys.append(Hp - tile_size)
    if xs[-1] + tile_size < Wp:
        xs.append(Wp - tile_size)

    coords = [(y0, x0) for y0 in ys for x0 in xs]
    win = _hann_window_2d(tile_size)

    ori_ch = getattr(model, "orient_channels", 2)
    sem_acc = np.zeros((NUM_CLASSES, Hp, Wp), dtype=np.float32)
    geo_acc = np.zeros((Hp, Wp), dtype=np.float32)
    udf_acc = np.zeros((Hp, Wp), dtype=np.float32)
    ori_acc = np.zeros((ori_ch, Hp, Wp), dtype=np.float32)
    kp_acc = np.zeros((3, Hp, Wp), dtype=np.float32)
    w_acc = np.zeros((Hp, Wp), dtype=np.float32)

    use_bf16 = (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device)[0] >= 8
        and torch.cuda.is_bf16_supported()
    )
    use_amp = device.type == "cuda"

    for i in range(0, len(coords), batch_size):
        chunk = coords[i : i + batch_size]
        batch_np = []
        for y0, x0 in chunk:
            patch = work[y0 : y0 + tile_size, x0 : x0 + tile_size]
            x_t = (patch.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
            batch_np.append(x_t)
        bx = torch.from_numpy(np.stack(batch_np, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=torch.bfloat16 if use_bf16 else torch.float16):
            out = model(bx)
            sem_p = torch.softmax(out["sem_logits"], dim=1).float().cpu().numpy()
            geo_p = torch.sigmoid(out["geo_logit"][:, 0]).float().cpu().numpy()
            udf_p = out["udf_pred"][:, 0].float().cpu().numpy()
            ori_p = out["orient"].float().cpu().numpy()
            kp_p = torch.sigmoid(out["kp_logits"]).float().cpu().numpy()

        for k, (y0, x0) in enumerate(chunk):
            sem_acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += sem_p[k] * win[None]
            geo_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += geo_p[k] * win
            udf_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += udf_p[k] * win
            ori_acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += ori_p[k] * win[None]
            kp_acc[:, y0 : y0 + tile_size, x0 : x0 + tile_size] += kp_p[k] * win[None]
            w_acc[y0 : y0 + tile_size, x0 : x0 + tile_size] += win

    w_safe = np.maximum(w_acc, 1e-6)
    sem_probs = (sem_acc / w_safe[None])[:, :H, :W]
    clean_geo = (geo_acc / w_safe)[:H, :W]
    clean_udf = (udf_acc / w_safe)[:H, :W]
    orient = (ori_acc / w_safe[None])[:, :H, :W]
    if orient.shape[0] == 2:
        onorm = np.hypot(orient[0], orient[1])
        nz = onorm > 1e-4
        orient[0, nz] /= onorm[nz]
        orient[1, nz] /= onorm[nz]
    elif orient.shape[0] >= 4:
        # Preserve raw averaged 2-theta magnitude (drops near 0 at 90-deg corners!),
        # and normalize 4-theta cross-field to unit circle!
        onorm4 = np.hypot(orient[2], orient[3])
        nz4 = onorm4 > 1e-4
        orient[2, nz4] /= onorm4[nz4]
        orient[3, nz4] /= onorm4[nz4]
    kp = (kp_acc / w_safe[None])[:, :H, :W]

    return {
        "sem_probs": sem_probs,
        "sem_arg": sem_probs.argmax(axis=0).astype(np.uint8),
        "clean_geo": clean_geo,
        "clean_udf": clean_udf,
        "orient": orient,
        "kp": kp,
        "n_tiles": len(coords),
        "was_aged_cleaned": was_aged,
        "clean_in": clean_in,
    }


# =====================================================================
# 2. Orientation-Guided Sub-Pixel Directional NMS (Preserves 2-px Parallel Webs!)
# =====================================================================
def _directional_nms_ridge(
    geo_prob: np.ndarray,
    clean_udf: np.ndarray,
    orient: np.ndarray,
    kp_junction: np.ndarray,
    thresh: float = 0.28,
) -> np.ndarray:
    """Extract razor-sharp 1-px ridges from clean_geo + clean_udf without EVER merging 2-px parallel steel webs!"""
    # Fuse clean_geo probability with sharp UDF ridge (1 - udf) for maximum continuity & thinness
    score = 0.65 * geo_prob + 0.35 * np.clip(1.0 - clean_udf * 2.2, 0.0, 1.0)
    H, W = score.shape

    # Tangent angle theta in [0, pi) from (cos(2*theta), sin(2*theta)); normal = theta + pi/2
    theta = 0.5 * np.arctan2(orient[1], orient[0])
    nx = -np.sin(theta)
    ny = np.cos(theta)
    # Quantize normal offset to 8-neighbor unit step {-1, 0, 1}
    dx = np.round(nx).astype(np.int32)
    dy = np.round(ny).astype(np.int32)

    ys, xs = np.mgrid[0:H, 0:W]
    x_pos = np.clip(xs + dx, 0, W - 1)
    y_pos = np.clip(ys + dy, 0, H - 1)
    x_neg = np.clip(xs - dx, 0, W - 1)
    y_neg = np.clip(ys - dy, 0, H - 1)

    s_pos = score[y_pos, x_pos]
    s_neg = score[y_neg, x_neg]

    # Strict directional local maximum (allows tiny 0.015 tie margin so continuous ridges never shatter,
    # and preserves junctions where two orthogonal lines cross!)
    is_ridge = (score >= thresh) & (score >= s_pos - 0.012) & (score >= s_neg - 0.012)
    is_junc_bridge = (score >= thresh + 0.06) & (kp_junction > 0.30)
    ridge_bin = (is_ridge | is_junc_bridge).astype(np.uint8)
    return ridge_bin


# =====================================================================
# 3. Skeleton -> Ordered Chains & Clean Geometric Fitters
# =====================================================================
_NBR8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _extract_skeleton_chains(mask_bin: np.ndarray) -> List[np.ndarray]:
    if not mask_bin.any():
        return []
    skel = skeletonize(mask_bin > 0).astype(np.uint8)
    ys, xs = np.nonzero(skel)
    if len(ys) < 2:
        return []

    pts_set = set(zip(xs.tolist(), ys.tolist()))
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for x, y in pts_set:
        adj[(x, y)] = [(x + dx, y + dy) for dx, dy in _NBR8 if (x + dx, y + dy) in pts_set]

    terminals = {p for p, nbs in adj.items() if len(nbs) != 2}
    visited_edges = set()
    chains: List[np.ndarray] = []

    def ekey(a, b):
        return (a, b) if a < b else (b, a)

    for start in terminals:
        for nb in adj[start]:
            ek = ekey(start, nb)
            if ek in visited_edges:
                continue
            chain = [start, nb]
            visited_edges.add(ek)
            prev, cur = start, nb
            while cur not in terminals:
                nxts = [p for p in adj[cur] if p != prev]
                if not nxts:
                    break
                nxt = nxts[0]
                ek2 = ekey(cur, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, cur = cur, nxt
            if len(chain) >= 3:
                chains.append(np.array(chain, dtype=np.float32))

    for p in adj:
        for nb in adj[p]:
            ek = ekey(p, nb)
            if ek in visited_edges:
                continue
            chain = [p, nb]
            visited_edges.add(ek)
            prev, cur = p, nb
            while True:
                nxts = [q for q in adj[cur] if q != prev]
                if not nxts:
                    break
                nxt = nxts[0]
                ek2 = ekey(cur, nxt)
                if ek2 in visited_edges:
                    if nxt == p:
                        chain.append(p)
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, cur = cur, nxt
            if len(chain) >= 6:
                chains.append(np.array(chain, dtype=np.float32))

    return chains


def _rdp_indices(pts: np.ndarray, eps: float) -> List[int]:
    n = len(pts)
    if n <= 2:
        return [0, n - 1]
    keep = {0, n - 1}
    stack = [(0, n - 1)]
    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        a, b = pts[i0], pts[i1]
        ab = b - a
        l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
        sub = pts[i0 + 1 : i1]
        if l2 < 1e-8:
            dists = np.linalg.norm(sub - a, axis=1)
        else:
            dists = np.abs(ab[0] * (sub[:, 1] - a[1]) - ab[1] * (sub[:, 0] - a[0])) / math.sqrt(l2)
        k = int(np.argmax(dists))
        if float(dists[k]) > eps:
            mid = i0 + 1 + k
            keep.add(mid)
            stack.append((i0, mid))
            stack.append((mid, i1))
    return sorted(keep)


def _split_chain_into_lines(pts: np.ndarray, kp_corner: Optional[np.ndarray] = None, eps: float = 1.4) -> List[Tuple[float, float, float, float]]:
    if len(pts) < 3:
        return []
    idxs = set(_rdp_indices(pts, eps=eps))
    if kp_corner is not None and len(pts) >= 8:
        H, W = kp_corner.shape
        xs = np.clip(np.round(pts[:, 0]).astype(np.int32), 0, W - 1)
        ys = np.clip(np.round(pts[:, 1]).astype(np.int32), 0, H - 1)
        vals = kp_corner[ys, xs]
        for k in range(3, len(pts) - 3):
            if vals[k] > 0.45 and vals[k] >= vals[k - 1] and vals[k] >= vals[k + 1]:
                v1 = pts[k] - pts[max(0, k - 4)]
                v2 = pts[min(len(pts) - 1, k + 4)] - pts[k]
                n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if n1 > 1.5 and n2 > 1.5:
                    cos_a = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
                    if math.degrees(math.acos(cos_a)) > 18.0:
                        idxs.add(k)

    sidxs = sorted(idxs)
    segs: List[Tuple[float, float, float, float]] = []
    for a, b in zip(sidxs[:-1], sidxs[1:]):
        sub = pts[a : b + 1]
        if len(sub) < 2:
            continue
        mean = sub.mean(axis=0)
        centered = sub - mean
        _, eigvecs = np.linalg.eigh(centered.T @ centered)
        d = eigvecs[:, 1]
        proj = centered @ d
        p1 = mean + float(proj.min()) * d
        p2 = mean + float(proj.max()) * d
        if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) >= 4.0:
            segs.append((float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1])))
    return segs


# =====================================================================
# 4. Whole-Segment CAD Constraint Solver + Semantic Layer Majority Voter!
# =====================================================================
def _seg_angle_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    return math.degrees(math.atan2(y2 - y1, x2 - x1)) % 180.0


def _ang_diff_deg(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def _line_intersection(s1, s2) -> Optional[Tuple[float, float]]:
    x1, y1, x2, y2 = s1
    x3, y3, x4, y4 = s2
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    return (px, py)


def _point_to_seg_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def _snap_and_merge_segments(
    segs: List[Tuple[float, float, float, float]],
    bridge_mask: Optional[np.ndarray] = None,
    raw_ink_mask: Optional[np.ndarray] = None,
    max_plain_gap: float = 12.0,
    max_bridge_gap: float = 115.0,
    ortho_deg: float = 1.8,
    lock_tol: float = 6.0,
) -> List[Tuple[float, float, float, float]]:
    if not segs:
        return []

    snapped = []
    for x1, y1, x2, y2 in segs:
        ang = _seg_angle_deg(x1, y1, x2, y2)
        if min(ang, 180.0 - ang) <= ortho_deg:
            ym = 0.5 * (y1 + y2)
            snapped.append((min(x1, x2), ym, max(x1, x2), ym))
        elif abs(ang - 90.0) <= ortho_deg:
            xm = 0.5 * (x1 + x2)
            snapped.append((xm, min(y1, y2), xm, max(y1, y2)))
        else:
            snapped.append((x1, y1, x2, y2))

    H_bm, W_bm = bridge_mask.shape if bridge_mask is not None else (0, 0)

    def gap_has_support(ax: float, ay: float, bx: float, by: float) -> bool:
        L = math.hypot(bx - ax, by - ay)
        n = max(4, int(L / 1.5))
        if bridge_mask is not None:
            xs = np.clip(np.round(np.linspace(ax, bx, n)).astype(np.int32), 0, W_bm - 1)
            ys = np.clip(np.round(np.linspace(ay, by, n)).astype(np.int32), 0, H_bm - 1)
            if float(bridge_mask[ys, xs].mean()) >= 0.22:
                return True
        if raw_ink_mask is not None and L <= 28.0:
            Hi, Wi = raw_ink_mask.shape
            xs = np.clip(np.round(np.linspace(ax, bx, n)).astype(np.int32), 0, Wi - 1)
            ys = np.clip(np.round(np.linspace(ay, by, n)).astype(np.int32), 0, Hi - 1)
            if float(raw_ink_mask[ys, xs].mean()) >= 0.45:
                return True
        return False

    work = sorted(snapped, key=lambda s: -math.hypot(s[2] - s[0], s[3] - s[1]))
    used = [False] * len(work)
    merged: List[Tuple[float, float, float, float]] = []

    for i in range(len(work)):
        if used[i]:
            continue
        used[i] = True
        x1, y1, x2, y2 = work[i]
        ang = _seg_angle_deg(x1, y1, x2, y2)
        rad = math.radians(ang)
        ux, uy = math.cos(rad), math.sin(rad)
        nx, ny = -uy, ux

        changed = True
        while changed:
            changed = False
            ox, oy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            p1 = (x1 - ox) * ux + (y1 - oy) * uy
            p2 = (x2 - ox) * ux + (y2 - oy) * uy
            lo, hi = min(p1, p2), max(p1, p2)

            for j in range(len(work)):
                if used[j]:
                    continue
                bx1, by1, bx2, by2 = work[j]
                if _ang_diff_deg(ang, _seg_angle_deg(bx1, by1, bx2, by2)) > 2.2:
                    continue
                # Strict 1.45-px perpendicular tolerance keeps 2-px parallel steel webs 100% SEPARATE!
                d1 = abs((bx1 - ox) * nx + (by1 - oy) * ny)
                d2 = abs((bx2 - ox) * nx + (by2 - oy) * ny)
                if max(d1, d2) > 1.45:
                    continue
                q1 = (bx1 - ox) * ux + (by1 - oy) * uy
                q2 = (bx2 - ox) * ux + (by2 - oy) * uy
                qlo, qhi = min(q1, q2), max(q1, q2)
                gap = max(0.0, max(qlo - hi, lo - qhi))
                if gap <= max_plain_gap:
                    ok = True
                elif gap <= max_bridge_gap:
                    if qlo > hi:
                        ga_x, ga_y = ox + hi * ux, oy + hi * uy
                        gb_x, gb_y = ox + qlo * ux, oy + qlo * uy
                    else:
                        ga_x, ga_y = ox + qhi * ux, oy + qhi * uy
                        gb_x, gb_y = ox + lo * ux, oy + lo * uy
                    ok = gap_has_support(ga_x, ga_y, gb_x, gb_y)
                else:
                    ok = False

                if ok:
                    used[j] = True
                    L_cur = max(1.0, hi - lo)
                    L_new = max(1.0, qhi - qlo)
                    off_n = 0.5 * (((bx1 - ox) * nx + (by1 - oy) * ny) + ((bx2 - ox) * nx + (by2 - oy) * ny))
                    shift_n = off_n * (L_new / (L_cur + L_new))
                    ox_n, oy_n = ox + shift_n * nx, oy + shift_n * ny
                    nlo, nhi = min(lo, qlo), max(hi, qhi)
                    x1, y1 = ox_n + nlo * ux, oy_n + nlo * uy
                    x2, y2 = ox_n + nhi * ux, oy_n + nhi * uy
                    if min(ang, 180.0 - ang) <= ortho_deg:
                        ym = 0.5 * (y1 + y2)
                        x1, y1, x2, y2 = min(x1, x2), ym, max(x1, x2), ym
                    elif abs(ang - 90.0) <= ortho_deg:
                        xm = 0.5 * (x1 + x2)
                        x1, y1, x2, y2 = xm, min(y1, y2), xm, max(y1, y2)
                    changed = True

        if math.hypot(x2 - x1, y2 - y1) >= 5.0:
            merged.append((x1, y1, x2, y2))

    # Non-parallel exact pairwise intersection locking (preserves H/V axes & 2-px parallel webs!)
    N = len(merged)
    angs = [_seg_angle_deg(*s) for s in merged]
    locked = [list(s) for s in merged]
    for i in range(N):
        x1, y1, x2, y2 = locked[i]
        for end_idx in (0, 1):
            ex, ey = (x1, y1) if end_idx == 0 else (x2, y2)
            ox, oy = (x2, y2) if end_idx == 0 else (x1, y1)
            best_pt, best_d = None, lock_tol
            for j in range(N):
                if i == j or _ang_diff_deg(angs[i], angs[j]) < 14.0:
                    continue
                bx1, by1, bx2, by2 = locked[j]
                if min(bx1, bx2) - lock_tol > ex or ex > max(bx1, bx2) + lock_tol:
                    continue
                if min(by1, by2) - lock_tol > ey or ey > max(by1, by2) + lock_tol:
                    continue
                if _point_to_seg_dist(ex, ey, bx1, by1, bx2, by2) > lock_tol:
                    continue
                ipt = _line_intersection((x1, y1, x2, y2), (bx1, by1, bx2, by2))
                if ipt is None:
                    continue
                d_ep = math.hypot(ipt[0] - ex, ipt[1] - ey)
                if d_ep < best_d and _point_to_seg_dist(ipt[0], ipt[1], bx1, by1, bx2, by2) <= lock_tol:
                    if math.hypot(ipt[0] - ox, ipt[1] - oy) >= 4.0:
                        best_d = d_ep
                        best_pt = ipt
            if best_pt is not None:
                if end_idx == 0:
                    locked[i][0], locked[i][1] = best_pt[0], best_pt[1]
                    x1, y1 = best_pt
                else:
                    locked[i][2], locked[i][3] = best_pt[0], best_pt[1]
                    x2, y2 = best_pt

    return [(float(s[0]), float(s[1]), float(s[2]), float(s[3])) for s in locked]


def _prune_isolated_micro_stubs(
    segs: List[Tuple[float, float, float, float]],
    min_isolated_len: float = 12.0,
    touch_tol: float = 3.5,
) -> List[Tuple[float, float, float, float]]:
    """Remove tiny doubly-dangling noise fragments (<12 px with NEITHER endpoint touching any other line)."""
    if len(segs) <= 1:
        return segs
    keep = []
    for i, (x1, y1, x2, y2) in enumerate(segs):
        L = math.hypot(x2 - x1, y2 - y1)
        if L >= min_isolated_len:
            keep.append((x1, y1, x2, y2))
            continue
        # Keep short segment if AT LEAST ONE endpoint connects cleanly to another line (e.g., stiffener tick!)
        connected = False
        for j, (bx1, by1, bx2, by2) in enumerate(segs):
            if i == j:
                continue
            if (min(bx1, bx2) - touch_tol <= x1 <= max(bx1, bx2) + touch_tol and
                min(by1, by2) - touch_tol <= y1 <= max(by1, by2) + touch_tol and
                _point_to_seg_dist(x1, y1, bx1, by1, bx2, by2) <= touch_tol):
                connected = True
                break
            if (min(bx1, bx2) - touch_tol <= x2 <= max(bx1, bx2) + touch_tol and
                min(by1, by2) - touch_tol <= y2 <= max(by1, by2) + touch_tol and
                _point_to_seg_dist(x2, y2, bx1, by1, bx2, by2) <= touch_tol):
                connected = True
                break
        if connected:
            keep.append((x1, y1, x2, y2))
    return keep


def _classify_segment_majority_vote(
    seg: Tuple[float, float, float, float],
    sem_probs: np.ndarray,
    text_halo_mask: np.ndarray,
) -> Optional[str]:
    """Assign a complete continuous line segment to STRUCTURAL_LINES, DIMENSIONS, or CENTERLINES via majority vote!

    Returns None if segment is a short text-halo ghost fragment wholly inside dilated TEXT/OCR boxes.
    """
    x1, y1, x2, y2 = seg
    L = math.hypot(x2 - x1, y2 - y1)
    H, W = sem_probs.shape[1:]
    n = max(5, int(L / 1.5))
    xs = np.clip(np.round(np.linspace(x1, x2, n)).astype(np.int32), 0, W - 1)
    ys = np.clip(np.round(np.linspace(y1, y2, n)).astype(np.int32), 0, H - 1)

    # Filter out short ghost outline fragments trapped inside bold serif TEXT halos (e.g. STIFF., WEB PL.)
    halo_frac = float(text_halo_mask[ys, xs].mean())
    if halo_frac >= 0.72 and L < 75.0:
        return None

    # Discard stray fragments sitting mostly on HATCH or ARROWHEAD blobs
    p_str = float(sem_probs[CLS_STRUCTURAL, ys, xs].mean())
    p_dim = float(sem_probs[CLS_DIMENSION, ys, xs].mean())
    p_cl = float(sem_probs[CLS_CENTERLINE, ys, xs].mean())
    p_arc = float(sem_probs[CLS_ARC, ys, xs].mean())
    p_hat = float(sem_probs[CLS_HATCH, ys, xs].mean())
    p_arr = float(sem_probs[CLS_ARROW, ys, xs].mean())
    p_txt = float(sem_probs[CLS_TEXT, ys, xs].mean())

    # If predominantly HATCH, ARROW, ARC, or TEXT (and short), let their dedicated native entity builders handle it!
    if p_hat > max(p_str, p_dim, p_cl) * 1.15 and L < 45.0:
        return None
    if p_arr > max(p_str, p_dim, p_cl) * 1.15 and L < 32.0:
        return None
    if p_arc > max(p_str, p_dim, p_cl) * 1.35 and L < 40.0:
        return None
    if p_txt > max(p_str, p_dim, p_cl) * 1.25 and L < 60.0:
        return None

    # Clean 3-way semantic decision for line entities (bias slightly toward STRUCTURAL on ties)
    if p_dim > p_str * 1.05 and p_dim >= p_cl:
        return "DIMENSIONS"
    if p_cl > p_str * 1.10 and p_cl > p_dim:
        return "CENTERLINES"
    return "STRUCTURAL_LINES"


def _extract_closed_polylines_and_lines(
    segs: List[Tuple[float, float, float, float]],
    snap_px: float = 2.6,
) -> Tuple[List[List[Tuple[float, float]]], List[Tuple[float, float, float, float]]]:
    if not segs:
        return [], []
    verts: List[Tuple[float, float]] = []

    def get_vid(px: float, py: float) -> int:
        for idx, (vx, vy) in enumerate(verts):
            if abs(vx - px) <= snap_px and abs(vy - py) <= snap_px:
                return idx
        verts.append((px, py))
        return len(verts) - 1

    edges: List[Tuple[int, int, int]] = []
    adj: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    for si, (x1, y1, x2, y2) in enumerate(segs):
        u, v = get_vid(x1, y1), get_vid(x2, y2)
        if u == v:
            continue
        edges.append((u, v, si))
        adj[u].append((v, si))
        adj[v].append((u, si))

    used_seg = set()
    polylines: List[List[Tuple[float, float]]] = []

    # 1. Pure degree-2 closed loops
    vis_v = set()
    for start in list(adj.keys()):
        if start in vis_v or len(adj[start]) != 2:
            continue
        comp_v, comp_s = [], []
        cur, prev, is_loop = start, -1, True
        while True:
            vis_v.add(cur)
            comp_v.append(cur)
            if len(adj[cur]) != 2:
                is_loop = False
                break
            nxts = [(nb, si) for nb, si in adj[cur] if nb != prev]
            if not nxts:
                is_loop = False
                break
            nb, si = nxts[0]
            comp_s.append(si)
            if nb == start:
                break
            if nb in vis_v:
                is_loop = False
                break
            prev, cur = cur, nb
        if is_loop and 3 <= len(comp_v) <= 24:
            polylines.append([verts[v] for v in comp_v])
            used_seg.update(comp_s)

    # 2. Clean rectangular 4-cycles using unused edges
    for u, v, si in edges:
        if si in used_seg:
            continue
        found = None
        for w, s2 in adj[v]:
            if w == u or s2 in used_seg:
                continue
            for z, s3 in adj[w]:
                if z in (u, v) or s3 in used_seg:
                    continue
                for back, s4 in adj[z]:
                    if back == u and s4 not in used_seg:
                        found = ([u, v, w, z], [si, s2, s3, s4])
                        break
                if found:
                    break
            if found:
                break
        if found:
            cy_v, cy_s = found
            area = float(cv2.contourArea(np.array([verts[k] for k in cy_v], dtype=np.float32)))
            if area >= 60.0:
                polylines.append([verts[k] for k in cy_v])
                used_seg.update(cy_s)

    rem_lines = [segs[i] for i in range(len(segs)) if i not in used_seg]
    return polylines, rem_lines


# =====================================================================
# 5. Native CIRCLE, ARC & SPLINE Constructor
# =====================================================================
def _fit_circle_kasa(pts: np.ndarray) -> Tuple[float, float, float, float]:
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy = float(sol[0]), float(sol[1])
    r = math.sqrt(max(1e-6, float(sol[2]) + cx * cx + cy * cy))
    rms = float(np.sqrt(np.mean((np.hypot(x - cx, y - cy) - r) ** 2)))
    return cx, cy, r, rms


def _extract_arcs_circles_splines(
    arc_prob: np.ndarray,
    clean_geo: np.ndarray,
) -> Tuple[List[Dict], List[Dict], List[List[Tuple[float, float]]]]:
    mask = ((arc_prob > 0.34) & ((clean_geo > 0.22) | (arc_prob > 0.56))).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    chains = _extract_skeleton_chains(mask)

    circles, arcs, splines = [], [], []
    for pts in chains:
        if len(pts) < 6:
            continue
        arc_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if arc_len < 9.0:
            continue
        chord_len = float(np.linalg.norm(pts[-1] - pts[0]))
        is_closed = chord_len < max(6.0, 0.22 * arc_len)
        cx, cy, r, rms = _fit_circle_kasa(pts)
        unwrapped = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
        sweep_deg = float(abs(np.degrees(unwrapped[-1] - unwrapped[0])))

        if is_closed and 4.0 <= r <= 550.0 and rms <= max(2.2, 0.06 * r) and sweep_deg >= 250.0:
            if not any(math.hypot(c["cx"] - cx, c["cy"] - cy) < 4.0 and abs(c["r"] - r) < 4.0 for c in circles):
                circles.append({"cx": cx, "cy": cy, "r": r})
            continue

        if (not is_closed) and 5.0 <= r <= 1200.0 and sweep_deg >= 22.0 and rms <= max(1.8, 0.04 * r):
            bulge = r * (1.0 - math.cos(math.radians(min(180.0, sweep_deg) / 2.0)))
            if bulge >= 1.8:
                arcs.append({
                    "cx": cx, "cy": cy, "r": r,
                    "a_start_img": float(np.degrees(unwrapped[0])),
                    "a_end_img": float(np.degrees(unwrapped[-1])),
                })
                continue

        if arc_len >= 14.0:
            step = max(1, len(pts) // 18)
            sub = pts[::step].tolist()
            if sub[-1] != pts[-1].tolist():
                sub.append(pts[-1].tolist())
            if len(sub) >= 3:
                splines.append([(float(p[0]), float(p[1])) for p in sub])

    return circles, arcs, splines


# =====================================================================
# 6. Raw-Ink Verified Arrowhead (SOLID) vs 45-deg Architectural Tick Builder!
# =====================================================================
def _extract_arrowheads_and_ticks(
    arrow_prob: np.ndarray,
    kp_arrow: np.ndarray,
    raw_ink_mask: np.ndarray,
    dim_segs: List[Tuple[float, float, float, float]],
    struct_segs: List[Tuple[float, float, float, float]],
) -> Tuple[List[List[Tuple[float, float]]], List[Tuple[float, float, float, float]]]:
    """Use actual raw-scan dark ink inside Transformer ARROW blobs to cleanly distinguish ticks from SOLID arrows!"""
    H, W = arrow_prob.shape
    mask = ((arrow_prob > 0.42) | (kp_arrow > 0.50)).astype(np.uint8)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    ep_pts, ep_dirs = [], []
    for x1, y1, x2, y2 in dim_segs + struct_segs:
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 6.0:
            continue
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        ep_pts.append([x1, y1]); ep_dirs.append([-ux, -uy])
        ep_pts.append([x2, y2]); ep_dirs.append([ux, uy])
    ep_tree = cKDTree(np.array(ep_pts, dtype=np.float32)) if ep_pts else None

    solid_arrows: List[List[Tuple[float, float]]] = []
    tick_lines: List[Tuple[float, float, float, float]] = []

    for cid in range(1, n_cc):
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if max(w, h) < 4 or max(w, h) > 65:
            continue

        # Inspect actual raw-scan ink pixels strictly inside this arrow component!
        blob_local = (labels[y0 : y0 + h, x0 : x0 + w] == cid)
        ink_local = raw_ink_mask[y0 : y0 + h, x0 : x0 + w] & blob_local
        n_ink = int(ink_local.sum())
        if n_ink < 8:
            continue  # Skip empty-space ghost predictions!

        # Measure real ink stroke half-thickness via distance transform
        dt_ink = distance_transform_edt(ink_local)
        max_r = float(dt_ink.max())

        ys, xs = np.nonzero(ink_local)
        pts = np.column_stack([xs + x0, ys + y0]).astype(np.float32)
        mean = pts.mean(axis=0)
        cx, cy = float(mean[0]), float(mean[1])
        cov = (pts - mean).T @ (pts - mean) / max(1, len(pts))
        eigvals, eigvecs = np.linalg.eigh(cov)
        major = eigvecs[:, 1]
        minor = eigvecs[:, 0]
        lam_maj = math.sqrt(max(1e-4, float(eigvals[1])))
        lam_min = math.sqrt(max(1e-4, float(eigvals[0])))
        length = 3.2 * lam_maj
        width = 3.2 * lam_min
        ang = math.degrees(math.atan2(float(major[1]), float(major[0]))) % 180.0

        # 1. Crisp 45-deg architectural slash tick (thin diagonal ink stroke, max_r < 2.2 px!)
        is_diag_ang = (22.0 <= ang <= 68.0) or (112.0 <= ang <= 158.0)
        if is_diag_ang and max_r < 2.25 and length <= 22.0:
            hl = max(4.0, min(9.0, 0.52 * length))
            dx, dy = float(major[0]) * hl, float(major[1]) * hl
            tick_lines.append((cx - dx, cy - dy, cx + dx, cy + dy))
            continue

        # 2. Genuine filled triangular arrowhead (require solid thickness max_r >= 1.85 px)
        if max_r < 1.85:
            continue
        dx, dy = float(major[0]), float(major[1])
        proj = (pts - mean) @ major
        pos_spread = float(np.std(((pts[proj > 0] - mean) @ minor))) if (proj > 0).sum() >= 3 else 1.0
        neg_spread = float(np.std(((pts[proj <= 0] - mean) @ minor))) if (proj <= 0).sum() >= 3 else 1.0
        if neg_spread < pos_spread:
            dx, dy = -dx, -dy
        tip_x, tip_y = cx + dx * 0.52 * length, cy + dy * 0.52 * length

        # Snap tip cleanly to attached dimension/leader shaft endpoint if within 12 px
        if ep_tree is not None:
            dist, idx = ep_tree.query([cx, cy], k=1)
            if dist <= 12.0:
                dx, dy = ep_dirs[idx]
                tip_x, tip_y = float(ep_pts[idx][0]), float(ep_pts[idx][1])

        alen = max(6.5, min(20.0, length))
        ahw = max(2.2, min(7.0, 0.5 * width))
        bx, by = tip_x - dx * alen, tip_y - dy * alen
        nx, ny = -dy, dx
        solid_arrows.append([
            (tip_x, tip_y),
            (bx + nx * ahw, by + ny * ahw),
            (bx - nx * ahw, by - ny * ahw),
        ])

    return solid_arrows, tick_lines


# =====================================================================
# 7. Native AutoCAD HATCH & Guided High-Res OCR MTEXT
# =====================================================================
def _extract_native_hatches(hatch_prob: np.ndarray, struct_mask: np.ndarray) -> List[Dict]:
    h_bin = (hatch_prob > 0.36).astype(np.uint8)
    if int(h_bin.sum()) < 180:
        return []
    wall_barrier = cv2.dilate((struct_mask > 0).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1)
    closed = cv2.morphologyEx(h_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
    closed[wall_barrier > 0] = 0
    closed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))

    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return []
    hier = hierarchy[0]
    hatches = []
    for i, cnt in enumerate(contours):
        if hier[i][3] != -1:
            continue
        area = float(cv2.contourArea(cnt))
        if area < 280.0:
            continue
        approx = cv2.approxPolyDP(cnt, epsilon=2.2, closed=True)
        if len(approx) < 3:
            continue
        outer = [(float(p[0][0]), float(p[0][1])) for p in approx]
        holes = []
        child = hier[i][2]
        while child != -1:
            if float(cv2.contourArea(contours[child])) >= 120.0:
                hc = cv2.approxPolyDP(contours[child], epsilon=2.0, closed=True)
                if len(hc) >= 3:
                    holes.append([(float(p[0][0]), float(p[0][1])) for p in hc])
            child = hier[child][0]
        hatches.append({"outer": outer, "holes": holes, "area": area})
    return hatches


def _extract_guided_mtext(img_rgb: np.ndarray, text_prob: np.ndarray) -> Tuple[List[Dict], np.ndarray]:
    """Run RapidOCR (0-deg & 90-deg) validated by Transformer TEXT mask; also returns OCR box mask for halo cleanup."""
    H, W = img_rgb.shape[:2]
    ocr_box_mask = np.zeros((H, W), dtype=np.uint8)
    try:
        from rapidocr_onnxruntime import RapidOCR
    except Exception:
        return [], ocr_box_mask

    ocr = RapidOCR()
    results: List[Dict] = []

    def run_pass(im_bgr: np.ndarray, rot_deg: int):
        res, _ = ocr(im_bgr)
        if not res:
            return
        for box, txt, score in res:
            txt = str(txt).strip()
            if not txt or float(score) < 0.45:
                continue
            pts = np.array(box, dtype=np.float32)
            if rot_deg == 90:
                orig_x = pts[:, 1].copy()
                orig_y = (H - 1) - pts[:, 0].copy()
                pts = np.column_stack([orig_x, orig_y])
            x0, y0 = float(pts[:, 0].min()), float(pts[:, 1].min())
            x1, y1 = float(pts[:, 0].max()), float(pts[:, 1].max())
            ix0, iy0 = max(0, int(x0)), max(0, int(y0))
            ix1, iy1 = min(W, int(x1)), min(H, int(y1))
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            t_sup = float(text_prob[iy0:iy1, ix0:ix1].max())
            if float(score) < 0.65 and t_sup < 0.25:
                continue
            cv2.rectangle(ocr_box_mask, (max(0, ix0 - 3), max(0, iy0 - 3)), (min(W - 1, ix1 + 3), min(H - 1, iy1 + 3)), 1, -1)
            char_h = max(7.0, min(42.0, (x1 - x0) * 0.72 if rot_deg == 90 else (y1 - y0) * 0.75))
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            if any(abs(r["cx"] - cx) < 12.0 and abs(r["cy"] - cy) < 12.0 for r in results):
                continue
            results.append({
                "x": x0, "y": y0 if rot_deg == 0 else y1,
                "cx": cx, "cy": cy,
                "text": txt, "height": round(char_h, 1), "rot": rot_deg,
            })

    im_bgr = img_rgb[:, :, ::-1].copy()
    run_pass(im_bgr, rot_deg=0)
    run_pass(cv2.rotate(im_bgr, cv2.ROTATE_90_CLOCKWISE), rot_deg=90)
    return results, ocr_box_mask


# =====================================================================
# 8. End-to-End Semantic CAD -> Native AutoCAD R2010 DXF Builder v2
# =====================================================================
def build_semantic_dxf(
    model: CADTransUNet,
    img_rgb: np.ndarray,
    out_dxf_path: str,
    device: torch.device,
    run_ocr: bool = True,
    qc_board_path: Optional[str] = None,
) -> Dict:
    t0 = time.time()
    H, W = img_rgb.shape[:2]

    # 1. Seamless full-res Transformer inference (with auto linen-weave cleaner on aged scans)
    pred = predict_full_image(model, img_rgb, device=device)
    t_inf = time.time() - t0
    sem_p = pred["sem_probs"]
    clean_geo = pred["clean_geo"]
    clean_udf = pred["clean_udf"]
    orient = pred["orient"]
    kp = pred["kp"]

    # Raw-scan dark ink mask (adaptive to paper brightness)
    gray_clean = cv2.cvtColor(pred["clean_in"], cv2.COLOR_RGB2GRAY)
    bg_med = float(np.percentile(gray_clean, 80))
    raw_ink_mask = (gray_clean < max(40.0, bg_med - 22.0))

    # 2. Guided OCR first so we have exact OCR bounding boxes for bold-serif text-halo cleanup!
    mtexts, ocr_box_mask = _extract_guided_mtext(pred["clean_in"], sem_p[CLS_TEXT]) if run_ocr else ([], np.zeros((H, W), dtype=np.uint8))
    text_halo = cv2.dilate((sem_p[CLS_TEXT] > 0.34).astype(np.uint8), np.ones((7, 7), np.uint8), iterations=1)
    text_halo = np.maximum(text_halo, ocr_box_mask)

    # 3. Orientation-Guided 1-px Directional NMS on UNIFIED geometry (ZERO class-flicker holes & ZERO parallel-web bridging!)
    ridge_bin = _directional_nms_ridge(clean_geo, clean_udf, orient, kp[1], thresh=0.28)
    # Exclude dominant ARC_CIRCLE & HATCH & ARROW blobs from straight-line tracing
    non_line = (sem_p[CLS_ARC] > 0.45) | (sem_p[CLS_HATCH] > 0.48) | (sem_p[CLS_ARROW] > 0.55)
    ridge_lines = (ridge_bin > 0) & (~non_line)

    raw_segs: List[Tuple[float, float, float, float]] = []
    for ch in _extract_skeleton_chains(ridge_lines.astype(np.uint8)):
        raw_segs.extend(_split_chain_into_lines(ch, kp_corner=kp[0], eps=1.35))

    # Bridge mask = TEXT + ARROW + T/X junctions (allows straight lines to bridge seamlessly across text!)
    bridge_mask = ((sem_p[CLS_TEXT] + sem_p[CLS_ARROW] + kp[1]) > 0.28).astype(np.uint8)
    unified_segs = _snap_and_merge_segments(
        raw_segs,
        bridge_mask=bridge_mask,
        raw_ink_mask=raw_ink_mask,
        max_plain_gap=11.0,
        max_bridge_gap=115.0,
        lock_tol=6.0,
    )
    unified_segs = _prune_isolated_micro_stubs(unified_segs, min_isolated_len=12.0, touch_tol=3.5)

    # 4. Whole-Segment Semantic Majority Voting -> clean layer assignment!
    struct_segs_all, dim_segs_raw, cl_segs_raw = [], [], []
    for seg in unified_segs:
        ly = _classify_segment_majority_vote(seg, sem_p, text_halo)
        if ly == "STRUCTURAL_LINES":
            struct_segs_all.append(seg)
        elif ly == "DIMENSIONS":
            dim_segs_raw.append(seg)
        elif ly == "CENTERLINES":
            cl_segs_raw.append(seg)

    # Secondary wide-gap collinear linking strictly for CENTERLINES (turns 25 dashes into 1 continuous CENTER line!)
    centerlines = _snap_and_merge_segments(cl_segs_raw, bridge_mask=None, max_plain_gap=55.0, max_bridge_gap=85.0, lock_tol=3.5)
    dim_lines = _snap_and_merge_segments(dim_segs_raw, bridge_mask=bridge_mask, raw_ink_mask=raw_ink_mask, max_plain_gap=14.0, max_bridge_gap=130.0, lock_tol=5.0)
    struct_polylines, struct_lines = _extract_closed_polylines_and_lines(struct_segs_all, snap_px=2.6)

    # 5. Native CIRCLE, ARC, SPLINE from ARC_CIRCLE head!
    circles, arcs, splines = _extract_arcs_circles_splines(sem_p[CLS_ARC], clean_geo)

    # 6. Raw-Ink Verified SOLID Arrowheads vs 45-deg Architectural Ticks!
    solid_arrows, tick_lines = _extract_arrowheads_and_ticks(sem_p[CLS_ARROW], kp[2], raw_ink_mask, dim_lines, struct_segs_all)

    # 7. Real Native AutoCAD HATCH Entities bounded by structural lines!
    struct_barrier = np.zeros((H, W), dtype=np.uint8)
    for x1, y1, x2, y2 in struct_segs_all:
        cv2.line(struct_barrier, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, 2)
    native_hatches = _extract_native_hatches(sem_p[CLS_HATCH], struct_barrier)

    # 8. Write Clean AutoCAD R2010 DXF
    os.makedirs(os.path.dirname(os.path.abspath(out_dxf_path)), exist_ok=True)
    doc = ezdxf.new("R2010", setup=True)
    msp = doc.modelspace()

    for lname, col, ltype in (
        ("STRUCTURAL_LINES", 7, "CONTINUOUS"),
        ("ARCS_CURVES", 1, "CONTINUOUS"),
        ("SPLINES_DETAILS", 6, "CONTINUOUS"),
        ("CENTERLINES", 4, "CENTER"),
        ("DIMENSIONS", 3, "CONTINUOUS"),
        ("ARROWHEADS_SOLID", 2, "CONTINUOUS"),
        ("HATCHING", 8, "CONTINUOUS"),
        ("OCR_MTEXT", 5, "CONTINUOUS"),
    ):
        if lname not in doc.layers:
            doc.layers.add(lname, color=col, linetype=ltype if ltype in doc.linetypes else "CONTINUOUS")

    def c_pt(x: float, y: float) -> Tuple[float, float]:
        return (round(float(x), 3), round(float(H - y), 3))

    for x1, y1, x2, y2 in struct_lines:
        msp.add_line(c_pt(x1, y1), c_pt(x2, y2), dxfattribs={"layer": "STRUCTURAL_LINES"})
    for poly in struct_polylines:
        msp.add_lwpolyline([c_pt(x, y) for x, y in poly], close=True, dxfattribs={"layer": "STRUCTURAL_LINES"})
    for ci in circles:
        msp.add_circle(c_pt(ci["cx"], ci["cy"]), round(float(ci["r"]), 3), dxfattribs={"layer": "ARCS_CURVES"})
    for ar in arcs:
        a1 = (-ar["a_end_img"]) % 360.0
        a2 = (-ar["a_start_img"]) % 360.0
        if ar["a_end_img"] < ar["a_start_img"]:
            a1, a2 = (-ar["a_start_img"]) % 360.0, (-ar["a_end_img"]) % 360.0
        msp.add_arc(c_pt(ar["cx"], ar["cy"]), round(float(ar["r"]), 3), a1, a2, dxfattribs={"layer": "ARCS_CURVES"})
    for sp in splines:
        msp.add_spline([c_pt(x, y) for x, y in sp], dxfattribs={"layer": "SPLINES_DETAILS"})
    for x1, y1, x2, y2 in centerlines:
        msp.add_line(c_pt(x1, y1), c_pt(x2, y2), dxfattribs={"layer": "CENTERLINES", "linetype": "CENTER"})
    for x1, y1, x2, y2 in dim_lines:
        msp.add_line(c_pt(x1, y1), c_pt(x2, y2), dxfattribs={"layer": "DIMENSIONS"})
    for tri in solid_arrows:
        p0, p1, p2 = c_pt(*tri[0]), c_pt(*tri[1]), c_pt(*tri[2])
        msp.add_solid([p0, p1, p2, p2], dxfattribs={"layer": "ARROWHEADS_SOLID"})
    for x1, y1, x2, y2 in tick_lines:
        msp.add_line(c_pt(x1, y1), c_pt(x2, y2), dxfattribs={"layer": "ARROWHEADS_SOLID"})
    for ht in native_hatches:
        try:
            h_ent = msp.add_hatch(color=8, dxfattribs={"layer": "HATCHING"})
            h_ent.set_pattern_fill("ANSI31", scale=max(1.0, min(W, H) / 450.0))
            h_ent.paths.add_polyline_path([c_pt(x, y) for x, y in ht["outer"]], is_closed=True)
            for hole in ht["holes"]:
                h_ent.paths.add_polyline_path([c_pt(x, y) for x, y in hole], is_closed=True)
        except Exception:
            pass
    for mt in mtexts:
        m = msp.add_mtext(mt["text"], dxfattribs={"layer": "OCR_MTEXT", "char_height": mt["height"]})
        m.set_location(c_pt(mt["x"], mt["y"]), rotation=float(mt["rot"]))

    doc.saveas(out_dxf_path)

    re_doc = ezdxf.readfile(out_dxf_path)
    aud = re_doc.audit()
    ent_counts: Dict[str, int] = defaultdict(int)
    for e in re_doc.modelspace():
        ent_counts[e.dxftype()] += 1

    if qc_board_path:
        _render_reparsed_dxf_qc_board(img_rgb, pred["sem_arg"], re_doc, qc_board_path)

    return {
        "dxf_path": out_dxf_path,
        "image_size": [W, H],
        "n_tiles": pred["n_tiles"],
        "was_aged_cleaned": pred["was_aged_cleaned"],
        "infer_sec": round(t_inf, 2),
        "total_sec": round(time.time() - t0, 2),
        "audit_errors": len(aud.errors),
        "entity_counts": dict(ent_counts),
        "summary": {
            "struct_lines": len(struct_lines),
            "closed_lwpolylines": len(struct_polylines),
            "circles": len(circles),
            "arcs": len(arcs),
            "splines": len(splines),
            "continuous_centerlines": len(centerlines),
            "dimension_lines": len(dim_lines),
            "solid_arrows": len(solid_arrows),
            "arch_ticks": len(tick_lines),
            "native_hatches": len(native_hatches),
            "mtexts": len(mtexts),
        },
    }


def _render_reparsed_dxf_qc_board(img_rgb: np.ndarray, sem_arg: np.ndarray, re_doc, out_path: str) -> None:
    H, W = img_rgb.shape[:2]
    dxf_vis = np.full((H, W, 3), 12, dtype=np.uint8)
    layer_rgb = {
        "STRUCTURAL_LINES": (245, 247, 252),
        "ARCS_CURVES": (255, 65, 65),
        "SPLINES_DETAILS": (232, 121, 249),
        "CENTERLINES": (56, 189, 248),
        "DIMENSIONS": (74, 222, 128),
        "ARROWHEADS_SOLID": (250, 204, 21),
        "HATCHING": (251, 146, 60),
        "OCR_MTEXT": (96, 165, 250),
    }

    def to_i(x, y):
        return (int(round(x)), int(round(H - y)))

    msp = re_doc.modelspace()
    for e in msp:
        if e.dxftype() == "HATCH":
            for path in e.paths:
                if hasattr(path, "vertices") and len(path.vertices) >= 3:
                    pts = np.array([to_i(v[0], v[1]) for v in path.vertices], dtype=np.int32)
                    ov = dxf_vis.copy()
                    cv2.fillPoly(ov, [pts], (180, 95, 30))
                    cv2.addWeighted(ov, 0.35, dxf_vis, 0.65, 0, dst=dxf_vis)
                    cv2.polylines(dxf_vis, [pts], True, (251, 146, 60), 1, cv2.LINE_AA)

    def _draw_center_dashed(img_buf, p1, p2, col):
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 10.0:
            cv2.line(img_buf, p1, p2, col, 1, cv2.LINE_AA)
            return
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        # AutoCAD CENTER dash-dot pattern: long(18), gap(5), short(4), gap(5)
        pat = (18.0, 5.0, 4.0, 5.0)
        pos, idx = 0.0, 0
        while pos < L:
            step = min(pat[idx % 4], L - pos)
            if idx % 2 == 0:
                a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
                b = (int(round(x1 + ux * (pos + step))), int(round(y1 + uy * (pos + step))))
                cv2.line(img_buf, a, b, col, 1, cv2.LINE_AA)
            pos += step
            idx += 1

    for e in msp:
        t = e.dxftype()
        col = layer_rgb.get(e.dxf.layer, (220, 220, 220))
        if t == "LINE":
            p1 = to_i(e.dxf.start.x, e.dxf.start.y)
            p2 = to_i(e.dxf.end.x, e.dxf.end.y)
            lt = (getattr(e.dxf, "linetype", "") or "").upper()
            if e.dxf.layer == "CENTERLINES" or "CENTER" in lt or "DASH" in lt:
                _draw_center_dashed(dxf_vis, p1, p2, col)
            else:
                cv2.line(dxf_vis, p1, p2, col, 2 if e.dxf.layer == "STRUCTURAL_LINES" else 1, cv2.LINE_AA)
        elif t == "LWPOLYLINE":
            pts = np.array([to_i(p[0], p[1]) for p in e.get_points()], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(dxf_vis, [pts], bool(e.closed), (255, 255, 255), 2, cv2.LINE_AA)
        elif t == "CIRCLE":
            cv2.circle(dxf_vis, to_i(e.dxf.center.x, e.dxf.center.y), max(1, int(round(e.dxf.radius))), col, 2, cv2.LINE_AA)
        elif t == "ARC":
            cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
            a1, a2 = float(e.dxf.start_angle), float(e.dxf.end_angle)
            if a2 < a1:
                a2 += 360.0
            angs = np.radians(np.linspace(a1, a2, max(16, int((a2 - a1) / 3.0))))
            pts = np.array([to_i(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angs], dtype=np.int32)
            cv2.polylines(dxf_vis, [pts], False, col, 2, cv2.LINE_AA)
        elif t == "SPLINE":
            pts = np.array([to_i(p.x, p.y) for p in e.flattening(1.0)], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(dxf_vis, [pts], False, col, 2, cv2.LINE_AA)
        elif t == "SOLID":
            pts = np.array([to_i(e.dxf.vtx0.x, e.dxf.vtx0.y), to_i(e.dxf.vtx1.x, e.dxf.vtx1.y), to_i(e.dxf.vtx2.x, e.dxf.vtx2.y)], dtype=np.int32)
            cv2.fillPoly(dxf_vis, [pts], col)
        elif t == "MTEXT":
            px, py = to_i(e.dxf.insert.x, e.dxf.insert.y)
            cv2.putText(dxf_vis, e.plain_text()[:18], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    sem_vis = VIS_COLORS[sem_arg]
    board = np.concatenate([img_rgb, sem_vis, dxf_vis], axis=1)
    if board.shape[1] > 3600:
        sc = 3600.0 / board.shape[1]
        board = cv2.resize(board, (int(board.shape[1] * sc), int(board.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, board[:, :, ::-1])
