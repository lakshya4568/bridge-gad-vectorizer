"""Stage 5: Production DXF/SVG export, Paper Eqs. (12-13) + CAD topological metrics,
and un-cheatable 0-width hairline CAD wireframe + orange-endpoint QC zooms across Z1-Z8.
"""

from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np


def classify_cad_layers(
    lines_xyw: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    gen_reg_u8: Optional[np.ndarray],
    coord_to_raw=None,
) -> List[str]:
    """100% GENERIC semantic CAD layer classifier (`STRUCTURAL_LINES`, `CENTERLINES`, `DIMENSIONS`).

    Works on ANY single-view OR multi-view full bridge GAD drawing, BOTH with and without an
    optional registered clean structural prior (`gen_reg_u8`):
      1. Arrowhead-aligned shafts -> `DIMENSIONS` (universal CAD dimension & leader convention).
      2. Collinear periodic dashed chains (vertical OR horizontal, >=3 dashes) -> `CENTERLINES`.
      3. Periodic parallel 45/135-deg hatch arrays (>=3 parallel short diagonals along a shared
         baseline, anywhere on the sheet: ground lines, piers, abutments, sections) -> `STRUCTURAL_LINES`.
      4. When `gen_reg_u8` is provided: uses pixel-verified structural mask to cleanly separate
         extension lines & annotation rules from physical steel/concrete geometry (while protecting
         internal multi-flange beam lines sandwiched between confirmed structural flanges).
    """
    N = len(lines_xyw)
    if N == 0:
        return []

    def to_raw(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    has_gen = gen_reg_u8 is not None
    if has_gen:
        H, W = gen_reg_u8.shape
        gen_bin = (gen_reg_u8 < 210).astype(np.uint8)
        struct_mask = cv2.dilate(gen_bin, np.ones((13, 13), np.uint8))
    else:
        H = W = 0
        struct_mask = None

    # Precompute arrowhead shaft vectors & bases (100% generic across all CAD drawings)
    arrow_info = []
    for tri in arrows:
        p_tip = np.array(tri[0], dtype=np.float64)
        p_bm = 0.5 * (np.array(tri[1], dtype=np.float64) + np.array(tri[2], dtype=np.float64))
        v = p_tip - p_bm
        vn = float(np.hypot(v[0], v[1])) + 1e-6
        arrow_info.append((p_tip, p_bm, v / vn))

    lens = np.hypot(lines_xyw[:, 2] - lines_xyw[:, 0], lines_xyw[:, 3] - lines_xyw[:, 1])
    struct_cov = np.ones(N, dtype=np.float32)
    is_arrow_shaft = np.zeros(N, dtype=bool)

    for i, ln in enumerate(lines_xyw):
        x1, y1, x2, y2 = [float(v) for v in ln[:4]]
        L = float(lens[i])
        if has_gen:
            n_st = max(5, int(math.ceil(L * 0.5)))
            xs = np.linspace(x1, x2, n_st)
            ys = np.linspace(y1, y2, n_st)
            rpts = np.array([to_raw(float(x), float(y)) for x, y in zip(xs, ys)], dtype=np.float32)
            xi = np.clip(np.round(rpts[:, 0]).astype(int), 0, W - 1)
            yi = np.clip(np.round(rpts[:, 1]).astype(int), 0, H - 1)
            struct_cov[i] = float((struct_mask[yi, xi] > 0).mean())

        ux, uy = (x2 - x1) / max(L, 1e-6), (y2 - y1) / max(L, 1e-6)
        for p_tip, p_bm, au in arrow_info:
            if abs(ux * au[0] + uy * au[1]) < 0.96:
                continue
            t_b = (p_bm[0] - x1) * ux + (p_bm[1] - y1) * uy
            if -6.0 <= t_b <= L + 6.0:
                perp_b = abs(-(p_bm[0] - x1) * uy + (p_bm[1] - y1) * ux)
                if perp_b <= 3.5:
                    is_arrow_shaft[i] = True
                    break

    # 1. Generic Dashed Centerline Detector (BOTH vertical AND horizontal anywhere on ANY multi-view sheet!)
    is_centerline = np.zeros(N, dtype=bool)
    for axis in ("V", "H"):
        bins: Dict[int, List[int]] = {}
        for i, ln in enumerate(lines_xyw):
            if is_arrow_shaft[i] or lens[i] < 6.0:
                continue
            x1, y1, x2, y2 = [float(v) for v in ln[:4]]
            if axis == "V" and abs(x2 - x1) <= 1.8:
                bins.setdefault(int(round(0.5 * (x1 + x2) / 3.0)), []).append(i)
            elif axis == "H" and abs(y2 - y1) <= 1.8:
                bins.setdefault(int(round(0.5 * (y1 + y2) / 3.0)), []).append(i)

        for _, idxs in bins.items():
            # Case A: Periodic collinear dashed chain (>=3 dashes with real gaps)
            dash_idxs = [k for k in idxs if 8.0 <= lens[k] <= 125.0]
            if len(dash_idxs) >= 3:
                if axis == "V":
                    spans = sorted((min(lines_xyw[k, 1], lines_xyw[k, 3]), max(lines_xyw[k, 1], lines_xyw[k, 3]), k) for k in dash_idxs)
                else:
                    spans = sorted((min(lines_xyw[k, 0], lines_xyw[k, 2]), max(lines_xyw[k, 0], lines_xyw[k, 2]), k) for k in dash_idxs)
                gaps = [spans[m + 1][0] - spans[m][1] for m in range(len(spans) - 1)]
                valid_gaps = sum(1 for g in gaps if 4.0 <= g <= 75.0)
                if valid_gaps >= 2:
                    for _, _, k in spans:
                        is_centerline[k] = True
            # Case B: Long multi-segment non-structural symmetry axis (when gen_reg_u8 separates it cleanly)
            if has_gen:
                non_st = [k for k in idxs if struct_cov[k] < 0.45]
                if non_st:
                    tot_span = float(sum(lens[k] for k in non_st))
                    axis_dim = H if axis == "V" else W
                    # Must span a substantial view axis (>= 28% of image axis) without any arrowhead shaft
                    if tot_span >= 0.28 * axis_dim and len(non_st) >= 2:
                        for k in non_st:
                            is_centerline[k] = True

    # 2. Generic Periodic Diagonal Hatch Detector (ground lines, concrete hatching, abutments anywhere!)
    is_hatch = np.zeros(N, dtype=bool)
    diag_cands = []
    for i, ln in enumerate(lines_xyw):
        if is_arrow_shaft[i]:
            continue
        L = float(lens[i])
        if 5.0 <= L <= 35.0:
            ang = abs(math.degrees(math.atan2(ln[3] - ln[1], ln[2] - ln[0]))) % 180.0
            if (25.0 <= ang <= 65.0) or (115.0 <= ang <= 155.0):
                diag_cands.append((i, ang, 0.5 * (float(ln[0]) + float(ln[2])), 0.5 * (float(ln[1]) + float(ln[3]))))
    for i, ang_i, mxi, myi in diag_cands:
        # Count parallel neighbor hatch ticks within 45 px of same orientation (+-12 deg)
        n_par = sum(
            1
            for j, ang_j, mxj, myj in diag_cands
            if j != i and abs(ang_i - ang_j) <= 12.0 and 6.0 <= math.hypot(mxi - mxj, myi - myj) <= 60.0
        )
        if n_par >= 2:
            is_hatch[i] = True

    # 3. Confirmed horizontal/vertical structural beams (protects internal multi-flange web lines!)
    horiz_struct = []
    if has_gen:
        for i, ln in enumerate(lines_xyw):
            if abs(ln[3] - ln[1]) <= 1.8 and lens[i] >= 100.0 and struct_cov[i] >= 0.70 and not is_arrow_shaft[i]:
                horiz_struct.append((min(ln[0], ln[2]), max(ln[0], ln[2]), 0.5 * (ln[1] + ln[3])))

    layers = ["STRUCTURAL_LINES"] * N
    for i, ln in enumerate(lines_xyw):
        x1, y1, x2, y2 = [float(v) for v in ln[:4]]
        L = float(lens[i])
        ym = 0.5 * (y1 + y2)
        ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1))) % 180.0
        is_horiz = min(ang, abs(ang - 180.0)) <= 2.0

        if is_arrow_shaft[i]:
            layers[i] = "DIMENSIONS"
            continue
        if is_centerline[i]:
            layers[i] = "CENTERLINES"
            continue
        if is_hatch[i]:
            layers[i] = "STRUCTURAL_LINES"
            continue
        if not has_gen:
            layers[i] = "STRUCTURAL_LINES"
            continue
        if is_horiz and struct_cov[i] < 0.60 and L >= 80.0:
            xlo, xhi = min(x1, x2), max(x1, x2)
            above = any(h[0] - 25 <= xlo and xhi <= h[1] + 25 and 0 < ym - h[2] <= 34.0 for h in horiz_struct)
            below = any(h[0] - 25 <= xlo and xhi <= h[1] + 25 and 0 < h[2] - ym <= 34.0 for h in horiz_struct)
            if above and below:
                layers[i] = "STRUCTURAL_LINES"
                continue
        layers[i] = "STRUCTURAL_LINES" if struct_cov[i] >= 0.58 else "DIMENSIONS"

    return layers


def export_cad_dxf(
    out_path: str,
    H: int,
    W: int,
    lines_xyw: np.ndarray,
    arcs_cx_cy_r_a0_a1_w: np.ndarray,
    qbeziers_xy3w: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    ocr_items: List[Dict],
    line_layers: Optional[List[str]] = None,
    structural_only: bool = False,
) -> Dict[str, int]:
    """Export production AutoCAD R2010 DXF with clean semantic layers and universal viewer support.

    Arrowheads are exported as CLOSED `LWPOLYLINE` + SOLID `HATCH` (instead of legacy `SOLID`) so they
    render filled in AutoCAD/QCAD/LibreCAD AND crisp visible triangles in web viewers like luw.ai!
    """
    doc = ezdxf.new("R2010", setup=True)
    msp = doc.modelspace()
    doc.layers.add("STRUCTURAL_LINES", color=7)  # White/Black
    doc.layers.add("ARCS_CURVES", color=1)       # Red
    doc.layers.add("BEZIER_SPLINES", color=4)    # Cyan
    if not structural_only:
        doc.layers.add("DIMENSIONS", color=3)    # Green
        doc.layers.add("CENTERLINES", color=2, linetype="CENTER")  # Yellow dashed
        doc.layers.add("ARROWHEADS", color=7)    # White/Black (LWPOLYLINE + HATCH)
        doc.layers.add("OCR_MTEXT", color=5)     # Blue

    counts = {
        "STRUCTURAL_LINES": 0,
        "DIMENSIONS": 0,
        "CENTERLINES": 0,
        "ARCS_CURVES": 0,
        "BEZIER_SPLINES": 0,
        "ARROWHEADS": 0,
        "OCR_MTEXT": 0,
    }

    for idx_l, ln in enumerate(lines_xyw):
        layer = line_layers[idx_l] if (line_layers is not None and idx_l < len(line_layers)) else "STRUCTURAL_LINES"
        if structural_only and layer != "STRUCTURAL_LINES":
            continue
        x1, y1, x2, y2, ww = [float(v) for v in ln]
        lw = int(np.clip(round(ww * 15), 13, 70))
        msp.add_line(
            (x1, H - y1),
            (x2, H - y2),
            dxfattribs={"layer": layer, "lineweight": lw},
        )
        counts[layer] = counts.get(layer, 0) + 1

    for a in arcs_cx_cy_r_a0_a1_w:
        cx, cy, r, a0, a1, ww = [float(v) for v in a]
        d0 = math.degrees(-a0) % 360.0
        d1 = math.degrees(-a1) % 360.0
        if a1 >= a0:
            start_deg, end_deg = d1, d0
        else:
            start_deg, end_deg = d0, d1
        msp.add_arc(
            center=(cx, H - cy),
            radius=r,
            start_angle=start_deg,
            end_angle=end_deg,
            dxfattribs={"layer": "ARCS_CURVES", "lineweight": int(np.clip(round(ww * 15), 13, 70))},
        )
        counts["ARCS_CURVES"] += 1

    for qb in qbeziers_xy3w:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        msp.add_open_spline(
            control_points=[(x0, H - y0, 0.0), (x1, H - y1, 0.0), (x2, H - y2, 0.0)],
            degree=2,
            dxfattribs={"layer": "BEZIER_SPLINES", "lineweight": int(np.clip(round(ww * 15), 13, 70))},
        )
        counts["BEZIER_SPLINES"] += 1

    if not structural_only:
        for tri in arrows:
            p0, p1, p2 = tri
            pts_dxf = [(p0[0], H - p0[1]), (p1[0], H - p1[1]), (p2[0], H - p2[1])]
            # Universal closed LWPOLYLINE outline (drawn in ALL web + desktop CAD viewers!)
            msp.add_lwpolyline(pts_dxf, close=True, dxfattribs={"layer": "ARROWHEADS", "lineweight": 15})
            # Solid HATCH fill (renders solid black/white arrowhead in AutoCAD/QCAD/LibreCAD!)
            hatch = msp.add_hatch(dxfattribs={"layer": "ARROWHEADS"})
            hatch.set_solid_fill()
            hatch.paths.add_polyline_path(pts_dxf, is_closed=True)
            counts["ARROWHEADS"] += 1

        for o in ocr_items:
            bx0, by0, bx1, by1 = o["bbox"]
            bh = max(8.0, (by1 - by0) if o["angle"] == 0 else (bx1 - bx0))
            txt_h = max(8.0, bh * 0.72)
            mt = msp.add_mtext(
                o["text"],
                dxfattribs={
                    "layer": "OCR_MTEXT",
                    "char_height": txt_h,
                    "rotation": float(o["angle"]),
                },
            )
            cx, cy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)
            mt.set_location(insert=(cx, H - cy), attachment_point=5)
            counts["OCR_MTEXT"] += 1

    doc.saveas(out_path)
    return counts


def compute_cad_and_paper_metrics(
    geom_clean_u8: np.ndarray,
    lines_xyw: np.ndarray,
    arcs: np.ndarray,
    qbeziers: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    coord_to_raw=None,
) -> Dict[str, float]:
    """Compute both Paper Eqs. (12-13) metrics and strict CAD wireframe topology metrics."""
    H, W = geom_clean_u8.shape

    def _to_raw(x: float, y: float) -> Tuple[float, float]:
        if coord_to_raw is None:
            return (x, y)
        return coord_to_raw(x, y)

    # 1. CAD Topology Metrics (on final deskewed CAD entities)
    n_lines = len(lines_xyw)
    lens = np.hypot(lines_xyw[:, 2] - lines_xyw[:, 0], lines_xyw[:, 3] - lines_xyw[:, 1]) if n_lines else np.array([])
    micro_10 = int((lens < 10.0).sum()) if n_lines else 0
    micro_5 = int((lens < 5.0).sum()) if n_lines else 0
    angs = (
        np.abs(np.degrees(np.arctan2(lines_xyw[:, 3] - lines_xyw[:, 1], lines_xyw[:, 2] - lines_xyw[:, 0]))) % 180.0
        if n_lines
        else np.array([])
    )
    ortho_err = np.minimum(np.minimum(angs, np.abs(angs - 90.0)), np.abs(angs - 180.0)) if n_lines else np.array([])
    skewed_short = int(((lens < 15.0) & (ortho_err > 1.5) & (ortho_err < 35.0)).sum()) if n_lines else 0

    # Dangling endpoint ratio (against lines + arcs + qbeziers)
    dangling_1px = 0
    dangling_2px = 0
    tot_eps = 2 * n_lines
    if n_lines > 0:
        for i in range(n_lines):
            for end_idx in (0, 1):
                px = float(lines_xyw[i, 0] if end_idx == 0 else lines_xyw[i, 2])
                py = float(lines_xyw[i, 1] if end_idx == 0 else lines_xyw[i, 3])
                best = 1e9
                for j in range(n_lines):
                    if j == i:
                        continue
                    x1, y1, x2, y2 = float(lines_xyw[j, 0]), float(lines_xyw[j, 1]), float(lines_xyw[j, 2]), float(lines_xyw[j, 3])
                    dx, dy = x2 - x1, y2 - y1
                    l2 = dx * dx + dy * dy + 1e-9
                    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
                    d = math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))
                    if d < best:
                        best = d
                        if best < 0.4:
                            break
                for a in arcs:
                    cx, cy, r, a0, a1 = [float(v) for v in a[:5]]
                    for ang_e in (a0, a1):
                        d = math.hypot(px - (cx + r * math.cos(ang_e)), py - (cy + r * math.sin(ang_e)))
                        if d < best:
                            best = d
                for qb in qbeziers:
                    for ex, ey in ((float(qb[0]), float(qb[1])), (float(qb[4]), float(qb[5]))):
                        d = math.hypot(px - ex, py - ey)
                        if d < best:
                            best = d
                if best > 1.0:
                    dangling_1px += 1
                if best > 2.0:
                    dangling_2px += 1

    # 2. Paper Raster IoU & Symmetric EDT Skeleton Metrics (mapped to raw raster coords)
    ren_mask = np.zeros((H, W), dtype=np.uint8)
    for ln in lines_xyw:
        p1 = _to_raw(float(ln[0]), float(ln[1]))
        p2 = _to_raw(float(ln[2]), float(ln[3]))
        cv2.line(
            ren_mask,
            (int(round(p1[0])), int(round(p1[1]))),
            (int(round(p2[0])), int(round(p2[1]))),
            255,
            max(1, int(round(float(ln[4])))),
        )
    for a in arcs:
        cx, cy, r, a0, a1, ww = [float(v) for v in a]
        n_st = max(24, int(abs(a1 - a0) * r))
        angs_s = np.linspace(a0, a1, n_st)
        pts = np.array([_to_raw(cx + r * math.cos(t), cy + r * math.sin(t)) for t in angs_s], dtype=np.float32)
        cv2.polylines(ren_mask, [np.round(pts).astype(np.int32)], False, 255, max(1, int(round(ww))))
    for qb in qbeziers:
        x0, y0, x1, y1, x2, y2, ww = [float(v) for v in qb]
        ts = np.linspace(0.0, 1.0, 24)
        pts = []
        for t in ts:
            bx = (1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t**2 * x2
            by = (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t**2 * y2
            pts.append(_to_raw(bx, by))
        cv2.polylines(ren_mask, [np.round(pts).astype(np.int32)], False, 255, max(1, int(round(ww))))
    for tri in arrows:
        pts = np.array([_to_raw(p[0], p[1]) for p in tri], dtype=np.float32)
        cv2.fillPoly(ren_mask, [np.round(pts).astype(np.int32)], 255)

    gt_bin = (geom_clean_u8 < 220).astype(np.uint8)
    pr_bin = (ren_mask > 127).astype(np.uint8)
    inter = int((gt_bin & pr_bin).sum())
    union = int((gt_bin | pr_bin).sum())
    iou = inter / max(1, union)

    # Exact symmetric EDT (Paper Eqs. 12-13)
    dt_gt = cv2.distanceTransform(1 - gt_bin, cv2.DIST_L2, 5)
    dt_pr = cv2.distanceTransform(1 - pr_bin, cv2.DIST_L2, 5)
    d_p2g = dt_gt[pr_bin > 0] if pr_bin.any() else np.array([0.0])
    d_g2p = dt_pr[gt_bin > 0] if gt_bin.any() else np.array([0.0])
    d_m = 0.5 * (float(d_p2g.mean()) + float(d_g2p.mean()))
    d_h99 = max(float(np.percentile(d_p2g, 99)), float(np.percentile(d_g2p, 99)))

    return {
        "n_lines": int(n_lines),
        "n_arcs": int(len(arcs)),
        "n_qbeziers": int(len(qbeziers)),
        "n_arrows": int(len(arrows)),
        "total_primitives": int(n_lines + len(arcs) + len(qbeziers) + len(arrows)),
        "micro_lt_5px": micro_5,
        "micro_lt_10px": micro_10,
        "micro_lt_10px_pct": round(100.0 * micro_10 / max(1, n_lines), 1),
        "skewed_short_lines": skewed_short,
        "dangling_1px": dangling_1px,
        "dangling_1px_pct": round(100.0 * dangling_1px / max(1, tot_eps), 1),
        "dangling_2px": dangling_2px,
        "dangling_2px_pct": round(100.0 * dangling_2px / max(1, tot_eps), 1),
        "median_line_len_px": round(float(np.median(lens)), 1) if n_lines else 0.0,
        "raster_iou_pct": round(100.0 * iou, 2),
        "sym_dM_px": round(d_m, 3),
        "sym_dH99_px": round(d_h99, 2),
    }


def render_hairline_qc_grids(
    out_dir: str,
    prefix: str,
    raw_u8: np.ndarray,
    lines_xyw: np.ndarray,
    arcs: np.ndarray,
    qbeziers: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    coord_to_raw=None,
) -> List[str]:
    """Render UN-CHEATABLE 0-width hairline CAD wireframe + orange endpoints side-by-side with raw 300-DPI scan."""
    os.makedirs(out_dir, exist_ok=True)
    regions = [
        ("Z1_rail_left",       (610, 1740, 880, 1900)),
        ("Z2_manhole_base",    (170, 1730, 880, 2140)),
        ("Z3_topleft_colcap",  (220, 220, 460, 470)),
        ("Z4_topright_colcap", (1400, 220, 1700, 520)),
        ("Z5_right_rail_base", (1080, 1730, 1720, 2140)),
        ("Z6_center_top_joint",(700, 220, 1220, 520)),
        ("Z7_midleft_col",     (220, 950, 500, 1380)),
        ("Z8_center_bottom",   (720, 1740, 1220, 2140)),
    ]

    def _to_raw(x: float, y: float) -> Tuple[float, float]:
        if coord_to_raw is None:
            return (x, y)
        return coord_to_raw(x, y)

    # Pre-map vectors into raw coordinate space for 1:1 visual comparison against raw 300-DPI crops
    raw_lines = []
    for ln in lines_xyw:
        p1 = _to_raw(float(ln[0]), float(ln[1]))
        p2 = _to_raw(float(ln[2]), float(ln[3]))
        raw_lines.append((p1[0], p1[1], p2[0], p2[1]))

    raw_arcs = []
    for a in arcs:
        cx, cy, r, a0, a1 = [float(v) for v in a[:5]]
        angs_s = np.linspace(a0, a1, max(32, int(abs(a1 - a0) * r * 2)))
        pts = np.array([_to_raw(cx + r * math.cos(t), cy + r * math.sin(t)) for t in angs_s], dtype=np.float32)
        raw_arcs.append(pts)

    raw_qbs = []
    for qb in qbeziers:
        x0, y0, x1, y1, x2, y2 = [float(v) for v in qb[:6]]
        ts = np.linspace(0.0, 1.0, 28)
        pts = np.array(
            [_to_raw((1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t**2 * x2, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t**2 * y2) for t in ts],
            dtype=np.float32,
        )
        raw_qbs.append(pts)

    raw_arrows = [[_to_raw(p[0], p[1]) for p in tri] for tri in arrows]

    saved_paths = []
    for grid_idx, subset in enumerate([regions[:4], regions[4:]], start=1):
        rows = []
        for name, (x0, y0, x1, y1) in subset:
            crop = raw_u8[y0:y1, x0:x1]
            ch, cw = crop.shape
            tw, th = 760, 480
            s = min(tw / cw, (th - 30) / ch)
            nw, nh = int(round(cw * s)), int(round(ch * s))

            p_raw = np.full((th, tw, 3), 30, np.uint8)
            p_cad = np.full((th, tw, 3), 12, np.uint8)
            p_raw[30 : 30 + nh, 0:nw] = cv2.cvtColor(cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)

            # Draw subtle CAD grid lines in p_cad (matching AutoCAD/LibreCAD viewer feel)
            for gx in range(0, nw, max(20, int(round(40 * s)))):
                cv2.line(p_cad, (gx, 30), (gx, 30 + nh), (28, 28, 36), 1)
            for gy in range(30, 30 + nh, max(20, int(round(40 * s)))):
                cv2.line(p_cad, (0, gy), (nw, gy), (28, 28, 36), 1)

            n_in = 0
            for lx1, ly1, lx2, ly2 in raw_lines:
                if max(lx1, lx2) < x0 or min(lx1, lx2) > x1 or max(ly1, ly2) < y0 or min(ly1, ly2) > y1:
                    continue
                n_in += 1
                q1 = (int(round((lx1 - x0) * s)), 30 + int(round((ly1 - y0) * s)))
                q2 = (int(round((lx2 - x0) * s)), 30 + int(round((ly2 - y0) * s)))
                cv2.line(p_cad, q1, q2, (255, 255, 255), 1, cv2.LINE_AA)
                if 0 <= q1[0] < nw and 30 <= q1[1] < 30 + nh:
                    cv2.circle(p_cad, q1, 2, (0, 140, 255), -1)
                if 0 <= q2[0] < nw and 30 <= q2[1] < 30 + nh:
                    cv2.circle(p_cad, q2, 2, (0, 140, 255), -1)

            for pts in raw_arcs:
                if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
                    continue
                q = np.column_stack([np.round((pts[:, 0] - x0) * s), 30 + np.round((pts[:, 1] - y0) * s)]).astype(np.int32)
                cv2.polylines(p_cad, [q], False, (40, 40, 255), 1, cv2.LINE_AA)
                cv2.circle(p_cad, tuple(q[0]), 3, (0, 200, 255), -1)
                cv2.circle(p_cad, tuple(q[-1]), 3, (0, 200, 255), -1)

            for pts in raw_qbs:
                if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
                    continue
                q = np.column_stack([np.round((pts[:, 0] - x0) * s), 30 + np.round((pts[:, 1] - y0) * s)]).astype(np.int32)
                cv2.polylines(p_cad, [q], False, (255, 230, 0), 1, cv2.LINE_AA)
                cv2.circle(p_cad, tuple(q[0]), 2, (0, 140, 255), -1)
                cv2.circle(p_cad, tuple(q[-1]), 2, (0, 140, 255), -1)

            for tri in raw_arrows:
                xs_t = [p[0] for p in tri]
                ys_t = [p[1] for p in tri]
                if max(xs_t) < x0 or min(xs_t) > x1 or max(ys_t) < y0 or min(ys_t) > y1:
                    continue
                q = np.array([[int(round((p[0] - x0) * s)), 30 + int(round((p[1] - y0) * s))] for p in tri], dtype=np.int32)
                cv2.polylines(p_cad, [q], True, (180, 255, 180), 1, cv2.LINE_AA)

            cv2.putText(p_raw, f"RAW 300-DPI: {name}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(
                p_cad,
                f"0-WIDTH CAD WIREFRAME + ORANGE ENDPOINTS ({n_in} lines)",
                (8, 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (120, 255, 160),
                1,
                cv2.LINE_AA,
            )
            rows.append(np.hstack([p_raw, p_cad]))

        out_img = os.path.join(out_dir, f"{prefix}_hairline_grid_{grid_idx}.png")
        cv2.imwrite(out_img, np.vstack(rows))
        saved_paths.append(out_img)
    return saved_paths


def render_25x_failure_audit_grid(
    out_path: str,
    raw_u8: np.ndarray,
    lines_xyw: np.ndarray,
    line_layers: List[str],
    arcs: np.ndarray,
    qbeziers: np.ndarray,
    arrows: List[List[Tuple[float, float]]],
    coord_to_raw=None,
) -> str:
    """Render ultra-high-magnification 0-width CAD wireframe zooms matching ALL 5 failure regions
    from the user's luw.ai screenshots: [RAW 300-DPI] | [FULL CAD] | [STRUCTURAL-ONLY]."""
    regions = [
        ("F1_Right_Rail (SS1)",           (1085, 1775, 1225, 1870)),
        ("F2_Left_Rail (SS2)",            (660, 1775, 800, 1870)),
        ("F3_Hatch_BasePlate (SS3)",      (195, 2005, 435, 2125)),
        ("F4_Manhole_Chamfer (SS4)",      (225, 1780, 415, 2020)),
        ("F5_Knee_Bracing_1830 (SS8)",    (350, 355, 1020, 720)),
    ]

    def _to_raw(x: float, y: float) -> Tuple[float, float]:
        return (x, y) if coord_to_raw is None else coord_to_raw(x, y)

    raw_lines = [(_to_raw(float(l[0]), float(l[1])), _to_raw(float(l[2]), float(l[3])), line_layers[i]) for i, l in enumerate(lines_xyw)]
    raw_arcs = []
    for a in arcs:
        cx, cy, r, a0, a1 = [float(v) for v in a[:5]]
        angs_s = np.linspace(a0, a1, max(48, int(abs(a1 - a0) * r * 3)))
        raw_arcs.append(np.array([_to_raw(cx + r * math.cos(t), cy + r * math.sin(t)) for t in angs_s], dtype=np.float32))
    raw_qbs = []
    for qb in qbeziers:
        x0, y0, x1, y1, x2, y2 = [float(v) for v in qb[:6]]
        ts = np.linspace(0.0, 1.0, 32)
        raw_qbs.append(
            np.array(
                [_to_raw((1 - t) ** 2 * x0 + 2 * (1 - t) * t * x1 + t**2 * x2, (1 - t) ** 2 * y0 + 2 * (1 - t) * t * y1 + t**2 * y2) for t in ts],
                dtype=np.float32,
            )
        )
    raw_arrows = [[_to_raw(p[0], p[1]) for p in tri] for tri in arrows]

    layer_colors = {
        "STRUCTURAL_LINES": (255, 255, 255),
        "DIMENSIONS": (90, 235, 110),
        "CENTERLINES": (80, 235, 255),
    }

    rows = []
    for name, (x0, y0, x1, y1) in regions:
        crop = raw_u8[y0:y1, x0:x1]
        ch, cw = crop.shape
        tw, th = 560, 380
        s = min(tw / cw, (th - 28) / ch)
        nw, nh = int(round(cw * s)), int(round(ch * s))

        p_raw = np.full((th, tw, 3), 28, np.uint8)
        p_raw[28 : 28 + nh, 0:nw] = cv2.cvtColor(cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        cv2.putText(p_raw, f"RAW 300-DPI: {name}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (220, 220, 255), 1, cv2.LINE_AA)

        panels = [p_raw]
        for mode_label, struct_only in (("FULL CAD (L=white,D=grn,C=yel,Arc=red,QB=cyan)", False), ("STRUCTURAL-ONLY DXF (0-width + orange eps)", True)):
            p_cad = np.full((th, tw, 3), 12, np.uint8)
            for gx in range(0, nw, max(24, int(round(20 * s)))):
                cv2.line(p_cad, (gx, 28), (gx, 28 + nh), (26, 26, 34), 1)
            for gy in range(28, 28 + nh, max(24, int(round(20 * s)))):
                cv2.line(p_cad, (0, gy), (nw, gy), (26, 26, 34), 1)

            for (p1, p2, lay) in raw_lines:
                if struct_only and lay != "STRUCTURAL_LINES":
                    continue
                if max(p1[0], p2[0]) < x0 or min(p1[0], p2[0]) > x1 or max(p1[1], p2[1]) < y0 or min(p1[1], p2[1]) > y1:
                    continue
                q1 = (int(round((p1[0] - x0) * s)), 28 + int(round((p1[1] - y0) * s)))
                q2 = (int(round((p2[0] - x0) * s)), 28 + int(round((p2[1] - y0) * s)))
                cv2.line(p_cad, q1, q2, layer_colors.get(lay, (255, 255, 255)), 1, cv2.LINE_AA)
                if 0 <= q1[0] < nw and 28 <= q1[1] < 28 + nh:
                    cv2.circle(p_cad, q1, 2, (0, 140, 255), -1)
                if 0 <= q2[0] < nw and 28 <= q2[1] < 28 + nh:
                    cv2.circle(p_cad, q2, 2, (0, 140, 255), -1)

            for pts in raw_arcs:
                if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
                    continue
                q = np.column_stack([np.round((pts[:, 0] - x0) * s), 28 + np.round((pts[:, 1] - y0) * s)]).astype(np.int32)
                cv2.polylines(p_cad, [q], False, (50, 50, 255), 1, cv2.LINE_AA)
                cv2.circle(p_cad, tuple(q[0]), 3, (0, 220, 255), -1)
                cv2.circle(p_cad, tuple(q[-1]), 3, (0, 220, 255), -1)

            for pts in raw_qbs:
                if pts[:, 0].max() < x0 or pts[:, 0].min() > x1 or pts[:, 1].max() < y0 or pts[:, 1].min() > y1:
                    continue
                q = np.column_stack([np.round((pts[:, 0] - x0) * s), 28 + np.round((pts[:, 1] - y0) * s)]).astype(np.int32)
                cv2.polylines(p_cad, [q], False, (255, 235, 0), 1, cv2.LINE_AA)
                cv2.circle(p_cad, tuple(q[0]), 2, (0, 140, 255), -1)
                cv2.circle(p_cad, tuple(q[-1]), 2, (0, 140, 255), -1)

            if not struct_only:
                for tri in raw_arrows:
                    xs_t, ys_t = [p[0] for p in tri], [p[1] for p in tri]
                    if max(xs_t) < x0 or min(xs_t) > x1 or max(ys_t) < y0 or min(ys_t) > y1:
                        continue
                    q = np.array([[int(round((p[0] - x0) * s)), 28 + int(round((p[1] - y0) * s))] for p in tri], dtype=np.int32)
                    cv2.polylines(p_cad, [q], True, (180, 255, 180), 1, cv2.LINE_AA)

            cv2.putText(p_cad, mode_label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 160), 1, cv2.LINE_AA)
            panels.append(p_cad)
        rows.append(np.hstack(panels))

    cv2.imwrite(out_path, np.vstack(rows))
    return out_path
