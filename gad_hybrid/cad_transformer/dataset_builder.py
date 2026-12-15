"""Vector-PDF -> Multi-Task Semantic CAD Ground Truth Tile Generator.

Parses AutoCAD-exported Bridge GAD Vector PDFs (via PyMuPDF) into pixel-aligned
512x512 training tiles with 4 exact mathematical supervision targets:
  1. `sem_mask` (uint8, HxW, 8 classes):
       0 = BACKGROUND
       1 = STRUCTURAL_LINE (solid structural edges, flanges, walls, boxes, polylines)
       2 = ARC_CIRCLE_CURVE (true Bezier curves, circular arcs, pipes, circles, fillets)
       3 = CENTERLINE_DASHED (track centerlines, hidden/dashed structural lines)
       4 = DIMENSION_LINE (dimension bars, witness/extension lines, leader shafts)
       5 = ARROWHEAD_TICK (filled arrowheads, section cut arrows, 45-deg dim ticks)
       6 = HATCH (concrete/gravel/ballast/soil/stone hatching & shading)
       7 = TEXT_ANNOTATION (pixel-exact character glyph ink)
  2. `clean_geo` (uint8, HxW):
       1-px unbroken geometric centerline of {STRUCTURAL, ARC_CIRCLE, CENTERLINE, DIMENSION}
       rendered WITHOUT text, hatches, arrowheads, or scan dropouts.
  3. `clean_udf` (float16, HxW in [0, 1]):
       Normalized Unsigned Distance Field = clamp(dist_to_clean_geo / 6.0, 0, 1).
  4. `orient` (float16, 2xHxW):
       Exact analytical tangent orientation (cos(2*theta), sin(2*theta)) on geometry pixels.
  5. `keypoints` (uint8, 3xHxW in [0, 255]):
       Ch 0 = L-corners / polyline vertices (degree=2, turn > 22 deg)
       Ch 1 = T-junctions / X-crossings / multi-way gusset nodes (degree >= 3)
       Ch 2 = Arrowhead tips & architectural tick centers
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pymupdf
from scipy.ndimage import distance_transform_edt

# Semantic class IDs
CLS_BG = 0
CLS_STRUCTURAL = 1
CLS_ARC = 2
CLS_CENTERLINE = 3
CLS_DIMENSION = 4
CLS_ARROW = 5
CLS_HATCH = 6
CLS_TEXT = 7
NUM_CLASSES = 8

CLASS_NAMES = [
    "BACKGROUND",
    "STRUCTURAL_LINE",
    "ARC_CIRCLE_CURVE",
    "CENTERLINE_DASHED",
    "DIMENSION_LINE",
    "ARROWHEAD_TICK",
    "HATCH",
    "TEXT_ANNOTATION",
]

HATCH_KEYS = ("hatch", "shade", "ahc-tank", "base_hat", "gravel", "stone", "soil", "concrete", "fill")
DIM_KEYS = ("dim", "adim")
CENTER_KEYS = ("center", "cl", "dot", "hid", "align", "dash")
TEXT_KEYS = ("text", "txt", "title")
ARROW_KEYS = ("section", "arrow", "dumbel")


def classify_pdf_drawing(d: Dict) -> int:
    """Map a PyMuPDF drawing dict into exact CAD semantic class 0..7 (v2 cleaned!)."""
    ly = (d.get("layer") or "").strip().lower()
    r = d["rect"]
    w, h = float(r.width), float(r.height)
    span = max(w, h)
    its = d.get("items", [])

    if span < 0.08 or not its:
        return CLS_BG

    has_bezier = any(it[0] == "c" for it in its)
    is_filled = d.get("fill") is not None

    # 0. CRITICAL v2 CLEANUP: Drop AutoCAD PDF round line-cap dot artifacts (0.48x0.48 pt 10-sided filled circles!)
    # Round-1 accidentally labeled 196,982 of these tiny 0.48-pt line-end dots as CLS_ARROW!
    if is_filled and span < 1.35 and abs(w - h) < 0.35:
        return CLS_BG

    # 1. Explicit Hatch layers (concrete, gravel, stone, soil, ballast, shading)
    if any(k in ly for k in HATCH_KEYS):
        return CLS_HATCH

    # 2. Filled small arrowheads / section cut triangles / flow arrows (strictly >= 1.8 pt!)
    if is_filled and 1.8 <= span <= 38.0 and len(its) <= 16:
        if any(k in ly for k in DIM_KEYS + ARROW_KEYS) or ly in ("0", ""):
            return CLS_ARROW

    # 3. Pure text layers (keep rectangular text frame borders as structural!)
    if any(k in ly for k in TEXT_KEYS) and "frame" not in ly:
        return CLS_TEXT

    # 4. Dimension layers (separate 45-deg architectural slash ticks & real filled arrows from dim bars)
    if any(k in ly for k in DIM_KEYS):
        if is_filled and 1.8 <= span <= 28.0:
            return CLS_ARROW
        if len(its) == 1 and its[0][0] == "l":
            p1, p2 = its[0][1], its[0][2]
            dx, dy = abs(p2.x - p1.x), abs(p2.y - p1.y)
            L = math.hypot(dx, dy)
            if 1.8 <= L <= 12.5 and 0.42 <= (min(dx, dy) / max(dx, dy, 1e-6)) <= 1.0:
                return CLS_ARROW
        return CLS_DIMENSION

    # 5. Centerlines & hidden dashed lines
    if any(k in ly for k in CENTER_KEYS):
        return CLS_CENTERLINE

    # 6. True Bezier curves (arcs, circles, pipes, curved wing walls, section circles)
    # Note: strictly 'c' (cubic Bezier), NOT 'qu'/'re' rectangles!
    if has_bezier:
        return CLS_ARC

    # 7. Solid structural geometry (walls, girders, box culverts, slabs, polylines)
    return CLS_STRUCTURAL


def _eval_cubic_bezier(p0, p1, p2, p3, steps: int = 16) -> np.ndarray:
    t = np.linspace(0.0, 1.0, steps, dtype=np.float32)[:, None]
    u = 1.0 - t
    pts = (
        (u ** 3) * p0
        + 3.0 * (u ** 2) * t * p1
        + 3.0 * u * (t ** 2) * p2
        + (t ** 3) * p3
    )
    return pts


def _draw_gaussian(hm: np.ndarray, cx: float, cy: float, sigma: float = 2.2) -> None:
    H, W = hm.shape
    ix, iy = int(round(cx)), int(round(cy))
    rad = int(math.ceil(3.0 * sigma))
    x0, x1 = max(0, ix - rad), min(W, ix + rad + 1)
    y0, y1 = max(0, iy - rad), min(H, iy + rad + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = np.arange(x0, x1, dtype=np.float32) - cx
    ys = np.arange(y0, y1, dtype=np.float32) - cy
    g = np.exp(-0.5 * (xs[None, :] ** 2 + ys[:, None] ** 2) / (sigma * sigma))
    np.maximum(hm[y0:y1, x0:x1], g, out=hm[y0:y1, x0:x1])


def render_sheet_ground_truth(
    pdf_path: str,
    target_long_side: int = 5600,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render 1 full vector PDF page + exact pixel-aligned multi-task CAD ground truth.

    Returns:
        raw_rgb:   (H, W, 3) uint8 clean PDF raster
        sem_mask:  (H, W) uint8 semantic labels in [0..7]
        clean_geo: (H, W) uint8 1-px unbroken geometry centerline mask (0 or 1)
        orient:    (2, H, W) float16 (cos(2*theta), sin(2*theta)) on geometry pixels
        kp_maps:   (3, H, W) float32 Gaussian heatmaps (L-corner, T/X-junction, arrow-tip)
    """
    doc = pymupdf.open(pdf_path)
    page = doc[0]
    pw, ph = float(page.rect.width), float(page.rect.height)
    scale = float(target_long_side) / max(pw, ph, 1.0)
    # Clamp scale to realistic drafting DPI range (1.2x to 2.6x)
    scale = max(1.15, min(2.6, scale))

    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
    W, H = pix.width, pix.height
    raw_rgb = np.frombuffer(pix.samples, dtype=np.uint8).reshape(H, W, 3).copy()
    ink_mask = raw_rgb.min(axis=2) < 238

    # Per-class binary masks so we preserve clean priority AND extract exact topology
    cls_masks = [np.zeros((H, W), dtype=np.uint8) for _ in range(NUM_CLASSES)]
    clean_geo = np.zeros((H, W), dtype=np.uint8)
    # 4-RoSy Frame Field (CVPR 2021 / PolyVector): (cos2, sin2, cos4, sin4)!
    orient_c2 = np.zeros((H, W), dtype=np.float32)
    orient_s2 = np.zeros((H, W), dtype=np.float32)
    orient_c4 = np.zeros((H, W), dtype=np.float32)
    orient_s4 = np.zeros((H, W), dtype=np.float32)
    orient_cnt = np.zeros((H, W), dtype=np.float32)

    # Track structural/dim/arc/centerline endpoints on a 2-px spatial hash to find L-corners & T/X junctions!
    node_angles: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
    node_coords: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
    arrow_centers: List[Tuple[float, float]] = []

    def add_seg_orientation(x1: float, y1: float, x2: float, y2: float, track_nodes: bool) -> None:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1.2:
            return
        ang = math.atan2(dy, dx)
        c2, s2 = math.cos(2.0 * ang), math.sin(2.0 * ang)
        c4, s4 = math.cos(4.0 * ang), math.sin(4.0 * ang)
        # Draw thin line on clean_geo + accumulate 4-RoSy orientation
        p1i = (int(round(x1)), int(round(y1)))
        p2i = (int(round(x2)), int(round(y2)))
        cv2.line(clean_geo, p1i, p2i, 1, thickness=1, lineType=cv2.LINE_8)

        # Sample points along segment to paint exact 4-RoSy orientation cleanly
        n_samp = max(2, int(math.ceil(L * 1.4)))
        xs = np.clip(np.round(np.linspace(x1, x2, n_samp)).astype(np.int32), 0, W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n_samp)).astype(np.int32), 0, H - 1)
        orient_c2[ys, xs] += c2
        orient_s2[ys, xs] += s2
        orient_c4[ys, xs] += c4
        orient_s4[ys, xs] += s4
        orient_cnt[ys, xs] += 1.0

        if track_nodes and L >= 4.0:
            for px, py, out_ang in ((x1, y1, ang), (x2, y2, ang + math.pi)):
                key = (int(round(px / 2.5)), int(round(py / 2.5)))
                node_angles[key].append(out_ang % (2.0 * math.pi))
                node_coords[key].append((px, py))

    drawings = page.get_drawings()
    for d in drawings:
        c = classify_pdf_drawing(d)
        if c == CLS_BG:
            continue

        is_fill = d.get("fill") is not None
        # Compute visual stroke thickness in pixels (clamped to [1, 4])
        pdf_lw = float(d.get("width") or 0.0) * scale
        lw = max(1, min(4, int(round(max(1.2, pdf_lw)))))
        if c in (CLS_STRUCTURAL, CLS_ARC, CLS_ARROW):
            lw = max(2, lw)

        is_geo = c in (CLS_STRUCTURAL, CLS_ARC, CLS_CENTERLINE, CLS_DIMENSION)
        track_nodes = c in (CLS_STRUCTURAL, CLS_ARC, CLS_DIMENSION)

        poly_pts = []
        for it in d["items"]:
            op = it[0]
            if op == "l":
                x1, y1 = it[1].x * scale, it[1].y * scale
                x2, y2 = it[2].x * scale, it[2].y * scale
                p1i, p2i = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
                cv2.line(cls_masks[c], p1i, p2i, 1, thickness=lw, lineType=cv2.LINE_8)
                poly_pts.append([p1i[0], p1i[1]])
                poly_pts.append([p2i[0], p2i[1]])
                if is_geo:
                    add_seg_orientation(x1, y1, x2, y2, track_nodes)
            elif op == "c":
                p0 = np.array([it[1].x * scale, it[1].y * scale], dtype=np.float32)
                p1 = np.array([it[2].x * scale, it[2].y * scale], dtype=np.float32)
                p2 = np.array([it[3].x * scale, it[3].y * scale], dtype=np.float32)
                p3 = np.array([it[4].x * scale, it[4].y * scale], dtype=np.float32)
                chord = float(np.linalg.norm(p3 - p0))
                n_st = max(8, min(48, int(chord / 2.5) + 4))
                cpts = _eval_cubic_bezier(p0, p1, p2, p3, steps=n_st)
                ipts = np.round(cpts).astype(np.int32)
                cv2.polylines(cls_masks[c], [ipts], False, 1, thickness=lw, lineType=cv2.LINE_8)
                if is_geo:
                    for k in range(len(cpts) - 1):
                        add_seg_orientation(
                            float(cpts[k, 0]), float(cpts[k, 1]),
                            float(cpts[k + 1, 0]), float(cpts[k + 1, 1]),
                            track_nodes=(track_nodes and (k == 0 or k == len(cpts) - 2)),
                        )
            elif op == "re":
                rr = it[1]
                x0, y0 = rr.x0 * scale, rr.y0 * scale
                x1, y1 = rr.x1 * scale, rr.y1 * scale
                p0i, p1i = (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))
                if is_fill and c in (CLS_ARROW, CLS_HATCH):
                    cv2.rectangle(cls_masks[c], p0i, p1i, 1, thickness=-1)
                else:
                    cv2.rectangle(cls_masks[c], p0i, p1i, 1, thickness=lw)
                    if is_geo:
                        for (ax, ay, bx, by) in (
                            (x0, y0, x1, y0), (x1, y0, x1, y1),
                            (x1, y1, x0, y1), (x0, y1, x0, y0),
                        ):
                            add_seg_orientation(ax, ay, bx, by, track_nodes)
            elif op == "qu":
                q = it[1]
                qpts = np.array([
                    [q.ul.x * scale, q.ul.y * scale],
                    [q.ur.x * scale, q.ur.y * scale],
                    [q.lr.x * scale, q.lr.y * scale],
                    [q.ll.x * scale, q.ll.y * scale],
                ], dtype=np.float32)
                iq = np.round(qpts).astype(np.int32)
                if is_fill and c in (CLS_ARROW, CLS_HATCH):
                    cv2.fillPoly(cls_masks[c], [iq], 1)
                else:
                    cv2.polylines(cls_masks[c], [iq], True, 1, thickness=lw)
                    if is_geo:
                        for k in range(4):
                            nk = (k + 1) % 4
                            add_seg_orientation(
                                float(qpts[k, 0]), float(qpts[k, 1]),
                                float(qpts[nk, 0]), float(qpts[nk, 1]),
                                track_nodes,
                            )

        if c == CLS_ARROW:
            if is_fill and len(poly_pts) >= 3:
                arr_p = np.array(poly_pts, dtype=np.int32)
                cv2.fillPoly(cls_masks[CLS_ARROW], [arr_p], 1)
            rr = d["rect"]
            arrow_centers.append((0.5 * (rr.x0 + rr.x1) * scale, 0.5 * (rr.y0 + rr.y1) * scale))

    # Pixel-exact TEXT glyph mask from PDF rawdict intersected with rendered ink!
    txt_box_mask = np.zeros((H, W), dtype=np.uint8)
    raw_txt = page.get_text("rawdict")
    for blk in raw_txt.get("blocks", []):
        for ln in blk.get("lines", []):
            for sp in ln.get("spans", []):
                for ch_obj in sp.get("chars", []):
                    if ch_obj.get("c", "").strip():
                        x0, y0, x1, y1 = ch_obj["bbox"]
                        ix0 = max(0, int(math.floor(x0 * scale)))
                        iy0 = max(0, int(math.floor(y0 * scale)))
                        ix1 = min(W, int(math.ceil(x1 * scale)))
                        iy1 = min(H, int(math.ceil(y1 * scale)))
                        if ix1 > ix0 and iy1 > iy0:
                            txt_box_mask[iy0:iy1, ix0:ix1] = 1

    # Compose unified 8-class semantic mask in crisp CAD priority order:
    # HATCH < CENTERLINE < DIMENSION < STRUCTURAL < ARC < ARROW < pure TEXT ink!
    sem_mask = np.zeros((H, W), dtype=np.uint8)
    for c in (CLS_HATCH, CLS_CENTERLINE, CLS_DIMENSION, CLS_STRUCTURAL, CLS_ARC, CLS_ARROW):
        sem_mask[cls_masks[c] > 0] = c

    # Paint TEXT on true text glyph ink (and text-layer paths) wherever there isn't a stronger vector stroke,
    # OR where text overlaps background/hatch!
    pure_text = (txt_box_mask > 0) & ink_mask & ((sem_mask == CLS_BG) | (sem_mask == CLS_HATCH))
    sem_mask[pure_text] = CLS_TEXT
    sem_mask[(cls_masks[CLS_TEXT] > 0) & (sem_mask == CLS_BG)] = CLS_TEXT

    # Build 4-RoSy Frame Field:
    # Ch 0..1 = raw averaged (cos2, sin2) -> unit length on straight spans, drops -> (0,0) at 90-deg corners!
    # Ch 2..3 = unit-normalized (cos4, sin4) -> unit length on BOTH straight spans AND 90-deg L/T/X corners!
    valid_o = orient_cnt > 0
    orient_c2[valid_o] /= orient_cnt[valid_o]
    orient_s2[valid_o] /= orient_cnt[valid_o]
    orient_c4[valid_o] /= orient_cnt[valid_o]
    orient_s4[valid_o] /= orient_cnt[valid_o]
    norm4 = np.hypot(orient_c4, orient_s4)
    nz4 = norm4 > 0.15
    orient_c4[nz4] /= norm4[nz4]
    orient_s4[nz4] /= norm4[nz4]
    orient = np.stack([orient_c2, orient_s2, orient_c4, orient_s4], axis=0).astype(np.float16)

    # Build 3-channel keypoint Gaussian heatmaps: L-corner, T/X-junction, Arrow-tip!
    kp_maps = np.zeros((3, H, W), dtype=np.float32)
    for key, angs in node_angles.items():
        if len(angs) < 2:
            continue
        # Cluster unique outgoing ray directions separated by >= 18 deg
        angs_s = sorted(angs)
        uniq = [angs_s[0]]
        for a in angs_s[1:]:
            if min(abs(a - uniq[-1]), 2 * math.pi - abs(a - uniq[-1])) > math.radians(18.0):
                uniq.append(a)
        if len(uniq) >= 2 and min(abs(uniq[-1] - uniq[0]), 2 * math.pi - abs(uniq[-1] - uniq[0])) <= math.radians(18.0):
            uniq.pop()
        if len(uniq) < 2:
            continue
        pts_k = node_coords[key]
        cx = float(np.mean([p[0] for p in pts_k]))
        cy = float(np.mean([p[1] for p in pts_k]))
        if len(uniq) == 2:
            diff = abs(uniq[1] - uniq[0])
            diff = min(diff, 2 * math.pi - diff)
            # Only true corner (not straight 180-deg continuation!)
            if abs(diff - math.pi) > math.radians(22.0):
                _draw_gaussian(kp_maps[0], cx, cy, sigma=2.2)
        else:
            # T-junction / X-crossing / multi-way gusset node!
            _draw_gaussian(kp_maps[1], cx, cy, sigma=2.4)

    for ax, ay in arrow_centers:
        _draw_gaussian(kp_maps[2], ax, ay, sigma=2.6)

    doc.close()
    return raw_rgb, sem_mask, clean_geo, orient, kp_maps


def extract_tiles_from_pdf(
    pdf_path: str,
    out_dir: str,
    sheet_id: str,
    tile_size: int = 512,
    stride: int = 416,
    target_long_side: int = 5600,
    max_tiles_per_sheet: int = 110,
) -> Dict:
    """Slice 1 Vector PDF into high-value 512x512 multi-task training tiles (.npz)."""
    os.makedirs(out_dir, exist_ok=True)
    raw_rgb, sem_mask, clean_geo, orient, kp_maps = render_sheet_ground_truth(
        pdf_path, target_long_side=target_long_side
    )
    H, W = sem_mask.shape

    # Compute full-sheet normalized Unsigned Distance Field (clamped to 6 px) once per sheet!
    if clean_geo.any():
        udf_full = np.clip(distance_transform_edt(clean_geo == 0) / 6.0, 0.0, 1.0).astype(np.float16)
    else:
        udf_full = np.ones((H, W), dtype=np.float16)

    # Candidate tile grid covering entire sheet; prioritize rich CAD geometry tiles
    candidates = []
    ys = list(range(0, max(1, H - tile_size + 1), stride))
    xs = list(range(0, max(1, W - tile_size + 1), stride))
    if ys[-1] + tile_size < H:
        ys.append(max(0, H - tile_size))
    if xs[-1] + tile_size < W:
        xs.append(max(0, W - tile_size))

    for y0 in ys:
        for x0 in xs:
            sm = sem_mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
            if sm.shape[0] != tile_size or sm.shape[1] != tile_size:
                continue
            fg_px = int((sm > 0).sum())
            geo_px = int(((sm == CLS_STRUCTURAL) | (sm == CLS_ARC) | (sm == CLS_CENTERLINE) | (sm == CLS_DIMENSION)).sum())
            if fg_px < 450 or geo_px < 220:
                continue
            # Score tiles with rich diversity (arrows, arcs, hatches, centerlines, structural)
            n_arc = int((sm == CLS_ARC).sum())
            n_arr = int((sm == CLS_ARROW).sum())
            n_cl = int((sm == CLS_CENTERLINE).sum())
            n_dim = int((sm == CLS_DIMENSION).sum())
            n_hat = int((sm == CLS_HATCH).sum())
            richness = (
                min(geo_px, 8000)
                + 6.0 * min(n_arc, 1500)
                + 8.0 * min(n_arr, 1200)
                + 3.0 * min(n_cl, 2000)
                + 2.5 * min(n_dim, 2500)
                + 1.5 * min(n_hat, 3000)
            )
            candidates.append((richness, x0, y0))

    # Keep top richest tiles + uniform diversity across the sheet
    candidates.sort(key=lambda t: -t[0])
    chosen = candidates[:max_tiles_per_sheet]

    saved = 0
    cls_pix_totals = np.zeros(NUM_CLASSES, dtype=np.int64)
    for idx, (_, x0, y0) in enumerate(chosen):
        rgb_t = raw_rgb[y0 : y0 + tile_size, x0 : x0 + tile_size]
        sem_t = sem_mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
        geo_t = clean_geo[y0 : y0 + tile_size, x0 : x0 + tile_size]
        udf_t = udf_full[y0 : y0 + tile_size, x0 : x0 + tile_size]
        ori_t = orient[:, y0 : y0 + tile_size, x0 : x0 + tile_size]
        kp_t = np.clip(np.round(kp_maps[:, y0 : y0 + tile_size, x0 : x0 + tile_size] * 255.0), 0, 255).astype(np.uint8)

        for c in range(NUM_CLASSES):
            cls_pix_totals[c] += int((sem_t == c).sum())

        out_npz = os.path.join(out_dir, f"{sheet_id}_t{idx:03d}_x{x0}_y{y0}.npz")
        np.savez(
            out_npz,
            rgb=rgb_t,
            sem=sem_t,
            geo=geo_t,
            udf=udf_t,
            orient=ori_t,
            kp=kp_t,
        )
        saved += 1

    return {
        "sheet_id": sheet_id,
        "pdf": os.path.basename(pdf_path),
        "sheet_size": [W, H],
        "tiles_saved": saved,
        "class_pixels": cls_pix_totals.tolist(),
    }


def build_dataset(
    pdf_dir: str,
    out_root: str,
    val_sheets: int = 7,
    max_tiles_per_sheet: int = 120,
    workers: int = 4,
    dxf_dir: Optional[str] = None,
    syn_steel_train: int = 700,
    syn_steel_val: int = 50,
) -> None:
    pdfs = sorted(
        p for p in glob.glob(os.path.join(pdf_dir, "*.pdf"))
        if " (1).pdf" not in p
    )
    if not pdfs:
        raise RuntimeError(f"No PDFs found in {pdf_dir}")

    # Deterministic sheet-level split (zero data leakage between train & val!)
    rng = np.random.RandomState(42)
    perm = rng.permutation(len(pdfs))
    val_idx = set(perm[: min(val_sheets, max(1, len(pdfs) // 8))].tolist())
    train_pdfs = [pdfs[i] for i in range(len(pdfs)) if i not in val_idx]
    val_pdfs = [pdfs[i] for i in range(len(pdfs)) if i in val_idx]

    train_dir = os.path.join(out_root, "train")
    val_dir = os.path.join(out_root, "val")
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    print(f"Building Round-2 Multi-Domain CAD Dataset: {len(train_pdfs)} BZU train | {len(val_pdfs)} unseen BZU val")
    jobs = []
    for i, p in enumerate(train_pdfs):
        # Mix sheet scales across 4800..6400 so model learns multi-DPI stroke widths naturally!
        ls = int(4800 + (i % 4) * 520)
        jobs.append((p, train_dir, f"tr{i:03d}", ls, max_tiles_per_sheet))
    for i, p in enumerate(val_pdfs):
        jobs.append((p, val_dir, f"va{i:03d}", 5600, max_tiles_per_sheet))

    manifest = {"train": [], "val": [], "val_pdfs": [os.path.basename(p) for p in val_pdfs], "val_dxfs": []}
    total_cls = np.zeros(NUM_CLASSES, dtype=np.int64)

    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(extract_tiles_from_pdf, p, d, sid, 512, 416, ls, mt): (d == val_dir, sid)
            for (p, d, sid, ls, mt) in jobs
        }
        done = 0
        for fut in as_completed(futs):
            is_val, sid = futs[fut]
            done += 1
            try:
                res = fut.result()
                key = "val" if is_val else "train"
                manifest[key].append(res)
                if not is_val:
                    total_cls += np.array(res["class_pixels"], dtype=np.int64)
                if done % 5 == 0 or done == len(jobs):
                    print(f"  [{done}/{len(jobs)}] {sid} ({res['pdf'][:38]}): {res['tiles_saved']} tiles", flush=True)
            except Exception as exc:
                print(f"  WARN {sid} failed: {exc}", flush=True)

    # 2. Native AutoCAD DXF sheets (e.g. converted SWR .dwg -> .dxf): hold out last 1 strictly for unseen val!
    if dxf_dir and os.path.isdir(dxf_dir):
        from gad_hybrid.cad_transformer.synthetic_steel_gen import extract_tiles_from_dxf
        dxfs = sorted(glob.glob(os.path.join(dxf_dir, "*.dxf")))
        if dxfs:
            val_dxfs = dxfs[-1:] if len(dxfs) >= 2 else []
            tr_dxfs = dxfs[:-1] if len(dxfs) >= 2 else dxfs
            manifest["val_dxfs"] = [os.path.basename(p) for p in val_dxfs]
            print(f"Adding Native AutoCAD DXFs: {len(tr_dxfs)} train | {len(val_dxfs)} unseen val", flush=True)
            for i, dp in enumerate(tr_dxfs):
                try:
                    res = extract_tiles_from_dxf(dp, train_dir, f"dxf_tr{i:02d}", max_tiles_per_sheet=180)
                    manifest["train"].append(res)
                    total_cls += np.array(res["class_pixels"], dtype=np.int64)
                    print(f"  [DXF TR {i}] {res['pdf'][:42]}: {res['tiles_saved']} tiles", flush=True)
                except Exception as exc:
                    print(f"  WARN DXF {os.path.basename(dp)} failed: {exc}", flush=True)
            for i, dp in enumerate(val_dxfs):
                try:
                    res = extract_tiles_from_dxf(dp, val_dir, f"dxf_va{i:02d}", max_tiles_per_sheet=140)
                    manifest["val"].append(res)
                    print(f"  [DXF VA {i}] {res['pdf'][:42]}: {res['tiles_saved']} tiles", flush=True)
                except Exception as exc:
                    print(f"  WARN Val DXF {os.path.basename(dp)} failed: {exc}", flush=True)

    # 3. Procedural RDSO Steel-Truss & Tight Parallel-Web CAD Tiles!
    if syn_steel_train > 0:
        from gad_hybrid.cad_transformer.synthetic_steel_gen import generate_synthetic_steel_dataset
        print(f"Generating Procedural RDSO Steel-Truss & Parallel-Web CAD tiles: {syn_steel_train} train | {syn_steel_val} val", flush=True)
        syn_res = generate_synthetic_steel_dataset(train_dir, val_dir, n_train=syn_steel_train, n_val=syn_steel_val)
        total_cls += np.array(syn_res["train_class_pixels"], dtype=np.int64)
        manifest["train"].append({"sheet_id": "syn_steel", "pdf": "procedural_rdso_steel", "tiles_saved": syn_res["n_train"]})
        manifest["val"].append({"sheet_id": "syn_steel_val", "pdf": "procedural_rdso_steel_val", "tiles_saved": syn_res["n_val"]})

    # Compute inverse-log balanced class weights for training loss
    freq = total_cls / max(1.0, float(total_cls.sum()))
    weights = 1.0 / np.log(1.04 + freq)
    weights[0] = min(weights[0], 0.45)  # downweight background relative to thin CAD strokes
    weights = (weights / weights.mean()).tolist()
    manifest["class_names"] = CLASS_NAMES
    manifest["train_class_pixels"] = total_cls.tolist()
    manifest["suggested_class_weights"] = [round(float(w), 3) for w in weights]
    manifest["total_train_tiles"] = sum(r["tiles_saved"] for r in manifest["train"])
    manifest["total_val_tiles"] = sum(r["tiles_saved"] for r in manifest["val"])

    with open(os.path.join(out_root, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"DONE! Train tiles: {manifest['total_train_tiles']} | Val tiles: {manifest['total_val_tiles']}")
    print("Suggested class weights:", manifest["suggested_class_weights"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--dxf-dir", default=None)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--val-sheets", type=int, default=7)
    ap.add_argument("--max-tiles", type=int, default=120)
    ap.add_argument("--syn-steel-train", type=int, default=700)
    ap.add_argument("--syn-steel-val", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    build_dataset(
        args.pdf_dir, args.out_root, args.val_sheets, args.max_tiles, args.workers,
        dxf_dir=args.dxf_dir, syn_steel_train=args.syn_steel_train, syn_steel_val=args.syn_steel_val,
    )
