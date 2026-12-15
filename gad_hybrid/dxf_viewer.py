"""Coordinated CAD DXF Viewer & Production Break-Audit Renderer (`dxf_viewer.py`).

Independently re-parses ANY saved `.dxf` file via `ezdxf.readfile()` and provides:
  1. Strict topological break auditing (detects locked L/T/X junctions vs. interior dangling breaks,
     measures distance-tolerant ink recall/precision/F1, fragmentation, and micro-fragments).
  2. High-DPI Coordinated QC Board Renderer (Full Overview + Raw/DXF Overlay + 4x High-DPI Zoom
     Inspection Cards with CAD coordinate axes, layer colors, green junction locks, and red circles
     around ANY remaining interior broken/dangling line endpoint!).
  3. Self-contained Interactive HTML5 Coordinated DXF Viewer (infinite pan/zoom, live (X, Y) CAD
     coordinate cursor, ruler grid, distance measurement tool, layer toggles, raw-scan underlay
     opacity slider, and one-click dangling-break highlighter).
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np
from scipy.spatial import cKDTree

# BGR colors for crisp dark-theme AutoCAD wireframe rendering
LAYER_BGR: Dict[str, Tuple[int, int, int]] = {
    "STRUCTURAL_LINES": (245, 245, 245),  # Crisp white
    "ARCS_CURVES": (75, 75, 255),         # Bright red
    "SPLINES_DETAILS": (255, 110, 255),   # Magenta
    "CENTERLINES": (240, 220, 70),        # Cyan
    "DIMENSIONS": (95, 235, 115),         # Green
    "ARROWHEADS_SOLID": (95, 235, 115),   # Green
    "HATCHING": (145, 145, 155),          # Muted gray
    "OCR_MTEXT": (255, 175, 95),          # Sky blue
    "REV_MARKUPS": (90, 90, 220),         # Soft red
    "REVIEW_UNCERTAIN": (60, 225, 255),   # Yellow
}

LAYER_HEX: Dict[str, str] = {
    "STRUCTURAL_LINES": "#f5f5f5",
    "ARCS_CURVES": "#ff4b4b",
    "SPLINES_DETAILS": "#ff6eff",
    "CENTERLINES": "#46dcf0",
    "DIMENSIONS": "#73eb5f",
    "ARROWHEADS_SOLID": "#73eb5f",
    "HATCHING": "#9b9ba5",
    "OCR_MTEXT": "#5fafff",
    "REV_MARKUPS": "#dc5a5a",
    "REVIEW_UNCERTAIN": "#ffe13c",
}


@dataclass
class ParsedDxfData:
    width: int
    height: int
    mm_per_px: float
    audit_errors: int
    lines: List[Dict] = field(default_factory=list)       # {x1,y1,x2,y2,layer} in img coords
    arcs: List[Dict] = field(default_factory=list)        # {cx,cy,r,a1,a2,pts,layer,is_circle}
    splines: List[Dict] = field(default_factory=list)     # {pts,layer}
    solids: List[Dict] = field(default_factory=list)      # {pts,layer}
    mtexts: List[Dict] = field(default_factory=list)      # {x,y,text,height,rot,layer}
    polylines: List[Dict] = field(default_factory=list)   # {pts,closed,layer}


def parse_dxf_for_viewer(dxf_path: str, img_w: int, img_h: int, mm_per_px: float = 1.0) -> ParsedDxfData:
    """Independently load and audit a `.dxf` file, mapping CAD (y-up) coordinates back to exact image coords."""
    doc = ezdxf.readfile(dxf_path)
    aud = doc.audit()
    inv_s = 1.0 / max(mm_per_px, 1e-9)

    def to_img(xc: float, yc: float) -> Tuple[float, float]:
        return (float(xc * inv_s), float(img_h - yc * inv_s))

    data = ParsedDxfData(width=img_w, height=img_h, mm_per_px=mm_per_px, audit_errors=len(aud.errors))

    for e in doc.modelspace():
        t = e.dxftype()
        ly = e.dxf.layer
        if t == "LINE":
            x1, y1 = to_img(e.dxf.start.x, e.dxf.start.y)
            x2, y2 = to_img(e.dxf.end.x, e.dxf.end.y)
            data.lines.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "layer": ly})
        elif t == "ARC":
            cx, cy = to_img(e.dxf.center.x, e.dxf.center.y)
            r = float(e.dxf.radius * inv_s)
            a1, a2 = float(e.dxf.start_angle), float(e.dxf.end_angle)
            if a2 < a1:
                a2 += 360.0
            angs = np.radians(np.linspace(a1, a2, max(16, int((a2 - a1) / 3.0))))
            pts = np.stack([cx + r * np.cos(angs), cy - r * np.sin(angs)], axis=1).astype(np.float32)
            data.arcs.append({"cx": cx, "cy": cy, "r": r, "a1": a1, "a2": a2, "pts": pts, "layer": ly, "is_circle": False})
        elif t == "CIRCLE":
            cx, cy = to_img(e.dxf.center.x, e.dxf.center.y)
            r = float(e.dxf.radius * inv_s)
            angs = np.radians(np.linspace(0.0, 360.0, 65))
            pts = np.stack([cx + r * np.cos(angs), cy - r * np.sin(angs)], axis=1).astype(np.float32)
            data.arcs.append({"cx": cx, "cy": cy, "r": r, "a1": 0.0, "a2": 360.0, "pts": pts, "layer": ly, "is_circle": True})
        elif t == "SPLINE":
            pts = np.array([to_img(p.x, p.y) for p in e.flattening(0.5)], dtype=np.float32)
            if len(pts) >= 2:
                data.splines.append({"pts": pts, "layer": ly})
        elif t == "SOLID":
            pts = np.array([to_img(e.dxf.vtx0.x, e.dxf.vtx0.y), to_img(e.dxf.vtx1.x, e.dxf.vtx1.y), to_img(e.dxf.vtx2.x, e.dxf.vtx2.y)], dtype=np.float32)
            data.solids.append({"pts": pts, "layer": ly})
        elif t == "MTEXT":
            x, y = to_img(e.dxf.insert.x, e.dxf.insert.y)
            data.mtexts.append({
                "x": x,
                "y": y,
                "text": e.plain_text(),
                "height": float(e.dxf.char_height * inv_s),
                "rot": float(getattr(e.dxf, "rotation", 0.0)),
                "layer": ly,
            })
        elif t == "LWPOLYLINE":
            pts = np.array([to_img(p[0], p[1]) for p in e.get_points()], dtype=np.float32)
            if len(pts) >= 2:
                data.polylines.append({"pts": pts, "closed": bool(e.closed), "layer": ly})
    return data


def _point_to_segment_dist(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / l2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def audit_dxf_topology_and_accuracy(
    data: ParsedDxfData,
    gt_ink_mask: Optional[np.ndarray] = None,
    tol_px: float = 2.5,
) -> Dict:
    """Compute exact CAD production quality metrics directly from re-parsed DXF entities!

    Crucially distinguishes:
      - `locked_junctions`: endpoints sharing an L/X vertex or cleanly touching a T-junction beam interior (<= 2.5 px)
      - `dangling_breaks`: interior endpoints NOT connected to ANY other entity (excluding border-clipped endpoints,
        hatch ticks, and dashed centerlines!)
    """
    H, W = data.height, data.width
    struct_layers = {"STRUCTURAL_LINES", "ARCS_CURVES", "SPLINES_DETAILS", "DIMENSIONS"}

    # Gather structural polylines & line segments for connectivity check
    geom_segs: List[Tuple[float, float, float, float, str]] = []
    endpoints: List[Tuple[float, float, int, str]] = []  # (x, y, seg_idx, layer)
    pred_mask = np.zeros((H, W), dtype=np.uint8)
    lens: List[float] = []

    for ln in data.lines:
        if ln["layer"] == "REV_MARKUPS":
            continue
        p1 = (int(round(ln["x1"])), int(round(ln["y1"])))
        p2 = (int(round(ln["x2"])), int(round(ln["y2"])))
        cv2.line(pred_mask, p1, p2, 1, 1)
        if ln["layer"] in struct_layers:
            idx = len(geom_segs)
            geom_segs.append((ln["x1"], ln["y1"], ln["x2"], ln["y2"], ln["layer"]))
            lens.append(math.hypot(ln["x2"] - ln["x1"], ln["y2"] - ln["y1"]))
            endpoints.append((ln["x1"], ln["y1"], idx, ln["layer"]))
            endpoints.append((ln["x2"], ln["y2"], idx, ln["layer"]))

    for arc in data.arcs:
        pts_i = np.round(arc["pts"]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(pred_mask, [pts_i], False, 1, 1)
        arc_len = float(np.hypot(np.diff(arc["pts"][:, 0]), np.diff(arc["pts"][:, 1])).sum())
        lens.append(arc_len)
        if not arc["is_circle"] and len(arc["pts"]) >= 2:
            idx = len(geom_segs)
            geom_segs.append((float(arc["pts"][0, 0]), float(arc["pts"][0, 1]), float(arc["pts"][-1, 0]), float(arc["pts"][-1, 1]), arc["layer"]))
            endpoints.append((float(arc["pts"][0, 0]), float(arc["pts"][0, 1]), idx, arc["layer"]))
            endpoints.append((float(arc["pts"][-1, 0]), float(arc["pts"][-1, 1]), idx, arc["layer"]))

    for sp in data.splines:
        pts_i = np.round(sp["pts"]).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(pred_mask, [pts_i], False, 1, 1)
        sp_len = float(np.hypot(np.diff(sp["pts"][:, 0]), np.diff(sp["pts"][:, 1])).sum())
        lens.append(sp_len)

    # Check every structural endpoint for L/X or T-junction connectivity!
    locked_pts: List[Tuple[float, float]] = []
    dangling_pts: List[Tuple[float, float]] = []

    if endpoints:
        ep_arr = np.array([[e[0], e[1]] for e in endpoints], dtype=np.float32)
        tree = cKDTree(ep_arr)
        # Also include CENTERLINES & HATCHING for T-touch checks
        all_lines_xy = [(ln["x1"], ln["y1"], ln["x2"], ln["y2"]) for ln in data.lines if ln["layer"] != "REV_MARKUPS"]

        for k, (px, py, sid, ly) in enumerate(endpoints):
            # Ignore image-border-clipped endpoints (within 6 px of frame edge)
            if px <= 6.0 or px >= W - 7.0 or py <= 6.0 or py >= H - 7.0:
                continue
            # 1. Endpoint-to-endpoint lock (different segment within 2.8 px)
            nbrs = tree.query_ball_point([px, py], r=2.8)
            is_ep_locked = any(endpoints[nb][2] != sid for nb in nbrs)
            if is_ep_locked:
                locked_pts.append((px, py))
                continue
            # 2. T-junction touch on interior of ANY other line within 2.6 px
            is_t_locked = False
            for j, (ax1, ay1, ax2, ay2) in enumerate(all_lines_xy):
                if j == sid:
                    continue
                if min(ax1, ax2) - 3.0 <= px <= max(ax1, ax2) + 3.0 and min(ay1, ay2) - 3.0 <= py <= max(ay1, ay2) + 3.0:
                    if _point_to_segment_dist(px, py, ax1, ay1, ax2, ay2) <= 2.6:
                        is_t_locked = True
                        break
            if is_t_locked:
                locked_pts.append((px, py))
            else:
                dangling_pts.append((px, py))

    # Recall / Precision / F1 vs ground-truth real ink
    recall = prec = f1 = 0.0
    if gt_ink_mask is not None and int(gt_ink_mask.sum()) > 0 and int(pred_mask.sum()) > 0:
        dt_pred = cv2.distanceTransform(1 - pred_mask, cv2.DIST_L2, 5)
        dt_gt = cv2.distanceTransform(1 - gt_ink_mask.astype(np.uint8), cv2.DIST_L2, 5)
        recall = 100.0 * float((dt_pred[gt_ink_mask > 0] <= tol_px).sum()) / float(gt_ink_mask.sum())
        prec = 100.0 * float((dt_gt[pred_mask > 0] <= tol_px).sum()) / float(pred_mask.sum())
        f1 = (2.0 * recall * prec) / (recall + prec) if (recall + prec) > 0 else 0.0

    total_interior_ep = max(1, len(locked_pts) + len(dangling_pts))
    return {
        "audit_errors": data.audit_errors,
        "n_lines": len(data.lines),
        "n_arcs": sum(1 for a in data.arcs if not a["is_circle"]),
        "n_circles": sum(1 for a in data.arcs if a["is_circle"]),
        "n_splines": len(data.splines),
        "n_solids": len(data.solids),
        "n_mtexts": len(data.mtexts),
        "median_len_px": round(float(np.median(lens)), 1) if lens else 0.0,
        "micro_lt10px": int(sum(1 for l in lens if l < 10.0)),
        "locked_junction_endpoints": len(locked_pts),
        "dangling_interior_endpoints": len(dangling_pts),
        "dangling_interior_pct": round(100.0 * len(dangling_pts) / total_interior_ep, 1),
        "ink_recall_pct": round(recall, 1),
        "ink_precision_pct": round(prec, 1),
        "ink_f1_pct": round(f1, 1),
        "locked_pts": locked_pts,
        "dangling_pts": dangling_pts,
    }


def _draw_dxf_viewport(
    data: ParsedDxfData,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    out_w: int,
    out_h: int,
    show_grid: bool = True,
    locked_pts: Optional[List[Tuple[float, float]]] = None,
    dangling_pts: Optional[List[Tuple[float, float]]] = None,
    underlay_bgr: Optional[np.ndarray] = None,
    underlay_alpha: float = 0.0,
) -> np.ndarray:
    """Render an exact coordinate-aligned DXF viewport with optional CAD coordinate ruler & break markers."""
    sx = out_w / max(1e-6, x1 - x0)
    sy = out_h / max(1e-6, y1 - y0)

    if underlay_bgr is not None and underlay_alpha > 0.0:
        crop = underlay_bgr[max(0, int(y0)) : min(data.height, int(y1)), max(0, int(x0)) : min(data.width, int(x1))]
        if crop.size > 0:
            base = cv2.resize(crop, (out_w, out_h), interpolation=cv2.INTER_AREA)
            # Darken raw scan slightly so crisp CAD lines pop with maximum contrast!
            canvas = cv2.addWeighted(base, underlay_alpha, np.full((out_h, out_w, 3), 18, dtype=np.uint8), 1.0 - underlay_alpha, 0)
        else:
            canvas = np.full((out_h, out_w, 3), 16, dtype=np.uint8)
    else:
        canvas = np.full((out_h, out_w, 3), 16, dtype=np.uint8)

    def mp(x: float, y: float) -> Tuple[int, int]:
        return (int(round((x - x0) * sx)), int(round((y - y0) * sy)))

    # Coordinate ruler grid (AutoCAD style!)
    if show_grid:
        span = max(x1 - x0, y1 - y0)
        step = 50 if span <= 320 else (100 if span <= 900 else 250)
        gx_start = math.ceil(x0 / step) * step
        gy_start = math.ceil(y0 / step) * step
        for gx in np.arange(gx_start, x1, step):
            px, _ = mp(gx, y0)
            cv2.line(canvas, (px, 0), (px, out_h), (34, 34, 42), 1)
            cv2.putText(canvas, f"X={int(gx)}", (px + 2, out_h - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (105, 110, 125), 1, cv2.LINE_AA)
        for gy in np.arange(gy_start, y1, step):
            _, py = mp(x0, gy)
            cv2.line(canvas, (0, py), (out_w, py), (34, 34, 42), 1)
            cad_y = int(round(data.height - gy))
            cv2.putText(canvas, f"Y={cad_y}", (3, max(12, py - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (105, 110, 125), 1, cv2.LINE_AA)

    # Render DXF entities strictly from re-parsed data
    for s in data.solids:
        pts = np.array([mp(float(p[0]), float(p[1])) for p in s["pts"]], dtype=np.int32)
        cv2.fillPoly(canvas, [pts], LAYER_BGR.get(s["layer"], (95, 235, 115)))

    for pl in data.polylines:
        pts = np.array([mp(float(p[0]), float(p[1])) for p in pl["pts"]], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], pl["closed"], LAYER_BGR.get(pl["layer"], (120, 120, 220)), 1, cv2.LINE_AA)

    for ln in data.lines:
        if max(ln["x1"], ln["x2"]) < x0 or min(ln["x1"], ln["x2"]) > x1:
            continue
        if max(ln["y1"], ln["y2"]) < y0 or min(ln["y1"], ln["y2"]) > y1:
            continue
        col = LAYER_BGR.get(ln["layer"], (240, 240, 240))
        if underlay_alpha > 0.25 and ln["layer"] == "STRUCTURAL_LINES":
            col = (255, 235, 40)  # Bright cyan-yellow over raw scan for unmistakable alignment check!
        cv2.line(canvas, mp(ln["x1"], ln["y1"]), mp(ln["x2"], ln["y2"]), col, 1, cv2.LINE_AA)

    for arc in data.arcs:
        pts = np.array([mp(float(p[0]), float(p[1])) for p in arc["pts"]], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, LAYER_BGR.get(arc["layer"], (75, 75, 255)), 1, cv2.LINE_AA)

    for sp in data.splines:
        pts = np.array([mp(float(p[0]), float(p[1])) for p in sp["pts"]], dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(canvas, [pts], False, LAYER_BGR.get(sp["layer"], (255, 110, 255)), 1, cv2.LINE_AA)

    for mt in data.mtexts:
        if x0 <= mt["x"] <= x1 and y0 <= mt["y"] <= y1:
            px, py = mp(mt["x"], mt["y"])
            fscale = max(0.32, min(0.65, mt["height"] * sy / 28.0))
            cv2.putText(canvas, mt["text"][:22], (px, py), cv2.FONT_HERSHEY_SIMPLEX, fscale, LAYER_BGR["OCR_MTEXT"], 1, cv2.LINE_AA)

    # Render Green dots for locked L/T/X junctions and RED circles around ANY interior dangling break!
    if locked_pts:
        for lx, ly in locked_pts:
            if x0 <= lx <= x1 and y0 <= ly <= y1:
                cv2.circle(canvas, mp(lx, ly), 2, (80, 230, 80), -1)
    if dangling_pts:
        for dx, dy in dangling_pts:
            if x0 <= dx <= x1 and y0 <= dy <= y1:
                cv2.circle(canvas, mp(dx, dy), 4, (50, 50, 255), 1, cv2.LINE_AA)

    return canvas


def _auto_select_zoom_boxes(data: ParsedDxfData, audit: Dict, n_boxes: int = 4) -> List[Tuple[str, Tuple[int, int, int, int]]]:
    """Automatically choose 4 critical inspection zones (curves/arcs, densest junctions, densest lines, worst break cluster)."""
    H, W = data.height, data.width
    zw = max(180, min(320, int(W * 0.36)))
    zh = max(140, min(260, int(H * 0.36)))

    def clamp_box(cx: float, cy: float) -> Tuple[int, int, int, int]:
        x0 = max(0, min(W - zw, int(round(cx - zw / 2))))
        y0 = max(0, min(H - zh, int(round(cy - zh / 2))))
        return (x0, y0, min(W, x0 + zw), min(H, y0 + zh))

    boxes: List[Tuple[str, Tuple[int, int, int, int]]] = []

    # 1. Densest locked junction hotspot
    if audit["locked_pts"]:
        pts = np.asarray(audit["locked_pts"], dtype=np.float32)
        tree = cKDTree(pts)
        counts = [len(tree.query_ball_point(p, r=60.0)) for p in pts]
        best = pts[int(np.argmax(counts))]
        boxes.append(("Z1: Densest Junction Node", clamp_box(best[0], best[1])))

    # 2. Curve / Arc detail if present, else center-left structural detail
    if data.arcs:
        a = data.arcs[0]
        boxes.append(("Z2: Arc/Curve Detail", clamp_box(a["cx"], a["cy"])))
    elif data.splines:
        sp = data.splines[0]["pts"].mean(axis=0)
        boxes.append(("Z2: Spline Detail", clamp_box(sp[0], sp[1])))
    else:
        boxes.append(("Z2: Mid-Left Detail", clamp_box(W * 0.32, H * 0.50)))

    # 3. Worst dangling-break cluster (so QC NEVER hides broken lines!)
    if audit["dangling_pts"]:
        dpts = np.asarray(audit["dangling_pts"], dtype=np.float32)
        tree = cKDTree(dpts)
        counts = [len(tree.query_ball_point(p, r=55.0)) for p in dpts]
        worst = dpts[int(np.argmax(counts))]
        boxes.append(("Z3: Worst Break Hotspot", clamp_box(worst[0], worst[1])))
    else:
        boxes.append(("Z3: Center-Right Detail", clamp_box(W * 0.68, H * 0.50)))

    # 4. High line-density region distinct from Z1..Z3
    if data.lines:
        mids = np.array([[0.5 * (l["x1"] + l["x2"]), 0.5 * (l["y1"] + l["y2"])] for l in data.lines], dtype=np.float32)
        best_pt = mids[len(mids) // 2]
        best_score = -1.0
        for p in mids[:: max(1, len(mids) // 80)]:
            min_d = min((math.hypot(p[0] - 0.5 * (b[0] + b[2]), p[1] - 0.5 * (b[1] + b[3])) for _, b in boxes), default=999.0)
            if min_d > 110.0 and min_d > best_score:
                best_score = min_d
                best_pt = p
        boxes.append(("Z4: Secondary Detail", clamp_box(best_pt[0], best_pt[1])))
    else:
        boxes.append(("Z4: Lower Detail", clamp_box(W * 0.50, H * 0.72)))

    return boxes[:n_boxes]


def _add_bar(img: np.ndarray, text: str, bg=(26, 26, 34)) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 28), bg, -1)
    cv2.putText(out, text, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return out


def render_coordinated_qc_board(
    dxf_path: str,
    raw_bgr: np.ndarray,
    out_png: str,
    gt_ink_mask: Optional[np.ndarray] = None,
    mm_per_px: float = 1.0,
    zoom_boxes: Optional[List[Tuple[str, Tuple[int, int, int, int]]]] = None,
) -> Dict:
    """Render full Coordinated DXF Inspection Board (Overview + Overlay + 4x Zoomed Break Audit Cards)."""
    H, W = raw_bgr.shape[:2]
    data = parse_dxf_for_viewer(dxf_path, W, H, mm_per_px=mm_per_px)
    audit = audit_dxf_topology_and_accuracy(data, gt_ink_mask=gt_ink_mask)

    # Row 1: 3-column full overview (640 x 460 each)
    OW, OH = 640, 460
    p_raw = _add_bar(cv2.resize(raw_bgr, (OW, OH), interpolation=cv2.INTER_AREA), f"1. RAW SCAN ({W}x{H})")
    p_dxf = _add_bar(
        _draw_dxf_viewport(data, 0, 0, W, H, OW, OH, show_grid=True),
        f"2. RE-PARSED DXF (L:{audit['n_lines']} A:{audit['n_arcs']} S:{audit['n_splines']} T:{audit['n_mtexts']} err:{audit['audit_errors']})",
    )
    p_ov = _add_bar(
        _draw_dxf_viewport(
            data, 0, 0, W, H, OW, OH, show_grid=False,
            dangling_pts=audit["dangling_pts"], underlay_bgr=raw_bgr, underlay_alpha=0.55,
        ),
        f"3. OVERLAY F1={audit['ink_f1_pct']}% (R:{audit['ink_recall_pct']}% P:{audit['ink_precision_pct']}%) | Red=Breaks ({audit['dangling_interior_pct']}%)",
    )
    row1 = np.hstack([p_raw, p_dxf, p_ov])

    # Rows 2 & 3: 4 zoomed pairs (2 pairs per row, each half 480x340 -> row width = 1920 = 3*640!)
    zboxes = zoom_boxes or _auto_select_zoom_boxes(data, audit, n_boxes=4)
    ZW, ZH = 480, 340
    z_cards = []
    for zname, (x0, y0, x1, y1) in zboxes:
        raw_z = cv2.resize(raw_bgr[y0:y1, x0:x1], (ZW, ZH), interpolation=cv2.INTER_AREA)
        dxf_z = _draw_dxf_viewport(
            data, x0, y0, x1, y1, ZW, ZH, show_grid=True,
            locked_pts=audit["locked_pts"], dangling_pts=audit["dangling_pts"],
        )
        z_cards.append(np.hstack([
            _add_bar(raw_z, f"{zname} [RAW ({x0},{y0})-({x1},{y1})]"),
            _add_bar(dxf_z, "DXF 4x ZOOM (Green=Locked, Red=Break)"),
        ]))

    rows = [row1]
    for k in range(0, len(z_cards), 2):
        if k + 1 < len(z_cards):
            rows.append(np.hstack([z_cards[k], z_cards[k + 1]]))
        else:
            pad = np.full_like(z_cards[k], 16)
            rows.append(np.hstack([z_cards[k], pad]))

    cv2.imwrite(out_png, np.vstack(rows))
    # Return lightweight JSON-serializable summary (drop raw point lists)
    summary = {k: v for k, v in audit.items() if k not in ("locked_pts", "dangling_pts")}
    summary["qc_board_png"] = out_png
    return summary


def export_interactive_html_dxf_viewer(
    dxf_path: str,
    raw_bgr: np.ndarray,
    out_html: str,
    mm_per_px: float = 1.0,
) -> str:
    """Generate a self-contained HTML5 Coordinated CAD DXF Viewer (pan/zoom/measure/layers/raw overlay/break flags)."""
    H, W = raw_bgr.shape[:2]
    data = parse_dxf_for_viewer(dxf_path, W, H, mm_per_px=mm_per_px)
    audit = audit_dxf_topology_and_accuracy(data)

    # Encode raw image cleanly (downscale slightly ONLY if > 3200 px to keep HTML snappy in browser)
    disp = raw_bgr
    if max(H, W) > 3200:
        sc = 3200.0 / max(H, W)
        disp = cv2.resize(raw_bgr, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", disp, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

    payload = {
        "width": W,
        "height": H,
        "dxf_name": os.path.basename(dxf_path),
        "mm_per_px": mm_per_px,
        "layer_colors": LAYER_HEX,
        "lines": data.lines,
        "arcs": [{"pts": a["pts"].round(2).tolist(), "layer": a["layer"]} for a in data.arcs],
        "splines": [{"pts": s["pts"].round(2).tolist(), "layer": s["layer"]} for s in data.splines],
        "solids": [{"pts": s["pts"].round(2).tolist(), "layer": s["layer"]} for s in data.solids],
        "polylines": [{"pts": p["pts"].round(2).tolist(), "closed": p["closed"], "layer": p["layer"]} for p in data.polylines],
        "mtexts": data.mtexts,
        "locked_pts": [[round(p[0], 1), round(p[1], 1)] for p in audit["locked_pts"]],
        "dangling_pts": [[round(p[0], 1), round(p[1], 1)] for p in audit["dangling_pts"]],
        "summary": {k: v for k, v in audit.items() if k not in ("locked_pts", "dangling_pts")},
    }

    html = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Coordinated CAD DXF Viewer — {os.path.basename(dxf_path)}</title>
<style>
  *{{box-sizing:border-box}} body{{margin:0;background:#101218;color:#e6eaf2;font:13px/1.4 -apple-system,Segoe UI,sans-serif;display:flex;height:100vh;overflow:hidden}}
  #sidebar{{width:270px;background:#161922;border-right:1px solid #2a3040;padding:12px;overflow-y:auto;display:flex;flex-direction:column;gap:10px}}
  #main{{flex:1;position:relative;display:flex;flex-direction:column}}
  #topbar{{height:34px;background:#161922;border-bottom:1px solid #2a3040;display:flex;align-items:center;padding:0 12px;gap:16px;font-family:monospace;font-size:12px}}
  canvas{{flex:1;display:block;cursor:crosshair}}
  h3{{margin:4px 0;font-size:13px;color:#8ab4f8;text-transform:uppercase;letter-spacing:.5px}}
  .row{{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:3px 0}}
  .swatch{{width:10px;height:10px;border-radius:2px;display:inline-block;margin-right:6px}}
  button{{background:#25314d;color:#e6eaf2;border:1px solid #3c4d73;border-radius:4px;padding:5px 9px;cursor:pointer;font-size:12px}}
  button:hover{{background:#33436a}}
  .stat{{font-family:monospace;font-size:12px;color:#b8c2d9}}
</style></head><body>
<div id="sidebar">
  <h3>Coordinated DXF Viewer</h3>
  <div class="stat" id="meta"></div>
  <div class="row"><button onclick="fitView()">Fit View</button><button onclick="toggleMeasure()" id="mbtn">Measure: OFF</button></div>
  <div class="row"><label>Raw Scan Overlay</label><input type="range" id="alpha" min="0" max="100" value="25" oninput="draw()"></div>
  <div class="row"><label><input type="checkbox" id="chkGrid" checked onchange="draw()"> CAD Coordinate Grid</label></div>
  <div class="row"><label><input type="checkbox" id="chkBreaks" checked onchange="draw()"> Highlight Breaks (Red)</label></div>
  <div class="row"><label><input type="checkbox" id="chkLocks" onchange="draw()"> Highlight Locked Nodes (Green)</label></div>
  <h3>Layers</h3>
  <div id="layers"></div>
</div>
<div id="main">
  <div id="topbar">
    <span id="coord">CAD X: 0.0  Y: 0.0</span>
    <span id="zoomlbl">Zoom: 100%</span>
    <span id="measlbl" style="color:#ffd166"></span>
  </div>
  <canvas id="cv"></canvas>
</div>
<script>
const D = {json.dumps(payload)};
const bgImg = new Image();
bgImg.src = "data:image/jpeg;base64,{img_b64}";
bgImg.onload = () => draw();

const cv = document.getElementById('cv');
const ctx = cv.getContext('2d');
let scale = 1, ox = 20, oy = 20, dragging = false, lx = 0, ly = 0;
let measuring = false, mStart = null, mEnd = null;
const visLayers = {{}};

const allLayers = new Set([...Object.keys(D.layer_colors)]);
D.lines.forEach(e=>allLayers.add(e.layer));
D.arcs.forEach(e=>allLayers.add(e.layer));
const lDiv = document.getElementById('layers');
[...allLayers].forEach(ly => {{
  visLayers[ly] = true;
  const col = D.layer_colors[ly] || '#ccc';
  const el = document.createElement('div');
  el.className = 'row';
  el.innerHTML = `<label><input type="checkbox" checked onchange="visLayers['${{ly}}']=this.checked;draw()"><span class="swatch" style="background:${{col}}"></span>${{ly}}</label>`;
  lDiv.appendChild(el);
}});
document.getElementById('meta').innerHTML =
  `File: ${{D.dxf_name}}<br>Size: ${{D.width}}x${{D.height}}<br>Lines: ${{D.summary.n_lines}} | Arcs: ${{D.summary.n_arcs}} | Splines: ${{D.summary.n_splines}}<br>Audit Err: ${{D.summary.audit_errors}} | Breaks: ${{D.summary.dangling_interior_pct}}%`;

function resize(){{ cv.width = cv.parentElement.clientWidth; cv.height = cv.parentElement.clientHeight - 34; draw(); }}
window.addEventListener('resize', resize);
function fitView(){{
  const pad = 24;
  scale = Math.min((cv.width - pad*2)/D.width, (cv.height - pad*2)/D.height);
  ox = (cv.width - D.width*scale)/2; oy = (cv.height - D.height*scale)/2;
  draw();
}}
function toggleMeasure(){{ measuring = !measuring; mStart = mEnd = null; document.getElementById('mbtn').textContent = 'Measure: ' + (measuring?'ON':'OFF'); document.getElementById('measlbl').textContent=''; draw(); }}

cv.addEventListener('wheel', e => {{
  e.preventDefault();
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const f = e.deltaY < 0 ? 1.18 : 1/1.18;
  ox = mx - (mx - ox)*f; oy = my - (my - oy)*f; scale *= f;
  draw();
}}, {{passive:false}});

cv.addEventListener('mousedown', e => {{
  const r = cv.getBoundingClientRect();
  const ix = (e.clientX - r.left - ox)/scale, iy = (e.clientY - r.top - oy)/scale;
  if(measuring){{
    if(!mStart || mEnd){{ mStart=[ix,iy]; mEnd=null; }} else {{ mEnd=[ix,iy]; }}
    draw(); return;
  }}
  dragging = true; lx = e.clientX; ly = e.clientY;
}});
window.addEventListener('mouseup', () => dragging = false);
cv.addEventListener('mousemove', e => {{
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const ix = (mx - ox)/scale, iy = (my - oy)/scale;
  const cy = (D.height - iy) * D.mm_per_px, cx = ix * D.mm_per_px;
  document.getElementById('coord').textContent = `CAD X: ${{cx.toFixed(2)}}  Y: ${{cy.toFixed(2)}}  (Img: ${{ix.toFixed(1)}}, ${{iy.toFixed(1)}})`;
  if(dragging){{ ox += e.clientX - lx; oy += e.clientY - ly; lx = e.clientX; ly = e.clientY; draw(); }}
  else if(measuring && mStart && !mEnd){{
    const d = Math.hypot(ix-mStart[0], iy-mStart[1]) * D.mm_per_px;
    document.getElementById('measlbl').textContent = `Dist: ${{d.toFixed(2)}} units`;
    draw([ix,iy]);
  }}
}});

function draw(hoverPt){{
  ctx.fillStyle = '#0e1015'; ctx.fillRect(0,0,cv.width,cv.height);
  document.getElementById('zoomlbl').textContent = `Zoom: ${{(scale*100).toFixed(0)}}%`;
  ctx.save(); ctx.translate(ox, oy); ctx.scale(scale, scale);

  const alpha = parseInt(document.getElementById('alpha').value)/100;
  if(alpha > 0 && bgImg.complete){{ ctx.globalAlpha = alpha; ctx.drawImage(bgImg, 0, 0, D.width, D.height); ctx.globalAlpha = 1; }}

  if(document.getElementById('chkGrid').checked){{
    const step = scale > 2 ? 25 : (scale > 0.8 ? 100 : 250);
    ctx.strokeStyle = 'rgba(120,140,180,0.16)'; ctx.lineWidth = 1/scale;
    ctx.beginPath();
    for(let x=0;x<=D.width;x+=step){{ ctx.moveTo(x,0); ctx.lineTo(x,D.height); }}
    for(let y=0;y<=D.height;y+=step){{ ctx.moveTo(0,y); ctx.lineTo(D.width,y); }}
    ctx.stroke();
  }}

  const lw = Math.max(0.8, 1.2)/scale;
  ctx.lineWidth = lw;

  for(const s of D.solids){{
    if(!visLayers[s.layer]) continue;
    ctx.fillStyle = D.layer_colors[s.layer] || '#73eb5f';
    ctx.beginPath(); s.pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.closePath(); ctx.fill();
  }}
  for(const l of D.lines){{
    if(!visLayers[l.layer]) continue;
    ctx.strokeStyle = D.layer_colors[l.layer] || '#fff';
    ctx.beginPath(); ctx.moveTo(l.x1, l.y1); ctx.lineTo(l.x2, l.y2); ctx.stroke();
  }}
  for(const a of D.arcs){{
    if(!visLayers[a.layer]) continue;
    ctx.strokeStyle = D.layer_colors[a.layer] || '#ff4b4b';
    ctx.beginPath(); a.pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.stroke();
  }}
  for(const s of D.splines){{
    if(!visLayers[s.layer]) continue;
    ctx.strokeStyle = D.layer_colors[s.layer] || '#ff6eff';
    ctx.beginPath(); s.pts.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1])); ctx.stroke();
  }}
  for(const p of D.polylines){{
    if(!visLayers[p.layer]) continue;
    ctx.strokeStyle = D.layer_colors[p.layer] || '#dc5a5a';
    ctx.beginPath(); p.pts.forEach((pt,i)=>i?ctx.lineTo(pt[0],pt[1]):ctx.moveTo(pt[0],pt[1])); if(p.closed) ctx.closePath(); ctx.stroke();
  }}
  for(const t of D.mtexts){{
    if(!visLayers[t.layer]) continue;
    ctx.save(); ctx.translate(t.x, t.y); ctx.rotate(-t.rot*Math.PI/180);
    ctx.fillStyle = D.layer_colors[t.layer] || '#5fafff';
    ctx.font = `${{Math.max(8, t.height)}}px monospace`; ctx.fillText(t.text, 0, 0); ctx.restore();
  }}
  if(document.getElementById('chkLocks').checked){{
    ctx.fillStyle = '#4ce64c';
    for(const p of D.locked_pts){{ ctx.beginPath(); ctx.arc(p[0],p[1],2.4/scale,0,Math.PI*2); ctx.fill(); }}
  }}
  if(document.getElementById('chkBreaks').checked){{
    ctx.strokeStyle = '#ff3838'; ctx.lineWidth = 1.4/scale;
    for(const p of D.dangling_pts){{ ctx.beginPath(); ctx.arc(p[0],p[1],4.5/scale,0,Math.PI*2); ctx.stroke(); }}
  }}
  if(mStart && (mEnd || hoverPt)){{
    const q = mEnd || hoverPt;
    ctx.strokeStyle = '#ffd166'; ctx.lineWidth = 1.5/scale;
    ctx.beginPath(); ctx.moveTo(mStart[0],mStart[1]); ctx.lineTo(q[0],q[1]); ctx.stroke();
    const d = Math.hypot(q[0]-mStart[0], q[1]-mStart[1]) * D.mm_per_px;
    document.getElementById('measlbl').textContent = `Dist: ${{d.toFixed(2)}} units`;
  }}
  ctx.restore();
}}
resize(); fitView();
</script></body></html>"""

    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
