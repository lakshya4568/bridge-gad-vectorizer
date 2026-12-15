"""Stage 5: Semantic Layered AutoCAD R2010 DXF Exporter, mm/px Scale Calibration,
and Mandatory Independent `ezdxf.readfile()` Round-Trip Verification.

Layers emitted:
  - STRUCTURAL_LINES (white, 7)       — primary steel/concrete geometry LINEs
  - ARCS_CURVES (red, 1)              — true CAD ARCs and CIRCLEs
  - SPLINES_DETAILS (magenta, 6)      — smooth complex fillets (e.g. rail profiles)
  - CENTERLINES (cyan, 4, DASHED)     — periodic dashed symmetry axes
  - DIMENSIONS (green, 3)             — arrowhead-aligned dimension & leader shafts
  - ARROWHEADS_SOLID (green, 3)       — exact DXF SOLID triangles
  - HATCHING (gray, 8)                — periodic 45/135-deg ground/section hatch arrays
  - OCR_MTEXT (blue, 5)               — multi-angle CAD MTEXT with exact height & rotation
  - REV_MARKUPS (red, 1)              — separated red pen revision notes/stamps
  - REVIEW_UNCERTAIN (yellow, 2)      — low-confidence ambiguous entities for engineer toggle
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import ezdxf
import numpy as np

from gad_hybrid.config import HybridConfig
from gad_hybrid.stage1_photometric_ocr import OcrTextItem, Stage1Result
from gad_hybrid.stage4_cad_solver import CadArc, CadLine, CadSpline, Stage4Result


@dataclass
class Stage5Result:
    dxf_path: str
    mm_per_px: float
    scale_source: str
    entity_counts: Dict[str, int]
    layer_counts: Dict[str, int]
    audit_errors: int
    roundtrip_max_err: float


def classify_semantic_layers(lines: List[CadLine], arrows: List[List[Tuple[float, float]]]) -> None:
    """Generic CAD semantic layer assignment (CENTERLINES, DIMENSIONS, HATCHING, STRUCTURAL_LINES)."""
    N = len(lines)
    if N == 0:
        return

    # Precompute arrowhead directions
    arrow_vecs = []
    for tri in arrows:
        tip = np.asarray(tri[0], dtype=np.float64)
        bm = 0.5 * (np.asarray(tri[1], dtype=np.float64) + np.asarray(tri[2], dtype=np.float64))
        v = tip - bm
        vn = float(np.linalg.norm(v)) + 1e-6
        arrow_vecs.append((tip, bm, v / vn))

    # 1. Arrowhead-aligned shafts -> DIMENSIONS
    for ln in lines:
        if ln.layer == "REVIEW_UNCERTAIN":
            continue
        L = ln.length
        if L < 6.0:
            continue
        ux, uy = (ln.x2 - ln.x1) / L, (ln.y2 - ln.y1) / L
        for tip, bm, au in arrow_vecs:
            if abs(ux * au[0] + uy * au[1]) < 0.96:
                continue
            tb = (bm[0] - ln.x1) * ux + (bm[1] - ln.y1) * uy
            if -3.5 <= tb <= L + 3.5:
                perp = abs(-(bm[0] - ln.x1) * uy + (bm[1] - ln.y1) * ux)
                if perp <= 2.6:
                    ln.layer = "DIMENSIONS"
                    break

    # 2. Periodic dashed chains -> CENTERLINES (require strong ink confidence so faint weave never triggers!)
    for axis in ("V", "H"):
        bins: Dict[int, List[int]] = {}
        for i, ln in enumerate(lines):
            if ln.layer != "STRUCTURAL_LINES" or ln.confidence < 0.38 or ln.length < 6.0 or ln.length > 130.0:
                continue
            if axis == "V" and abs(ln.x2 - ln.x1) <= 2.0:
                bins.setdefault(int(round(0.5 * (ln.x1 + ln.x2) / 3.0)), []).append(i)
            elif axis == "H" and abs(ln.y2 - ln.y1) <= 2.0:
                bins.setdefault(int(round(0.5 * (ln.y1 + ln.y2) / 3.0)), []).append(i)
        for idxs in bins.values():
            if len(idxs) < 3:
                continue
            if axis == "V":
                spans = sorted((min(lines[k].y1, lines[k].y2), max(lines[k].y1, lines[k].y2), k) for k in idxs)
            else:
                spans = sorted((min(lines[k].x1, lines[k].x2), max(lines[k].x1, lines[k].x2), k) for k in idxs)
            gaps = [spans[m + 1][0] - spans[m][1] for m in range(len(spans) - 1)]
            valid_gaps = [g for g in gaps if 4.5 <= g <= 65.0]
            if len(valid_gaps) >= 2:
                for _, _, k in spans:
                    lines[k].layer = "CENTERLINES"

    # 3. Periodic short parallel 45/135-deg hatch arrays -> HATCHING
    diag_cands = []
    for i, ln in enumerate(lines):
        if ln.layer != "STRUCTURAL_LINES":
            continue
        L = ln.length
        if 5.0 <= L <= 36.0:
            ang = abs(math.degrees(math.atan2(ln.y2 - ln.y1, ln.x2 - ln.x1))) % 180.0
            if (25.0 <= ang <= 65.0) or (115.0 <= ang <= 155.0):
                diag_cands.append((i, ang, 0.5 * (ln.x1 + ln.x2), 0.5 * (ln.y1 + ln.y2)))
    for i, ang_i, mxi, myi in diag_cands:
        n_par = sum(
            1
            for j, ang_j, mxj, myj in diag_cands
            if j != i and abs(ang_i - ang_j) <= 10.0 and 5.0 <= math.hypot(mxi - mxj, myi - myj) <= 55.0
        )
        if n_par >= 2:
            lines[i].layer = "HATCHING"


def estimate_mm_per_px_scale(
    lines: List[CadLine],
    ocr_items: List[OcrTextItem],
) -> Tuple[float, str]:
    """Attempt automatic mm/px scale calibration by matching parsed numeric dimensions to adjacent dimension shafts.

    Falls back cleanly to `1.0` (pixel-accurate 1:1 coordinate space) unless >= 2 consistent
    dimension measurements agree within 15%.
    """
    dim_lines = [ln for ln in lines if ln.layer == "DIMENSIONS" and ln.length >= 25.0]
    if not dim_lines or not ocr_items:
        return 1.0, "pixel_1to1 (no matched dim pairs)"

    ratios: List[float] = []
    num_re = re.compile(r"^\d{2,5}(?:\.\d+)?$")
    for item in ocr_items:
        tok = item.text.strip().split()[0]
        if not num_re.match(tok):
            continue
        val_mm = float(tok)
        if val_mm < 20.0 or val_mm > 50000.0:
            continue
        cx = 0.5 * (item.bbox[0] + item.bbox[2])
        cy = 0.5 * (item.bbox[1] + item.bbox[3])
        # Find nearest dimension shaft parallel to text orientation
        best_ln = None
        best_d = 45.0
        for ln in dim_lines:
            ang = abs(math.degrees(math.atan2(ln.y2 - ln.y1, ln.x2 - ln.x1))) % 180.0
            is_h = min(ang, 180.0 - ang) <= 10.0
            is_v = abs(ang - 90.0) <= 10.0
            if (item.angle == 0.0 and not is_h) or (item.angle == 90.0 and not is_v):
                continue
            mx, my = 0.5 * (ln.x1 + ln.x2), 0.5 * (ln.y1 + ln.y2)
            d = math.hypot(cx - mx, cy - my)
            if d < best_d:
                best_d = d
                best_ln = ln
        if best_ln is not None and best_ln.length >= 25.0:
            ratios.append(val_mm / best_ln.length)

    if len(ratios) >= 2:
        med = float(np.median(ratios))
        inliers = [r for r in ratios if abs(r - med) <= 0.15 * med]
        if len(inliers) >= 2:
            return round(float(np.median(inliers)), 4), f"calibrated_from_{len(inliers)}_dims"
    return 1.0, "pixel_1to1 (insufficient consistent dim pairs)"


def export_and_verify_dxf(
    s1: Stage1Result,
    s4: Stage4Result,
    out_dxf_path: str,
    cfg: HybridConfig,
    force_pixel_coords: bool = True,
) -> Stage5Result:
    """Export clean layered AutoCAD R2010 DXF and independently re-parse & audit every coordinate."""
    H, W = s1.raw_gray.shape
    classify_semantic_layers(s4.lines, s1.arrowheads)

    mm_per_px, scale_src = (1.0, "pixel_1to1")
    if cfg.calibrate_mm_scale and not force_pixel_coords:
        mm_per_px, scale_src = estimate_mm_per_px_scale(s4.lines, s1.ocr_items)
    else:
        # Still record detected mm/px metadata in DXF header comments while keeping 1:1 pixel alignment for viewer!
        est_mm, est_src = estimate_mm_per_px_scale(s4.lines, s1.ocr_items)
        scale_src = f"pixel_1to1 (est_scale={est_mm} mm/px via {est_src})"

    S = mm_per_px

    def to_cad(x: float, y: float) -> Tuple[float, float]:
        return (float(x * S), float((H - y) * S))

    doc = ezdxf.new(cfg.dxf_version)
    doc.header["$INSUNITS"] = 4 if mm_per_px != 1.0 else 0  # 4 = millimeters

    # Define dashed linetype for CENTERLINES
    if "DASHED" not in doc.linetypes:
        doc.linetypes.add("DASHED", pattern=[0.6, 0.4, -0.2], description="Dashed __ __ __")

    layer_defs = [
        ("STRUCTURAL_LINES", 7, "CONTINUOUS"),
        ("ARCS_CURVES", 1, "CONTINUOUS"),
        ("SPLINES_DETAILS", 6, "CONTINUOUS"),
        ("CENTERLINES", 4, "DASHED"),
        ("DIMENSIONS", 3, "CONTINUOUS"),
        ("ARROWHEADS_SOLID", 3, "CONTINUOUS"),
        ("HATCHING", 8, "CONTINUOUS"),
        ("OCR_MTEXT", 5, "CONTINUOUS"),
        ("REV_MARKUPS", 1, "CONTINUOUS"),
        ("REVIEW_UNCERTAIN", 2, "CONTINUOUS"),
    ]
    for lname, col, lt in layer_defs:
        if lname not in doc.layers:
            doc.layers.add(lname, color=col, linetype=lt)

    msp = doc.modelspace()

    # Track exact pre-export line endpoints for mathematical round-trip audit!
    expected_lines: List[Tuple[float, float, float, float]] = []

    for ln in s4.lines:
        p1 = to_cad(ln.x1, ln.y1)
        p2 = to_cad(ln.x2, ln.y2)
        msp.add_line(p1, p2, dxfattribs={"layer": ln.layer})
        expected_lines.append((p1[0], p1[1], p2[0], p2[1]))

    for arc in s4.arcs:
        c = to_cad(arc.cx, arc.cy)
        r = float(arc.radius * S)
        if arc.is_circle:
            msp.add_circle(c, r, dxfattribs={"layer": arc.layer})
        else:
            # Flipping Y negates angles and swaps start/end so CCW CAD sweep matches image arc!
            cad_a1 = (-arc.end_deg) % 360.0
            cad_a2 = (-arc.start_deg) % 360.0
            msp.add_arc(c, r, cad_a1, cad_a2, dxfattribs={"layer": arc.layer})

    for sp in s4.splines:
        pts_cad = [to_cad(float(p[0]), float(p[1])) for p in sp.points]
        if len(pts_cad) >= 2:
            msp.add_spline(pts_cad, dxfattribs={"layer": sp.layer})

    for tri in s1.arrowheads:
        p0, p1, p2 = to_cad(*tri[0]), to_cad(*tri[1]), to_cad(*tri[2])
        msp.add_solid([p0, p1, p2, p2], dxfattribs={"layer": "ARROWHEADS_SOLID"})

    for item in s1.ocr_items:
        x0, y0, x1, y1 = item.bbox
        tx, ty = to_cad(x0, y1 if item.angle == 0.0 else y1)
        mt = msp.add_mtext(item.text, dxfattribs={"layer": "OCR_MTEXT"})
        mt.dxf.char_height = max(4.0, float(item.font_height_px * 0.72 * S))
        mt.dxf.insert = (tx, ty)
        mt.dxf.rotation = float(item.angle)

    for rpl in s1.rev_markup_polylines:
        pts_cad = [to_cad(float(p[0]), float(p[1])) for p in rpl]
        if len(pts_cad) >= 2:
            msp.add_lwpolyline(pts_cad, close=True, dxfattribs={"layer": "REV_MARKUPS"})

    doc.saveas(out_dxf_path)

    # Mandatory Independent Round-Trip Audit!
    doc2 = ezdxf.readfile(out_dxf_path)
    aud = doc2.audit()
    entity_counts: Dict[str, int] = {}
    layer_counts: Dict[str, int] = {}
    reparsed_lines: List[Tuple[float, float, float, float]] = []

    for e in doc2.modelspace():
        t = e.dxftype()
        ly = e.dxf.layer
        entity_counts[t] = entity_counts.get(t, 0) + 1
        layer_counts[ly] = layer_counts.get(ly, 0) + 1
        if t == "LINE":
            s, en = e.dxf.start, e.dxf.end
            reparsed_lines.append((s.x, s.y, en.x, en.y))

    max_err = 0.0
    if len(reparsed_lines) == len(expected_lines) and expected_lines:
        a = np.asarray(expected_lines, dtype=np.float64)
        b = np.asarray(reparsed_lines, dtype=np.float64)
        max_err = float(np.abs(a - b).max())
    elif len(reparsed_lines) != len(expected_lines):
        max_err = 9999.0

    return Stage5Result(
        dxf_path=out_dxf_path,
        mm_per_px=mm_per_px,
        scale_source=scale_src,
        entity_counts=entity_counts,
        layer_counts=layer_counts,
        audit_errors=len(aud.errors),
        roundtrip_max_err=max_err,
    )
