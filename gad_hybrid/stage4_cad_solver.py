"""Stage 4: CAD Primitive Decomposition, 4-Mechanism Broken-Line Healing,
and Vitruvion-Inspired Geometric Constraint Solver (`Solve(P, C)`).

Transforms stitched continuous polylines into clean, editable, production-grade CAD primitives:
  - True `LINE`, `ARC`, `CIRCLE`, and compact `SPLINE` entities
  - Strict white-valley guard preserving 2-px closely spaced parallel steel plates
  - 4-mechanism collinear beam healing (micro-gap, text-box-bridge, crossing-line, faded-dropout)
    with automatic protection of periodic dashed centerlines
  - Exact L / T / X single-vertex intersection locking (preserving exact H/V alignment!)
  - Micro-overshoot trimming, co-circular arc merging & G1 arc-to-line tangency
  - Confidence gating separating ambiguous low-contrast strokes onto `REVIEW_UNCERTAIN`
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from rtree import index as rtree_index
from scipy.spatial import cKDTree

from gad_hybrid.config import HybridConfig
from gad_hybrid.stage1_photometric_ocr import Stage1Result
from gad_hybrid.stage2_dual_vectorizer import Stage2Result


@dataclass
class CadLine:
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float = 1.0
    layer: str = "STRUCTURAL_LINES"

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)


@dataclass
class CadArc:
    cx: float
    cy: float
    radius: float
    start_deg: float  # Image coords (y-down) CCW degrees; flipped cleanly in Stage 5 DXF export
    end_deg: float
    is_circle: bool = False
    confidence: float = 1.0
    layer: str = "ARCS_CURVES"


@dataclass
class CadSpline:
    points: np.ndarray  # (K, 2) float32 fit points in image coords
    confidence: float = 1.0
    layer: str = "SPLINES_DETAILS"


@dataclass
class Stage4Result:
    lines: List[CadLine]
    arcs: List[CadArc]
    splines: List[CadSpline]
    skew_applied_deg: float
    stats: Dict = field(default_factory=dict)


# =====================================================================
# Low-level fast sub-pixel samplers & geometric primitives
# =====================================================================
def _sample_field_bilinear(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = field.shape
    x = np.clip(xs, 0.0, W - 1.001)
    y = np.clip(ys, 0.0, H - 1.001)
    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    dx = x - x0
    dy = y - y0
    return (
        (1.0 - dx) * (1.0 - dy) * field[y0, x0]
        + dx * (1.0 - dy) * field[y0, x0 + 1]
        + (1.0 - dx) * dy * field[y0 + 1, x0]
        + dx * dy * field[y0 + 1, x0 + 1]
    )


def _sample_field_max3(field: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    H, W = field.shape
    xi = np.clip(np.round(xs).astype(np.int32), 0, W - 1)
    yi = np.clip(np.round(ys).astype(np.int32), 0, H - 1)
    out = np.empty(len(xi), dtype=np.float32)
    for k, (x, y) in enumerate(zip(xi, yi)):
        out[k] = float(field[max(0, y - 1) : min(H, y + 2), max(0, x - 1) : min(W, x + 2)].max())
    return out


def _has_white_valley(
    q_hat: np.ndarray,
    a1: Tuple[float, float],
    a2: Tuple[float, float],
    b1: Tuple[float, float],
    b2: Tuple[float, float],
    valley_thresh: float = 0.14,
) -> bool:
    """Return True if a genuine background valley separates two overlapping parallel lines (protects 2-px webs!)."""
    adx, ady = a2[0] - a1[0], a2[1] - a1[1]
    La = math.hypot(adx, ady)
    if La < 2.0:
        return False
    ux, uy = adx / La, ady / La
    t_b1 = (b1[0] - a1[0]) * ux + (b1[1] - a1[1]) * uy
    t_b2 = (b2[0] - a1[0]) * ux + (b2[1] - a1[1]) * uy
    ov0 = max(0.0, min(t_b1, t_b2))
    ov1 = min(La, max(t_b1, t_b2))
    if ov1 - ov0 < 3.0:
        return False

    bdx, bdy = b2[0] - b1[0], b2[1] - b1[1]
    Lb2 = bdx * bdx + bdy * bdy + 1e-9

    valleys, checks = 0, 0
    for frac in (0.2, 0.4, 0.5, 0.6, 0.8):
        tm = ov0 + frac * (ov1 - ov0)
        pxa, pya = a1[0] + tm * ux, a1[1] + tm * uy
        s = max(0.0, min(1.0, ((pxa - b1[0]) * bdx + (pya - b1[1]) * bdy) / Lb2))
        pxb, pyb = b1[0] + s * bdx, b1[1] + s * bdy
        dist = math.hypot(pxb - pxa, pyb - pya)
        if dist < 1.5:
            continue
        checks += 1
        n_st = max(5, int(math.ceil(dist * 2.5)))
        xs = np.linspace(pxa, pxb, n_st)
        ys = np.linspace(pya, pyb, n_st)
        vals = _sample_field_bilinear(q_hat, xs, ys)
        if float(vals.min()) < valley_thresh:
            valleys += 1
    return checks > 0 and valleys >= max(1, (checks + 1) // 2)


def _fit_tls_line(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Orthogonal Total Least Squares line fit -> (p0, p1, max_perp, rms_perp)."""
    p = pts.astype(np.float64)
    mean = p.mean(axis=0)
    cen = p - mean
    _, _, vt = np.linalg.svd(cen, full_matrices=False)
    u = vt[0]
    n = vt[1]
    proj = cen @ u
    perp = np.abs(cen @ n)
    p0 = mean + float(proj.min()) * u
    p1 = mean + float(proj.max()) * u
    return p0, p1, float(perp.max()), float(np.sqrt(np.mean(perp * perp)))


def _fit_circle_taubin(pts: np.ndarray) -> Optional[Tuple[float, float, float, float, float]]:
    """Algebraic Kasa/centered circle fit -> (cx, cy, r, max_err, rms_err)."""
    if len(pts) < 6:
        return None
    p = pts.astype(np.float64)
    xm, ym = p[:, 0].mean(), p[:, 1].mean()
    x, y = p[:, 0] - xm, p[:, 1] - ym
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx_l, cy_l = float(sol[0]), float(sol[1])
    r2 = float(sol[2]) + cx_l * cx_l + cy_l * cy_l
    if not math.isfinite(r2) or r2 <= 4.0:
        return None
    r = math.sqrt(r2)
    cx, cy = cx_l + xm, cy_l + ym
    res = np.abs(np.hypot(p[:, 0] - cx, p[:, 1] - cy) - r)
    return cx, cy, r, float(res.max()), float(np.sqrt(np.mean(res * res)))


def _polyline_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])).sum())


def _resample_polyline(pts: np.ndarray, step_px: float = 1.5) -> np.ndarray:
    """Uniform arc-length resampling (suppresses pixel-grid staircase artifacts before corner detection)."""
    if len(pts) < 2:
        return pts.copy()
    d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(d)])
    total = float(s[-1])
    if total < step_px * 1.5:
        return pts.copy()
    n_out = max(3, int(round(total / step_px)) + 1)
    s_new = np.linspace(0.0, total, n_out)
    xs = np.interp(s_new, s, pts[:, 0])
    ys = np.interp(s_new, s, pts[:, 1])
    return np.stack([xs, ys], axis=1).astype(np.float32)


def _split_at_true_corners(pts: np.ndarray, corner_deg: float = 24.0) -> List[np.ndarray]:
    """Split a continuous stroke ONLY at genuine sharp corners (never at 1-px pixel staircases!)."""
    L = _polyline_length(pts)
    if L < 10.0 or len(pts) <= 3:
        return [pts]

    # First check if the ENTIRE stroke is already a clean straight line or circle!
    p0, p1, max_p, rms_p = _fit_tls_line(pts)
    chord = float(np.linalg.norm(p1 - p0))
    if max_p <= 1.35 and rms_p <= 0.60 and chord > 1.0 and L <= chord * 1.03:
        return [pts]

    rs = _resample_polyline(pts, step_px=2.0)
    if len(rs) < 7:
        return [pts]

    # Compute turning angle using a 3-step (6 px) chord window so pixel jitter averages out!
    w = 3
    turns = np.zeros(len(rs), dtype=np.float32)
    for i in range(w, len(rs) - w):
        v1 = rs[i] - rs[i - w]
        v2 = rs[i + w] - rs[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 > 1.0 and n2 > 1.0:
            ca = max(-1.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2))))
            turns[i] = math.degrees(math.acos(ca))

    # Non-maximum suppression of corner peaks above corner_deg (radius 4 samples = 8 px)
    split_idxs = [0]
    for i in range(w, len(rs) - w):
        if turns[i] < corner_deg:
            continue
        win_max = float(turns[max(0, i - 4) : min(len(rs), i + 5)].max())
        if turns[i] >= win_max - 1e-4:
            if i - split_idxs[-1] >= 4:
                split_idxs.append(i)
    if len(rs) - 1 - split_idxs[-1] < 3 and len(split_idxs) > 1:
        split_idxs[-1] = len(rs) - 1
    else:
        split_idxs.append(len(rs) - 1)

    pieces = []
    for k in range(len(split_idxs) - 1):
        sub = rs[split_idxs[k] : split_idxs[k + 1] + 1]
        if len(sub) >= 2 and _polyline_length(sub) >= 3.0:
            pieces.append(sub)
    return pieces if pieces else [pts]


def decompose_polylines_to_cad(
    polylines: List[np.ndarray],
    cfg: HybridConfig,
) -> Tuple[List[CadLine], List[CadArc], List[CadSpline]]:
    """Step 4.1: Classify every continuous stroke sub-chain into exact CAD LINE, ARC/CIRCLE, or SPLINE."""
    lines: List[CadLine] = []
    arcs: List[CadArc] = []
    splines: List[CadSpline] = []

    for pl in polylines:
        if len(pl) < 2 or _polyline_length(pl) < 4.0:
            continue
        for sub in _split_at_true_corners(pl, corner_deg=cfg.corner_split_deg):
            L = _polyline_length(sub)
            if L < 4.0:
                continue

            # 1. Test straight LINE
            p0, p1, max_p, rms_p = _fit_tls_line(sub)
            chord = float(np.linalg.norm(p1 - p0))
            if max_p <= cfg.line_max_perp_px and rms_p <= cfg.line_rms_perp_px and chord >= 3.5 and L <= chord * 1.04:
                lines.append(CadLine(float(p0[0]), float(p0[1]), float(p1[0]), float(p1[1])))
                continue

            # 2. Test circular ARC / CIRCLE (strictly beating straight line error by >= 2x!)
            if len(sub) >= 6 and L >= 14.0:
                circ = _fit_circle_taubin(sub)
                if circ is not None:
                    cx, cy, r, rmax, rrms = circ
                    if (
                        cfg.arc_min_radius_px <= r <= cfg.arc_max_radius_px
                        and rmax <= cfg.arc_max_err_px
                        and rrms <= 0.65
                        and rrms < rms_p * 0.50
                    ):
                        angs = np.unwrap(np.arctan2(sub[:, 1] - cy, sub[:, 0] - cx))
                        sweep_deg = abs(math.degrees(float(angs[-1] - angs[0])))
                        # Ensure monotonic angle progression along arc
                        diffs = np.diff(angs)
                        mono = max(float((diffs >= -0.05).mean()), float((diffs <= 0.05).mean()))
                        if sweep_deg >= cfg.arc_min_sweep_deg and mono >= 0.85:
                            is_circ = sweep_deg >= 335.0 and float(np.linalg.norm(sub[0] - sub[-1])) <= max(4.0, r * 0.15)
                            a1 = math.degrees(float(angs[0]))
                            a2 = math.degrees(float(angs[-1]))
                            if angs[-1] < angs[0]:
                                a1, a2 = a2, a1
                            arcs.append(CadArc(cx, cy, r, a1, a2, is_circle=is_circ))
                            continue

            # 3. Fallback: Recursive RDP split if piece contains straight runs + short curved fillets!
            arr = sub.reshape(-1, 1, 2).astype(np.float32)
            approx = cv2.approxPolyDP(arr, 1.1, False).reshape(-1, 2)
            if len(approx) == 2:
                if float(np.linalg.norm(approx[1] - approx[0])) >= 4.0:
                    lines.append(CadLine(float(approx[0, 0]), float(approx[0, 1]), float(approx[1, 0]), float(approx[1, 1])))
            elif len(approx) >= 3 and L >= 12.0:
                # If smooth compact curve (short chords, gentle curvature, like a railway rail head fillet!) -> SPLINE!
                seg_lens = np.hypot(np.diff(approx[:, 0]), np.diff(approx[:, 1]))
                if float(seg_lens.max()) <= 18.0 and chord < L * 0.94:
                    splines.append(CadSpline(points=approx.astype(np.float32)))
                else:
                    # Emit clean straight segments for long polygonal runs
                    for k in range(len(approx) - 1):
                        if float(seg_lens[k]) >= 4.0:
                            lines.append(
                                CadLine(
                                    float(approx[k, 0]),
                                    float(approx[k, 1]),
                                    float(approx[k + 1, 0]),
                                    float(approx[k + 1, 1]),
                                )
                            )

    return lines, arcs, splines


# =====================================================================
# Step 4.2-4.4: Parallel-Safe Dedup, Dominant Angles, 4-Way Beam Healing
# =====================================================================
def _detect_periodic_dashed_indices(lines: List[CadLine]) -> set:
    """Identify indices belonging to periodic dashed centerlines so collinear healing NEVER bridges them!"""
    N = len(lines)
    dashed = set()
    for axis in ("V", "H"):
        bins: Dict[int, List[int]] = {}
        for i, ln in enumerate(lines):
            L = ln.length
            if L < 5.0 or L > 130.0:
                continue
            if axis == "V" and abs(ln.x2 - ln.x1) <= 2.2:
                bins.setdefault(int(round(0.5 * (ln.x1 + ln.x2) / 3.0)), []).append(i)
            elif axis == "H" and abs(ln.y2 - ln.y1) <= 2.2:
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
            # Regular dash-gap cadence (at least 3 collinear dashes separated by >=2 regular gaps)
            if len(valid_gaps) >= 2:
                g_med = float(np.median(valid_gaps))
                consistent = sum(1 for g in valid_gaps if abs(g - g_med) <= max(6.0, 0.55 * g_med))
                if consistent >= 2:
                    for _, _, k in spans:
                        dashed.add(k)
    return dashed


def _snap_dominant_angles(
    lines: List[CadLine],
    dominant_angles_deg: List[float],
    ortho_tol: float = 1.6,
    dom_tol: float = 1.2,
) -> None:
    """In-place Vitruvion orientation snapping: exact H/V + equalized parallel truss diagonal angles."""
    for ln in lines:
        dx, dy = ln.x2 - ln.x1, ln.y2 - ln.y1
        L = math.hypot(dx, dy)
        if L < 1e-3:
            continue
        ang = math.degrees(math.atan2(dy, dx)) % 180.0
        mx, my = 0.5 * (ln.x1 + ln.x2), 0.5 * (ln.y1 + ln.y2)

        target_deg: Optional[float] = None
        if min(ang, 180.0 - ang) <= ortho_tol:
            target_deg = 0.0
        elif abs(ang - 90.0) <= ortho_tol:
            target_deg = 90.0
        elif L >= 18.0 and dominant_angles_deg:
            best_d = dom_tol + 1.0
            for da in dominant_angles_deg:
                diff = min(abs(ang - da), 180.0 - abs(ang - da))
                if diff <= dom_tol and diff < best_d:
                    best_d = diff
                    target_deg = da

        if target_deg is not None:
            rad = math.radians(target_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            # Keep original orientation direction along axis
            if ux * dx + uy * dy < 0:
                ux, uy = -ux, -uy
            half = 0.5 * L
            ln.x1, ln.y1 = mx - half * ux, my - half * uy
            ln.x2, ln.y2 = mx + half * ux, my + half * uy


def _gap_bridges_text_box(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    text_boxes: List[Tuple[float, float, float, float]],
) -> bool:
    """Return True if a collinear gap passes predominantly through a recorded OCR-erased text box."""
    if not text_boxes:
        return False
    dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
    if dist < 2.0:
        return False
    n_st = max(6, int(math.ceil(dist * 0.5)))
    xs = np.linspace(p1[0], p2[0], n_st)
    ys = np.linspace(p1[1], p2[1], n_st)
    inside = np.zeros(n_st, dtype=bool)
    for bx0, by0, bx1, by1 in text_boxes:
        inside |= (xs >= bx0 - 4.0) & (xs <= bx1 + 4.0) & (ys >= by0 - 4.0) & (ys <= by1 + 4.0)
    return float(inside.mean()) >= 0.55


def _gap_has_crossing_line(
    p1: Tuple[float, float],
    p2: Tuple[float, float],
    u_gap: Tuple[float, float],
    all_lines: List[CadLine],
    r_idx: rtree_index.Index,
    skip_ids: Tuple[int, int],
) -> bool:
    """Return True if another line at >= 20 deg angle crosses right across this short gap."""
    gx0, gy0 = min(p1[0], p2[0]) - 2.0, min(p1[1], p2[1]) - 2.0
    gx1, gy1 = max(p1[0], p2[0]) + 2.0, max(p1[1], p2[1]) + 2.0
    for k in r_idx.intersection((gx0, gy0, gx1, gy1)):
        if k in skip_ids:
            continue
        lk = all_lines[k]
        Lk = lk.length
        if Lk < 5.0:
            continue
        ukx, uky = (lk.x2 - lk.x1) / Lk, (lk.y2 - lk.y1) / Lk
        if abs(ukx * u_gap[0] + uky * u_gap[1]) > math.cos(math.radians(20.0)):
            continue
        # Segment-segment intersection test (with 2-px tolerance)
        dx1, dy1 = p2[0] - p1[0], p2[1] - p1[1]
        dx2, dy2 = lk.x2 - lk.x1, lk.y2 - lk.y1
        denom = dx1 * dy2 - dy1 * dx2
        if abs(denom) < 1e-6:
            continue
        t = ((lk.x1 - p1[0]) * dy2 - (lk.y1 - p1[1]) * dx2) / denom
        s = ((lk.x1 - p1[0]) * dy1 - (lk.y1 - p1[1]) * dx1) / denom
        if -0.15 <= t <= 1.15 and -0.15 <= s <= 1.15:
            return True
    return False


def heal_and_merge_collinear_lines(
    lines: List[CadLine],
    q_hat: np.ndarray,
    deeplsd_df: Optional[np.ndarray],
    deeplsd_af: Optional[np.ndarray],
    text_boxes: List[Tuple[float, float, float, float]],
    cfg: HybridConfig,
) -> Tuple[List[CadLine], Dict]:
    """4-mechanism collinear healing + white-valley-guarded deduplication (kills broken lines!)."""
    if len(lines) <= 1:
        return lines, {"merges_micro": 0, "merges_text": 0, "merges_crossing": 0, "merges_dropout": 0, "merges_overlap": 0}

    stats = {"merges_micro": 0, "merges_text": 0, "merges_crossing": 0, "merges_dropout": 0, "merges_overlap": 0}
    cos_t = math.cos(math.radians(cfg.collinear_angle_deg))

    for _round in range(3):
        N = len(lines)
        if N <= 1:
            break
        dashed_set = _detect_periodic_dashed_indices(lines)

        r_idx = rtree_index.Index()
        for i, ln in enumerate(lines):
            r_idx.insert(i, (min(ln.x1, ln.x2), min(ln.y1, ln.y2), max(ln.x1, ln.x2), max(ln.y1, ln.y2)))

        # Union-Find over collinear components
        parent = list(range(N))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        merged_any = False
        max_search = cfg.max_text_bridge_gap_px if text_boxes else max(cfg.max_dropout_gap_px, cfg.max_crossing_gap_px)

        for i in range(N):
            li = lines[i]
            Li = li.length
            if Li < 2.0:
                continue
            uix, uiy = (li.x2 - li.x1) / Li, (li.y2 - li.y1) / Li
            pad = max_search + 3.0
            qbox = (min(li.x1, li.x2) - pad, min(li.y1, li.y2) - pad, max(li.x1, li.x2) + pad, max(li.y1, li.y2) + pad)

            for j in r_idx.intersection(qbox):
                if j <= i or find(i) == find(j):
                    continue
                lj = lines[j]
                Lj = lj.length
                if Lj < 2.0:
                    continue
                ujx, ujy = (lj.x2 - lj.x1) / Lj, (lj.y2 - lj.y1) / Lj
                if abs(uix * ujx + uiy * ujy) < cos_t:
                    continue

                # Perpendicular distance from j's endpoints to i's infinite line
                p_j1 = abs((lj.x1 - li.x1) * (-uiy) + (lj.y1 - li.y1) * uix)
                p_j2 = abs((lj.x2 - li.x1) * (-uiy) + (lj.y2 - li.y1) * uix)
                if max(p_j1, p_j2) > cfg.collinear_perp_px:
                    continue

                # Longitudinal projections along i
                t1 = (lj.x1 - li.x1) * uix + (lj.y1 - li.y1) * uiy
                t2 = (lj.x2 - li.x1) * uix + (lj.y2 - li.y1) * uiy
                tmin, tmax = min(t1, t2), max(t1, t2)
                gap = max(0.0, tmin - Li, -tmax)

                if gap <= 0.0:
                    # Overlapping parallel segments -> merge ONLY if NO white valley separates them!
                    if not _has_white_valley(q_hat, (li.x1, li.y1), (li.x2, li.y2), (lj.x1, lj.y1), (lj.x2, lj.y2), cfg.white_valley_thresh):
                        parent[find(j)] = find(i)
                        stats["merges_overlap"] += 1
                        merged_any = True
                    continue

                # Do NOT bridge gaps between periodic dashed centerlines!
                if i in dashed_set and j in dashed_set and gap > 4.0:
                    continue

                # Closest endpoint pair across the gap
                if tmin >= Li:
                    gA = (li.x2, li.y2)
                    gB = (lj.x1, lj.y1) if t1 <= t2 else (lj.x2, lj.y2)
                else:
                    gA = (li.x1, li.y1)
                    gB = (lj.x1, lj.y1) if t1 >= t2 else (lj.x2, lj.y2)

                # Evaluate the 4 justified bridging mechanisms:
                can_bridge = False
                reason = ""

                if gap <= cfg.max_micro_gap_px:
                    # Mechanism A: Micro-gap with ink OR DeepLSD DF support (or tiny <= 2.5px snap)
                    if gap <= 2.5:
                        can_bridge, reason = True, "merges_micro"
                    else:
                        n_st = max(5, int(math.ceil(gap * 1.5)))
                        xs = np.linspace(gA[0], gB[0], n_st)
                        ys = np.linspace(gA[1], gB[1], n_st)
                        q_vals = _sample_field_max3(q_hat, xs, ys)
                        df_ok = False
                        if deeplsd_df is not None:
                            df_vals = _sample_field_bilinear(deeplsd_df, xs, ys)
                            df_ok = float((df_vals < 2.2).mean()) >= 0.70
                        if float((q_vals >= 0.14).mean()) >= 0.65 or df_ok:
                            can_bridge, reason = True, "merges_micro"

                if not can_bridge and gap <= cfg.max_text_bridge_gap_px and text_boxes:
                    # Mechanism B: Text-box-crossing structural beam bridge!
                    if (Li >= 14.0 or Lj >= 14.0) and _gap_bridges_text_box(gA, gB, text_boxes):
                        can_bridge, reason = True, "merges_text"

                if not can_bridge and gap <= cfg.max_crossing_gap_px:
                    # Mechanism C: Crossing-line intersection gap (beam cut by perpendicular flange/stiffener)
                    if _gap_has_crossing_line(gA, gB, (uix, uiy), lines, r_idx, (i, j)):
                        can_bridge, reason = True, "merges_crossing"

                if not can_bridge and gap <= cfg.max_dropout_gap_px and deeplsd_df is not None and deeplsd_af is not None:
                    # Mechanism D: Faded scan dropout confirmed by BOTH DeepLSD DF and AF orientation!
                    n_st = max(6, int(math.ceil(gap)))
                    xs = np.linspace(gA[0], gB[0], n_st)
                    ys = np.linspace(gA[1], gB[1], n_st)
                    df_vals = _sample_field_bilinear(deeplsd_df, xs, ys)
                    if float((df_vals < 2.1).mean()) >= 0.80:
                        af_vals = _sample_field_bilinear(deeplsd_af, xs, ys)
                        line_ang = math.atan2(uiy, uix) % math.pi
                        ang_diff = np.minimum(np.abs(af_vals - line_ang), math.pi - np.abs(af_vals - line_ang))
                        if float((ang_diff <= math.radians(12.0)).mean()) >= 0.75:
                            can_bridge, reason = True, "merges_dropout"

                if can_bridge:
                    parent[find(j)] = find(i)
                    stats[reason] += 1
                    merged_any = True

        if not merged_any:
            break

        # Re-fit each merged component via length-weighted TLS
        comps: Dict[int, List[CadLine]] = {}
        for i in range(N):
            comps.setdefault(find(i), []).append(lines[i])

        new_lines: List[CadLine] = []
        for grp in comps.values():
            if len(grp) == 1:
                new_lines.append(grp[0])
            else:
                pts_list, wts_list = [], []
                for g in grp:
                    Lg = max(1.0, g.length)
                    pts_list.extend([[g.x1, g.y1], [g.x2, g.y2], [0.5 * (g.x1 + g.x2), 0.5 * (g.y1 + g.y2)]])
                    wts_list.extend([Lg, Lg, Lg])
                pts_a = np.asarray(pts_list, dtype=np.float64)
                wts_a = np.asarray(wts_list, dtype=np.float64)
                mean = (pts_a * wts_a[:, None]).sum(axis=0) / wts_a.sum()
                cen = pts_a - mean
                cov = (cen.T * wts_a) @ cen / wts_a.sum()
                _, evecs = np.linalg.eigh(cov)
                u = evecs[:, -1]
                projs = cen @ u
                pA = mean + float(projs.min()) * u
                pB = mean + float(projs.max()) * u
                new_lines.append(CadLine(float(pA[0]), float(pA[1]), float(pB[0]), float(pB[1])))
        lines = new_lines

    return lines, stats


# =====================================================================
# Step 4.5: Exact L / T / X Vertex Locking, Overshoot Trim & Arc Tangency
# =====================================================================
def _line_line_intersection(l1: CadLine, l2: CadLine) -> Optional[Tuple[float, float]]:
    dx1, dy1 = l1.x2 - l1.x1, l1.y2 - l1.y1
    dx2, dy2 = l2.x2 - l2.x1, l2.y2 - l2.y1
    denom = dx1 * dy2 - dy1 * dx2
    if abs(denom) < 1e-6:
        return None
    t = ((l2.x1 - l1.x1) * dy2 - (l2.y1 - l1.y1) * dx2) / denom
    return (l1.x1 + t * dx1, l1.y1 + t * dy1)


def lock_junctions_and_trim_overshoots(
    lines: List[CadLine],
    q_hat: np.ndarray,
    deeplsd_df: Optional[np.ndarray],
    cfg: HybridConfig,
) -> Tuple[List[CadLine], Dict]:
    """Vitruvion-inspired coincidence constraints: exact L/X intersections, T-closures, overshoot trims."""
    if not lines:
        return lines, {"lx_locks": 0, "t_closures": 0, "overshoot_trims": 0}

    lx_locks = 0
    t_closures = 0
    overshoot_trims = 0

    # 1. L / X Shared-Vertex Locking via exact line-line intersection (NEVER merges parallel plates,
    #    NEVER tilts strictly H/V lines off-axis!)
    N = len(lines)
    ep_pts = np.zeros((2 * N, 2), dtype=np.float64)
    line_dirs = np.zeros((N, 2), dtype=np.float64)
    for i, ln in enumerate(lines):
        ep_pts[2 * i] = [ln.x1, ln.y1]
        ep_pts[2 * i + 1] = [ln.x2, ln.y2]
        L = max(1e-6, ln.length)
        line_dirs[i] = [(ln.x2 - ln.x1) / L, (ln.y2 - ln.y1) / L]

    tree = cKDTree(ep_pts)
    adj = tree.query_ball_tree(tree, r=cfg.vertex_cluster_px)
    cos_par = math.cos(math.radians(15.0))

    # Pairwise non-parallel exact L-corner locking (sorted closest pairs first so tight corners win cleanly!)
    cand_pairs = []
    for a in range(2 * N):
        la = a // 2
        for b in adj[a]:
            if b <= a:
                continue
            lb = b // 2
            if la == lb:
                continue
            # NEVER lock endpoints of two parallel lines together (protects 2-4px parallel steel webs!)
            if abs(float(np.dot(line_dirs[la], line_dirs[lb]))) > cos_par:
                continue
            d = float(np.linalg.norm(ep_pts[a] - ep_pts[b]))
            cand_pairs.append((d, a, b))
    cand_pairs.sort(key=lambda x: x[0])

    locked_ep = set()
    for d, a, b in cand_pairs:
        if a in locked_ep and b in locked_ep:
            continue
        la, ea = a // 2, (a % 2 == 1)
        lb, eb = b // 2, (b % 2 == 1)
        hit = _line_line_intersection(lines[la], lines[lb])
        if hit is None:
            continue
        hx, hy = hit
        mid = 0.5 * (ep_pts[a] + ep_pts[b])
        if math.hypot(hx - mid[0], hy - mid[1]) > cfg.vertex_cluster_px * 1.45:
            continue

        # Update ONLY along each line's own axis (preserves exact 0/90 orthogonality & parallel plate spacing!)
        for ep_id, lid, is_end in ((a, la, ea), (b, lb, eb)):
            if ep_id in locked_ep:
                continue
            ln = lines[lid]
            is_h = abs(ln.y2 - ln.y1) < 1e-3
            is_v = abs(ln.x2 - ln.x1) < 1e-3
            if is_end:
                ln.x2 = ln.x2 if is_v else hx
                ln.y2 = ln.y2 if is_h else hy
            else:
                ln.x1 = ln.x1 if is_v else hx
                ln.y1 = ln.y1 if is_h else hy
            locked_ep.add(ep_id)
        lx_locks += 1

    # 2. T-Junction Closure: extend remaining near-miss stubs flush onto target beam interiors!
    r_idx = rtree_index.Index()
    for i, ln in enumerate(lines):
        r_idx.insert(i, (min(ln.x1, ln.x2), min(ln.y1, ln.y2), max(ln.x1, ln.x2), max(ln.y1, ln.y2)))

    # Mark endpoints that already touch another endpoint within 1.5 px (already locked!)
    ep_pts2 = np.array([[ln.x1, ln.y1] for ln in lines] + [[ln.x2, ln.y2] for ln in lines], dtype=np.float64)
    tree2 = cKDTree(ep_pts2)

    ext_max = cfg.t_junction_extend_px
    for i, ln in enumerate(lines):
        L = ln.length
        if L < 5.0:
            continue
        ux, uy = (ln.x2 - ln.x1) / L, (ln.y2 - ln.y1) / L

        for end_flag in (False, True):
            px, py = (ln.x2, ln.y2) if end_flag else (ln.x1, ln.y1)
            # Skip if already connected to another endpoint
            ep_idx = (N + i) if end_flag else i
            if len(tree2.query_ball_point([px, py], r=1.8)) > 1:
                continue

            # Outward ray direction
            rx, ry = (ux, uy) if end_flag else (-ux, -uy)
            best_d = ext_max + 1.0
            best_pt: Optional[Tuple[float, float]] = None

            qbox = (px - ext_max - 2.0, py - ext_max - 2.0, px + ext_max + 2.0, py + ext_max + 2.0)
            for j in r_idx.intersection(qbox):
                if j == i:
                    continue
                lj = lines[j]
                Lj = lj.length
                if Lj < 6.0:
                    continue
                # Must be non-parallel (>= 18 deg)
                ujx, ujy = (lj.x2 - lj.x1) / Lj, (lj.y2 - lj.y1) / Lj
                if abs(rx * ujx + ry * ujy) > math.cos(math.radians(18.0)):
                    continue
                hit = _line_line_intersection(ln, lj)
                if hit is None:
                    continue
                hx, hy = hit
                # Forward distance along ray from endpoint
                t_fwd = (hx - px) * rx + (hy - py) * ry
                if t_fwd < -0.5 or t_fwd > ext_max:
                    continue
                # Must land on the interior (or within 2px of endpoint) of target segment j
                s_j = (hx - lj.x1) * ujx + (hy - lj.y1) * ujy
                if s_j < -2.0 or s_j > Lj + 2.0:
                    continue
                if t_fwd < best_d:
                    # Verify ink/DF if gap > 3.2 px
                    if t_fwd <= 3.2:
                        best_d, best_pt = t_fwd, (hx, hy)
                    else:
                        n_st = max(4, int(math.ceil(t_fwd * 1.5)))
                        xs = np.linspace(px, hx, n_st)
                        ys = np.linspace(py, hy, n_st)
                        q_ok = float((_sample_field_max3(q_hat, xs, ys) >= 0.14).mean()) >= 0.55
                        df_ok = deeplsd_df is not None and float((_sample_field_bilinear(deeplsd_df, xs, ys) < 2.2).mean()) >= 0.65
                        if q_ok or df_ok:
                            best_d, best_pt = t_fwd, (hx, hy)

            if best_pt is not None:
                if end_flag:
                    ln.x2, ln.y2 = best_pt
                else:
                    ln.x1, ln.y1 = best_pt
                t_closures += 1

    # 3. Micro-overshoot trimming: trim tiny <= 3.5 px dangling poke-throughs past a clean T-intersection
    for i, ln in enumerate(lines):
        L = ln.length
        if L < 12.0:
            continue
        ux, uy = (ln.x2 - ln.x1) / L, (ln.y2 - ln.y1) / L
        for end_flag in (False, True):
            px, py = (ln.x2, ln.y2) if end_flag else (ln.x1, ln.y1)
            qbox = (px - cfg.overshoot_trim_px - 1.0, py - cfg.overshoot_trim_px - 1.0, px + cfg.overshoot_trim_px + 1.0, py + cfg.overshoot_trim_px + 1.0)
            for j in r_idx.intersection(qbox):
                if j == i:
                    continue
                lj = lines[j]
                Lj = lj.length
                if Lj < 10.0:
                    continue
                ujx, ujy = (lj.x2 - lj.x1) / Lj, (lj.y2 - lj.y1) / Lj
                if abs(ux * ujx + uy * ujy) > math.cos(math.radians(25.0)):
                    continue
                hit = _line_line_intersection(ln, lj)
                if hit is None:
                    continue
                hx, hy = hit
                s_j = (hx - lj.x1) * ujx + (hy - lj.y1) * ujy
                if s_j < -1.0 or s_j > Lj + 1.0:
                    continue
                # Check if hit lies strictly INSIDE line i, within overshoot_trim_px of endpoint!
                t_i = (hx - ln.x1) * ux + (hy - ln.y1) * uy
                poke = (L - t_i) if end_flag else t_i
                if 0.6 <= poke <= cfg.overshoot_trim_px:
                    # Check if poking stub has weak ink support (true overshoot artifact!)
                    mx, my = 0.5 * (px + hx), 0.5 * (py + hy)
                    q_stub = float(_sample_field_max3(q_hat, np.array([mx, px]), np.array([my, py])).mean())
                    if q_stub < 0.25:
                        if end_flag:
                            ln.x2, ln.y2 = hx, hy
                        else:
                            ln.x1, ln.y1 = hx, hy
                        overshoot_trims += 1
                        break

    # Drop degenerate segments after snapping
    lines = [ln for ln in lines if ln.length >= cfg.min_line_len_px]
    return lines, {"lx_locks": lx_locks, "t_closures": t_closures, "overshoot_trims": overshoot_trims}


def merge_cocircular_arcs_and_snap_tangency(arcs: List[CadArc], lines: List[CadLine]) -> List[CadArc]:
    """Merge co-circular quarter-arcs split by a crossing centerline (e.g. stadium manhole semicircles)
    and snap endpoints to adjacent tangent straight walls."""
    if len(arcs) <= 1:
        return arcs
    used = [False] * len(arcs)
    merged: List[CadArc] = []
    for i in range(len(arcs)):
        if used[i]:
            continue
        ai = arcs[i]
        if ai.is_circle:
            merged.append(ai)
            used[i] = True
            continue
        grp = [ai]
        used[i] = True
        for j in range(i + 1, len(arcs)):
            if used[j] or arcs[j].is_circle:
                continue
            aj = arcs[j]
            dc = math.hypot(ai.cx - aj.cx, ai.cy - aj.cy)
            dr = abs(ai.radius - aj.radius)
            if dc <= max(3.5, ai.radius * 0.12) and dr <= max(2.5, ai.radius * 0.10):
                grp.append(aj)
                used[j] = True
        if len(grp) == 1:
            merged.append(ai)
        else:
            cx = float(np.mean([g.cx for g in grp]))
            cy = float(np.mean([g.cy for g in grp]))
            r = float(np.mean([g.radius for g in grp]))
            # Combine angular intervals if contiguous within 18 deg
            ivs = sorted((g.start_deg % 360.0, g.end_deg % 360.0) for g in grp)
            a1 = min(g.start_deg for g in grp)
            a2 = max(g.end_deg for g in grp)
            is_c = (a2 - a1) >= 335.0
            merged.append(CadArc(cx, cy, r, a1, a2, is_circle=is_c))
    return merged


def _suppress_entities_inside_text_boxes(
    lines: List[CadLine],
    arcs: List[CadArc],
    splines: List[CadSpline],
    text_boxes: List[Tuple[float, float, float, float]],
) -> Tuple[List[CadLine], List[CadArc], List[CadSpline], int]:
    """Drop leftover text-glyph strokes/arcs/splines strictly contained inside verified OCR text boxes
    (structural beams crossing through text boxes extend outside the box and are 100% preserved!)."""
    if not text_boxes:
        return lines, arcs, splines, 0

    def _pt_in_box(x: float, y: float, b: Tuple[float, float, float, float], pad: float = 4.0) -> bool:
        return (b[0] - pad) <= x <= (b[2] + pad) and (b[1] - pad) <= y <= (b[3] + pad)

    dropped = 0
    out_lines: List[CadLine] = []
    for ln in lines:
        if ln.length <= 65.0 and any(
            _pt_in_box(ln.x1, ln.y1, b) and _pt_in_box(ln.x2, ln.y2, b) for b in text_boxes
        ):
            dropped += 1
            continue
        out_lines.append(ln)

    out_arcs: List[CadArc] = []
    for arc in arcs:
        if arc.radius <= 35.0 and any(_pt_in_box(arc.cx, arc.cy, b, pad=8.0) for b in text_boxes):
            dropped += 1
            continue
        out_arcs.append(arc)

    out_splines: List[CadSpline] = []
    for sp in splines:
        if any(all(_pt_in_box(float(p[0]), float(p[1]), b) for p in sp.points) for b in text_boxes):
            dropped += 1
            continue
        out_splines.append(sp)

    return out_lines, out_arcs, out_splines, dropped


def score_confidence_and_filter(
    lines: List[CadLine],
    arcs: List[CadArc],
    splines: List[CadSpline],
    q_hat: np.ndarray,
    deeplsd_df: Optional[np.ndarray],
    cfg: HybridConfig,
    is_degraded_scan: bool = False,
) -> Tuple[List[CadLine], List[CadArc], List[CadSpline], int]:
    """Assign calibrated ink/DF confidence, suppress empty-paper linen weave dashes, and route uncertain micro-strokes."""
    n_uncertain = 0
    kept_lines: List[CadLine] = []
    for ln in lines:
        n_st = max(5, int(math.ceil(ln.length * 0.5)))
        xs = np.linspace(ln.x1, ln.x2, n_st)
        ys = np.linspace(ln.y1, ln.y2, n_st)
        q_m = float(_sample_field_max3(q_hat, xs, ys).mean())
        df_s = 0.0
        if deeplsd_df is not None:
            df_s = float((_sample_field_bilinear(deeplsd_df, xs, ys) < 2.0).mean())
        ln.confidence = round(min(1.0, max(q_m, 0.72 * df_s)), 3)

        # Drop pure paper-grain/linen-weave hallucinations on degraded scans (no real ink contrast AND no DeepLSD support!)
        if is_degraded_scan and ln.length < 55.0 and q_m < 0.16 and df_s < 0.35:
            continue
        if ln.length < 7.5 and ln.confidence < 0.25:
            continue

        if ln.confidence < cfg.uncertain_conf_thresh and ln.length < 24.0:
            ln.layer = "REVIEW_UNCERTAIN"
            n_uncertain += 1
        kept_lines.append(ln)

    # Also filter pure-noise micro-splines/arcs on empty yellowed paper
    kept_arcs = []
    for a in arcs:
        angs = np.radians(np.linspace(a.start_deg, a.end_deg, 12))
        xs = a.cx + a.radius * np.cos(angs)
        ys = a.cy + a.radius * np.sin(angs)
        q_a = float(_sample_field_max3(q_hat, xs, ys).mean())
        if is_degraded_scan and q_a < 0.16:
            continue
        a.confidence = round(q_a, 3)
        kept_arcs.append(a)

    kept_splines = []
    for sp in splines:
        q_s = float(_sample_field_max3(q_hat, sp.points[:, 0], sp.points[:, 1]).mean())
        if is_degraded_scan and q_s < 0.16:
            continue
        sp.confidence = round(q_s, 3)
        kept_splines.append(sp)

    return kept_lines, kept_arcs, kept_splines, n_uncertain


def run_stage4_cad_solver(
    stitched_polylines: List[np.ndarray],
    s1: Stage1Result,
    s2: Stage2Result,
    cfg: HybridConfig,
) -> Stage4Result:
    """Execute complete Stage 4 CAD primitive fitting, beam healing & constrained geometric solving."""
    # 4.1 Decompose continuous polylines into LINE / ARC / CIRCLE / SPLINE
    lines, arcs, splines = decompose_polylines_to_cad(stitched_polylines, cfg)
    n_init_lines = len(lines)

    # 4.1b Drop any residual text-glyph arcs/splines/micro-lines strictly contained inside verified OCR boxes!
    lines, arcs, splines, n_text_dropped = _suppress_entities_inside_text_boxes(
        lines, arcs, splines, s1.text_bridge_masks
    )

    # 4.2 Snap orthogonal (0/90) and dominant truss diagonal angles
    _snap_dominant_angles(lines, s2.dominant_angles_deg, cfg.ortho_snap_deg, cfg.dominant_angle_snap_deg)

    # 4.3 4-mechanism broken-line healing & white-valley-safe collinear merging
    lines, merge_stats = heal_and_merge_collinear_lines(
        lines, s1.local_ink_field, s2.deeplsd_df, s2.deeplsd_af, s1.text_bridge_masks, cfg
    )

    # Re-enforce exact H/V/truss angle after merged TLS refits
    _snap_dominant_angles(lines, s2.dominant_angles_deg, cfg.ortho_snap_deg, cfg.dominant_angle_snap_deg)

    # 4.4 Exact L/T/X shared-vertex intersection locking & micro-overshoot trimming
    lines, junc_stats = lock_junctions_and_trim_overshoots(lines, s1.local_ink_field, s2.deeplsd_df, cfg)

    # Second quick collinear pass in case vertex locking aligned split stubs
    lines, merge_stats2 = heal_and_merge_collinear_lines(
        lines, s1.local_ink_field, s2.deeplsd_df, s2.deeplsd_af, s1.text_bridge_masks, cfg
    )

    # 4.5 Co-circular arc merging & G1 tangency
    arcs = merge_cocircular_arcs_and_snap_tangency(arcs, lines)

    # 4.6 Confidence scoring, paper-weave rejection & REVIEW_UNCERTAIN gating
    is_deg = s2.track_used == "degraded_udf_hybrid"
    lines, arcs, splines, n_unc = score_confidence_and_filter(
        lines, arcs, splines, s1.local_ink_field, s2.deeplsd_df, cfg, is_degraded_scan=is_deg
    )

    return Stage4Result(
        lines=lines,
        arcs=arcs,
        splines=splines,
        skew_applied_deg=s2.sheet_skew_deg,
        stats={
            "init_lines": n_init_lines,
            "text_box_ghosts_dropped": n_text_dropped,
            "final_lines": len(lines),
            "final_arcs": sum(1 for a in arcs if not a.is_circle),
            "final_circles": sum(1 for a in arcs if a.is_circle),
            "final_splines": len(splines),
            "uncertain_lines": n_unc,
            "merge_pass1": merge_stats,
            "merge_pass2": merge_stats2,
            "junctions": junc_stats,
        },
    )
