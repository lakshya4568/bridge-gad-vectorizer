"""Native AutoCAD DXF Ground-Truth Extractor + Procedural RDSO Steel-Truss CAD Tile Generator.

Provides two high-leverage Round-2 training domains alongside BZU Vector PDFs:
  1. Native AutoCAD `.dxf` (converted from real Indian Railways SWR `.dwg` files via `dwg2dxf`):
     Classifies EVERY entity by its TRUE AutoCAD CAD type (`HATCH`, `DIMENSION`, `ARC`, `CIRCLE`,
     `SPLINE`, `SOLID`, `LINE`, `LWPOLYLINE`, `TEXT`, `MTEXT`, `linetype=CENTER/DASHED`) even when
     the draftsman placed everything on layer `'0'`!
  2. Procedural RDSO Open-Web Steel Truss & Plate Girder CAD Generator:
     Synthesizes pixel-exact 512x512 training tiles capturing exact steel-bridge conventions missing
     from RCC box-culvert sheets (2-4 px tight parallel steel web plates, 6-way gussets, semicircular
     manholes, filled triangular arrowheads, bold serif crossing labels, dashed track centerlines,
     ANSI31/earth hatching, and realistic Indian Railways engineering key-value metadata).
"""

from __future__ import annotations

import collections
import math
import os
import random
from typing import Dict, List, Optional, Tuple

import cv2
import ezdxf
import numpy as np
from scipy.ndimage import distance_transform_edt

from gad_hybrid.cad_transformer.dataset_builder import (
    ARROW_KEYS,
    CENTER_KEYS,
    CLS_ARC,
    CLS_ARROW,
    CLS_BG,
    CLS_CENTERLINE,
    CLS_DIMENSION,
    CLS_HATCH,
    CLS_STRUCTURAL,
    CLS_TEXT,
    DIM_KEYS,
    HATCH_KEYS,
    NUM_CLASSES,
    TEXT_KEYS,
    _draw_gaussian,
)


# =====================================================================
# Shared 4-RoSy Frame Field + Multi-Task Tile Canvas Helper
# =====================================================================
class CADGroundTruthCanvas:
    """Draws exact paired clean raster + 8-class semantic + 1-px clean_geo + 4-RoSy orient + keypoints."""

    def __init__(self, H: int, W: int, bg_color: Tuple[int, int, int] = (255, 255, 255)):
        self.H = H
        self.W = W
        self.rgb = np.full((H, W, 3), bg_color, dtype=np.uint8)
        self.cls_masks = [np.zeros((H, W), dtype=np.uint8) for _ in range(NUM_CLASSES)]
        self.clean_geo = np.zeros((H, W), dtype=np.uint8)
        self.ori_c2 = np.zeros((H, W), dtype=np.float32)
        self.ori_s2 = np.zeros((H, W), dtype=np.float32)
        self.ori_c4 = np.zeros((H, W), dtype=np.float32)
        self.ori_s4 = np.zeros((H, W), dtype=np.float32)
        self.ori_cnt = np.zeros((H, W), dtype=np.float32)
        self.node_angles: Dict[Tuple[int, int], List[float]] = collections.defaultdict(list)
        self.node_coords: Dict[Tuple[int, int], List[Tuple[float, float]]] = collections.defaultdict(list)
        self.arrow_centers: List[Tuple[float, float]] = []

    def _accum_seg(self, x1: float, y1: float, x2: float, y2: float, track_nodes: bool) -> None:
        dx, dy = x2 - x1, y2 - y1
        L = math.hypot(dx, dy)
        if L < 1.2:
            return
        ang = math.atan2(dy, dx)
        c2, s2 = math.cos(2.0 * ang), math.sin(2.0 * ang)
        c4, s4 = math.cos(4.0 * ang), math.sin(4.0 * ang)
        p1i, p2i = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
        cv2.line(self.clean_geo, p1i, p2i, 1, thickness=1, lineType=cv2.LINE_8)

        n_samp = max(2, int(math.ceil(L * 1.4)))
        xs = np.clip(np.round(np.linspace(x1, x2, n_samp)).astype(np.int32), 0, self.W - 1)
        ys = np.clip(np.round(np.linspace(y1, y2, n_samp)).astype(np.int32), 0, self.H - 1)
        self.ori_c2[ys, xs] += c2
        self.ori_s2[ys, xs] += s2
        self.ori_c4[ys, xs] += c4
        self.ori_s4[ys, xs] += s4
        self.ori_cnt[ys, xs] += 1.0

        if track_nodes and L >= 4.0:
            for px, py, out_ang in ((x1, y1, ang), (x2, y2, ang + math.pi)):
                key = (int(round(px / 2.5)), int(round(py / 2.5)))
                self.node_angles[key].append(out_ang % (2.0 * math.pi))
                self.node_coords[key].append((px, py))

    def draw_line(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        cls_id: int,
        lw: int = 2,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
        dashed: bool = False,
        dash_pattern: Tuple[float, ...] = (16.0, 5.0, 4.0, 5.0),
    ) -> None:
        is_geo = cls_id in (CLS_STRUCTURAL, CLS_ARC, CLS_CENTERLINE, CLS_DIMENSION)
        track = cls_id in (CLS_STRUCTURAL, CLS_ARC, CLS_DIMENSION)
        mask_lw = max(1, lw) if cls_id != CLS_ARC else max(2, lw)

        if dashed:
            L = math.hypot(x2 - x1, y2 - y1)
            if L < 2.0:
                return
            ux, uy = (x2 - x1) / L, (y2 - y1) / L
            pos, idx = 0.0, 0
            while pos < L:
                step = min(dash_pattern[idx % len(dash_pattern)], L - pos)
                if idx % 2 == 0 and step >= 1.5:
                    ax, ay = x1 + ux * pos, y1 + uy * pos
                    bx, by = x1 + ux * (pos + step), y1 + uy * (pos + step)
                    cv2.line(self.rgb, (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))), ink_col, lw, cv2.LINE_AA)
                    cv2.line(self.cls_masks[cls_id], (int(round(ax)), int(round(ay))), (int(round(bx)), int(round(by))), 1, mask_lw, cv2.LINE_8)
                    if is_geo:
                        self._accum_seg(ax, ay, bx, by, track_nodes=False)
                pos += step
                idx += 1
        else:
            p1i, p2i = (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2)))
            cv2.line(self.rgb, p1i, p2i, ink_col, lw, cv2.LINE_AA)
            cv2.line(self.cls_masks[cls_id], p1i, p2i, 1, mask_lw, cv2.LINE_8)
            if is_geo:
                self._accum_seg(x1, y1, x2, y2, track_nodes=track)

    def draw_polyline(
        self,
        pts: List[Tuple[float, float]],
        cls_id: int,
        closed: bool = False,
        lw: int = 2,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
        dashed: bool = False,
    ) -> None:
        if len(pts) < 2:
            return
        n = len(pts) if closed else len(pts) - 1
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % len(pts)]
            self.draw_line(a[0], a[1], b[0], b[1], cls_id=cls_id, lw=lw, ink_col=ink_col, dashed=dashed)

    def draw_arc(
        self,
        cx: float,
        cy: float,
        r: float,
        a_start_deg: float,
        a_end_deg: float,
        cls_id: int = CLS_ARC,
        lw: int = 2,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
    ) -> None:
        if r < 2.0:
            return
        sweep = a_end_deg - a_start_deg
        if abs(sweep) < 2.0:
            return
        n_st = max(12, min(96, int(abs(sweep) * max(1.0, r / 30.0) / 5.0)))
        angs = np.radians(np.linspace(a_start_deg, a_end_deg, n_st))
        pts = [(cx + r * math.cos(float(a)), cy + r * math.sin(float(a))) for a in angs]
        ipts = np.round(np.array(pts, dtype=np.float32)).astype(np.int32)
        cv2.polylines(self.rgb, [ipts], False, ink_col, lw, cv2.LINE_AA)
        cv2.polylines(self.cls_masks[cls_id], [ipts], False, 1, max(2, lw), cv2.LINE_8)
        for k in range(len(pts) - 1):
            self._accum_seg(pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1], track_nodes=(k == 0 or k == len(pts) - 2))

    def draw_solid_arrow(
        self,
        tip_x: float,
        tip_y: float,
        dir_x: float,
        dir_y: float,
        length: float = 11.0,
        half_w: float = 3.2,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
    ) -> None:
        L = math.hypot(dir_x, dir_y)
        if L < 1e-6:
            return
        ux, uy = dir_x / L, dir_y / L
        nx, ny = -uy, ux
        bx, by = tip_x - ux * length, tip_y - uy * length
        tri = np.array([
            [int(round(tip_x)), int(round(tip_y))],
            [int(round(bx + nx * half_w)), int(round(by + ny * half_w))],
            [int(round(bx - nx * half_w)), int(round(by - ny * half_w))],
        ], dtype=np.int32)
        cv2.fillPoly(self.rgb, [tri], ink_col)
        cv2.fillPoly(self.cls_masks[CLS_ARROW], [tri], 1)
        self.arrow_centers.append((tip_x - ux * 0.35 * length, tip_y - uy * 0.35 * length))

    def draw_arch_tick(
        self,
        cx: float,
        cy: float,
        half_len: float = 5.5,
        lw: int = 2,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
    ) -> None:
        d = half_len * 0.7071
        p1 = (int(round(cx - d)), int(round(cy + d)))
        p2 = (int(round(cx + d)), int(round(cy - d)))
        cv2.line(self.rgb, p1, p2, ink_col, lw, cv2.LINE_AA)
        cv2.line(self.cls_masks[CLS_ARROW], p1, p2, 1, max(2, lw), cv2.LINE_8)
        self.arrow_centers.append((cx, cy))

    def draw_hatch_box(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        spacing: int = 8,
        angle_sign: int = 1,
        cross: bool = False,
        ink_col: Tuple[int, int, int] = (35, 35, 35),
    ) -> None:
        x0, x1 = max(0, min(x0, x1)), min(self.W - 1, max(x0, x1))
        y0, y1 = max(0, min(y0, y1)), min(self.H - 1, max(y0, y1))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return
        w, h = x1 - x0, y1 - y0
        buf = np.zeros((h, w), dtype=np.uint8)
        for d in range(-h, w + h, max(4, spacing)):
            if angle_sign > 0:
                cv2.line(buf, (d, 0), (d - h, h), 1, 1, cv2.LINE_8)
            else:
                cv2.line(buf, (d, 0), (d + h, h), 1, 1, cv2.LINE_8)
            if cross:
                cv2.line(buf, (d, 0), (d + h, h), 1, 1, cv2.LINE_8)
        ys, xs = np.nonzero(buf)
        self.rgb[y0 + ys, x0 + xs] = ink_col
        self.cls_masks[CLS_HATCH][y0 + ys, x0 + xs] = 1

    def draw_text(
        self,
        text: str,
        x: int,
        y: int,
        font: int = cv2.FONT_HERSHEY_COMPLEX,
        scale: float = 0.55,
        thickness: int = 1,
        vertical: bool = False,
        ink_col: Tuple[int, int, int] = (15, 15, 15),
    ) -> None:
        (tw, th), base = cv2.getTextSize(text, font, scale, thickness)
        pw, ph = tw + 10, th + base + 10
        if pw <= 2 or ph <= 2:
            return
        tbuf = np.zeros((ph, pw), dtype=np.uint8)
        cv2.putText(tbuf, text, (4, th + 4), font, scale, 255, thickness, cv2.LINE_AA)
        if vertical:
            tbuf = cv2.rotate(tbuf, cv2.ROTATE_90_COUNTERCLOCKWISE)
        th2, tw2 = tbuf.shape
        x0, y0 = x, y - th2
        sx0, sy0 = max(0, -x0), max(0, -y0)
        dx0, dy0 = max(0, x0), max(0, y0)
        cw = min(tw2 - sx0, self.W - dx0)
        ch = min(th2 - sy0, self.H - dy0)
        if cw <= 0 or ch <= 0:
            return
        sub = tbuf[sy0 : sy0 + ch, sx0 : sx0 + cw]
        alpha = (sub.astype(np.float32) / 255.0)[:, :, None]
        roi = self.rgb[dy0 : dy0 + ch, dx0 : dx0 + cw].astype(np.float32)
        col_arr = np.array(ink_col, dtype=np.float32)[None, None, :]
        self.rgb[dy0 : dy0 + ch, dx0 : dx0 + cw] = np.clip(roi * (1.0 - alpha) + col_arr * alpha, 0, 255).astype(np.uint8)
        self.cls_masks[CLS_TEXT][dy0 : dy0 + ch, dx0 : dx0 + cw][sub > 40] = 1

    def finalize(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sem_mask = np.zeros((self.H, self.W), dtype=np.uint8)
        for c in (CLS_HATCH, CLS_CENTERLINE, CLS_DIMENSION, CLS_STRUCTURAL, CLS_ARC, CLS_ARROW):
            sem_mask[self.cls_masks[c] > 0] = c
        # TEXT overwrites BG & HATCH (and non-structural text-over-dim areas keep clean_geo unbroken!)
        pure_txt = (self.cls_masks[CLS_TEXT] > 0) & ((sem_mask == CLS_BG) | (sem_mask == CLS_HATCH))
        sem_mask[pure_txt] = CLS_TEXT

        # 4-RoSy Frame Field:
        # Ch 0..1 = raw averaged (cos2, sin2) -> stays unit-length along straight lines AND drops -> (0,0) at 90-deg corners!
        # Ch 2..3 = unit-normalized (cos4, sin4) -> stays unit-length on BOTH straight lines AND 90-deg L/T/X corners!
        valid = self.ori_cnt > 0
        c2 = np.zeros_like(self.ori_c2)
        s2 = np.zeros_like(self.ori_s2)
        c4 = np.zeros_like(self.ori_c4)
        s4 = np.zeros_like(self.ori_s4)
        c2[valid] = self.ori_c2[valid] / self.ori_cnt[valid]
        s2[valid] = self.ori_s2[valid] / self.ori_cnt[valid]
        c4[valid] = self.ori_c4[valid] / self.ori_cnt[valid]
        s4[valid] = self.ori_s4[valid] / self.ori_cnt[valid]
        n4 = np.hypot(c4, s4)
        nz4 = n4 > 0.15
        c4[nz4] /= n4[nz4]
        s4[nz4] /= n4[nz4]
        orient = np.stack([c2, s2, c4, s4], axis=0).astype(np.float16)

        kp_maps = np.zeros((3, self.H, self.W), dtype=np.float32)
        for key, angs in self.node_angles.items():
            if len(angs) < 2:
                continue
            angs_s = sorted(angs)
            uniq = [angs_s[0]]
            for a in angs_s[1:]:
                if min(abs(a - uniq[-1]), 2 * math.pi - abs(a - uniq[-1])) > math.radians(18.0):
                    uniq.append(a)
            if len(uniq) >= 2 and min(abs(uniq[-1] - uniq[0]), 2 * math.pi - abs(uniq[-1] - uniq[0])) <= math.radians(18.0):
                uniq.pop()
            if len(uniq) < 2:
                continue
            pts_k = self.node_coords[key]
            cx = float(np.mean([p[0] for p in pts_k]))
            cy = float(np.mean([p[1] for p in pts_k]))
            if len(uniq) == 2:
                diff = min(abs(uniq[1] - uniq[0]), 2 * math.pi - abs(uniq[1] - uniq[0]))
                if abs(diff - math.pi) > math.radians(22.0):
                    _draw_gaussian(kp_maps[0], cx, cy, sigma=2.2)
            else:
                _draw_gaussian(kp_maps[1], cx, cy, sigma=2.4)
        for ax, ay in self.arrow_centers:
            _draw_gaussian(kp_maps[2], ax, ay, sigma=2.6)

        return self.rgb, sem_mask, self.clean_geo, orient, kp_maps


# =====================================================================
# 1. Native AutoCAD DXF Ground-Truth Extractor (For Real SWR `.dwg -> .dxf` Files!)
# =====================================================================
def _dxf_entity_class(ent, parent_type: str = "") -> Tuple[int, bool]:
    """Return `(cls_id, is_dashed)` directly from TRUE AutoCAD DXF entity metadata!"""
    et = ent.dxftype()
    ly = (getattr(ent.dxf, "layer", "") or "").strip().lower()
    lt = (getattr(ent.dxf, "linetype", "") or "").strip().lower()
    is_dashed = any(k in lt for k in ("center", "dash", "hid", "dot", "acad_iso")) or any(k in ly for k in CENTER_KEYS)

    if parent_type == "DIMENSION":
        if et in ("SOLID", "TRACE", "3DFACE"):
            return CLS_ARROW, False
        if et in ("TEXT", "MTEXT"):
            return CLS_TEXT, False
        return CLS_DIMENSION, False

    if et == "HATCH" or any(k in ly for k in HATCH_KEYS):
        return CLS_HATCH, False
    if et in ("TEXT", "MTEXT", "ATTRIB") or (any(k in ly for k in TEXT_KEYS) and "frame" not in ly):
        return CLS_TEXT, False
    if et in ("SOLID", "TRACE"):
        return CLS_ARROW, False
    if et in ("ARC", "CIRCLE", "ELLIPSE", "SPLINE"):
        return CLS_ARC, False
    if any(k in ly for k in DIM_KEYS):
        return CLS_DIMENSION, False
    if is_dashed:
        return CLS_CENTERLINE, True
    if any(k in ly for k in ARROW_KEYS):
        return CLS_ARROW, False
    return CLS_STRUCTURAL, False


def _collect_dxf_primitives(msp, max_entities: int = 80000):
    """Flatten modelspace (exploding DIMENSION & INSERT blocks cleanly) into normalized drawing ops."""
    ops = []
    xs_all, ys_all = [], []

    def visit(ent, parent_type: str = "", depth: int = 0):
        if len(ops) >= max_entities or depth > 3:
            return
        et = ent.dxftype()
        if et == "DIMENSION":
            try:
                for ve in ent.virtual_entities():
                    visit(ve, parent_type="DIMENSION", depth=depth + 1)
            except Exception:
                pass
            return
        if et == "INSERT":
            # Skip decorative third-party clipart blocks (e.g. dwgmodels.com cars/trees) to keep pure bridge CAD!
            ly = (getattr(ent.dxf, "layer", "") or "").lower()
            if "dwgmodels" in ly:
                return
            try:
                for ve in ent.virtual_entities():
                    visit(ve, parent_type=parent_type, depth=depth + 1)
            except Exception:
                pass
            return

        cls_id, is_dashed = _dxf_entity_class(ent, parent_type=parent_type)

        if et == "LINE":
            p1, p2 = ent.dxf.start, ent.dxf.end
            if not (math.isfinite(p1.x) and math.isfinite(p1.y) and math.isfinite(p2.x) and math.isfinite(p2.y)):
                return
            ops.append(("L", cls_id, is_dashed, float(p1.x), float(p1.y), float(p2.x), float(p2.y)))
            xs_all.extend([float(p1.x), float(p2.x)])
            ys_all.extend([float(p1.y), float(p2.y)])
        elif et == "LWPOLYLINE":
            pts = [(float(p[0]), float(p[1])) for p in ent.get_points() if math.isfinite(p[0]) and math.isfinite(p[1])]
            if len(pts) >= 2:
                ops.append(("P", cls_id, is_dashed, pts, bool(ent.closed)))
                xs_all.extend([p[0] for p in pts])
                ys_all.extend([p[1] for p in pts])
        elif et == "POLYLINE":
            try:
                pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in ent.vertices]
                if len(pts) >= 2:
                    ops.append(("P", cls_id, is_dashed, pts, bool(ent.is_closed)))
                    xs_all.extend([p[0] for p in pts])
                    ys_all.extend([p[1] for p in pts])
            except Exception:
                pass
        elif et == "CIRCLE":
            c, r = ent.dxf.center, float(ent.dxf.radius)
            if math.isfinite(c.x) and math.isfinite(c.y) and r > 0:
                ops.append(("A", CLS_ARC, False, float(c.x), float(c.y), r, 0.0, 360.0))
                xs_all.extend([float(c.x) - r, float(c.x) + r])
                ys_all.extend([float(c.y) - r, float(c.y) + r])
        elif et == "ARC":
            c, r = ent.dxf.center, float(ent.dxf.radius)
            a1, a2 = float(ent.dxf.start_angle), float(ent.dxf.end_angle)
            if a2 <= a1:
                a2 += 360.0
            if math.isfinite(c.x) and math.isfinite(c.y) and r > 0:
                ops.append(("A", CLS_ARC, False, float(c.x), float(c.y), r, a1, a2))
                xs_all.extend([float(c.x) - r, float(c.x) + r])
                ys_all.extend([float(c.y) - r, float(c.y) + r])
        elif et == "SPLINE":
            try:
                pts = [(float(p.x), float(p.y)) for p in ent.flattening(1.0)]
                if len(pts) >= 2:
                    ops.append(("P", CLS_ARC, False, pts, False))
                    xs_all.extend([p[0] for p in pts])
                    ys_all.extend([p[1] for p in pts])
            except Exception:
                pass
        elif et in ("SOLID", "TRACE"):
            pts = [
                (float(ent.dxf.vtx0.x), float(ent.dxf.vtx0.y)),
                (float(ent.dxf.vtx1.x), float(ent.dxf.vtx1.y)),
                (float(ent.dxf.vtx2.x), float(ent.dxf.vtx2.y)),
            ]
            ops.append(("S", cls_id, False, pts))
            xs_all.extend([p[0] for p in pts])
            ys_all.extend([p[1] for p in pts])
        elif et == "HATCH":
            try:
                for path in ent.paths:
                    if hasattr(path, "vertices") and len(path.vertices) >= 3:
                        pts = [(float(v[0]), float(v[1])) for v in path.vertices]
                        ops.append(("H", CLS_HATCH, False, pts))
                        xs_all.extend([p[0] for p in pts])
                        ys_all.extend([p[1] for p in pts])
            except Exception:
                pass
        elif et in ("TEXT", "MTEXT"):
            try:
                txt = ent.plain_text().strip() if et == "MTEXT" else (ent.dxf.text or "").strip()
                pos = ent.dxf.insert
                ch_h = float(getattr(ent.dxf, "char_height", 0) or getattr(ent.dxf, "height", 0) or 10.0)
                rot = float(getattr(ent.dxf, "rotation", 0.0) or 0.0)
                if txt and math.isfinite(pos.x) and math.isfinite(pos.y):
                    ops.append(("T", CLS_TEXT, False, txt.splitlines()[0][:48], float(pos.x), float(pos.y), ch_h, rot))
                    xs_all.append(float(pos.x))
                    ys_all.append(float(pos.y))
            except Exception:
                pass

    for e in msp:
        visit(e)
    return ops, xs_all, ys_all


def extract_tiles_from_dxf(
    dxf_path: str,
    out_dir: str,
    sheet_id: str,
    tile_size: int = 512,
    stride: int = 416,
    target_long_side: int = 6200,
    max_tiles_per_sheet: int = 160,
) -> Dict:
    """Render 1 native AutoCAD DXF (from `.dwg`) into exact multi-task 512x512 training tiles."""
    os.makedirs(out_dir, exist_ok=True)
    doc = ezdxf.readfile(dxf_path)
    ops, xs_all, ys_all = _collect_dxf_primitives(doc.modelspace())
    if len(ops) < 50 or len(xs_all) < 20:
        raise RuntimeError(f"DXF {dxf_path} yielded too few primitives ({len(ops)})")

    # Robust 1st..99th percentile bounding box (ignores rogue distant origin points!)
    x0_w, x1_w = float(np.percentile(xs_all, 0.5)), float(np.percentile(xs_all, 99.5))
    y0_w, y1_w = float(np.percentile(ys_all, 0.5)), float(np.percentile(ys_all, 99.5))
    span_x = max(1e-3, x1_w - x0_w)
    span_y = max(1e-3, y1_w - y0_w)
    scale = float(target_long_side) / max(span_x, span_y)
    W = max(640, min(8000, int(math.ceil(span_x * scale)) + 40))
    H = max(640, min(8000, int(math.ceil(span_y * scale)) + 40))

    def to_px(x: float, y: float) -> Tuple[float, float]:
        return (20.0 + (x - x0_w) * scale, 20.0 + (y1_w - y) * scale)

    canvas = CADGroundTruthCanvas(H, W)
    for op in ops:
        kind = op[0]
        if kind == "L":
            _, c, dashed, ax, ay, bx, by = op
            p1, p2 = to_px(ax, ay), to_px(bx, by)
            lw = 2 if c == CLS_STRUCTURAL else 1
            canvas.draw_line(p1[0], p1[1], p2[0], p2[1], cls_id=c, lw=lw, dashed=dashed)
        elif kind == "P":
            _, c, dashed, pts, closed = op
            ppts = [to_px(x, y) for x, y in pts]
            lw = 2 if c in (CLS_STRUCTURAL, CLS_ARC) else 1
            canvas.draw_polyline(ppts, cls_id=c, closed=closed, lw=lw, dashed=dashed)
        elif kind == "A":
            _, c, _, cx, cy, r, a1, a2 = op
            pc = to_px(cx, cy)
            # Flip y flips angle sign: CAD CCW [a1, a2] -> image CW [-a2, -a1]
            canvas.draw_arc(pc[0], pc[1], r * scale, -a2, -a1, cls_id=CLS_ARC, lw=2)
        elif kind == "S":
            _, c, _, pts = op
            ppts = np.round(np.array([to_px(x, y) for x, y in pts], dtype=np.float32)).astype(np.int32)
            bw = int(ppts[:, 0].max() - ppts[:, 0].min())
            bh = int(ppts[:, 1].max() - ppts[:, 1].min())
            if 3 <= max(bw, bh) <= 45:
                cv2.fillPoly(canvas.rgb, [ppts], (15, 15, 15))
                cv2.fillPoly(canvas.cls_masks[CLS_ARROW], [ppts], 1)
                canvas.arrow_centers.append((float(ppts[:, 0].mean()), float(ppts[:, 1].mean())))
        elif kind == "H":
            _, _, _, pts = op
            ppts = np.round(np.array([to_px(x, y) for x, y in pts], dtype=np.float32)).astype(np.int32)
            x_min, y_min = int(ppts[:, 0].min()), int(ppts[:, 1].min())
            x_max, y_max = int(ppts[:, 0].max()), int(ppts[:, 1].max())
            if 10 <= x_max - x_min <= 2200 and 10 <= y_max - y_min <= 2200:
                # Draw true ANSI31 hatch lines clipped to exact DXF HATCH boundary!
                x0c, y0c = max(0, x_min), max(0, y_min)
                x1c, y1c = min(W - 1, x_max), min(H - 1, y_max)
                if x1c > x0c + 4 and y1c > y0c + 4:
                    poly_loc = ppts - np.array([[x0c, y0c]], dtype=np.int32)
                    pm = np.zeros((y1c - y0c + 1, x1c - x0c + 1), dtype=np.uint8)
                    cv2.fillPoly(pm, [poly_loc], 1)
                    hm = np.zeros_like(pm)
                    bh2, bw2 = hm.shape
                    for d in range(-bh2, bw2 + bh2, 7):
                        cv2.line(hm, (d, 0), (d - bh2, bh2), 1, 1, cv2.LINE_8)
                    keep = (pm > 0) & (hm > 0)
                    ys_h, xs_h = np.nonzero(keep)
                    canvas.rgb[y0c + ys_h, x0c + xs_h] = (35, 35, 35)
                    canvas.cls_masks[CLS_HATCH][y0c + ys_h, x0c + xs_h] = 1
        elif kind == "T":
            _, _, _, txt, tx, ty, ch_h, rot = op
            px, py = to_px(tx, ty)
            px_h = max(8.0, min(28.0, ch_h * scale))
            fscale = max(0.32, min(1.15, px_h / 22.0))
            vert = abs((rot % 180.0) - 90.0) < 30.0
            canvas.draw_text(txt, int(round(px)), int(round(py)), scale=fscale, thickness=1, vertical=vert)

    raw_rgb, sem_mask, clean_geo, orient, kp_maps = canvas.finalize()
    if clean_geo.any():
        udf_full = np.clip(distance_transform_edt(clean_geo == 0) / 6.0, 0.0, 1.0).astype(np.float16)
    else:
        udf_full = np.ones((H, W), dtype=np.float16)

    ys = list(range(0, max(1, H - tile_size + 1), stride))
    xs = list(range(0, max(1, W - tile_size + 1), stride))
    if ys[-1] + tile_size < H:
        ys.append(max(0, H - tile_size))
    if xs[-1] + tile_size < W:
        xs.append(max(0, W - tile_size))

    candidates = []
    for y0 in ys:
        for x0 in xs:
            sm = sem_mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
            if sm.shape[0] != tile_size or sm.shape[1] != tile_size:
                continue
            fg_px = int((sm > 0).sum())
            geo_px = int(((sm == CLS_STRUCTURAL) | (sm == CLS_ARC) | (sm == CLS_CENTERLINE) | (sm == CLS_DIMENSION)).sum())
            if fg_px < 400 or geo_px < 180:
                continue
            richness = (
                min(geo_px, 8000)
                + 6.0 * min(int((sm == CLS_ARC).sum()), 1500)
                + 8.0 * min(int((sm == CLS_ARROW).sum()), 1200)
                + 4.0 * min(int((sm == CLS_CENTERLINE).sum()), 2000)
                + 3.0 * min(int((sm == CLS_DIMENSION).sum()), 2500)
                + 1.5 * min(int((sm == CLS_HATCH).sum()), 3000)
            )
            candidates.append((richness, x0, y0))

    candidates.sort(key=lambda t: -t[0])
    chosen = candidates[:max_tiles_per_sheet]

    saved = 0
    cls_pix_totals = np.zeros(NUM_CLASSES, dtype=np.int64)
    for idx, (_, x0, y0) in enumerate(chosen):
        sem_t = sem_mask[y0 : y0 + tile_size, x0 : x0 + tile_size]
        for c in range(NUM_CLASSES):
            cls_pix_totals[c] += int((sem_t == c).sum())
        out_npz = os.path.join(out_dir, f"{sheet_id}_t{idx:03d}_x{x0}_y{y0}.npz")
        np.savez(
            out_npz,
            rgb=raw_rgb[y0 : y0 + tile_size, x0 : x0 + tile_size],
            sem=sem_t,
            geo=clean_geo[y0 : y0 + tile_size, x0 : x0 + tile_size],
            udf=udf_full[y0 : y0 + tile_size, x0 : x0 + tile_size],
            orient=orient[:, y0 : y0 + tile_size, x0 : x0 + tile_size],
            kp=np.clip(np.round(kp_maps[:, y0 : y0 + tile_size, x0 : x0 + tile_size] * 255.0), 0, 255).astype(np.uint8),
        )
        saved += 1

    return {
        "sheet_id": sheet_id,
        "pdf": os.path.basename(dxf_path),
        "sheet_size": [W, H],
        "tiles_saved": saved,
        "class_pixels": cls_pix_totals.tolist(),
    }


# =====================================================================
# 2. Procedural RDSO Open-Web Steel Truss & Parallel-Web CAD Generator!
# =====================================================================
_STEEL_LABELS = [
    "PORTAL GIRDER", "SWAY GIRDER", "KNEE BRACINGS", "CROSS GIRDER", "STRINGER",
    "5280 CRS. OF MAIN GIRDERS", "1676 GAUGE", "FOR 25 K.V.A.C. TRACTION",
    "2 Ls. 75x75x10", "WEB PL. 600x12", "FLG. PL. 450x16", "STIFF. 100x10",
    "RAIL LVL. 346.654", "FORMATION LVL. 345.904", "H.F.L. 342.150",
    "BARREL LENGTH 9275", "EFFECTIVE SPAN 45.7M", "SCALE 1:50",
    "HALF END VIEW", "HALF SECTION", "SECTION A-A", "BRIDGE NO. 812",
]
_DIM_NUMS = ["480", "900", "1065", "1676", "1830", "2400", "3050", "3355", "3810", "4270", "4420", "4725", "5280", "5870", "7315", "305", "65", "150"]


def _generate_one_steel_tile(seed: int, tile_size: int = 512) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate 1 hyper-realistic 512x512 RDSO Steel Truss / Parallel-Web CAD tile + exact 4-RoSy ground truth."""
    rng = random.Random(seed)
    H = W = tile_size
    c = CADGroundTruthCanvas(H, W)
    lw_main = rng.choice([1, 2])
    use_ticks = rng.random() < 0.30
    font_choice = rng.choice([cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX, cv2.FONT_HERSHEY_SIMPLEX])

    mode = rng.choice(["portal_endview", "parallel_webs", "truss_gusset", "manhole_cross"])

    if mode == "portal_endview":
        # Two built-up steel vertical columns with 3-5 parallel web lines spaced 3..8 px apart!
        col_x1 = rng.randint(45, 95)
        col_x2 = rng.randint(370, 440)
        top_y = rng.randint(55, 95)
        bot_y = rng.randint(400, 455)
        # Draw multi-plate built-up columns (2-4 px parallel steel web spacing!)
        for cx in (col_x1, col_x2):
            gap = rng.choice([3, 4, 5, 7])
            offsets = [-2 * gap, -gap, 0, gap, 2 * gap]
            for ox in offsets:
                c.draw_line(cx + ox, top_y, cx + ox, bot_y, CLS_STRUCTURAL, lw=1)
            c.draw_line(cx - 2 * gap - 4, top_y, cx + 2 * gap + 4, top_y, CLS_STRUCTURAL, lw=lw_main)
            c.draw_line(cx - 2 * gap - 4, bot_y, cx + 2 * gap + 4, bot_y, CLS_STRUCTURAL, lw=lw_main)
            # Stepped baseplate + earth hatching
            for st in range(1, 4):
                c.draw_polyline([
                    (cx - 2 * gap - 4 * st, bot_y + 5 * (st - 1)),
                    (cx + 2 * gap + 4 * st, bot_y + 5 * (st - 1)),
                    (cx + 2 * gap + 4 * st, bot_y + 5 * st),
                    (cx - 2 * gap - 4 * st, bot_y + 5 * st),
                ], CLS_STRUCTURAL, closed=True, lw=1)
            c.draw_hatch_box(cx - 28, bot_y + 16, cx + 28, bot_y + 32, spacing=7)
            # Column vertical dashed centerline
            c.draw_line(cx, top_y - 25, cx, bot_y + 35, CLS_CENTERLINE, lw=1, dashed=True)

        # Horizontal portal girder + cross girder with double parallel flanges
        for gy, gh in ((top_y + 12, rng.randint(24, 42)), (bot_y - 52, rng.randint(36, 52))):
            for off in (0, 4, gh - 4, gh):
                c.draw_line(col_x1, gy + off, col_x2, gy + off, CLS_STRUCTURAL, lw=1)
            # Optional ANSI31 hatch in web plate section
            if rng.random() < 0.45:
                c.draw_hatch_box(col_x1 + 20, gy + 6, col_x2 - 20, gy + gh - 6, spacing=9)

        # Diagonal knee bracings (double parallel angle flanges!)
        kb = rng.randint(75, 115)
        for sign, cx in ((1, col_x1 + 14), (-1, col_x2 - 14)):
            for d_off in (0, 5):
                c.draw_line(cx, top_y + 55 + kb + d_off, cx + sign * kb, top_y + 55 + d_off, CLS_STRUCTURAL, lw=1)

        # Central symmetry dashed centerline
        mid_x = (col_x1 + col_x2) // 2
        c.draw_line(mid_x, 18, mid_x, H - 18, CLS_CENTERLINE, lw=1, dashed=True)

        # Semicircular manhole cutout in left column + bolt circles
        mh_y = bot_y - 95
        mh_r = rng.randint(14, 22)
        c.draw_arc(col_x1, mh_y, mh_r, 180.0, 360.0, CLS_ARC, lw=lw_main)
        c.draw_arc(col_x1, mh_y + 34, mh_r, 0.0, 180.0, CLS_ARC, lw=lw_main)
        c.draw_line(col_x1 - mh_r, mh_y, col_x1 - mh_r, mh_y + 34, CLS_STRUCTURAL, lw=lw_main)
        c.draw_line(col_x1 + mh_r, mh_y, col_x1 + mh_r, mh_y + 34, CLS_STRUCTURAL, lw=lw_main)

    elif mode == "parallel_webs":
        # Dense pack of 4..8 tight 2-5 px parallel steel webs + orthogonal stiffeners + crossing dimensions!
        n_groups = rng.randint(2, 3)
        for g in range(n_groups):
            gx = 60 + g * rng.randint(135, 175)
            n_webs = rng.choice([4, 6])  # even count so central dashed centerline runs cleanly down the middle gap!
            sp = rng.choice([3, 4, 5])
            y0, y1 = rng.randint(25, 65), rng.randint(430, 485)
            for k in range(n_webs):
                c.draw_line(gx + k * sp, y0, gx + k * sp, y1, CLS_STRUCTURAL, lw=1)
            # Horizontal diaphragm/stiffener cross-plates
            for sy in range(y0 + 45, y1 - 30, rng.randint(65, 105)):
                c.draw_line(gx - 18, sy, gx + (n_webs - 1) * sp + 18, sy, CLS_STRUCTURAL, lw=lw_main)
                c.draw_line(gx - 18, sy + 5, gx + (n_webs - 1) * sp + 18, sy + 5, CLS_STRUCTURAL, lw=1)
            # Circular bolt/rivet holes
            mid_gx = gx + (n_webs - 1) * sp / 2.0
            for ry in range(y0 + 25, y1 - 25, 52):
                c.draw_arc(mid_gx, ry, rng.randint(6, 10), 0.0, 360.0, CLS_ARC, lw=1)
            c.draw_line(mid_gx, 15, mid_gx, H - 15, CLS_CENTERLINE, lw=1, dashed=True)

    elif mode == "truss_gusset":
        # Multi-way steel truss gusset node (4..6 rays meeting at center + parallel chord plates + bolt holes!)
        gx, gy = rng.randint(180, 330), rng.randint(180, 330)
        # Horizontal chord double flanges
        for dy in (-28, -23, 23, 28):
            c.draw_line(20, gy + dy, W - 20, gy + dy, CLS_STRUCTURAL, lw=1)
        # Vertical post double flanges
        for dx in (-22, -17, 17, 22):
            c.draw_line(gx + dx, 20, gx + dx, H - 20, CLS_STRUCTURAL, lw=1)
        # Two diagonal truss web members meeting at gusset (double parallel bars!)
        for ang_deg in (rng.uniform(32, 55), rng.uniform(125, 148)):
            rad = math.radians(ang_deg)
            ux, uy = math.cos(rad), math.sin(rad)
            nx, ny = -uy, ux
            for off in (-16, -11, 11, 16):
                c.draw_line(gx - 220 * ux + off * nx, gy - 220 * uy + off * ny,
                            gx + 220 * ux + off * nx, gy + 220 * uy + off * ny, CLS_STRUCTURAL, lw=1)
            # Diagonal dashed member centerline!
            c.draw_line(gx - 230 * ux, gy - 230 * uy, gx + 230 * ux, gy + 230 * uy, CLS_CENTERLINE, lw=1, dashed=True)
        # Gusset plate outline + rivet circles + hatched section
        gp = [(gx - 58, gy - 44), (gx + 58, gy - 44), (gx + 72, gy + 44), (gx - 72, gy + 44)]
        c.draw_polyline(gp, CLS_STRUCTURAL, closed=True, lw=lw_main)
        for bx in (-42, -24, 24, 42):
            for by in (-30, 30):
                c.draw_arc(gx + bx, gy + by, 5.5, 0.0, 360.0, CLS_ARC, lw=1)
        c.draw_hatch_box(gx - 14, gy - 14, gx + 14, gy + 14, spacing=6, cross=True)

    else:  # manhole_cross (curved arch/pipe culverts + wing wall arcs + concrete hatch + centerlines)
        cx, cy = rng.randint(180, 330), rng.randint(220, 320)
        r_in = rng.randint(55, 95)
        r_out = r_in + rng.randint(18, 32)
        # Concentric circular culvert/arch rings + concrete hatch between rings
        c.draw_arc(cx, cy, r_in, 180.0, 360.0, CLS_ARC, lw=lw_main)
        c.draw_arc(cx, cy, r_out, 180.0, 360.0, CLS_ARC, lw=lw_main)
        # Full circular pipe / pier opening
        c.draw_arc(rng.randint(80, 140), rng.randint(100, 160), rng.randint(24, 42), 0.0, 360.0, CLS_ARC, lw=lw_main)
        # Vertical abutment walls down from arch springing
        for rx in (-r_out, -r_in, r_in, r_out):
            c.draw_line(cx + rx, cy, cx + rx, min(H - 25, cy + 140), CLS_STRUCTURAL, lw=lw_main)
        c.draw_line(cx - r_out - 45, min(H - 25, cy + 140), cx + r_out + 45, min(H - 25, cy + 140), CLS_STRUCTURAL, lw=lw_main)
        c.draw_hatch_box(cx - r_out + 3, cy + 4, cx - r_in - 3, min(H - 30, cy + 135), spacing=7)
        c.draw_hatch_box(cx + r_in + 3, cy + 4, cx + r_out - 3, min(H - 30, cy + 135), spacing=7)
        # Crossing orthogonal dashed centerlines right through circle center!
        c.draw_line(cx, 25, cx, H - 25, CLS_CENTERLINE, lw=1, dashed=True)
        c.draw_line(25, cy, W - 25, cy, CLS_CENTERLINE, lw=1, dashed=True)

    # Add 2..4 realistic Dimension Bars (horizontal & vertical) with filled SOLID arrowheads OR 45-deg ticks + crossing numbers!
    n_dims = rng.randint(2, 4)
    for _ in range(n_dims):
        if rng.random() < 0.65:
            dy = rng.randint(38, H - 38)
            x1 = rng.randint(30, 140)
            x2 = rng.randint(x1 + 110, W - 30)
            c.draw_line(x1, dy, x2, dy, CLS_DIMENSION, lw=1)
            c.draw_line(x1, dy - 16, x1, dy + 16, CLS_DIMENSION, lw=1)
            c.draw_line(x2, dy - 16, x2, dy + 16, CLS_DIMENSION, lw=1)
            if use_ticks:
                c.draw_arch_tick(x1, dy)
                c.draw_arch_tick(x2, dy)
            else:
                c.draw_solid_arrow(x1, dy, -1.0, 0.0, length=rng.uniform(9, 14), half_w=rng.uniform(2.5, 4.0))
                c.draw_solid_arrow(x2, dy, 1.0, 0.0, length=rng.uniform(9, 14), half_w=rng.uniform(2.5, 4.0))
            num = rng.choice(_DIM_NUMS)
            c.draw_text(num, (x1 + x2) // 2 - 22, dy - 4, font=font_choice, scale=rng.uniform(0.45, 0.68), thickness=rng.choice([1, 2]))
        else:
            dx = rng.randint(38, W - 38)
            y1 = rng.randint(35, 145)
            y2 = rng.randint(y1 + 110, H - 35)
            c.draw_line(dx, y1, dx, y2, CLS_DIMENSION, lw=1)
            c.draw_line(dx - 16, y1, dx + 16, y1, CLS_DIMENSION, lw=1)
            c.draw_line(dx - 16, y2, dx + 16, y2, CLS_DIMENSION, lw=1)
            if use_ticks:
                c.draw_arch_tick(dx, y1)
                c.draw_arch_tick(dx, y2)
            else:
                c.draw_solid_arrow(dx, y1, 0.0, -1.0, length=rng.uniform(9, 14), half_w=rng.uniform(2.5, 4.0))
                c.draw_solid_arrow(dx, y2, 0.0, 1.0, length=rng.uniform(9, 14), half_w=rng.uniform(2.5, 4.0))
            num = rng.choice(_DIM_NUMS)
            c.draw_text(num, dx - 6, (y1 + y2) // 2 + 22, font=font_choice, scale=rng.uniform(0.45, 0.65), thickness=1, vertical=True)

    # Add 2..4 realistic Indian Railways Engineering Callout Labels + Angled Leader Arrows crossing geometry!
    for _ in range(rng.randint(2, 4)):
        lbl = rng.choice(_STEEL_LABELS)
        tx = rng.randint(24, W - 180)
        ty = rng.randint(42, H - 24)
        vert = rng.random() < 0.22
        c.draw_text(lbl, tx, ty, font=font_choice, scale=rng.uniform(0.42, 0.64), thickness=rng.choice([1, 2]), vertical=vert)
        if rng.random() < 0.55:
            # Draw crisp leader shaft + arrowhead pointing from text into geometry
            lx1, ly1 = tx - 6, ty - 6
            lx2 = max(20, min(W - 20, lx1 + rng.randint(-65, 65)))
            ly2 = max(20, min(H - 20, ly1 + rng.randint(-65, 65)))
            c.draw_line(lx1, ly1, lx2, ly2, CLS_DIMENSION, lw=1)
            c.draw_solid_arrow(lx2, ly2, lx2 - lx1, ly2 - ly1, length=10.0, half_w=2.8)

    rgb, sem, geo, orient, kp = c.finalize()
    udf = np.clip(distance_transform_edt(geo == 0) / 6.0, 0.0, 1.0).astype(np.float16) if geo.any() else np.ones((H, W), dtype=np.float16)
    kp_u8 = np.clip(np.round(kp * 255.0), 0, 255).astype(np.uint8)
    return rgb, sem, geo, udf, orient, kp_u8


def generate_synthetic_steel_dataset(
    train_dir: str,
    val_dir: str,
    n_train: int = 700,
    n_val: int = 50,
) -> Dict:
    """Generate clean procedural RDSO Steel-Truss + Tight Parallel-Web tiles directly into train/ & val/."""
    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)
    cls_totals = np.zeros(NUM_CLASSES, dtype=np.int64)

    for i in range(n_train):
        rgb, sem, geo, udf, orient, kp = _generate_one_steel_tile(seed=50000 + i)
        for c_id in range(NUM_CLASSES):
            cls_totals[c_id] += int((sem == c_id).sum())
        np.savez(
            os.path.join(train_dir, f"syn_steel_tr{i:04d}.npz"),
            rgb=rgb, sem=sem, geo=geo, udf=udf, orient=orient, kp=kp,
        )

    for i in range(n_val):
        rgb, sem, geo, udf, orient, kp = _generate_one_steel_tile(seed=90000 + i)
        np.savez(
            os.path.join(val_dir, f"syn_steel_va{i:04d}.npz"),
            rgb=rgb, sem=sem, geo=geo, udf=udf, orient=orient, kp=kp,
        )

    return {
        "n_train": n_train,
        "n_val": n_val,
        "train_class_pixels": cls_totals.tolist(),
    }
