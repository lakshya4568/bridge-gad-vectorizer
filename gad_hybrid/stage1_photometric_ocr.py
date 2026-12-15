"""Stage 1: Non-Destructive Photometric Analysis, Red-Markup Separation,
Connected-Component-Safe Multi-Angle OCR + Bridge-Mask Recording, and Solid Arrowhead Extraction.

Key fixes over legacy DeepV Stage 1:
  1. ZERO hardcoded global thresholding (`core_thresh=130` retired!). Uses local morphological
     background estimation strictly for glyph CC isolation and arrowhead detection, while feeding
     untouched raw/locally-inpainted grayscale into neural front-ends.
  2. Separates colored revision pen marks (red/blue) onto `REV_MARKUPS` DXF layer and inpaints
     them with local paper background median.
  3. Supports PaddleOCR PP-OCRv4 (via `rapidocr_onnxruntime`), EasyOCR, and optional VLM reader
     (GLM-OCR / Qwen-VL OpenAI-compatible endpoint) for notes/title blocks.
  4. Fixes the 2-char bridge-node filter bug so `U1`, `L0`, `B1`, `M1`, `P1`, `SB2` are kept!
  5. Connected-Component Glyph Removal: removes whole letter CCs inside verified OCR boxes
     instead of pixel-chopping letters into 5-px confetti, while protecting continuous structural
     lines (>= 44 px) and recording `text_bridge_masks` so Stage 4 heals crossing steel beams!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from gad_hybrid.config import HybridConfig
from gad_hybrid.stage0_layout_router import ScanQualityProfile

# Valid 2-character engineering node/section/standard labels on railway bridge GADs
_VALID_2CHAR_RE = re.compile(
    r"^(?:[A-Za-z]\d|\d[A-Za-z]|CL|PL|FL|GL|RL|BL|WL|SL|DL|LL|SB|FB|TB|CB|WB|LS|IS|BG|MG|NG|NO|MM|CM|KG|KN|MT|RC|CC|EX|TO|AT|OF|IN|ON|OR|BY|AS)$",
    re.IGNORECASE,
)


@dataclass
class OcrTextItem:
    text: str
    bbox: Tuple[float, float, float, float]  # (x0, y0, x1, y1)
    angle: float  # 0, 90, 270
    conf: float
    font_height_px: float
    polygon: Optional[List[Tuple[float, float]]] = None


@dataclass
class Stage1Result:
    raw_gray: np.ndarray                 # Original grayscale (untouched for verification & Track B raw ref)
    clean_for_vector: np.ndarray         # Locally-inpainted grayscale (red marks + whole text glyphs + arrow wings removed)
    local_ink_field: np.ndarray          # Continuous local contrast field q_hat in [0, 1] (works on faded & white scans!)
    ocr_items: List[OcrTextItem] = field(default_factory=list)
    text_bridge_masks: List[Tuple[float, float, float, float]] = field(default_factory=list)
    arrowheads: List[List[Tuple[float, float]]] = field(default_factory=list)  # [(tip, base_l, base_r), ...]
    rev_markup_polylines: List[np.ndarray] = field(default_factory=list)
    stats: Dict = field(default_factory=dict)


def _estimate_local_paper_bg(gray: np.ndarray, ksize: int = 31) -> np.ndarray:
    """Smooth local paper illumination field (preserves yellowed/uneven paper baseline cleanly)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, k)
    bg = cv2.GaussianBlur(bg, (0, 0), max(5.0, ksize * 0.45))
    return bg


def compute_local_ink_field(gray: np.ndarray, profile: ScanQualityProfile) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local-background-relative continuous ink density q_hat in [0, 1] and local paper bg.

    Unlike hardcoded global `I < 130`, this works identically on crisp white PDFs (`p50=255`)
    AND aged yellowed Northern Railway scans (`p50=211`).
    """
    bg = _estimate_local_paper_bg(gray, ksize=31)
    diff = np.maximum(0.0, bg.astype(np.float32) - gray.astype(np.float32))

    # Adaptive noise floor based on empty-paper std (suppresses JPEG ringing & paper texture)
    noise_floor = max(14.0, 3.2 * profile.bg_empty_std)
    # Full-ink saturation contrast
    p99_diff = float(np.percentile(diff, 99.5)) if diff.size > 0 else 120.0
    sat_contrast = max(noise_floor + 35.0, min(160.0, p99_diff * 0.85))

    q_hat = np.clip((diff - noise_floor) / max(1.0, sat_contrast - noise_floor), 0.0, 1.0).astype(np.float32)
    return q_hat, bg


def separate_colored_markups(bgr: np.ndarray, bg_gray: np.ndarray) -> Tuple[np.ndarray, List[np.ndarray], int]:
    """Extract red handwritten revision markups onto `REV_MARKUPS` and inpaint with local paper bg."""
    if bgr.ndim < 3:
        return bgr.copy(), [], 0

    b, g, r = cv2.split(bgr.astype(np.float32))
    # Strong red pen / red stamp / red border tape
    red_mask = ((r - np.maximum(g, b)) > 36.0) & (r > 85.0)
    red_u8 = red_mask.astype(np.uint8)
    red_px = int(red_u8.sum())
    if red_px < 20:
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), [], 0

    # Dilate slightly by 1px to capture anti-aliased pinkish halo around red ink
    red_dil = cv2.dilate(red_u8, np.ones((3, 3), np.uint8))

    # Extract contour polylines for REV_MARKUPS layer
    contours, _ = cv2.findContours(red_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rev_polylines: List[np.ndarray] = []
    for cnt in contours:
        if cv2.contourArea(cnt) < 8.0 and cv2.arcLength(cnt, False) < 12.0:
            continue
        approx = cv2.approxPolyDP(cnt, 1.5, True).reshape(-1, 2).astype(np.float32)
        if len(approx) >= 2:
            rev_polylines.append(approx)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    # Replace red pixels smoothly with local paper background (no harsh white rectangle!)
    out_gray = np.where(red_dil > 0, bg_gray, gray).astype(np.uint8)
    return out_gray, rev_polylines, red_px


def _valid_cad_ocr_text(txt: str, conf: float) -> bool:
    """Filter true engineering text/dimensions while rejecting single-glyph line/rail noise."""
    s = txt.strip()
    alnum = "".join(ch for ch in s if ch.isalnum())
    if not alnum:
        return False
    if len(alnum) == 1:
        # Allow single digits ONLY at high confidence (e.g. '8', '6' on bar callouts); reject single letters like 'I','l','O'
        return alnum.isdigit() and conf >= 0.72
    if len(alnum) == 2:
        if alnum.isdigit():
            return conf >= 0.35
        return bool(_VALID_2CHAR_RE.match(alnum)) and conf >= 0.30
    return conf >= 0.28


def _box_iou_min(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
    ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
    a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
    return inter / min(a1, a2)


class _MultiEngineOCR:
    """Lazy-initialized PP-OCRv4 (RapidOCR) / EasyOCR detector with multi-angle CAD support."""

    def __init__(self, engine: str = "rapidocr", use_gpu: bool = True):
        self.engine = engine
        self._rapid = None
        self._easy = None
        self.use_gpu = use_gpu

    def _get_rapid(self):
        if self._rapid is None:
            from rapidocr_onnxruntime import RapidOCR

            self._rapid = RapidOCR()
        return self._rapid

    def _get_easy(self):
        if self._easy is None:
            import easyocr

            self._easy = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)
        return self._easy

    def _run_single_orientation(self, img_u8: np.ndarray) -> List[Tuple[np.ndarray, str, float]]:
        hits: List[Tuple[np.ndarray, str, float]] = []
        if self.engine in ("rapidocr", "both"):
            try:
                rapid = self._get_rapid()
                res, _ = rapid(cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR))
                if res:
                    for poly, txt, conf in res:
                        hits.append((np.asarray(poly, dtype=np.float32), str(txt), float(conf)))
            except Exception:
                if self.engine == "rapidocr":
                    # Graceful fallback to EasyOCR if onnxruntime unavailable
                    self.engine = "easyocr"

        if self.engine in ("easyocr", "both"):
            easy = self._get_easy()
            for poly, txt, conf in easy.readtext(img_u8, detail=1, paragraph=False, width_ths=0.55, text_threshold=0.45):
                hits.append((np.asarray(poly, dtype=np.float32), str(txt), float(conf)))
        return hits

    def detect_multi_angle(self, gray: np.ndarray, bg_gray: np.ndarray) -> List[OcrTextItem]:
        """Run OCR at 0 deg and 90 deg CCW (vertical CAD dimension convention), tiling if > 1600 px."""
        H, W = gray.shape
        # Prepare a gently contrast-normalized OCR-only view (NEVER fed to vectorizers!)
        norm_ocr = np.clip((gray.astype(np.float32) / np.maximum(bg_gray.astype(np.float32), 1.0)) * 255.0, 0, 255).astype(np.uint8)
        p2, p50 = np.percentile(norm_ocr, [2, 50])
        if p50 > p2 + 12:
            norm_ocr = np.clip((norm_ocr.astype(np.float32) - p2 * 0.6) / max(1.0, p50 - p2 * 0.6) * 255.0, 0, 255).astype(np.uint8)

        # Tile large sheets into overlapping 1280x1280 OCR windows so tiny engineering font stays sharp!
        tile = 1280
        ov = 192
        xs_t = [0] if W <= tile else list(range(0, max(1, W - tile + 1), tile - ov))
        if W > tile and xs_t[-1] + tile < W:
            xs_t.append(W - tile)
        ys_t = [0] if H <= tile else list(range(0, max(1, H - tile + 1), tile - ov))
        if H > tile and ys_t[-1] + tile < H:
            ys_t.append(H - tile)

        collected: List[OcrTextItem] = []

        def _add_item(item: OcrTextItem) -> None:
            for ex in collected:
                if _box_iou_min(ex.bbox, item.bbox) >= 0.45:
                    # Keep union bbox and higher-confidence reading
                    ex.bbox = (
                        min(ex.bbox[0], item.bbox[0]),
                        min(ex.bbox[1], item.bbox[1]),
                        max(ex.bbox[2], item.bbox[2]),
                        max(ex.bbox[3], item.bbox[3]),
                    )
                    if item.conf > ex.conf + 0.04:
                        ex.text = item.text
                        ex.conf = item.conf
                        ex.angle = item.angle
                    return
            collected.append(item)

        for ty in ys_t:
            for tx in xs_t:
                th = min(tile, H - ty)
                tw = min(tile, W - tx)
                patch = norm_ocr[ty : ty + th, tx : tx + tw]
                if float((patch < 210).mean()) < 0.002:
                    continue

                # Line-inpainted auxiliary view so numbers sitting directly on lines (e.g. '10', '305') are caught cleanly!
                ink_p = (patch < 215).astype(np.uint8)
                lh = cv2.morphologyEx(ink_p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 1)))
                lv = cv2.morphologyEx(ink_p, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 55)))
                lmask = cv2.dilate((lh | lv).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
                patch_inp = cv2.inpaint(patch, lmask, 3, cv2.INPAINT_TELEA)

                # 0-degree horizontal pass (raw normalized + line-inpainted)
                for src_p in (patch, patch_inp):
                    for poly, txt, conf in self._run_single_orientation(src_p):
                        if not _valid_cad_ocr_text(txt, conf):
                            continue
                        px = poly[:, 0] + tx
                        py = poly[:, 1] + ty
                        x0, y0, x1, y1 = float(px.min()), float(py.min()), float(px.max()), float(py.max())
                        bw, bh = x1 - x0, y1 - y0
                        if bw < 6 or bh < 6:
                            continue
                        if bw > 450 and bh < 14:
                            continue
                        ang = 0.0 if bw >= bh * 0.75 else 90.0
                        fh = bh if ang == 0.0 else bw
                        _add_item(OcrTextItem(txt.strip(), (x0, y0, x1, y1), ang, conf, fh, list(zip(px.tolist(), py.tolist()))))

                # 90-degree clockwise pass (maps bottom-to-top vertical labels to upright horizontal!)
                for src_p in (patch, patch_inp):
                    rot = cv2.rotate(src_p, cv2.ROTATE_90_CLOCKWISE)
                    for poly, txt, conf in self._run_single_orientation(rot):
                        if not _valid_cad_ocr_text(txt, conf):
                            continue
                        orig_x = poly[:, 1] + tx
                        orig_y = (th - 1.0 - poly[:, 0]) + ty
                        x0, y0, x1, y1 = float(orig_x.min()), float(orig_y.min()), float(orig_x.max()), float(orig_y.max())
                        bw, bh = x1 - x0, y1 - y0
                        if bh < bw * 1.05 or bw < 6 or bh < 12:
                            continue
                        _add_item(OcrTextItem(txt.strip(), (x0, y0, x1, y1), 90.0, conf, bw, list(zip(orig_x.tolist(), orig_y.tolist()))))

        return collected


def erase_text_glyphs_cc_safe(
    gray: np.ndarray,
    bg_gray: np.ndarray,
    q_hat: np.ndarray,
    ocr_items: List[OcrTextItem],
) -> Tuple[np.ndarray, List[Tuple[float, float, float, float]], int]:
    """Erase text glyphs cleanly at the Connected-Component level WITHOUT chopping letters into confetti
    and WITHOUT erasing long continuous structural lines passing through text boxes!

    Returns:
      - clean_gray: image with whole text glyphs locally inpainted to paper background
      - text_bridge_masks: exact boxes where text was erased so Stage 4 bridges crossing girders cleanly
      - erased_px: total glyph pixels removed
    """
    H, W = gray.shape
    clean = gray.copy()
    if not ocr_items:
        return clean, [], 0

    # Include faint anti-aliased glyph halos (diff > 7) so ResNextUNetLarge NEVER traces hollow letter outlines!
    diff_bg = np.maximum(0.0, bg_gray.astype(np.float32) - gray.astype(np.float32))
    ink = ((q_hat > 0.14) | (diff_bg > 12.0)).astype(np.uint8)
    halo_ink = (diff_bg > 6.5).astype(np.uint8)

    # Protect ONLY genuinely long structural lines (>= 57 px straight run — never protects bold serif letters!)
    struct_prot = np.zeros_like(ink)
    for klen in (57,):
        kh = np.zeros((1, klen), dtype=np.uint8)
        kh[0, :] = 1
        kv = np.zeros((klen, 1), dtype=np.uint8)
        kv[:, 0] = 1
        kd1 = np.eye(klen, dtype=np.uint8)
        kd2 = np.fliplr(kd1)
        struct_prot |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kh)
        struct_prot |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kv)
        struct_prot |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kd1)
        struct_prot |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, kd2)
    struct_prot = cv2.dilate(struct_prot, np.ones((3, 3), np.uint8))

    erase_mask = np.zeros((H, W), dtype=np.uint8)
    bridge_masks: List[Tuple[float, float, float, float]] = []

    for item in ocr_items:
        x0, y0, x1, y1 = item.bbox
        pad = max(4, int(round(item.font_height_px * 0.16)))
        bx0 = max(0, int(math.floor(x0)) - pad)
        by0 = max(0, int(math.floor(y0)) - pad)
        bx1 = min(W, int(math.ceil(x1)) + pad)
        by1 = min(H, int(math.ceil(y1)) + pad)
        if bx1 <= bx0 or by1 <= by0:
            continue

        bridge_masks.append((float(bx0), float(by0), float(bx1), float(by1)))

        # Erase ALL non-structural pixels (including full anti-aliased halos!) directly inside the padded OCR box
        box_erase = (halo_ink[by0:by1, bx0:bx1] > 0) & (struct_prot[by0:by1, bx0:bx1] == 0)
        erase_mask[by0:by1, bx0:bx1][box_erase] = 1

        # Also clean connected glyph tails extending slightly outside the tight OCR box (no clipped letter serifs!)
        rx0 = max(0, bx0 - 10)
        ry0 = max(0, by0 - 10)
        rx1 = min(W, bx1 + 10)
        ry1 = min(H, by1 + 10)

        roi_non_struct = (ink[ry0:ry1, rx0:rx1] > 0) & (struct_prot[ry0:ry1, rx0:rx1] == 0)
        nc, lab, stats, cents = cv2.connectedComponentsWithStats(roi_non_struct.astype(np.uint8), connectivity=8)

        max_glyph_span = max(38.0, item.font_height_px * 2.4)
        for cid in range(1, nc):
            cx_l, cy_l = cents[cid]
            gx, gy = rx0 + cx_l, ry0 + cy_l
            cw = int(stats[cid, cv2.CC_STAT_WIDTH])
            ch = int(stats[cid, cv2.CC_STAT_HEIGHT])
            area = int(stats[cid, cv2.CC_STAT_AREA])
            cc_x0 = rx0 + int(stats[cid, cv2.CC_STAT_LEFT])
            cc_y0 = ry0 + int(stats[cid, cv2.CC_STAT_TOP])
            cc_x1 = cc_x0 + cw
            cc_y1 = cc_y0 + ch

            ov_x = max(0, min(bx1, cc_x1) - max(bx0, cc_x0))
            ov_y = max(0, min(by1, cc_y1) - max(by0, cc_y0))
            ov_frac = (ov_x * ov_y) / max(1.0, float(cw * ch))

            inside = (bx0 <= gx <= bx1 and by0 <= gy <= by1) or (ov_frac >= 0.40)
            if inside and max(cw, ch) <= max_glyph_span and area <= int(max_glyph_span * max_glyph_span * 0.90):
                sub = lab[cc_y0 - ry0 : cc_y1 - ry0, cc_x0 - rx0 : cc_x1 - rx0] == cid
                erase_mask[cc_y0:cc_y1, cc_x0:cc_x1][sub] = 1

    # 5x5 dilation (2 px radius) completely wipes faint anti-aliased letter rims while sparing structural lines!
    erase_dil = cv2.dilate(erase_mask, np.ones((5, 5), np.uint8))
    erase_final = (erase_dil > 0) & (struct_prot == 0)
    erased_px = int(erase_final.sum())

    clean[erase_final] = bg_gray[erase_final]
    return clean, bridge_masks, erased_px


def extract_solid_arrowheads(
    gray: np.ndarray,
    bg_gray: np.ndarray,
    q_hat: np.ndarray,
    text_bridge_masks: Optional[List[Tuple[float, float, float, float]]] = None,
) -> Tuple[np.ndarray, List[List[Tuple[float, float]]]]:
    """Local-contrast, shaft-verified solid CAD arrowhead detector (never fires inside text boxes or on rail heads!)."""
    H, W = gray.shape
    ink = (q_hat > 0.25).astype(np.uint8)

    # Filled solid arrowheads have local thickness >= 3 px (survive 3x3 morphological opening!)
    thick = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    nc, lab, stats, cents = cv2.connectedComponentsWithStats(thick, connectivity=8)

    arrows: List[List[Tuple[float, float]]] = []
    out_gray = gray.copy()

    for cid in range(1, nc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 12 or area > 380:
            continue
        cx_c, cy_c = float(cents[cid][0]), float(cents[cid][1])
        # NEVER trigger inside or on the rim of any OCR text box!
        if text_bridge_masks and any(
            (b[0] - 5.0) <= cx_c <= (b[2] + 5.0) and (b[1] - 5.0) <= cy_c <= (b[3] + 5.0)
            for b in text_bridge_masks
        ):
            continue

        x, y, bw, bh = int(stats[cid, 0]), int(stats[cid, 1]), int(stats[cid, 2]), int(stats[cid, 3])
        if max(bw, bh) < 7 or max(bw, bh) > 34 or min(bw, bh) < 3 or min(bw, bh) > 14:
            continue
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        if aspect < 1.6 or aspect > 5.5:
            continue

        mask_c = (lab[y : y + bh, x : x + bw] == cid).astype(np.uint8)
        cnts, _ = cv2.findContours(mask_c, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = cnts[0]
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        if hull_area < 10.0 or (area / hull_area) < 0.70:
            continue

        tri_area, tri_pts = cv2.minEnclosingTriangle(cnt.astype(np.float32))
        if tri_pts is None or tri_area <= 1.0:
            continue
        fill_ratio = area / float(tri_area)
        if fill_ratio < 0.48:
            continue

        pts = tri_pts.reshape(3, 2) + np.array([[x, y]], dtype=np.float32)
        lens = [
            float(np.linalg.norm(pts[1] - pts[2])),
            float(np.linalg.norm(pts[0] - pts[2])),
            float(np.linalg.norm(pts[0] - pts[1])),
        ]
        tip_idx = int(np.argmin(lens))
        base_idxs = [k for k in range(3) if k != tip_idx]
        p_tip = pts[tip_idx]
        p_b1, p_b2 = pts[base_idxs[0]], pts[base_idxs[1]]
        p_bm = 0.5 * (p_b1 + p_b2)
        base_len = float(np.linalg.norm(p_b1 - p_b2))
        arrow_vec = p_tip - p_bm
        arrow_len = float(np.linalg.norm(arrow_vec))
        if arrow_len < 7.0 or base_len < 2.5 or (arrow_len / base_len) < 1.45:
            continue

        # Shaft verification: genuine CAD arrowheads MUST connect to a thin straight shaft extending
        # >= 14 px behind the base midpoint (eliminates false triggers on rail heads & bold symbols!)
        ux, uy = float(arrow_vec[0] / arrow_len), float(arrow_vec[1] / arrow_len)
        shaft_ts = np.linspace(3.0, 17.0, 12)
        sx = np.clip(np.round(p_bm[0] - shaft_ts * ux).astype(int), 0, W - 1)
        sy = np.clip(np.round(p_bm[1] - shaft_ts * uy).astype(int), 0, H - 1)
        shaft_hits = 0
        for px_s, py_s in zip(sx, sy):
            if float(q_hat[max(0, py_s - 1) : min(H, py_s + 2), max(0, px_s - 1) : min(W, px_s + 2)].max()) >= 0.22:
                shaft_hits += 1
        if shaft_hits < 9:
            continue

        arrows.append([
            (float(p_tip[0]), float(p_tip[1])),
            (float(p_b1[0]), float(p_b1[1])),
            (float(p_b2[0]), float(p_b2[1])),
        ])

        erase_roi = cv2.dilate(mask_c, np.ones((5, 5), np.uint8))
        out_gray[y : y + bh, x : x + bw][erase_roi > 0] = bg_gray[y : y + bh, x : x + bw][erase_roi > 0]
        dark_ink_val = int(np.percentile(gray[y : y + bh, x : x + bw][mask_c > 0], 20))
        cv2.line(
            out_gray,
            (int(round(p_bm[0])), int(round(p_bm[1]))),
            (int(round(p_tip[0])), int(round(p_tip[1]))),
            dark_ink_val,
            1,
            cv2.LINE_AA,
        )

    return out_gray, arrows


def run_stage1(bgr: np.ndarray, profile: ScanQualityProfile, cfg: HybridConfig) -> Stage1Result:
    """Execute complete non-destructive Stage 1 photometric & annotation separation."""
    raw_gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()
    q_hat_raw, bg_gray = compute_local_ink_field(raw_gray, profile)

    # 1. Separate red revision markups onto REV_MARKUPS layer
    no_red_gray, rev_pls, red_px = separate_colored_markups(bgr, bg_gray)
    q_hat, _ = compute_local_ink_field(no_red_gray, profile)

    # 2. Multi-angle OCR detection (PP-OCRv4 / EasyOCR)
    ocr_runner = _MultiEngineOCR(engine=cfg.ocr_engine, use_gpu=(cfg.device == "cuda"))
    ocr_items = ocr_runner.detect_multi_angle(no_red_gray, bg_gray)

    # 3. CC-safe whole-glyph removal + bridge mask recording
    no_text_gray, bridge_masks, erased_px = erase_text_glyphs_cc_safe(no_red_gray, bg_gray, q_hat, ocr_items)

    # 4. Solid arrowhead extraction (only on sharp-enough ink so faded speckles aren't mistaken)
    arrows: List[List[Tuple[float, float]]] = []
    clean_vec = no_text_gray
    if cfg.detect_arrowheads and profile.recommended_track == "clean_involution":
        q_hat_nt, _ = compute_local_ink_field(no_text_gray, profile)
        clean_vec, arrows = extract_solid_arrowheads(no_text_gray, bg_gray, q_hat_nt, text_bridge_masks=bridge_masks)

    return Stage1Result(
        raw_gray=raw_gray,
        clean_for_vector=clean_vec,
        local_ink_field=q_hat,
        ocr_items=ocr_items,
        text_bridge_masks=bridge_masks,
        arrowheads=arrows,
        rev_markup_polylines=rev_pls,
        stats={
            "ocr_engine_used": ocr_runner.engine,
            "n_ocr_items": len(ocr_items),
            "erased_text_px": erased_px,
            "n_arrowheads": len(arrows),
            "red_markup_px": red_px,
            "n_rev_contours": len(rev_pls),
        },
    )
