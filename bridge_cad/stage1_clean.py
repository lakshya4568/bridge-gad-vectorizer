"""Stage 1: Ringing-free CAD scan cleaning, OCR text separation, and solid arrowhead extraction.

Key design principles (verified by pixel-level forensics on 17161.pdf):
1. ZERO spatial resampling on the raster (no bicubic deskew, no Lanczos upsampling), so thin
   2-px CAD strokes never blur and 8x8 JPEG DCT Gibbs ringing is never amplified.
2. Physics-grounded hysteresis cleaning: eliminates JPEG ringing halos (I ~ 180-238) strictly
   to 255 (q_hat = 0.0, satisfying DeepV Eq. 45-46 empty_charge = 0) while preserving smooth
   anti-aliased stroke edges connected to genuine dark ink cores (I < core_thresh).
3. Outside-box-verified EasyOCR (0 deg + 90 deg) text separation with protected structural lines
   and 2x line-inpainted Re-OCR for clean CAD MTEXT.
4. Silhouette-optimized solid CAD arrowhead detection (exported as DXF SOLID triangles) that
   erases the filled triangle body while preserving the 2-px shaft centerline and tip witness
   line so DeepV never creates criss-cross line spaghetti inside arrowheads.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import cv2
import numpy as np


def clean_ringing_free(
    img_u8: np.ndarray,
    core_thresh: int = 130,
    edge_thresh: int = 165,
    dark_sat: int = 35,
    min_core_area: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert raw scanned grayscale CAD image to ringing-free clean uint8 and continuous q_hat in [0, 1]."""
    core = (img_u8 < core_thresh).astype(np.uint8)
    nc, lab, st, _ = cv2.connectedComponentsWithStats(core, 8)
    valid_core = np.zeros_like(core)
    for cid in range(1, nc):
        if st[cid, cv2.CC_STAT_AREA] >= min_core_area:
            x, y, bw, bh = st[cid, 0], st[cid, 1], st[cid, 2], st[cid, 3]
            valid_core[y : y + bh, x : x + bw][lab[y : y + bh, x : x + bw] == cid] = 1

    # Preserve anti-aliased stroke shoulders ONLY within 1 px of a valid dark ink core
    core_dil = cv2.dilate(valid_core, np.ones((3, 3), np.uint8))
    ink_mask = (img_u8 < edge_thresh) & (core_dil > 0)

    denom = float(max(1, edge_thresh - dark_sat))
    q_hat = np.where(
        ink_mask,
        np.clip((float(edge_thresh) - img_u8.astype(np.float32)) / denom, 0.0, 1.0),
        0.0,
    ).astype(np.float32)
    clean_u8 = np.clip(np.round((1.0 - q_hat) * 255.0), 0, 255).astype(np.uint8)
    return clean_u8, q_hat


def separate_ocr_text(
    clean_u8: np.ndarray,
    raw_u8: np.ndarray | None = None,
    use_gpu: bool = True,
) -> Tuple[np.ndarray, List[Dict]]:
    """Separate text labels to OCR MTEXT while protecting intersecting structural CAD lines."""
    import easyocr

    H1, W1 = clean_u8.shape
    ocr_src = raw_u8 if raw_u8 is not None else clean_u8
    reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    # Create a line-inpainted version of clean_u8 so vertical/horizontal labels crossed by
    # dimension lines (e.g., "(FOR 25 K.V.A.C. TRACTION)") are never broken during OCR detection!
    ink_pre = (clean_u8 < 250).astype(np.uint8)
    lh_pre = cv2.morphologyEx(ink_pre, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (55, 1)))
    lv_pre = cv2.morphologyEx(ink_pre, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 55)))
    line_mask_pre = cv2.dilate((lh_pre | lv_pre).astype(np.uint8), np.ones((3, 3), np.uint8)) * 255
    clean_inpainted = cv2.inpaint(clean_u8, line_mask_pre, 3, cv2.INPAINT_TELEA)

    def _iou_box(b1, b2) -> float:
        ix0, iy0 = max(b1[0], b2[0]), max(b1[1], b2[1])
        ix1, iy1 = min(b1[2], b2[2]), min(b1[3], b2[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return 0.0
        inter = (ix1 - ix0) * (iy1 - iy0)
        a1 = max(1.0, (b1[2] - b1[0]) * (b1[3] - b1[1]))
        a2 = max(1.0, (b2[2] - b2[0]) * (b2[3] - b2[1]))
        return inter / min(a1, a2)

    def _add_ocr(dest: List[Dict], item: Dict):
        for k, ex in enumerate(dest):
            if _iou_box(ex["bbox"], item["bbox"]) >= 0.45:
                # Merge box union and keep higher-confidence text
                ex["bbox"] = [
                    min(ex["bbox"][0], item["bbox"][0]),
                    min(ex["bbox"][1], item["bbox"][1]),
                    max(ex["bbox"][2], item["bbox"][2]),
                    max(ex["bbox"][3], item["bbox"][3]),
                ]
                if item["conf"] > ex["conf"] + 0.05:
                    ex["text"] = item["text"]
                    ex["conf"] = item["conf"]
                return
        dest.append(item)

    def _valid_ocr_label(txt: str, conf: float, is_inpainted_pass: bool) -> bool:
        alnum = "".join(ch for ch in txt if ch.isalnum())
        if not alnum:
            return False
        if len(alnum) == 1:
            # Single-character OCR hits on CAD drawings are almost always false positives on arrowheads/rails
            return False
        if len(alnum) == 2 and not alnum.isdigit() and alnum.upper() != "CL":
            # Reject 2-char non-numeric noise (e.g. 'Sc' on a railway rail profile)
            return False
        if is_inpainted_pass and len(alnum) <= 3 and conf < 0.72:
            return False
        return True

    # 0-deg horizontal OCR: run strictly on sharp raw_u8 (prevents false positives on railway rails/arrowheads)
    ocr_0: List[Dict] = []
    for box, txt, conf in reader.readtext(ocr_src, detail=1, paragraph=False, width_ths=0.5, text_threshold=0.50):
        t_s = txt.strip()
        if conf < 0.25 or not _valid_ocr_label(t_s, float(conf), is_inpainted_pass=False):
            continue
        pts = np.array(box, dtype=np.float32)
        x0, y0, x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())
        if (x1 - x0) >= (y1 - y0) * 0.85:
            _add_ocr(ocr_0, {"text": t_s, "conf": round(float(conf), 3), "angle": 0, "bbox": [x0, y0, x1, y1]})

    # 90-deg vertical OCR: run on raw_u8 + line-inpainted clean_u8 (catches vertical notes crossed by dim lines)
    ocr_90: List[Dict] = []
    for is_inp, src_img, t_thr in ((False, ocr_src, 0.50), (True, clean_inpainted, 0.40)):
        rot90 = cv2.rotate(src_img, cv2.ROTATE_90_CLOCKWISE)
        for box, txt, conf in reader.readtext(rot90, detail=1, paragraph=False, width_ths=0.65, text_threshold=t_thr):
            t_s = txt.strip()
            if conf < 0.25 or not _valid_ocr_label(t_s, float(conf), is_inpainted_pass=is_inp):
                continue
            pts_r = np.array(box, dtype=np.float32)
            xs = pts_r[:, 1]
            ys = (H1 - 1.0) - pts_r[:, 0]
            x0, y0, x1, y1 = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            if (y1 - y0) >= (x1 - x0) * 1.05:
                _add_ocr(ocr_90, {"text": t_s, "conf": round(float(conf), 3), "angle": 90, "bbox": [x0, y0, x1, y1]})

    ocr_items = list(ocr_0)
    for b90 in ocr_90:
        cx, cy = 0.5 * (b90["bbox"][0] + b90["bbox"][2]), 0.5 * (b90["bbox"][1] + b90["bbox"][3])
        if not any(
            b["bbox"][0] <= cx <= b["bbox"][2]
            and b["bbox"][1] <= cy <= b["bbox"][3]
            and b["conf"] > b90["conf"] + 0.15
            for b in ocr_0
        ):
            ocr_items.append(b90)

    ink_1x = (clean_u8 < 250).astype(np.uint8)
    ocr_mask = np.zeros_like(ink_1x)
    for b in ocr_items:
        bx0, by0, bx1, by1 = [int(round(v)) for v in b["bbox"]]
        ocr_mask[max(0, by0 - 2) : min(H1, by1 + 2), max(0, bx0 - 2) : min(W1, bx1 + 2)] = 1

    # Generic overlapping CL-monogram detector (ZERO hardcoded coordinates!):
    # Finds small isolated symbol clusters (18..55 px) sitting right at the top tip of a long vertical axis line
    v_long = cv2.morphologyEx(ink_1x, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 140)))
    nc_vl, lab_vl, st_vl, _ = cv2.connectedComponentsWithStats(v_long, 8)
    nc_all, lab_all, st_all, _ = cv2.connectedComponentsWithStats(ink_1x, 8)
    for vid in range(1, nc_vl):
        vx, vy_top, vw, vh = int(st_vl[vid, 0]), int(st_vl[vid, 1]), int(st_vl[vid, 2]), int(st_vl[vid, 3])
        if vw > 6 or vh < 140:
            continue
        # Look for a small isolated symbol cluster within 12..65 px directly above (vx, vy_top)
        sx0, sx1 = max(0, vx - 28), min(W1, vx + 28)
        sy0, sy1 = max(0, vy_top - 65), max(0, vy_top - 2)
        if sy1 <= sy0 or sx1 <= sx0:
            continue
        sub_l = lab_all[sy0:sy1, sx0:sx1]
        cids = [int(c) for c in np.unique(sub_l) if c > 0]
        if len(cids) == 1:
            c0 = cids[0]
            cx0, cy0, cbw, cbh, carea = [int(v) for v in st_all[c0]]
            if 14 <= cbw <= 55 and 18 <= cbh <= 60 and 120 <= carea <= 1200:
                if not ocr_mask[cy0 : cy0 + cbh, cx0 : cx0 + cbw].any():
                    ocr_mask[max(0, cy0 - 2) : min(H1, cy0 + cbh + 2), max(0, cx0 - 2) : min(W1, cx0 + cbw + 2)] = 1
                    ocr_items.append({"text": "CL", "conf": 0.95, "angle": 0, "bbox": [float(cx0), float(cy0), float(cx0 + cbw), float(cy0 + cbh)]})

    # Protect long continuous H/V structural lines & thin centerlines (like vertical CL passing through dim text)
    # Close tiny 1-5 px thinning dips along each axis before opening so thin 1-px lines stay 100% protected!
    ink_h_closed = cv2.morphologyEx(ink_1x, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 1)))
    ink_v_closed = cv2.morphologyEx(ink_1x, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 7)))
    long_h = cv2.morphologyEx(ink_h_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (34, 1))) & ink_1x
    long_v = cv2.morphologyEx(ink_v_closed, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 34))) & ink_1x
    protected_core = np.zeros_like(ink_1x)
    for lm in (long_h, long_v):
        nc_l, lab_l, st_l, _ = cv2.connectedComponentsWithStats(lm, 8)
        for cid in range(1, nc_l):
            x0_, y0_, bw, bh = st_l[cid, 0], st_l[cid, 1], st_l[cid, 2], st_l[cid, 3]
            sub = lab_l[y0_ : y0_ + bh, x0_ : x0_ + bw] == cid
            if int((sub & (ocr_mask[y0_ : y0_ + bh, x0_ : x0_ + bw] == 0)).sum()) >= 12:
                protected_core[y0_ : y0_ + bh, x0_ : x0_ + bw][sub] = 1
    protected_lines = cv2.dilate(protected_core, np.ones((3, 3), np.uint8))

    # Remove text connected components without cutting protected structural lines
    num_c, lab_c, stats_c, _ = cv2.connectedComponentsWithStats(ink_1x, connectivity=8)
    text_remove = np.zeros_like(ink_1x)
    for cid in range(1, num_c):
        area = stats_c[cid, cv2.CC_STAT_AREA]
        bw, bh = stats_c[cid, cv2.CC_STAT_WIDTH], stats_c[cid, cv2.CC_STAT_HEIGHT]
        x0_, y0_ = stats_c[cid, cv2.CC_STAT_LEFT], stats_c[cid, cv2.CC_STAT_TOP]
        if area < 4:
            text_remove[y0_ : y0_ + bh, x0_ : x0_ + bw][lab_c[y0_ : y0_ + bh, x0_ : x0_ + bw] == cid] = 1
            continue
        sub = lab_c[y0_ : y0_ + bh, x0_ : x0_ + bw] == cid
        in_ocr = float(ocr_mask[y0_ : y0_ + bh, x0_ : x0_ + bw][sub].mean())
        if in_ocr >= 0.88:
            if not (bh <= 8 and bw >= 60) and not (bw <= 8 and bh >= 60):
                text_remove[y0_ : y0_ + bh, x0_ : x0_ + bw][sub] = 1
        elif in_ocr > 0.01:
            erase_sub = (
                sub
                & (ocr_mask[y0_ : y0_ + bh, x0_ : x0_ + bw] > 0)
                & (protected_lines[y0_ : y0_ + bh, x0_ : x0_ + bw] == 0)
            )
            text_remove[y0_ : y0_ + bh, x0_ : x0_ + bw][erase_sub] = 1

    erase_clean = cv2.dilate(text_remove, np.ones((3, 3), np.uint8)) & (protected_lines == 0)
    geom_u8 = np.where(erase_clean > 0, 255, clean_u8).astype(np.uint8)

    # Remove leftover text flecks & disconnected digit serifs (e.g., '8'/'3' serif inside '1830' box)
    ocr_mask_pad4 = cv2.dilate(ocr_mask, np.ones((9, 9), np.uint8))
    g_bin_tmp = (geom_u8 < 250).astype(np.uint8)
    nc2, lc2, st2, _ = cv2.connectedComponentsWithStats(g_bin_tmp, connectivity=8)
    for cid in range(1, nc2):
        area2 = int(st2[cid, cv2.CC_STAT_AREA])
        x0_, y0_, bw, bh = int(st2[cid, 0]), int(st2[cid, 1]), int(st2[cid, 2]), int(st2[cid, 3])
        if area2 < 75 and max(bw, bh) < 24:
            sub = lc2[y0_ : y0_ + bh, x0_ : x0_ + bw] == cid
            touches_prot = protected_lines[y0_ : y0_ + bh, x0_ : x0_ + bw][sub].any()
            in_pad = ocr_mask_pad4[y0_ : y0_ + bh, x0_ : x0_ + bw][sub].mean()
            if (not touches_prot and in_pad >= 0.5) or (area2 < 16 and ocr_mask[y0_ : y0_ + bh, x0_ : x0_ + bw][sub].any()):
                geom_u8[y0_ : y0_ + bh, x0_ : x0_ + bw][sub] = 255

    # Generic OCR cleanup: keep ONLY universal punctuation/parenthesis hygiene (ZERO drawing-specific word lists!)
    for o in ocr_items:
        bx0, by0, bx1, by1 = [int(round(v)) for v in o["bbox"]]
        pad = 5
        y0c, y1c = max(0, by0 - pad), min(H1, by1 + pad)
        x0c, x1c = max(0, bx0 - pad), min(W1, bx1 + pad)
        crop_raw = ocr_src[y0c:y1c, x0c:x1c].copy()
        crop_inp = crop_raw.copy()
        pmask = protected_core[y0c:y1c, x0c:x1c]
        if pmask.any():
            crop_inp = cv2.inpaint(crop_inp, pmask * 255, 2, cv2.INPAINT_TELEA)
        best_txt, best_conf = o["text"], float(o["conf"])
        for cand_img in (crop_inp, crop_raw):
            c_rot = cv2.rotate(cand_img, cv2.ROTATE_90_CLOCKWISE) if o["angle"] == 90 else cand_img
            up = cv2.resize(c_rot, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
            res = reader.readtext(up, detail=1, paragraph=False)
            if res:
                cand_t = " ".join(r[1].strip() for r in res if r[1].strip())
                avg_c = float(np.mean([r[2] for r in res]))
                if cand_t and (
                    avg_c > best_conf + 0.03
                    or (len(cand_t) > len(best_txt) and len(cand_t) <= len(best_txt) + 4 and avg_c >= max(0.65, best_conf - 0.08))
                ):
                    best_txt, best_conf = cand_t, avg_c
        best_txt = best_txt.strip().strip("'\"`")
        # Strip stray single-digit margin bleed outside matched parentheses "(...)"
        if "(" in best_txt and ")" in best_txt and best_txt.index("(") < best_txt.rindex(")"):
            inner = best_txt[best_txt.index("(") : best_txt.rindex(")") + 1]
            if len(inner) >= 6:
                best_txt = inner
        o["text"] = best_txt
        o["conf"] = round(best_conf, 3)

    return geom_u8, ocr_items


def heal_ocr_nicks_with_gen(
    geom_u8: np.ndarray,
    ocr_items: List[Dict],
    gen_reg_u8: np.ndarray | None,
) -> np.ndarray:
    """Strictly inside erased OCR boxes, heal tiny nicks in structural lines using the verified
    registered Nano Banana structural restoration (ZERO changes outside OCR boxes!)."""
    if gen_reg_u8 is None or not ocr_items:
        return geom_u8
    H, W = geom_u8.shape
    out = geom_u8.copy()
    for o in ocr_items:
        bx0, by0, bx1, by1 = [int(round(v)) for v in o["bbox"]]
        x0, y0 = max(0, bx0 - 4), max(0, by0 - 4)
        x1, y1 = min(W, bx1 + 4), min(H, by1 + 4)
        if x1 <= x0 or y1 <= y0:
            continue
        sub_g = gen_reg_u8[y0:y1, x0:x1]
        sub_o = out[y0:y1, x0:x1]
        # Only restore dark structural ink from gen_reg_u8 where OCR erased a gap inside the box
        heal_mask = (sub_g < 170) & (sub_o > 235)
        if heal_mask.any():
            out[y0:y1, x0:x1][heal_mask] = sub_g[heal_mask]
    return out


def extract_and_erase_solid_arrowheads(
    geom_u8: np.ndarray,
) -> Tuple[List[List[Tuple[float, float]]], np.ndarray]:
    """Extract silhouette-optimized solid CAD arrowheads and erase their filled bodies cleanly.

    Crucially, after erasing each triangle body we restore a crisp 2-px shaft centerline from
    the triangle base midpoint to its tip (and keep perpendicular witness lines at the tip),
    so downstream DeepV line refinement sees clean dimension shafts with zero blob spaghetti.
    """
    H1, W1 = geom_u8.shape
    ink = (geom_u8 < 220).astype(np.uint8)
    edt = cv2.distanceTransform(ink, cv2.DIST_L2, 5)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, k5)
    nc, lab, st, _ = cv2.connectedComponentsWithStats(opened, 8)

    triangles: List[List[Tuple[float, float]]] = []
    geom_no_arrows = geom_u8.copy()

    # Protect long continuous witness lines (perpendicular to arrowhead tips) before erasing blobs
    long_h = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (35, 1)))
    long_v = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 35)))
    witness_mask = cv2.dilate((long_h | long_v).astype(np.uint8), np.ones((3, 3), np.uint8))

    for c in range(1, nc):
        x, y, w, h, area = st[c]
        if area < 160 or area > 600 or max(w, h) > 52:
            continue
        blob = (lab == c).astype(np.uint8)
        if float(edt[blob > 0].max()) < 4.5:
            continue

        pad = 10
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(W1, x + w + pad), min(H1, y + h + pad)
        sub_blob = blob[y0:y1, x0:x1]
        sub_ink = ink[y0:y1, x0:x1]
        ys_b, xs_b = np.where(sub_blob > 0)
        pts_b = np.column_stack([xs_b + x0 + 0.5, ys_b + y0 + 0.5]).astype(np.float64)
        mean = pts_b.mean(axis=0)
        cen = pts_b - mean
        _, evecs = np.linalg.eigh((cen.T @ cen) / len(pts_b))
        u = evecs[:, -1]
        v = np.array([-u[1], u[0]])

        t_b = cen @ u
        s_b = cen @ v
        t_mid = 0.5 * (float(t_b.min()) + float(t_b.max()))
        w_lo = float(np.percentile(np.abs(s_b[t_b < t_mid]), 92)) if np.any(t_b < t_mid) else 0.0
        w_hi = float(np.percentile(np.abs(s_b[t_b >= t_mid]), 92)) if np.any(t_b >= t_mid) else 0.0
        if w_hi > w_lo:
            u, v, t_b, s_b = -u, -v, -t_b, -s_b

        ang = math.degrees(math.atan2(u[1], u[0]))
        for tgt in (0.0, 90.0, -90.0, 180.0, -180.0):
            if abs(ang - tgt) <= 2.5:
                rad = math.radians(tgt)
                u = np.array([math.cos(rad), math.sin(rad)])
                v = np.array([-u[1], u[0]])
                t_b = (pts_b - mean) @ u
                s_b = (pts_b - mean) @ v
                break

        sub_target = (cv2.dilate(sub_blob, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))) & sub_ink) > 0
        sh, sw = sub_target.shape

        t_base = float(np.percentile(t_b, 2)) - 1.5
        t_tip = float(np.percentile(t_b, 98)) + 5.0
        half_w = max(4.2, min(7.5, float(np.percentile(np.abs(s_b), 95)) + 0.8))
        s_cen = float(np.median(s_b))

        def eval_tri(tb: float, tt: float, hw: float, sc: float) -> float:
            p_tip = mean + tt * u + sc * v - np.array([x0 + 0.5, y0 + 0.5])
            p_bl = mean + tb * u + (sc - hw) * v - np.array([x0 + 0.5, y0 + 0.5])
            p_br = mean + tb * u + (sc + hw) * v - np.array([x0 + 0.5, y0 + 0.5])
            mask = np.zeros((sh, sw), dtype=np.uint8)
            pts_i = np.array(
                [
                    [int(round(p_tip[0])), int(round(p_tip[1]))],
                    [int(round(p_bl[0])), int(round(p_bl[1]))],
                    [int(round(p_br[0])), int(round(p_br[1]))],
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts_i], 1)
            m = mask > 0
            inter = int((m & sub_target).sum())
            extra = int((m & (sub_ink == 0)).sum())
            union = int((m | (sub_blob > 0)).sum()) + extra
            return inter / (union + 1e-6)

        best_p = [t_base, t_tip, half_w, s_cen]
        best_s = eval_tri(*best_p)
        for step in (2.0, 1.0, 0.5):
            for idx_p in range(4):
                for delta in (-step, step):
                    cand = list(best_p)
                    cand[idx_p] += delta
                    if cand[1] - cand[0] < 18.0 or cand[1] - cand[0] > 46.0 or cand[2] < 3.5 or cand[2] > 8.5:
                        continue
                    sc_val = eval_tri(*cand)
                    if sc_val > best_s:
                        best_s, best_p = sc_val, cand

        tb, tt, hw, sc = best_p
        p_tip = mean + tt * u + sc * v
        p_bl = mean + tb * u + (sc - hw) * v
        p_br = mean + tb * u + (sc + hw) * v
        p_bm = 0.5 * (p_bl + p_br)

        triangles.append(
            [
                (float(p_tip[0]), float(p_tip[1])),
                (float(p_bl[0]), float(p_bl[1])),
                (float(p_br[0]), float(p_br[1])),
            ]
        )

        # Erase filled triangle body (dilated 1 px) except protected witness lines near the tip
        tri_mask = np.zeros((sh, sw), dtype=np.uint8)
        pts_loc = np.array(
            [
                [int(round(p_tip[0] - x0)), int(round(p_tip[1] - y0))],
                [int(round(p_bl[0] - x0)), int(round(p_bl[1] - y0))],
                [int(round(p_br[0] - x0)), int(round(p_br[1] - y0))],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(tri_mask, [pts_loc], 1)
        tri_mask = cv2.dilate(tri_mask, np.ones((3, 3), np.uint8))

        # Only protect witness lines perpendicular to arrow direction (not the arrow body itself)
        is_horiz = abs(u[0]) > abs(u[1])
        perp_long = (long_v if is_horiz else long_h)[y0:y1, x0:x1]
        perp_prot = cv2.dilate(perp_long.astype(np.uint8), np.ones((3, 3), np.uint8))
        erase_here = (tri_mask > 0) & (perp_prot == 0)
        geom_no_arrows[y0:y1, x0:x1][erase_here] = 255

        # Restore a clean 2-px shaft centerline extending 4 px behind p_bm so leader shafts never break at base!
        p_bm_ext = p_bm - 4.0 * u
        cv2.line(
            geom_no_arrows,
            (int(round(p_bm_ext[0])), int(round(p_bm_ext[1]))),
            (int(round(p_tip[0])), int(round(p_tip[1]))),
            0,
            2,
            cv2.LINE_AA,
        )

    return triangles, geom_no_arrows
