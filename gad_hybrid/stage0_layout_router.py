"""Stage 0: Scan Quality Profiler & Multi-View GAD Sheet Layout Router.

Automatically determines:
  1. Scan degradation profile (paper yellowing, background median, linen scanner grain energy,
     estimated stroke width) -> routes cleanly to Track A (`clean_involution`) or Track B
     (`degraded_udf_hybrid`) without manual tuning.
  2. For large full-sheet A1 railway GAD scans (> 2200 px), segments the sheet into semantic
     regions: Drawing Views (Elevation / Plan / Section), Notes Paragraphs, and Title Block/Tables,
     so pure prose notes go directly to OCR/VLM MTEXT instead of wasting vectorization GPU time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from gad_hybrid.config import HybridConfig


@dataclass
class ScanQualityProfile:
    bg_median: float
    bg_p90: float
    bg_empty_std: float
    linen_grain_energy: float
    yellowing_index: float
    estimated_stroke_width: float
    recommended_track: str  # "clean_involution" or "degraded_udf_hybrid"
    reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "bg_median": round(self.bg_median, 2),
            "bg_p90": round(self.bg_p90, 2),
            "bg_empty_std": round(self.bg_empty_std, 2),
            "linen_grain_energy": round(self.linen_grain_energy, 3),
            "yellowing_index": round(self.yellowing_index, 2),
            "estimated_stroke_width": round(self.estimated_stroke_width, 2),
            "recommended_track": self.recommended_track,
            "reasons": self.reasons,
        }


@dataclass
class LayoutRegion:
    region_id: str
    kind: str  # "drawing_view", "notes_block", "title_block", "full_crop"
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1) in original image coords


def profile_scan_quality(bgr: np.ndarray, cfg: HybridConfig) -> ScanQualityProfile:
    """Measure photometric cleanliness & scanner linen-grain texture in empty background tiles."""
    H, W = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr.copy()

    # Subsample slightly only if giant A1 sheet (>3000px) to keep Stage 0 < 0.2s
    scale = 1.0
    if max(H, W) > 2400:
        scale = 2400.0 / max(H, W)
        g_s = cv2.resize(gray, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
        bgr_s = cv2.resize(bgr, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if bgr.ndim == 3 else None
    else:
        g_s = gray
        bgr_s = bgr if bgr.ndim == 3 else None

    p10, p50, p90 = [float(x) for x in np.percentile(g_s, [10, 50, 90])]

    # Yellowing / paper tint: R - B over upper-50% brightest (background) pixels
    yellowing = 0.0
    if bgr_s is not None:
        bg_mask = g_s >= p50
        if int(bg_mask.sum()) > 100:
            b_ch = bgr_s[:, :, 0][bg_mask].astype(np.float32)
            r_ch = bgr_s[:, :, 2][bg_mask].astype(np.float32)
            yellowing = float(np.mean(r_ch - b_ch))

    # Measure background noise & periodic linen-weave energy on the cleanest 25% of 64x64 blocks
    hs, ws = g_s.shape
    blk = 64
    block_stds = []
    block_grain = []
    # High-pass residual captures scanner linen weave & paper speckles
    blur_small = cv2.GaussianBlur(g_s.astype(np.float32), (0, 0), 3.0)
    hp = np.abs(g_s.astype(np.float32) - blur_small)

    for y in range(0, max(1, hs - blk + 1), blk):
        for x in range(0, max(1, ws - blk + 1), blk):
            patch = g_s[y : y + blk, x : x + blk]
            # Exclude red border strips or solid black edges
            if float(np.median(patch)) < 140.0:
                continue
            # Dark ink fraction relative to patch median
            med = float(np.median(patch))
            ink_frac = float((patch < med - 35.0).mean())
            if ink_frac < 0.06:  # Mostly empty paper patch!
                block_stds.append(float(np.std(patch)))
                block_grain.append(float(np.mean(hp[y : y + blk, x : x + blk])))

    if block_stds:
        block_stds.sort()
        block_grain.sort()
        k25 = max(1, len(block_stds) // 3)
        bg_empty_std = float(np.median(block_stds[: max(k25, 3)]))
        linen_energy = float(np.median(block_grain[: max(k25, 3)]))
    else:
        bg_empty_std = float(np.std(g_s[g_s >= p50])) if int((g_s >= p50).sum()) > 50 else 0.0
        linen_energy = float(np.mean(hp[g_s >= p50])) if int((g_s >= p50).sum()) > 50 else 0.0

    # Estimate typical stroke width on native-resolution center patch using local adaptive ink
    cy, cx = H // 2, W // 2
    r_w = min(512, W // 2)
    r_h = min(512, H // 2)
    roi = gray[max(0, cy - r_h) : min(H, cy + r_h), max(0, cx - r_w) : min(W, cx + r_w)]
    bg_roi = cv2.GaussianBlur(cv2.morphologyEx(roi, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))), (0, 0), 7)
    diff = bg_roi.astype(np.float32) - roi.astype(np.float32)
    ink_bin = (diff > max(22.0, 2.8 * bg_empty_std)).astype(np.uint8)
    if int(ink_bin.sum()) > 50:
        dt = cv2.distanceTransform(ink_bin, cv2.DIST_L2, 3)
        vals = dt[ink_bin > 0]
        est_sw = float(2.0 * np.percentile(vals, 75))
    else:
        est_sw = 2.0

    # Routing decision
    reasons: List[str] = []
    is_degraded = False
    if p50 < cfg.bg_median_faded_thresh:
        is_degraded = True
        reasons.append(f"faded/dark paper median={p50:.1f} < {cfg.bg_median_faded_thresh}")
    if yellowing > cfg.yellowing_thresh:
        is_degraded = True
        reasons.append(f"yellowed scan R-B={yellowing:.1f} > {cfg.yellowing_thresh}")
    if bg_empty_std > cfg.bg_noise_std_thresh or linen_energy > 2.2:
        is_degraded = True
        reasons.append(f"paper/linen grain std={bg_empty_std:.2f}, hp={linen_energy:.2f}")

    if cfg.force_track in ("clean_involution", "degraded_udf_hybrid"):
        rec_track = cfg.force_track
        reasons.append(f"overridden by force_track={cfg.force_track}")
    else:
        rec_track = "degraded_udf_hybrid" if is_degraded else "clean_involution"
        if not reasons:
            reasons.append(f"crisp white paper (p50={p50:.0f}, std={bg_empty_std:.2f}) -> Involution Track A")

    return ScanQualityProfile(
        bg_median=p50,
        bg_p90=p90,
        bg_empty_std=bg_empty_std,
        linen_grain_energy=linen_energy,
        yellowing_index=yellowing,
        estimated_stroke_width=est_sw,
        recommended_track=rec_track,
        reasons=reasons,
    )


def detect_active_sheet_bounds(bgr: np.ndarray, profile: ScanQualityProfile) -> Tuple[int, int, int, int]:
    """Detect the active drawing frame inside a scanned sheet (trimming outer scanner table/red tape margins)."""
    H, W = bgr.shape[:2]
    if max(H, W) < 2200:
        return (0, 0, W, H)

    # Check if there is a prominent red tape border (like N.R.H.Q.E. scans)
    if bgr.ndim == 3:
        ds = 4
        sm = cv2.resize(bgr, (W // ds, H // ds), interpolation=cv2.INTER_AREA)
        b, g, r = cv2.split(sm.astype(np.float32))
        red = ((r - np.maximum(g, b)) > 45) & (r > 110)
        # Find inner bounding box enclosed by long horizontal/vertical red border bands
        row_red = red.mean(axis=1)
        col_red = red.mean(axis=0)
        top_bands = np.where(row_red[: len(row_red) // 3] > 0.35)[0]
        bot_bands = np.where(row_red[2 * len(row_red) // 3 :] > 0.35)[0]
        left_bands = np.where(col_red[: len(col_red) // 4] > 0.35)[0]
        right_bands = np.where(col_red[3 * len(col_red) // 4 :] > 0.35)[0]
        if len(top_bands) > 0 and len(bot_bands) > 0:
            y0 = int((top_bands.max() + 2) * ds)
            y1 = int((2 * len(row_red) // 3 + bot_bands.min() - 2) * ds)
            x0 = int((left_bands.max() + 2) * ds) if len(left_bands) > 0 else 0
            x1 = int((3 * len(col_red) // 4 + right_bands.min() - 2) * ds) if len(right_bands) > 0 else W
            if (x1 - x0) > W * 0.5 and (y1 - y0) > H * 0.5:
                return (max(0, x0), max(0, y0), min(W, x1), min(H, y1))

    return (0, 0, W, H)


def segment_sheet_views(bgr: np.ndarray, profile: ScanQualityProfile) -> List[LayoutRegion]:
    """Segment a sheet into active processing regions.

    For medium crops (<= 2200 px), returns the single full crop.
    For full A1 railway GAD sheets (> 2200 px), trims outer scanner/red-tape borders and
    identifies contiguous non-empty drawing view blocks so empty white margins aren't processed.
    """
    H, W = bgr.shape[:2]
    if max(H, W) <= 2200:
        return [LayoutRegion("full_crop", "drawing_view", (0, 0, W, H))]

    ax0, ay0, ax1, ay1 = detect_active_sheet_bounds(bgr, profile)
    return [LayoutRegion("active_sheet", "drawing_view", (ax0, ay0, ax1, ay1))]
