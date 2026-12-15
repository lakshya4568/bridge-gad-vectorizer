"""Phase 1: Scientific Rigid Registration & RGB Pixel-Diff Fidelity Audit
for Generative Structural CAD Geometry Extraction vs. Ground-Truth 300-DPI Scan.

Measures exact geometric drift (d_M, d_H95, d_H99) globally and across 6 critical CAD zooms,
and produces RGB pixel-diff overlays (Green=exact match, Red=generative-only/shifted, Blue=raw-only)
so we decide with quantitative proof whether the generated image can be vectorized directly
or should serve as a semantic structural-vs-annotation mask anchored to the raw 300-DPI scan.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from bridge_cad.stage1_clean import clean_ringing_free


def _bbox_of_ink(u8: np.ndarray, thresh: int = 200) -> Tuple[int, int, int, int]:
    ys, xs = np.where(u8 < thresh)
    if len(xs) == 0:
        return (0, 0, u8.shape[1] - 1, u8.shape[0] - 1)
    return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def _extract_structural_frame_bbox(u8: np.ndarray, thresh: int = 180) -> Tuple[float, float, float, float]:
    """Locate the outer steel frame bounding box (leftmost/rightmost column outer edges,
    topmost portal/sway cap, bottommost cross-girder/base) using long H/V morphological openings."""
    ink = (u8 < thresh).astype(np.uint8)
    H, W = ink.shape
    min_v = max(40, int(round(H * 0.15)))
    min_h = max(40, int(round(W * 0.15)))
    lv = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_v)))
    lh = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (min_h, 1)))
    ys_v, xs_v = np.where(lv > 0)
    ys_h, xs_h = np.where(lh > 0)
    # Exclude far-right 7315 dimension line on raw scan (which sits isolated far right of column)
    x_cols = np.sort(xs_v)
    if len(x_cols) > 0:
        # Take left column outer edge (0.5 percentile) and right column outer edge:
        # find dense vertical clusters (columns have 2+ flanges within 80 px)
        hist_x = lv.sum(axis=0)
        strong_x = np.where(hist_x > H * 0.25)[0]
        # Cluster x positions within 3% of width
        clusters = []
        for x in strong_x:
            if not clusters or x - clusters[-1][-1] > max(12, int(W * 0.035)):
                clusters.append([int(x)])
            else:
                clusters[-1].append(int(x))
        # Structural main columns have >= 2 vertical flanges (cluster width >= 3% of W or count >= 4)
        col_clusters = [c for c in clusters if (c[-1] - c[0]) >= W * 0.025]
        if len(col_clusters) >= 2:
            x0 = float(col_clusters[0][0])
            x1 = float(col_clusters[-1][-1])
        else:
            x0, x1 = float(xs_v.min()), float(xs_v.max())
    else:
        x0, x1 = 0.0, float(W - 1)

    # Top and bottom horizontal limits inside [x0-5, x1+5]
    in_cols = (xs_h >= x0 - 10) & (xs_h <= x1 + 10)
    if np.any(in_cols):
        y0 = float(ys_h[in_cols].min())
        y1 = float(ys_h[in_cols].max())
    elif len(ys_v) > 0:
        y0, y1 = float(ys_v.min()), float(ys_v.max())
    else:
        y0, y1 = 0.0, float(H - 1)
    return x0, y0, x1, y1


def register_gen_to_raw(raw_clean_u8: np.ndarray, gen_u8: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Register generative clean image onto raw 300-DPI frame via coarse frame box + ECC affine refinement."""
    H_r, W_r = raw_clean_u8.shape
    H_g, W_g = gen_u8.shape

    rx0, ry0, rx1, ry1 = _extract_structural_frame_bbox(raw_clean_u8)
    gx0, gy0, gx1, gy1 = _extract_structural_frame_bbox(gen_u8)
    print(f"  Raw frame bbox: ({rx0:.1f}, {ry0:.1f}) -> ({rx1:.1f}, {ry1:.1f})  size=({rx1-rx0:.1f} x {ry1-ry0:.1f})", flush=True)
    print(f"  Gen frame bbox: ({gx0:.1f}, {gy0:.1f}) -> ({gx1:.1f}, {gy1:.1f})  size=({gx1-gx0:.1f} x {gy1-gy0:.1f})", flush=True)

    sx0 = (rx1 - rx0) / max(1.0, gx1 - gx0)
    sy0 = (ry1 - ry0) / max(1.0, gy1 - gy0)
    tx0 = rx0 - sx0 * gx0
    ty0 = ry0 - sy0 * gy0

    # Build initial affine mapping gen -> raw
    M_init = np.array([[sx0, 0.0, tx0], [0.0, sy0, ty0]], dtype=np.float32)

    # Coarse-to-fine ECC alignment on blurred ink density maps (inverse warp: raw -> gen for cv2.findTransformECC)
    raw_ink = np.clip((255.0 - raw_clean_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    gen_ink = np.clip((255.0 - gen_u8.astype(np.float32)) / 255.0, 0.0, 1.0)

    # First warp gen into raw space using M_init, then refine residual affine warp via ECC!
    gen_coarse = cv2.warpAffine(gen_ink, M_init, (W_r, H_r), flags=cv2.INTER_CUBIC, borderValue=0.0)

    # Multi-scale ECC on Gaussian-smoothed ink (robust to thin 2-px lines!)
    M_res = np.eye(2, 3, dtype=np.float32)
    for scale, sigma, iters in ((0.25, 5.0, 150), (0.5, 3.0, 120), (1.0, 2.0, 80)):
        nw, nh = int(round(W_r * scale)), int(round(H_r * scale))
        r_s = cv2.GaussianBlur(cv2.resize(raw_ink, (nw, nh), interpolation=cv2.INTER_AREA), (0, 0), sigma)
        g_s = cv2.GaussianBlur(cv2.resize(gen_coarse, (nw, nh), interpolation=cv2.INTER_AREA), (0, 0), sigma)
        M_s = M_res.copy()
        M_s[0, 2] *= scale
        M_s[1, 2] *= scale
        try:
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
            cc, M_s = cv2.findTransformECC(r_s, g_s, M_s, cv2.MOTION_AFFINE, criteria)
            M_res = M_s.copy()
            M_res[0, 2] /= scale
            M_res[1, 2] /= scale
            print(f"  ECC scale={scale}: cc={cc:.4f} tx={M_res[0,2]:.2f} ty={M_res[1,2]:.2f}", flush=True)
        except cv2.error as e:
            print(f"  ECC scale={scale} skipped: {e}", flush=True)

    # Compose total affine: M_total = M_res_inv_apply(M_init)
    # Note: findTransformECC(template=raw, input=gen_coarse) finds M_s such that
    # warpAffine(gen_coarse, M_s, WARP_INVERSE_MAP) aligns gen_coarse to raw.
    # Let's invert M_res to standard forward warpAffine matrix:
    M_res_3 = np.vstack([M_res, [0.0, 0.0, 1.0]])
    M_res_fwd = np.linalg.inv(M_res_3)
    M_init_3 = np.vstack([M_init, [0.0, 0.0, 1.0]])
    M_tot_3 = M_res_fwd @ M_init_3
    M_tot = M_tot_3[:2, :].astype(np.float32)

    gen_reg_u8 = cv2.warpAffine(
        gen_u8, M_tot, (W_r, H_r), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )

    sx_eff = float(math.hypot(M_tot[0, 0], M_tot[1, 0]))
    sy_eff = float(math.hypot(M_tot[0, 1], M_tot[1, 1]))
    rot_deg = float(math.degrees(math.atan2(M_tot[1, 0], M_tot[0, 0])))
    aniso_pct = abs(sx_eff - sy_eff) / max(1e-6, 0.5 * (sx_eff + sy_eff)) * 100.0
    reg_info = {
        "sx_eff": round(sx_eff, 4),
        "sy_eff": round(sy_eff, 4),
        "aspect_anisotropy_pct": round(aniso_pct, 3),
        "rot_deg": round(rot_deg, 4),
        "tx": round(float(M_tot[0, 2]), 2),
        "ty": round(float(M_tot[1, 2]), 2),
    }
    return gen_reg_u8, M_tot, reg_info


def compute_region_drift(raw_bin: np.ndarray, gen_bin: np.ndarray, roi: Tuple[int, int, int, int]) -> Dict[str, float]:
    """Compute directional distance from Generative ink -> nearest Raw ink (hallucination/drift)
    and Raw -> nearest Gen (recall/removed annotations)."""
    x0, y0, x1, y1 = roi
    rb = raw_bin[y0:y1, x0:x1]
    gb = gen_bin[y0:y1, x0:x1]
    if not gb.any() or not rb.any():
        return {"gen_to_raw_mean_px": -1.0, "gen_to_raw_p95_px": -1.0, "gen_to_raw_p99_px": -1.0, "overlap_within_2px_pct": 0.0}
    dt_raw = cv2.distanceTransform(1 - rb, cv2.DIST_L2, 5)
    d_g2r = dt_raw[gb > 0]
    return {
        "gen_to_raw_mean_px": round(float(d_g2r.mean()), 3),
        "gen_to_raw_median_px": round(float(np.median(d_g2r)), 3),
        "gen_to_raw_p95_px": round(float(np.percentile(d_g2r, 95)), 2),
        "gen_to_raw_p99_px": round(float(np.percentile(d_g2r, 99)), 2),
        "overlap_within_1px_pct": round(float((d_g2r <= 1.0).mean()) * 100.0, 1),
        "overlap_within_2px_pct": round(float((d_g2r <= 2.0).mean()) * 100.0, 1),
        "overlap_within_4px_pct": round(float((d_g2r <= 4.0).mean()) * 100.0, 1),
    }


def make_rgb_diff(raw_bin: np.ndarray, gen_bin: np.ndarray) -> np.ndarray:
    """RGB diff on dark background:
    Green = exact match (both raw & gen ink within 1 px),
    Red = Generative ink shifted/hallucinated (gen=1, raw=0),
    Blue/Cyan = Raw scan ink absent in Gen (dimensions, text, OR dropped structural flanges!).
    """
    H, W = raw_bin.shape
    raw_d1 = cv2.dilate(raw_bin, np.ones((3, 3), np.uint8))
    gen_d1 = cv2.dilate(gen_bin, np.ones((3, 3), np.uint8))
    out = np.full((H, W, 3), 18, dtype=np.uint8)
    # BGR format for cv2
    both = (gen_bin > 0) & (raw_d1 > 0)
    gen_only = (gen_bin > 0) & (raw_d1 == 0)
    raw_only = (raw_bin > 0) & (gen_d1 == 0)
    out[raw_only] = (240, 140, 40)    # Blue-cyan: raw only (dims/text OR missed flange)
    out[gen_only] = (50, 50, 255)     # Bright Red: generative drift / hallucination
    out[both] = (70, 235, 90)         # Bright Green: exact geometric match!
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_png", required=True)
    ap.add_argument("--gen_img", required=True)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    raw_u8 = cv2.imread(args.raw_png, cv2.IMREAD_GRAYSCALE)
    gen_u8 = cv2.imread(args.gen_img, cv2.IMREAD_GRAYSCALE)
    assert raw_u8 is not None and gen_u8 is not None

    raw_clean_u8, _ = clean_ringing_free(raw_u8, core_thresh=130, edge_thresh=165, dark_sat=35)
    gen_reg_u8, M_tot, reg_info = register_gen_to_raw(raw_clean_u8, gen_u8)
    cv2.imwrite(os.path.join(args.out_dir, "gen_registered_to_raw.png"), gen_reg_u8)

    raw_bin = (raw_clean_u8 < 220).astype(np.uint8)
    gen_bin = (gen_reg_u8 < 210).astype(np.uint8)

    H, W = raw_bin.shape
    rois = {
        "GLOBAL_FRAME": (180, 220, 1700, 2140),
        "Z1_left_rail": (640, 1740, 860, 1900),
        "Z2_manhole_base": (180, 1760, 460, 2140),
        "Z3_ground_hatch": (180, 2030, 460, 2150),
        "Z4_knee_left": (330, 340, 740, 740),
        "Z5_right_rail": (1060, 1740, 1280, 1900),
        "Z6_right_col_foot": (1400, 1740, 1700, 2140),
    }

    report = {"registration": reg_info, "regions": {}}
    for name, roi in rois.items():
        report["regions"][name] = compute_region_drift(raw_bin, gen_bin, roi)

    rgb_diff = make_rgb_diff(raw_bin, gen_bin)
    # Full overview scaled 0.5x
    s = 0.5
    nw, nh = int(round(W * s)), int(round(H * s))
    full_vis = np.hstack([
        cv2.cvtColor(cv2.resize(raw_clean_u8, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR),
        cv2.cvtColor(cv2.resize(gen_reg_u8, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR),
        cv2.resize(rgb_diff, (nw, nh), interpolation=cv2.INTER_AREA),
    ])
    cv2.imwrite(os.path.join(args.out_dir, "phase1_rgb_diff_full.png"), full_vis)

    # 6 Zoomed comparison strips: [Raw] | [Gen Registered] | [RGB Diff]
    zoom_rows = []
    for name in ("Z1_left_rail", "Z5_right_rail", "Z2_manhole_base", "Z3_ground_hatch", "Z4_knee_left", "Z6_right_col_foot"):
        x0, y0, x1, y1 = rois[name]
        ch, cw = y1 - y0, x1 - x0
        tw, th = 420, 300
        sc = min(tw / cw, (th - 28) / ch)
        zw, zh = int(round(cw * sc)), int(round(ch * sc))
        panels = []
        for title, src, is_bgr in (
            (f"RAW 300-DPI: {name}", raw_u8[y0:y1, x0:x1], False),
            ("NANO BANANA REGISTERED", gen_reg_u8[y0:y1, x0:x1], False),
            (f"DIFF (G=ok,R=drift,B=raw) mean={report['regions'][name]['gen_to_raw_mean_px']}px", rgb_diff[y0:y1, x0:x1], True),
        ):
            pan = np.full((th, tw, 3), 24, dtype=np.uint8)
            sub = cv2.resize(src, (zw, zh), interpolation=cv2.INTER_NEAREST)
            if not is_bgr:
                sub = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)
            pan[28 : 28 + zh, 0:zw] = sub
            cv2.putText(pan, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 255), 1, cv2.LINE_AA)
            panels.append(pan)
        zoom_rows.append(np.hstack(panels))
    cv2.imwrite(os.path.join(args.out_dir, "phase1_rgb_diff_zooms.png"), np.vstack(zoom_rows))

    with open(os.path.join(args.out_dir, "phase1_audit_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== PHASE 1 GENERATIVE FIDELITY AUDIT REPORT ===", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
