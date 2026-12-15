"""Fast Stage 3b + Stage 4 + Stage 5 runner using cached Stage 1-3 DeepV GPU physics output.

Allows rapid (<5s) iteration on curves (Circular ARCs + Quadratic Bezier SPLINEs),
CAD graph merging, shared-vertex junctions, and 0-width hairline QC verification
without re-running the 8-minute GPU analytical physics pass.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from bridge_cad.stage1_clean import (
    clean_ringing_free,
    extract_and_erase_solid_arrowheads,
    separate_ocr_text,
)
from bridge_cad.stage3b_curves import (
    extract_circular_arcs_and_rail_curves,
    snap_arcs_g1_tangent_to_walls,
)
from bridge_cad.stage4_cad_graph import (
    absorb_corridor_lint_fragments,
    measure_vector_skew_deg,
    merge_collinear_graph,
    orthogonalize_all_ink_verified,
    refine_centerlines_subpixel_bilinear,
    remove_exact_collinear_duplicates,
    rotate_lines_2d,
    rotate_points_2d,
    snap_cad_junctions_shared_vertex,
    split_or_reject_white_gap_chords,
)
from bridge_cad.stage5_export_qc import (
    compute_cad_and_paper_metrics,
    export_cad_dxf,
    render_hairline_qc_grids,
)


def rotate_arcs_2d(arcs: np.ndarray, angle_deg: float, center_xy):
    if len(arcs) == 0:
        return arcs.copy()
    out = arcs.copy().astype(np.float32)
    rad = math.radians(angle_deg)
    centers = rotate_points_2d(out[:, :2], angle_deg, center_xy)
    out[:, :2] = centers
    out[:, 3] += rad
    out[:, 4] += rad
    return out


def rotate_qbeziers_2d(qbs: np.ndarray, angle_deg: float, center_xy):
    if len(qbs) == 0:
        return qbs.copy()
    out = qbs.copy().astype(np.float32)
    out[:, 0:2] = rotate_points_2d(out[:, 0:2], angle_deg, center_xy)
    out[:, 2:4] = rotate_points_2d(out[:, 2:4], angle_deg, center_xy)
    out[:, 4:6] = rotate_points_2d(out[:, 4:6], angle_deg, center_xy)
    return out


def main():
    t0 = time.time()
    out_dir = "/content/DeepV/outputs_v5"
    raw_u8 = cv2.imread("/content/DeepV/outputs/17161_half_end_view_native.png", cv2.IMREAD_GRAYSCALE)
    geom_u8 = cv2.imread(os.path.join(out_dir, "17161_v5_geom_with_arrows.png"), cv2.IMREAD_GRAYSCALE)
    geom_no_arrows_u8 = cv2.imread(os.path.join(out_dir, "17161_v5_geom_no_arrows.png"), cv2.IMREAD_GRAYSCALE)
    raw_refined_lines = np.load(os.path.join(out_dir, "17161_v5_raw_refined_lines.npy"))
    H, W = raw_u8.shape
    center_xy = (W * 0.5, H * 0.5)
    q_hat_geom = np.clip((255.0 - geom_no_arrows_u8.astype(np.float32)) / 255.0, 0.0, 1.0)

    # Re-extract cached arrows & OCR (or load OCR JSON if present)
    arrows_raw, _ = extract_and_erase_solid_arrowheads(geom_u8)
    ocr_json_path = os.path.join(out_dir, "17161_v5_ocr.json")
    if os.path.exists(ocr_json_path):
        ocr_items = json.load(open(ocr_json_path))
    else:
        clean_u8 = cv2.imread(os.path.join(out_dir, "17161_v5_clean_rf.png"), cv2.IMREAD_GRAYSCALE)
        _, ocr_items = separate_ocr_text(clean_u8, raw_u8=raw_u8, use_gpu=True)
        json.dump(ocr_items, open(ocr_json_path, "w"), indent=2)

    # Stage 4a: Paper Fig. 13 collinear graph merging in native sharp space
    m1 = merge_collinear_graph(raw_refined_lines, q_hat_geom, max_angle_deg=2.4, max_perp=1.50, max_gap=4.0)
    m1 = remove_exact_collinear_duplicates(m1, perp_tol=1.35, ang_tol_deg=3.0)
    m1, n_lint1 = absorb_corridor_lint_fragments(m1, max_short_len=16.0, corridor_r=2.15)
    m1, n_split1 = split_or_reject_white_gap_chords(m1, q_hat_geom, max_white_run_px=5.5)
    m1 = refine_centerlines_subpixel_bilinear(m1, q_hat_geom, min_len=20.0, max_shift=1.2)
    m2 = merge_collinear_graph(m1, q_hat_geom, max_angle_deg=1.8, max_perp=1.45, max_gap=4.5)
    m2 = remove_exact_collinear_duplicates(m2, perp_tol=1.35, ang_tol_deg=2.5)
    m2, n_lint2 = absorb_corridor_lint_fragments(m2, max_short_len=16.0, corridor_r=2.15)
    print(f"[Stage 4a] Merged {len(raw_refined_lines)} -> {len(m2)} lines (absorbed {n_lint1+n_lint2} corridor lint flecks, split/fixed {n_split1} white-gap chords)")

    # Stage 3b: Circular ARCs (manhole) + Quadratic Bezier SPLINEs (railway rails) in native sharp space
    arcs_raw, qbs_raw, rail_lines_raw, m2_clean = extract_circular_arcs_and_rail_curves(
        geom_no_arrows_u8, m2, q_hat_geom
    )
    print(
        f"[Stage 3b Curves] Extracted {len(arcs_raw)} circular ARCs, {len(qbs_raw)} Quadratic Bezier SPLINEs, "
        f"{len(rail_lines_raw)} rail straight segments (removed {len(m2) - len(m2_clean)} overlapping chords)"
    )

    lines_combined = np.vstack([m2_clean, rail_lines_raw]) if len(rail_lines_raw) else m2_clean

    # Stage 4b: Pure vector-space rigid deskew (ZERO raster blur!)
    skew_deg = measure_vector_skew_deg(m2_clean, min_len=60.0)
    rad_inv = math.radians(skew_deg)
    cos_i, sin_i = math.cos(rad_inv), math.sin(rad_inv)
    cx0, cy0 = center_xy

    def deskew_to_raw(x: float, y: float):
        dx, dy = x - cx0, y - cy0
        return (cx0 + cos_i * dx - sin_i * dy, cy0 + sin_i * dx + cos_i * dy)

    lines_dsk = rotate_lines_2d(lines_combined, -skew_deg, center_xy)
    arcs_dsk = rotate_arcs_2d(arcs_raw, -skew_deg, center_xy)
    qbs_dsk = rotate_qbeziers_2d(qbs_raw, -skew_deg, center_xy)
    arrows_dsk = [
        [(float(p[0]), float(p[1])) for p in rotate_points_2d(np.array(tri, dtype=np.float64), -skew_deg, center_xy)]
        for tri in arrows_raw
    ]
    ocr_dsk = []
    for o in ocr_items:
        bx0, by0, bx1, by1 = o["bbox"]
        rc = rotate_points_2d(np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64), -skew_deg, center_xy)
        od = dict(o)
        od["bbox"] = [float(rc[:, 0].min()), float(rc[:, 1].min()), float(rc[:, 0].max()), float(rc[:, 1].max())]
        ocr_dsk.append(od)

    # Stage 4c: All-length ink-verified CAD orthogonalization + post-ortho exact consolidation
    lines_ortho, n_ortho = orthogonalize_all_ink_verified(lines_dsk, q_hat_geom, deskew_to_raw)
    lines_m3 = merge_collinear_graph(
        lines_ortho, q_hat_geom, max_angle_deg=0.8, max_perp=1.35, max_gap=4.5, coord_to_raw=deskew_to_raw
    )
    lines_m3 = remove_exact_collinear_duplicates(lines_m3, perp_tol=1.3, ang_tol_deg=1.5)
    lines_m3, n_lint3 = absorb_corridor_lint_fragments(lines_m3, max_short_len=16.0, corridor_r=2.15)
    lines_m3, n_split2 = split_or_reject_white_gap_chords(lines_m3, q_hat_geom, coord_to_raw=deskew_to_raw, max_white_run_px=5.5)

    # Stage 4d: Exact G1 tangency for semicircular manhole arcs + shared-vertex L/T/X CAD junction snapping
    arcs_final, lines_m4 = snap_arcs_g1_tangent_to_walls(arcs_dsk, lines_m3, tol_px=5.5)
    lines_final, n_snapped = snap_cad_junctions_shared_vertex(
        lines_m4, q_hat_geom, deskew_to_raw, snap_r=4.2, trim_frac=0.08, max_trim_px=5.5
    )
    # Re-apply G1 arc tangency after line snapping so manhole wall endpoints match exact arc endpoints!
    arcs_final, lines_final = snap_arcs_g1_tangent_to_walls(arcs_final, lines_final, tol_px=5.5)
    lines_final = remove_exact_collinear_duplicates(lines_final, perp_tol=1.25, ang_tol_deg=1.5)
    lines_final, n_lint4 = absorb_corridor_lint_fragments(lines_final, max_short_len=14.0, corridor_r=2.0)
    print(f"[Stage 4c+4d] Final CAD lines={len(lines_final)} (ortho={n_ortho}, junctions={n_snapped}, post-lint={n_lint3+n_lint4}, post-split={n_split2})")

    # Stage 5: Export DXF + Honest Metrics + 0-Width Hairline QC Grids (Z1-Z8)
    dxf_path = os.path.join(out_dir, "17161_v5_full.dxf")
    export_cad_dxf(dxf_path, H, W, lines_final, arcs_final, qbs_dsk, arrows_dsk, ocr_dsk)

    metrics = compute_cad_and_paper_metrics(
        geom_u8, lines_final, arcs_final, qbs_dsk, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    metrics["skew_deg"] = round(skew_deg, 4)
    metrics["post_time_s"] = round(time.time() - t0, 2)
    json.dump(metrics, open(os.path.join(out_dir, "17161_v5_full_metrics.json"), "w"), indent=2)
    print("\n=== HONEST CAD + PAPER METRICS (v5 FULL with ARCs + Quadratic Beziers) ===")
    print(json.dumps(metrics, indent=2))

    qc_paths = render_hairline_qc_grids(
        out_dir, "17161_v5_full", raw_u8, lines_final, arcs_final, qbs_dsk, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    print("Saved hairline QC grids:", qc_paths)


if __name__ == "__main__":
    main()
