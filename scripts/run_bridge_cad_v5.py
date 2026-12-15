"""Run faithful DeepV Bridge CAD Vectorization Pipeline (v5 — Stages 1-5) on Colab GPU.

Executes on Colab Tesla T4 GPU:
  Stage 1: Ringing-free hysteresis cleaning (ZERO raster resampling!) + OCR text separation + solid arrowhead extraction & body erasure
  Stage 2: Pretrained DeepV ResNet18+Transformer (model_lines.weights) + complementary LSD seeding on uncovered dense steelwork
  Stage 3: REAL DeepV Analytical Physics Refinement (arXiv:2003.05471v3 Eqs. 6-11, 28-47, ray-cast c_{k,i}, E^pos/E^size/E^rdn)
  Stage 4: Paper Fig. 13 collinear graph merging + sub-pixel bilinear centering + pure vector-space deskew + all-length ortho + shared-vertex CAD junction snapping
  Stage 5: AutoCAD R2010 DXF export + un-cheatable 0-width hairline CAD wireframe + orange-endpoint QC zooms across all 8 regions (Z1-Z8)
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from bridge_cad.stage1_clean import (
    clean_ringing_free,
    extract_and_erase_solid_arrowheads,
    separate_ocr_text,
)
from bridge_cad.stage2_3_deepv import run_deepv_lines_and_physics
from bridge_cad.stage4_cad_graph import (
    measure_vector_skew_deg,
    merge_collinear_graph,
    orthogonalize_all_ink_verified,
    refine_centerlines_subpixel_bilinear,
    remove_exact_collinear_duplicates,
    rotate_lines_2d,
    rotate_points_2d,
    snap_cad_junctions_shared_vertex,
)
from bridge_cad.stage5_export_qc import (
    compute_cad_and_paper_metrics,
    export_cad_dxf,
    render_hairline_qc_grids,
)


def main():
    t_start = time.time()
    raw_path = "/content/DeepV/outputs/17161_half_end_view_native.png"
    out_dir = "/content/DeepV/outputs_v5"
    os.makedirs(out_dir, exist_ok=True)

    raw_u8 = cv2.imread(raw_path, cv2.IMREAD_GRAYSCALE)
    assert raw_u8 is not None, f"Missing raw scan: {raw_path}"
    H, W = raw_u8.shape
    center_xy = (W * 0.5, H * 0.5)
    print(f"[Stage 0] Loaded native 300-DPI scan: {W}x{H}")

    # Stage 1a: Ringing-free cleaning (ZERO resampling!)
    t1 = time.time()
    clean_u8, q_hat_full = clean_ringing_free(raw_u8, core_thresh=130, edge_thresh=165, dark_sat=35)
    cv2.imwrite(os.path.join(out_dir, "17161_v5_clean_rf.png"), clean_u8)

    # Stage 1b: OCR text separation
    geom_u8, ocr_items = separate_ocr_text(clean_u8, raw_u8=raw_u8, use_gpu=torch.cuda.is_available())
    cv2.imwrite(os.path.join(out_dir, "17161_v5_geom_with_arrows.png"), geom_u8)

    # Stage 1c: Solid CAD arrowheads extraction & shaft-preserving body erasure
    arrows_raw, geom_no_arrows_u8 = extract_and_erase_solid_arrowheads(geom_u8)
    cv2.imwrite(os.path.join(out_dir, "17161_v5_geom_no_arrows.png"), geom_no_arrows_u8)
    q_hat_geom = np.clip((255.0 - geom_no_arrows_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    print(
        f"[Stage 1] Done in {time.time()-t1:.1f}s | {len(ocr_items)} OCR MTEXT, {len(arrows_raw)} solid CAD arrowheads"
    )

    # Stages 2 & 3: Pretrained DeepV ResNet18+Transformer + LSD complement + Real DeepV Analytical Physics (Eqs. 6-11, 28-47)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    spec_path = os.path.join(
        REPO_ROOT,
        "vectorization/models/specs/resnet18_blocks3_bn_256__c2h__trans_heads4_feat256_blocks4_ffmaps512__h2o__out512.json",
    )
    weights_path = os.path.join(REPO_ROOT, "weights/model_lines.weights")
    raw_refined_lines, s23_stats = run_deepv_lines_and_physics(
        geom_no_arrows_u8,
        model_spec_path=spec_path,
        model_weights_path=weights_path,
        device=device,
        step=32,
        n_neural=10,
        n_slots=14,
        opt_iters=75,
        batch_size=128,
    )
    print(f"[Stage 2+3] DeepV Neural + Real Analytical Physics done: {s23_stats}")
    np.save(os.path.join(out_dir, "17161_v5_raw_refined_lines.npy"), raw_refined_lines)

    # Stage 4a: Paper Fig. 13 collinear graph merging in native sharp coordinate space
    t4 = time.time()
    m1 = merge_collinear_graph(raw_refined_lines, q_hat_geom, max_angle_deg=2.6, max_perp=1.55, max_gap=4.0)
    m1 = remove_exact_collinear_duplicates(m1, perp_tol=1.35, ang_tol_deg=3.0)
    m1 = refine_centerlines_subpixel_bilinear(m1, q_hat_geom, min_len=20.0, max_shift=1.2)
    m2 = merge_collinear_graph(m1, q_hat_geom, max_angle_deg=2.0, max_perp=1.45, max_gap=4.5)
    m2 = remove_exact_collinear_duplicates(m2, perp_tol=1.35, ang_tol_deg=2.5)

    # Stage 4b: Pure vector-space rigid deskew (ZERO raster interpolation!)
    skew_deg = measure_vector_skew_deg(m2, min_len=60.0)
    print(f"[Stage 4b] Measured pure vector skew = {skew_deg:+.4f} deg (applied analytically to vectors only!)")

    rad_inv = math.radians(skew_deg)
    cos_i, sin_i = math.cos(rad_inv), math.sin(rad_inv)
    cx0, cy0 = center_xy

    def deskew_to_raw(x: float, y: float):
        dx, dy = x - cx0, y - cy0
        return (cx0 + cos_i * dx - sin_i * dy, cy0 + sin_i * dx + cos_i * dy)

    lines_dsk = rotate_lines_2d(m2, -skew_deg, center_xy)
    arrows_dsk = []
    for tri in arrows_raw:
        pts = rotate_points_2d(np.array(tri, dtype=np.float64), -skew_deg, center_xy)
        arrows_dsk.append([(float(p[0]), float(p[1])) for p in pts])

    ocr_dsk = []
    for o in ocr_items:
        bx0, by0, bx1, by1 = o["bbox"]
        corners = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64)
        rc = rotate_points_2d(corners, -skew_deg, center_xy)
        od = dict(o)
        od["bbox"] = [float(rc[:, 0].min()), float(rc[:, 1].min()), float(rc[:, 0].max()), float(rc[:, 1].max())]
        ocr_dsk.append(od)

    # Stage 4c: All-length ink-verified CAD orthogonalization + post-ortho exact collinear consolidation
    lines_ortho, n_ortho = orthogonalize_all_ink_verified(lines_dsk, q_hat_geom, deskew_to_raw)
    lines_m3 = merge_collinear_graph(
        lines_ortho, q_hat_geom, max_angle_deg=0.8, max_perp=1.35, max_gap=4.5, coord_to_raw=deskew_to_raw
    )
    lines_m3 = remove_exact_collinear_duplicates(lines_m3, perp_tol=1.3, ang_tol_deg=1.5)

    # Stage 4d: Explicit shared-vertex L/T/X CAD junction snapping & dangling-tail trimming
    lines_final, n_snapped = snap_cad_junctions_shared_vertex(
        lines_m3, q_hat_geom, deskew_to_raw, snap_r=3.8, trim_frac=0.08, max_trim_px=5.0
    )
    lines_final = remove_exact_collinear_duplicates(lines_final, perp_tol=1.25, ang_tol_deg=1.5)
    print(
        f"[Stage 4] Done in {time.time()-t4:.1f}s | {len(raw_refined_lines)} patch prims -> {len(lines_final)} CAD lines "
        f"({n_ortho} ortho-snapped, {n_snapped} shared-vertex junctions)"
    )

    arcs_empty = np.zeros((0, 6), dtype=np.float32)
    qbs_empty = np.zeros((0, 7), dtype=np.float32)

    # Stage 5: Export DXF + Honest CAD & Paper Metrics + Un-cheatable 0-Width Hairline Zooms (Z1-Z8)
    dxf_path = os.path.join(out_dir, "17161_v5_lines_only.dxf")
    export_cad_dxf(dxf_path, H, W, lines_final, arcs_empty, qbs_empty, arrows_dsk, ocr_dsk)

    metrics = compute_cad_and_paper_metrics(
        geom_u8, lines_final, arcs_empty, qbs_empty, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    metrics["skew_deg"] = round(skew_deg, 4)
    metrics["total_time_s"] = round(time.time() - t_start, 1)
    metrics.update(s23_stats)

    with open(os.path.join(out_dir, "17161_v5_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("\n=== HONEST CAD + PAPER METRICS (v5a — before Stage 3b curves) ===")
    print(json.dumps(metrics, indent=2))

    qc_paths = render_hairline_qc_grids(
        out_dir, "17161_v5a", raw_u8, lines_final, arcs_empty, qbs_empty, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    print("Saved hairline QC grids:", qc_paths)


if __name__ == "__main__":
    main()
