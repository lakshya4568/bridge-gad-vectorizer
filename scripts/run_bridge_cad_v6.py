"""End-to-End DeepV Production Bridge CAD Vectorization Pipeline (v6).

Runs on Colab GPU:
  Stage 1: Ringing-free hysteresis cleaning (ZERO raster resampling) + line-inpainted EasyOCR (0/90 deg)
           + solid CAD arrowhead extraction & shaft-preserving body erasure
  Stage 2: Pretrained DeepV ResNet18+Transformer (model_lines.weights) + LSD uncovered-ink seeding
  Stage 3: Density-bucketed REAL DeepV Analytical Physics Refinement (arXiv:2003.05471v3 Eqs. 6-11, 28-47)
  Stage 3b: Joint co-circular CAD ARCs + smooth Quadratic Bezier SPLINEs (Paper Eqs. 14-15)
  Stage 4: Paper Fig. 13 collinear graph merging + 64-px corridor lint absorption + white-gap chord splitting
           + pure vector-space deskew + all-length ortho + G1 arc tangency + shared-vertex junctions + burr cleanup
  Stage 5: AutoCAD R2010 DXF + SVG + full overview + 0-width hairline wireframe + orange-endpoint QC zooms (Z1-Z8)
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import ezdxf
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from bridge_cad.stage1_clean import (
    clean_ringing_free,
    extract_and_erase_solid_arrowheads,
    separate_ocr_text,
)
from bridge_cad.stage2_3_deepv import (
    run_deepv_incremental_on_changed_patches,
    run_deepv_lines_and_physics,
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
    prune_junction_burrs_and_dust_clusters,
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
    out[:, :2] = rotate_points_2d(out[:, :2], angle_deg, center_xy)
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


def render_full_overview_from_dxf(raw_u8: np.ndarray, dxf_path: str, out_png: str, scale: float = 0.5) -> None:
    H, W = raw_u8.shape
    nw, nh = int(round(W * scale)), int(round(H * scale))
    p_raw = cv2.cvtColor(cv2.resize(raw_u8, (nw, nh), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR)
    p_cad = np.full((nh, nw, 3), 12, dtype=np.uint8)
    doc = ezdxf.readfile(dxf_path)
    msp = doc.modelspace()
    for e in msp:
        t = e.dxftype()
        if t == "LINE":
            p1, p2 = e.dxf.start, e.dxf.end
            cv2.line(
                p_cad,
                (int(round(p1.x * scale)), int(round((H - p1.y) * scale))),
                (int(round(p2.x * scale)), int(round((H - p2.y) * scale))),
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        elif t == "ARC":
            c, r = e.dxf.center, e.dxf.radius
            a0, a1 = math.radians(e.dxf.start_angle), math.radians(e.dxf.end_angle)
            if a1 < a0:
                a1 += 2 * math.pi
            ts = np.linspace(a0, a1, 36)
            pts = np.column_stack([(c.x + r * np.cos(ts)) * scale, (H - (c.y + r * np.sin(ts))) * scale]).astype(np.int32)
            cv2.polylines(p_cad, [pts], False, (40, 40, 255), 1, cv2.LINE_AA)
        elif t == "SPLINE":
            cp = np.array([(p[0], H - p[1]) for p in e.control_points])
            ts = np.linspace(0, 1, 18)[:, None]
            pts = ((1 - ts) ** 2 * cp[0] + 2 * (1 - ts) * ts * cp[1] + ts**2 * cp[2]) * scale
            cv2.polylines(p_cad, [np.round(pts).astype(np.int32)], False, (255, 230, 0), 1, cv2.LINE_AA)
        elif t == "SOLID":
            pts = np.array(
                [
                    (e.dxf.vtx0.x * scale, (H - e.dxf.vtx0.y) * scale),
                    (e.dxf.vtx1.x * scale, (H - e.dxf.vtx1.y) * scale),
                    (e.dxf.vtx2.x * scale, (H - e.dxf.vtx2.y) * scale),
                ],
                dtype=np.int32,
            )
            cv2.fillPoly(p_cad, [pts], (120, 255, 120))
    cv2.imwrite(out_png, np.hstack([p_raw, p_cad]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_png", default="/content/DeepV_out/17161_half_end_view_native.png")
    ap.add_argument("--out_dir", default="/content/DeepV_out/v6")
    ap.add_argument("--from_cache", action="store_true")
    ap.add_argument("--prev_dir", default="", help="Optional previous run dir for fast incremental patch-diff GPU refinement")
    ap.add_argument("--opt_iters", type=int, default=55)
    args = ap.parse_args()

    t_start = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    raw_u8 = cv2.imread(args.input_png, cv2.IMREAD_GRAYSCALE)
    assert raw_u8 is not None, f"Missing input image: {args.input_png}"
    H, W = raw_u8.shape
    center_xy = (W * 0.5, H * 0.5)
    print(f"[Stage 0] Loaded native 300-DPI scan: {W}x{H}", flush=True)

    cache_lines_p = os.path.join(args.out_dir, "17161_v6_raw_refined_lines.npy")
    cache_ocr_p = os.path.join(args.out_dir, "17161_v6_ocr.json")
    geom_w_arr_p = os.path.join(args.out_dir, "17161_v6_geom_with_arrows.png")
    geom_no_arr_p = os.path.join(args.out_dir, "17161_v6_geom_no_arrows.png")
    clean_p = os.path.join(args.out_dir, "17161_v6_clean_rf.png")

    if args.from_cache and os.path.exists(cache_lines_p):
        geom_u8 = cv2.imread(geom_w_arr_p, cv2.IMREAD_GRAYSCALE)
        geom_no_arrows_u8 = cv2.imread(geom_no_arr_p, cv2.IMREAD_GRAYSCALE)
        ocr_items = json.load(open(cache_ocr_p))
        arrows_raw, _ = extract_and_erase_solid_arrowheads(geom_u8)
        raw_refined_lines = np.load(cache_lines_p)
        s23_stats = {"from_cache": 1.0, "raw_refined_lines": float(len(raw_refined_lines))}
        print(f"[Cache] Loaded {len(raw_refined_lines)} cached DeepV refined patch-lines", flush=True)
    else:
        t1 = time.time()
        clean_u8, _ = clean_ringing_free(raw_u8, core_thresh=130, edge_thresh=165, dark_sat=35)
        cv2.imwrite(clean_p, clean_u8)
        geom_u8, ocr_items = separate_ocr_text(clean_u8, raw_u8=raw_u8, use_gpu=torch.cuda.is_available())
        cv2.imwrite(geom_w_arr_p, geom_u8)
        json.dump(ocr_items, open(cache_ocr_p, "w"), indent=2)
        arrows_raw, geom_no_arrows_u8 = extract_and_erase_solid_arrowheads(geom_u8)
        cv2.imwrite(geom_no_arr_p, geom_no_arrows_u8)
        print(
            f"[Stage 1] Done in {time.time()-t1:.1f}s | {len(ocr_items)} OCR MTEXT, {len(arrows_raw)} solid arrowheads",
            flush=True,
        )
        print("  OCR labels:", [o["text"] for o in ocr_items], flush=True)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        spec_path = os.path.join(
            REPO_ROOT,
            "vectorization/models/specs/resnet18_blocks3_bn_256__c2h__trans_heads4_feat256_blocks4_ffmaps512__h2o__out512.json",
        )
        weights_path = os.path.join(REPO_ROOT, "weights/model_lines.weights")
        prev_geom_p = os.path.join(args.prev_dir, "17161_v6_geom_no_arrows.png") if args.prev_dir else ""
        prev_lines_p = os.path.join(args.prev_dir, "17161_v6_raw_refined_lines.npy") if args.prev_dir else ""
        if args.prev_dir and os.path.exists(prev_geom_p) and os.path.exists(prev_lines_p):
            prev_geom_u8 = cv2.imread(prev_geom_p, cv2.IMREAD_GRAYSCALE)
            prev_lines = np.load(prev_lines_p)
            raw_refined_lines, s23_stats = run_deepv_incremental_on_changed_patches(
                geom_no_arrows_u8,
                prev_geom_u8,
                prev_lines,
                model_spec_path=spec_path,
                model_weights_path=weights_path,
                device=device,
                step=32,
                n_neural=10,
                n_slots=14,
                opt_iters=args.opt_iters,
                batch_size=128,
            )
        else:
            raw_refined_lines, s23_stats = run_deepv_lines_and_physics(
                geom_no_arrows_u8,
                model_spec_path=spec_path,
                model_weights_path=weights_path,
                device=device,
                step=32,
                n_neural=10,
                n_slots=14,
                opt_iters=args.opt_iters,
                batch_size=128,
            )
        np.save(cache_lines_p, raw_refined_lines)
        print(f"[Stage 2+3] DeepV Neural + Real Analytical Physics done: {s23_stats}", flush=True)

    q_hat_geom = np.clip((255.0 - geom_no_arrows_u8.astype(np.float32)) / 255.0, 0.0, 1.0)

    # Stage 4a: Paper Fig. 13 collinear graph merge + 64-px corridor absorption + exact white-gap chord splitting
    t4 = time.time()
    m1 = merge_collinear_graph(raw_refined_lines, q_hat_geom, max_angle_deg=2.4, max_perp=1.50, max_gap=4.0)
    m1 = remove_exact_collinear_duplicates(m1, perp_tol=1.35, ang_tol_deg=3.0)
    m1, n_lint1 = absorb_corridor_lint_fragments(m1, max_short_len=64.0, corridor_r=2.25)
    m1, n_split1 = split_or_reject_white_gap_chords(m1, q_hat_geom, max_white_run_px=5.0)
    m1 = refine_centerlines_subpixel_bilinear(m1, q_hat_geom, min_len=20.0, max_shift=1.2)
    m2 = merge_collinear_graph(m1, q_hat_geom, max_angle_deg=1.8, max_perp=1.45, max_gap=4.5)
    m2 = remove_exact_collinear_duplicates(m2, perp_tol=1.35, ang_tol_deg=2.5)
    m2, n_lint2 = absorb_corridor_lint_fragments(m2, max_short_len=64.0, corridor_r=2.25)
    print(f"[Stage 4a] {len(raw_refined_lines)} -> {len(m2)} lines (lint={n_lint1+n_lint2}, splits={n_split1})", flush=True)

    # Stage 3b: Joint co-circular ARCs + Quadratic Bezier SPLINEs
    arcs_raw, qbs_raw, rail_lines_raw, m2_clean = extract_circular_arcs_and_rail_curves(
        geom_no_arrows_u8, m2, q_hat_geom
    )
    print(
        f"[Stage 3b] {len(arcs_raw)} ARCs, {len(qbs_raw)} Quadratic Beziers, {len(rail_lines_raw)} rail straight segs "
        f"(dropped {len(m2) - len(m2_clean)} overlapping chords)",
        flush=True,
    )
    lines_combined = np.vstack([m2_clean, rail_lines_raw]) if len(rail_lines_raw) else m2_clean

    # Stage 4b: Pure vector-space rigid deskew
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
        rc = rotate_points_2d(
            np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], dtype=np.float64), -skew_deg, center_xy
        )
        od = dict(o)
        od["bbox"] = [float(rc[:, 0].min()), float(rc[:, 1].min()), float(rc[:, 0].max()), float(rc[:, 1].max())]
        ocr_dsk.append(od)

    # Stage 4c: All-length orthogonalization + post-ortho exact consolidation + wide corridor cleanup
    lines_ortho, n_ortho = orthogonalize_all_ink_verified(lines_dsk, q_hat_geom, deskew_to_raw)
    lines_m3 = merge_collinear_graph(
        lines_ortho, q_hat_geom, max_angle_deg=0.8, max_perp=1.35, max_gap=5.0, coord_to_raw=deskew_to_raw
    )
    lines_m3 = remove_exact_collinear_duplicates(lines_m3, perp_tol=1.3, ang_tol_deg=1.5)
    lines_m3, n_lint3 = absorb_corridor_lint_fragments(lines_m3, max_short_len=64.0, corridor_r=2.25)
    lines_m3, n_split2 = split_or_reject_white_gap_chords(
        lines_m3, q_hat_geom, coord_to_raw=deskew_to_raw, max_white_run_px=5.0
    )

    # Stage 4d: G1 arc tangency + watertight shared-vertex L/T/X CAD junction snapping + junction burr cleanup
    arcs_final, lines_m4 = snap_arcs_g1_tangent_to_walls(arcs_dsk, lines_m3, tol_px=6.0)
    lines_m5, n_snapped = snap_cad_junctions_shared_vertex(
        lines_m4, q_hat_geom, deskew_to_raw, snap_r=5.5, trim_frac=0.08, max_trim_px=5.5
    )
    arcs_final, lines_m5 = snap_arcs_g1_tangent_to_walls(arcs_final, lines_m5, tol_px=6.0)
    lines_m5 = remove_exact_collinear_duplicates(lines_m5, perp_tol=1.25, ang_tol_deg=1.5)
    lines_m5, n_lint4 = absorb_corridor_lint_fragments(lines_m5, max_short_len=64.0, corridor_r=2.15)
    lines_final, n_burr = prune_junction_burrs_and_dust_clusters(
        lines_m5, arcs_final, qbs_dsk, arrows_dsk, q_hat_geom, coord_to_raw=deskew_to_raw
    )
    print(
        f"[Stage 4] Done in {time.time()-t4:.1f}s | final={len(lines_final)} LINE, {len(arcs_final)} ARC, "
        f"{len(qbs_dsk)} SPLINE, {len(arrows_dsk)} SOLID, {len(ocr_dsk)} MTEXT "
        f"(ortho={n_ortho}, junctions={n_snapped}, burrs/dust={n_burr})",
        flush=True,
    )

    # Stage 5: Export AutoCAD R2010 DXF + Metrics + Overview + 0-Width Hairline QC Zooms (Z1-Z8)
    dxf_path = os.path.join(args.out_dir, "17161_deepv_v6.dxf")
    export_cad_dxf(dxf_path, H, W, lines_final, arcs_final, qbs_dsk, arrows_dsk, ocr_dsk)

    metrics = compute_cad_and_paper_metrics(
        geom_u8, lines_final, arcs_final, qbs_dsk, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    metrics["skew_deg"] = round(skew_deg, 4)
    metrics["total_time_s"] = round(time.time() - t_start, 1)
    metrics.update(s23_stats)
    json.dump(metrics, open(os.path.join(args.out_dir, "17161_v6_metrics.json"), "w"), indent=2)
    print("\n=== HONEST CAD + PAPER METRICS (v6 PRODUCTION CANDIDATE) ===", flush=True)
    print(json.dumps(metrics, indent=2), flush=True)

    render_full_overview_from_dxf(raw_u8, dxf_path, os.path.join(args.out_dir, "17161_v6_overview.png"), scale=0.5)
    qc_paths = render_hairline_qc_grids(
        args.out_dir, "17161_v6", raw_u8, lines_final, arcs_final, qbs_dsk, arrows_dsk, coord_to_raw=deskew_to_raw
    )
    print("Saved overview + hairline QC grids:", qc_paths, flush=True)


if __name__ == "__main__":
    main()
