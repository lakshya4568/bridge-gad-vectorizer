"""Strict Draftsman-Grade Evaluation & 4x Zoomed Inspection Suite for Trained CADTransUNet.

Evaluates the trained Vision Transformer CAD Vectorizer on:
  1. Unseen Held-Out Vector GADs (rasterized + degraded to realistic B&W/pixelated scans)
     -> Computes exact Ground-Truth per-class Semantic IoU/F1, native DXF entity breakdown,
        zero-audit-error verification, and 4x zoomed visual inspection boards.
  2. Real Unseen Out-of-Distribution Scanned Bridge Drawings (RDSO/B-17161 steel truss &
     N.R.H.Q.E. aged yellowed RCC plan)
     -> Generates native AutoCAD R2010 DXFs + 3-panel QC boards + 4x zoomed detail crops!
"""

from __future__ import annotations

import argparse
import json
import os
import random

import cv2
import ezdxf
import numpy as np
import pymupdf
import torch

from gad_hybrid.cad_transformer.dataset_builder import CLASS_NAMES, NUM_CLASSES, render_sheet_ground_truth
from gad_hybrid.cad_transformer.degradation import degrade_cad_tile
from gad_hybrid.cad_transformer.dxf_engine_v3 import VIS_COLORS, build_semantic_dxf_v3
from gad_hybrid.cad_transformer.model import CADTransUNet


def make_4x_zoom_grid(
    raw_rgb: np.ndarray,
    sem_arg: np.ndarray,
    dxf_path: str,
    out_png: str,
    crops: list[tuple[str, int, int, int, int]],
) -> None:
    """Render a crisp 4x zoomed multi-region visual audit grid: [Raw Scan | Transformer Semantic | Re-parsed DXF]."""
    H, W = raw_rgb.shape[:2]
    re_doc = ezdxf.readfile(dxf_path)
    # Render full re-parsed DXF on crisp 1x dark CAD canvas
    from gad_hybrid.cad_transformer.semantic_dxf_builder import _render_reparsed_dxf_qc_board

    tmp_board = out_png + ".tmp_full.png"
    _render_reparsed_dxf_qc_board(raw_rgb, sem_arg, re_doc, tmp_board)

    # Render exact 1:1 re-parsed DXF image at native resolution for lossless 4x zoom crops!
    dxf_vis = np.full((H, W, 3), 12, dtype=np.uint8)
    layer_rgb = {
        "STRUCTURAL_LINES": (245, 247, 252),
        "ARCS_CURVES": (255, 65, 65),
        "SPLINES_DETAILS": (232, 121, 249),
        "CENTERLINES": (56, 189, 248),
        "DIMENSIONS": (74, 222, 128),
        "ARROWHEADS_SOLID": (250, 204, 21),
        "HATCHING": (251, 146, 60),
        "OCR_MTEXT": (96, 165, 250),
    }

    def to_i(x, y):
        return (int(round(x)), int(round(H - y)))

    msp = re_doc.modelspace()
    for e in msp:
        if e.dxftype() == "HATCH":
            for path in e.paths:
                if hasattr(path, "vertices") and len(path.vertices) >= 3:
                    pts = np.array([to_i(v[0], v[1]) for v in path.vertices], dtype=np.int32)
                    ov = dxf_vis.copy()
                    cv2.fillPoly(ov, [pts], (180, 95, 30))
                    cv2.addWeighted(ov, 0.35, dxf_vis, 0.65, 0, dst=dxf_vis)
                    cv2.polylines(dxf_vis, [pts], True, (251, 146, 60), 1, cv2.LINE_AA)

    def _draw_center_dashed(img_buf, p1, p2, col):
        import math
        x1, y1 = float(p1[0]), float(p1[1])
        x2, y2 = float(p2[0]), float(p2[1])
        L = math.hypot(x2 - x1, y2 - y1)
        if L < 10.0:
            cv2.line(img_buf, p1, p2, col, 1, cv2.LINE_AA)
            return
        ux, uy = (x2 - x1) / L, (y2 - y1) / L
        pat = (18.0, 5.0, 4.0, 5.0)
        pos, idx = 0.0, 0
        while pos < L:
            step = min(pat[idx % 4], L - pos)
            if idx % 2 == 0:
                a = (int(round(x1 + ux * pos)), int(round(y1 + uy * pos)))
                b = (int(round(x1 + ux * (pos + step))), int(round(y1 + uy * (pos + step))))
                cv2.line(img_buf, a, b, col, 1, cv2.LINE_AA)
            pos += step
            idx += 1

    for e in msp:
        t = e.dxftype()
        col = layer_rgb.get(e.dxf.layer, (220, 220, 220))
        if t == "LINE":
            p1 = to_i(e.dxf.start.x, e.dxf.start.y)
            p2 = to_i(e.dxf.end.x, e.dxf.end.y)
            lt = (getattr(e.dxf, "linetype", "") or "").upper()
            if e.dxf.layer == "CENTERLINES" or "CENTER" in lt or "DASH" in lt:
                _draw_center_dashed(dxf_vis, p1, p2, col)
            else:
                cv2.line(dxf_vis, p1, p2, col, 2 if e.dxf.layer == "STRUCTURAL_LINES" else 1, cv2.LINE_AA)
        elif t == "LWPOLYLINE":
            pts = np.array([to_i(p[0], p[1]) for p in e.get_points()], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(dxf_vis, [pts], bool(e.closed), (255, 255, 255), 2, cv2.LINE_AA)
        elif t == "CIRCLE":
            cv2.circle(dxf_vis, to_i(e.dxf.center.x, e.dxf.center.y), max(1, int(round(e.dxf.radius))), col, 2, cv2.LINE_AA)
        elif t == "ARC":
            import math
            cx, cy, r = e.dxf.center.x, e.dxf.center.y, e.dxf.radius
            a1, a2 = float(e.dxf.start_angle), float(e.dxf.end_angle)
            if a2 < a1:
                a2 += 360.0
            angs = np.radians(np.linspace(a1, a2, max(16, int((a2 - a1) / 3.0))))
            pts = np.array([to_i(cx + r * math.cos(a), cy + r * math.sin(a)) for a in angs], dtype=np.int32)
            cv2.polylines(dxf_vis, [pts], False, col, 2, cv2.LINE_AA)
        elif t == "SPLINE":
            pts = np.array([to_i(p.x, p.y) for p in e.flattening(1.0)], dtype=np.int32)
            if len(pts) >= 2:
                cv2.polylines(dxf_vis, [pts], False, col, 2, cv2.LINE_AA)
        elif t == "SOLID":
            pts = np.array([to_i(e.dxf.vtx0.x, e.dxf.vtx0.y), to_i(e.dxf.vtx1.x, e.dxf.vtx1.y), to_i(e.dxf.vtx2.x, e.dxf.vtx2.y)], dtype=np.int32)
            cv2.fillPoly(dxf_vis, [pts], col)
        elif t == "MTEXT":
            px, py = to_i(e.dxf.insert.x, e.dxf.insert.y)
            cv2.putText(dxf_vis, e.plain_text()[:36], (px, py), cv2.FONT_HERSHEY_SIMPLEX, 0.42, col, 1, cv2.LINE_AA)

    sem_vis = VIS_COLORS[sem_arg]
    rows = []
    target_w = 720
    for title, x0, y0, x1, y1 in crops:
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 32 or y1 - y0 < 32:
            continue
        sc = target_w / float(x1 - x0)
        th = int((y1 - y0) * sc)
        c_raw = cv2.resize(raw_rgb[y0:y1, x0:x1], (target_w, th), interpolation=cv2.INTER_NEAREST)
        c_sem = cv2.resize(sem_vis[y0:y1, x0:x1], (target_w, th), interpolation=cv2.INTER_NEAREST)
        c_dxf = cv2.resize(dxf_vis[y0:y1, x0:x1], (target_w, th), interpolation=cv2.INTER_NEAREST)
        for panel, lbl in ((c_raw, f"RAW: {title}"), (c_sem, f"TRANSFORMER SEMANTIC"), (c_dxf, f"RE-PARSED NATIVE DXF")):
            cv2.rectangle(panel, (0, 0), (340, 26), (15, 23, 42), -1)
            cv2.putText(panel, lbl, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (248, 250, 252), 1, cv2.LINE_AA)
        rows.append(np.concatenate([c_raw, c_sem, c_dxf], axis=1))

    if rows:
        grid = np.concatenate(rows, axis=0)
        cv2.imwrite(out_png, grid[:, :, ::-1])
    if os.path.exists(tmp_board):
        os.remove(tmp_board)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--real-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ck = torch.load(args.ckpt, map_location=device)
    ori_ch = int(ck.get("orient_channels", 2))
    model = CADTransUNet(
        encoder_name=ck.get("encoder", "mit_b3"),
        encoder_weights=None,
        num_classes=NUM_CLASSES,
        orient_channels=ori_ch,
    ).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"Loaded best checkpoint epoch={ck.get('epoch')} orient_ch={ori_ch} score={ck.get('best_score'):.2f}", flush=True)

    manifest = json.load(open(args.manifest, encoding="utf-8"))
    val_pdfs = manifest.get("val_pdfs", [])
    summary = {"unseen_val_gads": [], "real_ood_scans": []}

    # 1. Test on 2 Unseen Held-Out Bridge GAD Vector PDFs (degraded to realistic B&W pixelated scan!)
    for idx, vname in enumerate(val_pdfs[:2]):
        vp = os.path.join(args.pdf_dir, vname)
        if not os.path.exists(vp):
            continue
        raw_rgb, sem_gt, _, _, _ = render_sheet_ground_truth(vp, target_long_side=5200)
        H, W = raw_rgb.shape[:2]
        # Take a rich 2000x1600 bridge elevation + plan region for crisp full-res test
        x0, y0 = int(W * 0.14), int(H * 0.10)
        x1, y1 = min(W, x0 + 2100), min(H, y0 + 1600)
        crop_rgb = raw_rgb[y0:y1, x0:x1]
        crop_gt = sem_gt[y0:y1, x0:x1]

        # Degrade to realistic B&W pixelated scanned image (NEVER clean vector!)
        rng = random.Random(900 + idx)
        deg_scan = degrade_cad_tile(crop_rgb, rng, is_val=True)
        # Force pure B&W grayscale scan on idx==0 to verify zero color cheating!
        if idx == 0:
            min_ch = crop_rgb.min(axis=2)
            gray = np.minimum(cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY), min_ch)
            deg_scan = degrade_cad_tile(np.stack([gray, gray, gray], axis=2), rng, is_val=True)

        stem = f"unseen_val_{idx}_{os.path.splitext(vname)[0][:24]}"
        dxf_p = os.path.join(args.out_dir, f"{stem}.dxf")
        qc_p = os.path.join(args.out_dir, f"{stem}_board.png")
        zoom_p = os.path.join(args.out_dir, f"{stem}_zoom4x.png")
        sem_json_p = os.path.join(args.out_dir, f"{stem}_semantics.json")
        cv2.imwrite(os.path.join(args.out_dir, f"{stem}_input.png"), deg_scan[:, :, ::-1])

        rep, pred = build_semantic_dxf_v3(
            model, deg_scan, dxf_p, device=device, run_ocr=True, qc_board_path=qc_p, semantics_json_path=sem_json_p
        )

        # Compute exact per-class F1 on this full 2100x1600 unseen degraded scan!
        p_sem = pred["sem_arg"]
        cls_f1 = {}
        for c in range(1, NUM_CLASSES):
            tp = int(((p_sem == c) & (crop_gt == c)).sum())
            fp = int(((p_sem == c) & (crop_gt != c)).sum())
            fn = int(((p_sem != c) & (crop_gt == c)).sum())
            cls_f1[CLASS_NAMES[c]] = round(200.0 * tp / max(1, 2 * tp + fp + fn), 1)
        rep["exact_gt_class_f1"] = cls_f1

        # Save 4x zoomed inspection grid across 3 busy sub-regions!
        ch, cw = deg_scan.shape[:2]
        crops = [
            ("Top-Left Elevation", 100, 100, 720, 520),
            ("Center Dimensions & Hatch", cw // 3, ch // 3, cw // 3 + 620, ch // 3 + 420),
            ("Lower Plan / Curves / Arrows", cw // 2, ch // 2, cw // 2 + 620, ch // 2 + 420),
        ]
        make_4x_zoom_grid(deg_scan, p_sem, dxf_p, zoom_p, crops)
        summary["unseen_val_gads"].append({"stem": stem, **rep})
        print(f"[UNSEEN VAL {idx}] {stem}: {rep['summary']} | GT_F1={cls_f1}", flush=True)

    # 2. Test on Real Out-Of-Distribution Scanned Bridge Drawings (17161 & NRHQE!)
    real_cases = [
        ("V1_17161_Full_HalfEndView.png", [
            ("Portal Girder & Knee Bracing", 120, 120, 740, 560),
            ("Rail, Cross Girder & Manhole", 140, 1750, 760, 2250),
            ("Right Truss Gusset & Dimensions", 1180, 720, 1800, 1180),
        ]),
        ("C1_17161_rail_manhole.png", [
            ("Manhole Arcs & Stepped Base", 40, 120, 480, 560),
            ("Rail Profile & Stringer", 480, 120, 960, 560),
        ]),
        ("C4_17161_steel_sections.png", [
            ("5 Parallel 2-px Steel Webs", 160, 80, 760, 580),
        ]),
        ("V3_NRHQE_Full_GroundFloorPlan.png", [
            ("Left Bays & Dimensions", 240, 260, 920, 760),
            ("Center Rooms & Walls", 920, 420, 1600, 920),
        ]),
    ]
    for fn, crops in real_cases:
        rp = os.path.join(args.real_dir, fn)
        if not os.path.exists(rp):
            continue
        im_bgr = cv2.imread(rp)
        im_rgb = im_bgr[:, :, ::-1].copy()
        stem = "real_" + os.path.splitext(fn)[0]
        dxf_p = os.path.join(args.out_dir, f"{stem}.dxf")
        qc_p = os.path.join(args.out_dir, f"{stem}_board.png")
        zoom_p = os.path.join(args.out_dir, f"{stem}_zoom4x.png")
        sem_json_p = os.path.join(args.out_dir, f"{stem}_semantics.json")
        rep, pred = build_semantic_dxf_v3(
            model, im_rgb, dxf_p, device=device, run_ocr=True, qc_board_path=qc_p, semantics_json_path=sem_json_p
        )
        make_4x_zoom_grid(im_rgb, pred["sem_arg"], dxf_p, zoom_p, crops)
        summary["real_ood_scans"].append({"stem": stem, **rep})
        print(f"[REAL OOD] {stem}: {rep['summary']} | cov={rep['semantic_to_dxf_coverage_pct']} | kv={rep['cad_semantics']}", flush=True)

    with open(os.path.join(args.out_dir, "eval_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("EVALUATION COMPLETE! Saved eval_summary.json", flush=True)


if __name__ == "__main__":
    main()
