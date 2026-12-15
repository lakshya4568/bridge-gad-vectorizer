"""End-to-End Hybrid Railway Bridge GAD -> CAD DXF Pipeline CLI & Python API (`pipeline.py`)."""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, Optional

import cv2

from gad_hybrid.config import HybridConfig
from gad_hybrid.dxf_viewer import export_interactive_html_dxf_viewer, render_coordinated_qc_board
from gad_hybrid.stage0_layout_router import profile_scan_quality, segment_sheet_views
from gad_hybrid.stage1_photometric_ocr import run_stage1
from gad_hybrid.stage2_dual_vectorizer import _DeepLSDRunner, _InvolutionEngine, run_stage2
from gad_hybrid.stage3_tile_stitcher import run_stage3_stitch
from gad_hybrid.stage4_cad_solver import run_stage4_cad_solver
from gad_hybrid.stage5_dxf_exporter import export_and_verify_dxf


class GadHybridPipeline:
    """Reusable GPU-resident pipeline instance (keeps DeepLSD & Involution loaded across crops/sheets)."""

    def __init__(self, cfg: Optional[HybridConfig] = None):
        self.cfg = cfg or HybridConfig()
        self._deeplsd = _DeepLSDRunner(self.cfg)
        self._inv = _InvolutionEngine(self.cfg)

    def run_image(self, image_path: str, out_dir: str, stem: Optional[str] = None) -> Dict:
        os.makedirs(out_dir, exist_ok=True)
        stem = stem or os.path.splitext(os.path.basename(image_path))[0]
        bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")

        t0 = time.time()

        # Stage 0: Quality profiling & active drawing frame detection
        profile = profile_scan_quality(bgr, self.cfg)
        regions = segment_sheet_views(bgr, profile)
        rx0, ry0, rx1, ry1 = regions[0].bbox
        active_bgr = bgr[ry0:ry1, rx0:rx1]

        # Stage 1: Photometric analysis, red-markup separation, CC-safe multi-angle OCR, arrowheads
        t1 = time.time()
        s1 = run_stage1(active_bgr, profile, self.cfg)
        s1_sec = time.time() - t1

        # Stage 2: Quality-routed native 1:1 tiled neural vectorization + DeepLSD AF/DF prior
        t2 = time.time()
        s2 = run_stage2(s1, profile, self.cfg, deeplsd_runner=self._deeplsd, inv_engine=self._inv)
        s2_sec = time.time() - t2

        # Stage 3: Seamless cross-tile Voronoi seam stitching
        t3 = time.time()
        stitched, s3_stats = run_stage3_stitch(s2)
        s3_sec = time.time() - t3

        # Stage 4: CAD primitive decomposition, 4-mechanism beam healing & constrained geometric solver
        t4 = time.time()
        s4 = run_stage4_cad_solver(stitched, s1, s2, self.cfg)
        s4_sec = time.time() - t4

        # Stage 5: Layered AutoCAD R2010 DXF export + independent round-trip audit
        t5 = time.time()
        dxf_path = os.path.join(out_dir, f"{stem}.dxf")
        s5 = export_and_verify_dxf(s1, s4, dxf_path, self.cfg, force_pixel_coords=True)
        s5_sec = time.time() - t5

        # Coordinated DXF Viewer + 4x Zoomed Production Break-Audit QC Board
        qc_summary = {}
        html_path = ""
        if self.cfg.render_qc_boards:
            # Evaluate structural CAD recall against structural ink (excluding text boxes already exported to OCR_MTEXT!)
            from gad_hybrid.stage1_photometric_ocr import compute_local_ink_field
            q_struct, _ = compute_local_ink_field(s1.clean_for_vector, profile)
            gt_ink = (q_struct > 0.20).astype("uint8")
            qc_png = os.path.join(out_dir, f"{stem}_dxf_qc_board.png")
            qc_summary = render_coordinated_qc_board(
                dxf_path, active_bgr, qc_png, gt_ink_mask=gt_ink, mm_per_px=s5.mm_per_px
            )
        if self.cfg.export_html_viewer:
            html_path = os.path.join(out_dir, f"{stem}_dxf_viewer.html")
            export_interactive_html_dxf_viewer(dxf_path, active_bgr, html_path, mm_per_px=s5.mm_per_px)

        total_sec = time.time() - t0
        report = {
            "stem": stem,
            "input_shape": [int(bgr.shape[1]), int(bgr.shape[0])],
            "active_bbox": [rx0, ry0, rx1, ry1],
            "dxf_path": dxf_path,
            "html_viewer_path": html_path,
            "timings_sec": {
                "stage1": round(s1_sec, 2),
                "stage2": round(s2_sec, 2),
                "stage3": round(s3_sec, 2),
                "stage4": round(s4_sec, 2),
                "stage5": round(s5_sec, 2),
                "total": round(total_sec, 2),
            },
            "stage0_profile": profile.to_dict(),
            "stage1_stats": s1.stats,
            "stage2_stats": s2.stats,
            "stage3_stats": s3_stats,
            "stage4_stats": s4.stats,
            "stage5_dxf": {
                "mm_per_px": s5.mm_per_px,
                "scale_source": s5.scale_source,
                "entity_counts": s5.entity_counts,
                "layer_counts": s5.layer_counts,
                "audit_errors": s5.audit_errors,
                "roundtrip_max_err": s5.roundtrip_max_err,
            },
            "dxf_viewer_qc": qc_summary,
        }
        with open(os.path.join(out_dir, f"{stem}_report.json"), "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Railway Bridge GAD -> CAD DXF Pipeline")
    parser.add_argument("--input", "-i", required=True, help="Input raster image or directory of images")
    parser.add_argument("--output", "-o", required=True, help="Output directory for DXFs, QC boards & HTML viewers")
    parser.add_argument("--repos_root", default=os.environ.get("GAD_REPOS_ROOT", "/content/gad_prod/repos"))
    parser.add_argument("--force_track", choices=["clean_involution", "degraded_udf_hybrid"], default=None)
    parser.add_argument("--ocr_engine", choices=["rapidocr", "easyocr", "both"], default="rapidocr")
    parser.add_argument("--tile_size", type=int, default=512)
    parser.add_argument("--no_html", action="store_true")
    args = parser.parse_args()

    cfg = HybridConfig(
        repos_root=args.repos_root,
        force_track=args.force_track,
        ocr_engine=args.ocr_engine,
        tile_size=args.tile_size,
        export_html_viewer=not args.no_html,
    )
    pipe = GadHybridPipeline(cfg)

    if os.path.isdir(args.input):
        imgs = sorted(
            os.path.join(args.input, fn)
            for fn in os.listdir(args.input)
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"))
        )
    else:
        imgs = [args.input]

    all_reports = []
    for p in imgs:
        print(f"\n>>> Processing {os.path.basename(p)} ...")
        rep = pipe.run_image(p, args.output)
        all_reports.append(rep)
        qc = rep["dxf_viewer_qc"]
        print(
            f"    Track={rep['stage0_profile']['recommended_track']} | "
            f"Time={rep['timings_sec']['total']}s | "
            f"F1={qc.get('ink_f1_pct')}% (R={qc.get('ink_recall_pct')}% P={qc.get('ink_precision_pct')}%) | "
            f"L={qc.get('n_lines')} A={qc.get('n_arcs')} S={qc.get('n_splines')} T={qc.get('n_mtexts')} | "
            f"Breaks={qc.get('dangling_interior_pct')}% | AuditErr={rep['stage5_dxf']['audit_errors']}"
        )

    with open(os.path.join(args.output, "batch_summary.json"), "w", encoding="utf-8") as f:
        json.dump(all_reports, f, indent=2)


if __name__ == "__main__":
    main()
