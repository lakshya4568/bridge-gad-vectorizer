"""Hybrid Railway Bridge GAD-to-CAD DXF Vectorization Pipeline (`gad_hybrid`).

Implements the research-backed 6-stage architecture:
  Stage 0: Sheet layout segmentation & scan-quality routing (Clean vs. Aged/Linen-Textured)
  Stage 1: Non-destructive red/color markup split, CC-safe multi-angle OCR + bridge masks, arrowheads
  Stage 2: Quality-routed native 1:1 tiled neural front-end (Involution CUDA FP16 + DeepSketch UDF + DeepLSD AF/DF)
  Stage 3: Seamless overlap-ribbon cross-tile vector stitching
  Stage 4: CAD primitive decomposition (LINE/ARC/CIRCLE/SPLINE), text-crossing & dropout beam healing,
           Vitruvion-inspired constrained geometric solver (Solve(P, C)), confidence gating
  Stage 5: Semantic layered AutoCAD R2010 DXF export, mm/px scale calibration & coordinated DXF viewer QC
"""

from gad_hybrid.config import HybridConfig

__all__ = ["HybridConfig"]
