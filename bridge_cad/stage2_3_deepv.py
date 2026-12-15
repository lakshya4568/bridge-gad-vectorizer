"""Stages 2 & 3: Pretrained DeepV ResNet18+Transformer + Complementary LSD Seeding +
Real DeepV Analytical Physics Refinement (arXiv:2003.05471v3 Eqs. 6-11, 28-47) on GPU.
"""

from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import cv2
import numpy as np
import torch

from refinement.our_refinement.optimization_classes import OptimizationLoop
from run_pipeline import preprocess_image, serialize
from util_files.structured_logging import get_pipeline_logger
from vectorization import load_model


def _extract_overlapping_patches(
    geom_u8: np.ndarray,
    patch_size: int = 64,
    step: int = 32,
    min_ink_px: int = 8,
) -> Tuple[np.ndarray, np.ndarray, Tuple[int, int]]:
    """Split ringing-free image into 50%-overlapping 64x64 patches, skipping empty patches."""
    H, W = geom_u8.shape
    pad_h = max(patch_size, ((H - patch_size + step - 1) // step) * step + patch_size)
    pad_w = max(patch_size, ((W - patch_size + step - 1) // step) * step + patch_size)
    canvas = np.full((pad_h, pad_w), 255, dtype=np.uint8)
    canvas[:H, :W] = geom_u8

    patches: List[np.ndarray] = []
    offsets: List[Tuple[int, int]] = []
    for y in range(0, pad_h - patch_size + 1, step):
        for x in range(0, pad_w - patch_size + 1, step):
            p = canvas[y : y + patch_size, x : x + patch_size]
            if int((p < 250).sum()) < min_ink_px:
                continue
            patches.append(p)
            offsets.append((y, x))

    patches_np = np.asarray(patches, dtype=np.float32)[..., None] if patches else np.zeros((0, patch_size, patch_size, 1), dtype=np.float32)
    offsets_np = np.asarray(offsets, dtype=np.int32) if offsets else np.zeros((0, 2), dtype=np.int32)
    return patches_np, offsets_np, (H, W)


def _complement_patch_with_lsd(
    patch_u8: np.ndarray,
    neural_lines: np.ndarray,
    lsd: cv2.LineSegmentDetector,
    n_slots: int = 14,
    reserve_reinit: int = 2,
) -> np.ndarray:
    """Combine confident pretrained DeepV predictions with LSD seeds on uncovered ink pixels.

    Leaves at least `reserve_reinit` collapsed slots (w = 2^-8) so DeepV's `reinit_excess_lines`
    can dynamically claim any remaining uncovered pixels during physics optimization.
    """
    init = np.zeros((n_slots, 5), dtype=np.float32)
    # Default collapsed placeholder (eligible for reinit_excess_lines)
    init[:, 0] = 32.0
    init[:, 1] = 32.0
    init[:, 2] = 33.0
    init[:, 3] = 33.0
    init[:, 4] = 2**-8

    kept: List[np.ndarray] = []
    cov = np.zeros((64, 64), dtype=np.uint8)

    for row in neural_lines:
        if row[5] <= 32.0:  # confidence <= 0.5 * 64
            continue
        x1, y1, x2, y2, w = [float(v) for v in row[:5]]
        if not all(math.isfinite(v) for v in (x1, y1, x2, y2, w)):
            continue
        if math.hypot(x2 - x1, y2 - y1) < 2.0 or w < 0.35:
            continue
        x1 = float(np.clip(x1, 0.0, 64.0))
        y1 = float(np.clip(y1, 0.0, 64.0))
        x2 = float(np.clip(x2, 0.0, 64.0))
        y2 = float(np.clip(y2, 0.0, 64.0))
        w = float(np.clip(w, 0.8, 8.0))
        kept.append(np.array([x1, y1, x2, y2, w], dtype=np.float32))
        cv2.line(cov, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), 1, max(3, int(round(w)) + 2))

    # Find uncovered ink pixels not hit by neural predictions
    ink = (patch_u8 < 185).astype(np.uint8)
    uncovered = (ink > 0) & (cov == 0)

    max_seeded = n_slots - reserve_reinit
    if len(kept) < max_seeded and int(uncovered.sum()) >= 6:
        # LSD detects sharp gradient transitions (two sides of a dark stroke); merge paired sides
        # or seed directly on stroke centerlines via distance transform ridges.
        segs = lsd.detect(patch_u8)[0]
        cands: List[Tuple[float, np.ndarray]] = []
        if segs is not None:
            for s in segs.reshape(-1, 4):
                sx1, sy1, sx2, sy2 = [float(v) for v in s]
                L = math.hypot(sx2 - sx1, sy2 - sy1)
                if L < 4.0:
                    continue
                # Shift edge segment 1 px inward toward darker side (true stroke center)
                dx, dy = (sx2 - sx1) / L, (sy2 - sy1) / L
                nx, ny = -dy, dx
                n_st = max(5, int(round(L)))
                ts = np.linspace(0.0, 1.0, n_st)
                xs = sx1 + ts * (sx2 - sx1)
                ys = sy1 + ts * (sy2 - sy1)

                def _mean_ink(ox: float, oy: float) -> float:
                    xi = np.clip(np.round(xs + ox).astype(int), 0, 63)
                    yi = np.clip(np.round(ys + oy).astype(int), 0, 63)
                    return float((255.0 - patch_u8[yi, xi]).mean())

                m_p = _mean_ink(nx, ny)
                m_m = _mean_ink(-nx, -ny)
                m_0 = _mean_ink(0.0, 0.0)
                if m_p > m_m and m_p > m_0:
                    sx1, sy1, sx2, sy2 = sx1 + nx, sy1 + ny, sx2 + nx, sy2 + ny
                elif m_m > m_p and m_m > m_0:
                    sx1, sy1, sx2, sy2 = sx1 - nx, sy1 - ny, sx2 - nx, sy2 - ny

                xi = np.clip(np.round(sx1 + ts * (sx2 - sx1)).astype(int), 0, 63)
                yi = np.clip(np.round(sy1 + ts * (sy2 - sy1)).astype(int), 0, 63)
                unc_hits = int(uncovered[yi, xi].sum())
                ink_frac = float((ink[yi, xi] > 0).mean())
                if unc_hits >= 3 and ink_frac >= 0.55:
                    cands.append((float(unc_hits) + 0.25 * L, np.array([sx1, sy1, sx2, sy2, 2.0], dtype=np.float32)))

        cands.sort(key=lambda t: t[0], reverse=True)
        for _, seg in cands:
            if len(kept) >= max_seeded:
                break
            # Verify still covers uncovered pixels (avoid adding both edges of the same stroke)
            n_st = max(5, int(round(math.hypot(seg[2] - seg[0], seg[3] - seg[1]))))
            ts = np.linspace(0.0, 1.0, n_st)
            xi = np.clip(np.round(seg[0] + ts * (seg[2] - seg[0])).astype(int), 0, 63)
            yi = np.clip(np.round(seg[1] + ts * (seg[3] - seg[1])).astype(int), 0, 63)
            if int(uncovered[yi, xi].sum()) < 3:
                continue
            kept.append(seg)
            cv2.line(
                cov,
                (int(round(seg[0])), int(round(seg[1]))),
                (int(round(seg[2])), int(round(seg[3]))),
                1,
                5,
            )
            uncovered = (ink > 0) & (cov == 0)

    for k, seg in enumerate(kept[:n_slots]):
        init[k] = seg
    return init


def _line_ink_support(line_xyw: np.ndarray, q_hat: np.ndarray) -> float:
    """Measure mean continuous ink density q_hat along a line segment's centerline (3x3 local max)."""
    H, W = q_hat.shape
    x1, y1, x2, y2 = float(line_xyw[0]), float(line_xyw[1]), float(line_xyw[2]), float(line_xyw[3])
    L = math.hypot(x2 - x1, y2 - y1)
    n_st = max(5, int(math.ceil(L * 1.25)))
    xs = np.clip(np.round(np.linspace(x1, x2, n_st)).astype(int), 0, W - 1)
    ys = np.clip(np.round(np.linspace(y1, y2, n_st)).astype(int), 0, H - 1)
    vals = []
    for y, x in zip(ys, xs):
        vals.append(float(q_hat[max(0, y - 1) : min(H, y + 2), max(0, x - 1) : min(W, x + 2)].max()))
    return float(np.mean(vals)) if vals else 0.0


def run_deepv_lines_and_physics(
    geom_u8: np.ndarray,
    model_spec_path: str,
    model_weights_path: str,
    device: torch.device,
    step: int = 32,
    n_neural: int = 10,
    n_slots: int = 14,
    opt_iters: int = 55,
    batch_size: int = 128,
    min_width: float = 0.45,
    min_len: float = 2.2,
    min_ink_support: float = 0.28,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Run Stage 2 (Pretrained DeepV ResNet18+Transformer + LSD complement) and
    Stage 3 (Real DeepV Analytical Physics Refinement Eqs. 6-11, 28-47) on GPU.

    Uses density-bucketed slot counts (6 slots for sparse patches <=4 seeds, 14 slots for
    dense steelwork joints) for ~3.5x faster GPU throughput AND dramatically fewer spare-slot lint flecks.
    """
    t0 = time.time()
    patches_np, offsets_np, (H, W) = _extract_overlapping_patches(geom_u8, patch_size=64, step=step)
    n_patches = len(patches_np)
    if n_patches == 0:
        return np.zeros((0, 5), dtype=np.float32), {"patches": 0}

    # Stage 2a: Pretrained ResNet18+Transformer inference
    model = load_model(model_spec_path).to(device)
    ckpt = serialize(torch.load(model_weights_path, map_location=device, weights_only=False))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    patch_inputs = preprocess_image(patches_np)
    neural_preds = np.zeros((n_patches, n_neural, 6), dtype=np.float32)
    with torch.no_grad():
        for b0 in range(0, n_patches, 256):
            b1 = min(b0 + 256, n_patches)
            out = model(patch_inputs[b0:b1].to(device).float(), n_neural)
            neural_preds[b0:b1] = out.detach().cpu().numpy() * 64.0
    t_nn = time.time() - t0

    # Stage 2b: Complementary LSD seeding on uncovered ink pixels + density bucketing
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    init_all = np.zeros((n_patches, n_slots, 5), dtype=np.float32)
    active_counts = np.zeros(n_patches, dtype=np.int32)
    for i in range(n_patches):
        p_u8 = np.clip(np.round(patches_np[i, :, :, 0]), 0, 255).astype(np.uint8)
        init_all[i] = _complement_patch_with_lsd(p_u8, neural_preds[i], lsd, n_slots=n_slots, reserve_reinit=2)
        active_counts[i] = int((init_all[i, :, 4] > 0.1).sum())
    t_seed = time.time() - t0 - t_nn

    # Stage 3: REAL DeepV Analytical Physics Refinement (Eqs. 6-11, 28-47) on GPU in density buckets
    t_ref0 = time.time()
    rasters_all = torch.from_numpy((255.0 - patches_np[..., 0]) / 255.0).float()
    refined_all = np.zeros_like(init_all)
    logger = get_pipeline_logger("bridge_cad.physics")

    sparse_idx = np.where(active_counts <= 4)[0]
    dense_idx = np.where(active_counts > 4)[0]
    print(f"  [Stage 3 GPU] Density buckets: {len(sparse_idx)} sparse (6 slots), {len(dense_idx)} dense ({n_slots} slots)", flush=True)

    for bucket_name, idxs, b_slots, b_sz in [
        ("sparse", sparse_idx, min(6, n_slots), min(256, batch_size * 2)),
        ("dense", dense_idx, n_slots, batch_size),
    ]:
        if len(idxs) == 0:
            continue
        for k0 in range(0, len(idxs), b_sz):
            k1 = min(k0 + b_sz, len(idxs))
            sel = idxs[k0:k1]
            loop = OptimizationLoop(rasters_all[sel], init_all[sel, :b_slots, :], device, "hard", logger)
            for it in range(opt_iters):
                loop.optimize_step(it)
            loop.finalize_result()
            refined_all[sel, :b_slots, :] = loop.get_final_result().detach().cpu().numpy()
            del loop
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"    [{bucket_name}] {k1}/{len(idxs)} patches refined ({time.time()-t_ref0:.1f}s)", flush=True)
    t_ref = time.time() - t_ref0

    # Assemble into global coordinates & filter collapsed / non-ink primitives
    q_hat = np.clip((255.0 - geom_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    global_lines: List[np.ndarray] = []
    for (oy, ox), patch_prims in zip(offsets_np, refined_all):
        for row in patch_prims:
            x1, y1, x2, y2, w = [float(v) for v in row]
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2, w)):
                continue
            if w < min_width:
                continue
            # Clip cleanly to patch [0, 64]
            x1c = float(np.clip(x1, 0.0, 64.0)) + ox
            y1c = float(np.clip(y1, 0.0, 64.0)) + oy
            x2c = float(np.clip(x2, 0.0, 64.0)) + ox
            y2c = float(np.clip(y2, 0.0, 64.0)) + oy
            # Clip to image bounds
            x1c = float(np.clip(x1c, 0.0, W - 1.0))
            y1c = float(np.clip(y1c, 0.0, H - 1.0))
            x2c = float(np.clip(x2c, 0.0, W - 1.0))
            y2c = float(np.clip(y2c, 0.0, H - 1.0))
            if math.hypot(x2c - x1c, y2c - y1c) < min_len:
                continue
            seg = np.array([x1c, y1c, x2c, y2c, w], dtype=np.float32)
            if _line_ink_support(seg, q_hat) >= min_ink_support:
                global_lines.append(seg)

    out_arr = np.asarray(global_lines, dtype=np.float32) if global_lines else np.zeros((0, 5), dtype=np.float32)
    stats = {
        "patches": float(n_patches),
        "t_neural_s": round(t_nn, 2),
        "t_seed_s": round(t_seed, 2),
        "t_physics_s": round(t_ref, 2),
        "raw_refined_lines": float(len(out_arr)),
    }
    return out_arr, stats


def run_deepv_incremental_on_changed_patches(
    new_geom_u8: np.ndarray,
    prev_geom_u8: np.ndarray,
    prev_global_lines: np.ndarray,
    model_spec_path: str,
    model_weights_path: str,
    device: torch.device,
    step: int = 32,
    n_neural: int = 10,
    n_slots: int = 14,
    opt_iters: int = 55,
    batch_size: int = 128,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Re-run DeepV Neural + Real Analytical Physics ONLY on 64x64 patches where Stage 1 changed!"""
    t0 = time.time()
    H, W = new_geom_u8.shape
    patch_size = 64
    pad_h = max(patch_size, ((H - patch_size + step - 1) // step) * step + patch_size)
    pad_w = max(patch_size, ((W - patch_size + step - 1) // step) * step + patch_size)
    c_new = np.full((pad_h, pad_w), 255, dtype=np.uint8)
    c_old = np.full((pad_h, pad_w), 255, dtype=np.uint8)
    c_new[:H, :W] = new_geom_u8
    c_old[:H, :W] = prev_geom_u8

    changed_patches, changed_offsets = [], []
    changed_mask = np.zeros((H, W), dtype=np.uint8)
    for y in range(0, pad_h - patch_size + 1, step):
        for x in range(0, pad_w - patch_size + 1, step):
            pn = c_new[y : y + patch_size, x : x + patch_size]
            po = c_old[y : y + patch_size, x : x + patch_size]
            if np.any(pn != po):
                changed_mask[y : min(H, y + patch_size), x : min(W, x + patch_size)] = 1
                if int((pn < 250).sum()) >= 8:
                    changed_patches.append(pn)
                    changed_offsets.append((y, x))

    print(f"  [Incremental GPU] {len(changed_patches)} changed patches to re-refine (reusing all unchanged patches!)", flush=True)

    # Keep previous refined lines whose midpoint lies OUTSIDE the changed patch regions
    q_hat = np.clip((255.0 - new_geom_u8.astype(np.float32)) / 255.0, 0.0, 1.0)
    kept_prev = []
    for ln in prev_global_lines:
        mx = int(np.clip(round(0.5 * (ln[0] + ln[2])), 0, W - 1))
        my = int(np.clip(round(0.5 * (ln[1] + ln[3])), 0, H - 1))
        if changed_mask[my, mx] == 0 and _line_ink_support(ln, q_hat) >= 0.28:
            kept_prev.append(ln)

    new_lines: List[np.ndarray] = []
    if changed_patches:
        patches_np = np.asarray(changed_patches, dtype=np.float32)[..., None]
        model = load_model(model_spec_path).to(device)
        ckpt = serialize(torch.load(model_weights_path, map_location=device, weights_only=False))
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        inp = preprocess_image(patches_np)
        preds = np.zeros((len(patches_np), n_neural, 6), dtype=np.float32)
        with torch.no_grad():
            for b0 in range(0, len(patches_np), 256):
                b1 = min(b0 + 256, len(patches_np))
                preds[b0:b1] = model(inp[b0:b1].to(device).float(), n_neural).detach().cpu().numpy() * 64.0

        lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
        init_all = np.zeros((len(patches_np), n_slots, 5), dtype=np.float32)
        for i in range(len(patches_np)):
            p_u8 = np.clip(np.round(patches_np[i, :, :, 0]), 0, 255).astype(np.uint8)
            init_all[i] = _complement_patch_with_lsd(p_u8, preds[i], lsd, n_slots=n_slots, reserve_reinit=2)

        rasters_t = torch.from_numpy((255.0 - patches_np[..., 0]) / 255.0).float()
        refined = np.zeros_like(init_all)
        logger = get_pipeline_logger("bridge_cad.physics_inc")
        for b0 in range(0, len(patches_np), batch_size):
            b1 = min(b0 + batch_size, len(patches_np))
            loop = OptimizationLoop(rasters_t[b0:b1], init_all[b0:b1], device, "hard", logger)
            for it in range(opt_iters):
                loop.optimize_step(it)
            loop.finalize_result()
            refined[b0:b1] = loop.get_final_result().detach().cpu().numpy()
            del loop
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        for (oy, ox), pr in zip(changed_offsets, refined):
            for row in pr:
                x1, y1, x2, y2, w = [float(v) for v in row]
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2, w)) or w < 0.45:
                    continue
                x1c = float(np.clip(np.clip(x1, 0.0, 64.0) + ox, 0.0, W - 1.0))
                y1c = float(np.clip(np.clip(y1, 0.0, 64.0) + oy, 0.0, H - 1.0))
                x2c = float(np.clip(np.clip(x2, 0.0, 64.0) + ox, 0.0, W - 1.0))
                y2c = float(np.clip(np.clip(y2, 0.0, 64.0) + oy, 0.0, H - 1.0))
                if math.hypot(x2c - x1c, y2c - y1c) < 2.2:
                    continue
                seg = np.array([x1c, y1c, x2c, y2c, w], dtype=np.float32)
                if _line_ink_support(seg, q_hat) >= 0.28:
                    new_lines.append(seg)

    combined = kept_prev + new_lines
    out_arr = np.asarray(combined, dtype=np.float32) if combined else np.zeros((0, 5), dtype=np.float32)
    return out_arr, {"changed_patches": float(len(changed_patches)), "t_inc_s": round(time.time() - t0, 2), "raw_refined_lines": float(len(out_arr))}
