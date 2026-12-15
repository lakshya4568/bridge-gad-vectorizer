"""Training Loop for CADTransUNet (SegFormer MiT-B3 + Full-Res Skip UNet) on Colab L4/A100 GPU.

Features:
  - Native BF16 mixed-precision training on L4/A100 Tensor Cores
  - On-the-fly realistic scan/pixelation/grayscale/aged-linen degradation + exact dihedral aug
  - Strict sheet-level unseen validation with PER-CLASS CAD IoU & F1 (STRUCTURAL, ARC, CENTERLINE,
    DIMENSION, ARROW, HATCH, TEXT) + Clean Centerline Continuity F1
  - Visual validation comparison boards saved every 5 epochs for eye-ball inspection!
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import time
from typing import Dict, List

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from gad_hybrid.cad_transformer.dataset_builder import CLASS_NAMES, NUM_CLASSES
from gad_hybrid.cad_transformer.degradation import apply_exact_dihedral_aug, degrade_cad_tile
from gad_hybrid.cad_transformer.model import CADMultiTaskLoss, CADTransUNet

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]

VIS_COLORS = np.array([
    [12, 16, 24],     # 0 BG
    [245, 247, 252],  # 1 STRUCTURAL - white
    [255, 65, 65],    # 2 ARC_CIRCLE - red
    [56, 189, 248],   # 3 CENTERLINE - cyan
    [74, 222, 128],   # 4 DIMENSION - green
    [250, 204, 21],   # 5 ARROW - yellow
    [251, 146, 60],   # 6 HATCH - orange
    [96, 165, 250],   # 7 TEXT - blue
], dtype=np.uint8)


class CADTileDataset(Dataset):
    def __init__(self, tile_dir: str, is_val: bool = False):
        self.paths = sorted(glob.glob(os.path.join(tile_dir, "*.npz")))
        if not self.paths:
            raise RuntimeError(f"No .npz tiles found in {tile_dir}")
        self.is_val = is_val

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        d = np.load(self.paths[idx])
        rgb = d["rgb"]
        sem = d["sem"]
        geo = d["geo"]
        udf = d["udf"].astype(np.float32)
        orient = d["orient"].astype(np.float32)
        kp = d["kp"].astype(np.float32) / 255.0

        rng = random.Random(100000 + idx) if self.is_val else random.Random()
        if not self.is_val:
            rgb, sem, geo, udf, orient, kp = apply_exact_dihedral_aug(rgb, sem, geo, udf, orient, kp, rng)

        deg_rgb = degrade_cad_tile(rgb, rng, is_val=self.is_val)
        x = (deg_rgb.astype(np.float32).transpose(2, 0, 1) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD

        return {
            "x": torch.from_numpy(x.copy()),
            "sem": torch.from_numpy(sem.astype(np.int64).copy()),
            "geo": torch.from_numpy(geo[None].astype(np.float32).copy()),
            "udf": torch.from_numpy(udf[None].copy()),
            "orient": torch.from_numpy(orient.copy()),
            "kp": torch.from_numpy(kp.copy()),
        }


@torch.no_grad()
def evaluate_and_visualize(
    model: CADTransUNet,
    val_loader: DataLoader,
    criterion: CADMultiTaskLoss,
    device: torch.device,
    use_bf16: bool,
    vis_out_path: str | None = None,
) -> Dict:
    model.eval()
    conf = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    geo_tp, geo_fp, geo_fn = 0, 0, 0
    val_losses = []
    vis_rows = []

    for b_idx, batch in enumerate(val_loader):
        x = batch["x"].to(device, non_blocking=True)
        b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
            out = model(x)
            losses = criterion(out, b_dev)
        val_losses.append(float(losses["loss"].item()))

        pred_sem = out["sem_logits"].argmax(dim=1).cpu().numpy()
        gt_sem = batch["sem"].numpy()
        # Fast confusion matrix accumulation
        flat = gt_sem.ravel() * NUM_CLASSES + pred_sem.ravel()
        conf += np.bincount(flat, minlength=NUM_CLASSES * NUM_CLASSES).reshape(NUM_CLASSES, NUM_CLASSES)

        # Clean centerline F1
        pred_geo = (torch.sigmoid(out["geo_logit"][:, 0].float()) > 0.45).cpu().numpy()
        gt_geo = (batch["geo"][:, 0] > 0.5).numpy()
        geo_tp += int((pred_geo & gt_geo).sum())
        geo_fp += int((pred_geo & (~gt_geo)).sum())
        geo_fn += int(((~pred_geo) & gt_geo).sum())

        if vis_out_path and len(vis_rows) < 4 and b_idx < 4:
            inp_rgb = np.clip((batch["x"][0].float().numpy() * IMAGENET_STD + IMAGENET_MEAN).transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            gt_vis = VIS_COLORS[gt_sem[0]]
            pr_vis = VIS_COLORS[pred_sem[0]]
            geo_p = (torch.sigmoid(out["geo_logit"][0, 0].float()).cpu().numpy() * 255.0).astype(np.uint8)
            geo_vis = cv2.applyColorMap(geo_p, cv2.COLORMAP_INFERNO)[:, :, ::-1]
            vis_rows.append(np.concatenate([inp_rgb, gt_vis, pr_vis, geo_vis], axis=1))

    if vis_out_path and vis_rows:
        os.makedirs(os.path.dirname(vis_out_path), exist_ok=True)
        board = np.concatenate(vis_rows, axis=0)
        cv2.imwrite(vis_out_path, board[:, :, ::-1])

    per_cls = {}
    fg_f1s = []
    fg_ious = []
    for c in range(NUM_CLASSES):
        tp = float(conf[c, c])
        fp = float(conf[:, c].sum() - tp)
        fn = float(conf[c, :].sum() - tp)
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1 = 2.0 * tp / max(1.0, 2.0 * tp + fp + fn)
        iou = tp / max(1.0, tp + fp + fn)
        per_cls[CLASS_NAMES[c]] = {
            "iou": round(iou * 100.0, 2),
            "f1": round(f1 * 100.0, 2),
            "prec": round(prec * 100.0, 2),
            "rec": round(rec * 100.0, 2),
        }
        if c >= 1:
            fg_f1s.append(f1 * 100.0)
            fg_ious.append(iou * 100.0)

    geo_f1 = 2.0 * geo_tp / max(1.0, 2.0 * geo_tp + geo_fp + geo_fn) * 100.0
    geo_rec = geo_tp / max(1.0, geo_tp + geo_fn) * 100.0
    return {
        "val_loss": round(float(np.mean(val_losses)), 4),
        "fg_mF1": round(float(np.mean(fg_f1s)), 2),
        "fg_mIoU": round(float(np.mean(fg_ious)), 2),
        "geo_F1": round(geo_f1, 2),
        "geo_rec": round(geo_rec, 2),
        "per_class": per_cls,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--encoder", default="mit_b3")
    ap.add_argument("--orient-channels", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--init-from", default=None, help="Warm-start shape-matching weights from an earlier round checkpoint")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    torch.backends.cudnn.benchmark = True

    train_ds = CADTileDataset(os.path.join(args.data_root, "train"), is_val=False)
    val_ds = CADTileDataset(os.path.join(args.data_root, "val"), is_val=True)
    print(f"Dataset ready: {len(train_ds)} train tiles | {len(val_ds)} val tiles | GPU={torch.cuda.get_device_name(0)} BF16={use_bf16}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=True, drop_last=True, persistent_workers=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=max(2, args.workers // 2), pin_memory=True, persistent_workers=True,
    )

    model = CADTransUNet(
        encoder_name=args.encoder,
        encoder_weights="imagenet",
        num_classes=NUM_CLASSES,
        orient_channels=args.orient_channels,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: CADTransUNet-v2({args.encoder}, orient_ch={args.orient_channels}) | Params: {n_params:.1f}M", flush=True)

    criterion = CADMultiTaskLoss().to(device)

    # Discriminative LRs: lower LR for pretrained Transformer encoder, higher LR for full-res stem + heads
    enc_params = list(model.encoder.parameters())
    enc_ids = set(id(p) for p in enc_params)
    dec_params = [p for p in model.parameters() if id(p) not in enc_ids]
    optimizer = torch.optim.AdamW([
        {"params": enc_params, "lr": args.lr * 0.35},
        {"params": dec_params, "lr": args.lr},
    ], weight_decay=1e-2)

    steps_per_epoch = max(1, len(train_loader) // max(1, int(args.grad_accum)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[args.lr * 0.45, args.lr * 1.25],
        epochs=args.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=0.15,
        div_factor=8.0,
        final_div_factor=40.0,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=not use_bf16)

    start_ep = 1
    best_score = -1.0
    history = []
    if args.init_from and os.path.exists(args.init_from) and not (args.resume and os.path.exists(args.resume)):
        ck = torch.load(args.init_from, map_location=device)
        src = ck["model"]
        dst = model.state_dict()
        loaded, skipped = [], []
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                loaded.append(k)
            else:
                skipped.append(k)
        model.load_state_dict(dst)
        print(f"Warm-started from {args.init_from}: loaded {len(loaded)} tensors, skipped {len(skipped)} ({skipped})", flush=True)

    if args.resume and os.path.exists(args.resume):
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        start_ep = ck.get("epoch", 0) + 1
        best_score = ck.get("best_score", -1.0)
        print(f"Resumed from {args.resume} at epoch {start_ep} (best_score={best_score:.2f})", flush=True)

    for ep in range(start_ep, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_tot, tr_sem, tr_geo, tr_ori, tr_kp = 0.0, 0.0, 0.0, 0.0, 0.0
        optimizer.zero_grad(set_to_none=True)
        accum = max(1, int(args.grad_accum))
        for step, batch in enumerate(train_loader, 1):
            x = batch["x"].to(device, non_blocking=True)
            b_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16):
                out = model(x)
                losses = criterion(out, b_dev)
                loss = losses["loss"] / accum

            if use_bf16:
                loss.backward()
            else:
                scaler.scale(loss).backward()

            if step % accum == 0 or step == len(train_loader):
                if use_bf16:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                else:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if scheduler._step_count < scheduler.total_steps:
                    scheduler.step()

            tr_tot += float(losses["loss"].item())
            tr_sem += float(losses["loss_sem"].item())
            tr_geo += float(losses["loss_geo"].item())
            tr_ori += float(losses["loss_ori"].item())
            tr_kp += float(losses["loss_kp"].item())
            if step % 150 == 0:
                print(f"  ep {ep:02d} step {step:4d}/{len(train_loader)} ({time.time()-t0:.0f}s) loss={tr_tot/step:.3f} (sem={tr_sem/step:.2f} geo={tr_geo/step:.2f})", flush=True)

        nb = len(train_loader)
        vis_p = os.path.join(args.out_dir, f"val_vis_ep{ep:02d}.png") if (ep in (1, 2, 4, 6, args.epochs)) else None
        val_m = evaluate_and_visualize(model, val_loader, criterion, device, use_bf16, vis_out_path=vis_p)
        dt = time.time() - t0

        score = 0.65 * val_m["fg_mF1"] + 0.35 * val_m["geo_F1"]
        pc = val_m["per_class"]
        print(
            f"[EP {ep:02d}/{args.epochs}] {dt:.1f}s | tr={tr_tot/nb:.3f} (sem={tr_sem/nb:.2f} geo={tr_geo/nb:.2f} ori={tr_ori/nb:.2f} kp={tr_kp/nb:.2f}) | "
            f"VAL fg_mF1={val_m['fg_mF1']:.1f}% fg_mIoU={val_m['fg_mIoU']:.1f}% geoF1={val_m['geo_F1']:.1f}% (rec={val_m['geo_rec']:.1f}%) | "
            f"STR={pc['STRUCTURAL_LINE']['f1']:.1f} ARC={pc['ARC_CIRCLE_CURVE']['f1']:.1f} "
            f"CL={pc['CENTERLINE_DASHED']['f1']:.1f} DIM={pc['DIMENSION_LINE']['f1']:.1f} "
            f"ARR={pc['ARROWHEAD_TICK']['f1']:.1f} HAT={pc['HATCH']['f1']:.1f} TXT={pc['TEXT_ANNOTATION']['f1']:.1f}",
            flush=True,
        )

        rec = {"epoch": ep, "train_loss": round(tr_tot / nb, 4), "score": round(score, 2), **val_m}
        history.append(rec)
        with open(os.path.join(args.out_dir, "train_history.json"), "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        ckpt = {
            "epoch": ep,
            "encoder": args.encoder,
            "orient_channels": args.orient_channels,
            "num_classes": NUM_CLASSES,
            "class_names": CLASS_NAMES,
            "best_score": max(best_score, score),
            "metrics": val_m,
            "model": model.state_dict(),
        }
        torch.save(ckpt, os.path.join(args.out_dir, "latest.pt"))
        if score > best_score:
            best_score = score
            torch.save(ckpt, os.path.join(args.out_dir, "best_cad_transunet.pt"))
            print(f"  >>> NEW BEST CHECKPOINT saved! score={best_score:.2f} (fg_mF1={val_m['fg_mF1']:.1f}%, geoF1={val_m['geo_F1']:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
