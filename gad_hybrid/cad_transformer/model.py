"""CADTransUNet: Hierarchical Mix-Vision-Transformer (MiT-B3) + Full-Resolution Detail Skip Stem.

Combines:
  - Global self-attention across 512x512 CAD drawings via SegFormer MiT-B3 pyramid encoder
    (understands hatches vs structural lines, arrows attached to dimensions, dashed centerlines,
    and bridges structural girders straight underneath crossing text & faded dropouts)
  - Full-resolution 1x and 1/2x residual convolutional skip stem (preserves exact 1-px & 2-px
    parallel steel web plates with zero Transformer patch blur!)
  - 4 Joint Multi-Task CAD Heads:
      1. sem_logits: 8-class CAD semantic segmentation (BG, STRUCTURAL, ARC, CENTERLINE, DIM, ARROW, HATCH, TEXT)
      2. geo_out:    [clean_geo_logit (1-px unbroken centerline), clean_udf (sigmoid normalized distance field)]
      3. orient_out: L2-normalized [cos(2*theta), sin(2*theta)] stroke tangent field
      4. kp_logits:  3-ch keypoint heatmaps [L-corner, T/X-junction, Arrow-tip]
"""

from __future__ import annotations

from typing import Dict, List, Optional

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBNAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, k: int = 3, stride: int = 1, dilation: int = 1):
        super().__init__()
        pad = dilation * (k - 1) // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=stride, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResDetailBlock(nn.Module):
    """High-resolution residual block preserving thin 1-px / 2-px parallel CAD edges."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.c1 = ConvBNAct(in_ch, out_ch, k=3)
        self.c2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.c2(self.c1(x)) + self.skip(x))


class UpFuseBlock(nn.Module):
    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, light: bool = False):
        super().__init__()
        self.fuse = ConvBNAct(in_ch + skip_ch, out_ch, k=3) if light else ResDetailBlock(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([x, skip], dim=1))


class CADTransUNet(nn.Module):
    """Hybrid SegFormer MiT-B3 Transformer + Full-Res Skip UNet + 4-RoSy Frame Field (v2)."""

    def __init__(
        self,
        encoder_name: str = "mit_b3",
        encoder_weights: Optional[str] = "imagenet",
        num_classes: int = 8,
        orient_channels: int = 4,
    ):
        super().__init__()
        self.encoder_name = encoder_name
        self.num_classes = num_classes
        self.orient_channels = orient_channels

        # 1. Pretrained Hierarchical Vision Transformer Encoder (MiT-B3: [3, 0, 64, 128, 320, 512])
        self.encoder = smp.encoders.get_encoder(
            encoder_name,
            in_channels=3,
            depth=5,
            weights=encoder_weights,
        )
        enc_chs = list(self.encoder.out_channels)
        c4, c8, c16, c32 = enc_chs[2], enc_chs[3], enc_chs[4], enc_chs[5]

        # 2. Fast Full-Resolution 1x & 1/2x Detail Stem (cuDNN-fused BN -> ZERO patch blur on 1-2px steel webs!)
        self.stem_1x = ConvBNAct(3, 24, k=3)
        self.stem_2x = nn.Sequential(
            ConvBNAct(24, 40, k=3, stride=2),
            ConvBNAct(40, 40, k=3),
        )

        # 3. Transformer Pyramid Top-Down Decoder
        self.bottleneck = ConvBNAct(c32, 256, k=3)
        self.up16 = UpFuseBlock(256, c16, 192)
        self.up8 = UpFuseBlock(192, c8, 128)
        self.up4 = UpFuseBlock(128, c4, 96)
        self.up2 = UpFuseBlock(96, 40, 48, light=True)
        self.up1 = UpFuseBlock(48, 24, 32, light=True)

        # Multi-scale Transformer context injection into full-res feature map
        self.ctx_proj = ConvBNAct(96, 24, k=1)
        self.final_refine = ConvBNAct(32 + 24, 48, k=3)

        # 4. Specialized Multi-Task CAD Output Heads (crisp full-res projections)
        self.head_sem = nn.Sequential(ConvBNAct(48, 32, k=1), nn.Conv2d(32, num_classes, kernel_size=1))
        self.head_geo = nn.Sequential(ConvBNAct(48, 24, k=1), nn.Conv2d(24, 2, kernel_size=1))
        self.head_orient = nn.Sequential(ConvBNAct(48, 24, k=1), nn.Conv2d(24, orient_channels, kernel_size=1))
        self.head_kp = nn.Sequential(ConvBNAct(48, 24, k=1), nn.Conv2d(24, 3, kernel_size=1))
        nn.init.constant_(self.head_kp[-1].bias, -2.5)
        nn.init.constant_(self.head_geo[-1].bias[0], -2.0)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Full-res skip stem
        s1 = self.stem_1x(x)   # (B, 32, H, W)
        s2 = self.stem_2x(s1)  # (B, 48, H/2, W/2)

        # Vision Transformer hierarchical features
        feats = self.encoder(x)
        f4, f8, f16, f32 = feats[2], feats[3], feats[4], feats[5]

        d = self.bottleneck(f32)
        d = self.up16(d, f16)
        d = self.up8(d, f8)
        d4 = self.up4(d, f4)
        d2 = self.up2(d4, s2)
        d1 = self.up1(d2, s1)

        # Inject global stride-4 Transformer context cleanly into full-res features
        ctx = F.interpolate(self.ctx_proj(d4), size=d1.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.final_refine(torch.cat([d1, ctx], dim=1))

        sem_logits = self.head_sem(feat)
        geo_raw = self.head_geo(feat)
        geo_logit = geo_raw[:, 0:1]
        udf_pred = torch.sigmoid(geo_raw[:, 1:2])

        ori_raw = self.head_orient(feat)
        if self.orient_channels >= 4:
            # 4-RoSy Frame Field (CVPR 2021 / PolyVector):
            # Ch 0..1 = (cos2, sin2) via tanh so magnitude stays ~1 on straight spans AND drops -> 0 at 90-deg corners!
            # Ch 2..3 = (cos4, sin4) L2-normalized to unit circle everywhere (stays unit-length at 90-deg L/T/X corners!)
            ori_2 = torch.tanh(ori_raw[:, 0:2])
            ori_4 = F.normalize(ori_raw[:, 2:4], dim=1, eps=1e-5)
            ori_out = torch.cat([ori_2, ori_4], dim=1)
        else:
            ori_out = F.normalize(ori_raw, dim=1, eps=1e-5)

        kp_logits = self.head_kp(feat)

        return {
            "sem_logits": sem_logits,
            "geo_logit": geo_logit,
            "udf_pred": udf_pred,
            "orient": ori_out,
            "kp_logits": kp_logits,
        }


class CADMultiTaskLoss(nn.Module):
    """Balanced Multi-Task CAD Loss optimizing Semantic F1, Break-Free Centerlines, Orientation & Keypoints."""

    def __init__(self, class_weights: Optional[List[float]] = None):
        super().__init__()
        if class_weights is None:
            # Inverse-frequency boosted weights so rare critical CAD classes (ARC, CENTERLINE, DIM, ARROW, HATCH)
            # converge sharply from Epoch 1 instead of collapsing into STRUCTURAL!
            class_weights = [0.18, 1.15, 3.20, 3.20, 2.80, 2.80, 2.20, 1.10]
        self.register_buffer("cls_w", torch.tensor(class_weights, dtype=torch.float32))

    def _soft_dice_loss(self, logits: torch.Tensor, targets: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        C = logits.shape[1]
        one_hot = F.one_hot(targets.long(), num_classes=C).permute(0, 3, 1, 2).float()
        # Foreground classes 1..7 only (per-class mean Dice so tiny arrows/arcs matter equally!)
        dims = (0, 2, 3)
        inter = (probs[:, 1:] * one_hot[:, 1:]).sum(dim=dims)
        denom = probs[:, 1:].sum(dim=dims) + one_hot[:, 1:].sum(dim=dims)
        # Only average over classes present in batch to avoid noisy zero-support penalties
        present = one_hot[:, 1:].sum(dim=dims) > 5.0
        dice = (2.0 * inter + eps) / (denom + eps)
        if present.any():
            return 1.0 - dice[present].mean()
        return 1.0 - dice.mean()

    def _centernet_focal_loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Penalty-reduced focal loss for Gaussian CAD junction & arrow-tip heatmaps."""
        probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
        pos_mask = targets >= 0.75
        neg_mask = ~pos_mask
        neg_weights = torch.pow(1.0 - targets, 4.0)

        pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_mask.float()
        neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * neg_mask.float()

        num_pos = pos_mask.float().sum().clamp(min=1.0)
        return (pos_loss.sum() + neg_loss.sum()) / num_pos

    def forward(self, out: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        sem_gt = batch["sem"].long()        # (B, H, W)
        geo_gt = batch["geo"].float()       # (B, 1, H, W)
        udf_gt = batch["udf"].float()       # (B, 1, H, W)
        ori_gt = batch["orient"].float()    # (B, 2, H, W)
        kp_gt = batch["kp"].float()         # (B, 3, H, W)

        # 1. Semantic CAD Head: Class-weighted Focal CE + Foreground Soft Dice
        ce_raw = F.cross_entropy(out["sem_logits"], sem_gt, weight=self.cls_w, reduction="none")
        pt = torch.exp(-ce_raw)
        loss_sem_focal = (torch.pow(1.0 - pt, 1.5) * ce_raw).mean()
        loss_sem_dice = self._soft_dice_loss(out["sem_logits"], sem_gt)
        loss_sem = 1.2 * loss_sem_focal + 1.0 * loss_sem_dice

        # 2. Break-Free Clean Centerline + Continuous UDF Head
        # Boost weights on TEXT-overlapped lines (+12x) AND rare thin classes (ARC, CENTERLINE, DIMENSION +8x)
        # so clean_geo NEVER drops dimension bars, centerlines, or curves!
        text_overlap = (sem_gt == 7).unsqueeze(1).float() * geo_gt
        rare_geo = ((sem_gt == 2) | (sem_gt == 3) | (sem_gt == 4)).unsqueeze(1).float() * geo_gt
        geo_w = 1.0 + 9.0 * geo_gt + 8.0 * rare_geo + 12.0 * text_overlap
        loss_geo_bce = (F.binary_cross_entropy_with_logits(out["geo_logit"], geo_gt, reduction="none") * geo_w).mean()
        # Recall-biased Tversky Loss (alpha=0.30 FP, beta=0.70 FN) guarantees high clean_geo recall without thickening!
        geo_p = torch.sigmoid(out["geo_logit"])
        tp_g = (geo_p * geo_gt).sum()
        fp_g = (geo_p * (1.0 - geo_gt)).sum()
        fn_g = ((1.0 - geo_p) * geo_gt).sum()
        loss_geo_tversky = 1.0 - (tp_g + 1.0) / (tp_g + 0.30 * fp_g + 0.70 * fn_g + 1.0)

        # UDF loss weighted toward the 6-px tube near true lines
        udf_w = 1.0 + 4.5 * (udf_gt < 0.95).float()
        loss_udf = (F.smooth_l1_loss(out["udf_pred"], udf_gt, reduction="none", beta=0.05) * udf_w).mean()
        loss_geo = 0.85 * loss_geo_bce + 0.95 * loss_geo_tversky + 2.5 * loss_udf

        # 3. 4-RoSy Frame Field Orientation Head (CVPR 2021 / PolyVector Flow!)
        if out["orient"].shape[1] >= 4 and ori_gt.shape[1] >= 4:
            # 2-theta vector (drops -> (0,0) cleanly at 90-deg corners; unit vector along straight strokes)
            ori4_norm = ori_gt[:, 2:4].norm(dim=1, keepdim=True)
            ori_valid = ((ori4_norm > 0.35) | (geo_gt > 0.5)).float()
            ori_denom = ori_valid.sum().clamp(min=1.0)
            loss_ori_2 = (F.smooth_l1_loss(out["orient"][:, 0:2], ori_gt[:, 0:2], reduction="none", beta=0.1).sum(dim=1, keepdim=True) * ori_valid).sum() / ori_denom
            # 4-theta cross-field cosine alignment (stays unit length at EVERY straight edge AND 90-deg L/T/X corner!)
            ori4_valid = (ori4_norm > 0.35).float()
            ori4_denom = ori4_valid.sum().clamp(min=1.0)
            cos4 = (out["orient"][:, 2:4] * ori_gt[:, 2:4]).sum(dim=1, keepdim=True)
            loss_ori_4 = ((1.0 - cos4) * ori4_valid).sum() / ori4_denom
            loss_ori = loss_ori_2 + 0.85 * loss_ori_4
        else:
            ori_valid = (ori_gt[:, 0:2].norm(dim=1, keepdim=True) > 0.5).float()
            ori_denom = ori_valid.sum().clamp(min=1.0)
            cos_sim = (out["orient"][:, 0:2] * ori_gt[:, 0:2]).sum(dim=1, keepdim=True)
            loss_ori = ((1.0 - cos_sim) * ori_valid).sum() / ori_denom

        # 4. CAD Keypoint Heatmaps (L-corner, T/X-junction, Arrow-tip)
        loss_kp = self._centernet_focal_loss(out["kp_logits"], kp_gt)

        total = 1.5 * loss_sem + 1.4 * loss_geo + 0.5 * loss_ori + 0.35 * loss_kp
        return {
            "loss": total,
            "loss_sem": loss_sem.detach(),
            "loss_geo": loss_geo.detach(),
            "loss_ori": loss_ori.detach(),
            "loss_kp": loss_kp.detach(),
        }
