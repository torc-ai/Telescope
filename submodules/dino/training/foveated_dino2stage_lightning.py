# Copyright 2026 Torc Robotics, Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
PyTorch Lightning module for **2-stage foveated training** with a *vanilla* DINO detector
(i.e. standard DINO backbone, not SAM3 backbone).

Stage 1: Downsample HR image -> foveation network -> foveation parameters.
Stage 2: Warp HR image with hyperbolic foveation -> resize -> run DINO detector.

Training is done in the *warped* coordinate system by warping GT boxes forward.
Evaluation/mAP collection is done in the *original* coordinate system by unwarping
predicted boxes back to the original image.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor

from util.box_ops import box_cxcywh_to_xyxy, box_iou
from util.get_param_dicts import get_param_dict
from util.misc import nested_tensor_from_tensor_list

from training.foveated_dino_module import FoveationMLP
from training.foveation_utils import mean_var_to_foveation_params_tensors
from training.hyper_fov import (
    transform_image_batch,
    transform_boxes_tangent_batch,
    boxes_tangent_to_magnitude_batch,
    boxes_magnitude_to_tangent_batch,
    inverse_transform_boxes_tangent_batch,
)

# ImageNet normalization for standard DINO (Swin / ConvNeXt / ResNet).
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Keys whose sum is logged as train/detr_losses and val/detr_losses
DETR_LOSS_KEYS = frozenset(
    {
        "loss_bbox",
        "loss_bbox_0",
        "loss_bbox_1",
        "loss_bbox_2",
        "loss_bbox_3",
        "loss_bbox_4",
        "loss_ce",
        "loss_ce_0",
        "loss_ce_1",
        "loss_ce_2",
        "loss_ce_3",
        "loss_ce_4",
        "loss_giou",
        "loss_giou_0",
        "loss_giou_1",
        "loss_giou_2",
        "loss_giou_3",
        "loss_giou_4",
    }
)


def _batch_to_targets_list(
    boxes: Tensor,  # (B, max_N, 4)
    labels: Tensor,  # (B, max_N)
    num_boxes: Tensor,  # (B,)
    device: torch.device,
) -> List[Dict[str, Tensor]]:
    targets: List[Dict[str, Tensor]] = []
    B = boxes.size(0)
    for i in range(B):
        n = int(num_boxes[i].item())
        targets.append({"boxes": boxes[i, :n].to(device), "labels": labels[i, :n].to(device)})
    return targets


def _warp_boxes_axis_aligned_approx(
    boxes_euclid: Tensor,  # (B, N, 4) normalized cx,cy,w,h in original image
    num_boxes: Tensor,  # (B,)
    origin: Tensor,  # (B,2) in [0,1]
    radius: Tensor,  # (B,)
    alpha: Tensor,  # (B,)
    p: Tensor,  # (B,)
    width: int,
    height: int,
) -> Tensor:
    """
    Warp Euclidean axis-aligned boxes into the foveated (warped) image space.

    The foveation transform is nonlinear; an axis-aligned rectangle becomes a curved
    quadrilateral in general. We approximate the warped target for DETR/DINO (which
    expects axis-aligned boxes) by mapping the box center and local tangents via
    the Jacobian, then converting to an axis-aligned box using tangent magnitudes.
    """
    boxes_tan = transform_boxes_tangent_batch(
        boxes_euclid,
        num_boxes=num_boxes,
        width=width,
        height=height,
        origin=origin,
        radius=radius,
        alpha=alpha,
        p=p,
    )  # (B, N, 6) in pixels: [cx', cy', tx_x, tx_y, ty_x, ty_y]
    boxes_mag = boxes_tangent_to_magnitude_batch(boxes_tan)  # (B, N, 4) in pixels: [cx', cy', |tx|, |ty|]
    cxp = boxes_mag[:, :, 0] / (width - 1)
    cyp = boxes_mag[:, :, 1] / (height - 1)
    w_norm = (2.0 * boxes_mag[:, :, 2] / (width - 1)).clamp(min=0.0, max=1.0)
    h_norm = (2.0 * boxes_mag[:, :, 3] / (height - 1)).clamp(min=0.0, max=1.0)
    out = torch.stack([cxp, cyp, w_norm, h_norm], dim=-1).clamp(0.0, 1.0)
    return out


def _unwarp_pred_boxes_axis_aligned_approx(
    boxes_warped: Tensor,  # (B, N, 4) normalized cx,cy,w,h in warped image
    origin: Tensor,  # (B,2)
    radius: Tensor,  # (B,)
    alpha: Tensor,  # (B,)
    p: Tensor,  # (B,)
    width: int,
    height: int,
) -> Tensor:
    """
    Approximate inverse map of warped axis-aligned boxes back to original space.

    We treat the warped axis-aligned box as tangent-magnitude params at the warped
    center and invert using the inverse Jacobian + inverse center mapping.
    """
    if boxes_warped.numel() == 0:
        return boxes_warped.new_zeros((boxes_warped.shape[0], boxes_warped.shape[1], 4))
    cxp = boxes_warped[:, :, 0] * (width - 1)
    cyp = boxes_warped[:, :, 1] * (height - 1)
    m_tx = 0.5 * boxes_warped[:, :, 2] * (width - 1)
    m_ty = 0.5 * boxes_warped[:, :, 3] * (height - 1)
    boxes_mag = torch.stack([cxp, cyp, m_tx, m_ty], dim=-1)
    boxes_tan = boxes_magnitude_to_tangent_batch(
        boxes_mag,
        width=width,
        height=height,
        origin=origin,
        radius=radius,
        alpha=alpha,
        p=p,
    )
    boxes_orig = inverse_transform_boxes_tangent_batch(
        boxes_tan,
        width=width,
        height=height,
        origin=origin,
        radius=radius,
        alpha=alpha,
        p=p,
    )
    return boxes_orig


class FoveatedDINO2StageVanillaLightningModule(pl.LightningModule):
    """
    2-stage Lightning module:
    - stage 1: foveation network predicts foveation parameters from downsampled input
    - stage 2: warp HR image -> resize -> standard DINO detector
    """

    def __init__(
        self,
        foveation_net: nn.Module,
        dino_model: nn.Module,
        criterion: nn.Module,
        foveation_mlp: nn.Module,
        postprocessors: Optional[Dict[str, Any]] = None,
        args: Optional[Any] = None,
        foveation_net_size: int = 1008,
        model_size: int = 1024,
        train_foveation_net: bool = False,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 5,
        max_epochs: int = 50,
        use_dn: bool = True,
        amp: bool = False,
        collect_mAP_predictions: bool = False,
        radius_scale: float = 2.0,
        fov_alpha: float = 2.0,
        fov_p: float = 2.0,
    ):
        super().__init__()
        self.save_hyperparameters(
            ignore=["foveation_net", "dino_model", "criterion", "foveation_mlp", "postprocessors", "args"]
        )
        self.foveation_net = foveation_net
        self.dino_model = dino_model
        self.criterion = criterion
        self.foveation_mlp = foveation_mlp
        self.postprocessors = postprocessors or {}
        self.args = args
        self.use_dn = use_dn
        self.amp = amp
        self.collect_mAP_predictions = collect_mAP_predictions
        self._mAP_predictions: List[Dict[str, Tensor]] = []
        self._mAP_targets: List[Dict[str, Any]] = []

        if args is not None:
            self.use_dn = getattr(args, "use_dn", self.use_dn)

        if not train_foveation_net:
            for p in self.foveation_net.parameters():
                p.requires_grad_(False)
            self.foveation_net.eval()

        # Stage-1 (foveation net): SAM3-style normalization [0,1] -> mean=0.5 std=0.5
        self.register_buffer("_img_mean_cs", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_img_std_cs", torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1), persistent=False)
        # Stage-2 (vanilla DINO): ImageNet normalization
        self.register_buffer("_img_mean_dino", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("_img_std_dino", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def _preprocess_foveation_net(self, images: Tensor) -> Tensor:
        return (images - self._img_mean_cs) / self._img_std_cs

    def _preprocess_dino(self, images: Tensor) -> Tensor:
        return (images - self._img_mean_dino) / self._img_std_dino

    def _run_stage1(self, images_hr: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        img_ds = F.interpolate(
            images_hr,
            size=(self.hparams.foveation_net_size, self.hparams.foveation_net_size),
            mode="bilinear",
            align_corners=False,
        )
        img_ds = self._preprocess_foveation_net(img_ds)
        with torch.no_grad() if not self.hparams.train_foveation_net else torch.enable_grad():
            out_cs = self.foveation_net(img_ds)
        mean_xy = out_cs["mean_xy"]
        var_xy = out_cs["var_xy"]
        origin, radius, alpha_t, p_t = mean_var_to_foveation_params_tensors(
            mean_xy,
            var_xy,
            radius_scale=self.hparams.radius_scale,
            alpha=self.hparams.fov_alpha,
            p=self.hparams.fov_p,
        )
        return origin, radius, alpha_t, p_t

    def _run_stage2(
        self,
        images_hr: Tensor,
        origin: Tensor,
        radius: Tensor,
        alpha_t: Tensor,
        p_t: Tensor,
        foveation_params_4d: Tensor,
        targets: Optional[List[Dict[str, Tensor]]],
    ) -> Dict[str, Tensor]:
        foveated = transform_image_batch(images_hr, origin, radius, alpha_t, p_t, edge_mode="border")
        img_model = F.interpolate(
            foveated,
            size=(self.hparams.model_size, self.hparams.model_size),
            mode="bilinear",
            align_corners=False,
        )
        img_model = self._preprocess_dino(img_model)
        samples = nested_tensor_from_tensor_list([img_model[i] for i in range(img_model.size(0))]).to(img_model.device)

        tgt_embedding = self.foveation_mlp(foveation_params_4d)
        with torch.cuda.amp.autocast(enabled=self.amp):
            if self.training and self.use_dn and targets is not None:
                outputs = self.dino_model(samples, targets, tgt_embedding=tgt_embedding)
            else:
                outputs = self.dino_model(samples, tgt_embedding=tgt_embedding)
        return outputs

    def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
        device = self.device
        images_hr = batch["images"].to(device)
        boxes = batch["boxes"].to(device)
        labels = batch["labels"].to(device)
        num_boxes = batch["num_boxes"].to(device)

        B, _, H, W = images_hr.shape
        origin, radius, alpha_t, p_t = self._run_stage1(images_hr)

        # Build 4D params embedding for the DINO transformer queries: (ox, oy, radius, alpha)
        foveation_params_4d = torch.cat([origin, radius.unsqueeze(1), alpha_t.unsqueeze(1)], dim=1)

        # Warp GT boxes forward into warped space for computing DETR losses.
        warped_boxes = _warp_boxes_axis_aligned_approx(
            boxes_euclid=boxes,
            num_boxes=num_boxes,
            origin=origin,
            radius=radius,
            alpha=alpha_t,
            p=p_t,
            width=W,
            height=H,
        )
        warped_targets = _batch_to_targets_list(warped_boxes, labels, num_boxes, device)

        outputs = self._run_stage2(
            images_hr=images_hr,
            origin=origin,
            radius=radius,
            alpha_t=alpha_t,
            p_t=p_t,
            foveation_params_4d=foveation_params_4d,
            targets=warped_targets,
        )

        loss_dict = self.criterion(outputs, warped_targets)
        weight_dict = self.criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        for k, v in loss_dict.items():
            if k in weight_dict:
                self.log(f"train/{k}", v, prog_bar=False, sync_dist=True)
        detr_losses = sum(loss_dict[k] for k in DETR_LOSS_KEYS if k in loss_dict)
        self.log("train/detr_losses", detr_losses, prog_bar=False, sync_dist=True)
        self.log("train/loss", losses, prog_bar=True, sync_dist=True)
        return losses

    def validation_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Dict[str, Tensor]:
        device = self.device
        images_hr = batch["images"].to(device)
        boxes = batch["boxes"].to(device)
        labels = batch["labels"].to(device)
        num_boxes = batch["num_boxes"].to(device)

        B, _, H, W = images_hr.shape
        origin, radius, alpha_t, p_t = self._run_stage1(images_hr)
        foveation_params_4d = torch.cat([origin, radius.unsqueeze(1), alpha_t.unsqueeze(1)], dim=1)

        warped_boxes = _warp_boxes_axis_aligned_approx(
            boxes_euclid=boxes,
            num_boxes=num_boxes,
            origin=origin,
            radius=radius,
            alpha=alpha_t,
            p=p_t,
            width=W,
            height=H,
        )
        warped_targets = _batch_to_targets_list(warped_boxes, labels, num_boxes, device)

        outputs = self._run_stage2(
            images_hr=images_hr,
            origin=origin,
            radius=radius,
            alpha_t=alpha_t,
            p_t=p_t,
            foveation_params_4d=foveation_params_4d,
            targets=None,
        )

        loss_dict = self.criterion(outputs, warped_targets)
        weight_dict = self.criterion.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        if self.collect_mAP_predictions:
            self._last_outputs = outputs
            self._last_fov = (origin.detach(), radius.detach(), alpha_t.detach(), p_t.detach())

        for k, v in loss_dict.items():
            if k in weight_dict:
                self.log(f"val/{k}", v, prog_bar=False, sync_dist=True)
        detr_losses = sum(loss_dict[k] for k in DETR_LOSS_KEYS if k in loss_dict)
        self.log("val/detr_losses", detr_losses, prog_bar=False, sync_dist=True)
        self.log("val/loss", losses, prog_bar=True, sync_dist=True)

        self._compute_metrics(outputs, warped_boxes, warped_targets, device)
        return {"val_loss": losses}

    def _compute_metrics(
        self,
        outputs: Dict[str, Tensor],
        warped_boxes_padded: Tensor,
        warped_targets: List[Dict[str, Tensor]],
        device: torch.device,
    ) -> None:
        pred_logits = outputs["pred_logits"].sigmoid()
        pred_boxes = outputs["pred_boxes"]
        B = pred_logits.size(0)
        total_tp = total_fp = total_fn = 0
        # Compute simple F1@0.5 in warped space to track training sanity.
        for b in range(B):
            pred_scores, pred_classes = pred_logits[b].max(dim=-1)
            mask = pred_scores > 0.5
            pred_boxes_b = pred_boxes[b][mask]
            pred_classes_b = pred_classes[mask]
            gt = warped_targets[b]
            gt_boxes = gt["boxes"]
            gt_labels = gt["labels"]
            n_gt = gt_boxes.size(0)
            if n_gt == 0:
                total_fp += pred_boxes_b.size(0)
                continue
            if pred_boxes_b.size(0) == 0:
                total_fn += n_gt
                continue
            pred_xyxy = box_cxcywh_to_xyxy(pred_boxes_b)
            gt_xyxy = box_cxcywh_to_xyxy(gt_boxes)
            iou, _ = box_iou(pred_xyxy, gt_xyxy)
            matched_gt = set()
            for i in range(pred_boxes_b.size(0)):
                max_iou_val, max_idx = iou[i].max(0)
                if max_iou_val > 0.5 and max_idx.item() not in matched_gt:
                    if pred_classes_b[i] == gt_labels[max_idx]:
                        total_tp += 1
                        matched_gt.add(max_idx.item())
                    else:
                        total_fp += 1
                else:
                    total_fp += 1
            total_fn += n_gt - len(matched_gt)
        precision = total_tp / (total_tp + total_fp + 1e-6)
        recall = total_tp / (total_tp + total_fn + 1e-6)
        f1 = 2 * precision * recall / (precision + recall + 1e-6)
        self.log("val/precision@0.5", precision, sync_dist=True)
        self.log("val/recall@0.5", recall, sync_dist=True)
        self.log("val/f1@0.5", f1, sync_dist=True)

    def on_test_start(self) -> None:
        if self.collect_mAP_predictions:
            self._mAP_predictions = []
            self._mAP_targets = []

    def test_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Dict[str, Tensor]:
        out = self.validation_step(batch, batch_idx)
        if self.collect_mAP_predictions and hasattr(self, "_last_outputs") and hasattr(self, "_last_fov"):
            self._collect_mAP_batch(self._last_outputs, self._last_fov, batch)
        return out

    def _collect_mAP_batch(
        self,
        outputs: Dict[str, Tensor],
        fov: Tuple[Tensor, Tensor, Tensor, Tensor],
        batch: Dict[str, Tensor],
    ) -> None:
        from training.eval_utils import compute_distance

        origin, radius, alpha_t, p_t = fov
        num_classes = getattr(self.args, "num_classes", 9) if self.args else 9
        pred_logits = outputs["pred_logits"].sigmoid()
        pred_boxes_warped = outputs["pred_boxes"]
        B = pred_logits.size(0)
        num_boxes = batch["num_boxes"]
        boxes_gt = batch["boxes"]
        labels_gt = batch["labels"]
        H = batch["images"].shape[2]
        W = batch["images"].shape[3]
        target_size = H

        # Unwarp all predicted boxes back to original space for COCO-style mAP.
        pred_boxes_orig = _unwarp_pred_boxes_axis_aligned_approx(
            boxes_warped=pred_boxes_warped,
            origin=origin.to(pred_boxes_warped.device),
            radius=radius.to(pred_boxes_warped.device),
            alpha=alpha_t.to(pred_boxes_warped.device),
            p=p_t.to(pred_boxes_warped.device),
            width=W,
            height=H,
        )

        for b in range(B):
            pred_scores, pred_classes = pred_logits[b].max(dim=-1)
            mask = (pred_scores > 0.3) & (pred_classes < num_classes)
            self._mAP_predictions.append(
                {
                    "boxes": pred_boxes_orig[b][mask].detach().cpu(),
                    "labels": pred_classes[mask].detach().cpu(),
                    "scores": pred_scores[mask].detach().cpu(),
                }
            )
            n_gt = int(num_boxes[b].item())
            gt_boxes = boxes_gt[b, :n_gt].detach().cpu()
            gt_labels = labels_gt[b, :n_gt].detach().cpu()
            gt_distances = [compute_distance(gt_boxes[i, 3].item(), gt_labels[i].item(), target_size) for i in range(n_gt)]
            self._mAP_targets.append({"boxes": gt_boxes, "labels": gt_labels, "distances": gt_distances})

    def configure_optimizers(self):
        args = self.args
        if args is None:
            params = []
            if self.hparams.train_foveation_net:
                params.extend(self.foveation_net.parameters())
            params.extend(self.dino_model.parameters())
            params.extend(self.foveation_mlp.parameters())
            param_dicts = [{"params": [p for p in params if p.requires_grad]}]
            default_lr = self.hparams.lr
        else:
            dino_without_ddp = self.dino_model.module if hasattr(self.dino_model, "module") else self.dino_model
            param_dicts = [dict(g) for g in get_param_dict(args, dino_without_ddp)]
            default_lr = getattr(args, "lr", self.hparams.lr)
            # Add foveation_mlp (and optionally foveation_net) to the base LR group.
            param_dicts[0]["params"] = list(param_dicts[0]["params"]) + list(self.foveation_mlp.parameters())
            if self.hparams.train_foveation_net:
                param_dicts[0]["params"] = list(param_dicts[0]["params"]) + list(self.foveation_net.parameters())

        optimizer = torch.optim.AdamW(
            param_dicts,
            lr=default_lr,
            weight_decay=getattr(args, "weight_decay", self.hparams.weight_decay) if args is not None else self.hparams.weight_decay,
        )
        warmup_epochs = self.hparams.warmup_epochs
        max_epochs = self.hparams.max_epochs

        def lr_lambda(epoch: int) -> float:
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs + 1)
            progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

