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
PyTorch Lightning module for 2-stage hyperbolic foveated DINO training.

Stage 1: Downsample to foveation_net_size, run foveation network to get foveation params.
Stage 2: Foveate original HR image, downsample to model res, run SAM3+DINO with
hyperbolic embedding; project 4-D pred boxes to Euclidean and compute L1/gIoU.
"""
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch import Tensor

from util.misc import NestedTensor, nested_tensor_from_tensor_list
from util.box_ops import box_cxcywh_to_xyxy, box_iou
from util.get_param_dicts import get_param_dict

from training.foveation_utils import mean_var_to_foveation_params_tensors
from training.foveation_box_utils import (
    boxes_4d_foveated_to_euclidean_batch,
    boxes_euclidean_to_4d_foveated_batch,
)
from training.foveated_dino_module import FoveationMLP
from training.hyper_fov import transform_image_batch

# ImageNet normalization for standard DINO (Swin backbone) when use_imagenet_norm_for_dino=True
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DETR_LOSS_KEYS = frozenset({
    "loss_bbox", "loss_bbox_0", "loss_bbox_1", "loss_bbox_2", "loss_bbox_3", "loss_bbox_4",
    "loss_ce", "loss_ce_0", "loss_ce_1", "loss_ce_2", "loss_ce_3", "loss_ce_4",
    "loss_giou", "loss_giou_0", "loss_giou_1", "loss_giou_2", "loss_giou_3", "loss_giou_4",
})


def _batch_to_targets_list(
    boxes: Tensor,
    labels: Tensor,
    num_boxes: Tensor,
    device: torch.device,
) -> List[Dict[str, Tensor]]:
    """Convert Torc batch format to list of DINO target dicts."""
    B = boxes.size(0)
    targets = []
    for i in range(B):
        n = num_boxes[i].item()
        targets.append({
            "boxes": boxes[i, :n].to(device),
            "labels": labels[i, :n].to(device),
        })
    return targets


def _project_outputs_boxes_to_euclidean(
    outputs: Dict[str, Tensor],
    foveation_params_3d: Tensor,
    model_size: int,
    alpha: float,
    p: float,
) -> None:
    """
    In-place: replace all pred_boxes in outputs (main, aux_outputs, interm_outputs, enc_outputs)
    with Euclidean projected boxes. foveation_params_3d: (B, 3) (origin_x, origin_y, radius).
    alpha and p must match the forward foveation transform so the inverse is correct.
    """
    def project_one(pred_boxes: Tensor) -> Tensor:
        if pred_boxes.numel() == 0:
            return pred_boxes
        return boxes_4d_foveated_to_euclidean_batch(
            pred_boxes, model_size, model_size, foveation_params_3d, alpha=alpha, p=p
        )

    outputs["pred_boxes"] = project_one(outputs["pred_boxes"])
    if "aux_outputs" in outputs:
        for aux in outputs["aux_outputs"]:
            aux["pred_boxes"] = project_one(aux["pred_boxes"])
    if "interm_outputs" in outputs:
        outputs["interm_outputs"]["pred_boxes"] = project_one(outputs["interm_outputs"]["pred_boxes"])
    if "interm_outputs_for_matching_pre" in outputs:
        outputs["interm_outputs_for_matching_pre"]["pred_boxes"] = project_one(
            outputs["interm_outputs_for_matching_pre"]["pred_boxes"]
        )
    if "enc_outputs" in outputs:
        for enc in outputs["enc_outputs"]:
            enc["pred_boxes"] = project_one(enc["pred_boxes"])
    if "dn_meta" in outputs and outputs["dn_meta"] and "output_known_lbs_bboxes" in outputs["dn_meta"]:
        ok = outputs["dn_meta"]["output_known_lbs_bboxes"]
        ok["pred_boxes"] = project_one(ok["pred_boxes"])
        if "aux_outputs" in ok:
            for aux in ok["aux_outputs"]:
                aux["pred_boxes"] = project_one(aux["pred_boxes"])


class FoveatedDINO2StageLightningModule(pl.LightningModule):
    """
    2-stage Lightning module: center-stats on 512 -> foveation params; foveate HR -> DINO with
    hyperbolic embedding; project 4-D pred boxes to Euclidean; criterion.

    The box head predicts in Riemannian (foveated 4D) space. Denoising queries are built from
    targets projected into the same 4D space (via _targets_to_foveated) so that noised reference
    boxes and predictions live in the same space; outputs are then projected to Euclidean for loss.
    """

    def __init__(
        self,
        foveation_net: nn.Module,
        dino_model: nn.Module,
        criterion: nn.Module,
        foveation_mlp: nn.Module,
        postprocessors: Optional[Dict[str, Any]] = None,
        args: Optional[Any] = None,
        foveation_net_size: int = 512,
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
        use_imagenet_norm_for_dino: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=[
            "foveation_net", "dino_model", "criterion", "foveation_mlp", "postprocessors", "args"
        ])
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

        # When not training foveation net (e.g. when loading from --foveation_net_checkpoint),
        # freeze the stage-1 network so no gradients are computed and params are not updated.
        if not train_foveation_net:
            for p in self.foveation_net.parameters():
                p.requires_grad_(False)
            self.foveation_net.eval()

        # Center-stats (stage 1): SAM3-style normalization [0,1] -> mean=0.5, std=0.5
        self.register_buffer(
            "_img_mean",
            torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_img_std",
            torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1),
            persistent=False,
        )
        # DINO (stage 2): when use_imagenet_norm_for_dino=True, use ImageNet norm for Swin backbone
        self.register_buffer(
            "_img_mean_dino",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_img_std_dino",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False,
        )

    def _preprocess_images(self, images: Tensor) -> Tensor:
        """Normalize [0,1] -> SAM3 input (mean=0.5, std=0.5). Used for center-stats (stage 1)."""
        return (images - self._img_mean) / self._img_std

    def _preprocess_images_dino(self, images: Tensor) -> Tensor:
        """Normalize [0,1] for DINO: ImageNet if use_imagenet_norm_for_dino else SAM3 (0.5, 0.5)."""
        if self.hparams.use_imagenet_norm_for_dino:
            return (images - self._img_mean_dino) / self._img_std_dino
        return (images - self._img_mean) / self._img_std

    def _run_stage1(self, images_hr: Tensor) -> tuple:
        """Downsample to foveation_net_size, run foveation net, return foveation params (4D and 3D)."""
        B, _, H, W = images_hr.shape
        img_512 = F.interpolate(
            images_hr,
            size=(self.hparams.foveation_net_size, self.hparams.foveation_net_size),
            mode="bilinear",
            align_corners=False,
        )
        img_512_norm = self._preprocess_images(img_512)
        with torch.no_grad() if not self.hparams.train_foveation_net else torch.enable_grad():
            out_cs = self.foveation_net(img_512_norm)
        mean_xy = out_cs["mean_xy"]
        var_xy = out_cs["var_xy"]
        origin, radius, alpha_t, p_t = mean_var_to_foveation_params_tensors(
            mean_xy, var_xy,
            radius_scale=self.hparams.radius_scale,
            alpha=self.hparams.fov_alpha,
            p=self.hparams.fov_p,
        )
        foveation_params_4d = torch.cat([
            origin,
            radius.unsqueeze(1),
            alpha_t.unsqueeze(1),
        ], dim=1)
        foveation_params_3d = torch.cat([origin, radius.unsqueeze(1)], dim=1)
        return foveation_params_4d, foveation_params_3d, origin, radius, alpha_t, p_t

    def _run_stage2(
        self,
        images_hr: Tensor,
        foveation_params_4d: Tensor,
        foveation_params_3d: Tensor,
        origin: Tensor,
        radius: Tensor,
        alpha_t: Tensor,
        p_t: Tensor,
        targets: List[Dict[str, Tensor]],
    ) -> Dict[str, Tensor]:
        """Foveate HR, downsample to model_size, run DINO with tgt_embedding; return outputs (4-D boxes).

        targets are only used during training for DN query initialization and
        must be in foveated 4D coordinates (same space as the model's predicted
        boxes) so that DN reference points align with the foveated feature maps.
        """
        foveated = transform_image_batch(images_hr, origin, radius, alpha_t, p_t, edge_mode="border")
        img_model = F.interpolate(
            foveated,
            size=(self.hparams.model_size, self.hparams.model_size),
            mode="bilinear",
            align_corners=False,
        )
        img_model_norm = self._preprocess_images_dino(img_model)
        image_list = [img_model_norm[i] for i in range(img_model_norm.size(0))]
        samples = nested_tensor_from_tensor_list(image_list).to(img_model_norm.device)

        tgt_embedding = self.foveation_mlp(foveation_params_4d)
        with torch.cuda.amp.autocast(enabled=self.amp):
            if self.training and targets is not None:
                outputs = self.dino_model(samples, targets, tgt_embedding=tgt_embedding)
            else:
                outputs = self.dino_model(samples, tgt_embedding=tgt_embedding)
        return outputs

    def _targets_to_foveated(
        self,
        targets: List[Dict[str, Tensor]],
        boxes_padded: Tensor,
        num_boxes: Tensor,
        origin: Tensor,
        radius: Tensor,
    ) -> List[Dict[str, Tensor]]:
        """Convert Euclidean target boxes to foveated 4D (Riemannian) for DN query init.

        The box network predicts in Riemannian (4D foveated) space, so the de-noising queries
        (noised targets) must also be in that space. This projects GT boxes into 4D so that
        prepare_for_cdn noises them in the same space as the model's predictions.
        Uses the padded batch tensor for efficient batched conversion, then
        slices back to per-image variable-length lists.
        """
        ms = self.hparams.model_size
        fov_boxes = boxes_euclidean_to_4d_foveated_batch(
            boxes_padded, ms, ms, origin, radius,
            self.hparams.fov_alpha, self.hparams.fov_p,
        )
        foveated_targets = []
        for i, t in enumerate(targets):
            n = num_boxes[i].item()
            foveated_targets.append({
                "boxes": fov_boxes[i, :n],
                "labels": t["labels"],
            })
        return foveated_targets

    def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
        device = self.device
        images_hr = batch["images"].to(device)
        boxes = batch["boxes"].to(device)
        labels = batch["labels"].to(device)
        num_boxes = batch["num_boxes"].to(device)
        targets = _batch_to_targets_list(boxes, labels, num_boxes, device)

        foveation_params_4d, foveation_params_3d, origin, radius, alpha_t, p_t = self._run_stage1(images_hr)

        dn_targets = self._targets_to_foveated(targets, boxes, num_boxes, origin, radius)
        outputs = self._run_stage2(
            images_hr, foveation_params_4d, foveation_params_3d,
            origin, radius, alpha_t, p_t, dn_targets,
        )
        _project_outputs_boxes_to_euclidean(
            outputs, foveation_params_3d, self.hparams.model_size,
            self.hparams.fov_alpha, self.hparams.fov_p,
        )

        weight_dict = self.criterion.weight_dict
        loss_dict = self.criterion(outputs, targets)
        losses = sum(
            loss_dict[k] * weight_dict[k]
            for k in loss_dict.keys()
            if k in weight_dict
        )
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
        targets = _batch_to_targets_list(boxes, labels, num_boxes, device)

        foveation_params_4d, foveation_params_3d, origin, radius, alpha_t, p_t = self._run_stage1(images_hr)
        outputs = self._run_stage2(
            images_hr, foveation_params_4d, foveation_params_3d,
            origin, radius, alpha_t, p_t, targets,
        )
        _project_outputs_boxes_to_euclidean(
            outputs, foveation_params_3d, self.hparams.model_size,
            self.hparams.fov_alpha, self.hparams.fov_p,
        )

        if self.collect_mAP_predictions:
            self._last_outputs = outputs
        loss_dict = self.criterion(outputs, targets)
        weight_dict = self.criterion.weight_dict
        losses = sum(
            loss_dict[k] * weight_dict[k]
            for k in loss_dict.keys()
            if k in weight_dict
        )
        for k, v in loss_dict.items():
            if k in weight_dict:
                self.log(f"val/{k}", v, prog_bar=False, sync_dist=True)
        detr_losses = sum(loss_dict[k] for k in DETR_LOSS_KEYS if k in loss_dict)
        self.log("val/detr_losses", detr_losses, prog_bar=False, sync_dist=True)
        self.log("val/loss", losses, prog_bar=True, sync_dist=True)
        self._compute_metrics(outputs, batch, device)
        return {"val_loss": losses}

    def _compute_metrics(
        self,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
        device: torch.device,
    ):
        pred_logits = outputs["pred_logits"].sigmoid()
        pred_boxes = outputs["pred_boxes"]
        B = pred_logits.size(0)
        num_boxes = batch["num_boxes"]
        boxes_gt = batch["boxes"]
        labels_gt = batch["labels"]
        total_tp = total_fp = total_fn = 0
        for b in range(B):
            pred_scores, pred_classes = pred_logits[b].max(dim=-1)
            pred_box = pred_boxes[b]
            mask = pred_scores > 0.5
            pred_boxes_b = pred_box[mask]
            pred_classes_b = pred_classes[mask]
            n_gt = num_boxes[b].item()
            if n_gt == 0:
                total_fp += pred_boxes_b.size(0)
                continue
            gt_boxes = boxes_gt[b, :n_gt].to(device)
            gt_labels = labels_gt[b, :n_gt].to(device)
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
        if self.collect_mAP_predictions and hasattr(self, "_last_outputs"):
            self._collect_mAP_batch(self._last_outputs, batch)
        return out

    def _collect_mAP_batch(
        self,
        outputs: Dict[str, Tensor],
        batch: Dict[str, Tensor],
    ) -> None:
        """Append per-image predictions and targets for COCO-style mAP.

        pred_boxes are already projected to Euclidean (unwarped space) by
        _project_outputs_boxes_to_euclidean before this is called. Both F1
        (validation) and mAP use the same projected boxes; targets are in
        [0,1] for the batch image (target_size). Normalized [0,1] is comparable
        across model_size vs target_size (same scene, same FOV).
        """
        from training.eval_utils import compute_distance

        num_classes = getattr(self.args, "num_classes", 9) if self.args else 9
        pred_logits = outputs["pred_logits"].sigmoid()
        pred_boxes = outputs["pred_boxes"]
        B = pred_logits.size(0)
        num_boxes = batch["num_boxes"]
        boxes_gt = batch["boxes"]
        labels_gt = batch["labels"]
        target_size = batch["images"].shape[2]

        for b in range(B):
            pred_scores, pred_classes = pred_logits[b].max(dim=-1)
            pred_box = pred_boxes[b]
            mask = (pred_scores > 0.3) & (pred_classes < num_classes)
            pred_boxes_b = pred_box[mask].cpu()
            pred_classes_b = pred_classes[mask].cpu()
            pred_scores_b = pred_scores[mask].cpu()

            n_gt = num_boxes[b].item()
            gt_boxes = boxes_gt[b, :n_gt].cpu()
            gt_labels = labels_gt[b, :n_gt].cpu()
            gt_distances = [
                compute_distance(gt_boxes[i, 3].item(), gt_labels[i].item(), target_size)
                for i in range(gt_boxes.size(0))
            ]

            self._mAP_predictions.append({
                "boxes": pred_boxes_b,
                "labels": pred_classes_b,
                "scores": pred_scores_b,
            })
            self._mAP_targets.append({
                "boxes": gt_boxes,
                "labels": gt_labels,
                "distances": gt_distances,
            })

    def configure_optimizers(self):
        args = self.args
        if args is None:
            params = []
            if self.hparams.train_foveation_net:
                params.extend(self.foveation_net.parameters())
            params.extend(self.dino_model.parameters())
            params.extend(self.foveation_mlp.parameters())
            param_dicts = [{"params": params}]
            default_lr = self.hparams.lr
        else:
            # Use get_param_dict so backbone gets lr_backbone when unfrozen (like train_dino_sam3_lightning)
            dino_without_ddp = self.dino_model.module if hasattr(self.dino_model, "module") else self.dino_model
            param_dicts = get_param_dict(args, dino_without_ddp)
            param_dicts = [dict(g) for g in param_dicts]
            default_lr = getattr(args, "lr", self.hparams.lr)
            # Add foveation_mlp (and optionally foveation_net) with main lr to first group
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

        def lr_lambda(epoch):
            if epoch < warmup_epochs:
                return (epoch + 1) / max(1, warmup_epochs + 1)
            progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
