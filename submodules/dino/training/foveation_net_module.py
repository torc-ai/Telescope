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
PyTorch Lightning module for training the SAM3 foveation network.
"""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch import Tensor


def _compute_targets(
    boxes: Tensor,
    num_boxes: Tensor,
    device: torch.device,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Compute mean_xy and var_xy per image from batched boxes.

    Args:
        boxes: (B, max_boxes, 4) in cxcywh normalized [0, 1]
        num_boxes: (B,) number of valid boxes per image

    Returns:
        mean_xy: (B, 2)
        var_xy: (B, 2), 0 where num_boxes < 2
        valid_mean: (B,) True where num_boxes >= 1
        valid_var: (B,) True where num_boxes >= 2
    """
    B = boxes.size(0)
    mean_xy = torch.zeros(B, 2, device=device, dtype=boxes.dtype)
    var_xy = torch.zeros(B, 2, device=device, dtype=boxes.dtype)
    valid_mean = num_boxes >= 1
    valid_var = num_boxes >= 2

    for b in range(B):
        n = num_boxes[b].item()
        if n == 0:
            continue
        centers = boxes[b, :n, :2]
        mean_xy[b] = centers.mean(dim=0)
        if n >= 2:
            var_xy[b] = centers.var(dim=0, unbiased=True)

    return mean_xy, var_xy, valid_mean, valid_var


class FoveationNetLightningModule(pl.LightningModule):
    """
    Lightning module for training the SAM3 foveation network.

    Uses the same batch format as detection: images, boxes, box_mask, num_boxes.
    Targets (mean_xy, var_xy) are computed from boxes in each step.
    """

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        warmup_epochs: int = 1,
        max_epochs: int = 3,
        weight_mean: float = 1.0,
        weight_var: float = 1.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["model"])
        self.model = model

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

    def _preprocess_images(self, images: Tensor) -> Tensor:
        """Normalize images from [0, 1] to SAM3 input (mean=0.5, std=0.5)."""
        return (images - self._img_mean) / self._img_std

    def _compute_loss(
        self,
        pred_mean: Tensor,
        pred_var: Tensor,
        mean_xy: Tensor,
        var_xy: Tensor,
        valid_mean: Tensor,
        valid_var: Tensor,
        prefix: str = "",
    ) -> Tensor:
        """MSE on mean (masked by valid_mean), MSE on variance (masked by valid_var)."""
        if valid_mean.any():
            loss_mean = ((pred_mean - mean_xy) ** 2)[valid_mean].mean()
        else:
            loss_mean = pred_mean.new_zeros(1)
        if valid_var.any():
            loss_var = ((pred_var - var_xy) ** 2)[valid_var].mean()
        else:
            loss_var = pred_var.new_zeros(1)
        total = self.hparams.weight_mean * loss_mean + self.hparams.weight_var * loss_var
        if prefix:
            self.log(f"{prefix}loss_mean", loss_mean, sync_dist=True)
            self.log(f"{prefix}loss_var", loss_var, sync_dist=True)
        return total

    def training_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Tensor:
        images = self._preprocess_images(batch["images"])
        num_boxes = batch["num_boxes"]
        mean_xy, var_xy, valid_mean, valid_var = _compute_targets(
            batch["boxes"], num_boxes, images.device
        )
        out = self.model(images)
        total = self._compute_loss(
            out["mean_xy"],
            out["var_xy"],
            mean_xy,
            var_xy,
            valid_mean,
            valid_var,
            prefix="train/",
        )
        self.log("train/loss", total, prog_bar=True, sync_dist=True)
        return total

    def validation_step(self, batch: Dict[str, Tensor], batch_idx: int) -> Dict[str, Tensor]:
        images = self._preprocess_images(batch["images"])
        num_boxes = batch["num_boxes"]
        mean_xy, var_xy, valid_mean, valid_var = _compute_targets(
            batch["boxes"], num_boxes, images.device
        )
        out = self.model(images)
        total = self._compute_loss(
            out["mean_xy"],
            out["var_xy"],
            mean_xy,
            var_xy,
            valid_mean,
            valid_var,
            prefix="val/",
        )
        self.log("val/loss", total, prog_bar=True, sync_dist=True)
        return {"val_loss": total}

    def configure_optimizers(self):
        params = list(self.model.mlp.parameters())
        optimizer = torch.optim.AdamW(
            params,
            lr=self.hparams.lr,
            weight_decay=self.hparams.weight_decay,
        )
        warmup = self.hparams.warmup_epochs
        total = self.hparams.max_epochs

        def lr_lambda(epoch):
            if epoch < warmup:
                return (epoch + 1) / max(1, warmup + 1)
            progress = (epoch - warmup) / max(1, total - warmup)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)).item())

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"},
        }
