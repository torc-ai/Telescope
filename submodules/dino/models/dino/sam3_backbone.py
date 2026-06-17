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

# ------------------------------------------------------------------------
# DINO + SAM3 Backbone Adapter
# ------------------------------------------------------------------------
"""
SAM3 backbone adapter for DINO.
Implements the same interface as Joiner(backbone, position_embedding):
  forward(NestedTensor) -> (list of NestedTensor, list of pos)
SAM3 provides FPN features and positional encodings; no separate position_embedding.
"""
import sys
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor

from util.misc import NestedTensor


def _get_sam3_path() -> Optional[Path]:
    """Resolve the bundled SAM3 package in this public repository."""
    submodules_dir = Path(__file__).resolve().parents[3]
    bundled = submodules_dir / "sam3"
    if (bundled / "sam3" / "model_builder.py").exists():
        return bundled
    return None


class SAM3BackboneAdapter(nn.Module):
    """
    Adapter that wraps SAM3's visual backbone to match DINO's backbone contract.
    forward(NestedTensor) -> (list of NestedTensor, list of pos).
    SAM3 uses mean=0.5, std=0.5 normalization; outputs 256-dim FPN at 3 levels.
    """

    MAX_FEATURE_LEVELS = 3
    FEATURE_DIM = 256

    def __init__(
        self,
        sam3_checkpoint: Optional[str] = None,
        bpe_path: Optional[str] = None,
        img_size: int = 1024,
        num_feature_levels: int = 3,
        freeze_backbone: bool = True,
        sam3_path: Optional[str] = None,
        device: str = "cuda",
    ):
        super().__init__()
        if num_feature_levels > self.MAX_FEATURE_LEVELS:
            raise ValueError(
                f"SAM3 provides at most {self.MAX_FEATURE_LEVELS} FPN levels, "
                f"got num_feature_levels={num_feature_levels}"
            )
        self.sam3_checkpoint = sam3_checkpoint
        self.bpe_path = bpe_path
        self.img_size = img_size
        self.num_feature_levels = num_feature_levels
        self.freeze_backbone = freeze_backbone
        self.sam3_path = sam3_path
        self.device_str = device

        self.num_channels = [self.FEATURE_DIM] * num_feature_levels

        self._backbone: Optional[nn.Module] = None
        self._initialized = False

        # SAM3 normalization: mean=0.5, std=0.5 -> [-1, 1]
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

    def _load_backbone(self, device: Optional[torch.device] = None):
        if self._initialized:
            return
        path = self.sam3_path
        if path is None:
            path = _get_sam3_path()
        if path is None:
            raise ImportError(
                "SAM3 not found. Expected the bundled package at submodules/sam3."
            )
        path = str(path)
        if path not in sys.path:
            sys.path.insert(0, path)
        try:
            from sam3.model_builder import build_sam3_image_model
        except ImportError as e:
            raise ImportError(
                f"Cannot import sam3.model_builder from {path}: {e}. "
                "Ensure SAM3 is installed or path is correct."
            ) from e
        # Use current input device so DDP ranks each get backbone on their device (cuda:0 vs cuda:1).
        load_device = device if device is not None else self.device_str
        if isinstance(load_device, torch.device):
            load_device = str(load_device)
        print(f"Loading SAM3 backbone (img_size={self.img_size})...")
        sam3_model = build_sam3_image_model(
            bpe_path=self.bpe_path,
            device=load_device,
            eval_mode=True,
            checkpoint_path=self.sam3_checkpoint,
            load_from_HF=self.sam3_checkpoint is None,
            enable_segmentation=False,
            enable_inst_interactivity=False,
            img_size=self.img_size,
        )
        self._backbone = sam3_model.backbone
        # SAM3's _setup_device_and_mode only does model.cuda() when device=="cuda", so
        # device "cuda:0" / "cuda:1" leaves the model on CPU. Move backbone to target device.
        if device is not None:
            target = device if isinstance(device, torch.device) else torch.device(device)
            self._backbone = self._backbone.to(target)
        if self.freeze_backbone:
            for p in self._backbone.parameters():
                p.requires_grad = False
            self._backbone.eval()
        self._initialized = True
        print(
            f"SAM3 backbone loaded (img_size={self.img_size}, frozen={self.freeze_backbone})"
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self._initialized and self.freeze_backbone:
            self._backbone.eval()
        return self

    def _normalize(self, x: Tensor) -> Tensor:
        """Normalize images from [0,1] to [-1,1] for SAM3."""
        return (x - self._img_mean) / self._img_std

    def forward(self, tensor_list: NestedTensor):
        """
        Args:
            tensor_list: NestedTensor with .tensors (B, 3, H, W) in [0, 1], .mask (B, H, W).
        Returns:
            features: list of NestedTensor, each .tensors (B, 256, Hi, Wi), .mask (B, Hi, Wi) all False.
            poss: list of tensors (B, 256, Hi, Wi).
        """
        images = tensor_list.tensors  # (B, 3, H, W)
        self._load_backbone(images.device)
        images = self._normalize(images)
        if self.freeze_backbone:
            with torch.no_grad():
                backbone_out = self._backbone.forward_image(images)
        else:
            backbone_out = self._backbone.forward_image(images)
        vis_feats = backbone_out["backbone_fpn"][-self.num_feature_levels :]
        vis_pos_enc = backbone_out["vision_pos_enc"][-self.num_feature_levels :]
        batch_size = images.size(0)
        device = images.device
        dtype = images.dtype
        features: List[NestedTensor] = []
        poss: List[Tensor] = []
        for feat, pos in zip(vis_feats, vis_pos_enc):
            _, _, h, w = feat.shape
            mask = torch.zeros(
                (batch_size, h, w), dtype=torch.bool, device=device
            )
            # Ensure backbone outputs are on the same device as input (critical for DDP:
            # SAM3 may return tensors on cuda:0 from buffers or .cuda() with no index).
            feat = feat.to(device=device, dtype=dtype)
            pos = pos.to(device=device, dtype=dtype)
            features.append(NestedTensor(feat, mask))
            poss.append(pos)
        return features, poss
