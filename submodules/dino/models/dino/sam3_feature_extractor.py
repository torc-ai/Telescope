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
SAM3 multi-scale feature extractor for DINO.

Wrapper around SAM3 backbone that returns dict with srcs, pos, masks.
Used by the center-stats model (single FPN level).
"""

from typing import Dict, List, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch.nn.parameter import Parameter


class SAM3MultiScaleFeatureExtractor(nn.Module):
    """
    Multi-scale feature extractor wrapper around SAM3 backbone.

    Extracts FPN features at multiple scales (e.g. for center-stats: 1 level).

    Note: SAM3's FPN provides 3 feature levels by default.
    """

    MAX_FEATURE_LEVELS = 3
    VIT_NUM_BLOCKS = 32

    def __init__(
        self,
        sam3_model: nn.Module,
        freeze: bool = True,
        num_feature_levels: int = 3,
        unfreeze_last_n_blocks: Optional[int] = None,
    ):
        super().__init__()

        if num_feature_levels > self.MAX_FEATURE_LEVELS:
            raise ValueError(
                f"SAM3 backbone only provides {self.MAX_FEATURE_LEVELS} FPN levels, "
                f"but num_feature_levels={num_feature_levels} was requested."
            )

        self.backbone = sam3_model.backbone
        self.num_feature_levels = num_feature_levels
        self._unfreeze_last_n_blocks = unfreeze_last_n_blocks

        if freeze and unfreeze_last_n_blocks is None:
            self._freeze_backbone()
            self.frozen = True
            return

        self.frozen = False
        if unfreeze_last_n_blocks is not None:
            n = max(1, min(unfreeze_last_n_blocks, self.VIT_NUM_BLOCKS))
            self._unfreeze_last_n_blocks = n
            self._freeze_backbone()
            self._unfreeze_last_n_blocks_and_fpn(n)

    def _freeze_backbone(self):
        """Freeze all backbone parameters."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

    def _unfreeze_last_n_blocks_and_fpn(self, n: int):
        """Unfreeze last n ViT blocks and the full FPN (convs + position_encoding)."""
        vb = self.backbone.vision_backbone
        trunk = vb.trunk
        num_blocks = len(trunk.blocks)
        n = min(n, num_blocks)
        for block in trunk.blocks[-n:]:
            for param in block.parameters():
                param.requires_grad = True
        for param in vb.convs.parameters():
            param.requires_grad = True
        for param in vb.position_encoding.parameters():
            param.requires_grad = True

    def _set_frozen_submodules_eval(self):
        """Set only frozen parts of the backbone to eval (for partial unfreeze)."""
        vb = self.backbone.vision_backbone
        n = min(self._unfreeze_last_n_blocks, len(vb.trunk.blocks))
        for block in vb.trunk.blocks[:-n]:
            block.eval()
        if self.backbone.language_backbone is not None:
            self.backbone.language_backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        elif self._unfreeze_last_n_blocks is not None and mode:
            self.backbone.train(True)
            self._set_frozen_submodules_eval()
        return self

    def forward(self, images: Tensor) -> Dict[str, List[Tensor]]:
        """
        Extract multi-scale features from images using the SAM3 backbone.

        Args:
            images: Input images of shape (B, 3, H, W), normalized to [-1, 1]

        Returns:
            Dictionary with:
                - srcs: List of feature maps [(B, C, H_i, W_i), ...]
                - pos: List of positional encodings [(B, C, H_i, W_i), ...]
                - masks: List of masks [(B, H_i, W_i), ...] (all False)
        """
        if self.frozen:
            with torch.no_grad():
                return self._forward_impl(images)
        return self._forward_impl(images)

    def _forward_impl(self, images: Tensor) -> Dict[str, List[Tensor]]:
        backbone_out = self.backbone.forward_image(images)
        vis_feats = backbone_out["backbone_fpn"][-self.num_feature_levels :]
        vis_pos_enc = backbone_out["vision_pos_enc"][-self.num_feature_levels :]
        batch_size = images.size(0)
        device = images.device
        masks = []
        for feat in vis_feats:
            _, _, h, w = feat.shape
            mask = torch.zeros((batch_size, h, w), dtype=torch.bool, device=device)
            masks.append(mask)
        return {
            "srcs": vis_feats,
            "pos": vis_pos_enc,
            "masks": masks,
        }

    def get_trainable_backbone_params(self) -> List[Parameter]:
        """Return parameters that were unfrozen (for backbone LR group)."""
        out: List[Parameter] = []
        vb = self.backbone.vision_backbone
        if self._unfreeze_last_n_blocks is not None:
            n = min(self._unfreeze_last_n_blocks, len(vb.trunk.blocks))
            for block in vb.trunk.blocks[-n:]:
                out.extend(block.parameters())
            out.extend(vb.convs.parameters())
            out.extend(vb.position_encoding.parameters())
        else:
            out.extend(p for p in vb.parameters() if p.requires_grad)
        return out

    def get_feature_dim(self) -> int:
        """Return the feature dimension of the backbone output."""
        return 256
