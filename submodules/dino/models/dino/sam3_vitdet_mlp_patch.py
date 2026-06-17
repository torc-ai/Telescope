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
Patch SAM3 ViTDet ``Mlp`` to avoid bfloat16 / float32 mismatches under ``torch.no_grad()``.

``sam3.perflib.fused.addmm_act`` casts the fused fc1+activation path to bfloat16 when
gradients are disabled, while ``fc2`` still runs ``F.linear(bf16, fp32_weight)``, which
raises in recent PyTorch. Replacing the module-global ``vitdet.addmm_act`` with a pure
fp32 path fixes eval / inference for the SAM3 image backbone.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def patch_sam3_vitdet_mlp_fp32_safe() -> None:
    import sam3.model.vitdet as vitdet_mod

    if getattr(vitdet_mod, "_telescope_addmm_act_fp32_safe", False):
        return

    def addmm_act_fp32(activation, linear, mat1):
        x = F.linear(mat1, linear.weight, linear.bias)
        if activation in (torch.nn.functional.relu, nn.ReLU):
            return F.relu(x)
        if activation in (torch.nn.functional.gelu, nn.GELU):
            return F.gelu(x)
        raise ValueError(f"Unexpected activation {activation}")

    vitdet_mod.addmm_act = addmm_act_fp32
    vitdet_mod._telescope_addmm_act_fp32_safe = True
