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
Foveation MLP for 2-stage hyperbolic foveated DINO.

Maps 4-D hyperbolic foveation parameters (origin_x, origin_y, radius, alpha)
to d_model-dimensional embedding, added to all object queries as "hyperbolic embedding".
"""

import torch
import torch.nn as nn
from torch import Tensor


class FoveationMLP(nn.Module):
    """
    MLP: 4-D foveation params -> d_model (for adding to object queries).

    Args:
        input_dim: 4 (origin_x, origin_y, radius, alpha)
        hidden_dim: e.g. 64
        output_dim: d_model (e.g. 256)
    """

    def __init__(self, input_dim: int = 4, hidden_dim: int = 64, output_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, foveation_params: Tensor) -> Tensor:
        """
        Args:
            foveation_params: (B, 4) with (origin_x, origin_y, radius, alpha)

        Returns:
            (B, output_dim) embedding to add to all object queries.
        """
        return self.mlp(foveation_params)
