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
Shared foveation parameter conversion for DINO.

Converts foveation network outputs (mean_xy, var_xy) to HyperbolicFoveation
parameters (origin, radius, alpha, p).
"""

import math
import torch

from torch import Tensor
from typing import List, Tuple, Union


def mean_var_to_foveation_params(
    mean_xy: Tensor,
    var_xy: Tensor,
    radius_scale: float = 2.0,
    alpha: float = 1.5,
    p: float = 2.0,
) -> Tuple[Tuple[float, float], float, float, float]:
    """
    Convert network mean/variance (in [0,1]) to HyperbolicFoveation parameters.

    Args:
        mean_xy: (2,) or (B, 2) center in [0, 1]
        var_xy: (2,) or (B, 2) variance per axis, non-negative
        radius_scale: Number of "sigma" for foveation radius (e.g. 2 = 2-sigma boundary)
        alpha: Hyperbolic strength
        p: Interpolation power

    Returns:
        origin: (x, y) in [0, 1]
        radius: In normalized [-1, 1] space for HyperbolicFoveation
        alpha, p: Pass-through
    """
    if mean_xy.dim() == 2:
        mean_xy = mean_xy.squeeze(0)
        var_xy = var_xy.squeeze(0)
    mx, my = mean_xy[0].item(), mean_xy[1].item()
    vx, vy = var_xy[0].item(), var_xy[1].item()
    # Average std in [0,1]; convert to radius in [-1,1] (1 unit [0,1] = 2 units [-1,1])
    std_avg = math.sqrt(max((vx + vy) * 0.5, 1e-8))
    radius_norm = 2.0 * radius_scale * std_avg
    radius_norm = max(0.15, min(radius_norm, math.sqrt(2.0)))
    origin = (mx, my)
    return origin, radius_norm, alpha, p


def mean_var_to_foveation_params_batch(
    mean_xy: Tensor,
    var_xy: Tensor,
    radius_scale: float = 2.0,
    alpha: float = 1.5,
    p: float = 2.0,
) -> List[Tuple[Tuple[float, float], float, float, float]]:
    """
    Convert batched mean/variance to per-image HyperbolicFoveation parameters.

    Args:
        mean_xy: (B, 2) center in [0, 1]
        var_xy: (B, 2) variance per axis, non-negative
        radius_scale: Number of "sigma" for foveation radius
        alpha: Hyperbolic strength
        p: Interpolation power

    Returns:
        List of length B: each element is (origin, radius, alpha, p).
    """
    B = mean_xy.size(0)
    out: List[Tuple[Tuple[float, float], float, float, float]] = []
    for b in range(B):
        params = mean_var_to_foveation_params(
            mean_xy[b : b + 1],
            var_xy[b : b + 1],
            radius_scale=radius_scale,
            alpha=alpha,
            p=p,
        )
        out.append(params)
    return out


def mean_var_to_foveation_params_tensors(
    mean_xy: Tensor,
    var_xy: Tensor,
    radius_scale: float = 2.0,
    alpha: float = 1.5,
    p: float = 2.0,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """
    Convert batched mean/variance to batched foveation params as tensors (for batched transforms).

    Args:
        mean_xy: (B, 2) center in [0, 1]
        var_xy: (B, 2) variance per axis, non-negative
        radius_scale: Number of "sigma" for foveation radius
        alpha: Hyperbolic strength
        p: Interpolation power

    Returns:
        origin: (B, 2), radius: (B,), alpha_t: (B,), p_t: (B,) all on same device/dtype as mean_xy.
    """
    import math

    B = mean_xy.size(0)
    device = mean_xy.device
    dtype = mean_xy.dtype
    vx = var_xy[:, 0]
    vy = var_xy[:, 1]
    std_avg = torch.sqrt(((vx + vy) * 0.5).clamp(min=1e-8))
    radius_norm = (2.0 * radius_scale * std_avg).clamp(min=0.15, max=math.sqrt(2.0))
    origin = mean_xy
    alpha_t = torch.full((B,), alpha, device=device, dtype=dtype)
    p_t = torch.full((B,), p, device=device, dtype=dtype)
    return origin, radius_norm, alpha_t, p_t


if __name__ == "__main__":
    """Test mean/var -> foveation params (scalar and tensor)."""
    import math

    # Single batch
    mean_xy = torch.tensor([[0.5, 0.5]])
    var_xy = torch.tensor([[0.01, 0.01]])
    origin, radius, alpha_out, p_out = mean_var_to_foveation_params(
        mean_xy.squeeze(0), var_xy.squeeze(0), radius_scale=2.0, alpha=1.5, p=2.0
    )
    assert origin == (0.5, 0.5), f"origin {origin}"
    assert 0.15 <= radius <= math.sqrt(2.0), f"radius {radius}"
    assert alpha_out == 1.5 and p_out == 2.0

    # Tensor version
    origin_t, radius_t, alpha_t, p_t = mean_var_to_foveation_params_tensors(
        mean_xy, var_xy, radius_scale=2.0, alpha=1.5, p=2.0
    )
    assert origin_t.shape == (1, 2) and (origin_t[0] == mean_xy[0]).all()
    assert radius_t.shape == (1,) and 0.15 <= radius_t[0].item() <= math.sqrt(2.0)
    assert alpha_t.shape == (1,) and alpha_t[0].item() == 1.5
    assert p_t.shape == (1,) and p_t[0].item() == 2.0
    print("Foveation utils test passed.")
