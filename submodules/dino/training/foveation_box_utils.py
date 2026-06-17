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
Foveation box conversion utilities for DINO.

Convert 4-D foveated boxes (normalized center + tangent magnitudes) to/from
Euclidean normalized (cx, cy, w, h). Uses training.hyper_fov.

alpha and p MUST match the values used for the forward foveation transform
(image warping). They are required parameters on all public functions — there
are no module-level defaults so that callers are forced to be explicit.
"""

from typing import Tuple, Union

import torch
from torch import Tensor


def boxes_4d_foveated_to_euclidean(
    boxes_4d: Tensor,
    width: int,
    height: int,
    foveation_params: Union[Tensor, Tuple[float, float, float]],
    alpha: float,
    p: float,
) -> Tensor:
    """
    Convert 4-D foveated boxes (normalized center + tangent magnitudes) to Euclidean
    normalized (cx, cy, w, h) in original image space.

    boxes_4d: (N, 4) in [0, 1] as [cx_norm, cy_norm, mag_tx_norm, mag_ty_norm],
    where center is normalized by (W-1), (H-1) and magnitudes by scale = max(W,H)/2.

    foveation_params: (origin_x, origin_y, radius) with origin in [0,1], radius in
    normalized [-1,1] space. Can be a (3,) tensor or a tuple.

    alpha, p: Foveation transform parameters (must match forward warp).

    Returns:
        (N, 4) normalized cx, cy, w, h in [0, 1] (original image space).
    """
    from training.hyper_fov import HyperbolicFoveation

    if boxes_4d.numel() == 0:
        return boxes_4d.new_zeros((0, 4))

    if isinstance(foveation_params, Tensor):
        ox = float(foveation_params[0])
        oy = float(foveation_params[1])
        radius = float(foveation_params[2])
    else:
        ox, oy, radius = foveation_params

    scale = max(width, height) / 2.0
    if scale < 1e-6:
        scale = 1.0

    cx_px = boxes_4d[:, 0] * (width - 1)
    cy_px = boxes_4d[:, 1] * (height - 1)
    mag_tx = boxes_4d[:, 2].clamp(0, 1) * scale
    mag_ty = boxes_4d[:, 3].clamp(0, 1) * scale

    boxes_mag_px = torch.stack([cx_px, cy_px, mag_tx, mag_ty], dim=1)

    fov = HyperbolicFoveation(alpha=alpha, p=p, origin=(ox, oy), radius=radius)
    boxes_6d = fov.boxes_magnitude_to_tangent(boxes_mag_px, width, height)
    return fov.inverse_transform_boxes_tangent(boxes_6d, width, height)


def boxes_4d_foveated_to_euclidean_batch(
    boxes_4d: Tensor,
    width: int,
    height: int,
    foveation_params: Tensor,
    alpha: float,
    p: float,
    num_iters: int = 40,
) -> Tensor:
    """
    Batched conversion: 4-D foveated boxes -> Euclidean normalized (cx, cy, w, h).

    boxes_4d: (B, N, 4) in [0, 1] as [cx_norm, cy_norm, mag_tx_norm, mag_ty_norm].
    foveation_params: (B, 3) (origin_x, origin_y, radius) with origin in [0,1].
    num_iters: iterations for fixed-point inverse (default 40).
    Returns (B, N, 4) normalized cx, cy, w, h in [0, 1].
    """
    from training.hyper_fov import (
        boxes_magnitude_to_tangent_batch,
        inverse_transform_boxes_tangent_batch,
    )

    if boxes_4d.numel() == 0:
        return boxes_4d.new_zeros((*boxes_4d.shape[:2], 4))

    B, N, _ = boxes_4d.shape
    device = boxes_4d.device
    dtype = boxes_4d.dtype
    scale = max(width, height) / 2.0
    if scale < 1e-6:
        scale = 1.0

    origin = foveation_params[:, :2]
    radius = foveation_params[:, 2]
    alpha_t = torch.full((B,), alpha, device=device, dtype=dtype)
    p_t = torch.full((B,), p, device=device, dtype=dtype)

    cx_px = boxes_4d[:, :, 0] * (width - 1)
    cy_px = boxes_4d[:, :, 1] * (height - 1)
    mag_tx = boxes_4d[:, :, 2].clamp(0, 1) * scale
    mag_ty = boxes_4d[:, :, 3].clamp(0, 1) * scale
    boxes_mag_px = torch.stack([cx_px, cy_px, mag_tx, mag_ty], dim=2)

    boxes_6d = boxes_magnitude_to_tangent_batch(
        boxes_mag_px, width, height, origin, radius, alpha_t, p_t
    )
    return inverse_transform_boxes_tangent_batch(
        boxes_6d, width, height, origin, radius, alpha_t, p_t, num_iters=num_iters
    )


def boxes_euclidean_to_4d_foveated_batch(
    boxes_norm: Tensor,
    width: int,
    height: int,
    origin: Tensor,
    radius: Tensor,
    alpha: float,
    p: float,
) -> Tensor:
    """
    Batched forward conversion: Euclidean normalized (cx, cy, w, h) -> foveated 4D
    normalized [0,1] as [cx_norm, cy_norm, mag_tx_norm, mag_ty_norm].

    boxes_norm: (B, N, 4) Euclidean boxes in [0, 1].
    origin: (B, 2) foveation origin in [0, 1].
    radius: (B,) foveation radius.
    alpha, p: Foveation transform parameters (must match image warp).

    Returns (B, N, 4) foveated 4D in [0, 1]. Padding slots (beyond actual
    box count) will contain transformed garbage — callers must track valid
    counts separately.
    """
    from training.hyper_fov import (
        boxes_tangent_to_magnitude_batch,
        transform_boxes_tangent_batch,
    )

    if boxes_norm.numel() == 0:
        return boxes_norm.new_zeros((*boxes_norm.shape[:2], 4))

    B, N, _ = boxes_norm.shape
    device = boxes_norm.device
    dtype = boxes_norm.dtype
    alpha_t = torch.full((B,), alpha, device=device, dtype=dtype)
    p_t = torch.full((B,), p, device=device, dtype=dtype)
    num_boxes = torch.full((B,), N, device=device, dtype=torch.long)

    boxes_tangent = transform_boxes_tangent_batch(
        boxes_norm, num_boxes, width, height, origin, radius, alpha_t, p_t
    )
    boxes_mag = boxes_tangent_to_magnitude_batch(boxes_tangent)
    scale = max(width, height) / 2.0
    if scale < 1e-6:
        scale = 1.0
    w1 = max(width - 1, 1)
    h1 = max(height - 1, 1)
    out = boxes_mag.clone()
    out[:, :, 0] = (out[:, :, 0] / w1).clamp(0, 1)
    out[:, :, 1] = (out[:, :, 1] / h1).clamp(0, 1)
    out[:, :, 2] = (out[:, :, 2] / scale).clamp(0, 1)
    out[:, :, 3] = (out[:, :, 3] / scale).clamp(0, 1)
    return out


def normalize_boxes_4d_foveated(boxes_4d_pixel: Tensor, width: int, height: int) -> Tensor:
    """
    Normalize 4-D foveated boxes from pixel form to [0, 1] for the model.

    boxes_4d_pixel: (N, 4) [cx', cy', ||tx||, ||ty||] in pixels.
    Returns (N, 4) in [0, 1]: center normalized by (W-1), (H-1); magnitudes by max(W,H)/2.
    """
    if boxes_4d_pixel.numel() == 0:
        return boxes_4d_pixel
    scale = max(width, height) / 2.0
    if scale < 1e-6:
        scale = 1.0
    w1 = max(width - 1, 1)
    h1 = max(height - 1, 1)
    out = boxes_4d_pixel.clone()
    out[:, 0] = (out[:, 0] / w1).clamp(0, 1)
    out[:, 1] = (out[:, 1] / h1).clamp(0, 1)
    out[:, 2] = (out[:, 2] / scale).clamp(0, 1)
    out[:, 3] = (out[:, 3] / scale).clamp(0, 1)
    return out


def scale_boxes_4d_foveated_to_resolution(
    boxes_4d_norm: Tensor,
    W_from: int,
    H_from: int,
    W_to: int,
    H_to: int,
) -> Tensor:
    """
    Scale 4-D foveated boxes from normalized form at (W_from, H_from) to normalized
    form at (W_to, H_to). Used when the foveated image is resized so targets match
    the model input resolution.

    boxes_4d_norm: (B, N, 4) in [0, 1] as from normalize_boxes_4d_foveated(..., W_from, H_from).
    Returns (B, N, 4) in [0, 1] normalized for (W_to, H_to).
    """
    if boxes_4d_norm.numel() == 0:
        return boxes_4d_norm
    B, N, _ = boxes_4d_norm.shape
    w1_from = max(W_from - 1, 1)
    h1_from = max(H_from - 1, 1)
    scale_from = max(W_from, H_from) / 2.0
    if scale_from < 1e-6:
        scale_from = 1.0
    w1_to = max(W_to - 1, 1)
    h1_to = max(H_to - 1, 1)
    scale_to = max(W_to, H_to) / 2.0
    if scale_to < 1e-6:
        scale_to = 1.0
    flat = boxes_4d_norm.reshape(-1, 4)
    cx_px = flat[:, 0] * w1_from
    cy_px = flat[:, 1] * h1_from
    mag_px = flat[:, 2:4] * scale_from
    cx_px_to = cx_px * (W_to / W_from)
    cy_px_to = cy_px * (H_to / H_from)
    mag_scale = scale_to / scale_from
    mag_px_to = mag_px * mag_scale
    out = boxes_4d_norm.new_empty(flat.shape)
    out[:, 0] = (cx_px_to / w1_to).clamp(0, 1)
    out[:, 1] = (cy_px_to / h1_to).clamp(0, 1)
    out[:, 2] = (mag_px_to[:, 0] / scale_to).clamp(0, 1)
    out[:, 3] = (mag_px_to[:, 1] / scale_to).clamp(0, 1)
    return out.view(B, N, 4)


if __name__ == "__main__":
    """Box round-trip test: normalized boxes -> tangent -> 4d normalized -> euclidean -> compare to original."""
    import math

    from training.hyper_fov import (
        HyperbolicFoveation,
        boxes_tangent_to_magnitude_batch,
        transform_boxes_tangent_batch,
    )

    torch.manual_seed(42)
    B, N, W, H = 2, 3, 128, 128
    # Normalized boxes [cx, cy, w, h] in [0, 1]
    boxes_norm = torch.tensor(
        [
            [[0.35, 0.35, 0.2, 0.15], [0.65, 0.5, 0.25, 0.2], [0.5, 0.75, 0.15, 0.12]],
            [[0.4, 0.4, 0.15, 0.2], [0.7, 0.3, 0.2, 0.25], [0.5, 0.5, 0.3, 0.1]],
        ],
        dtype=torch.float32,
    )
    origin = (0.5, 0.5)
    radius = math.sqrt(2.0)
    alpha, p = 1.5, 2.0

    # Per-batch foveation params
    origin_t = torch.tensor([origin, origin], dtype=torch.float32)
    radius_t = torch.tensor([radius, radius], dtype=torch.float32)
    alpha_t = torch.full((B,), alpha, dtype=torch.float32)
    p_t = torch.full((B,), p, dtype=torch.float32)
    num_boxes = torch.tensor([N, N], dtype=torch.long)

    # Forward: normalized -> tangent (pixels)
    boxes_tangent = transform_boxes_tangent_batch(
        boxes_norm, num_boxes, W, H, origin_t, radius_t, alpha_t, p_t
    )
    # Tangent -> magnitude (4d pixels)
    boxes_mag = boxes_tangent_to_magnitude_batch(boxes_tangent)
    # Normalize to [0,1] for "model" format
    boxes_4d_list = []
    for b in range(B):
        boxes_4d_list.append(normalize_boxes_4d_foveated(boxes_mag[b], W, H))
    boxes_4d_norm = torch.stack(boxes_4d_list, dim=0)

    # Foveation params (origin_x, origin_y, radius) per batch
    foveation_params = torch.stack(
        [
            torch.tensor([origin[0], origin[1], radius], dtype=torch.float32),
            torch.tensor([origin[0], origin[1], radius], dtype=torch.float32),
        ],
        dim=0,
    )

    # Back: 4d normalized -> euclidean normalized
    boxes_back = boxes_4d_foveated_to_euclidean_batch(
        boxes_4d_norm, W, H, foveation_params, alpha=alpha, p=p
    )

    diff = (boxes_back - boxes_norm).abs().max().item()
    assert diff < 1e-2, f"Round-trip max diff {diff} >= 1e-2"
    print(f"Box round-trip test passed (max diff={diff:.6f})")

    # Also test the batched forward function (euclidean -> 4d foveated)
    boxes_4d_via_batch = boxes_euclidean_to_4d_foveated_batch(
        boxes_norm, W, H, origin_t, radius_t, alpha=alpha, p=p
    )
    diff_fwd = (boxes_4d_via_batch - boxes_4d_norm).abs().max().item()
    assert diff_fwd < 1e-5, f"Forward batch vs manual max diff {diff_fwd} >= 1e-5"
    print(f"Forward batch function test passed (max diff={diff_fwd:.6f})")
