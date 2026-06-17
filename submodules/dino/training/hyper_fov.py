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
Hyperbolic foveation transform for DINO.

Includes HyperbolicFoveation class and batched APIs for image/box transforms.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch import Tensor
from typing import Optional, Tuple

# Small constant for safe division in batched ops
_EPS = 1e-8


class HyperbolicFoveation(nn.Module):
    """
    Hyperbolic foveation transform using Poincaré-style radial contraction.
    
    Applies full hyperbolic projection at a specified origin and smoothly
    interpolates to identity at a configurable radius using a power-law weight.
    
    Mathematical formulation:
    
    1. Normalize pixel coords to [-1, 1]²:
       x = (u - cx) / cx,  y = (v - cy) / cy
       
    2. Compute displacement from hyperbolic origin (ox, oy):
       dx = x - ox,  dy = y - oy
       r = sqrt(dx² + dy²)
       rho = clamp(r / radius, 0, 1)
       
    3. Hyperbolic (Poincaré) contraction relative to origin:
       scale_h = tanh(alpha * r) / r
       hx = ox + dx * scale_h,  hy = oy + dy * scale_h
       
    4. Power-law radial weight:
       w = (1 - rho)^p
       
    5. Interpolated output:
       x_out = (1 - w) * x + w * hx
       y_out = (1 - w) * y + w * hy
    
    Properties:
    - Identity at radius distance from origin (circular boundary)
    - Full hyperbolic contraction at origin
    - Continuous, differentiable, radially symmetric around origin
    - Works for images, keypoints, bounding boxes
    
    Args:
        alpha: Hyperbolic strength parameter. Higher = stronger center magnification.
               Typical range: 0.5 to 2.0. Default: 1.5
        p: Interpolation sharpness (power exponent). Higher = sharper transition.
           Must be >= 1. Typical range: 1 to 4. Default: 2.0
        origin: Foveation center in [0, 1] image coordinates. Default: (0.5, 0.5) = image center
        radius: Distance from origin where transform becomes identity, in normalized [-1, 1] space.
                Default: sqrt(2) (corner distance from center). Smaller = tighter foveation region.
        edge_mode: Padding mode for grid_sample: 'border', 'zeros', 'reflection'
    """

    # Constant: default radius (corner distance from center in [-1, 1]² space)
    DEFAULT_RADIUS = math.sqrt(2.0)
    
    def __init__(
        self,
        alpha: float = 1.5,
        p: float = 2.0,
        origin: Optional[Tuple[float, float]] = None,
        radius: Optional[float] = None,
        edge_mode: str = "border",
    ):
        super().__init__()
        if p < 1.0:
            raise ValueError(f"p must be >= 1.0, got {p}")
        
        self.alpha = alpha
        self.p = p
        self.edge_mode = edge_mode
        
        # Origin in [0, 1] image coordinates
        self.origin = origin if origin is not None else (0.5, 0.5)
        # Convert to normalized [-1, 1] space for internal use
        self._ox = self.origin[0] * 2.0 - 1.0
        self._oy = self.origin[1] * 2.0 - 1.0
        
        # Identity radius in normalized space
        self.radius = radius if radius is not None else self.DEFAULT_RADIUS
        if self.radius <= 0:
            raise ValueError(f"radius must be > 0, got {self.radius}")
        
        # Cache for the distortion grid
        self._cached_grid: Optional[Tensor] = None
        self._cached_size: Optional[Tuple] = None

    def _radial_weight(self, rho: float) -> float:
        """
        Compute power-law radial weight.
        
        Args:
            rho: Normalized radius in [0, 1], where 0 = center, 1 = corner
            
        Returns:
            Weight in [0, 1]: 1 at center, 0 at corners
        """
        return (1.0 - rho) ** self.p

    def _radial_weight_tensor(self, rho: Tensor) -> Tensor:
        """Tensor version of _radial_weight."""
        return (1.0 - rho) ** self.p

    def _hyperbolic_scale(self, r: float) -> float:
        """
        Compute hyperbolic (Poincaré) scale factor.
        
        Args:
            r: Euclidean radius from center
            
        Returns:
            Scale factor: tanh(alpha * r) / r
        """
        epsilon = 1e-8
        r_safe = max(r, epsilon)
        return math.tanh(self.alpha * r_safe) / r_safe

    def _hyperbolic_scale_tensor(self, r: Tensor) -> Tensor:
        """Tensor version of _hyperbolic_scale."""
        epsilon = 1e-8
        r_safe = torch.clamp(r, min=epsilon)
        return torch.tanh(self.alpha * r_safe) / r_safe

    def _radial_scale_and_derivative(self, r: float) -> Tuple[float, float]:
        """
        Radial scaling factor lambda(r) in normalized space and its derivative d(lambda)/dr.

        Forward map satisfies (x_out - ox, y_out - oy) = lambda(r) * (x - ox, y - oy), so
        r_out = lambda(r) * r. Used for 1D inverse (solve r*lambda(r) = r_out for r).
        """
        r_safe = max(r, 1e-10)
        rho = min(r_safe / self.radius, 1.0)
        w = self._radial_weight(rho)
        scale_h = self._hyperbolic_scale(r_safe)
        lam = 1.0 - w + w * scale_h
        # d(w)/dr for r < radius: w = (1-rho)^p, rho = r/R => dw/dr = -p*(1-rho)^(p-1)/R
        dw_dr = 0.0
        if r_safe < self.radius:
            dw_dr = -self.p * ((1.0 - rho) ** (self.p - 1.0)) / self.radius
        # d(scale_h)/dr = (alpha*sech^2(alpha*r)*r - tanh(alpha*r))/r^2
        sech2 = 1.0 - math.tanh(self.alpha * r_safe) ** 2
        ds_dr = (self.alpha * sech2 * r_safe - math.tanh(self.alpha * r_safe)) / (r_safe * r_safe)
        d_lam_dr = dw_dr * (scale_h - 1.0) + w * ds_dr
        return lam, d_lam_dr

    def transform_point(self, u: float, v: float, width: int, height: int) -> Tuple[float, float]:
        """
        Transform a point from original pixel coordinates to foveated space.
        
        Args:
            u: X pixel coordinate in [0, width-1]
            v: Y pixel coordinate in [0, height-1]
            width: Image width
            height: Image height
            
        Returns:
            (u_out, v_out): Transformed pixel coordinates
        """
        # Compute image center for coordinate normalization
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        
        # Convert to normalized coordinates in [-1, 1]
        x = (u - cx) / cx if cx > 0 else 0.0
        y = (v - cy) / cy if cy > 0 else 0.0
        
        # Compute displacement from hyperbolic origin
        dx = x - self._ox
        dy = y - self._oy
        
        # Compute Euclidean radius from origin and normalized rho
        r = math.sqrt(dx * dx + dy * dy)
        rho = min(r / self.radius, 1.0)
        
        # Compute hyperbolic contraction relative to origin
        scale_h = self._hyperbolic_scale(r)
        hx = self._ox + dx * scale_h
        hy = self._oy + dy * scale_h
        
        # Compute radial weight
        w = self._radial_weight(rho)
        
        # Interpolate: identity at radius boundary (w=0), hyperbolic at origin (w=1)
        x_out = (1.0 - w) * x + w * hx
        y_out = (1.0 - w) * y + w * hy
        
        # Convert back to pixel coordinates
        u_out = x_out * cx + cx
        v_out = y_out * cy + cy
        
        return u_out, v_out

    def jacobian_at_point(self, u: float, v: float, width: int, height: int) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """
        Jacobian of the forward map (u, v) -> (u', v') in pixel space.

        Returns J such that (du'/du, dv'/du) is first column and (du'/dv, dv'/dv) is second column.
        So tangent vectors: tx = J @ (hw, 0), ty = J @ (0, hh) for half-width hw, half-height hh.
        """
        cx_img = (width - 1) / 2.0
        cy_img = (height - 1) / 2.0
        if cx_img <= 0 or cy_img <= 0:
            return (1.0, 0.0), (0.0, 1.0)

        x = (u - cx_img) / cx_img
        y = (v - cy_img) / cy_img
        dx = x - self._ox
        dy = y - self._oy
        r = math.sqrt(dx * dx + dy * dy)
        r = max(r, 1e-8)
        rho = min(r / self.radius, 1.0)

        scale_h = self._hyperbolic_scale(r)
        # d(tanh(alpha*r)/r)/dr = (alpha*sech^2(alpha*r)*r - tanh(alpha*r))/r^2
        sech2 = 1.0 - math.tanh(self.alpha * r) ** 2
        ds_dr = (self.alpha * sech2 * r - math.tanh(self.alpha * r)) / (r * r)

        hx = self._ox + dx * scale_h
        hy = self._oy + dy * scale_h
        w = self._radial_weight(rho)
        # dw/dr when r < radius: d((1-rho)^p)/dr = -p*(1-rho)^(p-1)*(1/radius)
        dw_dr = 0.0
        if r < self.radius:
            dw_dr = -self.p * ((1.0 - rho) ** (self.p - 1.0)) / self.radius

        dr_dx = dx / r
        dr_dy = dy / r
        dw_dx = dw_dr * dr_dx
        dw_dy = dw_dr * dr_dy
        ds_dx = ds_dr * dr_dx
        ds_dy = ds_dr * dr_dy

        dhx_dx = scale_h + dx * ds_dx
        dhx_dy = dx * ds_dy
        dhy_dx = dy * ds_dx
        dhy_dy = scale_h + dy * ds_dy

        # x_out = (1-w)*x + w*hx, y_out = (1-w)*y + w*hy
        dx_out_dx = (1.0 - w) + dw_dx * (hx - x) + w * dhx_dx
        dx_out_dy = dw_dy * (hx - x) + w * dhx_dy
        dy_out_dx = dw_dx * (hy - y) + w * dhy_dx
        dy_out_dy = (1.0 - w) + dw_dy * (hy - y) + w * dhy_dy

        # (u', v') = (x_out*cx + cx, y_out*cy + cy) => du'/dx_out = cx, dv'/dy_out = cy
        # dx/du = 1/cx, dy/dv = 1/cy => du'/du = dx_out/dx, du'/dv = (cx_img/cy_img)*dx_out/dy, etc.
        scale_xy = cx_img / cy_img
        scale_yx = cy_img / cx_img
        J_uu = dx_out_dx
        J_uv = scale_xy * dx_out_dy
        J_vu = scale_yx * dy_out_dx
        J_vv = dy_out_dy
        return (J_uu, J_uv), (J_vu, J_vv)

    def inverse_transform_point(self, u: float, v: float, width: int, height: int) -> Tuple[float, float]:
        """
        Transform a point from foveated space back to original pixel coordinates.

        No closed-form algebraic inverse exists: the forward map is radial with
        r_out = r * lambda(r), and lambda(r) involves tanh(alpha*r)/r and (1-r/R)^p,
        so solving r*lambda(r) = r_out for r is transcendental. We use 1D Newton
        on the radial equation (direction is preserved, so only the radius is unknown).

        Args:
            u: X pixel coordinate in foveated space (target)
            v: Y pixel coordinate in foveated space (target)
            width: Image width
            height: Image height

        Returns:
            (u_src, v_src): Source pixel coordinates in original image
        """
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        if cx <= 0 or cy <= 0:
            return u, v

        x_out = (u - cx) / cx
        y_out = (v - cy) / cy
        dx_out = x_out - self._ox
        dy_out = y_out - self._oy
        r_out = math.sqrt(dx_out * dx_out + dy_out * dy_out)

        if r_out < 1e-10:
            u_src = self._ox * cx + cx
            v_src = self._oy * cy + cy
            return u_src, v_src

        # Solve r * lambda(r) = r_out for r (1D Newton)
        r = r_out
        for _ in range(15):
            lam, d_lam_dr = self._radial_scale_and_derivative(r)
            f = r * lam - r_out
            if abs(f) < 1e-10:
                break
            f_prime = lam + r * d_lam_dr
            if abs(f_prime) < 1e-12:
                break
            r = r - f / f_prime
            r = max(r, 1e-10)

        # Source direction equals output direction; radius is r
        scale = r / r_out
        x_src = self._ox + scale * dx_out
        y_src = self._oy + scale * dy_out
        u_src = x_src * cx + cx
        v_src = y_src * cy + cy
        return u_src, v_src

    def _build_distortion_grid(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """
        Build sampling grid for image transform.
        
        For each output pixel, compute where to sample from in the input.
        This is the INVERSE of transform_point (we need source coords for grid_sample).
        """
        # Compute center in pixel space for coordinate normalization
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        
        # Create output coordinate grid in pixel space
        v_coords = torch.arange(height, device=device, dtype=dtype)
        u_coords = torch.arange(width, device=device, dtype=dtype)
        grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing='ij')
        
        # Convert to normalized coordinates [-1, 1]
        x_out = (grid_u - cx) / cx if cx > 0 else torch.zeros_like(grid_u)
        y_out = (grid_v - cy) / cy if cy > 0 else torch.zeros_like(grid_v)
        
        # Initial estimate for source position
        x_src = x_out.clone()
        y_src = y_out.clone()
        
        # Iterative inversion (match inverse_transform_point iteration count)
        for _ in range(40):
            # Forward transform current estimate
            dx = x_src - self._ox
            dy = y_src - self._oy
            r = torch.sqrt(dx * dx + dy * dy)
            rho = torch.clamp(r / self.radius, max=1.0)
            
            scale_h = self._hyperbolic_scale_tensor(r)
            hx = self._ox + dx * scale_h
            hy = self._oy + dy * scale_h
            
            w = self._radial_weight_tensor(rho)
            
            x_fwd = (1.0 - w) * x_src + w * hx
            y_fwd = (1.0 - w) * y_src + w * hy
            
            # Compute error and update
            err_x = x_out - x_fwd
            err_y = y_out - y_fwd
            
            x_src = x_src + err_x * 0.9
            y_src = y_src + err_y * 0.9
        
        # Stack into grid format for grid_sample: (1, H, W, 2) with (x, y) order
        # grid_sample expects coordinates in [-1, 1] range
        grid = torch.stack([x_src, y_src], dim=-1).unsqueeze(0)
        
        return grid

    def _get_grid(self, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        """Get cached distortion grid or compute it."""
        cache_key = (height, width, self.alpha, self.p, self.origin, self.radius)
        if self._cached_grid is not None and self._cached_size == cache_key and self._cached_grid.device == device:
            return self._cached_grid
        
        self._cached_grid = self._build_distortion_grid(height, width, device, dtype)
        self._cached_size = cache_key
        return self._cached_grid

    # -------------------------------------------------------------------------
    # Batched (vectorized) point and Jacobian helpers — no Python loops over N
    # -------------------------------------------------------------------------

    def _transform_points_batched(
        self, u: Tensor, v: Tensor, width: int, height: int
    ) -> Tuple[Tensor, Tensor]:
        """Batched forward: pixel (u, v) -> foveated (u_out, v_out). u, v: (N,)."""
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        if cx <= 0 or cy <= 0:
            return u.clone(), v.clone()
        x = (u - cx) / cx
        y = (v - cy) / cy
        dx = x - self._ox
        dy = y - self._oy
        r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
        rho = torch.clamp(r / self.radius, max=1.0)
        scale_h = torch.tanh(self.alpha * r) / r
        hx = self._ox + dx * scale_h
        hy = self._oy + dy * scale_h
        w = (1.0 - rho) ** self.p
        x_out = (1.0 - w) * x + w * hx
        y_out = (1.0 - w) * y + w * hy
        u_out = x_out * cx + cx
        v_out = y_out * cy + cy
        return u_out, v_out

    def _inverse_transform_points_batched(
        self,
        u: Tensor,
        v: Tensor,
        width: int,
        height: int,
        num_iters: int = 40,
    ) -> Tuple[Tensor, Tensor]:
        """Batched inverse: foveated (u, v) -> original (u_src, v_src). u, v: (N,)."""
        cx = (width - 1) / 2.0
        cy = (height - 1) / 2.0
        if cx <= 0 or cy <= 0:
            return u.clone(), v.clone()
        x_out = (u - cx) / cx
        y_out = (v - cy) / cy
        x_src = x_out.clone()
        y_src = y_out.clone()
        for _ in range(num_iters):
            dx = x_src - self._ox
            dy = y_src - self._oy
            r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
            rho = torch.clamp(r / self.radius, max=1.0)
            scale_h = torch.tanh(self.alpha * r) / r
            hx = self._ox + dx * scale_h
            hy = self._oy + dy * scale_h
            w = (1.0 - rho) ** self.p
            x_fwd = (1.0 - w) * x_src + w * hx
            y_fwd = (1.0 - w) * y_src + w * hy
            err_x = x_out - x_fwd
            err_y = y_out - y_fwd
            x_src = x_src + err_x * 0.9
            y_src = y_src + err_y * 0.9
        u_src = x_src * cx + cx
        v_src = y_src * cy + cy
        return u_src, v_src

    def _jacobian_at_points_batched(
        self, u: Tensor, v: Tensor, width: int, height: int
    ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """Jacobian of forward map at (u, v). Returns (J_uu, J_uv, J_vu, J_vv) each (N,)."""
        cx_img = (width - 1) / 2.0
        cy_img = (height - 1) / 2.0
        if cx_img <= 0 or cy_img <= 0:
            one = torch.ones_like(u)
            zero = torch.zeros_like(u)
            return one, zero, zero, one
        x = (u - cx_img) / cx_img
        y = (v - cy_img) / cy_img
        dx = x - self._ox
        dy = y - self._oy
        r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
        rho = torch.clamp(r / self.radius, max=1.0)
        scale_h = torch.tanh(self.alpha * r) / r
        sech2 = 1.0 - torch.tanh(self.alpha * r) ** 2
        ds_dr = (self.alpha * sech2 * r - torch.tanh(self.alpha * r)) / (r * r)
        hx = self._ox + dx * scale_h
        hy = self._oy + dy * scale_h
        w = (1.0 - rho) ** self.p
        dw_dr = torch.where(
            r < self.radius,
            -self.p * ((1.0 - rho) ** (self.p - 1.0)) / self.radius,
            torch.zeros_like(r),
        )
        dr_dx = dx / r
        dr_dy = dy / r
        dw_dx = dw_dr * dr_dx
        dw_dy = dw_dr * dr_dy
        ds_dx = ds_dr * dr_dx
        ds_dy = ds_dr * dr_dy
        dhx_dx = scale_h + dx * ds_dx
        dhx_dy = dx * ds_dy
        dhy_dx = dy * ds_dx
        dhy_dy = scale_h + dy * ds_dy
        dx_out_dx = (1.0 - w) + dw_dx * (hx - x) + w * dhx_dx
        dx_out_dy = dw_dy * (hx - x) + w * dhx_dy
        dy_out_dx = dw_dx * (hy - y) + w * dhy_dx
        dy_out_dy = (1.0 - w) + dw_dy * (hy - y) + w * dhy_dy
        scale_xy = cx_img / cy_img
        scale_yx = cy_img / cx_img
        J_uu = dx_out_dx
        J_uv = scale_xy * dx_out_dy
        J_vu = scale_yx * dy_out_dx
        J_vv = dy_out_dy
        return J_uu, J_uv, J_vu, J_vv

    def transform_image(self, image: Tensor) -> Tensor:
        """
        Apply foveation to an image.
        
        Args:
            image: Input image tensor (C, H, W) or (B, C, H, W)
            
        Returns:
            Foveated image with same shape
        """
        squeeze = image.dim() == 3
        if squeeze:
            image = image.unsqueeze(0)
        
        B, C, H, W = image.shape
        grid = self._get_grid(H, W, image.device, image.dtype)
        
        if B > 1:
            grid = grid.expand(B, -1, -1, -1)
        
        result = F.grid_sample(image, grid, mode='bilinear', padding_mode=self.edge_mode, align_corners=True)
        
        return result.squeeze(0) if squeeze else result

    def inverse_transform_image(self, image: Tensor) -> Tensor:
        """
        Apply inverse foveation to unfoveate an image.
        
        Args:
            image: Foveated image tensor (C, H, W) or (B, C, H, W)
            
        Returns:
            Unfoveated image with same shape
        """
        squeeze = image.dim() == 3
        if squeeze:
            image = image.unsqueeze(0)
        
        B, C, H, W = image.shape
        device, dtype = image.device, image.dtype
        
        # Compute center for coordinate normalization
        cx = (W - 1) / 2.0
        cy = (H - 1) / 2.0
        
        # Create coordinate grid in normalized space
        v_coords = torch.arange(H, device=device, dtype=dtype)
        u_coords = torch.arange(W, device=device, dtype=dtype)
        grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing='ij')
        
        x = (grid_u - cx) / cx if cx > 0 else torch.zeros_like(grid_u)
        y = (grid_v - cy) / cy if cy > 0 else torch.zeros_like(grid_v)
        
        # Compute forward transform (this gives us where each input pixel goes)
        # Compute displacement from hyperbolic origin
        dx = x - self._ox
        dy = y - self._oy
        r = torch.sqrt(dx * dx + dy * dy)
        rho = torch.clamp(r / self.radius, max=1.0)
        
        scale_h = self._hyperbolic_scale_tensor(r)
        hx = self._ox + dx * scale_h
        hy = self._oy + dy * scale_h
        
        w = self._radial_weight_tensor(rho)
        
        # Forward transform: where to sample FROM in foveated image
        source_x = (1.0 - w) * x + w * hx
        source_y = (1.0 - w) * y + w * hy
        
        grid = torch.stack([source_x, source_y], dim=-1).unsqueeze(0)
        if B > 1:
            grid = grid.expand(B, -1, -1, -1)
        
        result = F.grid_sample(image, grid, mode='bilinear', padding_mode=self.edge_mode, align_corners=True)
        
        return result.squeeze(0) if squeeze else result

    def transform_boxes(self, boxes: Tensor, width: int, height: int) -> Tensor:
        return self.transform_boxes_tangent(boxes, width, height)

    def inverse_transform_boxes(self, boxes: Tensor, width: int, height: int) -> Tensor:
        return self.inverse_transform_boxes_tangent(boxes, width, height)

    def transform_boxes_tangent(
        self,
        boxes: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """
        Transform boxes to projected center + tangent directions using the Jacobian.

        Maps axis-aligned half-width (hw) and half-height (hh) to tangent vectors
        in foveated space via J @ (hw, 0) and J @ (0, hh), where J is the Jacobian
        of the forward map (u,v) -> (u',v') at the box center.

        Args:
            boxes: (N,4) in normalized cx,cy,w,h

        Returns:
            (N,6):
                [cx', cy', tx_x, tx_y, ty_x, ty_y]   (pixel coordinates)
        """
        if boxes.numel() == 0:
            return boxes.new_zeros((0, 6))

        cx = boxes[:, 0] * (width - 1)
        cy = boxes[:, 1] * (height - 1)
        w = boxes[:, 2] * (width - 1)
        h = boxes[:, 3] * (height - 1)
        hw = 0.5 * w
        hh = 0.5 * h

        uc, vc = self._transform_points_batched(cx, cy, width, height)
        J_uu, J_uv, J_vu, J_vv = self._jacobian_at_points_batched(cx, cy, width, height)

        tx_x = hw * J_uu
        tx_y = hw * J_vu
        ty_x = hh * J_uv
        ty_y = hh * J_vv

        return torch.stack([uc, vc, tx_x, tx_y, ty_x, ty_y], dim=1)

    def inverse_transform_boxes_tangent(
        self,
        boxes_tangent: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """
        Invert projected center + tangents back to axis-aligned boxes using the inverse Jacobian.

        Tangent vectors in foveated space satisfy tx = J @ (hw, 0), ty = J @ (0, hh).
        So (hw, 0)^T = J^{-1} @ tx and (0, hh)^T = J^{-1} @ ty; hw and hh are recovered
        as the first component of J^{-1} @ tx and the second component of J^{-1} @ ty.

        Args:
            boxes_tangent: (N,6) [cx',cy',tx_x,tx_y,ty_x,ty_y] in pixels

        Returns:
            (N,4) normalized cx,cy,w,h in original image
        """
        if boxes_tangent.numel() == 0:
            return boxes_tangent.new_zeros((0, 4))

        cxp = boxes_tangent[:, 0]
        cyp = boxes_tangent[:, 1]
        tx_x = boxes_tangent[:, 2]
        tx_y = boxes_tangent[:, 3]
        ty_x = boxes_tangent[:, 4]
        ty_y = boxes_tangent[:, 5]

        cx, cy = self._inverse_transform_points_batched(cxp, cyp, width, height)
        J_uu, J_uv, J_vu, J_vv = self._jacobian_at_points_batched(cx, cy, width, height)

        det = J_uu * J_vv - J_uv * J_vu
        det = torch.abs(det).clamp(min=_EPS) * torch.sign(det + _EPS)
        J_inv_00 = J_vv / det
        J_inv_01 = -J_uv / det
        J_inv_10 = -J_vu / det
        J_inv_11 = J_uu / det

        hw = (J_inv_00 * tx_x + J_inv_01 * tx_y).clamp(min=0.0)
        hh = (J_inv_10 * ty_x + J_inv_11 * ty_y).clamp(min=0.0)

        wh = width - 1
        hh_img = height - 1
        out = torch.stack(
            [
                cx / wh,
                cy / hh_img,
                (2.0 * hw / wh).clamp(max=1.0),
                (2.0 * hh / hh_img).clamp(max=1.0),
            ],
            dim=1,
        )
        return out.clamp(0, 1)

    def boxes_tangent_to_magnitude(
        self,
        boxes_tangent: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """
        Re-parameterize tangent boxes to 4 parameters: center (2) + tangent magnitudes (2).

        In hyperbolic/foveated space the tangent directions are determined by the
        Jacobian at the (inverse-mapped) center, so we only need to store the
        magnitudes. Assumes this transform's parameters (alpha, p, origin, radius)
        are known when converting back.

        Args:
            boxes_tangent: (N, 6) [cx', cy', tx_x, tx_y, ty_x, ty_y] in pixels

        Returns:
            (N, 4) [cx', cy', ||tx||, ||ty||] in pixels (center + two magnitudes)
        """
        if boxes_tangent.numel() == 0:
            return boxes_tangent.new_zeros((0, 4))
        cxp = boxes_tangent[:, 0:1]
        cyp = boxes_tangent[:, 1:2]
        tx = boxes_tangent[:, 2:4]
        ty = boxes_tangent[:, 4:6]
        norm_tx = tx.norm(dim=1, keepdim=True)
        norm_ty = ty.norm(dim=1, keepdim=True)
        return torch.cat([cxp, cyp, norm_tx, norm_ty], dim=1)

    def boxes_magnitude_to_tangent(
        self,
        boxes_mag: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """
        Convert 4-parameter hyperbolic boxes (center + magnitudes) back to tangent form.

        Reconstructs tangent directions from the Jacobian at the inverse-mapped center,
        then scales by the stored magnitudes. Requires this transform's parameters to match
        the ones used when producing the 4-param representation.

        Args:
            boxes_mag: (N, 4) [cx', cy', ||tx||, ||ty||] in pixels

        Returns:
            (N, 6) [cx', cy', tx_x, tx_y, ty_x, ty_y] in pixels
        """
        if boxes_mag.numel() == 0:
            return boxes_mag.new_zeros((0, 6))

        cxp = boxes_mag[:, 0]
        cyp = boxes_mag[:, 1]
        m_tx = boxes_mag[:, 2]
        m_ty = boxes_mag[:, 3]

        cx, cy = self._inverse_transform_points_batched(cxp, cyp, width, height)
        J_uu, J_uv, J_vu, J_vv = self._jacobian_at_points_batched(cx, cy, width, height)

        norm_col1 = torch.sqrt(J_uu * J_uu + J_vu * J_vu).clamp(min=_EPS)
        norm_col2 = torch.sqrt(J_uv * J_uv + J_vv * J_vv).clamp(min=_EPS)
        scale_tx = m_tx / norm_col1
        scale_ty = m_ty / norm_col2

        out = boxes_mag.new_zeros((boxes_mag.shape[0], 6))
        out[:, 0] = cxp
        out[:, 1] = cyp
        out[:, 2] = scale_tx * J_uu
        out[:, 3] = scale_tx * J_vu
        out[:, 4] = scale_ty * J_uv
        out[:, 5] = scale_ty * J_vv
        return out

    def forward(
        self,
        image: Tensor,
        boxes: Optional[Tensor] = None,
        width: int = 0,
        height: int = 0
    ):
        transformed_image = self.transform_image(image)

        if boxes is not None:
            if width == 0 or height == 0:
                if image.dim() == 3:
                    _, h, w = image.shape
                else:
                    _, _, h, w = image.shape
                width, height = w, h

            transformed_boxes = self.transform_boxes_tangent(
                boxes, width, height
            )
        else:
            transformed_boxes = None

        return transformed_image, transformed_boxes

    def __repr__(self) -> str:
        parts = [f"alpha={self.alpha}", f"p={self.p}"]
        if self.origin != (0.5, 0.5):
            parts.append(f"origin={self.origin}")
        if self.radius != self.DEFAULT_RADIUS:
            parts.append(f"radius={self.radius:.4f}")
        if self.edge_mode != "border":
            parts.append(f"edge_mode='{self.edge_mode}'")
        return f"HyperbolicFoveation({', '.join(parts)})"


# -------------------------------------------------------------------------
# Batched (vectorized over batch dimension B) APIs for training
# -------------------------------------------------------------------------

def _build_distortion_grid_batch(
    origin: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype,
    num_iters: int = 40,
) -> Tensor:
    """
    Build sampling grids for batched image transform.
    origin: (B, 2) in [0, 1]. radius, alpha, p: (B,) or (B, 1).
    Returns grid (B, H, W, 2) in [-1, 1] for grid_sample.
    """
    B = origin.size(0)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    v_coords = torch.arange(height, device=device, dtype=dtype)
    u_coords = torch.arange(width, device=device, dtype=dtype)
    grid_v, grid_u = torch.meshgrid(v_coords, u_coords, indexing="ij")
    # (H, W) -> (1, H, W); will broadcast with (B, 1, 1)
    x_out = ((grid_u - cx) / cx if cx > 0 else torch.zeros_like(grid_u)).unsqueeze(0).expand(B, -1, -1)
    y_out = ((grid_v - cy) / cy if cy > 0 else torch.zeros_like(grid_v)).unsqueeze(0).expand(B, -1, -1)
    ox = (origin[:, 0] * 2.0 - 1.0).view(B, 1, 1)
    oy = (origin[:, 1] * 2.0 - 1.0).view(B, 1, 1)
    rad = radius.view(B, 1, 1)
    alp = alpha.view(B, 1, 1)
    pw = p.view(B, 1, 1)

    x_src = x_out.clone()
    y_src = y_out.clone()
    for _ in range(num_iters):
        dx = x_src - ox
        dy = y_src - oy
        r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
        rho = torch.clamp(r / rad, max=1.0)
        scale_h = torch.tanh(alp * r) / r
        hx = ox + dx * scale_h
        hy = oy + dy * scale_h
        w = (1.0 - rho) ** pw
        x_fwd = (1.0 - w) * x_src + w * hx
        y_fwd = (1.0 - w) * y_src + w * hy
        err_x = x_out - x_fwd
        err_y = y_out - y_fwd
        x_src = x_src + err_x * 0.9
        y_src = y_src + err_y * 0.9

    grid = torch.stack([x_src, y_src], dim=-1)
    return grid


def transform_image_batch(
    images: Tensor,
    origin: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
    edge_mode: str = "border",
) -> Tensor:
    """
    Apply foveation to a batch of images with per-image params.
    images: (B, C, H, W). origin: (B, 2) in [0, 1]. radius, alpha, p: (B,) or (B, 1).
    Returns (B, C, H, W).
    """
    B, C, H, W = images.shape
    device, dtype = images.device, images.dtype
    grid = _build_distortion_grid_batch(origin, radius, alpha, p, H, W, device, dtype)
    return F.grid_sample(
        images, grid, mode="bilinear", padding_mode=edge_mode, align_corners=True
    )


def _transform_points_batched_params(
    u: Tensor,
    v: Tensor,
    width: int,
    height: int,
    ox: Tensor,
    oy: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Batched over B and N: u, v (B, N) -> (u_out, v_out) (B, N). ox, oy in [0,1]; radius, alpha, p: (B,) or (B, 1)."""
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    if cx <= 0 or cy <= 0:
        return u.clone(), v.clone()
    # (B, N)
    x = (u - cx) / cx
    y = (v - cy) / cy
    # Origin from [0,1] to [-1,1]
    ox_b = (ox.view(-1, 1) if ox.dim() == 1 else ox) * 2.0 - 1.0
    oy_b = (oy.view(-1, 1) if oy.dim() == 1 else oy) * 2.0 - 1.0
    rad_b = radius.view(-1, 1) if radius.dim() == 1 else radius
    alp_b = alpha.view(-1, 1) if alpha.dim() == 1 else alpha
    pw_b = p.view(-1, 1) if p.dim() == 1 else p
    dx = x - ox_b
    dy = y - oy_b
    r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
    rho = torch.clamp(r / rad_b, max=1.0)
    scale_h = torch.tanh(alp_b * r) / r
    hx = ox_b + dx * scale_h
    hy = oy_b + dy * scale_h
    w = (1.0 - rho) ** pw_b
    x_out = (1.0 - w) * x + w * hx
    y_out = (1.0 - w) * y + w * hy
    u_out = x_out * cx + cx
    v_out = y_out * cy + cy
    return u_out, v_out


def _jacobian_at_points_batched_params(
    u: Tensor,
    v: Tensor,
    width: int,
    height: int,
    ox: Tensor,
    oy: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Jacobian at (u, v). u, v (B, N); ox, oy in [0,1]. Returns J_uu, J_uv, J_vu, J_vv each (B, N)."""
    cx_img = (width - 1) / 2.0
    cy_img = (height - 1) / 2.0
    if cx_img <= 0 or cy_img <= 0:
        one = torch.ones_like(u)
        zero = torch.zeros_like(u)
        return one, zero, zero, one
    x = (u - cx_img) / cx_img
    y = (v - cy_img) / cy_img
    ox_b = (ox.view(-1, 1) if ox.dim() == 1 else ox) * 2.0 - 1.0
    oy_b = (oy.view(-1, 1) if oy.dim() == 1 else oy) * 2.0 - 1.0
    rad_b = radius.view(-1, 1) if radius.dim() == 1 else radius
    alp_b = alpha.view(-1, 1) if alpha.dim() == 1 else alpha
    pw_b = p.view(-1, 1) if p.dim() == 1 else p
    dx = x - ox_b
    dy = y - oy_b
    r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
    rho = torch.clamp(r / rad_b, max=1.0)
    scale_h = torch.tanh(alp_b * r) / r
    sech2 = 1.0 - torch.tanh(alp_b * r) ** 2
    ds_dr = (alp_b * sech2 * r - torch.tanh(alp_b * r)) / (r * r)
    hx = ox_b + dx * scale_h
    hy = oy_b + dy * scale_h
    w = (1.0 - rho) ** pw_b
    dw_dr = torch.where(
        r < rad_b,
        -pw_b * ((1.0 - rho) ** (pw_b - 1.0)) / rad_b,
        torch.zeros_like(r),
    )
    dr_dx = dx / r
    dr_dy = dy / r
    dw_dx = dw_dr * dr_dx
    dw_dy = dw_dr * dr_dy
    ds_dx = ds_dr * dr_dx
    ds_dy = ds_dr * dr_dy
    dhx_dx = scale_h + dx * ds_dx
    dhx_dy = dx * ds_dy
    dhy_dx = dy * ds_dx
    dhy_dy = scale_h + dy * ds_dy
    dx_out_dx = (1.0 - w) + dw_dx * (hx - x) + w * dhx_dx
    dx_out_dy = dw_dy * (hx - x) + w * dhx_dy
    dy_out_dx = dw_dx * (hy - y) + w * dhy_dx
    dy_out_dy = (1.0 - w) + dw_dy * (hy - y) + w * dhy_dy
    scale_xy = cx_img / cy_img
    scale_yx = cy_img / cx_img
    J_uu = dx_out_dx
    J_uv = scale_xy * dx_out_dy
    J_vu = scale_yx * dy_out_dx
    J_vv = dy_out_dy
    return J_uu, J_uv, J_vu, J_vv


def _inverse_transform_points_batched_params(
    u: Tensor,
    v: Tensor,
    width: int,
    height: int,
    ox: Tensor,
    oy: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
    num_iters: int = 40,
) -> Tuple[Tensor, Tensor]:
    """Batched inverse: (u, v) (B, N) in foveated -> (u_src, v_src) (B, N). ox, oy in [0,1]."""
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    if cx <= 0 or cy <= 0:
        return u.clone(), v.clone()
    x_out = (u - cx) / cx
    y_out = (v - cy) / cy
    x_src = x_out.clone()
    y_src = y_out.clone()
    ox_b = (ox.view(-1, 1) if ox.dim() == 1 else ox) * 2.0 - 1.0
    oy_b = (oy.view(-1, 1) if oy.dim() == 1 else oy) * 2.0 - 1.0
    rad_b = radius.view(-1, 1) if radius.dim() == 1 else radius
    alp_b = alpha.view(-1, 1) if alpha.dim() == 1 else alpha
    pw_b = p.view(-1, 1) if p.dim() == 1 else p
    for _ in range(num_iters):
        dx = x_src - ox_b
        dy = y_src - oy_b
        r = torch.sqrt(dx * dx + dy * dy).clamp(min=_EPS)
        rho = torch.clamp(r / rad_b, max=1.0)
        scale_h = torch.tanh(alp_b * r) / r
        hx = ox_b + dx * scale_h
        hy = oy_b + dy * scale_h
        w = (1.0 - rho) ** pw_b
        x_fwd = (1.0 - w) * x_src + w * hx
        y_fwd = (1.0 - w) * y_src + w * hy
        err_x = x_out - x_fwd
        err_y = y_out - y_fwd
        x_src = x_src + err_x * 0.9
        y_src = y_src + err_y * 0.9
    u_src = x_src * cx + cx
    v_src = y_src * cy + cy
    return u_src, v_src


def transform_boxes_tangent_batch(
    boxes: Tensor,
    num_boxes: Tensor,
    width: int,
    height: int,
    origin: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
) -> Tensor:
    """
    Transform boxes to tangent form for a batch. boxes: (B, N, 4) normalized cx,cy,w,h.
    num_boxes: (B,) actual count per batch. origin: (B, 2), radius, alpha, p: (B,).
    Returns (B, N, 6) tangent [cx', cy', tx_x, tx_y, ty_x, ty_y] in pixels.
    """
    B, N, _ = boxes.shape
    device = boxes.device
    dtype = boxes.dtype
    cx = (boxes[:, :, 0] * (width - 1)).to(dtype)
    cy = (boxes[:, :, 1] * (height - 1)).to(dtype)
    w = boxes[:, :, 2] * (width - 1)
    h = boxes[:, :, 3] * (height - 1)
    hw = 0.5 * w
    hh = 0.5 * h

    uc, vc = _transform_points_batched_params(
        cx, cy, width, height, origin[:, 0], origin[:, 1], radius, alpha, p
    )
    J_uu, J_uv, J_vu, J_vv = _jacobian_at_points_batched_params(
        cx, cy, width, height, origin[:, 0], origin[:, 1], radius, alpha, p
    )

    tx_x = hw * J_uu
    tx_y = hw * J_vu
    ty_x = hh * J_uv
    ty_y = hh * J_vv
    out = torch.stack([uc, vc, tx_x, tx_y, ty_x, ty_y], dim=-1)
    return out


def boxes_tangent_to_magnitude_batch(boxes_tangent: Tensor) -> Tensor:
    """(B, N, 6) -> (B, N, 4) [cx', cy', ||tx||, ||ty||]. No params needed."""
    if boxes_tangent.numel() == 0:
        return boxes_tangent.new_zeros((*boxes_tangent.shape[:2], 4))
    cxp = boxes_tangent[:, :, 0:1]
    cyp = boxes_tangent[:, :, 1:2]
    tx = boxes_tangent[:, :, 2:4]
    ty = boxes_tangent[:, :, 4:6]
    norm_tx = tx.norm(dim=2, keepdim=True)
    norm_ty = ty.norm(dim=2, keepdim=True)
    return torch.cat([cxp, cyp, norm_tx, norm_ty], dim=2)


def boxes_magnitude_to_tangent_batch(
    boxes_mag: Tensor,
    width: int,
    height: int,
    origin: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
) -> Tensor:
    """(B, N, 4) [cx', cy', ||tx||, ||ty||] -> (B, N, 6) tangent. origin (B, 2), radius, alpha, p (B,)."""
    if boxes_mag.numel() == 0:
        return boxes_mag.new_zeros((*boxes_mag.shape[:2], 6))
    cxp = boxes_mag[:, :, 0]
    cyp = boxes_mag[:, :, 1]
    m_tx = boxes_mag[:, :, 2]
    m_ty = boxes_mag[:, :, 3]
    cx, cy = _inverse_transform_points_batched_params(
        cxp, cyp, width, height, origin[:, 0], origin[:, 1], radius, alpha, p
    )
    J_uu, J_uv, J_vu, J_vv = _jacobian_at_points_batched_params(
        cx, cy, width, height, origin[:, 0], origin[:, 1], radius, alpha, p
    )
    norm_col1 = torch.sqrt(J_uu * J_uu + J_vu * J_vu).clamp(min=_EPS)
    norm_col2 = torch.sqrt(J_uv * J_uv + J_vv * J_vv).clamp(min=_EPS)
    scale_tx = m_tx / norm_col1
    scale_ty = m_ty / norm_col2
    out = boxes_mag.new_zeros((*boxes_mag.shape[:2], 6))
    out[:, :, 0] = cxp
    out[:, :, 1] = cyp
    out[:, :, 2] = scale_tx * J_uu
    out[:, :, 3] = scale_tx * J_vu
    out[:, :, 4] = scale_ty * J_uv
    out[:, :, 5] = scale_ty * J_vv
    return out


def inverse_transform_boxes_tangent_batch(
    boxes_tangent: Tensor,
    width: int,
    height: int,
    origin: Tensor,
    radius: Tensor,
    alpha: Tensor,
    p: Tensor,
    num_iters: int = 40,
) -> Tensor:
    """
    (B, N, 6) tangent -> (B, N, 4) normalized cx, cy, w, h in [0, 1].
    origin (B, 2), radius, alpha, p (B,). num_iters: iterations for point inverse (default 40).
    """
    if boxes_tangent.numel() == 0:
        return boxes_tangent.new_zeros((*boxes_tangent.shape[:2], 4))
    cxp = boxes_tangent[:, :, 0]
    cyp = boxes_tangent[:, :, 1]
    tx_x = boxes_tangent[:, :, 2]
    tx_y = boxes_tangent[:, :, 3]
    ty_x = boxes_tangent[:, :, 4]
    ty_y = boxes_tangent[:, :, 5]
    cx, cy = _inverse_transform_points_batched_params(
        cxp, cyp, width, height, origin[:, 0], origin[:, 1], radius, alpha, p, num_iters=num_iters
    )
    J_uu, J_uv, J_vu, J_vv = _jacobian_at_points_batched_params(
        cx, cy, width, height, origin[:, 0], origin[:, 1], radius, alpha, p
    )
    det = J_uu * J_vv - J_uv * J_vu
    det = torch.abs(det).clamp(min=_EPS) * torch.sign(det + _EPS)
    J_inv_00 = J_vv / det
    J_inv_01 = -J_uv / det
    J_inv_10 = -J_vu / det
    J_inv_11 = J_uu / det
    hw = (J_inv_00 * tx_x + J_inv_01 * tx_y).clamp(min=0.0)
    hh = (J_inv_10 * ty_x + J_inv_11 * ty_y).clamp(min=0.0)
    wh = width - 1
    hh_img = height - 1
    out = boxes_tangent.new_zeros((*boxes_tangent.shape[:2], 4))
    out[:, :, 0] = (cx / wh).clamp(0, 1)
    out[:, :, 1] = (cy / hh_img).clamp(0, 1)
    out[:, :, 2] = (2.0 * hw / wh).clamp(max=1.0)
    out[:, :, 3] = (2.0 * hh / hh_img).clamp(max=1.0)
    return out.clamp(0, 1)


def plot_curved_box_boundaries(
    ax,
    boxes: Tensor,
    transform: "HyperbolicFoveation",
    width: int,
    height: int,
    num_samples: int = 50,
    colors=None,
    linewidth: float = 1.5,
):
    """
    Plot the curved boundaries of axis-aligned boxes when viewed in the foveated space.

    In the original Euclidean space each box is a rectangle. The foveation transform
    is nonlinear, so when we map points from the original box boundary into the
    foveated image, straight edges become curves. This function samples points along
    each of the four edges of every box, transforms them with transform_point, and
    draws the resulting curves on the given matplotlib axis (in foveated pixel coords).

    Args:
        ax: Matplotlib Axes to draw on (should show the foveated image in image coords).
        boxes: (N, 4) tensor, normalized [cx, cy, w, h] in [0, 1].
        transform: HyperbolicFoveation instance (must have transform_point).
        width: Image width in pixels.
        height: Image height in pixels.
        num_samples: Number of points per edge for smooth curves.
        colors: Optional list of N color specs; default uses matplotlib cycle.
        linewidth: Line width for the curved boundaries. Default: 1.5.
    """
    import matplotlib.pyplot as plt
    import numpy as np

    if boxes.numel() == 0:
        return

    N = boxes.shape[0]
    cx_px = boxes[:, 0].numpy() * (width - 1)
    cy_px = boxes[:, 1].numpy() * (height - 1)
    w_px = boxes[:, 2].numpy() * (width - 1)
    h_px = boxes[:, 3].numpy() * (height - 1)

    if colors is None:
        cmap = plt.get_cmap("tab10")
        colors = [cmap(i % 10) for i in range(N)]

    for i in range(N):
        cxi, cyi = float(cx_px[i]), float(cy_px[i])
        wi, hi = float(w_px[i]), float(h_px[i])
        hw, hh = wi / 2.0, hi / 2.0

        # Four edges: (u,v) segments in original pixel space
        # Edge order: top, right, bottom, left (closed loop)
        edges = [
            (np.linspace(cxi - hw, cxi + hw, num_samples), np.full(num_samples, cyi - hh)),  # top
            (np.full(num_samples, cxi + hw), np.linspace(cyi - hh, cyi + hh, num_samples)),  # right
            (np.linspace(cxi + hw, cxi - hw, num_samples), np.full(num_samples, cyi + hh)),  # bottom
            (np.full(num_samples, cxi - hw), np.linspace(cyi + hh, cyi - hh, num_samples)),  # left
        ]

        for u_arr, v_arr in edges:
            u_out = []
            v_out = []
            for u, v in zip(u_arr, v_arr):
                uo, vo = transform.transform_point(float(u), float(v), width, height)
                u_out.append(uo)
                v_out.append(vo)
            ax.plot(u_out, v_out, color=colors[i], linewidth=linewidth, alpha=0.9)

    ax.set_xlim(0, width - 1)
    ax.set_ylim(height - 1, 0)
    ax.set_aspect("equal")


def plot_rectangular_boxes(
    ax,
    boxes: Tensor,
    width: int,
    height: int,
    color: str = "C0",
    linewidth: float = 2.0,
    linestyle: str = "-",
    alpha: float = 1.0,
):
    """
    Draw axis-aligned box outlines on a matplotlib axis (Euclidean pixel coords).

    Args:
        ax: Matplotlib Axes (extent should be (0, width-1, height-1, 0)).
        boxes: (N, 4) tensor, normalized [cx, cy, w, h] in [0, 1].
        width: Image width in pixels.
        height: Image height in pixels.
        color: Line color.
        linewidth: Line width.
        linestyle: Line style (e.g. '-' or '--').
        alpha: Line alpha.
    """
    if boxes.numel() == 0:
        return
    N = boxes.shape[0]
    cx_px = boxes[:, 0].numpy() * (width - 1)
    cy_px = boxes[:, 1].numpy() * (height - 1)
    w_px = boxes[:, 2].numpy() * (width - 1)
    h_px = boxes[:, 3].numpy() * (height - 1)
    for i in range(N):
        cxi, cyi = float(cx_px[i]), float(cy_px[i])
        wi, hi = float(w_px[i]), float(h_px[i])
        hw, hh = wi / 2.0, hi / 2.0
        x_vals = [cxi - hw, cxi + hw, cxi + hw, cxi - hw, cxi - hw]
        y_vals = [cyi - hh, cyi - hh, cyi + hh, cyi + hh, cyi - hh]
        ax.plot(x_vals, y_vals, color=color, linewidth=linewidth, linestyle=linestyle, alpha=alpha)


# Backwards compatibility
FisheyeTransform = HyperbolicFoveation


if __name__ == "__main__":
    import os
    import random

    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Reproducibility
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    H, W = 400, 400
    out_dir = "outputs/hyper_fov_test"
    os.makedirs(out_dir, exist_ok=True)

    # 1) White image with grid and boxes
    img = torch.ones(3, H, W)
    grid_step = 40
    for i in range(0, H, grid_step):
        img[:, i, :] = 0.75
    for j in range(0, W, grid_step):
        img[:, :, j] = 0.75

    # Normalized boxes [cx, cy, w, h]
    boxes_norm = torch.tensor([
        [0.35, 0.35, 0.2, 0.15],
        [0.65, 0.5, 0.25, 0.2],
        [0.5, 0.75, 0.15, 0.12],
    ], dtype=torch.float32)

    # Draw box outlines on image (pixel coords)
    for k in range(boxes_norm.shape[0]):
        cx = boxes_norm[k, 0].item() * (W - 1)
        cy = boxes_norm[k, 1].item() * (H - 1)
        w = boxes_norm[k, 2].item() * (W - 1)
        h = boxes_norm[k, 3].item() * (H - 1)
        x1, y1 = int(cx - w / 2), int(cy - h / 2)
        x2, y2 = int(cx + w / 2), int(cy + h / 2)
        img[:, max(0, y1) : min(H, y1 + 2), x1 : x2 + 1] = 0.0
        img[:, max(0, y2 - 2) : min(H, y2 + 1), x1 : x2 + 1] = 0.0
        img[:, y1 : y2 + 1, max(0, x1) : min(W, x1 + 2)] = 0.0
        img[:, y1 : y2 + 1, max(0, x2 - 2) : min(W, x2 + 1)] = 0.0

    # Save original
    orig_np = img.permute(1, 2, 0).numpy()
    plt.imsave(os.path.join(out_dir, "original.png"), np.clip(orig_np, 0, 1))

    # 2) Several randomized transforms
    n_transforms = 4
    for t in range(n_transforms):
        origin = (random.uniform(0.2, 0.8), random.uniform(0.2, 0.8))
        radius = random.uniform(0.5 * math.sqrt(2.0), 1.5 * math.sqrt(2.0))
        alpha = random.uniform(1.0, 2.0)
        p = random.uniform(1.0, 3.0)

        transform = HyperbolicFoveation(alpha=alpha, p=p, origin=origin, radius=radius)
        fov_img = transform.transform_image(img)
        boxes_tangent = transform.transform_boxes_tangent(boxes_norm, W, H)

        # Save transformed image (grid shows spatial warping)
        fov_np = fov_img.permute(1, 2, 0).numpy()
        plt.imsave(
            os.path.join(out_dir, f"transformed_origin_{origin[0]:.2f}_{origin[1]:.2f}_r{radius:.2f}.png"),
            np.clip(fov_np, 0, 1),
        )

        # Figure: transformed image + curved box boundaries
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(np.clip(fov_np, 0, 1), extent=(0, W - 1, H - 1, 0))
        plot_curved_box_boundaries(ax, boxes_norm, transform, W, H, num_samples=60)
        ax.set_title(f"origin={origin}, radius={radius:.2f}, alpha={alpha:.2f}")
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_dir, f"curved_boxes_origin_{origin[0]:.2f}_{origin[1]:.2f}_r{radius:.2f}.png"),
            dpi=120,
            bbox_inches="tight",
        )
        plt.close(fig)

        # Round-trip test: Euclidean -> Hyp -> Euclidean (dashed boxes = same as "round-trip")
        boxes_back = transform.inverse_transform_boxes_tangent(boxes_tangent, W, H)
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
        ax.imshow(np.clip(orig_np, 0, 1), extent=(0, W - 1, H - 1, 0))
        plot_rectangular_boxes(
            ax, boxes_norm, W, H, color="C0", linewidth=2.0, linestyle="-", alpha=0.9
        )
        plot_rectangular_boxes(
            ax, boxes_back, W, H, color="C3", linewidth=1.5, linestyle="--", alpha=0.9
        )
        ax.set_xlim(0, W - 1)
        ax.set_ylim(H - 1, 0)
        ax.set_aspect("equal")
        ax.set_title(
            f"Round-trip (solid=original, dashed=Euclidean→Hyp→Euclidean)\n"
            f"origin={origin}, radius={radius:.2f}, alpha={alpha:.2f}"
        )
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_dir, f"roundtrip_boxes_origin_{origin[0]:.2f}_{origin[1]:.2f}_r{radius:.2f}.png"),
            dpi=120,
            bbox_inches="tight",
        )
        plt.close(fig)

    print(f"Saved original and {n_transforms} transformed images + curved boundaries + round-trip to {out_dir}/")
