#!/usr/bin/env python3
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
# pyright: reportMissingImports=false

"""
Test the SAM3 foveation network.

Loads a trained checkpoint, runs on test-set images, and saves visualizations:
1. Mean and variance drawn as a circle (center = mean, radius ∝ sqrt(variance)).
2. Hyperbolic foveation applied using the estimated mean and variance-derived radius.

Usage:
    python scripts/test_foveation_net.py \\
        --checkpoint outputs/foveation_net/checkpoints/last.ckpt \\
        --data_root /path/to/torc-data \\
        --output_dir outputs/foveation_net/test
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES_DIR = REPO_ROOT / "submodules"
for path in (SUBMODULES_DIR / "dino", SUBMODULES_DIR / "sam3"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
from PIL import Image, ImageDraw, ImageFont

from datasets.torc_dataset import ImageDetectionDataset
from models.dino.sam3_foveation_net import build_sam3_foveation_net
from training.foveation_net_module import FoveationNetLightningModule
from training.foveation_utils import mean_var_to_foveation_params
from training.hyper_fov import HyperbolicFoveation


def circle_radius_pixels(var_xy: torch.Tensor, width: int, height: int, radius_scale: float = 2.0) -> float:
    """Radius in pixels for drawing the variance circle (radius_scale sigma)."""
    if var_xy.dim() == 2:
        var_xy = var_xy.squeeze(0)
    vx, vy = var_xy[0].item(), var_xy[1].item()
    std_avg = math.sqrt(max((vx + vy) * 0.5, 1e-8))
    r_px = radius_scale * std_avg * min(width, height) * 0.5
    return max(3.0, r_px)


def draw_mean_var_circle(
    image: torch.Tensor,
    mean_xy: torch.Tensor,
    var_xy: torch.Tensor,
    radius_scale: float = 2.0,
    circle_color: str = "lime",
    center_color: str = "red",
    width: int = 3,
) -> Image.Image:
    """Draw estimated mean (center) and variance (circle) on the image."""
    _, H, W = image.shape
    img_np = (image.permute(1, 2, 0).cpu().numpy() * 255).astype("uint8")
    pil_img = Image.fromarray(img_np)
    draw = ImageDraw.Draw(pil_img)

    if mean_xy.dim() == 2:
        mean_xy = mean_xy.squeeze(0)
    cx_px = mean_xy[0].item() * (W - 1)
    cy_px = mean_xy[1].item() * (H - 1)
    r_px = circle_radius_pixels(var_xy, W, H, radius_scale)

    draw.ellipse(
        [cx_px - r_px, cy_px - r_px, cx_px + r_px, cy_px + r_px],
        outline=circle_color,
        width=width,
    )
    ms = 8
    draw.line([cx_px - ms, cy_px, cx_px + ms, cy_px], fill=center_color, width=2)
    draw.line([cx_px, cy_px - ms, cx_px, cy_px + ms], fill=center_color, width=2)

    return pil_img


def create_comparison(
    orig_pil: Image.Image,
    foveated_pil: Image.Image,
    title_orig: str = "Mean & variance (circle)",
    title_fov: str = "Hyperbolic foveation",
) -> Image.Image:
    """Side-by-side image with titles."""
    max_height = max(orig_pil.height, foveated_pil.height)
    total_width = orig_pil.width + foveated_pil.width + 20
    out = Image.new("RGB", (total_width, max_height + 40), color="white")
    out.paste(orig_pil, (0, 40))
    out.paste(foveated_pil, (orig_pil.width + 20, 40))
    draw = ImageDraw.Draw(out)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 20)
    except (OSError, IOError):
        font = ImageFont.load_default()
    draw.text((orig_pil.width // 2 - 80, 10), title_orig, fill="black", font=font)
    draw.text((orig_pil.width + 20 + foveated_pil.width // 2 - 90, 10), title_fov, fill="black", font=font)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test foveation network and save visualizations")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to Lightning checkpoint")
    parser.add_argument("--data_root", type=str, required=True, help="Torc dataset root")
    parser.add_argument("--camera_id", type=str, default="forward_center_medium_ID065")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_images", type=int, default=8)
    parser.add_argument(
        "--foveation_net_size",
        type=int,
        default=1008,
        help="Input image size (must match training)",
    )
    parser.add_argument("--hidden_dim", type=int, default=256, help="MLP hidden dim (must match training)")
    parser.add_argument("--radius_scale", type=float, default=2.0)
    parser.add_argument("--alpha", type=float, default=2.0, help="Hyperbolic foveation strength")
    parser.add_argument("--p", type=float, default=1.0, help="Hyperbolic foveation interpolation power")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir or str(REPO_ROOT / "outputs" / "foveation_net" / "test")
    os.makedirs(output_dir, exist_ok=True)
    print(f"Output directory: {output_dir}")

    print("Loading test dataset...")
    dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode="ax_boxes",
        target_size=args.foveation_net_size,
        test_mode=True,
    )
    print(f"Test set size: {len(dataset)}")

    print("Building model and loading checkpoint...")
    model = build_sam3_foveation_net(
        sam3_checkpoint=None,
        device=device,
        img_size=args.foveation_net_size,
        freeze_backbone=True,
        hidden_dim=args.hidden_dim,
    )
    lightning_module = FoveationNetLightningModule.load_from_checkpoint(
        args.checkpoint,
        model=model,
        map_location=device,
    )
    model = lightning_module.model
    model.eval()

    img_mean = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.5, 0.5, 0.5], device=device).view(1, 3, 1, 1)

    torch.manual_seed(args.seed)
    n = min(args.num_images, len(dataset))
    indices = torch.randperm(len(dataset), device="cpu")[:n].tolist()

    for i, idx in enumerate(indices):
        sample = dataset[idx]
        image = sample["image"].unsqueeze(0).to(device)
        _, _, H, W = image.shape

        with torch.no_grad():
            normalized = (image - img_mean) / img_std
            out = model(normalized)
        mean_xy = out["mean_xy"].squeeze(0).cpu()
        var_xy = out["var_xy"].squeeze(0).cpu()

        origin, radius_norm, alpha, p = mean_var_to_foveation_params(
            mean_xy,
            var_xy,
            radius_scale=args.radius_scale,
            alpha=args.alpha,
            p=args.p,
        )

        img_single = image.squeeze(0).cpu()
        orig_with_circle = draw_mean_var_circle(
            img_single,
            mean_xy,
            var_xy,
            radius_scale=args.radius_scale,
        )

        transform = HyperbolicFoveation(
            alpha=alpha,
            p=p,
            origin=origin,
            radius=radius_norm,
            edge_mode="border",
        )
        foveated = transform.transform_image(img_single.unsqueeze(0).to(device)).squeeze(0).cpu()
        foveated_pil = Image.fromarray((foveated.permute(1, 2, 0).numpy() * 255).astype("uint8"))

        comparison = create_comparison(
            orig_with_circle,
            foveated_pil,
            title_orig="Mean & variance (circle)",
            title_fov=f"Hyperbolic foveation (α={alpha:.2f}, p={p:.2f})",
        )
        out_path = os.path.join(output_dir, f"foveation_net_{i:04d}.png")
        comparison.save(out_path)
        print(
            f"  Saved: {out_path} (mean=({mean_xy[0]:.3f}, {mean_xy[1]:.3f}), "
            f"var=({var_xy[0]:.4f}, {var_xy[1]:.4f}), radius_norm={radius_norm:.4f})"
        )

    print("Done.")


if __name__ == "__main__":
    main()
