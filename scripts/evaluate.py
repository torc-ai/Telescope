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

"""Evaluate the two-stage Torc detectors and compute COCO-style mAP."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES_DIR = REPO_ROOT / "submodules"
for path in (SUBMODULES_DIR / "dino", SUBMODULES_DIR / "sam3"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.collate import collate_detection
from datasets.torc_dataset import CLASS_NAMES, ImageDetectionDataset
from main import build_model_main
from models.dino.sam3_foveation_net import build_sam3_foveation_net, filter_state_dict_to_module_shapes
from training.eval_utils import CACHE_FILENAME, compute_coco_style_map, load_predictions_targets, save_predictions_targets
from training.foveated_dino_lightning import FoveatedDINO2StageLightningModule
from training.foveated_dino_module import FoveationMLP
from training.foveated_dino2stage_lightning import FoveatedDINO2StageVanillaLightningModule
from util.slconfig import DictAction, SLConfig


MODEL_DEFAULT_CONFIG = {
    "dino": SUBMODULES_DIR / "dino" / "config" / "DINO" / "DINO_5scale_swin_torc.py",
    "sam3": SUBMODULES_DIR / "dino" / "config" / "DINO" / "DINO_sam3_torc.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a two-stage Torc detector.")
    parser.add_argument("--model", choices=["dino", "sam3"], required=True, help="Stage-2 backbone family.")
    parser.add_argument("--config_file", "-c", type=str, default=None, help="Override model config.")
    parser.add_argument("--options", nargs="+", action=DictAction, help="Override config values with key=value pairs.")
    parser.add_argument("--data_root", type=str, required=True, help="Torc dataset root.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Lightning checkpoint to evaluate.")
    parser.add_argument(
        "--foveation_net_checkpoint",
        type=str,
        default=str(REPO_ROOT / "checkpoints" / "foveation_net.ckpt"),
        help="Trained foveation-net weights (foveation_net.* or model.encoder.* / model.mlp.*).",
    )
    parser.add_argument(
        "--sam3_checkpoint",
        type=str,
        default=None,
        help="Optional SAM3 image-encoder weights for build_sam3_image_model (default: HuggingFace).",
    )
    parser.add_argument("--output_dir", type=str, default=None, help="Directory for predictions and metrics.")
    parser.add_argument("--camera_id", type=str, default="forward_center_medium_ID065")
    parser.add_argument("--annotation_mode", type=str, default="ax_boxes", choices=["ax_boxes", "global"])
    parser.add_argument("--target_size", type=int, default=1024)
    parser.add_argument(
        "--foveation_net_size",
        type=int,
        default=1008,
        help="Square size for stage-1 SAM3 input (default 1008 = ViTDet img_size; other sizes break RoPE).",
    )
    parser.add_argument("--model_size", type=int, default=None)
    parser.add_argument("--min_box_size_px", type=int, default=14)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--comparison_manifest", type=str, default=None, help="Optional image_manifest.json subset.")
    parser.add_argument("--force_predict", action="store_true", help="Ignore cached predictions and run the network.")
    parser.add_argument("--no_save_cache", action="store_true", help="Do not save predictions_and_targets.pt.")
    parser.add_argument("--no_mAP", action="store_true", help="Skip COCO-style mAP computation.")
    parser.add_argument("--foveation_mlp_hidden", type=int, default=64)
    parser.add_argument("--fov_alpha", type=float, default=2.0)
    parser.add_argument("--fov_p", type=float, default=2.0)
    parser.add_argument("--radius_scale", type=float, default=2.0)
    return parser.parse_args()


def apply_config(args: argparse.Namespace) -> argparse.Namespace:
    if args.config_file is None:
        args.config_file = str(MODEL_DEFAULT_CONFIG[args.model])
    cfg = SLConfig.fromfile(args.config_file)
    if args.options:
        cfg.merge_from_dict(args.options)
    for key, value in cfg._cfg_dict.to_dict().items():
        if not hasattr(args, key):
            setattr(args, key, value)

    args.output_dir = args.output_dir or str(REPO_ROOT / "outputs" / f"{args.model}_2stage_eval")
    args.num_classes = 9
    args.dn_labelbook_size = 9
    args.modelname = getattr(args, "modelname", "dino")
    args.model_size = args.model_size or getattr(args, "img_size", args.target_size)
    args.foveation_net_size = getattr(args, "foveation_net_size", 1008)
    args.device = str(torch.device(getattr(args, "device", "cuda") if torch.cuda.is_available() else "cpu"))
    return args


def load_checkpoint_into_module(lightning_module: torch.nn.Module, ckpt_path: str) -> None:
    """Load a Lightning state_dict, skipping tensors whose shapes do not match the current module."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    if not isinstance(state, dict):
        raise ValueError(f"Expected state_dict dict in {ckpt_path}, got {type(state)}")
    ok, skipped = filter_state_dict_to_module_shapes(lightning_module, state)
    if skipped:
        print(
            f"  Skipping {len(skipped)} checkpoint tensors with shape mismatch "
            f"(e.g. {skipped[:2]}{'...' if len(skipped) > 2 else ''})"
        )
    missing, unexpected = lightning_module.load_state_dict(ok, strict=False)
    print(
        f"Loaded checkpoint {ckpt_path}: applied {len(ok)} tensors from checkpoint "
        f"(shape-skipped {len(skipped)}, missing {len(missing)}, unexpected {len(unexpected)})"
    )


def initialize_lazy_backbone(args: argparse.Namespace, dino_model: torch.nn.Module) -> None:
    """Materialize lazy SAM3 backbone modules before loading their state dict."""
    if args.model != "sam3":
        return
    from util.misc import nested_tensor_from_tensor_list

    h = getattr(args, "img_size", args.model_size)
    device = torch.device(args.device)
    dummy_img = torch.zeros(1, 3, h, h, device=device)
    dummy_nested = nested_tensor_from_tensor_list([dummy_img[0]])
    was_training = dino_model.training
    dino_model.eval()
    with torch.no_grad():
        dino_model(dummy_nested)
    dino_model.train(was_training)


def build_dataset(args: argparse.Namespace):
    dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode=args.annotation_mode,
        target_size=args.target_size,
        min_box_size_px=args.min_box_size_px,
        test_mode=True,
    )
    if not args.comparison_manifest:
        return dataset

    with open(args.comparison_manifest, "r") as f:
        manifest = json.load(f)
    manifest_entries = manifest.get("images", [])
    manifest_set = {(entry["scene"], entry["stem"]) for entry in manifest_entries}
    indices = [i for i in range(len(dataset)) if (dataset.items[i][0], dataset.items[i][1]) in manifest_set]
    order_map = {(entry["scene"], entry["stem"]): j for j, entry in enumerate(manifest_entries)}
    indices.sort(key=lambda i: order_map.get((dataset.items[i][0], dataset.items[i][1]), 0))
    print(f"Comparison mode: using {len(indices)} images from {args.comparison_manifest}")
    return Subset(dataset, indices)


def run_network(args: argparse.Namespace):
    if not args.checkpoint:
        raise SystemExit("--checkpoint is required when no cache exists or --force_predict is set.")

    device = torch.device(args.device)
    print("Building foveation network (stage 1)...")
    foveation_net = build_sam3_foveation_net(
        sam3_checkpoint=getattr(args, "sam3_checkpoint", None),
        device=str(device),
        img_size=args.foveation_net_size,
        freeze_backbone=True,
        foveation_net_trained_ckpt=args.foveation_net_checkpoint or None,
    ).to(device)
    print("Building DINO model (stage 2)...")
    dino_model, criterion, postprocessors = build_model_main(args)
    dino_model.to(device)
    initialize_lazy_backbone(args, dino_model)
    foveation_mlp = FoveationMLP(
        input_dim=4,
        hidden_dim=args.foveation_mlp_hidden,
        output_dim=getattr(args, "hidden_dim", 256),
    ).to(device)

    module_cls = FoveatedDINO2StageVanillaLightningModule if args.model == "dino" else FoveatedDINO2StageLightningModule
    lightning_module = module_cls(
        foveation_net=foveation_net,
        dino_model=dino_model,
        criterion=criterion,
        foveation_mlp=foveation_mlp,
        postprocessors=postprocessors,
        args=args,
        foveation_net_size=args.foveation_net_size,
        model_size=args.model_size,
        train_foveation_net=False,
        lr=getattr(args, "lr", 1e-4),
        weight_decay=getattr(args, "weight_decay", 1e-4),
        warmup_epochs=getattr(args, "warmup_epochs", 0),
        max_epochs=getattr(args, "epochs", 50),
        use_dn=getattr(args, "use_dn", True),
        amp=False,
        collect_mAP_predictions=True,
        radius_scale=args.radius_scale,
        fov_alpha=args.fov_alpha,
        fov_p=args.fov_p,
    )
    load_checkpoint_into_module(lightning_module, args.checkpoint)
    lightning_module.foveation_net.float()
    module = lightning_module.to(device)
    module.eval()

    dataloader = DataLoader(
        build_dataset(args),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
    )

    module.on_test_start()
    for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Evaluating {args.model}")):
        if batch is None:
            continue
        with torch.no_grad():
            module.test_step(batch, batch_idx)
    return module._mAP_predictions, module._mAP_targets, args.target_size, args.num_classes


def main() -> None:
    args = apply_config(parse_args())
    os.makedirs(args.output_dir, exist_ok=True)
    cache_path = Path(args.output_dir) / CACHE_FILENAME

    use_cache = cache_path.is_file() and not args.force_predict
    if use_cache:
        predictions, targets, target_size, num_classes = load_predictions_targets(args.output_dir)
        print(f"Loaded cached predictions from {cache_path}")
    else:
        predictions, targets, target_size, num_classes = run_network(args)
        if not args.no_save_cache:
            save_predictions_targets(args.output_dir, predictions, targets, target_size, num_classes)
            print(f"Saved {CACHE_FILENAME} to {args.output_dir}")

    if args.no_mAP:
        return
    results = compute_coco_style_map(
        predictions,
        targets,
        num_classes=num_classes,
        target_size=target_size,
        output_dir=args.output_dir,
        class_names=CLASS_NAMES,
        verbose=True,
    )
    print(f"\nCOCO mAP: {results['map']:.4f}  AP50: {results['ap50']:.4f}  AP75: {results['ap75']:.4f}")
    if results.get("results_path"):
        print(f"Results saved to {results['results_path']}")


if __name__ == "__main__":
    main()
