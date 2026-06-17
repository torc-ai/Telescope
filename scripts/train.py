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

"""Train the two-stage Torc detectors."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES_DIR = REPO_ROOT / "submodules"
for path in (SUBMODULES_DIR / "dino", SUBMODULES_DIR / "sam3"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from datasets.collate import collate_detection
from datasets.torc_dataset import ImageDetectionDataset
from main import build_model_main
from models.dino.sam3_foveation_net import build_sam3_foveation_net
from training.foveated_dino_lightning import FoveatedDINO2StageLightningModule
from training.foveated_dino_module import FoveationMLP
from training.foveated_dino2stage_lightning import FoveatedDINO2StageVanillaLightningModule
from util.slconfig import DictAction, SLConfig


MODEL_DEFAULT_CONFIG = {
    "dino": SUBMODULES_DIR / "dino" / "config" / "DINO" / "DINO_5scale_swin_torc.py",
    "sam3": SUBMODULES_DIR / "dino" / "config" / "DINO" / "DINO_sam3_torc.py",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a two-stage Torc detector.")
    parser.add_argument("--model", choices=["dino", "sam3"], required=True, help="Stage-2 backbone family.")
    parser.add_argument("--config_file", "-c", type=str, default=None, help="Override model config.")
    parser.add_argument("--options", nargs="+", action=DictAction, help="Override config values with key=value pairs.")
    parser.add_argument("--data_root", type=str, required=True, help="Torc dataset root.")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory.")
    parser.add_argument("--camera_id", type=str, default="forward_center_medium_ID065")
    parser.add_argument("--annotation_mode", type=str, default="ax_boxes", choices=["ax_boxes", "global"])
    parser.add_argument("--target_size", type=int, default=1024, help="High-resolution square image size.")
    parser.add_argument(
        "--foveation_net_size",
        type=int,
        default=1008,
        help="Square size for stage-1 SAM3 input (default 1008 = ViTDet img_size).",
    )
    parser.add_argument("--model_size", type=int, default=None, help="Stage-2 model input size after foveation.")
    parser.add_argument("--min_box_size_px", type=int, default=14)
    parser.add_argument("--foveation_net_checkpoint", type=str, default=str(REPO_ROOT / "checkpoints" / "foveation_net.ckpt"))
    parser.add_argument("--checkpoint", "--ckpt_path", dest="ckpt_path", type=str, default=None, help="Initial weights.")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="16-mixed", choices=["32-true", "32", "16-mixed", "bf16-mixed"])
    parser.add_argument("--gradient_clip_val", type=float, default=0.1)
    parser.add_argument("--accumulate_grad_batches", type=int, default=1)
    parser.add_argument("--log_every_n_steps", type=int, default=50)
    parser.add_argument("--limit_train_batches", type=int, default=None)
    parser.add_argument("--limit_val_batches", type=int, default=None)
    parser.add_argument("--foveation_mlp_hidden", type=int, default=64)
    parser.add_argument("--fov_alpha", type=float, default=2.0)
    parser.add_argument("--fov_p", type=float, default=2.0)
    parser.add_argument("--radius_scale", type=float, default=2.0)
    parser.add_argument("--train_foveation_net", action="store_true", help="Train the stage-1 foveation network jointly.")
    parser.add_argument("--unfreeze_backbone", action="store_true", help="Unfreeze SAM3 stage-2 backbone.")
    parser.add_argument("--no_amp", action="store_true", help="Disable mixed precision inside the Lightning module.")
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

    args.output_dir = args.output_dir or str(REPO_ROOT / "outputs" / f"{args.model}_2stage")
    args.num_classes = 9
    args.dn_labelbook_size = 9
    args.modelname = getattr(args, "modelname", "dino")
    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.model_size = args.model_size or getattr(args, "img_size", args.target_size)
    args.amp = not args.no_amp and args.precision != "32" and args.precision != "32-true"
    if args.model == "sam3" and args.unfreeze_backbone:
        args.freeze_backbone = False
        if getattr(args, "lr_backbone", 0) == 0:
            args.lr_backbone = 1e-5
    return args


def build_datamodules(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    train_dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode=args.annotation_mode,
        target_size=args.target_size,
        min_box_size_px=args.min_box_size_px,
        test_mode=False,
    )
    val_dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode=args.annotation_mode,
        target_size=args.target_size,
        min_box_size_px=args.min_box_size_px,
        test_mode=True,
    )
    if len(train_dataset) == 0:
        raise ValueError(f"Train dataset is empty. Check data_root={args.data_root} and camera_id={args.camera_id}.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
        drop_last=args.model == "sam3",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
    )
    return train_loader, val_loader


def _prepare_checkpoint_state(
    module: torch.nn.Module,
    state: dict,
    skip_prefixes: tuple[str, ...] = (),
) -> tuple[dict, int, int]:
    if state and all(key.startswith("model.") for key in state):
        state = {
            key.replace("model.", "dino_model.", 1): value
            for key, value in state.items()
        }

    module_state = module.state_dict()
    filtered = {}
    skipped_by_prefix = 0
    skipped_by_shape = 0
    for key, value in state.items():
        if skip_prefixes and key.startswith(skip_prefixes):
            skipped_by_prefix += 1
            continue
        if key in module_state and hasattr(value, "shape") and value.shape != module_state[key].shape:
            skipped_by_shape += 1
            continue
        filtered[key] = value
    return filtered, skipped_by_prefix, skipped_by_shape


def load_initial_weights(module: pl.LightningModule, args: argparse.Namespace) -> None:
    if not args.ckpt_path:
        return
    ckpt = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    state, skipped_by_prefix, skipped_by_shape = _prepare_checkpoint_state(
        module,
        state,
        skip_prefixes=("foveation_net.", "center_stats_model.") if args.foveation_net_checkpoint else (),
    )
    missing, unexpected = module.load_state_dict(state, strict=False)
    print(f"Loaded initial weights from {args.ckpt_path}")
    if skipped_by_prefix:
        print(f"  Skipped foveation-net keys: {skipped_by_prefix}")
    if skipped_by_shape:
        print(f"  Skipped shape-mismatched keys: {skipped_by_shape}")
    if missing:
        print(f"  Missing keys: {len(missing)}")
    if unexpected:
        print(f"  Unexpected keys: {len(unexpected)}")


def initialize_lazy_backbone(args: argparse.Namespace, dino_model: torch.nn.Module) -> None:
    """Materialize lazy SAM3 backbone modules before loading their state dict."""
    if args.model != "sam3" or not args.ckpt_path:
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


def main() -> None:
    args = apply_config(parse_args())
    os.makedirs(args.output_dir, exist_ok=True)
    with open(Path(args.output_dir) / "config_args.json", "w") as f:
        json.dump({k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, f, indent=2)

    foveation_net = build_sam3_foveation_net(
        sam3_checkpoint=getattr(args, "sam3_checkpoint", None),
        device=args.device,
        img_size=args.foveation_net_size,
        freeze_backbone=not args.train_foveation_net,
        foveation_net_trained_ckpt=args.foveation_net_checkpoint or None,
    )
    dino_model, criterion, postprocessors = build_model_main(args)
    dino_model.to(args.device)
    initialize_lazy_backbone(args, dino_model)
    foveation_mlp = FoveationMLP(
        input_dim=4,
        hidden_dim=args.foveation_mlp_hidden,
        output_dim=getattr(args, "hidden_dim", 256),
    )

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
        train_foveation_net=args.train_foveation_net,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.epochs,
        use_dn=getattr(args, "use_dn", True),
        amp=args.amp,
        collect_mAP_predictions=False,
        radius_scale=args.radius_scale,
        fov_alpha=args.fov_alpha,
        fov_p=args.fov_p,
    )
    load_initial_weights(lightning_module, args)
    train_loader, val_loader = build_datamodules(args)

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=str(Path(args.output_dir) / "checkpoints"),
            filename=f"{args.model}-2stage-{{epoch:02d}}-{{val/f1@0.5:.4f}}",
            monitor="val/f1@0.5",
            mode="max",
            save_top_k=3,
            save_last=True,
        ),
    ]
    trainer = pl.Trainer(
        default_root_dir=args.output_dir,
        max_epochs=args.epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        accumulate_grad_batches=args.accumulate_grad_batches,
        log_every_n_steps=args.log_every_n_steps,
        limit_train_batches=args.limit_train_batches,
        limit_val_batches=args.limit_val_batches,
        logger=TensorBoardLogger(args.output_dir, name="logs"),
        callbacks=callbacks,
    )
    trainer.fit(lightning_module, train_dataloaders=train_loader, val_dataloaders=val_loader)


if __name__ == "__main__":
    main()
