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
Train the SAM3 foveation network (stage-1 foveation parameter predictor).

Predicts mean and variance of GT bounding box centers per image using a frozen
SAM3 image encoder and a small MLP head. Converges in about 1–3 epochs.

Usage:
    python scripts/train_foveation_net.py --data_root /path/to/torc-data
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SUBMODULES_DIR = REPO_ROOT / "submodules"
for path in (SUBMODULES_DIR / "dino", SUBMODULES_DIR / "sam3"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import pytorch_lightning as pl
import torch
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader

from datasets.collate import collate_detection
from datasets.torc_dataset import ImageDetectionDataset
from models.dino.sam3_foveation_net import build_sam3_foveation_net
from training.foveation_net_module import FoveationNetLightningModule


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SAM3 foveation network")
    parser.add_argument("--data_root", type=str, required=True, help="Torc dataset root")
    parser.add_argument("--camera_id", type=str, default="forward_center_medium_ID065")
    parser.add_argument("--annotation_mode", type=str, default="ax_boxes", choices=["ax_boxes", "global"])
    parser.add_argument("--sam3_checkpoint", type=str, default=None, help="SAM3 image encoder weights (None = HuggingFace)")
    parser.add_argument(
        "--foveation_net_size",
        type=int,
        default=1008,
        help="Input image size (default 1008 = SAM3 ViTDet img_size)",
    )
    parser.add_argument("--hidden_dim", type=int, default=256, help="MLP hidden dimension")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_epochs", type=int, default=3, help="Typically 1–3 epochs to converge")
    parser.add_argument("--warmup_epochs", type=int, default=1)
    parser.add_argument("--weight_mean", type=float, default=1.0)
    parser.add_argument("--weight_var", type=float, default=1.0)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--run_name", type=str, default="foveation_net")
    parser.add_argument("--devices", type=int, default=1)
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--precision", type=str, default="16-mixed", choices=["32-true", "32", "16-mixed", "bf16-mixed"])
    parser.add_argument("--gradient_clip_val", type=float, default=0.1)
    parser.add_argument("--log_every_n_steps", type=int, default=50)
    parser.add_argument("--val_check_interval", type=float, default=1.0)
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or str(REPO_ROOT / "outputs" / args.run_name)
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Loading datasets...")
    train_dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode=args.annotation_mode,
        target_size=args.foveation_net_size,
        test_mode=False,
    )
    val_dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode=args.annotation_mode,
        target_size=args.foveation_net_size,
        test_mode=True,
    )
    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_detection,
        pin_memory=True,
    )

    print("Building model...")
    model = build_sam3_foveation_net(
        sam3_checkpoint=args.sam3_checkpoint,
        device=device,
        img_size=args.foveation_net_size,
        freeze_backbone=True,
        hidden_dim=args.hidden_dim,
    )

    lightning_module = FoveationNetLightningModule(
        model=model,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        max_epochs=args.max_epochs,
        weight_mean=args.weight_mean,
        weight_var=args.weight_var,
    )

    callbacks = [
        LearningRateMonitor(logging_interval="step"),
        ModelCheckpoint(
            dirpath=os.path.join(output_dir, "checkpoints"),
            filename="foveation_net-{epoch:02d}-{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
        ),
    ]

    trainer = pl.Trainer(
        default_root_dir=output_dir,
        max_epochs=args.max_epochs,
        accelerator=args.accelerator,
        devices=args.devices,
        precision=args.precision,
        gradient_clip_val=args.gradient_clip_val,
        log_every_n_steps=args.log_every_n_steps,
        val_check_interval=args.val_check_interval,
        logger=TensorBoardLogger(output_dir, name="logs"),
        callbacks=callbacks,
        enable_checkpointing=True,
    )

    print("Starting training...")
    trainer.fit(
        lightning_module,
        train_dataloaders=train_loader,
        val_dataloaders=val_loader,
        ckpt_path=args.resume,
    )
    print(f"Done. Checkpoints saved under {output_dir}/checkpoints")


if __name__ == "__main__":
    main()
