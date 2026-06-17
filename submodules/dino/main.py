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

"""Minimal DINO entrypoint utilities required by the public training scripts."""

from __future__ import annotations

import argparse

from util.slconfig import DictAction


def get_args_parser() -> argparse.ArgumentParser:
    """Return the subset of upstream DINO CLI args used by configs and wrappers."""
    parser = argparse.ArgumentParser("DINO detector", add_help=False)
    parser.add_argument("--config_file", "-c", type=str, required=True)
    parser.add_argument(
        "--options",
        nargs="+",
        action=DictAction,
        help="Override config values with key=value pairs.",
    )
    parser.add_argument("--output_dir", default="", help="Directory for outputs/checkpoints.")
    parser.add_argument("--device", default="cuda", help="Device to use.")
    parser.add_argument("--seed", default=42, type=int)
    parser.add_argument("--resume", default="", help="Checkpoint to resume/load.")
    parser.add_argument("--pretrain_model_path", default=None, help="Optional DINO checkpoint.")
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--amp", action="store_true", help="Use mixed precision where supported.")
    return parser


def build_model_main(args):
    from models.dino import build_dino  # noqa: F401 - registers the DINO builder
    from models.registry import MODULE_BUILD_FUNCS

    if not hasattr(args, "modelname"):
        args.modelname = "dino"
    if args.modelname not in MODULE_BUILD_FUNCS._module_dict:
        raise KeyError(f"Unknown model builder: {args.modelname}")
    return MODULE_BUILD_FUNCS.get(args.modelname)(args)
