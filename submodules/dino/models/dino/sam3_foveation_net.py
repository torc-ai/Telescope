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
SAM3 foveation network for DINO.

Takes RGB images, passes them through the frozen SAM3 image encoder,
and predicts the mean and variance of ground-truth bounding box centers per image.
"""

import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .sam3_feature_extractor import SAM3MultiScaleFeatureExtractor
from .sam3_vitdet_mlp_patch import patch_sam3_vitdet_mlp_fp32_safe


def _get_sam3_path() -> Optional[Path]:
    """Resolve the bundled SAM3 package in this public repository."""
    submodules_dir = Path(__file__).resolve().parents[3]
    bundled = submodules_dir / "sam3"
    if (bundled / "sam3" / "model_builder.py").exists():
        return bundled
    env = os.environ.get("SAM3_PATH", "").strip()
    if env:
        q = Path(env).expanduser().resolve()
        if q.is_dir():
            return q
    return None


def _dict_has_tensor_values(d: Dict[str, Any]) -> bool:
    return any(isinstance(v, torch.Tensor) for v in d.values())


def peek_tensor_state_dict_from_checkpoint(
    ckpt_path: str, *, map_location: Union[str, torch.device] = "cpu"
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Return a flat ``state_dict``-like dict of string keys to tensors from a ``.ckpt`` / ``.pt`` file.

    Tries ``ckpt["state_dict"]``, then ``ckpt["model"]``, then the checkpoint root.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    for key in ("state_dict", "model"):
        d = ckpt.get(key)
        if isinstance(d, dict) and _dict_has_tensor_values(d):
            return d, [str(k) for k in d.keys() if isinstance(k, str)]
    if isinstance(ckpt, dict) and _dict_has_tensor_values(ckpt):
        return ckpt, [str(k) for k in ckpt.keys() if isinstance(k, str)]
    return {}, []


def infer_foveation_net_ckpt_path_role(key_strings: List[str]) -> str:
    """
    Classify what ``--foveation_net_checkpoint`` most likely points to.

    Returns one of:
    ``lightning_foveation_net``, ``pl_wrapped_foveation_net``, ``standalone_foveation_net``,
    ``sam3_image_weights``, ``lightning_2stage``, ``unknown``.
    """
    keys = set(key_strings)
    if any(k.startswith("foveation_net.") for k in keys) or any(k.startswith("center_stats_model.") for k in keys):
        return "lightning_foveation_net"
    if any(k.startswith("dino_model.") for k in keys) or any(k.startswith("foveation_mlp.") for k in keys):
        return "lightning_2stage"
    if (any(k.startswith("model.encoder.") for k in keys) or any(k.startswith("model.mlp.") for k in keys)) and not (
        any(k.startswith("dino_model.") for k in keys)
    ):
        return "pl_wrapped_foveation_net"
    if any(k.startswith("encoder.") for k in keys) and any(k.startswith("mlp.") for k in keys):
        return "standalone_foveation_net"
    if any(k.startswith("backbone.") and "vision_backbone" in k for k in keys):
        return "sam3_image_weights"
    return "unknown"


def filter_state_dict_to_module_shapes(
    model: nn.Module, candidate: Dict[str, Any]
) -> Tuple[Dict[str, torch.Tensor], List[str]]:
    """Keep only entries that exist on ``model`` and match tensor shapes (avoids RoPE / pos_embed crashes)."""
    tgt = model.state_dict()
    ok: Dict[str, torch.Tensor] = {}
    skipped: List[str] = []
    for k, v in candidate.items():
        if not isinstance(k, str) or k not in tgt:
            continue
        if not isinstance(v, torch.Tensor):
            continue
        if tgt[k].shape != v.shape:
            skipped.append(k)
            continue
        ok[k] = v
    return ok, skipped


def load_trained_foveation_net_weights(
    model: nn.Module,
    ckpt_path: str,
    *,
    map_location: Union[str, torch.device] = "cpu",
    strict: bool = False,
) -> Tuple[List[str], List[str]]:
    """
    Load weights for a ``SAM3FoveationNet`` module from a Lightning ``.ckpt``.

    Supports:

    - Keys prefixed ``foveation_net.`` or legacy ``center_stats_model.``.
    - Keys prefixed ``model.`` only when stripped keys include ``encoder.`` or ``mlp.``
      (avoids unrelated ``model.*`` keys in arbitrary checkpoints).

    Tensors whose shapes do not match the current module (e.g. different SAM3 input
    resolution) are skipped instead of raising.
    """
    ckpt = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    raw = ckpt.get("state_dict", ckpt)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected a dict state_dict in {ckpt_path}, got {type(raw)}")
    if any(k.startswith("encoder.") or k.startswith("mlp.") for k in raw if isinstance(k, str)):
        sub_plain = {k: v for k, v in raw.items() if isinstance(k, str) and isinstance(v, torch.Tensor)}
        ok, skipped = filter_state_dict_to_module_shapes(model, sub_plain)
        if ok:
            missing, unexpected = model.load_state_dict(ok, strict=strict)
            print(f"Loaded foveation-net trained weights from {ckpt_path!r} ({len(ok)} tensors, no prefix)")
            if skipped:
                print(f"  skipped_shape_mismatch: {len(skipped)} (e.g. {skipped[:3]}{'...' if len(skipped) > 3 else ''})")
            if missing:
                print(f"  missing_keys ({len(missing)}): e.g. {list(missing)[:5]}{'...' if len(missing) > 5 else ''}")
            if unexpected:
                print(f"  unexpected_keys ({len(unexpected)}): e.g. {list(unexpected)[:5]}")
            return missing, unexpected

    candidates: List[Tuple[str, Dict[str, Any]]] = []
    for prefix in ("foveation_net.", "center_stats_model.", "model."):
        sub = {
            k[len(prefix)]: v
            for k, v in raw.items()
            if isinstance(k, str) and k.startswith(prefix)
        }
        if not sub:
            continue
        if prefix == "model." and not any(
            isinstance(k, str) and (k.startswith("encoder.") or k.startswith("mlp.")) for k in sub
        ):
            continue
        candidates.append((prefix, sub))

    if not candidates:
        raise ValueError(
            f"No usable foveation-net weights in {ckpt_path!r}. "
            "Expected keys like ``foveation_net.encoder.*`` / ``foveation_net.mlp.*``, "
            "standalone ``encoder.*`` / ``mlp.*``, or a Lightning ``model.encoder.*`` / ``model.mlp.*`` module. "
            "If this file is a SAM3 image checkpoint (``backbone.vision_backbone.*``), pass it as "
            "``--sam3_checkpoint`` instead of ``--foveation_net_checkpoint``."
        )

    for prefix, sub in candidates:
        ok, skipped = filter_state_dict_to_module_shapes(model, sub)
        if not ok:
            continue
        missing, unexpected = model.load_state_dict(ok, strict=strict)
        print(f"Loaded foveation-net trained weights from {ckpt_path!r} ({len(ok)} tensors, prefix {prefix!r})")
        if skipped:
            print(
                f"  skipped_shape_mismatch: {len(skipped)} "
                f"(e.g. {skipped[:3]}{'...' if len(skipped) > 3 else ''})"
            )
        if missing:
            print(f"  missing_keys ({len(missing)}): e.g. {list(missing)[:5]}{'...' if len(missing) > 5 else ''}")
        if unexpected:
            print(f"  unexpected_keys ({len(unexpected)}): e.g. {list(unexpected)[:5]}")
        return missing, unexpected

    raise ValueError(
        f"Found foveation-net key prefixes in {ckpt_path!r} but no tensors matched current model shapes "
        "(SAM3 input resolution / MLP hidden dim likely differs from training)."
    )


class SAM3FoveationNet(nn.Module):
    """
    SAM3 encoder + small head that predicts mean and variance of GT box centers per image.

    Uses a single FPN level, global average pooling, and an MLP to output:
    - mean_xy: (B, 2) in [0, 1] (sigmoid)
    - var_xy: (B, 2) non-negative (softplus)
    """

    FEATURE_DIM = 256

    def __init__(
        self,
        encoder: SAM3MultiScaleFeatureExtractor,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.encoder = encoder
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mlp = nn.Sequential(
            nn.Linear(self.FEATURE_DIM, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 4),
        )

    def forward(self, images: Tensor) -> Dict[str, Tensor]:
        """
        Args:
            images: (B, 3, H, W), normalized to [-1, 1]

        Returns:
            mean_xy: (B, 2) in [0, 1]
            var_xy: (B, 2) non-negative
        """
        feat_out = self.encoder(images)
        feat = feat_out["srcs"][0]
        pooled = self.pool(feat).flatten(1)
        out = self.mlp(pooled)
        mean_xy = torch.sigmoid(out[:, :2])
        var_xy = F.softplus(out[:, 2:])
        return {"mean_xy": mean_xy, "var_xy": var_xy}


def build_sam3_foveation_net(
    sam3_checkpoint: Optional[str] = None,
    bpe_path: Optional[str] = None,
    device: str = "cuda",
    img_size: int = 1024,
    freeze_backbone: bool = True,
    hidden_dim: int = 128,
    foveation_net_trained_ckpt: Optional[str] = None,
) -> SAM3FoveationNet:
    """
    Build SAM3 foveation network (frozen encoder + trainable head).

    Args:
        sam3_checkpoint: SAM3 **image encoder** weights for ``build_sam3_image_model`` (``None`` = HuggingFace).
            Do not pass a 2-stage Lightning ``.ckpt`` here; use ``foveation_net_trained_ckpt`` instead.
        bpe_path: Path to BPE vocabulary file.
        device: Device to load model on.
        img_size: Reserved for API compatibility (resolution follows SAM3 config / checkpoint).
        freeze_backbone: Whether to freeze the SAM3 backbone.
        hidden_dim: MLP hidden dimension (must match ``foveation_net_trained_ckpt`` if you load one).
        foveation_net_trained_ckpt: Optional Lightning ``.ckpt`` or ``.pt`` with ``foveation_net.*`` /
            ``model.encoder.*`` / bare ``encoder.*`` weights.

    Returns:
        SAM3FoveationNet model.
    """
    del img_size  # SAM3 ViTDet resolution is fixed at 1008 in model_builder; stage-1 resize uses foveation_net_size.
    sam3_path = _get_sam3_path()
    if sam3_path is None:
        raise ImportError(
            "SAM3 not found. Expected the bundled package at submodules/sam3."
        )
    sam3_path = str(sam3_path)
    if sam3_path not in sys.path:
        sys.path.insert(0, sam3_path)

    fn_path = foveation_net_trained_ckpt
    sam3_ckpt = sam3_checkpoint
    # Backward compatibility: callers that pass a foveation-net Lightning ckpt as sam3_checkpoint.
    if fn_path is None and sam3_ckpt:
        _, legacy_keys = peek_tensor_state_dict_from_checkpoint(sam3_ckpt, map_location="cpu")
        legacy_role = infer_foveation_net_ckpt_path_role(legacy_keys)
        if legacy_role in (
            "lightning_foveation_net",
            "pl_wrapped_foveation_net",
            "standalone_foveation_net",
        ):
            fn_path = sam3_ckpt
            sam3_ckpt = None
    if fn_path:
        _, key_strings = peek_tensor_state_dict_from_checkpoint(fn_path, map_location="cpu")
        role = infer_foveation_net_ckpt_path_role(key_strings)
        if role == "sam3_image_weights":
            if sam3_ckpt is not None and os.path.abspath(str(sam3_ckpt)) != os.path.abspath(str(fn_path)):
                raise ValueError(
                    f"The file {fn_path!r} contains SAM3 image backbone weights, "
                    f"but sam3_checkpoint is already set to {sam3_ckpt!r}."
                )
            print(
                f"Notice: {fn_path!r} is SAM3 backbone weights, not a foveation-net head checkpoint. "
                "Using it as sam3_checkpoint for build_sam3_image_model."
            )
            sam3_ckpt = fn_path
            fn_path = None
        elif role == "lightning_2stage":
            raise ValueError(
                f"{fn_path!r} looks like a full 2-stage Lightning checkpoint (dino_model.* / foveation_mlp.*). "
                "Pass it as --checkpoint, not --foveation_net_checkpoint."
            )

    patch_sam3_vitdet_mlp_fp32_safe()
    from sam3.model_builder import build_sam3_image_model

    sam3_model = build_sam3_image_model(
        bpe_path=bpe_path,
        device=device,
        eval_mode=True,
        checkpoint_path=sam3_ckpt,
        load_from_HF=sam3_ckpt is None,
        enable_segmentation=False,
        enable_inst_interactivity=False,
    )

    encoder = SAM3MultiScaleFeatureExtractor(
        sam3_model,
        freeze=freeze_backbone,
        num_feature_levels=1,
    )

    model = SAM3FoveationNet(encoder=encoder, hidden_dim=hidden_dim)
    model.to(device)
    if fn_path:
        try:
            load_trained_foveation_net_weights(model, fn_path, map_location=device, strict=False)
        except ValueError as err:
            print(
                f"WARNING: could not load trained foveation-net from {fn_path!r}: {err} "
                "Continuing with SAM3 backbone weights above and a randomly initialized MLP head."
            )
    model.float()
    return model
