# Telescope DINO Detectors

**[Paper](https://arxiv.org/abs/2604.06332)** | **[Project Page](https://princeton-computational-imaging.github.io/Telescope/)**

This repository contains a lean public training and evaluation entrypoint for two
Torc two-stage foveated detectors:

- `dino`: original DINO/Swin backbone for stage 2.
- `sam3`: SAM3 image encoder backbone for stage 2.

Both models use the Torc dataset class from `submodules/dino/datasets/torc_dataset.py`.
The stage-1 foveation network predicts foveation parameters, and the stage-2
detector runs on the foveated image.

## Repository Layout

```text
scripts/
  train.py              # Train either detector with --model dino|sam3
  evaluate.py           # Evaluate either detector with --model dino|sam3
  train_foveation_net.py  # Train stage-1 foveation network (1–3 epochs)
  test_foveation_net.py   # Visualize foveation-net predictions on test images
submodules/
  dino/           # Curated DINO model, configs, Torc dataset, and training modules
  sam3/           # SAM3 package used by the SAM3 backbone and foveation network
checkpoints/      # Add DINO, SAM3, and foveation_net checkpoints here
outputs/          # Training and evaluation outputs
```

## Environment

Create and activate the conda environment:

```bash
conda env create -f environment.yml
conda activate telescope
```

Build the DINO deformable attention CUDA extension:

```bash
cd submodules/dino/models/dino/ops
python setup.py build install
cd -
```

If your cluster uses a different CUDA version, install the matching PyTorch/CUDA
packages first, then install the remaining pip dependencies from `environment.yml`.

## Checkpoints

Place checkpoints in `checkpoints/`. Defaults:

- **2-stage training:** `checkpoints/foveation_net.ckpt` (stage-1 foveation-net init).
- **Evaluation:** `checkpoints/foveation_net.ckpt` (optional preload; see below).

Pass the full 2-stage Lightning checkpoint with `--checkpoint`. That file
includes `foveation_net.*`, `dino_model.*`, and `foveation_mlp.*` weights.
When evaluating a 2-stage `.ckpt`, you can omit `--foveation_net_checkpoint`—the
main checkpoint supplies the trained foveation network. Use `--foveation_net_checkpoint`
only to preload stage-1 weights before loading `--checkpoint`.

Optional: `--sam3_checkpoint` for SAM3 image-encoder weights (default: HuggingFace).

## Train Foveation Network (Stage 1)

Train the SAM3 foveation network alone. It typically converges in **1–3 epochs**:

```bash
python scripts/train_foveation_net.py \
  --data_root /path/to/torc-data \
  --output_dir outputs/foveation_net \
  --max_epochs 3
```

Test and save visualizations (mean/variance circle + hyperbolic foveation):

```bash
python scripts/test_foveation_net.py \
  --checkpoint outputs/foveation_net/checkpoints/last.ckpt \
  --data_root /path/to/torc-data \
  --output_dir outputs/foveation_net/test
```

Copy the best checkpoint to `checkpoints/foveation_net.ckpt` for 2-stage training.

## Train 2-Stage Detector

Train the original DINO-backbone model:

```bash
python scripts/train.py \
  --model dino \
  --data_root /path/to/torc-data \
  --foveation_net_checkpoint checkpoints/foveation_net.ckpt \
  --output_dir outputs/dino_2stage
```

Train the SAM3-backbone model:

```bash
python scripts/train.py \
  --model sam3 \
  --data_root /path/to/torc-data \
  --foveation_net_checkpoint checkpoints/foveation_net.ckpt \
  --output_dir outputs/sam3_2stage
```

Useful options include `--batch_size`, `--epochs`, `--devices`,
`--target_size`, `--foveation_net_size` (default `1008` for SAM3 ViTDet),
`--model_size`, `--fov_alpha`, `--fov_p`, and `--radius_scale`. By default, configs come from:

- `submodules/dino/config/DINO/DINO_5scale_swin_torc.py` for `--model dino`.
- `submodules/dino/config/DINO/DINO_sam3_torc.py` for `--model sam3`.

Use `-c path/to/config.py` to override the default config.

## Evaluate

Evaluate a 2-stage DINO-backbone checkpoint:

```bash
python scripts/evaluate.py \
  --model dino \
  --data_root /path/to/torc-data \
  --checkpoint /path/to/dino_2stage_epoch.ckpt \
  --output_dir outputs/dino_eval \
  --force_predict
```

With an optional separate stage-1 preload (usually unnecessary if
`--checkpoint` is a full 2-stage `.ckpt`):

```bash
python scripts/evaluate.py \
  --model dino \
  --data_root /path/to/torc-data \
  --checkpoint /path/to/dino_2stage_epoch.ckpt \
  --foveation_net_checkpoint checkpoints/foveation_net.ckpt \
  --output_dir outputs/dino_eval \
  --force_predict
```

Evaluate a SAM3-backbone checkpoint:

```bash
python scripts/evaluate.py \
  --model sam3 \
  --data_root /path/to/torc-data \
  --checkpoint /path/to/sam3_2stage_epoch.ckpt \
  --output_dir outputs/sam3_eval \
  --force_predict
```

Important evaluation options:

- `--foveation_net_size`: stage-1 SAM3 input size.
- `--target_size`: high-resolution Torc image size.
- `--batch_size`, `--fov_alpha`, `--fov_p`, `--radius_scale` as in training.

Evaluation writes `predictions_and_targets.pt` and COCO-style metric files to
`--output_dir`. If that cache already exists, `scripts/evaluate.py` reuses it;
pass `--force_predict` to regenerate predictions after code or checkpoint changes.

## License

This repository contains components under two licenses:

- **Torc Robotics code** and DINO-DETR components are licensed under the
  [Apache License 2.0](LICENSE-APACHE).
- **SAM3 components** (code and model weights incorporating SAM3) are licensed
  under the [SAM License](LICENSE-SAM) (Meta Platforms, November 19, 2025).

Please review both license files before using or distributing any portion
of this repository.

## Citation

If you use this code or the Telescope foveated detectors in your research, please cite:

```bibtex
@misc{telescope2026,
  title   = {Telescope: Spatial Information Allocation via Learnable Hyperbolic Foveation for Ultra-Long-Range Object Detection},
  author  = {Ewen, Parker and Rivkin, Dmitriy and Bijelic, Mario and Heide, Felix},
  year    = {2026},
  journal = {https://arxiv.org/abs/2604.06332}
}
```

This repository also builds on DINO and SAM 3. If you use those components, please cite:

```bibtex
@article{zhang2022dino,
  title   = {{DINO}: {DETR} with Improved Denoising Anchor Boxes for End-to-End Object Detection},
  author  = {Zhang, Hao and Li, Feng and Liu, Shilong and Zhang, Lei and Su, Hang and Zhu, Jun and Ni, Lionel M and Shum, Heung-Yeung},
  journal = {arXiv preprint arXiv:2203.03605},
  year    = {2022}
}

@article{carion2025sam3,
  title   = {{SAM} 3: {S}egment Anything with Concepts},
  author  = {Carion, Nicolas and Gustafson, Laura and Hu, Yuan-Ting and Debnath, Shoubhik and Hu, Ronghang and Suris, Didac and Ryali, Chaitanya and Alwala, Kalyan Vasudev and Khedr, Haitham and Huang, Andrew and others},
  journal = {arXiv preprint arXiv:2511.16719},
  year    = {2025}
}
```
