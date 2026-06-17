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
Evaluation utilities for ULRD detection models.

Contains functions for computing mAP, distance estimation, and evaluation metrics.
"""

import os
import numpy as np
import torch

from tqdm import tqdm
from typing import Dict, List, Optional, Tuple

from datasets.torc_dataset import CLASS_HEIGHTS
from training.utils import box_cxcywh_to_xyxy, generalized_box_iou
from util.box_ops import box_iou


# ============================================================================
# Camera parameters for distance estimation
# ============================================================================

ORIGINAL_IMAGE_HEIGHT = 2168
# ORIGINAL_FOCAL_LENGTH = 7350  # pixels
ORIGINAL_FOCAL_LENGTH = 3304  # pixels

# Distance bins for evaluation breakdown (in meters)
DISTANCE_BINS = [
    (0, 50, "0-50m"),
    (50, 150, "50-150m"),
    (150, 250, "150-250m"),
    (250, float('inf'), "250m+"),
]


# ============================================================================
# Distance estimation functions
# ============================================================================

def compute_distance(
    box_height_normalized: float,
    class_label: int,
    target_size: int,
) -> float:
    """
    Compute estimated distance to object using pinhole camera model.
    
    Uses the formula: d = f * H / Z
    where:
        f = focal length (scaled for resized image)
        H = average real-world height of the object class
        Z = bounding box height in pixels
    
    Args:
        box_height_normalized: Normalized height of bounding box (0-1)
        class_label: Class index of the object
        target_size: Target image size after resizing
    
    Returns:
        Estimated distance in meters
    """
    # Get class height directly by class label index
    class_height = CLASS_HEIGHTS.get(class_label, 1.5)  # Default 1.5m if unknown
    
    # Scale focal length based on image resize
    scaled_focal_length = ORIGINAL_FOCAL_LENGTH * target_size / ORIGINAL_IMAGE_HEIGHT
    
    # Convert normalized box height to pixels
    box_height_pixels = box_height_normalized * target_size
    
    # Avoid division by zero
    if box_height_pixels < 1e-6:
        return float('inf')
    
    # Compute distance using pinhole model
    distance = scaled_focal_length * class_height / box_height_pixels
    
    return distance


def get_distance_bin(distance: float) -> str:
    """
    Get the distance bin label for a given distance.
    
    Args:
        distance: Distance in meters
    
    Returns:
        Bin label string (e.g., "0-50m", "50-150m", etc.)
    """
    for min_dist, max_dist, label in DISTANCE_BINS:
        if min_dist <= distance < max_dist:
            return label
    return DISTANCE_BINS[-1][2]  # Return last bin if no match


# ============================================================================
# mAP computation functions
# ============================================================================

def compute_ap(precision: np.ndarray, recall: np.ndarray) -> float:
    """Compute Average Precision using area under the PR curve."""
    sorted_indices = np.argsort(recall)
    sorted_recall = recall[sorted_indices]
    sorted_precision = precision[sorted_indices]
    
    # Add sentinel values
    sorted_recall = np.concatenate([[0], sorted_recall, [1]])
    sorted_precision = np.concatenate([[1], sorted_precision, [0]])
    
    # Make precision monotonically decreasing
    for i in range(len(sorted_precision) - 2, -1, -1):
        sorted_precision[i] = max(sorted_precision[i], sorted_precision[i + 1])
    
    # Compute AP as area under the curve. Use precision at the *start* of each
    # recall interval (sorted_precision[:-1]) so the envelope is correct: the
    # segment [0, r_1] has height 1 from (0,1), and [r_{n-1}, 1] uses p_{n-1}.
    # Using [1:] would use right-endpoint precision and ignore (0,1), undercounting AP.
    recall_diff = np.diff(sorted_recall)
    ap = np.sum(recall_diff * sorted_precision[:-1])
    
    return float(ap)


def compute_map(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.5,
    num_classes: int = 9,
) -> Dict:
    """Compute mAP at the specified gIoU threshold."""
    thresholds = np.linspace(0, 1, 101)
    
    all_detections = []
    total_gt_per_class = {c: 0 for c in range(num_classes)}
    
    for img_idx, (pred, target) in tqdm(enumerate(zip(predictions, targets)), total=len(predictions), desc="Computing mAP"):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]
        
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        
        # Count GT per class
        for label in gt_labels:
            total_gt_per_class[label.item()] += 1
        
        if len(gt_boxes) == 0:
            for i in range(len(pred_boxes)):
                all_detections.append({
                    "score": pred_scores[i].item(),
                    "is_tp": False,
                    "class_id": pred_labels[i].item(),
                })
            continue
        
        if len(pred_boxes) == 0:
            continue
        
        # Compute gIoU (ensure tensors are on the same device)
        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes).to(pred_boxes_xyxy.device)
        gt_labels = gt_labels.to(pred_boxes_xyxy.device)
        giou_matrix = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy)
        
        gt_matched = set()
        sorted_indices = torch.argsort(pred_scores, descending=True)
        
        for pred_idx in sorted_indices:
            pred_idx = pred_idx.item()
            pred_class = pred_labels[pred_idx].item()
            pred_score = pred_scores[pred_idx].item()
            
            best_giou = -1.0
            best_gt_idx = -1
            
            for gt_idx in range(len(gt_boxes)):
                if gt_idx in gt_matched:
                    continue
                if gt_labels[gt_idx].item() != pred_class:
                    continue
                
                giou = giou_matrix[pred_idx, gt_idx].item()
                if giou > best_giou:
                    best_giou = giou
                    best_gt_idx = gt_idx
            
            is_tp = False
            if best_gt_idx >= 0 and best_giou >= iou_threshold:
                is_tp = True
                gt_matched.add(best_gt_idx)
            
            all_detections.append({
                "score": pred_score,
                "is_tp": is_tp,
                "class_id": pred_class,
            })
    
    # Sort by score
    all_detections.sort(key=lambda x: x["score"], reverse=True)
    
    # Compute overall precision/recall
    total_gt = sum(total_gt_per_class.values())
    precision_values = []
    recall_values = []
    
    for thresh in thresholds:
        tp = sum(1 for d in all_detections if d["score"] >= thresh and d["is_tp"])
        fp = sum(1 for d in all_detections if d["score"] >= thresh and not d["is_tp"])
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / total_gt if total_gt > 0 else 0.0
        
        precision_values.append(precision)
        recall_values.append(recall)
    
    precision_values = np.array(precision_values)
    recall_values = np.array(recall_values)
    overall_ap = compute_ap(precision_values, recall_values)
    
    # Per-class AP
    per_class_ap = {}
    for class_id in range(num_classes):
        class_detections = [d for d in all_detections if d["class_id"] == class_id]
        class_gt = total_gt_per_class[class_id]
        
        if class_gt == 0:
            per_class_ap[class_id] = 0.0
            continue
        
        class_precision = []
        class_recall = []
        
        for thresh in thresholds:
            tp = sum(1 for d in class_detections if d["score"] >= thresh and d["is_tp"])
            fp = sum(1 for d in class_detections if d["score"] >= thresh and not d["is_tp"])
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / class_gt if class_gt > 0 else 0.0
            
            class_precision.append(precision)
            class_recall.append(recall)
        
        per_class_ap[class_id] = compute_ap(np.array(class_precision), np.array(class_recall))
    
    # Mean AP (excluding classes with no GT)
    valid_aps = [per_class_ap[c] for c in range(num_classes) if total_gt_per_class[c] > 0]
    mean_ap = np.mean(valid_aps) if valid_aps else 0.0
    
    return {
        "overall_ap": overall_ap,
        "mean_ap": mean_ap,
        "per_class_ap": per_class_ap,
        "total_gt_per_class": total_gt_per_class,
        "precision": precision_values,
        "recall": recall_values,
    }


def compute_f1_at_05_same_as_lightning(
    predictions: List[Dict],
    targets: List[Dict],
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> float:
    """
    Compute F1@0.5 the same way as FoveatedDINO2StageLightningModule._compute_metrics.

    Uses standard IoU (not gIoU), score >= score_threshold, IoU >= iou_threshold,
    greedy match by score descending, then aggregate TP/FP/FN over all images and
    F1 = 2*P*R/(P+R). This matches train_2stage validation logging (val/f1@0.5).
    """
    total_tp = total_fp = total_fn = 0
    for pred, target in zip(predictions, targets):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        mask = pred_scores >= score_threshold
        pred_boxes = pred_boxes[mask]
        pred_labels = pred_labels[mask]
        n_gt = len(gt_boxes)
        if n_gt == 0:
            total_fp += len(pred_boxes)
            continue
        if len(pred_boxes) == 0:
            total_fn += n_gt
            continue
        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes).to(pred_boxes_xyxy.device)
        gt_labels_dev = gt_labels.to(pred_boxes_xyxy.device)
        iou, _ = box_iou(pred_boxes_xyxy, gt_boxes_xyxy)
        matched_gt = set()
        for i in range(pred_boxes.size(0)):
            max_iou_val, max_idx = iou[i].max(0)
            if max_iou_val > iou_threshold and max_idx.item() not in matched_gt:
                if pred_labels[i] == gt_labels_dev[max_idx]:
                    total_tp += 1
                    matched_gt.add(max_idx.item())
                else:
                    total_fp += 1
            else:
                total_fp += 1
        total_fn += n_gt - len(matched_gt)
    precision = total_tp / (total_tp + total_fp + 1e-6)
    recall = total_tp / (total_tp + total_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)
    return float(f1)


def compute_per_image_f1_scores(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.5,
    score_threshold: float = 0.5,
) -> List[float]:
    """
    Compute F1 score per image at a fixed score threshold.

    For each image: match predictions (score >= score_threshold) to GT by gIoU,
    then F1 = 2*TP / (2*TP + FP + FN).

    Args:
        predictions: List of prediction dicts with 'boxes', 'labels', 'scores'
        targets: List of target dicts with 'boxes', 'labels'
        iou_threshold: gIoU threshold for matching
        score_threshold: Minimum score for a prediction to count

    Returns:
        List of F1 scores, one per image (same order as predictions/targets).
    """
    f1_scores = []
    for pred, target in zip(predictions, targets):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]

        # Filter predictions by score
        mask = pred_scores >= score_threshold
        pred_boxes = pred_boxes[mask]
        pred_labels = pred_labels[mask]
        pred_scores = pred_scores[mask]

        n_gt = len(gt_boxes)
        n_pred = len(pred_boxes)

        if n_gt == 0 and n_pred == 0:
            f1_scores.append(1.0)
            continue
        if n_gt == 0:
            f1_scores.append(0.0)
            continue
        if n_pred == 0:
            f1_scores.append(0.0)
            continue

        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes).to(pred_boxes_xyxy.device)
        gt_labels_dev = gt_labels.to(pred_boxes_xyxy.device)
        giou_matrix = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy)

        gt_matched = set()
        sorted_indices = torch.argsort(pred_scores, descending=True)
        tp = 0
        for pred_idx in sorted_indices:
            pred_idx = pred_idx.item()
            pred_class = pred_labels[pred_idx].item()
            best_giou = -1.0
            best_gt_idx = -1
            for gt_idx in range(len(gt_boxes)):
                if gt_idx in gt_matched:
                    continue
                if gt_labels_dev[gt_idx].item() != pred_class:
                    continue
                giou = giou_matrix[pred_idx, gt_idx].item()
                if giou > best_giou:
                    best_giou = giou
                    best_gt_idx = gt_idx
            if best_gt_idx >= 0 and best_giou >= iou_threshold:
                tp += 1
                gt_matched.add(best_gt_idx)
        fp = n_pred - tp
        fn = n_gt - tp
        if tp + fp + fn == 0:
            f1 = 1.0
        else:
            f1 = 2.0 * tp / (2 * tp + fp + fn)
        f1_scores.append(float(f1))
    return f1_scores


def get_worst_image_indices(
    predictions: List[Dict],
    targets: List[Dict],
    num_images: int,
    iou_threshold: float = 0.5,
    score_threshold: float = 0.5,
    min_index_gap: int = 0,
) -> List[int]:
    """
    Return image indices with the lowest F1 score (worst examples first).

    Args:
        predictions: List of prediction dicts
        targets: List of target dicts
        num_images: Number of worst images to return
        iou_threshold: gIoU threshold for per-image F1
        score_threshold: Score threshold for per-image F1
        min_index_gap: If > 0, selected indices will be at least this far apart
            (no two indices i, j with |i - j| <= min_index_gap). E.g. 100 means
            if index 101 is picked, indices in [1, 201] are excluded.

    Returns:
        List of dataset indices, ordered by F1 ascending (worst first).
    """
    f1_scores = compute_per_image_f1_scores(
        predictions, targets,
        iou_threshold=iou_threshold,
        score_threshold=score_threshold,
    )
    # Sort by F1 ascending; use index as tiebreaker for stability
    indexed = [(f1, idx) for idx, f1 in enumerate(f1_scores)]
    indexed.sort(key=lambda x: (x[0], x[1]))

    if min_index_gap <= 0:
        return [idx for _, idx in indexed[:num_images]]

    # Greedily pick worst indices such that no two are within min_index_gap
    selected: List[int] = []
    for _, idx in indexed:
        if len(selected) >= num_images:
            break
        if all(abs(idx - s) > min_index_gap for s in selected):
            selected.append(idx)
    return selected


def compute_map_by_distance(
    predictions: List[Dict],
    targets: List[Dict],
    iou_threshold: float = 0.5,
    num_classes: int = 9,
    target_size: int = 1024,
) -> Dict[str, Dict]:
    """
    Compute mAP broken down by distance bins.
    
    Ground truth boxes are assigned to distance bins based on their estimated
    distance. For each bin, we compute mAP considering only GT boxes in that
    range and predictions that match them. False positive predictions are
    assigned to bins based on their estimated distance.
    
    Args:
        predictions: List of prediction dicts with 'boxes', 'labels', 'scores'
        targets: List of target dicts with 'boxes', 'labels' (distances computed at eval from box height/class/focal length)
        iou_threshold: gIoU threshold for matching predictions to ground truth
        num_classes: Number of object classes
        target_size: Target image size for distance computation
    
    Returns:
        Dict mapping distance bin labels to results dicts containing
        'mean_ap', 'total_gt', 'per_class_ap', etc.
    """
    thresholds = np.linspace(0, 1, 101)
    
    # Initialize results per distance bin
    bin_results = {}
    for _, _, bin_label in DISTANCE_BINS:
        bin_results[bin_label] = {
            "detections": [],
            "total_gt": 0,
            "total_gt_per_class": {c: 0 for c in range(num_classes)},
        }
    
    # Process each image
    for img_idx, (pred, target) in tqdm(enumerate(zip(predictions, targets)), total=len(predictions), desc="Computing mAP by distance"):
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]
        
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        # Compute GT distances at eval time from box height, class, and focal length (not from cache)
        gt_distances = [
            compute_distance(gt_boxes[i, 3].item(), gt_labels[i].item(), target_size)
            for i in range(len(gt_boxes))
        ]
        
        # Assign each GT box to a distance bin
        gt_bin_labels = [get_distance_bin(d) for d in gt_distances]
        
        # Count ground truth per bin and class
        for i, bin_label in enumerate(gt_bin_labels):
            bin_results[bin_label]["total_gt"] += 1
            bin_results[bin_label]["total_gt_per_class"][gt_labels[i].item()] += 1
        
        if len(gt_boxes) == 0:
            # All predictions are false positives - assign to bin based on predicted distance
            for i in range(len(pred_boxes)):
                pred_class = pred_labels[i].item()
                pred_box_height = pred_boxes[i, 3].item()
                pred_distance = compute_distance(pred_box_height, pred_class, target_size)
                pred_bin = get_distance_bin(pred_distance)
                bin_results[pred_bin]["detections"].append({
                    "score": pred_scores[i].item(),
                    "is_tp": False,
                    "class_id": pred_class,
                })
            continue
        
        if len(pred_boxes) == 0:
            continue
        
        # Compute gIoU between predictions and ground truth
        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes).to(pred_boxes_xyxy.device)
        gt_labels = gt_labels.to(pred_boxes_xyxy.device)
        giou_matrix = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy)
        
        # Track which GT boxes have been matched
        gt_matched = set()
        
        # Sort predictions by score (descending)
        sorted_indices = torch.argsort(pred_scores, descending=True)
        
        for pred_idx in sorted_indices:
            pred_idx = pred_idx.item()
            pred_class = pred_labels[pred_idx].item()
            pred_score = pred_scores[pred_idx].item()
            
            # Find best matching GT box
            best_giou = -1.0
            best_gt_idx = -1
            
            for gt_idx in range(len(gt_boxes)):
                if gt_idx in gt_matched:
                    continue
                if gt_labels[gt_idx].item() != pred_class:
                    continue
                
                giou = giou_matrix[pred_idx, gt_idx].item()
                if giou > best_giou:
                    best_giou = giou
                    best_gt_idx = gt_idx
            
            is_tp = False
            matched_bin = None
            if best_gt_idx >= 0 and best_giou >= iou_threshold:
                is_tp = True
                gt_matched.add(best_gt_idx)
                matched_bin = gt_bin_labels[best_gt_idx]
            
            # Add detection to the appropriate bin
            if is_tp and matched_bin is not None:
                # True positive - add only to the matched GT's bin
                bin_results[matched_bin]["detections"].append({
                    "score": pred_score,
                    "is_tp": True,
                    "class_id": pred_class,
                })
            else:
                # False positive - assign to bin based on predicted box distance
                pred_box_height = pred_boxes[pred_idx, 3].item()
                pred_distance = compute_distance(pred_box_height, pred_class, target_size)
                pred_bin = get_distance_bin(pred_distance)
                bin_results[pred_bin]["detections"].append({
                    "score": pred_score,
                    "is_tp": False,
                    "class_id": pred_class,
                })
    
    # Compute AP for each distance bin
    final_results = {}
    
    for _, _, bin_label in DISTANCE_BINS:
        bin_data = bin_results[bin_label]
        all_detections = bin_data["detections"]
        total_gt = bin_data["total_gt"]
        total_gt_per_class = bin_data["total_gt_per_class"]
        
        # Sort detections by score
        all_detections.sort(key=lambda x: x["score"], reverse=True)
        
        # Compute overall precision/recall
        precision_values = []
        recall_values = []
        
        for thresh in thresholds:
            tp = sum(1 for d in all_detections if d["score"] >= thresh and d["is_tp"])
            fp = sum(1 for d in all_detections if d["score"] >= thresh and not d["is_tp"])
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / total_gt if total_gt > 0 else 0.0
            
            precision_values.append(precision)
            recall_values.append(recall)
        
        precision_values = np.array(precision_values)
        recall_values = np.array(recall_values)
        ap = compute_ap(precision_values, recall_values)
        
        # Per-class AP
        per_class_ap = {}
        for class_id in range(num_classes):
            class_detections = [d for d in all_detections if d["class_id"] == class_id]
            class_gt = total_gt_per_class[class_id]
            
            if class_gt == 0:
                per_class_ap[class_id] = 0.0
                continue
            
            class_precision = []
            class_recall = []
            
            for thresh in thresholds:
                tp = sum(1 for d in class_detections if d["score"] >= thresh and d["is_tp"])
                fp = sum(1 for d in class_detections if d["score"] >= thresh and not d["is_tp"])
                
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / class_gt if class_gt > 0 else 0.0
                
                class_precision.append(precision)
                class_recall.append(recall)
            
            per_class_ap[class_id] = compute_ap(
                np.array(class_precision),
                np.array(class_recall)
            )
        
        # Compute mean AP (only for classes with GT in this bin)
        valid_aps = [per_class_ap[c] for c in range(num_classes) if total_gt_per_class[c] > 0]
        mean_ap = np.mean(valid_aps) if valid_aps else 0.0
        
        final_results[bin_label] = {
            "ap": ap,
            "mean_ap": mean_ap,
            "total_gt": total_gt,
            "total_gt_per_class": total_gt_per_class,
            "per_class_ap": per_class_ap,
        }
    
    return final_results


# COCO-style mAP: 10 gIoU thresholds [0.5, 0.55, ..., 0.95]
COCO_IOU_THRESHOLDS = np.arange(0.5, 1.0, 0.05).tolist()  # 10 values
BIN_LABELS = [label for _, _, label in DISTANCE_BINS]

# Class names to exclude from COCO-style mAP (often poorly labelled in the dataset)
COCO_EXCLUDED_CLASS_NAMES = {"Misc", "SemiTruck-Cab", "Vehicle"}


def _plot_map_curves(
    iou_thresholds: List[float],
    mean_ap_per_iou: List[float],
    per_class_ap_per_iou: Dict[int, List[float]],
    total_gt_per_class: Dict[int, int],
    num_classes: int,
    class_names: Optional[List[str]],
    excluded_class_ids: set,
    plot_path: Optional[str],
    output_dir: Optional[str],
) -> None:
    """Save mAP vs gIoU threshold curves to disk (optional visualization for compute_coco_style_map)."""
    save_path = plot_path
    if save_path is None and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        save_path = os.path.join(output_dir, "map_curves.png")
    if not save_path:
        return
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    iou_arr = np.array(iou_thresholds)
    mean_ap_arr = np.array(mean_ap_per_iou)
    fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)
    # (1) mAP vs gIoU threshold
    ax = axes[0]
    ax.plot(iou_arr, mean_ap_arr, "b-o", linewidth=2, markersize=6)
    ax.set_ylabel("mAP")
    ax.set_title("mAP vs gIoU threshold (COCO-style)")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.axhline(y=np.mean(mean_ap_arr), color="gray", linestyle="--", alpha=0.7, label=f"mean mAP = {np.mean(mean_ap_arr):.3f}")
    ax.legend(loc="lower left")
    # (2) Per-class AP vs gIoU (only classes with GT and not excluded)
    ax = axes[1]
    names = class_names if class_names is not None else [str(c) for c in range(num_classes)]
    for c in range(num_classes):
        if total_gt_per_class[c] == 0 or c in excluded_class_ids:
            continue
        ap_curve = np.array(per_class_ap_per_iou[c])
        ax.plot(iou_arr, ap_curve, "-o", linewidth=1.5, markersize=4, label=names[c])
    ax.set_xlabel("gIoU threshold")
    ax.set_ylabel("AP")
    ax.set_title("Per-class AP vs gIoU threshold")
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower left", fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()


def _plot_pr_curves(
    all_detections_per_iou: Dict[float, List[Dict]],
    score_thresholds: np.ndarray,
    total_gt_per_class: Dict[int, int],
    num_classes: int,
    class_names: Optional[List[str]],
    excluded_class_ids: set,
    output_dir: Optional[str],
    plot_path: Optional[str],
) -> None:
    """Save precision/recall vs score-threshold curves (and per-class individual plots) for selected gIoU thresholds."""
    save_dir = output_dir
    if not save_dir and plot_path:
        save_dir = os.path.dirname(plot_path)
    if not save_dir:
        return
    os.makedirs(save_dir, exist_ok=True)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = class_names if class_names is not None else [str(c) for c in range(num_classes)]
    iou_to_plot = [0.5, 0.75]
    for iou_thresh in iou_to_plot:
        if iou_thresh not in all_detections_per_iou:
            continue
        dets = list(all_detections_per_iou[iou_thresh])
        dets.sort(key=lambda x: x["score"], reverse=True)
        overall_p, overall_r, per_class_p, per_class_r = _pr_curves_from_detections(
            dets, total_gt_per_class, num_classes, score_thresholds
        )
        # Combined figure: overall + one subplot per class (with GT, not excluded)
        classes_to_plot = [
            c for c in range(num_classes)
            if total_gt_per_class[c] > 0 and c not in excluded_class_ids
        ]
        n_sub = 1 + len(classes_to_plot)
        n_cols = min(3, n_sub)
        n_rows = (n_sub + n_cols - 1) // n_cols
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 4 * n_rows))
        axes = np.atleast_1d(axes).flatten()
        # Overall
        ax = axes[0]
        ax.plot(score_thresholds, overall_p, "b-", label="Precision", linewidth=2)
        ax.plot(score_thresholds, overall_r, "g-", label="Recall", linewidth=2)
        ax.set_xlabel("Score threshold")
        ax.set_ylabel("Precision / Recall")
        ax.set_title(f"Overall (gIoU ≥ {iou_thresh})")
        ax.set_ylim(0, 1.05)
        ax.legend(loc="lower left")
        ax.grid(True, alpha=0.3)
        # Per-class
        for idx, c in enumerate(classes_to_plot):
            ax = axes[1 + idx]
            ax.plot(score_thresholds, per_class_p[c], "b-", label="Precision", linewidth=2)
            ax.plot(score_thresholds, per_class_r[c], "g-", label="Recall", linewidth=2)
            ax.set_xlabel("Score threshold")
            ax.set_ylabel("Precision / Recall")
            ap_val = compute_ap(per_class_p[c], per_class_r[c])
            ax.set_title(f"{names[c]} (AP = {ap_val:.3f})")
            ax.set_ylim(0, 1.05)
            ax.legend(loc="lower left", fontsize=8)
            ax.grid(True, alpha=0.3)
        for j in range(len(classes_to_plot) + 1, len(axes)):
            axes[j].set_visible(False)
        plt.tight_layout()
        plt.savefig(
            os.path.join(save_dir, f"pr_curves_iou{iou_thresh:.2f}.png"),
            dpi=150,
            bbox_inches="tight",
        )
        plt.close()
        # Individual file per class
        for c in classes_to_plot:
            fig, ax = plt.subplots(1, 1, figsize=(6, 4))
            ax.plot(score_thresholds, per_class_p[c], "b-o", label="Precision", linewidth=2, markersize=3)
            ax.plot(score_thresholds, per_class_r[c], "g-s", label="Recall", linewidth=2, markersize=3)
            ap_val = compute_ap(per_class_p[c], per_class_r[c])
            ax.set_xlabel("Score threshold")
            ax.set_ylabel("Precision / Recall")
            ax.set_title(f"{names[c]} at gIoU ≥ {iou_thresh} (AP = {ap_val:.3f})")
            ax.set_ylim(0, 1.05)
            ax.legend(loc="lower left")
            ax.grid(True, alpha=0.3)
            safe_name = names[c].replace(" ", "_").replace("/", "_")
            plt.tight_layout()
            plt.savefig(
                os.path.join(save_dir, f"pr_curve_{safe_name}_iou{iou_thresh:.2f}.png"),
                dpi=150,
                bbox_inches="tight",
            )
            plt.close()


def _ap_from_detections(
    all_detections: List[Dict],
    total_gt_per_class: Dict[int, int],
    num_classes: int,
    score_thresholds: np.ndarray,
) -> Tuple[float, float, Dict[int, float]]:
    """
    Compute overall AP, mean AP (over classes with GT), and per-class AP
    from a sorted-by-score list of detections (score, is_tp, class_id).
    Uses interpolated PR curve (101 score thresholds).
    """
    total_gt = sum(total_gt_per_class.values())
    precision_values = []
    recall_values = []
    for thresh in score_thresholds:
        tp = sum(1 for d in all_detections if d["score"] >= thresh and d["is_tp"])
        fp = sum(1 for d in all_detections if d["score"] >= thresh and not d["is_tp"])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / total_gt if total_gt > 0 else 0.0
        precision_values.append(precision)
        recall_values.append(recall)
    overall_ap = compute_ap(np.array(precision_values), np.array(recall_values))

    per_class_ap = {}
    for class_id in range(num_classes):
        class_gt = total_gt_per_class[class_id]
        if class_gt == 0:
            per_class_ap[class_id] = 0.0
            continue
        class_detections = [d for d in all_detections if d["class_id"] == class_id]
        class_precision = []
        class_recall = []
        for thresh in score_thresholds:
            tp = sum(1 for d in class_detections if d["score"] >= thresh and d["is_tp"])
            fp = sum(1 for d in class_detections if d["score"] >= thresh and not d["is_tp"])
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / class_gt if class_gt > 0 else 0.0
            class_precision.append(precision)
            class_recall.append(recall)
        per_class_ap[class_id] = compute_ap(np.array(class_precision), np.array(class_recall))

    valid_aps = [per_class_ap[c] for c in range(num_classes) if total_gt_per_class[c] > 0]
    mean_ap = float(np.mean(valid_aps)) if valid_aps else 0.0
    return overall_ap, mean_ap, per_class_ap


def _pr_curves_from_detections(
    all_detections: List[Dict],
    total_gt_per_class: Dict[int, int],
    num_classes: int,
    score_thresholds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, Dict[int, np.ndarray], Dict[int, np.ndarray]]:
    """
    Compute precision and recall at each score threshold (overall and per-class).
    Returns (overall_precision, overall_recall, per_class_precision, per_class_recall).
    """
    total_gt = sum(total_gt_per_class.values())
    overall_p, overall_r = [], []
    for thresh in score_thresholds:
        tp = sum(1 for d in all_detections if d["score"] >= thresh and d["is_tp"])
        fp = sum(1 for d in all_detections if d["score"] >= thresh and not d["is_tp"])
        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / total_gt if total_gt > 0 else 0.0
        overall_p.append(p)
        overall_r.append(r)
    per_class_p: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    per_class_r: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    for class_id in range(num_classes):
        class_gt = total_gt_per_class[class_id]
        class_detections = [d for d in all_detections if d["class_id"] == class_id]
        for thresh in score_thresholds:
            tp = sum(1 for d in class_detections if d["score"] >= thresh and d["is_tp"])
            fp = sum(1 for d in class_detections if d["score"] >= thresh and not d["is_tp"])
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / class_gt if class_gt > 0 else 0.0
            per_class_p[class_id].append(p)
            per_class_r[class_id].append(r)
    return (
        np.array(overall_p),
        np.array(overall_r),
        {c: np.array(per_class_p[c]) for c in range(num_classes)},
        {c: np.array(per_class_r[c]) for c in range(num_classes)},
    )


def compute_coco_style_map(
    predictions: List[Dict],
    targets: List[Dict],
    num_classes: int = 9,
    target_size: int = 1024,
    output_dir: Optional[str] = None,
    class_names: Optional[List[str]] = None,
    verbose: bool = True,
    plot: bool = False,
    plot_path: Optional[str] = None,
) -> Dict:
    """
    Compute COCO-style mAP: mean of AP at 10 gIoU thresholds [0.5, 0.55, ..., 0.95].
    Each AP is the area under the interpolated precision-recall curve (101 score thresholds).
    Matching uses gIoU (generalized IoU) for thresholding.

    Inputs match test scripts: predictions/targets from collect_predictions (list of dicts
    with 'boxes', 'labels', 'scores' and 'boxes', 'labels' respectively). Both GT and
    prediction distances are computed at eval time from box height, class average height, and focal length.

    Returns:
        Dict with: map (total mAP), ap50, ap75, per_class_ap (mean over gIoU thresh),
        per_class_ap50, per_class_ap75, total_gt_per_class,
        map_by_distance (bin label -> mean_ap), per_class_ap_by_distance (bin -> per_class_ap),
        ap_per_iou (list of mean_ap per gIoU threshold).
    Optionally writes results to output_dir/results_coco.txt (format similar to test.py).
    If plot=True, saves mAP vs gIoU curves to plot_path (default: output_dir/map_curves.png).

    Excluded from mAP: Misc, SemiTruck-Cab, Vehicle (often poorly labelled).
    """
    # Class IDs to exclude from COCO mAP (poorly labelled classes)
    if class_names is not None:
        excluded_class_ids = {
            i for i, name in enumerate(class_names) if name in COCO_EXCLUDED_CLASS_NAMES
        }
    else:
        excluded_class_ids = {
            i for i in range(num_classes)
            if i in (4, 6, 8)  # SemiTruck-Cab, Vehicle, Misc in standard CLASS_NAMES order
        }
    score_thresholds = np.linspace(0, 1, 101)
    # Per-IoU-threshold detection lists (global, and per distance bin)
    all_detections_per_iou: Dict[float, List[Dict]] = {
        iou: [] for iou in COCO_IOU_THRESHOLDS
    }
    bin_detections_per_iou: Dict[float, Dict[str, List[Dict]]] = {
        iou: {label: [] for label in BIN_LABELS} for iou in COCO_IOU_THRESHOLDS
    }
    total_gt_per_class = {c: 0 for c in range(num_classes)}
    total_gt_per_bin: Dict[str, int] = {label: 0 for label in BIN_LABELS}
    total_gt_per_bin_class: Dict[str, Dict[int, int]] = {
        label: {c: 0 for c in range(num_classes)} for label in BIN_LABELS
    }

    iterator = enumerate(zip(predictions, targets))
    if verbose:
        iterator = tqdm(list(iterator), total=len(predictions), desc="COCO mAP (matching)")
    for img_idx, (pred, target) in iterator:
        pred_boxes = pred["boxes"]
        pred_labels = pred["labels"]
        pred_scores = pred["scores"]
        gt_boxes = target["boxes"]
        gt_labels = target["labels"]
        # Compute GT distances at eval time from box height, class, and focal length (not from cache)
        gt_distances = [
            compute_distance(gt_boxes[i, 3].item(), gt_labels[i].item(), target_size)
            for i in range(len(gt_boxes))
        ]
        gt_bin_labels = [get_distance_bin(d) for d in gt_distances]

        for label in gt_labels:
            c = label.item()
            if c not in excluded_class_ids:
                total_gt_per_class[c] += 1
        for i, bin_label in enumerate(gt_bin_labels):
            c = gt_labels[i].item()
            if c not in excluded_class_ids:
                total_gt_per_bin[bin_label] += 1
                total_gt_per_bin_class[bin_label][c] += 1

        n_gt = len(gt_boxes)
        n_pred = len(pred_boxes)
        if n_gt == 0:
            for i in range(n_pred):
                pc = pred_labels[i].item()
                if pc in excluded_class_ids:
                    continue
                sc = pred_scores[i].item()
                pred_dist = compute_distance(pred_boxes[i, 3].item(), pc, target_size)
                bin_label = get_distance_bin(pred_dist)
                det = {"score": sc, "is_tp": False, "class_id": pc, "bin": bin_label}
                for iou in COCO_IOU_THRESHOLDS:
                    all_detections_per_iou[iou].append(det)
                    bin_detections_per_iou[iou][bin_label].append(det)
            continue
        if n_pred == 0:
            continue

        pred_boxes_xyxy = box_cxcywh_to_xyxy(pred_boxes)
        gt_boxes_xyxy = box_cxcywh_to_xyxy(gt_boxes).to(pred_boxes_xyxy.device)
        gt_labels_dev = gt_labels.to(pred_boxes_xyxy.device)
        giou_matrix = generalized_box_iou(pred_boxes_xyxy, gt_boxes_xyxy)
        sorted_indices = torch.argsort(pred_scores, descending=True)
        pred_distances = [
            compute_distance(pred_boxes[i, 3].item(), pred_labels[i].item(), target_size)
            for i in range(n_pred)
        ]

        for iou_thresh in COCO_IOU_THRESHOLDS:
            gt_matched = set()
            for pred_idx in sorted_indices:
                pred_idx = pred_idx.item()
                pred_class = pred_labels[pred_idx].item()
                if pred_class in excluded_class_ids:
                    continue
                pred_score = pred_scores[pred_idx].item()
                best_giou = -1.0
                best_gt_idx = -1
                for gt_idx in range(n_gt):
                    if gt_idx in gt_matched or gt_labels_dev[gt_idx].item() != pred_class:
                        continue
                    giou = giou_matrix[pred_idx, gt_idx].item()
                    if giou > best_giou:
                        best_giou = giou
                        best_gt_idx = gt_idx
                is_tp = best_gt_idx >= 0 and best_giou >= iou_thresh
                if is_tp:
                    gt_matched.add(best_gt_idx)
                    bin_label = gt_bin_labels[best_gt_idx]
                else:
                    bin_label = get_distance_bin(pred_distances[pred_idx])
                det = {"score": pred_score, "is_tp": is_tp, "class_id": pred_class, "bin": bin_label}
                all_detections_per_iou[iou_thresh].append(det)
                bin_detections_per_iou[iou_thresh][bin_label].append(det)

    # AP per IoU threshold (overall + mean + per-class)
    ap_overall_per_iou = []
    mean_ap_per_iou = []
    per_class_ap_per_iou: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
    for iou_thresh in tqdm(COCO_IOU_THRESHOLDS, desc="AP per IoU threshold"):
        dets = all_detections_per_iou[iou_thresh]
        dets.sort(key=lambda x: x["score"], reverse=True)
        overall_ap, mean_ap, per_class_ap = _ap_from_detections(
            dets, total_gt_per_class, num_classes, score_thresholds
        )
        ap_overall_per_iou.append(overall_ap)
        mean_ap_per_iou.append(mean_ap)
        for c in range(num_classes):
            per_class_ap_per_iou[c].append(per_class_ap[c])

    map_total = float(np.mean(mean_ap_per_iou))
    ap50 = mean_ap_per_iou[0]
    ap75 = mean_ap_per_iou[5]
    per_class_ap_mean = {c: float(np.mean(per_class_ap_per_iou[c])) for c in range(num_classes)}
    per_class_ap50 = {c: per_class_ap_per_iou[c][0] for c in range(num_classes)}
    per_class_ap75 = {c: per_class_ap_per_iou[c][5] for c in range(num_classes)}

    # F1@0.5 same as Lightning val/f1@0.5 (score>=0.5, IoU>=0.5, standard IoU)
    f1_at_05 = compute_f1_at_05_same_as_lightning(predictions, targets)

    # Per-distance: mean AP over IoU thresholds for each bin
    map_by_distance = {}
    per_class_ap_by_distance: Dict[str, Dict[int, float]] = {label: {} for label in BIN_LABELS}
    for bin_label in tqdm(BIN_LABELS, desc="AP per distance bin"):
        bin_gt = total_gt_per_bin_class[bin_label]
        mean_aps = []
        per_class_aps: Dict[int, List[float]] = {c: [] for c in range(num_classes)}
        for iou_thresh in COCO_IOU_THRESHOLDS:
            dets = bin_detections_per_iou[iou_thresh][bin_label]
            dets.sort(key=lambda x: x["score"], reverse=True)
            _, mean_ap_bin, per_class_ap_bin = _ap_from_detections(
                dets, bin_gt, num_classes, score_thresholds
            )
            mean_aps.append(mean_ap_bin)
            for c in range(num_classes):
                per_class_aps[c].append(per_class_ap_bin[c])
        map_by_distance[bin_label] = float(np.mean(mean_aps)) if mean_aps else 0.0
        for c in range(num_classes):
            per_class_ap_by_distance[bin_label][c] = float(np.mean(per_class_aps[c]))

    results = {
        "map": map_total,
        "ap50": ap50,
        "ap75": ap75,
        "f1_at_05": f1_at_05,
        "per_class_ap": per_class_ap_mean,
        "per_class_ap50": per_class_ap50,
        "per_class_ap75": per_class_ap75,
        "total_gt_per_class": total_gt_per_class,
        "map_by_distance": map_by_distance,
        "per_class_ap_by_distance": per_class_ap_by_distance,
        "total_gt_per_bin": total_gt_per_bin,
        "total_gt_per_bin_class": total_gt_per_bin_class,
        "ap_per_iou": mean_ap_per_iou,
        "excluded_class_ids": excluded_class_ids,
    }

    if output_dir:
        path = _write_coco_results_txt(
            results,
            output_dir,
            class_names=class_names,
            num_classes=num_classes,
        )
        results["results_path"] = path

    if plot:
        _plot_map_curves(
            iou_thresholds=COCO_IOU_THRESHOLDS,
            mean_ap_per_iou=mean_ap_per_iou,
            per_class_ap_per_iou=per_class_ap_per_iou,
            total_gt_per_class=total_gt_per_class,
            num_classes=num_classes,
            class_names=class_names,
            excluded_class_ids=excluded_class_ids,
            plot_path=plot_path,
            output_dir=output_dir,
        )
        _plot_pr_curves(
            all_detections_per_iou=all_detections_per_iou,
            score_thresholds=score_thresholds,
            total_gt_per_class=total_gt_per_class,
            num_classes=num_classes,
            class_names=class_names,
            excluded_class_ids=excluded_class_ids,
            output_dir=output_dir,
            plot_path=plot_path,
        )

    return results


def _write_coco_results_txt(
    results: Dict,
    output_dir: str,
    class_names: Optional[List[str]] = None,
    num_classes: int = 9,
) -> str:
    """Write COCO-style metrics to output_dir/results_coco.txt (format similar to test.py). Returns path."""
    import os
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "results_coco.txt")
    names = class_names if class_names is not None else [str(c) for c in range(num_classes)]
    excluded_class_ids = set(results.get("excluded_class_ids", set()))
    evaluated_class_ids = [
        c for c in range(num_classes)
        if c not in excluded_class_ids
    ]
    with open(path, "w") as f:
        f.write("COCO-style mAP (10 gIoU thresholds [0.5, 0.55, ..., 0.95])\n")
        f.write("AP = area under interpolated PR curve (101 score thresholds); matching uses gIoU\n")
        f.write("mAP excludes: Misc, SemiTruck-Cab, Vehicle (poorly labelled in dataset)\n")
        f.write("F1@0.5 = same as Lightning val/f1@0.5 (score>=0.5, IoU>=0.5, standard IoU)\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"mAP (mean over gIoU thresholds): {results['map']:.4f}\n")
        f.write(f"AP @ 0.5:  {results['ap50']:.4f}\n")
        f.write(f"AP @ 0.75: {results['ap75']:.4f}\n")
        f.write(f"F1 @ 0.5:  {results['f1_at_05']:.4f}\n\n")
        f.write("Per-class AP (mean over gIoU thresholds):\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Class':<25} {'AP':>10} {'AP50':>10} {'AP75':>10} {'# GT':>8}\n")
        f.write("-" * 50 + "\n")
        for c in evaluated_class_ids:
            n_gt = results["total_gt_per_class"][c]
            f.write(
                f"{names[c]:<25} {results['per_class_ap'][c]:>10.4f} "
                f"{results['per_class_ap50'][c]:>10.4f} {results['per_class_ap75'][c]:>10.4f} {n_gt:>8}\n"
            )
        f.write("-" * 50 + "\n\n")
        f.write("mAP by distance (mean over gIoU thresholds):\n")
        f.write("-" * 50 + "\n")
        f.write(f"{'Distance':<15} {'mAP':>10} {'# GT':>10}\n")
        f.write("-" * 50 + "\n")
        for label in BIN_LABELS:
            f.write(f"{label:<15} {results['map_by_distance'][label]:>10.4f} {results['total_gt_per_bin'][label]:>10}\n")
        f.write("-" * 50 + "\n\n")
        f.write("Per-class AP by distance:\n")
        f.write("-" * 70 + "\n")
        header = f"{'Class':<25}" + "".join(f"{label:>12}" for label in BIN_LABELS)
        f.write(header + "\n")
        f.write("-" * 70 + "\n")
        for c in evaluated_class_ids:
            row = f"{names[c]:<25}"
            for label in BIN_LABELS:
                n_gt = results["total_gt_per_bin_class"][label][c]
                val = results["per_class_ap_by_distance"][label][c]
                row += f"{val:>12.4f}" if n_gt > 0 else f"{'--':>12}"
            f.write(row + "\n")
        f.write("-" * 70 + "\n")
    return path


# ============================================================================
# Cache I/O for predictions and targets (re-run eval without re-inference)
# ============================================================================

CACHE_FILENAME = "predictions_and_targets.pt"


def save_predictions_targets(
    output_dir: str,
    predictions: List[Dict],
    targets: List[Dict],
    target_size: int,
    num_classes: int,
) -> str:
    """
    Save predictions and targets to output_dir for later re-evaluation.
    Uses a single .pt file (torch.save) so loading is one call. All tensors
    are moved to CPU. Returns the path written.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, CACHE_FILENAME)
    preds_cpu = []
    for p in predictions:
        preds_cpu.append({
            "boxes": p["boxes"].cpu().clone() if p["boxes"].is_cuda else p["boxes"].clone(),
            "labels": p["labels"].cpu().clone() if p["labels"].is_cuda else p["labels"].clone(),
            "scores": p["scores"].cpu().clone() if p["scores"].is_cuda else p["scores"].clone(),
        })
    targs_cpu = []
    for t in targets:
        targs_cpu.append({
            "boxes": t["boxes"].cpu().clone() if t["boxes"].is_cuda else t["boxes"].clone(),
            "labels": t["labels"].cpu().clone() if t["labels"].is_cuda else t["labels"].clone(),
            "distances": list(t["distances"]),
        })
    torch.save({
        "predictions": preds_cpu,
        "targets": targs_cpu,
        "target_size": target_size,
        "num_classes": num_classes,
    }, path)
    return path


def load_predictions_targets(val_dir: str) -> Tuple[List[Dict], List[Dict], int, int]:
    """
    Load predictions and targets from a val directory (e.g. outputs/<run_name>/val).
    Expects predictions_and_targets.pt. Returns (predictions, targets, target_size, num_classes).
    """
    path = os.path.join(val_dir, CACHE_FILENAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Cache not found: {path}. Run the test script first to generate predictions_and_targets.pt."
        )
    data = torch.load(path, map_location="cpu", weights_only=False)
    return (
        data["predictions"],
        data["targets"],
        data["target_size"],
        data["num_classes"],
    )

