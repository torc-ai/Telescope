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
Torc Dataset for Ultra Long Range Detection.

This module provides the ImageDetectionDataset class for loading images and
bounding box annotations from the Torc dataset.
"""

import hashlib
import json
import os
import glob
import pickle
import torch
import torchvision.transforms.functional as TF

from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset
from torchvision.utils import draw_bounding_boxes
from typing import Dict, List, Optional, Tuple

from util.box_ops import box_cxcywh_to_xyxy


# Mapping from AX class IDs to integer labels for ax_boxes mode
AX_CLASS_MAP = {
    "VRUvehicle-Bicycle": 0,
    "VRUvehicle-Motorcycle": 0,
    "VRUvehicle-StandingScooter": 0,
    "VRUvehicle-Wheelchair": 0,
    "Vehicle-Bike": 0,
    "Vehicle-Bicycle": 0,
    "Vehicle-Motorcycle": 0,
    "Vehicle-Passenger": 1,
    "Person": 2,
    "Animal": 2,
    "Person-Other": 2,
    "Person-Pedestrian": 2,
    "Person-Rider": 2,
    "Person-Skater": 2,
    "Person-TrafficControl": 2,
    "RoadObstruction": 3,
    "RoadObstruction-Barrel": 3,
    "RoadObstruction-Barricade": 3,
    "RoadObstruction-Cone": 3,
    "RoadObstruction-Delineator": 3,
    "RoadObstruction-Other": 3,
    "RoadObstruction-VerticalPanel": 3,
    "RoadDebris": 3,
    "RoadDebris-Other": 3,
    "RoadDebris-Pothole": 3,
    "RoadDebris-RoadKill": 3,
    "RoadDebris-Tire": 3,
    "RoadDebris-Vegetation": 3,
    "Vehicle-SemiTruck-Cab": 4,
    "Vehicle-SemiTruck-Trailer": 5,
    "VRUvehicle": 6,
    "VRUvehicle-Other": 6,
    "VRUvehicle-Trailer": 6,
    "Vehicle": 6,
    "Vehicle-Bus": 6,
    "Vehicle-DeliveryVan": 6,
    "Vehicle-Equipment": 6,
    "Vehicle-HeavyVehicle": 6,
    "Vehicle-Other": 6,
    "Vehicle-RV": 6,
    "Vehicle-SchoolBus": 6,
    "Vehicle-SingleUnitTruck": 6,
    "Vehicle-Trailer": 6,
    "Vehicle-Unibody": 6,
    "DynamicTrafficSign": 7,
    "GeneralTrafficSign": 7,
    "GeneralTrafficSign-Regulatory": 7,
    "GeneralTrafficSign-School": 7,
    "LaneUseSignal": 7,
    "LaneUseSignal-Green": 7,
    "LaneUseSignal-Off": 7,
    "LaneUseSignal-Red": 7,
    "TrafficSign": 7,
    "TrafficSign-Advisory": 7,
    "TrafficSign-Informational": 7,
    "TrafficSign-LaneEnds-Right": 7,
    "TrafficSign-Merge": 7,
    "TrafficSign-Merge-Right": 7,
    "TrafficSign-Other": 7,
    "TrafficSign-RoadworkAhead": 7,
    "TrafficSign-SpeedLimit": 7,
    "TrafficSign-SpeedLimit-Exit": 7,
    "TrafficSign-SpeedLimit-HardLimit": 7,
    "TrafficSign-SpeedLimit-Upcoming": 7,
    "TrafficSign-Yield": 7,
    "TrafficSignal": 7,
    "TrafficSignal-GreenForwardArrow": 7,
    "TrafficSignal-GreenLeftArrow": 7,
    "TrafficSignal-GreenRightArrow": 7,
    "TrafficSignal-GreenSolid": 7,
    "TrafficSignal-MultiState": 7,
    "TrafficSignal-Off": 7,
    "TrafficSignal-Other": 7,
    "TrafficSignal-RedLeftArrow": 7,
    "TrafficSignal-RedRightArrow": 7,
    "TrafficSignal-RedSolid": 7,
    "TrafficSignal-YellowLeftArrow": 7,
    "TrafficSignal-YellowRightArrow": 7,
    "TrafficSignal-YellowSolid": 7,
    "WalkSignal": 7,
    "Misc": 8,
    "DelineatorGroupDontCare": 8,
    "OutOfLidarRangeVehicleGroup": 8,
    "ParkingLotVehicleGroup": 8,
    "Vehicle-EgoVehicle-Cab": 8,
    "Vehicle-EgoVehicle-Trailer": 8,
}

# Class names for display
CLASS_NAMES = [
    "Bike",
    "Passenger-Car",
    "Person",
    "RoadObstruction",
    "SemiTruck-Cab",
    "SemiTruck-Trailer",
    "Vehicle",
    "TrafficSign",
    "Misc",
]

CLASS_HEIGHTS = {
    0: 1.67,
    1: 1.70,
    2: 1.67,
    3: 1.04,
    4: 3.62,
    5: 3.72,
    6: 2.07,
    7: 1.58,
    8: 0.00
}


def _xyxy_to_cxcywh_norm(
    box: List[float], img_w: float, img_h: float
) -> List[float]:
    """Convert [x1, y1, x2, y2] box to normalized [cx, cy, w, h] format."""
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0 / img_w
    cy = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return [cx, cy, w, h]


def _cxcywh_to_xyxy_norm(box: List[float]) -> List[float]:
    """Convert normalized [cx, cy, w, h] to normalized [x1, y1, x2, y2]."""
    cx, cy, w, h = box
    x1 = cx - w / 2.0
    y1 = cy - h / 2.0
    x2 = cx + w / 2.0
    y2 = cy + h / 2.0
    return [x1, y1, x2, y2]


def filter_boxes_by_min_size(
    boxes: List[List[float]],
    labels: List[int],
    img_w: float,
    img_h: float,
    min_size_px: int = 14
) -> Tuple[List[List[float]], List[int]]:
    """
    Filter out bounding boxes where width OR height is smaller than min_size_px.
    
    Args:
        boxes: List of boxes in normalized cxcywh format
        labels: List of class labels corresponding to boxes
        img_w: Image width in pixels
        img_h: Image height in pixels
        min_size_px: Minimum size threshold in pixels (default: 14)
    
    Returns:
        Tuple of (filtered_boxes, filtered_labels)
    """
    if len(boxes) == 0:
        return boxes, labels
    
    filtered_boxes = []
    filtered_labels = []
    
    for box, label in zip(boxes, labels):
        cx, cy, w_norm, h_norm = box
        # Convert normalized dimensions to pixel dimensions
        w_px = w_norm * img_w
        h_px = h_norm * img_h
        
        # Keep box only if both dimensions are >= min_size_px
        if w_px >= min_size_px and h_px >= min_size_px:
            filtered_boxes.append(box)
            filtered_labels.append(label)
    
    return filtered_boxes, filtered_labels


def filter_fully_occluded_boxes(
    boxes: List[List[float]],
    labels: List[int]
) -> Tuple[List[List[float]], List[int]]:
    """
    Remove bounding boxes that are fully contained within other boxes.
    
    A box A is considered fully occluded if there exists another box B such that
    A is completely inside B (indicating full occlusion).
    
    Args:
        boxes: List of boxes in normalized cxcywh format
        labels: List of class labels corresponding to boxes
    
    Returns:
        Tuple of (filtered_boxes, filtered_labels)
    """
    if len(boxes) <= 1:
        return boxes, labels
    
    n = len(boxes)
    # Convert all boxes to xyxy format for easier containment check
    boxes_xyxy = [_cxcywh_to_xyxy_norm(box) for box in boxes]
    
    # Track which boxes to keep (not fully contained in another)
    keep = [True] * n
    
    for i in range(n):
        if not keep[i]:
            continue
        x1_i, y1_i, x2_i, y2_i = boxes_xyxy[i]
        
        for j in range(n):
            if i == j or not keep[j]:
                continue
            x1_j, y1_j, x2_j, y2_j = boxes_xyxy[j]
            
            # Check if box i is fully contained within box j
            # (i.e., box j completely surrounds box i)
            if x1_i >= x1_j and y1_i >= y1_j and x2_i <= x2_j and y2_i <= y2_j:
                # Box i is fully inside box j - mark i as occluded
                keep[i] = False
                break
    
    filtered_boxes = [boxes[i] for i in range(n) if keep[i]]
    filtered_labels = [labels[i] for i in range(n) if keep[i]]
    
    return filtered_boxes, filtered_labels


def filter_bboxes(
    boxes: List[List[float]],
    labels: List[int],
    img_w: float,
    img_h: float,
    min_size_px: int = 14,
    remove_occluded: bool = True
) -> Tuple[List[List[float]], List[int]]:
    """
    Apply all bounding box filters:
    1. Remove boxes with width or height < min_size_px
    2. Remove boxes fully contained within other boxes (occlusion filter)
    
    Args:
        boxes: List of boxes in normalized cxcywh format
        labels: List of class labels corresponding to boxes
        img_w: Image width in pixels
        img_h: Image height in pixels
        min_size_px: Minimum size threshold in pixels (default: 14)
        remove_occluded: Whether to remove fully occluded boxes (default: True)
    
    Returns:
        Tuple of (filtered_boxes, filtered_labels)
    """
    # First filter by minimum size
    boxes, labels = filter_boxes_by_min_size(boxes, labels, img_w, img_h, min_size_px)
    
    # Then remove fully occluded boxes
    if remove_occluded:
        boxes, labels = filter_fully_occluded_boxes(boxes, labels)
    
    return boxes, labels


class ImageDetectionDataset(Dataset):
    """
    Frame-level dataset that pairs a single RGB image with 2D boxes from annotations.

    Returns each item as a dict:
      {"image": FloatTensor [C,H,W], "labels": LongTensor [N], "boxes": FloatTensor [N,4] in [0,1] cxcywh, "image_id": int}

    Assumptions:
      - Image files are stored under: <data_root>/<scene>/camera/leopard/<camera_id>/image_w_errors_rect8_isp/*.png
      - Annotations JSON contains entries with per-sample 'images'[camera_id]['img_path'] and 'instances' with 'bbox' and 'bbox_label'.
      - We normalize boxes by actual PNG size (W,H) = (3848, 2168) unless overridden.
    
    Annotation modes:
      - "global": Use the global annotation JSON file (original behavior)
      - "ax_boxes": Use per-frame annotation files from annotation_ax_boxes_joinedv2 folder
    """

    # Test batch identifiers for train/test split
    # Test: 12-5-1, 12-6-1, 12-6-2, 12-7-1, 12-7-2
    # Train: all other batch 10 and 12 scenes
    TEST_BATCH_IDS = ['12-5-1', '12-6-1', '12-6-2', '12-7-1', '12-7-2']

    def __init__(
            self,
            data_root: str,
            camera_id: str,
            ann_file: Optional[str] = None,
            device: Optional[torch.device] = None,
            img_size_wh: Tuple[int, int] = (3848, 2168),
            force_rebuild_annotations: bool = False,
            force_rebuild_file_list: bool = False,  # If True, ignore file list cache and rediscover files
            annotation_mode: str = "ax_boxes",  # "global" or "ax_boxes"
            target_size: Optional[int] = None,  # Resize images to target_size x target_size
            batch_filter: Optional[str] = None,  # Filter to specific batch (e.g., 'batch_12-5-1')
            min_box_size_px: int = 14,  # Minimum box size in pixels (boxes smaller are filtered)
            filter_occluded: bool = True,  # Remove boxes fully contained within other boxes
            test_mode: bool = False,  # If True, use test split; if False, use train split
        ) -> None:
        super().__init__()
        self.data_root = data_root
        self.camera_id = camera_id
        self.ann_file = ann_file
        self.device = device
        self.img_w, self.img_h = img_size_wh
        self.annotation_mode = annotation_mode
        self.target_size = target_size
        self.batch_filter = batch_filter
        self.min_box_size_px = min_box_size_px
        self.filter_occluded = filter_occluded
        self.test_mode = test_mode
        self.force_rebuild_file_list = force_rebuild_file_list
        
        # Associated class names for object labels
        self.class_names = CLASS_NAMES

        # All supported camera IDs for ax_boxes mode
        self._all_camera_ids: List[str] = [
            "forward_center_medium_ID065",
            "forward_right_medium_ID064",
            "rearward_left_top_medium_ID059",
            "sideward_left_front_wide_ID055",
            "forward_left_medium_ID063",
            "forward_right_narrow_ID052",
            "rearward_right_bottom_medium_ID062",
            "sideward_right_back_wide_ID058",
            "forward_left_narrow_ID051",
            "forward_right_wide_ID054",
            "rearward_right_top_medium_ID061",
            "sideward_right_front_wide_ID057",
            "forward_left_wide_ID053",
            "rearward_left_bottom_medium_ID060",
            "sideward_left_back_wide_ID056",
        ]

        # Camera order for bbox arrays (length 5) provided by user - only used in "global" mode
        self._bbox_camera_order: List[str] = [
            "sideward_left_front_wide_ID055",
            "sideward_right_front_wide_ID057",
            "rearward_left_bottom_medium_ID060",
            "rearward_right_bottom_medium_ID062",
            "forward_left_narrow_ID051",
        ]
        
        # Validate camera_id based on annotation mode
        if self.annotation_mode == "global":
            if self.camera_id not in self._bbox_camera_order:
                raise ValueError(
                    f"Unsupported camera_id '{self.camera_id}' for global mode. It needs to be one of: "
                    + ", ".join(self._bbox_camera_order)
                )
        elif self.annotation_mode == "ax_boxes":
            if self.camera_id not in self._all_camera_ids:
                raise ValueError(
                    f"Unsupported camera_id '{self.camera_id}' for ax_boxes mode. It needs to be one of: "
                    + ", ".join(self._all_camera_ids)
                )

        # Build flat list of image files (one per frame) - uses caching for speed
        all_image_files = self._load_or_discover_image_files(force_rebuild=self.force_rebuild_file_list)

        # Build index entries: (scene_name, stem, image_file)
        # Note: image files have format "{prefix}_{timestamp}.png", we extract just the timestamp as stem
        self.items: List[Tuple[str, str, str]] = []
        for fp in tqdm(all_image_files, desc="Building image index"):
            parts = fp.split(os.sep)
            if len(parts) < 6:
                continue
            # scene is 6 levels up: <root>/<scene>/camera/leopard/<cam>/image_w_errors_rect8_isp/<file>
            scene_name = parts[-6]
            # Extract timestamp from filename: "00125_1728393664522152900.png" -> "1728393664522152900"
            filename = os.path.splitext(os.path.basename(fp))[0]
            if "_" in filename:
                stem = filename.split("_", 1)[1]  # Take everything after first underscore
            else:
                stem = filename
            self.items.append((scene_name, stem, fp))

        # Apply train/test split based on batch IDs
        # Test: batches 12-5-1, 12-6-1, 12-6-2, 12-7-1, 12-7-2
        # Train: all other batch 10 and 12 scenes
        original_count = len(self.items)
        filtered_items: List[Tuple[str, str, str]] = []
        for scene, stem, fp in self.items:
            # Extract batch ID from scene name (e.g., "su-input-batch-12-5-1" -> "12-5-1")
            if scene.startswith('su-input-batch-'):
                batch_id = scene.replace('su-input-batch-', '')
            else:
                # Skip scenes that don't match expected naming
                continue
            
            # Check if this is a test batch (use startswith since batch_id may have suffix)
            is_test_batch = any(batch_id.startswith(test_id) for test_id in self.TEST_BATCH_IDS)
            # Check if this is batch 10 or 12 (valid for train/test)
            is_valid_batch = batch_id.startswith('10-') or batch_id.startswith('12-')
            
            if not is_valid_batch:
                continue
            
            # Include item based on test_mode
            if self.test_mode and is_test_batch:
                filtered_items.append((scene, stem, fp))
            elif not self.test_mode and not is_test_batch:
                filtered_items.append((scene, stem, fp))
        
        split_name = "test" if self.test_mode else "train"
        print(f"Applied {split_name} split: {len(filtered_items)} items (from {original_count} total)")
        self.items = filtered_items

        # Build scene -> list of (stem, image_file) from discovered items
        self._scene_to_items: Dict[str, List[Tuple[str, str]]] = {}
        for scene, stem, fp in tqdm(self.items, desc="Building scene index"):
            self._scene_to_items.setdefault(scene, []).append((stem, fp))

        # Filter by batch if specified (additional filtering on top of train/test split)
        if self.batch_filter is not None:
            original_count = len(self.items)
            self.items = [
                (scene, stem, fp) for scene, stem, fp in self.items
                if self.batch_filter in scene
            ]
            # Rebuild scene mapping
            self._scene_to_items = {}
            for scene, stem, fp in self.items:
                self._scene_to_items.setdefault(scene, []).append((stem, fp))
            print(f"Filtered to batch '{self.batch_filter}': {len(self.items)} items (from {original_count})")

        # Load annotations based on mode
        if self.annotation_mode == "ax_boxes":
            self.ann_index = self._load_ax_boxes_annotations(force_rebuild=force_rebuild_annotations)
        else:
            # Load scene-wise cached annotations if available, else parse and save
            self.ann_index = self._load_or_build_scene_annotations(force_rebuild=force_rebuild_annotations)

        # Filter out items that have no associated bounding boxes.
        # This ensures the dataloader only yields samples with at least one box.
        original_count = len(self.items)
        filtered_items = []
        for scene, stem, fp in self.items:
            ann = self.ann_index.get((scene, stem), {"boxes": []})
            boxes = ann.get("boxes", [])
            if isinstance(boxes, list) and len(boxes) > 0:
                filtered_items.append((scene, stem, fp))

        removed = original_count - len(filtered_items)
        if removed > 0:
            print(f"Filtered out {removed} items without bounding boxes (kept {len(filtered_items)} samples)")
        self.items = filtered_items

        # Rebuild scene -> items mapping to reflect the filtered item list
        self._scene_to_items = {}
        for scene, stem, fp in self.items:
            self._scene_to_items.setdefault(scene, []).append((stem, fp))

    def _scene_dir(self, scene: str) -> str:
        return os.path.join(
            self.data_root,
            scene,
            "camera",
            "leopard",
            self.camera_id,
            "image_w_errors_rect8_isp",
        )

    def _scene_json_path(self, scene: str) -> str:
        return os.path.join(self._scene_dir(scene), f"scene_annotations_{self.camera_id}.json")
    
    def _ax_boxes_dir(self, scene: str) -> str:
        """Return the path to the annotation_ax_boxes_joinedv2 folder for a scene."""
        return os.path.join(self.data_root, scene, "annotation_ax_boxes_joinedv2")

    def _get_cache_path(self) -> str:
        """
        Generate a unique cache file path based on dataset parameters.
        
        The cache is keyed by: camera_id, min_box_size_px, filter_occluded, test_mode, batch_filter
        """
        # Create a hash of the parameters that affect annotation loading
        cache_params = {
            "camera_id": self.camera_id,
            "min_box_size_px": self.min_box_size_px,
            "filter_occluded": self.filter_occluded,
            "test_mode": self.test_mode,
            "batch_filter": self.batch_filter or "none",
            "img_w": self.img_w,
            "img_h": self.img_h,
        }
        param_str = json.dumps(cache_params, sort_keys=True)
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]
        
        split_name = "test" if self.test_mode else "train"
        cache_filename = f"ax_boxes_cache_{self.camera_id}_{split_name}_{param_hash}.pkl"
        
        # Store cache in data_root/.cache directory
        cache_dir = os.path.join(self.data_root, ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        
        return os.path.join(cache_dir, cache_filename)

    def _get_file_list_cache_path(self) -> str:
        """
        Generate a unique cache file path for the image file list.
        
        The cache is keyed by: data_root, camera_id
        """
        cache_params = {
            "data_root": self.data_root,
            "camera_id": self.camera_id,
        }
        param_str = json.dumps(cache_params, sort_keys=True)
        param_hash = hashlib.md5(param_str.encode()).hexdigest()[:12]
        
        cache_filename = f"file_list_{self.camera_id}_{param_hash}.pkl"
        
        # Store cache in data_root/.cache directory
        cache_dir = os.path.join(self.data_root, ".cache")
        os.makedirs(cache_dir, exist_ok=True)
        
        return os.path.join(cache_dir, cache_filename)

    def _load_or_discover_image_files(self, force_rebuild: bool = False) -> List[str]:
        """
        Load image file list from cache or discover via glob.
        
        Uses caching to speed up subsequent loads. Cache is stored in data_root/.cache/
        
        Args:
            force_rebuild: If True, ignore cache and rebuild from source files.
        
        Returns:
            Sorted list of image file paths.
        """
        cache_path = self._get_file_list_cache_path()
        
        # Try to load from cache (unless force_rebuild is set)
        if not force_rebuild and os.path.exists(cache_path):
            try:
                print(f"Loading cached file list from {cache_path}...")
                with open(cache_path, "rb") as f:
                    all_image_files = pickle.load(f)
                print(f"Loaded {len(all_image_files)} image files from cache")
                return all_image_files
            except Exception as e:
                print(f"Failed to load file list cache: {e}, discovering files...")
        
        # Discover files via glob
        print("Discovering image files (this may take a while for large datasets)...")
        search_pattern = os.path.join(
            self.data_root,
            "su-input-batch-*",
            "camera",
            "leopard",
            self.camera_id,
            "image_w_errors_rect8_isp",
            "*.png",
        )
        all_image_files = sorted(glob.glob(search_pattern))
        
        if not all_image_files:
            # Fallback: try without the su-input-batch prefix (in case scenes have different naming)
            search_pattern_alt = os.path.join(
                self.data_root,
                "*",
                "camera",
                "leopard",
                self.camera_id,
                "image_w_errors_rect8_isp",
                "*.png",
            )
            all_image_files = sorted(glob.glob(search_pattern_alt))
            if all_image_files:
                print(f"Found {len(all_image_files)} images using fallback pattern")
        
        # Save to cache for faster loading next time
        try:
            print(f"Saving file list cache to {cache_path}...")
            with open(cache_path, "wb") as f:
                pickle.dump(all_image_files, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached {len(all_image_files)} file paths")
        except Exception as e:
            print(f"Warning: Failed to save file list cache: {e}")
        
        return all_image_files

    def _load_ax_boxes_annotations(self, force_rebuild: bool = False) -> Dict[Tuple[str, str], Dict[str, List]]:
        """
        Load annotations from the annotation_ax_boxes_joinedv2 folder for each scene.
        
        Uses caching to speed up subsequent loads. Cache is stored in data_root/.cache/
        
        Args:
            force_rebuild: If True, ignore cache and rebuild from source files.
        
        The annotation files are named by timestamp (stem) and contain a list of objects
        with per-camera 2D bounding boxes.
        
        Returns a mapping (scene, stem) -> {labels, boxes} where boxes are in cxcywh normalized format.
        """
        cache_path = self._get_cache_path()
        
        # Try to load from cache (unless force_rebuild is set)
        if force_rebuild:
            print("Force rebuild requested, ignoring cache...")
        elif os.path.exists(cache_path):
            try:
                print(f"Loading cached annotations from {cache_path}...")
                with open(cache_path, "rb") as f:
                    cached_data = pickle.load(f)
                
                # Validate cache has expected items (stems should match)
                cached_stems = set(cached_data.keys())
                expected_stems = set((scene, stem) for scene, stem, _ in self.items)
                
                if cached_stems >= expected_stems:
                    # Cache contains all needed items (may have extras from other runs)
                    print(f"Loaded {len(expected_stems)} annotations from cache")
                    # Return only the items we need
                    return {k: cached_data[k] for k in expected_stems if k in cached_data}
                else:
                    missing = len(expected_stems - cached_stems)
                    print(f"Cache incomplete (missing {missing} items), rebuilding...")
            except Exception as e:
                print(f"Failed to load cache: {e}, rebuilding...")
        
        # Build annotations from scratch
        ann_index: Dict[Tuple[str, str], Dict[str, List]] = {}
        
        for scene, items in tqdm(self._scene_to_items.items(), desc="Loading ax_boxes annotations"):
            ax_dir = self._ax_boxes_dir(scene)
            if not os.path.isdir(ax_dir):
                # Add empty annotations for all items in scenes without annotation directories
                # This ensures the cache contains entries for all items in self.items
                for stem, image_file in items:
                    ann_index[(scene, stem)] = {"labels": [], "boxes": []}
                continue
            
            for stem, image_file in items:
                ann_file = os.path.join(ax_dir, f"{stem}.json")
                if not os.path.exists(ann_file):
                    # No annotation file for this frame
                    ann_index[(scene, stem)] = {"labels": [], "boxes": []}
                    continue
                
                try:
                    with open(ann_file, "r") as f:
                        objects = json.load(f)
                except Exception as e:
                    print(f"Warning: Failed to load {ann_file}: {e}")
                    ann_index[(scene, stem)] = {"labels": [], "boxes": []}
                    continue
                
                labels: List[int] = []
                boxes_cxcywh: List[List[float]] = []
                
                for obj in objects:
                    # Get the camera-specific data
                    cam_data = obj.get(self.camera_id)
                    if cam_data is None:
                        continue
                    
                    # Extract bounding box (x0, y0, x1, y1)
                    x0 = cam_data.get("x0")
                    y0 = cam_data.get("y0")
                    x1 = cam_data.get("x1")
                    y1 = cam_data.get("y1")
                    
                    if x0 is None or y0 is None or x1 is None or y1 is None:
                        continue
                    
                    # Ensure proper ordering (some boxes may have swapped coords)
                    x_min, x_max = min(x0, x1), max(x0, x1)
                    y_min, y_max = min(y0, y1), max(y0, y1)
                    
                    # Skip invalid boxes
                    if x_max <= x_min or y_max <= y_min:
                        continue
                    
                    # Skip ego vehicle boxes (they cover the whole image)
                    class_id = obj.get("class-id", "")
                    if "EgoVehicle" in class_id:
                        continue
                    
                    # Skip SemiTruck-Cab since SemiTruck-Trailer supercedes it
                    if class_id == "Vehicle-SemiTruck-Cab":
                        continue
                    
                    # Convert to normalized cxcywh format
                    box_norm = _xyxy_to_cxcywh_norm(
                        [x_min, y_min, x_max, y_max],
                        float(self.img_w),
                        float(self.img_h)
                    )
                    
                    # Map class-id to label
                    mapped_class = cam_data.get("mapped_class", class_id)
                    label = AX_CLASS_MAP.get(class_id, AX_CLASS_MAP.get(mapped_class, 8))
                    
                    boxes_cxcywh.append(box_norm)
                    labels.append(label)
                
                # Apply bounding box filters (min size and occlusion)
                if self.min_box_size_px > 0 or self.filter_occluded:
                    boxes_cxcywh, labels = filter_bboxes(
                        boxes_cxcywh, labels,
                        img_w=float(self.img_w),
                        img_h=float(self.img_h),
                        min_size_px=self.min_box_size_px,
                        remove_occluded=self.filter_occluded
                    )
                
                ann_index[(scene, stem)] = {"labels": labels, "boxes": boxes_cxcywh}
        
        # Save to cache for faster loading next time
        try:
            print(f"Saving annotations cache to {cache_path}...")
            with open(cache_path, "wb") as f:
                pickle.dump(ann_index, f, protocol=pickle.HIGHEST_PROTOCOL)
            print(f"Cached {len(ann_index)} annotations")
        except Exception as e:
            print(f"Warning: Failed to save cache: {e}")
        
        return ann_index

    def _load_or_build_scene_annotations(self, force_rebuild: bool = False) -> Dict[Tuple[str, str], Dict[str, List]]:
        """Load per-scene cached JSONs if present; otherwise parse global annotations and save per-scene files."""
        # Check existence for all scenes represented in discovered token items
        scenes = list(self._scene_to_items.keys())
        scene_json_map = {scene: self._scene_json_path(scene) for scene in scenes}
        all_exist = all(os.path.exists(p) for p in scene_json_map.values()) and not force_rebuild

        if not all_exist:
            raise NotImplementedError(
                "Global annotation mode requires pre-cached scene annotations. "
                "Please use annotation_mode='ax_boxes' or ensure scene annotations exist."
            )

        # Load all per-scene JSONs into a single ann_index
        ann_index: Dict[Tuple[str, str], Dict[str, List]] = {}
        for scene, json_path in tqdm(scene_json_map.items(), desc="Loading scene annotations"):
            if not os.path.exists(json_path):
                continue
            with open(json_path, "r") as f:
                data = json.load(f)
            # Support either our structured {"index": [...]} or a plain list
            records = data.get("index", data)
            if isinstance(records, list):
                for rec in records:
                    stem = rec.get("stem")
                    if stem is None:
                        stems_sorted = sorted(stem for stem, _ in self._scene_to_items.get(scene, []))
                        try:
                            stem = stems_sorted[rec.get("image_id", 0)]
                        except Exception:
                            continue
                    ann_index[(scene, stem)] = {
                        "labels": rec.get("labels", []),
                        "boxes": rec.get("boxes", []),
                    }

        return ann_index

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        scene, stem, image_file = self.items[idx]

        # Load image and convert to tensor [C, H, W] with values in [0, 1]
        img = Image.open(image_file).convert("RGB")
        
        # Resize on CPU (in dataloader workers) if target_size is specified
        if self.target_size is not None:
            img = img.resize((self.target_size, self.target_size), Image.BILINEAR)
        
        image = TF.to_tensor(img)  # [C, H, W] in [0, 1]

        ann = self.ann_index.get((scene, stem), {"labels": [], "boxes": []})
        labels = torch.tensor(ann.get("labels", []), dtype=torch.long)
        boxes = torch.tensor(ann.get("boxes", []), dtype=torch.float32)
        if boxes.ndim == 1 and boxes.numel() == 0:
            boxes = boxes.view(0, 4)
        if labels.numel() == 0:
            labels = labels.view(0)

        out = {
            "image": image if self.device is None else image.to(self.device),
            "labels": labels if self.device is None else labels.to(self.device),
            "boxes": boxes if self.device is None else boxes.to(self.device),
            "image_id": idx,
            "rgb_file_path": image_file,
            "scene": scene,
            "stem": stem,
        }
        return out

    def get_num_classes(self) -> int:
        """Return the number of object classes."""
        return len(self.class_names)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Debug Torc dataloader: load first N images and save with bounding boxes.")
    parser.add_argument("--data_root", type=str, required=True, help="Path to Torc dataset root.")
    parser.add_argument("--camera_id", type=str, default="forward_center_medium_ID065", help="Camera ID to load")
    parser.add_argument("--num_images", type=int, default=3, help="Number of images to save (default: 3)")
    parser.add_argument("--output_dir", type=str, default="outputs/torc_dataloader_debug", help="Directory to save visualized images")
    parser.add_argument("--test_mode", action="store_true", help="Use test split instead of train")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"Loading dataset from {args.data_root} (camera={args.camera_id}, test_mode={args.test_mode})...")
    dataset = ImageDetectionDataset(
        data_root=args.data_root,
        camera_id=args.camera_id,
        annotation_mode="ax_boxes",
        test_mode=args.test_mode,
    )

    if len(dataset) == 0:
        print("No samples in dataset. Check data_root and split.")
        exit(1)

    n = min(args.num_images, len(dataset))
    print(f"Saving first {n} images with bounding boxes to {args.output_dir}")

    for i in range(n):
        sample = dataset[i]
        image = sample["image"]  # [C, H, W], float [0, 1]
        boxes = sample["boxes"]   # [N, 4] normalized cxcywh
        labels = sample["labels"] # [N]
        rgb_path = sample.get("rgb_file_path", "")

        # Convert to uint8 for drawing
        img_uint8 = (image * 255).to(torch.uint8)

        if boxes.numel() > 0:
            # Convert normalized cxcywh -> normalized xyxy -> pixel xyxy
            boxes_xyxy_norm = box_cxcywh_to_xyxy(boxes)
            h, w = image.shape[1], image.shape[2]
            boxes_xyxy_px = boxes_xyxy_norm.clone()
            boxes_xyxy_px[:, [0, 2]] *= w
            boxes_xyxy_px[:, [1, 3]] *= h

            # Label text for each box
            label_strs = [CLASS_NAMES[l] if l < len(CLASS_NAMES) else str(l) for l in labels.tolist()]
            img_with_boxes = draw_bounding_boxes(img_uint8, boxes_xyxy_px, labels=label_strs, width=2)
        else:
            img_with_boxes = img_uint8

        # Save: torch [C,H,W] -> save as image
        out_path = os.path.join(args.output_dir, f"torc_debug_{i:03d}.png")
        TF.to_pil_image(img_with_boxes).save(out_path)
        print(f"  Saved {out_path} (boxes={boxes.shape[0]}, source={os.path.basename(rgb_path)})")

    print("Done.")

