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
Collate functions for ULRD dataloaders.

Provides functions to batch variable-length detection data.
"""

import torch
from typing import Dict, List, Optional


def collate_detection(batch: List[Dict[str, torch.Tensor]]) -> Optional[Dict[str, torch.Tensor]]:
    """
    Collate function for ImageDetectionDataset.
    
    Handles variable-length bounding boxes by padding to the maximum number
    of boxes in the batch and creating a mask to indicate valid boxes.
    
    Args:
        batch: List of dicts, each with:
            - 'image': (C, H, W) tensor
            - 'boxes': (N, 4) tensor in cxcywh normalized format
            - 'labels': (N,) tensor of class labels
            - 'image_id': int
    
    Returns:
        Dictionary with:
            - 'images': (B, C, H, W) - batched images
            - 'boxes': (B, max_boxes, 4) - padded bounding boxes
            - 'labels': (B, max_boxes) - padded labels
            - 'box_mask': (B, max_boxes) - True for valid boxes, False for padding
            - 'num_boxes': (B,) - number of valid boxes per image
            - 'image_ids': (B,) - image IDs
    """
    # Filter out None items (if any)
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    
    # Stack images
    images = torch.stack([item['image'] for item in batch], dim=0)
    
    # Get max number of boxes in batch
    num_boxes = [item['boxes'].size(0) for item in batch]
    max_boxes = max(num_boxes) if num_boxes else 0
    
    batch_size = len(batch)
    
    # Initialize padded tensors
    if max_boxes > 0:
        boxes = torch.zeros(batch_size, max_boxes, 4, dtype=torch.float32)
        labels = torch.zeros(batch_size, max_boxes, dtype=torch.long)
        box_mask = torch.zeros(batch_size, max_boxes, dtype=torch.bool)
        
        for i, item in enumerate(batch):
            n = item['boxes'].size(0)
            if n > 0:
                boxes[i, :n] = item['boxes']
                labels[i, :n] = item['labels']
                box_mask[i, :n] = True
    else:
        boxes = torch.zeros(batch_size, 0, 4, dtype=torch.float32)
        labels = torch.zeros(batch_size, 0, dtype=torch.long)
        box_mask = torch.zeros(batch_size, 0, dtype=torch.bool)
    
    # Collect metadata
    image_ids = torch.tensor([item['image_id'] for item in batch], dtype=torch.long)
    num_boxes_tensor = torch.tensor(num_boxes, dtype=torch.long)
    
    out = {
        'images': images,
        'boxes': boxes,
        'labels': labels,
        'box_mask': box_mask,
        'num_boxes': num_boxes_tensor,
        'image_ids': image_ids,
    }
    if batch and 'scene' in batch[0]:
        out['scene'] = [item['scene'] for item in batch]
        out['stem'] = [item['stem'] for item in batch]
    if batch and 'rgb_file_path' in batch[0]:
        out['rgb_file_path'] = [item['rgb_file_path'] for item in batch]
    return out

