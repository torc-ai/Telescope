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
Build a deterministic frame order for Torc tracking: per-scene, sorted by stem (timestamp).
"""
from __future__ import annotations

from collections import defaultdict
from typing import List, TYPE_CHECKING

if TYPE_CHECKING:
    from datasets.torc_dataset import ImageDetectionDataset


def sequential_indices_for_tracking(dataset: "ImageDetectionDataset") -> List[int]:
    """
    Return dataset indices in order: scenes sorted by name, frames within each scene sorted by stem.
    Requires ``dataset.items`` as list of (scene, stem, path).
    """
    by_scene = defaultdict(list)
    for idx, (scene, stem, _fp) in enumerate(dataset.items):
        by_scene[scene].append((stem, idx))
    ordered: List[int] = []
    for scene in sorted(by_scene.keys()):
        pairs = sorted(by_scene[scene], key=lambda x: x[0])
        for _stem, idx in pairs:
            ordered.append(idx)
    return ordered
