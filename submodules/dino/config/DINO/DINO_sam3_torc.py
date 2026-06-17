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

_base_ = ['DINO_5scale.py']

# Torc dataset: 9 classes (AX_CLASS_MAP)
num_classes = 9
dn_labelbook_size = 9

# SAM3 backbone
backbone = 'sam3'
num_feature_levels = 3
img_size = 1024
sam3_checkpoint = None
freeze_backbone = True
lr_backbone = 0.0  # frozen backbone

# SAM3 uses its own FPN; return_interm_indices not used but kept for config consistency
return_interm_indices = [0, 1, 2]

# Optional: path to a SAM3 package parent. Defaults to this repo's submodules/sam3.
# sam3_path = None
# bpe_path = None
