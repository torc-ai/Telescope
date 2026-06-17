# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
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
Utilities for bounding box manipulation and GIoU.
"""
import torch, os
from torchvision.ops.boxes import box_area


def box_cxcywh_to_xyxy(x):
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2,
         (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# modified from torchvision to also return the union
def box_iou(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)


    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]

    union = area1[:, None] + area2 - inter

    iou = inter / (union + 1e-6)
    return iou, union


def generalized_box_iou(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    The boxes should be in [x0, y0, x1, y1] format

    Returns a [N, M] pairwise matrix, where N = len(boxes1)
    and M = len(boxes2)
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()

    iou, union = box_iou(boxes1, boxes2)

    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    area = wh[:, :, 0] * wh[:, :, 1]

    return iou - (area - union) / (area + 1e-6)



# modified from torchvision to also return the union
def box_iou_pairwise(boxes1, boxes2):
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, :2], boxes2[:, :2])  # [N,2]
    rb = torch.min(boxes1[:, 2:], boxes2[:, 2:])  # [N,2]

    wh = (rb - lt).clamp(min=0)  # [N,2]
    inter = wh[:, 0] * wh[:, 1]  # [N]

    union = area1 + area2 - inter

    iou = inter / union
    return iou, union


def rfla_score_wasserstein(boxes1, boxes2, eps=1e-6):
    """
    RFLA (Receptive Field based Label Assignment) scoring via 2-Wasserstein distance
    between Gaussians, from https://arxiv.org/abs/2208.08738.

    Paper methodology (Sec 3.1–3.2):
    - The paper models the *Effective Receptive Field (ERF)* of each *feature point*
      (xn, yn) as a 2D Gaussian: mean (xn, yn), covariance diag(er_n^2, er_n^2) with
      er_n = effective receptive field radius (isotropic). So std = er_n.
    - The *GT box* (xg, yg, wg, hg) is modeled as a 2D Gaussian: mean (xg, yg),
      covariance diag(wg^2/4, hg^2/4), so std = (wg/2, hg/2).
    - Eq 5: W2^2(ne, ng) = ||(xn, yn, er_n, er_n) - (xg, yg, wg/2, hg/2)||_2^2.
      So the 4-vector is (mean_x, mean_y, std_x, std_y). For diagonal Gaussians,
      W2^2 = (Δμ)^2 + (Δσ)^2 in each dimension.
    - RFD = 1 / (1 + W2^2), in (0, 1]; higher = better match.

    Our adaptation for DETR/DINO (no explicit feature-point ERF):
    - We treat both *predicted box* and *GT box* as Gaussians: mean = (cx, cy),
      std = (w/2, h/2). Same GT modeling as the paper; pred box provides the first
      Gaussian's (cx, cy, w/2, h/2) instead of (feature location, er_n, er_n).
    - W2^2 = (cx1-cx2)^2 + (cy1-cy2)^2 + (w1/2-w2/2)^2 + (h1/2-h2/2)^2. Formula is
      identical to the paper's Eq 5 when both sides use (mean, mean, std, std).
    - Works well for small boxes where IoU/gIoU are often zero.

    Boxes in cxcywh format (normalized or absolute). Returns [N, M] similarity matrix.
    """
    # boxes1: (N, 4), boxes2: (M, 4)
    cx1, cy1, w1, h1 = boxes1.unbind(-1)
    cx2, cy2, w2, h2 = boxes2.unbind(-1)
    w1 = w1.clamp(min=eps)
    h1 = h1.clamp(min=eps)
    w2 = w2.clamp(min=eps)
    h2 = h2.clamp(min=eps)
    # (N,) and (M,) -> (N, 1) and (1, M) for broadcasting
    cx1 = cx1.unsqueeze(1)
    cy1 = cy1.unsqueeze(1)
    s1x = (w1 * 0.5).unsqueeze(1)
    s1y = (h1 * 0.5).unsqueeze(1)
    cx2 = cx2.unsqueeze(0)
    cy2 = cy2.unsqueeze(0)
    s2x = (w2 * 0.5).unsqueeze(0)
    s2y = (h2 * 0.5).unsqueeze(0)
    w2_sq = (cx1 - cx2).pow(2) + (cy1 - cy2).pow(2) + (s1x - s2x).pow(2) + (s1y - s2y).pow(2)
    rfd = 1.0 / (1.0 + w2_sq)
    return rfd


def generalized_box_iou_pairwise(boxes1, boxes2):
    """
    Generalized IoU from https://giou.stanford.edu/

    Input:
        - boxes1, boxes2: N,4
    Output:
        - giou: N, 4
    """
    # degenerate boxes gives inf / nan results
    # so do an early check
    assert (boxes1[:, 2:] >= boxes1[:, :2]).all()
    assert (boxes2[:, 2:] >= boxes2[:, :2]).all()
    assert boxes1.shape == boxes2.shape
    iou, union = box_iou_pairwise(boxes1, boxes2) # N, 4

    lt = torch.min(boxes1[:, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, 2:], boxes2[:, 2:])

    wh = (rb - lt).clamp(min=0)  # [N,2]
    area = wh[:, 0] * wh[:, 1]

    return iou - (area - union) / area

def masks_to_boxes(masks):
    """Compute the bounding boxes around the provided masks

    The masks should be in format [N, H, W] where N is the number of masks, (H, W) are the spatial dimensions.

    Returns a [N, 4] tensors, with the boxes in xyxy format
    """
    if masks.numel() == 0:
        return torch.zeros((0, 4), device=masks.device)

    h, w = masks.shape[-2:]

    y = torch.arange(0, h, dtype=torch.float)
    x = torch.arange(0, w, dtype=torch.float)
    y, x = torch.meshgrid(y, x)

    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]

    return torch.stack([x_min, y_min, x_max, y_max], 1)

if __name__ == '__main__':
    x = torch.rand(5, 4)
    y = torch.rand(3, 4)
    iou, union = box_iou(x, y)
    import ipdb; ipdb.set_trace()