"""Cross-dataset semantic segmentation evaluation for autonomous driving.

This package supports a Master's research essay on data-centric computer
vision: evaluating Cityscapes-pretrained semantic segmentation models on
out-of-distribution driving datasets (ACDC, KITTI) under the unified
19-class Cityscapes ``trainId`` label space.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .labels import (
    CITYSCAPES_CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    remap_bdd_mask,
    validate_train_id_mask)
from .metrics import SegmentationMetrics

__all__ = [
    "CITYSCAPES_CLASSES",
    "IGNORE_INDEX",
    "NUM_CLASSES",
    "SegmentationMetrics",
    "__version__",
    "remap_bdd_mask",
    "validate_train_id_mask"]
