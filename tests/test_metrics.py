"""Tests for :mod:`avseg.metrics`."""

from __future__ import annotations

import math
import pytest
import numpy as np
from avseg.metrics import SegmentationMetrics
from avseg.labels import CITYSCAPES_CLASSES, IGNORE_INDEX, NUM_CLASSES

def test_perfect_prediction_yields_unit_iou() -> None:
    target = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    metric = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    metric.update(target.copy(), target)
    result = metric.compute(CITYSCAPES_CLASSES)
    # Classes 0..3 should have IoU 1.0; classes 4..18 are absent → NaN.
    assert all(math.isclose(result.per_class_iou[c], 1.0) for c in CITYSCAPES_CLASSES[:4])
    assert all(result.per_class_iou[c] is None for c in CITYSCAPES_CLASSES[4:])
    assert math.isclose(result.mIoU, 1.0)
    assert math.isclose(result.fwIoU, 1.0)
    assert math.isclose(result.pixel_accuracy, 1.0)

def test_ignore_index_pixels_are_excluded() -> None:
    target = np.array([[0, IGNORE_INDEX], [IGNORE_INDEX, 1]], dtype=np.uint8)
    pred = np.array([[0, 7], [9, 1]], dtype=np.uint8)  # wrong values where ignored
    metric = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    metric.update(pred, target)
    result = metric.compute(CITYSCAPES_CLASSES)
    assert math.isclose(result.per_class_iou["road"], 1.0)
    assert math.isclose(result.per_class_iou["sidewalk"], 1.0)
    assert math.isclose(result.pixel_accuracy, 1.0)
    assert int(metric.confusion.sum()) == 2  # only the 2 non-ignored pixels

def test_partial_overlap_iou_is_correct() -> None:
    # Class 0 region: 4 pixels GT, 2 predicted as class 0, 2 predicted as class 1.
    # Class 1 region: 4 pixels GT, all predicted as class 1.
    target = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.uint8)
    pred = np.array([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=np.uint8)
    metric = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    metric.update(pred, target)
    result = metric.compute(CITYSCAPES_CLASSES)
    # Class 0: TP=2, FN=2, FP=0 → IoU = 2/(2+2+0) = 0.5
    # Class 1: TP=4, FN=0, FP=2 → IoU = 4/(4+0+2) = 0.667
    assert math.isclose(result.per_class_iou["road"], 0.5)
    assert math.isclose(result.per_class_iou["sidewalk"], 4 / 6, rel_tol=1e-9)
    assert math.isclose(result.pixel_accuracy, 6 / 8)

def test_shape_mismatch_raises() -> None:
    metric = SegmentationMetrics()
    with pytest.raises(ValueError, match="shape mismatch"):
        metric.update(np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 5), dtype=np.uint8))

def test_merge_is_additive() -> None:
    target = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    a = SegmentationMetrics()
    a.update(target, target)
    b = SegmentationMetrics()
    b.update(target, target)
    merged = a.merge(b)
    assert int(merged.confusion.sum()) == 2 * target.size

def test_class_name_count_must_match() -> None:
    metric = SegmentationMetrics(num_classes=3)
    metric.update(np.zeros((2, 2), dtype=np.uint8), np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="class names"):
        metric.compute(CITYSCAPES_CLASSES)
