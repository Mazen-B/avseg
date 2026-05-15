"""Segmentation metrics for Cityscapes-style ``trainId`` masks.

The accumulator stores a per-class confusion matrix and computes
intersection-over-union, frequency-weighted IoU, and pixel accuracy in
a single pass. All operations ignore pixels equal to ``ignore_index``
and are robust to classes that do not appear in a given split (their
IoU is reported as ``NaN`` and excluded from the mean).
"""

from __future__ import annotations

import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass, field

@dataclass
class MetricsResult:
    """Plain container for computed metrics, easy to serialise as JSON."""

    mIoU: float  # noqa: N815 - standard ML terminology
    fwIoU: float  # noqa: N815 - standard ML terminology
    pixel_accuracy: float
    per_class_iou: dict[str, float | None]
    pixel_frequency: dict[str, float]

    def to_json_dict(self) -> dict[str, object]:
        return {"mIoU": self.mIoU,
            "fwIoU": self.fwIoU,
            "pixel_accuracy": self.pixel_accuracy,
            "per_class_iou": self.per_class_iou,
            "pixel_frequency": self.pixel_frequency}

@dataclass
class SegmentationMetrics:
    """Streaming confusion-matrix accumulator for semantic segmentation."""
    num_classes: int = 19
    ignore_index: int = 255
    confusion: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.confusion = np.zeros((self.num_classes, self.num_classes), dtype=np.int64)

    def update(self, pred: np.ndarray, target: np.ndarray) -> None:
        """Accumulate one (prediction, ground-truth) pair into the matrix."""
        if pred.shape != target.shape:
            raise ValueError(
                f"Prediction and target shape mismatch: {pred.shape} vs {target.shape}")
        mask = target != self.ignore_index
        pred_flat = pred[mask].astype(np.int64, copy=False)
        target_flat = target[mask].astype(np.int64, copy=False)
        valid = ((target_flat >= 0)
            & (target_flat < self.num_classes)
            & (pred_flat >= 0)
            & (pred_flat < self.num_classes))
        target_flat = target_flat[valid]
        pred_flat = pred_flat[valid]
        idx = self.num_classes * target_flat + pred_flat
        bincount = np.bincount(idx, minlength=self.num_classes ** 2)
        self.confusion += bincount.reshape(self.num_classes, self.num_classes)

    def compute(self, class_names: Sequence[str]) -> MetricsResult:
        """Return mIoU, fwIoU, pixel accuracy, and per-class breakdowns."""
        if len(class_names) != self.num_classes:
            raise ValueError(
                f"Got {len(class_names)} class names but accumulator has "
                f"{self.num_classes} classes.")
        tp = np.diag(self.confusion).astype(np.float64)
        fp = self.confusion.sum(axis=0) - tp
        fn = self.confusion.sum(axis=1) - tp
        denom = tp + fp + fn
        with np.errstate(invalid="ignore"):
            iou = np.divide(tp, denom, out=np.full_like(tp, np.nan), where=denom > 0)
        miou = float(np.nanmean(iou)) if np.any(~np.isnan(iou)) else float("nan")

        freq = self.confusion.sum(axis=1).astype(np.float64)
        total = float(freq.sum())
        if total > 0:
            pixel_freq = freq / total
            iou_for_fw = np.where(np.isnan(iou), 0.0, iou)
            fwiou = float((pixel_freq * iou_for_fw).sum())
            pixel_acc = float(tp.sum() / total)
        else:
            pixel_freq = np.zeros_like(freq)
            fwiou = float("nan")
            pixel_acc = float("nan")

        return MetricsResult(
            mIoU=miou,
            fwIoU=fwiou,
            pixel_accuracy=pixel_acc,
            per_class_iou={name: (None if np.isnan(v) else float(v))
                for name, v in zip(class_names, iou, strict=True)},
            pixel_frequency={
                name: float(v) for name, v in zip(class_names, pixel_freq, strict=True)})

    def merge(self, other: SegmentationMetrics) -> SegmentationMetrics:
        """Return a new accumulator equal to ``self + other``."""
        if (self.num_classes, self.ignore_index) != (other.num_classes, other.ignore_index):
            raise ValueError("Cannot merge accumulators with different configurations.")
        merged = SegmentationMetrics(self.num_classes, self.ignore_index)
        merged.confusion = self.confusion + other.confusion
        return merged
