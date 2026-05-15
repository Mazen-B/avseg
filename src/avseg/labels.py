"""Label definitions and dataset-specific id remapping.

All evaluation in this project happens in the 19-class Cityscapes
``trainId`` label space. This module centralises the class list, the
ignore index, and the conservative remapping used when raw BDD100K
masks are provided instead of pre-encoded ``trainId`` masks.
"""
from __future__ import annotations

import numpy as np
from typing import Final
from collections.abc import Mapping

#: Class names in the canonical 19-class Cityscapes ``trainId`` order.
CITYSCAPES_CLASSES: Final[tuple[str, ...]] = (
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle")

#: Pixel value that marks "void" / "do not evaluate".
IGNORE_INDEX: Final[int] = 255

#: Number of evaluation classes (excludes the ignore index).
NUM_CLASSES: Final[int] = len(CITYSCAPES_CLASSES)

#: Subset of classes considered safety-critical for autonomous driving.
#:
#: Used by the report-asset generator to pivot a focused per-class IoU
#: table; not used at evaluation time (every class is always evaluated).
SAFETY_CLASSES: Final[tuple[str, ...]] = (
    "traffic light",
    "traffic sign",
    "person",
    "rider",
    "bicycle",
    "motorcycle",
    "car")

# BDD100K's official label.py exposes labels whose ``trainId`` field is
# already aligned with Cityscapes. Some redistribution pipelines export
# masks already encoded as trainIds (values 0..18 plus 255). Other
# pipelines emit raw class ids in the same 0..18 range. In both cases an
# identity-on-the-trainId-range mapping is correct; values outside the
# range must be collapsed to ``IGNORE_INDEX``.
_BDD_RAW_ID_TO_TRAIN_ID: Final[Mapping[int, int]] = {i: i for i in range(NUM_CLASSES)}

def remap_bdd_mask(mask: np.ndarray) -> np.ndarray:
    """Map a BDD100K mask to the 19-class Cityscapes ``trainId`` space.
    Values inside the trainId range pass through; the explicit ignore
    value is preserved; any other value is collapsed to ``IGNORE_INDEX``
    so that confusion-matrix accumulation stays well-defined.
    """
    out = np.full(mask.shape, IGNORE_INDEX, dtype=np.uint8)
    for raw_id, train_id in _BDD_RAW_ID_TO_TRAIN_ID.items():
        out[mask == raw_id] = train_id
    out[mask == IGNORE_INDEX] = IGNORE_INDEX
    return out

def validate_train_id_mask(mask: np.ndarray) -> None:
    """Raise ``ValueError`` if ``mask`` contains pixels outside the trainId space."""
    unique = np.unique(mask)
    invalid = [int(v) for v in unique if not (0 <= int(v) < NUM_CLASSES or int(v) == IGNORE_INDEX)]
    if invalid:
        raise ValueError(f"Mask contains invalid trainIds: {invalid[:20]}")
