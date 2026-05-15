"""Image and mask I/O helpers."""

from __future__ import annotations

import numpy as np
from PIL import Image
from .labels import remap_bdd_mask, validate_train_id_mask

def load_mask(path: str, *, remap_bdd: bool = False) -> np.ndarray:
    """Load a label PNG and validate it lies in the trainId space."""
    mask = np.array(Image.open(path))
    if remap_bdd:
        mask = remap_bdd_mask(mask)
    validate_train_id_mask(mask)
    return mask.astype(np.uint8, copy=False)

def resize_pred_to_target(pred: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    """Nearest-neighbour resize of a prediction to match the GT shape.

    ``target_shape`` follows numpy convention ``(H, W)``.
    """
    if pred.shape == target_shape:
        return pred.astype(np.uint8, copy=False)
    height, width = target_shape
    resized = Image.fromarray(pred.astype(np.uint8)).resize(
        (width, height), resample=Image.NEAREST)
    return np.array(resized, dtype=np.uint8)
