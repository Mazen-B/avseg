"""Thin wrapper around the MMSegmentation inference API.

Isolating MMSegmentation behind a small interface keeps the rest of
the package importable without ``mmcv`` / ``mmengine`` /
``mmsegmentation`` installed (so unit tests run in any environment),
and makes it straightforward to swap in a different backend later.
"""
from __future__ import annotations

import numpy as np
from typing import Any, Protocol

class _SegmentationModel(Protocol):
    """Protocol satisfied by an initialised MMSegmentation model."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:  # pragma: no cover - protocol
        ...

def init_segmentation_model(config: str, checkpoint: str, device: str = "cuda:0") -> Any:
    """Load a model checkpoint via ``mmseg.apis.init_model``.

    Imported lazily so importing :mod:`avseg` does not require MMSegmentation.
    """
    try:
        from mmseg.apis import init_model
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "MMSegmentation is required for inference. Install mmengine, mmcv "
            "and mmsegmentation following the official guide; see README."
        ) from exc
    return init_model(config, checkpoint, device=device)

def predict_mask(model: Any, image_path: str) -> np.ndarray:
    """Run inference on one image and return the predicted ``trainId`` mask."""
    try:
        from mmseg.apis import inference_model
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise RuntimeError("MMSegmentation is required for inference.") from exc
    result = inference_model(model, image_path)
    return _extract_pred(result)

def _extract_pred(result: Any) -> np.ndarray:
    """Normalise MMSegmentation 1.x and legacy result formats to a 2-D ``uint8`` array."""
    if hasattr(result, "pred_sem_seg"):
        data = result.pred_sem_seg.data
        if hasattr(data, "cpu"):
            data = data.cpu().numpy()
        return np.squeeze(np.asarray(data)).astype(np.uint8)
    if isinstance(result, tuple):
        result = result[0]
    return np.squeeze(np.asarray(result)).astype(np.uint8)
