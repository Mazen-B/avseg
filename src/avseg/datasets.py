"""Dataset path pairing and ACDC condition inference.

The evaluation pipeline only needs two things from each dataset:
matched ``(image_path, label_path)`` pairs and, for ACDC, the weather
condition associated with each image. Both are derived from filename
conventions, which makes them robust to dataset version differences
that don't change layout (e.g. compression, mirror sources).
"""

from __future__ import annotations

from glob import glob
from pathlib import Path
from dataclasses import dataclass
from typing import Final, Literal

_STEM_SUFFIXES: Final[tuple[str, ...]] = (
    "_leftImg8bit.png",
    "_gtFine_labelTrainIds.png",
    "_rgb_anon.png",
    "_gt_labelTrainIds.png",
    ".jpg",
    ".png")

_ACDC_CONDITIONS: Final[tuple[str, ...]] = ("fog", "night", "rain", "snow")
AcdcCondition = Literal["fog", "night", "rain", "snow"]

@dataclass(frozen=True)
class DatasetPair:
    """One image / ground-truth pair."""
    image: str
    label: str

def _stem_key(path: str) -> str:
    name = Path(path).name
    for suffix in _STEM_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return Path(name).stem

def pair_images_and_labels(image_glob: str, label_glob: str) -> list[DatasetPair]:
    """Return image/label pairs whose stems match.

    Raises
    ------
    FileNotFoundError
        If either glob matches nothing, or if any image lacks a matching label.
    """
    images = sorted(glob(image_glob, recursive=True))
    labels = sorted(glob(label_glob, recursive=True))
    if not images:
        raise FileNotFoundError(f"No images matched: {image_glob}")
    if not labels:
        raise FileNotFoundError(f"No labels matched: {label_glob}")

    label_by_key = {_stem_key(p): p for p in labels}
    pairs: list[DatasetPair] = []
    missing: list[str] = []
    for img in images:
        lab = label_by_key.get(_stem_key(img))
        if lab is None:
            missing.append(img)
        else:
            pairs.append(DatasetPair(image=img, label=lab))
    if missing:
        preview = "\n  ".join(missing[:5])
        raise FileNotFoundError(
            f"Missing labels for {len(missing)} images. First examples:\n  {preview}")
    return pairs

def infer_acdc_condition(path: str) -> AcdcCondition | None:
    """Infer the ACDC weather condition from a path, or ``None`` if not present.

    Matches on path *components* rather than substrings to avoid spurious
    hits inside unrelated parts of the path.
    """
    parts = {p.lower() for p in Path(path).parts}
    for condition in _ACDC_CONDITIONS:
        if condition in parts:
            return condition  # type: ignore[return-value]
    # Fallback for absolute paths on Windows where parts may include drive letters
    lower = path.replace("\\", "/").lower()
    for condition in _ACDC_CONDITIONS:
        if f"/{condition}/" in lower:
            return condition  # type: ignore[return-value]
    return None
