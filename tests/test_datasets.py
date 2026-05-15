"""Tests for :mod:`avseg.datasets`."""

from __future__ import annotations

import pytest
import numpy as np
from PIL import Image
from pathlib import Path

from avseg.datasets import infer_acdc_condition, pair_images_and_labels

def _touch_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(path)

def test_pairs_match_by_stem(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    lab_dir = tmp_path / "labs"
    for stem in ("frankfurt_000000_000019", "frankfurt_000000_000020"):
        _touch_png(img_dir / f"{stem}_leftImg8bit.png")
        _touch_png(lab_dir / f"{stem}_gtFine_labelTrainIds.png")
    pairs = pair_images_and_labels(
        str(img_dir / "*_leftImg8bit.png"),
        str(lab_dir / "*_gtFine_labelTrainIds.png"))
    assert len(pairs) == 2
    for p in pairs:
        assert Path(p.image).exists()
        assert Path(p.label).exists()

def test_pairs_raise_on_missing_label(tmp_path: Path) -> None:
    img_dir = tmp_path / "imgs"
    lab_dir = tmp_path / "labs"
    _touch_png(img_dir / "a_leftImg8bit.png")
    _touch_png(img_dir / "b_leftImg8bit.png")
    _touch_png(lab_dir / "a_gtFine_labelTrainIds.png")  # 'b' missing
    with pytest.raises(FileNotFoundError, match="Missing labels"):
        pair_images_and_labels(
            str(img_dir / "*_leftImg8bit.png"),
            str(lab_dir / "*_gtFine_labelTrainIds.png"))

def test_pairs_raise_on_empty_glob(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No images matched"):
        pair_images_and_labels(str(tmp_path / "nothing*.png"), str(tmp_path / "*.png"))

@pytest.mark.parametrize(
    "path,expected",
    [("/data/acdc/rgb_anon/fog/val/GOPR0476/abc_rgb_anon.png", "fog"),
    ("/data/acdc/rgb_anon/night/val/x/y_rgb_anon.png", "night"),
    ("/data/acdc/rgb_anon/rain/val/x/y_rgb_anon.png", "rain"),
    ("/data/acdc/rgb_anon/snow/val/x/y_rgb_anon.png", "snow"),
    ("/data/cityscapes/leftImg8bit/val/frankfurt/x.png", None),
    # Windows-style separators
    ("C:\\data\\acdc\\rgb_anon\\fog\\val\\x\\y.png", "fog")])
def test_infer_acdc_condition(path: str, expected: str | None) -> None:
    assert infer_acdc_condition(path) == expected
