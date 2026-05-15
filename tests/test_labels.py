"""Tests for :mod:`avseg.labels`."""

from __future__ import annotations

import pytest
import numpy as np
from avseg.labels import (
    CITYSCAPES_CLASSES,
    IGNORE_INDEX,
    NUM_CLASSES,
    remap_bdd_mask,
    validate_train_id_mask)

def test_class_count_consistent() -> None:
    assert len(CITYSCAPES_CLASSES) == NUM_CLASSES == 19

def test_remap_passes_through_train_ids() -> None:
    mask = np.array([[0, 5, 18], [255, 12, 7]], dtype=np.uint8)
    out = remap_bdd_mask(mask)
    np.testing.assert_array_equal(out, mask)

def test_remap_collapses_unknown_values_to_ignore() -> None:
    mask = np.array([[0, 99, 200], [42, 18, 255]], dtype=np.int32)
    out = remap_bdd_mask(mask)
    expected = np.array([[0, 255, 255], [255, 18, 255]], dtype=np.uint8)
    np.testing.assert_array_equal(out, expected)

def test_validate_accepts_valid_mask() -> None:
    mask = np.array([[0, 18, 255], [3, 9, 7]], dtype=np.uint8)
    validate_train_id_mask(mask)  # should not raise

def test_validate_rejects_invalid_mask() -> None:
    bad = np.array([[0, 33, 255]], dtype=np.uint8)
    with pytest.raises(ValueError, match="invalid trainIds"):
        validate_train_id_mask(bad)

def test_ignore_index_value() -> None:
    assert IGNORE_INDEX == 255
