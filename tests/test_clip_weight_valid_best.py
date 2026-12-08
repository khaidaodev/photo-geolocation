"""
Tests for clip_weight_valid_best.py, using made-up right and wrong photos instead of the real saved
CLIP features or a trained classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_weight_valid_best


def test_counts_photos_right_with_each_weight_and_the_difference():
    low = [True, True, False, False, True]
    high = [True, True, True, True, True]
    assert clip_weight_valid_best.photos_right(low, high) == (3, 5, 2)


def test_a_loss_for_the_high_weight_is_negative():
    assert clip_weight_valid_best.photos_right([True, True], [True, False]) == (2, 1, -1)


def test_uses_the_same_two_weights_as_the_test_check():
    assert (clip_weight_valid_best.LOW_WEIGHT, clip_weight_valid_best.HIGH_WEIGHT) == (0.2, 0.3)
