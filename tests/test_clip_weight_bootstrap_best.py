"""
Tests for clip_weight_bootstrap_best.py, using made-up right and wrong photos instead of the real
saved CLIP features or a trained classifier.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_weight_bootstrap_best


def test_correct_at_marks_photos_at_or_above_the_rank():
    assert clip_weight_bootstrap_best.correct_at([1, 2, 3, 6], 3).tolist() == [True, True, True, False]


def test_a_weight_that_is_always_better_gives_a_gap_of_one_hundred_points():
    never = np.zeros(10, dtype=bool)
    always = np.ones(10, dtype=bool)
    assert clip_weight_bootstrap_best.gap_summary(never, always, 50) == (100.0, 100.0, 1.0)


def test_two_identical_weights_give_no_gap():
    same = np.array([True, False, True, True, False, True, False, True, True, False])
    assert clip_weight_bootstrap_best.gap_summary(same, same, 50) == (0.0, 0.0, 0.0)
