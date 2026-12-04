"""
Tests for clip_weight_plain_names_best.py, using made-up scores instead of the real saved CLIP
features or a trained classifier.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_weight_plain_names_best


def test_counts_photos_whose_highest_score_is_the_true_country():
    scores = np.array([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    assert clip_weight_plain_names_best.top1_photos(scores, [1, 0, 0]) == 2


def test_best_weight_is_the_one_with_most_photos_right():
    counts = [(0.0, 10), (0.1, 14), (0.2, 12)]
    assert clip_weight_plain_names_best.best_weight(counts) == 0.1


def test_a_tie_goes_to_the_smaller_weight():
    counts = [(0.0, 10), (0.1, 14), (0.2, 14)]
    assert clip_weight_plain_names_best.best_weight(counts) == 0.1
