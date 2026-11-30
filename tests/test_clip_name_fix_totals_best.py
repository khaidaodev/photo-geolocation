"""
Tests for clip_name_fix_totals_best.py, using made-up ranks instead of the real saved CLIP
features or a trained classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_name_fix_totals_best


def test_counts_photos_at_or_above_the_cutoff():
    assert clip_name_fix_totals_best.photos_within([1, 2, 3, 6, 1], 3) == 4


def test_cutoff_of_one_counts_first_guesses_only():
    assert clip_name_fix_totals_best.photos_within([1, 2, 3, 6, 1], 1) == 2


def test_no_photos_gives_zero():
    assert clip_name_fix_totals_best.photos_within([], 5) == 0
