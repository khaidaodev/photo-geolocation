"""
Tests for clip_names_and_weight_test_best.py, using made-up ranks instead of the real saved CLIP
features or a trained classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_names_and_weight_test_best


def test_summary_line_counts_photos_at_each_cutoff():
    line = clip_names_and_weight_test_best.summary_line("old names, weight 0.2", [1, 2, 3, 6, 1], 5)
    assert line == "  old names, weight 0.2 - top 1: 2 (40.0%), top 3: 4 (80.0%), top 5: 4 (80.0%)"


def test_tries_the_two_weights_from_the_earlier_checks():
    assert clip_names_and_weight_test_best.WEIGHTS_TO_TRY == [0.2, 0.3]


def test_uses_the_same_percentage_format_as_the_final_check():
    assert clip_names_and_weight_test_best.as_percent(9189, 21100) == "43.5%"
