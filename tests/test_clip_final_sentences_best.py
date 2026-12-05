"""
Tests for clip_final_sentences_best.py, using made-up counts instead of the real saved CLIP
features or a trained classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_final_sentences_best


def test_percent_has_one_decimal():
    assert clip_final_sentences_best.as_percent(9189, 21100) == "43.5%"


def test_all_photos_right_is_one_hundred_percent():
    assert clip_final_sentences_best.as_percent(50, 50) == "100.0%"


def test_the_plain_names_weight_is_the_one_picked_on_valid():
    assert clip_final_sentences_best.PLAIN_WEIGHT == 0.3
