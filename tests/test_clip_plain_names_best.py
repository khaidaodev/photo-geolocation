"""
Tests for clip_plain_names_best.py, using made-up rows instead of the real saved CLIP features or
a trained classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_plain_names_best
from odd_names_best import is_odd_name


def test_no_plain_name_has_a_comma_or_bracket():
    assert not any(is_odd_name(name) for name in clip_plain_names_best.PLAIN_NAMES.values())


def test_ten_countries_get_a_plain_name():
    assert len(clip_plain_names_best.PLAIN_NAMES) == 10


def test_only_renamed_countries_are_kept_with_their_counts():
    rows = [(0, 50, 0.2, 0.4, 10), (1, 50, 0.5, 0.5, 0), (2, 50, 0.6, 0.58, -1)]
    codes = ["VG", "JP", "VI"]
    kept = clip_plain_names_best.changed_countries(rows, codes, {"VG": "x", "VI": "y"})
    assert kept == [("VG", 10, 20, 10), ("VI", 30, 29, -1)]
