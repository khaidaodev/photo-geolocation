"""
Tests for clip_plain_names_test_best.py. The script only reuses the names and the counting from
clip_plain_names_best.py, so these check that it points at the same ten names, without loading
any saved CLIP features or training a classifier.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_plain_names_best
import clip_plain_names_test_best


def test_uses_the_same_names_as_the_valid_check():
    assert clip_plain_names_test_best.PLAIN_NAMES is clip_plain_names_best.PLAIN_NAMES


def test_still_ten_names():
    assert len(clip_plain_names_test_best.PLAIN_NAMES) == 10


def test_uses_the_same_counting_as_the_valid_check():
    assert clip_plain_names_test_best.changed_countries is clip_plain_names_best.changed_countries
