"""
Tests for odd_names_best.py, using made-up names instead of the real country list or any saved
CLIP features.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import odd_names_best


def test_a_name_with_a_comma_is_odd():
    assert odd_names_best.is_odd_name("Virgin Islands, British")


def test_a_name_with_a_bracket_is_odd():
    assert odd_names_best.is_odd_name("Cocos (Keeling) Islands")


def test_a_plain_name_is_not_odd():
    assert not odd_names_best.is_odd_name("Japan")
