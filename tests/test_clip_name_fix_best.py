"""
Tests for clip_name_fix_best.py, using a made-up name lookup instead of the real one.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import clip_name_fix_best

NAMES = {"GB": "United Kingdom", "XK": "XK"}


def test_a_fix_replaces_the_name():
    result = clip_name_fix_best.prompts_with_fixes(["GB", "XK"], {"XK": "Kosovo"}, NAMES.get)
    assert result == ["a photo taken in United Kingdom", "a photo taken in Kosovo"]


def test_codes_without_a_fix_keep_their_name():
    result = clip_name_fix_best.prompts_with_fixes(["GB"], {"XK": "Kosovo"}, NAMES.get)
    assert result == ["a photo taken in United Kingdom"]


def test_order_matches_the_codes():
    result = clip_name_fix_best.prompts_with_fixes(["XK", "GB"], {}, NAMES.get)
    assert result[0].endswith("XK") and result[1].endswith("United Kingdom")
