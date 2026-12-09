"""
Tests for check_requirements.py, using made-up requirement lines and version numbers instead of
the real requirements.txt or the installed packages.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import check_requirements


def test_exact_pins_are_read_and_comments_and_blanks_skipped():
    pins, unpinned = check_requirements.read_pins(["numpy==2.1.0", "", "# a note", "torch==2.5.1"])
    assert pins == {"numpy": "2.1.0", "torch": "2.5.1"}
    assert unpinned == []


def test_a_line_without_an_exact_pin_is_reported():
    pins, unpinned = check_requirements.read_pins(["numpy>=2.0", "pytest==8.0.0"])
    assert pins == {"pytest": "8.0.0"}
    assert unpinned == ["numpy>=2.0"]


def test_compare_lists_only_the_packages_that_differ():
    pins = {"numpy": "2.1.0", "torch": "2.5.1", "pytest": "8.0.0"}
    installed = {"numpy": "2.1.0", "torch": "2.4.0", "pytest": None}
    assert check_requirements.compare(pins, installed) == [("torch", "2.5.1", "2.4.0"), ("pytest", "8.0.0", None)]


def test_matching_versions_give_no_differences():
    assert check_requirements.compare({"numpy": "2.1.0"}, {"numpy": "2.1.0"}) == []
