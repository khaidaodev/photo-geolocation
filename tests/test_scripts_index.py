"""
Checks that docs/scripts.md lists every script in src/, and nothing that isn't there, so the list
can't quietly go out of date when a script is added or removed.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = ROOT / "docs" / "scripts.md"


def listed_scripts(text):
    """The script names in the index, from lines like '- `name.py`: what it does'."""
    return re.findall(r"^- `([\w.]+\.py)`:", text, flags=re.MULTILINE)


def test_listed_scripts_reads_only_the_list_lines():
    text = "# Title\n\n- `a.py`: does a\n- `b.py`: does b\nNot `c.py` in a sentence.\n"
    assert listed_scripts(text) == ["a.py", "b.py"]


def test_every_script_is_listed_once_and_nothing_extra():
    listed = listed_scripts(INDEX.read_text())
    on_disk = sorted(p.name for p in (ROOT / "src").glob("*.py"))
    assert len(listed) == len(set(listed))
    assert sorted(listed) == on_disk
