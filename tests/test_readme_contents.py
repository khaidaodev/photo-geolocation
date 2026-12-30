"""
Checks that the contents list at the top of the README matches the README's main headings, in the
same order, with links that point at them.
"""

import re
from pathlib import Path

README = Path(__file__).resolve().parent.parent / "README.md"


def headings(text):
    """The '## ' headings, in order, skipping anything inside ``` code blocks."""
    found, in_code = [], False
    for line in text.splitlines():
        if line.startswith("```"):
            in_code = not in_code
        elif not in_code and line.startswith("## "):
            found.append(line[3:].strip())
    return found


def anchor(heading):
    """The link GitHub makes for a heading: lower case, punctuation dropped, spaces to hyphens."""
    kept = re.sub(r"[^\w\- ]", "", heading.lower())
    return "#" + kept.replace(" ", "-")


def contents_entries(text):
    """(title, link) pairs from the '- [title](#link)' lines before the first '## ' heading."""
    top = text.split("\n## ", 1)[0]
    return re.findall(r"^- \[(.+?)\]\((#[^)]+)\)$", top, flags=re.MULTILINE)


def test_anchor_drops_apostrophes_and_joins_words_with_hyphens():
    assert anchor("Where it's at right now") == "#where-its-at-right-now"
    assert anchor("How good is it, really?") == "#how-good-is-it-really"


def test_headings_skip_code_blocks():
    text = "## One\n```\n## not a heading\n```\n## Two\n"
    assert headings(text) == ["One", "Two"]


def test_contents_list_matches_the_headings():
    text = README.read_text()
    titles = headings(text)
    assert contents_entries(text) == [(t, anchor(t)) for t in titles]
