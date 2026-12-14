"""
Checks that the GitHub test workflow installs the same torch and torchvision versions that
requirements.txt pins, so the tests on GitHub run against the versions used here.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "tests.yml"
REQUIREMENTS = ROOT / "requirements.txt"


def pinned(text, package):
    """The version pinned for package in text, from a 'package==version' pair, or None."""
    match = re.search(rf"(?<![\w-]){re.escape(package)}==([^\s]+)", text)
    return match.group(1) if match else None


def test_pinned_finds_the_exact_package_only():
    text = "torch==2.14.0 torchvision==0.29.0"
    assert pinned(text, "torch") == "2.14.0"
    assert pinned(text, "torchvision") == "0.29.0"
    assert pinned(text, "numpy") is None


def test_workflow_torch_versions_match_requirements():
    workflow, requirements = WORKFLOW.read_text(), REQUIREMENTS.read_text()
    for package in ("torch", "torchvision"):
        assert pinned(workflow, package) is not None
        assert pinned(workflow, package) == pinned(requirements, package)


def test_workflow_runs_the_whole_test_folder():
    assert "python -m pytest tests/" in WORKFLOW.read_text()
