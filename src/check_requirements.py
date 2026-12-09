"""
Checks that requirements.txt pins every package to one exact version, and that the packages
installed on this machine match those pins. Anything that is not pinned, not installed or on a
different version gets listed. It only reads, nothing is installed or changed.

Run it with:
    python3 src/check_requirements.py
"""

import sys
from importlib import metadata
from pathlib import Path

REQUIREMENTS = Path(__file__).resolve().parent.parent / "requirements.txt"


def read_pins(lines):
    """Turns lines like 'numpy==2.1.0' into {'numpy': '2.1.0'}. Blank lines and comments are
    skipped. Any other line is returned in a second list, because it is not an exact pin."""
    pins, unpinned = {}, []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, version = line.split("==", 1)
            pins[name.strip()] = version.strip()
        else:
            unpinned.append(line)
    return pins, unpinned


def compare(pins, installed):
    """installed maps each package name to its version, or None if it is not installed. Gives back
    (name, pinned version, installed version) for every package that differs."""
    return [(name, pinned, installed.get(name)) for name, pinned in pins.items() if installed.get(name) != pinned]


def installed_versions(names):
    """The installed version of each package, or None when it is not installed."""
    found = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    return found


if __name__ == "__main__":
    pins, unpinned = read_pins(REQUIREMENTS.read_text().splitlines())
    print(f"Python {sys.version.split()[0]}")
    print(f"{len(pins)} packages pinned in requirements.txt")
    for line in unpinned:
        print(f"  Not pinned to an exact version: {line}")
    differences = compare(pins, installed_versions(pins))
    for name, pinned, have in differences:
        print(f"  {name}: pinned {pinned}, installed {have}")
    if not unpinned and not differences:
        print("  Every installed package matches its pin")
    sys.exit(1 if unpinned or differences else 0)
