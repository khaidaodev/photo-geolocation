"""
Checks this machine is ready to run the scripts here. It tries to import each package the scripts
need, says whether torch can see a GPU (every script here runs on the CPU anyway), and checks that
the photos and the saved CLIP photo numbers are where the scripts look for them. It only reads,
nothing is downloaded or changed. On a fresh clone the photos and saved numbers will be missing
until data_loading.py and the probe scripts have been run.

Run it with:
    python3 src/check_setup.py
"""

import importlib
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COUNTRY211_DIR = ROOT / "data" / "raw" / "country211"
SPLITS = ("train", "valid", "test")
PACKAGES = ("torch", "torchvision", "open_clip", "sklearn", "numpy", "pycountry")
FEATURE_FOLDERS = ("clip_features_vit_l14", "clip_features_vit_l14_dfn2b")
N_COUNTRIES = 211


def try_imports(names, importer=importlib.import_module):
    """Gives back {name: version} for every package that imports, and None for any that don't."""
    found = {}
    for name in names:
        try:
            module = importer(name)
            found[name] = getattr(module, "__version__", "unknown version")
        except ImportError:
            found[name] = None
    return found


def country_folder_counts(root, splits=SPLITS):
    """How many country folders each split has under root. A missing split counts as 0."""
    counts = {}
    for split in splits:
        folder = Path(root) / split
        counts[split] = sum(1 for p in folder.iterdir() if p.is_dir()) if folder.is_dir() else 0
    return counts


def saved_feature_files(results_dir, folders=FEATURE_FOLDERS, n_countries=N_COUNTRIES, splits=SPLITS):
    """Gives back (files found, files expected) for the saved photo numbers the best setup reads."""
    expected = [Path(results_dir) / f / f"{n_countries}_countries" / f"{s}.npz" for f in folders for s in splits]
    return sum(1 for p in expected if p.is_file()), len(expected)


def gpu_name(torch_module):
    """'CUDA', 'MPS' (an Apple GPU) or None, for whichever GPU torch can see."""
    if torch_module.cuda.is_available():
        return "CUDA"
    mps = getattr(torch_module.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "MPS"
    return None


if __name__ == "__main__":
    print(f"Python {platform.python_version()}")
    packages = try_imports(PACKAGES)
    for name, version in packages.items():
        print(f"  {name}: {version if version else 'NOT INSTALLED'}")
    working = sum(1 for v in packages.values() if v)

    gpu = None
    if packages["torch"]:
        import torch
        gpu = gpu_name(torch)
        print(f"GPU torch can see: {gpu or 'none'} (the scripts here run on the CPU either way)")

    counts = country_folder_counts(COUNTRY211_DIR)
    for split, n in counts.items():
        print(f"  {split}: {n} country folders")
    found, expected = saved_feature_files(ROOT / "results")
    print(f"Saved photo numbers for the best setup: {found} of {expected} files")

    print(f"SUMMARY packages={working}/{len(PACKAGES)} "
          f"folders={','.join(str(counts[s]) for s in SPLITS)} features={found}/{expected} gpu={gpu or 'none'}")
    sys.exit(0 if working == len(PACKAGES) else 1)
