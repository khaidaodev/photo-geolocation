"""
Tests for check_setup.py, using made-up folders and fake packages instead of the real dataset or
the installed packages.
"""

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import check_setup


def test_packages_that_import_get_a_version_and_missing_ones_get_none():
    def fake_import(name):
        if name == "missing":
            raise ImportError(name)
        return SimpleNamespace(__version__="1.2.3")
    assert check_setup.try_imports(["numpy", "missing"], fake_import) == {"numpy": "1.2.3", "missing": None}


def test_country_folders_are_counted_per_split_and_a_missing_split_is_zero(tmp_path):
    for country in ("FR", "JP"):
        (tmp_path / "train" / country).mkdir(parents=True)
    (tmp_path / "valid" / "FR").mkdir(parents=True)
    (tmp_path / "train" / "notes.txt").write_text("not a folder")
    assert check_setup.country_folder_counts(tmp_path) == {"train": 2, "valid": 1, "test": 0}


def test_saved_feature_files_counts_only_the_ones_that_exist(tmp_path):
    folder = tmp_path / "feats" / "3_countries"
    folder.mkdir(parents=True)
    (folder / "train.npz").write_bytes(b"x")
    (folder / "test.npz").write_bytes(b"x")
    assert check_setup.saved_feature_files(tmp_path, folders=("feats", "other"), n_countries=3) == (2, 6)


def test_gpu_name_prefers_cuda_then_mps_then_none():
    def fake_torch(cuda, mps):
        return SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda),
                               backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps)))
    assert check_setup.gpu_name(fake_torch(True, True)) == "CUDA"
    assert check_setup.gpu_name(fake_torch(False, True)) == "MPS"
    assert check_setup.gpu_name(fake_torch(False, False)) is None
