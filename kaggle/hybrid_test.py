"""Offline checks of the private hybrid upload and its input fingerprint gate."""

import hashlib
import json
import zipfile

import pytest

from kaggle import hybrid_package, hybrid_train


def test_private_package_is_reproducible(tmp_path, monkeypatch):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "experiment.py").write_text("print('example')\n", encoding="utf-8")
    monkeypatch.setattr(hybrid_package, "ROOT", root)
    monkeypatch.setattr(hybrid_package, "bundle_members", lambda: ["experiment.py"])
    first, second = tmp_path / "first", tmp_path / "second"
    hybrid_package.package(first, gpu=True)
    hybrid_package.package(second, gpu=True)
    bundle = first / "dataset/project.bundle"
    assert bundle.read_bytes() == (second / "dataset/project.bundle").read_bytes()
    with zipfile.ZipFile(bundle) as archive:
        assert archive.namelist() == ["experiment.py"]
    metadata = json.loads((first / "kernel/kernel-metadata.json").read_text())
    assert metadata["is_private"] and metadata["enable_gpu"]
    assert metadata["dataset_sources"] == [
        "kiritoreborn/re-price-hybrid-code/1", "kiritoreborn/re-price-prepared-data/1"
    ]
    assert metadata["kernel_sources"] == ["kiritoreborn/re-price-train/3"]
    source = (first / "kernel/train.py").read_text()
    assert hashlib.sha256(bundle.read_bytes()).hexdigest() in source
    with pytest.raises(FileExistsError):
        hybrid_package.package(first, gpu=True)


def test_mounted_input_is_checked_before_use(tmp_path):
    path = tmp_path / "datasets/owner/example/fred.parquet"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"pinned bytes")
    expected = hashlib.sha256(b"pinned bytes").hexdigest()
    assert hybrid_train.verified_input(tmp_path, "example", "fred.parquet", expected) == path
    path.write_bytes(b"different data")
    with pytest.raises(RuntimeError, match="SHA-256"):
        hybrid_train.verified_input(tmp_path, "example", "fred.parquet", expected)
