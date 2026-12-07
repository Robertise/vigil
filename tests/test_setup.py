"""Sanity checks for the repository skeleton and the raw data import."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

import vigil
from vigil import config

SUMS_FILE = config.PROJECT_ROOT / "data" / "raw" / "SHA256SUMS"
RAW_FILES = [config.TRAIN_CSV, config.STREAM_CSV]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _expected_sums() -> dict[str, str]:
    sums = {}
    for line in SUMS_FILE.read_text(encoding="ascii").splitlines():
        if line.strip():
            digest, name = line.split(maxsplit=1)
            sums[name.lstrip("*")] = digest
    return sums


def test_package_imports() -> None:
    assert vigil.__version__


@pytest.mark.parametrize("path", RAW_FILES, ids=lambda p: p.name)
def test_raw_csv_exists(path: Path) -> None:
    assert path.is_file(), f"missing {path}"


@pytest.mark.parametrize("path", RAW_FILES, ids=lambda p: p.name)
def test_raw_csv_checksum(path: Path) -> None:
    assert _sha256(path) == _expected_sums()[path.name]


@pytest.mark.parametrize("path", RAW_FILES, ids=lambda p: p.name)
def test_raw_csv_keeps_crlf(path: Path) -> None:
    # Guards against Git or an editor normalising the line endings.
    with path.open("rb") as f:
        head = f.read(1 << 16)
    assert b"\r\n" in head


@pytest.mark.parametrize(
    ("path", "shape"),
    [(config.TRAIN_CSV, (15368, 25)), (config.STREAM_CSV, (4430, 24))],
    ids=["train", "stream"],
)
def test_raw_csv_shape(path: Path, shape: tuple[int, int]) -> None:
    assert pd.read_csv(path).shape == shape
