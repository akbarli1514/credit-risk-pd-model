"""Download and read the UCI Default of Credit Card Clients file."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"
)
DATA_SHA256 = "30c6be3abd8dcfd3e6096c828bad8c2f011238620f5369220bd60cfc82700933"
ZIP_MEMBER = "default of credit card clients.xls"
CITATION = (
    "Yeh, I. (2009). Default of Credit Card Clients [Dataset]. "
    "UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H."
)

REQUIRED_COLUMNS = (
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "PAY_AMT1",
    "default payment next month",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_raw_file(data_dir: Path) -> Path:
    """Download the UCI zip once and check the Excel file against a known hash."""
    data_dir.mkdir(parents=True, exist_ok=True)
    raw_path = data_dir / ZIP_MEMBER
    if raw_path.exists():
        found = _sha256(raw_path)
        if found != DATA_SHA256:
            raise ValueError(
                f"data file hash {found} does not match the expected UCI file"
            )
        return raw_path

    zip_path = data_dir / "default_of_credit_card_clients.zip"
    request = urllib.request.Request(DATA_URL, headers={"User-Agent": "pdmodel/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response, zip_path.open("wb") as handle:
        handle.write(response.read())

    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        if ZIP_MEMBER not in names:
            raise ValueError(f"zip does not contain {ZIP_MEMBER!r}; found {names}")
        archive.extract(ZIP_MEMBER, data_dir)

    found = _sha256(raw_path)
    if found != DATA_SHA256:
        raw_path.unlink(missing_ok=True)
        raise ValueError(
            f"downloaded file hash {found} does not match the expected UCI file"
        )
    return raw_path


def load_raw(data_dir: Path) -> pd.DataFrame:
    path = ensure_raw_file(data_dir)
    # Row 0 of the workbook is the X1..Y legend. The column names are on row 1.
    frame = pd.read_excel(path, header=1, engine="calamine")
    missing = [name for name in REQUIRED_COLUMNS if name not in frame.columns]
    if missing:
        raise ValueError(f"unexpected workbook layout, missing {missing}")
    if len(frame) != 30000:
        raise ValueError(f"expected 30,000 rows, found {len(frame)}")
    return frame
