"""Download and validate the original UCI mathematics dataset."""
from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

DEST = Path(__file__).resolve().parent / "student-mat.csv"
ARCHIVE_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
MIRROR_URL = "https://raw.githubusercontent.com/skkoh3/Student_performance_UCI/master/student-mat.csv"
EXPECTED_COLUMNS = (
    "school sex age address famsize Pstatus Medu Fedu Mjob Fjob reason guardian "
    "traveltime studytime failures schoolsup famsup paid activities nursery higher "
    "internet romantic famrel freetime goout Dalc Walc health absences G1 G2 G3"
).split()


def _find_csv(content: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(content)) as zf:
        for name in zf.namelist():
            if name.lower().endswith("student-mat.csv"):
                return zf.read(name)
        for name in zf.namelist():
            if name.lower().endswith(".zip"):
                try:
                    return _find_csv(zf.read(name))
                except (ValueError, zipfile.BadZipFile):
                    continue
    raise ValueError("Mathematics CSV was not found in the UCI ZIP")


def validate_file(raw: bytes) -> pd.DataFrame:
    df = pd.read_csv(io.BytesIO(raw), sep=";")
    if df.shape != (395, 33) or list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Expected 395 rows and 33 original columns, got {df.shape}")
    if df["G3"].isna().any() or not pd.to_numeric(df["G3"], errors="coerce").between(0, 20).all():
        raise ValueError("Final grade values are invalid")
    return df


def download_if_needed() -> Path:
    if DEST.exists():
        validate_file(DEST.read_bytes())
        return DEST
    problems = []
    for url, is_zip in [(ARCHIVE_URL, True), (MIRROR_URL, False)]:
        try:
            req = Request(url, headers={"User-Agent": "Student-Data-Science-Project/1.0"})
            with urlopen(req, timeout=25) as response:
                blob = response.read()
            raw = _find_csv(blob) if is_zip else blob
            validate_file(raw)
            DEST.write_bytes(raw)
            return DEST
        except Exception as exc:
            problems.append(f"{url}: {exc}")
    raise RuntimeError(
        "Could not download the dataset. Download 'student-mat.csv' manually "
        "from the UCI Student Performance archive and place it in data/.\n" + "\n".join(problems)
    )


if __name__ == "__main__":
    output = download_if_needed()
    print(f"Dataset ready: {output}")
    print(validate_file(output.read_bytes()).shape)
