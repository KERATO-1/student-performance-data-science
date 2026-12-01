import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from analysis import aggregate_by, attribute_associations, evaluate_models, hypothesis_test, quality_report


def sample_df(n=50):
    rng = np.random.default_rng(11)
    df = pd.DataFrame({
        "age": rng.integers(15, 22, n),
        "studytime": rng.integers(1, 5, n),
        "absences": rng.integers(0, 20, n),
        "school": rng.choice(["GP", "MS"], n),
        "G1": rng.integers(0, 21, n),
        "G2": rng.integers(0, 21, n),
    })
    df["G3"] = (0.75 * df["G2"] + 0.25 * df["G1"]).round().clip(0, 20)
    return df


def test_quality_and_eda():
    df = sample_df()
    q = quality_report(df)
    assert q["total_missing"] == 0
    assert "studytime" in set(attribute_associations(df)["attribute"])
    assert int(aggregate_by(df)["students"].sum()) == len(df)
    stat = hypothesis_test(df, "G2")
    assert 0 <= stat["p_value"] <= 1


def test_five_fold_models():
    df = sample_df()
    out = evaluate_models(df)
    assert len(out["folds"]) == 20  # 2 scenarios x 2 models x 5 folds
    assert len(out["summary"]) == 4
    assert all(len(v) == len(df) for v in out["predictions"].values())
