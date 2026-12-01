"""Reproducible exploratory analysis, statistics, and model evaluation."""
from __future__ import annotations

from collections import OrderedDict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

TARGET = "G3"
SEED = 42
FOLDS = 5


def quality_report(df: pd.DataFrame) -> dict:
    missing = df.isna().sum().sort_values(ascending=False).rename("missing_count")
    # A repeated row is not automatically an error: there is no student ID.
    duplicate_count = int(df.duplicated().sum())
    outliers = []
    numeric = df.select_dtypes(include="number")
    for name in numeric.columns:
        if numeric[name].nunique(dropna=True) <= 6:
            continue  # Do not treat short ordinal scales as continuous measures.
        series = numeric[name].dropna()
        q1, q3 = series.quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            continue
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        flagged = int(((series < low) | (series > high)).sum())
        outliers.append({"column": name, "flagged_rows": flagged,
                         "lower_bound": round(float(low), 2),
                         "upper_bound": round(float(high), 2)})
    return {
        "missing": missing,
        "total_missing": int(missing.sum()),
        "duplicates": duplicate_count,
        "outliers": pd.DataFrame(outliers, columns=["column", "flagged_rows", "lower_bound", "upper_bound"]),
    }


def numeric_correlations(df: pd.DataFrame) -> pd.DataFrame:
    return df.select_dtypes(include="number").corr(method="spearman")


def attribute_associations(df: pd.DataFrame) -> pd.DataFrame:
    """Explore all 32 predictors; eta squared for categorical, Spearman for numerical."""
    items = []
    for name in [x for x in df.columns if x != TARGET]:
        valid = df[[name, TARGET]].dropna()
        if len(valid) == 0:
            continue
        if pd.api.types.is_numeric_dtype(valid[name]):
            coef, _ = spearmanr(valid[name], valid[TARGET])
            value = float(coef) if np.isfinite(coef) else 0.0
            items.append({"attribute": name, "method": "Spearman rho", "association": value,
                          "magnitude": abs(value)})
        else:
            overall = valid[TARGET].mean()
            total_ss = ((valid[TARGET] - overall) ** 2).sum()
            grouped = valid.groupby(name)[TARGET]
            between_ss = sum(len(x) * (x.mean() - overall) ** 2 for _, x in grouped)
            eta_sq = float(between_ss / total_ss) if total_ss else 0.0
            items.append({"attribute": name, "method": "Eta squared", "association": eta_sq,
                          "magnitude": eta_sq})
    return pd.DataFrame(items).sort_values(["method", "magnitude"], ascending=[True, False]).reset_index(drop=True)


def aggregate_by(df: pd.DataFrame, column: str = "studytime") -> pd.DataFrame:
    return (df.groupby(column, dropna=False)[TARGET]
            .agg(students="count", mean_grade="mean", median_grade="median")
            .reset_index()
            .sort_values(column))


def hypothesis_test(df: pd.DataFrame, column: str = "G2") -> dict:
    valid = df[[column, TARGET]].dropna()
    if len(valid) < 4 or valid[column].nunique() < 2:
        return {"attribute": column, "n": len(valid), "rho": None, "p_value": None}
    rho, p = spearmanr(valid[column], valid[TARGET])
    return {"attribute": column, "n": len(valid), "rho": float(rho), "p_value": float(p)}


def _make_pipeline(x: pd.DataFrame, advanced: bool) -> Pipeline:
    numerical = list(x.select_dtypes(include="number").columns)
    categorical = [c for c in x.columns if c not in numerical]
    steps = []
    if numerical:
        steps.append(("number", Pipeline([
            ("fill", SimpleImputer(strategy="median"))
        ]), numerical))
    if categorical:
        steps.append(("category", Pipeline([
            ("fill", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical))
    prep = ColumnTransformer(steps)
    regressor = (RandomForestRegressor(n_estimators=120, min_samples_leaf=2,
                                      random_state=SEED, n_jobs=1)
                 if advanced else LinearRegression())
    return Pipeline([("prepare", prep), ("predict", regressor)])


def evaluate_models(df: pd.DataFrame) -> dict:
    """All preprocessing happens inside training folds to avoid data leakage."""
    y = df[TARGET].astype(float)
    setups = OrderedDict([
        ("Early (no G1 or G2)", df.drop(columns=[TARGET, "G1", "G2"])),
        ("Later (with G1 and G2)", df.drop(columns=[TARGET])),
    ])
    records, oof_predictions, fitted_models = [], {}, {}
    splitter = KFold(n_splits=FOLDS, shuffle=True, random_state=SEED)
    for scenario, x in setups.items():
        for model_name, advanced in [("Linear Regression", False), ("Random Forest", True)]:
            template = _make_pipeline(x, advanced)
            oof = np.empty(len(y), dtype=float)
            for fold, (train_idx, val_idx) in enumerate(splitter.split(x), start=1):
                model = clone(template)
                model.fit(x.iloc[train_idx], y.iloc[train_idx])
                predicted = model.predict(x.iloc[val_idx])
                actual = y.iloc[val_idx]
                oof[val_idx] = predicted
                records.append({
                    "scenario": scenario, "model": model_name, "fold": fold,
                    "MAE": mean_absolute_error(actual, predicted),
                    "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
                    "R2": r2_score(actual, predicted),
                })
            template.fit(x, y)
            key = (scenario, model_name)
            oof_predictions[key] = oof
            fitted_models[key] = template
    results = pd.DataFrame(records)
    summary = (results.groupby(["scenario", "model"], sort=False)[["MAE", "RMSE", "R2"]]
               .agg(["mean", "std"]))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    summary = summary.reset_index()
    return {"folds": results, "summary": summary,
            "predictions": oof_predictions, "fitted": fitted_models,
            "actual": y.to_numpy()}


def importance_by_original_feature(pipeline: Pipeline, x: pd.DataFrame) -> pd.DataFrame:
    model = pipeline.named_steps["predict"]
    if not hasattr(model, "feature_importances_"):
        return pd.DataFrame(columns=["attribute", "importance"])
    transformed = pipeline.named_steps["prepare"].get_feature_names_out()
    importance = pd.Series(model.feature_importances_, index=transformed)
    grouped = {}
    categorical = list(x.select_dtypes(exclude="number").columns)
    for original in x.columns:
        num_match = f"number__{original}"
        cat_match = f"category__{original}_"
        if original in categorical:
            grouped[original] = float(importance[importance.index.str.startswith(cat_match)].sum())
        else:
            grouped[original] = float(importance.get(num_match, 0.0))
    return (pd.DataFrame([{"attribute": k, "importance": v} for k, v in grouped.items()])
            .sort_values("importance", ascending=False).reset_index(drop=True))


def comparison_sentence(summary: pd.DataFrame) -> str:
    best = summary.sort_values("RMSE_mean").iloc[0]
    early_best = summary[summary["scenario"].str.startswith("Early")].sort_values("RMSE_mean").iloc[0]
    return (f"The lowest average cross-validation RMSE was {best['RMSE_mean']:.2f} "
            f"for {best['model']} in the {best['scenario']} setting. "
            f"Without term grades, the lowest average RMSE was {early_best['RMSE_mean']:.2f} "
            f"using {early_best['model']}. These results describe this dataset, not future students everywhere.")
