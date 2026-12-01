"""Graphs used in both Streamlit and its exported PDF."""
from __future__ import annotations
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _png(fig) -> bytes:
    stream = io.BytesIO()
    fig.savefig(stream, format="png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return stream.getvalue()


def grade_histogram(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3.7))
    ax.hist(df["G3"].dropna(), bins=np.arange(-0.5, 21.5, 1), color="#555555", edgecolor="white")
    ax.set(xlabel="Final mathematics grade (0-20)", ylabel="Number of students", title="Final grade distribution")
    fig.tight_layout()
    return _png(fig)


def group_bar(grouped: pd.DataFrame, group_col: str) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 3.7))
    ax.bar(grouped[group_col].astype(str), grouped["mean_grade"], color="#666666")
    ax.set(xlabel=group_col, ylabel="Average final grade (0-20)", title=f"Average final grade by {group_col}")
    ax.set_ylim(bottom=0, top=20)
    fig.tight_layout()
    return _png(fig)


def correlation_heatmap(corr: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(corr, ax=ax, cmap="Greys", vmin=-1, vmax=1, center=0, square=True,
                cbar_kws={"label": "Spearman correlation"})
    ax.set_title("Correlations between numerical attributes")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    return _png(fig)


def association_bars(associations: pd.DataFrame, method: str) -> bytes:
    selected = associations[associations["method"] == method].nlargest(10, "magnitude").iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4.0))
    ax.barh(selected["attribute"], selected["magnitude"], color="#666666")
    ax.set(xlabel=f"Absolute {method}" if method == "Spearman rho" else "Eta squared (association)",
           title=f"Highest {method} associations with final grade")
    fig.tight_layout()
    return _png(fig)


def outlier_plot(df: pd.DataFrame) -> bytes:
    fig, ax = plt.subplots(figsize=(7, 2.8))
    ax.boxplot(df["absences"].dropna(), vert=False, patch_artist=True,
               boxprops={"facecolor": "#c9c9c9"})
    ax.set(xlabel="Number of absences", title="Absences: values beyond the boxplot whiskers")
    fig.tight_layout()
    return _png(fig)


def model_rmse(summary: pd.DataFrame) -> bytes:
    labels = [f"{'Early' if r.scenario.startswith('Early') else 'Later'} - {r.model}"
              for r in summary.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(labels[::-1], summary["RMSE_mean"].to_numpy()[::-1], color="#666666")
    ax.set(xlabel="Average five-fold RMSE (grade points; lower is better)", title="Model comparison")
    fig.tight_layout()
    return _png(fig)


def predicted_vs_actual(actual: np.ndarray, predicted: np.ndarray) -> bytes:
    fig, ax = plt.subplots(figsize=(6, 4.0))
    ax.scatter(actual, predicted, alpha=0.45, s=18, c="#555555")
    ax.plot([0, 20], [0, 20], linestyle="--", c="black", linewidth=1)
    ax.set(xlabel="Actual final grade", ylabel="Out-of-fold predicted grade",
           title="Random Forest: later prediction setting", xlim=(-1, 21), ylim=(-5, 23))
    fig.tight_layout()
    return _png(fig)


def importance_bars(importance: pd.DataFrame) -> bytes:
    selected = importance.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.7))
    ax.barh(selected["attribute"], selected["importance"], color="#666666")
    ax.set(xlabel="Importance in fitted Random Forest (descriptive only)",
           title="Top model features")
    fig.tight_layout()
    return _png(fig)
