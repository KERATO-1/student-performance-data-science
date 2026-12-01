"""Individual Data Science Project: Streamlit app and downloadable final PDF."""
from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))

from download_dataset import download_if_needed
from analysis import (
    aggregate_by, attribute_associations, comparison_sentence, evaluate_models,
    hypothesis_test, importance_by_original_feature, numeric_correlations, quality_report,
)
from ai_assistant import STAGES, get_ai_response
from charts import (
    association_bars, correlation_heatmap, grade_histogram, group_bar,
    importance_bars, model_rmse, outlier_plot, predicted_vs_actual,
)
from report_utils import build_pdf

st.set_page_config(page_title="Student Performance | Data Science", layout="wide")


@st.cache_data(show_spinner=False)
def get_data() -> pd.DataFrame:
    path = download_if_needed()
    return pd.read_csv(path, sep=";")


@st.cache_resource(show_spinner="Evaluating models using five-fold cross-validation...")
def get_model_results() -> dict:
    return evaluate_models(get_data())


@st.cache_data(show_spinner=False)
def get_figures(group_column: str):
    frame = get_data()
    stats = attribute_associations(frame)
    scores = get_model_results()
    full_model = scores["fitted"][("Later (with G1 and G2)", "Random Forest")]
    importance = importance_by_original_feature(full_model, frame.drop(columns=["G3"]))
    images = {
        "hist": grade_histogram(frame),
        "outliers": outlier_plot(frame),
        "group": group_bar(aggregate_by(frame, group_column), group_column),
        "heatmap": correlation_heatmap(numeric_correlations(frame)),
        "numerical": association_bars(stats, "Spearman rho"),
        "categorical": association_bars(stats, "Eta squared"),
        "rmse": model_rmse(scores["summary"]),
        "scatter": predicted_vs_actual(scores["actual"],
              scores["predictions"][("Later (with G1 and G2)", "Random Forest")]),
        "importance": importance_bars(importance),
    }
    return images, importance


def ai_facts(frame, quality, associations, stats, test, group_column) -> str:
    numeric = associations[associations["method"] == "Spearman rho"].head(8)
    categories = associations[associations["method"] == "Eta squared"].head(8)
    facts = [
        "DATASET: UCI mathematics data, 395 students and 33 columns.",
        f"TARGET: G3 final grade (0-20), mean = {frame['G3'].mean():.3f}.",
        f"MISSING CELLS: {quality['total_missing']}. DUPLICATE ROWS: {quality['duplicates']}.",
        "IQR OUTLIER FLAGS: " + quality["outliers"].to_string(index=False),
        "NUMERIC ASSOCIATIONS (rho with G3): " + numeric[["attribute", "association"]].to_string(index=False),
        "CATEGORICAL ASSOCIATIONS (eta squared): " + categories[["attribute", "association"]].to_string(index=False),
        f"SELECTED GROUPING: {group_column}\n" + aggregate_by(frame, group_column).to_string(index=False),
        f"TEST: Spearman {test['attribute']} vs G3, rho={test['rho']}, p={test['p_value']}, n={test['n']}.",
        "MODEL EVALUATION: five-fold KFold with seed 42; fold-local preprocessing and no row-leakage.",
        "MODEL SUMMARY:\n" + stats["summary"].round(3).to_string(index=False),
        "CAUTIONS: G1 and G2 are only available after earlier grading periods; "
        "relationships do not establish causation. Do not invent other results.",
    ]
    return "\n".join(facts)


def github_url_valid(url: str) -> bool:
    return bool(re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+/?", url.strip()))


if "ai_log" not in st.session_state:
    previous = ROOT / "report" / "ai_decisions.json"
    if previous.exists():
        try:
            stored = json.loads(previous.read_text(encoding="utf-8"))
            st.session_state.ai_log = stored if isinstance(stored, list) else []
        except (ValueError, OSError):
            st.session_state.ai_log = []
    else:
        st.session_state.ai_log = []
if "pending_ai" not in st.session_state:
    st.session_state.pending_ai = None
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None

st.title("Predicting Student Academic Performance")
st.caption("Gamal Hassan | Student ID: 881010983 | Individual Data Science Project")
st.write(
    "I am exploring what relates to students' final math grades. "
    "I also compare two machine learning models and document how AI suggestions affect my decisions."
)

st.sidebar.header("Project settings")
api_key = st.sidebar.text_input(
    "Gemini API key", value=os.environ.get("GEMINI_API_KEY", ""), type="password",
    help="Only used when you press Ask AI. Do not paste it into GitHub or your report.",
)
model_name = st.sidebar.text_input("Gemini model", value="gemini-3.5-flash-lite")
repo_url = st.sidebar.text_input(
    "My public GitHub repository URL", value="",
    placeholder="https://github.com/USERNAME/REPO",
    help="This exact link will appear at the end of the PDF."
)
st.sidebar.markdown("[Dataset source](https://archive.ics.uci.edu/dataset/320/student+performance)")

try:
    df = get_data()
except Exception as exc:
    st.error(f"Dataset not available: {exc}")
    st.info("On your computer, run `python data/download_dataset.py`, or download "
            "student-mat.csv from UCI and save it inside the data folder.")
    st.stop()

quality = quality_report(df)
associations = attribute_associations(df)
model_results = get_model_results()
numeric_columns = [col for col in df.select_dtypes(include="number").columns if col != "G3"]

with st.sidebar:
    st.subheader("Interactive options")
    group_choice = st.selectbox("Group grades by", ["studytime", "failures", "higher", "school", "sex", "internet"])
    test_choice = st.selectbox("Variable for hypothesis test", numeric_columns,
                               index=numeric_columns.index("G2") if "G2" in numeric_columns else 0)

hypothesis = hypothesis_test(df, test_choice)
groups = aggregate_by(df, group_choice)
with st.spinner("Preparing figures..."):
    figs, importance = get_figures(group_choice)

sections = st.tabs([
    "Dataset Overview", "Cleaning & EDA", "Hypothesis Testing", "Machine Learning",
    "AI Review (LangChain)", "Export PDF",
])

with sections[0]:
    st.subheader("1. Dataset overview")
    first, second, third = st.columns(3)
    first.metric("Students", len(df))
    second.metric("Original attributes", len(df.columns))
    third.metric("Average final grade", f"{df['G3'].mean():.2f} / 20")
    st.write("This is the mathematics file from the UCI Student Performance dataset. "
             "G1 and G2 are earlier grades while G3 is the final grade.")
    st.dataframe(df.head(10), use_container_width=True)
    st.write("I want to see which attributes relate to G3 and how well they predict it. "
             "I do not want to focus only on study time and absences before checking the other attributes.")
    st.image(figs["hist"])
    st.caption("Figure 1. This histogram shows how final grades are distributed. "
               "It describes this sample rather than all students.")

with sections[1]:
    st.subheader("2. Cleaning and exploratory analysis")
    left, right = st.columns(2)
    left.metric("Missing cells", quality["total_missing"])
    right.metric("Exact duplicate rows", quality["duplicates"])
    st.write("I checked missing cells and duplicate records. I do not delete a row just because it looks "
             "unusual or matches another row. The dataset has no student ID to prove two identical rows "
             "are the same person. For the models I use median imputation for numbers and the most common "
             "category for text columns. This happens inside each training fold.")
    st.write("Missing cells by attribute")
    st.dataframe(quality["missing"].to_frame(), use_container_width=True)
    st.write("Basic numerical statistics")
    st.dataframe(df.describe().round(2), use_container_width=True)
    st.write("Outlier checks using the 1.5 IQR rule")
    st.dataframe(quality["outliers"], use_container_width=True)
    st.image(figs["outliers"])
    st.caption("Figure 2. The boxplot flags unusually high absences. These might be valid "
               "observations, so I keep them unless I find a clear error.")
    st.write(f"Average grade grouped by {group_choice}")
    st.dataframe(groups.round(2), use_container_width=True)
    st.image(figs["group"])
    st.caption("Figure 3. Group means are descriptive and do not prove that the group causes the grade.")
    st.image(figs["heatmap"])
    st.caption("Figure 4. This heatmap compares the numerical variables. "
               "I also examine every categorical attribute using a separate measure.")
    st.write("Association results for all 32 possible predictors")
    st.dataframe(associations[["attribute", "method", "association"]].round(3), use_container_width=True)
    st.image(figs["numerical"])
    st.caption("Figure 5. These are the largest absolute numerical rank correlations with final grade. "
               "The bar length shows strength, not whether the relationship is positive or negative.")
    st.image(figs["categorical"])
    st.caption("Figure 6. These are the strongest categorical group associations. "
               "Eta squared and Spearman rho are different measures and should not be compared directly.")

with sections[2]:
    st.subheader("3. Hypothesis testing")
    st.write(f"**My question:** Is {test_choice} associated with students' final grade G3?")
    st.write(f"**Null hypothesis (H0):** The population has no monotonic relationship "
             f"between {test_choice} and G3 (Spearman rho is zero).")
    st.write("**Alternative hypothesis (H1):** There is a monotonic relationship.")
    st.write("**Why this test:** Spearman correlation uses ranks and does not require the original "
             "numerical values to follow a normal distribution.")
    if hypothesis["rho"] is not None:
        st.write(f"**Statistic:** Spearman rho = {hypothesis['rho']:.3f}")
        st.write(f"**p-value:** {hypothesis['p_value']:.5g} (n = {hypothesis['n']})")
        if hypothesis["p_value"] < .05:
            st.write("**My interpretation:** The p-value is smaller than 0.05, so I reject the "
                     "null hypothesis for this test. This is evidence of an association, not causation.")
        else:
            st.write("**My interpretation:** The p-value is not smaller than 0.05, "
                     "so I do not reject the null hypothesis. This does not prove there is no relationship.")
    else:
        st.warning("There is not enough variation to test the selected variable.")
    st.caption("I explored many variables, so other patterns should be treated as exploratory "
               "rather than separate confirmed findings.")

with sections[3]:
    st.subheader("4. Machine learning")
    st.write("I use **Linear Regression** for a simple starting model and **Random Forest Regression** "
             "for a more advanced model. Both models predict the numerical G3 grade.")
    st.write("I compare two settings: early prediction (without G1 and G2) and later prediction "
             "(with those earlier grades). Both use five-fold cross-validation with a fixed random seed.")
    st.dataframe(model_results["summary"].round(3), use_container_width=True, hide_index=True)
    st.write("**MAE** and **RMSE** show prediction error in grade points. Smaller errors are better. "
             "**R2** measures how well the model explains differences between grades.")
    st.image(figs["rmse"])
    st.caption("Figure 7. The model with the smallest average cross-validation RMSE has the "
               "lowest measured error on these folds.")
    st.image(figs["scatter"])
    st.caption("Figure 8. Each dot is a held-out prediction from the later Random Forest model. "
               "Points close to the dashed line have smaller prediction errors.")
    st.image(figs["importance"])
    st.caption("Figure 9. This is importance from the Random Forest fitted on all data for "
               "description only. It does not prove causation or replace cross-validation.")
    st.write(comparison_sentence(model_results["summary"]))
    st.info("Results from a small sample of two schools may not generalize to other students. "
            "G1 and G2 should only be used for predictions after those grades are known.")

with sections[4]:
    st.subheader("5. Live AI review with LangChain and the Gemini API")
    st.write("I use the built-in AI review to ask for advice about my analysis. "
             "I still have to check each suggestion and explain what I did with it. "
             "The app records only real responses returned through the API.")
    st.caption("Only summary statistics and analysis choices are sent to the API, not the individual student rows.")
    stage = st.selectbox("Which project decision should I ask about?", list(STAGES.keys()))
    st.write("**Proposed prompt:** " + STAGES[stage])
    stages_done = set(item.get("stage", "") for item in st.session_state.ai_log)
    st.progress(len(stages_done & set(STAGES)) / len(STAGES),
                text=f"Reviewed AI stages: {len(stages_done & set(STAGES))}/{len(STAGES)}")
    if st.button("Ask AI using LangChain + API", type="primary"):
        if not api_key:
            st.warning("Enter your Gemini API key in the sidebar first. "
                       "ChatGPT in a browser does not count for this requirement.")
        else:
            try:
                with st.spinner("Sending project summary to the API..."):
                    prompt_text, reply = get_ai_response(
                        api_key, stage, ai_facts(df, quality, associations, model_results,
                                                hypothesis, group_choice), model_name=model_name)
                st.session_state.pending_ai = {
                    "stage": stage, "prompt": prompt_text, "response": reply,
                    "model": model_name, "time": datetime.now().isoformat(timespec="seconds")
                }
            except Exception as exc:
                st.error("The API call did not succeed: " + str(exc).replace(api_key, "[HIDDEN API KEY]"))
    if st.session_state.pending_ai:
        pending = st.session_state.pending_ai
        st.write(f"**AI response for {pending['stage']}:**")
        st.write(pending["response"])
        decision = st.selectbox("What is my decision?", ["Accepted", "Modified", "Rejected"])
        reason = st.text_area("My reason (required)", placeholder="Explain what was correct or what you changed. Use your own understanding.")
        if st.button("Save my reviewed decision"):
            if len(reason.strip()) < 15:
                st.warning("Write a short explanation of at least 15 characters.")
            else:
                entry = {**pending, "decision": decision, "reason": reason.strip()}
                st.session_state.ai_log.append(entry)
                (ROOT / "report").mkdir(exist_ok=True)
                (ROOT / "report" / "ai_decisions.json").write_text(
                    json.dumps(st.session_state.ai_log, indent=2, ensure_ascii=False), encoding="utf-8")
                st.session_state.pending_ai = None
                st.session_state.pdf_bytes = None
                st.success("Your decision was saved in report/ai_decisions.json.")
    st.write("**Recorded decisions**")
    if st.session_state.ai_log:
        st.dataframe(pd.DataFrame(st.session_state.ai_log)[["stage", "decision", "reason", "time"]],
                     use_container_width=True, hide_index=True)
        st.download_button("Download AI decision log", data=json.dumps(st.session_state.ai_log, indent=2),
                           file_name="ai_decisions.json", mime="application/json")
    else:
        st.info("No real API interactions have been recorded yet. "
                "This section is required for the AI-assisted analysis points.")
    restored = st.file_uploader("Restore a saved ai_decisions.json (optional)", type="json")
    if restored is not None and st.button("Load saved decisions"):
        try:
            entries = json.load(restored)
            if not isinstance(entries, list) or any(not isinstance(x, dict) for x in entries):
                raise ValueError("The log should contain a list of entries")
            st.session_state.ai_log = entries
            (ROOT / "report" / "ai_decisions.json").write_text(json.dumps(entries, indent=2), encoding="utf-8")
            st.session_state.pdf_bytes = None
            st.success(f"Loaded {len(entries)} entries. You can now export a new report.")
        except (ValueError, OSError) as exc:
            st.error(f"Could not load log: {exc}")

with sections[5]:
    st.subheader("6. Final Streamlit PDF report")
    st.write("The PDF is built using the analysis and figures you see in this Streamlit app. "
             "Your public GitHub URL goes at the very end of the PDF, as the professor requested.")
    if not github_url_valid(repo_url):
        st.warning("Enter your actual public GitHub repository URL in the sidebar before exporting.")
    if len(stages_done & set(STAGES)) < len(STAGES):
        st.warning(f"Only {len(stages_done & set(STAGES))} of {len(STAGES)} AI review stages are saved. "
                   "The PDF can be exported as a draft, but you should complete the AI review first.")
    if st.button("Prepare report PDF", disabled=not github_url_valid(repo_url), type="primary"):
        with st.spinner("Creating PDF with tables, figures, and AI review history..."):
            result = build_pdf(df, quality, associations, model_results, hypothesis,
                               groups, group_choice, figs, st.session_state.ai_log,
                               repo_url.strip(), test_choice)
            st.session_state.pdf_bytes = result
            pdf_path = ROOT / "report" / "Gamal_Hassan_Final_Data_Science_Report.pdf"
            pdf_path.write_bytes(result)
            for name, data in figs.items():
                (ROOT / "figures" / f"{name}.png").write_bytes(data)
            st.success("PDF prepared and saved under report/. Graph images saved under figures/.")
    if st.session_state.pdf_bytes:
        st.download_button("Download my final report (PDF)", st.session_state.pdf_bytes,
                           file_name="Gamal_Hassan_Final_Data_Science_Report.pdf", mime="application/pdf")
    st.write("Before submission, check that the PDF includes your real API interactions, your "
             "reviewed decisions and the correct public GitHub repository link.")
