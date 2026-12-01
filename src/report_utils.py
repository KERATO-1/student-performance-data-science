"""Generate the final report PDF from the results visible in Streamlit."""
from __future__ import annotations

from datetime import date
from html import escape
from io import BytesIO
from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
    Image, KeepTogether, PageBreak
)

from analysis import comparison_sentence

PERSON = "Gamal Hassan"
STUDENT_ID = "881010983"
DATASET_URL = "https://archive.ics.uci.edu/dataset/320/student+performance"


def _text(text):
    return escape(str(text))


def _figure(data: bytes, max_width=6.55 * inch, max_height=4.75 * inch):
    original = PILImage.open(BytesIO(data))
    ratio = min(max_width / original.width, max_height / original.height)
    return Image(BytesIO(data), width=original.width * ratio, height=original.height * ratio)


def build_pdf(df, quality, associations, results, hypothesis, grouped,
              selected_group, figures, ai_log, github_url: str,
              statistical_feature: str = "G2") -> bytes:
    output = BytesIO()
    doc = SimpleDocTemplate(output, pagesize=letter,
                            rightMargin=0.8 * inch, leftMargin=0.8 * inch,
                            topMargin=0.7 * inch, bottomMargin=0.7 * inch,
                            title="Student Academic Performance - Final Data Science Report",
                            author=PERSON)
    base = getSampleStyleSheet()
    base.add(ParagraphStyle(name="ProjectTitle", parent=base["Title"], fontName="Helvetica-Bold",
                            fontSize=16, textColor=colors.black, spaceAfter=9))
    base.add(ParagraphStyle(name="ProjectHeading", parent=base["Heading2"], fontName="Helvetica-Bold",
                            fontSize=11, textColor=colors.black, spaceBefore=14, spaceAfter=7))
    base.add(ParagraphStyle(name="ProjectText", parent=base["BodyText"], fontName="Helvetica",
                            fontSize=9, leading=13, textColor=colors.black, spaceAfter=7))
    base.add(ParagraphStyle(name="ProjectCaption", parent=base["BodyText"], fontName="Helvetica",
                            fontSize=8, leading=11, textColor=colors.black, spaceAfter=9))
    styles = base
    story = []

    def p(value):
        story.append(Paragraph(_text(value), styles["ProjectText"]))

    def heading(value):
        story.append(Paragraph(_text(value), styles["ProjectHeading"]))

    def chart(key, caption):
        if key in figures:
            story.append(_figure(figures[key]))
            story.append(Spacer(1, 4))
            story.append(Paragraph(_text(caption), styles["ProjectCaption"]))

    def table(headers, rows, col_widths=None):
        prepared = [[Paragraph(_text(item), styles["ProjectCaption"]) for item in headers]]
        prepared += [[Paragraph(_text(item), styles["ProjectCaption"]) for item in row] for row in rows]
        t = Table(prepared, colWidths=col_widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e7e7e7")),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#888888")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        story.append(t)
        story.append(Spacer(1, 9))

    story.append(Paragraph("Predicting Student Academic Performance", styles["ProjectTitle"]))
    p(f"Final Data Science Project Report | {PERSON} | Student ID: {STUDENT_ID} | {date.today():%B %d, %Y}")
    heading("1. Project question and dataset")
    p("My main question is: Which attributes are associated with students' final mathematics grades, "
      "and how well can different models predict those grades? I first explored all available attributes "
      "instead of choosing just study time and absences. I then compared predictions using information "
      "available before the term grades with predictions that include the earlier term grades.")
    p(f"Data source: UCI Student Performance dataset (mathematics file). "
      f"There are {len(df)} records and {len(df.columns)} columns, including the final grade G3. "
      "G3 ranges from 0 to 20. The data comes from Portuguese secondary schools. "
      f"Source: {DATASET_URL}")

    heading("2. Cleaning and data quality")
    p(f"I checked the original records before modeling. Missing cells: {quality['total_missing']}. "
      f"Rows with identical values across every column: {quality['duplicates']}. "
      "There is no student ID, so identical rows might still be different students and are not deleted automatically. "
      "For model training I use median imputation for numerical variables and most-frequent-value "
      "imputation for categorical variables, fitted separately within each training fold. "
      "I keep unusual values unless there is evidence they are mistakes.")
    flagged = quality["outliers"]
    if len(flagged):
        observations = ", ".join(f"{row.column}: {int(row.flagged_rows)}" for row in flagged.itertuples() if row.flagged_rows)
        p("I used the 1.5 IQR rule to flag unusual values in numerical columns with more than six unique "
          f"values. Flag counts: {observations or 'none'}. A flagged value is not automatically wrong.")
    chart("outliers", "Figure 1. Absences boxplot. Values outside the whiskers are unusual, but they may still be valid.")

    heading("3. Descriptive statistics and exploratory analysis")
    p(f"Average final grade: {df['G3'].mean():.2f}. Median: {df['G3'].median():.1f}. "
      f"Lowest: {df['G3'].min():.0f}. Highest: {df['G3'].max():.0f}. "
      "I also checked how final grades differ across groups and inspected correlations across numerical attributes.")
    zeros = int((df["G3"] == 0).sum())
    chart("hist", f"Figure 2. Final grade distribution. The average is {df['G3'].mean():.2f} "
          f"and {zeros} students have a final grade of zero. This describes how scores "
          "are spread out in this sample.")
    rows = [[str(row[0]), str(int(row[1])), f"{row[2]:.2f}", f"{row[3]:.1f}"]
            for row in grouped.itertuples(index=False, name=None)][:12]
    p(f"Group-by and aggregation by {selected_group}:")
    table([selected_group, "Students", "Mean G3", "Median G3"], rows,
          [1.7 * inch, 1.15 * inch, 1.4 * inch, 1.4 * inch])
    if len(grouped) > 0:
        peak = grouped.sort_values("mean_grade", ascending=False).iloc[0]
        group_explanation = (f"The highest average in this grouping is {peak['mean_grade']:.2f} "
                             f"for {selected_group} = {peak[selected_group]}. "
                             "This is only a group comparison and does not prove what caused the grades.")
    else:
        group_explanation = "The grouping has no usable rows."
    chart("group", f"Figure 3. Average final grade by {selected_group}. {group_explanation}")
    chart("heatmap", "Figure 4. Spearman correlation heatmap for numerical columns. The scale runs "
          "from -1 to +1. Categorical columns are examined separately, and correlation does not "
          "prove a causal relationship.")

    numeric = associations[associations["method"] == "Spearman rho"].head(5)
    categorical = associations[associations["method"] == "Eta squared"].head(5)
    p("I compared all 32 possible predictors with the final grade. For numbers I used Spearman correlation. "
      "For categorical attributes I used eta squared, which measures how much grade variation is "
      "associated with group membership. These two measures should not be compared directly.")
    table(["Numerical attribute", "Spearman rho"],
          [[r.attribute, f"{r.association:.3f}"] for r in numeric.itertuples()],
          [3.1 * inch, 2.5 * inch])
    table(["Categorical attribute", "Eta squared"],
          [[r.attribute, f"{r.association:.3f}"] for r in categorical.itertuples()],
          [3.1 * inch, 2.5 * inch])
    if len(numeric):
        top_numeric = numeric.iloc[0]
        numeric_caption = (f"Figure 5. The strongest numerical rank association shown is "
                           f"{top_numeric['attribute']} (rho = {top_numeric['association']:.3f}). "
                           "Bar lengths use absolute values, so they do not display direction. "
                           "An association is not a cause.")
    else:
        numeric_caption = "Figure 5. Numerical associations with final grades."
    chart("numerical", numeric_caption)
    if len(categorical):
        top_category = categorical.iloc[0]
        category_caption = (f"Figure 6. The strongest categorical association shown is "
                            f"{top_category['attribute']} (eta squared = {top_category['association']:.3f}). "
                            "It measures differences between groups and is not directly "
                            "comparable to the rank-correlation values.")
    else:
        category_caption = "Figure 6. Categorical associations with final grades."
    chart("categorical", category_caption)

    heading("4. Formal statistical hypothesis test")
    p(f"I tested whether {statistical_feature} and final grade G3 have a monotonic relationship. "
      f"Null hypothesis (H0): There is no monotonic association between {statistical_feature} and G3 "
      "in the population (Spearman rho equals zero). Alternative hypothesis (H1): "
      "There is an association. I chose Spearman because it compares ranked numerical values "
      "without assuming they follow a normal distribution.")
    if hypothesis["rho"] is not None:
        sign = "positive" if hypothesis["rho"] >= 0 else "negative"
        significance = ("The p-value is below 0.05, so I reject H0 for this test." if hypothesis["p_value"] < 0.05
                        else "The p-value is not below 0.05, so I do not reject H0 for this test.")
        p(f"Sample size: {hypothesis['n']}. Spearman rho = {hypothesis['rho']:.3f} ({sign}). "
          f"p-value = {hypothesis['p_value']:.4g}. {significance} "
          "The test does not show that one attribute causes another to change. "
          "Other relationships explored in the project are descriptive, so the usual multiple-testing cautions apply.")
    else:
        p("Not enough usable data to run this selected test.")

    heading("5. Machine learning and evaluation")
    p("I used Linear Regression as the baseline and Random Forest Regression as the more advanced model. "
      "The target was final grade G3. I compared an early setting without G1 and G2 and a later "
      "setting with G1 and G2. These are different prediction times. "
      "I used shuffled five-fold cross-validation with a fixed random seed of 42. "
      "Each fold applies missing-value handling and one-hot encoding using only its training portion.")
    rows = [["Early" if r.scenario.startswith("Early") else "Later", r.model,
             f"{r.MAE_mean:.2f}", f"{r.RMSE_mean:.2f}", f"{r.R2_mean:.2f}"]
            for r in results["summary"].itertuples(index=False)]
    table(["Setting", "Model", "MAE", "RMSE", "Mean R2"], rows,
          [0.8 * inch, 1.7 * inch, 0.85 * inch, 0.9 * inch, 0.9 * inch])
    p("MAE and RMSE measure prediction error in grade points, so smaller values are better. "
      "R2 describes how much variation the predictions explain; values below zero are possible "
      "when predictions are poor.")
    best_row = results["summary"].sort_values("RMSE_mean").iloc[0]
    chart("rmse", f"Figure 7. Mean cross-validation RMSE by model and setting. "
          f"The lowest mean RMSE is {best_row['RMSE_mean']:.2f} using {best_row['model']} "
          f"in the {best_row['scenario']} setting. Lower error is better.")
    from sklearn.metrics import mean_absolute_error
    actual = results["actual"]
    predicted = results["predictions"][("Later (with G1 and G2)", "Random Forest")]
    heldout_mae = mean_absolute_error(actual, predicted)
    chart("scatter", f"Figure 8. Held-out predictions for the later Random Forest. "
          f"Across the out-of-fold predictions, MAE is {heldout_mae:.2f} grade points. "
          "The diagonal shows perfect predictions. Points farther from it have larger errors.")
    chart("importance", "Figure 9. The bars show which features the fitted later Random "
          "Forest used most. Importance is calculated after fitting all available rows "
          "and should not be confused with cross-validation or a causal result.")
    p(comparison_sentence(results["summary"]))

    heading("6. AI-assisted decisions using LangChain")
    p("The application has an AI review panel connected through LangChain to the Google Gemini API using its OpenAI-compatible endpoint. "
      "I can ask for guidance and then record whether I accepted, changed or rejected the suggestion. "
      "Only real API replies saved and reviewed in the app are listed below. "
      "I do not count ordinary ChatGPT website conversations as project API interactions.")
    if ai_log:
        for number, item in enumerate(ai_log, start=1):
            heading(f"AI interaction {number}: {item.get('stage', 'Unspecified')}")
            p("Prompt: " + str(item.get("prompt", ""))[:850])
            p("AI reply: " + str(item.get("response", ""))[:1100])
            p("My decision: " + str(item.get("decision", "")))
            p("My reason: " + str(item.get("reason", ""))[:800])
    else:
        p("No live API interactions have been saved yet. This report is still a draft. "
          "Complete the AI Review tab and add actual documented decisions before turning in the PDF.")

    heading("7. Conclusions and limitations")
    p(comparison_sentence(results["summary"]))
    p("The 395 records are from a specific set of schools and a historical period. "
      "This small dataset may not represent students in other settings. "
      "The early and later models answer different practical questions because G1 and G2 "
      "are not available before those earlier exams. Relationships in the figures are not "
      "proof of cause and effect, and a model should not be used on its own to judge students.")

    heading("8. Source and code repository")
    story.append(Paragraph(f"Dataset: <link href=\"{_text(DATASET_URL)}\">{_text(DATASET_URL)}</link>",
                           styles["ProjectText"]))
    # Per the instructor, the repository URL is placed at the very end of the PDF.
    story.append(Paragraph(f"GitHub source code: <link href=\"{_text(github_url)}\">{_text(github_url)}</link>",
                           styles["ProjectText"]))

    def footer(canvas, doc_obj):
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.black)
        canvas.drawRightString(letter[0] - 0.8 * inch, 0.42 * inch, f"Page {doc_obj.page}")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return output.getvalue()
