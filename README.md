# Predicting Student Academic Performance

**Gamal Hassan**  
Student ID: 881010983  
Individual Data Science Project

## What I am studying

I want to find out which factors have a relationship with students' final math grades.
I am using the Student Performance dataset from the UCI Machine Learning Repository.
I first explore the whole dataset instead of picking only a few factors.

I then try two models to predict the final grade, G3:

- Linear Regression (baseline)
- Random Forest Regression (advanced)

I use five-fold cross-validation because the dataset has only 395 students. I also
compare predictions before and after the earlier term grades G1 and G2 are available.

## Dataset

Official UCI source: https://archive.ics.uci.edu/dataset/320/student+performance  
Dataset DOI: https://doi.org/10.24432/C5TG7T  
File used: `student-mat.csv`, the mathematics course records  
Size: 395 rows and 33 original columns  
Target: G3, final grade from 0 to 20

The project downloads the real data. It does not use invented student records.

## How to run on a Mac or Windows computer

Open the project folder in VS Code. Open the terminal in that folder.

### 1. Install Python packages

Mac:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

### 2. Download the dataset

```bash
python data/download_dataset.py
```

It downloads the UCI ZIP and extracts the math file. If UCI is unavailable it
tries a public mirror of the same file. The downloaded file must pass the
395-row and 33-column validation. You can also download the original CSV by
hand and place it at `data/student-mat.csv`.

### 3. Start Streamlit

```bash
streamlit run src/app.py
```

The app should open in a web browser, normally at `http://localhost:8501`.

### 4. AI assistance (required for the AI grade)

The AI review section uses **LangChain and the Google Gemini API**. It uses
Google's OpenAI-compatible endpoint through LangChain's ChatOpenAI client.
The default model is `gemini-3.1-flash-lite`, which offers a limited free tier
for eligible accounts. Generate a key at https://aistudio.google.com/api-keys
and enter the Gemini key in the Streamlit sidebar. No OpenAI API key is needed.

Open the **AI Review (LangChain)** tab and ask the assistant about each major
analysis decision. Read its response and choose Accepted, Modified or Rejected.
Write your own reason for the decision. Save it. Real prompts and responses are
saved locally as `report/ai_decisions.json` and included in the PDF.

**Do not upload your API key, `.env`, or `.streamlit/secrets.toml` to GitHub.**
The app sends only analysis summaries, not the full student rows, to the LLM.

### 5. Export my report

Create a public GitHub repository and push the project files. Enter its actual
repository URL in the Streamlit sidebar. Then open **Export PDF** and click
**Prepare report PDF** followed by **Download my final report (PDF)**.

The app writes the same PDF into `report/` and generates graphs in `figures/`.
The GitHub repository link is at the very end of the PDF. **Re-export the PDF
when you finish the AI decisions.**

## Project structure

```
Gamal_Hassan_Student_Performance_Project/
  data/
    download_dataset.py       downloads original dataset
    SOURCE.md                 dataset description
    student-mat.csv           downloaded when you run the project
  src/
    app.py                    Streamlit user interface
    analysis.py               data cleaning, tests, machine learning
    charts.py                 all figures
    ai_assistant.py           actual LangChain + Gemini API requests
    report_utils.py           PDF builder used in the Streamlit app
  figures/                    charts exported from Streamlit
  report/                     exported PDF and AI decision log
  tests/                      simple reproducibility tests
  docs/                       rubric and GitHub steps
  requirements.txt
  README.md
```

## My analysis choices

I check missing values, duplicates and outliers first. I do not automatically
delete records just because they are unusual. I use median and most common
category imputation inside the machine learning pipelines.

I use descriptive statistics, group-by comparisons, a correlation heatmap,
Spearman tests and a separate group association measure for text categories.
I report the test statistic and p-value for my selected Spearman test.

My five-fold model evaluation reports MAE, RMSE and R2 for the two models.
The earlier-grade setting is only useful after G1 and G2 are known. I do not
claim that correlations prove cause and effect.

## Tests

```bash
python -m pytest -q
```

The tests use **small synthetic records for testing code only**. The project
analysis and PDF use the original UCI dataset after it is downloaded.
