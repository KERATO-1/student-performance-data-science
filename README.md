
# Predicting Student Academic Performance

Gamal Hassan  
Data Science Final Project

## About My Project

For this project, I wanted to find out which factors are related to students' final math grades. I used the Student Performance dataset from UCI.

I started by looking at all the attributes to see which ones had the strongest relationships with final grades. I also cleaned the data, created charts and performed statistical tests.

I used Linear Regression and Random Forest to predict students' final grades. I compared the results using 5-fold cross-validation because the dataset is small.

## Dataset

Source: https://archive.ics.uci.edu/dataset/320/student+performance

I used the student-mat.csv file. It contains 395 students and 33 attributes. The final math grade is G3.

## How to Run My Project

I used Python and Streamlit for this project.

First, open the project folder in VS Code and run these commands in the terminal:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python data/download_dataset.py
streamlit run src/app.py
```

The project will open in my browser.

## AI Analysis

I used LangChain with the Gemini API to review my analysis. To use this feature, a Gemini API key must be entered in the Streamlit sidebar.

## Final Report

The final report can be downloaded as a PDF from the Export PDF section of my Streamlit application.

## Using the AI Feature

My project uses LangChain with the Gemini API. To test the AI feature, create a free-tier API key at https://aistudio.google.com/api-keys and enter it in the Streamlit sidebar.

The rest of my project works without an API key. I also saved my AI interactions in report/ai_decisions.json so the results can be reviewed without running the AI again.