"""Only actual LangChain API calls produce AI decision records."""
from __future__ import annotations

from time import sleep

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

STAGES = {
    "Missing data and preprocessing":
        "Review the missing value results. Recommend what to do for numerical and categorical "
        "variables. Say why the choice matters and when information leakage might happen.",
    "Outlier review":
        "Review the IQR flags, especially absences. Should these rows be removed? "
        "Explain the difference between unusual but valid values and data errors.",
    "EDA and research focus":
        "Review correlations for numerical variables and associations for categorical variables. "
        "Recommend which variables to investigate, without treating relationships as causal.",
    "Statistical test":
        "Evaluate the selected Spearman hypothesis test. State the null hypothesis, "
        "whether Spearman is suitable, and how the p-value should be explained.",
    "Model selection":
        "Compare Linear Regression with Random Forest. Explain why both are sensible, "
        "how five-fold cross-validation helps, and what G1/G2 timing changes.",
    "Model evaluation":
        "Use the five-fold model summary to explain what RMSE, MAE, and R2 show. "
        "Identify model weaknesses and avoid claims about universal accuracy.",
    "Final interpretation":
        "Suggest a clear student-level conclusion and at least two important limitations. "
        "Mention how a small sample and past grades affect interpretation.",
}


def get_ai_response(api_key: str, stage: str, facts: str, model_name: str = "gemini-3.5-flash-lite") -> tuple[str, str]:
    if stage not in STAGES:
        raise ValueError("Unknown AI review stage")
    human_prompt = f"TASK: {STAGES[stage]}\n\nANALYSIS FACTS:\n{facts}"
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a careful data science assistant helping a college student. "
         "Use only the supplied facts. Do not invent numerical results. "
         "Clearly distinguish association from causation. Write in plain English."),
        ("human", "{input_text}"),
    ])
    # Use LangChain's official Gemini integration (native Google API).
    # This avoids unsupported OpenAI-compatible request options.
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        api_key=api_key,
        max_retries=0,
    )
    chain = prompt | llm | StrOutputParser()

    # Google's Gemini API sometimes responds with 503 when its servers are busy.
    # Retry only that temporary error. Do not retry invalid models or API keys.
    for attempt in range(3):
        try:
            return human_prompt, chain.invoke({"input_text": human_prompt})
        except Exception as exc:
            message = str(exc)
            is_busy = "503" in message or "UNAVAILABLE" in message.upper()
            if not is_busy or attempt == 2:
                raise
            sleep([5, 10][attempt])
