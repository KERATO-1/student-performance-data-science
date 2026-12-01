Gemini connection repair (Nov 30, 2026)
=======================================

Changes:
- Uses LangChain's ChatGoogleGenerativeAI through Google's native Gemini API.
- Defaults to gemini-3.5-flash-lite.
- Adds langchain-google-genai to requirements.txt.

On your Mac, inside the project folder, STOP Streamlit with Control+C,
then run:

    unzip -o "$HOME/Downloads/Gamal_Hassan_Gemini_Native_Fix.zip" -d .
    python -m pip install -r requirements.txt
    streamlit run src/app.py

Go to the new Local URL printed by Streamlit (port number may change).
Paste the same Gemini API key in the sidebar. Do not post or commit your key.
Test the AI review tab. If it fails, share the *error message*, never the key.

There is no guarantee of a free-tier response: model availability, quota,
and rate limits depend on your Google AI Studio project.
