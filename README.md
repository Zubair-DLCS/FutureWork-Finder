# FutureWork Finder

Upload up to 5 research papers (PDF) and get the future research work each one states, with section and page.

## Start on Windows

Install Python 3.12 or 3.13. Download the repository ZIP, extract it and double-click
`Start-Windows.cmd`. It creates a virtual environment, checks dependencies using
pip and starts the local browser interface. Internet access is needed for setup.
Keep the window open while using the app. Press Ctrl+C to stop.

Choose one to five searchable PDFs, select Offline rules and click Analyze papers.
Download Markdown for reading or JSON for further analysis. Changing the files
or extraction method clears the current results. Web reports stay in the session.

## Manual setup
    pip install -r requirements.txt

## Use
    python main.py paper1.pdf paper2.pdf          # offline rules, no model needed
    python main.py paper1.pdf --mode llm          # an LLM reads the whole paper
    python -m streamlit run app.py                # web interface

CLI reports are saved to `output/` as Markdown and JSON.

## LLM mode
The default is a local, free [Ollama](https://ollama.com) model: `ollama pull llama3.1:8b`.
For any other OpenAI-compatible API, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`
(a hosted API receives your paper's text).

Model quotes must match a complete extracted sentence longer than 20 characters after whitespace normalization. Other quotes are marked `UNVERIFIED`. A match confirms the quotation only. Check the interpretation and attribution yourself. Offline high and medium labels indicate cue and section matches respectively.

## Limits
- Scanned PDFs need OCR first. Tables, figures and equations are not interpreted.
- Rules mode misses unusual phrasing and can include extra sentences.
- Unusual headings or layouts can give a wrong section label.

## Tests

Run `python -m pytest -q` from the project root. Model responses are simulated.

## Ideas for later
Merge duplicate directions across papers, cluster by theme, rank research gaps.

PDF reading uses PyMuPDF (AGPL licence); check this before choosing your repo's licence.

