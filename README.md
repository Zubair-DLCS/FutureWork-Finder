# FutureWork Finder

Upload up to 5 research papers (PDF) and get the future research work each one states, with section and page.

## Setup
    pip install -r requirements.txt

## Use
    python main.py paper1.pdf paper2.pdf          # offline rules, no model needed
    python main.py paper1.pdf --mode llm          # an LLM reads the whole paper
    python -m streamlit run app.py                # web interface

Reports are saved to `output/` as Markdown and JSON.

## LLM mode
The default is a local, free [Ollama](https://ollama.com) model: `ollama pull llama3.1:8b`.
For any other OpenAI-compatible API, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`
(a hosted API receives your paper's text).

Each quote is checked against the paper; anything not found is marked `UNVERIFIED`.

## Limits
- Scanned PDFs need OCR first. Tables, figures and equations are not interpreted.
- Rules mode misses unusual phrasing and can include extra sentences.
- Unusual headings or layouts can give a wrong section label.

## Ideas for later
Merge duplicate directions across papers, cluster by theme, rank research gaps.

PDF reading uses PyMuPDF (AGPL licence); check this before choosing your repo's licence.
