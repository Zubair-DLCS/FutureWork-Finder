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

## Research gap review (web app)

1. Analyze up to five English-language papers. Byte-identical uploads are rejected.
   Review each group's passages, section labels and PDF page numbers. Check that
   different versions of one paper are not counted as independent sources.
2. Enter the publication year for each source in a group. Optionally exclude
   known DOIs. A search starts in January after the latest source year.
   Same-year work and papers between the earliest and latest sources are excluded.
3. Select a direction, refine its terms and click **Search Crossref**.
   Each click sends that query and search parameters to Crossref. Do not put
   confidential text in the query. Offline grouping requires no network access.
4. Inspect each DOI and read the full paper. Compare population, method, setting
   and outcome before recording your decision and notes. Repeat for other groups.
5. Export the gap review as Markdown or JSON before leaving the session.
   A new analysis, changing files, mode, years or exclusions resets reviews.
   Repeating a search replaces that group's results and notes.

### How to interpret results

Groups use source quotes, excluding unverified model output. English stop words,
simple plural handling and a few acronym expansions normalize the terms.
Each new member needs two shared topic terms and at least 0.55 Sørensen–Dice
similarity with every member. Recurrence counts distinct uploaded files.
Grouping is order-sensitive and can miss paraphrases or combine unrelated ideas.

The app screens the first 20 Crossref results per query. Only dated journal
articles, proceedings articles and posted content with a DOI are eligible.
Posted content can include preprints. The app uses Crossref's issued date.
It filters duplicate DOIs and requires topic overlap. A possible follow-up
requires a reporting phrase and at least two shared terms in one abstract
sentence, covering at least 70% of each source's topic terms. Simple uncertainty
and negation filters suppress some misleading matches. Query-only matches from
sparse passages cannot qualify as evidence. A result may still be unrelated.

Incomplete indexing, absent abstracts and vocabulary differences limit recall.
No automatic verdict establishes that a gap is open or closed. The app does
not fetch full texts. The CLI continues to export per-paper findings only.

PDF reading uses PyMuPDF (AGPL licence); check this before choosing your repo's licence.


## Live Ollama integration test

Start Ollama on localhost, run `ollama pull llama3.1:8b`, then run
`python -m pytest -vs tests/live_ollama.py` from the project root.
The test deliberately ignores LLM environment overrides. It uses generated
PDFs to check the CLI, a negative control, Streamlit consent, two-paper
extraction, exact quotes, source locations and recurrence. It does not send
personal PDFs or contact Crossref. The separate Live Ollama workflow runs
these checks with a local Ollama container on an Ubuntu GitHub Actions runner.
The standard test suite does not require a running model.
