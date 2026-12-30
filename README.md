# FutureWork Finder

Upload up to 5 research papers (PDF) and get the future research work each one states, with section and page.

## Experimental two-stage screening

After installing **Full SciBERT · Expanded** as described below, run
`python -m futurework.two_stage` to download the pinned Qwen2.5-1.5B-Instruct
verifier (about 3 GB). Restart Streamlit and choose **SciBERT + Qwen
(experimental)** or run `python main.py paper.pdf --mode two-stage`.
The models run locally. CPU verification can be slow and requires several GB of RAM.

This option prioritizes finding more candidates and produces many false positives.
Use it only with manual review. Check the page and section, including the rejected
passages in the JSON. Hybrid offline remains the default.
See [the evaluation and reproduction guide](benchmarks/CASCADE.md).

## Windows setup and sentence review

Download **FutureWork-Install.cmd** using the GitHub file page's **Download raw file**
button. Save it in a normal folder and double-click it. Keep its window open.
On first use it checks for Python 3.12 or 3.13. If neither is available it requests
Python 3.12 from Windows Package Manager for the current account. Windows may
prompt for confirmation. Internet access is needed for installation. App files and
the virtual environment live in a revision-specific folder under
`%LOCALAPPDATA%\FutureWorkFinder`. The launcher uses a pinned source revision.
Restart it to reopen the installed app. Close the console to stop the server.

Choose **Review sentences** in the sidebar. Extract the ZIP assigned to you,
open A.csv or B.csv, then select Yes, No or Uncertain. An uncertain decision
requires a note. The next pending item appears automatically. Download progress
before closing the tab or changing files. Reopen that CSV to resume. Preserve
the original file name when returning decisions. Keep reviewer answers private.

## Full SciBERT on CPU

Hybrid offline stays selected by default. For the optional full models, place
expanded.zip or control.zip from the project owner's draft release beside the
Windows launcher before running it. Do not extract the ZIP. The launcher also
accepts full-expanded.zip and full-control.zip from Actions. It verifies the
checkpoint and downloads the extra CPU packages and base model. Allow several
GB for setup. Draft downloads require repository write access. No weights are
embedded in the launcher.

For manual setup, follow the SciBERT setup below and run
`python -m futurework.full expanded.zip` or `python -m futurework.full control.zip`.
Choose **Full SciBERT · Expanded** or **Full SciBERT · Control** in the app.
The CLI modes are `full-expanded` and `full-control`. Both score every extracted
sentence using the same section context as training and preserve below-cutoff
sentences in JSON. The development cutoffs are 0.28 and 0.54 respectively.
The [evaluation](benchmarks/EXPERT.md) does not support automatic exclusion.

The estimated field is a keyword hint for each paper. It requires two distinct
matches, lists ties and shows the matched terms. It never switches models.
PDF reading filters short recurring page margins and handles common abbreviations.
Check page evidence, especially on scans, multi-column pages or split sentences.

## Start on Windows

Install Python 3.12 or 3.13. Download the repository ZIP, extract it and double-click
`Start-Windows.cmd`. It creates a virtual environment, checks dependencies using
pip and starts the local browser interface. Internet access is needed for setup.
Keep the window open while using the app. Press Ctrl+C to stop.

Choose one to five searchable PDFs, keep Hybrid offline selected and click Analyze papers.
Download Markdown for reading or JSON for further analysis. Changing the files
or extraction method clears the current results. Web reports stay in the session.

## Manual setup
    pip install -r requirements.txt

## Use
    python main.py paper1.pdf paper2.pdf          # hybrid offline
    python main.py paper1.pdf --mode hybrid-llm  # contextual review with Ollama
    python main.py paper1.pdf --mode rerank     # MiniLM retrieval and local SciBERT ranking
    python main.py paper1.pdf --mode semantic    # experimental, requires Ollama embeddings and chat
    python main.py paper1.pdf --mode scibert     # optional local transformer
    python main.py paper1.pdf --mode context     # fully fine-tuned context BERT
    python main.py paper1.pdf --mode rules       # original rules baseline
    python main.py paper1.pdf --mode llm         # legacy free-text output
    python -m streamlit run app.py                # web interface

CLI reports are saved to `output/` as Markdown and JSON.

## How the hybrid modes work

Use **Hybrid offline** for routine screening. In the human-labeled paired test, adding Ollama found nine extra future-work sentences and added 79 false positives. Read the [benchmark report](benchmarks/HYBRID.md) before relying on these selections.

**Hybrid offline** is the default. It applies a bundled sparse logistic regression
classifier to English sentences. It combines learned weights, planned actions,
time cues, prior sentences and section names. A heading alone cannot promote a
sentence. No training, separate model download or API key is needed.

**Hybrid + Ollama** keeps strong matches and sends uncertain candidates with
nearby context to the configured server. The model selects sentence IDs from
a constrained list. The software rejects unknown IDs or malformed replies.
Quotations, page numbers and section names come directly from the reader.
A selected sentence can still be a false positive. Check the original PDF.

Expand **Other passages to check** for lower-ranked possibilities. This review
queue stays separate from automatic findings, recurring themes and Markdown.
The per-paper JSON includes it as `review_queue`. Scores rank passages and
are not calibrated probabilities. Consult [the hybrid benchmark](benchmarks/HYBRID.md)
before using the tool in a research workflow.

## Optional SciBERT setup

For the CPU version, run these commands from the project directory with Python 3.12.
On Windows after the first launcher run, activate its environment with
`.venv\Scripts\activate.bat` in Command Prompt before installing.

```sh
python -m pip install -r requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-scibert.txt
python -m futurework.scibert
python -m pytest -q tests/live_scibert.py
```

Setup downloads about 442 MB of SciBERT files and verifies SHA-256 hashes.
The default location is `~/.cache/fwf-scibert`. Set `FWF_SCIBERT_DIR` to change it.
Restart the app and choose **SciBERT**. Inference runs locally on CPU and may take
longer than Hybrid offline. Each selection preserves the original sentence and page.
Scores are classifier outputs, not calibrated confidence estimates.
See [sentence-level evaluation](benchmarks/SCIBERT.md) for limits.

## Field-specific screening

After the SciBERT setup, select **SciBERT · NLP** or **SciBERT · Biomedical**.
Use `python main.py paper.pdf --mode domain-nlp` or `--mode domain-bio` on the command line.
These experimental modes score every extracted sentence locally. The JSON includes
rejected text for review. Check [results and limitations](benchmarks/DOMAIN.md)
before using the output in a literature review.

## Optional Context BERT setup

Install the Python dependencies using the first three commands under SciBERT setup.
Context BERT has its own checkpoint. Download the **context-model** ZIP from the
[training run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52062091175)
while signed in to GitHub. Place it in the project directory and run

```sh
python -m futurework.context context-model.zip
python -m pytest -q tests/live_context.py
```

The installer verifies every file against the published hashes before installation.
Restart Streamlit and choose **Context BERT**. It uses the section heading and a related
sentence when available. The supporting sentence may be elsewhere in the section.
The model runs locally. It returns the target sentence with its page and section.
Review the [cross-domain results and limitations](benchmarks/CONTEXT.md) before use.
GitHub Actions artifacts expire. The training workflow can regenerate a local model.

## Supervised reranking

Choose **Semantic + SciBERT** for experimental ranking. Biomedical recall was only 3.67%.
Requires the optional SciBERT setup and an embedding server. See the
[setup, data handling and evaluation](benchmarks/RERANK.md) before use.

## Semantic research intent

The pilot had low precision. For manual exploration only, select **Semantic + Ollama** for meaning-based retrieval, nearby PDF context and source-only verification. See [setup and evaluation](benchmarks/SEMANTIC.md) before sending paper text to the configured server.

## Assisted training

[Methods and evaluation](benchmarks/ASSISTED.md) · [GPU notebook](benchmarks/Assisted_GPU.ipynb)

The experimental trainer uses out-of-fold predictions to select a small review queue.
It excludes pending decisions and keeps both evaluation sets separate.

## Human review and source benchmarks

See the [review protocol and measured baselines](benchmarks/HUMAN_REVIEW.md).
On Windows, run `Review-Windows.cmd` to prepare local, blinded reviewer sheets.
The source labels have different definitions. Keep the review files private.

## Full-sized SciBERT experiment

See the [two-domain pilot](benchmarks/FULL_SCIBERT.md) for a GPU notebook,
the separate CPU reference and the labeling limitations. This is an experimental
training pipeline. It does not replace the extractors in the app.

## Setting up Ollama

Install Ollama, run `ollama pull llama3.1:8b` and keep the service running.
On Windows, open `Start-Windows.cmd`, select **Hybrid + Ollama** and verify
the displayed server before consenting. Online publication search remains optional.
Other providers must support JSON Schema response formats for hybrid review.

## Model configuration
The default is a local, free [Ollama](https://ollama.com) model: `ollama pull llama3.1:8b`.
For any other OpenAI-compatible API, set `LLM_BASE_URL`, `LLM_MODEL` and `LLM_API_KEY`
(a hosted API receives your paper's text).

In the legacy model mode only, model quotes must match a complete extracted sentence longer than 20 characters after whitespace normalization. Other quotes are marked `UNVERIFIED`. A match confirms the quotation only. Check the interpretation and attribution yourself. Legacy rule labels high and medium labels indicate cue and section matches respectively.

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
It also checks live selection of a source ID by the hybrid reviewer. The standard test suite does not require a running model.


## Expert-labeled evaluation

See the [matched training and evaluation report](benchmarks/EXPERT.md) for
the CORD-19 research-direction labels, held-out papers and lexical controls.
These are research experiments. The application default is unchanged.

## Independent review packet

The [review guide](benchmarks/FRESH.md) covers 2,040 unlabeled sentences
from 48 papers. Run the Fresh paper review packet workflow to reproduce
the two blank worksheets, source credits and offline adjudication tool.

## Compare independently reviewed training batches

Select **Compare reviews** in the sidebar. Load completed A.csv and B.csv from
the same training batch (140 or 817 sentences). Preserve IDs, text and row
order. The tool checks each worksheet against the original assignment.
It cannot establish that reviewers worked independently.

Download the agreement report. Rates use only pairs where both readers chose
a binary answer. All disagreements and uncertain answers go to a blank
adjudicate.csv. A third reader should open that file in **Review sentences**
and give a reason for every decision. Keep the filename beginning with
adjudicate. Return the completed CSV to **Compare reviews** for export.
Unresolved labels are null. Keep the original decision files for audit.
The two JSON exports are training-only. These samples cannot establish
precision or recall on independent papers.
