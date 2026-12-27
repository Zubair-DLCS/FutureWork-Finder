# Semantic retrieval and research intent

The optional **Semantic + Ollama** mode retrieves candidate passages by meaning and
asks the language model to verify research intent. Use it to prioritize reading.
Check the extracted wording and the surrounding PDF page before citing it.

## Run locally

Start Ollama and retrieve both models. The benchmark used the smaller chat model
below. These PowerShell settings apply to the current terminal.

```powershell
ollama pull all-minilm
ollama pull qwen2.5:1.5b
$env:FWF_EMBED_MODEL = "all-minilm"
$env:LLM_MODEL = "qwen2.5:1.5b"
python -m streamlit run app.py
```

Choose **Semantic + Ollama**, verify the server and model, then consent to processing.
For the command line, use `python main.py paper.pdf --mode semantic` in the same
terminal. The CLI sends the text immediately. The existing Windows launcher and
other modes retain their defaults. With no overrides the chat model is llama3.1:8b.
The configured server must support OpenAI-compatible embeddings and structured chat.
It receives text from **every extracted sentence** plus context for selected candidates.
The default endpoint is localhost. Confirm permission before sending private papers
to any remote endpoint. No cloud credentials are required for local Ollama.

## How to interpret a result

1. PyMuPDF extracts page text blocks in layout order. A block serves as an
   approximation of a paragraph. Section and page boundaries constrain context.
   Columns, tables, line breaks and split paragraphs can still create errors.
2. The retriever compares sentence embeddings against five proposals and five
   counterexamples. It uses the first 1,200 characters of each sentence for embedding.
   It admits a semantic match when positive cosine similarity reaches 0.24 and
   exceeds negative similarity by 0.025. The existing sparse classifier can also
   nominate candidates through its rules or a score of 0.12 or more. These are
   exploratory screening thresholds. Similarity and margin are not probabilities.
3. The verifier receives up to eight targets at once with up to 400 characters
   on each side from the same PDF block. A concrete research action is required.
   General hopes, completed research and clinical guidance alone do not qualify.
   Oversized rows stay in the review queue. The response must match the exact
   target IDs and verdict vocabulary. Malformed output produces a paper error.
4. The program uses the original sentence record for quote, section, page and
   source index. The model cannot supply replacement text. The wording reflects
   PDF extraction, including normalization of whitespace and hyphenation.
   Model rejection and lack of retrieval can both miss relevant material.
   Rejected candidates remain in JSON. Unretrieved sentences are absent.

## Evaluation design

[Live run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52123571467) ·
[Regression tests](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52123689318)

Run `python -m benchmarks.semantic_eval` with both models running and the
[source data](HUMAN_REVIEW.md) available. The output includes three separate
measurements per field. Full retrieval counts measure which labels survive the
candidate filter. The fixed sample compares the same papers before and after
model review. Order by SHA-256 of the string semantic-v1: followed by the paper ID.
Take the first 60 NLP papers and first three biomedical articles. No sampling by
label or prediction. The verifier is CPU-intensive, so this is a pilot.

The NLP corpus lost its original order, and neither benchmark retains PDF block
locations. The audit disables neighbor context rather than inventing adjacency.
The PDF smoke test checks the complete path on a generated example. It cannot
measure effectiveness on original layouts. Neither corpus is a new validation set.
Biomedical labels mark projected cues and differ from NLP sentence labels.
The sparse classifier predates these runs. Test-set independence has not been
established for all components. Do not compare the pilot directly with full
SciBERT results or pool the fields.
