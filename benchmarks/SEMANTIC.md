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

## Results with all-minilm and Qwen2.5 1.5B

**Keep this mode experimental.** The verifier rejected some non-proposals but
retained many false positives. Neither sample met 90% precision and 85% recall.
[Counts, model digests and paper-bootstrap intervals](semantic_summary.json)

| Field | Stage | Units | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| NLP | All candidates | 23,205 | 2,320 | 13,940 | 149 | 14.27% | 93.97% | 24.77% |
| NLP | Sample candidates | 420 | 54 | 257 | 3 | 17.36% | 94.74% | 29.35% |
| NLP | Sample after review | 420 | 38 | 161 | 19 | 19.10% | 66.67% | 29.69% |
| Biomedical | All candidates | 2,360 | 56 | 688 | 53 | 7.53% | 51.38% | 13.13% |
| Biomedical | Sample candidates | 754 | 14 | 138 | 19 | 9.21% | 42.42% | 15.14% |
| Biomedical | Sample after review | 754 | 12 | 94 | 21 | 11.32% | 36.36% | 17.27% |

In NLP, retrieval admitted 16,260 of 23,205 sentences. On the paired sample the
verifier discarded 96 false positives and 16 true positives. In biomedicine,
retrieval alone missed 53 of 109 positives. Even a perfect second stage could
only reach 51.38% recall there without broadening retrieval. No extraction errors
were recorded in the audit. The three biomedical papers in the verifier sample
are too few for generalization.

## PDF checks

The generated smoke test selected the proposed Arabic-language experiment and
left the completed English-language evaluation in the review queue.

The [original PDF run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52123849456)
used the first five ACL IDs in the source loader's deterministic hash order.
Across 1,229 extracted sentences, all 154 selected items matched their source
records and normalized page text. This measures provenance only. The verifier
left 84 retrieved passages in the review queue. The dataset labeled only 37
rows in these papers and only 23 matched a parsed sentence exactly after
normalization. The one labeled positive was found, but 136 selected quotes
were outside the labeled text. Full-paper precision cannot be estimated from
these labels. Reproduce with `python -m benchmarks.semantic_pdf`.

The next evaluation should compare the existing sparse filter with semantic
retrieval on identical papers and use independently labeled complete paragraphs.
Keep thresholds and prompts fixed after development and before a new test.
