# Semantic retrieval with a supervised SciBERT reranker

## Run the experiment

Complete the [SciBERT setup](../README.md#optional-scibert-setup) first.
Use Python 3.12 with the same environment as the app. Start Ollama and run
the following commands from the repository root.

```sh
ollama pull all-minilm
python -m streamlit run app.py
```

Choose **Semantic + SciBERT**, check the embedding server, then consent to
processing. For CLI use, `python main.py paper.pdf --mode rerank` sends text
to the configured embedding endpoint immediately. The default is local Ollama.
Every extracted sentence contributes up to 1,200 characters. If LLM_BASE_URL
points to a remote service, confirm permission to send the text there.
FWF_EMBED_MODEL sets the embedding model. The benchmark used all-minilm.
The reranker runs locally and makes no generative model requests.

## How the scores work

- Keep the [semantic retrieval](SEMANTIC.md) rules fixed. The sparse intent
  classifier and contrastive similarity nominate candidates.
- Apply the [supervised SciBERT adapter](SCIBERT.md) to each candidate's text
  and section. This is the adapter shipped with the project. The separate
  full-parameter Colab weights are unnecessary. The cutoff stays at 0.67,
  selected previously on development papers. Scores are ranking signals,
  not calibrated confidence estimates.
- Sort highest score first, preserving source order for ties. Return original
  extracted wording, page, section, block ID and zero-based source index.
  JSON includes the model score, intent score, cosine similarity and margin.
  Retrieved passages below the cutoff go to the review queue. Unretrieved
  passages are absent. Check the full paper for omissions.
- PDF blocks preserve locations. The adapter uses the target sentence and
  section only. Unlike the generative verifier, it does not read neighbors.
  Hybrid offline remains the default. The earlier verifier is retained for
  comparisons.

## Evaluation design

[Full evaluation](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52228810640) ·
[Tests and PDF audit](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52228910470)

The scoring workflow partitions by paper, checks the MiniLM digest against the
previous run and verifies SciBERT files. It scores retrieved sentences in batches
and rejoins predictions by original row ID. The report includes missed retrievals
as false negatives and checks the partition keys against both source datasets.

The comparison with Qwen2.5 uses the same deterministic samples of 60 NLP
papers and three biomedical papers. The original verifier ran only on that
sample. The two full datasets have different annotation rules. Biomedical
labels are projected from cue spans. Scores are exploratory because earlier
experiments examined these papers. The intervals are percentile estimates
from 1,000 paper-level bootstrap draws. Three papers cannot establish reliable
cross-domain generalization.

## Measured results

**Neither field met both targets.** Use this for exploratory ranking only.
The biomedical test had 109 positives. Only six passages were selected and
105 positives were missed. Do not use this mode for biomedical exclusion.

[Counts and intervals](rerank_summary.json) · [Previous verifier](SEMANTIC.md)

| Full evaluation | Units | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| NLP sentences | 23,205 | 1,649 | 1,006 | 820 | 62.11% | 66.79% | 64.36% |
| Biomedical segments | 2,360 | 4 | 2 | 105 | 66.67% | 3.67% | 6.96% |

| Fixed sample | Method | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| NLP, 420 sentences | Qwen | 38 | 161 | 19 | 19.10% | 66.67% | 29.69% |
| NLP, 420 sentences | SciBERT | 40 | 18 | 17 | 68.97% | 70.18% | 69.57% |
| Biomedical, 754 segments | Qwen | 12 | 94 | 21 | 11.32% | 36.36% | 17.27% |
| Biomedical, 754 segments | SciBERT | 2 | 0 | 31 | 100% | 6.06% | 11.43% |

Retrieval confusion counts matched the previous audit in both full and sampled sets.
On the NLP sample the reranker removed 143 false positives on net and retrieved
two more positives than Qwen. Biomedical sample precision rests on two predictions.
On the full biomedical test, retrieval missed 53 positives and the reranker
discarded another 52. Even retaining every retrieved positive would have yielded
only 51.38% recall. A cutoff change alone cannot meet the 85% recall target.

The [standalone SciBERT adapter](SCIBERT.md) previously reached 61.95% precision
and 66.87% recall on the same 23,205 NLP sentences. Semantic filtering offers
little improvement over standalone SciBERT here.

## Original PDF audit

Across the same five ACL PDFs, three selections matched their source records and
normalized page text. Another 235 candidates went into the review queue. All three
selections fell outside the labeled text. The only labeled positive was missed.
Only 23 of 37 labeled rows matched a parsed sentence, so the PDF audit cannot
estimate full-paper precision. Reproduce using
`python -m benchmarks.semantic_pdf --mode rerank` with fws.csv in the repository root.
