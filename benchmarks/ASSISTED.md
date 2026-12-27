# Assisted sentence labeling and full SciBERT

[Run in Colab](https://colab.research.google.com/github/Zubair-DLCS/FutureWork-Finder/blob/feature/assisted-training/benchmarks/Assisted_GPU.ipynb) · [Source audit](HUMAN_REVIEW.md) · [Selection audit](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52104972794)

## Common review definition

A positive passage proposes or recommends a specific study, extension, experiment
or analysis still to be done. Count a concrete investigation even when the word
“future” is absent. Mark findings, clinical advice, vague intentions, bare headings
and limitations without a research action negative. Use U when the supplied text
is incomplete or its intent depends on missing context. The same rule applies
in both fields. A cue alone does not establish a proposal.

The two source corpora retain their own labels. FWS labels sentences and the
biomedical loader maps annotated cue spans to segments. A common review rule
only harmonizes records actually reviewed. The rest remain noisy supervision.

## Selection and fitting

1. Use the 40,016 training records from the [source splits](source_results.json).
   Assign each paper to one of five folds by SHA-256 of its ID modulo five.
   Within each field, fit a TF-IDF word unigram and bigram logistic classifier
   (C=8, minimum document frequency 2) on four folds. Remove texts overlapping
   the fifth fold before fitting. Score the fifth fold and repeat for each fold.
   The 0.50 decision boundary is for triage. Scores are not calibrated certainty.
2. Select six strongest disagreements per original class and eight additional
   near-boundary examples per field. Reserve those records. For the remainder,
   use source labels and weight disagreements by 0.65 and agreements by 1.0.
   The weight and review budget are exploratory choices. This can discount
   genuinely difficult examples. There is no matched ablation attributing
   performance changes to weighting alone.
3. Fine-tune all 109,329,409 parameters in each of three independent fits.
   Use seed 2026, two epochs, length-bucketed batches of 32, mixed precision,
   AdamW, gradient clipping at 1, encoder rate 2e-5 and head rate 2e-4.
   Select the epoch and cutoff from 0.01 to 0.99 on development data.
   Prefer both targets, then F1. Each single-field fit uses only its own
   source for annotation, fitting and model selection. Test labels never
   enter threshold selection. Combined development scores are weighted by
   the number of records, so NLP has more influence.
4. Keep historical test scores separate. Prior runs examined these papers.
   They are held out from this fit, but are not an untouched replication.
   A confirmatory study needs new papers with independent human labels.

## Reproduction and the reviewed round

The initial run used commit `02d35a4779126c03f1683b768a8c96165d844df1`.
The notebook also supports the later private JSON importer. It defaults to the
unreviewed fit. To incorporate decisions set apply_review to true. The browser
form collapses identical text, then exports one decision per record.
Verify the digest and all IDs before including decisions. Uncertain items remain
excluded. A single review does not replace dual independent adjudication.

For local use, follow the [data and model setup](HUMAN_REVIEW.md) then install
scikit-learn==1.8.0. Keep the exported decisions and output folders private.

```bash
python -m benchmarks.assisted_gpu
python -m benchmarks.assisted_gpu --review FutureWork-Decisions.json --output assisted-reviewed
```

Use a fresh output folder per run. The local review CSV can also be generated with
`python -m benchmarks.assist`. Do not put this file or reviewer decisions into Git.
Machine suggestions contain IDs and scores, never the source text. The reviewed
model is experimental and must not be used to exclude studies automatically.
