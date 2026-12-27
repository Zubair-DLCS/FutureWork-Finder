# Assisted sentence labeling and full SciBERT

[Run in Colab](https://colab.research.google.com/github/Zubair-DLCS/FutureWork-Finder/blob/feature/assisted-training/benchmarks/Assisted_GPU.ipynb) · [Source audit](HUMAN_REVIEW.md) · [Selection audit](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52104972794)

## Measured GPU results

Rows are percentages for precision, recall and F1. NLP uses sentences and biomedical evaluation uses projected segments.

| Fit | Test | Epoch | Cutoff | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| joint | nlp | 2 | 0.35 | 1680 | 969 | 789 | 19767 | 63.42 | 68.04 | 65.65 |
| joint | bio | 2 | 0.35 | 57 | 31 | 52 | 2220 | 64.77 | 52.29 | 57.87 |
| nlp | nlp | 2 | 0.36 | 1721 | 1066 | 748 | 19670 | 61.75 | 69.7 | 65.49 |
| nlp | bio | 2 | 0.36 | 10 | 13 | 99 | 2238 | 43.48 | 9.17 | 15.15 |
| bio | nlp | 1 | 0.53 | 1437 | 1309 | 1032 | 19427 | 52.33 | 58.2 | 55.11 |
| bio | bio | 1 | 0.53 | 71 | 14 | 38 | 2237 | 83.53 | 65.14 | 73.2 |

### Joint model errors

Length and cue presence are two separate partitions of the same examples. Short means fewer than 15 whitespace-separated words. Cue words are future, further, next, plan, intend, will, should, needed and warranted. No threshold was selected using these strata.

| Test | Group | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| nlp | cue | 1334 | 354 | 131 | 1159 | 79.03 | 91.06 | 84.62 |
| nlp | no_cue | 346 | 615 | 658 | 18608 | 36.0 | 34.46 | 35.22 |
| nlp | short | 263 | 140 | 154 | 3977 | 65.26 | 63.07 | 64.15 |
| nlp | long | 1417 | 829 | 635 | 15790 | 63.09 | 69.05 | 65.94 |
| bio | cue | 32 | 18 | 13 | 40 | 64.0 | 71.11 | 67.37 |
| bio | no_cue | 25 | 13 | 39 | 2180 | 65.79 | 39.06 | 49.02 |
| bio | short | 1 | 2 | 7 | 651 | 33.33 | 12.5 | 18.18 |
| bio | long | 56 | 29 | 45 | 1569 | 65.88 | 55.45 | 60.22 |

### Interpretation

No model reached both 90% precision and 85% recall. The joint fit used 39,976
records including 5,884 positives. There were 2,723 NLP and 195 biomedical
disagreements with source labels. The 40 reserved records contained 39 distinct
passages. No reviewer decisions entered the measured fits.

- Of the 789 missed NLP positives, 658 lacked all nine cue words. The joint model
  found 346 of 1,004 positives without cues and 1,334 of 1,465 with cues. It also
  produced 354 false positives with cues. Keyword presence alone cannot decide intent.
- In biomedicine the joint fit missed 39 of 64 positives without cues. The NLP-only
  model missed 99 of 109 biomedical positives overall. This transfer result is
  consistent with differences in task definition, domain and sampling.
- The biomedical fit yielded 71 true positives and 14 false positives in its own
  field. Relative to the joint fit this yielded 14 more true positives and 17
  fewer false positives. The test contains only 16 biomedical papers. The
  biomedical fit's 95% paper-bootstrap intervals were 71.60–92.52% for precision
  and 47.59–85.59% for recall.
- On the same NLP split the joint fit increased F1 from the TF-IDF baseline's
  64.23% to 65.65%. It retrieved 134 additional positives and made 170 additional
  false selections. This is a descriptive comparison. The pilot had a different
  test population and should not be used as a matched baseline.

[Aggregate metrics, checkpoint hashes and intervals](assisted_summary.json) ·
[Machine suggestions without text](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52104972794/artifacts/17973733389)

The training environment verified all three model hashes, six error list lengths
and the archive CRCs. Weights are not stored in Git. To recompute the tables run
`python -m benchmarks.assisted_report benchmarks/assisted_summary.json`.
The report checks every confusion matrix against the source split and both
error partitions. Confidence intervals use 1,000 bootstrap draws by paper ID.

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
