# Field-specific SciBERT screening

Complete the [SciBERT setup](../README.md#optional-scibert-setup) and choose
**SciBERT · NLP** or **SciBERT · Biomedical**. Run mixed collections separately.
The CLI equivalents are `python main.py paper.pdf --mode domain-nlp` and
`python main.py paper.pdf --mode domain-bio`. Both use local CPU inference.
Hybrid offline remains the default.

The PDF reader skips references and can split or join sentences incorrectly.
Every sentence it returns receives a score using its text and section, truncated
to 96 tokens in total. The score is for ranking. Treat every selection as a
candidate to check against the page. JSON includes source indices, exact extracted
text, scores and cutoffs. It also contains every rejected sentence in review_queue,
so handle that download like the original paper.

## Evaluation design

The [training run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52230455053)
uses frozen SciBERT features on CPU and updates the last feed-forward bias, output
normalization, rank-four update and classification head. This is adapter training.
It uses the [existing source splits](source_results.json) and [AI review](AI_ROUND1.md).
NLP labels come from FWS. Biomedical labels project annotated future-work cues
onto segments. The two annotation schemes differ. No additional human judgments
were obtained. Previous experiments examined these test papers, so these are
exploratory comparisons. Neither field supplies an untouched confirmation set.

1. Keep papers and normalized sentences separate across splits. Within each
   training field, quarantine text with an uncertain or contradictory label.
   Keep one copy of each remaining normalized sentence.
2. Use five paper folds and a TF-IDF logistic classifier to identify source
   disagreements within training. Exclude matching text from each fold's fit.
   Previously AI-reviewed records receive ordinary weight.
3. Fit a control with equal weights and an alternative with double loss on
   disagreements in either direction. Use seed 2026 and eight epochs per fit.
   Choose the epoch, cutoff and variant on development data. Prefer meeting
   both targets, then higher F1. Break exact variant ties in favor of the control.
4. Evaluate both variants against both test fields. The [full results](domain_results.json)
   include confusion counts and percentile intervals from 1,000 paper bootstrap
   draws. Only 16 biomedical papers contributed to the test. The intervals do
   not capture label uncertainty or variation across training seeds.

## Reproduction and review

Run the Domain SciBERT training workflow on a clean checkout. Each encoding job
stores a shard with a matching source manifest digest. The fit job reconstructs
the original order and exports two adapter JSON files and the score report.
For local replication on Linux, run `bash benchmarks/domain_setup.sh`,
`python -m benchmarks.domain_fit 0 1`, then `python -m benchmarks.domain_fit fit 1`
in a fresh working folder at the repository root. Batch padding may vary with
shard count. To match CI, use eight parts numbered 0 through 7 and fit with 8.
Keep private review files and encoded features local.

After setup, run `python -m benchmarks.domain_review prepare` for a new training-only
review. Give each reader their own file in domain-private/readers. Follow the
[shared rubric](HUMAN_REVIEW.md). Repeat with compare and then finish after
adjudication. The tool selects up to 25 unique cases per field, original label
and agreement status. It prioritizes strong disagreements and samples agreements
by ID. This intentionally enriched sample cannot estimate population accuracy.
The reviewed.json output is for a subsequent training round and is never silently
incorporated into these results.

## Findings

**Neither selected model reached 90% precision and 85% recall.** The equal-weight
models won on development F1 in both fields. The dev array in the JSON contains
target attainment, F1, precision, recall and threshold, all on a 0–1 scale.

| Training field | Weight | Epoch | Cutoff | Dev F1 | Test field | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| NLP | Equal | 5 | 0.49 | 80.61% | NLP | 1,644 | 1,042 | 825 | 61.21% | 66.59% | 63.78% |
| NLP | Double on errors | 8 | 0.35 | 80.18% | NLP | 1,714 | 1,281 | 755 | 57.23% | 69.42% | 62.74% |
| Biomedical | Equal | 7 | 0.21 | 63.53% | Biomedical | 49 | 16 | 60 | 75.38% | 44.95% | 56.32% |
| Biomedical | Double on errors | 7 | 0.35 | 63.41% | Biomedical | 48 | 13 | 61 | 78.69% | 44.04% | 56.47% |
| NLP | Equal | 5 | 0.49 | 80.61% | Biomedical | 5 | 3 | 104 | 62.50% | 4.59% | 8.55% |
| Biomedical | Equal | 7 | 0.21 | 63.53% | NLP | 1,466 | 1,196 | 1,003 | 55.07% | 59.38% | 57.14% |

NLP training kept 35,780 rows after setting aside 66 rows with conflicting labels
and five in uncertain groups. Biomedical training removed 56 duplicate rows,
leaving 4,109. The error-weighted run emphasized 1,996 positive and 679 negative
NLP examples, but only two negative and 180 positive biomedical examples. This
imbalance limits what the latter run tells us about reducing false positives.

Compared with [PR #10](RERANK.md), the selected NLP model found five fewer
positives and made 36 more false selections. Biomedical detections rose from
4 to 49 and false selections from 2 to 16. Both training and retrieval changed,
so this comparison cannot isolate the effect of domain specialization.
The [previous full-model experiment](AI_ROUND1.md) achieved 67.52% F1 with
joint training on the NLP test and 69.89% F1 with biomedical training on
the biomedical test. Both exceed the corresponding adapter scores. Avoid
automatic exclusions. Use independent human review on fresh papers before
claiming reliable performance across fields.

## Application checks

The [inference workflow](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52232046204)
passed 59 tests and two additional tests using actual adapters through the CLI
and Streamlit. Running `python -m benchmarks.semantic_pdf --mode domain-nlp` on
five ACL PDFs accounted for all 772 extracted sentences exactly once. The three
selections matched their normalized page text and 769 went to the review queue.
Only 32 of 37 labeled rows matched parsed sentences. All three selections were
outside the annotated subset and the single labeled positive was missed. The
audit verifies provenance and exposes a miss. It cannot establish PDF precision.
