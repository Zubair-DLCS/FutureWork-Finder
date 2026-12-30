# Training with unanimous AI decisions

[Experiment run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52747810736)
on 30 December 2026. The application defaults and all human worksheets remain unchanged.

## Protocol

Only the 957 fresh training sentences from 24 papers entered the voting stage.
The manifest check reads the entire packet to verify integrity. No predictions
are made on the 327 fresh development or 756 fresh test sentences.

* A character SVM learned from FWS training papers.
* Word logistic regression learned from biomedical and CORD training papers.
* The verified expanded SciBERT CPU model used both source families and paper context.

The first two fits use disjoint sources. SciBERT shares training data with each,
so three votes do not constitute three independent human judgments.
The two lexical classifiers use balanced class weights. Margins are not probabilities.
Require unanimity at the 0.28 SciBERT cutoff and zero lexical boundaries.
Exclude SciBERT probabilities inside (0.10, 0.60), SVM absolute margins below
0.15 and logistic absolute margins below 0.30.

| Outcome | Sentences |
|---|---:|
| Positive | 31 |
| Negative | 665 |
| Split vote | 181 |
| Unanimous with low confidence | 80 |

All 109,329,409 parameters were updated for one CPU epoch using the first two
groups only, AdamW at 0.000002, batch size 16, seed 2026 and unchanged cutoff.
The 261 excluded sentences remain in paper context without contributing labels.
Consensus favors easy examples and reproduces some teacher errors. Only 4.45%
of the accepted examples were positive. Loss on these examples cannot establish accuracy.

## Evaluation and reproduction

Require a positive lower bound for the paired F1 improvement on the reserved
CORD development split and no historical F1 regression to promote the model.
Evaluate the 90% precision and 85% recall targets separately. The reserved sample
uses a broader definition that includes some speculation. It has now been used
and must not be described as unseen in later comparisons. Historical benchmarks
were evaluated previously. Biomedical units are segments with projected labels.

See the [workflow](../.github/workflows/consensus.yml) for the exact inputs,
environment and commands. The original Actions artifacts have limited retention.
After expiry, restore identical archived files to the same directories and verify
the expanded checkpoint and packet against the repository hashes.
Run the eight NLP partitions once each and pipe their combined log lines to
`python -m benchmarks.consensus_totals`. Pool counts before calculating metrics.
The paired comparison resamples whole papers 1,000 times.

For a coordinator-only audit, use the training environment with candidate.json
from the candidate artifact and run `python -m benchmarks.consensus_audit`.
The export to fresh-private/consensus.csv requires the original decision digest.
Keep it away from readers until adjudication is complete. It contains no human votes.

## Results in percent

| Set | Units | Base P | Base R | Base F1 | New P | New R | New F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| cord_dev | 284 | 57.53 | 64.62 | 60.87 | 61.4 | 53.85 | 57.38 |
| cord_test | 1459 | 61.94 | 75 | 67.85 | 68.99 | 65.66 | 67.28 |
| bio_test | 2360 | 71.84 | 67.89 | 69.81 | 73.91 | 62.39 | 67.66 |
| nlp_test | 23205 | 60.59 | 69.74 | 64.85 | 65.61 | 67.15 | 66.37 |

**Keep the current model.** The reserved set paired F1 change was −3.49 points
(95% interval −10.08 to +2.01). There is no clear gain. Precision increased
on all four sets while recall fell on all four. Only NLP improved in F1.
No set reached both targets. The [counts](consensus_results.json) compare
against the [original CPU run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52293959547)
on historical tests and a fresh inference pass for the reserved set.
Prioritize independent annotations of all training papers before further fitting.
