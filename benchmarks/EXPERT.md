# Adding expert research-direction labels

The [Scientific Challenges and Directions dataset](https://huggingface.co/datasets/DanL/scientific-challenges-and-directions-dataset)
by [Lahav et al.](https://arxiv.org/abs/2108.13751) supplies an external evaluation
and additional training examples. It covers CORD-19 literature. The second label
marks directions, including some hypotheses and speculation. A challenge alone
does not qualify. This is broader than the [project rubric](HUMAN_REVIEW.md).
The biomedical source uses cues projected onto segments. Keep metrics separate.
This experiment adds a source within existing subject areas. It does not establish
performance in unrelated fields.

## Design

| Source | Training units | Training positives | Test units | Test positives |
|---|---:|---:|---:|---:|
| FWS | 35,783 | 5,601 | 23,205 | 2,469 |
| Ignorance | 4,109 | 273 | 2,360 | 109 |
| Scientific Challenges and Directions | 1,151 | 261 | 1,459 | 332 |

Use original labels only. Drop ambiguous label groups and keep one copy of
consistent duplicate text within each training set. Preserve the existing
paper splits. Screen new data against historical paper identifiers, PMC IDs
and normalized text. This cannot rule out paraphrases or different identifiers
for the same work. Use the published expert splits, reserving all 284 development
sentences for future work. Verify source hashes before decoding the Parquet files.
The two models in each pair share the historical development set of 7,157 units.
Choose a global cutoff on that set. Prefer meeting 90% precision and 85% recall,
then maximize F1. The 39,892-example control and 41,043-example expanded fit
both use equal weights. Additional training data also changes the number and
composition of gradient updates. One seed cannot quantify run-to-run variance.

## Reproduce

Use the Expert corpus audit workflow for the lexical controls. The pipeline
uses word unigrams and bigrams with logistic regression. Paired F1 differences
use 1,000 bootstrap draws of papers. Previously inspected historical test sets
remain exploratory. The new test set evaluates the source definition.

The [Colab notebook](https://colab.research.google.com/github/Zubair-DLCS/FutureWork-Finder/blob/b68cbd7385d030d30772a4a657cb090141eb635f/benchmarks/Expert_GPU.ipynb)
pins training code to 04836cc1edf2c2a2114f46cd5b628f28983cffcb. Each fit starts
from the same pretrained SciBERT weights, trains all 109,329,409 parameters
for two epochs and restores the development-selected checkpoint. The ZIP
contains both checkpoints, error indices, environment and metrics. No Drive
mount is required. Keep the app default unchanged pending independent review.

## Matched lexical comparison

[Verified workflow](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52278626981)
and [full counts](expert_baseline.json). The control cutoff was 0.47 and the
expanded cutoff was 0.48. Changes and paired 95% intervals are in percentage points.

| Test | Control F1 | Expanded precision | Expanded recall | Expanded F1 | Change (interval) |
|---|---:|---:|---:|---:|---:|
| NLP | 64.63% | 66.95% | 61.12% | 63.90% | −0.73 (−1.35 to −0.15) |
| Biomedical | 30.67% | 54.39% | 28.44% | 37.35% | +6.68 (−1.58 to +10.94) |
| CORD-19 | 33.41% | 67.44% | 34.94% | 46.03% | +12.62 (+8.72 to +16.96) |

The added source improved performance most on its own test set. The biomedical
interval includes zero. NLP F1 declined slightly. These estimates apply only
to logistic regression.

## Full-size CPU replication

The [isolated training workflow](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52278798111)
runs each arm on a separate CPU runner. It uses full precision, 32 examples
per batch and two epochs. Each job exports weights and a metrics file for
seven days. Check the SHA-256 in the metrics file before using the checkpoint.

## Full SciBERT on Tesla T4

Both GPU fits completed on 28 December 2026. The notebook verified the SHA-256
of both saved checkpoints, all six error counts and the ZIP integrity before
export (874,845,029 bytes). These are the GPU results, independent of the
optional CPU replication. Intervals are 95% paper bootstrap intervals for F1.

| Model | Test | TP | FP | FN | Precision | Recall | F1 (interval) |
|---|---|---:|---:|---:|---:|---:|---:|
| Control | NLP | 1680 | 924 | 789 | 64.52% | 68.04% | 66.23% (64.33–67.97) |
| Expanded | NLP | 1648 | 824 | 821 | 66.67% | 66.75% | 66.71% (64.88–68.41) |
| Control | Biomedical | 59 | 21 | 50 | 73.75% | 54.13% | 62.43% (43.27–80.90) |
| Expanded | Biomedical | 66 | 23 | 43 | 74.16% | 60.55% | 66.67% (50.79–81.90) |
| Control | CORD-19 | 114 | 66 | 218 | 63.33% | 34.34% | 44.53% (39.16–49.70) |
| Expanded | CORD-19 | 261 | 207 | 71 | 55.77% | 78.61% | 65.25% (61.36–69.24) |

**Neither model met both targets.** On CORD-19 the expanded model found 147
more positives but also selected 141 more negatives. On NLP it removed 100
false positives while losing 32 true positives. On the 16 biomedical test papers
it found seven more positives with two more false positives. The gains in F1
are descriptive. These separate intervals do not test the paired difference.
The previous joint GPU model reached 67.52% F1 on NLP and the biomedical
specialist reached 69.89% on biomedical segments. This experiment did not
surpass either figure. Retain human screening and test on fresh papers labeled
under one shared definition before using automatic exclusions.
