# AI-only review and T4 retraining

**No fit met both 90% precision and 85% recall.** Keep the application defaults unchanged.

I used the [shared definition](ASSISTED.md) to classify 39 unique passages from 40 training records.
One negative appeared twice. The [AI decisions](ai_round1.json) yielded 10 positive records,
26 negatives and four abstentions on fragments or references lacking context. The importer
matched the fingerprint and withheld the abstentions. No human review was performed.
The source test labels were unchanged. These are previously evaluated test sets,
with different annotation definitions and only 16 biomedical test papers.

## Results

NLP has 23,205 sentences. Biomedical evaluation has 2,360 projected segments.
Intervals are 95% paper-bootstrap intervals from 1,000 draws. F1 change is in
percentage points relative to the [previous run](assisted_summary.json).

| Fit | Test | TP | FP | FN | TN | Precision % (CI) | Recall % (CI) | F1 % | F1 change |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint | NLP | 1634 | 737 | 835 | 19999 | 68.92 (66.69–71.01) | 66.18 (63.99–68.28) | 67.52 | +1.87 |
| Joint | Bio | 48 | 5 | 61 | 2246 | 90.57 (81.03–97.83) | 44.04 (25.52–65.52) | 59.26 | +1.39 |
| Bio | NLP | 1440 | 1182 | 1029 | 19554 | 54.92 (52.68–56.98) | 58.32 (56.01–60.52) | 56.57 | +1.46 |
| Bio | Bio | 65 | 12 | 44 | 2239 | 84.42 (73.33–93.85) | 59.63 (44.83–76.79) | 69.89 | −3.31 |
| NLP | NLP | 1746 | 1233 | 723 | 19503 | 58.61 (56.31–60.92) | 70.72 (68.38–72.85) | 64.10 | −1.39 |
| NLP | Bio | 16 | 33 | 93 | 2218 | 32.65 (17.05–78.95) | 14.68 (8.74–23.61) | 20.25 | +5.10 |

The joint model made 232 fewer false selections on NLP but missed 46 additional positives.
On biomedical segments it made 26 fewer false selections but missed nine additional positives.
Without any of the nine [cue words](ASSISTED.md), the joint model detected only 324 of
1,004 NLP positives and 19 of 64 biomedical positives. Implicit proposals remain difficult.
The joint development cutoff changed from 0.35 to 0.63. The chosen epoch and batch
composition also changed. These single-run differences cannot establish the causal
effect of the 36 AI-labeled records. Use the models for suggestions only.

## Reproduction

At commit 3fd30ff2d03731a40ee04591d8ed1dbf912d2111 use the [assisted setup](ASSISTED.md).
Run `python -m benchmarks.assisted_gpu --review benchmarks/ai_round1.json` with a fresh output folder.
The T4 run used PyTorch 2.7.1+cu126, scikit-learn 1.8.0 and 109,329,409 trainable parameters per fit.

| Fit | Training records | Positive | Epoch | Cutoff | Verified SHA-256 |
|---|---:|---:|---:|---:|---|
| Joint | 40012 | 5894 | 1 | 0.63 | 48c3c56e21c269234daab2a2dddddfbc00cfa8c6b8d1bc00e119036282f300ca |
| Bio | 4165 | 262 | 1 | 0.35 | 448983e148a267fe1bf43d752b6eb709f920f815e7f9de942def29ab9ade3293 |
| NLP | 35847 | 5632 | 2 | 0.11 | 9cc9416438f8720cb85dc18cb1851cbbf16bb771b658e856753f0be08009c521 |

All six error list lengths matched FP + FN with zero recorded evaluation errors.
The 1,320,371,791-byte ZIP passed integrity verification in temporary Colab storage.
Weights are not included in this repository.
