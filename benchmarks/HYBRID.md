# Hybrid extraction benchmark

27 December 2026 · [Evaluated code](https://github.com/Zubair-DLCS/FutureWork-Finder/commit/ff9f0b7a70cc0b3f4f4216e835c591ea49a52d96) · [Protocol and data sources](REPRODUCE.md)

**The automatic extractor did not establish 90% precision and 85% recall together at sentence level.** Use Hybrid offline to prioritize reading. Check the original paper before accepting a finding or ruling out future work.

## Human-labeled future-work sentences

The FWS holdout has 11,571 sentences from 1,590 IDs, disjoint from classifier training and development. It comes from the same corpus as training. The earlier baseline had already been measured on this corpus.

| Extractor | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original rules | 681 | 166 | 900 | 80.40% | 43.07% | 56.10% |
| Hybrid offline | 1,066 | 237 | 515 | 81.81% | 67.43% | 73.93% |

Hybrid offline found 385 additional positives at the cost of 71 additional false positives. F1 rose by 17.83 percentage points (paired 95% bootstrap interval 15.64 to 20.37). Precision had a 95% interval of 79.51–84.18% and recall 64.59–70.29%.

- The first pass retained 1,506 of 1,581 positives in 7,370 candidates. This gives 95.26% recall at only 20.43% precision.
- Strong intent selections alone recovered 826 positives out of 886 selections. Precision was 93.23%, but recall was just 52.25%.
- Of the 515 missed positives, 75 never reached the candidate pool and 440 appeared only in the review queue. Queue entries are excluded from automatic findings.
- Flagging papers with any future work reached 91.12% precision and 85.43% recall. Only 720 of the 865 positive IDs had an actual correct sentence match (83.24%). In 19 positive IDs, the system flagged only incorrect sentences.

[Offline results](offline_results.json) · [Stage counts](diagnostics.json)

### Same 100 held-out IDs, with and without Ollama

This paired subset contains 750 sentences and 90 positives. All 100 requests at the paper level completed without extraction errors.

| Method | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Rules | 38 | 9 | 52 | 80.85% | 42.22% | 55.47% |
| Hybrid offline | 65 | 14 | 25 | 82.28% | 72.22% | 76.92% |
| Hybrid + Ollama | 74 | 93 | 16 | 44.31% | 82.22% | 57.59% |

The contextual mode found nine more positives than offline hybrid but added 79 false positives. Its source checks prevent free-form quotation generation. They cannot establish that a real sentence proposes future work. The original label-sorted corpus required shuffling and does not provide natural preceding-sentence order.

[Paired results](paired_results.json) · [Prediction indices](paired_predictions.json) · [Live jobs](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/51978949805)

## Original PDF check

The same 188 available papers from the [earlier 200-ID audit](RESULTS.md) opened successfully. Twelve files were unavailable. There were 200 labeled positives across 104 IDs.

| Stage | Earlier version | Hybrid offline |
|---|---:|---:|
| Reader preserved the normalized sentence | 169 / 200 | 172 / 200 |
| Exact recovery in selected passages | 71 / 200 | 102 / 200 |
| Recovery allowing a longer enclosing passage | 74 / 200 | 106 / 200 |

Exact recovery rose from 35.50% to 51.00%. Of 313 returned passages, 192 had no strict match to the annotated sections. Full-text precision and page accuracy remain unknown. These files are a regression test, not new evidence of generalization.

## MultiCite transfer check

MultiCite labels the purpose of citations. After overlap filtering, 7,461 citation sentences across 899 groups remained. Both methods recovered 16 of 64 positives (25% recall). Precision declined from 66.67% to 59.26% with three additional false positives. The task differs from future-work extraction. Results are reported separately.

## Independent ACL 2024 papers

The papers postdate the training corpus. The coding assistant assigned provisional labels before reading predictions. No human adjudication was available. The scores cover parsed conclusion and future-work passages only. They omit proposals lost during parsing or elsewhere in a paper.

### Additional sample frozen before review

Of 50 newly sampled papers, 46 produced 304 eligible passages. Four had no matching section and none were excluded for FWS overlap. The offline default detected 17 of the 29 positives. It found the same number as the rules and added three false positives. F1 fell 3.85 percentage points (paired 95% interval −8.57 to 0). This small check shows that the FWS gain did not reproduce consistently.

| Method | Precision | Recall | F1 |
|---|---:|---:|---:|
| Original rules | 80.95% | 58.62% | 68.00% |
| Hybrid offline | 70.83% | 58.62% | 64.15% |

[Locked results](locked_results.json) · [Provisional labels](locked_labels.json)

### Diagnostic sample used for parser and prompt checks

Of 100 papers, 98 produced 549 eligible passages. There were 62 provisional positives. One normalized row also appeared in FWS, the heading “Limitations.” The parser was exposed to some layouts and the Ollama prompt was revised after an earlier pilot. Treat these as diagnostic results.

| Method | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Original rules | 30 | 13 | 32 | 69.77% | 48.39% | 57.14% |
| Hybrid offline | 44 | 15 | 18 | 74.58% | 70.97% | 72.73% |
| Hybrid + Ollama | 53 | 74 | 9 | 41.73% | 85.48% | 56.08% |

An early unconstrained response failed the live ID check. A subsequent [pilot](acl24_initial.json) used a list of IDs and achieved only 22.84% precision. Its most frequent exact answer was the example pair in the prompt. The revised workflow removes example IDs and requires one verdict per candidate. Its higher recall still comes with too many false positives.

[ACL results](acl24_results.json) · [Prediction indices](acl24_predictions.json) · [Live jobs](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/51978949663)

## Use in reviews

Neither method should automatically exclude a paper from a systematic review. Inspect the source passages and check discussion, limitations and appendices manually. The next validation needs independently annotated, complete recent papers. Clustering quality, research novelty and whether later publications close a gap are outside these measurements.
