# How often does FutureWork Finder recover proposed research?

**26 December 2026 · [Application commit](https://github.com/Zubair-DLCS/FutureWork-Finder/commit/022f58a98108dc534afe59ca40c0220b5450180c) · [Scoring protocol](README.md) · [Machine-readable results](summary.json)**

The offline rules found **3,812 of 9,009** labeled future-work sentences. They missed 5,197. Use this version to prioritize passages for reading. An empty result offers little assurance that a paper contains no future directions.

## All labeled sections

The public [FWS corpus](https://github.com/xiangyi-njust/FWS) covers selected sections of historical NLP papers. The [authors' Table 4](https://arxiv.org/abs/2212.13860) reports 9,013 chapters from a source collection of 10,032 papers. We evaluated the 9,013 distinct IDs present in the released recognition file. The input here is text with section names. The full-PDF check below measures a different task.

| Metric | Offline rules | 95% bootstrap interval |
|---|---:|---:|
| Precision | 75.63% | 72.92–78.56% |
| Recall | 42.31% | 41.22–43.38% |
| F1 | 54.27% | 53.10–55.45% |

There were 1,228 false positives and 54,659 true negatives. Accuracy was 90.10%. A classifier that rejects every sentence would already reach 86.12% because only 13.88% are positive. Precision and recall are more useful for screening.

At the ID level, 3,338 of 4,845 positive IDs received at least one flag (68.90%). This counts the presence of a flag even when it points at the wrong sentence.

### What a confidence label tells the reviewer

| Selection method | True positives | False positives | Precision |
|---|---:|---:|---:|
| Explicit cue, labeled high | 3,513 | 257 | 93.18% |
| Section heading alone, labeled medium | 299 | 971 | 23.54% |

The heading rule contributed 79.07% of false positives. Prioritize explicit cues during review. Removing the heading rule outright would lose another 299 correct sentences.

## Paired comparison on 60 IDs

The same 406 sentences, including 61 labeled positives, went to both extractors. All six jobs of [the final run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/51974197351) completed. This is a test of annotated sections, not full-document LLM performance.

| Method | Correct selections | False positives | Missed | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| Offline rules | 24 | 15 | 37 | 61.54% | 39.34% | 48.00% | 87.19% |
| Llama 3.1 8B via Ollama | 40 | 38 | 21 | 51.28% | 65.57% | 57.55% | 85.47% |

Ollama returned 16 more correct sentences and 23 more false positives in total. F1 was 9.55 percentage points higher, with a paired 95% bootstrap interval of −6.39 to +23.98 points. The interval includes zero. This sample does not establish that the model has higher F1 across papers. Compare the two rows here directly, since the larger corpus contains a different mix of passages.

Of 78 exact model quotations, 38 were labeled negative. A verified quotation confirms text correspondence only. A further 46 suggestions failed exact source verification and were excluded from selections. They remain visible in the application. A mismatch can reflect transcription or paraphrasing as well as unsupported text. There were no inference errors on the 60 IDs.

All six jobs used the same model digest, `46e0c10c039e019119339687c3c1757cc81b9da49709a3b3924863ba87ca666e`, with Ollama 0.12.3 and temperature zero. Only the final normalized run was scored. Two earlier attempts had container startup failures. The final workflow retries connection resets. It also removes the corpus's label-correlated capitalization and ordering. Shuffling reduces natural context. Exposure to these public papers during model pretraining is unknown.

## Original PDF check

Of 200 fixed IDs, 188 returned PDFs at their direct ACL Anthology URLs. Twelve returned HTTP 404 and were excluded without replacement. All retrieved PDFs were readable. Across 1,360 labeled sentences, 200 were positive, spread across 104 IDs.

| Stage | Labeled positives recovered | Recall |
|---|---:|---:|
| PDF reader alone, normalized whole sentence | 169 / 200 | 84.50% |
| PDF reader plus offline rules, normalized whole sentence | 71 / 200 | 35.50% |
| PDF reader plus offline rules, accepting a sentence inside a longer passage | 74 / 200 | 37.00% |
| Offline rules given the annotated text for those same IDs | 72 / 200 | 36.00% |

The reader preserved 169 positives as separate sentences. The rules selected 71 of them, leaving 98 readable positives unselected. For 31 positives, strict alignment failed before selection. Layout, segmentation, transcription and ID discrepancies can all affect alignment. Eight PDFs had no exact matches to any labeled sentence. They remain in the denominator.

Of 259 proposed passages, 156 had no strict match to the annotated rows. As the annotation covers only selected sections, these are unscored. Full-document precision and page-number accuracy remain unknown.

## What to improve first

1. Investigate the 98 intact but missed sentences. Test candidate changes on a fresh paper-level holdout.
2. Require sentence evidence before promoting a heading-only match. Keep the section visible for manual reading.
3. Audit the eight PDFs with no matching rows before attributing every mismatch to PDF parsing.
4. Evaluate on recent, independently labeled full papers from additional fields before using this tool for systematic exclusion.

The tests do not establish factual correctness of generated paraphrases, novelty, successful grouping of research gaps or coverage of subsequent publications. No source PDFs or copied corpus text are stored in this branch.
