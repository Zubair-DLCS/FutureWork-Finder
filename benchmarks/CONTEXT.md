# Full context BERT evaluation

[Training run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52062091175) · [Training code](https://github.com/Zubair-DLCS/FutureWork-Finder/tree/ed22ca95fe865bd2bcc123044157654b6eac4d95) · [Counts, development history and hashes](context_results.json)

**Neither test met 90% precision and 85% recall.** Epoch four at a cutoff of 0.49
maximized development F1. None of the 396 epoch and cutoff combinations met both
targets on development. Keep the model experimental.

| Evaluation | Method | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Development | Context BERT | 678 | 118 | 222 | 85.18% | 75.33% | 79.95% |
| ACL | Rules | 925 | 407 | 1,544 | 69.44% | 37.46% | 48.67% |
| ACL | [SciBERT](SCIBERT.md) | 1,651 | 1,014 | 818 | 61.95% | 66.87% | 64.32% |
| ACL | Context BERT | 1,595 | 834 | 874 | 65.66% | 64.60% | 65.13% |
| Biomedicine | Rules | 33 | 2 | 389 | 94.29% | 7.82% | 14.44% |
| Biomedicine | Context BERT | 41 | 78 | 381 | 34.45% | 9.72% | 15.16% |

On the same 23,205 ACL sentences, Context BERT produced 180 fewer false positives
and missed 56 more positives than SciBERT. F1 increased by 0.81 percentage points.
This comparison does not establish a statistically significant improvement. On the biomedical
corpus the model missed 381 positive segments and made 78 false selections. It cannot
reliably screen out papers or substitute for manual review.

| Context BERT test | 95% precision interval | 95% recall interval |
|---|---:|---:|
| ACL | 63.34–67.76% | 62.52–66.75% |
| Biomedicine | 19.73–56.00% | 5.72–15.95% |

All 4,369,665 parameters were trainable. Training used 43,229 examples across 5,960
groups, including 5,684 positives. The 7,461 MultiCite examples from 899 groups
contributed 64 positives. One additional FWS training group was removed by the
biomedical overlap check. Each of epochs two through four replayed 1,894 mined negatives.
Development used 5,829 examples from 800 papers.

## What changed

The earlier SciBERT experiment trained selected parameters in the final layer. This run
updates all parameters in [Google BERT Tiny](https://huggingface.co/google/bert_uncased_L-2_H-128_A-2)
and the binary classification head. The two-layer, 128-dimensional encoder makes full
backpropagation practical on CPU. Encoder size, pretraining, training data and features all
change together, so this comparison cannot isolate the effect of full fine-tuning.

The target occupies the first segment with a 72-token limit. The second segment contains
the section title and up to one related sentence, together limited to 32 tokens. We select
the highest token overlap divided by combined vocabulary size within the same section,
excluding duplicates and breaking ties by text hash. Without overlap we use only the section.
For MultiCite the group is the citing article and for the biomedical corpus it is the article
without section boundaries. Context may be distant. The FWS release sorts rows by label,
so treating nearby rows as adjacent sentences would leak the answer. Only the target
sentence can appear as evidence. Long sentences may lose information during truncation.

## Training and validation

- Start from [the previous paper-level split](SCIBERT.md) with EMNLP and NAACL for fitting
  and development. Keep all ACL articles aside. Retain the capitalization and shuffle controls.
- Add [MultiCite](https://arxiv.org/abs/2107.00414) expert annotations to training using the
  [existing transfer mapping](REPRODUCE.md). They describe future-work citation intent.
  This is a narrower, potentially noisy auxiliary signal. MultiCite is no longer a test set.
  Exclude whole training and development groups with any exact normalized biomedical match.
  Exact matching cannot rule out paraphrases, alternate editions or pretraining exposure.
- Fit for four epochs with seed 2026, batches of 64 and AdamW. Use learning rates of 0.00005
  for the encoder and 0.0003 for the head, binary cross-entropy and gradient clipping at 1.
  Check that all trainable parameters receive gradients. After each of the first three
  epochs, rank original human negatives by predicted positive score. Repeat the top negatives
  once in the next epoch, with count equal to one third of the number of training positives.
  No evaluation examples participate in mining.
- Search cutoffs from 0.01 through 0.99 per epoch on development only. Prefer the joint
  precision and recall target, then maximum F1. Reload the saved model before measuring
  both test sets with a single cutoff. Count exact sentence indices and report micro totals.
  Percentile intervals use 1,000 bootstrap resamples by paper.

## Test scope

**ACL** is a separately annotated conference collection from the same [FWS release](https://arxiv.org/pdf/2212.13860).
It was used in the previous evaluation. It measures transfer within NLP and is not a new blind test.

**Biomedicine** uses the 60 complete text files and gold annotations in the
[Ignorance corpus](https://github.com/UCDenver-ccp/Ignorance-Question-Work/tree/f3b6b7f6da9836f89ba16219bbe60551ac96bcad/0_Gold_Standard_Annotation).
The [annotation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8508177/) focuses on statements
about gaps in knowledge. We verify source offsets and map each cue labeled future_work or a
direct subclass in the provided ontology to the sentence containing its first span. Ignore
empty annotation nodes. Split at line breaks and terminal punctuation followed by space
and an uppercase letter or digit. Include headings and fragments. Of 8,284 segments,
807 have fewer than four whitespace-separated words. None of those 807 contain a positive cue.
The 422 positive segments occur across 51 articles. Unmarked segments count as negatives.
These are human cue annotations projected onto sentence boundaries. Recommendations and
implicit proposals can be treated differently than in FWS. Do not combine the two scores.

These benchmarks start from supplied text. They do not validate PDF parsing, topic grouping,
or conclusions about whether later research resolved a gap.

## Reproduce

Run the Full context BERT workflow manually or use Python 3.12 and Bash in a fresh checkout.

```bash
bash benchmarks/context_setup.sh
python -u -m benchmarks.train_context
```

The output directory is context-model and the local report is context_results.json.
Use a separate checkout to avoid replacing an installed checkpoint. Hardware and library
differences may affect results. The workflow uploads both outputs and no corpus text.
