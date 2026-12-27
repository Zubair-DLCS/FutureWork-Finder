# SciBERT sentence-level evaluation

[Training run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52060460203) · [Training code](https://github.com/Zubair-DLCS/FutureWork-Finder/tree/50997a128c15932f7eb004b18e706bdedd901638) · [Counts and intervals](scibert_results.json) · [Baseline](scibert_baseline.json)

**The 90% precision and 85% recall target was missed.** None of the 990 development
combinations met both requirements. Epoch 6 and cutoff 0.67 yielded the highest development F1.
Use the optional model to suggest passages for review. Do not rely on it for automatic exclusion.

| Sentences | Method | TP | FP | FN | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Development | SciBERT | 684 | 115 | 216 | 85.61% | 76.00% | 80.52% |
| ACL | Rules | 925 | 407 | 1,544 | 69.44% | 37.46% | 48.67% |
| ACL | SciBERT | 1,651 | 1,014 | 818 | 61.95% | 66.87% | 64.32% |
| MultiCite | Rules | 16 | 8 | 48 | 66.67% | 25.00% | 36.36% |
| MultiCite | SciBERT | 19 | 4 | 45 | 82.61% | 29.69% | 43.68% |

Compared with rules on ACL, SciBERT found 726 more true positives and added 607 false positives.
The 95% intervals on ACL were 59.64–64.03% for precision and 64.79–68.94% for recall.
On MultiCite they were 66.67–96.00% and 19.40–41.82% respectively.
The gap between development and ACL shows that performance did not transfer reliably.
No test-based cutoff adjustment was made.

Adapter SHA-256 is `a448acc3c6a35b81a5f1393de834c8e85787725083cd66b8287c90832e1f70bd`.

## What was independent?

The [FWS data](https://github.com/xiangyi-njust/FWS) combine two human annotation efforts.
[Zhang et al., section 3 and Table 4](https://arxiv.org/pdf/2212.13860) describe the earlier
ACL collection from Hao et al. and the additional EMNLP and NAACL annotations.
SciBERT used no labeled ACL examples for fitting, threshold selection or checkpoint selection.
The existing hybrid model has seen some ACL papers, so it would be misleading to compare it
on this entire test set. The original rules provide a common baseline.

| Partition | IDs | Sentences | Positive |
|---|---:|---:|---:|
| EMNLP and NAACL training | 5,062 | 35,775 | 5,620 |
| EMNLP and NAACL development | 800 | 5,829 | 900 |
| ACL 2000–2015 evaluation | 3,141 | 23,205 | 2,469 |
| MultiCite transfer | 899 | 7,461 | 64 |

The ACL collection is separately annotated and bundled in the same release. Earlier project
evaluations used the corpus, so this is a holdout for the new model, not a first-use blind study.
The encoder may have encountered source articles during pretraining. The test uses provided
section names and sentence boundaries. It does not measure OCR, PDF parsing, surrounding context,
multi-paper clustering or whether subsequent work resolved a gap.

[MultiCite](https://arxiv.org/abs/2107.00414) is an external expert-labeled collection.
We apply the [existing transfer protocol](REPRODUCE.md) to citation-bearing sentences.
The label is future-work citation intent, which is narrower than the main task. A statement may
propose research while citing another paper for background. This can count as a false positive
under citation intent. The small number of positives limits precision of the estimates.
We do not pool the datasets.

## Fitting and measurement

- Group by paper ID and reserve all ACL IDs beginning with p. In the existing SHA-256 order,
  select the first 800 eligible d and n IDs for development and the rest for training.
  Drop ten whole groups with normalized sentence overlap across partitions. Check exact
  normalized matches only. Paraphrases or alternate versions may remain.
- Normalize capitalization and disrupt label ordering as in [the original protocol](README.md).
  Encode each sentence and section as a pair with a combined 96-token cap. The frozen
  [uncased SciBERT](https://huggingface.co/allenai/scibert_scivocab_uncased) computes
  the final attention CLS state and mean of non-padding final states. Caching these two
  vectors in FP16 is independent of labels. No vocabulary or normalization is learned from test data.
- Fine-tune the final CLS feed-forward path with a rank-four update to its output projection,
  the intermediate bias and output layer normalization. Concatenate the adapted CLS state
  with the frozen mean for a binary head. This is parameter-efficient fine-tuning.
  The remaining encoder weights stay fixed. Training uses PyTorch seed 2026, ten epochs,
  AdamW at 0.001, batches of 128 and unweighted binary cross-entropy.
- Select on development data over cutoffs 0.01 through 0.99. Prefer checkpoints and cutoffs
  satisfying both targets, then maximize F1. Evaluate the saved half-precision parameters.
  Keep the same cutoff for both tests. Each prediction must match the exact labeled sentence
  index. Count all negatives and missed positives. Use micro totals and 1,000 bootstrap
  resamples of whole paper groups for 95% percentile intervals.
- The bundled adapter stores only learned parameters as base64-encoded safetensors plus
  epoch and threshold. No article text or base checkpoint is bundled.

## Reproduction

Select **SciBERT benchmark** in GitHub Actions and run manually, or use the following
commands from the project root with Bash and Python 3.12. The local version uses one shard.
The recorded run uses 12 shards for parallel CPU encoding. Different hardware and padding
can introduce numerical differences. The script writes new results in the project root
without overwriting the bundled adapter.

```bash
bash benchmarks/scibert_setup.sh
python -m benchmarks.encode_scibert 0 1
python -m benchmarks.train_scibert 1
python -m benchmarks.scibert_baseline
```

The workflow stores intermediate tensors for one day. The final artifact contains the adapter
and aggregate metrics. For inference, see the [setup instructions](../README.md#optional-scibert-setup).
