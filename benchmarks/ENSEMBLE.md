# Frozen two-model benchmark

This experiment combines the two [retrained checkpoints](IMPLICIT.md).
The application defaults are unchanged. The public workflow requires no
review files and prints only prediction fingerprints for the two splits.

## Development protocol

The local command below consumes a private CSV containing the frozen
development IDs, paper IDs, labels (0, 1 or U) and trained scores in
`control_trained_score` and `expanded_trained_score`. Keep labels off GitHub.

```sh
python -m benchmarks.ensemble /private/path/to/validation.csv
```

Exclude U. Compute one weighted arithmetic mean per sentence. Sweep control
weights from 0.1 through 0.9 in increments of 0.1 and use the remaining
weight for expanded. Score both endpoints separately. Compare all distinct
inclusive cutoffs, counting tied scores together.

- Balanced maximizes F1, breaking ties by precision.
- Precision maximizes recall among settings reaching 90% precision, breaking
  ties by precision. This is the policy used for the frozen candidate.
- Recall maximizes precision among settings reaching 85% recall, breaking
  ties by recall.

Remaining ties prefer equal weights, then higher cutoffs. A fold without a
feasible setting prevents reporting a pooled score for that policy. In each
of eight folds the code selects both weights and threshold on seven papers
and predicts the eighth. The pooled metrics evaluate the selection procedure.
They do not estimate the performance of a single fixed cutoff on new papers.
The same development data informed earlier design and review decisions.

## Frozen candidate

The test candidate uses 20% control and 80% expanded. Classify as positive
when the mean is at least 0.8102680444717407. These constants were committed
before the public run. Do not change them after seeing independent labels.

Use Python 3.12 and a clean checkout. Download the ensemble checkpoint
archive from the run below, then use the following commands in the repository.

```sh
bash benchmarks/domain_setup.sh
python -m pip install pyarrow==21.0.0
ln -s "$HOME/.cache/fwf-scibert" model
unzip ensemble-checkpoints.zip -d model
python -m benchmarks.frozen_ensemble
```

The script verifies both checkpoint digests and paper hashes, then prints a
SHA-256 digest of sorted ID and binary prediction pairs. No test labels enter
selection. If the source text or the model changes, investigate before scoring.
Complete both blind reader sheets independently. Use the test-only coordinator
to reconcile disagreements and unresolved items, then run locally with the
published test digest. The evaluator checks the fingerprint and all 756 IDs,
and excludes unresolved decisions from reported metrics.

## Verified run

[Workflow and checkpoint archive](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/53130583286)
at commit 35f11e37fd217006211502cc99d5193a9a981cb5. The archive has a
90-day retention setting. All 88 tests passed. The development fingerprint
also matched the private reconstruction from previously recorded scores.
One of 756 test targets exceeded the 192-token budget and used the
predefined head and tail representation.

- Development (327) `84dd6094603029128e1035f75c1a6a7daf60271cc79d7bb36d0878ff5b7ff517`
- Test (756) `b351630a0adf5fee21e131c94c6c75fa72cc862bb797feff9f43a04304aa0186`

```sh
python -m benchmarks.frozen_ensemble /private/path/to/reviewed.json b351630a0adf5fee21e131c94c6c75fa72cc862bb797feff9f43a04304aa0186
```
