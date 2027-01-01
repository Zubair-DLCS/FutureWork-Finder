# Longer targets and implicit research proposals

This experiment compares each frozen SciBERT checkpoint with two variants.
The first increases the target budget from 72 to 192 WordPiece tokens with
unchanged weights. The second continues training all parameters once on
a subset of the original public training data. Both use the same 32-token
support budget and section-based context as the original model. If a target
exceeds 192 tokens the encoder keeps the first and last 96. All 327 public
development targets fit, including four longer than 72 tokens.

## Training design

Each run draws 976 examples from its original training pool with seed 2027.
The control uses FWS and projected biomedical labels. Expanded also includes
CORD direction labels. Draws can differ between runs. Retain the source
labels and exclude duplicate normalized targets and development matches.
The source definitions differ, so these examples only approximate the
project's review rubric.

| Training group | Examples |
| --- | ---: |
| Positive without the standalone word “future” | 256 |
| Positive with “future” | 64 |
| Negative with “future” | 48 |
| Negative containing another selected cue | 256 |
| Other negative | 352 |

The 48 available negatives with “future” fill only half the requested quota.
The code does not duplicate examples to fill it. Absence of “future” is a
proxy for implicit phrasing. It can also include direct proposals such as
“We plan to compare…”. The run changes the sample mix and performs additional
updates together. It cannot isolate a causal effect of the sampling rule.

## Reproduction

Use Python 3.12 in a clean checkout. Put the two original verified checkpoint
files in the normal SciBERT cache after installing the base model. The
repository verifies the checkpoint digests before training.

```sh
bash benchmarks/domain_setup.sh
python -m pip install pyarrow==21.0.0
python -m futurework.full control.zip
python -m futurework.full expanded.zip
ln -s "$HOME/.cache/fwf-scibert" model
python -m pytest -q tests/test_implicit.py tests/test_fresh.py
python -u -m benchmarks.implicit control
python -u -m benchmarks.implicit expanded
```

Run each model for one pass with batches of up to 16, AdamW learning rates
of 0.000003 for the encoder and 0.00002 for the head, and gradient norm
clipping at 1. The saved checkpoint needs the longer encoding described
above. The existing application does not automatically install it.

The runner reconstructs eight open-access development papers directly from
PMC and checks content hashes. Output scores follow sorted sentence IDs.
Verify the SHA-256 of the concatenated IDs against ORDER before joining
predictions locally. Use the existing 0.54 control and 0.28 expanded cutoffs.
No reviewer decisions are used by the runner. The separate 756-sentence test
set stays reserved. This experiment follows an earlier development error
audit, so new independent review is still required.

## Verified artifacts

The [two CPU jobs](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/53092886859)
verified every tensor after export, reloaded each model and scored all
327 development rows. The workflow retains model archives for seven days.
SHA-256 values below refer to the uncompressed safetensors files.

| Model | SHA-256 |
| --- | --- |
| Control | e2891c0904cac56778a34c9d388e18fa3e95fb6891a9505aa13bb05c422efa6c |
| Expanded | 61905ee8f7be262d05efd5129dc72577198cadc0df317b5866f0feee242b23bd |
