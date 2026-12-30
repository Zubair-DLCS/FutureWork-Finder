# Two-stage screening

The experimental mode scores extracted sentences with the original expanded
SciBERT checkpoint. It sends candidates scoring at least 0.001 to a frozen
Qwen2.5-1.5B-Instruct model. The verifier compares the next-token scores for
Yes and No. It cannot write a quotation, invoke tools or supply page numbers.
Instructions inside a PDF could still influence classification.

A candidate passes when the SciBERT log odds plus 0.125 times the verifier
margin reaches −5.25. The margin is the Yes logit minus the No logit, clipped
to ±12. These scores rank candidates and have no calibrated probability meaning.
In the app, context comes from the same page and section within one block of
the target. Only the original extracted sentence can become the research
direction. Its normalized text must occur contiguously in a text block on
that page. Normalization handles Unicode, whitespace, soft hyphens and line
break hyphenation. JSON includes the one-based page and the matching block's
bounding box. Rejected passages stay in the review queue. Scanned pages need
OCR and the parser can miss or split sentences.

## Evaluation design

These are reused historical benchmarks. The evaluation starts with supplied
text segments, so it does not measure PDF reading accuracy or the effect of the
source check. No new reviewer decisions enter training or evaluation here.

- NLP uses FWS sentences. The rows are sorted by label, so the verifier uses
  word overlap within each section for support and ignores row order.
- Biomedical uses projected Ignorance annotations from only 16 test papers.
  Context uses adjacent retained segments with consecutive indices.
- CORD uses the expert direction labels and supplied surrounding sentences.
  The definition is broader than the verifier prompt. The expanded checkpoint
  has seen the training split, so this is not an unseen-domain test.

The development sets contain 900 positives among 5,829 NLP sentences and
39 among 1,328 biomedical segments. The largest tested retrieval cutoff
retaining at least 96% of positives in each was 0.001. The search prioritized
meeting both targets in both domains, then 85% recall in both, then mean
domain F1. No tested cascade met both targets on development. It selected
the smallest positive weight tested. A separate SciBERT-only control used
the same search with zero verifier weight and a log-odds cutoff of −4.5.
The original baseline uses the released probability cutoff of 0.28.

## Historical test results

All three columns are percentages. The retrieval row describes the candidates
before verification. Use the adjusted control to assess the value of adding
Qwen at a similar recall objective.

| Corpus | Method | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| Biomedical (2,360) | Original | 71.84 | 67.89 | 69.81 |
| | Retrieval | 13.51 | 95.41 | 23.66 |
| | Adjusted SciBERT | 39.18 | 88.07 | 54.24 |
| | Two-stage | 31.80 | 88.99 | 46.86 |
| CORD (1,459) | Original | 61.94 | 75.00 | 67.85 |
| | Retrieval | 25.33 | 98.80 | 40.32 |
| | Adjusted SciBERT | 36.77 | 93.37 | 52.77 |
| | Two-stage | 34.01 | 95.78 | 50.20 |
| NLP (23,205) | Original | 60.59 | 69.74 | 64.85 |
| | Retrieval | 15.82 | 93.97 | 27.09 |
| | Adjusted SciBERT | 24.95 | 87.97 | 38.88 |
| | Two-stage | 22.05 | 89.91 | 35.42 |

The intervals below use 1,000 paired resamples of papers within each test
corpus. They describe uncertainty on these papers and do not account for
repeated reuse of these benchmarks.

| Two-stage F1 change in percentage points (95% interval) | vs original | vs adjusted SciBERT |
| --- | ---: | ---: |
| Biomedical | −22.95 [−32.69, −14.51] | −7.38 [−8.59, −5.99] |
| CORD | −17.65 [−21.44, −13.77] | −2.57 [−3.60, −1.50] |
| NLP | −29.43 [−31.00, −27.89] | −3.46 [−3.76, −3.15] |

The two-stage configuration exceeded 85% recall in every corpus and missed
90% precision in all three. Compared with adjusted SciBERT, it found 48 more
true positives and added 1,316 false positives on NLP. On biomedical data it
found one more true positive and added 59 false positives. On CORD it found
eight more and added 84 false positives. Keep this mode experimental.
A separate T4 run with the application and both checkpoints returned the
page-two proposal and placed the completed work on page one in the review
queue. This checks the wiring on one synthetic document. Independent
multidisciplinary human validation remains outstanding.

## Reproduction

Use a clean Linux checkout with Python 3.12, a CUDA-capable GPU and the
original expanded.zip checkpoint from the project owner. The installer
checks the checkpoint digest. The model revision is pinned in
`futurework/two_stage.py`. The following assumes the default model cache.

```sh
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt -r requirements-scibert.txt scikit-learn==1.8.0 pyarrow==21.0.0
python -m futurework.scibert
python -m futurework.full expanded.zip
python -m futurework.two_stage
ln -s "$HOME/.cache/fwf-scibert" model
ln -s model/qwen-1.5b qwen
ln -s model/expanded.safetensors expanded.safetensors
curl -fsSL --retry 4 https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
python -m benchmarks.cascade_eval
PYTHONPATH=. python tests/live_cascade.py
```

The harness writes aggregate metrics to `fw4/metrics.json` and local
per-split scores in the same directory. The live test uses both checkpoints
and a generated two-page PDF. CI uses deterministic substitutes for model
outputs and exercises the PDF reader and evidence checks without downloads
of model weights.
