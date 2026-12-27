# Full SciBERT transfer pilot

[CPU reference](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52064395108) · [Frozen code](https://github.com/Zubair-DLCS/FutureWork-Finder/tree/8ba8fd5971431524e588355c571893999ee7138c)

## Colab GPU results

**Neither field met 90% precision and 85% recall in the original-label evaluation.**
The joint model used 176 AI-labeled examples (26 positive) from 68 papers. Validation
on 47 examples (8 positive) selected epoch 3 and threshold 0.84. The threshold
was frozen before testing. The original labels differ across fields. Biomedical
counts measure projected cues. All 16 biomedical test papers also appear in the pilot.
This evaluation excludes fit and development papers but does not provide an independent
replication of the pilot. No field had a second consistently human-labeled test set in this run.

| Original labels | Papers | Units | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| NLP sentences | 3,097 | 22,930 | 1,619 | 1,107 | 823 | 19,381 | 59.39% | 66.30% | 62.65% |
| Biomedical segments | 16 | 2,360 | 17 | 4 | 92 | 2,247 | 80.95% | 15.60% | 26.15% |

Paper bootstrap 95% intervals for precision, recall and F1 were 57.07–61.75%,
64.22–68.55% and 60.67–64.53% in NLP and 62.50–100%, 7.27–28.57% and
13.01–43.14% in biomedicine. Both evaluations reported zero errors.

### GPU pilot on enriched AI annotations

| Train → test | Epoch | Cutoff | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Joint → NLP | 3 | 0.84 | 7 | 0 | 4 | 27 | 100% | 63.64% | 77.78% |
| Joint → biomedical | 3 | 0.84 | 6 | 0 | 5 | 35 | 100% | 54.55% | 70.59% |
| Biomedical → NLP | 3 | 0.08 | 11 | 5 | 0 | 22 | 68.75% | 100% | 81.48% |
| NLP → biomedical | 2 | 0.51 | 5 | 0 | 6 | 35 | 100% | 45.45% | 62.50% |

[Executed notebook](https://github.com/Zubair-DLCS/FutureWork-Finder/blob/878cbeadc9b622520a2b60156fa50d2fc73007f4/benchmarks/SciBERT_GPU.ipynb)
pinned training commit `6414126d24399148b23723d4b93d34143462b6cb`.
All three fits trained 109,329,409 parameters on a Tesla T4 using PyTorch 2.7.1+cu126.
The 437,356,852-byte archive passed ZIP checks in Colab. The joint checkpoint matched
the training report SHA-256 `ed49af54e0895fa477e64619309561f00d3fabaf76122a135564e7255a291e03`.
The weights are not distributed with this report.

## CPU reference

 The joint model passed both point targets in the small NLP sample
and missed biomedical recall. Neither single-source model met both targets on its unseen field.
[Development history and test counts](full_cpu.json) · [Larger audit](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52065032027)

| Train → test | Threshold | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Joint → NLP | 0.20 | 10 | 0 | 1 | 100% | 90.91% | 95.24% |
| Joint → biomedical | 0.20 | 7 | 0 | 4 | 100% | 63.64% | 77.78% |
| NLP → biomedical | 0.58 | 1 | 0 | 10 | 100% | 9.09% | 16.67% |
| Biomedical → NLP | 0.02 | 11 | 23 | 0 | 32.35% | 100% | 48.89% |

Each fit trained 109,329,409 parameters and selected epoch two. The joint development
sample contained eight positives. Seven were recovered, with one false positive.
The 100% precision estimates above rely on as few as one prediction. A paper bootstrap
cannot produce new false positives when the sample has none. In this case its degenerate
precision interval is uninformative.

### Larger CPU audit with original labels

[Audit counts and intervals](external_cpu.json). The joint CPU checkpoint used cutoff
0.20 throughout. Neither field met either target. Different label definitions,
selection rates and context prevent attributing the difference to domain alone.

| Evaluation | Papers | Segments | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NLP | 3,097 | 22,930 | 1,678 | 1,401 | 764 | 54.50% | 68.71% | 60.79% |
| Biomedical | 16 | 2,360 | 17 | 5 | 92 | 77.27% | 15.60% | 25.95% |

The NLP 95% bootstrap intervals were 52.26–56.78% for precision and 66.69–70.84%
for recall. The corresponding biomedical intervals were 56.52–100% and 8.18–26.67%.
The small number of biomedical test papers limits generalization. The sample and
original-label evaluation do not support autonomous exclusion of research papers.

## Labels and sampling

The pilot uses the [FWS ACL subset](https://github.com/xiangyi-njust/FWS) and
[Ignorance corpus](https://github.com/UCDenver-ccp/Ignorance-Question-Work).
The assistant labeled the selected text under one instruction without consulting each row's
original annotation or model prediction. Labels are AI judgments. These are not independent
human annotations. Previous project experiments used the source corpora.

The positive class covers a concrete research investigation, method improvement, validation
or experiment that the authors propose, plan, request or explicitly describe as ongoing
follow-up. An implicit suggestion counts when it identifies an action to take. Exclude
generic relevance, bare uncertainty, limitations without proposals, completed analyses,
current study objectives, operational releases, clinical advice, predictions, and
recommendations attributed only to another source. Count mixed segments once if they
contain a qualifying proposal.

Select 60 papers per field in seeded hash order. Reserve 34 for training, 10 for
development and 16 for testing per field. From segments of at least six words per
paper, sample up to two with potential future-oriented cues, preferring those also
mentioning research, and one without. The [manifest](aligned_labels.json) binds labels
to paper IDs, row IDs and normalized input hashes. One repeated biomedical segment
is discarded. Segments inherit the source sentence splitting, including occasional
fragments or merged sentences. Context is restricted to other selected sentences in
the same paper and section using the [existing retrieval method](CONTEXT.md).

| Field | Train positives / total | Development | Test |
|---|---:|---:|---:|
| NLP | 19 / 76 | 6 / 17 | 11 / 38 |
| Biomedical | 7 / 100 | 2 / 29 | 11 / 46 |

This is a cue-enriched pilot. With only 11 positives per test field, one additional
miss changes recall by 9.09 percentage points. No pilot score can establish population
performance. Human review using the same rubric is needed before a scientific claim.

## Measurements

Three independent fits start from the checksum-pinned 12-layer SciBERT uncased
checkpoint. The classifier uses the final CLS state and the target-token mean.
All parameters receive gradients. Each fit uses seed 2026, batch size 8, four epochs,
AdamW at 0.00002 for the encoder and 0.0002 for the head, and gradient norm clipping at 1.
After each of the first three epochs repeat the highest-scoring training negatives
once in the next epoch, up to one third of the number of positives.

Select an epoch and threshold from 0.01 to 0.99 using only that fit's development set,
preferring configurations that meet both targets and then maximizing F1.
Reload the checkpoint before prediction. The joint model uses a shared cutoff for both
fields. Each transfer model sees only the source field during training and selection.
Scores are micro totals at the sentence or segment index level with percentile
intervals from 1,000 paper bootstrap replicates.

The larger audit uses the joint checkpoint with its unchanged threshold. It excludes
training and development papers and normalized sentence overlaps. It includes the pilot
test articles so the two evaluations are not independent. It uses the original human
FWS labels and [projected biomedical cue labels](CONTEXT.md) separately. These definitions
differ. Do not pool their scores. Full-paper context can differ from sampled context.

## Running the experiment

[Open the GPU notebook in Colab](https://colab.research.google.com/github/Zubair-DLCS/FutureWork-Finder/blob/feature/scibert-gpu/benchmarks/SciBERT_GPU.ipynb).
Select a GPU and run all cells. The notebook uses an isolated Python environment and pinned
training code. It stops without CUDA. The output archive includes all trial metrics,
the joint checkpoint and package versions. Save it before disconnecting the runtime.

For the CPU reference use Python 3.12 and Bash. To repeat the larger audit with CUDA-trained
weights, pass the resulting joint.safetensors file as the first argument to full_external.
The command below uses CPU inference. The Colab notebook also runs the larger audit on CUDA.

```bash
bash benchmarks/scibert_setup.sh
python -m benchmarks.full_scibert --device cpu --mode all
python -m benchmarks.full_external full-cpu/joint.safetensors 0 1
python -m benchmarks.full_external summary 1
```
