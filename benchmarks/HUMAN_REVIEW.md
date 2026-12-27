# Future-work sentence review

The aim is to label statements consistently across disciplines. The current sources
are [FWS](https://github.com/xiangyi-njust/FWS) and the
[Ignorance corpus](https://github.com/UCDenver-ccp/Ignorance-Question-Work).
FWS provides sentence labels. The biomedical loader projects an annotated future-work
cue onto the text segment containing its first span. A negative segment may still
express a research proposal without that cue. Neither source uses the pilot AI labels.

## Reviewer instructions

Work independently. Use only the displayed text. Ignore the fixed spreadsheet prefix
`Text |`. Record the following codes in the label column.

| Code | Decision | Example |
|---|---|---|
| 1 | The authors propose, recommend or call for a research action that remains to be done. | “Further studies should test this method on multilingual corpora.” |
| 1 | A limitation is followed by a concrete investigation. | “Our sample was small. Larger trials are needed to confirm the effect.” |
| 0 | The sentence reports completed work or describes a limitation alone. | “The dataset contained only English abstracts.” |
| 0 | A prediction, software release, clinical instruction or description of another author's plan does not propose research here. | “We will release the code in May.” |
| U | Meaning depends on missing context or the segment is broken. Give a reason. | “We leave this for later.” |

A sentence can contain a research proposal without the word *future*. A question
counts only when presented as a direction for investigation. If a segment includes
several clauses, one qualifying proposal is sufficient. Never infer a proposal
from a section heading. Reviewers may explain any judgment in the reason column.
Do not enter personal information or sensitive notes.

## Coordinator instructions

On Windows, extract this branch and double-click **Review-Windows.cmd**. Python
3.12 or 3.13 and an internet connection are needed. Launch it again for each stage.
The default calibration set uses at most two complete retained papers per domain
and split, selected by paper hash without looking at labels. It is a practice round.
Do not tune guidelines on a future evaluation set. Use fresh papers for a confirmatory
study. Check source permissions before sharing any text.

1. Select 1 to create local `private-review/A.csv` and `B.csv`. Give each reader only
   their own copy. The files omit original answers, model outputs, split, paper and field.
   Text may reveal the field. Preserve IDs, sentence text and UTF-8 CSV format.
2. Put completed files back under their original names. Select 2 to compute raw
   agreement and Cohen's kappa separately by field on binary pairs. Uncertain pairs
   are counted separately. A constant label can make kappa undefined. Give a third
   reviewer `adjudicate.csv` covering disagreements and all uncertain cases.
3. Require a binary decision and written rationale for each adjudicated item.
   If the evidence is insufficient, pause and resolve the ambiguity using the article.
   Keep a header-only adjudication file if there are no cases. Select 3 to create
   `reviewed.json`. Archive both sheets, the adjudication file and the JSON privately.
   The software checks consistency. The coordinator must verify reviewer independence.

The scripts refuse to overwrite previous sheets. Keep a separate directory per round.
Record reviewer identity, protocol version, dates and source permissions privately.
Never commit these sheets. Only the default directory is ignored automatically.

## Command line

Use Python 3.12. Install requirements.txt and fetch fws.csv using the
[benchmark instructions](README.md). The biomedical loader verifies individual blobs.
For a complete round set --papers 0 on all commands with a new private directory.
This includes historical evaluation papers and cannot establish a fresh external test.

```bash
python -m benchmarks.blind_review prepare
python -m benchmarks.blind_review compare
python -m benchmarks.blind_review finish
```

For GPU training install requirements-scibert.txt with CUDA PyTorch 2.7.1,
and put the verified SciBERT base files in model/ as in scibert_setup.sh.
Run `python -m benchmarks.reviewed_training` with the same folder and paper count.
This rechecks the reviews, requires both classes in each partition, and fits
joint and single-field models. Use the development data for thresholds and
training labels for hard negatives. Each transfer trial trains and selects on
the source field alone. No score from the calibration exercise should be used
as a deployment claim.

## Rebuild source baselines

With scikit-learn 1.8.0 installed run the following commands.

```bash
python -m benchmarks.source_data
python -m benchmarks.source_baseline
```

The index records source, row number, group, split, source label and text hash.
The workflow publishes the index and aggregate results without article text.
Hold ACL aside. Assign the 60 biomedical papers using the pilot paper hash order
(34 train, 10 development, 16 test). Reserve up to 800 remaining EMNLP/NAACL
groups for development and use the remainder for training. Remove empty and
cross-partition duplicate segments before fitting. Priority follows ACL, biomedical
test, biomedical development, biomedical train, NLP development and NLP train.
Normalize using Unicode NFKC, case folding and alphanumeric retention. This cannot
detect paraphrases or multiple IDs for one work. Existing tests have been examined
before. A fresh, independently annotated sample remains necessary.

The baseline uses word unigrams and bigrams, TF-IDF and logistic regression.
Each model fits one source. Its development cutoff maximizes F1 among candidates
meeting both targets, falling back to maximum F1 when none qualifies. Test counts
and paper-bootstrap intervals are separate for each target. Do not pool them.

## Measured source baselines

[Successful audit](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52103644717) · [Index archive](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52103644717/artifacts/17973817975) · [Counts and confidence intervals](source_results.json)

The source index contains 72,738 units. Of these, 40,016 are training examples
and 7,157 are development examples. The two test sets contain 25,565 units.
The training examples include 5,635 positive NLP sentences and 274 positive
biomedical segments under their respective source definitions. This is not a
uniformly reannotated dataset. The index can be rebuilt after the artifact expires.

| Partition | Paper IDs | Units | Positive | Negative | Filtered rows |
|---|---:|---:|---:|---:|---:|
| bio_dev | 10 | 1328 | 39 | 1289 | 85 |
| bio_test | 16 | 2360 | 109 | 2251 | 0 |
| bio_train | 34 | 4165 | 274 | 3891 | 346 |
| nlp_dev | 800 | 5829 | 900 | 4929 | 0 |
| nlp_test | 3141 | 23205 | 2469 | 20736 | 0 |
| nlp_train | 5072 | 35851 | 5635 | 30216 | 11 |

| Fit → test | Cutoff | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| nlp → nlp | 0.42 | 1546 | 799 | 923 | 19937 | 65.93% | 62.62% | 64.23% |
| nlp → bio | 0.42 | 15 | 25 | 94 | 2226 | 37.5% | 13.76% | 20.13% |
| bio → nlp | 0.16 | 827 | 1626 | 1642 | 19110 | 33.71% | 33.5% | 33.6% |
| bio → bio | 0.16 | 46 | 25 | 63 | 2226 | 64.79% | 42.2% | 51.11% |

No baseline met the sentence-level targets of 90% precision and 85% recall.
The NLP model recovered 15 of 109 biomedical positives. The biomedical model
recovered 46 on that same set. Both the field and the labeling method changed,
so these figures cannot isolate the effect of field alone. This experiment did
not retrain SciBERT. No human decisions were generated by the workflow.

