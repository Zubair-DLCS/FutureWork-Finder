# Precision and hard negatives

This experiment asks whether a text classifier helps frozen expanded SciBERT
reject sentences that resemble future work. It uses historical public data.
The 957 private training sentences and the independent review worksheets are
excluded. Results come from supplied sentences or segments. They do not
measure extraction from PDFs.

## Method

The [source splits](EXPERT.md) provide 41,043 training examples after cleaning.
Each source retains its own label definition. Biomedical labels are projected
from cues and CORD direction labels include some speculation. No one has
relabelled all three sources using the narrower project rubric.

1. Divide training papers into five groups. Fit word and character TF-IDF
   features and logistic regression on four groups. Predict the fifth and
   repeat until each training sentence has a prediction from a model that
   never saw its paper. Mark negative examples predicted positive as hard.
2. Fit two text classifiers using the same features and training records.
   The plain classifier uses equal weights. The second gives hard negatives
   triple weight. Neither changes the SciBERT checkpoint.
3. Add a multiple of each classifier's decision score to SciBERT log odds.
   Compare weights of 0.25, 0.5, 1, 2 and 4. Use zero for the standalone
   SciBERT control. Each method gets its own global threshold across domains.
4. Select settings on the three development sets. Prefer settings reaching
   90% precision and 85% recall in every domain. Otherwise maximize mean
   precision subject to 85% recall in each domain for the recall setting.
   Reverse these priorities for the precision setting. For the balanced
   setting maximize mean F1. Omit infeasible settings. All means give the
   three domains equal weight. Count all ties at the cutoff.
5. Lock settings before computing test metrics. Compare paired F1 using
   1,000 paper bootstrap samples. Development and historical test papers
   have appeared in prior experiments. These comparisons are exploratory.

## Results

The classifier misidentified 734 of 34,908 training negatives during
cross-validation. Giving those 734 examples extra weight did not
consistently improve performance. At the recall setting, hard weighting
reduced F1 compared with equal weighting on NLP by 2.33 points (95% interval
−2.67 to −1.98) and CORD by 2.88 (−4.17 to −1.63). The biomedical change
of +1.28 (−0.83 to +3.84) was inconclusive. These comparisons include
the effect of selecting each model's own development settings.

No configuration met both targets across domains. High precision on the
biomedical test is especially misleading when only eight true positives
out of 109 are returned. Keep the current application unchanged. Before
further fitting, use independent human review to establish consistent labels.

The table reports percentages plus counts of true and false positives.
Original uses the released 0.28 cutoff. The sci, plain and hard rows denote
adjusted SciBERT, equal-weight fusion and hard-negative fusion respectively.
See [aggregate results](precision_results.json) for cutoffs and intervals.

| Source | Setting | Precision | Recall | F1 | TP | FP |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NLP | original | 60.59 | 69.74 | 64.85 | 1722 | 1120 |
| NLP | sci_recall | 26.35 | 87.4 | 40.49 | 2158 | 6032 |
| NLP | sci_precision | 98.18 | 37.14 | 53.89 | 917 | 17 |
| NLP | sci_balanced | 73.42 | 62.41 | 67.47 | 1541 | 558 |
| NLP | plain_recall | 29.99 | 85.91 | 44.46 | 2121 | 4952 |
| NLP | plain_precision | 98.4 | 37.42 | 54.23 | 924 | 15 |
| NLP | plain_balanced | 68.76 | 65.25 | 66.96 | 1611 | 732 |
| NLP | hard_recall | 27.81 | 86.76 | 42.12 | 2142 | 5559 |
| NLP | hard_precision | 98.52 | 37.63 | 54.45 | 929 | 14 |
| NLP | hard_balanced | 67.57 | 65.57 | 66.56 | 1619 | 777 |
| BIO | original | 71.84 | 67.89 | 69.81 | 74 | 29 |
| BIO | sci_recall | 41.48 | 87.16 | 56.21 | 95 | 134 |
| BIO | sci_precision | 96 | 22.02 | 35.82 | 24 | 1 |
| BIO | sci_balanced | 74.42 | 58.72 | 65.64 | 64 | 22 |
| BIO | plain_recall | 40 | 84.4 | 54.28 | 92 | 138 |
| BIO | plain_precision | 100 | 3.67 | 7.08 | 4 | 0 |
| BIO | plain_balanced | 74.44 | 61.47 | 67.34 | 67 | 23 |
| BIO | hard_recall | 40.77 | 87.16 | 55.56 | 95 | 138 |
| BIO | hard_precision | 100 | 7.34 | 13.68 | 8 | 0 |
| BIO | hard_balanced | 75 | 63.3 | 68.66 | 69 | 23 |
| CORD | original | 61.94 | 75 | 67.85 | 249 | 153 |
| CORD | sci_recall | 38.43 | 93.07 | 54.4 | 309 | 495 |
| CORD | sci_precision | 91.49 | 12.95 | 22.69 | 43 | 4 |
| CORD | sci_balanced | 67.19 | 64.76 | 65.95 | 215 | 105 |
| CORD | plain_recall | 41.86 | 92.17 | 57.57 | 306 | 425 |
| CORD | plain_precision | 97.22 | 10.54 | 19.02 | 35 | 1 |
| CORD | plain_balanced | 67.59 | 65.96 | 66.77 | 219 | 105 |
| CORD | hard_recall | 38.72 | 93.07 | 54.69 | 309 | 489 |
| CORD | hard_precision | 97.37 | 11.14 | 20 | 37 | 1 |
| CORD | hard_balanced | 67.07 | 66.87 | 66.97 | 222 | 109 |

## Reproduction

[Scoring run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52986416210)
and [comparison run](https://github.com/Zubair-DLCS/FutureWork-Finder/actions/runs/52986662403)
used Python 3.12. The cached artifacts expire after seven days. To run
locally, start in a clean checkout with the original expanded.zip archive.

```sh
bash benchmarks/domain_setup.sh
python -m pip install pyarrow==21.0.0
ln -s "$HOME/.cache/fwf-scibert" model
mkdir -p weights cache
unzip expanded.zip expanded.safetensors -d weights
for i in {0..7}; do python -m benchmarks.precision_scores "$i" || exit 1; done
mv part-?.json cache/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m benchmarks.precision_review
```
