# Future-work extraction benchmark

This evaluates the unmodified extraction functions at [022f58a](https://github.com/Zubair-DLCS/FutureWork-Finder/commit/022f58a98108dc534afe59ca40c0220b5450180c). See [the report](RESULTS.md) for results.

## Evidence and scope

The labels come from C. Zhang, Y. Xiang, W. Hao, Z. Li, Y. Qian and Y. Wang,
[Automatic Recognition and Classification of Future Work Sentences from Academic Articles in a Specific Domain](https://arxiv.org/abs/2212.13860),
Journal of Informetrics 17(1), 101373 (2023). See [the authors' dataset](https://github.com/xiangyi-njust/FWS).
Table 4 describes 10,032 source papers and 9,013 chapters. The recognition CSV has
9,013 distinct IDs. An ID is the unit for sampling, grouping and resampling.
The corpus is drawn from ACL, EMNLP and NAACL, 2000–2019 with ACL through 2015.
These are historical NLP papers. Results do not establish performance on modern
papers, other fields, citation matching or whether a research gap was later closed.

## Reproduce

Use Python 3.12 from the repository root with the application requirements installed.

```bash
curl -fL https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
python -m benchmarks.report fws.csv --predictions benchmarks/predictions.json --audit benchmarks/pdf_audit.json
```

The corpus loader checks the downloaded bytes against a SHA-256 fingerprint.
The stored model results contain zero-based CSV row indices, excluding the header.
The PDF audit records indices for aligned text without redistributing source PDFs.
To generate fresh PDF measurements, use the commands below. Availability can change.

```bash
python -m benchmarks.fetch_pdfs fws.csv pdfs
python -m benchmarks.report fws.csv --pdfs pdfs
```

For fresh model inference run the FWS benchmark workflow, or start Ollama 0.12.3,
pull llama3.1:8b and run the following in Bash with default application settings.

```bash
for shard in 0 1 2 3 4 5; do
  python -m benchmarks.fws fws.csv "$shard"
done > predictions.log
python -m benchmarks.collect predictions.log > fresh.json
python -m benchmarks.report fws.csv --predictions fresh.json --audit benchmarks/pdf_audit.json
```

## Scoring protocol

- Rank corpus IDs by SHA-256 of the UTF-8 string formed by prefixing each ID with
  `fwf-v1:`. Use the first 60 for paired model testing and the first 200 for PDF retrieval.
  The rank and sizes are independent of labels. No fitting or prompt tuning was performed.
- The CSV is ordered by label and its positive sentences are lowercase.
  Collapse whitespace, capitalize the initial character and lowercase the rest for both classes.
  Shuffle each ID's rows deterministically by hashing normalized text. This loses original
  discourse order and acronym casing. Preserve section labels after removing heading numbers.
  Page 1 is a placeholder in this test. No PDF page accuracy is inferred from it.
- Score a sentence as selected only if its normalized text occurs among the extractor's
  accepted quotes for that ID. Annotated sentences are unique within IDs after normalization.
  Exclude unverified suggestions from selections and count them separately. Inference errors
  produce an empty selection and count toward missed positives. Never pass labels to the model.
- Compute micro precision, recall, F1 and accuracy. The additional ID-level table in JSON
  measures whether each ID contains any future work. It does not require a correct sentence match.
  Percentile intervals resample IDs with replacement 1,000 times using seed 2026, keeping
  all sentences for each sampled ID. They omit variation from model reruns and annotation noise.
- Separately run the complete offline PDF pipeline. Normalize Unicode with NFKC, lowercase
  and retain ASCII letters and digits. Strict matching requires an entire normalized sentence.
  Containment accepts a gold sentence embedded in a longer extraction. Only the labeled sections
  are covered, so a prediction elsewhere cannot automatically count as a false positive.
