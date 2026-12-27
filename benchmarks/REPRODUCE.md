# Hybrid evaluation protocol

Use Python 3.12 and install the application requirements. The PDF comparisons use PyMuPDF 1.26.6.
The scripts fetch no private PDFs. The benchmark jobs use public sources and run the model locally
on their Linux runners. Prediction files contain only IDs, digests, counts and indices.

## Human annotations and training

The [Zhang et al. corpus](https://github.com/xiangyi-njust/FWS) describes [future work in NLP](https://arxiv.org/abs/2212.13860).
The [earlier protocol](README.md) specifies the sort order, capitalization control and grouping.
Use zero-based rank in the SHA-256 order. Positions 0 through 199 are historical PDF audit IDs.
Positions 200 through 1799 were reserved for testing. Ten IDs sharing normalized sentences with
development or training were removed. Positions 1800 through 2799 form development and
the remaining 6,213 IDs supply 44,633 training sentences. The original baseline had already been
measured on this corpus. The holdout is independent of classifier fitting, not a new corpus.

The model uses binary unigrams, adjacent pairs, deterministic intent features and section flags.
Three L1 logistic regression fits used C of 0.22, 0.5 and 1. The 644-weight model with C of
0.22 was chosen on development data for the balance of accuracy and size. Thresholds vary by
section. The stored weights have five decimal places. Runtime scoring reads JSON without pickle.
The optional context stage uses llama3.1:8b at temperature zero. The FWS release groups by
label, so deterministic shuffling removes order leakage but forfeits original context.
Section labels are supplied. The evaluation does not test page numbers on these rows.

The [MultiCite corpus](https://github.com/allenai/multicite) annotates [citation intent](https://arxiv.org/abs/2107.00414).
It is a separate transfer test. The unit is a citation sentence ID with any @FUT@ tag as positive.
Exclude unsure-only annotations. Remove citation groups with any normalized text match against
the FWS file, including matches in the surrounding text. Source titles and versions may still
overlap. Section names are unavailable. A citation about future work is narrower than the
extraction task. MultiCite should not be pooled with FWS or ACL.

## Reproduction commands

From the repository root use a shell with curl, or obtain the two public files manually.

```bash
curl -fL https://raw.githubusercontent.com/xiangyi-njust/FWS/main/Dataset/Corpus_For_FWS_Recognition.csv -o fws.csv
curl -fL https://raw.githubusercontent.com/allenai/multicite/master/data/full-v20210918.json -o mc.json
python -m benchmarks.fetch_pdfs fws.csv pdfs
python -m benchmarks.hybrid_report fws.csv base mc.json pdfs
python -m benchmarks.diagnose fws.csv
python -m benchmarks.hybrid_report fws.csv paired
python -m benchmarks.hybrid_report fws.csv acl24
```

The last command downloads the 100 ACL PDFs into the specified folder if missing.
Content digests protect against applying labels to changed segmentation.
For training only, install scikit-learn 1.8.0 and run
`python -m benchmarks.train fws.csv output`. Compare output/intent0.22.json with
futurework/intent.json. This command does not replace the shipped weights.

## New ACL sample

The sampling frame contains [ACL 2024 long papers](https://aclanthology.org/volumes/2024.acl-long/)
numbered 1–600. Rank by SHA-256 of the full publication ID prefixed with fwf-v2:
and take the first 100 without replacement. These IDs postdate the FWS collection.
The parser was checked for heading and reference boundary issues on these layouts
before freezing the extractor. The content labels were not used for training or threshold choice.
This is an independent set of articles, but the PDF parser was exposed to some of their layouts.

Evaluate parsed passages with conclusion and future-work section labels. This scopes the test to
selection within captured sections. Two IDs have no matching section and are excluded.
Some rows are PDF fragments, captions or tables. They remain in the evaluation. The review
cannot detect statements lost before parsing or in other sections.

A single AI reviewer (the coding assistant) labeled the passages before reading model predictions.
The reviewer knew the task and implementation. There was no second reviewer or human adjudication.
Use these provisional labels for regression testing. Positive rows describe a concrete proposed
investigation, a next step, an ongoing extension or a specific direction left to future researchers.
Exclude findings, generic expectations of impact, bare limitations and empty future-work introductions.
The keys of acl24_labels.json are the final numeric part of the article ID. Values are zero-based
positive row indices. Other rows are negative.

For fresh inference, see .github/workflows/acl24.yml and paired.yml. These run five and ten shards respectively
with Ollama 0.12.3. Use the commands in the workflows with shard numbers 0 through 4 for ACL and 0 through 9 for FWS.
Collect ACL_RESULT and HY_RESULT records by their key fields. Invalid model replies fail closed.
Do not drop error IDs. Count all their positive rows as missed. The two prediction JSON files
are used by the paired and ACL commands above. Run the workflows on the revisions linked
in the report to reproduce the original environment.

## Interpretation

Precision equals TP / (TP + FP). Recall equals TP / (TP + FN). F1 is the harmonic mean.
We pool predictions at the sentence level. Paired differences resample the same document IDs
1,000 times for both methods with seed 2026. The intervals describe resampling variation only.
The document-level measure asks whether any selection was made in an ID with any reference
positive. A wrong sentence can still count as a correctly flagged ID. The separate diagnostic
counts IDs with at least one genuinely matched sentence. For original PDFs use the strict and
containment definitions in the [baseline protocol](README.md). Only partially labeled passages
are available for those PDFs, so full-text precision is unknown.

## Additional locked sample

After freezing the application, rank IDs 601 through 864 in the same ACL volume by the SHA-256
digest of the full publication ID prefixed with fwf-locked: and take the first 50. Use the same
section parser. Remove empty groups and any group sharing a normalized passage with FWS.
The coding assistant reviewed passages before scoring, using excerpts for long passages and
checking omitted text for future-oriented cues. These are provisional AI labels, not human ground truth.
The sample tests the offline default only. Run the following command from the repository root.

```bash
python -m benchmarks.locked fws.csv acl24
```

The saved fingerprints allow checking whether the parser produced the same inputs.
