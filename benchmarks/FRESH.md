# Independent future-work sentence review

This packet starts **unlabeled**. Each person works independently. Give reader A
only A.csv and reader B only B.csv, with this guide and credits.json for each.
Do not show readers previous annotations, predictions or the data split.
Use UTF-8 CSV and preserve the ID and sentence columns. Ignore the fixed
`Text |` prefix. The same sentences appear in different orders.

## One rule across all subjects

Does this sentence propose a specific research action that remains to be done?
The authors can propose it for themselves or recommend it to others. A clear
research proposal in one clause is sufficient. Judge only the supplied sentence.

| Label | Rule | Example |
|---|---|---|
| 1 | A concrete investigation, comparison, replication or test is proposed. | Larger trials should compare these two interventions. |
| 1 | The wording is tentative but the research action is clear. | One useful extension would be to test the model in rural schools. |
| 0 | A limitation, hypothesis, prediction or finding alone. | The association may reflect seasonal variation. |
| 0 | Practical advice, code release or another team's plan alone. | Schools should adopt the new curriculum. |
| 0 | A generic call for more research without a subject or action. | More studies are needed. |
| U | Missing context or broken segmentation prevents a decision. | We leave this for later. |

For U, explain what is missing in the reason column. Keep notes impersonal.
Practice on the examples before starting. If the rule needs to change, record
a new version and have both readers revisit the affected cases.

## Coordinator

1. Extract the ZIP and keep an untouched copy. Collect both completed files
   under their original names. Run `python fresh_finish.py compare` from the
   extracted folder using Python 3.10 or newer. No packages are needed.
2. Give adjudicate.csv to a third reader with the same instructions and credits.
   It includes every disagreement and every U. Require a reason for each
   decision. Cases that remain unclear may stay U.
3. Run `python fresh_finish.py finish`. The output reviewed.json contains
   source identifiers, numeric labels, field-level agreement and Cohen's kappa.
   Kappa uses binary pairs only. Null means undefined or unresolved. Exclude
   unresolved items from model fitting and scoring and report their counts.
   The script checks IDs and source text but cannot verify reviewer independence.
4. Keep test decisions hidden from model developers until the model and cutoff
   are frozen. Never commit completed sheets or personal information.

## Provenance and limits

Europe PMC supplied search results. The public PMC Open Data archive supplied full-text XML. Each paper's title, authors, DOI,
copyright statement when available and CC BY 4.0 link appear in credits.json.
Keep those credits with any copy. The text was extracted, whitespace normalized,
split into sentences and deduplicated. No endorsement by the authors is implied.

The four title searches are sampling categories, not expert discipline assignments.
Only research articles from 2025 with a machine-readable CC BY 4.0 license are
eligible. Selection favors papers with accessible English section headings.
Direct paragraphs under discussion, conclusion, limitations and future research
headings supply sentences of 5–100 words and fewer than 1,200 characters.
The review therefore measures selected sections rather than whole papers.
Normalized text and available paper identifiers are screened against earlier
corpora. Alternate titles, identifiers and paraphrases can escape this check.

## Frozen sample v1

| Title query | Training | Development | Test | Total |
|---|---:|---:|---:|---:|
| education | 237 | 28 | 170 | 435 |
| biodiversity | 231 | 54 | 143 | 428 |
| machine learning | 418 | 123 | 216 | 757 |
| renewable energy | 71 | 122 | 227 | 420 |
| All | 957 | 327 | 756 | 2,040 |

Each row represents six training papers, two development papers and four test
papers. Searches took the first 300 results at most, ordered the eligible IDs
by a seeded hash, and retained the first 12 qualifying papers per query.
This convenience sample is not representative of all literature. Do not
interpret the query names as validated subject labels. No sentences have
human decisions yet. Splits are fixed by paper in fresh_manifest.json.

To reproduce, run the Fresh paper review packet workflow or its setup and
`python -m benchmarks.fresh_review` in a clean checkout. If the archive changes,
the build stops on a hash mismatch. Use the original saved packet for ongoing
review. The --discover option creates a new sample and must never be used to
replace records mid-review.
