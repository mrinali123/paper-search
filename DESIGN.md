# Design notes

## Step 1: dataset and loader

- Dataset: SciFact in BEIR format (5,183 scientific abstracts, 300 test queries with human relevance judgments, 339 judgments in total). License is non-commercial (CC BY-NC 2.0 per the dataset card), so this is a portfolio project, not a product. Credit: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020.
- Why a public benchmark: the numbers can be checked against published results, and they never change.
- The data is not stored in the repo (data/ is git-ignored). The script downloads it from the official BEIR host, so the project does not redistribute the dataset.
- The loader rejects bad data (duplicate ids, unknown ids in judgments, bad scores) instead of ignoring it, so a broken file cannot silently produce wrong evaluation numbers.
- All files are read as UTF-8 explicitly. On Windows the default encoding is not UTF-8, which would corrupt non-English characters.
- The download is verified with a checksum before unpacking, and unpacking refuses paths that escape the target folder.
- If HTTPS verification fails on a machine, certificate checking is never disabled. The script prints instructions to download the zip with a browser and install it with --file, which still checks the checksum. This happened on my own machine and the workaround was used.
- Queries are filtered to those judged in the split, because queries.jsonl contains queries of all splits.
- Benchmark facts to remember: each query has about 1.13 relevant documents on average, so scores are sensitive to single rankings.

## Product plan (decided)

- Benchmark mode: the engine runs on SciFact and produces the resume numbers.
- Product mode (later): users upload their own documents and search them. This needs chunking, file validation, per-visitor isolation and automatic deletion.

## Step 2: evaluation metrics

- Metrics: nDCG@10 (headline, same as BEIR), recall@10, recall@100, MRR@10. All written from scratch in metrics.py.
- nDCG uses linear gain, like trec_eval, so it is comparable with published numbers.
- Documents nobody judged count as not relevant. SciFact has about 1.13 judged relevant documents per query, so a good but unjudged result is scored as a miss. This is a limit of the benchmark and is stated in the README.
- Bad input raises an error (duplicate ids, a query with no relevant document, a run missing queries) instead of scoring zero, so a bug cannot silently produce a wrong number.
- Verified two ways: hand-worked examples in the tests, and a one-off comparison against scikit-learn's nDCG on 3,000 random cases (largest difference 4e-16). scikit-learn is not a project dependency.
- Per-query values are available (evaluate_per_query), needed later for tuning on train queries and for significance tests.

## Step 3: tokenizer

- One tokenizer for both documents and queries, so words match. Steps: Unicode NFKC normalisation, casefold, keep runs of letters and digits, drop English stop words.
- Hyphens and dots split tokens ("IL-6" becomes "il", "6"). Simple and applied equally to both sides, so matching still works. Cost: a few science-specific tokens lose some precision.
- Negations (no, not, nor) are kept: the queries are claims and "not" can flip the meaning.
- No stemming yet. It will be added as a separate step so its effect on nDCG can be measured on its own.
- Stop-word list is my own short list, not a copied one, kept in the source so results are reproducible.