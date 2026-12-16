# Design notes

## Step 1: dataset and loader

- Dataset: SciFact in BEIR format (5,183 scientific abstracts, 300 test queries with human relevance judgments). License is non-commercial (CC BY-NC 2.0 per the dataset card), so this is a portfolio project, not a product. Credit: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020.
- Why a public benchmark: the numbers can be checked against published results, and they never change.
- The loader rejects bad data (duplicate ids, unknown ids in judgments, bad scores) instead of ignoring it, so a broken file cannot silently produce wrong evaluation numbers.
- All files are read as UTF-8 explicitly. On Windows the default encoding is not UTF-8, which would corrupt non-English characters.
- The download is verified with a checksum before unpacking, and unpacking refuses paths that escape the target folder.
- Queries are filtered to those judged in the split, because queries.jsonl contains queries of all splits.