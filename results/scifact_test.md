# SciFact results (test split, 300 queries)

Every number comes from one run of the three setups chosen on the train split;
the test split was not used to choose anything. Reproduce with `python -m paper_search.results`.

## Retrieval quality

| system | nDCG@10 | 95% interval | recall@10 | recall@100 | MRR@10 |
|---|---|---|---|---|---|
| BM25 (plain) | 0.668 | 0.621 to 0.712 | 0.790 | 0.886 | 0.637 |
| BM25 (stemmed) | 0.685 | 0.641 to 0.728 | 0.819 | 0.928 | 0.649 |
| dense | 0.720 | 0.677 to 0.762 | 0.845 | 0.953 | 0.684 |
| hybrid | 0.740 | 0.699 to 0.780 | 0.880 | 0.972 | 0.702 |

The interval says how far each average could move with a different sample of 300 questions.

## Paired comparisons (nDCG@10, same queries, difference = system minus baseline)

| system vs baseline | difference | 95% interval | better / worse / equal queries | p (Holm) | verdict |
|---|---|---|---|---|---|
| hybrid vs dense | +0.020 | +0.004 to +0.036 | 52 / 25 / 223 | 0.028 | clear |
| hybrid vs BM25 (stemmed) | +0.055 | +0.027 to +0.082 | 87 / 35 / 178 | <0.001 | clear |
| dense vs BM25 (stemmed) | +0.035 | +0.001 to +0.069 | 77 / 51 / 172 | 0.045 | clear |

Paired bootstrap with 10,000 resamples and a sign-flip randomisation test with 10,000 flips (seed 20240601); p-values corrected for the 3 comparisons with Holm. A gap is called clear only if its interval excludes 0 and the corrected p is below 0.05.

## Published reference points (different protocols; a sanity check, not a contest)

- Plain BM25: published 0.665 (BEIR paper); ours 0.668.
- bge-small-en-v1.5 dense: published 0.713 (model card, MTEB); ours 0.720 with no query instruction.

## Setups

- BM25: own implementation, own tokenizer and Porter stemmer, k1=1.2, b=0.75.
- dense: BAAI/bge-small-en-v1.5 (ONNX, pinned revision), exact cosine search, no query instruction.
- hybrid: reciprocal rank fusion, k=20, BM25 weight 1, dense weight 2, each engine contributes its top 100.
- Choices were made on the train split (cross-validated for the fusion settings).

## Data credit

SciFact: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020, in BEIR format (Thakur et al., 2021). Licensed CC BY-NC 2.0, non-commercial use only; the data is not included in this repository.
