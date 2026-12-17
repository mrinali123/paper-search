Citation checker threshold: train split, 60 questions sampled (seed 0)
answers: 60 (refused: 35, cut off: 0); sentences in answered ones: 49
sentences with no citation: 0; with an invalid citation number: 0; cited and measured: 43

| t | alert rate on real | detection, hard swap | detection, random swap |
|---:|---:|---:|---:|
| 0.20 | 0.0% (0/43) | 27.9% (12/43) | 88.4% (38/43) |
| 0.25 | 0.0% (0/43) | 37.2% (16/43) | 95.3% (41/43) |
| 0.30 | 0.0% (0/43) | 51.2% (22/43) | 100.0% (43/43) |
| 0.35 | 0.0% (0/43) | 60.5% (26/43) | 100.0% (43/43) |
| 0.40 | 0.0% (0/43) | 69.8% (30/43) | 100.0% (43/43) |
| 0.45 | 0.0% (0/43) | 74.4% (32/43) | 100.0% (43/43) |
| 0.50 | 0.0% (0/43) | 81.4% (35/43) | 100.0% (43/43) |
| 0.55 | 0.0% (0/43) | 86.0% (37/43) | 100.0% (43/43) |
| 0.60 | 0.0% (0/43) | 88.4% (38/43) | 100.0% (43/43) |
| 0.65 | 0.0% (0/43) | 90.7% (39/43) | 100.0% (43/43) |
| 0.70 | 0.0% (0/43) | 95.3% (41/43) | 100.0% (43/43) |
| 0.75 | 0.0% (0/43) | 97.7% (42/43) | 100.0% (43/43) |
| 0.80 | 2.3% (1/43) | 100.0% (43/43) | 100.0% (43/43) |

rule (fixed before looking at results): largest t in the grid whose alert rate on real train answers is at most 10%
RESULT: t = 0.80

Limits: the answers are not labelled by a human, so an alert is not proven to be a false alarm; a hard swap can still be
legitimately supported (neighbouring sources share facts), so the hard detection rate is a lower bound; there are few
sentences, so the intervals are wide; one LLM and one dataset; the answer files in results/ are the evidence, a new
generate run gives new text. The check is about words, not meaning: it does not detect a source that says the opposite.
