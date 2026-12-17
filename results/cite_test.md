# Citation checker on the test split (60 questions sampled, seed 0)

The threshold t = 0.80 was chosen on the train split by a rule fixed beforehand (largest t in the grid whose alert rate on real train answers is at most 10%). The test split chose nothing.
Reproduce with `generate --split train`, `choose`, `generate --split test`, `final` (see evaluate_citations.py).

answers: 60 (refused: 42, cut off: 0); sentences in answered ones: 39
sentences with no citation: 2; with an invalid citation number: 0; cited and measured: 34

- Alert rate on the LLM's real citations at t = 0.80: 2.9% (1/34, 95% interval 1% to 15%)
- Wrong citation caught, swapped to another source of the same answer (hard): 100.0% (34/34, 95% interval 90% to 100%)
- Wrong citation caught, swapped to a random paper (easy): 100.0% (34/34, 95% interval 90% to 100%)

Limits: the answers are not labelled by a human, so an alert is not proven to be a false alarm; a hard swap can still be
legitimately supported (neighbouring sources share facts), so the hard detection rate is a lower bound; there are few
sentences, so the intervals are wide; one LLM and one dataset; the answer files in results/ are the evidence, a new
generate run gives new text. The check is about words, not meaning: it does not detect a source that says the opposite.

Data credit: SciFact (Wadden et al., EMNLP 2020, BEIR format), CC BY-NC 2.0, non-commercial; the data is not in this repository.
