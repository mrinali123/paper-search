"""Step 27, piece 2: choose the support threshold of the citation checker with data, then report once.

Why: citations.SUPPORT_THRESHOLD (0.5) was a guess. A sentence is flagged "weak_support" when less than this share of
its content words appears in the sources it cites. Too high and good answers are flagged; too low and a wrong
citation slips through. This file measures both.

The data: REAL answers written by the LLM for questions from SciFact (the claims of the split are used as questions),
each with its real sources and real citations. They are generated once and saved in results/ (generate), so the
analysis can be repeated without calling the LLM again.

The measurement, for every sentence that cites at least one valid source:
    real     the sentence's support against the sources it really cites.
    hard     the same sentence, but pretending it cited ONE OTHER source of the same answer. Those sources are about
             the same topic, so this is the realistic mistake: citing the neighbour instead of the right paper.
    random   the same sentence, pretending it cited ONE RANDOM paper of the corpus (the easy mistake).
At a threshold t:
    alert rate on real answers   share of real sentences with support below t (the nuisance: false alarms, assuming
                                 the LLM mostly cites correctly, which is NOT checked by hand here)
    detection rate               share of swapped sentences with support below t (the benefit)

The ONE rule, fixed here before any result is seen:
    t = the largest value in GRID whose alert rate on the real TRAIN answers is at most ALERT_BUDGET (10%).
If no value qualifies the program says so and stops. The TEST split is used once (final) with the t chosen on train.

LIMITS (they go into the reports too): the real answers are not labelled by a human, so "alert" is not proven to be
a false alarm; a "hard" swap can still be legitimately supported (neighbouring sources often share facts), so the
hard detection rate is a LOWER bound on how often a wrong citation is caught; sentences are few (dozens of
answers), so intervals are wide; the LLM text is not reproducible, so a new generate run gives new numbers (the
saved answer files are the evidence); one model, one dataset.

Run from the project root (needs your GEMINI_API_KEY in .env for generate only):
    python -m paper_search.evaluate_citations generate --split train      (about 60 LLM calls, resumable)
    python -m paper_search.evaluate_citations choose                      (no network)
    python -m paper_search.evaluate_citations generate --split test
    python -m paper_search.evaluate_citations final                       (no network; the one test report)
"""
import argparse
import json
import math
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from paper_search.citations import UNCITED, INVALID, check_citations
from paper_search.data import DatasetError, load_split
from paper_search.download_model import MODEL_DIR
from paper_search.embed_corpus import CACHE_DIR
from paper_search.embedder import ModelNotFoundError
from paper_search.llm import LlmError, make_client
from paper_search.rag import answer_question
from paper_search.rag_prompt import make_passages
from paper_search.search_cli import build_engine
from paper_search.tokenizer import tokenize_stemmed

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = PROJECT_ROOT / "data" / "scifact"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
N_QUERIES = 60
SEED = 0
GRID = tuple(round(0.20 + 0.05 * step, 2) for step in range(13))      # 0.20, 0.25, ... 0.80
ALERT_BUDGET = 0.10
PAUSE_SECONDS = 6.5                                                    # between LLM calls (free-tier limits)
RULE = "largest t in the grid whose alert rate on real train answers is at most 10%"
TRAIN_FILE = "cite_train.json"
TRAIN_TABLE_FILE = "cite_train.md"
TEST_FILE = "cite_test.md"
_MARKS = re.compile(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]")


class ChoiceError(ValueError):
    """The train file is missing or does not describe the settings fixed in this program."""


@dataclass(frozen=True)
class Item:
    query_id: str
    sentence: str
    real: float
    hard: object         # support against one other source of the same answer, or None if there was no other source
    random: float        # support against one random paper


def answers_path(results_dir, split):
    return Path(results_dir) / f"cite_answers_{split}.jsonl"


def sample_query_ids(queries, n, seed=SEED):
    """n query ids drawn without repeats (all of them if there are fewer), the same for the same seed."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"n must be a whole number of at least 1, not {n!r}")
    ids = sorted(queries)
    return sorted(random.Random(seed).sample(ids, min(n, len(ids))))


def load_records(path):
    """The saved answers (a list of dicts); a missing file is an empty list; a damaged line is an error."""
    path = Path(path)
    if not path.is_file():
        return []
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            ok = (isinstance(record["query_id"], str) and isinstance(record["text"], str)
                  and isinstance(record["doc_ids"], list) and isinstance(record["refused"], bool))
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise ValueError(f"{path} line {number} is not a saved answer")
        records.append(record)
    return records


def generate_answers(split, engine, llm, path, n=N_QUERIES, seed=SEED, pause=PAUSE_SECONDS, sleep=time.sleep,
                     log=lambda *_: None):
    """Ask the LLM for the sampled questions of a split and save each answer as soon as it arrives.

    Questions already in the file are skipped, so the command can be run again after an interruption. Returns the
    number of new answers. An LlmError stops the run (what was saved is kept)."""
    done = {record["query_id"] for record in load_records(path)}
    todo = [q for q in sample_query_ids(split.queries, n, seed) if q not in done]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    added = 0
    for query_id in todo:
        if added:
            sleep(pause)
        answer = answer_question(split.queries[query_id], engine, split.corpus, llm)
        record = {"query_id": query_id, "question": answer.question, "text": answer.text,
                  "doc_ids": [p.doc_id for p in answer.passages], "refused": answer.refused,
                  "truncated": answer.truncated, "model": getattr(llm, "model", None)}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
        added += 1
        log(f"saved {len(done) + added} of {len(done) + len(todo)}")
    return added


def support_for(sentence, passages):
    """Share of the sentence's content words found in the given passages (title and text); None if it has none.
    Same arithmetic as citations.check_citations, which a test compares."""
    words = set(tokenize_stemmed(_MARKS.sub(" ", sentence)))
    if not words:
        return None
    found = set()
    for passage in passages:
        found.update(tokenize_stemmed(_MARKS.sub(" ", passage.title + " " + passage.text)))
    return len(words & found) / len(words)


def build_items(records, corpus, seed=SEED):
    """(items, counts) from saved answers. Counts describe the answers; items are the cited sentences to measure."""
    rng = random.Random(seed)
    pool = sorted(corpus)
    items = []
    counts = {"answers": 0, "refused": 0, "truncated": 0, "sentences": 0, "uncited": 0, "invalid": 0, "cited": 0}
    for record in sorted(records, key=lambda r: r["query_id"]):
        counts["answers"] += 1
        counts["refused"] += record["refused"]
        counts["truncated"] += bool(record.get("truncated"))
        if record["refused"]:
            continue
        passages = make_passages([(d, 0.0) for d in record["doc_ids"]], corpus, max_passages=max(1, len(record["doc_ids"])))
        report = check_citations(record["text"], passages, threshold=0)
        by_number = {p.number: p for p in passages}
        for check in report.sentences:
            counts["sentences"] += 1
            counts["uncited"] += UNCITED in check.problems
            counts["invalid"] += INVALID in check.problems
            if not check.cited or check.support is None:
                continue
            counts["cited"] += 1
            others = sorted(n for n in by_number if n not in check.cited)
            hard = support_for(check.text, [by_number[rng.choice(others)]]) if others else None
            excluded = set(record["doc_ids"])
            stranger = make_passages([(rng.choice([d for d in pool if d not in excluded] or pool), 0.0)], corpus)
            items.append(Item(record["query_id"], check.text, check.support, hard, support_for(check.text, stranger)))
    return items, counts


def wilson(k, n, z=1.96):
    """95% Wilson interval (low, high) for k successes out of n; (0, 1) if n is 0."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def rates(items, t):
    """Counts and rates at threshold t. A sentence is flagged when its support is below t."""
    real = sum(1 for i in items if i.real < t)
    hard_items = [i for i in items if i.hard is not None]
    hard = sum(1 for i in hard_items if i.hard < t)
    rand = sum(1 for i in items if i.random < t)
    return {"t": t, "n": len(items), "alert": real, "alert_rate": real / len(items) if items else 0.0,
            "n_hard": len(hard_items), "hard": hard, "hard_rate": hard / len(hard_items) if hard_items else 0.0,
            "random": rand, "random_rate": rand / len(items) if items else 0.0}


def choose_threshold(rows, budget=ALERT_BUDGET):
    """The fixed rule: the largest t (rows are in grid order) whose alert rate is within the budget, else None."""
    chosen = None
    for row in rows:
        if row["alert_rate"] <= budget:
            chosen = row["t"]
    return chosen


def counts_lines(counts):
    return [f"answers: {counts['answers']} (refused: {counts['refused']}, cut off: {counts['truncated']}); "
            f"sentences in answered ones: {counts['sentences']}",
            f"sentences with no citation: {counts['uncited']}; with an invalid citation number: {counts['invalid']}; "
            f"cited and measured: {counts['cited']}"]


def pct(k, n):
    low, high = wilson(k, n)
    return f"{100 * k / n:.1f}% ({k}/{n}, 95% interval {100 * low:.0f}% to {100 * high:.0f}%)" if n else "n/a (0 sentences)"


LIMIT_LINES = [
    "Limits: the answers are not labelled by a human, so an alert is not proven to be a false alarm; a hard swap can still be",
    "legitimately supported (neighbouring sources share facts), so the hard detection rate is a lower bound; there are few",
    "sentences, so the intervals are wide; one LLM and one dataset; the answer files in results/ are the evidence, a new",
    "generate run gives new text. The check is about words, not meaning: it does not detect a source that says the opposite.",
]


def train_lines(split_name, counts, rows, chosen, n_questions):
    lines = [f"Citation checker threshold: {split_name} split, {n_questions} questions sampled (seed {SEED})", *counts_lines(counts), "",
             "| t | alert rate on real | detection, hard swap | detection, random swap |", "|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['t']:.2f} | {100 * r['alert_rate']:.1f}% ({r['alert']}/{r['n']}) | "
                     f"{100 * r['hard_rate']:.1f}% ({r['hard']}/{r['n_hard']}) | {100 * r['random_rate']:.1f}% ({r['random']}/{r['n']}) |")
    lines += ["", f"rule (fixed before looking at results): {RULE}"]
    if chosen is None:
        lines.append(f"RESULT: no t in the grid keeps the alert rate within {int(100 * ALERT_BUDGET)}%. Nothing is chosen and final will refuse.")
    else:
        lines.append(f"RESULT: t = {chosen:.2f}")
    return lines + ["", *LIMIT_LINES]


def train_record(counts, rows, chosen, n_questions):
    return {"split": "train", "rule": RULE, "grid": list(GRID), "alert_budget": ALERT_BUDGET, "seed": SEED,
            "questions": n_questions, "chosen_t": chosen, "counts": counts, "rows": rows}


def load_choice(path):
    """The t chosen on train, read from its file. Refuses anything that does not match this program's fixed settings."""
    path = Path(path)
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ChoiceError(f"{path} does not exist: run `choose` first") from None
    except (OSError, ValueError) as e:
        raise ChoiceError(f"cannot read {path}: {e}") from None
    if not isinstance(record, dict):
        raise ChoiceError(f"{path} is not a train result file")
    for key, value in {"split": "train", "grid": list(GRID), "alert_budget": ALERT_BUDGET, "seed": SEED}.items():
        if record.get(key) != value:
            raise ChoiceError(f"{path} does not match this program ({key} is {record.get(key)!r}, expected {value!r}): run `choose` again")
    t = record.get("chosen_t")
    if t is None:
        raise ChoiceError(f"{path} says no threshold stayed within the alert budget on train, so there is nothing to test")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or t not in GRID:
        raise ChoiceError(f"{path} has chosen_t {t!r}, which is not a value from the grid")
    return t


def final_lines(counts, row, t, n_questions):
    return [
        f"# Citation checker on the test split ({n_questions} questions sampled, seed {SEED})", "",
        f"The threshold t = {t:.2f} was chosen on the train split by a rule fixed beforehand ({RULE}). The test split chose nothing.",
        "Reproduce with `generate --split train`, `choose`, `generate --split test`, `final` (see evaluate_citations.py).", "",
        *counts_lines(counts), "",
        f"- Alert rate on the LLM's real citations at t = {t:.2f}: {pct(row['alert'], row['n'])}",
        f"- Wrong citation caught, swapped to another source of the same answer (hard): {pct(row['hard'], row['n_hard'])}",
        f"- Wrong citation caught, swapped to a random paper (easy): {pct(row['random'], row['n'])}", "",
        *LIMIT_LINES, "",
        "Data credit: SciFact (Wadden et al., EMNLP 2020, BEIR format), CC BY-NC 2.0, non-commercial; the data is not in this repository.",
    ]


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _analysis(args, split_name):
    split = load_split(args.dir, "train")
    records = load_records(answers_path(args.results_dir, split_name))
    if not records:
        raise ValueError(f"no saved answers for {split_name}: run `generate --split {split_name}` first")
    items, counts = build_items(records, split.corpus)
    if not items:
        raise ValueError("no cited sentences to measure in the saved answers")
    return items, counts, len(records)


def main(argv=None, llm=None):
    parser = argparse.ArgumentParser(description="Calibrate the citation checker on train, report once on test.", allow_abbrev=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "choose", "final"):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument("--dir", default=str(DEFAULT_DIR))
        p.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR))
        if name == "generate":
            p.add_argument("--split", choices=("train", "test"), required=True)
            p.add_argument("--model-dir", default=str(MODEL_DIR))
            p.add_argument("--cache-dir", default=str(CACHE_DIR))
            p.add_argument("--n", type=int, default=N_QUERIES, help="how many questions to ask")
            p.add_argument("--pause", type=float, default=PAUSE_SECONDS, help="seconds between LLM calls")
    args = parser.parse_args(argv)
    results_dir = Path(args.results_dir)

    def log(message):
        print(message, file=sys.stderr, flush=True)

    try:
        if args.command == "generate":
            if args.pause < 0:
                raise ValueError("--pause cannot be negative")
            sample_query_ids({"x": 1}, args.n)                      # checks --n before any work is done
            llm = llm or make_client()
            split = load_split(args.dir, args.split)
            engine = build_engine("hybrid", split.corpus, args.model_dir, args.cache_dir)
            added = generate_answers(split, engine, llm, answers_path(results_dir, args.split), n=args.n,
                                     pause=args.pause, log=log)
            print(f"{added} new answers saved in {answers_path(results_dir, args.split)}")
            return 0
        if args.command == "choose":
            items, counts, n_questions = _analysis(args, "train")
            rows = [rates(items, t) for t in GRID]
            chosen = choose_threshold(rows)
            text = "\n".join(train_lines("train", counts, rows, chosen, n_questions)) + "\n"
            write_text(results_dir / TRAIN_FILE, json.dumps(train_record(counts, rows, chosen, n_questions), indent=2) + "\n")
            write_text(results_dir / TRAIN_TABLE_FILE, text)
            print(text)
            return 0 if chosen is not None else 1
        t = load_choice(results_dir / TRAIN_FILE)
        items, counts, n_questions = _analysis(args, "test")
        text = "\n".join(final_lines(counts, rates(items, t), t, n_questions)) + "\n"
        write_text(results_dir / TEST_FILE, text)
        print(text)
        return 0
    except (DatasetError, ModelNotFoundError, LlmError, ValueError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        if args.command == "generate" and isinstance(e, LlmError):
            print("The answers saved so far are kept. Run the same command again later to continue.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())