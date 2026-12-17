"""Why does the LLM refuse so many SciFact questions? A read-only look at the saved TRAIN answers.

In the citation experiment (evaluate_citations.py) 35 of 60 train answers were the refusal sentence. There are two
very different reasons, and they need different fixes:

    A. SEARCH miss     the paper that the dataset marks as relevant is NOT among the sources the LLM was given.
                       The refusal is then correct, and the fix is in search (or in how many sources we send).
    B. LLM too strict  the relevant paper WAS among the sources, and the LLM still said "I can't answer".
                       The fix is in the prompt or in how the question is phrased (SciFact queries are claims,
                       not questions).

This program counts both, per answer, using the dataset's own relevance judgments (qrels), and prints a few
examples of case B so a person can read them. It calls no LLM and uses no network.

TRAIN only, on purpose: the test answers were already used for the one test report of the citation check. Looking
at them to tune a prompt would spoil that. Any change we make is judged on train answers.

    python -m paper_search.inspect_refusals                 (needs results/cite_answers_train.jsonl)
    python -m paper_search.inspect_refusals --show 8
"""
import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from paper_search.data import DatasetError, load_split
from paper_search.evaluate_citations import DEFAULT_DIR, DEFAULT_RESULTS_DIR, answers_path, load_records

EXCERPT_CHARS = 300


@dataclass(frozen=True)
class Row:
    query_id: str
    question: str
    refused: bool
    relevant: int      # papers the dataset marks as relevant for this query
    found: int         # how many of them were among the sources given to the LLM


def relevant_ids(qrels, query_id):
    """The doc ids with a positive relevance score for a query (empty if the query has none)."""
    return {doc_id for doc_id, score in qrels.get(query_id, {}).items() if score > 0}


def classify(records, qrels):
    """One Row per saved answer, sorted by query id."""
    rows = []
    for record in sorted(records, key=lambda r: r["query_id"]):
        relevant = relevant_ids(qrels, record["query_id"])
        found = len(relevant & set(record["doc_ids"]))
        rows.append(Row(record["query_id"], record.get("question", ""), record["refused"], len(relevant), found))
    return rows


def summarize(rows):
    """Counts. Answers whose query has no relevant paper judged are set aside (nothing to compare with)."""
    judged = [r for r in rows if r.relevant > 0]
    return {
        "answers": len(rows),
        "unjudged": len(rows) - len(judged),
        "answered_found": sum(1 for r in judged if not r.refused and r.found > 0),
        "answered_missed": sum(1 for r in judged if not r.refused and r.found == 0),
        "refused_found": sum(1 for r in judged if r.refused and r.found > 0),
        "refused_missed": sum(1 for r in judged if r.refused and r.found == 0),
    }


def summary_lines(counts):
    refused = counts["refused_found"] + counts["refused_missed"]
    answered = counts["answered_found"] + counts["answered_missed"]
    lines = [f"answers read: {counts['answers']} (set aside, no relevant paper judged: {counts['unjudged']})", "",
             "| | relevant paper among the sources | relevant paper NOT among the sources |", "|---|---:|---:|",
             f"| answered | {counts['answered_found']} | {counts['answered_missed']} |",
             f"| refused | {counts['refused_found']} | {counts['refused_missed']} |", ""]
    if refused:
        lines.append(f"Of {refused} refusals: {counts['refused_missed']} were a search miss (case A), "
                     f"{counts['refused_found']} had the relevant paper in front of the LLM (case B).")
    else:
        lines.append("There were no refusals.")
    if answered:
        lines.append(f"Of {answered} answered: {counts['answered_found']} had the relevant paper among the sources.")
    return lines + ["", "Small numbers (about 60 questions): read them as a direction, not as a measurement."]


def example_lines(rows, records, corpus, qrels, limit):
    """Case B examples: refused although a relevant paper was among the sources."""
    by_id = {r["query_id"]: r for r in records}
    lines = []
    shown = 0
    for row in rows:
        if shown >= limit:
            break
        if not (row.refused and row.found > 0):
            continue
        shown += 1
        record = by_id[row.query_id]
        lines += ["", f"--- query {row.query_id}", f"claim used as the question: {row.question}"]
        for doc_id in record["doc_ids"]:
            if doc_id in relevant_ids(qrels, row.query_id) and doc_id in corpus:
                doc = corpus[doc_id]
                text = " ".join(doc.text.split())
                excerpt = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS] + " ..."
                lines += [f"relevant paper [{doc_id}] {doc.title}", f"  starts: {excerpt}"]
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description="Why are so many saved train answers refusals?", allow_abbrev=False)
    parser.add_argument("--dir", default=str(DEFAULT_DIR), help="dataset folder")
    parser.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="folder with cite_answers_train.jsonl")
    parser.add_argument("--show", type=int, default=5, help="how many refused-with-evidence examples to print")
    args = parser.parse_args(argv)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="replace")
    try:
        if args.show < 0:
            raise ValueError("--show cannot be negative")
        records = load_records(answers_path(args.results_dir, "train"))
        if not records:
            raise ValueError("no saved train answers: run `python -m paper_search.evaluate_citations generate --split train`")
        split = load_split(args.dir, "train")
        rows = classify(records, split.qrels)
        print("\n".join(summary_lines(summarize(rows)) + example_lines(rows, records, split.corpus, split.qrels, args.show)))
    except (ValueError, DatasetError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())