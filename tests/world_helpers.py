"""A tiny fake dataset plus the tiny test model on disk, for testing command-line tools."""
from pathlib import Path

from paper_search.data import Document, Split
from tests.embed_helpers import TINY_MODEL, make_tokenizer


def make_split(name="test"):
    corpus = {
        "a": Document("a", "A", "statins lower cholesterol"),
        "b": Document("b", "B", "football match won"),
        "c": Document("c", "C", "a b c"),
    }
    queries = {"q1": "statins cholesterol", "q2": "football won", "q3": "a b"}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}, "q3": {"c": 1}}
    return Split(name, corpus, queries, qrels)


def make_world(folder):
    """Write dataset (train and test qrels) and model files under folder. Returns (data_dir, model_dir)."""
    folder = Path(folder)
    data = folder / "data"
    (data / "qrels").mkdir(parents=True)
    model = folder / "model"
    model.mkdir()
    (model / "model.onnx").write_bytes(TINY_MODEL)
    make_tokenizer().save(str(model / "tokenizer.json"))
    split = make_split()
    with open(data / "corpus.jsonl", "w", encoding="utf-8") as f:
        for doc in split.corpus.values():
            f.write(f'{{"_id": "{doc.doc_id}", "title": "{doc.title}", "text": "{doc.text}"}}\n')
    with open(data / "queries.jsonl", "w", encoding="utf-8") as f:
        for query_id, text in split.queries.items():
            f.write(f'{{"_id": "{query_id}", "text": "{text}"}}\n')
    for name in ("train", "test"):
        with open(data / "qrels" / f"{name}.tsv", "w", encoding="utf-8") as f:
            f.write("query-id\tcorpus-id\tscore\n")
            for query_id, judged in split.qrels.items():
                for doc_id, grade in judged.items():
                    f.write(f"{query_id}\t{doc_id}\t{grade}\n")
    return data, model