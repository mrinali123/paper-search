import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from paper_search.bm25 import BM25
from paper_search.data import Document, Split
from paper_search.evaluate_bm25 import main as evaluate_main
from paper_search.evaluate_bm25 import report, run_bm25
from paper_search.index import InvertedIndex
from paper_search.stemmer import stem
from paper_search.tokenizer import tokenize, tokenize_stemmed

# Expected stems. They were produced by NLTK's Porter stemmer in its
# "original algorithm" mode (a separate, well-known implementation), after
# checking that this project's stemmer agrees with it on about 630,000 strings.
PORTER_PAPER_EXAMPLES = {
    "caresses": "caress", "ponies": "poni", "ties": "ti", "caress": "caress", "cats": "cat",
    "feed": "feed", "agreed": "agre", "plastered": "plaster", "bled": "bled",
    "motoring": "motor", "sing": "sing", "conflated": "conflat", "troubled": "troubl",
    "sized": "size", "hopping": "hop", "tanned": "tan", "falling": "fall", "hissing": "hiss",
    "fizzed": "fizz", "failing": "fail", "filing": "file", "happy": "happi", "sky": "sky",
    "relational": "relat", "conditional": "condit", "rational": "ration", "valenci": "valenc",
    "hesitanci": "hesit", "digitizer": "digit", "conformabli": "conform", "radicalli": "radic",
    "differentli": "differ", "vileli": "vile", "analogousli": "analog",
    "vietnamization": "vietnam", "predication": "predic", "operator": "oper",
    "feudalism": "feudal", "decisiveness": "decis", "hopefulness": "hope",
    "callousness": "callous", "formaliti": "formal", "sensitiviti": "sensit",
    "sensibiliti": "sensibl", "triplicate": "triplic", "formative": "form",
    "formalize": "formal", "electriciti": "electr", "electrical": "electr", "hopeful": "hope",
    "goodness": "good", "revival": "reviv", "allowance": "allow", "inference": "infer",
    "airliner": "airlin", "gyroscopic": "gyroscop", "adjustable": "adjust",
    "defensible": "defens", "irritant": "irrit", "replacement": "replac",
    "adjustment": "adjust", "dependent": "depend", "adoption": "adopt", "homologou": "homolog",
    "communism": "commun", "activate": "activ", "angulariti": "angular",
    "homologous": "homolog", "effective": "effect", "bowdlerize": "bowdler",
    "probate": "probat", "rate": "rate", "cease": "ceas", "controll": "control", "roll": "roll",
}

SCIENCE_WORDS = {
    "cells": "cell", "cell": "cell", "patients": "patient", "expression": "express",
    "expressed": "express", "expressing": "express", "regulated": "regul",
    "regulation": "regul", "regulating": "regul", "studies": "studi", "studied": "studi",
    "studying": "studi", "treatment": "treatment", "treatments": "treatment",
    "treated": "treat", "mutations": "mutat", "mutated": "mutat", "associated": "associ",
    "association": "associ", "increased": "increas", "increases": "increas",
    "increasing": "increas", "reduction": "reduct", "inhibits": "inhibit",
    "inhibition": "inhibit", "inhibitory": "inhibitori", "activation": "activ",
    "activated": "activ", "activating": "activ", "proteins": "protein", "receptors": "receptor",
    "binding": "bind", "binds": "bind", "bound": "bound", "tumors": "tumor",
    "apoptosis": "apoptosi", "differentiation": "differenti", "differentiated": "differenti",
    "signaling": "signal", "pathways": "pathwai", "genes": "gene", "genetic": "genet",
    "genetically": "genet", "infection": "infect", "infected": "infect",
    "infectious": "infecti", "vaccination": "vaccin", "vaccines": "vaccin",
    "mortality": "mortal", "populations": "popul", "clinical": "clinic", "clinically": "clinic",
    "randomized": "random", "significantly": "significantli", "significance": "signific",
    "significant": "signific", "analysis": "analysi", "analyses": "analys",
    "hypothesis": "hypothesi", "hypotheses": "hypothes", "biomaterials": "biomateri",
    "inductive": "induct", "properties": "properti", "dimensional": "dimension",
    "running": "run", "happiness": "happi", "neuronal": "neuron", "oxidative": "oxid",
}


class StemTableTests(unittest.TestCase):
    def test_examples_from_the_porter_paper(self):
        for word, expected in PORTER_PAPER_EXAMPLES.items():
            with self.subTest(word=word):
                self.assertEqual(stem(word), expected)

    def test_science_words(self):
        for word, expected in SCIENCE_WORDS.items():
            with self.subTest(word=word):
                self.assertEqual(stem(word), expected)

    def test_the_point_of_stemming(self):
        self.assertEqual(stem("cells"), stem("cell"))
        self.assertEqual(stem("regulated"), stem("regulating"))
        self.assertEqual(stem("regulation"), stem("regulated"))

    def test_known_weakness_is_documented_not_hidden(self):
        # Porter does not join these two. Stemming helps on average, not always.
        self.assertNotEqual(stem("analysis"), stem("analyses"))


class StemRulesTests(unittest.TestCase):
    def test_short_words_are_left_alone(self):
        for word in ("a", "is", "as", "us", "by", "ay", "s"):
            self.assertEqual(stem(word), word)

    def test_words_with_digits_or_other_scripts_are_left_alone(self):
        for word in ("p53", "il6", "6", "05", "m\u00fcller", "\u03b2", "caf\u00e9s"):
            self.assertEqual(stem(word), word)

    def test_only_lowercase_words_are_stemmed(self):
        self.assertEqual(stem("CELLS"), "CELLS")
        self.assertEqual(stem("Cells"), "Cells")

    def test_empty_string(self):
        self.assertEqual(stem(""), "")

    def test_a_stem_is_never_empty_and_never_longer(self):
        for word in list(PORTER_PAPER_EXAMPLES) + list(SCIENCE_WORDS) + ["sss", "ies", "ing", "eed", "ed", "yyy"]:
            with self.subTest(word=word):
                result = stem(word)
                self.assertTrue(result)
                self.assertLessEqual(len(result), len(word))

    def test_same_answer_every_time(self):
        self.assertEqual(stem("regulation"), stem("regulation"))


class TokenizerStemmingTests(unittest.TestCase):
    def test_stemming_is_off_by_default(self):
        self.assertEqual(tokenize("Cells and patients"), ["cells", "patients"])

    def test_stemming_can_be_turned_on(self):
        self.assertEqual(tokenize("Cells and patients", stem=True), ["cell", "patient"])

    def test_tokenize_stemmed_is_the_same_thing(self):
        text = "Regulated expression of the p53 genes in 2020"
        self.assertEqual(tokenize_stemmed(text), tokenize(text, stem=True))

    def test_numbers_and_codes_are_not_stemmed(self):
        self.assertEqual(tokenize("IL-6 and p53 levels", stem=True), ["il", "6", "p53", "level"])

    def test_stop_words_are_removed_before_stemming(self):
        self.assertEqual(tokenize("this was the cells", stem=True), ["cell"])
        self.assertEqual(tokenize("this was", stem=True, remove_stopwords=False), ["thi", "wa"])


def make_index(texts, tokenizer):
    corpus = {doc_id: Document(doc_id, "", text) for doc_id, text in texts.items()}
    return InvertedIndex.build(corpus, tokenizer=tokenizer)


class StemmingInSearchTests(unittest.TestCase):
    TEXTS = {"d1": "genes regulated by hormones", "d2": "bone growth"}

    def test_without_stemming_the_word_forms_do_not_meet(self):
        engine = BM25(make_index(self.TEXTS, tokenize))
        self.assertEqual(engine.search("regulating gene"), [])

    def test_with_stemming_they_do(self):
        engine = BM25(make_index(self.TEXTS, tokenize_stemmed))
        results = engine.search("regulating gene")
        self.assertEqual([doc_id for doc_id, _ in results], ["d1"])

    def test_the_searcher_always_uses_the_index_tokenizer(self):
        index = make_index(self.TEXTS, tokenize_stemmed)
        self.assertIs(index.tokenizer, tokenize_stemmed)
        self.assertIs(BM25(index).tokenizer, tokenize_stemmed)

    def test_default_index_does_not_stem(self):
        index = make_index(self.TEXTS, tokenize)
        self.assertEqual(index.postings("genes"), (("d1", 1),))
        self.assertEqual(index.postings("gene"), ())


def make_split(name="test"):
    corpus = {
        "a": Document("a", "Statin trials", "Statins lowered cholesterol in patients."),
        "b": Document("b", "Bone", "Vitamin D builds strong bone."),
    }
    queries = {"q1": "lowering", "q2": "bones"}
    qrels = {"q1": {"a": 1}, "q2": {"b": 1}}
    return Split(name, corpus, queries, qrels)


class EvaluateStemTests(unittest.TestCase):
    def test_stemming_rescues_queries_that_use_another_word_form(self):
        split = make_split()
        plain, _ = run_bm25(split, stem=False)
        stemmed, _ = run_bm25(split, stem=True)
        # "lowering" vs "lowered" and "bones" vs "bone" only meet after stemming.
        self.assertEqual(plain["q1"], [])
        self.assertEqual(plain["q2"], [])
        self.assertEqual(stemmed["q1"], ["a"])
        self.assertEqual(stemmed["q2"], ["b"])

    def test_report_states_whether_stemming_was_used(self):
        split = make_split()
        run, seconds = run_bm25(split, stem=True)
        self.assertIn("Porter stemming", "\n".join(report(split, run, seconds, 1.2, 0.75, stem=True)))
        self.assertIn("no stemming", "\n".join(report(split, run, seconds, 1.2, 0.75, stem=False)))

    def test_published_number_is_shown_for_test_only(self):
        for name, expected in (("test", True), ("train", False)):
            split = make_split(name)
            run, seconds = run_bm25(split)
            text = "\n".join(report(split, run, seconds, 1.2, 0.75))
            self.assertEqual("published BEIR BM25" in text, expected)


class EvaluateCommandTests(unittest.TestCase):
    def make_dataset(self, folder, with_train=True):
        folder = Path(folder)
        (folder / "qrels").mkdir()
        split = make_split()
        with open(folder / "corpus.jsonl", "w", encoding="utf-8") as f:
            for doc in split.corpus.values():
                f.write(f'{{"_id": "{doc.doc_id}", "title": "{doc.title}", "text": "{doc.text}"}}\n')
        with open(folder / "queries.jsonl", "w", encoding="utf-8") as f:
            for query_id, text in split.queries.items():
                f.write(f'{{"_id": "{query_id}", "text": "{text}"}}\n')
        names = ["test", "train"] if with_train else ["test"]
        for name in names:
            with open(folder / "qrels" / f"{name}.tsv", "w", encoding="utf-8") as f:
                f.write("query-id\tcorpus-id\tscore\n")
                for query_id, judged in split.qrels.items():
                    for doc_id, grade in judged.items():
                        f.write(f"{query_id}\t{doc_id}\t{grade}\n")

    def run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = evaluate_main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_stem_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "--stem"])
        self.assertEqual(code, 0)
        self.assertIn("Porter stemming", out)
        self.assertIn("ndcg@10     1.000", out)

    def test_train_split(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder)
            code, out, _ = self.run_cli(["--dir", folder, "--split", "train"])
        self.assertEqual(code, 0)
        self.assertIn("(train split, 2 queries)", out)
        self.assertNotIn("published", out)

    def test_missing_train_file_is_a_clean_error(self):
        with tempfile.TemporaryDirectory() as folder:
            self.make_dataset(folder, with_train=False)
            code, _, err = self.run_cli(["--dir", folder, "--split", "train"])
        self.assertEqual(code, 1)
        self.assertIn("ERROR", err)


if __name__ == "__main__":
    unittest.main()