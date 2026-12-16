import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime

from paper_search.embedder import Embedder, ModelNotFoundError, QUERY_INSTRUCTION
from tests.embed_helpers import TINY_MODEL, make_tokenizer, expected_vector


def tiny_session():
    return onnxruntime.InferenceSession(TINY_MODEL, providers=["CPUExecutionProvider"])


def make_embedder(**options):
    return Embedder(tiny_session(), make_tokenizer(), "tiny", **options)


class Input:
    def __init__(self, name):
        self.name = name


class FakeSession:
    """Stands in for onnxruntime. After construction, `mode` can be switched to simulate a broken model."""

    def __init__(self, input_names=("input_ids", "attention_mask", "token_type_ids")):
        self.input_names = input_names
        self.mode = "good"

    def get_inputs(self):
        return [Input(name) for name in self.input_names]

    def run(self, _outputs, feeds):
        batch, tokens = feeds["input_ids"].shape
        if self.mode == "nan":
            return [np.full((batch, tokens, 4), np.nan, dtype=np.float32)]
        if self.mode == "zero":
            return [np.zeros((batch, tokens, 4), dtype=np.float32)]
        if self.mode == "flat":
            return [np.ones((batch, 4), dtype=np.float32)]
        return [np.ones((batch, tokens, 4), dtype=np.float32)]


class EmbedderTests(unittest.TestCase):
    def test_vectors_have_right_shape_type_and_length_one(self):
        vectors = make_embedder().embed_documents(["statins lower cholesterol", "football match"])
        self.assertEqual(vectors.shape, (2, 8))
        self.assertEqual(vectors.dtype, np.float32)
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    def test_matches_hand_computed_values(self):
        # [CLS]=2, statins=4, lower=5, cholesterol=6, [SEP]=3
        vector = make_embedder().embed_documents(["Statins lower cholesterol"])[0]
        np.testing.assert_allclose(vector, expected_vector([2, 4, 5, 6, 3]), atol=1e-5)

    def test_padding_does_not_change_a_text(self):
        embedder = make_embedder()
        alone = embedder.embed_documents(["statins lower"])[0]
        with_long = embedder.embed_documents(["statins lower", "the match the match the match the match the match"])[0]
        np.testing.assert_allclose(alone, with_long, atol=1e-5)

    def test_batch_size_does_not_change_results_or_order(self):
        texts = ["a", "the match won the match", "statins lower cholesterol", "b c", "football", "d e f a b c d e f"]
        one_by_one = make_embedder(batch_size=1).embed_documents(texts)
        all_at_once = make_embedder(batch_size=32).embed_documents(texts)
        np.testing.assert_allclose(one_by_one, all_at_once, atol=1e-5)
        for i, text in enumerate(texts):
            np.testing.assert_allclose(make_embedder().embed_documents([text])[0], all_at_once[i], atol=1e-5)

    def test_empty_list_gives_empty_array(self):
        self.assertEqual(make_embedder().embed_documents([]).shape, (0, 8))

    def test_empty_text_still_gets_a_vector(self):
        vector = make_embedder().embed_documents([""])[0]
        np.testing.assert_allclose(vector, expected_vector([2, 3]), atol=1e-5)

    def test_unknown_words_are_handled(self):
        vector = make_embedder().embed_documents(["zzzzz"])[0]
        np.testing.assert_allclose(vector, expected_vector([2, 1, 3]), atol=1e-5)

    def test_long_text_is_cut_to_max_length(self):
        embedder = make_embedder(max_length=5)  # [CLS] + 3 words + [SEP]
        long = embedder.embed_documents(["a b c d e f a b c"])[0]
        short = embedder.embed_documents(["a b c"])[0]
        np.testing.assert_allclose(long, short, atol=1e-5)
        self.assertEqual(embedder.dimension, 8)

    def test_rejects_a_single_string(self):
        with self.assertRaises(TypeError):
            make_embedder().embed_documents("statins")

    def test_rejects_non_string_items(self):
        with self.assertRaises(TypeError):
            make_embedder().embed_documents(["fine", 5])

    def test_query_prefix_is_added_to_queries_only(self):
        embedder = make_embedder(query_prefix="the ")
        np.testing.assert_allclose(embedder.embed_queries(["match"]), embedder.embed_documents(["the match"]), atol=1e-6)
        np.testing.assert_allclose(embedder.embed_documents(["match"]), make_embedder().embed_documents(["match"]), atol=1e-6)

    def test_no_prefix_by_default(self):
        embedder = make_embedder()
        np.testing.assert_allclose(embedder.embed_queries(["match"]), embedder.embed_documents(["match"]), atol=1e-6)

    def test_instruction_text_is_the_documented_one(self):
        self.assertEqual(QUERY_INSTRUCTION, "Represent this sentence for searching relevant passages: ")

    def test_progress_reports_up_to_the_total(self):
        calls = []
        make_embedder(batch_size=2).embed_documents(["a"] * 5, progress=lambda done, total: calls.append((done, total)))
        self.assertEqual(calls, [(2, 5), (4, 5), (5, 5)])

    def test_bad_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            make_embedder(max_length=2)
        with self.assertRaises(ValueError):
            make_embedder(batch_size=0)

    def test_model_with_unexpected_input_is_rejected(self):
        with self.assertRaises(ValueError):
            Embedder(FakeSession(input_names=("input_ids", "pixel_values")), make_tokenizer(), "fake")

    def test_model_without_token_type_ids_is_supported(self):
        embedder = Embedder(FakeSession(input_names=("input_ids", "attention_mask")), make_tokenizer(), "fake")
        self.assertEqual(embedder.dimension, 4)

    def test_non_finite_output_is_an_error(self):
        session = FakeSession()
        embedder = Embedder(session, make_tokenizer(), "fake")
        session.mode = "nan"
        with self.assertRaises(ValueError):
            embedder.embed_documents(["a"])

    def test_zero_vector_is_an_error(self):
        session = FakeSession()
        embedder = Embedder(session, make_tokenizer(), "fake")
        session.mode = "zero"
        with self.assertRaises(ValueError):
            embedder.embed_documents(["a"])

    def test_wrong_output_rank_is_an_error(self):
        session = FakeSession()
        embedder = Embedder(session, make_tokenizer(), "fake")
        session.mode = "flat"
        with self.assertRaises(ValueError):
            embedder.embed_documents(["a"])


class FromDirectoryTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write_model(self, model_bytes=TINY_MODEL):
        (self.dir / "model.onnx").write_bytes(model_bytes)
        make_tokenizer().save(str(self.dir / "tokenizer.json"))

    def test_missing_files_give_a_helpful_error(self):
        with self.assertRaises(ModelNotFoundError) as caught:
            Embedder.from_directory(self.dir)
        self.assertIn("download_model", str(caught.exception))

    def test_missing_tokenizer_only(self):
        (self.dir / "model.onnx").write_bytes(TINY_MODEL)
        with self.assertRaises(ModelNotFoundError):
            Embedder.from_directory(self.dir)

    def test_loads_and_embeds(self):
        self.write_model()
        embedder = Embedder.from_directory(self.dir)
        vector = embedder.embed_documents(["statins lower cholesterol"])[0]
        np.testing.assert_allclose(vector, expected_vector([2, 4, 5, 6, 3]), atol=1e-5)

    def test_identity_is_stable_and_depends_on_model_bytes_and_length(self):
        self.write_model()
        first = Embedder.from_directory(self.dir).identity
        self.assertEqual(first, Embedder.from_directory(self.dir).identity)
        self.assertNotEqual(first, Embedder.from_directory(self.dir, max_length=64).identity)
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        (Path(other.name) / "model.onnx").write_bytes(TINY_MODEL)
        changed = make_tokenizer()
        changed.add_tokens(["extraword"])  # same model, slightly different tokenizer file
        changed.save(str(Path(other.name) / "tokenizer.json"))
        self.assertNotEqual(first, Embedder.from_directory(other.name).identity)


if __name__ == "__main__":
    unittest.main()