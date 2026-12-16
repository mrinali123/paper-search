"""Shared helpers for the embedding tests.

TINY_MODEL is a real ONNX network of 1.5 KB that does what bge does in miniature:
every token id is looked up in a table of 8 numbers, and the first token's output
also adds up all the real (unmasked) tokens. So onnxruntime really runs, the
attention mask really matters, and the expected answer can be computed by hand.
The table is reproduced here so tests can check the outputs independently.
"""
import base64

import numpy as np
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

TINY_MODEL_B64 = (
    "CAg69gsKLAoFdGFibGUKCWlucHV0X2lkcxIDZW1iIgZHYXRoZXIqCwoEYXhpcxgAoAECCikKDmF0"
    "dGVudGlvbl9tYXNrEgZtYXNrX2YiBENhc3QqCQoCdG8YAaABAgohCgZtYXNrX2YKBWF4ZXMyEgVt"
    "YXNrMyIJVW5zcXVlZXplChkKA2VtYgoFbWFzazMSBm1hc2tlZCIDTXVsCjIKBm1hc2tlZAoFYXhl"
    "czESBXRvdGFsIglSZWR1Y2VTdW0qDwoIa2VlcGRpbXMYAaABAgokCgNlbWIKBXRvdGFsEhFsYXN0"
    "X2hpZGRlbl9zdGF0ZSIDQWRkEgx0aW55X2VuY29kZXIqkAgIIAgIEAFCBXRhYmxlSoAIwcrhP83M"
    "zD6+n3o/i2wPQKAa7z+sHHq/MzNzP76fGr6q8dK9mG7SPrx0Ez6sHLo/5dBCPyPb+T34U+M+DAKr"
    "PmQ7vz+F61G+iUGgPr6fWr9aZCPAi2wnPxsvXT+28z2/rkcRQKwcur9/ajw97nw/vlg5xD8xCLw/"
    "UrgePjeJwT74U2O/aJH9vw4tsr53vh8+pHCdPyPbmT/dJMa+vp+avqJFhr+PwrW/NV7av166+T9c"
    "jwK/iUHgvk5ioL956UY/jZfOv6wcWr64HmW/3STGPuXQAr8CK5e/QmDlvNEi2z5MN4k9vp+aPtNN"
    "Ir8j27m+MQgsv+xRuL7FIFC/ke3cv30/NT7y0s2+16PQv1YO7T4nMWi/9P1UPb6fOj+TGAQ+wcqR"
    "P3sUnr/y0s0+KVwvv9v5Xr9YORS/d76fvkJgZT24HpW/8KdmP42X7j6mm8S/yXa+PyGw8j956ZY/"
    "7FE4vocWib956YY/BFbOvn9qnD/0/VQ+rBx6P6JFtj70/TQ/WDk0PKab5D9KDAI+8tLNPiUG8T9E"
    "i6y/XI+iv2IQeD/dJJa//tT4P8/3075kOz+/3ST2P2iRvT+gGu8/nu9nP39qXL/hevQ/TDeJvt9P"
    "TT+YbnI/UrgevhsvHT8xCGw/EoPAPgisjL91k5g+XrqpP4XrMb+amRm+Urjevgis7D8xCCw/TmLQ"
    "PrgeRb/n+wk/RIssv28SAz3l0CK/Vg4tP0a2Ez/0/VS+g8DKPm3ni78X2b6/nMTgPgwCKz5cjyI/"
    "EoMYQPypcT9eumm/2/mOP7ByqL9Ei+y+lkOLvZZD2z9SuD6/vHRTvzm0yL1euim/iUGQP3E9ir/l"
    "0JK/iUHgvtv5/r49Cvc/qvFyP1g5tD3NzJy/YhBYPwAAgL+PwsW/YhCYP9NNoj6oxms/+FOjPlpk"
    "Wz/wpya/HVqEv42XLj9okU2/16Mwv9V46b6WQ4s8fT+1vgAAsL8v3SS/okUOwAAAID9WDs2/30+N"
    "v/T9VD2kcD2/BoHFPwaBpb85tIg+d74fvQaBlb9U4wU/xSAwvsuhRT+q8VI/mG4KQNEiqz+R7by+"
    "arx0vs3MjD8Uric/CtcjP9v5zr+mm8S8ke08vylcjz45tMi9w/VoP9NNoj5MN0k/jZfuvvypcb+F"
    "69G+lkOLvEoMwj51kxBAMQgsvWq8dL/pJrG+aJHtvqJF9j59P8W/JQaBPZzEID5okW0+/tQYv0a2"
    "c76iRba/f2r8vgwCC7/0/dQ+z/eTv57vRz9kO78/4XoEwKwc2j7fTy0/bxIjv5ZDy74nMQi+dZOY"
    "vj81nr4rh9a/vHSTP3E9ij/FIFC/46W7v0JgBT+8dBO/c2gRPvhTo77pJjE/hesxPyoVCAEQB0IF"
    "YXhlczJKCAIAAAAAAAAAKhUIARAHQgVheGVzMUoIAQAAAAAAAABaJgoJaW5wdXRfaWRzEhkKFwgH"
    "EhMKBxIFYmF0Y2gKCBIGdG9rZW5zWisKDmF0dGVudGlvbl9tYXNrEhkKFwgHEhMKBxIFYmF0Y2gK"
    "CBIGdG9rZW5zWisKDnRva2VuX3R5cGVfaWRzEhkKFwgHEhMKBxIFYmF0Y2gKCBIGdG9rZW5zYjIK"
    "EWxhc3RfaGlkZGVuX3N0YXRlEh0KGwgBEhcKBxIFYmF0Y2gKCBIGdG9rZW5zCgIICEIECgAQDQ=="
)
TINY_MODEL = base64.b64decode(TINY_MODEL_B64)

# Words the toy tokenizer knows. Ids 0-3 are special tokens, as in BERT-style models.
WORDS = ["statins", "lower", "cholesterol", "football", "match", "won", "the", "a", "b", "c", "d", "e", "f"]
VOCAB = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3}
for word in WORDS:
    VOCAB[word] = len(VOCAB)
TABLE = np.round(np.random.RandomState(0).normal(size=(32, 8)), 3).astype(np.float32)


def make_tokenizer():
    tokenizer = Tokenizer(models.WordPiece(vocab=dict(VOCAB), unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.Lowercase()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return tokenizer


def expected_vector(token_ids):
    """What the tiny model's pooled (first-token) output must be, then normalised, computed by hand."""
    vector = TABLE[token_ids[0]] + TABLE[list(token_ids)].sum(axis=0)
    return vector / np.linalg.norm(vector)