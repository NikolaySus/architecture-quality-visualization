"""Serialize and verify a published bare BERT tokenizer in the pinned, offline probe runtime."""

from itertools import chain
from pathlib import Path
import sys

from research.language_resources.storage import atomic_json, digest_file


def convert(original, view):
    """Serialize exactly the fast tokenizer produced offline from the pinned bare WordPiece vocabulary."""
    from transformers import AutoTokenizer
    import transformers
    import tokenizers
    from research.language_resources.enrichment_probe_bank import probe_bank
    from .weights import LEXICAL_TRIPLETS

    if (transformers.__version__, tokenizers.__version__) != ("4.57.1", "0.22.2"):
        raise ValueError("Unexpected tokenizer runtime")
    src = AutoTokenizer.from_pretrained(original, local_files_only=True, trust_remote_code=False, use_fast=True)
    if src.__class__.__name__ != "BertTokenizerFast" or src.do_lower_case:
        raise ValueError("Expected the published cased BERT WordPiece vocabulary")
    vocab = {word: i for i, word in enumerate((original/"vocab.txt").read_text(encoding="utf8").splitlines())}
    if src.get_vocab() != vocab:
        raise ValueError("HF reindexed or extended the published vocabulary")
    dstfile = view / "tokenizer.json"
    src.backend_tokenizer.save(str(dstfile), pretty=False)
    dst = AutoTokenizer.from_pretrained(view, local_files_only=True, trust_remote_code=False, use_fast=True)
    if dst.get_vocab() != vocab or src.special_tokens_map != dst.special_tokens_map:
        raise ValueError("Tokenizer conversion changed vocabulary or special tokens")
    phrases = {t[k] for t in probe_bank()["triplets"] for k in ("anchor", "positive", "negative")}
    words = set(chain.from_iterable(chain.from_iterable(LEXICAL_TRIPLETS.values())))
    inputs = sorted(phrases | words | {"", "ё Ё е Е", "Ёлка\tдома", "с 7-го", "😺", "о " * 520})
    for special in (True, False):
        args = dict(add_special_tokens=special, padding=True, truncation=True, max_length=512,
                    return_offsets_mapping=True, return_special_tokens_mask=True)
        if dict(src(inputs, **args)) != dict(dst(inputs, **args)):
            raise ValueError("WordPiece roundtrip changed the independent probes")
    return {"tokenizer": src.__class__.__name__, "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__, "tokens": len(vocab), "distinct_inputs": len(inputs),
            "raw_vocab_sha256": digest_file(original/"vocab.txt"), "fast_json_sha256": digest_file(dstfile)}


if __name__ == "__main__":
    original, view, audit = map(Path, sys.argv[1:])
    atomic_json(audit, convert(original, view))
