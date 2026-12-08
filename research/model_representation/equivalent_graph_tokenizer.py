"""Verify the effective fast tokenizer with the same explicit length policy as the probe worker."""

import json
from pathlib import Path
import sys

from research.language_resources.enrichment_probe_bank import probe_bank
from .representation import checksum


def fingerprint(path, limit):
    import transformers
    from transformers import AutoTokenizer

    if transformers.__version__ != "4.57.1":
        raise ValueError("Use the registered transformers 4.57.1 runtime")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
    if type(tokenizer).__name__ != "BertTokenizerFast":
        raise ValueError("Unexpected Sber tokenizer")
    backend = json.loads(tokenizer.backend_tokenizer.to_str())
    bank = probe_bank()["triplets"]
    texts = [row[role] for row in bank for role in ("anchor", "positive", "negative")]
    texts += ["", "Ёж — ёж?!", "Съешь\u0301  Ещё\t２!!!", "🙂\U0010ffff", "[UNK] [SEP]",
              *[" ".join(["и"] * n) for n in (limit-3, limit-2, limit-1, limit, 2*limit)]]
    encoded = tokenizer(texts, truncation=True, max_length=limit, padding=False)
    padded = tokenizer.pad([dict((k, v[i]) for k, v in encoded.items()) for i in range(len(texts))],
                           padding=True)
    if max(map(len, encoded["input_ids"])) != limit:
        raise ValueError("Validation corpus did not cover the explicit truncation boundary")
    return {"class": type(tokenizer).__name__, "backend_sha256": checksum(backend),
            "special_tokens": tokenizer.special_tokens_map, "special_ids": tokenizer.all_special_ids,
            "model_input_names": tokenizer.model_input_names, "padding_side": tokenizer.padding_side,
            "truncation_side": tokenizer.truncation_side, "texts": len(texts), "limit": limit,
            "encoding_sha256": checksum(dict(encoded)), "padded_sha256": checksum(dict(padded))}


if __name__ == "__main__":
    print(json.dumps(fingerprint(Path(sys.argv[1]), int(sys.argv[2])), ensure_ascii=False))
