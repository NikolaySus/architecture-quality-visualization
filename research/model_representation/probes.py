"""Task-independent probes. This worker receives the model and the fixed bank only."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from research.language_resources.enrichment_probe_bank import probe_bank


def distractors(triplets):
    def grams(text):
        clean = " ".join(re.findall(r"[^\W\d_]+", text.casefold(), re.UNICODE))
        return {clean[i:i+3] for i in range(len(clean)-2)}

    positives = {row["id"]: grams(row["positive"]) for row in triplets}
    result = {}
    for row in triplets:
        anchor = grams(row["anchor"])
        candidates = [key for key in positives if key != row["id"]]
        def order(key):
            other = positives[key]
            return -len(anchor & other) / max(len(anchor | other), 1), key
        result[row["id"]] = min(candidates, key=order)
    return result


def fidelity(triplets, tokenizer):
    words = sorted({word for row in triplets for role in ("anchor", "positive", "negative")
                    for word in re.findall(r"[^\W\d_]+", row[role].casefold())})
    ids = tokenizer(words, add_special_tokens=False, padding=False, truncation=False)["input_ids"]
    sizes = [len(p) if p and tokenizer.unk_token_id not in p else 0 for p in ids]
    return {"words": len(words), "unknown": sizes.count(0),
            "fidelity": sum(1 / n for n in sizes if n) / len(words)}


def response_profile(triplets, anchors, positives, negatives):
    """Scores depend only on Gram matrices. Joint rotations of output vectors cancel."""
    vectors = []
    for x in (anchors, positives, negatives):
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or len(x) != len(triplets) or not np.isfinite(x).all():
            raise ValueError("Bad probe coordinates")
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Undefined cosine on a zero encoder output")
        vectors.append(x / norms)
    a, p, n = vectors
    ix = {t["id"]: i for i, t in enumerate(triplets)}
    if len(ix) != len(triplets):
        raise ValueError("Duplicate contrast id")
    others = distractors(triplets)
    details = {}
    for i, row in enumerate(triplets):
        key = row["id"]
        similarity = float(a[i] @ p[i])
        near, far = float(a[i] @ n[i]), float(a[i] @ p[ix[others[key]]])
        details[key] = {"phenomenon": row["phenomenon"], "far_id": others[key],
                        "positive": similarity, "near": near, "far": far}
    def win(rows, arm):
        return float(np.mean([float(r["positive"] > r[arm]) + .5 * (r["positive"] == r[arm]) for r in rows]))
    per_group = {}
    for group in sorted({r["phenomenon"] for r in details.values()}):
        selected = [r for r in details.values() if r["phenomenon"] == group]
        per_group[group] = {k: win(selected, k) for k in ("near", "far")}
    return {"near": win(details.values(), "near"), "far": win(details.values(), "far"),
            "phenomena": per_group, "responses": details}


def measure(path, spec):
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer

    from research.rumteb_benchmark_selection.task_models_worker import encode

    if torch.__version__.split("+")[0] != "2.8.0" or transformers.__version__ != "4.57.1":
        raise ValueError("Use the registered probe runtime: torch 2.8.0 and transformers 4.57.1")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModel.from_pretrained(path, local_files_only=True, trust_remote_code=False,
                                      weights_only=True, attn_implementation="eager").eval().float()
    bank = probe_bank()["triplets"]
    prefix = spec["prefixes"]
    texts = [prefix["query" if role == "anchor" else "passage"] + r[role] for role in
             ("anchor", "positive", "negative") for r in bank]
    if spec["do_lower_case"]:
        texts = [s.lower() for s in texts]
    with torch.inference_mode():
        vectors = encode(model, tokenizer, texts, spec["max_length"], spec["pooling"], "cpu", 2048)
    profile = response_profile(bank, *np.split(vectors, 3))
    return {"tokenizer": fidelity(bank, tokenizer), "functional": profile,
            "vectors_sha256": sha256(vectors.tobytes()).hexdigest(),
            "bank_sha256": sha256(json.dumps(bank, ensure_ascii=False, sort_keys=True).encode()).hexdigest(),
            "runtime": {"torch": str(torch.__version__), "transformers": transformers.__version__,
                        "numpy": np.__version__, "device": "cpu", "dtype": "fp32", "threads": 4}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("spec", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(measure(args.path, json.loads(args.spec.read_bytes())),
                                      sort_keys=True, allow_nan=False), encoding="utf-8")
