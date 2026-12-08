"""Check one exact embedding reparameterization on the frozen Russian checkpoint, without benchmark data."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from .graph import build_graph
from .panel import DEFAULT_WORK, REGISTRY, _directories, _matches, _verify
from .representation import checksum, source_hash
from .weights import _arrays, _child, _lexical, _number_array, _scan, _token_ids


MODEL = "sergeyzh/rubert-tiny-turbo"
AMPLITUDE = .15


def compare_gauge(rows, row_ids, lexical_ids, contexts, scale, bias, epsilon):
    """x_i -> x_i + a_i 1. The first LayerNorm cancels a_i for every position and segment."""
    original = np.asarray(rows, dtype=np.float64)
    shifted = original + AMPLITUDE * np.sin(row_ids)[:, None]

    def center(x):
        return x - x.mean(axis=1, keepdims=True)

    def after_norm(x):
        c = center(x)
        return (c / np.sqrt((c*c).mean(axis=1, keepdims=True) + epsilon)) * scale + bias

    def contrasts(x):
        details, scores = _lexical(x, lexical_ids)
        return scores["lexical_win_fraction"], [r["margin"] for r in details["triplets"]]

    before, _ = contrasts(original)
    after, _ = contrasts(shifted)
    centered, margins = contrasts(center(original))
    shifted_centered, shifted_margins = contrasts(center(shifted))
    return {"maximum_first_layernorm_difference": max(float(np.abs(
                after_norm(original + ctx) - after_norm(shifted + ctx)).max()) for ctx in contexts),
            "original_lexical_win": before, "shifted_lexical_win": after,
            "centered_lexical_win": centered, "shifted_centered_lexical_win": shifted_centered,
            "maximum_centered_margin_difference": max((abs(a - b) for a,b in zip(margins, shifted_margins)
                                                       if a is not None and b is not None), default=0.),
            "maximum_centered_row_difference": float(np.max(np.abs(center(original) - center(shifted))))}


def run(work=DEFAULT_WORK):
    spec = read_json(REGISTRY)["models"][MODEL]
    path, _ = _directories(work, MODEL, spec)
    _verify(path, spec, verify_files=False)
    graph = build_graph(path, pooling=spec["pooling"], normalize=True, prefixes=spec["prompts"])
    prefix = "embeddings."
    names = ["word_embeddings.weight", "position_embeddings.weight", "token_type_embeddings.weight",
             "LayerNorm.weight", "LayerNorm.bias"]
    ports = {k: graph["ports"][prefix + k] for k in names}
    backbone = (path / ports[names[0]]["file"]).parent
    config = read_json(backbone / "config.json")
    tokenizer = backbone / "tokenizer.json"
    files = {port["file"] for port in ports.values()} | {
        tokenizer.relative_to(path).as_posix(), (backbone / "config.json").relative_to(path).as_posix()}
    fingerprints = {}
    for file in sorted(files):
        size, native = spec["files"][file]
        if not _matches(path / file, size, native):
            raise ValueError(f"Checkpoint failed its registered content check: {file}")
        fingerprints[file] = {"native": native, "sha256": native if len(native) == 64 else digest_file(path / file)}
    try:
        ids = _token_ids(backbone)
    except ModuleNotFoundError as exc:
        if exc.name != "tokenizers":
            raise
        ids = _child("tokens", {"directory": str(backbone)})
    used = sorted({i for pieces in ids.values() for i in pieces})
    index = {u: i for i, u in enumerate(used)}
    local_ids = {word: [index[j] for j in pieces] for word, pieces in ids.items()}
    entries = _scan(backbone)
    by_name = {k: p["alias_of"] or p["tensor"] for k, p in ports.items()}
    values = {}
    for tensor, a in _arrays(backbone, entries, set(by_name.values())):
        if tensor == by_name[names[0]]:
            a = a[used]
        values[tensor] = _number_array(a, entries[tensor]["dtype"], np.float64)
    word, position, segment, scale, bias = (values[by_name[k]] for k in names)
    pos_ids, seg_ids = [0, 1, 7], sorted({0, len(segment)-1})
    contexts = [position[p] + segment[s] for p in pos_ids for s in seg_ids]
    eps = float(config["layer_norm_eps"])
    result = {"model": MODEL, "revision": spec["revision"], "files": fingerprints,
              "source_sha256": {f: source_hash(Path(__file__).with_name(f))
                                for f in ("invariance_audit.py", "weights.py", "graph.py")},
              "graph_structure_sha256": graph["structure_sha256"], "tensors": by_name,
              "rule": "For any token ID i add 0.15*sin(i) to every coordinate of its input embedding; run in memory at float64.",
              "row_count": len(used), "row_ids": used, "word_to_token_ids_sha256": checksum(ids),
              "position_ids": pos_ids, "token_type_ids": seg_ids, "layer_norm_eps": eps,
              "results": compare_gauge(word, used, local_ids, contexts, scale, bias, eps)}
    dest = Path(work) / "model_representation/audit/embedding-gauge-rubert-tiny-turbo.json"
    atomic_json(dest, result)
    return dest, result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    path, report = run(args.work)
    print(path)
    print(json.dumps(report["results"], sort_keys=True))
