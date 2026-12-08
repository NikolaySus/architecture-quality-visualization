"""Controlled Russian pair: fetch, freeze predictions with graph audit, then open published targets."""

import argparse
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess

from research.language_resources.storage import atomic_json, read_json
from . import panel
from .__main__ import task_moments
from .representation import checksum, package_model, runtime, source_hash
from .supplemental import axes

MODULE = Path(__file__).resolve().parent
MANIFEST = MODULE / "equivalent_graph_manifest.json"
NLU, MT = "ai-forever/sbert_large_nlu_ru", "ai-forever/sbert_large_mt_nlu_ru"
LIMIT = 512
METHODS = ("static", "functional", "blocks", "params", "flops", "l2", "layer_l2")
RULE = {
    "population": [NLU, MT],
    "difference": "MT minus NLU on each of four tasks. One family, two overlapping question corpora.",
    "eligibility": "The registered tokenizer fallback length is the only permitted difference in the full "
                   "executable graph. Require matching effective fast-tokenizer program and explicit limit 512. "
                   "Retain both strict structure hashes and original files.",
    "methods": list(METHODS),
    "scoring": "Primary scores and baselines as registered in protocol.json. Higher is better. "
               "Observed tie excluded; predicted tie 0.5; correct direction 1; incorrect 0. "
               "Report near/far, graph, weights and cosine margins as diagnostics only. No fitting.",
    "scope": "One Russian comparison of published aggregates. The NLU release also belongs to the primary "
             "panel. No assertion about unlogged historical runtime options or a population of independent pairs.",
}
CODE = ("equivalent_graph.py", "equivalent_graph_tokenizer.py", "graph.py", "representation.py",
        "probes.py", "weights.py", "comparison.py", "supplemental.py", "__main__.py", "panel.py", "protocol.json")


def project(graph):
    """Return a fresh complete graph minus provenance, redundant hash, and one inoperative default."""
    data = deepcopy(graph)
    del data["files"], data["structure_sha256"]
    (tokenize,) = [n["attributes"] for n in data["nodes"] if n["id"] == "tokenize"]
    if tokenize["max_length"] != LIMIT or data["descriptors"]["context_length"] != LIMIT:
        raise ValueError("The explicit token limit differs from the registered worker")
    fallback = tokenize["tokenizer"].pop("model_max_length")
    if type(fallback) is not int or fallback < LIMIT:
        raise ValueError("Unexpected fallback length")
    return data, fallback


def audit_graphs(left, right):
    a, left_fallback = project(left)
    b, right_fallback = project(right)
    if left_fallback == right_fallback or left["structure_sha256"] == right["structure_sha256"]:
        raise ValueError("The two distinct registered strict graphs were expected")
    if a != b:
        raise ValueError("Another difference remains in the projected execution graphs")
    return {"strict": [left["structure_sha256"], right["structure_sha256"]],
            "fallback": [left_fallback, right_fallback], "explicit_limit": LIMIT,
            "projected_sha256": checksum(a), "nodes": len(a["nodes"]), "ports": len(a["ports"]),
            "unused_tensors": a["unused_tensors"], "descriptors": a["descriptors"]}


def verify_sources(paths, specs):
    l, r = paths
    left, right = (set(s["files"]) for s in specs)
    if left - right or right - left != {"vocab.txt"}:
        raise ValueError("Unexpected checkpoint files")
    if specs[0]["pooling"] != specs[1]["pooling"] or specs[0]["prompts"] != specs[1]["prompts"]:
        raise ValueError("Different inference wrappers")
    if specs[0]["files"]["model.safetensors"] == specs[1]["files"]["model.safetensors"]:
        raise ValueError("Expected distinct weights")
    deltas = {}
    for f in sorted(left - {"model.safetensors"}):
        if specs[0]["files"][f] == specs[1]["files"][f]:
            continue
        x, y = read_json(l/f), read_json(r/f)
        changes = {k: [x.get(k), y.get(k)] for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k]}
        deltas[f] = changes
    if ({k: set(v) for k, v in deltas.items()} !=
            {"config.json": {"_name_or_path"}, "tokenizer_config.json": {"model_max_length"}}):
        raise ValueError("Another source configuration difference was found")
    if deltas["config.json"]["_name_or_path"] != [NLU, MT]:
        raise ValueError("Unexpected upstream config source")
    vocab = read_json(r/"tokenizer.json")["model"]["vocab"]
    words = (r/"vocab.txt").read_text(encoding="utf-8").split("\n")
    if words[-1] == "":
        words.pop()
    if {word: i for i, word in enumerate(words)} != vocab or len(words) != len(vocab):
        raise ValueError("The extra fallback vocabulary differs from the registered tokenizer")
    return {"configuration_differences": deltas, "shared_vocabulary_ids": len(vocab),
            "extra_file": "vocab.txt", "pooling": specs[0]["pooling"], "prompts": specs[0]["prompts"]}


def tokenizer_audit(path):
    env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    args = [str(runtime()), "-X", "utf8", "-m", "research.model_representation.equivalent_graph_tokenizer",
            str(path), str(LIMIT)]
    return json.loads(subprocess.run(args, check=True, stdout=subprocess.PIPE, env=env).stdout)


def freeze(work, registry):
    if registry["order"] != [NLU, MT] or set(registry["models"]) != {NLU, MT}:
        raise ValueError("Pair differs from registration")
    root = work / "model_representation"
    specs = [registry["models"][name] for name in (NLU, MT)]
    if any(set(spec["targets"]) != set(registry["task_axes"]) for spec in specs) or any(
            specs[0]["targets"][t][1:] != specs[1]["targets"][t][1:] for t in registry["task_axes"]):
        raise ValueError("The pair requires matching dataset revisions, runners and metric fields")
    paths = [panel._directories(work, name, spec)[0] for name, spec in zip((NLU, MT), specs, strict=True)]
    for path, spec in zip(paths, specs, strict=True):
        panel._verify(path, spec)
    source = verify_sources(paths, specs)
    runtimes = [tokenizer_audit(p) for p in paths]
    if runtimes[0] != runtimes[1]:
        raise ValueError("Different effective tokenizer")
    entries, graphs = {}, []
    moments = task_moments(work, registry["task_axes"])
    for name, path, spec in zip((NLU, MT), paths, specs, strict=True):
        key, obj = package_model(dict(model_id=name, path=path, **spec), root)
        graphs.append(obj["graph"])
        entries[name] = {"revision": spec["revision"], "package": key, "representation_sha256": checksum(obj),
                         "predictions": axes(obj, moments)}
    record = {"registry": checksum(registry), "rule": RULE, "models": entries, "moments": moments,
              "tokenizer": runtimes[0], "sources": source, "audit": audit_graphs(*graphs),
              "code": {p: source_hash(MODULE/p) for p in CODE}}
    key = checksum(record)
    dest = root / "equivalent_graph"
    if (dest / "active.json").is_file():
        opened = read_json(dest / "active.json")["id"]
        if read_json(dest / "releases" / opened / "results.json")["freeze"] != key:
            raise ValueError("The labels for this pair have already been opened under another freeze")
    atomic_json(dest / "freezes" / (key + ".json"), record)
    # Keep all frozen predictions independently addressable, including after evaluation.
    atomic_json(dest / "frozen.json", {"id": key})
    return key


def compare(entries, labels, tasks):
    if set(entries) != {NLU, MT} or set(labels) != {NLU, MT}:
        raise ValueError("Incomplete registered pair")
    totals, scores = {}, {}
    for task in tasks:
        a, b = (entries[n]["predictions"][task] for n in (NLU, MT))
        delta = labels[MT][task] - labels[NLU][task]
        if not math.isfinite(delta) or a.keys() != b.keys() or not set(METHODS) <= a.keys():
            raise ValueError("Incomplete directional comparison")
        directions = {}
        for method in a:
            d = b[method] - a[method]
            if not math.isfinite(d):
                raise ValueError("Non-finite method prediction")
            credit = None if delta == 0 else .5 if d == 0 else float((d > 0) == (delta > 0))
            directions[method] = {"delta": d, "credit": credit}
            if credit is not None:
                totals.setdefault(method, []).append(credit)
        scores[task] = {"observed_delta": delta, "predictions": directions}
    return {"tasks": scores, "credit": {k: sum(v)/len(v) for k,v in totals.items()}}


def evaluate(work, registry):
    dest = work / "model_representation/equivalent_graph"
    key = read_json(dest / "frozen.json")["id"]
    record = read_json(dest / "freezes" / (key + ".json"))
    if (checksum(record) != key or record["registry"] != checksum(registry) or record["rule"] != RULE or
            record["code"] != {p: source_hash(MODULE/p) for p in CODE}):
        raise ValueError("The protocol or prediction record changed after freeze")
    book = MODULE.parent / "rumteb_benchmark_selection/evidence/rus_benchmark_scores.json"
    rank = {r["model"]["name"]: r["scoresByTask"] for r in read_json(book)["rows"]}
    labels = {}
    for name in (NLU, MT):
        spec = registry["models"][name]
        _, path = panel._directories(work, name, spec)
        labels[name] = {t: panel._target(path/(t+".json"), t, registry["task_axes"][t], value)
                        for t,value in spec["targets"].items()}
        if set(labels[name]) != registry["task_axes"].keys() or any(
                abs(rank[name][t] - x) > .00000500001 for t, x in labels[name].items()):
            raise ValueError("Published scores disagree with the independent leaderboard response")
    data = {"freeze": key, "rule": RULE, "audit": record["audit"], "targets": labels,
            "leaderboard_sha256": source_hash(book), **compare(record["models"], labels, registry["task_axes"])}
    out = dest / "releases" / checksum(data) / "results.json"
    atomic_json(out, data)
    atomic_json(dest / "active.json", {"id": out.parent.name})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "freeze", "evaluate"))
    parser.add_argument("--work", type=Path, default=panel.DEFAULT_WORK)
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    if args.command == "fetch":
        for name in manifest["order"]:
            panel._fetch_model(args.work, manifest, name)
    elif args.command == "freeze":
        print(freeze(args.work, manifest))
    else:
        print(evaluate(args.work, manifest))
