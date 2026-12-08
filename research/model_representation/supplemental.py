"""Held-out same-G checkpoint comparison. Use fetch, freeze, then evaluate (labels opened last)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from math import fsum, isfinite
from pathlib import Path

from research.language_resources.storage import atomic_json, read_json
from . import panel
from .__main__ import task_moments
from .comparison import BASE, predictions, signals
from .representation import checksum, package_model, source_hash


MODULE = Path(__file__).resolve().parent
MANIFEST = MODULE / "supplemental_manifest.json"
RULE = {
    "population": "Two independently numbered medium Snowflake checkpoints outside the primary panel. "
                  "All pairs within the preregistered set must have exactly identical G under structure_sha256.",
    "primary": ["static", "functional"],
    "baselines": list(BASE),
    "diagnostics": ["graph", "weights", "lexical_mean_margin", "near", "far", "near_margin", "far_margin"],
    "scoring": "Signed second-minus-first difference. A correct direction earns 1; a predicted tie earns "
               "0.5; an incorrect direction earns 0. Observed ties excluded. Only exact numeric ties count. "
               "Mean cosine margins are signed, with higher values favored. No threshold tuning.",
    "inference": "Descriptive only. Four scores share two question corpora, one checkpoint pair and one lineage.",
    "target_scope": "The published model files specify 768-dimensional CLS and no output truncation. "
                    "MTEB 1.18.0's descriptive embed_dim for v1.5 was 256; its standard SentenceTransformer "
                    "loader does not apply embed_dim and MTEB 1.39.1 records 768. Individual score receipts "
                    "do not log optional runtime overrides. Results compare published scores, not a new benchmark run.",
}


def axes(package, moments):
    signal = signals(package)
    responses = package["probe"]["functional"]["responses"].values()
    if not responses:
        raise ValueError("Empty independent probe bank")
    raw = {k: signal[k] for k in (*BASE, "graph", "weights", "near", "far")}
    raw["lexical_mean_margin"] = package["weights"]["descriptors"]["lexical_mean_margin"]
    for arm in ("near", "far"):
        raw[arm+"_margin"] = fsum(r["positive"]-r[arm] for r in responses) / len(responses)
    return {t: {**raw, **{k: v for k, v in predictions(signal, data).items() if k in RULE["primary"]}}
            for t, data in moments.items()}


def freeze(work, registry):
    root = work / "model_representation"
    moments = task_moments(work, registry["task_axes"])
    entries = {}
    for name, spec in sorted(registry["models"].items()):
        path, _ = panel._directories(work, name, spec)
        panel._verify(path, spec)
        key, p = package_model(dict(model_id=name, path=path, **spec), root)
        entries[name] = {"revision": spec["revision"], "package": key, "sha256": checksum(p),
                         "structure": p["graph"]["structure_sha256"], "predictions": axes(p, moments)}
    if len(entries) < 2 or len({x["structure"] for x in entries.values()}) != 1:
        raise ValueError("The enrolled supplemental checkpoints do not share one strictly identical G")
    record = {"registry": checksum(registry), "rule": RULE, "moments": moments, "models": entries,
              "code": {p: source_hash(MODULE/p) for p in ("supplemental.py", "comparison.py", "__main__.py", "panel.py")}}
    key = checksum(record)
    atomic_json(root / "supplemental/freezes" / (key+".json"), record)
    atomic_json(root / "supplemental/frozen.json", {"id": key})
    return key


def compare(entries, labels):
    """Compare every enrolled pair on every registered task, retaining raw predictions and measured scores."""
    if entries.keys() != labels.keys() or len(entries) < 2:
        raise ValueError("Incomplete supplemental panel")
    pairs = []
    for a, b in combinations(sorted(entries), 2):
        if entries[a]["structure"] != entries[b]["structure"]:
            raise ValueError("Cross-architecture comparison is outside this protocol")
        left, right = entries[a]["predictions"], entries[b]["predictions"]
        if not left.keys() == right.keys() == labels[a].keys() == labels[b].keys():
            raise ValueError("Mismatched task labels")
        scores, totals = {}, {}
        for task in sorted(left):
            delta = labels[b][task] - labels[a][task]
            if left[task].keys() != right[task].keys() or not isfinite(delta):
                raise ValueError("Missing or invalid pair data")
            details = {}
            for method in left[task]:
                d = right[task][method] - left[task][method]
                if not isfinite(d):
                    raise ValueError("Nonfinite prediction")
                credit = None if delta == 0 else 0.5 if d == 0 else float((d > 0) == (delta > 0))
                details[method] = {"delta": d, "credit": credit}
                counter = totals.setdefault(method, {"correct": 0, "incorrect": 0, "tied": 0, "observed_tie": 0})
                counter[{1.: "correct", 0.: "incorrect", .5: "tied", None: "observed_tie"}[credit]] += 1
            scores[task] = {"observed_delta": delta, "methods": details}
        for counts in totals.values():
            n = sum(counts[k] for k in ("correct", "incorrect", "tied"))
            counts["average_credit"] = (counts["correct"] + .5*counts["tied"])/n if n else None
        pairs.append({"first": a, "second": b, "structure": entries[a]["structure"], "tasks": scores,
                      "direction_totals": totals})
    return {"models": entries, "targets": labels, "pairs": pairs}


def evaluate(work, registry):
    root = work / "model_representation/supplemental"
    key = read_json(root / "frozen.json")["id"]
    record = read_json(root / "freezes" / (key+".json"))
    if (checksum(record) != key or checksum(registry) != record["registry"] or record["rule"] != RULE or
            any(source_hash(MODULE/k) != h for k, h in record["code"].items())):
        raise ValueError("Supplemental inputs changed after the freeze")
    labels = {}
    for name, spec in registry["models"].items():
        _, path = panel._directories(work, name, spec)
        labels[name] = {t: panel._target(path/(t+".json"), t, registry["task_axes"][t], receipt)
                        for t, receipt in spec["targets"].items()}
    data = {"freeze": key, "rule": RULE, **compare(record["models"], labels)}
    out = root / "releases" / checksum(data) / "results.json"
    atomic_json(out, data)
    atomic_json(root / "active.json", {"id": out.parent.name})
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "freeze", "evaluate"))
    parser.add_argument("--work", type=Path, default=panel.DEFAULT_WORK)
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    if args.command == "fetch":
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda name: panel._fetch_model(args.work, manifest, name), manifest["models"]))
    elif args.command == "freeze":
        print(freeze(args.work, manifest))
    else:
        print(evaluate(args.work, manifest))
