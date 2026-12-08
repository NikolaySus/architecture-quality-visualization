"""Build graph/weight/probe artifacts offline and evaluate a sealed encoder panel."""

import argparse
import gzip
import json
from pathlib import Path
import tempfile

from filelock import FileLock
import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from research.rumteb_benchmark_selection.task_cycle import DEFAULT_WORK
from research.rumteb_benchmark_selection.task_lemma_channel import BM25_RELEASE
from .comparison import predictions, signals, summarize
from .representation import checksum, load_package, package_model, source_hash


MODULE = Path(__file__).resolve().parent
PROTOCOL_FILE = MODULE / "protocol.json"


def task_moments(work, tasks):
    directory = work / "bm25_second/releases" / BM25_RELEASE
    result = read_json(directory / "results.json")
    if checksum(result) != BM25_RELEASE:
        raise ValueError("Different lexical benchmark release")
    moments = {}
    for task in tasks:
        path = directory / (task + ".jsonl.gz")
        if digest_file(path) != result["query_files"][path.name]:
            raise ValueError("Changed lexical task data")
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = [r for r in map(json.loads, f) if r["population"] == "original"]
        if len({r["qid"] for r in rows}) != result["tasks"][task]["original"]["queries"] or any(
                r["nrel_outside"] for r in rows):
            raise ValueError("Unexpected original query population")
        x = np.asarray([r["form"]["official"] for r in rows])
        moments[task] = {"queries": len(rows), "bm25": float(x.mean()),
                         "bm25_squared": float(np.mean(x*x)), "ceiling": float(np.mean([r["nrel"]>0 for r in rows]))}
    return moments


def build(work, available_only=False):
    from .panel import panel_models
    proto = read_json(PROTOCOL_FILE)
    models = panel_models(work, verify=True, available_only=available_only)
    root = work / "model_representation"
    keys, packages = {}, {}
    for m in models:
        name = m["model_id"]
        print(f"Extracting {name}", flush=True)
        keys[name], packages[name] = package_model(m, root)
    if available_only:
        return {"processed": list(keys), "complete_panel_required_for_evaluation": True}
    moments = task_moments(work, proto["tasks"])
    families = {m["model_id"]: m["family"] for m in models}
    exposure = {m["model_id"]: m.get("training_disclosure") for m in models}
    frozen = {"protocol": checksum(proto), "code": {k: source_hash(MODULE / k) for k in
              ("__main__.py", "comparison.py", "panel.py")}, "packages": keys, "families": families,
              "panel_manifest": checksum(read_json(MODULE/"panel_manifest.json")),
              "prior_encoders": [m["model_id"] for m in models if m["prior_encoder"]],
              "exposure": exposure, "task_moments": moments, "bm25_source": BM25_RELEASE,
              "feature_hashes": {n: checksum(p) for n,p in packages.items()},
              "predictions": {n: {t: predictions(signals(p), data) for t,data in moments.items()}
                              for n,p in packages.items()}}
    path = root / "freezes" / (checksum(frozen) + ".json")
    if path.exists() and read_json(path) != frozen:
        raise ValueError("Pre-evaluation freeze mismatch")
    atomic_json(path, frozen)
    atomic_json(root / "frozen.json", {"id": path.stem})
    return {"freeze":path.stem, "models":len(models), "lineages":len(set(families.values()))}


def evaluate(work):
    from .panel import quality_targets
    from .report import render
    root = work / "model_representation"
    pointer = read_json(root / "frozen.json")
    if not pointer:
        raise ValueError("Complete the representation build before evaluation")
    frozen = read_json(root / "freezes" / (pointer["id"] + ".json"))
    proto = read_json(PROTOCOL_FILE)
    if (checksum(frozen) != pointer["id"] or checksum(proto) != frozen["protocol"] or
            checksum(read_json(MODULE/"panel_manifest.json")) != frozen["panel_manifest"] or
            any(source_hash(MODULE/k) != v for k,v in frozen["code"].items())):
        raise ValueError("Frozen analysis contract changed")
    packages = {}
    for n,k in frozen["packages"].items():
        packages[n] = load_package(root, k)
        if checksum(packages[n]) != frozen["feature_hashes"][n]:
            raise ValueError(f"Changed package: {n}")
    labels = quality_targets(list(packages), work=work)
    panel = {n: {"family": f, "prior_encoder": n in frozen["prior_encoders"]} for n,f in frozen["families"].items()}
    result = summarize(packages, panel, labels, frozen["task_moments"], proto)
    for n, tasks in frozen["predictions"].items():
        for t, values in tasks.items():
            if any(result["predictions"][t][n][k] != v for k,v in values.items()):
                raise ValueError("A forecast differs from its pre-evaluation value")
    result.update(freeze=pointer["id"], targets_sha256=checksum(labels), exposure=frozen["exposure"])
    dest = root / "releases" / checksum(result)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"release"
        stage.mkdir()
        atomic_json(stage/"results.json", result)
        (stage/"report.md").write_text(render(result), encoding="utf-8", newline="\n")
        if dest.exists():
            if any(digest_file(p) != digest_file(dest/p.name) for p in stage.iterdir()):
                raise ValueError("Reproduction differs from previous release")
        else:
            stage.rename(dest)
    atomic_json(root/"active.json", {"release":dest.name,"results_sha256":digest_file(dest/"results.json")})
    return {"release":dest.name,"report":str(dest/"report.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("build", "evaluate", "describe", "fusion-freeze", "fusion-evaluate"))
    parser.add_argument("checkpoint", type=Path, nargs="?", help="Local BERT-family sentence encoder for describe")
    parser.add_argument("--pooling", choices=("cls", "mean"), help="Explicit published rule for a bare encoder")
    parser.add_argument("--query-prefix")
    parser.add_argument("--passage-prefix")
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--available-only", action="store_true", help="Extract available models ahead of publication")
    args = parser.parse_args()
    work = args.work.resolve()
    root = work/"model_representation"
    root.mkdir(parents=True, exist_ok=True)
    if args.command == "describe":
        if args.checkpoint is None or (args.query_prefix is None) != (args.passage_prefix is None):
            parser.error("describe needs a checkpoint; pass both role prefixes or leave both at their native defaults")
        roles = None if args.query_prefix is None else {"query":args.query_prefix, "passage":args.passage_prefix}
        key, _ = package_model({"model_id":args.checkpoint.name, "revision":"local-content",
                                "path":args.checkpoint, "pooling":args.pooling, "prompts":roles}, root)
        print(root/"packages"/key/"representation.json")
        return
    if args.checkpoint is not None:
        parser.error("Only describe takes a checkpoint")
    with FileLock(str(root/"cycle.lock")):
        if args.command == "build":
            out = build(work, args.available_only)
        elif args.command == "evaluate":
            out = evaluate(work)
        else:
            from . import fusion
            out = fusion.freeze(work) if args.command == "fusion-freeze" else fusion.evaluate(work)
    print(json.dumps(out,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
