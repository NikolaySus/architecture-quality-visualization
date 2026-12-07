"""Prepare, freeze, validate and publish one reproducible T(B,L) cycle."""

import gzip
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from filelock import FileLock

from research.language_resources.storage import (
    Workspace,
    atomic_json,
    digest_file,
    read_json,
    safe_target,
)
from . import task_data, task_validation


MODULE = Path(__file__).resolve().parent
DEFAULT_WORK = MODULE / "work"


def protocol():
    return read_json(MODULE / "task_protocol.json")


def _hash(value):
    b = json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(b).hexdigest()


def _code(name):
    return hashlib.sha256((MODULE / name).read_text(encoding="utf-8").encode()).hexdigest()


def _rules():
    names = [
        "task_cycle.py",
        "task_validation.py",
        "task_metrics.py",
        "task_audit.py",
        "task_data.py",
        "task_features.py",
        "task_lexicon.py",
        "task_index.py",
        "task_development.py",
        "task_inputs.py",
        "../language_resources/text.py",
        "../language_resources/enrichment_dependencies.py",
        "../language_resources/lexeme_profiles.py",
        "../language_resources/enrichment_probes.py",
        "../language_resources/enrichment_probe_models.json",
        "../language_resources/enrichment_probe_runtime.txt",
    ]
    names += [p.name for p in sorted(MODULE.glob("task_models*.py"))]
    return {name: _code(name) for name in names}


def _language(p):
    from .task_inputs import verify_inputs

    w = Workspace()
    g = w.generation()
    if not g or g["id"] != p["language_generation"]:
        raise ValueError("The registered language generation is not active")
    pointer = w.root / "tensor" / (g["id"] + "-enriched") / "active.json"
    if read_json(pointer)["release"] != p["language_release"]:
        raise ValueError("The language enrichment release differs from the registered input")
    return {
        "generation": g["id"],
        "release": p["language_release"],
        "graph": g["fingerprints"]["graph"],
        "current_sha256": digest_file(w.root / "current.json"),
        "enriched_sha256": digest_file(pointer),
        "feature_inputs": verify_inputs(),
    }


def _development_rows(task, work):
    from .task_features import load_feature_rows

    return [r for r in load_feature_rows(task, work) if r["split"] == "dev"]


def prepare(work):
    p = protocol()
    language = _language(p)
    if shutil.disk_usage(work.parent).free < 1_000_000_000:
        raise OSError("At least 1 GB free is required to acquire the pinned sources")
    prepared = task_data.prepare(work)
    return {"language": language, "prepared": prepared["signature"], "tasks": p["tasks"]}


def build(work):
    from .task_features import build_features

    work = Path(work)
    prepare(work)
    p = protocol()
    if shutil.disk_usage(work).free < 2_000_000_000:
        raise OSError("At least 2 GB free is required for candidate packages and validation")
    languages = _language(p)
    with FileLock(str(work / "cycle.lock")):
        prepared = read_json(work / "prepared" / "active.json")
        dev, packages = {}, {}
        for name in p["tasks"]:
            task = task_data.load_task(work, name)
            m = build_features(task, work)
            packages[name] = {"signature": m["signature"], "files": m["files"]}
            dev[name] = _development_rows(task, work)
        if _language(p) != languages:
            raise ValueError("Language inputs changed during build")
        if prepared != read_json(work / "prepared" / "active.json"):
            raise ValueError("Benchmark inputs changed during build")
        choice = task_validation.choose_on_development(dev, p)
        if {"MIRACLReranking", "RuBQReranking"}.issubset(dev):
            from .task_development import run as analyze_development

            diagnostics = analyze_development(work)
            value = read_json(diagnostics)
            choice["reranking_diagnostics"] = {
                "file": diagnostics.relative_to(work).as_posix(),
                "sha256": digest_file(diagnostics),
                "tasks": {
                    r["task"]: {k: r[k] for k in ("queries", "groups", "mean")} for r in value["tasks"]
                },
            }
        identity = {
            "protocol": p,
            "language": languages,
            "prepared": prepared,
            "features": packages,
            "rules": _rules(),
            "control_query_labels": "descriptors can include judgments; scores are fixed before matching gold; "
            "development selection receives development rows only",
            "selection": choice,
        }
        signature = _hash(identity)
        path = work / "cycles" / signature / "freeze.json"
        opened = read_json(work / "control-opened.json")
        if opened and opened["freeze"] != signature:
            raise ValueError("This cycle's control split has already been opened with other rules")
        if path.exists() and read_json(path) != identity:
            raise ValueError("Frozen experiment failed its integrity check")
        if not path.exists():
            atomic_json(path, identity)
        atomic_json(work / "frozen.json", {"freeze": signature})
        return {"freeze": signature, "choices": choice["selected"], "report": str(path)}


def _frozen(work):
    pointer = read_json(work / "frozen.json")
    if not pointer:
        raise ValueError("Run build to freeze the development choices before evaluate")
    signature = pointer["freeze"]
    directory = safe_target(work / "cycles", signature)
    state = read_json(directory / "freeze.json")
    if (
        not state
        or _hash(state) != signature
        or protocol() != state["protocol"]
        or _language(state["protocol"]) != state["language"]
        or _rules() != state["rules"]
        or read_json(work / "prepared" / "active.json") != state["prepared"]
    ):
        raise ValueError("Frozen inputs differ from the active experiment")
    return signature, directory, state


def _write_representation(path, task, rows, accepted, choice, p):
    """The published representation contains language/benchmark facts, never model outputs."""
    from .task_audit import chance
    from .task_metrics import DISCOUNT

    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as out:
        for r in rows:
            row = {
                k: r[k] for k in ("qid", "group", "split", "pool_size", "nrel", "qlen", "doclen_mean")
            }
            row["expected_random_metric"] = chance(r["pool_size"], r["nrel"], task.metric)
            row["ideal_metric"] = float(r["nrel"] > 0)
            if task.metric == "ndcg_at_10":
                row["ideal_dcg_at_10"] = float(DISCOUNT[min(10, r["nrel"])])
            row["explicit_nonrelevant"] = r["coverage"]["explicit_zero"]
            row["unjudged"] = r["coverage"]["unjudged"]
            row["binary_form_metric"] = r["metrics"]["binary_form"]["neutral"]
            row["channels"] = {}
            for purpose in accepted:
                if purpose in p["difficulty"]:
                    row["channels"][purpose] = {k: r["features"][k] for k in p["difficulty"][purpose]}
                else:
                    key = choice[purpose]
                    row["channels"][purpose] = {
                        "ranking": key,
                        "query_metric": r["metrics"][key]["neutral"],
                    }
            row["bm25_metric"] = r["metrics"]["bm25"]["neutral"]
            out.write(
                (json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()
            )


def evaluate(work):
    from .task_audit import benchmark_audit, geometry_audit, pool_audit
    from .task_features import feature_manifest, load_feature_rows
    from .task_models import evaluate_models, load_model_rows

    work = Path(work)
    with FileLock(str(work / "cycle.lock")):
        signature, directory, state = _frozen(work)
        p = state["protocol"]
        tasks = task_data.load_tasks(work)
        for name, t in tasks.items():
            m = feature_manifest(t, work)
            if state["features"][name] != {"signature": m["signature"], "files": m["files"]}:
                raise ValueError("Sealed feature inputs changed")
        checks = benchmark_audit(tasks, work)
        model_manifest = evaluate_models(tasks, work)
        opened = read_json(work / "control-opened.json")
        expected = {"freeze": signature, "validation": _hash(model_manifest)}
        if opened is not None and opened != expected:
            raise ValueError("Control split already opened on other candidate/model inputs")
        if opened is None:
            atomic_json(work / "control-opened.json", expected)
        rows = {name: load_feature_rows(t, work) for name, t in tasks.items()}
        external = {name: load_model_rows(t, work) for name, t in tasks.items()}
        results = task_validation.validate(tasks, rows, external, state["selection"], p)
        results.update(
            {
                "freeze": signature,
                "language": state["language"],
                "official_audit": checks,
                "geometry": geometry_audit(tasks, work, p["models"]),
                "retrieval_shortlists": {
                    name: pool_audit(t, work, rows[name])
                    for name, t in tasks.items()
                    if t.kind == "retrieval"
                },
                "prepared": state["prepared"],
                "model_control_sha256": expected["validation"],
                "development": state["selection"],
            }
        )
        accepted = sorted(k for k, s in results["decisions"].items() if s == "accepted")
        report_id = _hash(results)
        report = directory / (report_id + ".json")
        atomic_json(report, results)
        output = work / "representations"
        output.mkdir(exist_ok=True)
        target = output / report_id
        with TemporaryDirectory(dir=output) as tmp:
            staged = Path(tmp) / "release"
            staged.mkdir()
            published = {
                "freeze": signature,
                "protocol": p["version"],
                "language": state["language"],
                "prepared": state["prepared"],
                "accepted": accepted,
                "tasks": {},
                "ranking_channels": [
                    "bm25",
                    "binary_form",
                    *[state["selection"]["selected"][k] for k in accepted if k in p["rank"]],
                ],
                "evaluation": report.relative_to(work).as_posix(),
                "evaluation_sha256": digest_file(report),
            }
            for name, t in tasks.items():
                path = staged / (name + ".jsonl.gz")
                _write_representation(path, t, rows[name], accepted, state["selection"]["selected"], p)
                published["tasks"][name] = {
                    "queries": len(rows[name]),
                    "revision": t.revision,
                    "metric": t.metric,
                    "kind": t.kind,
                    "rows": path.name,
                    "sha256": digest_file(path),
                    "feature_package": state["features"][name]["signature"],
                    "local_pool_sha256": state["features"][name]["files"]["local-scores.jsonl.gz"],
                }
            atomic_json(staged / "manifest.json", published)
            if target.exists():
                if digest_file(target / "manifest.json") != digest_file(staged / "manifest.json"):
                    raise ValueError("Repeated publication does not reproduce the previous manifest")
                for e in published["tasks"].values():
                    if digest_file(target / e["rows"]) != e["sha256"]:
                        raise ValueError("Published representation is damaged")
            else:
                staged.rename(target)
        if _frozen(work)[0] != signature:
            raise ValueError("Frozen experiment changed during publication")
        atomic_json(
            output / "active.json",
            {"release": report_id, "sha256": digest_file(target / "manifest.json")},
        )
        return {
            "freeze": signature,
            "release": report_id,
            "decisions": results["decisions"],
            "report": str(report),
        }


def published_manifest(work):
    output = Path(work) / "representations"
    pointer = read_json(output / "active.json")
    if not pointer:
        raise ValueError("Run evaluate before opening the published representations")
    directory = safe_target(output, pointer["release"])
    if digest_file(directory / "manifest.json") != pointer["sha256"]:
        raise ValueError("Published manifest checksum mismatch")
    return directory, read_json(directory / "manifest.json")


def load_representation(name, work=DEFAULT_WORK):
    """Return the complete frozen B plus the accepted query features for B and L."""
    root, m = published_manifest(work)
    work = Path(work)
    if m["prepared"] != read_json(work / "prepared" / "active.json") or m["language"] != _language(
        protocol()
    ):
        raise ValueError("Published B or L differs from the current inputs")
    item = m["tasks"][name]
    path = safe_target(root, item["rows"])
    if digest_file(path) != item["sha256"]:
        raise ValueError("Published query rows checksum mismatch")
    task = task_data.load_task(work, name)
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        rows = {r["qid"]: r for r in map(json.loads, stream)}
    if set(rows) != {q.qid for q in task.queries}:
        raise ValueError("Published rows do not cover this benchmark")
    return task, rows


def iter_candidate_pool(name, qid, work=DEFAULT_WORK):
    """Yield document IDs and accepted scores in the local pool (all rerank or BM25 top 100).

    The retrieval benchmark itself always uses its complete corpus in load_representation.
    Coordinates and digests bind this pool to the published B and feature package.
    """
    _, manifest = published_manifest(work)
    task, queries = load_representation(name, work)
    if qid not in queries:
        raise KeyError(qid)
    item = manifest["tasks"][name]
    path = safe_target(Path(work) / "features" / name, item["feature_package"]) / "local-scores.jsonl.gz"
    if digest_file(path) != item["local_pool_sha256"]:
        raise ValueError("Damaged candidate pool")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for record in map(json.loads, stream):
            if record["qid"] == qid:
                for i, doc in enumerate(record["doc_rows"]):
                    yield task.doc_ids[doc], {
                        k: record["scores"][k][i] for k in manifest["ranking_channels"]
                    }
                return
    raise ValueError("Query missing from the published local pool")
