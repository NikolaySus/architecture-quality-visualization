"""Seal, run and replay the independent paired test of BM25 over UD lemmas."""

import argparse
from datetime import datetime, timezone
import gc
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from . import bm25_groups, bm25_scoring, task_cycle, task_data
from .task_features import feature_directory, load_feature_rows
from .task_validation import paired


MODULE = Path(__file__).resolve().parent
PROTOCOL = MODULE / "data/bm25_protocol.json"


def task_digest(task):
    """Bind coordinates, document contents, source groups, pools and all judgments."""
    digest = sha256()

    def append(value):
        digest.update(
            json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            + b"\n"
        )

    append([task.name, task.kind, task.metric, task.revision, task.protocol])
    for key, text in zip(task.doc_ids, task.doc_texts, strict=True):
        append([key, text])
    for q in task.queries:
        append(
            [
                q.qid,
                q.group,
                q.split,
                q.text,
                q.candidates,
                q.excluded,
                sorted(q.gold.items()),
                sorted(q.outside_gold.items()),
            ]
        )
    return digest.hexdigest()


def assemble(work, method):
    from . import bm25_miracl, bm25_rubq

    protocol = read_json(PROTOCOL)
    release, manifest = task_cycle.published_manifest(work)
    first_id, _, first = task_cycle._frozen(work)
    if (release.name, first_id) != (protocol["first_release"], protocol["first_freeze"]):
        raise ValueError("Restore the registered first-cycle release before running the second comparison")
    prior_diagnostic = first["selection"]["reranking_diagnostics"]
    if digest_file(work / prior_diagnostic["file"]) != prior_diagnostic["sha256"]:
        raise ValueError("The first-cycle development reference has changed")
    original = task_data.load_tasks(work)
    mir, mir_source = bm25_miracl.external(
        work, original["MIRACLRetrievalHardNegatives.v2"], original["MIRACLReranking"], pool_method=method
    )
    ru, ru_source = bm25_rubq.external(work, original["RuBQRetrieval"], original["RuBQReranking"])
    external, overlap = bm25_groups.independent_groups(original, {**mir, **ru})
    identity = {}
    for name in protocol["tasks"]:
        entry = manifest["tasks"][name]
        feature = feature_directory(original[name], work)
        if feature.name != entry["feature_package"]:
            raise ValueError(f"Changed first-cycle document index in {name}")
        sig = read_json(feature / "manifest.json")
        if first["features"][name] != {"signature": sig["signature"], "files": sig["files"]}:
            raise ValueError(f"First-cycle feature package differs in {name}")
        identity[name] = {
            "original": task_digest(original[name]),
            "external": task_digest(external[name]),
            "feature_package": feature.name,
        }
    programs = [p for p in MODULE.glob("bm25_*.py") if p.name != "bm25_report.py"]
    if method == "native_bm25_top100":
        programs.append(MODULE / "MiraclPool.java")
    rules = {p.name: sha256(p.read_text(encoding="utf-8").encode()).hexdigest() for p in sorted(programs)}
    freeze = {
        "protocol": protocol,
        "rules": rules,
        "language": first["language"],
        "sources": {"MIRACL": mir_source, "RuBQ": ru_source},
        "pool_method": method,
        "pool_fidelity": mir_source.get("pool_fidelity"),
        "inputs": identity,
        "independent_groups": overlap,
    }
    return original, external, freeze


def _average(rows, mode, metric="neutral"):
    return float(np.mean([row[mode][metric] for row in rows])) if rows else None


def summarize(rows, protocol, *, is_external):
    if not rows or len({r["qid"] for r in rows}) != len(rows):
        raise ValueError("Empty population or duplicate query")
    groups = [row["group"] for row in rows]
    delta = [row["lemma"]["neutral"] - row["form"]["neutral"] for row in rows]
    interval = (
        paired(delta, groups, len(protocol["tasks"]), protocol)
        if is_external
        else {"mean": float(np.mean(delta)), "lo": None, "hi": None}
    )
    if is_external:
        status = "improved" if interval["lo"] > 0 else "worse" if interval["hi"] < 0 else "inconclusive"
    else:
        status = "descriptive"
    info = {
        "queries": len(rows),
        "groups": len(set(groups)),
        "form": _average(rows, "form"),
        "lemma": _average(rows, "lemma"),
        "official_form": _average(rows, "form", "official"),
        "official_lemma": _average(rows, "lemma", "official"),
        "interval": interval,
        "status": status,
        "comparisons": sum(r["pool_size"] for r in rows),
        "zero_reachable": sum(r["nrel"] == 0 for r in rows),
        "with_outside": sum(r["nrel_outside"] > 0 for r in rows),
        "diagnostics": {},
    }
    reachable = [r for r in rows if r["nrel"]]
    for name, selected in (
        ("reachable", reachable),
        ("contest", [r for r in reachable if r["pool_size"] > r["nrel"]]),
    ):
        info["diagnostics"][name] = {
            "n": len(selected),
            "form": _average(selected, "form"),
            "lemma": _average(selected, "lemma"),
        }
    return info


def check_reference(task, rows, work):
    previous = {r["qid"]: r["metrics"]["bm25"] for r in load_feature_rows(task, work)}
    current = {r["qid"]: r for r in rows}
    if current.keys() != previous.keys():
        raise ValueError("Query population differs from cycle one")
    errors = [abs(current[k]["form"][m] - previous[k][m]) for k in current for m in ("neutral", "official")]
    diagnostic = {"form_queries": len(rows), "form_max_error": max(errors)}
    if task.kind == "reranking":
        path = work / "analysis/reranking-bm25-development.json"
        stored = read_json(path)
        old = next(v["per_query"] for v in stored["tasks"] if v["task"] == task.name)
        if {r["qid"] for r in old} != {r["qid"] for r in rows if r["split"] == "dev"}:
            raise ValueError("Incomplete first-cycle development reference")
        error = max(abs(current[r["qid"]]["lemma"]["neutral"] - r["lemma_bm25_B"]) for r in old)
        diagnostic.update(lemma_dev_queries=len(old), lemma_dev_max_error=error)
        errors.append(error)
    if max(errors) > 1e-12:
        raise ValueError(f"Original BM25 measurements failed the parity check: {diagnostic}")
    return diagnostic


def _seal(base, freeze):
    signature = task_cycle._hash(freeze)
    target = base / "freezes" / (signature + ".json")
    if target.exists():
        if read_json(target) != freeze:
            raise ValueError("Damaged comparison freeze")
    else:
        atomic_json(target, freeze)
    opened = read_json(base / "opened.json")
    if opened and opened["freeze"] != signature:
        raise ValueError("These questions were already opened under a different comparison")
    atomic_json(base / "frozen.json", {"freeze": signature})
    return signature


def experiment(work, command, method):
    from .bm25_report import render

    work = Path(work).resolve()
    base = work / "bm25_second"
    base.mkdir(parents=True, exist_ok=True)
    with FileLock(str(base / "cycle.lock")):
        original, external, freeze = assemble(work, method)
        prior = read_json(base / "frozen.json")
        signature = task_cycle._hash(freeze)
        if command == "prepare":
            return {
                "freeze": _seal(base, freeze),
                "pool_method": method,
                "groups": {k: v["groups"] for k, v in freeze["independent_groups"].items()},
            }
        if prior != {"freeze": signature} or read_json(base / "freezes" / (signature + ".json")) != freeze:
            raise ValueError("Run prepare with the same inputs and rules before opening the comparison")
        opened = read_json(base / "opened.json")
        if opened and opened["freeze"] != signature:
            raise ValueError("This external cohort was opened under a different comparison")
        protocol = freeze["protocol"]
        historical = {}
        for name in protocol["tasks"]:
            scorer = bm25_scoring.build_scorer(original[name], work)
            old = bm25_scoring.score_task(scorer, original[name])
            historical[name] = old, check_reference(original[name], old, work)
            del scorer
        if not opened:
            atomic_json(
                base / "opened.json",
                {"freeze": signature, "opened_utc": datetime.now(timezone.utc).isoformat()},
            )
        result = {"freeze": signature, "tasks": {}}
        destination = base / "releases"
        destination.mkdir(exist_ok=True)
        with TemporaryDirectory(dir=destination) as tmp:
            staged = Path(tmp) / "release"
            staged.mkdir()
            files = {}
            for name in protocol["tasks"]:
                scorer = bm25_scoring.build_scorer(original[name], work)
                old, parity = historical[name]
                new = bm25_scoring.score_task(scorer, external[name])
                result["tasks"][name] = {
                    "original": summarize(old, protocol, is_external=False),
                    "external": summarize(new, protocol, is_external=True),
                    "parity": parity,
                }
                path = staged / (name + ".jsonl.gz")
                with (
                    path.open("wb") as f,
                    gzip.GzipFile(fileobj=f, filename="", mode="wb", mtime=0) as stream,
                ):
                    for role, population in (("original", old), ("external", new)):
                        for row in population:
                            stream.write(
                                (json.dumps(dict(population=role, **row), sort_keys=True) + "\n").encode()
                            )
                files[path.name] = digest_file(path)
                del scorer
                gc.collect()
                print(f"Verified {name}: {len(old)} original, {len(new)} external", flush=True)
            outcomes = [v["external"]["status"] for v in result["tasks"].values()]
            result["decision"] = (
                "improved"
                if all(x == "improved" for x in outcomes)
                else "worse" if "worse" in outcomes else "inconclusive"
            )
            result["query_files"] = files
            identifier = task_cycle._hash(result)
            atomic_json(staged / "results.json", result)
            (staged / "report.md").write_text(render(result, freeze), encoding="utf-8", newline="\n")
            target = destination / identifier
            if (task_cycle.published_manifest(work)[0].name, task_cycle._frozen(work)[0]) != (
                protocol["first_release"], protocol["first_freeze"]
            ):
                raise ValueError("First-cycle inputs changed during comparison")
            if target.exists():
                if any(digest_file(p) != digest_file(target / p.name) for p in staged.iterdir()):
                    raise ValueError("Repeated comparison differs from published files")
            else:
                staged.rename(target)
        atomic_json(
            base / "active.json",
            {
                "release": identifier,
                "freeze": signature,
                "results_sha256": digest_file(target / "results.json"),
            },
        )
        return {"release": identifier, "decision": result["decision"], "report": str(target / "report.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    parser.add_argument("--work", type=Path, default=task_cycle.DEFAULT_WORK)
    parser.add_argument(
        "--miracl-pool", choices=("native_bm25_top100", "judged_only"), default="native_bm25_top100"
    )
    args = parser.parse_args()
    print(json.dumps(experiment(args.work, args.command, args.miracl_pool), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
