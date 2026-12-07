"""Paired ablation of lemma BM25 in predictions of text encoder quality."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from research.language_resources.storage import Workspace, atomic_json, digest_file, read_json
from .task_cycle import DEFAULT_WORK, load_representation
from .task_lemma_channel import load_encoder_targets, load_lemma_channel
from .task_metrics import DISCOUNT
from .task_validation import ridge_predict


MODULE = Path(__file__).resolve().parent
PROTOCOL = MODULE / "data/lemma_prediction_protocol.json"


def signature(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def freeze_protocol(work, prepare=False):
    proto = read_json(PROTOCOL)
    for name, expected in proto["inputs"].items():
        if digest_file(work / name) != expected:
            raise ValueError(f"Restore the registered input: {name}")
    receipt = {"digest": signature(proto), "protocol": proto}
    dest = work / "lemma_prediction/frozen.json"
    if prepare and not dest.exists():
        atomic_json(dest, receipt)
    if read_json(dest) != receipt:
        raise ValueError("Run prepare on the registered inputs; a different protocol requires a new experiment")
    return receipt


def model_skills(proto):
    root = Workspace().root / "enrichment" / proto["probe_directory"]
    if digest_file(root / "report.json") != proto["probe_report_sha256"]:
        raise ValueError("Fixed independent model probe has changed")
    report = read_json(root / "report.json")
    for name in ("responses.json", "bank.json"):
        if digest_file(root / name) != report["files"][name]:
            raise ValueError(f"Damaged fixed probe {name}")
    rows = read_json(root / "responses.json")
    ids = {q["id"] for q in read_json(root / "bank.json")["triplets"]}
    if len(ids) != 36 or rows["bank_sha256"] != report["files"]["bank.json"]:
        raise ValueError("Unexpected fixed probe bank")
    revisions = {m["model"]: m["revision"] for m in rows["models"]}
    result = {}
    for model in proto["models"]:
        tests = [r for r in rows["responses"] if r["model"] == model]
        if ({r["triplet_id"] for r in tests} != ids or len(tests) != len(ids)
                or any(r["revision"] != revisions[model] or r["preference"] not in (-1, 0, 1) for r in tests)):
            raise ValueError(f"Incomplete model probe: {model}")
        wins = sum(r["preference"] == 1 for r in tests)
        ties = sum(r["preference"] == 0 for r in tests)
        acc = (wins + 0.5 * ties) / len(tests)
        result[model] = {"total": len(tests), "wins": wins, "ties": ties, "accuracy": acc,
                         "skill": max(0., 2 * acc - 1), "revision": revisions[model]}
    return result


def ceiling(metric, inside, outside):
    if min(inside, outside) < 0:
        raise ValueError("Invalid positive count")
    if not inside:
        return 0.
    if metric == "ndcg_at_10":
        return float(DISCOUNT[min(inside, 10)] / DISCOUNT[min(inside + outside, 10)])
    if metric == "map_at_1000" and inside <= 1000:
        return inside / (inside + outside)
    raise ValueError(f"Unsupported metric or positive count: {metric}/{inside}")


def matrices(rows, skills):
    """Prediction inputs only. Neither readout receives the target encoder's answers."""
    cap = np.array([r["ceiling"] for r in rows])
    form = np.array([r["form"] for r in rows])
    lemma = np.array([r["lemma"] for r in rows])
    if not all(np.all(np.isfinite(v) & (v >= -1e-12) & (v <= cap + 1e-12)) for v in (form, lemma)):
        raise ValueError("Lexical scores exceed the achievable metric")
    def forecast(level):
        return level[:, None] + (cap - level)[:, None] * np.asarray(skills)
    return forecast(form), forecast((form + lemma) / 2)


def features(rows, model_skill):
    lengths = np.log1p([[r[k] for k in ("pool_size", "qlen", "doclen_mean", "nrel")] for r in rows])
    return np.column_stack((lengths, [r["form"] for r in rows], [r["ceiling"] for r in rows],
                            [r["kind"] == "reranking" for r in rows],
                            [r["metric"] == "map_at_1000" for r in rows], np.full(len(rows), model_skill)))


def diagnostic(training, testing, skills, models):
    """Each probe uses only other encoders' historical development outcomes."""
    if any(r["split"] != "dev" for r in training) or any(r["split"] != "external" for r in testing):
        raise ValueError("Expected historical development and external test rows")
    if {r["group"] for r in training} & {r["group"] for r in testing}:
        raise ValueError("Question group crossed the training boundary")
    base, aug = [], []
    for held in models:
        donor = [m for m in models if m != held]
        x = np.vstack([features(training, skills[m]["skill"]) for m in donor] +
                      [features(testing, skills[held]["skill"])])
        lemma = np.array([r["lemma"] for r in training] * len(donor) + [r["lemma"] for r in testing])
        y = [r["targets"][m] for m in donor for r in training]
        train = np.arange(len(x)) < len(y)
        # Finite placeholders satisfy ridge_predict's shape contract; only training rows enter the fit.
        labels = np.concatenate((y, np.zeros(len(testing))))
        cap = np.array([r["ceiling"] for r in testing])
        for output, inputs in ((base, x), (aug, np.column_stack((x, lemma)))):
            output.append(np.minimum(ridge_predict(inputs, labels, train)[~train], cap))
    return np.column_stack(base), np.column_stack(aug)


def losses(rows, measured, base, aug, models):
    if not (measured.shape == base.shape == aug.shape == (len(rows), len(models))) or not len(rows):
        raise ValueError("Incomplete paired predictions")
    cap = np.asarray([r["ceiling"] for r in rows])[:, None]
    for v in (measured, base, aug):
        if not np.all(np.isfinite(v) & (v >= -1e-12) & (v <= cap + 1e-12)):
            raise ValueError("Missing outcome or impossible metric")
    mean = measured.mean(axis=0)
    result = {"queries": len(rows), "groups": len({r["group"] for r in rows}), "models": {}}
    for j, model in enumerate(models):
        result["models"][model] = {"actual": float(mean[j])}
    for name, predicted in (("base", base), ("aug", aug)):
        residual = predicted - measured
        bias = residual.mean(axis=0)
        pred_mean = predicted.mean(axis=0)
        error = np.abs(bias)
        query_error = np.abs(residual).mean(axis=0)
        result[name + "_error"] = float(error.mean())
        result["query_" + name] = float(query_error.mean())
        result["centered_" + name] = float(np.abs(residual - bias).mean())
        for j, model in enumerate(models):
            result["models"][model].update({name: float(pred_mean[j]), name + "_error": float(error[j]),
                                            "query_" + name: float(query_error[j]), "bias_" + name: float(bias[j])})
    result["gain"] = result["base_error"] - result["aug_error"]
    return result


def aggregate_interval(groups, measured, base, aug, spec):
    """Resample whole groups; take each absolute bias after re-averaging its queries."""
    labels, index = np.unique(groups, return_inverse=True)
    n = len(labels)
    if n < 2:
        raise ValueError("Group bootstrap requires at least two groups")
    counts = np.bincount(index)
    difference = np.column_stack((base - measured, aug - measured))
    sums = np.zeros((n, difference.shape[1]))
    np.add.at(sums, index, difference)
    rng = np.random.default_rng(spec["seed"])
    rep = spec["replicates"]
    draws = np.empty(rep)
    num_models = measured.shape[1]
    for start in range(0, rep, 256):
        batch = min(256, rep - start)
        sample = rng.multinomial(n, np.full(n, 1/n), size=batch)
        absolute = np.abs(sample @ sums) / (sample @ counts)[:, None]
        draws[start:start+batch] = absolute[:, :num_models].mean(axis=1) - absolute[:, num_models:].mean(axis=1)
    alpha = spec["family_alpha"] / (2 * spec["comparisons"])
    lo, hi = np.quantile(draws, (alpha, 1-alpha))
    return {"lo": float(lo), "hi": float(hi)}


def _external_bm25(work, name, dense, sample):
    pointer = read_json(work / "bm25_second/active.json")
    directory = work / "bm25_second/releases" / pointer["release"]
    results = read_json(directory / "results.json")
    file = directory / (name + ".jsonl.gz")
    if digest_file(file) != results["query_files"][file.name]:
        raise ValueError("External lexical measurements changed")
    with gzip.open(file, "rt", encoding="utf-8") as f:
        population = [r for r in map(json.loads, f) if r["population"] == "external"]
    def group_order(key):
        return sha256((sample["prefix"] + key).encode()).hexdigest(), key
    groups = set(sorted({r["group"] for r in population}, key=group_order)[:sample["groups_per_task"]])
    selected = {r["qid"]: r for r in population if r["group"] in groups}
    if len(groups) != sample["groups_per_task"] or selected.keys() != dense.keys():
        raise ValueError("External query selection differs from the registered sample")
    for qid, row in selected.items():
        if any(row[k] != dense[qid][k] for k in ("group", "nrel", "nrel_outside", "pool_size")):
            raise ValueError(f"External BM25 and encoder pools differ for {name}/{qid}")
    return selected


def input_rows(work, proto, skills, dense):
    original, external, receipts = {}, {}, {}
    for name in proto["tasks"]:
        task, published = load_representation(name, work)
        scores, lexical_receipt = load_lemma_channel(task, work)
        y, target_receipt = load_encoder_targets(task, work)
        models = proto["models"]
        if set(y) != set(models) or any(target_receipt["models"][m]["encoder"]["revision"] !=
                                        skills[m]["revision"] for m in models):
            raise ValueError("Fixed probes and benchmark outcomes use different encoders")
        receipts[name] = {"lexical": lexical_receipt, "encoders": target_receipt}
        historical = []
        for qid, r in sorted(published.items()):
            if abs(scores[qid]["form"] - r["bm25_metric"]) > 1e-12:
                raise ValueError("The representation's BM25 baseline differs from the paired comparison")
            historical.append(dict(r, kind=task.kind, metric=task.metric, form=scores[qid]["form"],
                                   lemma=scores[qid]["lemma"], ceiling=ceiling(task.metric, r["nrel"], 0),
                                   targets={m: y[m][qid] for m in models}))
        original[name] = historical
        targets = dense["tasks"][name]
        paired = _external_bm25(work, name, targets, proto["external_sample"])
        ext = []
        for qid, t in sorted(targets.items()):
            lex = paired[qid]
            if set(t["targets"]) != set(models):
                raise ValueError("Incomplete external encoder targets")
            ext.append(dict(t, qid=qid, split="external", kind=task.kind, metric=task.metric,
                            form=lex["form"]["neutral"], lemma=lex["lemma"]["neutral"],
                            ceiling=ceiling(task.metric, t["nrel"], t["nrel_outside"])))
        external[name] = ext
    return original, external, receipts


def _measured(rows, models):
    return np.array([[r["targets"][m] for m in models] for r in rows], dtype=float)


def evaluate(work):
    from .task_lemma_external import load_targets
    from .task_lemma_prediction_report import render
    from .task_lemma_panel import run_panel

    receipt = freeze_protocol(work)
    proto = receipt["protocol"]
    models = proto["models"]
    skills = model_skills(proto)
    dense = load_targets(work)
    dense_pointer = read_json(work / "lemma_prediction/external/active.json")
    if dense_pointer["generation"] != signature(dense):
        raise ValueError("External encoder measurements changed while loading")
    original, external, receipts = input_rows(work, proto, skills, dense)
    training = [r for name in proto["tasks"] for r in original[name] if r["split"] == "dev"]
    testing = [r for name in proto["tasks"] for r in external[name]]
    d0, d1 = diagnostic(training, testing, skills, models)
    result = {"protocol": receipt["digest"], "models": models, "skills": skills, "tasks": {},
              "inputs": receipts, "external_generation": dense_pointer,
              "external_target_sha256": signature(dense["tasks"]),
              "code": {p.name: sha256(p.read_text(encoding="utf-8").encode()).hexdigest()
                       for p in sorted(MODULE.glob("task_lemma*.py"))},
              "numpy": np.__version__}
    panel = run_panel(work)
    result["panel"] = "../../panel/results.json"
    result["panel_receipt"] = signature(panel)
    result["panel_summary"] = {"models": len(panel["models"]), "by_task": panel["by_task"],
                               "pooled_cells": panel["pooled_cells"]}
    offset = 0
    all_predictions = []
    for name in proto["tasks"]:
        task = {}
        for key, rows in (("original", original[name]), ("external", external[name])):
            measured = _measured(rows, models)
            base, aug = matrices(rows, [skills[m]["skill"] for m in models])
            task[key] = losses(rows, measured, base, aug, models)
            if key == "external":
                interval = aggregate_interval([r["group"] for r in rows], measured, base, aug, proto["interval"])
                task[key].update(interval=interval, decision=("improved" if interval["lo"] > 0 else
                                 "worse" if interval["hi"] < 0 else "inconclusive"))
                a, b = d0[offset:offset+len(rows)], d1[offset:offset+len(rows)]
                task["diagnostic"] = losses(rows, measured, a, b, models)
                offset += len(rows)
                if name == "MIRACLRetrievalHardNegatives.v2":
                    ix = [i for i, r in enumerate(rows) if r["nrel"] > 0]
                    task["reachable"] = losses([rows[i] for i in ix], measured[ix], base[ix], aug[ix], models)
            for i, r in enumerate(rows):
                entry = {"task": name, "population": key, "qid": r["qid"], "group": r["group"],
                         "ceiling": r["ceiling"], "form": r["form"], "lemma": r["lemma"],
                         "actual": measured[i].tolist(), "base": base[i].tolist(), "aug": aug[i].tolist()}
                if key == "external":
                    entry.update(diagnostic_base=a[i].tolist(), diagnostic_aug=b[i].tolist())
                all_predictions.append(entry)
        result["tasks"][name] = task
    root = work / "lemma_prediction"
    directory = root / "releases"
    directory.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / "release"
        stage.mkdir()
        file = stage / "predictions.jsonl.gz"
        with file.open("wb") as raw, gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as out:
            for row in all_predictions:
                out.write((json.dumps(row, sort_keys=True, allow_nan=False) + "\n").encode())
        result["predictions_sha256"] = digest_file(file)
        atomic_json(stage / "results.json", result)
        (stage / "report.md").write_text(render(result), encoding="utf-8", newline="\n")
        dest = directory / signature(result)
        if dest.exists():
            if any(digest_file(dest / p.name) != digest_file(p) for p in stage.iterdir()):
                raise ValueError("Replayed encoder comparison differs from the published release")
        else:
            stage.rename(dest)
        freeze_protocol(work)
        atomic_json(root / "active.json", {"release": dest.name, "results_sha256": digest_file(dest / "results.json")})
    return {"release": dest.name, "report": str(dest / "report.md")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "evaluate"))
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = parser.parse_args()
    work = args.work.resolve()
    root = work / "lemma_prediction"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "prediction.lock")):
        result = ({"protocol": freeze_protocol(work, prepare=True)["digest"]} if args.command == "prepare"
                  else evaluate(work))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
