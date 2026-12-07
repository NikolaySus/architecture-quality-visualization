"""The sealed experiment: model-independent development selection and held-out paired tests."""

from collections import Counter
from statistics import NormalDist
import numpy as np


def _numeric(value):
    return np.nan if value is None else float(value)


def language_values(rows, keys):
    return np.array([[_numeric(r["features"][k]) for k in keys] for r in rows], dtype=float)


def base_values(rows):
    return np.array(
        [
            [
                *np.log1p([r["pool_size"], r["qlen"], r["doclen_mean"], r["nrel"]]),
                r["metrics"]["bm25"]["neutral"],
            ]
            for r in rows
        ],
        dtype=float,
    )


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def _metric(rows, variant):
    return np.asarray([r["metrics"][variant]["neutral"] for r in rows], dtype=float)


def choose_on_development(rows_by_task, protocol):
    """Only development rows may pass this boundary. Never uses encoder results."""
    if any(not rows or any(r["split"] != "dev" for r in rows) for rows in rows_by_task.values()):
        raise ValueError("Development selection requires development queries only")
    if set(rows_by_task) != set(protocol["tasks"]):
        raise ValueError("Development queries required for every benchmark")
    selected, trials = {}, {}
    for purpose, spec in protocol["rank"].items():
        trials[purpose] = {}
        for variant in spec["variants"]:
            effects = {
                name: {
                    ref: float(np.mean(_metric(rows, variant) - _metric(rows, ref)))
                    for ref in spec["comparators"]
                }
                for name, rows in rows_by_task.items()
            }
            trials[purpose][variant] = effects
        selected[purpose] = max(
            spec["variants"],
            key=lambda v: min(d for task in trials[purpose][v].values() for d in task.values()),
        )
    diagnostics = {}
    for name, rows in rows_by_task.items():
        diagnostics[name] = {}
        for purpose, spec in protocol["rank"].items():
            eligible = _covered(rows, purpose)
            variant = selected[purpose]
            ref = spec["comparators"][0]
            change = _metric(rows, variant) - _metric(rows, ref)
            diagnostics[name][purpose] = {
                "eligible": int(eligible.sum()),
                "total": len(rows),
                "reference": ref,
                "changed_metric": int(np.count_nonzero(np.abs(change) > 1e-12)),
                "strata": strata(rows, change, eligible),
            }
    return {"selected": selected, "development_trials": trials, "diagnostics": diagnostics}


def ridge_predict(x, y, dev):
    """Validation instrument only. Fit preprocessing and coefficients on development queries."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if not np.all(np.isfinite(y)) or not np.any(dev):
        raise ValueError("Missing model measurements or development set")
    missing = ~np.isfinite(x)
    count = (~missing[dev]).sum(axis=0)
    means = np.where(missing[dev], 0.0, x[dev]).sum(axis=0) / np.maximum(1, count)
    x = np.column_stack((np.where(missing, means, x), missing.astype(float)))
    x = x - x[dev].mean(axis=0)
    scale = np.sqrt(np.mean(x[dev] ** 2, axis=0))
    x /= np.where(scale > 1e-12, scale, 1.0)
    a = x[dev]
    offset = y[dev].mean(axis=0)
    coef = np.linalg.solve(a.T @ a + 10.0 * np.eye(a.shape[1]), a.T @ (y[dev] - offset))
    return np.clip(offset + x @ coef, 0.0, 1.0)


def paired(delta, groups, tests, protocol):
    """Query-macro mean with cluster-sandwich SE; a family of one-sided bounds."""
    delta = np.asarray(delta, dtype=float)
    if not len(delta) or not np.isfinite(delta).all():
        raise ValueError("Incomplete held-out query measurements")
    keys, index = np.unique(groups, return_inverse=True)
    mean = float(delta.mean())
    lower, upper = -1.0, 1.0
    if len(keys) >= protocol["min_control_groups"]:
        sums = np.bincount(index, weights=delta - mean)
        se = float(np.sqrt(np.sum(sums**2) * len(keys) / (len(keys) - 1)) / len(delta))
        z = NormalDist().inv_cdf(1.0 - protocol["family_alpha"] / (2 * tests))
        lower, upper = max(-1.0, mean - z * se), min(1.0, mean + z * se)
    return {"mean": mean, "lo": lower, "hi": upper, "queries": len(delta), "groups": len(keys)}


def strata(rows, delta, coverage):
    bins = {
        "q_words": ([5, 10, 20], [r["qlen"] for r in rows]),
        "candidate_count": ([20, 30, 101, 10000], [r["pool_size"] for r in rows]),
        "positive_count": ([1, 2, 4], [r["nrel"] for r in rows]),
    }
    result = {}
    for name, (cuts, values) in bins.items():
        ids = np.digitize(values, cuts)
        result[name] = {
            "left_inclusive_boundaries": cuts,
            "groups": {
                str(i): {"n": int((ids == i).sum()), "effect": _mean(delta[ids == i])}
                for i in np.unique(ids)
            },
        }
    result["common_coverage"] = {"n": int(coverage.sum()), "effect": _mean(delta[coverage])}
    return result


def _covered(rows, purpose):
    if purpose == "sensitivity_difficulty":
        columns = ["sensitivity_" + x for x in ("lemma", "idf", "synset")]
        return np.any(language_values(rows, columns) > 0, axis=1)
    key = {
        "lemma_rank": "lemma_coverage",
        "frequency_rank": "lemma_coverage",
        "sense_rank": "synset_covered",
        "lexical_difficulty": "lemma_coverage",
        "sense_difficulty": "synset_covered",
    }.get(purpose)
    return (
        language_values(rows, [key])[:, 0] > 0
        if key
        else np.asarray(
            [r["features"].get("geometry_available", r["pool_size"] >= 2) for r in rows], bool
        )
    )


def validate(tasks, rows_by_task, model_rows, frozen, protocol):
    """Every endpoint has the same complete held-out query denominator."""
    purposes = [*protocol["rank"], *protocol["difficulty"]]
    tests = len(tasks) * (
        sum(len(s["comparators"]) for s in protocol["rank"].values())
        + len(protocol["difficulty"])
        + len(protocol.get("difficulty_extra_control", {}))
    )
    result, bounds = {}, {k: [] for k in purposes}
    for name, task in tasks.items():
        rows = rows_by_task[name]
        qids = [q.qid for q in task.queries]
        lookup = {r["qid"]: r for r in rows}
        if len(lookup) != len(rows) or set(lookup) != set(qids):
            raise ValueError(f"Missing or duplicate feature queries in {name}")
        rows = [lookup[i] for i in qids]
        if any(r["split"] != q.split or r["group"] != q.group for q, r in zip(task.queries, rows)):
            raise ValueError("Split/group identity changed")
        dev = np.array([r["split"] == "dev" for r in rows])
        ctrl = ~dev
        held = [r for r in rows if r["split"] == "control"]
        if len(held) != int(ctrl.sum()) or not held:
            raise ValueError("Expected one sealed control split")
        groups = [r["group"] for r in held]
        part = {
            "queries": len(rows),
            "control": len(held),
            "groups": len(set(groups)),
            "splits": dict(Counter(r["split"] for r in rows)),
            "achievable": sum(r["nrel"] > 0 for r in rows),
            "rank": {},
            "difficulty": {},
        }
        for purpose, spec in protocol["rank"].items():
            variant = frozen["selected"][purpose]
            now = _metric(held, variant)
            items = {}
            for ref in spec["comparators"]:
                before = _metric(held, ref)
                delta = now - before
                interval = paired(delta, groups, tests, protocol)
                bounds[purpose].append(interval)
                items[ref] = {
                    "previous": _mean(before),
                    "current": _mean(now),
                    "effect": interval,
                    "strata": strata(held, delta, _covered(held, purpose)),
                }
            part["rank"][purpose] = {"variant": variant, "comparisons": items}
        models = protocol["models"]
        if set(model_rows[name]) != set(models) or any(
            set(model_rows[name][m]) != set(qids) for m in models
        ):
            raise ValueError("Incomplete real encoder measurements")
        y = np.array([[model_rows[name][m][i] for m in models] for i in qids], dtype=float)
        x = base_values(rows)
        zero = np.array([r["nrel"] == 0 for r in rows])
        if np.any(y[zero] != 0):
            raise ValueError("Positive score on an unanswerable candidate list")

        def error(features):
            prediction = ridge_predict(features, y, dev)
            prediction[zero] = 0.0
            return np.abs(y - prediction)[ctrl]

        err0 = error(x)
        for purpose, keys in protocol["difficulty"].items():
            augmented = np.column_stack((x, language_values(rows, keys)))
            err = error(augmented)
            delta = (err0 - err).mean(axis=1)
            interval = paired(delta, groups, tests, protocol)
            bounds[purpose].append(interval)
            part["difficulty"][purpose] = {
                "previous_mae": float(err0.mean()),
                "current_mae": float(err.mean()),
                "effect": interval,
                "models": {
                    m: {"base_mae": _mean(err0[:, j]), "augmented_mae": _mean(err[:, j])}
                    for j, m in enumerate(models)
                },
                "strata": strata(held, delta, _covered(held, purpose)),
            }
            extra = protocol.get("difficulty_extra_control", {}).get(purpose)
            if extra:
                control = np.column_stack((x, language_values(rows, extra)))
                pair_delta = (
                    error(control) - error(np.column_stack((control, language_values(rows, keys))))
                ).mean(axis=1)
                extra_ci = paired(pair_delta, groups, tests, protocol)
                bounds[purpose].append(extra_ci)
                part["difficulty"][purpose]["extra_comparator"] = {"features": extra, "effect": extra_ci}
        part["encoder_quality"] = {
            m: {"full": _mean(y[:, j]), "control": _mean(y[ctrl, j])} for j, m in enumerate(models)
        }
        part["full_ranking"] = {}
        for variant in rows[0]["metrics"]:
            values = _metric(rows, variant)
            official = [r["metrics"][variant]["official"] for r in rows]
            part["full_ranking"][variant] = {
                "neutral": _mean(values),
                "official": _mean(official) if None not in official else None,
                "reachable": _mean(values[np.array([r["nrel"] > 0 for r in rows])]),
            }
        result[name] = part
    decisions = {
        k: (
            "accepted"
            if all(v["lo"] > 0 for v in checks)
            else "rejected" if any(v["hi"] < 0 for v in checks) else "inconclusive"
        )
        for k, checks in bounds.items()
    }
    return {
        "tasks": result,
        "decisions": decisions,
        "primary_comparisons": tests,
        "endpoint": "positive = higher neutral ranking metric / lower query MAE",
    }
