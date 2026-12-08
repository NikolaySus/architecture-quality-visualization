"""Freeze direct G/W forecasts for all cohorts, then evaluate them against pinned model targets."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from filelock import FileLock
import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from . import calibration_transfer, feature_calibration_diagnostic
from .comparison import signals
from .feature_readout import controls, direct_forecasts, feature_row
from .panel import DEFAULT_WORK, quality_targets
from .rank_scale_anchors import anchors
from .representation import checksum, load_package, source_hash


MODULE = Path(__file__).resolve().parent
RULES = MODULE / "feature_readout_protocol.json"
COHORTS = ("original", "retrospective", "blind")
COMPARATORS = ("legacy_fusion", "bm25", "no_ranks")
ANALYSIS_FILES = ("calibration_transfer.py", "comparison.py", "feature_calibration_diagnostic.py",
                  "feature_readout.py", "feature_readout_cycle.py", "feature_readout_report.py",
                  "rank_scale_anchors.py", "panel.py", "representation.py")


def _parents(work, rules):
    root = work / "model_representation"
    data = []
    for source, key in ((root, "source_freeze"), (root/"fusion", "fusion_freeze")):
        parent = read_json(source/"freezes"/(rules[key]+".json"))
        if not parent or checksum(parent) != rules[key]:
            raise ValueError(f"Missing or changed {key}")
        data.append(parent)
    graph, blend = data
    if blend["parent"] != rules["source_freeze"] or set(blend["ids"]) != set(graph["packages"]):
        raise ValueError("Mismatched parent panels")
    return graph, blend


def freeze(work):
    root = work/"model_representation"
    rules = read_json(RULES)
    parent, blend = _parents(work, rules)
    task_data = anchors(work)
    if set(task_data) != set(rules["tasks"]):
        raise ValueError("Unexpected benchmark set")
    panels = {"original": {}}
    for name, key in parent["packages"].items():
        package = load_package(root, key)
        if checksum(package) != parent["feature_hashes"][name] or package["model"] != name:
            raise ValueError(f"Changed reference encoder: {name}")
        panels["original"][name] = {"package": key, "sha256": checksum(package), "revision": package["revision"],
                                   "family": parent["families"][name], "signals": signals(package)}
    for cohort in COHORTS[1:]:
        panels[cohort] = calibration_transfer.transfer_features(work, cohort)
    names = [m for panel in panels.values() for m in panel]
    if len(names) != len(set(names)):
        raise ValueError("An encoder appears in multiple cohorts")

    ref = blend["reference"]
    static_ref = {t: sorted(v[t]["static"] for v in parent["predictions"].values()) for t in rules["tasks"]}
    for panel in panels.values():
        for record in panel.values():
            row = feature_row(record["signals"], ref)
            record["ranks"] = row["ranks"]
            record["forecasts"] = {t: {**direct_forecasts(row, task_data[t]),
                                       **controls(row, parent["task_moments"][t], static_ref[t])}
                                   for t in rules["tasks"]}
    for i, name in enumerate(blend["ids"]):
        for t in rules["tasks"]:
            estimates = panels["original"][name]["forecasts"][t]
            legacy = blend["fixed"][t]
            score = (legacy["fixed_rank"]["gw_plus"][i]-.5)/len(blend["ids"])
            if (abs(score-estimates["borda_order"]) > 1e-12 or
                    abs(legacy["fixed_quality"]["gw_plus"][i]-estimates["legacy_fusion"]) > 1e-12):
                raise ValueError(f"Historical control did not reproduce for {t}/{name}")
    for t in rules["tasks"]:
        old = np.asarray(blend["fixed"][t]["fixed_rank"]["gw_plus"])
        new = np.array([panels["original"][n]["forecasts"][t]["borda_order"] for n in blend["ids"]])
        if not np.array_equal(np.sign(old[:, None]-old), np.sign(new[:, None]-new)):
            raise ValueError(f"Changed pairwise order or tie in the historical control for {t}")

    code = {n: source_hash(MODULE/n) for n in ANALYSIS_FILES}
    manifest = {n: checksum(read_json(MODULE/n)) for n in ("panel_manifest.json","calibration_blind_manifest.json",
                "supplemental_manifest.json","supplemental_deeppavlov_manifest.json","equivalent_graph_manifest.json")}
    sealed = {"rules": rules, "code": code, "manifests": manifest, "task": task_data, "panels": panels,
              "reference_percentiles": ref, "static_reference_for_control_only": static_ref}
    key = checksum(sealed)
    directory = root/"direct_features"
    atomic_json(directory/"freezes"/(key+".json"), sealed)
    atomic_json(directory/"frozen.json", {"id": key})
    return key


def _measure(values, targets, families):
    i, j = np.triu_indices(len(values), 1)
    dx, dy = np.sign(values[i]-values[j]), np.sign(targets[i]-targets[j])
    scale = np.sqrt(np.count_nonzero(dx)*np.count_nonzero(dy))
    w = np.array([1/families.count(f) for f in families])
    return {"mae": float(np.average(abs(values-targets), weights=w)),
            "bias": float(np.average(values-targets, weights=w)),
            "tau": float((dx @ dy)/scale) if scale else 0.,
            "distinct_predictions": len(set(values))}


def _donor_forecasts(panels, donor_targets, tasks):
    donors = panels["original"]
    train = sorted(donors)
    result = {}
    for cohort, panel in panels.items():
        ids = sorted(panel)
        result[cohort] = {t: feature_calibration_diagnostic.diagnostic(
            [donors[n] for n in train], [donor_targets[n][t] for n in train], [donors[n]["family"] for n in train],
            [panel[n] for n in ids], [panel[n]["family"] for n in ids]) for t in tasks}
    return {"donor_ids": train, "donor_targets_sha256": checksum(donor_targets), "cohorts": result}


def summarize(panel, labels, fitted, tasks):
    names = sorted(panel)
    families = [panel[n]["family"] for n in names]
    if set(labels) != set(names) or any(set(labels[n]) != set(tasks) for n in names):
        raise ValueError("Incomplete outcomes")
    groups = sorted(set(families))
    per_task, rows, permuted, effects = {}, {}, {}, {}
    for t in tasks:
        y = np.asarray([labels[n][t] for n in names])
        if not np.all(np.isfinite(y) & (0 <= y) & (y <= 1)):
            raise ValueError("Invalid outcomes")
        scores = {k: np.array([panel[n]["forecasts"][t][k] for n in names]) for k in panel[names[0]]["forecasts"][t]}
        scores.update({"fit_"+k:np.asarray(x) for k,x in fitted[t]["predictions"].items()})
        per_task[t] = {k: _measure(x, y, families) for k, x in scores.items()}
        # Only ordering has a meaning for this historical comparator.
        for key in ("mae", "bias"):
            del per_task[t]["borda_order"][key]
        rows[t] = {n: {"actual": float(y[i]), **{k:float(x[i]) for k,x in scores.items()}}
                   for i,n in enumerate(names)}
        w = [1/families.count(f) for f in families]
        permuted[t] = float(np.average(np.mean(abs(scores["direct"][None, :]-y[:, None]), axis=1), weights=w))
        for k in COMPARATORS:
            advantage = abs(scores[k]-y)-abs(scores["direct"]-y)
            effects.setdefault(k, {})[t] = [float(np.mean(advantage[np.array(families)==f])) for f in groups]
    # One resampled cluster carries its complete four-task error vector.
    rng = np.random.default_rng(20261208)
    n = len(groups)
    draws = rng.integers(n, size=(10000, n))
    main = {}
    for k, task_effects in effects.items():
        delta = np.mean(list(task_effects.values()), axis=0)
        alpha = .05/(2*len(COMPARATORS))
        main[k] = {"gain": float(delta.mean()), "by_family": dict(zip(groups, delta.tolist())),
                   "interval": np.quantile(delta[draws].mean(axis=1), [alpha, 1-alpha]).tolist() if n >= 6 else None}
    macro = {k: {v:float(np.mean([per_task[t][k][v] for t in tasks])) for v in per_task[tasks[0]][k]
                 if v != "distinct_predictions"} for k in per_task[tasks[0]]}
    return {"names": names, "families": dict(zip(names, families)), "tasks": per_task, "macro": macro,
            "predictions": rows, "shuffle_expected_mae": permuted, "contrasts": main,
            "donor_folds": fitted[tasks[0]]["folds"]}


def evaluate(work):
    from .feature_readout_report import render
    base = work/"model_representation/direct_features"
    key = read_json(base/"frozen.json")["id"]
    data = read_json(base/"freezes"/(key+".json"))
    if (checksum(data) != key or read_json(RULES) != data["rules"] or
            any(source_hash(MODULE/n) != h for n,h in data["code"].items()) or
            any(checksum(read_json(MODULE/n)) != h for n,h in data["manifests"].items())):
        raise ValueError("Forecasts or experiment contract changed")
    panels = data["panels"]
    labels = {"original": quality_targets(list(panels["original"]), work=work)}
    if checksum(labels["original"]) != data["rules"]["original_target_sha256"]:
        raise ValueError("Donor targets differ from the published comparison")
    fitted = _donor_forecasts(panels, labels["original"], data["rules"]["tasks"])
    fitted["feature_freeze"] = key
    fit_key = checksum(fitted)
    atomic_json(base/"donor_predictions"/(fit_key+".json"), fitted)
    for c in COHORTS[1:]:
        labels[c] = calibration_transfer.transfer_targets(work, c, panels[c])
    result = {"freeze": key, "donor_prediction_freeze": fit_key, "donor_ids": fitted["donor_ids"],
              "targets_sha256": checksum(labels), "anchors": data["task"],
              "cohorts": {c: summarize(panels[c], labels[c], fitted["cohorts"][c],
                                       data["rules"]["tasks"]) for c in COHORTS}}
    release = checksum(result)
    dest = base/"releases"/release
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp)/"release"
        stage.mkdir()
        atomic_json(stage/"results.json", result)
        (stage/"report.md").write_text(render(result), encoding="utf-8", newline="\n")
        if dest.exists():
            if any(digest_file(f) != digest_file(dest/f.name) for f in stage.iterdir()):
                raise ValueError("Reproduction differs from prior release")
        else:
            stage.rename(dest)
    atomic_json(base/"active.json", {"release": release})
    return dest/"report.md"


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=("freeze", "evaluate"))
    cli.add_argument("--work", type=Path, default=DEFAULT_WORK)
    args = cli.parse_args()
    directory = args.work/"model_representation/direct_features"
    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory/"cycle.lock")):
        print(freeze(args.work) if args.step == "freeze" else evaluate(args.work))
