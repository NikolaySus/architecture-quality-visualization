"""A target-free fusion of five baseline methods with G/W, and a separate supervised diagnostic."""

from collections import Counter
from functools import lru_cache
from math import exp, lgamma, pi, sqrt
from pathlib import Path
import tempfile

import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from .comparison import BASE, _ridge, predictions, rankdata, signals
from .representation import checksum, load_package, source_hash


MODULE = Path(__file__).resolve().parent
RULES = MODULE / "fusion_protocol.json"
ARMS = ("gw", "gw_responses")


def baseline_quantile(signal, reference):
    """A new model uses five immutable empirical mid-distributions, including half credit for ties."""
    ranks = []
    for key in BASE:
        values = np.asarray(reference[key], dtype=float)
        x = signal[key]
        if not len(values) or not np.isfinite(x) or not np.all(np.isfinite(values)) or np.any(np.diff(values) < 0):
            raise ValueError("Invalid baseline value or empirical reference")
        lo, hi = np.searchsorted(values, x, side="left"), np.searchsorted(values, x, side="right")
        ranks.append((lo + hi) / (2 * len(values)))
    return sum(ranks) / len(ranks)


def absolute_scores(signal, moments, reference):
    q = predictions(signal, moments)
    base = moments["bm25"] + (moments["ceiling"] - moments["bm25"]) * baseline_quantile(signal, reference)
    return {"base": base, "gw": q["static"], "gw_responses": q["functional"],
            "gw_plus": (q["static"] + base) / 2, "gw_responses_plus": (q["functional"] + base) / 2}


def fixed_axes(rows, moments):
    """Return panel-relative Borda axes and absolute forecasts separately, all calculated before labels."""
    ref = {k: sorted(r[k] for r in rows) for k in BASE}
    # Work in integer multiples of half-ranks; this preserves exact mathematical ties in Borda averages.
    def double_rank(values):
        return np.asarray(2 * rankdata(values), dtype=np.int64)

    base_ranks = {k: double_rank([s[k] for s in rows]) for k in BASE}
    b = 4 * sum(base_ranks.values())
    out = {}
    for task, data in moments.items():
        absolute = [absolute_scores(s, data, ref) for s in rows]
        static = double_rank([r["gw"] for r in absolute])
        response = double_rank([r["gw_responses"] for r in absolute])
        rank = {"base": b, **{k: 20 * v for k, v in base_ranks.items()}}
        for arm, r in zip(ARMS, (20 * static, 10 * (static + response)), strict=True):
            rank[arm] = r
            rank[arm + "_plus"] = (r + b) // 2
            for key in BASE:
                rank[arm + "_plus_" + key] = (r + 20 * base_ranks[key]) // 2
        out[task] = {"fixed_rank": {k: (v / 40).tolist() for k, v in rank.items()},
                     "fixed_quality": {k: [r[k] for r in absolute] for k in absolute[0]}}
    return ref, out


def _source_contract():
    return {k: source_hash(MODULE / k) for k in ("fusion.py", "comparison.py", "panel.py", "representation.py")}


def _inputs(work):
    root = Path(work) / "model_representation"
    pointer = read_json(root / "frozen.json")
    if not pointer:
        raise ValueError("Finish the full G/W feature freeze first")
    parent_id = pointer["id"]
    parent = read_json(root / "freezes" / (parent_id + ".json"))
    registry = read_json(MODULE / "panel_manifest.json")
    rules = read_json(RULES)
    if (not parent or checksum(parent) != parent_id or checksum(registry) != parent["panel_manifest"]
            or checksum(read_json(MODULE / "protocol.json")) != parent["protocol"]
            or any(source_hash(MODULE / k) != v for k, v in parent["code"].items())
            or set(registry["models"]) != set(parent["packages"])
            or set(parent["task_moments"]) != set(rules["tasks"]) or tuple(rules["base"]) != BASE):
        raise ValueError("Parent G/W freeze, target panel or protocols have changed")
    ids = sorted(parent["packages"])
    rows = []
    for name in ids:
        p = load_package(root, parent["packages"][name])
        if checksum(p) != parent["feature_hashes"][name] or p["model"] != name:
            raise ValueError(f"Changed model features: {name}")
        s = signals(p)
        if any(predictions(s, data) != parent["predictions"][name][t] for t, data in parent["task_moments"].items()):
            raise ValueError(f"Unreproducible inherited G/W prediction: {name}")
        rows.append(s)
    families = [registry["models"][n]["family"] for n in ids]
    if families != [parent["families"][n] for n in ids] or len(set(families)) < 3:
        raise ValueError("Inconsistent lineage partition or insufficient cross-validation donors")
    reference, fixed = fixed_axes(rows, parent["task_moments"])
    return {"parent": parent_id, "panel": parent["panel_manifest"], "rules": rules, "code": _source_contract(),
            "ids": ids, "families": families, "signals": rows, "reference": reference, "fixed": fixed}


def freeze(work):
    data = _inputs(work)
    key = checksum(data)
    root = Path(work) / "model_representation/fusion"
    path = root / "freezes" / (key + ".json")
    if path.exists() and checksum(read_json(path)) != key:
        raise ValueError("Damaged frozen fusion design")
    atomic_json(path, data)
    atomic_json(root / "frozen.json", {"id": key})
    return {"fusion_freeze": key, "models": len(data["ids"]), "families": len(set(data["families"]))}


def _features(rows, rules):
    def matrix(keys):
        return np.array([[np.log1p(s[k]) if k in rules["log1p"] else s[k] for k in keys] for s in rows], dtype=float)

    gw = rules["graph"] + rules["weights"]
    response = gw + rules["responses"]
    return {"base": matrix(rules["base"]), "gw": matrix(gw), "gw_plus": matrix(gw + rules["base"]),
            "gw_responses": matrix(response), "gw_responses_plus": matrix(response + rules["base"])}


def crossfit(x, y, families):
    """Fit on independent donor families, including each family's donor standardization and intercept."""
    families = np.asarray(families)
    counts = Counter(families)
    if len(counts) < 2:
        raise ValueError("Two or more families required for cross-fitting")
    weights = np.array([1 / counts[f] for f in families])
    result = np.zeros(len(y))
    for f in sorted(counts):
        test = families == f
        result[test] = _ridge(x[~test], x[test], y[~test], weights[~test])
    return result


def _metrics(x, y, families, numeric):
    i, j = np.triu_indices(len(x), 1)
    dx, dy = np.sign(x[i] - x[j]), np.sign(y[i] - y[j])
    denom = np.sqrt(np.count_nonzero(dx) * np.count_nonzero(dy))
    stat = {"tau": float(dx @ dy / denom) if denom else 0., "constant_axis": not bool(denom)}
    if numeric:
        counts = Counter(families)
        stat["mae"] = float(np.average(np.abs(x - y), weights=[1 / counts[f] for f in families]))
    return stat


@lru_cache
def _critical_t(df):
    # Integrate the Student density by Gauss–Legendre quadrature on [0, t]. df >= 5 here.
    nodes, weights = np.polynomial.legendre.leggauss(32)
    norm = exp(lgamma((df + 1) / 2) - lgamma(df / 2)) / sqrt(df * pi)
    lo, hi = 0., 4.
    for _ in range(44):
        t = (lo + hi) / 2
        x = (1 + nodes) * t / 2
        mass = norm * t / 2 * (weights @ np.power(1 + x*x / df, -(df+1) / 2))
        if mass < .475:
            lo = t
        else:
            hi = t
    return (lo + hi) / 2


def _paired(point, omitted):
    a = np.array(list(omitted.values()))
    n = len(a)
    interval = None
    if n >= 6:
        half = _critical_t(n - 1) * sqrt((n-1)/n * sum((a - a.mean())**2))
        interval = [float(point-half), float(point+half)]
    return {"estimate": point, "leave_one_family_out": omitted,
            "omission_range": [float(a.min()), float(a.max())], "approximate_95_interval": interval}


def compare(data, labelled):
    ids, families = data["ids"], np.asarray(data["families"])
    tasks = data["rules"]["tasks"]
    if set(labelled) != set(ids) or any(set(labelled[n]) != set(tasks) for n in ids):
        raise ValueError("Incomplete target panel")
    targets = {t: np.array([labelled[n][t] for n in ids], dtype=float) for t in tasks}
    if any(not np.all(np.isfinite(y) & (0 <= y) & (y <= 1)) for y in targets.values()):
        raise ValueError("Non-finite or out-of-range targets")
    columns = _features(data["signals"], data["rules"])
    point = {}
    deltas = {}
    model_predictions = {}
    for excluded in [None, *sorted(set(families))]:
        keep = np.ones(len(ids), dtype=bool) if excluded is None else families != excluded
        current = deltas[excluded] = {}
        for task, target in targets.items():
            y = target[keep]
            f = families[keep]
            axes = {mode: {k: np.asarray(x)[keep] for k, x in group.items()}
                    for mode, group in data["fixed"][task].items()}
            axes["ridge"] = {k: crossfit(x[keep], y, f) for k, x in columns.items()}
            scores = {mode: {k: _metrics(x, y, f, mode != "fixed_rank") for k, x in group.items()}
                      for mode, group in axes.items()}
            if excluded is None:
                point[task] = scores
                model_predictions[task] = {mode: {k: x.tolist() for k, x in group.items()} for mode, group in axes.items()}
            for mode, group in scores.items():
                for arm in ARMS:
                    for name in (k for k in group if k.startswith(arm + "_plus")):
                        for metric, sign in (("tau", 1), ("mae", -1)):
                            if metric in group[name]:
                                key = (mode, name, metric)
                                current.setdefault(key, {})[task] = sign * (group[name][metric] - group[arm][metric])
        for values in current.values():
            values["macro"] = float(np.mean(list(values.values())))
    effects = {}
    for (mode, name, metric), task_values in deltas[None].items():
        by_task = {}
        for task, value in task_values.items():
            omitted = {f: v[mode, name, metric][task] for f, v in deltas.items() if f is not None}
            by_task[task] = _paired(value, omitted)
        effects.setdefault(mode, {}).setdefault(name, {})[metric] = by_task
    return {"ids": ids, "families": data["families"], "tasks": point, "effects": effects,
            "predictions": model_predictions, "targets_sha256": checksum(labelled)}


def render(result):
    def fmt(v):
        return f"{v:.3f}".replace(".", ",").replace("-", "−")

    lines = ["# Добавление пяти базовых методов к G и W", "",
             f"Проверены {len(result['ids'])} моделей, семейств — {len(set(result['families']))}. "
             "Все методы оценены на одной панели и четырёх задачах. Положительная разность τ и положительное "
             "сокращение MAE означают улучшение.", "",
             "Ранговое объединение даёт порядковый балл в пределах замороженной панели. В численной формуле "
             "замороженный эмпирический квантиль по пяти базовым методам масштабируется на интервал от BM25 "
             "до достижимого максимума задачи. Среднее этого значения и исходного прогноза задаёт итоговую "
             "оценку на шкале качества. Базовые методы получают половину общего веса.", "",
             "В диагностической регрессии все варианты семейства удерживаются вместе. Из пяти базовых методов "
             "три характеризуют размер и вычислительную стоимость, ещё два — нормы весов. Регрессия обучается "
             "на других семействах. При контрольном удалении семейства остальные модели переоцениваются "
             "с полным переобучением регрессий.", "",
             "В таблицах показаны парные изменения. Интервалы — приближённые 95%-ные интервалы джекнайфа "
             "по семействам, без поправки на множественные сравнения. При малом числе семейств и дискретных "
             "рангах точность интервалов ограничена. Диапазон удалений показывает чувствительность результата "
             "к конкретным семействам.", ""]
    for mode, title in (("fixed_rank", "Фиксированное ранговое объединение"),
                        ("fixed_quality", "Фиксированный численный прогноз"),
                        ("ridge", "Диагностическая регрессия с проверкой по семействам")):
        lines.extend(["## " + title, ""])
        for arm, subtitle in zip(ARMS, ("G и W", "G и W с откликами"), strict=True):
            lines.extend(["### " + subtitle, "", "| Задача | Мера | До | После | Изменение | Интервал | Диапазон удалений |",
                          "|---|---|---:|---:|---:|---|---|"])
            for task in [*result["tasks"], "macro"]:
                for metric, task_values in result["effects"][mode][arm + "_plus"].items():
                    e = task_values[task]
                    selected = list(result["tasks"].values()) if task == "macro" else [result["tasks"][task]]
                    before, after = [np.mean([v[mode][k][metric] for v in selected]) for k in (arm, arm + "_plus")]
                    bounds = e["approximate_95_interval"]
                    label = "Среднее по четырём" if task == "macro" else task
                    name = "τ-b" if metric == "tau" else "MAE"
                    interval = "…".join(map(fmt, bounds)) if bounds else "—"
                    span = "…".join(map(fmt, e["omission_range"]))
                    lines.append(f"| {label} | {name} | {fmt(before)} | {fmt(after)} | {fmt(e['estimate'])} | {interval} | {span} |")
            lines.append("")
    lines.extend(["## Проверка отдельных базовых методов", "",
                  "В таблице приведено среднее τ-b по четырём задачам. Два последних столбца показывают изменение "
                  "τ-b от добавления ровно одного ориентира к соответствующему ранговому баллу.", "",
                  "| Метод | Собственный τ-b | Δ для G и W | Δ для G и W с откликами |", "|---|---:|---:|---:|"])
    for k in BASE:
        value = np.mean([t["fixed_rank"][k]["tau"] for t in result["tasks"].values()])
        gains = [result["effects"]["fixed_rank"][a + "_plus_" + k]["tau"]["macro"]["estimate"] for a in ARMS]
        lines.append(f"| {k} | {fmt(value)} | {fmt(gains[0])} | {fmt(gains[1])} |")
    return "\n".join(lines) + "\n"


def evaluate(work):
    from .panel import quality_targets
    root = Path(work) / "model_representation/fusion"
    pointer = read_json(root / "frozen.json")
    if not pointer:
        raise ValueError("Run fusion-freeze before reading outcomes")
    key = pointer["id"]
    data = read_json(root / "freezes" / (key + ".json"))
    if not data or checksum(data) != key or checksum(_inputs(work)) != key:
        raise ValueError("Frozen inputs, protocol or fusion code have changed")
    result = compare(data, quality_targets(data["ids"], work))
    result["freeze"] = key
    dest = root / "releases" / checksum(result)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "release"
        staged.mkdir()
        atomic_json(staged / "results.json", result)
        (staged / "report.md").write_text(render(result), encoding="utf-8", newline="\n")
        if dest.exists():
            if any(digest_file(p) != digest_file(dest / p.name) for p in staged.iterdir()):
                raise ValueError("Reproduction differs from previous fusion release")
        else:
            staged.rename(dest)
    atomic_json(root / "active.json", {"release": dest.name})
    return {"release": dest.name, "report": str(dest / "report.md")}
