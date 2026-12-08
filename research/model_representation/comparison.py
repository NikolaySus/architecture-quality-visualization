"""Locked cross-encoder comparisons; quality labels enter here after feature extraction."""

from collections import Counter, defaultdict

import numpy as np


BASE = ("blocks", "params", "flops", "l2", "layer_l2")
PRIMARY = ("static", "functional")


def rankdata(values):
    values = np.asarray(values)
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts-1)/2)[inverse]


def spearman(x, y):
    a, b = rankdata(x), rankdata(y)
    a -= a.mean()
    b -= b.mean()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float((a @ b) / denom) if denom else 0.


def signals(package):
    graph, w = package["graph"], package["weights"]["descriptors"]
    g = graph["descriptors"]
    slots = {p["alias_of"] or p["tensor"]: p for p in graph["ports"].values() if p["layer"] is not None}
    blocks = sum(int(np.prod(v["shape"])) for v in slots.values())
    linear = {n["id"] for n in graph["nodes"] if n["op"] == "Linear"}
    layer_l2 = sum(np.sqrt(x["squared_l2"]) for name,x in package["weights"]["matrices"].items()
                   if graph["ports"][name]["node"] in linear)
    probe = package["probe"]
    return {"blocks": blocks, "params": g["parameter_count"], "flops": g["flops"], "l2": w["baseline_l2"],
            "layer_l2": float(layer_l2),
            "graph": probe["tokenizer"]["fidelity"], "weights": w["lexical_win_fraction"],
            "near": probe["functional"]["near"], "far": probe["functional"]["far"],
            "weight_rank": w["linear_rank_fraction"], "attn_rms": w["attention_rms"], "ffn_rms": w["ffn_rms"],
            "word_fraction": g["word_embedding_fraction"], "context": g["context_length"],
            "role_prefix": g["role_prefixes_differ"], "mean_pool": g["mean_pool"],
            "backbone": (g["width"], g["heads"], g["layers"], g["intermediate_width"])}


def predictions(signal, task):
    """Application to one task without benchmark activation or encoder quality labels.

    Moments of s and s² are sufficient for the fixed polynomial. Unanswerable rows have s=u=0.
    """
    s, s2, u = (task[k] for k in ("bm25", "bm25_squared", "ceiling"))
    if not (0 <= s2 <= s + 1e-12 <= u + 2e-12 <= 1 + 3e-12):
        raise ValueError("Impossible benchmark moments")
    static = signal["graph"] * max(0., 2*signal["weights"]-1)
    near, far = [max(0., 2*signal[k]-1) for k in ("near", "far")]
    return {"task_only": s, "static": s + (u-s)*static, "near": s + (u-s)*near,
            "far": s + (u-s)*far, "functional": s + (u-s)*near + (s-s2)*(far-near)}


def _rank_axes(x, y, pair, multiplicity):
    """Vectorized tau-b for literal model repetitions from a paired family bootstrap."""
    left, right = pair
    sx = np.sign(x[:, left] - x[:, right])
    sy = np.sign(y[left] - y[right])
    numerator = multiplicity @ (sx * sy).T
    denom = np.sqrt((multiplicity @ (sx*sx).T) * (multiplicity @ (sy*sy))[:, None])
    return np.divide(numerator, denom, out=np.zeros_like(numerator), where=denom > 0)


def grouped_ranks(axes, targets, families, labels, protocol):
    families = np.array(families)
    keys, index = np.unique(families, return_inverse=True)
    pairs = np.triu_indices(len(families), 1)
    n = len(keys)
    spec = protocol["uncertainty"]
    rng = np.random.default_rng(20261208)
    chosen = rng.multinomial(n, np.full(n, 1/n), size=6000)
    model_weights = chosen[:, index]
    valid = np.count_nonzero(model_weights, axis=1) >= 2
    model_weights = model_weights[valid]
    omitted = np.array([families != k for k in keys], dtype=float)
    runs = np.vstack([np.ones(len(index)), omitted, model_weights])
    pair_weights = np.ascontiguousarray(runs[:, pairs[0]] * runs[:, pairs[1]])
    task_detail = {}
    total = np.zeros((len(runs), len(labels)))
    for task, y in targets.items():
        rank = _rank_axes(axes[task], y, pairs, pair_weights)
        total += rank / len(targets)
        task_detail[task] = {name: {"tau_b": float(rank[0, j]), "spearman": spearman(x, y),
                                    "distinct": len(np.unique(x))}
                             for j, (name, x) in enumerate(zip(labels, axes[task], strict=True))}
    best = np.max(total[:, [labels.index(m) for m in BASE]], axis=1)
    effects = {}
    for name in PRIMARY:
        gain = total[:, labels.index(name)] - best
        interval = np.quantile(gain[1+n:], [.0125, .9875]).tolist() if n >= 6 else None
        effects[name] = {"gain": float(gain[0]), "interval": interval,
                         "without_family": {key: float(v) for key, v in zip(keys, gain[1:1+n])}}
    return {"task": task_detail, "macro_tau": dict(zip(labels, map(float, total[0]))), "main": effects,
            "families": n, "retained_bootstraps": len(model_weights), "inference": spec}


def _ridge(train_x, test_x, y, weights):
    weights = np.asarray(weights)
    average_weight = weights / weights.sum()
    mean = average_weight @ train_x
    centered = train_x - mean
    scale = np.sqrt(average_weight @ (centered**2))
    scale = np.where(scale > 1e-12, scale, 1.)
    a = centered / scale
    target_mean = average_weight @ y
    # One effective donor observation per family; alpha is independent of the number of variants.
    coef = np.linalg.solve(a.T @ (weights[:, None] * a) + np.eye(a.shape[1]),
                           a.T @ (weights * (y-target_mean)))
    return np.clip(target_mean + ((test_x-mean)/scale) @ coef, 0., 1.)


def diagnostic(signals_by_model, targets, families):
    def vector(s):
        baseline = [np.log1p(s[k]) for k in BASE]
        g = [s["graph"], s["word_fraction"], np.log1p(s["context"]), s["role_prefix"], s["mean_pool"]]
        w = [s["weights"], s["weight_rank"], s["attn_rms"], s["ffn_rms"]]
        return {"baseline": baseline, "with_graph": baseline+g, "with_weights": baseline+w,
                "static_joint": baseline+g+w, "with_probes": baseline+g+w+[s["near"], s["far"]]}
    vectors = [vector(s) for s in signals_by_model]
    lineage = np.asarray(families)
    frequency = Counter(families)
    result = {}
    for name in vectors[0]:
        x = np.array([v[name] for v in vectors])
        result[name] = {}
        for task, y in targets.items():
            pred = np.zeros(len(y))
            for family in sorted(frequency):
                held = lineage == family
                weights = [1/frequency[g] for g in lineage[~held]]
                pred[held] = _ridge(x[~held], x[held], y[~held], weights)
            result[name][task] = pred
    return result


def summarize(packages, panel, actual, tasks, protocol):
    ids = sorted(packages)
    if set(panel) != set(ids) or set(actual) != set(ids) or len(ids) < 3:
        raise ValueError("Mismatched model population")
    signals_list = [signals(packages[m]) for m in ids]
    families = [panel[m]["family"] for m in ids]
    if len(set(families)) < 2:
        raise ValueError("Need more than one encoder lineage")
    targets = {t: np.array([actual[m][t] for m in ids]) for t in tasks}
    if any(not np.all(np.isfinite(y) & (0<=y) & (y<=1)) for y in targets.values()):
        raise ValueError("Invalid encoder target")
    labels = [*BASE, "graph", "weights", "static", "near", "far", "functional"]
    axes, forecasts = {}, {}
    for task in tasks:
        items = [predictions(s, tasks[task]) for s in signals_list]
        forecasts[task] = {key: np.array([r[key] for r in items]) for key in items[0]}
        axes[task] = np.stack([forecasts[task][k] if k in forecasts[task] else
                               [s[k] for s in signals_list] for k in labels])
    ranking = grouped_ranks(axes, targets, families, labels, protocol)
    fitted = diagnostic(signals_list, targets, families)
    weights = np.array([1 / families.count(f) for f in families])
    errors, rows = {}, {}
    for task, y in targets.items():
        full = dict(forecasts[task], **{"ridge_"+k: v[task] for k,v in fitted.items()})
        errors[task] = {k: {"family_mae": float(np.average(np.abs(v-y),weights=weights)),
                            "bias": float(np.average(v-y,weights=weights)), "mae":float(np.abs(v-y).mean())}
                        for k,v in full.items()}
        rows[task] = {m: dict(actual=float(y[i]), **{k:float(v[i]) for k,v in full.items()})
                      for i,m in enumerate(ids)}
    def within_groups(keys):
        relatives = defaultdict(list)
        for i, k in enumerate(keys):
            relatives[k].append(i)
        pairs = [(i,j) for group in relatives.values() for h,i in enumerate(group) for j in group[h+1:]]
        same = {}
        for t,y in targets.items():
            def concordance(x):
                margins = [(x[i]-x[j])*np.sign(y[i]-y[j]) for i,j in pairs if y[i] != y[j]]
                return {"pairs": len(margins), "fraction_correct_ties_half":
                        float(np.mean([1 if v > 0 else .5 if v == 0 else 0 for v in margins])) if margins else None}
            same[t] = {k: concordance(x) for k,x in zip(labels, axes[t])}
        return same
    known = {panel[n]["family"] for n in ids if panel[n]["prior_encoder"]}
    selected = [i for i,f in enumerate(families) if f not in known]
    def restrict(indices):
        if len(indices) < 3:
            return None
        result = grouped_ranks({t:x[:, indices] for t,x in axes.items()},
                               {t:y[indices] for t,y in targets.items()}, [families[i] for i in indices],
                               labels, protocol)
        result["ids"] = [ids[i] for i in indices]
        return result
    uncertain = set(protocol["uncertain_prompt_models"])
    russian_reference = set(protocol["russian_reference_models"])
    ndcg_tasks = [t for t in tasks if t != "RuBQReranking"]
    ndcg_tau = {k: float(np.mean([ranking["task"][t][k]["tau_b"] for t in ndcg_tasks])) for k in labels}
    best_ndcg = max(ndcg_tau[k] for k in BASE)
    return {"ids": ids, "families": dict(zip(ids,families)), "signals":dict(zip(ids,signals_list)),
            "rank":ranking, "errors":errors, "predictions":rows, "new_lineages": restrict(selected),
            "ndcg_sensitivity": {"tasks":ndcg_tasks, "macro_tau":ndcg_tau,
                                 "gain":{k:ndcg_tau[k]-best_ndcg for k in PRIMARY}},
            "recipe_sensitivity": restrict([i for i,n in enumerate(ids) if n not in uncertain]),
            "russian_reference": restrict([i for i,n in enumerate(ids) if n in russian_reference]),
            "matched_graph": within_groups([packages[n]["graph"]["structure_sha256"] for n in ids]),
            "same_block_dimensions":within_groups([s["backbone"] for s in signals_list]),
            "task_moments":tasks}
