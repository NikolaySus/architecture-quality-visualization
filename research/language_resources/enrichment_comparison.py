"""Compare independent, signed triplet margins on a common, fixed bank."""

from collections import Counter
import math
import re
import unicodedata

import numpy as np


def _similarity(left, right):
    def words(text):
        return set(re.findall(r"[^\W_]+", unicodedata.normalize("NFC", text).casefold()))
    a, b = words(left), words(right)
    return len(a & b) / math.sqrt(len(a) * len(b)) if a and b else 0.


def baseline(triplets):
    return {row["id"]: _similarity(row["anchor"], row["positive"]) -
                       _similarity(row["anchor"], row["negative"]) for row in triplets}


def combine(ids, channels, supports=None):
    """Keep the literal baseline and attenuate the statistical increment on the final scale."""
    if supports is None:
        supports = [None] * len(channels)
    result = {}
    for identifier in ids:
        numerator = denominator = 0.
        for channel, evidence in zip(channels, supports, strict=True):
            value = channel[identifier]
            if value is None:
                continue
            n = evidence[identifier] if evidence is not None else None
            if n is not None and (not isinstance(n, (int, np.integer)) or n < 0):
                raise ValueError("Недопустимая поддержка статистического канала")
            w = 1. if n is None else float(n)**2 / (float(n)**2 + 100.)
            numerator += w * value
            denominator += w
        result[identifier] = numerator / denominator if denominator else None
    return result


def _stats(values, ids):
    margins = np.asarray([values[i] for i in ids if values[i] is not None], dtype=float)
    ties = (abs(margins) <= 1e-10).sum()
    wins = (margins > 1e-10).sum() + .5 * ties
    missing = len(ids) - len(margins)
    return {"n": len(ids), "covered": len(margins), "abstentions": missing,
            "mean_margin": float(margins.mean()) if len(margins) else None,
            "wins_half_ties": float(wins / len(margins)) if len(margins) else None,
            "wins_neutral_abstentions": float((wins + .5 * missing) / len(ids)) if ids else None}


def _ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (counts.cumsum() - (counts + 1.) / 2)[inverse]


def _agreement(x, y):
    x, y = np.asarray(x), np.asarray(y)
    rho = None
    if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0:
        rho = float(np.corrcoef(_ranks(x), _ranks(y))[0, 1])
    signs = lambda v: np.sign(np.where(abs(v) <= 1e-10, 0., v))
    return {"n": len(x), "spearman": rho,
            "sign_agreement": float(np.mean(signs(x) == signs(y))) if len(x) else None}


def comparison(triplets, channels, decisions, responses, supports=None):
    ids = [t["id"] for t in triplets]
    if len(ids) != len(set(ids)) or not ids:
        raise ValueError("Ожидался непустой банк с уникальными ID")
    model_data = {}
    for response in responses:
        table = model_data.setdefault(response["model"], {})
        key = response["triplet_id"]
        value = float(response["margin"])
        if key in table or not math.isfinite(value):
            raise ValueError("Некорректный или повторный отклик")
        table[key] = value
    if len(model_data) != 3 or any(set(table) != set(ids) for table in model_data.values()):
        raise ValueError("Требуются полные отклики трёх закреплённых моделей")
    base = baseline(triplets)
    variants = {"baseline": base}
    supports = supports or {s: None for s in channels}
    active = [base]
    weights = [None]
    for stage, scores in sorted(channels.items()):
        if set(scores) != set(ids) or any(v is not None and (not math.isfinite(v) or abs(v) > 2.00001)
                                          for v in scores.values()):
            raise ValueError(f"Некорректные отступы канала {stage}")
        variants[f"{stage}_previous"] = combine(ids, active, weights)
        variants[f"{stage}_alone"] = scores
        variants[f"{stage}_combined"] = combine(ids, [*active, scores], [*weights, supports[stage]])
        if decisions[stage] == "accept":
            active.append(scores)
            weights.append(supports[stage])
    def combination(stages):
        return combine(ids, [base] + [channels[k] for k in stages], [None] + [supports[k] for k in stages])
    variants["final"] = combine(ids, active, weights)
    variants["all_candidates"] = combination(list(channels))
    for stage in channels:
        variants[f"without_{stage}"] = combination([k for k in channels if k != stage and decisions[k] == "accept"])
        variants[f"all_candidates_without_{stage}"] = combination([k for k in channels if k != stage])
    partitions = {}
    for t in triplets:
        for name in (t["split"], f"{t['split']}/{t['phenomenon']}"):
            partitions.setdefault(name, []).append(t["id"])
    metrics = {}
    for name, items in partitions.items():
        common = [i for i in items if all(scores[i] is not None for scores in channels.values())]
        group_metrics = {}
        for label, values in variants.items():
            stage = label.partition("_")[0]
            matched = [i for i in items if channels[int(stage)][i] is not None] if stage.isdigit() else common
            def model_agreement(subset):
                covered = [i for i in subset if values[i] is not None]
                return {model: _agreement([values[i] for i in covered], [table[i] for i in covered])
                        for model, table in model_data.items()}
            group_metrics[label] = {"full": _stats(values, items), "matched_stage": _stats(values, matched),
                                    "common_all": _stats(values, common), "models": model_agreement(items),
                                    "matched_models": model_agreement(matched), "common_models": model_agreement(common)}
        metrics[name] = group_metrics
    model_profiles = {name: {model: _stats(table, items) for model, table in model_data.items()}
                      for name, items in partitions.items()}
    return {"triplets": len(ids), "groups": len({t["group"] for t in triplets}), "model_profiles": model_profiles,
            "aggregation": "weighted mean on the final margin scale; literal baseline weight 1, "
                           "statistical contribution n²/(n²+100), abstention weight 0",
            "split_counts": dict(Counter(t["split"] for t in triplets)), "metrics": metrics,
            "graph_margins": {str(k): channels[k] for k in channels}, "probe_support": supports,
            "final_margins": variants["final"]}
