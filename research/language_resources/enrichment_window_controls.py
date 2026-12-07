"""Secondary RuWordNet test of the fixed Stage 3 window representation; no model selection."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from . import enrichment_frequency as frequency
from . import lexeme_profiles
from .queries import connect
from .storage import digest_file


def _preference(margins):
    return .5 + .5 * np.sign(np.where(np.abs(margins) <= 1e-12, 0., margins))


def _statistics(margins, groups, simultaneous=1):
    if not len(groups):
        return {"triplets": 0, "anchor_groups": 0}
    wins = _preference(margins)
    unique, inverse, size = np.unique(groups, return_inverse=True, return_counts=True)
    deltas = wins[:, 1:] - wins[:, :1]
    cis = [None, None]
    if len(unique) >= 2:
        totals = np.stack([np.bincount(inverse, weights=col) for col in deltas.T], axis=1)
        rng = np.random.default_rng(20261207)
        sampling = []
        for start in range(0, 1999, 32):
            draw = rng.integers(len(unique), size=(min(32, 1999-start), len(unique)))
            sampling.append(totals[draw].sum(axis=1) / size[draw].sum(axis=1)[:, None])
        level = .025 / simultaneous
        cis = np.quantile(np.concatenate(sampling), (level, 1-level), axis=0).T.tolist()
    names = ("directed_ud", "window", "combined")
    return {"triplets": len(groups), "anchor_groups": len(unique),
            "win_rate_half_ties": dict(zip(names, wins.mean(axis=0).tolist())),
            "ties": dict(zip(names, (wins == .5).sum(axis=0).tolist())),
            "paired_gain": dict(zip(names[1:], deltas.mean(axis=0).tolist())),
            "paired_gain_ci": dict(zip(names[1:], cis))}


def _covered_scores(triplets, baseline, profiles, choice):
    """Return margins and the maximum shared-feature support across the two comparisons."""
    shape = (len(triplets), 3)
    margins = np.empty(shape, dtype=np.float64)
    support = np.zeros(len(triplets), dtype=np.int32)
    observable = np.ones(len(triplets), dtype=bool)

    @lru_cache(maxsize=8192)
    def pair(a, b):
        previous = float(baseline[a] @ baseline[b])
        if a not in profiles or b not in profiles:
            return previous, np.nan, previous, 0
        candidate, n = frequency._window_pair(profiles[a], profiles[b])
        novelty = float(candidate[choice])
        return previous, novelty, previous + .5 * float(frequency._weight(n)) * (novelty - previous), n

    for i, (a, b, c) in enumerate(triplets):
        positive, negative = pair(a, b), pair(a, c)
        margins[i] = np.subtract(positive[:3], negative[:3])
        support[i] = max(positive[3], negative[3])
        observable[i] = np.isfinite(margins[i, 1])
    return margins, support, observable


def _map_vocabulary(db, lex_ids, rows, vocab):
    by_id = {lex_ids[i].tobytes().hex(): int(i) for i in rows}
    mapping = {}
    values = list(by_id)
    for start in range(0, len(values), 500):
        batch = values[start:start+500]
        marks = ",".join("?" for _ in batch)
        for identifier, label in db.execute(
                f"SELECT id,label FROM graph_entity WHERE kind='lexeme' AND id IN ({marks})", batch):
            word = frequency._match_word(vocab, label)
            if word >= 0:
                mapping[by_id[identifier]] = word
    return mapping


def window_controls(workspace, generation, directory):
    """Evaluate every baseline-matched triple with the HJ-development-selected window score."""
    directory = Path(directory)
    selection = directory / "window-choice.json"
    if not selection.is_file():
        return {"status": "unavailable", "reason": "Stage 3 window score was not selected on HJ development"}
    selected = json.loads(selection.read_text(encoding="utf-8"))["selected"]
    choice = ("PPMI", "PLMI").index(selected)
    base = workspace.root / "tensor" / generation["id"]
    base_file = base.with_name(base.name + "-lexemes.npz")
    topology = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    fingerprint = generation["fingerprints"]["graph"]
    with np.load(base_file, allow_pickle=False) as old, np.load(directory/"window-vocabulary.npz", allow_pickle=False) as win:
        if (old["graph_fingerprint"].item() != fingerprint or win["graph"].item() != fingerprint
                or topology["generation"]["fingerprint"] != fingerprint):
            raise ValueError("Window comparison expects one graph generation")
        vocab, lex_ids = win["vocabulary"], old["lexeme_ids"]
        counts = np.zeros((len(lex_ids), 2 * len(old["relations"])), dtype=np.uint64)
        counts[old["row"], old["column"]] = old["count"]
    dictionary = topology["dictionaries"]
    if "ruwordnet:sense_of" not in dictionary["predicate"] or "ruwordnet" not in dictionary["edge_source"]:
        return {"status": "unavailable", "reason": "RuWordNet controls unavailable"}
    kinds = frequency._load(base, "node_kind")
    lexemes = np.flatnonzero(kinds == dictionary["node_kind"].index("lexeme"))
    ids = frequency._load(base, "node_ids")
    if not np.array_equal(ids[lexemes], lex_ids):
        raise ValueError("Baseline lexical axes differ from the generation")
    groups = lexeme_profiles._memberships(frequency._load(base, "edge_index"), frequency._load(base, "edge_source"),
                                          kinds, dictionary, lexemes)
    original, triples = lexeme_profiles._control_triplets(counts, groups)
    if not triples:
        return {"status": "unavailable", "reason": "No matched lexical triples"}
    triples = np.asarray(triples, dtype=np.intp)
    reference_hash = sha256(lex_ids[triples].tobytes()).hexdigest()
    # Compact baseline rows to the tested vocabulary. Dense temporary variables over
    # every Russian lexeme are not needed once the control matches have been frozen.
    rows, index = np.unique(triples.ravel(), return_inverse=True)
    triples = index.reshape(triples.shape)
    tested = counts[rows]
    del counts
    directed = np.sqrt(tested/tested.sum(axis=1, keepdims=True))
    with connect(workspace.database(generation)) as db:
        mapping = _map_vocabulary(db, lex_ids, rows, vocab)
    raw_profiles = frequency._windows(directory, mapping.values())
    mapped = {i: raw_profiles[mapping[row]] for i, row in enumerate(rows)
              if row in mapping and mapping[row] in raw_profiles}
    margins, support, observable = _covered_scores(triples, directed, mapped, choice)
    anchors = triples[:, 0]
    bins = np.digitize(support, [1, 3, 10, 30])
    all_previous = _preference(margins[:, 0])
    all_combined = _preference(margins[:, 2])
    strata = {}
    for i, name in enumerate(frequency.BINS):
        mask = observable & (bins == i)
        strata[name] = _statistics(margins[mask], anchors[mask], len(frequency.BINS))
    return {
        "status": "ok", "role": "secondary, diagnostic only", "generation": generation["id"],
        "graph_sha256": fingerprint, "baseline_profile_sha256": digest_file(base_file),
        "window_choice_sha256": digest_file(selection), "window_metric": selected, "fixed_mix": .5,
        "controls": original["controls"], "ordered_stable_triplet_ids_sha256": reference_hash,
        "tested_lexemes": len(rows), "covered_lexemes": len(mapped),
        "covered_triplets": int(observable.sum()), "uncovered_triplets": int((~observable).sum()),
        "all_with_pairwise_fallback": {"directed_ud": float(all_previous.mean()),
                                       "combined": float(all_combined.mean())},
        "matched": _statistics(margins[observable], anchors[observable]),
        "support_bins": strata,
        "method": "Same matched positive and control words. Support bin = larger pair support; pair support = "
                  "maximum shared context minimum document frequency. Missing windows abstain; known words with "
                  "no shared context give observed zero. Paired bootstrap by first lexeme, 1999 draws, 95% "
                  "percentile intervals overall and Bonferroni over the five support bins. Partners can recur "
                  "across anchor groups. Full RuWordNet control set is reused; HJ development chose PPMI/PLMI.",
    }
