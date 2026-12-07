"""Directed UD dependency profiles, with an independent RuWordNet comparison."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np


CHUNK = 250_000
MIN_EVENTS = 10


def _parts(edges, sources, source_id):
    for start in range(0, len(edges), CHUNK):
        chunk = edges[start:start + CHUNK]
        yield chunk[sources[start:start + CHUNK] == source_id]


def _profile_counts(edges, sources, kinds, vocab):
    kind = vocab["node_kind"]
    predicate = vocab["predicate"]
    src = vocab["edge_source"]
    lexemes = np.flatnonzero(kinds == kind.index("lexeme")).astype("<u4")
    n = len(kinds)
    first = np.full(n, n, dtype=np.int64)
    last = np.full(n, -1, dtype=np.int64)
    ud = src.index("ud")
    anchor = predicate.index("lexical:lemma_match")
    token = kind.index("token")
    for chunk in _parts(edges, sources, ud):
        links = chunk[chunk[:, 1] == anchor]
        links = links[(kinds[links[:, 0]] == token) & (kinds[links[:, 2]] == kind.index("lexeme"))]
        np.minimum.at(first, links[:, 0], links[:, 2])
        np.maximum.at(last, links[:, 0], links[:, 2])

    # Each single-valued token contributes once per occurrence of a dependency.
    unique = first == last
    observations = {"tokens_with_unique_anchor": int(unique.sum()),
                    "tokens_with_conflicting_anchors": int(((last >= 0) & ~unique).sum())}
    first[~unique] = -1
    first[unique] = np.searchsorted(lexemes, first[unique])
    relations = [p for p in predicate if p.startswith("ud:") and p not in {"ud:multiword_member", "ud:root"}]
    code = np.full(len(predicate), -1, dtype=np.int32)
    for i, p in enumerate(relations):
        code[predicate.index(p)] = 2 * i
    counts = np.zeros((len(lexemes), 2 * len(relations)), dtype="<u8")
    candidates = 0
    for chunk in _parts(edges, sources, ud):
        deps = chunk[(code[chunk[:, 1]] >= 0) & (kinds[chunk[:, 0]] == token) & (kinds[chunk[:, 2]] == token)]
        candidates += 2 * len(deps)
        for end, column in ((0, 0), (2, 1)):
            rows = first[deps[:, end]]
            use = rows >= 0
            np.add.at(counts, (rows[use], code[deps[use, 1]] + column), 1)
    observations.update(dependency_endpoints=candidates, anchored_endpoints=int(counts.sum()),
                        lexemes_in_graph=len(lexemes), lexemes_with_profile=int(np.any(counts, axis=1).sum()))
    return lexemes, relations, counts, observations


def _memberships(edges, sources, kinds, vocab, lexemes):
    """Use only Russian sense nodes and keep all published senses of each lexeme."""
    kinds_dict, pred = vocab["node_kind"], vocab["predicate"]
    sense = kinds_dict.index("sense")
    synset = kinds_dict.index("synset")
    lexeme = kinds_dict.index("lexeme")
    anchor, member = pred.index("lexical:lemma_match"), pred.index("ruwordnet:sense_of")
    words, sets = defaultdict(set), defaultdict(set)
    for chunk in _parts(edges, sources, vocab["edge_source"].index("ruwordnet")):
        for links, label, target, mapping in ((chunk, anchor, lexeme, words), (chunk, member, synset, sets)):
            matches = links[(links[:, 1] == label) & (kinds[links[:, 0]] == sense) & (kinds[links[:, 2]] == target)]
            for left, right in matches[:, (0, 2)].tolist():
                mapping[left].add(right)
    by_synset = defaultdict(set)
    row_by_node = {int(node): row for row, node in enumerate(lexemes)}
    for key, ids in words.items():
        rows = [row_by_node[node] for node in ids]
        for group in sets.get(key, ()):
            by_synset[group].update(rows)
    return by_synset


def _control_triplets(counts, by_synset):
    totals = counts.sum(axis=1)
    supported = totals >= MIN_EVENTS
    pairs = set()
    memberships = defaultdict(set)
    for group, words in by_synset.items():
        for word in words:
            memberships[word].add(group)
        pairs.update(combinations(sorted(w for w in words if supported[w]), 2))
    result = {"min_endpoint_events": MIN_EVENTS, "synsets": len(by_synset),
              "eligible_shared_synset_pairs": len(pairs), "controls": 0}
    if not pairs:
        return result, []
    # Both arms use the very same controls. Their selection depends only on
    # information retained in both arms, including the direction-pooled mode.
    pooled = counts[:, 0::2].astype(np.uint64, copy=False) + counts[:, 1::2]
    result["matching"] = "floor(log2(endpoint count)) and modal dependency pooled over directions"
    buckets = defaultdict(list)
    keys = {}
    for row in sorted(memberships):
        if supported[row]:
            key = (int(totals[row]).bit_length() - 1, int(np.argmax(pooled[row])))
            buckets[key].append(row)
            keys[row] = key
    rng = np.random.default_rng(0)
    triplets = []
    for a, b in sorted(pairs):
        bucket = buckets[keys[b]]
        # Uniform rejection sampling. Small or heavily overlapping buckets
        # fall back to uniform selection from the explicit eligible set.
        for attempt in range(8):
            c = bucket[int(rng.integers(len(bucket)))]
            if memberships[a].isdisjoint(memberships[c]):
                break
        else:
            eligible = [word for word in bucket if memberships[a].isdisjoint(memberships[word])]
            if not eligible:
                continue
            c = eligible[int(rng.integers(len(eligible)))]
        triplets.append((a, b, c))
    result["controls"] = len(triplets)
    return result, triplets


def _compare(counts, by_synset):
    result, triplets = _control_triplets(counts, by_synset)
    if not triplets:
        return result
    totals = counts.sum(axis=1)
    pooled = counts[:, 0::2].astype(np.uint64, copy=False) + counts[:, 1::2]
    # Hellinger affinity is the inner product of square-root frequencies.
    def measure(features):
        norm = features / np.maximum(1, totals)[:, None]
        np.sqrt(norm, out=norm)
        wins = ties = 0
        observed = control = 0.
        for start in range(0, len(triplets), 4096):
            a, b, c = np.asarray(triplets[start:start + 4096]).T
            pos = np.einsum("ij,ij->i", norm[a], norm[b])
            ref = np.einsum("ij,ij->i", norm[a], norm[c])
            delta = pos - ref
            wins += int((delta > 1e-12).sum())
            ties += int((abs(delta) <= 1e-12).sum())
            observed += float(pos.sum())
            control += float(ref.sum())
        return {"shared_synset_mean_affinity": observed / len(triplets),
                "control_mean_affinity": control / len(triplets),
                "wins": wins, "ties": ties, "win_rate_half_ties": (wins + ties * .5) / len(triplets)}
    result["directed"] = measure(counts)
    result["direction_pooled"] = measure(pooled)
    return result


def lexical_profiles(directory, output=None):
    """Build from the numeric export alone. The sparse feature file is optional."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    vocab = manifest["dictionaries"]
    def load(name):
        return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    required = {"node_kind": {"lexeme", "token"}, "edge_source": {"ud"},
                "predicate": {"lexical:lemma_match"}}
    missing = sorted(value for key, values in required.items() for value in values.difference(vocab[key]))
    if missing:
        return {"status": "unavailable", "missing": missing}
    edges, sources, kinds = load("edge_index"), load("edge_source"), load("node_kind")
    lexemes, relations, counts, report = _profile_counts(edges, sources, kinds, vocab)
    if ({"sense", "synset"}.issubset(vocab["node_kind"]) and "ruwordnet" in vocab["edge_source"]
            and "ruwordnet:sense_of" in vocab["predicate"]):
        groups = _memberships(edges, sources, kinds, vocab, lexemes)
        report["control_comparison"] = _compare(counts, groups)
    else:
        report["control_comparison"] = {"status": "unavailable", "reason": "missing RuWordNet sense membership"}
    report["status"] = "ok"
    report["basic_dependencies"] = relations
    if output is not None:
        row, column = np.nonzero(counts)
        node_ids = load("node_ids")
        # Keep the local row vocabulary self-contained across exports.
        with Path(output).open("xb") as stream:
            np.savez_compressed(stream, lexeme_ids=node_ids[lexemes], row=row.astype("<u4"),
                                column=column.astype("<u4"), count=counts[row, column],
                                relations=np.array(relations, dtype="U"),
                                graph_fingerprint=manifest["generation"]["fingerprint"])
        report["profile_bytes"] = Path(output).stat().st_size
        report["nonzero_frequencies"] = len(row)
    return report
