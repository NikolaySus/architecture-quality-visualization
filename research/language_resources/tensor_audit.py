"""Measure functional dependencies and information lost by graph projections."""

import argparse
from array import array
from collections import Counter, defaultdict

import numpy as np

from .queries import connect
from .storage import Workspace, atomic_json


def _keys(*labels):
    return {label: 0 for label in labels}


def _multiplicity(values):
    """Count distinct keys with one or several distinct partners."""
    _, counts = np.unique(values, return_counts=True)
    return {
        "keys": len(counts),
        "multiple_partners": int(np.count_nonzero(counts > 1)),
        "max_partners": int(counts.max(initial=0)),
    }


def audit(connection):
    """Audit exactly one projected graph. All SQL statements are read-only."""
    node_ids = {}
    kinds = []
    kind_codes = {}
    node_kind = array("H")
    node_sources = defaultdict(Counter)
    node_attrs = Counter()
    raw_senses = {}
    synsets = {}
    for identifier, kind, source, local, owner, attrs in connection.execute("""
        SELECT id,kind,source,
               CASE WHEN kind IN ('synset','external_synset') THEN local_id END,
               CASE WHEN kind IN ('sense','external_sense')
                    THEN json_extract(attributes,'$.raw.synset_id') END,
               attributes!='{}' FROM graph_entity NOT INDEXED
    """):
        n = len(node_ids)
        node_ids[bytes.fromhex(identifier)] = n
        if kind not in kind_codes:
            kind_codes[kind] = len(kinds)
            kinds.append(kind)
        node_kind.append(kind_codes[kind])
        node_sources[kind][source or "shared"] += 1
        node_attrs[kind] += attrs
        if source == "ruwordnet":
            if kind in ("sense", "external_sense"):
                raw_senses[n] = ("synset" if kind == "sense" else "external_synset", owner)
            elif kind in ("synset", "external_synset"):
                synsets[kind, local] = n

    count = len(node_ids)
    owner_expected = np.full(count, -1, dtype=np.int32)
    for sense, key in raw_senses.items():
        owner_expected[sense] = synsets.get(key, -1)
    for token, root in connection.execute("SELECT id,root_id FROM text_token"):
        owner_expected[node_ids[bytes.fromhex(token)]] = node_ids[bytes.fromhex(root)]
    owner_seen = bytearray(count)
    degree = array("L", [0]) * count
    pairs = defaultdict(lambda: array("Q"))
    signatures = defaultdict(Counter)
    sources = defaultdict(Counter)
    provenance = defaultdict(Counter)
    owner_checks = {
        name: {**_keys("rows", "match", "mismatch", "repeated_owner_key", "outside_rule_domain",
                       "nonempty_attrs", "no_file_or_record", "expected_missing"),
               "rules": Counter()}
        for name in ("text:contains", "ruwordnet:sense_of")
    }
    # Numeric endpoint pairs preserve every parallel edge until multiplicity is counted.
    for s, o, predicate, source, rule, attrs, native, trace in connection.execute("""
        SELECT subject_id,object_id,predicate,source,rule,attributes!='{}',
               native_id IS NOT NULL,file!='' AND record!=''
        FROM graph_relation NOT INDEXED
    """):
        subject, obj = node_ids[bytes.fromhex(s)], node_ids[bytes.fromhex(o)]
        sk, ok = kinds[node_kind[subject]], kinds[node_kind[obj]]
        degree[subject] += 1
        degree[obj] += 1
        pairs[predicate].append(subject * count + obj)
        signatures[predicate][sk + " -> " + ok] += 1
        sources[predicate][source] += 1
        quality = provenance[predicate]
        quality["nonempty_attrs"] += attrs
        quality["native_id_present"] += native
        quality["file_and_record_present"] += trace
        if predicate in owner_checks:
            check = owner_checks[predicate]
            if predicate == "text:contains":
                key, partner = obj, subject
                valid = ok == "token" and sk in ("sentence", "text")
            else:
                key, partner = subject, obj
                valid = source == "ruwordnet" and key in raw_senses and ok == raw_senses[key][0]
            check["rows"] += 1
            check["rules"][rule] += 1
            check["nonempty_attrs"] += attrs
            check["no_file_or_record"] += 1 - trace
            check["outside_rule_domain"] += int(not valid)
            matches = valid and owner_expected[key] == partner
            check["match" if matches else "mismatch"] += 1
            if matches:
                check["repeated_owner_key"] += int(owner_seen[key] != 0)
                owner_seen[key] = 1

    node_profile = {}
    kind_vector = np.frombuffer(node_kind, dtype=np.uint16)
    degrees = np.asarray(degree)
    matched = np.frombuffer(owner_seen, dtype=np.uint8)
    for code, kind in enumerate(kinds):
        mask = kind_vector == code
        values = degrees[mask]
        node_profile[kind] = {
            "rows": len(values), "sources": node_sources[kind], "nonempty_attrs": node_attrs[kind],
            "degree_zero": int(np.count_nonzero(values == 0)),
            "degree_one": int(np.count_nonzero(values == 1)),
            "degree_two_or_more": int(np.count_nonzero(values >= 2)),
        }
        if kind == "token":
            owner_checks["text:contains"]["expected_missing"] = int(np.count_nonzero(
                mask & (owner_expected >= 0) & (matched == 0)))
            owner_checks["text:contains"]["tokens_without_text_token"] = int(np.count_nonzero(
                mask & (owner_expected < 0)))
    sense_checks = owner_checks["ruwordnet:sense_of"]
    sense_checks["senses_without_resolved_raw_synset"] = sum(
        int(owner_expected[key] < 0) for key in raw_senses)
    sense_checks["expected_missing"] = sum(
        int(owner_expected[key] >= 0 and not owner_seen[key]) for key in raw_senses)

    edges = {}
    for predicate, packed in pairs.items():
        values = np.frombuffer(packed, dtype=np.uint64)
        unique, repetitions = np.unique(values, return_counts=True)
        edges[predicate] = {
            "rows": len(values), "distinct_pairs": len(unique), "parallel_extra_rows": len(values)-len(unique),
            "parallel_pairs": int(np.count_nonzero(repetitions > 1)), "max_parallel": int(repetitions.max()),
            "subjects": _multiplicity(unique // count), "objects": _multiplicity(unique % count),
            "kind_pairs": signatures[predicate], "sources": sources[predicate], **provenance[predicate],
        }
    return {"nodes": node_profile, "predicates": edges, "owner_reconstruction": owner_checks,
            "totals": {"nodes": count, "kinds": len(kinds), "predicates": len(edges),
                       "edges": sum(x["rows"] for x in edges.values()),
                       "distinct_triples": sum(x["distinct_pairs"] for x in edges.values()),
                       "parallel_extra_rows": sum(x["parallel_extra_rows"] for x in edges.values())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--home")
    args = parser.parse_args()
    workspace = Workspace(args.home)
    generation = workspace.generation()
    if not generation:
        parser.error("An active warehouse generation is required")
    database = workspace.database(generation)
    with connect(database) as connection:
        result = audit(connection)
    result.update(version=1, generation=generation["id"], graph_sha256=generation["fingerprints"]["graph"])
    target = workspace.root / "analysis" / f"tensor-audit-{generation['id']}.json"
    atomic_json(target, result)
    print(target)


if __name__ == "__main__":
    main()
