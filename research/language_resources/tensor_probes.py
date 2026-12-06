"""Check representative directed assertions and their SQLite evidence by stable ID."""

from contextlib import ExitStack
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .queries import connect


# A missing example from the same source snapshot is a regression. Other
# snapshots, including artificial test sources, may legitimately omit it.
REFERENCE_SNAPSHOTS = {
    "framebank": "c2f1190023125e5b0c708b1c2f8be8b9c0c345929205cb0a680931d19d79d6e4",
    "semontocor": "03e5f711baafb149e697eb34eb04c66f0b307e9f5a9c5296061b6233fc5c7213",
    "ud": "14b82767ec9ccf0954af826ba93adf7ab9142f2af902f4aae470b4489d548e74",
}


@dataclass(frozen=True)
class Example:
    edge_id: str
    source: str
    predicate: str
    kinds: tuple[str, str]
    qualifiers: tuple = ()
    origins: tuple[str, ...] = ()


EXAMPLES = (
    Example("06e3f675fc44edaa432c4d338acd55b37c32b59d9137a28885214a1e434cd805",
            "framebank", "core:condition", ("example", "construction_element"),
            (("level", "example_annotation"), ("role", "Condition"), ("raw_role", "условие")),
            ("framebank:Role", "framebank:has_element")),
    Example("00060872942e017fe24cabf8536218bdc386783815b3bd383a3b9d170e4e9a6f",
            "semontocor", "core:agent", ("semantic_node", "semantic_node"),
            (("level", "text_graph"), ("role", "Agent"), ("inverted", False)),
            ("semontocor:hasAgent",)),
    Example("d20e90e4c8f8849ab1e8a93c710184e3bd37cdb5e1cde3045961f0d97f1a748d",
            "ud", "text:contains", ("sentence", "token")),
    Example("7cfb9b0f7c5a5b0e6a8c97a47a330fb05be4d711b4ca890ce229d1431caaec10",
            "ud", "text:next_sentence", ("sentence", "sentence"),
            (("document", "xix__1840__1840-192"), ("document_positions", [1, 2]))),
    Example("d2172ada4febc765735d7559a075d16211494465721a7a6c79e9fb744f6c9c3c",
            "ud", "corpus:next_record", ("sentence", "sentence"),
            (("document", None), ("next_record", "dev-s2"))),
)


def _check(example, condition, field):
    if not condition:
        raise ValueError(f"Semantic probe {example.source} {example.edge_id}: {field}")


def _probe(connection, arrays, dictionaries, example):
    edge = connection.execute("SELECT * FROM graph_relation WHERE id=?", (example.edge_id,)).fetchone()
    key = np.void(bytes.fromhex(example.edge_id))
    edge_ids = arrays["edge_ids"]
    index = int(edge_ids.searchsorted(key))
    present = index < len(edge_ids) and edge_ids[index] == key
    result = {"edge_id": example.edge_id, "source": example.source, "predicate": example.predicate}
    if edge is None:
        _check(example, not present, "exported edge missing in SQLite")
        source = connection.execute("SELECT snapshot_id FROM source_snapshot WHERE source=?",
                                    (example.source,)).fetchone()
        _check(example, not source or source[0] != REFERENCE_SNAPSHOTS[example.source],
               "expected edge missing from reference snapshot")
        return {**result, "status": "skipped", "reason": "record absent from available snapshot"}
    _check(example, present, "edge missing from tensor")
    subject, predicate, obj = map(int, arrays["edge_index"][index])
    source_code = int(arrays["edge_source"][index])
    for column, code, expected in (("predicate", predicate, example.predicate),
                                    ("edge_source", source_code, example.source)):
        values = dictionaries[column]
        _check(example, 0 <= code < len(values) and values[code] == expected, column)
    _check(example, (edge["source"], edge["predicate"]) == (example.source, example.predicate),
           "SQLite source or predicate")
    for index, column, expected_kind in zip((subject, obj), ("subject_id", "object_id"), example.kinds):
        _check(example, 0 <= index < len(arrays["node_ids"])
               and bytes(arrays["node_ids"][index]).hex() == edge[column], column)
        code = int(arrays["node_kind"][index])
        kinds = dictionaries["node_kind"]
        _check(example, 0 <= code < len(kinds) and kinds[code] == expected_kind, column + " kind")

    attrs = json.loads(edge["attributes"])
    qualifiers = attrs.get("normalization", attrs)
    for name, value in example.qualifiers:
        _check(example, name in qualifiers and qualifiers[name] == value, name)
    origins = [dict(row) for row in connection.execute("""
        SELECT s.id,s.predicate,s.source,s.file,s.record,p.mapping_rule FROM relation_origin p
        JOIN source_relation s ON p.source_relation_id=s.id
        WHERE p.relation_id=? ORDER BY s.predicate,s.id,p.mapping_rule
    """, (edge["native_id"],))]
    _check(example, tuple(row["predicate"] for row in origins) == example.origins, "source assertions")
    _check(example, all(row["source"] == example.source and row["file"] and row["record"]
                        and row["mapping_rule"] for row in origins), "origin provenance")
    _check(example, bool(edge["file"] and edge["record"] and edge["rule"]), "edge provenance")
    return {**result, "status": "passed", "file": edge["file"], "record": edge["record"],
            "rule": edge["rule"], "qualifiers": {k: qualifiers[k] for k, _ in example.qualifiers},
            "origins": origins}


def probe_tensor(database, directory):
    """Check mmap topology and the associated SQLite provenance without scanning either store."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    with ExitStack() as stack:
        connection = stack.enter_context(connect(Path(database)))
        generation = json.loads(connection.execute(
            "SELECT value FROM metadata WHERE key='generation'").fetchone()[0])
        identity = manifest["generation"]
        if (generation["id"] != identity["id"] or generation["signature"] != identity["signature"]
                or generation["fingerprints"]["graph"] != identity["fingerprint"]):
            raise ValueError("Semantic probes require the SQLite generation named in the tensor manifest")
        arrays = {}
        for name in ("edge_ids", "edge_index", "edge_source", "node_ids", "node_kind"):
            array = np.load(directory / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            stack.callback(array._mmap.close)
            arrays[name] = array
        probes = [_probe(connection, arrays, manifest["dictionaries"], example) for example in EXAMPLES]
    passed = sum(row["status"] == "passed" for row in probes)
    return {"passed": passed, "skipped": len(probes) - passed, "probes": probes}
