"""Exercise indexed semantic examples independently of any downloaded sources."""

import json
import sqlite3

import numpy as np
import pytest

from research.language_resources.tensor_probes import EXAMPLES, probe_tensor


def test_condition_keeps_direction_level_and_both_sources(tmp_path):
    sample = EXAMPLES[0]
    subject, obj = "30" * 32, "f0" * 32
    db = tmp_path / "example.sqlite"
    with sqlite3.connect(db) as con:
        con.executescript("""
          CREATE TABLE graph_relation(id TEXT PRIMARY KEY,native_id,subject_id,object_id,
                                      source,predicate,attributes,file,record,rule);
          CREATE TABLE source_snapshot(source TEXT PRIMARY KEY,snapshot_id TEXT);
          CREATE TABLE relation_origin(relation_id,source_relation_id,mapping_rule);
          CREATE TABLE source_relation(id TEXT PRIMARY KEY,predicate,source,file,record);
          CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT);
        """)
        generation = {"id": "fixture", "signature": "sig", "fingerprints": {"graph": "test-graph"}}
        con.execute("INSERT INTO metadata VALUES('generation',?)", (json.dumps(generation),))
        con.execute("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (sample.edge_id, "native", subject, obj, sample.source, sample.predicate,
                     json.dumps({"normalization": dict(sample.qualifiers)}),
                     "roles.tsv", "6061", "explicit"))
        for i, predicate in enumerate(sample.origins):
            con.execute("INSERT INTO relation_origin VALUES(?,?,?)", ("native", str(i), "explicit"))
            con.execute("INSERT INTO source_relation VALUES(?,?,?,?,?)",
                        (str(i), predicate, sample.source, "roles.tsv", "6061"))

    dictionaries = {"edge_source": [sample.source], "predicate": [sample.predicate],
                    "node_kind": list(sample.kinds)}
    manifest = {"dictionaries": dictionaries,
                "generation": {"id": "fixture", "signature": "sig", "fingerprint": "test-graph"}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    for name, ids in (("edge_ids", [sample.edge_id]), ("node_ids", [subject, obj])):
        np.save(tmp_path / name, np.asarray([bytes.fromhex(value) for value in ids], dtype="V32"))
    np.save(tmp_path / "edge_index", np.array([[0, 0, 1]], dtype=np.uint32))
    np.save(tmp_path / "edge_source", np.array([0], dtype=np.uint16))
    np.save(tmp_path / "node_kind", np.array([0, 1], dtype=np.uint16))

    result = probe_tensor(db, tmp_path)
    assert result["passed"] == 1 and result["skipped"] == len(EXAMPLES) - 1
    assert result["probes"][0]["qualifiers"]["level"] == "example_annotation"
    assert [row["predicate"] for row in result["probes"][0]["origins"]] == list(sample.origins)
    np.save(tmp_path / "edge_index", np.array([[1, 0, 0]], dtype=np.uint32))
    with pytest.raises(ValueError, match="subject_id"):
        probe_tensor(db, tmp_path)
    np.save(tmp_path / "edge_index", np.array([[0, 0, 1]], dtype=np.uint32))
    with sqlite3.connect(db) as con:
        con.execute("DELETE FROM relation_origin WHERE source_relation_id='1'")
    with pytest.raises(ValueError, match="source assertions"):
        probe_tensor(db, tmp_path)
    manifest["generation"]["fingerprint"] = "other"
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="generation"):
        probe_tensor(db, tmp_path)
