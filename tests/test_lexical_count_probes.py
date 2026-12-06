"""Cross-check sparse profile counts against indexed SQL, including repeated assertions."""

import json
import sqlite3

import numpy as np
import pytest

from research.language_resources.lexeme_profiles import _compare, lexical_profiles
from research.language_resources.lexical_count_probes import probe_lexical_counts
from research.language_resources.tensor_export import export_tensor
from research.language_resources.warehouse import stable_id


def test_ud_only_export_counts_multiple_dependencies_but_excludes_conflicting_tokens(tmp_path):
    db, topology, output = tmp_path / "db.sqlite", tmp_path / "tensor", tmp_path / "profile.npz"
    labels = ["врач", "кошка", "читать"]
    lemmas = [stable_id(None, "lexicon:ru", "lexeme", label) for label in labels]
    a, b, c = (stable_id("token", n) for n in range(3))
    entities = [(identifier, "lexeme", None) for identifier in lemmas]
    entities += [(identifier, "token", "ud") for identifier in (a, b, c)]
    links = [(a, lemmas[0]), (a, lemmas[0]), (b, lemmas[2]), (c, lemmas[0]), (c, lemmas[1])]
    edges = [(s, "lexical:lemma_match", o) for s, o in links]
    edges += [(b, "ud:nsubj", a), (b, "ud:nsubj", a), (a, "ud:nsubj", c), (b, "ud:obj", c)]
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE graph_entity(id TEXT PRIMARY KEY, kind, source);
            CREATE TABLE graph_relation(id TEXT PRIMARY KEY, subject_id, predicate, object_id, source);
            CREATE INDEX graph_subject ON graph_relation(subject_id,predicate);
            CREATE INDEX graph_object ON graph_relation(object_id,predicate);
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value);
        """)
        con.executemany("INSERT INTO graph_entity VALUES(?,?,?)", entities)
        con.executemany("INSERT INTO graph_relation VALUES(?,?,?,?,'ud')",
                        [(stable_id("edge", i), *e) for i, e in enumerate(edges)])
        metadata = {"id": "fixture", "database": db.name, "signature": "fixture",
                    "fingerprints": {"graph": "fixture"},
                    "counts": {"entity": len(entities), "fact_relation": len(edges)}}
        con.execute("INSERT INTO metadata VALUES('generation',?)", (json.dumps(metadata),))
    export_tensor(db, topology)
    stats = lexical_profiles(topology, output)
    assert stats["status"] == "ok" and stats["control_comparison"]["status"] == "unavailable"
    checked = probe_lexical_counts(db, output)
    assert [p["tensor_count"] for p in checked["probes"]] == [2, 1, 0]
    assert checked["passed"] == 3
    with sqlite3.connect(db) as con:
        con.execute("INSERT INTO graph_relation VALUES(?,?,?,?,'ud')", (stable_id("new"), b, "ud:nsubj", a))
    with pytest.raises(ValueError, match="tensor=2, SQL=3"):
        probe_lexical_counts(db, output)


def test_controls_can_match_across_opposite_directions_without_overflow():
    # A direction-dependent control bucket would discard this comparison.
    n = 2**32 - 1
    counts = np.array([[n, 1], [n, 1], [1, n]], dtype="uint32")
    result = _compare(counts, {1: {0, 1}, 2: {2}})
    assert result["controls"] == 1
    assert result["directed"]["wins"] == 1 and result["direction_pooled"]["ties"] == 1
    assert result["direction_pooled"]["shared_synset_mean_affinity"] == pytest.approx(1)
