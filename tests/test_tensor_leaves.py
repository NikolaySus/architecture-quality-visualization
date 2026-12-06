import json
import sqlite3

import numpy as np
import pytest

from research.language_resources.tensor_export import export_tensor
from research.language_resources.tensor_leaves import LeafView, prepare_leaf_view


def test_typed_leaf_roundtrip_preserves_negation_multiplicity_and_scope(tmp_path):
    # Stable order makes the integer references below directly readable.
    def identifier(i):
        return f"{i:064x}"

    db = tmp_path / "graph.sqlite"
    nodes = [
        ("semantic_node", "amr"), ("literal", "amr"), ("literal", "amr"),
        ("external_sense", "ruwordnet"), ("external_synset", "ruwordnet"),
        ("literal", "amr"), ("literal", "amr"), ("literal", "amr"), ("literal", "amr"),
        ("literal", "amr"), ("literal", "other"), ("external_sense", "ruwordnet"),
        ("sentence", None), ("token", None), ("token", "ud"), ("token", "ud"), ("token", "ud"),
        ("text", "ruwordnet"), ("token", "ruwordnet"), ("token", "ud"), ("token", "ud"),
    ]
    edges = [
        (0, "amr:polarity", 1, "amr"), (0, "amr:polarity", 2, "amr"),
        (3, "ruwordnet:sense_of", 4, "ruwordnet"),
        (5, "x", 5, "amr"), (6, "x", 7, "amr"),
        (0, "amr:value", 8, "amr"), (0, "amr:value", 8, "amr"),
        (0, "amr:value", 9, "other"), (0, "amr:value", 10, "amr"),
        (11, "other-predicate", 4, "ruwordnet"),
        (12, "text:contains", 13, "ud"),
        (12, "text:contains", 14, "ud"), (14, "lexical:lemma_match", 0, "ud"),
        (15, "text:contains", 15, "ud"), (0, "text:contains", 16, "amr"),
        (17, "text:contains", 18, "ruwordnet"), (12, "text:contains", 19, "ud"),
        (12, "text:other", 20, "ud"),
    ]
    with sqlite3.connect(db) as con:
        con.executescript("""
            CREATE TABLE graph_entity(id TEXT PRIMARY KEY,kind,source,label,attributes);
            CREATE TABLE graph_relation(id TEXT PRIMARY KEY,subject_id,predicate,object_id,source,file,record);
            CREATE TABLE metadata(key TEXT PRIMARY KEY,value);
            CREATE TABLE text_token(id TEXT PRIMARY KEY,root_id,position,start,end);
            CREATE TABLE text_member(unit_id,token_id,position);
        """)
        con.executemany("INSERT INTO graph_entity VALUES(?,?,?,?,?)", [
            (identifier(i), kind, source, "-" if i in (1, 2) else str(i), "{}")
            for i, (kind, source) in enumerate(nodes)])
        con.executemany("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?)", [
            (identifier(i+100), identifier(s), p, identifier(o), src, "records", str(i))
            for i, (s, p, o, src) in enumerate(edges)])
        con.executemany("INSERT INTO text_token VALUES(?,?,?,?,?)", [
            (identifier(i), identifier(root), pos, start, end) for i, root, pos, start, end in (
                (13, 12, 0, 2, 5), (14, 12, 1, 6, 10), (18, 17, 0, 0, 8), (19, 17, 1, 9, 10))])
        con.executemany("INSERT INTO text_member VALUES(?,?,?)", [
            ("group", identifier(13), 0), ("group", identifier(14), 1)])
        generation = {"database": db.name, "id": "test", "signature": "sig",
                      "fingerprints": {"graph": "hash"},
                      "counts": {"entity": len(nodes), "fact_relation": len(edges)}}
        con.execute("INSERT INTO metadata VALUES('generation',?)", (json.dumps(generation),))
    topology, output = tmp_path / "topology", tmp_path / "properties.npz"
    export_tensor(db, topology)
    stats = prepare_leaf_view(topology, output, database=db)
    original = output.read_bytes()
    assert prepare_leaf_view(topology, output, database=db) == stats and output.read_bytes() == original
    assert (stats["nodes_after"], stats["edges_after"]) == (len(nodes)-5, len(edges)-5)
    assert stats["by_kind"]["token"] == {"candidates": 7, "folded": 2}
    view = LeafView(topology, output)
    records = view.property_records(0, database=db)
    assert [(r["node_record"]["label"], r["edge_record"]["record"], r["leaf_is_subject"])
            for r in records] == [("-", "0", False), ("-", "1", False)]
    assert view.properties(4)[0]["leaf_is_subject"]
    assert [(r["leaf"], r["position"], r["start"], r["end"]) for r in view.properties(12)] == [(13, 0, 2, 5)]
    assert view.properties(17)[0]["leaf"] == 18
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT token_id FROM text_member ORDER BY position").fetchall() == [
            (identifier(13),), (identifier(14),)]
    for axis, total, folded in (("node", len(nodes), view.leaf), ("edge", len(edges), view.edge)):
        residual = np.concatenate([ids for ids, _ in view.retained_blocks(axis=axis, batch=2)])
        assert np.array_equal(np.sort(np.concatenate((residual, folded))), np.arange(total))
    for i, s, p, o in [(i, *edge[:3]) for i, edge in enumerate(edges[:3])]:
        owner = o if i == 2 else s
        ref = next(r for r in view.properties(owner) if r["edge"] == i)
        restored = (ref["leaf"], ref["predicate"], owner) if ref["leaf_is_subject"] else (owner, ref["predicate"], ref["leaf"])
        assert restored == (s, p, o)
        assert ref["edge_id"] == identifier(i+100)
    with sqlite3.connect(db) as con:
        generation["fingerprints"]["graph"] = "different"
        con.execute("UPDATE metadata SET value=?", (json.dumps(generation),))
    with pytest.raises(ValueError, match="different generations"):
        prepare_leaf_view(topology, output, database=db)
    assert output.read_bytes() == original
