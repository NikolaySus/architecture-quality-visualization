import hashlib
import json
import sqlite3

import numpy as np
import pytest

from research.language_resources.tensor_export import export_tensor
from research.language_resources.tensor_text import export_text_order


def _source(db, *, variant="full"):
    key = lambda name: hashlib.sha256(name.encode()).hexdigest()
    roots = ["empty", "sentence"] if variant != "empty" else []
    rows = [("one", "sentence", -2, 0, 1), ("two", "sentence", 4, 4, 6),
            ("three", "sentence", 4, 6, 9_000_000_000)] if variant not in ("empty", "roots_only") else []
    subjects = [root for _, root, *_ in rows]
    edges = [(key(f"rel{i}"), key(root), "text:contains", key(row[0]), "ud")
             for i, (root, row) in enumerate(zip(subjects, rows))]
    if variant == "wrong_root":
        first = edges[0]
        edges[0] = (first[0], key("empty"), *first[2:])
    elif variant == "missing":
        edges.pop()
    elif variant == "duplicate":
        edges.append((key("duplicate"), *edges[0][1:]))
    with sqlite3.connect(db) as con:
        con.executescript("""
          CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
          CREATE TABLE graph_entity(id TEXT PRIMARY KEY, source TEXT, kind TEXT);
          CREATE TABLE graph_relation(id TEXT PRIMARY KEY, subject_id TEXT,predicate TEXT,object_id TEXT,source TEXT);
          CREATE TABLE text_root(id TEXT PRIMARY KEY);
          CREATE TABLE text_token(id TEXT PRIMARY KEY,root_id TEXT,position INTEGER,start INTEGER,end INTEGER);
        """)
        con.executemany("INSERT INTO graph_entity VALUES(?, 'ud', 'sentence')", [(key(r),) for r in roots])
        con.executemany("INSERT INTO graph_entity VALUES(?, 'ud', 'token')", [(key(row[0]),) for row in rows])
        con.executemany("INSERT INTO graph_relation VALUES(?,?,?,?,?)", edges)
        con.executemany("INSERT INTO text_root VALUES(?)", [(key(r),) for r in roots])
        con.executemany("INSERT INTO text_token VALUES(?,?,?,?,?)", [(key(t), key(r), p, s, e)
                                                                       for t, r, p, s, e in rows])
        con.execute("INSERT INTO metadata VALUES('generation',?)", (json.dumps({
            "id": variant, "database": "source.sqlite", "signature": "sig", "fingerprints": {"graph": "fp"},
            "counts": {"entity": len(roots) + len(rows), "fact_relation": len(edges)}}),))
    return sorted(key(r) for r in roots), sorted([(key(t), key(r), p, s, e) for t, r, p, s, e in rows],
                                                  key=lambda x: (x[1], x[2], x[0]))


def test_ordered_text_csr_round_trip(tmp_path):
    database, topology, output = (tmp_path / name for name in ("graph.sqlite", "topology", "text"))
    roots, rows = _source(database)
    export_tensor(database, topology)
    manifest = export_text_order(database, topology, output)
    assert export_text_order(database, topology, output) == manifest
    assert manifest["round_trip"] == {"text_root": 2, "text_token": 3, "text:contains": 3}
    assert manifest["empty_roots"] == 1
    node_ids = [k.tobytes().hex() for k in np.load(topology / "node_ids.npy")]
    def field(name):
        return np.load(output / (name + ".npy"))
    assert [node_ids[r] for r in field("roots")] == roots
    unpacked = []
    for i, r in enumerate(field("roots")):
        begin, end = field("indptr")[i:i + 2]
        for j in range(begin, end):
            t = field("tokens")[j]
            unpacked.append((node_ids[t], node_ids[r], field("positions")[j], field("starts")[j], field("ends")[j]))
            assert tuple(np.load(topology / "edge_index.npy")[field("edge_rows")[j]]) == (r, 0, t)
    assert unpacked == rows
    assert field("ends").dtype.itemsize == 8
    with pytest.raises(ValueError, match="limit"):
        export_text_order(database, topology, output, max_bytes=database.stat().st_size +
                          sum(p.stat().st_size for p in topology.iterdir()))
    tokens = output / "tokens.npy"
    tokens.write_bytes(tokens.read_bytes()[:-1])
    with pytest.raises(ValueError, match="integrity"):
        export_text_order(database, topology, output)


@pytest.mark.parametrize("variant", ["missing", "duplicate", "wrong_root", "empty", "roots_only"])
def test_ordered_text_csr_partial_inputs(tmp_path, variant):
    database, topology, output = (tmp_path / name for name in ("graph.sqlite", "topology", "text"))
    _source(database, variant=variant)
    export_tensor(database, topology)
    if variant in ("empty", "roots_only"):
        manifest = export_text_order(database, topology, output)
        assert manifest["tokens"] == 0
        assert manifest["empty_roots"] == (2 if variant == "roots_only" else 0)
    else:
        with pytest.raises(ValueError, match="text:contains"):
            export_text_order(database, topology, output)
        assert not output.exists()
