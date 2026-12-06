import hashlib
import json
import sqlite3

import numpy as np
import pytest

from research.language_resources.tensor_export import export_tensor


def _graph(path, reverse=False, dangling=False, empty=False):
    letters = {x: hashlib.sha256(x.encode()).hexdigest() for x in "abcdef"}
    # Different physical order, sparse rowids, self-loop, parallel edges and a node with no edges.
    nodes = [(letters[x], kind) for x, kind in zip("abc", ("sentence", "token", "lexeme"))]
    edges = [(letters[key], letters[s], p, letters[o], src) for key, s, p, o, src in (
        ("d", "a", "text:contains", "b", "ud"), ("e", "a", "text:contains", "b", "amr"),
        ("f", "b", "lexical:test", "f" if dangling else "b", "ud"))]
    if empty:
        edges.clear()
        nodes.clear()
    with sqlite3.connect(path) as con:
        con.executescript("""
            CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT);
            CREATE TABLE graph_entity(id TEXT PRIMARY KEY, kind TEXT, source TEXT);
            CREATE TABLE graph_relation(id TEXT PRIMARY KEY, subject_id TEXT, predicate TEXT, object_id TEXT, source TEXT);
        """)
        con.execute("INSERT INTO metadata VALUES('generation',?)", (json.dumps({
            "id": "test", "database": "graph.sqlite", "signature": "signature",
            "fingerprints": {"graph": "fingerprint"}, "counts": {"entity": len(nodes), "fact_relation": len(edges)}
        }),))
        node_rows = reversed(nodes) if reverse else nodes
        edge_rows = reversed(edges) if reverse else edges
        multiplier = 100 if reverse else 1
        for rowid, (identifier, kind) in enumerate(node_rows, 1):
            con.execute("INSERT INTO graph_entity VALUES(?,?,NULL)", (identifier, kind))
            con.execute("UPDATE graph_entity SET rowid=? WHERE id=?", (multiplier * rowid, identifier))
        for rowid, row in enumerate(edge_rows, 1):
            con.execute("INSERT INTO graph_relation(rowid,id,subject_id,predicate,object_id,source) VALUES(?,?,?,?,?,?)",
                        (multiplier * rowid, *row))
    return nodes, edges


def test_tensor_round_trip_and_deterministic_order(tmp_path):
    packages = []
    for number in range(2):
        db, package = tmp_path / f"db{number}.sqlite", tmp_path / f"export{number}"
        nodes, edges = _graph(db, reverse=bool(number))
        original = db.read_bytes()
        manifest = export_tensor(db, package)
        assert export_tensor(db, package) == manifest
        assert db.read_bytes() == original
        ids = lambda name: [item.tobytes().hex() for item in np.load(package / (name + ".npy"))]
        node_ids, edge_ids = ids("node_ids"), ids("edge_ids")
        kinds = np.load(package / "node_kind.npy")
        coords = np.load(package / "edge_index.npy")
        sources = np.load(package / "edge_source.npy")
        d = manifest["dictionaries"]
        assert [(identifier, d["node_kind"][k]) for identifier, k in zip(node_ids, kinds)] == sorted(nodes)
        assert [(edge_ids[i], node_ids[s], d["predicate"][p], node_ids[o], d["edge_source"][sources[i]])
                for i, (s, p, o) in enumerate(coords)] == sorted(edges)
        packages.append({p.name: p.read_bytes() for p in package.iterdir()})
    assert packages[0] == packages[1]


def test_tensor_refuses_partial_corrupt_or_oversized_package(tmp_path):
    db, dest = tmp_path / "generation.sqlite", tmp_path / "export"
    _graph(db, dangling=True)
    with pytest.raises(ValueError, match="Unknown graph identifier"):
        export_tensor(db, dest)
    assert not dest.exists()
    db = tmp_path / "complete.sqlite"
    _graph(db)
    with pytest.raises(ValueError, match="limit"):
        export_tensor(db, dest, max_bytes=db.stat().st_size)
    assert not dest.exists()
    export_tensor(db, dest)
    with pytest.raises(ValueError, match="limit"):
        export_tensor(db, dest, max_bytes=db.stat().st_size)
    manifest_path = dest / "manifest.json"
    good = manifest_path.read_bytes()
    changed = json.loads(good)
    changed["dictionaries"]["edge_source"].reverse()
    manifest_path.write_text(json.dumps(changed), encoding="utf-8")
    with pytest.raises(ValueError, match="dictionary"):
        export_tensor(db, dest)
    manifest_path.write_bytes(good)
    damaged = dest / "edge_source.npy"
    data = damaged.read_bytes()
    damaged.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
    with pytest.raises(ValueError, match="integrity"):
        export_tensor(db, dest)


def test_empty_tensor(tmp_path):
    db, dest = tmp_path / "empty.sqlite", tmp_path / "export"
    _graph(db, empty=True)
    manifest = export_tensor(db, dest)
    assert manifest["round_trip"] == {"node_rows": 0, "edge_rows": 0}
    assert np.load(dest / "edge_index.npy").shape == (0, 3)
