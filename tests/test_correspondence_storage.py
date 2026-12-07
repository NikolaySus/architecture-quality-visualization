import json
from pathlib import Path
import sqlite3

import numpy as np
import pytest

from research.language_resources import context_correspondence, sentence_correspondence
from research.language_resources.correspondences import (
    PREDICATES, RULES, correspondence_conflicts, correspondence_coordinates,
    correspondence_issue, correspondence_neighbors, correspondence_path, implementation_signature, prepare_correspondences,
)
from research.language_resources.queries import connect
from research.language_resources.storage import digest_file
from research.language_resources.tensor_export import export_tensor
from test_language_resources import built


def test_same_generation_replay_and_failure_preserve_published_layer(built, monkeypatch):
    workspace, _, _, generation = built
    db = workspace.database()
    pointer = workspace.root / "current.json"
    original = (digest_file(db), digest_file(pointer), set(db.parent.iterdir()))
    with connect(db) as conn:
        left, right = [row[0] for row in conn.execute("SELECT id FROM graph_entity WHERE kind='sentence' LIMIT 2")]
        word, target = [conn.execute("SELECT id FROM graph_entity WHERE kind=? LIMIT 1", (kind,)).fetchone()[0]
                        for kind in ("token", "lexeme")]

    def sentences(conn, emit):
        emit(PREDICATES[0], left, right, {"rule": RULES[0], "native_records": [left, right]})
        return {"emitted": 1}

    def context(conn, pairs, emit):
        assert pairs == {left: right}
        emit(PREDICATES[2], word, target, {"rule": RULES[2], "ud_root": right, "existing_shared_root": True})
        return {"conflicts": []}

    monkeypatch.setattr(sentence_correspondence, "discover_sentences", sentences)
    monkeypatch.setattr(context_correspondence, "discover_context", context)
    assert correspondence_neighbors(db, left)["total"] == 0
    first = prepare_correspondences(workspace)
    artifact = correspondence_path(db)
    checksum = digest_file(artifact)
    assert correspondence_neighbors(db, left)["neighbors"][0]["neighbor_id"] == right
    assert correspondence_neighbors(db, right, direction="in", limit=0) == {"total": 1, "neighbors": []}
    assert not correspondence_conflicts(db, word)

    # Build a primary tensor after the layer. Both paths to the dense axes agree.
    topology = workspace.root / "tensor" / generation["id"]
    manifest = export_tensor(db, topology)
    ref = correspondence_coordinates(db)
    nodes = np.load(topology / "node_ids.npy", allow_pickle=False)
    triples = {(bytes(nodes[s]).hex(), ref["predicates"][int(p)], bytes(nodes[o]).hex())
               for s, p, o in ref["edge_index"]}
    assert triples == {(left, PREDICATES[0], right), (word, PREDICATES[2], target)}
    assert min(ref["predicates"]) == len(manifest["dictionaries"]["predicate"])
    assert prepare_correspondences(workspace)["sha256"] == first["sha256"]
    assert digest_file(artifact) == checksum

    def invalid(conn, pairs, emit):
        emit(PREDICATES[2], word, left, {"rule": RULES[2], "existing_shared_root": True})
        return {"conflicts": []}

    monkeypatch.setattr(context_correspondence, "discover_context", invalid)
    with pytest.raises(ValueError, match="kind"):
        prepare_correspondences(workspace)
    assert digest_file(artifact) == checksum
    assert original == (digest_file(db), digest_file(pointer), set(db.parent.iterdir()))
    assert json.loads(Path(first["report"]).read_text(encoding="utf-8"))["sha256"] == first["sha256"]
    with sqlite3.connect(artifact) as conn:
        conn.execute("UPDATE metadata SET value='previous rules' WHERE key='implementation'")
    assert correspondence_issue(db) and correspondence_neighbors(db, left)["total"] == 0
    with sqlite3.connect(artifact) as conn:
        conn.execute("UPDATE metadata SET value=? WHERE key='implementation'", (implementation_signature(),))
        conn.execute("UPDATE metadata SET value='{}' WHERE key='generation'")
    assert correspondence_neighbors(db, left)["total"] == 0
    assert correspondence_coordinates(db)["edge_index"].shape == (0, 3)
