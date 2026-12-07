"""Read an independently published correspondence layer through the ordinary graph entry points."""

from contextlib import closing
import json
import sqlite3

import pytest
from streamlit.testing.v1 import AppTest

from research.language_resources import correspondences, queries
from research.language_resources.storage import MODULE
from research.language_resources.tensor_export import _generation_key, export_tensor
from research.language_resources.tensor_paths import prepare_path_index, typed_neighbors
from research.language_resources.warehouse import stable_id
from test_language_resources import built


@pytest.fixture
def navigable(built):
    workspace, _, _, generation = built
    database = workspace.database()
    with queries.connect(database) as db:
        nodes = db.execute("SELECT id,kind,label FROM graph_entity ORDER BY id").fetchall()
        base_predicates = db.execute("SELECT count(DISTINCT predicate) FROM graph_relation").fetchone()[0]
    layer = correspondences.correspondence_path(database)
    layer.parent.mkdir()
    tokens = [i for i, row in enumerate(nodes) if row["kind"] == "token"][:2]
    lemma = next(i for i, row in enumerate(nodes) if row["kind"] == "lexeme")
    s, u = (nodes[i]["id"] for i in tokens)
    with closing(sqlite3.connect(layer)) as con:
        con.executescript(correspondences.SCHEMA)
        con.executemany("INSERT INTO node VALUES(?,?,?,?)", [(i, *nodes[i]) for i in [*tokens, lemma]])
        con.executemany("INSERT INTO predicate VALUES(?,?,?)", [
            (base_predicates + i, p, r) for i, (p, r) in enumerate(zip(correspondences.PREDICATES, correspondences.RULES))])
        con.execute("INSERT INTO edge VALUES(?,?,?,?,?)",
                    (stable_id("pair"), tokens[0], base_predicates + 1, tokens[1], '{"record":"token pair"}'))
        con.execute("INSERT INTO conflict VALUES(?,?,?)",
                    (s, u, json.dumps({"surface": "Обидно", "manual_lemmas": ["обидно"],
                                       "published_ud_lemma": "обидный"})))
        con.executemany("INSERT INTO metadata VALUES(?,?)", [
            ("format", correspondences.FORMAT), ("generation", json.dumps(_generation_key(generation))),
            ("implementation", correspondences.implementation_signature()),
            ("sha256", correspondences._logical_digest(con))])
        con.commit()
    return workspace, database, s, u


def test_cards_graph_and_gui_include_labeled_correspondences(navigable, monkeypatch):
    workspace, database, soc, ud = navigable
    for root, other in ((soc, ud), (ud, soc)):
        card = queries.entity_card(database, root, limit=1)
        assert card["correspondence_total"] == 1 and card["correspondence_conflicts"][0]["published_ud_lemma"] == "обидный"
        assert len(card["relations"]) + len(card["correspondences"]) <= 1
        edge, = card["correspondences"]
        assert (edge["layer"], edge["neighbor_id"], edge["source"]) == ("correspondence", other, "alignment")
        graph = queries.neighborhood(database, root, relation_family=queries.CORRESPONDENCE_FAMILY)
        assert {node["id"] for node in graph["nodes"]} == {soc, ud}
        assert [(e["subject_id"], e["object_id"], e["evidence"]) for e in graph["edges"]] == [
            (soc, ud, {"record": "token pair"})]
        assert graph["conflicts"] == card["correspondence_conflicts"]
    graph = queries.neighborhood(database, soc, limit=1, relation_family=queries.CORRESPONDENCE_FAMILY)
    assert graph["truncated"] and not graph["edges"]
    all_edges = queries.neighborhood(database, soc)["edges"]
    assert any(e.get("layer") == "correspondence" for e in all_edges)
    assert any(e.get("layer") != "correspondence" for e in all_edges)
    monkeypatch.setenv("LANGUAGE_RESOURCES_HOME", str(workspace.root))
    app = AppTest.from_file(str(MODULE / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Карточка объекта").run()
    app.text_input[0].set_value(soc).run()
    assert not app.exception and any("Ручной выбор" in message.value for message in app.warning)
    assert any("Производные межисточниковые соответствия" in text.value for text in app.markdown)
    app.sidebar.radio[0].set_value("Граф").run()
    app.selectbox[0].set_value(queries.CORRESPONDENCE_FAMILY).run()
    assert not app.exception and any("Узлов 2 · связей 1" in cap.value for cap in app.caption)


def test_tensor_routes_base_overlay_conflict_and_standalone(navigable):
    workspace, database, soc, ud = navigable
    topology = workspace.root / "tensor" / workspace.generation()["id"]
    paths = topology.with_name(topology.name + "-paths")
    export_tensor(database, topology)
    prepare_path_index(topology, paths)
    predicate = correspondences.PREDICATES[1]
    out = typed_neighbors(topology, paths, soc, predicate)
    back = typed_neighbors(topology, paths, ud, predicate, "in", database=database)
    assert out["neighbors"][0]["edge_id"] == back["neighbors"][0]["edge_id"] == stable_id("pair")
    assert out["neighbors"][0]["node_id"] == ud and back["neighbors"][0]["node_id"] == soc
    assert out["neighbors"][0]["evidence"] == {"record": "token pair"} and out["total"] == 1
    assert out["layer"] == "correspondence" and out["conflicts"]
    limited = typed_neighbors(topology, paths, soc, predicate, limit=0)
    assert limited["total"] == 1 and limited["truncated"] and limited["conflicts"]
    assert typed_neighbors(topology, paths, soc, "text:contains", "in")["conflicts"]
    layer = correspondences.correspondence_path(database)
    absent = layer.with_suffix(".offline")
    layer.rename(absent)
    assert typed_neighbors(topology, paths, soc, predicate)["total"] == 0
    assert "conflicts" not in typed_neighbors(topology, paths, soc, "text:contains", "in")


def test_damaged_layer_preserves_base_queries_and_displays_issue(navigable, monkeypatch):
    workspace, database, soc, _ = navigable
    layer = correspondences.correspondence_path(database)
    assert correspondences.correspondence_issue(database) is None
    topology = workspace.root / "tensor" / workspace.generation()["id"]
    paths = topology.with_name(topology.name + "-paths")
    export_tensor(database, topology)
    prepare_path_index(topology, paths)
    original = typed_neighbors(topology, paths, soc, "text:contains", "in")["neighbors"]
    assert original
    layer.write_bytes(b"damaged SQLite page")
    assert correspondences.correspondence_issue(database)
    card = queries.entity_card(database, soc)
    assert card["relations"] and not card["correspondences"]
    graph = queries.neighborhood(database, soc)
    assert graph["edges"] and all(e.get("layer") != "correspondence" for e in graph["edges"])
    assert typed_neighbors(topology, paths, soc, "text:contains", "in")["neighbors"] == original
    monkeypatch.setenv("LANGUAGE_RESOURCES_HOME", str(workspace.root))
    app = AppTest.from_file(str(MODULE / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Карточка объекта").run()
    app.text_input[0].set_value(soc).run()
    assert not app.exception and any("Слой соответствий недоступен" in w.value for w in app.warning)
