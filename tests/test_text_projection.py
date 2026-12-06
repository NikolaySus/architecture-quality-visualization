"""Verify the public text graph and the replayable native annotation layer."""

import json

from streamlit.testing.v1 import AppTest
import pytest

from test_language_resources import make_sources, write
from research.language_resources import pipeline, queries
from research.language_resources.connectivity import components
from research.language_resources.storage import MODULE, Workspace, atomic_json
from research.language_resources.warehouse import rebuild


def test_rebuild_merges_context_windows_and_preserves_token_groups(tmp_path, monkeypatch):
    sources = make_sources(tmp_path / "inputs")
    sentences = [
        ("Что?", ["Что", "?"]),
        ("Норильск", ["Норильск"]),
        ("июле-августе", ["июле", "-", "августе"]),
        ("3,5", ["3,5"]),
        ("Птицы птицы.", ["Птицы", "птицы", "."]),
        ("Конец.", ["Конец", "."]),
    ]
    blocks = []
    for position, (label, forms) in enumerate(sentences, 1):
        lines = [f"# sent_id = 2007Doc.xml_{position}", f"# text = {label}"]
        for i, form in enumerate(forms, 1):
            lines.append(f"{i}\t{form}\t{form.casefold()}\tNOUN\t_\t_\t"
                         + ("0\troot\t0:root" if i == 1 else "1\tdep\t1:dep") + "\t_")
        if position == 4:
            lines.append("1.1\t_\t_\t_\t_\t_\t_\t_\t1:dep\t_")
        blocks.append("\n".join(lines))
        fragment = "Норильск" if position == 2 else "птицы" if position == 5 else None
        cluster = "" if fragment is None else (
            f'<g class="cluster"><title>cluster1</title><text>{fragment}</text></g>')
        write(sources["semontocor"] / "2007" / f"doc_{position}.svg",
              '<svg xmlns="http://www.w3.org/2000/svg"><g class="graph">'
              f'<text>{label}</text>{cluster}</g></svg>')
    write(sources["ud"] / "ru_syntagrus-ud-test.conllu", "\n\n".join(blocks) + "\n\n")
    write(sources["framebank"] / "framebank_anno_ex_items.txt",
          "ConstrIndex\tExIndex\tItemExIndex\tRole\tWordDep\n"
          "1\t10\t101\tAgent\tязык\n1\t11\t102\tAgent\tязык\n")
    workspace = Workspace(tmp_path / "work")
    for name, source in sources.items():
        pipeline.import_local(workspace, name, source, complete=True)

    generation = rebuild(workspace)
    diagnostic = generation["diagnostics"]["text_projection"]
    assert diagnostic["sentence_pairs"] == 6 and diagnostic["boundary_pairs"] == 2
    assert diagnostic["source_counts"]["framebank"]["examples_without_text"] == 1
    database = workspace.database()
    with queries.connect(database) as connection:
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        assert connection.execute("SELECT count(*) FROM graph_entity WHERE kind='document'").fetchone()[0] == 0
        assert connection.execute("SELECT count(*) FROM graph_entity WHERE kind='sentence' AND source IS NULL").fetchone()[0] == 6
        assert connection.execute("SELECT count(*) FROM graph_entity WHERE kind='text' AND source='ruwordnet'").fetchone()[0] == 4
        assert connection.execute("SELECT count(*) FROM graph_entity WHERE kind='text' AND source='framebank'").fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM graph_entity WHERE kind='sentence' AND source='amr'").fetchone()[0] == 2
        assert connection.execute("SELECT count(*) FROM graph_relation WHERE predicate='framebank:example_text'").fetchone()[0] == 1
        assert not connection.execute("""SELECT 1 FROM graph_relation WHERE predicate IN
            ('semontocor:surface_fragment','amr:surface_fragment','text:contains_word','text:contains_fragment')
        """).fetchone()

        def original(local_id):
            return connection.execute("SELECT id FROM entity WHERE local_id=?", (local_id,)).fetchone()[0]

        common = original("2007Doc.xml_2")
        norilsk = original("2007Doc.xml_2/1")
        old_fragment = original("2007/doc_2.svg#cluster1")
        targets = [tuple(row) for row in connection.execute("""
           SELECT e.kind,u.active_id FROM text_unit u JOIN entity e ON e.id=u.unit_id WHERE u.active_id=?
           ORDER BY e.kind
        """, (norilsk,))]
        assert targets == [("surface_fragment", norilsk), ("token", norilsk), ("word_occurrence", norilsk)]
        july = original("2007/doc_3.svg/word/0:12")
        number = original("2007Doc.xml_4/1")
        empty = original("2007Doc.xml_4/1.1")
        assert [tuple(r) for r in connection.execute("""
          SELECT status,start,end FROM text_unit WHERE unit_id=?
        """, (empty,))] == [("empty", None, None)]
        assert connection.execute("""
          SELECT status FROM text_unit WHERE unit_id=?
        """, (original("2007/doc_5.svg#cluster1"),)).fetchone()[0] == "unresolved"
        assert not connection.execute("""
          SELECT 1 FROM graph_relation WHERE predicate='ud:root' AND subject_id=?
        """, (original("2007Doc.xml_4"),)).fetchone()
        assert connection.execute("""
          SELECT count(*) FROM original_fact_relation WHERE object_id=? AND predicate='ud:root'
        """, (number,)).fetchone()[0] == 1
        annotation = connection.execute("""
          SELECT f.subject_id,n.subject_id,n.predicate
          FROM graph_relation f JOIN fact_relation n ON n.id=f.native_id
          WHERE f.predicate='lexical:annotated_lemma' AND n.subject_id=?
        """, (number,)).fetchone()
        assert tuple(annotation) == (original("2007Doc.xml_4"), number, "lexical:lemma_match")
        assert connection.execute("""
          SELECT count(*) FROM graph_relation f JOIN graph_entity e ON e.id=f.subject_id
          WHERE f.predicate='core:agent' AND f.source='framebank' AND e.kind='example'
        """).fetchone()[0] == 2

    assert queries.entity_card(database, old_fragment)["id"] == norilsk
    assert queries.search(database, "2007/doc_2.svg")[0][0]["id"] == common
    for source in ("semontocor", "ud"):
        assert common in {row["id"] for row in queries.search(database, "Норильск", source, "sentence")[0]}
    assert [row["label"] for row in queries.entity_card(database, july)["text_tokens"]] == ["июле", "-", "августе"]
    number_card = queries.entity_card(database, number)
    assert [row["label"] for row in number_card["text_tokens"]] == ["3", ",", "5"]
    assert any(row["predicate"] == "ud:root" and row["object_id"] == number for row in number_card["group_relations"])
    assert queries.entity_card(database, empty)["text_tokens"] == []
    graph = queries.neighborhood(database, common, relation_family="Текстовое включение")
    assert {edge["predicate"] for edge in graph["edges"]} == {"text:contains"}
    assert len(graph["nodes"]) == 2
    monkeypatch.setenv("LANGUAGE_RESOURCES_HOME", str(workspace.root))
    app = AppTest.from_file(str(MODULE / "app.py"), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Карточка объекта").run()
    app.text_input[0].set_value(number).run()
    assert {x.label for x in app.expander} >= {"Текст и исходные слои"}
    assert not app.exception
    report = components(workspace, details=True)
    assert report["with_text_groups"]["components"] <= report["components"]
    assert rebuild(workspace, force=True)["fingerprints"] == generation["fingerprints"]


def test_corpus_document_marker_variants_reset_the_recorded_position(tmp_path):
    sources = make_sources(tmp_path / "inputs")
    lines = [
        ("", "before"),
        ("# newdoc_id = taiga\n", "taiga-1"),
        ("", "taiga-2"),
        ("# newdoc = poem\n", "poem-1"),
        ("# newdoc\n", "anonymous-1"),
        ("# newdoc id = standard\n", "standard-1"),
    ]
    write(sources["ud"] / "ru_syntagrus-ud-test.conllu", "".join(
        f"{marker}# sent_id = {sent_id}\n# text = Слово\n1\tСлово\tслово\tNOUN\t_\t_\t0\troot\t_\t_\n\n"
        for marker, sent_id in lines))
    workspace = Workspace(tmp_path / "work")
    pipeline.import_local(workspace, "ud", sources["ud"], complete=True)
    rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        metadata = {row[0]: tuple(row)[1:] for row in connection.execute("""
            SELECT e.local_id,u.document,u.document_position
            FROM text_unit u JOIN entity e ON e.id=u.unit_id WHERE u.status='root'
        """)}
        order = [tuple(row) for row in connection.execute("""
            SELECT a.local_id,f.predicate,b.local_id FROM graph_relation f
            JOIN graph_entity a ON a.id=f.subject_id JOIN graph_entity b ON b.id=f.object_id
            WHERE f.predicate IN ('text:next_sentence','corpus:next_record')
            ORDER BY json_extract(f.attributes,'$.positions[0]')
        """)]
    assert metadata == {
        "before": (None, None),
        "taiga-1": ("taiga", 1),
        "taiga-2": ("taiga", 2),
        "poem-1": ("poem", 1),
        "anonymous-1": ("ru_syntagrus-ud-test:newdoc:5", 1),
        "standard-1": ("standard", 1),
    }
    assert order == [
        ("before", "corpus:next_record", "taiga-1"),
        ("taiga-1", "text:next_sentence", "taiga-2"),
        ("taiga-2", "corpus:next_record", "poem-1"),
        ("poem-1", "corpus:next_record", "anonymous-1"),
        ("anonymous-1", "corpus:next_record", "standard-1"),
    ]


def test_disconnected_rebuild_keeps_the_previous_generation(tmp_path):
    sources = make_sources(tmp_path / "inputs")
    workspace = Workspace(tmp_path / "work")
    for name, source in sources.items():
        pipeline.import_local(workspace, name, source, complete=True)
    current = rebuild(workspace)
    assert components(workspace)["components"] > 1
    current["diagnostics"]["text_connectivity"] = {"components": 1}
    atomic_json(workspace.root / "current.json", current)
    with pytest.raises(ValueError, match="Expected one active component"):
        rebuild(workspace, force=True)
    assert workspace.generation()["id"] == current["id"]
    assert workspace.database().is_file()
    assert len(list((workspace.root / "warehouse").glob("*.sqlite"))) == 1
