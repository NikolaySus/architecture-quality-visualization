"""Semantic replacements preserve original assertions, context and repeatability."""

import json
import sqlite3

import pytest

pytest.importorskip("conllu")
pytest.importorskip("penman")

from test_language_resources import make_sources, write
from research.language_resources import normalization, pipeline, queries
from research.language_resources.storage import CATALOG, Workspace, inventory, json_text
from research.language_resources.warehouse import input_signature, rebuild, stable_id


@pytest.mark.parametrize("label,operator,roles", [
    (" АГЕНС ", "role", ["Agent"]),
    ("Agent", "role", ["Agent"]),
    ("время", "role", ["Time"]),
    ("агенс / каузатор", "any_of", ["Agent", "Causer"]),
    ("агенс - субъект ментального состояния", "all_of", ["Agent", "Cognizer"]),
])
def test_role_labels_and_logical_expressions(label, operator, roles):
    parsed = normalization.parse_role(label, normalization.load_rules())
    assert parsed == {"status": "mapped", "operator": operator, "roles": roles}


@pytest.mark.parametrize("label,status", [
    ("NULL", "missing"), ("- ", "missing"), ("неизвестная роль", "unknown_label"),
    ("агенс / неизвестная роль - инструмент", "unknown_label"),
])
def test_role_labels_requiring_review(label, status):
    assert normalization.parse_role(label, normalization.load_rules()) == {"status": status}


def semantic_sources(root):
    sources = make_sources(root)
    write(sources["semontocor"] / "example.svg", """<svg xmlns="http://www.w3.org/2000/svg">
      <g class="graph"><text>Они видят язык.</text>
        <g class="node"><title>event</title><text>Seeing #1</text></g>
        <g class="node"><title>agent</title><text>Human #2</text></g>
        <g class="node"><title>place</title><text>City #3</text></g>
        <g class="edge" id="a"><title>event-&gt;agent</title><text>hasAgent</text></g>
        <g class="edge" id="b"><title>agent-&gt;event</title><text>isAgentOf</text></g>
        <g class="edge" id="c"><title>event-&gt;place</title><text>hasLocation</text></g>
        <g class="edge" id="d"><title>place-&gt;event</title><text>isLocationOf</text></g>
        <g class="edge" id="e"><title>event-&gt;place</title><text>hasObject</text></g>
        <g class="edge" id="f"><title>event-&gt;place</title><text>from</text></g>
      </g></svg>""")
    roles = ["агенс", "АГЕНС ", "агенс / каузатор", "агенс - субъект ментального состояния",
             "NULL", "тема", "время", "неизвестная роль", "агенс / каузатор - инструмент"]
    write(sources["framebank"] / "framebank_dict_cx_items.txt",
          "ConstrIndex\tPlace\tRole\tSemClass\n" +
          "".join(f"1\t{position}\t{role}\t\n" for position, role in enumerate(roles, 1)))
    write(sources["framebank"] / "framebank_anno_ex_items.txt",
          "ConstrIndex\tExIndex\tItemExIndex\tRole\tWordDep\n1\t10\t101\tместо\tязык\n")
    path = sources["amr"] / "massive_amr.jsonl"
    row = json.loads(path.read_text(encoding="utf-8"))
    row["raw_amr"] = "(s / see-01 :ARG0 (b / boy) :ARG1 (u / amr-unknown) :location (c / city))"
    write(path, json.dumps(row, ensure_ascii=False) + "\n")
    return sources


@pytest.mark.parametrize("projection", ["role_assignment_and_slot_edges", "role_assignment_only"])
def test_semantic_replacements_and_provenance(tmp_path, monkeypatch, projection):
    sources = semantic_sources(tmp_path / "inputs")
    workspace = Workspace(tmp_path / "work")
    for source, directory in sources.items():
        pipeline.import_local(workspace, source, directory, complete=True)
    before = {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG}
    rules = normalization.load_rules()
    rules["framebank_projection"] = projection
    monkeypatch.setattr(normalization, "load_rules", lambda: rules)
    first = rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        semantic = connection.execute("""
          SELECT f.*,s.label AS subject_label,o.label AS object_label FROM fact_relation f
          JOIN entity s ON s.id=f.subject_id JOIN entity o ON o.id=f.object_id
          WHERE f.source='semontocor' AND f.predicate='core:agent' ORDER BY f.id
        """).fetchall()
        assert len(semantic) == 2
        assert {(x["subject_label"], x["object_label"]) for x in semantic} == {("Seeing #1", "Human #2")}
        anchors = {json.loads(x["attributes"])["normalization"]["communicative_anchor"] for x in semantic}
        assert len(anchors) == 2
        assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate='semontocor:isAgentOf'").fetchone()
        assert connection.execute("SELECT count(*) FROM original_fact_relation WHERE predicate='semontocor:isAgentOf'").fetchone()[0] == 1
        assert connection.execute("SELECT 1 FROM fact_relation WHERE predicate='amr:ARG0'").fetchone()
        assert connection.execute("SELECT 1 FROM fact_relation WHERE predicate='semontocor:from'").fetchone()
        assert not connection.execute("SELECT 1 FROM fact_relation WHERE source='semontocor' AND predicate='core:patient'").fetchone()
        assert connection.execute("SELECT 1 FROM fact_relation WHERE predicate='soc:object'").fetchone()
        for edge in connection.execute("SELECT attributes FROM fact_relation WHERE source='amr' AND predicate='core:location'"):
            attributes = json.loads(edge[0])["normalization"]
            assert attributes["context_kind"] == "question" and attributes["question_variables"]
        assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate='framebank:Role'").fetchone()
        assert connection.execute("SELECT count(*) FROM original_fact_relation WHERE predicate='framebank:Role'").fetchone()[0] == 10
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='core:unresolved_role'").fetchone()[0] == 2
        role_assignments = connection.execute("SELECT * FROM fact_relation WHERE predicate='core:semantic_role'").fetchall()
        assert len(role_assignments) == 8
        alternatives = [row for row in role_assignments
                        if json.loads(row["attributes"])["normalization"]["raw_role"] == "агенс / каузатор"]
        assert len(alternatives) == 1
        alternative_slot = alternatives[0]["subject_id"]
        assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate='core:agent' AND object_id=?", (alternative_slot,)).fetchone()
        if projection == "role_assignment_and_slot_edges":
            assert connection.execute("SELECT 1 FROM fact_relation WHERE predicate='core:role_choice' AND object_id=?", (alternative_slot,)).fetchone()
            example = connection.execute("""
              SELECT e.kind,f.id FROM fact_relation f JOIN entity e ON e.id=f.subject_id
              WHERE f.source='framebank' AND f.predicate='core:location'
            """).fetchone()
            assert example["kind"] == "example"
            assert connection.execute("SELECT count(*) FROM relation_origin WHERE relation_id=?", (example["id"],)).fetchone()[0] == 2
            assert connection.execute("SELECT 1 FROM fact_relation WHERE predicate='role:framebank_theme'").fetchone()
        else:
            assert not connection.execute("SELECT 1 FROM fact_relation WHERE source='framebank' AND predicate='core:agent'").fetchone()
        card = queries.entity_card(workspace.database(), semantic[0]["subject_id"])
        assert card["relation_origins"]
        assert any(row["predicate"] in {"semontocor:hasAgent", "semontocor:isAgentOf"}
                   for row in card["relation_origins"])
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
        assert connection.execute("SELECT count(*) FROM original_fact_relation").fetchone()[0] == first["diagnostics"]["semantic_normalization"]["before_relations"]
    second = rebuild(workspace, force=True)
    assert first["fingerprints"] == second["fingerprints"]
    assert first["id"] != second["id"]
    assert rebuild(workspace)["skipped"]
    assert {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG} == before


def test_mapping_resources_and_environment_are_part_of_signature(tmp_path, monkeypatch):
    workspace = Workspace(tmp_path / "work")
    import research.language_resources.warehouse as warehouse
    original = warehouse.digest_file
    first, inputs = input_signature(workspace)
    assert "semantic_normalization.json" in inputs["implementation"]
    assert "normalization.py" in inputs["implementation"]
    assert "uv.lock" in inputs["environment"]
    monkeypatch.setattr(warehouse, "digest_file", lambda path: "changed" if path.name == "semantic_normalization.json" else original(path))
    second, _ = input_signature(workspace)
    assert first != second


def test_role_hierarchy_cycles_fail_before_build(tmp_path):
    value = json.loads(normalization.RULES_FILE.read_text(encoding="utf-8"))
    value["role_parents"] = {"Agent": "Location", "Location": "Agent"}
    path = tmp_path / "rules.json"
    path.write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(ValueError, match="Cycle"):
        normalization.load_rules(path)


def test_failed_normalization_keeps_published_generation(tmp_path, monkeypatch):
    sources = semantic_sources(tmp_path / "inputs")
    workspace = Workspace(tmp_path / "work")
    pipeline.import_local(workspace, "semontocor", sources["semontocor"], complete=True)
    first = rebuild(workspace)
    normalize = normalization.normalize

    def fail_after_normalization(connection):
        normalize(connection)
        raise ValueError("injected failure after semantic normalization")

    monkeypatch.setattr(normalization, "normalize", fail_after_normalization)
    with pytest.raises(ValueError, match="injected failure"):
        rebuild(workspace, force=True)
    assert workspace.generation() == first
    assert workspace.database().exists()
    assert len(list((workspace.root / "warehouse").glob("*.sqlite"))) == 1
    assert pipeline.status(workspace)["last_build"]["status"] == "error"


@pytest.mark.parametrize("separator", ["-", "–", "—"])
def test_role_conjunction_dash_variants(separator):
    parsed = normalization.parse_role("агенс" + separator + "каузатор", normalization.load_rules())
    assert parsed == {"status": "mapped", "operator": "all_of", "roles": ["Agent", "Causer"],
                      "syntax_normalized": True}


def test_nested_role_alternatives_retain_grouping_and_stable_order():
    rules = normalization.load_rules()
    first = normalization.parse_role("конечная точка - пациенс / конечная точка - тема", rules)
    second = normalization.parse_role("тема - конечная точка / пациенс - конечная точка", rules)
    assert first == second
    assert first["operator"] == "any_of"
    assert first["roles"] == ["FinalDestination", "Patient", "Theme"]
    assert first["members"] == [
        {"operator": "all_of", "roles": ["FinalDestination", "Patient"]},
        {"operator": "all_of", "roles": ["FinalDestination", "Theme"]},
    ]
    retained = normalization.parse_role("место / место - пациенс", rules)
    assert len(retained["members"]) == 2
    assert {member["operator"] for member in retained["members"]} == {"role", "all_of"}
    assert normalization.parse_role("агенс / агенс", rules) == {
        "status": "mapped", "operator": "role", "roles": ["Agent"]}


@pytest.mark.parametrize("label,operator,roles", [
    ("агенс метаф.", "role", ["Agent"]),
    ("МЕТАФОРИЧЕСКИЙ субъект психологического состояния", "role", ["SubjectOfPsychologicalState"]),
    ("место - пациенс метаф.", "all_of", ["Location", "Patient"]),
])
def test_source_metaphor_qualifier(label, operator, roles):
    assert normalization.parse_role(label, normalization.load_rules()) == {
        "status": "mapped", "operator": operator, "roles": roles, "metaphorical": True}


@pytest.mark.parametrize("label", ["агенс /", "агенс // каузатор", "агенс -- каузатор", "агенс -"])
def test_incomplete_role_expression_remains_unresolved(label):
    assert normalization.parse_role(label, normalization.load_rules()) == {"status": "unknown_label"}


def test_unknown_metaphorical_role_keeps_qualifier_and_exact_aliases_win():
    rules = normalization.load_rules()
    assert normalization.parse_role("контейнер метаф.", rules) == {
        "status": "unknown_label", "metaphorical": True}
    rules["role_aliases"]["тест-термин"] = "TestTerm"
    assert normalization.parse_role("тест-термин", rules) == {
        "status": "mapped", "operator": "role", "roles": ["TestTerm"]}


@pytest.mark.parametrize("projection", ["role_assignment_and_slot_edges", "role_assignment_only"])
def test_nested_graph_and_metaphor_provenance(tmp_path, monkeypatch, projection):
    sources = semantic_sources(tmp_path / "inputs")
    labels = ["место", "место метаф.", "конечная точка - пациенс / конечная точка - тема",
              "место - пациенс метаф.", "контейнер метаф.", "агенс / каузатор"]
    write(sources["framebank"] / "framebank_dict_cx_items.txt", "ConstrIndex\tPlace\tRole\n" +
          "".join(f"1\t{position}\t{label}\n" for position, label in enumerate(labels, 1)))
    workspace = Workspace(tmp_path / "work")
    pipeline.import_local(workspace, "framebank", sources["framebank"], complete=True)
    snapshot_before = inventory(workspace.snapshot("framebank")[0] / "payload")
    rules = normalization.load_rules()
    rules["framebank_projection"] = projection
    monkeypatch.setattr(normalization, "load_rules", lambda: rules)
    generation = rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        assignments = connection.execute("SELECT * FROM fact_relation WHERE predicate='core:semantic_role'").fetchall()
        by_label = {json.loads(row["attributes"])["normalization"]["raw_role"]: row for row in assignments}
        assert by_label["место"]["object_id"] == by_label["место метаф."]["object_id"]
        assert "metaphorical" not in json.loads(by_label["место"]["attributes"])["normalization"]
        for label in ["место метаф.", "место - пациенс метаф."]:
            assignment = by_label[label]
            assert json.loads(assignment["attributes"])["normalization"]["metaphorical"] is True
            term = connection.execute("SELECT attributes FROM entity WHERE id=?", (assignment["object_id"],)).fetchone()
            assert "metaphorical" not in json.loads(term[0])
            origins = connection.execute("""
              SELECT s.* FROM relation_origin o JOIN source_relation s ON s.id=o.source_relation_id
              WHERE o.relation_id=? AND s.predicate='framebank:Role'
            """, (assignment["id"],)).fetchall()
            assert len(origins) == 1
            original = origins[0]
            assert original["file"] == assignment["file"] and original["record"] == assignment["record"]
            assert original["rule"] == "source"
            role = connection.execute("SELECT label FROM entity WHERE id=?", (original["object_id"],)).fetchone()[0]
            assert role == label
            slot_edges = connection.execute("""
              SELECT * FROM fact_relation WHERE object_id=? AND rule LIKE '%/slot_role'
            """, (assignment["subject_id"],)).fetchall()
            assert bool(slot_edges) == (projection == "role_assignment_and_slot_edges")
            assert all(json.loads(edge["attributes"])["normalization"]["metaphorical"] for edge in slot_edges)
        unresolved = connection.execute("SELECT attributes FROM fact_relation WHERE predicate='core:unresolved_role'").fetchone()
        assert json.loads(unresolved[0])["normalization"]["metaphorical"] is True
        nested = by_label[labels[2]]
        members = connection.execute("""
          SELECT e.kind,e.attributes FROM fact_relation f JOIN entity e ON e.id=f.object_id
          WHERE f.subject_id=? AND f.predicate='core:alternative_role'
        """, (nested["object_id"],)).fetchall()
        assert len(members) == 2 and all(row["kind"] == "role_expression" for row in members)
        assert all(json.loads(row["attributes"])["operator"] == "all_of" for row in members)
        assert not connection.execute("""
          SELECT 1 FROM fact_relation WHERE object_id=? AND rule LIKE '%/slot_role'
        """, (nested["subject_id"],)).fetchone()
        flat = by_label["агенс / каузатор"]
        assert flat["object_id"] == stable_id(None, "semantic:roles", "role_expression", json_text({
            "operator": "any_of", "roles": ["Agent", "Causer"]}))
        assert generation["diagnostics"]["semantic_normalization"]["validation"]["metaphor_qualifiers"] == "pass"
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
    repeated = rebuild(workspace, force=True)
    assert repeated["fingerprints"] == generation["fingerprints"]
    assert rebuild(workspace)["skipped"]
    assert inventory(workspace.snapshot("framebank")[0] / "payload") == snapshot_before


@pytest.mark.parametrize("projection", ["role_assignment_and_slot_edges", "role_assignment_only"])
def test_cause_result_stimulus_and_path_share_core_with_exact_origins(tmp_path, monkeypatch, projection):
    sources = make_sources(tmp_path / "inputs")
    selected = [("Cause", "Cause", "cause"), ("Result", "Result", "result"),
                ("Stimulus", "Stimulus", "stimulus"), ("Trajectory", "Path", "path")]
    edges = []
    for published, role, predicate in selected:
        edges.extend([
            f'<g class="edge" id="has{published}"><title>event-&gt;participant</title><text>has{published}</text></g>',
            f'<g class="edge" id="is{published}Of"><title>participant-&gt;event</title><text>is{published}Of</text></g>',
        ])
    write(sources["semontocor"] / "example.svg",
          '<svg xmlns="http://www.w3.org/2000/svg"><g class="graph"><text>Ситуация.</text>'
          '<g class="node"><title>event</title><text>Event #1</text></g>'
          '<g class="node"><title>participant</title><text>Thing #2</text></g>' +
          "".join(edges) + '</g></svg>')
    labels = ["причина", "результат", "стимул", "траектория", "причина - результат метаф.",
              "причина / стимул", "каузатор", "причина фоновой ситуации"]
    write(sources["framebank"] / "framebank_dict_cx_items.txt", "ConstrIndex\tPlace\tRole\n" +
          "".join(f"1\t{position}\t{label}\n" for position, label in enumerate(labels, 1)))
    path = sources["amr"] / "massive_amr.jsonl"
    amr = json.loads(path.read_text(encoding="utf-8"))
    amr["raw_amr"] = "(c / cause-01 :ARG0 (b / boy) :ARG1 (r / run-02 :path (p / path) :cause (s / storm) :time (u / amr-unknown)))"
    write(path, json.dumps(amr, ensure_ascii=False) + "\n")
    with sqlite3.connect(sources["ruwordnet"] / "ruwordnet-2021.db") as native:
        native.executescript("""
          CREATE TABLE cause_relation(cause_id TEXT REFERENCES synset(id),effect_id TEXT REFERENCES synset(id));
          INSERT INTO cause_relation VALUES('organ','language');
        """)
    workspace = Workspace(tmp_path / "work")
    for source, directory in sources.items():
        pipeline.import_local(workspace, source, directory, complete=True)
    before = {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG}
    rules = normalization.load_rules()
    rules["framebank_projection"] = projection
    monkeypatch.setattr(normalization, "load_rules", lambda: rules)
    generation = rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        for published, role, predicate in selected:
            rows = connection.execute("""
              SELECT f.*,s.label AS subject_label,o.label AS object_label FROM fact_relation f
              JOIN entity s ON s.id=f.subject_id JOIN entity o ON o.id=f.object_id
              WHERE f.source='semontocor' AND f.predicate=? ORDER BY f.id
            """, ("core:" + predicate,)).fetchall()
            assert len(rows) == 2 and rows[0]["id"] != rows[1]["id"]
            assert {(row["subject_label"], row["object_label"]) for row in rows} == {("Event #1", "Thing #2")}
            for row in rows:
                metadata = json.loads(row["attributes"])["normalization"]
                assert metadata["role"] == role and metadata["level"] == "text_graph"
                original = connection.execute("""
                  SELECT s.* FROM relation_origin o JOIN source_relation s ON s.id=o.source_relation_id
                  WHERE o.relation_id=?
                """, (row["id"],)).fetchall()
                assert len(original) == 1
                assert original[0]["id"] == metadata["original_id"]
                assert original[0]["predicate"] == metadata["original_predicate"]
                assert original[0]["subject_id"] == metadata["communicative_anchor"]
                assert original[0]["file"] == row["file"] and original[0]["record"] == row["record"]
                assert json.loads(original[0]["attributes"])["raw"] == json.loads(row["attributes"])["raw"]
                assert metadata["inverted"] == (original[0]["predicate"] == "semontocor:is" + published + "Of")
            assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate=?",
                                          ("soc:" + published.lower(),)).fetchone()
            term = connection.execute("SELECT attributes FROM entity WHERE namespace='semantic:roles' AND local_id=?",
                                      (role,)).fetchone()
            assert json.loads(term[0])["core_predicate"] == "core:" + predicate
        projected = connection.execute("""
          SELECT f.*,o.attributes AS slot_attributes FROM fact_relation f
          JOIN entity o ON o.id=f.object_id WHERE f.source='framebank'
          AND f.predicate IN ('core:cause','core:result','core:stimulus','core:path')
        """).fetchall()
        assert len(projected) == (6 if projection == "role_assignment_and_slot_edges" else 0)
        for row in projected:
            metadata = json.loads(row["attributes"])["normalization"]
            assert metadata["level"] == "construction_schema" and metadata["context_id"] == row["subject_id"]
            inputs = connection.execute("""
              SELECT s.predicate,s.file,s.record FROM relation_origin o JOIN source_relation s ON s.id=o.source_relation_id
              WHERE o.relation_id=? ORDER BY s.predicate
            """, (row["id"],)).fetchall()
            assert [item["predicate"] for item in inputs] == ["framebank:Role", "framebank:has_element"]
            assert all(item["file"] == row["file"] and item["record"] == row["record"] for item in inputs)
            if metadata["raw_role"] == labels[4]:
                assert metadata["metaphorical"] is True
        choice = connection.execute("""
          SELECT subject_id FROM fact_relation WHERE predicate='core:semantic_role'
          AND json_extract(attributes,'$.normalization.raw_role')=?
        """, (labels[5],)).fetchone()
        assert not connection.execute("""
          SELECT 1 FROM fact_relation WHERE object_id=? AND predicate IN ('core:cause','core:stimulus')
        """, (choice[0],)).fetchone()
        for predicate in ["role:framebank_causer", "role:framebank_cause_of_background_situation"]:
            count = connection.execute("SELECT count(*) FROM fact_relation WHERE predicate=?", (predicate,)).fetchone()[0]
            assert count == (1 if projection == "role_assignment_and_slot_edges" else 0)
        for predicate in ["core:cause", "core:path"]:
            rows = connection.execute("SELECT * FROM fact_relation WHERE source='amr' AND predicate=?", (predicate,)).fetchall()
            assert len(rows) == 2
            for row in rows:
                metadata = json.loads(row["attributes"])["normalization"]
                assert metadata["context_kind"] == "question" and metadata["question_variables"]
                assert connection.execute("SELECT count(*) FROM relation_origin WHERE relation_id=?", (row["id"],)).fetchone()[0] == 1
        assert connection.execute("SELECT 1 FROM fact_relation WHERE source='amr' AND predicate='amr:ARG0'").fetchone()
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='ruwordnet:cause'").fetchone()[0] == 1
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
    repeated = rebuild(workspace, force=True)
    assert repeated["fingerprints"] == generation["fingerprints"]
    assert rebuild(workspace)["skipped"]
    assert {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG} == before


@pytest.mark.parametrize("boundary_kind", ["TimePoint", "TimeInterval"])
def test_temporal_inverses_and_subevents_preserve_direction_context_and_replay(tmp_path, boundary_kind):
    sources = make_sources(tmp_path / "inputs")
    selected = [("starts", "isStartedBy", "starts"),
                ("finishes", "isFinishedBy", "finishes"),
                ("meetsTemporally", "isMetTemporallyBy", "meets_temporally"),
                ("hasSubEvent", "isSubEventOf", "subevent")]
    nodes = []
    edges = []
    expected_labels = {}
    node_kinds = [(boundary_kind, "TimeInterval"), (boundary_kind, "TimeInterval"),
                  ("TimeInterval", "TimeInterval"), ("Event", "Event")]
    for position, (forward, inverse, predicate) in enumerate(selected):
        first_kind, second_kind = node_kinds[position]
        first = f"a{position}"
        second = f"b{position}"
        expected_labels[predicate] = (f"{first_kind} #{position * 2}", f"{second_kind} #{position * 2 + 1}")
        for identifier, label in zip([first, second], expected_labels[predicate]):
            nodes.append(f'<g class="node"><title>{identifier}</title><text>{label}</text></g>')
        edges.extend([
            f'<g class="edge" id="{forward}"><title>{first}-&gt;{second}</title><text>{forward}</text></g>',
            f'<g class="edge" id="{inverse}"><title>{second}-&gt;{first}</title><text>{inverse}</text></g>',
        ])
    edges.append('<g class="edge" id="during"><title>a3-&gt;b0</title><text>during</text></g>')
    write(sources["semontocor"] / "example.svg",
          '<svg xmlns="http://www.w3.org/2000/svg"><g class="graph"><text>Временная структура.</text>' +
          "".join(nodes + edges) + '</g></svg>')
    path = sources["amr"] / "massive_amr.jsonl"
    amr = json.loads(path.read_text(encoding="utf-8"))
    amr["raw_amr"] = "(c / contest :subevent (r / run-02 :subevent-of (g / game :time (u / amr-unknown))))"
    write(path, json.dumps(amr, ensure_ascii=False) + "\n")
    workspace = Workspace(tmp_path / "work")
    for source, directory in sources.items():
        pipeline.import_local(workspace, source, directory, complete=True)
    snapshots = {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG}
    generation = rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        for forward, inverse, predicate in selected:
            rows = connection.execute("""
              SELECT f.*,s.label AS subject_label,o.label AS object_label FROM fact_relation f
              JOIN entity s ON s.id=f.subject_id JOIN entity o ON o.id=f.object_id
              WHERE f.source='semontocor' AND f.predicate=? ORDER BY f.id
            """, ("core:" + predicate,)).fetchall()
            assert len(rows) == 2 and rows[0]["id"] != rows[1]["id"]
            assert {(row["subject_label"], row["object_label"]) for row in rows} == {expected_labels[predicate]}
            assert {json.loads(row["attributes"])["normalization"]["inverted"] for row in rows} == {False, True}
            for row in rows:
                attributes = json.loads(row["attributes"])
                metadata = attributes["normalization"]
                assert metadata["level"] == "text_graph" and metadata["role"] is None
                original = connection.execute("""
                  SELECT s.* FROM relation_origin o JOIN source_relation s ON s.id=o.source_relation_id
                  WHERE o.relation_id=?
                """, (row["id"],)).fetchall()
                assert len(original) == 1
                original = original[0]
                assert original["id"] == metadata["original_id"]
                assert original["predicate"] == "semontocor:" + (inverse if metadata["inverted"] else forward)
                assert original["subject_id"] == metadata["communicative_anchor"]
                endpoints = (original["subject_id"], original["object_id"])
                assert (row["subject_id"], row["object_id"]) == (endpoints[::-1] if metadata["inverted"] else endpoints)
                assert original["file"] == row["file"] and original["record"] == row["record"]
                assert json.loads(original["attributes"])["raw"] == attributes["raw"]
                assert connection.execute("SELECT 1 FROM original_fact_relation WHERE id=?", (original["id"],)).fetchone()
                assert connection.execute("SELECT 1 FROM entity WHERE id=?", (metadata["context_id"],)).fetchone()
            graph = queries.neighborhood(workspace.database(), rows[0]["subject_id"])
            assert {row["id"] for row in rows} <= {edge["id"] for edge in graph["edges"]}
            card = queries.entity_card(workspace.database(), rows[0]["subject_id"])
            assert {row["id"] for row in rows} <= {origin["relation_id"] for origin in card["relation_origins"]}
        amr_rows = connection.execute("""
          SELECT f.*,s.label AS subject_label,o.label AS object_label FROM fact_relation f
          JOIN entity s ON s.id=f.subject_id JOIN entity o ON o.id=f.object_id
          WHERE f.source='amr' AND f.predicate='core:subevent'
        """).fetchall()
        assert len(amr_rows) == 4
        assert {(row["subject_label"], row["object_label"]) for row in amr_rows} == {("contest", "run-02"), ("game", "run-02")}
        metadata = [json.loads(row["attributes"])["normalization"] for row in amr_rows]
        assert {item["locale"] for item in metadata} == {"ru-RU", "en-US"}
        assert all(item["context_kind"] == "question" and item["question_variables"] for item in metadata)
        for row, item in zip(amr_rows, metadata):
            original = connection.execute("SELECT * FROM source_relation WHERE id=?", (item["original_id"],)).fetchone()
            assert original["predicate"] == "amr:subevent"
            assert (original["subject_id"], original["object_id"]) == (row["subject_id"], row["object_id"])
            assert original["rule"] == item["original_rule"]
            assert connection.execute("SELECT count(*) FROM relation_origin WHERE relation_id=?", (row["id"],)).fetchone()[0] == 1
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='semontocor:during'").fetchone()[0] == 1
        for predicate in ["soc:sub_event", "amr:subevent"]:
            assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate=?", (predicate,)).fetchone()
        assert not connection.execute("PRAGMA foreign_key_check").fetchall()
    repeated = rebuild(workspace, force=True)
    assert repeated["fingerprints"] == generation["fingerprints"]
    assert rebuild(workspace)["skipped"]
    assert {source: inventory(workspace.snapshot(source)[0] / "payload") for source in CATALOG} == snapshots


def test_composition_and_part_normalization_preserves_levels_and_origins(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    sources = make_sources(tmp_path / "inputs")
    with sqlite3.connect(sources["ruwordnet"] / "ruwordnet-2021.db") as connection:
        connection.executescript("""
          CREATE TABLE composition_relation(word_id TEXT REFERENCES sense(id),phrase_id TEXT REFERENCES sense(id));
          CREATE TABLE meronymy_relation(meronym_id TEXT REFERENCES synset(id),holonym_id TEXT REFERENCES synset(id));
          INSERT INTO synset VALUES('whole','человек','человек','N');
          INSERT INTO sense VALUES('phrase','язык язык','язык язык','language');
          INSERT INTO composition_relation VALUES('sense-2','phrase');
          INSERT INTO meronymy_relation VALUES('organ','whole');
        """)
    write(sources["semontocor"] / "example.svg", """<svg xmlns="http://www.w3.org/2000/svg">
      <g class="graph"><text>Рука как часть тела.</text>
        <g class="node"><title>whole</title><text>Body #1</text></g>
        <g class="node"><title>part</title><text>Hand #2</text></g>
        <g class="edge" id="a"><title>whole-&gt;part</title><text>hasPart</text></g>
        <g class="edge" id="b"><title>part-&gt;whole</title><text>isPartOf</text></g>
      </g></svg>""")
    path = sources["amr"] / "massive_amr.jsonl"
    amr = json.loads(path.read_text(encoding="utf-8"))
    amr["raw_amr"] = "(e / engine :part-of (c / car) :consist-of (m / metal))"
    write(path, json.dumps(amr, ensure_ascii=False) + "\n")
    workspace = Workspace(tmp_path / "work")
    for source, directory in sources.items():
        pipeline.import_local(workspace, source, directory, complete=True)

    generation = rebuild(workspace)
    database = workspace.database()
    with queries.connect(database) as connection:
        rows = connection.execute("""
          SELECT f.*, a.kind AS from_kind, b.kind AS to_kind, a.local_id AS from_key, b.local_id AS to_key,
                 s.predicate AS original_predicate, s.subject_id AS original_subject, s.object_id AS original_object,
                 s.file AS original_file, s.record AS original_record
          FROM fact_relation f JOIN relation_origin r ON r.relation_id=f.id
          JOIN original_fact_relation s ON s.id=r.source_relation_id
          JOIN entity a ON a.id=f.subject_id JOIN entity b ON b.id=f.object_id
          WHERE f.predicate IN ('lexical:has_sense_component','ruwordnet:has_meronym','core:part')
        """).fetchall()
        assert len(rows) == len({row["id"] for row in rows}) == 6
        assert {row["original_predicate"] for row in rows} == {
            "ruwordnet:composition", "ruwordnet:meronymy", "amr:part", "semontocor:hasPart", "semontocor:isPartOf"}
        for row in rows:
            metadata = json.loads(row["attributes"])["normalization"]
            original = row["original_subject"], row["original_object"]
            inverse = row["original_predicate"] in {"ruwordnet:composition", "ruwordnet:meronymy", "semontocor:isPartOf"}
            assert metadata["inverted"] is inverse
            assert (row["subject_id"], row["object_id"]) == (original[::-1] if inverse else original)
            assert (row["file"], row["record"]) == (row["original_file"], row["original_record"])
            assert metadata["original_subject"] == original[0]
            if row["source"] == "semontocor":
                assert metadata["communicative_anchor"] == original[0]
            if row["predicate"] == "core:part":
                assert row["from_kind"] == row["to_kind"] == "semantic_node"
                assert metadata["level"] == "text_graph" and metadata["context_id"]
            elif row["predicate"] == "ruwordnet:has_meronym":
                assert row["from_kind"] == row["to_kind"] == metadata["level"] == "synset"
                assert (row["from_key"], row["to_key"]) == ("whole", "organ")
            else:
                assert row["from_kind"] == row["to_kind"] == "sense"
                assert metadata["level"] == "lexical_sense" and "position" not in metadata
                assert (row["from_key"], row["to_key"]) == ("phrase", "sense-2")
        assert all(row["from_key"].endswith("/c") and row["to_key"].endswith("/e")
                   for row in rows if row["source"] == "amr")
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='amr:consist-of'").fetchone()[0] == 2
        composition = connection.execute("""
          SELECT f.* FROM fact_relation f JOIN entity a ON a.id=f.subject_id
          WHERE f.predicate='lexical:has_component' AND a.label='язык язык'
        """).fetchall()
        assert len(composition) == 2 and len({row["object_id"] for row in composition}) == 1
        assert {json.loads(row["attributes"])["position"] for row in composition} == {0, 1}

    for predicate, family in [("lexical:has_sense_component", "Лексический состав"),
                              ("ruwordnet:has_meronym", "Часть–целое"), ("core:part", "Часть–целое")]:
        expected = next(row for row in rows if row["predicate"] == predicate)
        graph = queries.neighborhood(database, expected["subject_id"], relation_family=family)
        assert expected["id"] in {edge["id"] for edge in graph["edges"]}
        assert {edge["predicate"] for edge in graph["edges"]} == {predicate}
    monkeypatch.setenv("LANGUAGE_RESOURCES_HOME", str(workspace.root))
    app = AppTest.from_file(str(normalization.RULES_FILE.with_name("app.py")), default_timeout=30).run()
    app.sidebar.radio[0].set_value("Граф").run()
    app.text_input[0].set_value(expected["subject_id"]).run()
    app.selectbox[0].set_value("Часть–целое").run()
    assert not app.exception
    assert any("Узлов 2" in caption.value for caption in app.caption)
    assert rebuild(workspace, force=True)["fingerprints"] == generation["fingerprints"]


def test_condition_projection_keeps_scope_levels_and_original_records(tmp_path):
    sources = make_sources(tmp_path / "inputs")
    write(sources["framebank"] / "framebank_anno_ex_circ.txt",
          "ConstrIndex\tExIndex\tPlaceC\tRole\tType\tForm\tPhrase\n"
          "1\t10\t1\tусловие\tCircum\tесли + CL\tЕсли будет время\n"
          "1\t10\t2\tусловие\tCircum\tв + случае + Sgen\tв случае опоздания\n"
          "1\t10\t3\tусловие\tModal\tCONJ\tкак если бы\n"
          "1\t10\t4\tусловие\tCircum\tв + Sloc\tв лунном свете\n"
          "1\t10\t5\tусловие\tCircum\tCL\tесли\n"
          "1\t10\t6\tусловие метаф.\tCircum\tCL\tесли будет время\n"
          "1\t10\t7\tусловие - причина\tCircum\tCL\tесли будет время\n"
          "1\t10\t8\tусловие\tCircum\tCL\tесли будет время\n"
          "1\t10\t8\tусловие\tCircum\tCONJ\tесли\n")
    write(sources["framebank"] / "framebank_dict_cx_items.txt",
          "ConstrIndex\tPlace\tRole\tForm\n1\t1\tусловие\t{если + CL / когда + CL}\n")
    path = sources["amr"] / "massive_amr.jsonl"
    amr = json.loads(path.read_text(encoding="utf-8"))
    amr["raw_amr"] = "(l / leave-01 :condition (r / rain-01 :polarity -) :time (u / amr-unknown))"
    write(path, json.dumps(amr, ensure_ascii=False) + "\n")
    write(sources["semontocor"] / "example.svg", """<svg xmlns="http://www.w3.org/2000/svg">
      <g class="graph"><text>Предварительное условие.</text>
        <g class="node"><title>a</title><text>Event #1</text></g>
        <g class="node"><title>b</title><text>Event #2</text></g>
        <g class="edge" id="pc"><title>a-&gt;b</title><text>hasPrecondition</text></g>
      </g></svg>""")
    workspace = Workspace(tmp_path / "work")
    for source, directory in sources.items():
        pipeline.import_local(workspace, source, directory, complete=True)
    generation = rebuild(workspace)
    with queries.connect(workspace.database()) as connection:
        edges = connection.execute("""
          SELECT f.*, a.kind AS subject_kind, b.label AS object_label
          FROM fact_relation f JOIN entity a ON a.id=f.subject_id JOIN entity b ON b.id=f.object_id
          WHERE f.predicate='core:condition'
        """).fetchall()
        assert len(edges) == 4
        assert {row["object_label"] for row in edges if row["source"] == "framebank"} == {
            "Если будет время", "в случае опоздания"}
        for edge in edges:
            details = json.loads(edge["attributes"])["normalization"]
            origins = connection.execute("""
              SELECT s.predicate,s.subject_id,s.object_id,s.file,s.record
              FROM relation_origin r JOIN original_fact_relation s ON s.id=r.source_relation_id
              WHERE r.relation_id=? ORDER BY s.predicate
            """, (edge["id"],)).fetchall()
            assert all((original["file"], original["record"]) == (edge["file"], edge["record"]) for original in origins)
            if edge["source"] == "framebank":
                assert edge["subject_kind"] == "example"
                assert details["level"] == "example_annotation" and details["context_id"] == edge["subject_id"]
                assert [row["predicate"] for row in origins] == ["framebank:Role", "framebank:has_element"]
                assert origins[0]["subject_id"] == edge["object_id"]
                assert (origins[1]["subject_id"], origins[1]["object_id"]) == (edge["subject_id"], edge["object_id"])
            else:
                assert edge["subject_kind"] == "semantic_node" and edge["object_label"] == "rain-01"
                assert details["level"] == "text_graph" and details["context_kind"] == "question"
                assert details["question_variables"]
                assert [row["predicate"] for row in origins] == ["amr:condition"]
                assert (origins[0]["subject_id"], origins[0]["object_id"]) == (edge["subject_id"], edge["object_id"])
                assert connection.execute("SELECT 1 FROM fact_relation WHERE subject_id=? AND predicate='amr:polarity'",
                                          (edge["object_id"],)).fetchone()
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='role:framebank_condition'").fetchone()[0] == 8
        assert connection.execute("SELECT count(*) FROM fact_relation WHERE predicate='soc:precondition'").fetchone()[0] == 1
        assert not connection.execute("SELECT 1 FROM fact_relation WHERE predicate='amr:condition'").fetchone()
    assert rebuild(workspace, force=True)["fingerprints"] == generation["fingerprints"]


def test_input_changes_during_build_prevent_publication(tmp_path, monkeypatch):
    import research.language_resources.warehouse as warehouse

    sources = semantic_sources(tmp_path / "inputs")
    workspace = Workspace(tmp_path / "work")
    pipeline.import_local(workspace, "semontocor", sources["semontocor"], complete=True)
    first = rebuild(workspace)
    signature, inputs = input_signature(workspace)
    calls = []

    def changed_signature(*args, **kwargs):
        calls.append(True)
        return (signature if len(calls) == 1 else "changed", inputs)

    monkeypatch.setattr(warehouse, "input_signature", changed_signature)
    with pytest.raises(ValueError, match="Build inputs changed during ETL"):
        rebuild(workspace, force=True)
    assert workspace.generation() == first
    assert len(list((workspace.root / "warehouse").glob("*.sqlite"))) == 1
