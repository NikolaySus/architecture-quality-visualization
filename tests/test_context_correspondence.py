import json
import sqlite3

from research.language_resources import pipeline
from research.language_resources.context_correspondence import CONTEXT_LEMMA, SAME_TOKEN, discover_context
from research.language_resources.queries import connect
from research.language_resources.storage import Workspace
from research.language_resources.warehouse import rebuild


def test_existing_and_new_occurrence_alignment_protects_native_decisions(tmp_path):
    workspace = Workspace(tmp_path / "work")
    ud, soc = tmp_path / "ud", tmp_path / "semontocor"
    ud.mkdir()
    (soc / "2007").mkdir(parents=True)
    sentences = [
        ("2007Doc.xml_1", "Начало", [("Начало", "начало", "_")]),
        ("2007Doc.xml_2", "Стали стали", [("Стали", "сталь", "_"), ("стали", "стать", "_")]),
        ("2007Doc.xml_3", "Конец", [("Конец", "конец", "_")]),
        ("other", "Из стали ошибк", [("Из", "из", "_"), ("стали", "сталь", "_"), ("ошибк", "ошибка", "Typo=Yes")]),
    ]
    blocks = []
    for i, (identifier, sentence, tokens) in enumerate(sentences, 1):
        rows = [f"# sent_id = {identifier}", f"# text = {sentence}"]
        for n, (form, lemma, feats) in enumerate(tokens, 1):
            rows.append(f"{n}\t{form}\t{lemma}\tNOUN\t_\t{feats}\t0\troot\t_\t_")
        blocks.append("\n".join(rows))
        path = soc / (f"2007/doc_{i}.svg" if i < 4 else "other.svg")
        text = sentence if i < 4 else "Из  стали ошибк"
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg"><g class="graph">'
                        + f'<text>{text}</text><g class="cluster"><title>c</title><text>стали</text></g></g></svg>',
                        encoding="utf-8")
    (ud / "ru_syntagrus-ud-test.conllu").write_text("\n\n".join(blocks)+"\n\n", encoding="utf-8")
    for source, folder in (("ud", ud), ("semontocor", soc)):
        pipeline.import_local(workspace, source, folder)
    rebuild(workspace)
    dbpath = workspace.database()
    with connect(dbpath) as db:
        new_roots = tuple(db.execute("SELECT id FROM entity WHERE source=? AND kind='sentence' AND local_id=?",
                                     (s, i)).fetchone()[0] for s,i in (("semontocor","other.svg"),("ud","other")))
        pairs = dict([new_roots])
        rows = []
        report = discover_context(db, pairs, lambda *a: rows.append(a))
        assert report["counts"]["shared_root_pairs"] == 3
        assert report["counts"]["typo"] == 1
        assert [r[3]["surface"] for r in rows if r[0] == SAME_TOKEN] == ["Из", "стали", "ошибк"]
        assert [r[3]["published_ud_lemma"] for r in rows if r[0] == CONTEXT_LEMMA and r[3]["existing_shared_root"]] == [
            "сталь", "стать"]
        new = next(r for r in rows if r[0] == CONTEXT_LEMMA and not r[3]["existing_shared_root"])
        _, sid, _, evidence = new
        assert (evidence["semontocor"]["source_span"], evidence["ud"]["source_span"]) == ([4,9], [3,8])
        assert evidence["ud_anchor"]["native_unit"] == evidence["ud"]["unit_id"]
        assert not report["conflicts"]
        repeated = []
        assert discover_context(db, pairs, lambda *a: repeated.append(a)) == report and repeated == rows

    # Change only the disposable fixture. An already reviewed contradictory choice is authoritative.
    with sqlite3.connect(dbpath) as db:
        alternate = db.execute("SELECT id FROM graph_entity WHERE kind='lexeme' AND label='стать'").fetchone()[0]
        rule = "reviewed-ud-lemma-v1"
        db.execute("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?,?)",
                   ("manual", sid, "lexical:lemma_match", alternate, "semontocor", "manual.svg", "test-record",
                    rule, json.dumps({"lemma": "стать"}), None))
    with connect(dbpath) as db:
        updated = []
        conflicts = discover_context(db, pairs, lambda *a: updated.append(a))["conflicts"]
        assert len(conflicts) == 1
        conflict = conflicts[0]
        assert (conflict["soc_token_id"], conflict["ud_token_id"]) == (sid, evidence["ud_token_id"])
        assert conflict["manual_lemmas"] == ["стать"] and conflict["published_ud_lemma"] == "сталь"
        assert conflict["soc_anchors"][0]["record"] == "test-record"
        assert conflict["ud_anchor"]["edge_id"] == evidence["ud_anchor"]["edge_id"]
        assert not any(pred == CONTEXT_LEMMA and s == sid for pred,s,o,e in updated)
        assert any(pred == SAME_TOKEN and s == sid and e["scope"] == "surface_occurrence" for pred,s,o,e in updated)

    # A coextensive fragment or multi-token group cannot substitute for a native word.
    with sqlite3.connect(dbpath) as db:
        db.execute("UPDATE text_unit SET status='group' WHERE unit_id=?", (evidence["semontocor"]["unit_id"],))
    with connect(dbpath) as db:
        updated = []
        discover_context(db, pairs, lambda *a: updated.append(a))
        assert not any(s == sid for _,s,_,_ in updated)

    # Former case-folded window matches may still exist in v14. A change elsewhere
    # in the sentence blocks inference even for a word whose own spelling agrees.
    with sqlite3.connect(dbpath) as db:
        for local in ("other.svg", "2007/doc_2.svg"):
            actual, attributes = db.execute("SELECT label,attributes FROM entity WHERE source='semontocor' AND local_id=?",
                                            (local,)).fetchone()
            revised = actual[0].lower() + actual[1:]
            attrs = json.loads(attributes)
            attrs["raw"]["text"] = revised
            db.execute("UPDATE entity SET label=?, attributes=? WHERE source='semontocor' AND local_id=?",
                       (revised, json.dumps(attrs), local))
    with connect(dbpath) as db:
        updated = []
        audit = discover_context(db, pairs, lambda *a: updated.append(a))
        assert audit["counts"]["shared_surface_mismatch"] == audit["counts"]["new_surface_mismatch"] == 1
        assert not updated and not audit["conflicts"]

    with sqlite3.connect(dbpath) as db:
        db.execute("UPDATE text_unit SET status='single' WHERE unit_id=?", (evidence["semontocor"]["unit_id"],))
        db.execute("INSERT INTO entity_evidence VALUES(?,?,?,?,?)",
                   (evidence["ud"]["unit_id"], "ud", "other.conllu", "different", "source"))
    with connect(dbpath) as db:
        updated = []
        discover_context(db, pairs, lambda *a: updated.append(a))
        assert not any(s == sid for _,s,_,_ in updated)
