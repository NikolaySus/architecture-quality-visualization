"""The sentence sidecar only uses existing anchors from both sides of the same occurrence."""

import json
import sqlite3

import pytest

from research.language_resources.sentence_correspondence import discover_sentences, PREDICATE


def corpus():
    db = sqlite3.connect(":memory:")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE entity(id TEXT PRIMARY KEY, namespace,kind,source,local_id,label,attributes);
        CREATE INDEX entity_filter ON entity(source,kind,label);
        CREATE TABLE text_unit(unit_id TEXT PRIMARY KEY,root_id,active_id,status);
        CREATE TABLE entity_evidence(entity_id,source,file,record,rule);
    """)
    return db


def sentence(db, source, number, text, *, doc="article", root=None):
    local = f"{doc}.xml_{number}" if source == "ud" else f"{doc}_{number}.svg"
    identifier = f"{source}/{local}"
    namespace = "ud:ru_syntagrus" if source == "ud" else "semontocor"
    db.execute("INSERT INTO entity VALUES(?,?,?,?,?,?,?)",
               (identifier, namespace, "sentence", source, local, text, json.dumps({"raw": {"text": text}})))
    db.execute("INSERT INTO text_unit VALUES(?,?,?,'root')", (identifier, root or identifier, root or identifier))
    db.execute("INSERT INTO entity_evidence VALUES(?,?,?,?,?)", (identifier, source, doc, local, "source"))
    return identifier


def window(db, *, s_text="Вы читали Орла?", u_text="Вы читали Орла?", end=4):
    for pos in range(1, end + 1):
        smsg, umsg = f"S{pos}", f"U{pos}"
        if pos in (1, end):
            smsg = umsg = f"Доказанная опора {pos}"
        if pos == 2:
            smsg, umsg = s_text, u_text
        native = sentence(db, "ud", pos + 10, umsg, doc="Original")
        sentence(db, "semontocor", pos, smsg, root=native if pos in (1, end) else None)


def test_two_anchors_shift_with_source_provenance_and_determinism():
    db = corpus()
    window(db, s_text="Всё   хорошо.", u_text="Всё хорошо.")
    result = []
    stats = discover_sentences(db, lambda *args: result.append(args))
    assert stats["previously_merged"] == 2 and stats["candidate_pairs"] == stats["emitted"] == 1
    kind, subj, obj, evidence = result[0]
    assert (kind, subj, obj) == (PREDICATE, "semontocor/article_2.svg", "ud/Original.xml_12")
    assert evidence["ud_minus_semontocor_position"] == 10
    assert [a["active_id"] for a in evidence["anchors"]] == ["ud/Original.xml_11", "ud/Original.xml_14"]
    assert evidence["semontocor"]["records"][0]["record"] == "article_2.svg"
    assert evidence["matching_neighbors"] == [
        {"offset": -1, "semontocor_id": "semontocor/article_1.svg", "ud_id": "ud/Original.xml_11",
         "is_anchor": True}]
    rerun = []
    assert discover_sentences(db, lambda *args: rerun.append(args)) == stats
    assert rerun == result


@pytest.mark.parametrize(("source", "target"), [
    ("Вы читали Орла?", "Вы читали орла?"), ("Всё готово.", "Все готово."),
    ("А. Б.", "А, Б."), ("Кто-то здесь.", "Кто то здесь.")])
def test_case_yo_punctuation_and_compounds_have_distinct_meanings(source, target):
    db = corpus()
    window(db, s_text=source, u_text=target)
    assert discover_sentences(db, lambda *args: pytest.fail("unexpected alignment"))["emitted"] == 0


@pytest.mark.parametrize("placeholder", ["", " ", None])
def test_svg_display_label_cannot_supply_missing_published_text(placeholder):
    db = corpus()
    window(db, s_text="article_2", u_text="article_2")
    db.execute("UPDATE entity SET attributes=? WHERE id='semontocor/article_2.svg'",
               (json.dumps({"raw": {"text": placeholder}}),))
    stats = discover_sentences(db, lambda *args: pytest.fail("filename used as sentence"))
    assert stats["candidate_pairs"] == 0


def test_empty_native_anchor_cannot_confirm_neighboring_occurrence():
    db = corpus()
    window(db)
    db.execute("UPDATE entity SET attributes='{}' WHERE local_id IN ('article_1.svg','Original.xml_11')")
    stats = discover_sentences(db, lambda *args: pytest.fail("empty labels used as anchor"))
    assert stats["skipped"]["anchors_not_strictly_matched"] == 1


def test_svg_filename_cannot_act_as_immediate_neighbor():
    db = corpus()
    window(db, end=5, s_text="article_2", u_text="article_2")
    db.execute("UPDATE entity SET attributes='{}' WHERE local_id='article_2.svg'")
    db.execute("UPDATE entity SET attributes=? WHERE local_id IN ('article_3.svg','Original.xml_13')",
               (json.dumps({"raw": {"text": "Общий текст"}}),))
    stats = discover_sentences(db, lambda *args: pytest.fail("filename accepted as supporting context"))
    assert stats["candidate_pairs"] == stats["skipped"]["no_exact_immediate_neighbor"] == 1


@pytest.mark.parametrize(("alteration", "reason"), [
    ("duplicate", "repeated_sentence_text"), ("distant", "distant_anchors"),
    ("gap", "gap_or_duplicate_in_window"), ("doc", "document_mapping_not_reciprocal"),
    ("crossed", "nonmonotone_document_anchors")])
def test_competing_occurrences_or_missing_positional_evidence(alteration, reason):
    db = corpus()
    window(db, end=9 if alteration == "distant" else 4)
    if alteration == "duplicate":
        sentence(db, "ud", 19, "Вы читали Орла?", doc="different")
    if alteration == "gap":
        db.execute("DELETE FROM entity WHERE id='semontocor/article_3.svg'")
    if alteration == "doc":
        another = sentence(db, "ud", 20, "Ещё один фрагмент", doc="Original")
        sentence(db, "semontocor", 1, "Ещё один фрагмент", doc="second", root=another)
    if alteration == "crossed":
        another = sentence(db, "ud", 9, "Смена порядка", doc="Original")
        sentence(db, "semontocor", 7, "Смена порядка", root=another)
    stats = discover_sentences(db, lambda *args: pytest.fail("unexpected alignment"))
    assert stats["skipped"][reason] >= 1
