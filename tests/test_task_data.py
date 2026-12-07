import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from research.rumteb_benchmark_selection import task_data as data


def test_split_keeps_shared_text_and_native_ids_together(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "RuBQ_2.0_test.json").write_text(json.dumps([
        {"uid": 1, "question_text": "старое название"},
        {"uid": 1, "question_text": "новое название"}]), encoding="utf8")
    monkeypatch.setattr(data, "MODULE", tmp_path)
    rows = {"RuBQRetrieval": [{"_id":"0", "text":"  Старое   название "}],
            "RuBQReranking": [{"_id":"test1", "text":"новое название"}],
            "MIRACLRetrievalHardNegatives.v2": [{"id":"11", "text":"ДА"}],
            "MIRACLReranking": [{"id":"dev-88", "text":"да "}]}
    groups = data._split_queries(rows)
    assert groups["RuBQRetrieval"]["0"] == groups["RuBQReranking"]["test1"]
    assert groups["MIRACLReranking"]["dev-88"] == groups["MIRACLRetrievalHardNegatives.v2"]["11"]
    assert groups["RuBQRetrieval"]["0"][0] != groups["MIRACLReranking"]["dev-88"][0]
    assert data._split_queries(dict(reversed(list(rows.items())))) == groups


def test_retrieval_keeps_zero_and_unjudged_and_outside_separate(monkeypatch):
    rows = {"corpus":[{"id":"x","title":"Заглавие","text":"Текст"},
                      {"id":"y","title":"","text":"Документ"}, {"id":"z","text":"Без оценки"}],
            "queries":[{"id":"q","text":"вопрос"}],
            "qrels":[{"query-id":"q","corpus-id":k,"score":g} for k,g in (("x",1),("y",0),("missing",0))]}
    monkeypatch.setattr(data,"_rows",lambda w,s,r: iter(rows[r]))
    t = data._assemble(None, "MIRACLRetrievalHardNegatives.v2", {"q":["a","control"]})
    q = t.queries[0]
    assert q.candidates is None and q.excluded == ()
    assert t.doc_texts[t.doc_ids.index("x")] == "Заглавие Текст"
    assert q.outside_gold == {"missing":0} and q.gold[t.doc_ids.index("y")] == 0
    assert t.doc_ids.index("z") not in q.gold and data._inventory(t)["unjudged_pairs_before_exclusions"] == 1
    rows["qrels"][-1]["score"] = 1
    with pytest.raises(ValueError, match="outside-corpus"):
        data._assemble(None, "MIRACLRetrievalHardNegatives.v2", {"q":["a","control"]})


def test_native_leak_audit_and_input_representation(monkeypatch):
    pos, neg = "apositive_test_x", "negative_test_x"
    rows = {"corpus":[{"id":pos, "text":"Альфа"}, {"id":neg, "text":"Бета"}],
            "queries":[{"id":"q", "text":"вопрос"}],
            "qrels":[{"query-id":"q", "corpus-id":k, "score":g} for k,g in ((pos,1),(neg,0))],
            "top_ranked":[{"query-id":"q", "corpus-ids":[pos,neg]}]}
    monkeypatch.setattr(data, "_rows", lambda w,s,r: iter(rows[r]))
    t = data._assemble(None,"RuBQReranking",{"q":["id","dev"]})
    audit = data._native_list_audit(None,t)
    assert audit["pairs_with_label_encoded_in_id"] == 2
    assert audit["lists_positives_first"] == 1 and audit["ideal_dcg_zero"] == 0
    rows["top_ranked"][0]["corpus-ids"].reverse()
    assert t == data._assemble(None,"RuBQReranking",{"q":["id","dev"]})
    assert data._native_list_audit(None,t)["lists_positives_first"] == 0


def test_self_exclusion_and_source_checks(tmp_path, monkeypatch):
    rows = {"corpus":[{"id":"0","text":"один"},{"id":"1","text":"два"}],
            "qrels":[{"query-id":"0", "corpus-id":"1", "score":1}], "queries":[{"id":"0","text":"что?"}]}
    monkeypatch.setattr(data, "_rows",lambda w,s,r: iter(rows[r]))
    t = data._assemble(None, "RuBQRetrieval", {"0":["g","control"]})
    assert t.queries[0].excluded == (t.doc_ids.index("0"),)
    path = tmp_path / "payload"
    path.write_bytes(b"test")
    info = {"bytes":4,"git_blob_sha1":hashlib.sha1(b"blob 4\0test").hexdigest()}
    assert data._check_source(path,info) == hashlib.sha256(b"test").hexdigest()
    path.write_bytes(b"bad!")
    with pytest.raises(ValueError, match="blob"):
        data._check_source(path,info)


def test_zip_uses_only_known_member(tmp_path):
    tree = tmp_path / "sources/rev"
    tree.mkdir(parents=True)
    spec = {"files":{"corpus":{"path":"data.zip"}}, "revision":"rev"}
    with ZipFile(tree / "data.zip","w") as z:
        z.writestr("corpus.jsonl",'{"text":"abc"}\n')
        z.writestr("../escape","ignored")
    assert list(data._rows(tmp_path,spec,"corpus")) == [{"text":"abc"}]
    assert not (tmp_path/"escape").exists()
