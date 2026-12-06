import sqlite3

from research.language_resources.tensor_audit import audit


def test_audit_detects_parallel_assertions_and_owner_mismatches():
    db = sqlite3.connect(":memory:")
    db.executescript("""
        CREATE TABLE graph_entity(id,kind,source,local_id,attributes);
        CREATE TABLE text_token(id,root_id);
        CREATE TABLE graph_relation(subject_id,object_id,predicate,source,rule,attributes,
                                    native_id,file,record);
    """)
    root, token, absent, sense, synset, other = [f"{i:064x}" for i in range(6)]
    db.executemany("INSERT INTO graph_entity VALUES(?,?,?,?,?)", [
        (root, "sentence", "ud", "r", "{}"),
        (token, "token", "ud", "t", "{}"),
        (absent, "token", "ud", "u", "{}"),
        (sense, "sense", "ruwordnet", "s", '{"raw":{"synset_id":"1-N"}}'),
        (synset, "synset", "ruwordnet", "1-N", "{}"),
        (other, "synset", "ruwordnet", "2-N", "{}"),
    ])
    db.executemany("INSERT INTO text_token VALUES(?,?)", [(token, root), (absent, root)])
    db.executemany("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?)", [
        (root, token, "text:contains", "ud", "projection", "{}", None, "a", "s1"),
        (root, token, "text:contains", "ud", "second", '{"extra":1}', None, "b", "s1"),
        (sense, synset, "ruwordnet:sense_of", "ruwordnet", "source", "{}", "e1", "a", "s"),
        (sense, other, "ruwordnet:sense_of", "ruwordnet", "source", "{}", "e2", "", ""),
    ])
    result = audit(db)
    assert result["totals"]["distinct_triples"] == 3
    assert result["totals"]["parallel_extra_rows"] == 1
    assert result["nodes"]["token"]["degree_zero"] == 1
    assert result["nodes"]["synset"]["degree_one"] == 2
    assert result["owner_reconstruction"]["text:contains"]["expected_missing"] == 1
    assert result["owner_reconstruction"]["text:contains"]["repeated_owner_key"] == 1
    check = result["owner_reconstruction"]["ruwordnet:sense_of"]
    assert (check["match"], check["mismatch"], check["no_file_or_record"]) == (1, 1, 1)
    stats = result["predicates"]["ruwordnet:sense_of"]
    assert stats["subjects"] == {"keys": 1, "multiple_partners": 1, "max_partners": 2}
    assert stats["objects"]["multiple_partners"] == 0
    assert stats["native_id_present"] == 2
    assert result["predicates"]["text:contains"]["nonempty_attrs"] == 1
