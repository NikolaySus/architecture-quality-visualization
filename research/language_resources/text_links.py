"""Project structural text links from corpus order and archived annotations."""

from collections import Counter

import conllu

from .storage import json_text
from .text_projection import SYNTAGRUS_ID
from .warehouse import stable_id


DOCUMENT_MARKERS = ("newdoc id", "newdoc_id", "newdoc")
ORDER_RULE = "ud-record-order-v1"
LEMMA_RULE = "text-group-lemma-v1"
INSERT = "INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?,?)"


def ud_records(payload):
    for path in sorted(payload.rglob("ru_*-ud-*.conllu")):
        if "not-to-release" in path.parts:
            continue
        file = path.relative_to(payload).as_posix()
        namespace = "ud:" + path.name.split("-ud-")[0]
        declared = section = None
        doc_position = 0
        with path.open(encoding="utf-8-sig") as stream:
            for number, sentence in enumerate(conllu.parse_incr(stream), 1):
                metadata = sentence.metadata
                marker = next((key for key in DOCUMENT_MARKERS if key in metadata), None)
                if marker is not None:
                    section = number
                    declared = metadata[marker] or f"{path.stem}:newdoc:{number}"
                    doc_position = 0
                doc_position += 1
                record = metadata.get("sent_id", f"{path.stem}:{number}")
                identifier = stable_id("ud", namespace, "sentence", record)
                parsed = SYNTAGRUS_ID.fullmatch(record) if namespace == "ud:ru_syntagrus" else None
                if parsed:
                    scope, document, position = ("sent_id", section), parsed[1], int(parsed[2])
                elif declared:
                    scope, document, position = section, declared, doc_position
                else:
                    scope, document, position = None, None, None
                yield file, number, identifier, record, scope, document, position


def add_ud_order(connection, payload, counts):
    roots = dict(connection.execute("""
      SELECT u.unit_id,u.active_id FROM entity e INDEXED BY entity_filter
      JOIN text_unit u ON u.unit_id=e.id WHERE e.source='ud' AND e.kind='sentence'
    """))
    previous = None
    updates, edges = [], []
    for file, number, identifier, record, scope, doc, position in ud_records(payload):
        root = roots.get(identifier)
        if root is None:
            previous = None
            continue
        updates.append((doc, position, identifier))
        if previous and previous[0] == file and previous[2] != root:
            _, prior_number, prior_root, prior_identifier, prior_record, prior_scope, prior_doc, prior_pos = previous
            in_document = (doc is not None and doc == prior_doc and scope == prior_scope
                           and position == prior_pos + 1)
            predicate = "text:next_sentence" if in_document else "corpus:next_record"
            attributes = json_text({"source_subject": prior_identifier, "source_object": identifier,
                                    "next_record": record, "positions": [prior_number, number],
                                    "document": doc if in_document else None,
                                    "document_positions": [prior_pos, position] if in_document else None})
            edges.append((stable_id(ORDER_RULE, predicate, file, prior_number, number), prior_root, predicate,
                          root, "ud", file, prior_record, ORDER_RULE, attributes, None))
            counts[predicate] += 1
        previous = (file, number, root, identifier, record, scope, doc, position)
        if len(updates) >= 10000:
            write_batch(connection, updates, edges)
    write_batch(connection, updates, edges)


def write_batch(connection, updates, edges):
    connection.executemany("UPDATE text_unit SET document=?,document_position=? WHERE unit_id=?", updates)
    connection.executemany(INSERT, edges)
    updates.clear()
    edges.clear()


def add_group_lemmas(connection, counts):
    originals = connection.execute("""
      SELECT u.root_id,f.object_id,f.source,f.file,f.record,f.id,u.unit_id,u.status
      FROM text_unit u INDEXED BY text_unit_active
      CROSS JOIN fact_relation f INDEXED BY relation_subject ON f.subject_id=u.unit_id
      JOIN graph_entity e ON e.id=f.object_id
      WHERE u.active_id IS NULL AND u.root_id IS NOT NULL
        AND f.predicate='lexical:lemma_match' AND e.kind='lexeme'
      ORDER BY f.id
    """)
    edges = []
    for root, lemma, source, file, record, native, unit, status in originals:
        attributes = json_text({"source_unit": unit, "status": status})
        edges.append((stable_id(LEMMA_RULE, native), root, "lexical:annotated_lemma",
                      lemma, source, file, record, LEMMA_RULE, attributes, native))
    connection.executemany(INSERT, edges)
    counts["lexical:annotated_lemma"] = len(edges)


def add_text_links(connection, snapshots):
    counts = Counter()
    if "ud" in snapshots:
        add_ud_order(connection, snapshots["ud"][0] / "payload", counts)
    add_group_lemmas(connection, counts)
    return dict(sorted(counts.items()))
