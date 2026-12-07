"""Bounded read-only queries against an immutable warehouse generation."""

from collections import deque
from contextlib import contextmanager
from itertools import chain
import json
import re
import sqlite3

from . import correspondences


@contextmanager
def connect(database):
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA query_only=ON")
    try:
        yield connection
    finally:
        connection.close()


def projected(connection):
    return bool(connection.execute("SELECT 1 FROM sqlite_master WHERE name='graph_entity'").fetchone())


def original_unit(connection, identifier):
    return connection.execute("""
      SELECT u.*,e.source,e.namespace,e.local_id,e.kind,e.label,e.attributes
      FROM entity e JOIN text_unit u ON u.unit_id=e.id
      WHERE e.id=? OR e.local_id=? ORDER BY e.id LIMIT 2
    """, (identifier, identifier)).fetchall()


def search(database, text="", source=None, kind=None, page=0, page_size=50):
    with connect(database) as connection:
        return _search(connection, text.strip(), source, kind, page, page_size)


def _search(connection, text, source, kind, page, page_size):
    active = projected(connection)
    table, fts = ("graph_entity", "graph_fts") if active else ("entity", "entity_fts")
    conditions = []
    arguments = []
    if text and active and not kind and source != "shared":
        aliases = original_unit(connection, text)
        if len(aliases) == 1 and (not source or aliases[0]["source"] == source):
            alias = aliases[0]
            destination = alias["active_id"] or alias["unit_id"]
            hit = connection.execute(f"SELECT id,source,kind,namespace,local_id,label FROM {table} WHERE id=?",
                                     (destination,)).fetchone()
            if page:
                return [], False
            if hit:
                return [dict(hit)], False
            return [{"id": destination, "source": alias["source"], "kind": alias["kind"],
                     "namespace": alias["namespace"], "local_id": alias["local_id"], "label": alias["label"]}], False
    if text:
        tokens = re.findall(r"\w+", text, re.UNICODE)
        if tokens:
            query = " AND ".join('"' + token + '"*' for token in tokens)
            conditions.append(f"(e.rowid IN (SELECT rowid FROM {fts} WHERE {fts} MATCH ?) OR e.id=? OR e.local_id=?)")
            arguments.extend([query, text, text])
        else:
            conditions.append("(e.id=? OR e.local_id=?)")
            arguments.extend([text, text])
    if source:
        if source == "shared":
            conditions.append("e.source IS NULL")
        elif active:
            conditions.append("""(e.source=? OR EXISTS(
                SELECT 1 FROM text_unit u JOIN entity_evidence n ON n.entity_id=u.unit_id
                WHERE u.active_id=e.id AND n.source=?) OR EXISTS(
                SELECT 1 FROM text_member m JOIN entity_evidence n ON n.entity_id=m.unit_id
                WHERE m.token_id=e.id AND n.source=?) OR EXISTS(
                SELECT 1 FROM text_token t JOIN text_unit u ON u.active_id=t.root_id
                JOIN entity_evidence n ON n.entity_id=u.unit_id WHERE t.id=e.id AND n.source=?))""")
            arguments.extend([source] * 4)
        else:
            conditions.append("e.source=?")
            arguments.append(source)
    if kind:
        conditions.append("e.kind=?")
        arguments.append(kind)
    clause = " WHERE " + " AND ".join(conditions) if conditions else ""
    rows = connection.execute(f"SELECT id,source,kind,namespace,local_id,label FROM {table} e" + clause +
        " ORDER BY e.rowid LIMIT ? OFFSET ?", [*arguments, page_size + 1, page * page_size]).fetchall()
    return [dict(row) for row in rows[:page_size]], len(rows) > page_size


def kinds(database):
    with connect(database) as connection:
        table = "graph_entity" if projected(connection) else "entity"
        return [row[0] for row in connection.execute(f"SELECT DISTINCT kind FROM {table} ORDER BY kind")]


def entity_card(database, entity_id, limit=200):
    if limit < 0:
        raise ValueError("Negative card limit")
    with connect(database) as connection:
        active = projected(connection)
        vertices, edges = ("graph_entity", "graph_relation") if active else ("entity", "fact_relation")
        row = connection.execute(f"SELECT * FROM {vertices} WHERE id=?", (entity_id,)).fetchone()
        unit = None
        if active and row is None:
            originals = original_unit(connection, entity_id)
            if len(originals) == 1:
                unit = originals[0]
                entity_id = unit["active_id"] or unit["unit_id"]
                row = connection.execute(f"SELECT * FROM {vertices} WHERE id=?", (entity_id,)).fetchone()
                if row is None:
                    row = connection.execute("SELECT * FROM entity WHERE id=?", (entity_id,)).fetchone()
                    vertices, edges = "entity", "fact_relation"
        if not row:
            return None
        result = dict(row)
        result["attributes"] = json.loads(result["attributes"])
        if active:
            _text_card(connection, result, unit, limit)
            evidence = connection.execute("""
              SELECT * FROM entity_evidence WHERE entity_id IN (
                SELECT ? UNION SELECT unit_id FROM text_unit WHERE active_id=?
                UNION SELECT unit_id FROM text_member WHERE token_id=?
                UNION SELECT u.unit_id FROM text_token t JOIN text_unit u ON u.root_id=t.root_id
                      AND u.status='root' WHERE t.id=?
              ) ORDER BY entity_id,source,file,record,rule LIMIT ?
            """, (entity_id, entity_id, entity_id, entity_id, limit + 1)).fetchall()
        else:
            evidence = connection.execute("SELECT * FROM entity_evidence WHERE entity_id=? LIMIT ?",
                                          (entity_id, limit + 1)).fetchall()
        relations = connection.execute(f"""
          SELECT f.*,s.label AS subject_label,o.label AS object_label
          FROM {edges} f JOIN {vertices} s ON s.id=f.subject_id JOIN {vertices} o ON o.id=f.object_id
          WHERE f.subject_id=? OR f.object_id=? LIMIT ?
        """, (entity_id, entity_id, limit + 1)).fetchall()
        result["evidence"] = [dict(item) for item in evidence[:limit]]
        aligned, total, conflicts = [], 0, []
        if active:
            with correspondences.correspondence_reader(database) as reader:
                aligned, total = _incident_correspondences(reader, entity_id, limit)
                conflicts = reader.conflicts(entity_id)
        # Share the card budget when both sets are large, and give unused rows to either set.
        shown_alignment = min(len(aligned), max(limit - len(relations), (limit + 1) // 2))
        shown_native = limit - shown_alignment
        result["correspondences"] = aligned[:shown_alignment]
        result["correspondence_total"] = total
        result["correspondence_conflicts"] = conflicts
        result["relations"] = [dict(item) for item in relations[:shown_native]]
        result["relation_origins"] = []
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='relation_origin'").fetchone():
            identifiers = [item["id"] for item in result["relations"]]
            for offset in range(0, len(identifiers), 1000):
                batch = identifiers[offset:offset + 1000]
                placeholders = ",".join("?" for _ in batch)
                rows = connection.execute(f"""
                  SELECT p.relation_id,p.mapping_rule,p.attributes AS mapping_attributes,
                         o.*,s.label AS original_subject_label,t.label AS original_object_label
                  FROM relation_origin p JOIN source_relation o ON o.id=p.source_relation_id
                  JOIN entity s ON s.id=o.subject_id JOIN entity t ON t.id=o.object_id
                  WHERE p.relation_id IN ({placeholders}) ORDER BY p.relation_id,o.id
                """, batch)
                result["relation_origins"].extend(dict(item) for item in rows)
        result["truncated"] = len(evidence) > limit or len(relations) > shown_native or total > shown_alignment
        return result


def _text_card(connection, card, unit, limit):
    identifier = card["id"]
    parent = connection.execute("SELECT root_id FROM text_token WHERE id=?", (identifier,)).fetchone()
    is_root = connection.execute("SELECT 1 FROM text_root WHERE id=?", (identifier,)).fetchone()
    bound = connection.execute("""
      SELECT root_id,status FROM text_unit WHERE active_id=? ORDER BY unit_id LIMIT 1
    """, (identifier,)).fetchone()
    if not (parent or is_root or unit or bound):
        return
    root_id = unit["root_id"] if unit else parent[0] if parent else bound[0] if bound else identifier
    root_card = bool(is_root or (bound and bound["status"] == "root"))
    records = connection.execute("""
      SELECT u.*,e.source,e.namespace,e.local_id,e.kind,e.label,e.attributes
      FROM text_unit u JOIN entity e ON e.id=u.unit_id
      WHERE u.unit_id IN (
        SELECT ? UNION SELECT unit_id FROM text_unit WHERE active_id=?
        UNION SELECT unit_id FROM text_member WHERE token_id=?
        UNION SELECT unit_id FROM text_unit WHERE root_id=?
      ) ORDER BY u.start,u.end,e.source,e.local_id LIMIT ?
    """, (unit["unit_id"] if unit else identifier, identifier, identifier,
          root_id if root_card else None, limit + 1)).fetchall()
    card["text_units"] = [dict(record) for record in records[:limit]]
    card["text_tokens"] = []
    if unit and unit["status"] == "group":
        card["text_tokens"] = [dict(row) for row in connection.execute("""
          SELECT t.*,e.label FROM text_member m JOIN text_token t ON t.id=m.token_id
          JOIN graph_entity e ON e.id=t.id WHERE m.unit_id=? ORDER BY m.position LIMIT ?
        """, (unit["unit_id"], limit))]
    elif root_card:
        card["text_tokens"] = [dict(row) for row in connection.execute("""
          SELECT t.*,e.label FROM text_token t JOIN graph_entity e ON e.id=t.id
          WHERE t.root_id=? ORDER BY t.position LIMIT ?
        """, (root_id, limit))]
    card["group_relations"] = []
    groups = [record["unit_id"] for record in records[:limit] if record["status"] in ("group", "empty", "unresolved")]
    if groups:
        # Keep the card bounded even when a text has many groups.
        for offset in range(0, len(groups), 400):
            batch = groups[offset:offset + 400]
            placeholders = ",".join("?" for _ in batch)
            rows = connection.execute(f"""
              SELECT f.*,a.label AS subject_label,b.label AS object_label
              FROM fact_relation f JOIN entity a ON a.id=f.subject_id JOIN entity b ON b.id=f.object_id
              WHERE f.subject_id IN ({placeholders}) OR f.object_id IN ({placeholders}) ORDER BY f.id LIMIT ?
            """, (*batch, *batch, limit - len(card["group_relations"])))
            card["group_relations"].extend(dict(row) for row in rows)
            if len(card["group_relations"]) >= limit:
                break
    card["text_truncated"] = len(records) > limit
    card["graph_root"] = (unit["active_id"] or root_id) if unit else identifier


CORRESPONDENCE_FAMILY = "Межисточниковые соответствия"
RELATION_FAMILIES = {
    "Текстовое включение": ("text:contains",),
    "Порядок текста": ("text:next_sentence", "corpus:next_record"),
    "Лексический состав": ("lexical:has_component", "lexical:has_sense_component", "ruwordnet:composition"),
    "Часть–целое": ("core:part", "ruwordnet:has_meronym", "soc:part", "amr:part", "ruwordnet:meronymy"),
    CORRESPONDENCE_FAMILY: correspondences.PREDICATES,
}


def _incident_correspondences(reader, node, limit):
    # Alignment facts relate distinct endpoints. Preserve independently supported edge IDs.
    by_id = {}
    total = 0
    for direction in ("out", "in"):
        found = reader.neighbors(node, direction=direction, limit=limit)
        total += found["total"]
        for item in found["neighbors"]:
            by_id[item["id"]] = {**item, "layer": "correspondence"}
    return [by_id[key] for key in sorted(by_id)[:limit]], total


def neighborhood(database, root, depth=1, limit=200, edge_limit=5000, relation_family=None):
    predicates = RELATION_FAMILIES[relation_family] if relation_family else ()
    predicate_filter = " AND predicate IN (" + ",".join("?" for _ in predicates) + ")" if predicates else ""
    if not 1 <= depth <= 3 or limit < 1 or edge_limit < 1:
        raise ValueError("Graph depth must be 1..3 and node/edge limits must be positive")
    with connect(database) as connection, correspondences.correspondence_reader(database) as reader:
        active = projected(connection)
        vertices, relations = ("graph_entity", "graph_relation") if active else ("entity", "fact_relation")
        if not connection.execute(f"SELECT 1 FROM {vertices} WHERE id=?", (root,)).fetchone():
            alias = original_unit(connection, root) if active else []
            if len(alias) == 1 and (alias[0]["active_id"] or alias[0]["root_id"]):
                root = alias[0]["active_id"] or alias[0]["root_id"]
            else:
                return {"nodes": [], "edges": [], "truncated": False}
        selected = {root}
        with_alignment = active and (not relation_family or relation_family == CORRESPONDENCE_FAMILY)
        root_conflicts = reader.conflicts(root) if active else []
        frontier = deque([(root, 0)])
        edges = {}
        truncated = False
        while frontier:
            node, level = frontier.popleft()
            if level >= depth:
                continue
            candidates = () if relation_family == CORRESPONDENCE_FAMILY else connection.execute(
                f"SELECT * FROM {relations} WHERE (subject_id=? OR object_id=?)"
                + predicate_filter + " LIMIT ?", (node, node, *predicates, edge_limit + 1))
            aligned, total = _incident_correspondences(reader, node, edge_limit + 1) if with_alignment else ([], 0)
            truncated |= total > len(aligned)
            for candidate in chain(aligned, candidates):
                if candidate["id"] in edges:
                    continue
                endpoints = {candidate["subject_id"], candidate["object_id"]}
                new_nodes = endpoints - selected
                if len(selected) + len(new_nodes) > limit:
                    truncated = True
                    continue
                if len(edges) >= edge_limit:
                    truncated = True
                    frontier.clear()
                    break
                selected.update(new_nodes)
                frontier.extend((new_node, level + 1) for new_node in sorted(new_nodes))
                edges[candidate["id"]] = dict(candidate)
        nodes = []
        selected_ids = sorted(selected)
        # Keep large neighborhoods below SQLite's per-statement parameter limit.
        for offset in range(0, len(selected_ids), 1000):
            batch = selected_ids[offset:offset + 1000]
            placeholders = ",".join("?" for _ in batch)
            nodes.extend(dict(row) for row in connection.execute(
                f"SELECT id,label,kind,source FROM {vertices} WHERE id IN ({placeholders}) ORDER BY id", batch))
    return {"nodes": nodes, "edges": list(edges.values()), "truncated": truncated, "conflicts": root_conflicts}
