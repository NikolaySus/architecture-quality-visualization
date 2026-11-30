"""Apply the approved component decisions to the derived warehouse."""

import json

from .storage import MODULE
from .warehouse import GraphWriter, lexical_key, stable_id


def load_component_review():
    return json.loads((MODULE / "component_resolutions.json").read_text(encoding="utf-8"))


def exclude_components(connection, decisions, snapshots):
    """Delete reviewed closed components before normalization and FTS."""
    removed_rowids = []
    applied = []
    last_rowid = connection.execute("SELECT max(rowid) FROM entity").fetchone()[0]
    for decision in decisions["exclusions"]:
        members = set(decision["members"])
        parameters = decision["members"]
        placeholders = ",".join("?" for _ in parameters)
        rows = connection.execute(
            f"SELECT rowid,id FROM entity WHERE id IN ({placeholders})", parameters).fetchall()
        if not rows and snapshots.get(decision["source"]) != decision["snapshot"]:
            continue
        if ({row[1] for row in rows} != members
                or snapshots.get(decision["source"]) != decision["snapshot"]):
            raise ValueError(f"Exclusion requires review for {decision['record']}")
        edges = connection.execute(f"""
            SELECT id,subject_id,object_id FROM fact_relation WHERE subject_id IN ({placeholders})
            UNION
            SELECT id,subject_id,object_id FROM fact_relation WHERE object_id IN ({placeholders})
        """, parameters * 2).fetchall()
        if (len(edges) != decision["edges"]
                or any(subject not in members or target not in members for _, subject, target in edges)):
            raise ValueError(f"Reviewed component changed for {decision['record']}")
        connection.executemany("DELETE FROM fact_relation WHERE id=?", [(edge[0],) for edge in edges])
        connection.execute(f"DELETE FROM entity_evidence WHERE entity_id IN ({placeholders})", parameters)
        connection.execute(f"DELETE FROM entity WHERE id IN ({placeholders})", parameters)
        removed_rowids.extend(row[0] for row in rows)
        applied.append({"case": decision["case"], "record": decision["record"],
                        "reason": decision["reason"], "objects": len(rows), "edges": len(edges)})

    if removed_rowids:
        # The merge creates contiguous rowids. Fill holes with the surviving tail
        # before FTS captures rowids and the component scanner relies on density.
        last_kept = last_rowid - len(removed_rowids)
        holes = sorted(rowid for rowid in removed_rowids if rowid <= last_kept)
        tail = connection.execute(
            "SELECT rowid FROM entity WHERE rowid>? ORDER BY rowid", (last_kept,)).fetchall()
        connection.executemany("UPDATE entity SET rowid=? WHERE rowid=?",
                               [(hole, row[0]) for hole, row in zip(holes, tail, strict=True)])
    return applied


def add_component_bridges(connection, decisions, snapshots):
    """Write the accepted editorial assertions with explicit source evidence."""
    rule = decisions["version"]
    applied = []
    for decision in decisions["bridges"]:
        if not set(decision["requires"]) <= snapshots.keys():
            continue
        source = decision["source"]
        file, record = decision["file"], decision["record"]
        anchor = decision.get("anchor", decision["links"][0]["subject"])
        anchor_id = stable_id(*anchor)
        exists = connection.execute("SELECT 1 FROM entity WHERE id=?", (anchor_id,)).fetchone()
        if not exists and snapshots[source] != decision["snapshot"]:
            continue
        if not connection.execute(
                "SELECT 1 FROM entity_evidence WHERE entity_id=? AND source=? AND file=? AND record=? AND rule='source'",
                (anchor_id, source, file, record)).fetchone():
            raise ValueError(f"Missing bridge source evidence for component {decision['case']}")
        attributes = {"component_review": {"case": decision["case"], "basis": decision["basis"]}}
        references = decision.get("references", [])
        if references:
            attributes["component_review"]["references"] = references

        writer = GraphWriter(connection, source, table_prefix="")
        new_nodes = decision.get("entities", [])
        for node in new_nodes:
            owner, namespace, kind, local_id = node["ref"]
            if owner != source:
                raise ValueError(f"Unexpected owner for editorial vertex {local_id}")
            writer.entity(namespace, kind, local_id, node["label"],
                          {**node["attributes"], **attributes}, file, record, rule)
        new_ids = {row[0] for row in writer.entities}
        if "ud_evidence" in decision:
            evidence = decision["ud_evidence"]
            row = connection.execute("""
                SELECT e.attributes FROM entity e JOIN entity_evidence v ON v.entity_id=e.id
                WHERE e.id=? AND v.source='ud' AND v.file=? AND v.record=? AND v.rule='source'
            """, (stable_id(*evidence["token"]), evidence["file"], evidence["record"])).fetchone()
            raw = json.loads(row[0])["raw"] if row else {}
            if (not isinstance(raw.get("id"), int) or raw.get("lemma") != evidence["lemma"]
                    or lexical_key(raw.get("form", "")) != lexical_key(evidence["form"])
                    or (raw.get("feats") or {}).get("Typo") == "Yes"):
                raise ValueError(f"Invalid UD evidence for component {decision['case']}")
            writer.evidence.append((anchor_id, "ud", evidence["file"], evidence["record"], rule))
        for link in decision["links"]:
            subject = stable_id(*link["subject"])
            target = stable_id(*link["object"])
            for endpoint in (subject, target):
                if endpoint not in new_ids and not connection.execute(
                        "SELECT 1 FROM entity WHERE id=?", (endpoint,)).fetchone():
                    raise ValueError(f"Missing endpoint for component {decision['case']}: {endpoint}")
            predicate = link["predicate"]
            connection.execute("INSERT OR IGNORE INTO relation_type VALUES(?)", (predicate,))
            writer.edge(subject, predicate, target, file, record, rule,
                        {**link["attributes"], **attributes})
        writer.flush()
        applied.append({"case": decision["case"], "objects": len(new_nodes), "edges": len(decision["links"])})
    return applied
