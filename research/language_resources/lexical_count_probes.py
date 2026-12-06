"""Check individual directed UD profile cells independently in the source graph."""

import json
from pathlib import Path

import numpy as np

from .queries import connect
from .warehouse import stable_id


CELLS = (("врач", "ud:nsubj", "incoming"), ("читать", "ud:obj", "outgoing"),
         ("кошка", "ud:nsubj", "incoming"))


def _sql_count(connection, lexeme_id, predicate, direction):
    local, other = ("subject_id", "object_id") if direction == "outgoing" else ("object_id", "subject_id")
    index = "graph_subject" if direction == "outgoing" else "graph_object"
    # Repeated assertions anchoring a token to the same lexeme count once.
    # Distinct dependency assertions between the same tokens still count separately.
    return connection.execute(f"""
        WITH anchored AS MATERIALIZED (
          SELECT DISTINCT a.subject_id AS token FROM graph_relation a INDEXED BY graph_object
          JOIN graph_entity t ON t.id=a.subject_id AND t.kind='token'
          WHERE a.object_id=? AND a.predicate='lexical:lemma_match' AND a.source='ud'
            AND NOT EXISTS (
              SELECT 1 FROM graph_relation b INDEXED BY graph_subject
              JOIN graph_entity l ON l.id=b.object_id AND l.kind='lexeme'
              WHERE b.subject_id=a.subject_id AND b.predicate=a.predicate AND b.source='ud'
                    AND b.object_id!=a.object_id
            )
        )
        SELECT count(*) FROM anchored
        CROSS JOIN graph_relation d INDEXED BY {index}
        JOIN graph_entity t ON t.id=d.{other} AND t.kind='token'
        WHERE d.{local}=anchored.token AND d.source='ud' AND d.predicate=?
        """, (lexeme_id, predicate)).fetchone()[0]


def probe_lexical_counts(database, npz):
    """Compare indexed SQLite counts with three sparse cells. No model run is involved."""
    probes = []
    with connect(Path(database)) as connection, np.load(npz, allow_pickle=False) as profile:
        generation = json.loads(connection.execute(
            "SELECT value FROM metadata WHERE key='generation'").fetchone()[0])
        if str(profile["graph_fingerprint"].item()) != generation["fingerprints"]["graph"]:
            raise ValueError("Lexical counts and SQLite refer to different graphs")
        ids, rows, columns, counts = (profile[key] for key in ("lexeme_ids", "row", "column", "count"))
        predicates = profile["relations"].tolist()
        for label, predicate, direction in CELLS:
            cell = {"lexeme": label, "predicate": predicate, "direction": direction}
            identifier = stable_id(None, "lexicon:ru", "lexeme", label)
            target = np.void(bytes.fromhex(identifier))
            row = int(ids.searchsorted(target))
            in_profile = row < len(ids) and ids[row] == target
            entity = connection.execute("SELECT kind FROM graph_entity WHERE id=?", (identifier,)).fetchone()
            if not entity and not in_profile:
                probes.append({**cell, "status": "skipped", "reason": "lexeme absent from snapshot"})
                continue
            if not in_profile or not entity or entity[0] != "lexeme":
                raise ValueError(f"Lexical count probe {label}: inconsistent lexeme dictionary")
            expected = _sql_count(connection, identifier, predicate, direction)
            if predicate not in predicates:
                if expected:
                    raise ValueError(f"Lexical count probe {label}: missing predicate {predicate}")
                probes.append({**cell, "status": "skipped", "reason": "predicate absent from profile"})
                continue
            column = 2 * predicates.index(predicate) + int(direction == "incoming")
            start, stop = rows.searchsorted((row, row + 1))
            positions = np.flatnonzero(columns[start:stop] == column)
            if len(positions) > 1:
                raise ValueError(f"Lexical count probe {label}: duplicate profile cell")
            actual = int(counts[start + positions[0]]) if len(positions) else 0
            if actual != expected:
                raise ValueError(f"Lexical count probe {label} {predicate} {direction}: tensor={actual}, SQL={expected}")
            probes.append({**cell, "status": "passed", "sql_count": expected, "tensor_count": actual})
    passed = sum(item["status"] == "passed" for item in probes)
    return {"passed": passed, "skipped": len(probes) - passed, "probes": probes}
