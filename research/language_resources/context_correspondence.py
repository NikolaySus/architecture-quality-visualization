"""Occurrence-level SemOntoCor/SynTagRus evidence over already aligned sentences."""

from collections import Counter, defaultdict
import json

from .sentence_correspondence import surface
from .text import WORD_RULE
from .text_projection import coordinate_map
from .warehouse import lexical_key


RULE = "contextual-syntagrus-token-v1"
SAME_TOKEN = "alignment:same_token_occurrence"
CONTEXT_LEMMA = "alignment:contextual_ud_lemma"


def _root(db, root, source):
    rows = list(db.execute("""
        SELECT e.id,e.label,e.local_id,e.attributes FROM text_unit u INDEXED BY text_unit_active
        CROSS JOIN entity e ON e.id=u.unit_id
        WHERE u.root_id=? AND u.active_id=? AND u.status='root' AND e.source=? AND e.kind='sentence'
          AND (?!='ud' OR e.namespace='ud:ru_syntagrus')
    """, (root, root, source, source)))
    if len(rows) == 1:
        row = rows[0]
        text = json.loads(row["attributes"]).get("raw", {}).get("text")
        if text and text == row["label"]:
            return row


def _units(db, root, basis, source):
    kind, rule = ("token", "source") if source == "ud" else ("word_occurrence", WORD_RULE)
    rows = db.execute("""
        SELECT u.unit_id,u.active_id,u.start,u.end,u.source_start,u.source_end,e.local_id,e.label,
               e.attributes,t.start AS token_start,t.end AS token_end,g.label AS active_form,ev.file,ev.record,ev.rule
        FROM text_unit u INDEXED BY text_unit_root CROSS JOIN entity e ON e.id=u.unit_id
        CROSS JOIN text_token t ON t.id=u.active_id AND t.root_id=u.root_id
        CROSS JOIN graph_entity g ON g.id=t.id AND g.kind='token'
        LEFT JOIN entity_evidence ev ON ev.entity_id=e.id AND ev.source=? AND ev.rule=?
        WHERE u.root_id=? AND u.status='single' AND e.source=? AND e.kind=?
          AND (?!='ud' OR e.namespace='ud:ru_syntagrus')
        ORDER BY u.source_start,u.source_end,u.unit_id,ev.file,ev.record
    """, (source, rule, root, source, kind, source))
    spans = defaultdict(list)
    active_counts = Counter()
    for row in rows:
        # Count every candidate, including duplicates or rows with missing evidence.
        active_counts[row["active_id"]] += 1
        spans[row["source_start"], row["source_end"]].append(row)
    verified = {}
    for (lo, hi), candidates in spans.items():
        if len(candidates) != 1:
            continue
        row = candidates[0]
        if (lo is None or hi is None or not 0 <= lo < hi <= len(basis["label"])
                or active_counts[row["active_id"]] != 1 or not row["file"] or not row["record"]
                or (row["start"], row["end"]) != (row["token_start"], row["token_end"])
                or row["label"] != basis["label"][lo:hi] or row["active_form"] != row["label"]):
            continue
        attrs = json.loads(row["attributes"])
        if source == "ud":
            raw = attrs.get("raw", {})
            if not isinstance(raw.get("id"), int) or raw.get("form") != row["label"]:
                continue
        elif (attrs.get("sentence_id") != basis["id"] or (attrs.get("start"), attrs.get("end")) != (lo, hi)):
            continue
        verified[lo, hi] = row
    return verified


def _anchors(db, identifiers):
    result = defaultdict(list)
    ids = sorted(set(identifiers))
    for start in range(0, len(ids), 400):
        chunk = ids[start:start + 400]
        placeholders = ",".join("?" for _ in chunk)
        rows = db.execute(f"""
            SELECT f.subject_id,f.source,f.id AS edge_id,f.object_id AS lexeme_id,l.label AS lemma,
                   l.kind AS target_kind,l.source AS target_source,l.namespace,f.file,f.record,f.rule,f.attributes,
                   n.subject_id AS native_unit FROM graph_relation f INDEXED BY graph_subject
            CROSS JOIN graph_entity l ON l.id=f.object_id
            LEFT JOIN fact_relation n ON n.id=f.native_id
            WHERE f.subject_id IN ({placeholders}) AND f.predicate='lexical:lemma_match'
              AND f.source IN ('semontocor','ud') ORDER BY f.id
        """, chunk)
        for row in rows:
            data = dict(row)
            data["attributes"] = json.loads(data["attributes"])
            result[row["subject_id"], row["source"]].append(data)
    return result


def _evidence(row):
    return {"unit_id": row["unit_id"], "local_id": row["local_id"], "file": row["file"],
            "record": row["record"], "rule": row["rule"], "source_span": [row["source_start"], row["source_end"]],
            "active_span": [row["start"], row["end"]]}


def _token_pair(soc, ud, roots, shared, anchors, emit, counts, conflicts):
    sid, uid = soc["active_id"], ud["active_id"]
    if shared and sid != uid:
        counts["shared_root_different_tokens"] += 1
        return
    if not shared and sid == uid:
        counts["distinct_roots_shared_token"] += 1
        return
    attrs = json.loads(ud["attributes"])["raw"]
    published = attrs.get("lemma")
    evidence = {**roots, "rule": RULE, "surface": soc["label"], "soc_token_id": sid, "ud_token_id": uid,
                "semontocor": _evidence(soc), "ud": _evidence(ud)}
    if not shared:
        emit(SAME_TOKEN, sid, uid, {**evidence, "scope": "surface_occurrence"})
        counts["same_token_occurrence"] += 1
    if (attrs.get("feats") or {}).get("Typo") == "Yes":
        counts["typo"] += 1
        return
    if not published or published == "_":
        counts["missing_ud_lemma"] += 1
        return
    native = anchors[uid, "ud"]
    if len(native) != 1:
        counts["ud_anchor_not_unique"] += 1
        return
    anchor = native[0]
    if (anchor["native_unit"] != ud["unit_id"] or anchor["target_kind"] != "lexeme"
            or anchor["namespace"] != "lexicon:ru" or anchor["target_source"] is not None
            or anchor["lemma"] != lexical_key(published)
            or anchor["rule"] != "lexical-anchor-v1" or (anchor["file"], anchor["record"]) != (ud["file"], ud["record"])
            or anchor["attributes"].get("lemma") != published):
        counts["ud_anchor_inconsistent"] += 1
        return
    soc_anchors = anchors[sid, "semontocor"]
    decision = json.loads(soc["attributes"]).get("lexical_decision")
    evidence.update(published_ud_lemma=published, ud_anchor=anchor)
    if soc_anchors or decision:
        disagreement = any(a["lexeme_id"] != anchor["lexeme_id"] for a in soc_anchors)
        selected = (decision or {}).get("lemma")
        if disagreement or (selected and lexical_key(selected) != anchor["lemma"]):
            conflicts.append({**evidence, "reason": "preexisting_lemma_disagreement", "soc_anchors": soc_anchors,
                              "manual_lemmas": [a["lemma"] for a in soc_anchors if a["rule"].startswith("reviewed-")],
                              "lexical_decision": decision})
            counts["conflicting_lemma"] += 1
        else:
            counts["existing_soc_lemma_or_decision"] += 1
        return
    emit(CONTEXT_LEMMA, sid, anchor["lexeme_id"], evidence)
    counts["contextual_ud_lemma"] += 1


def discover_context(db, sentence_pairs, emit):
    """Emit typed assertions over native occurrences and return exact records for conflicts."""
    existing = {row[0] for row in db.execute("""
        SELECT g.id FROM graph_entity g INDEXED BY graph_filter CROSS JOIN text_root t ON t.id=g.id
        WHERE g.source IS NULL AND g.kind='sentence' AND t.match_key IS NOT NULL
    """)}
    if (existing.intersection(sentence_pairs) or existing.intersection(sentence_pairs.values())
            or len(set(sentence_pairs.values())) != len(sentence_pairs)):
        raise ValueError("Expected new, one-to-one sentence pairs disjoint from shared roots")
    counts = Counter()
    conflicts = []
    pairs = sorted([(root, root, True) for root in existing]
                   + [(soc, ud, False) for soc, ud in sentence_pairs.items()])
    for soc_root, ud_root, shared in pairs:
        soc_sentence = _root(db, soc_root, "semontocor")
        ud_sentence = _root(db, ud_root, "ud")
        if not soc_sentence or not ud_sentence:
            counts["unverified_root_pair"] += 1
            continue
        counts["shared_root_pairs" if shared else "new_root_pairs"] += 1
        if surface(soc_sentence["label"]) != surface(ud_sentence["label"]):
            counts["shared_surface_mismatch" if shared else "new_surface_mismatch"] += 1
            continue
        soc_units = _units(db, soc_root, soc_sentence, "semontocor")
        ud_units = _units(db, ud_root, ud_sentence, "ud")
        forward = coordinate_map(soc_sentence["label"], ud_sentence["label"])
        backward = coordinate_map(ud_sentence["label"], soc_sentence["label"])
        matched = []
        for span, soc in soc_units.items():
            target = forward(*span)
            ud = ud_units.get(target)
            if (ud and backward(*target) == span and soc["label"] == ud["label"]):
                matched.append((soc, ud))
            else:
                counts["unmatched_soc_single_word"] += 1
        anchors = _anchors(db, (row["active_id"] for pair in matched for row in pair))
        roots = {"soc_root": soc_root, "ud_root": ud_root, "soc_native_root": soc_sentence["id"],
                 "ud_native_root": ud_sentence["id"], "existing_shared_root": shared}
        for soc, ud in matched:
            _token_pair(soc, ud, roots, shared, anchors, emit, counts, conflicts)
    return {"rule": RULE, "counts": dict(sorted(counts.items())), "conflicts": conflicts}
