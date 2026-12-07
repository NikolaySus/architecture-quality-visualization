"""Conservative sentence-occurrence alignment bracketed by two native projection anchors."""

from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import unicodedata

from .text_projection import SOC_ID, SYNTAGRUS_ID
from .warehouse import lexical_key


RULE = "unique-sentence-between-mutual-anchors-v1"
MAX_DISTANCE = 5
PREDICATE = "alignment:same_sentence_occurrence"


def surface(text):
    """Preserve letter case, е/ё, punctuation and token boundaries."""
    return " ".join(unicodedata.normalize("NFC", text).split())


@dataclass(frozen=True, slots=True)
class Sentence:
    id: str
    local: str
    doc: str | None
    number: int | None
    text: str


class Corpus:
    def __init__(self, db, source):
        self.units = {}
        self.at = defaultdict(list)
        self.by_text = defaultdict(list)
        self.anchors = defaultdict(list)
        self.partners = defaultdict(set)
        self.paired = {}
        namespace = "AND namespace='ud:ru_syntagrus'" if source == "ud" else ""
        for row in db.execute(f"""SELECT id,local_id,json_extract(attributes,'$.raw.text') AS published
            FROM entity INDEXED BY entity_filter
            WHERE source=? AND kind='sentence' {namespace}""", (source,)):
            local = row["local_id"]
            match = (SYNTAGRUS_ID if source == "ud" else SOC_ID).fullmatch(local)
            doc, number = (match[1], int(match[2])) if match else (None, None)
            # Display labels can fall back to filenames when the original text is absent.
            text = surface(row["published"]) if isinstance(row["published"], str) else ""
            sent = Sentence(row["id"], local, doc, number, text)
            self.units[sent.id] = sent
            if doc is not None:
                self.at[doc, number].append(sent)
            if text:
                # Include every occurrence in the uniqueness check, even without coordinates.
                self.by_text[lexical_key(text)].append(sent)

    def one(self, doc, n):
        rows = self.at.get((doc, n), ())
        return rows[0] if len(rows) == 1 else None

    def bracket(self, sent):
        positions = self.anchors.get(sent.doc, ())
        i = bisect_left(positions, sent.number)
        if 0 < i < len(positions):
            return positions[i-1], positions[i]

    def anchor(self, sent, other):
        self.anchors[sent.doc].append(sent.number)
        self.partners[sent.doc].add(other.doc)
        self.paired[sent.id] = other.id


def _root(db, sentence):
    row = db.execute("SELECT active_id,root_id,status FROM text_unit WHERE unit_id=?", (sentence.id,)).fetchone()
    if row and row["status"] == "root" and row["active_id"] == row["root_id"]:
        return row["root_id"]


def _ordered_docs(src, peer):
    ordered = set()
    for doc, positions in src.anchors.items():
        positions.sort()
        other_numbers = []
        for pos in positions:
            sent = src.one(doc, pos)
            if sent is None or sent.id not in src.paired:
                break
            other_numbers.append(peer.units[src.paired[sent.id]].number)
        if len(other_numbers) == len(positions) and all(
                a < b for a, b in zip(other_numbers, other_numbers[1:])):
            ordered.add(doc)
    return ordered


def _record(db, sentence, source):
    records = db.execute("""SELECT file,record,rule FROM entity_evidence
                            WHERE entity_id=? AND source=? ORDER BY file,record,rule""", (sentence.id, source))
    evidence = [dict(row) for row in records]
    if not evidence:
        raise ValueError(f"Missing native sentence provenance for {sentence.local}")
    return {"native_id": sentence.id, "local_id": sentence.local,
            "document": sentence.doc, "position": sentence.number, "records": evidence}


def _context(soc, ud, s, u, ordered):
    if s.doc is None or u.doc is None or soc.one(s.doc, s.number) != s or ud.one(u.doc, u.number) != u:
        return "missing_or_nonunique_coordinate", None
    if soc.partners.get(s.doc) != {u.doc} or ud.partners.get(u.doc) != {s.doc}:
        return "document_mapping_not_reciprocal", None
    if s.doc not in ordered[0] or u.doc not in ordered[1]:
        return "nonmonotone_document_anchors", None
    sb, ub = soc.bracket(s), ud.bracket(u)
    if sb is None or ub is None:
        return "not_bracketed_in_both_documents", None
    shift = u.number - s.number
    if any(y - x != shift for x, y in zip(sb, ub)):
        return "inconsistent_local_offset", None
    if max(s.number - sb[0], sb[1] - s.number) > MAX_DISTANCE:
        return "distant_anchors", None
    anchors = []
    for a, b in zip(sb, ub):
        left, right = soc.one(s.doc, a), ud.one(u.doc, b)
        if (not left or not right or soc.paired.get(left.id) != right.id
                or ud.paired.get(right.id) != left.id or not left.text or left.text != right.text):
            return "anchors_not_strictly_matched", None
        anchors.append((left, right))
    for n in range(sb[0], sb[1] + 1):
        if soc.one(s.doc, n) is None or ud.one(u.doc, n + shift) is None:
            return "gap_or_duplicate_in_window", None
    neighbors = []
    for step in (-1, 1):
        left, right = soc.one(s.doc, s.number + step), ud.one(u.doc, u.number + step)
        if left and right and left.text and left.text == right.text:
            neighbors.append((step, left, right, left.number in sb))
    if not neighbors:
        return "no_exact_immediate_neighbor", None
    return None, (anchors, neighbors, shift)


def discover_sentences(db, emit):
    """Emit links from unmapped SemOntoCor sentences to SynTagRus. Both graphs remain read-only."""
    ud, soc = Corpus(db, "ud"), Corpus(db, "semontocor")
    for sent in soc.units.values():
        root = _root(db, sent)
        partner = ud.units.get(root)
        if partner and sent.doc is not None and partner.doc is not None:
            soc.anchor(sent, partner)
            ud.anchor(partner, sent)
    ordered = _ordered_docs(soc, ud), _ordered_docs(ud, soc)
    skip = Counter()
    pairs = known = emitted = extra_neighbors = 0
    for key in sorted(soc.by_text.keys() & ud.by_text.keys()):
        ss, us = soc.by_text[key], ud.by_text[key]
        for s in ss:
            for u in us:
                pairs += 1
                if soc.paired.get(s.id) == u.id:
                    known += 1
                    continue
                if len(ss) != 1 or len(us) != 1:
                    skip["repeated_sentence_text"] += 1
                    continue
                if s.text != u.text:
                    skip["case_sensitive_text_differs"] += 1
                    continue
                if _root(db, s) != s.id or _root(db, u) != u.id or u.id in ud.paired:
                    skip["already_aligned_or_inactive"] += 1
                    continue
                reason, context = _context(soc, ud, s, u, ordered)
                if reason:
                    skip[reason] += 1
                    continue
                anchors, neighbors, shift = context
                evidence = {
                    "rule": RULE, "normalization": "NFC-collapse-whitespace-case-sensitive",
                    "normalized_text_sha256": sha256(s.text.encode("utf-8")).hexdigest(),
                    "semontocor": _record(db, s, "semontocor"), "ud": _record(db, u, "ud"),
                    "ud_minus_semontocor_position": shift, "max_anchor_distance": MAX_DISTANCE,
                    "anchors": [{"active_id": b.id, "semontocor": _record(db, a, "semontocor"),
                                 "ud": _record(db, b, "ud")} for a, b in anchors],
                    "matching_neighbors": [{"offset": step, "semontocor_id": a.id, "ud_id": b.id,
                                             "is_anchor": is_anchor} for step, a, b, is_anchor in neighbors],
                }
                emit(PREDICATE, s.id, u.id, evidence)
                emitted += 1
                extra_neighbors += int(any(not n[3] for n in neighbors))
    return {"rule": RULE, "text_equal_pairs_casefolded": pairs, "previously_merged": known,
            "candidate_pairs": pairs - known, "emitted": emitted,
            "with_additional_nonanchor_neighbor": extra_neighbors, "skipped": dict(sorted(skip.items()))}
