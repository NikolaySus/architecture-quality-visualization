"""Build an active text graph and keep the source layers available for replay."""

from bisect import bisect_left
from collections import Counter, defaultdict
import json
from pathlib import PurePosixPath
import re
import sqlite3
import unicodedata

from .storage import json_text
from .text import word_matches
from .warehouse import lexical_key, stable_id


RULE = "minimal-text-units-v1"
SOC_ID = re.compile(r"(.*)_(\d+)\.svg", re.I)
SYNTAGRUS_ID = re.compile(r"(.*?\.xml)_(\d+)", re.I)
LOT = re.compile(r"\[([^:\[\]]+):\s*([^\[\]]*)\]")

GRAPH_SCHEMA = """
CREATE TABLE graph_entity(
 id TEXT PRIMARY KEY, source TEXT REFERENCES source_snapshot(source), kind TEXT NOT NULL,
 namespace TEXT NOT NULL, local_id TEXT NOT NULL, label TEXT NOT NULL, attributes TEXT NOT NULL
);
CREATE TABLE graph_relation(
 id TEXT PRIMARY KEY, subject_id TEXT NOT NULL REFERENCES graph_entity(id),
 predicate TEXT NOT NULL, object_id TEXT NOT NULL REFERENCES graph_entity(id),
 source TEXT NOT NULL REFERENCES source_snapshot(source), file TEXT NOT NULL, record TEXT NOT NULL,
 rule TEXT NOT NULL, attributes TEXT NOT NULL, native_id TEXT REFERENCES fact_relation(id)
);
CREATE TABLE text_root(
 id TEXT PRIMARY KEY REFERENCES graph_entity(id), basis_id TEXT NOT NULL REFERENCES entity(id),
 match_key TEXT, rule TEXT NOT NULL
) WITHOUT ROWID;
CREATE TABLE text_token(
 id TEXT PRIMARY KEY REFERENCES graph_entity(id), root_id TEXT NOT NULL REFERENCES text_root(id),
 position INTEGER NOT NULL, start INTEGER NOT NULL, end INTEGER NOT NULL,
 CHECK(start>=0 AND start<end)
) WITHOUT ROWID;
CREATE TABLE text_unit(
 unit_id TEXT PRIMARY KEY REFERENCES entity(id), root_id TEXT REFERENCES text_root(id),
 active_id TEXT REFERENCES graph_entity(id), status TEXT NOT NULL, source_start INTEGER, source_end INTEGER,
 start INTEGER, end INTEGER, document TEXT, document_position INTEGER,
 CHECK((start IS NULL AND end IS NULL) OR (start>=0 AND start<end))
) WITHOUT ROWID;
CREATE TABLE text_member(
 unit_id TEXT NOT NULL REFERENCES text_unit(unit_id), token_id TEXT NOT NULL REFERENCES text_token(id),
 position INTEGER NOT NULL, PRIMARY KEY(unit_id,position)
) WITHOUT ROWID;
"""


def position(row):
    if row["source"] == "ud" and row["namespace"] == "ud:ru_syntagrus":
        match = SYNTAGRUS_ID.fullmatch(row["local_id"])
        if match:
            return match[1], int(match[2])
    if row["source"] == "semontocor":
        path = PurePosixPath(row["local_id"])
        match = SOC_ID.fullmatch(path.name)
        if match:
            return (path.parent / match[1]).as_posix(), int(match[2])
    raw = json.loads(row["attributes"])
    document = raw.get("document_id")
    return document, raw.get("document_position")


def sentence_pairs(connection):
    """Use unique windows in both collections, including corresponding boundaries."""
    signatures = {}
    for source in ("ud", "semontocor"):
        by_doc = defaultdict(dict)
        for row in connection.execute("""
          SELECT * FROM entity INDEXED BY entity_filter WHERE source=? AND kind='sentence'
          AND (source<>'ud' OR namespace='ud:ru_syntagrus')
        """, (source,)):
            pattern = SYNTAGRUS_ID if source == "ud" else SOC_ID
            if not pattern.fullmatch(PurePosixPath(row["local_id"]).name):
                continue
            document, number = position(row)
            text = lexical_key(row["label"]) if row["label"] != row["local_id"] else ""
            rows = by_doc[document]
            # A duplicated position is an occupied but unusable neighbor.
            rows[number] = ("", None) if number in rows else (text, row["id"])
        by_window = defaultdict(list)
        for rows in by_doc.values():
            first, last = min(rows), max(rows)
            for number, (text, identifier) in rows.items():
                before = rows.get(number - 1, ("", None))[0]
                after = rows.get(number + 1, ("", None))[0]
                if text and ((before and after) or (number == first and after)
                             or (number == last and before)):
                    by_window[before or None, text, after or None].append(identifier)
        signatures[source] = by_window
    ud, soc = signatures["ud"], signatures["semontocor"]
    return {ud[key][0]: (soc[key][0], key) for key in ud.keys() & soc.keys()
            if len(ud[key]) == len(soc[key]) == 1}


def characters(text, collapse=False):
    """Return normalized characters and the source boundaries of each character."""
    chars, starts, ends = [], [], []
    start = 0
    while start < len(text):
        end = start + 1
        while end < len(text) and unicodedata.category(text[end]).startswith("M"):
            end += 1
        for char in unicodedata.normalize("NFC", text[start:end]).casefold():
            if char.isspace():
                if collapse and chars:
                    if chars[-1] != " ":
                        chars.append(" ")
                        starts.append(start)
                        ends.append(end)
                    else:
                        ends[-1] = end
            else:
                chars.append(char)
                starts.append(start)
                ends.append(end)
        start = end
    if collapse and chars and chars[-1] == " ":
        chars.pop()
        starts.pop()
        ends.pop()
    return "".join(chars), starts, ends


def compact(text):
    return "".join(unicodedata.normalize("NFC", text).casefold().split())


def from_normalized(starts, ends, left, right):
    if not 0 <= left < right <= len(starts):
        return None
    if (left and starts[left] == starts[left - 1]) or (right < len(starts) and ends[right - 1] == ends[right]):
        return None
    return starts[left], ends[right - 1]


def coordinate_map(source, target):
    if source == target:
        return lambda start, end: (start, end)
    text, starts, ends = characters(source)
    projected, new_starts, new_ends = characters(target)
    if text != projected:
        return lambda start, end: None
    left = {point: i for i, point in reversed(list(enumerate(starts)))}
    right = {point: i + 1 for i, point in enumerate(ends)}

    def span(start, end):
        while start < end and source[start].isspace():
            start += 1
        while end > start and source[end - 1].isspace():
            end -= 1
        if start in left and end in right:
            return from_normalized(new_starts, new_ends, left[start], right[end])
        return None

    return span


def unique_literal(label, normalized):
    text, starts, ends = normalized
    key = lexical_key(label)
    if not key:
        return None
    positions = []
    for match in re.finditer(r"(?=" + re.escape(key) + r")", text):
        start, end = match.start(), match.start() + len(key)
        if start and key[0].isalnum() and text[start - 1].isalnum():
            continue
        if end < len(text) and key[-1].isalnum() and text[end].isalnum():
            continue
        span = from_normalized(starts, ends, start, end)
        if span:
            positions.append(span)
    return positions[0] if len(positions) == 1 else None


def children(connection, owner, predicates):
    parameters = ",".join("?" for _ in predicates)
    return connection.execute(f"""
      SELECT e.* FROM fact_relation f INDEXED BY relation_subject
      CROSS JOIN entity e ON e.id=f.object_id WHERE f.subject_id=? AND f.predicate IN ({parameters})
    """, (owner, *predicates))


def native_parts(connection, root):
    if root["source"] == "ud":
        return list({row["id"]: row for row in children(connection, root["id"], ("text:contains",))}.values())
    if root["source"] == "framebank":
        return list({row["id"]: row for row in children(connection, root["id"], ("framebank:has_element",))}.values())
    predicates = ("semontocor:surface_fragment", "amr:surface_fragment",
                  "text:contains_fragment", "text:contains_word")
    found = {}
    todo = [root["id"]]
    while todo:
        for row in children(connection, todo.pop(), predicates):
            if row["id"] in found:
                continue
            found[row["id"]] = row
            if row["kind"] == "surface_fragment":
                todo.append(row["id"])
    return list(found.values())


def token_coordinates(parts, text):
    """Use physical CoNLL-U tokens and retain empty nodes as off-text annotations."""
    data = [(row["id"], row["label"], json.loads(row["attributes"])["raw"]) for row in parts]
    integers = sorted((t for t in data if isinstance(t[2]["id"], int)), key=lambda t: t[2]["id"])
    ranges = sorted((t for t in data if isinstance(t[2]["id"], list) and t[2]["id"][1] == "-"),
                    key=lambda t: t[2]["id"][0])
    result = {}
    normalized, starts, ends = characters(text)

    def place(items):
        if "".join(compact(form) for _, form, _ in items) != normalized:
            return False
        index = 0
        for identifier, form, _ in items:
            end = index + len(compact(form))
            span = from_normalized(starts, ends, index, end)
            if span:
                result[identifier] = span
            index = end
        return True

    if ranges:
        by_start = {raw["id"][0]: (identifier, form, raw) for identifier, form, raw in ranges}
        physical = []
        end = 0
        for item in integers:
            index = item[2]["id"]
            if index in by_start:
                physical.append(by_start[index])
                end = by_start[index][2]["id"][2]
            elif index > end:
                physical.append(item)
        if place(physical):
            for identifier, _, raw in ranges:
                bounds = result.get(identifier)
                if bounds:
                    lo, hi = raw["id"][::2]
                    members = [t for t in integers if lo <= t[2]["id"] <= hi]
                    if "".join(compact(t[1]) for t in members) == compact(text[slice(*bounds)]):
                        _, inner_starts, inner_ends = characters(text[slice(*bounds)])
                        left = 0
                        for member, form, _ in members:
                            right = left + len(compact(form))
                            span = from_normalized(inner_starts, inner_ends, left, right)
                            if span:
                                result[member] = bounds[0] + span[0], bounds[0] + span[1]
                            left = right
            return result
    # Some snapshots contain a range whose form does not fit the published text.
    place(integers)
    return result


def slot_coordinates(annotation, text):
    pieces, slots = [], {}
    previous = offset = 0
    for slot in LOT.finditer(annotation):
        prefix, value = annotation[previous:slot.start()], slot[2].strip()
        start = offset + len(prefix)
        offset = start + len(value)
        slots[slot.start()] = (start, offset)
        pieces.extend((prefix, value))
        previous = slot.end()
    annotation_text = "".join([*pieces, annotation[previous:]])
    convert = coordinate_map(annotation_text, text)
    return {key: convert(*span) for key, span in slots.items() if span[0] < span[1]}


def fallback_spans(text, start, end):
    position = start
    for word in word_matches(text[start:end]):
        lo, hi = start + word.start(), start + word.end()
        yield from ((i, i + 1) for i in range(position, lo) if not text[i].isspace())
        yield lo, hi
        position = hi
    yield from ((i, i + 1) for i in range(position, end) if not text[i].isspace())


def segmentation(text, units):
    cuts = {0, len(text)}
    base = []
    for row, bounds, _ in units:
        if bounds:
            cuts.update(bounds)
            if row["kind"] in ("token", "multiword_token", "word_occurrence"):
                base.append(bounds)
    previous = 0
    for lo, hi in sorted(base):
        if lo > previous:
            for span in fallback_spans(text, previous, lo):
                cuts.update(span)
        previous = max(previous, hi)
    for span in fallback_spans(text, previous, len(text)):
        cuts.update(span)
    ordered = sorted(cuts)
    result = []
    for lo, hi in zip(ordered, ordered[1:]):
        while lo < hi and text[lo].isspace():
            lo += 1
        while hi > lo and text[hi - 1].isspace():
            hi -= 1
        if hi > lo:
            result.append((lo, hi))
    return result


def source_text(root, parts):
    raw = json.loads(root["attributes"]).get("raw", {})
    if root["source"] == "framebank":
        return raw.get("Example", "") or ""
    if root["source"] == "ud" and not raw.get("text"):
        tokens = []
        for row in parts:
            token = json.loads(row["attributes"])["raw"]
            if isinstance(token["id"], int):
                tokens.append(token)
        return "".join(str(t["form"]) + ("" if (t.get("misc") or {}).get("SpaceAfter") == "No" else " ")
                       for t in sorted(tokens, key=lambda t: t["id"])).rstrip()
    return "" if root["label"] == root["local_id"] else root["label"]


def collect_units(parts, root, text, canonical):
    convert = coordinate_map(text, canonical)
    source = root["source"]
    ud_spans = token_coordinates(parts, text) if source == "ud" else {}
    annotation = json.loads(root["attributes"]).get("raw", {}).get("annot_utt") or ""
    slots = slot_coordinates(annotation, text) if source == "amr" and annotation else {}
    normalized = None
    for row in parts:
        attrs = json.loads(row["attributes"])
        original = None
        if row["kind"] in ("token", "multiword_token"):
            original = ud_spans.get(row["id"])
        elif "start" in attrs and "end" in attrs:
            original = (attrs["start"], attrs["end"])
        else:
            slot = attrs.get("raw", {}).get("annotation_start")
            if slot is not None:
                original = slots.get(slot)
            else:
                if normalized is None:
                    normalized = characters(text, collapse=True)
                original = unique_literal(row["label"], normalized)
        bounds = None
        if original and 0 <= original[0] < original[1] <= len(text):
            bounds = convert(*original)
        yield row, bounds, original


def materialize_root(connection, roots, match, diagnostics):
    part_lists = [native_parts(connection, root) for root in roots]
    texts = [source_text(root, parts) for root, parts in zip(roots, part_lists)]
    basis = roots[0]
    root_id = basis["id"]
    kind = "sentence" if basis["kind"] == "sentence" else "text"
    if basis["source"] == "framebank":
        root_id = stable_id(RULE, "framebank-text", root_id)
    source = basis["source"] if len(roots) == 1 else None
    text = texts[0]
    attrs = json_text({"rule": RULE, "basis_id": basis["id"]})
    connection.execute("INSERT INTO graph_entity VALUES(?,?,?,?,?,?,?)",
                       (root_id, source, kind, basis["namespace"], basis["local_id"], text or basis["label"], attrs))
    connection.execute("INSERT INTO text_root VALUES(?,?,?,?)",
                       (root_id, basis["id"], json_text(match) if match else None, RULE))
    for root, source_label in zip(roots, texts):
        src = root["source"]
        doc, number = position(root)
        diagnostics[src]["original_vertices"] += 1
        diagnostics[src]["roots"] += 1
        diagnostics[src]["sentence_matches"] += int(match is not None)
        original = (0, len(source_label)) if source_label else (None, None)
        canonical = (0, len(text)) if text else (None, None)
        active = root["id"] if src == "framebank" else root_id
        connection.execute("INSERT INTO text_unit VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (root["id"], root_id, active, "root", *original, *canonical, doc, number))
    units = [item for root, parts, label in zip(roots, part_lists, texts)
             for item in collect_units(parts, root, label, text)]
    spans = segmentation(text, units)
    # Reuse native UD token IDs when their full interval survives.
    reusable = {}
    for row, bounds, _ in sorted(units, key=lambda item: item[0]["id"]):
        if bounds and row["source"] == "ud" and row["kind"] == "token":
            reusable.setdefault(bounds, row["id"])
    origin = connection.execute("""
      SELECT file,record FROM entity_evidence WHERE entity_id=? AND source=? ORDER BY file,record LIMIT 1
    """, (basis["id"], basis["source"])).fetchone()
    # Native evidence is present for all warehouse roots created by an adapter.
    file, record = origin if origin else (basis["namespace"], basis["local_id"])
    version = stable_id(text)
    token_ids = []
    graph_tokens, text_tokens, relations = [], [], []
    for index, (lo, hi) in enumerate(spans):
        identifier = reusable.get((lo, hi)) or stable_id(RULE, "token", root_id, version, lo, hi)
        token_ids.append(identifier)
        graph_tokens.append((identifier, source, "token", "text", f"{basis['local_id']}/{lo}:{hi}",
                             text[lo:hi], json_text({"root_id": root_id, "start": lo, "end": hi, "position": index})))
        text_tokens.append((identifier, root_id, index, lo, hi))
        relations.append((stable_id(RULE, "contains", root_id, identifier), root_id, "text:contains", identifier,
                          basis["source"], file, record, RULE, "{}", None))
    connection.executemany("INSERT INTO graph_entity VALUES(?,?,?,?,?,?,?)", graph_tokens)
    connection.executemany("INSERT INTO text_token VALUES(?,?,?,?,?)", text_tokens)
    connection.executemany("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?,?)", relations)
    diagnostics[basis["source"]]["canonical_roots"] += 1
    diagnostics[basis["source"]]["canonical_tokens"] += len(spans)
    diagnostics[basis["source"]]["containment_edges"] += len(spans)
    starts = [lo for lo, _ in spans]
    records, members = [], []
    single_sources = defaultdict(set)
    for row, bounds, original in units:
        src, identifier = row["source"], row["id"]
        diagnostics[src]["original_vertices"] += 1
        native_id = json.loads(row["attributes"]).get("raw", {}).get("id")
        empty = isinstance(native_id, list) and native_id[1] == "."
        status, active_id = ("empty", None) if empty else ("unresolved", None)
        if bounds:
            lo, hi = bounds
            first, end = bisect_left(starts, lo), bisect_left(starts, hi)
            selected = token_ids[first:end]
            if len(selected) == 1 and spans[first] == bounds:
                status, active_id = "single", selected[0]
            elif selected and spans[first][0] == lo and spans[end - 1][1] == hi:
                status = "group"
                members.extend((identifier, member, i) for i, member in enumerate(selected))
        # FrameBank elements remain semantic/syntactic annotation objects.
        if row["kind"] == "construction_element":
            if active_id:
                members.append((identifier, active_id, 0))
            active_id = identifier
        elif active_id:
            single_sources[active_id].add(src)
        diagnostics[src][status] += 1
        records.append((identifier, root_id, active_id, status,
                        *(original or (None, None)), *(bounds or (None, None)), None, None))
    for sources in single_sources.values():
        if len(sources) > 1:
            for src in sources:
                diagnostics[src]["shared_tokens"] += 1
    connection.executemany("INSERT INTO text_unit VALUES(?,?,?,?,?,?,?,?,?,?)", records)
    connection.executemany("INSERT INTO text_member VALUES(?,?,?)", members)
    if basis["source"] == "framebank":
        connection.execute("INSERT INTO graph_relation VALUES(?,?,?,?,?,?,?,?,?,?)",
                           (stable_id(RULE, "example-text", basis["id"], root_id), basis["id"],
                            "framebank:example_text", root_id, "framebank", file, record, RULE, "{}", None))


def project_text(connection, snapshots):
    """Materialize the public graph alongside the original assertions and vertices."""
    connection.row_factory = sqlite3.Row
    connection.executescript(GRAPH_SCHEMA)
    connection.execute("""
      INSERT INTO graph_entity
      SELECT * FROM entity WHERE kind NOT IN ('document','sentence','token','multiword_token','word_occurrence','surface_fragment')
      ORDER BY id
    """)
    pairs = sentence_pairs(connection)
    secondary = {other for other, _ in pairs.values()}
    diagnostics = {source: Counter() for source in snapshots}
    documents = connection.execute("SELECT source,count(*) FROM entity WHERE kind='document' GROUP BY source")
    for source, count in documents:
        diagnostics[source]["documents_archived"] = count
        diagnostics[source]["original_vertices"] += count
    connection.execute("""
      INSERT INTO text_unit(unit_id,status,document)
      SELECT id,'document',local_id FROM entity WHERE kind='document' ORDER BY id
    """)
    roots = connection.execute("""
      SELECT * FROM entity WHERE kind='sentence'
      OR (source='ruwordnet' AND kind='surface_fragment' AND json_extract(attributes,'$.role')='source_field')
      OR (source='framebank' AND kind='example')
      ORDER BY id
    """)
    for i, root in enumerate(roots, 1):
        if root["id"] in secondary:
            continue
        if root["source"] == "framebank" and not source_text(root, []).strip():
            diagnostics["framebank"]["examples_without_text"] += 1
            continue
        layers, match = [root], None
        if root["id"] in pairs:
            identifier, match = pairs[root["id"]]
            layers.append(connection.execute("SELECT * FROM entity WHERE id=?", (identifier,)).fetchone())
        materialize_root(connection, layers, match, diagnostics)
        if i % 20000 == 0:
            print(f"  Text roots {i}", flush=True)
    # A published object can survive without an owner after editorial exclusions.
    connection.execute("""
      INSERT OR IGNORE INTO text_unit(unit_id,status)
      SELECT id,'unresolved' FROM entity WHERE kind IN ('token','multiword_token','word_occurrence','surface_fragment')
    """)
    for source, count in connection.execute("""
      SELECT e.source,count(*) FROM text_unit u JOIN entity e ON e.id=u.unit_id
      WHERE u.status='unresolved' AND u.root_id IS NULL GROUP BY e.source
    """):
        diagnostics[source]["unresolved"] += count
        diagnostics[source]["original_vertices"] += count
    connection.executescript("""
      CREATE INDEX text_token_order ON text_token(root_id,position);
      CREATE INDEX text_unit_active ON text_unit(active_id,unit_id);
      CREATE INDEX text_unit_root ON text_unit(root_id,unit_id);
      CREATE INDEX text_member_token ON text_member(token_id,unit_id);
    """)
    print("  Project original edges onto resolved endpoints", flush=True)
    connection.execute("""
      INSERT INTO graph_relation
      SELECT f.id,coalesce(a.active_id,f.subject_id),f.predicate,coalesce(b.active_id,f.object_id),
             f.source,f.file,f.record,f.rule,f.attributes,f.id
      FROM fact_relation f
      LEFT JOIN text_unit a ON a.unit_id=f.subject_id
      LEFT JOIN text_unit b ON b.unit_id=f.object_id
      WHERE f.predicate NOT IN ('text:contains','text:contains_word','text:contains_fragment',
                                'semontocor:surface_fragment','amr:surface_fragment','ud:multiword_member')
      AND (a.unit_id IS NULL OR a.active_id IS NOT NULL)
      AND (b.unit_id IS NULL OR b.active_id IS NOT NULL)
      ORDER BY f.id
    """)
    connection.executescript("""
      CREATE INDEX graph_filter ON graph_entity(source,kind,label);
      CREATE INDEX graph_local_id ON graph_entity(local_id);
      CREATE INDEX graph_subject ON graph_relation(subject_id,predicate);
      CREATE INDEX graph_object ON graph_relation(object_id,predicate);
      CREATE INDEX graph_source ON graph_relation(source,predicate);
    """)
    validation = connection.execute("""
      SELECT u.unit_id FROM text_unit u JOIN entity e ON e.id=u.unit_id
      WHERE u.status='single' AND e.kind<>'construction_element'
      AND NOT EXISTS(SELECT 1 FROM text_token t WHERE t.id=u.active_id
                     AND t.root_id=u.root_id AND t.start=u.start AND t.end=u.end)
      LIMIT 1
    """).fetchone()
    if validation:
        raise ValueError(f"Unverified single-token projection: {validation[0]}")
    bad_group = connection.execute("""
      SELECT u.unit_id FROM text_member m JOIN text_unit u ON u.unit_id=m.unit_id
      JOIN text_token t ON t.id=m.token_id
      WHERE u.root_id<>t.root_id OR t.start<u.start OR t.end>u.end
      LIMIT 1
    """).fetchone()
    if bad_group:
        raise ValueError(f"Token outside an original text group: {bad_group[0]}")
    documentless = connection.execute("""
      SELECT 1 FROM graph_entity WHERE kind IN ('document','multiword_token','word_occurrence','surface_fragment') LIMIT 1
    """).fetchone()
    if documentless:
        raise ValueError("Text projection retained an original text kind in the active graph")
    native_counts = {table: connection.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
                     for table in ("entity", "fact_relation")}
    connection.row_factory = None
    return {"version": RULE, "sentence_pairs": len(pairs),
            "boundary_pairs": sum(key[0] is None or key[2] is None for _, key in pairs.values()),
            "source_counts": {source: dict(counts) for source, counts in diagnostics.items()},
            "native_counts": native_counts}
