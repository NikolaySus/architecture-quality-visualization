"""Verify sentence, token and contextual lemma evidence against pinned source files."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from functools import cache
from hashlib import sha256
import io
from itertools import chain
import json
import xml.etree.ElementTree as ET

from .correspondences import _identity, _layer, _logical_digest
from .context_correspondence import CONTEXT_LEMMA, SAME_TOKEN
from .queries import connect
from .sentence_correspondence import MAX_DISTANCE, PREDICATE, RULE, surface
from .storage import safe_target
from .tensor_export import _generation_key
from .text_projection import SOC_ID, SYNTAGRUS_ID
from .warehouse import lexical_key, stable_id


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _published_labels(source, data):
    if source == "semontocor":
        ns = {"s": "http://www.w3.org/2000/svg"}
        graphs = ET.fromstring(data).findall(".//s:g[@class='graph']", ns)
        _require(len(graphs) == 1, "Expected one Graphviz graph")
        return {"graph": " ".join("".join(t.itertext()) for t in graphs[0].findall("s:text", ns))}
    # Read original sentence metadata in either order. Ignore token-level columns.
    labels, meta = {}, {}
    stream = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig")
    for line in chain(stream, ("\n",)):
        if line.startswith("#"):
            key, separator, value = line[1:].rstrip("\r\n").partition("=")
            key = key.strip()
            if separator and key in ("sent_id", "text"):
                _require(key not in meta, "Repeated CoNLL-U sentence metadata")
                meta[key] = value.strip() if key == "sent_id" else value.removeprefix(" ")
        if not line.strip() and meta:
            if "sent_id" in meta and "text" in meta:
                _require(meta["sent_id"] not in labels, "Duplicate CoNLL-U sentence ID")
                labels[meta["sent_id"]] = meta["text"]
            meta.clear()
    return labels


@contextmanager
def _source_inputs(workspace):
    generation = workspace.generation()
    _require(generation, "No active graph generation")
    database = workspace.database(generation)
    sources = ("semontocor", "ud")
    files = Counter()
    with connect(database) as db, _layer(database) as layer:
        _require(_identity(db) == _generation_key(generation), "Graph does not match active generation")
        _require(layer is not None,
                 "Для текущего поколения отсутствует совместимый слой. Выполните команду correspondences.")
        fingerprint = layer.execute("SELECT value FROM metadata WHERE key='sha256'").fetchone()
        _require(fingerprint and _logical_digest(layer) == fingerprint[0], "Correspondence layer digest mismatch")
        payloads, inventories, snapshots = {}, {}, {}
        for source in sources:
            snapshot_id = generation["inputs"]["snapshots"].get(source)
            frozen = db.execute("SELECT snapshot_id,manifest FROM source_snapshot WHERE source=?", (source,)).fetchone()
            if not snapshot_id and not frozen:
                continue
            _require(frozen and frozen[0] == snapshot_id, f"Graph snapshot mismatch for {source}")
            safe_target(workspace.root / "snapshots" / source, snapshot_id)
            path, manifest = workspace.snapshot(source, snapshot_id)
            _require(manifest and manifest == json.loads(frozen[1]) and manifest["id"] == snapshot_id
                     and manifest["source"] == source, f"Snapshot manifest mismatch for {source}")
            payloads[source], snapshots[source] = path / "payload", snapshot_id
            inventories[source] = {f["path"]: f for f in manifest["files"]}

        def read_bytes(source, file):
            info = inventories.get(source, {}).get(file)
            _require(info, f"Unregistered source file: {file}")
            data = safe_target(payloads[source], file).read_bytes()
            _require(len(data) == info["size"] and sha256(data).hexdigest() == info["sha256"],
                     f"Source file digest mismatch: {file}")
            files[source] += 1
            return data

        yield db, layer, read_bytes, files, {"generation": generation["id"],
            "graph_sha256": generation["fingerprints"]["graph"], "correspondences_sha256": fingerprint[0],
            "snapshots": snapshots}


def validate_source_sentences(workspace):
    """Check every published sentence link against files of the exact generating snapshots."""
    sources = ("semontocor", "ud")
    totals = Counter()
    with _source_inputs(workspace) as (db, layer, read_bytes, files, manifest):
        @cache
        def labels(source, file):
            return _published_labels(source, read_bytes(source, file))

        @cache
        def native(source, identifier):
            row = db.execute("""SELECT e.local_id,e.namespace,u.active_id FROM entity e
                JOIN text_unit u ON u.unit_id=e.id WHERE e.id=? AND e.source=?
                AND e.kind='sentence' AND u.status='root'""", (identifier, source)).fetchone()
            _require(row and row["namespace"] == ("ud:ru_syntagrus" if source == "ud" else "semontocor"),
                     f"Missing native sentence: {identifier}")
            local = row["local_id"]
            coordinate = (SYNTAGRUS_ID if source == "ud" else SOC_ID).fullmatch(local)
            _require(coordinate and stable_id(source, row["namespace"], "sentence", local) == identifier,
                     f"Invalid native sentence identity: {local}")
            records = [dict(r) for r in db.execute("""SELECT file,record,rule FROM entity_evidence
                WHERE entity_id=? AND source=? ORDER BY file,record,rule""", (identifier, source))]
            values = set()
            for record in records:
                file, key = record["file"], record["record"]
                _require((key == local if source == "ud" else file == local and key == "graph"),
                         f"Native record does not identify sentence: {local}")
                raw = labels(source, file).get(key)
                _require(raw is not None, f"Missing sentence {key!r} in {file}")
                values.add(raw)
            _require(len(values) == 1, f"Expected one native text for {local}")
            receipt = {"native_id": identifier, "local_id": local, "document": coordinate[1],
                       "position": int(coordinate[2]), "records": records}
            return receipt, values.pop(), row["active_id"]

        def pair(ids, evidence=None):
            pair_records = [native(src, id_) for src, id_ in zip(sources, ids)]
            if evidence is not None:
                _require(all(r[0] == evidence.get(src) for src, r in zip(sources, pair_records)),
                         f"Source evidence differs for {ids}")
            text = surface(pair_records[0][1])
            _require(text and text == surface(pair_records[1][1]), f"Source texts differ for {ids}")
            return pair_records, text

        for row in layer.execute("""SELECT e.id,e.evidence,a.id,b.id,p.rule FROM edge e
                JOIN node a ON e.subject=a.axis JOIN node b ON e.object=b.axis
                JOIN predicate p ON p.axis=e.predicate WHERE p.name=? ORDER BY e.id""", (PREDICATE,)):
            edge_id, raw_evidence, a, b, rule = row
            ev = json.loads(raw_evidence)
            _require(rule == ev["rule"] == RULE and ev["normalization"] == "NFC-collapse-whitespace-case-sensitive"
                     and edge_id == stable_id("correspondence", rule, PREDICATE, a, b),
                     f"Unexpected sentence assertion: {edge_id}")
            records, text = pair((a, b), ev)
            _require([r[2] for r in records] == [a, b] and sha256(text.encode()).hexdigest() == ev["normalized_text_sha256"],
                     f"Candidate identity or surface digest differs: {edge_id}")
            left, right = (r[0]["position"] for r in records)
            _require(right - left == ev["ud_minus_semontocor_position"] and ev["max_anchor_distance"] == MAX_DISTANCE,
                     f"Invalid contextual offset: {edge_id}")
            anchors = {}
            for anchor in ev["anchors"]:
                ids = tuple(anchor[src]["native_id"] for src in sources)
                witness, _ = pair(ids, anchor)
                step = witness[0][0]["position"] - left
                _require(0 < abs(step) <= MAX_DISTANCE and witness[1][0]["position"] - right == step
                         and all(x[0]["document"] == y[0]["document"] for x, y in zip(witness, records))
                         and witness[0][2] == witness[1][2] == anchor["active_id"] == ids[1],
                         f"Invalid native anchor: {edge_id}")
                anchors[step] = ids
            _require(len(ev["anchors"]) == len(anchors) == 2 and min(anchors) < 0 < max(anchors),
                     f"Expected two bracketing anchors: {edge_id}")
            steps = set()
            for neighbor in ev["matching_neighbors"]:
                ids = neighbor["semontocor_id"], neighbor["ud_id"]
                witness, _ = pair(ids)
                step = neighbor["offset"]
                _require(step in (-1, 1) and step not in steps and
                         all(x[0]["document"] == y[0]["document"] and x[0]["position"] - y[0]["position"] == step
                             for x, y in zip(witness, records)) and neighbor["is_anchor"] == (anchors.get(step) == ids),
                         f"Invalid immediate neighbor: {edge_id}")
                steps.add(step)
            _require(steps, f"Missing immediate neighbor: {edge_id}")
            totals.update(sentences=1, anchor_uses=len(anchors), neighbor_uses=len(steps),
                          equal_before_normalization=int(records[0][1] == records[1][1]))
    return {**manifest, "files_verified": dict(files),
            "sentences": totals["sentences"], "anchor_uses": totals["anchor_uses"], "neighbor_uses": totals["neighbor_uses"],
            "equal_before_normalization": totals["equal_before_normalization"]}


def _context_claims(layer):
    query = """SELECT p.name,s.id,o.id,o.label,e.evidence FROM edge e JOIN predicate p ON p.axis=e.predicate
        JOIN node s ON s.axis=e.subject JOIN node o ON o.axis=e.object WHERE p.name IN (?,?) ORDER BY e.id"""
    for kind, subject, target, label, data in layer.execute(query, (CONTEXT_LEMMA, SAME_TOKEN)):
        ev = json.loads(data)
        supports = ev.get("supports", [ev])
        _require(supports, "Missing native witness for a correspondence")
        for witness in supports:
            _require(witness["soc_token_id"] == subject and (
                kind == CONTEXT_LEMMA or witness["ud_token_id"] == target), "Wrong context endpoints")
            yield kind, target, label, witness
    for soc, ud, data in layer.execute("SELECT soc,ud,evidence FROM conflict ORDER BY soc,ud,evidence"):
        ev = json.loads(data)
        _require(ev["soc_token_id"] == soc and ev["ud_token_id"] == ud, "Wrong conflict endpoints")
        yield "conflict", None, None, ev


def _ud_token_rows(data, wanted):
    """Read the requested original CoNLL-U records independently of the import adapter."""
    meta, rows = {}, []
    with io.TextIOWrapper(io.BytesIO(data), encoding="utf-8-sig") as stream:
        for raw in chain(stream, ("\n",)):
            line = raw.rstrip("\r\n")
            if line.startswith("#"):
                key, sep, value = line[1:].partition("=")
                key = key.strip()
                if sep and key in ("sent_id", "text"):
                    _require(key not in meta, "Repeated CoNLL-U sentence metadata")
                    meta[key] = value.strip() if key == "sent_id" else value.removeprefix(" ")
            elif line:
                rows.append(line)
            else:
                sent = meta.get("sent_id")
                for token in rows:
                    token_id, _, _ = token.partition("\t")
                    record = f"{sent}/token/{token_id}"
                    if record in wanted:
                        fields = token.split("\t")
                        _require(len(fields) == 10 and token_id.isdecimal() and "text" in meta,
                                 f"Invalid published CoNLL-U record {record}")
                        yield record, sent, token_id, meta["text"], fields[1], fields[2], fields[5]
                meta.clear()
                rows.clear()


def _slice(text, bounds):
    _require(isinstance(bounds, list) and len(bounds) == 2 and all(type(i) is int for i in bounds)
             and 0 <= bounds[0] < bounds[1] <= len(text), "Invalid native word interval")
    return text[bounds[0]:bounds[1]]


def validate_source_context(workspace):
    """Verify every token/lemma witness and conflict; distinguish old and newly aligned roots."""
    scopes = {key: Counter() for key in (CONTEXT_LEMMA, SAME_TOKEN, "conflict")}
    ud_files, soc_files = defaultdict(lambda: defaultdict(list)), defaultdict(list)
    examples = {}
    with _source_inputs(workspace) as (db, layer, read_bytes, files, manifest):
        claims = list(_context_claims(layer))

        @cache
        def unit(identifier):
            row = db.execute("""SELECT root_id,active_id,status,source_start,source_end,start,end
                                FROM text_unit WHERE unit_id=?""", (identifier,)).fetchone()
            _require(row, f"No native unit {identifier}")
            return tuple(row)

        @cache
        def anchor(identifier):
            row = db.execute("""SELECT subject_id,object_id,source,file,record,rule
                                FROM graph_relation WHERE id=? AND predicate='lexical:lemma_match'""",
                             (identifier,)).fetchone()
            _require(row, f"No corresponding lexical assertion {identifier}")
            return tuple(row)

        for i, (kind, _, _, ev) in enumerate(claims):
            _require(ev["existing_shared_root"] == (ev["soc_root"] == ev["ud_root"]), "Wrong context scope")
            scopes[kind]["existing" if ev["existing_shared_root"] else "new"] += 1
            for source, short in (("semontocor", "soc"), ("ud", "ud")):
                receipt = ev[source]
                expected = (ev[f"{short}_root"], ev[f"{short}_token_id"], "single",
                            *receipt["source_span"], *receipt["active_span"])
                _require(unit(receipt["unit_id"]) == expected, "Context witness refers to another token or span")
            ud_files[ev["ud"]["file"]][ev["ud"]["record"]].append(i)
            soc_files[ev["semontocor"]["file"]].append(i)
        ud_text = {}
        for file, records in sorted(ud_files.items()):
            for record, sent, token, text, form, lemma, features in _ud_token_rows(read_bytes("ud", file), records):
                local = f"{sent}/{token}"
                for i in records[record]:
                    kind, target, label, ev = claims[i]
                    ud = ev["ud"]
                    _require(i not in ud_text and ud["local_id"] == local
                             and ud["unit_id"] == stable_id("ud", "ud:ru_syntagrus", "token", local)
                             and ev["ud_native_root"] == stable_id("ud", "ud:ru_syntagrus", "sentence", sent)
                             and ev["surface"] == form == _slice(text, ud["source_span"]),
                             f"Wrong or repeated UD token at {file} {record}")
                    ud_text[i] = text
                    if kind == SAME_TOKEN:
                        continue
                    word = lexical_key(lemma)
                    lexeme = stable_id(None, "lexicon:ru", "lexeme", word)
                    a = ev["ud_anchor"]
                    _require(lemma not in ("", "_") and "Typo=Yes" not in features.split("|")
                             and ev["published_ud_lemma"] == lemma and a["lexeme_id"] == lexeme
                             and a["file"] == file and a["record"] == record
                             and anchor(a["edge_id"]) == (ev["ud_token_id"], lexeme, "ud", file, record, a["rule"]),
                             f"Published UD lemma disagrees at {file} {record}")
                    if kind == CONTEXT_LEMMA:
                        _require(target == lexeme and label == word, f"Incorrect lexeme endpoint at {file} {record}")
                    else:
                        for a in ev["soc_anchors"]:
                            _require(anchor(a["edge_id"]) == (ev["soc_token_id"], a["lexeme_id"], "semontocor",
                                     a["file"], a["record"], a["rule"]), "Wrong conflicting lexical assertion")
                        decision = (ev.get("lexical_decision") or {}).get("lemma")
                        _require(any(a["lexeme_id"] != lexeme for a in ev["soc_anchors"])
                                 or (decision and lexical_key(decision) != word), "Expected a genuine lemma conflict")
        _require(len(ud_text) == len(claims), "Missing published UD record for context witness")
        for file, rows in sorted(soc_files.items()):
            text = _published_labels("semontocor", read_bytes("semontocor", file))["graph"].strip()
            for i in rows:
                kind, _, _, ev = claims[i]
                soc = ev["semontocor"]
                lo, hi = soc["source_span"]
                local = f"{file}/word/{lo}:{hi}"
                _require(soc["record"] == f"graph/word/{lo}:{hi}" and soc["local_id"] == local
                         and soc["unit_id"] == stable_id("semontocor", "semontocor", "word_occurrence", local)
                         and ev["soc_native_root"] == stable_id("semontocor", "semontocor", "sentence", file)
                         and ev["surface"] == _slice(text, soc["source_span"]) and surface(text) == surface(ud_text[i]),
                         f"Published SemOntoCor token or sentence differs at {file} {lo}:{hi}")
                scope = "existing" if ev["existing_shared_root"] else "new"
                examples.setdefault(f"{kind} / {scope}", {"svg": file, "soc_text": text, "ud_text": ud_text[i],
                    "ud_file": ev["ud"]["file"], "ud_record": ev["ud"]["record"], "form": ev["surface"],
                    "published_lemma": ev.get("published_ud_lemma")})
    return {**manifest, "verified_evidence_rows": len(claims), "source_files_sha256_verified": dict(files),
            "per_scope": {kind: dict(counts) for kind, counts in scopes.items()}, "examples": examples}
