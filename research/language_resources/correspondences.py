"""A reversible, generation-bound layer for cross-source text correspondences."""

from collections import Counter, defaultdict
from contextlib import ExitStack, closing, contextmanager
from functools import cache
import hashlib
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from .storage import atomic_json, digest_file, json_text
from .tensor_export import FORMAT as COO_FORMAT, MAX_BYTES, _generation_key
from .warehouse import stable_id
from .context_correspondence import CONTEXT_LEMMA, RULE as CONTEXT_RULE, SAME_TOKEN
from .sentence_correspondence import PREDICATE as SENTENCE, RULE as SENTENCE_RULE


FORMAT = "grounded-text-correspondences-v2"
PREDICATES = (SENTENCE, SAME_TOKEN, CONTEXT_LEMMA)
RULES = (SENTENCE_RULE, CONTEXT_RULE, CONTEXT_RULE)
KINDS = (("sentence", "sentence"), ("token", "token"), ("token", "lexeme"))
SCHEMA = """
    PRAGMA foreign_keys=ON;
    CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL) WITHOUT ROWID;
    CREATE TABLE node(axis INTEGER PRIMARY KEY,id TEXT NOT NULL UNIQUE,kind TEXT NOT NULL,label TEXT NOT NULL);
    CREATE TABLE predicate(axis INTEGER PRIMARY KEY,name TEXT NOT NULL UNIQUE,rule TEXT NOT NULL);
    CREATE TABLE edge(id TEXT PRIMARY KEY,subject INTEGER NOT NULL REFERENCES node(axis),
        predicate INTEGER NOT NULL REFERENCES predicate(axis), object INTEGER NOT NULL REFERENCES node(axis),
        evidence TEXT NOT NULL, UNIQUE(subject,predicate,object)) WITHOUT ROWID;
    CREATE INDEX incoming ON edge(object,predicate,subject);
    CREATE TABLE support(edge_id TEXT NOT NULL REFERENCES edge(id),basis_id TEXT NOT NULL REFERENCES edge(id),
        PRIMARY KEY(edge_id,basis_id)) WITHOUT ROWID;
    CREATE TABLE conflict(soc TEXT NOT NULL REFERENCES node(id),ud TEXT NOT NULL REFERENCES node(id),
        evidence TEXT NOT NULL, PRIMARY KEY(soc,ud,evidence)) WITHOUT ROWID;
    CREATE INDEX conflict_ud ON conflict(ud);
"""


@cache
def implementation_signature():
    """Tie a published layer to the code that defined its rules and coordinates."""
    modules = ("correspondences", "sentence_correspondence", "context_correspondence", "storage",
               "tensor_export", "text", "text_projection", "warehouse")
    h = hashlib.sha256()
    for module in modules:
        source = Path(__file__).with_name(module + ".py").read_text(encoding="utf-8")
        h.update(json_text([module, source]).encode("utf-8"))
    return h.hexdigest()


def _ro(path):
    conn = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only=ON")
    return conn


def correspondence_path(database):
    database = Path(database)
    return database.parent.parent / "correspondences" / (database.stem + ".sqlite")


def _identity(db):
    record = db.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()
    if record is None:
        raise ValueError("Missing graph generation")
    return _generation_key(json.loads(record[0]))


@contextmanager
def _open_layer(database):
    path = correspondence_path(database)
    if not path.is_file():
        yield None, None
        return
    with closing(_ro(database)) as db:
        generation = _identity(db)
    with ExitStack() as stack:
        issue = None
        try:
            layer = stack.enter_context(closing(_ro(path)))
            meta = dict(layer.execute("SELECT key,value FROM metadata"))
            if (meta.get("format") != FORMAT or meta.get("implementation") != implementation_signature()
                    or json.loads(meta["generation"]) != generation):
                issue = "Слой соответствий построен для другой версии правил или поколения."
            else:
                tables = {r[0] for r in layer.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
                if not {"node", "edge", "predicate", "support", "conflict"} <= tables:
                    issue = "В файле соответствий отсутствуют обязательные таблицы."
        except (sqlite3.DatabaseError, KeyError, ValueError) as exc:
            issue = f"Файл соответствий не удалось прочитать ({exc})."
        yield (None, issue + " Для восстановления выполните correspondences.") if issue else (layer, None)


@contextmanager
def _layer(database):
    with _open_layer(database) as (layer, _):
        yield layer


def correspondence_issue(database):
    with _open_layer(database) as (_, issue):
        return issue


class CorrespondenceReader:
    def __init__(self, connection):
        self.connection = connection

    def neighbors(self, vertex_id, predicate=None, direction="out", limit=200):
        if direction not in ("out", "in") or limit < 0:
            raise ValueError("Invalid direction or limit")
        layer = self.connection
        if layer is None or (predicate is not None and predicate not in PREDICATES):
            return {"total": 0, "neighbors": []}
        a, b = ("subject", "object") if direction == "out" else ("object", "subject")
        where = f"e.{a}=(SELECT axis FROM node WHERE id=?)"
        args = [vertex_id]
        if predicate is not None:
            where += " AND e.predicate=(SELECT axis FROM predicate WHERE name=?)"
            args.append(predicate)
        total = layer.execute("SELECT count(*) FROM edge e WHERE " + where, args).fetchone()[0]
        rows = layer.execute(f"""
            SELECT e.id,s.id AS subject_id,o.id AS object_id,p.name AS predicate,p.rule,e.evidence,
                   n.id AS neighbor_id,n.kind AS neighbor_kind,n.label AS neighbor_label
            FROM edge e JOIN node s ON s.axis=e.subject JOIN node o ON o.axis=e.object
            JOIN node n ON n.axis=e.{b} JOIN predicate p ON p.axis=e.predicate
            WHERE {where} ORDER BY p.name,n.id,e.id LIMIT ?
        """, [*args, limit])
        return {"total": total, "neighbors": [
            {**dict(row), "evidence": json.loads(row["evidence"]), "source": "alignment"} for row in rows]}

    def conflicts(self, vertex_id):
        if self.connection is None:
            return []
        return [json.loads(row[0]) for row in self.connection.execute(
            "SELECT evidence FROM conflict WHERE soc=? OR ud=? ORDER BY soc,ud,evidence", (vertex_id, vertex_id))]


@contextmanager
def correspondence_reader(database):
    with _layer(database) as layer:
        yield CorrespondenceReader(layer)


def correspondence_neighbors(database, vertex_id, predicate=None, direction="out", limit=200):
    with correspondence_reader(database) as reader:
        return reader.neighbors(vertex_id, predicate, direction, limit)


def correspondence_conflicts(database, vertex_id):
    with correspondence_reader(database) as reader:
        return reader.conflicts(vertex_id)


def correspondence_coordinates(database):
    """Supplementary COO. Node codes match the base tensor; predicate codes extend its dictionary."""
    with _layer(database) as layer:
        if layer is None:
            return {"edge_ids": [], "edge_index": np.empty((0, 3), dtype="<u4"), "predicates": {}}
        rows = list(layer.execute("SELECT id,subject,predicate,object FROM edge ORDER BY id"))
        return {"edge_ids": [r[0] for r in rows], "predicates": dict(layer.execute("SELECT axis,name FROM predicate")),
                "edge_index": np.asarray([tuple(r)[1:] for r in rows], dtype="<u4").reshape(-1, 3)}


def _nodes(db, ids):
    nodes = {}
    ids = sorted(ids)
    for start in range(0, len(ids), 400):
        batch = ids[start:start + 400]
        places = ",".join("?" for _ in batch)
        for row in db.execute(f"SELECT id,kind,label FROM graph_entity WHERE id IN ({places})", batch):
            nodes[row["id"]] = (row["kind"], row["label"])
    if len(nodes) != len(ids):
        raise ValueError("Correspondence references an absent graph node")
    return nodes


def _axis(db, generation, tensor_dir, ids):
    # The same canonical order is available before the first numeric export.
    manifest_path = tensor_dir / "manifest.json"
    if not manifest_path.exists():
        axes = {key: i for i, (key,) in enumerate(db.execute("SELECT id FROM graph_entity ORDER BY id")) if key in ids}
        pred = {p for _, p in db.execute("SELECT DISTINCT source,predicate FROM graph_relation")}
        return axes, _first_predicate_code(pred)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["format"] != COO_FORMAT or manifest["generation"] != generation:
        raise ValueError("Tensor and warehouse identities disagree")
    path = tensor_dir / "node_ids.npy"
    if digest_file(path) != manifest["files"]["node_ids.npy"]["sha256"]:
        raise ValueError("Vertex dictionary checksum mismatch")
    ordered = np.load(path, mmap_mode="r", allow_pickle=False)
    try:
        keys = sorted(ids)
        binary = np.frombuffer(b"".join(bytes.fromhex(k) for k in keys), dtype="V32")
        pos = ordered.searchsorted(binary)
        if np.any(pos >= len(ordered)) or not np.array_equal(ordered[pos], binary):
            raise ValueError("Invalid tensor node coordinate")
        return dict(zip(keys, map(int, pos))), _first_predicate_code(manifest["dictionaries"]["predicate"])
    finally:
        ordered._mmap.close()


def _first_predicate_code(base_predicates):
    if not set(base_predicates).isdisjoint(PREDICATES):
        raise ValueError("Correspondence predicate already exists in base topology")
    return len(base_predicates)


def _logical_digest(layer):
    h = hashlib.sha256()
    for table, order in (("node", "axis"), ("predicate", "axis"), ("edge", "id"),
                         ("support", "edge_id,basis_id"), ("conflict", "soc,ud,evidence")):
        for row in layer.execute(f"SELECT * FROM {table} ORDER BY {order}"):
            h.update((json_text([table, *row]) + "\n").encode("utf-8"))
    return h.hexdigest()


def prepare_correspondences(workspace):
    from .context_correspondence import discover_context
    from .sentence_correspondence import discover_sentences

    with workspace.lock():
        active = workspace.generation()
        if not active:
            raise ValueError("Требуется активное поколение")
        gen = _generation_key(active)
        database = workspace.database(active)
        target = correspondence_path(database)
        tensor = workspace.root / "tensor" / gen["id"]
        target.parent.mkdir(parents=True, exist_ok=True)
        facts = defaultdict(set)
        dependencies = set()

        def fact_id(kind, subject, obj):
            return stable_id("correspondence", RULES[PREDICATES.index(kind)], kind, subject, obj)

        def emit(kind, subject, obj, evidence):
            if (kind not in PREDICATES or subject == obj
                    or evidence.get("rule") != RULES[PREDICATES.index(kind)]):
                raise ValueError("Invalid correspondence assertion")
            if kind != SENTENCE and not evidence["existing_shared_root"]:
                # Resolve provenance transitively without creating another linguistic assertion.
                sentence_id = fact_id(SENTENCE, evidence["soc_root"], evidence["ud_root"])
                evidence = {**evidence, "sentence_alignment_id": sentence_id}
                child = fact_id(kind, subject, obj)
                dependencies.add((child, sentence_id))
                if kind == CONTEXT_LEMMA:
                    token_id = fact_id(SAME_TOKEN, evidence["soc_token_id"], evidence["ud_token_id"])
                    evidence["token_alignment_id"] = token_id
                    dependencies.add((child, token_id))
            facts[kind, subject, obj].add(json_text(evidence))

        with closing(_ro(database)) as db, TemporaryDirectory(dir=target.parent) as temp:
            db.execute("BEGIN")
            if _identity(db) != gen:
                raise ValueError("Указатель поколения расходится с базой")
            sentences = discover_sentences(db, emit)
            sentence_pairs = {s:o for k,s,o in facts if k == PREDICATES[0]}
            if len(sentence_pairs) != len(facts) or len(set(sentence_pairs.values())) != len(facts):
                raise ValueError("Sentence mapping is not one-to-one")
            context = discover_context(db, sentence_pairs, emit)
            conflicts = context["conflicts"]
            endpoints = {key for _,s,o in facts for key in (s,o)}
            endpoints.update(key for row in conflicts for key in (row["soc_token_id"], row["ud_token_id"]))
            nodes = _nodes(db, endpoints)
            axes, first_code = _axis(db, gen, tensor, endpoints)
            path = Path(temp) / "correspondences.sqlite"
            with closing(sqlite3.connect(path)) as layer:
                layer.executescript(SCHEMA)
                layer.executemany("INSERT INTO node VALUES(?,?,?,?)",
                                  ((axes[k], k, *nodes[k]) for k in sorted(nodes)))
                layer.executemany("INSERT INTO predicate VALUES(?,?,?)",
                                  ((first_code+i,k,r) for i,(k,r) in enumerate(zip(PREDICATES,RULES))))
                for (k,s,o), evidence in sorted(facts.items()):
                    i = PREDICATES.index(k)
                    if (nodes[s][0],nodes[o][0]) != KINDS[i]:
                        raise ValueError(f"Unexpected endpoint kind for {k}")
                    ev = sorted(evidence)
                    payload = ev[0] if len(ev)==1 else json_text({"supports":[json.loads(e) for e in ev]})
                    edge_id = fact_id(k, s, o)
                    layer.execute("INSERT INTO edge VALUES(?,?,?,?,?)",
                                  (edge_id,axes[s],first_code+i,axes[o],payload))
                layer.executemany("INSERT INTO support VALUES(?,?)", sorted(dependencies))
                layer.executemany("INSERT INTO conflict VALUES(?,?,?)", sorted(
                    (r["soc_token_id"],r["ud_token_id"],json_text(r)) for r in conflicts))
                # An aligned occurrence has one counterpart even if several paths support it.
                for column in ("subject", "object"):
                    if layer.execute(f"SELECT 1 FROM edge WHERE predicate IN (?,?) GROUP BY predicate,{column} "
                                     "HAVING count(*)>1 LIMIT 1",(first_code,first_code+1)).fetchone():
                        raise ValueError("Conflicting occurrence matches")
                if layer.execute("SELECT 1 FROM edge WHERE predicate=? GROUP BY subject HAVING count(*)>1 LIMIT 1",
                                 (first_code+2,)).fetchone():
                    raise ValueError("Multiple contextual lemmas for one occurrence")
                fingerprint = _logical_digest(layer)
                layer.executemany("INSERT INTO metadata VALUES(?,?)", [
                    ("format", FORMAT), ("implementation", implementation_signature()),
                    ("generation", json_text(gen)), ("sha256", fingerprint),
                ])
                layer.commit()
                if list(layer.execute("PRAGMA foreign_key_check")) or layer.execute("PRAGMA quick_check").fetchone()[0]!="ok":
                    raise ValueError("Correspondence database integrity check failed")
            combined = database.stat().st_size + path.stat().st_size + sum(
                p.stat().st_size for sibling in tensor.parent.glob(gen["id"]+"*")
                for p in ([sibling] if sibling.is_file() else sibling.rglob("*")) if p.is_file())
            if combined > MAX_BYTES or _generation_key(workspace.generation()) != gen:
                raise ValueError("Size budget or active generation changed")
            # Readers on Windows may hold the published file open. A deterministic
            # replay of the identical artifact requires no rename.
            if not target.is_file() or digest_file(target) != digest_file(path):
                path.replace(target)
        counts = dict(sorted(Counter(k for k,_,_ in facts).items()))
        report = {"generation":gen, "format": FORMAT, "implementation": implementation_signature(),
                  "rules":dict(zip(PREDICATES,RULES)), "sha256":fingerprint, "counts":counts,
                  "sentences":sentences, "context":context, "bytes":target.stat().st_size,"total_bytes":combined}
        out = workspace.root / "analysis" / ("correspondences-" + gen["id"] + ".json")
        atomic_json(out, report)
        return {"generation":gen["id"], "counts":counts, "conflicts":len(conflicts), "sha256":fingerprint,
                "bytes":report["bytes"], "total_bytes":combined, "report":str(out)}
