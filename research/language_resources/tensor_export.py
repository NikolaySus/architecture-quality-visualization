"""Lossless sparse coordinates of the active typed graph, keyed to its immutable generation."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from .storage import digest_file


FORMAT = "language-graph-coo-v1"
MAX_BYTES = 50_000_000_000
BATCH = 32768
ID = np.dtype("V32")  # All warehouse stable IDs are lowercase SHA-256 hex.
CODE = np.dtype("<u4")
ARRAYS = ("node_ids", "node_kind", "edge_ids", "edge_index", "edge_source")


def _batches(cursor):
    while rows := cursor.fetchmany(BATCH):
        yield rows


def _binary_ids(values):
    result = b"".join(bytes.fromhex(value) for value in values)
    if len(result) != ID.itemsize * len(values):
        raise ValueError("Expected 32-byte stable graph identifiers")
    return np.frombuffer(result, dtype=ID)


def _id_index(connection, table, ids):
    """Read only the covering primary-key index in stable ID order.

    A bounded rowid translation saves a second search per record on ordinary
    warehouse tables. Sparse/non-contiguous SQLite rowids also work.
    """
    first_row = connection.execute(f"SELECT min(rowid) FROM {table}").fetchone()[0]
    last_row = connection.execute(f"SELECT max(rowid) FROM {table}").fetchone()[0]
    first_row = 0 if first_row is None else first_row
    span = 0 if last_row is None else last_row - first_row + 1
    by_row = np.empty(span, dtype=CODE) if span <= 2 * len(ids) else None
    count = 0
    for rows in _batches(connection.execute(f"SELECT rowid,id FROM {table} ORDER BY id")):
        rowids, identifiers = zip(*rows)
        binary = _binary_ids(identifiers)
        if any(raw.tobytes().hex() != identifier for raw, identifier in zip(binary, identifiers)):
            raise ValueError(f"Noncanonical stable identifier in {table}")
        end = count + len(rows)
        ids[count:end] = binary
        if by_row is not None:
            offsets = np.fromiter((row - first_row for row in rowids), dtype=np.intp, count=len(rows))
            by_row[offsets] = np.arange(count, end, dtype=CODE)
        count = end
    if count != len(ids):
        raise ValueError(f"Generation count mismatch in {table}")
    return first_row, by_row


def _find_ids(ids, keys):
    positions = ids.searchsorted(keys)
    if np.any(positions >= len(ids)) or not np.array_equal(ids[positions], keys):
        raise ValueError("Unknown graph identifier in tensor coordinates")
    return positions


def _record_positions(index, ids, rowids, keys):
    first_row, by_row = index
    if by_row is None:
        return _find_ids(ids, keys)
    offsets = np.fromiter((row - first_row for row in rowids), dtype=np.intp, count=len(rowids))
    positions = by_row[offsets]
    if not np.array_equal(ids[positions], keys):
        raise ValueError("Graph ID round-trip failed")
    return positions


def _codes(values, vocabulary):
    return np.fromiter((vocabulary[v] for v in values), dtype=CODE, count=len(values))


def _write_nodes(connection, arrays, dictionaries):
    ids, kinds = arrays["node_ids"], arrays["node_kind"]
    index = _id_index(connection, "graph_entity", ids)
    kind_names = np.asarray(dictionaries["node_kind"], dtype=object)
    kind_codes = {name: i for i, name in enumerate(kind_names)}
    count = 0
    for rows in _batches(connection.execute("SELECT rowid,id,kind FROM graph_entity ORDER BY rowid")):
        rowids, identifiers, names = zip(*rows)
        positions = _record_positions(index, ids, rowids, _binary_ids(identifiers))
        kinds[positions] = _codes(names, kind_codes)
        if kind_names[kinds[positions]].tolist() != list(names):
            raise ValueError("Node kind round-trip failed")
        count += len(rows)
    if count != len(ids):
        raise ValueError("Incomplete node coordinates")


def _write_edges(connection, arrays, dictionaries):
    ids, nodes = arrays["edge_ids"], arrays["node_ids"]
    coordinates, sources = arrays["edge_index"], arrays["edge_source"]
    index = _id_index(connection, "graph_relation", ids)
    predicate_names = np.asarray(dictionaries["predicate"], dtype=object)
    source_names = np.asarray(dictionaries["edge_source"], dtype=object)
    predicate_codes = {name: i for i, name in enumerate(predicate_names)}
    source_codes = {name: i for i, name in enumerate(source_names)}
    count = 0
    query = "SELECT rowid,id,subject_id,predicate,object_id,source FROM graph_relation ORDER BY rowid"
    for rows in _batches(connection.execute(query)):
        rowids, identifiers, subjects, predicates, objects, origins = zip(*rows)
        positions = _record_positions(index, ids, rowids, _binary_ids(identifiers))
        subject_keys, object_keys = _binary_ids(subjects), _binary_ids(objects)
        coordinates[positions, 0] = _find_ids(nodes, subject_keys)
        coordinates[positions, 1] = _codes(predicates, predicate_codes)
        coordinates[positions, 2] = _find_ids(nodes, object_keys)
        sources[positions] = _codes(origins, source_codes)
        saved = coordinates[positions]
        if (not np.array_equal(nodes[saved[:, 0]], subject_keys)
                or not np.array_equal(nodes[saved[:, 2]], object_keys)
                or predicate_names[saved[:, 1]].tolist() != list(predicates)
                or source_names[sources[positions]].tolist() != list(origins)):
            raise ValueError("Edge round-trip failed")
        count += len(rows)
    if count != len(ids):
        raise ValueError("Incomplete edge coordinates")


def _dictionaries(connection):
    kinds = {kind for _, kind in connection.execute("SELECT DISTINCT source,kind FROM graph_entity")}
    pairs = list(connection.execute("SELECT DISTINCT source,predicate FROM graph_relation"))
    return {"node_kind": sorted(kinds), "predicate": sorted({p for _, p in pairs}),
            "edge_source": sorted({s for s, _ in pairs})}


def _layout(nodes, edges):
    return {"node_ids": ((nodes,), ID), "node_kind": ((nodes,), CODE),
            "edge_ids": ((edges,), ID), "edge_index": ((edges, 3), CODE),
            "edge_source": ((edges,), CODE)}


def _generation_key(generation):
    return {"id": generation["id"], "database": generation["database"],
            "signature": generation["signature"], "fingerprint": generation["fingerprints"]["graph"]}


def _size_check(database, package_bytes, limit):
    total = database.stat().st_size + package_bytes
    if total > limit:
        raise ValueError(f"Tensor package and warehouse require {total:,} bytes; limit is {limit:,}")


def _check_existing(connection, destination, database, generation, limit):
    manifest = json.loads((destination / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT or manifest["generation"] != _generation_key(generation):
        raise ValueError(f"Existing tensor package belongs to a different graph or format: {destination}")
    counts = generation["counts"]
    if (manifest["nodes"] != counts["entity"] or manifest["edges"] != counts["fact_relation"]
            or manifest["edge_columns"] != ["subject", "predicate", "object"]
            or manifest["dictionaries"] != _dictionaries(connection)):
        raise ValueError("Tensor coordinate dictionary or dimensions disagree with the generation")
    expected = {name + ".npy" for name in ARRAYS}
    if set(manifest["files"]) != expected or {p.name for p in destination.iterdir()} != expected | {"manifest.json"}:
        raise ValueError("Unexpected tensor package contents")
    package_bytes = (destination / "manifest.json").stat().st_size
    for filename in sorted(expected):
        path = destination / filename
        size = path.stat().st_size
        info = manifest["files"][filename]
        if size != info["bytes"] or digest_file(path) != info["sha256"]:
            raise ValueError(f"Tensor file integrity check failed: {filename}")
        package_bytes += size
    _size_check(database, package_bytes, limit)
    return manifest


def _build(connection, database, destination, generation, limit):
    nodes, edges = (generation["counts"][key] for key in ("entity", "fact_relation"))
    if not (0 <= nodes <= 2**32 and 0 <= edges <= 2**32):
        raise ValueError("Generation exceeds uint32 index capacity")
    layout = _layout(nodes, edges)
    payload_bytes = sum(int(np.prod(shape)) * dtype.itemsize for shape, dtype in layout.values())
    _size_check(database, payload_bytes, limit)
    if shutil.disk_usage(destination).free < payload_bytes + 65_536:
        raise OSError("Insufficient disk space for sparse tensor files")
    dictionaries = _dictionaries(connection)
    with ExitStack() as stack:
        arrays = {}
        for name, (shape, dtype) in layout.items():
            arr = np.lib.format.open_memmap(destination / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
            stack.callback(arr._mmap.close)
            arrays[name] = arr
        print(f"Tensor nodes: {nodes:,}", flush=True)
        _write_nodes(connection, arrays, dictionaries)
        print(f"Tensor edges: {edges:,}", flush=True)
        _write_edges(connection, arrays, dictionaries)
        for arr in arrays.values():
            arr.flush()
    files = {p.name: {"bytes": p.stat().st_size, "sha256": digest_file(p)}
             for p in sorted(destination.glob("*.npy"))}
    manifest = {
        "format": FORMAT, "generation": _generation_key(generation),
        "nodes": nodes, "edges": edges, "dictionaries": dictionaries,
        "edge_columns": ["subject", "predicate", "object"],
        "files": files, "round_trip": {"node_rows": nodes, "edge_rows": edges},
        "id_encoding": "32 raw SHA-256 bytes; convert row.tobytes().hex() to SQLite primary key",
        "metadata_lookup": {
            "node_ids": "graph_entity.id", "edge_ids": "graph_relation.id",
            "source_facts": "graph_relation.native_id -> fact_relation.id -> relation_origin.relation_id",
            "original_relations": "relation_origin.source_relation_id -> source_relation.id",
            "text_spans": ["text_root", "text_token", "text_unit", "text_member"],
            "node_evidence": "entity_evidence plus text_unit/text_member for projected nodes",
        },
    }
    path = destination / "manifest.json"
    path.write_bytes((json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    _size_check(database, sum(v["bytes"] for v in files.values()) + path.stat().st_size, limit)
    return manifest


def export_tensor(database, destination, *, max_bytes=MAX_BYTES):
    """Publish a deterministic NumPy package, or verify and reuse an existing one.

    max_bytes counts both the package and its SQLite provenance sidecar. Only an
    already published schema-3 generation may be used as the read-only input.
    """
    database, destination = Path(database).resolve(), Path(destination).resolve()
    uri = database.as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        record = connection.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()
        if record is None:
            raise ValueError("Missing warehouse generation metadata")
        generation = json.loads(record[0])
        if destination.exists():
            return _check_existing(connection, destination, database, generation, max_bytes)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".tensor-", dir=destination.parent) as staging:
            package = Path(staging) / "package"
            package.mkdir()
            manifest = _build(connection, database, package, generation, max_bytes)
            try:
                package.rename(destination)
            except OSError:
                if destination.is_dir():
                    return _check_existing(connection, destination, database, generation, max_bytes)
                raise
            return manifest
