"""Bidirectional predicate/vertex indexes into the immutable COO edge rows."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from .storage import digest_file
from .tensor_export import ARRAYS, BATCH, CODE, FORMAT as COO_FORMAT, ID, MAX_BYTES, _generation_key
from .tensor_text import _mapped


FORMAT = "language-graph-typed-paths-v1"
ENDPOINT = {"out": 0, "in": 2}
FILES = {"out_order.npy", "in_order.npy", "indptr.npy"}


def _load_manifest(directory):
    return json.loads((directory / "manifest.json").read_text(encoding="utf-8"))


def _verify_files(directory, manifest, filenames):
    if (set(manifest["files"]) != filenames
            or {p.name for p in directory.iterdir()} != filenames | {"manifest.json"}):
        raise ValueError(f"Unexpected files in {directory}")
    for name in sorted(filenames):
        path = directory / name
        stats = manifest["files"][name]
        if path.stat().st_size != stats["bytes"] or digest_file(path) != stats["sha256"]:
            raise ValueError(f"File integrity check failed: {path}")


def _check_key(topology, index):
    base, manifest = _load_manifest(topology), _load_manifest(index)
    if (base["format"] != COO_FORMAT or manifest["format"] != FORMAT
            or manifest["generation"] != base["generation"] or manifest["edges"] != base["edges"]
            or manifest["topology_manifest_sha256"] != digest_file(topology / "manifest.json")):
        raise ValueError("Typed path index belongs to a different topology or generation")
    return base, manifest


def _offsets(edges, predicates):
    counts = np.zeros(predicates, dtype="<u8")
    for start in range(0, len(edges), BATCH):
        codes = edges[start:start + BATCH, 1]
        if np.any(codes >= predicates):
            raise ValueError("Unknown predicate code in topology")
        counts += np.bincount(codes, minlength=predicates).astype("<u8")
    offsets = np.zeros(predicates + 1, dtype="<u8")
    np.cumsum(counts, out=offsets[1:])
    return offsets


def _verify_order(edges, order, offsets, endpoint):
    """Check complete permutations, segment boundaries and stable order, including ties."""
    if len(order) != len(edges) or offsets[-1] != len(edges):
        raise ValueError("Incomplete edge permutation")
    seen = np.zeros(len(edges), dtype=bool)
    for predicate, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        previous = None
        for start in range(int(lo), int(hi), BATCH):
            rows = order[start:min(start + BATCH, int(hi))]
            if np.any(rows >= len(edges)):
                raise ValueError("Edge row out of range")
            seen[rows] = True
            data = edges[rows]
            vertices = data[:, endpoint]
            if (np.any(data[:, 1] != predicate) or np.any(vertices[1:] < vertices[:-1])
                    or np.any((vertices[1:] == vertices[:-1]) & (rows[1:] <= rows[:-1]))
                    or (previous is not None and (vertices[0], rows[0]) <= previous)):
                raise ValueError("Predicate/vertex/edge order is invalid")
            previous = (vertices[-1], rows[-1])
    if not np.all(seen):
        raise ValueError("Incomplete edge permutation")


def _bytes(directory):
    return sum(p.stat().st_size for p in directory.iterdir())


def _check_size(total, maximum):
    if total > maximum:
        raise ValueError(f"Typed path index and inputs require {total:,} bytes; limit is {maximum:,}")


def prepare_path_index(topology_dir, output_dir, *, max_bytes=MAX_BYTES, database=None):
    """Publish two deterministic edge-row permutations, or verify and reuse a prior index.

    The limit includes the COO package and also the SQLite warehouse if supplied.
    """
    topology, output = (Path(path).resolve() for path in (topology_dir, output_dir))
    if topology.is_relative_to(output) or output.is_relative_to(topology):
        raise ValueError("Path index and topology need separate directories")
    base = _load_manifest(topology)
    if base["format"] != COO_FORMAT or base["edge_columns"] != ["subject", "predicate", "object"]:
        raise ValueError("Unsupported topology layout")
    _verify_files(topology, base, {name + ".npy" for name in ARRAYS})
    input_bytes = _bytes(topology) + (Path(database).stat().st_size if database is not None else 0)
    if output.exists():
        _, manifest = _check_key(topology, output)
        _check_size(input_bytes + _bytes(output), max_bytes)
        _verify_files(output, manifest, FILES)
        return manifest

    n, predicates = base["edges"], len(base["dictionaries"]["predicate"])
    bytes_required = n * 8 + (predicates + 1) * 8
    _check_size(input_bytes + bytes_required, max_bytes)
    output.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(output.parent).free < bytes_required + 65_536:
        raise OSError("Insufficient disk space for path indexes")
    with tempfile.TemporaryDirectory(prefix=".paths-", dir=output.parent) as staging:
        package = Path(staging) / "package"
        package.mkdir()
        with ExitStack() as stack:
            edges = _mapped(stack, topology, "edge_index")
            if edges.shape != (n, 3) or n > 2**32:
                raise ValueError("Unexpected COO dimensions")
            offsets = _offsets(edges, predicates)
            np.save(package / "indptr.npy", offsets, allow_pickle=False)
            for direction, endpoint in ENDPOINT.items():
                # lexsort is stable: its last tie-break is the original COO row (stable edge ID).
                order = np.lexsort((edges[:, endpoint], edges[:, 1])).astype(CODE)
                _verify_order(edges, order, offsets, endpoint)
                np.save(package / (direction + "_order.npy"), order, allow_pickle=False)
                del order
        manifest = {"format": FORMAT, "generation": base["generation"], "edges": n, "predicates": predicates,
                    "topology_manifest_sha256": digest_file(topology / "manifest.json"),
                    "order": {"out": ["predicate", "subject", "edge_row"], "in": ["predicate", "object", "edge_row"]},
                    "verified_edge_rows": {"out": n, "in": n},
                    "files": {p.name: {"bytes": p.stat().st_size, "sha256": digest_file(p)}
                              for p in sorted(package.glob("*.npy"))}}
        (package / "manifest.json").write_bytes(
            (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        _check_size(input_bytes + _bytes(package), max_bytes)
        try:
            package.rename(output)
        except OSError:
            if not output.is_dir():
                raise
            _, existing = _check_key(topology, output)
            _check_size(input_bytes + _bytes(output), max_bytes)
            _verify_files(output, existing, FILES)
            return existing
        return manifest


def _boundary(edges, order, lo, hi, endpoint, threshold):
    while lo < hi:
        middle = (lo + hi) // 2
        if int(edges[order[middle], endpoint]) < threshold:
            lo = middle + 1
        else:
            hi = middle
    return lo


def _correspondence_database(topology, base, database):
    from .correspondences import correspondence_path

    path = (Path(database) if database else topology.parent.parent / "warehouse" / base["generation"]["database"]).resolve()
    if not path.is_file() or not correspondence_path(path).is_file():
        return None
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as connection:
        row = connection.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()
    if not row or _generation_key(json.loads(row[0])) != base["generation"]:
        raise ValueError("Warehouse and tensor topology belong to different generations")
    return path


def typed_neighbors(topology_dir, output_dir, vertex_id, predicate, direction="out", limit=20, *, database=None):
    """Page the first matching edge rows by stable edge ID without materializing a predicate slice."""
    from . import correspondences

    if direction not in ENDPOINT or not isinstance(limit, int) or limit < 0:
        raise ValueError("Expected direction in {'in','out'} and a nonnegative integer limit")
    raw = bytes.fromhex(vertex_id)
    if len(raw) != ID.itemsize or raw.hex() != vertex_id:
        raise ValueError("Expected a lowercase SHA-256 graph vertex ID")
    topology, output = Path(topology_dir), Path(output_dir)
    base, _ = _check_key(topology, output)
    overlay_db = _correspondence_database(topology, base, database)
    response = {"vertex_id": vertex_id, "predicate": predicate, "direction": direction}
    endpoint = ENDPOINT[direction]
    with ExitStack() as stack:
        reader = stack.enter_context(correspondences.correspondence_reader(overlay_db)) if overlay_db else None
        if reader and (conflicts := reader.conflicts(vertex_id)):
            response["conflicts"] = conflicts
        nodes = _mapped(stack, topology, "node_ids")
        key = np.frombuffer(raw, dtype=ID)[0]
        vertex = int(nodes.searchsorted(key))
        if vertex >= len(nodes) or nodes[vertex] != key:
            raise ValueError("Unknown graph vertex")
        base_predicates = base["dictionaries"]["predicate"]
        if predicate in correspondences.PREDICATES and predicate not in base_predicates:
            found = reader.neighbors(vertex_id, predicate, direction, limit) if reader else {"total": 0, "neighbors": []}
            rows = [{"node_id": row["neighbor_id"], "edge_id": row["id"], "source": row["source"],
                     "rule": row["rule"], "evidence": row["evidence"], "layer": "correspondence"}
                    for row in found["neighbors"]]
            return {**response, "total": found["total"], "truncated": len(rows) < found["total"],
                    "layer": "correspondence", "neighbors": rows}
        code = base_predicates.index(predicate)
        edges = _mapped(stack, topology, "edge_index")
        edge_ids = _mapped(stack, topology, "edge_ids")
        source = _mapped(stack, topology, "edge_source")
        order = _mapped(stack, output, direction + "_order")
        offsets = _mapped(stack, output, "indptr")
        lo, hi = map(int, offsets[code:code + 2])
        begin = _boundary(edges, order, lo, hi, endpoint, vertex)
        end = _boundary(edges, order, begin, hi, endpoint, vertex + 1)
        sources = base["dictionaries"]["edge_source"]
        result = [{"node_id": nodes[edges[row, 2 - endpoint]].tobytes().hex(),
                   "edge_id": edge_ids[row].tobytes().hex(), "source": sources[source[row]]}
                  for row in order[begin:min(end, begin + limit)]]
    return {**response, "total": end - begin, "truncated": len(result) < end - begin, "neighbors": result}
