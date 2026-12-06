"""Ordered CSR index of canonical text tokens in a sparse graph package."""

from contextlib import ExitStack, closing
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

import numpy as np

from .storage import digest_file
from .tensor_export import BATCH, CODE, MAX_BYTES, _batches, _binary_ids, _check_existing, _find_ids


FORMAT = "language-graph-text-order-v1"
FILES = ("roots", "indptr", "tokens", "positions", "starts", "ends", "edge_rows")


def _mapped(stack, directory, name):
    array = np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)
    stack.callback(array._mmap.close)
    return array


def _minimal_integers(values, signed):
    dtype = np.dtype("<i4" if signed else "<u4")
    bounds = np.iinfo(dtype)
    if len(values) and (values.min() < bounds.min or values.max() > bounds.max):
        dtype = np.dtype("<i8")
    return values.astype(dtype, copy=False)


def _text_rows(connection, node_ids):
    root_count = connection.execute("SELECT count(*) FROM text_root").fetchone()[0]
    roots = np.empty(root_count, dtype=CODE)
    start = 0
    for rows in _batches(connection.execute("SELECT id FROM text_root ORDER BY id")):
        end = start + len(rows)
        roots[start:end] = _find_ids(node_ids, _binary_ids([row[0] for row in rows]))
        start = end

    count = connection.execute("SELECT count(*) FROM text_token").fetchone()[0]
    token_codes = np.empty(count, dtype=CODE)
    parents = np.empty(count, dtype=CODE)
    position, starts, ends = np.empty((3, count), dtype="<i8")
    start = 0
    query = "SELECT id,root_id,position,start,end FROM text_token ORDER BY id"
    for rows in _batches(connection.execute(query)):
        end = start + len(rows)
        tokens, owners, pos, lo, hi = zip(*rows)
        token_codes[start:end] = _find_ids(node_ids, _binary_ids(tokens))
        owners = _find_ids(node_ids, _binary_ids(owners))
        parents[start:end] = _find_ids(roots, owners)
        position[start:end], starts[start:end], ends[start:end] = pos, lo, hi
        start = end
    if count and (np.any(starts < 0) or np.any(ends <= starts)):
        raise ValueError("Invalid half-open text span")

    # Deterministic tie-break for repeated position numbers, independent of SQLite row order.
    order = np.lexsort((token_codes, position, parents))
    indptr = np.zeros(len(roots) + 1, dtype="<u8")
    indptr[1:] = np.cumsum(np.bincount(parents, minlength=len(roots)), dtype="<u8")
    data = {"roots": roots, "indptr": indptr, "tokens": token_codes[order],
            "positions": _minimal_integers(position[order], signed=True),
            "starts": _minimal_integers(starts[order], signed=False),
            "ends": _minimal_integers(ends[order], signed=False)}
    # Invert the CSR permutation and compare every decoded SQLite text_token row.
    inverse = np.empty_like(order)
    inverse[order] = np.arange(count)
    fields = [(data["tokens"], token_codes), (data["positions"], position),
              (data["starts"], starts), (data["ends"], ends)]
    if (not np.array_equal(np.repeat(roots, np.diff(indptr).astype(np.intp))[inverse], roots[parents])
            or any(not np.array_equal(saved[inverse], original) for saved, original in fields)):
        raise ValueError("Text CSR round-trip failed")
    return data


def _containment_rows(data, node_count, edges, predicates):
    tokens = data["tokens"]
    target_to_slot = np.full(node_count, -1, dtype=np.int64)
    target_to_slot[tokens] = np.arange(len(tokens))
    seen = np.zeros(len(tokens), dtype=bool)
    edge_rows = np.empty(len(tokens), dtype=CODE)
    if "text:contains" in predicates:
        predicate = predicates.index("text:contains")
        owners = np.repeat(data["roots"], np.diff(data["indptr"]).astype(np.intp))
        for start in range(0, len(edges), BATCH):
            batch = edges[start:start + BATCH]
            selected = np.flatnonzero(batch[:, 1] == predicate)
            slots = target_to_slot[batch[selected, 2]]
            if (np.any(slots < 0) or np.any(seen[slots]) or len(np.unique(slots)) != len(slots)
                    or not np.array_equal(owners[slots], batch[selected, 0])):
                raise ValueError("text:contains disagrees with canonical root/token membership")
            seen[slots] = True
            edge_rows[slots] = start + selected
    if not np.all(seen):
        raise ValueError("Missing text:contains edges for canonical tokens")
    return edge_rows


def _check_budget(sidecar_bytes, directory, max_bytes):
    total = sidecar_bytes + sum(path.stat().st_size for path in directory.iterdir())
    if total > max_bytes:
        raise ValueError(f"Text index, topology and warehouse require {total:,} bytes; limit is {max_bytes:,}")


def _reuse(output, topology_hash, sidecar_bytes, limit):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    filenames = {name + ".npy" for name in FILES}
    if (manifest["format"] != FORMAT or manifest["topology_manifest_sha256"] != topology_hash
            or set(manifest["files"]) != filenames
            or {p.name for p in output.iterdir()} != filenames | {"manifest.json"}):
        raise ValueError("Existing text index disagrees with the topology package or file inventory")
    _check_budget(sidecar_bytes, output, limit)
    for filename, info in manifest["files"].items():
        path = output / filename
        if path.stat().st_size != info["bytes"] or digest_file(path) != info["sha256"]:
            raise ValueError(f"Text index integrity check failed: {filename}")
    return manifest


def export_text_order(database, topology_dir, output_dir, *, max_bytes=MAX_BYTES):
    """Publish a reversible root→token CSR without modifying the database or primary COO package."""
    database, topology, output = (Path(path).resolve() for path in (database, topology_dir, output_dir))
    if topology.is_relative_to(output) or output.is_relative_to(topology):
        raise ValueError("Text index and topology need separate directories")
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        generation = json.loads(connection.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()[0])
        base_manifest = _check_existing(connection, topology, database, generation, max_bytes)
        topology_hash = digest_file(topology / "manifest.json")
        sidecar_bytes = database.stat().st_size + sum(p.stat().st_size for p in topology.iterdir())
        if output.exists():
            return _reuse(output, topology_hash, sidecar_bytes, max_bytes)

        with ExitStack() as stack:
            nodes = _mapped(stack, topology, "node_ids")
            edges = _mapped(stack, topology, "edge_index")
            data = _text_rows(connection, nodes)
            data["edge_rows"] = _containment_rows(data, len(nodes), edges, base_manifest["dictionaries"]["predicate"])
        bytes_needed = sum(arr.nbytes for arr in data.values())
        if sidecar_bytes + bytes_needed > max_bytes:
            raise ValueError("Text index, topology and warehouse exceed the size limit")
        output.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(output.parent).free < bytes_needed + 65_536:
            raise OSError("Insufficient disk space for text CSR index")
        with tempfile.TemporaryDirectory(prefix=".text-csr-", dir=output.parent) as staging:
            package = Path(staging) / "package"
            package.mkdir()
            for name, arr in data.items():
                np.save(package / (name + ".npy"), arr, allow_pickle=False)
            files = {p.name: {"bytes": p.stat().st_size, "sha256": digest_file(p)}
                     for p in sorted(package.glob("*.npy"))}
            manifest = {"format": FORMAT, "generation": base_manifest["generation"],
                        "topology_manifest_sha256": topology_hash, "roots": len(data["roots"]),
                        "tokens": len(data["tokens"]), "empty_roots": int(np.sum(np.diff(data["indptr"]) == 0)),
                        "order": ["root_node_code", "text_token.position", "token_node_code"],
                        "span": "[start,end) character offsets in the canonical text",
                        "round_trip": {"text_root": len(data["roots"]), "text_token": len(data["tokens"]),
                                       "text:contains": len(data["edge_rows"])},
                        "files": files}
            (package / "manifest.json").write_bytes(
                (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
            _check_budget(sidecar_bytes, package, max_bytes)
            try:
                package.rename(output)
            except OSError:
                if output.is_dir():
                    return _reuse(output, topology_hash, sidecar_bytes, max_bytes)
                raise
            return manifest
