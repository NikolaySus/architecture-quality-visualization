"""An invertible leaf-to-property view of one published COO graph."""

import argparse
from array import array
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .queries import connect
from .connectivity import _root
from .tensor_export import CODE, FORMAT, _binary_ids, _find_ids, _generation_key


VIEW_FORMAT = "typed-leaves-v2"
BLOCK = 262144


def _manifest(topology):
    manifest = json.loads((topology / "manifest.json").read_text(encoding="utf-8"))
    if manifest["format"] != FORMAT or manifest["edge_columns"] != ["subject", "predicate", "object"]:
        raise ValueError("Unsupported COO schema")
    return manifest


def _read_stored(path):
    with np.load(path, allow_pickle=False) as data:
        stats = json.loads(data["manifest"].item())
        if stats["format"] != VIEW_FORMAT:
            raise ValueError("Unsupported property view version")
        return stats, data["owner"], data["leaf"], data["edge"], data["spans"]


def _source_kinds(connection, nodes, node_kind, names):
    tags = np.zeros(len(nodes), dtype=np.uint8)
    pairs = [("amr", "literal"), ("amr", "semantic_node"),
             ("ruwordnet", "external_sense"), ("ruwordnet", "external_synset")]
    for tag, (source, kind) in enumerate(pairs, 1):
        cursor = connection.execute("SELECT id FROM graph_entity WHERE source=? AND kind=?", (source, kind))
        while rows := cursor.fetchmany(8192):
            indices = _find_ids(nodes, _binary_ids([row[0] for row in rows]))
            if kind not in names or not np.all(node_kind[indices] == names.index(kind)):
                raise ValueError("SQLite and COO node kinds disagree")
            tags[indices] = tag
    return tags


def _blocks(size, step):
    for start in range(0, size, step):
        yield start, min(start + step, size)


def _code(vocab, name):
    return vocab.index(name) if name in vocab else -1


def _verify_generation(db, generation):
    row = db.execute("SELECT value FROM metadata WHERE key='generation'").fetchone()
    if not row or _generation_key(json.loads(row[0])) != generation:
        raise ValueError("COO and SQLite belong to different generations")


def _token_spans(connection, nodes, owner, leaf, token):
    """Record a position only when the warehouse confirms the exact same parent."""
    spans = np.full((len(leaf), 3), -1, dtype=np.int64)
    indices = np.flatnonzero(token)
    indices = indices[np.argsort(leaf[indices])]
    for lo, hi in _blocks(len(indices), 512):
        group = indices[lo:hi]
        wanted = {nodes[leaf[i]].tobytes().hex(): i for i in group}
        placeholders = ",".join("?" for _ in wanted)
        rows = connection.execute(f"""
            SELECT id,root_id,position,start,end FROM text_token WHERE id IN ({placeholders})
        """, tuple(wanted))
        for identifier, root, pos, start, end in rows:
            i = wanted[identifier]
            if root == nodes[owner[i]].tobytes().hex() and pos >= 0 and 0 <= start < end:
                spans[i] = (pos, start, end)
    return spans


def prepare_leaf_view(topology_dir, output_file, *, database=None):
    """Publish compact property references. The immutable COO and SQLite remain authoritative."""
    topology, target = Path(topology_dir), Path(output_file)
    m = _manifest(topology)
    gen = m["generation"]
    database = Path(database) if database else topology.parent.parent / "warehouse" / gen["database"]
    if target.resolve() == database.resolve() or target.resolve().is_relative_to(topology.resolve()):
        raise ValueError("Output must be separate from the authoritative warehouse and COO")
    nodes = np.load(topology / "node_ids.npy", mmap_mode="r")
    kinds = np.load(topology / "node_kind.npy", mmap_mode="r")
    xyz = np.load(topology / "edge_index.npy", mmap_mode="r")
    origins = np.load(topology / "edge_source.npy", mmap_mode="r")
    d = m["dictionaries"]
    with connect(database) as db:
        _verify_generation(db, gen)
        tags = _source_kinds(db, nodes, kinds, d["node_kind"])
    if not (len(nodes) == m["nodes"] == len(kinds) and len(origins) == m["edges"] == len(xyz)):
        raise ValueError("COO dimensions disagree with manifest")
    tags[kinds == _code(d["node_kind"], "token")] = 5
    for kind in ("sentence", "text"):
        tags[kinds == _code(d["node_kind"], kind)] = 6
    candidates = (tags == 1) | (tags == 3) | (tags == 5)
    degree = np.zeros(len(nodes), dtype=np.uint64)
    for lo, hi in _blocks(len(xyz), BLOCK):
        for col in (0, 2):
            indices = xyz[lo:hi, col]
            np.add.at(degree, indices[candidates[indices]], 1)

    amr, rwn = (_code(d["edge_source"], name) for name in ("amr", "ruwordnet"))
    sense_of = _code(d["predicate"], "ruwordnet:sense_of")
    contains = _code(d["predicate"], "text:contains")
    owner_parts, leaf_parts, edge_parts = [], [], []
    for lo, hi in _blocks(len(xyz), BLOCK):
        s, p, o = xyz[lo:hi].T
        src = origins[lo:hi]
        # Self-loops and pairs of candidate kinds satisfy none of these signatures.
        literal = (tags[s] == 2) & (tags[o] == 1) & (degree[o] == 1) & (src == amr)
        external = ((tags[s] == 3) & (tags[o] == 4) & (degree[s] == 1)
                    & (src == rwn) & (p == sense_of))
        token = (tags[s] == 6) & (tags[o] == 5) & (degree[o] == 1) & (p == contains)
        for select, leaf_col, owner_col in ((literal, o, s), (external, s, o), (token, o, s)):
            owner_parts.append(owner_col[select])
            leaf_parts.append(leaf_col[select])
            edge_parts.append((lo + np.flatnonzero(select)).astype(CODE))
    owner, leaf, edge = [np.concatenate(parts) if parts else np.empty(0, dtype=CODE)
                         for parts in (owner_parts, leaf_parts, edge_parts)]
    is_token = tags[leaf] == 5
    with connect(database) as db:
        _verify_generation(db, gen)
        spans = _token_spans(db, nodes, owner, leaf, is_token)
    confirmed = ~is_token | (spans[:, 0] >= 0)
    owner, leaf, edge, spans = (a[confirmed] for a in (owner, leaf, edge, spans))
    order = np.lexsort((edge, owner))
    owner, leaf, edge, spans = (a[order] for a in (owner, leaf, edge, spans))
    # Validate the full partition, including all untouched coordinates and edge identities.
    node_mask = np.zeros(len(nodes), dtype=bool)
    edge_mask = np.zeros(len(xyz), dtype=bool)
    node_mask[leaf] = edge_mask[edge] = True
    if (node_mask.sum() != len(leaf) or edge_mask.sum() != len(edge) or node_mask[owner].any()
            or not np.all(degree[leaf] == 1)):
        raise ValueError("Ambiguous or non-leaf property references")
    external = tags[leaf] == 3
    if not (np.array_equal(np.where(external, leaf, owner), xyz[edge, 0])
            and np.array_equal(np.where(external, owner, leaf), xyz[edge, 2])):
        raise ValueError("Directional property round-trip failed")
    for lo, hi in _blocks(len(xyz), BLOCK):
        touches_leaf = node_mask[xyz[lo:hi, 0]] | node_mask[xyz[lo:hi, 2]]
        if not np.array_equal(touches_leaf, edge_mask[lo:hi]):
            raise ValueError("Retained edge lost an endpoint")
    stats = {
        "format": VIEW_FORMAT, "generation": gen, "nodes_before": len(nodes), "edges_before": len(xyz),
        "nodes_after": len(nodes)-len(leaf), "edges_after": len(xyz)-len(edge),
        "properties": len(edge), "partition_verified": True, "by_kind": {
            name: {"candidates": int((tags == tag).sum()), "folded": int((tags[leaf] == tag).sum())}
            for name, tag in (("literal", 1), ("external_sense", 3), ("token", 5))},
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False, suffix=".npz") as f:
        temp = Path(f.name)
    try:
        np.savez(temp, manifest=np.array(json.dumps(stats, sort_keys=True)), owner=owner, leaf=leaf, edge=edge, spans=spans)
        saved, *arrays = _read_stored(temp)
        if saved != stats or any(not np.array_equal(a, b) for a, b in zip(arrays, (owner, leaf, edge, spans))):
            raise ValueError("Published property references differ from verified partition")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)
    return stats


class LeafView:
    """Read properties by owner coordinate and stream the remaining graph using original axis codes."""

    def __init__(self, topology_dir, output_file):
        self.topology = Path(topology_dir)
        self.manifest = _manifest(self.topology)
        self.stats, self.owner, self.leaf, self.edge, self.spans = _read_stored(output_file)
        if self.stats["format"] != VIEW_FORMAT or self.stats["generation"] != self.manifest["generation"]:
            raise ValueError("Property view belongs to a different graph or format")
        self.xyz = np.load(self.topology / "edge_index.npy", mmap_mode="r")
        self.nodes = np.load(self.topology / "node_ids.npy", mmap_mode="r")
        self.edges = np.load(self.topology / "edge_ids.npy", mmap_mode="r")
        self.folded_edges = np.sort(self.edge)
        self.folded_nodes = np.sort(self.leaf)

    def properties(self, owner):
        """Return typed, directed property references; repeated values have separate IDs."""
        lo = self.owner.searchsorted(owner)
        hi = self.owner.searchsorted(owner, side="right")
        predicates = self.manifest["dictionaries"]["predicate"]
        result = []
        for leaf, edge, span in zip(self.leaf[lo:hi], self.edge[lo:hi], self.spans[lo:hi]):
            s, p, _ = self.xyz[edge]
            entry = {"leaf": int(leaf), "edge": int(edge), "predicate": predicates[p],
                     "leaf_is_subject": bool(s == leaf), "leaf_id": self.nodes[leaf].tobytes().hex(),
                     "edge_id": self.edges[edge].tobytes().hex()}
            if span[0] >= 0:
                entry.update(position=int(span[0]), start=int(span[1]), end=int(span[2]))
            result.append(entry)
        return result

    def property_records(self, owner, *, database=None):
        """Resolve labels, native payloads and full edge records against the matching SQLite."""
        generation = self.manifest["generation"]
        path = Path(database) if database else self.topology.parent.parent / "warehouse" / generation["database"]
        rows = self.properties(owner)
        with connect(path) as db:
            _verify_generation(db, generation)
            for row in rows:
                leaf = db.execute("SELECT * FROM graph_entity WHERE id=?", (row["leaf_id"],)).fetchone()
                edge = db.execute("SELECT * FROM graph_relation WHERE id=?", (row["edge_id"],)).fetchone()
                if leaf is None or edge is None:
                    raise ValueError("Property has missing SQLite evidence")
                row["node_record"], row["edge_record"] = dict(leaf), dict(edge)
        return rows

    def retained_blocks(self, *, axis="edge", batch=BLOCK):
        """Yield retained coordinate IDs and rows; masks are bounded by one batch."""
        if axis not in ("node", "edge") or batch <= 0:
            raise ValueError("Expected node or edge axis and a positive batch")
        rows, folded = ((self.xyz, self.folded_edges) if axis == "edge" else (self.nodes, self.folded_nodes))
        for lo, hi in _blocks(len(rows), batch):
            i, j = folded.searchsorted([lo, hi])
            keep = np.ones(hi-lo, dtype=bool)
            keep[folded[i:j] - lo] = False
            yield lo + np.flatnonzero(keep), rows[lo:hi][keep]


def check_leaf_connectivity(view):
    """Count weak components directly on the retained numeric graph, including isolated nodes."""
    parent = array("q", [-1]) * len(view.nodes)
    count = view.stats["nodes_after"]
    components = count
    largest = int(count > 0)
    edges = 0
    for _, triples in view.retained_blocks():
        edges += len(triples)
        for u, v in zip(triples[:, 0].tolist(), triples[:, 2].tolist()):
            a, b = _root(parent, u), _root(parent, v)
            if a == b:
                continue
            if parent[a] > parent[b]:
                a, b = b, a
            parent[a] += parent[b]
            parent[b] = a
            largest = max(largest, -parent[a])
            components -= 1
    if edges != view.stats["edges_after"]:
        raise ValueError("Retained edge count differs from the partition")
    return {"components": components, "largest": largest, "nodes": count, "edges": edges}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topology", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--database", type=Path)
    a = parser.parse_args()
    print(json.dumps(prepare_leaf_view(a.topology, a.output, database=a.database), ensure_ascii=False))


if __name__ == "__main__":
    main()
