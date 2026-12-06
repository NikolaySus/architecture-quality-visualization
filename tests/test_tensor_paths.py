import json

import numpy as np
import pytest

from research.language_resources import tensor_paths as paths
from research.language_resources.tensor_export import export_tensor
from test_tensor_export import _graph


def test_typed_paths_compare_every_lookup_to_sqlite(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "BATCH", 1)
    database, topology, output = (tmp_path / name for name in ("graph.sqlite", "topology", "paths"))
    nodes, edges = _graph(database)
    export_tensor(database, topology)
    built = paths.prepare_path_index(topology, output, database=database)
    assert built["verified_edge_rows"] == {"in": 3, "out": 3}
    assert paths.prepare_path_index(topology, output, database=database) == built
    for vertex, _ in nodes:
        for predicate in {p for _, _, p, _, _ in edges}:
            for direction in ("in", "out"):
                expected = []
                for identifier, s, p, o, source in sorted(edges):
                    anchor, neighbor = (s, o) if direction == "out" else (o, s)
                    if p == predicate and anchor == vertex:
                        expected.append({"node_id": neighbor, "edge_id": identifier, "source": source})
                for limit in (0, 1, 20):
                    result = paths.typed_neighbors(topology, output, vertex, predicate, direction, limit)
                    assert result["neighbors"] == expected[:limit]
                    assert result["total"] == len(expected)
                    assert result["truncated"] == (len(expected) > limit)
                    json.dumps(result)
    with pytest.raises(ValueError, match="Unknown graph vertex"):
        paths.typed_neighbors(topology, output, "0" * 64, "text:contains")
    with pytest.raises(ValueError, match="limit"):
        paths.prepare_path_index(topology, output, database=database, max_bytes=database.stat().st_size)
    file = output / "out_order.npy"
    file.write_bytes(file.read_bytes()[:-1])
    with pytest.raises(ValueError, match="integrity"):
        paths.prepare_path_index(topology, output)


def test_typed_paths_empty_and_invalid_permutations(tmp_path):
    db, topology, output = (tmp_path / name for name in ("empty.sqlite", "topology", "paths"))
    _graph(db, empty=True)
    export_tensor(db, topology)
    assert paths.prepare_path_index(topology, output)["edges"] == 0
    assert list(np.load(output / "indptr.npy")) == [0]
    coordinates = np.array([[1, 0, 2], [1, 0, 2], [2, 1, 1]], dtype=np.uint32)
    offsets = np.array([0, 2, 3], dtype=np.uint64)
    for bad_order in ([1, 0, 2], [0, 0, 2], [0, 2, 1], [0, 1, 3]):
        with pytest.raises(ValueError):
            paths._verify_order(coordinates, np.array(bad_order), offsets, 0)
