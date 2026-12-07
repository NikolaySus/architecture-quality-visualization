"""Verify external scoring inputs before freezing or replaying the first task cycle."""

import re
import unicodedata

from research.language_resources.storage import Workspace, digest_file, read_json
from . import task_index


TOKEN_PART = r"[^\W_](?:[^\W_]|[\u0300-\u036f])*"
EXPECTED_PATTERN = rf"{TOKEN_PART}(?:[-'’]{TOKEN_PART})*"
EXPECTED_UNICODE = "15.0.0"
TOPOLOGY_SHA256 = "ccb8568677f7c687ae66bfa9b4f2c122dd6de9b0725f19e0d12bc9314dcd3be5"
COORDINATES = ("edge_index.npy", "edge_source.npy", "node_ids.npy", "node_kind.npy")


def verify_inputs(workspace=None):
    """Read-only preflight. Hash all four arrays actually used to follow typed sense paths."""
    pattern = task_index.WORD_PATTERN
    unicode_version = unicodedata.unidata_version
    if (pattern.pattern, pattern.flags, unicode_version) != (EXPECTED_PATTERN, re.UNICODE, EXPECTED_UNICODE):
        raise ValueError("Tokenizer pattern, flags or Unicode tables changed; register a new scoring rule")
    ws = workspace or Workspace()
    generation = ws.generation()
    if not generation:
        raise ValueError("Active language graph is unavailable")
    base = ws.root/"tensor"/generation["id"]
    manifest_path = base/"manifest.json"
    if digest_file(manifest_path) != TOPOLOGY_SHA256:
        raise ValueError("Published topology manifest differs from the first task cycle")
    manifest = read_json(manifest_path)
    if manifest["generation"]["id"] != generation["id"]:
        raise ValueError("Published topology belongs to another graph")
    hashes = {}
    for name in COORDINATES:
        path = base/name
        expected = manifest["files"][name]
        if path.stat().st_size != expected["bytes"] or digest_file(path) != expected["sha256"]:
            raise ValueError(f"Corrupt topology coordinate: {name}")
        hashes[name] = expected["sha256"]
    return {"tokenizer":{"pattern":pattern.pattern, "flags":int(pattern.flags), "unicode":unicode_version},
            "topology_manifest_sha256":TOPOLOGY_SHA256, "topology_coordinates_sha256":hashes}
