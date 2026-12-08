"""Post-release diagnostic for the registered Sber pair: hash unmodified bytes of every tensor."""

import argparse
from hashlib import sha256
import math
from pathlib import Path

import numpy as np

from research.language_resources.storage import atomic_json, read_json
from . import panel
from .equivalent_graph import MANIFEST, NLU, MT
from .weights import _DTYPES, _safe_headers


def hash_tensors(path):
    records = _safe_headers(path)
    result = {}
    with path.open("rb") as stream:
        for name, slot in records.items():
            count = math.prod(slot["shape"]) * np.dtype(_DTYPES[slot["dtype"]]).itemsize
            stream.seek(slot["offset"])
            h = sha256()
            while count:
                chunk = stream.read(min(count, 4 << 20))
                if not chunk:
                    raise ValueError(f"Unexpected end of {name}")
                h.update(chunk)
                count -= len(chunk)
            result[name] = h.hexdigest()
    return result


def audit(work):
    registry = read_json(MANIFEST)
    dest = work / "model_representation/equivalent_graph"
    release = read_json(dest / "active.json")["id"]
    freeze = read_json(dest / "releases" / release / "results.json")["freeze"]
    hashes = {}
    for name in (NLU, MT):
        spec = registry["models"][name]
        path = panel._directories(work, name, spec)[0]
        panel._verify(path, spec)
        hashes[name] = hash_tensors(path / "model.safetensors")
    if hashes[NLU].keys() != hashes[MT].keys():
        raise ValueError("Different tensor names")
    shared = sorted(k for k, h in hashes[NLU].items() if h == hashes[MT][k])
    target = dest / "tensor-byte-diagnostic.json"
    atomic_json(target, {"post_release": release, "freeze": freeze, "hashes": hashes, "exactly_equal": shared})
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=panel.DEFAULT_WORK)
    print(audit(parser.parse_args().work))
