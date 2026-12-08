"""Deterministic extraction and lookup of one model, independent of benchmark data."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import tempfile

from filelock import FileLock

from research.language_resources.storage import atomic_json, digest_file, read_json
from .graph import build_graph
from .weights import build_weights


MODULE = Path(__file__).resolve().parent
REPO = MODULE.parents[1]


def checksum(data):
    return sha256(json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def source_hash(path):
    return sha256(path.read_text(encoding="utf-8").encode()).hexdigest()


def runtime():
    from research.language_resources.storage import Workspace
    default = Workspace().root / "enrichment/probe-runtime" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python = Path(os.environ.get("MODEL_REPRESENTATION_PYTHON", default))
    if not python.is_file():
        raise FileNotFoundError("Select the frozen torch/transformers runtime with MODEL_REPRESENTATION_PYTHON")
    return python


def package_model(model, root):
    """Immutable standalone representation; the cache key does not include any benchmark."""
    path = Path(model["path"]).resolve()
    weight_formats = {".safetensors", ".bin"}
    files = {f.relative_to(path).as_posix(): digest_file(f) for f in sorted(path.rglob("*"))
             if f.is_file() and f.name != "verified.json" and (f.suffix in weight_formats | {".json", ".model", ".txt"})
             and not any(part.startswith(".") for part in f.relative_to(path).parts)}
    if not any(Path(k).suffix in weight_formats for k in files):
        raise ValueError("No model weights in the checkpoint")
    bank_py = REPO / "research/language_resources/enrichment_probe_bank.py"
    worker_py = REPO / "research/rumteb_benchmark_selection/task_models_worker.py"
    contract = {"model": model["model_id"], "revision": model["revision"], "pooling": model.get("pooling"),
                "prefixes": model.get("prompts"), "normalize": True, "files": files,
                "rules": {p.name: source_hash(p) for p in
                          (Path(__file__), MODULE/"graph.py", MODULE/"weights.py", MODULE/"probes.py", bank_py, worker_py)}}
    key = checksum(contract)
    directory = root / "packages" / key
    directory.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(directory) + ".lock"):
        if directory.is_dir():
            record = read_json(directory / "receipt.json")
            if record["contract"] != contract or digest_file(directory / "representation.json") != record["sha256"]:
                raise ValueError("Damaged cached representation")
            return key, read_json(directory / "representation.json")
        with tempfile.TemporaryDirectory(dir=directory.parent) as tmp:
            staged = Path(tmp) / "package"
            staged.mkdir()
            graph = build_graph(path, pooling=contract["pooling"], normalize=True, prefixes=contract["prefixes"])
            weights = build_weights(path, graph)
            attrs = {n["id"]: n["attributes"] for n in graph["nodes"]}
            modes = attrs["pool"]["modes"]
            prefixes = attrs["prompt"]["prefixes"]
            if (modes not in (["cls"], ["mean"]) or
                    (not attrs["pool"]["include_prompt"] and any(prefixes.values()))):
                raise ValueError("Unsupported probe pooling contract")
            spec = {"pooling": modes[0], "prefixes": prefixes, "max_length": graph["descriptors"]["context_length"],
                    "do_lower_case": attrs["tokenize"]["st_do_lower_case"]}
            specfile = Path(tmp) / "probe.json"
            probe_output = Path(tmp) / "responses.json"
            atomic_json(specfile, spec)
            env = dict(os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
            modules = read_json(path / "modules.json", [])
            backbone = path / modules[0]["path"] if modules else path
            subprocess.run([str(runtime()), "-X", "utf8", "-m", "research.model_representation.probes",
                            str(backbone), str(specfile), str(probe_output)], check=True, env=env, cwd=REPO)
            obj = {"model": model["model_id"], "revision": model["revision"], "graph": graph,
                   "weights": weights, "probe": read_json(probe_output)}
            if any(digest_file(path / name) != h for name, h in files.items()):
                raise ValueError("Checkpoint changed during extraction")
            atomic_json(staged / "representation.json", obj)
            atomic_json(staged / "receipt.json", {"sha256": digest_file(staged / "representation.json"),
                                                  "contract": contract})
            staged.rename(directory)
        return key, obj


def load_package(root, key):
    """Open the exported G, W and Z data by content key, with no checkpoint or network access."""
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid package identifier")
    directory = Path(root) / "packages" / key
    receipt = read_json(directory / "receipt.json")
    if not receipt or checksum(receipt["contract"]) != key or digest_file(directory/"representation.json") != receipt["sha256"]:
        raise ValueError("Unknown or damaged encoder representation")
    return read_json(directory / "representation.json")


