"""Frozen, outcome-blind panel of real encoder checkpoints and their published Russian MTEB targets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha1, sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from filelock import FileLock

from research.language_resources.storage import atomic_json


MODULE = Path(__file__).resolve().parent
REGISTRY = MODULE / "panel_manifest.json"
DEFAULT_WORK = MODULE.parent / "rumteb_benchmark_selection/work"
LEGACY_MODELS = MODULE.parent / "language_resources/work/enrichment/probe-models"


def _read(path):
    return json.loads(path.read_bytes())


def _content(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def _matches(path, size, checksum):
    """Hugging Face provides LFS SHA-256 for large blobs and Git blob SHA-1 otherwise."""
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as stream:
        if len(checksum) == 64:
            actual = file_digest(stream, "sha256")
        elif len(checksum) == 40:
            actual = sha1(f"blob {size}\0".encode())
            while block := stream.read(1 << 20):
                actual.update(block)
        else:
            raise ValueError("Missing upstream file identity")
    return actual.hexdigest() == checksum


def _download(url, dest, size, checksum):
    if size is not None and _matches(dest, size, checksum):
        return
    if size is None and dest.is_file() and _matches(dest, dest.stat().st_size, checksum):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The per-model lock protects this shared resume point across interrupted fetches.
    part = dest.with_name(dest.name + ".partial")
    if size is not None and part.is_file() and part.stat().st_size >= size:
        if _matches(part, size, checksum):
            part.replace(dest)
            return
        part.unlink()
    cmd = ["curl.exe" if os.name == "nt" else "curl", "--fail", "--silent", "--show-error", "--location",
           "--connect-timeout", "25", "--speed-time", "120", "--speed-limit", "1024",
           "--retry", "2", "--retry-delay", "2", "--output", str(part), url]
    if part.exists():
        resumed = subprocess.run([cmd[0], "--continue-at", "-", *cmd[1:]])
        if resumed.returncode == 33:  # An origin without byte ranges requires a clean request.
            part.unlink(missing_ok=True)
            subprocess.run(cmd, check=True)
        else:
            resumed.check_returncode()
    else:
        subprocess.run(cmd, check=True)
    if not _matches(part, part.stat().st_size if size is None else size, checksum):
        part.unlink()
        raise ValueError(f"Downloaded file failed checksum verification: {url}")
    part.replace(dest)


def _directories(work, name, model):
    root = Path(work) / "model_representation"
    key = name.replace("/", "--")
    return root / "checkpoints" / key / model["revision"], root / "published_targets" / key / model["revision"]


def _result_url(registry, name, revision, task):
    repo = registry["results_repository"]
    commit = registry["results_commit"]
    return f"https://raw.githubusercontent.com/{repo}/{commit}/results/{name.replace('/', '__')}/{revision}/{task}.json"


def _verify(directory, model, verify_files=True):
    marker = directory / "verified.json"
    if not marker.is_file() or _read(marker) != {"manifest": _content(model)}:
        raise FileNotFoundError(f"Complete the checksum-verified fetch for {directory}")
    if verify_files:
        for filename, (size, checksum) in model["files"].items():
            if not _matches(directory / filename, size, checksum):
                raise ValueError(f"Checkpoint file differs from the registered source: {directory / filename}")


def _fetch_model(work, registry, name):
    spec = registry["models"][name]
    model, targets = _directories(work, name, spec)
    model.mkdir(parents=True, exist_ok=True)
    legacy = LEGACY_MODELS / name
    with FileLock(str(model / "fetch.lock")):
        for filename, (size, checksum) in spec["files"].items():
            path = model / filename
            if _matches(path, size, checksum):
                continue
            # A different checkpoint revision can carry an identical content-addressed blob.
            # Copy bytes to keep the old published probe bundle independent.
            local = next((p for p in legacy.glob("*/" + filename) if _matches(p, size, checksum)), None)
            if local is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                try:
                    shutil.copyfile(local, tmp_path)
                    if not _matches(tmp_path, size, checksum):
                        raise ValueError(f"Changed local checkpoint blob during reuse: {local}")
                    tmp_path.replace(path)
                finally:
                    tmp_path.unlink(missing_ok=True)
            else:
                url = f"https://huggingface.co/{name}/resolve/{spec['revision']}/{quote(filename)}?download=true"
                _download(url, path, size, checksum)
        for task, (checksum, _dataset, _runner, _key) in spec["targets"].items():
            url = _result_url(registry, name, spec["revision"], task)
            _download(url, targets / (task + ".json"), None, checksum)
        atomic_json(model / "verified.json", {"manifest": _content(spec)})
        print(f"Verified {name} @ {spec['revision']}", flush=True)


def fetch(work=DEFAULT_WORK, model_ids=None, workers=4):
    registry = _read(REGISTRY)
    selected = list(registry["models"] if model_ids is None else model_ids)
    if len(set(selected)) != len(selected) or not set(selected) <= registry["models"].keys():
        raise ValueError("Invalid model selection")
    if workers < 1 or workers > 8:
        raise ValueError("Use 1 to 8 simultaneous model downloads")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(lambda name: _fetch_model(work, registry, name), selected))


def panel_models(work=DEFAULT_WORK, *, verify=True, available_only=False):
    """Return model metadata only. Missing or damaged required inputs fail closed."""
    rows = []
    for name, spec in _read(REGISTRY)["models"].items():
        path, _ = _directories(work, name, spec)
        if not (path / "verified.json").is_file():
            if available_only:
                continue
            raise FileNotFoundError(f"Run panel fetch for {name}")
        _verify(path, spec, verify_files=verify)
        rows.append({"model_id": name, "path": path, **{key: spec[key] for key in
                     ("family", "revision", "prompts", "pooling", "prior_encoder", "training_disclosure")}})
    return rows


def _target(path, task, axis, receipt):
    checksum, dataset, runner, field = receipt
    if not _matches(path, path.stat().st_size, checksum):
        raise ValueError(f"Published score artifact differs from its frozen revision: {path}")
    record = _read(path)
    if (record["task_name"], record["dataset_revision"], record["mteb_version"]) != (task, dataset, runner):
        raise ValueError(f"Wrong published task version: {path}")
    split, subset, _metric = axis
    rows = [r for r in record["scores"][split] if r.get("hf_subset") == subset]
    if len(rows) != 1:
        raise ValueError(f"Missing or duplicated {subset}/{split} score in {path}")
    value = rows[0][field]
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Invalid score on the 0–1 scale")
    return float(value)


def quality_targets(model_ids=None, work=DEFAULT_WORK):
    """Open only the registered, revision-specific labels, keyed by model ID and benchmark."""
    registry = _read(REGISTRY)
    names = tuple(registry["models"] if model_ids is None else model_ids)
    if len(set(names)) != len(names) or not set(names) <= registry["models"].keys():
        raise ValueError("Unknown or duplicate model in target lookup")
    values = {}
    for name in names:
        spec = registry["models"][name]
        _, targets = _directories(work, name, spec)
        values[name] = {task: _target(targets / (task + ".json"), task, registry["task_axes"][task], receipt)
                        for task, receipt in spec["targets"].items()}
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "verify"))
    parser.add_argument("--work", type=Path, default=DEFAULT_WORK)
    parser.add_argument("--model", action="append")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.work, args.model, args.workers)
    else:
        print(f"Verified {len(panel_models(args.work))} registered model snapshots")
