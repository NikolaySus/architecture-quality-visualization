"""Frozen, task-independent sentence encoder probes. The inference worker reads local inputs only."""

from hashlib import sha1, sha256
import json
from pathlib import Path
import os
import platform
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory


MODULE = Path(__file__).resolve().parent
MODELS = json.loads((MODULE / "enrichment_probe_models.json").read_text(encoding="utf-8"))
RUNTIME = MODULE / "enrichment_probe_runtime.txt"
ROLES = ("anchor", "positive", "negative")
BATCH_SIZE = 12
REPEAT_TOLERANCE = 1e-6


def probe_bank():
    from .enrichment_probe_bank import probe_bank as frozen_bank

    return frozen_bank()


def _serialize(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _file_hash(path, algorithm="sha256"):
    state = sha256() if algorithm == "sha256" else sha1()
    if algorithm == "git_blob_sha1":
        state.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            state.update(data)
    return state.hexdigest()


def _model_files(root, spec):
    directory = root / "probe-models" / spec["model"] / spec["revision"]
    for name, record in spec["files"].items():
        path = directory / name
        key = "lfs_sha256" if "lfs_sha256" in record else "git_blob_sha1"
        algorithm = "sha256" if key == "lfs_sha256" else key
        if path.exists() and path.stat().st_size == record["bytes"] and _file_hash(path, algorithm) == record[key]:
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/{spec['model']}/resolve/{spec['revision']}/{name}"
        # Stage on the destination volume. Interrupted downloads never become a usable checkpoint.
        with TemporaryDirectory(dir=path.parent, prefix=".download-") as temp:
            staged = Path(temp) / "file"
            subprocess.run(["curl.exe" if os.name == "nt" else "curl", "--fail", "--location", "--silent",
                            "--show-error", "--retry", "3", "--connect-timeout", "25", "--max-time", "900",
                            "--output", str(staged), url], check=True)
            if staged.stat().st_size != record["bytes"] or _file_hash(staged, algorithm) != record[key]:
                raise ValueError(f"Published file hash mismatch: {spec['model']}/{name}")
            staged.replace(path)
    return directory


def _runtime(root):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["UV_CACHE_DIR"] = str(root.parent / "cache" / "uv-probes")
    directory = root / "probe-runtime"
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    marker = directory / ".requirements-sha256"
    checksum = _file_hash(RUNTIME)
    if python.is_file() and marker.exists() and marker.read_text().strip() == checksum:
        return python
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("Install uv and rerun tensor-enrich to provision the isolated CPU probe runtime.")
    if not python.is_file():
        subprocess.run([uv, "venv", "--python", sys.executable, str(directory)], env=env, check=True)
    subprocess.run([uv, "--system-certs", "pip", "install", "--python", str(python), "-r", str(RUNTIME)],
                   env=env, check=True)
    marker.write_text(checksum + "\n", encoding="ascii")
    return python


def _inputs(bank):
    return [(row, role, row[role], row["focus"][role]) for row in bank["triplets"] for role in ROLES]


def _infer(directory, spec, bank, output):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    config = _read(directory / "1_Pooling/config.json")
    pools = [key for key, value in config.items() if key.startswith("pooling_mode_") and value is True]
    expected = {"mean": "pooling_mode_mean_tokens", "cls": "pooling_mode_cls_token"}[spec["pooling"]]
    modules = [x["type"].split(".")[-1] for x in _read(directory / "modules.json")]
    if pools != [expected] or modules not in (["Transformer", "Pooling"], ["Transformer", "Pooling", "Normalize"]):
        raise ValueError(f"Unexpected published sentence-encoder pipeline: {spec['model']}")
    st_config = _read(directory / "sentence_bert_config.json")
    if st_config.get("do_lower_case", False):
        raise ValueError("Input lowercase transformation requires an explicit character coordinate mapping")
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False, use_fast=True)
    model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                      use_safetensors=True, attn_implementation="eager").eval().cpu()
    inputs = _inputs(bank)
    prefix = spec["prefix"]

    def encode():
        chunks, token_rows = [], []
        with torch.inference_mode():
            for start in range(0, len(inputs), BATCH_SIZE):
                batch = inputs[start:start + BATCH_SIZE]
                tokens = tokenizer([prefix + text for _, _, text, _ in batch], return_tensors="pt",
                                   padding=True, truncation=False, return_offsets_mapping=True)
                offsets = tokens.pop("offset_mapping")
                if offsets.shape[1] > st_config["max_seq_length"]:
                    raise ValueError("A complete frozen probe exceeds the encoder length limit")
                mask = tokens["attention_mask"]
                states = model(**tokens).last_hidden_state
                pooled = (states[:, 0, :] if spec["pooling"] == "cls" else
                          (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True))
                # Unit vectors implement the same cosine readout for all model outputs.
                chunks.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
                for ix, (row, role, _, (lo, hi)) in enumerate(batch):
                    visible = mask[ix].bool()
                    spans = offsets[ix, visible].tolist()
                    hit = [j for j, (a, b) in enumerate(spans) if a < b and a < hi + len(prefix) and lo + len(prefix) < b]
                    if not hit:
                        raise ValueError(f"Uncovered focus: {spec['model']} {row['id']} {role}")
                    token_rows.append({"triplet_id": row["id"], "role": role, "vector_row": start + ix,
                                       "input_ids": tokens["input_ids"][ix, visible].tolist(),
                                       "offsets_with_prefix": spans, "focus_token_indices": hit})
        return np.ascontiguousarray(np.vstack(chunks), dtype="<f4"), token_rows

    vectors, token_rows = encode()
    repeat, repeated_tokens = encode()
    error = float(np.max(np.abs(vectors - repeat)))
    if not np.isfinite(vectors).all() or not np.isfinite(error) or error > REPEAT_TOLERANCE or token_rows != repeated_tokens:
        raise ValueError(f"Failed deterministic repeat: {spec['model']}")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1, rtol=0, atol=2e-6):
        raise ValueError("Invalid cosine-normalized outputs")
    stem = spec["model"].replace("/", "--")
    vectors_name, tokens_name = stem + ".npy", stem + ".tokens.json"
    np.save(output / vectors_name, vectors, allow_pickle=False)
    (output / tokens_name).write_bytes(_serialize({"prefix": prefix, "items": token_rows}))
    results = []
    for i, row in enumerate(bank["triplets"]):
        anchor, pos, neg = vectors[3 * i:3 * i + 3]
        positive, negative = float(anchor @ pos), float(anchor @ neg)
        margin = positive - negative
        results.append({"model": spec["model"], "revision": spec["revision"], "triplet_id": row["id"],
                        "group": row["group"], "split": row["split"], "phenomenon": row["phenomenon"],
                        "positive_cosine": positive, "negative_cosine": negative, "margin": margin,
                        "preference": int(margin > 0) - int(margin < 0),
                        "focus_token_indices": {role: token_rows[3 * i + j]["focus_token_indices"]
                                                for j, role in enumerate(ROLES)}})
    detail = {"model": spec["model"], "revision": spec["revision"], "pooling": spec["pooling"],
              "prefix": prefix, "embeddings_file": vectors_name, "tokens_file": tokens_name,
              "dimensions": list(vectors.shape), "repeat_max_abs_error": error}
    return detail, results


def _worker(root, output):
    import importlib.metadata
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    versions = {}
    for line in RUNTIME.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        name, version = line.split("==")
        actual = importlib.metadata.version(name)
        if actual.split("+")[0] != version:
            raise RuntimeError(f"Probe runtime differs from lock: {name} {actual} vs {version}")
        versions[name] = actual
    bank = _read(output / "bank.json")
    details, responses = [], []
    for spec in MODELS:
        print(f"CPU probe inference: {spec['model']} @ {spec['revision']}", flush=True)
        detail, rows = _infer(root / "probe-models" / spec["model"] / spec["revision"], spec, bank, output)
        details.append(detail)
        responses.extend(rows)
    (output / "responses.json").write_bytes(_serialize({
        "bank_sha256": _file_hash(output / "bank.json"), "models": details, "responses": responses,
        "runtime": {"python": sys.version.split()[0], "platform": platform.platform(), "device": "cpu",
                    "precision": "float32", "batch_size": BATCH_SIZE, "intraop_threads": 1, "interop_threads": 1,
                    "torch_build": torch.__version__, "packages": versions, "repeat_tolerance": REPEAT_TOLERANCE}}))


def _summary(directory, contract):
    report = _read(directory / "report.json")
    if report["contract"] != contract:
        raise ValueError("Cached model probe contract differs")
    for name, expected in report["files"].items():
        if _file_hash(directory / name) != expected:
            raise ValueError(f"Cached probe artifact failed integrity check: {name}")
    return {"bank_path": str(directory / "bank.json"), "responses_path": str(directory / "responses.json"),
            "report_path": str(directory / "report.json"),
            **{key: report[key] for key in ("bank_sha256", "model_count", "triplet_count", "response_count",
                                            "repeat_max_abs_error")}}


def prepare_probes(workspace):
    """Get verified, graph- and benchmark-independent embeddings for the frozen bank."""
    from filelock import FileLock

    root = workspace.root / "enrichment"
    root.mkdir(parents=True, exist_ok=True)
    bank = probe_bank()
    payload = _serialize(bank)
    bank_hash = sha256(payload).hexdigest()
    contract = {"bank": bank_hash, "models": _file_hash(MODULE / "enrichment_probe_models.json"),
                "runtime": _file_hash(RUNTIME), "implementation": _file_hash(Path(__file__))}
    signature = sha256(_serialize(contract)).hexdigest()
    directory = root / "probes" / bank_hash / signature
    with FileLock(root / "probes.lock"):
        if directory.exists():
            return _summary(directory, contract)
        python = _runtime(root)
        for spec in MODELS:
            _model_files(root, spec)
        directory.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=directory.parent, prefix=".stage-") as staging:
            package = Path(staging) / "package"
            package.mkdir()
            (package / "bank.json").write_bytes(payload)
            env = os.environ.copy()
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env.pop("PYTHONPATH", None)
            subprocess.run([str(python), "-I", str(Path(__file__).resolve()), "--worker", str(root), str(package)],
                           env=env, check=True)
            result = _read(package / "responses.json")
            if len(result["responses"]) != len(MODELS) * len(bank["triplets"]):
                raise ValueError("Incomplete model probe results")
            report = {"contract": contract, "bank_sha256": bank_hash, "model_count": len(MODELS),
                      "triplet_count": len(bank["triplets"]), "response_count": len(result["responses"]),
                      "repeat_max_abs_error": max(m["repeat_max_abs_error"] for m in result["models"]),
                      "files": {path.name: _file_hash(path) for path in sorted(package.iterdir())}}
            (package / "report.json").write_bytes(_serialize(report))
            package.rename(directory)
    return _summary(directory, contract)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--worker":
        _worker(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--download":
        for spec in MODELS:
            print(_model_files(Path(sys.argv[2]), spec), flush=True)
    else:
        raise SystemExit("Use prepare_probes(workspace) from the enrichment pipeline")
