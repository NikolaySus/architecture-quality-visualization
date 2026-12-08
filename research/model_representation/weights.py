"""Task-independent numeric descriptions of encoder parameters bound to graph ports."""

from collections import defaultdict
from hashlib import file_digest, sha256
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np


# Fixed before benchmark outcomes; each foil has the same broad syntactic category.
# The order is part of the protocol. Unknown tokens and ties contribute half a win.
LEXICAL_TRIPLETS = {
    "nouns": (
        ("автомобиль", "машина", "дорога"), ("дом", "жилище", "улица"),
        ("врач", "доктор", "пациент"), ("корабль", "судно", "волна"),
        ("работа", "труд", "отдых"), ("ошибка", "промах", "попытка"),
        ("мороз", "холод", "ветер"), ("путь", "дорога", "поезд"),
    ),
    "verbs": (
        ("бежать", "мчаться", "стоять"), ("глядеть", "смотреть", "слушать"),
        ("беседовать", "разговаривать", "молчать"), ("мыслить", "думать", "забывать"),
        ("охранять", "защищать", "нападать"), ("закончить", "завершить", "начать"),
        ("помогать", "содействовать", "мешать"), ("бросить", "кинуть", "поймать"),
    ),
    "adjectives": (
        ("смелый", "храбрый", "робкий"), ("скорый", "быстрый", "медленный"),
        ("тихий", "негромкий", "резкий"), ("крепкий", "прочный", "хрупкий"),
        ("печальный", "грустный", "весёлый"), ("древний", "старинный", "будущий"),
        ("маленький", "крохотный", "огромный"), ("умный", "разумный", "хитрый"),
    ),
}


_DTYPES = {
    "F64": "<f8", "F32": "<f4", "F16": "<f2", "BF16": "<u2", "I64": "<i8", "I32": "<i4",
    "I16": "<i2", "I8": "i1", "U64": "<u8", "U32": "<u4", "U16": "<u2", "U8": "u1", "BOOL": "?",
}
_FLOATS = {"F16", "F32", "F64", "BF16"}
_TORCH_DTYPES = {"torch.float64": "F64", "torch.float32": "F32", "torch.float16": "F16",
                 "torch.bfloat16": "BF16", "torch.int64": "I64", "torch.int32": "I32",
                 "torch.int16": "I16", "torch.int8": "I8", "torch.uint8": "U8", "torch.bool": "BOOL"}


def _read_json(path):
    return json.loads(path.read_bytes())


def _sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _layout(directory):
    """Prefer interoperable safetensors, including indexed multi-shard checkpoints."""
    for base, ext in (("model", ".safetensors"), ("pytorch_model", ".bin")):
        filename = base + ext
        index = directory / (filename + ".index.json")
        if index.is_file():
            keys = _read_json(index)["weight_map"]
            if not keys:
                raise ValueError("Empty weight index")
            names = sorted(set(keys.values()))
            if any(Path(n).name != n or not n.endswith(ext) for n in names):
                raise ValueError("Invalid checkpoint shard filename")
            return [directory / n for n in names], keys, index
        if (directory / filename).is_file():
            return [directory / filename], None, None
    raise FileNotFoundError(f"No supported model.safetensors or pytorch_model.bin weights in {directory}")


def _safe_headers(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        raw_len = stream.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header in {path.name}")
        n = struct.unpack("<Q", raw_len)[0]
        if n == 0 or n > min(100_000_000, size-8):
            raise ValueError(f"Invalid safetensors header length in {path.name}")
        data = json.loads(stream.read(n))
    metadata = data.pop("__metadata__", {})
    records, intervals = {}, []
    for name, entry in data.items():
        shape = entry["shape"]
        if any(type(s) is not int or s < 0 for s in shape):
            raise ValueError(f"Invalid shape for {name}")
        dtype = entry["dtype"]
        if dtype not in _DTYPES:
            raise ValueError(f"Unsupported storage type {dtype} for {name}")
        a, b = entry["data_offsets"]
        if (type(a) is not int or type(b) is not int or a < 0 or b > size-8-n or
                b-a != math.prod(shape)*np.dtype(_DTYPES[dtype]).itemsize):
            raise ValueError(f"Invalid safetensors offset for {name}")
        intervals.append((a, b))
        records[name] = {"shape": shape, "dtype": dtype, "file": path.name, "alias_of": None,
                         "offset": 8+n+a}
    end = 0
    for a, b in sorted(intervals):
        if a != end:
            raise ValueError(f"Unaccounted storage or overlapping tensors in {path.name}")
        end = b
    if end != size-8-n:
        raise ValueError(f"Trailing tensor storage in {path.name}")
    for alias, target in metadata.items():
        if alias not in records and target in records and records[target]["alias_of"] is None:
            records[alias] = dict(records[target], alias_of=target)
    return records


def _torch_load(path):
    import torch
    # Older weights may use the legacy non-zip container.
    with path.open("rb") as stream:
        zipped = stream.read(4) == b"PK\x03\x04"
    tensors = torch.load(path, map_location="cpu", weights_only=True, mmap=zipped)
    if not isinstance(tensors, dict) or not all(isinstance(x, torch.Tensor) for x in tensors.values()):
        raise ValueError("Expected a tensor-only Hugging Face state dict")
    return tensors


def _torch_header(path):
    groups, records = {}, {}
    for k, t in sorted(_torch_load(path).items()):
        dtype = _TORCH_DTYPES.get(str(t.dtype))
        if dtype is None or str(t.layout) != "torch.strided":
            raise ValueError(f"Unsupported torch layout or type for {k}")
        # Exactly the same view may be shared. Distinct offsets or strides may not.
        key = (t.untyped_storage().data_ptr(), t.storage_offset(), tuple(t.shape), t.stride(), dtype)
        alias = groups.get(key) if t.numel() else None
        groups.setdefault(key, k)
        records[k] = {"shape": list(t.shape), "dtype": dtype, "file": path.name, "alias_of": alias}
    return records


def _runtime():
    configured = os.environ.get("MODEL_REPRESENTATION_PYTHON")
    root = Path(__file__).resolve().parents[1] / "language_resources/work/enrichment/probe-runtime"
    candidate = Path(configured) if configured else root / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not candidate.is_file():
        raise RuntimeError("Set MODEL_REPRESENTATION_PYTHON to Python with torch and tokenizers installed")
    return candidate


def _child(operation, data):
    if os.environ.get("MODEL_REPRESENTATION_WEIGHT_CHILD") == "1":
        raise RuntimeError("The selected model runtime lacks a required checkpoint dependency")
    child = subprocess.run([str(_runtime()), "-I", str(Path(__file__).resolve()), operation],
                           input=json.dumps(data, ensure_ascii=False).encode(), capture_output=True,
                           env=dict(os.environ, MODEL_REPRESENTATION_WEIGHT_CHILD="1"))
    if child.returncode:
        raise RuntimeError(f"Weight reader ({operation}) failed: {child.stderr.decode('utf-8', errors='replace')}")
    return json.loads(child.stdout)


def _scan(directory):
    paths, weight_map, _ = _layout(directory)
    records = {}
    for path in paths:
        if path.suffix == ".bin":
            items = _torch_header(path)
        else:
            items = _safe_headers(path)
        if records.keys() & items.keys():
            raise ValueError(f"Duplicate tensors across checkpoint shards: {path.name}")
        records.update(items)
    if weight_map is not None:
        physical = {k: v["file"] for k, v in records.items() if not v["alias_of"]}
        if not physical.keys() <= weight_map.keys() or any(
            name not in records or records[name]["file"] != source for name, source in weight_map.items()
        ):
            raise ValueError("Checkpoint files and index disagree")
    return records


def tensor_inventory(directory):
    directory = Path(directory).resolve()
    try:
        records = _scan(directory)
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return _child("inventory", {"directory": str(directory)})
    return {name: {k: v for k, v in entry.items() if k != "offset"} for name, entry in records.items()}


def _token_ids(directory):
    from tokenizers import Tokenizer

    path = directory / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    model = _read_json(path)["model"]
    unk = model.get("unk_id")
    if unk is None and model.get("unk_token"):
        unk = tokenizer.token_to_id(model["unk_token"])
    words = sorted({word for group in LEXICAL_TRIPLETS.values() for triple in group for word in triple})
    encoded = tokenizer.encode_batch(words, add_special_tokens=False)
    return {word: item.ids if unk not in item.ids else [] for word, item in zip(words, encoded, strict=True)}


def _lexical(word_matrix, ids):
    vectors = {}
    for word, pieces in ids.items():
        if not pieces:
            continue
        if any(type(i) is not int or not 0 <= i < len(word_matrix) for i in pieces):
            raise ValueError(f"Token row outside the published embedding matrix: {word}")
        vector = np.asarray(word_matrix[pieces], dtype=np.float64).mean(axis=0)
        norm = np.linalg.norm(vector)
        if norm > 0:
            vectors[word] = vector/norm
    details = []
    for group, triples in LEXICAL_TRIPLETS.items():
        for anchor, positive, foil in triples:
            margin = None
            win = .5
            if all(w in vectors for w in (anchor, positive, foil)):
                margin = float(vectors[anchor] @ vectors[positive] - vectors[anchor] @ vectors[foil])
                # Sub-1e-12 changes in a cosine are treated as a numerical tie.
                win = 1. if margin > 1e-12 else 0. if margin < -1e-12 else .5
            details.append({"group": group, "anchor": anchor, "positive": positive, "foil": foil,
                            "margin": margin, "win": win})
    n = len(details)
    return {"triplets": details, "token_ids": ids}, {
        "lexical_win_fraction": math.fsum(r["win"] for r in details)/n,
        "lexical_coverage": sum(r["margin"] is not None for r in details)/n,
        "lexical_mean_margin": math.fsum(r["margin"] or 0 for r in details)/n,
    }


def _role(name):
    if name.startswith("embeddings.") and name.endswith("_embeddings.weight"):
        return "embedding"
    if "LayerNorm." in name:
        return "normalization"
    if ".attention." in name:
        return "attention"
    if ".intermediate." in name or ".output.dense." in name:
        return "ffn"
    return "other"


def _number_array(values, dtype, target):
    if dtype == "BF16":
        values = (np.asarray(values, dtype="<u4") << 16).view("<f4")
    return np.asarray(values, dtype=target)


def _stats(values, dtype, *, token_table):
    """Full Gram on the smaller axis, streamed in float64; no sampling by tensor row ID."""
    if not values.size:
        raise ValueError("Empty active parameter")
    if values.ndim != 2:
        ary = _number_array(values, dtype, np.float64).reshape(-1)
        squared = float(ary @ ary)
        if not math.isfinite(squared):
            raise ValueError("Non-finite active parameter")
        return {"count": values.size, "squared_l2": squared}
    # For token geometry the observable axes are tokens (rows) and hidden channels.
    # Keep this orientation for vocabulary tables even in small test checkpoints.
    tall = values.T if values.shape[0] < values.shape[1] and not token_table else values
    m, n = tall.shape
    gram = np.zeros((n, n), dtype=np.float64)
    sums = np.zeros(n, dtype=np.float64) if token_table else None
    for start in range(0, m, 4096):
        block = _number_array(tall[start:start+4096], dtype, np.float64)
        gram += block.T @ block
        if token_table:
            sums += block.sum(axis=0)
    squared = float(gram.trace())
    if not math.isfinite(squared):
        raise ValueError("Non-finite active parameter")
    moment = float(np.einsum("ij,ij->", gram, gram))
    rank = squared**2/moment if moment > 0 else 0.
    stats = {"count": values.size, "squared_l2": squared,
             "participation_rank": rank, "rank_fraction": min(1., rank/min(m, n))}
    if token_table:
        centroid = sums/m
        # tr(centered Gram)/tr(raw Gram) removes the contribution of the common centroid.
        mean_energy = float(centroid @ centroid)*m
        stats["centroid_energy_fraction"] = mean_energy / squared if squared else 0.
        centered = gram - np.outer(sums, centroid)
        trace = max(0., float(centered.trace()))
        centered_moment = float(np.einsum("ij,ij->", centered, centered))
        stats["centered_rank_fraction"] = (min(1., trace**2 / (centered_moment * min(m-1, n)))
                                             if centered_moment > 0 and min(m-1, n) > 0 else 0.)
        stats["leading_energy_fraction"] = float(np.linalg.eigvalsh(gram)[-1]) / squared if squared else 0.
    return stats


def _arrays(directory, entries, names):
    """Yield each unique active tensor once. Retain at most one torch shard at a time."""
    paths = defaultdict(list)
    for name in names:
        paths[entries[name]["file"]].append(name)
    for filename, keys in sorted(paths.items()):
        path = directory / filename
        state = _torch_load(path) if path.suffix == ".bin" else None
        for name in sorted(keys):
            entry = entries[name]
            if entry["dtype"] not in _FLOATS:
                raise ValueError(f"Unsupported active parameter type {entry['dtype']} for {name}")
            if state is None:
                array = np.memmap(path, dtype=_DTYPES[entry["dtype"]], mode="r", offset=entry["offset"],
                                  shape=tuple(entry["shape"]))
            else:
                t = state[name].detach()
                if entry["dtype"] == "BF16":
                    import torch
                    t = t.view(torch.int16)
                array = t.numpy()
            yield name, array


def build_weights(directory, graph):
    """Describe the checkpoint, its graph-bound active weights and a fixed lexical contrast bank.

    Optional packages are loaded only for tokenization and PyTorch .bin input. The dedicated
    offline runtime from the language study can be selected with MODEL_REPRESENTATION_PYTHON.
    """
    directory = Path(directory).resolve()
    ports = graph["ports"]
    if "embeddings.word_embeddings.weight" not in ports:
        raise ValueError("Expected a graph with an input token embedding table")
    weight_dirs = {Path(port["file"]).parent for port in ports.values()}
    if len(weight_dirs) != 1:
        raise ValueError("Expected one graph-bound backbone checkpoint directory")
    relative = weight_dirs.pop()
    source_dir = (directory / relative).resolve()
    if relative.is_absolute() or not source_dir.is_relative_to(directory):
        raise ValueError("Graph references a checkpoint outside the model directory")
    try:
        entries = _scan(source_dir)
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        return _child("weights", {"directory": str(directory), "graph": graph})
    bound = defaultdict(list)
    for canonical, port in sorted(ports.items()):
        actual = port["tensor"]
        entry = entries.get(actual)
        if (entry is None or any(entry[k] != port[k] for k in ("shape", "dtype")) or
                (relative / entry["file"]).as_posix() != port["file"]):
            raise ValueError(f"Weight binding differs from the graph: {canonical}")
        physical = entry["alias_of"] or actual
        bound[physical].append(canonical)
    paths, _, idx = _layout(source_dir)
    paths += [source_dir / "tokenizer.json"]
    if idx:
        paths.append(idx)
    checksums = {p.relative_to(directory).as_posix(): _sha(p) for p in paths}
    word_port = ports["embeddings.word_embeddings.weight"]["tensor"]
    word_name = entries[word_port]["alias_of"] or word_port
    stats_by_name = {}
    for name, values in _arrays(source_dir, entries, bound):
        dtype = entries[name]["dtype"]
        stats_by_name[name] = _stats(values, dtype, token_table=name == word_name)
        if name == word_name:
            try:
                ids = _token_ids(source_dir)
            except ModuleNotFoundError as exc:
                if exc.name != "tokenizers":
                    raise
                ids = _child("tokens", {"directory": str(source_dir)})
            # Only these rows need conversion from bfloat16 for the lexical contrasts.
            used = sorted({i for pieces in ids.values() for i in pieces})
            if any(i < 0 or i >= len(values) for i in used):
                raise ValueError("Tokenizer vocabulary exceeds model embeddings")
            rows = _number_array(values[used], dtype, np.float64)
            local = {global_id: i for i, global_id in enumerate(used)}
            local_ids = {word: [local[i] for i in pieces] for word, pieces in ids.items()}
            lexical, lex_scores = _lexical(rows, local_ids)
            lexical["token_ids"] = ids
    inventory = {}
    for name, entry in sorted(entries.items()):
        physical = entry["alias_of"] or name
        inventory[name] = {k: v for k, v in entry.items() if k != "offset"}
        inventory[name]["file"] = (relative / entry["file"]).as_posix()
        inventory[name]["ports"] = bound.get(physical, [])
    matrices = {}
    role_stats = defaultdict(list)
    layers = defaultdict(list)
    linear_ranks = []
    for physical, names in bound.items():
        stats = stats_by_name[physical]
        for category in {_role(n) for n in names}:
            role_stats[category].append(stats)
        for canonical in names:
            layer = ports[canonical].get("layer")
            if layer is not None:
                layers[int(layer)].append(stats)
            if "rank_fraction" not in stats:
                continue
            matrices[canonical] = dict(stats, tensor=physical)
            if _role(canonical) in ("attention", "ffn"):
                linear_ranks.append(stats["rank_fraction"])
    n = sum(v["count"] for v in stats_by_name.values())
    norm2 = math.fsum(v["squared_l2"] for v in stats_by_name.values())
    embedding = stats_by_name[word_name]
    descriptors = {
        "parameter_count": n, "baseline_l2": math.sqrt(norm2), "parameter_rms": math.sqrt(norm2/n),
        "linear_rank_fraction": float(np.mean(linear_ranks)) if linear_ranks else None,
        "vocabulary_rank_fraction": embedding["rank_fraction"],
        "vocabulary_centered_rank_fraction": embedding["centered_rank_fraction"],
        "vocabulary_centroid_energy": embedding["centroid_energy_fraction"],
        "vocabulary_leading_energy": embedding["leading_energy_fraction"],
        **lex_scores,
    }
    for category, items in sorted(role_stats.items()):
        count = sum(item["count"] for item in items)
        descriptors[category + "_rms"] = math.sqrt(math.fsum(s["squared_l2"] for s in items)/count)
    layer_rms = {str(i): math.sqrt(math.fsum(x["squared_l2"] for x in layer)/sum(x["count"] for x in layer))
                 for i, layer in sorted(layers.items())}
    if layer_rms:
        first, last = layer_rms[str(min(layers))], layer_rms[str(max(layers))]
        descriptors["last_to_first_layer_rms"] = last/first if first else None
    result = {"schema": "bert-graph-weights-v1", "files_sha256": checksums,
              "tensors": inventory, "matrices": matrices, "layer_rms": layer_rms,
              "lexical": lexical, "descriptors": descriptors}
    if checksums != {p.relative_to(directory).as_posix(): _sha(p) for p in paths}:
        raise ValueError("Checkpoint input changed during weight extraction")
    return result


if __name__ == "__main__":
    operation = sys.argv[1]
    request = json.loads(sys.stdin.buffer.read())
    path = Path(request["directory"])
    if operation == "tokens":
        result = _token_ids(path)
    elif operation == "inventory":
        result = tensor_inventory(path)
    elif operation == "weights":
        result = build_weights(path, request["graph"])
    else:
        raise ValueError(f"Unknown weight extraction operation: {operation}")
    sys.stdout.buffer.write(json.dumps(result, allow_nan=False, ensure_ascii=False).encode())
