"""Typed inference graph for absolute-position BERT, RoBERTa and XLM-R text encoders.

The signature describes computations, tokenizer semantics and parameter sharing.
Bindings point to the checkpoint tensors consumed on the path to the sentence vector.
The fixed-length FLOP baseline counts matrix products at batch size one (two FLOPs/MAC).
"""

from collections import Counter
from hashlib import sha256
import json
from math import log2, prod
from pathlib import Path
import re


VERSION = "encoder-graph-v1"
POOL_MODES = {
    "pooling_mode_cls_token": "cls", "pooling_mode_max_tokens": "max",
    "pooling_mode_mean_tokens": "mean", "pooling_mode_mean_sqrt_len_tokens": "mean_sqrt_len",
    "pooling_mode_weightedmean_tokens": "weightedmean", "pooling_mode_lasttoken": "lasttoken",
}
CYRILLIC = re.compile(r"[А-Яа-яЁё]")


def _identity(obj):
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode("utf8")).hexdigest()


def _positive(x, name):
    if type(x) is not int or x < 1:
        raise ValueError(f"Expected a positive integer for {name}: {x!r}")
    return x


def _contained(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Encoder configuration refers outside its directory: {relative}")
    return path


def _word_paths(nodes, output):
    # Count directed routes carrying a word-lookup value to the embedding, including residual skips.
    paths = {"lookup.word": (1, 0, 0)}
    for n in nodes:
        parents = [paths[i] for i in n["inputs"] if i in paths]
        if parents:
            paths[n["id"]] = (sum(p[0] for p in parents), 1+min(p[1] for p in parents),
                              1+max(p[2] for p in parents))
    total, shortest, longest = paths[output]
    return {"word_path_log2_count": log2(total), "word_path_min_edges": shortest,
            "word_path_max_edges": longest}


def _tokenizer(base, read, vocab_size):
    config = read(base / "tokenizer_config.json", {})
    if (base / "tokenizer.json").exists():
        source = read(base / "tokenizer.json")
        model = source["model"]
        vocab = model["vocab"]
        if isinstance(vocab, list):
            vocab = {item[0]: i for i, item in enumerate(vocab)}
        if not isinstance(vocab, dict) or not vocab:
            raise ValueError("Tokenizer has no indexed vocabulary")
        algorithm = model.get("type")
        if algorithm not in {"WordPiece", "BPE", "Unigram", "WordLevel"}:
            raise ValueError(f"Unsupported tokenizer algorithm: {algorithm!r}")
        extra = {row["content"]: row["id"] for row in source.get("added_tokens", [])}
        if any(token in vocab and vocab[token] != i for token, i in extra.items()):
            raise ValueError("Tokenizer defines conflicting IDs for the same token")
        vocab.update(extra)
        token_receipt = _identity(source)
    elif (base / "vocab.txt").exists() and config.get("tokenizer_class", "BertTokenizer") in (
        "BertTokenizer", "BertTokenizerFast"
    ):
        source = (base / "vocab.txt").read_bytes()
        vocab = {word: i for i, word in enumerate(source.decode("utf8").splitlines())}
        algorithm, token_receipt = "WordPiece", sha256(source).hexdigest()
    else:
        raise ValueError("Expected tokenizer.json or a BERT WordPiece vocab.txt")
    # Transformers can register additional IDs when reconstructing a fast tokenizer.
    additions = read(base / "added_tokens.json", {})
    additions.update({item["content"]: int(i) for i, item in config.get("added_tokens_decoder", {}).items()})
    for token, index in additions.items():
        if token in vocab and vocab[token] != index:
            raise ValueError("Inconsistent added-token ID")
        vocab[token] = index
    if (len(set(vocab.values())) != len(vocab) or any(type(i) is not int or not 0 <= i < vocab_size
                                                       for i in vocab.values())):
        raise ValueError("Tokenizer IDs do not map one-to-one to existing embedding rows")
    # UTF-8 tokens outside the Russian alphabet remain in the denominator.
    counts = Counter(len(CYRILLIC.findall(t)) for t in vocab)
    russian = len(vocab) - counts[0]
    metadata = {k: v for k, v in config.items() if k not in (
        "name_or_path", "special_tokens_map_file", "tokenizer_file", "added_tokens_decoder", "auto_map")}
    metadata.update(algorithm=algorithm, tokenizer_sha256=token_receipt,
                    special_tokens=read(base / "special_tokens_map.json", {}),
                    added_tokens_sha256=_identity(additions), vocabulary_size=len(vocab))
    # Include all effective tokenizer defaults without embedding local download paths.
    descriptors = {"tokenizer_vocab": len(vocab), "russian_tokens": russian,
                   "russian_token_fraction": russian / len(vocab),
                   "russian_long_token_fraction": sum(v for k, v in counts.items() if k >= 3) / max(1, russian)}
    return metadata, descriptors


def build_graph(directory, *, pooling=None, normalize=None, prefixes=None, max_length=None, flop_tokens=128):
    """Construct G from local files. Role prefixes and L2 can specify the evaluation wrapper.

    A bare Transformers checkpoint requires an explicit pooling rule. SentenceTransformers
    graphs support Transformer → Pooling → optional Normalize. Overspecified/unknown paths
    fail closed. Ports use Hugging Face layer-local names across differently prefixed states.
    """
    from .weights import tensor_inventory

    root = Path(directory).resolve()
    files = {}

    def read(path, default=None):
        if default is not None and not path.exists():
            return default
        raw = path.read_bytes()
        files[path.relative_to(root).as_posix()] = sha256(raw).hexdigest()
        return json.loads(raw)

    modules = read(root / "modules.json", [])
    stages = [m["type"].rsplit(".", 1)[-1] for m in modules]
    if modules and stages not in (["Transformer", "Pooling"], ["Transformer", "Pooling", "Normalize"]):
        raise ValueError(f"Unsupported sentence encoder pipeline: {stages}")
    if modules and [m["idx"] for m in modules] != list(range(len(modules))):
        raise ValueError("Unexpected sentence encoder module order")
    base = _contained(root, modules[0]["path"]) if modules else root
    cfg = read(base / "config.json")
    family = cfg["model_type"]
    if family not in ("bert", "roberta", "xlm-roberta"):
        raise ValueError(f"Unsupported backbone: {family}")
    if (cfg.get("is_decoder") or cfg.get("add_cross_attention") or cfg.get("pruned_heads")
            or cfg.get("position_embedding_type", "absolute") != "absolute" or cfg.get("auto_map")
            or (root / "adapter_config.json").exists()):
        raise ValueError("Expected an unpruned encoder with standard absolute-position self-attention")
    levels, width, heads, inner, vocab_size, positions, types = (
        _positive(cfg[k], k) for k in ("num_hidden_layers", "hidden_size", "num_attention_heads",
                                      "intermediate_size", "vocab_size", "max_position_embeddings", "type_vocab_size"))
    if width % heads:
        raise ValueError("Hidden width is not divisible by the number of attention heads")
    tok, descriptors = _tokenizer(base, read, vocab_size)
    if (base / "vocab.txt").exists() and not (base / "tokenizer.json").exists():
        files[(base / "vocab.txt").relative_to(root).as_posix()] = tok["tokenizer_sha256"]
    st = read(base / "sentence_bert_config.json", {})
    extra = read(root / "config_sentence_transformers.json", {})
    if extra.get("truncate_dim") is not None:
        raise ValueError("A truncated output embedding requires a separate projection contract")
    position_limit = positions if family == "bert" else positions - int(cfg.get("pad_token_id", 1)) - 1
    native_limit = st.get("max_seq_length") or min(position_limit, tok.get("model_max_length", position_limit))
    limit = _positive(max_length if max_length is not None else native_limit, "input token limit")
    if limit > position_limit:
        raise ValueError("Input exceeds the backbone's position embedding range")
    if modules:
        pc = read(_contained(root, modules[1]["path"]) / "config.json")
        if pc.get("word_embedding_dimension", width) != width:
            raise ValueError("Pooling has a different input dimension")
        flags = {k for k, v in pc.items() if k.startswith("pooling_mode_") and v is True}
        if flags - POOL_MODES.keys() or not flags:
            raise ValueError(f"Unsupported pooling modes: {sorted(flags)}")
        modes = [v for k, v in POOL_MODES.items() if k in flags]
    else:
        pc, modes = {}, []
    if pooling is not None:
        given = [pooling] if isinstance(pooling, str) else list(pooling)
        if not given or len(set(given)) != len(given) or any(m not in POOL_MODES.values() for m in given):
            raise ValueError("Unknown explicit pooling function")
        modes = given
    if not modes:
        raise ValueError("Supply the published pooling rule for a bare encoder")
    if normalize is not None and type(normalize) is not bool:
        raise ValueError("normalize must be a boolean")
    normalize = "Normalize" in stages if normalize is None else normalize
    prompts = extra.get("prompts") or {}
    default = extra.get("default_prompt_name")
    roles = {r: prompts.get(r, prompts[default] if default is not None else "") for r in ("query", "passage")}
    if prefixes is not None:
        if prefixes.keys() != roles.keys():
            raise ValueError("Specify both query and passage prefixes")
        roles = dict(prefixes)
    if any(not isinstance(s, str) for s in roles.values()):
        raise ValueError("Every role prefix must be a string")
    inventory = tensor_inventory(base)
    suffix = "embeddings.word_embeddings.weight"
    prefixes_found = [name[:-len(suffix)] for name in inventory
                      if name in (suffix, "bert." + suffix, "roberta." + suffix)]
    if len(prefixes_found) != 1:
        raise ValueError("Expected exactly one BERT-family word embedding table")
    prefix = prefixes_found[0]
    ports, nodes = {}, []

    def node(name, op, inputs, shape, dtype="float", **attrs):
        nodes.append({"id": name, "op": op, "inputs": list(inputs), "shape": list(shape),
                      "dtype": dtype, "attributes": attrs})
        return name

    def port(name, node_id, role, shape, layer=None):
        actual = prefix + name
        t = inventory.get(actual)
        if t is None or list(t["shape"]) != list(shape):
            raise ValueError(f"Missing or incompatible tensor binding: {actual}, expected {shape}")
        ports[name] = {"tensor": actual, "shape": list(shape), "dtype": t["dtype"],
                       "file": (base / t["file"]).relative_to(root).as_posix(),
                       "alias_of": t.get("alias_of"), "node": node_id, "role": role, "layer": layer}

    bn, hidden = ["B", "N"], ["B", "N", width]
    text = node("text", "TextInput", [], ["B"], "string")
    role = node("role", "RoleInput", [], ["B"], "enum", values=["query", "passage"])
    text = node("prompt", "PrependByRole", [text, role], ["B"], "string", prefixes=roles)
    packet = node("tokenize", "TokenizeAndPad", [text], ["B", "N"], "token_batch", tokenizer=tok,
                  max_length=limit, st_do_lower_case=st.get("do_lower_case", False))
    ids = node("token_ids", "InputIds", [packet], bn, "int")
    mask = node("mask", "AttentionMask", [packet], bn, "bool")
    seg = node("segments", "SegmentIdsOrZero", [packet], bn, "int")
    position = node("positions", "Positions", [ids], bn, "int",
                    rule="arange" if family == "bert" else "nonpad_cumsum_plus_padding_index",
                    pad_token_id=cfg.get("pad_token_id", 0 if family == "bert" else 1))
    tables = []
    for kind, axis, source in (("word", vocab_size, ids), ("position", positions, position),
                               ("token_type", types, seg)):
        n = node("lookup." + kind, "EmbeddingLookup", [source], hidden)
        port(f"embeddings.{kind}_embeddings.weight", n, kind + "_embedding", [axis, width])
        tables.append(n)
    epsilon = float(cfg.get("layer_norm_eps", 1e-12))
    if not 0 < epsilon < 1:
        raise ValueError("Invalid LayerNorm epsilon")

    def norm(n, path, source, level=None):
        n = node(n, "LayerNorm", [source], hidden, epsilon=epsilon, axis=-1)
        port(path + ".weight", n, "norm_scale", [width], level)
        port(path + ".bias", n, "norm_bias", [width], level)
        return n

    def affine(n, path, source, in_width, out_width, role, level):
        n = node(n, "Linear", [source], [*bn, out_width])
        port(path + ".weight", n, role + "_weight", [out_width, in_width], level)
        port(path + ".bias", n, role + "_bias", [out_width], level)
        return n

    x = norm("embedding.norm", "embeddings.LayerNorm", node("embedding.sum", "Add", tables, hidden))
    for i in range(levels):
        path = f"encoder.layer.{i}."
        name = f"block.{i}."
        q, k, v = [affine(name+r, path+"attention.self."+r, x, width, width, r, i)
                   for r in ("query", "key", "value")]
        scores = node(name+"scores", "ScaledHeadDot", [q, k], ["B", heads, "N", "N"],
                      heads=heads, head_width=width//heads)
        attention = node(name+"softmax", "MaskedSoftmax", [scores, mask], ["B", heads, "N", "N"], axis=-1)
        context = node(name+"context", "HeadWeightedSumAndConcat", [attention, v], hidden)
        y = affine(name+"project", path+"attention.output.dense", context, width, width, "attention_output", i)
        x = norm(name+"attention_norm", path+"attention.output.LayerNorm",
                 node(name+"attention_residual", "Add", [x, y], hidden), i)
        y = affine(name+"expand", path+"intermediate.dense", x, width, inner, "ffn_in", i)
        y = node(name+"activation", "Activation", [y], [*bn, inner], function=cfg.get("hidden_act", "gelu"))
        y = affine(name+"reduce", path+"output.dense", y, inner, width, "ffn_out", i)
        x = norm(name+"norm", path+"output.LayerNorm", node(name+"residual", "Add", [x, y], hidden), i)
    dim = width * len(modes)
    x = node("pool", "PoolAndConcatenate", [x, mask, packet], ["B", dim],
             modes=modes, include_prompt=pc.get("include_prompt", True))
    if normalize:
        x = node("normalize", "L2Normalize", [x], ["B", dim], axis=-1)

    consumed = {p["tensor"] for p in ports.values()}
    omitted = {}
    for key in sorted(inventory.keys() - consumed):
        relative = key.removeprefix(prefix)
        if relative in ("embeddings.position_ids", "embeddings.token_type_ids"):
            omitted[key] = "generated_index_buffer"
        elif relative.startswith("pooler."):
            omitted[key] = "backbone_pooler_outside_embedding_path"
        elif key.split(".", 1)[0] in ("cls", "lm_head", "classifier", "qa_outputs", "score"):
            omitted[key] = "task_head_outside_embedding_path"
        else:
            raise ValueError(f"Unsupported unbound tensor: {key}")
    by_storage = {}
    for name, p in ports.items():
        by_storage.setdefault(p["alias_of"] or p["tensor"], []).append(name)
    count = sum(prod(ports[names[0]]["shape"]) for names in by_storage.values())
    length = _positive(flop_tokens, "FLOP reference length")
    flops = 2 * levels * (length * (4 * width**2 + 2 * width * inner) + 2 * length**2 * width)
    descriptors.update(_word_paths(nodes, x))
    descriptors.update(parameter_count=count, flops=flops, flop_tokens=length, flop_length_supported=int(length <= limit), layers=levels,
                       width=width, heads=heads, head_width=width//heads, intermediate_width=inner,
                       context_length=limit, vocab_size=vocab_size, mean_pool=int("mean" in modes),
                       cls_pool=int("cls" in modes), normalized=int(normalize), output_width=dim,
                       word_embedding_fraction=vocab_size*width/count,
                       role_prefixes_differ=int(roles["query"] != roles["passage"]))
    logical_ports = {name: {"node": p["node"], "shape": p["shape"], "dtype": p["dtype"],
                            "shared_slots": sorted(by_storage[p["alias_of"] or p["tensor"]])}
                     for name, p in ports.items()}
    structure = _identity({"version": VERSION, "nodes": nodes, "ports": logical_ports, "output": x})
    return {"version": VERSION, "family": family, "nodes": nodes, "output": x, "ports": ports,
            "unused_tensors": omitted, "descriptors": descriptors, "structure_sha256": structure,
            "files": files}
