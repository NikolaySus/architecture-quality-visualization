from hashlib import sha256
import importlib.util
import json
from math import prod
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from research.model_representation.graph import build_graph


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf8")


def make_encoder(path, family="bert", *, prefix="", value=0., position_rows=12, bad_shape=False, tie_qk=False):
    path.mkdir()
    cfg = dict(model_type=family, hidden_size=4, num_hidden_layers=1, num_attention_heads=2,
               vocab_size=7, intermediate_size=7, max_position_embeddings=position_rows,
               type_vocab_size=2, pad_token_id=0 if family == "bert" else 1)
    write_json(path / "config.json", cfg)
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "##зем", "люди", "людишки"]
    write_json(path / "tokenizer.json", {"model": {"type": "WordPiece", "vocab": dict(zip(vocab, range(7)))}})
    shapes = {"embeddings.word_embeddings.weight": [7, 4], "embeddings.position_embeddings.weight": [position_rows, 4],
              "embeddings.token_type_embeddings.weight": [2, 4], "embeddings.LayerNorm.weight": [4],
              "embeddings.LayerNorm.bias": [4], "pooler.dense.weight": [4, 4], "pooler.dense.bias": [4]}
    for sub, a, b in (("attention.self.query", 4, 4), ("attention.self.key", 4, 4),
                      ("attention.self.value", 4, 4), ("attention.output.dense", 4, 4),
                      ("intermediate.dense", 7, 4), ("output.dense", 4, 7)):
        shapes[f"encoder.layer.0.{sub}.weight"] = [a, b]
        shapes[f"encoder.layer.0.{sub}.bias"] = [a]
    for sub in ("attention.output.LayerNorm", "output.LayerNorm"):
        for kind in ("weight", "bias"):
            shapes[f"encoder.layer.0.{sub}.{kind}"] = [4]
    if bad_shape:
        shapes["encoder.layer.0.attention.self.query.weight"] = [5, 4]
    h, pos = {}, 0
    if tie_qk:
        source = "encoder.layer.0.attention.self.query.weight"
        alias = "encoder.layer.0.attention.self.key.weight"
        del shapes[alias]
        h["__metadata__"] = {prefix+alias: prefix+source}
    for key, shape in sorted(shapes.items()):
        end = pos + prod(shape) * 4
        h[prefix + key] = {"shape": shape, "dtype": "F32", "data_offsets": [pos, end]}
        pos = end
    header = json.dumps(h).encode()
    header += b" " * (-len(header) % 8)
    (path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header
                                              + struct.pack("<f", value) * (pos//4))
    return path


class GraphTests(unittest.TestCase):
    def test_typed_graph_and_active_parameter_count(self):
        with TemporaryDirectory() as tmp:
            p = make_encoder(Path(tmp) / "bert", prefix="bert.")
            g = build_graph(p, pooling="cls", flop_tokens=8)
        self.assertEqual(g["descriptors"]["parameter_count"], 255)
        self.assertEqual(g["descriptors"]["flops"], 2944)
        self.assertEqual(g["descriptors"]["russian_token_fraction"], 3/7)
        self.assertEqual(g["ports"]["encoder.layer.0.attention.self.query.weight"]["tensor"],
                         "bert.encoder.layer.0.attention.self.query.weight")
        self.assertEqual(set(g["unused_tensors"]), {"bert.pooler.dense.weight", "bert.pooler.dense.bias"})
        self.assertGreater(g["descriptors"]["word_path_max_edges"], g["descriptors"]["word_path_min_edges"])
        names = set()
        for n in g["nodes"]:
            self.assertTrue(set(n["inputs"]) <= names)
            self.assertNotIn(n["id"], names)
            names.add(n["id"])
        self.assertTrue(all(p["node"] in names for p in g["ports"].values()))

    def test_tied_tensor_keeps_two_uses_and_counts_parameters_once(self):
        with TemporaryDirectory() as tmp:
            a = build_graph(make_encoder(Path(tmp)/"untied"), pooling="cls")
            b = build_graph(make_encoder(Path(tmp)/"tied", tie_qk=True), pooling="cls")
        self.assertEqual(a["descriptors"]["parameter_count"]-b["descriptors"]["parameter_count"], 4*4)
        self.assertEqual(a["descriptors"]["flops"], b["descriptors"]["flops"])
        self.assertEqual(len(a["ports"]), len(b["ports"]))
        self.assertNotEqual(a["structure_sha256"], b["structure_sha256"])

    def test_checkpoint_repacking_and_weight_values_preserve_structure(self):
        with TemporaryDirectory() as tmp:
            a = make_encoder(Path(tmp) / "a")
            b = make_encoder(Path(tmp) / "b", prefix="bert.", value=.5)
            options = {"pooling": "mean", "max_length": 8}
            g, other = build_graph(a, **options), build_graph(b, **options)
            self.assertNotEqual(sha256((a/"model.safetensors").read_bytes()).digest(),
                                sha256((b/"model.safetensors").read_bytes()).digest())
            self.assertEqual(g["structure_sha256"], other["structure_sha256"])
            self.assertEqual(g["descriptors"], other["descriptors"])
            self.assertNotEqual(g["structure_sha256"], build_graph(a, normalize=True, **options)["structure_sha256"])
            self.assertNotEqual(g["structure_sha256"], build_graph(a, prefixes={"query": "q: ", "passage": ""},
                                                                   **options)["structure_sha256"])

    def test_xlm_position_range_and_declared_st_pipeline(self):
        with TemporaryDirectory() as tmp:
            p = make_encoder(Path(tmp) / "xlm", "xlm-roberta", prefix="roberta.")
            (p/"1_Pooling").mkdir()
            write_json(p/"1_Pooling/config.json", {"pooling_mode_mean_tokens": True, "word_embedding_dimension": 4})
            write_json(p/"modules.json", [{"idx": i, "path": ["", "1_Pooling", "2_Normalize"][i],
                                           "type": "sentence_transformers.models."+stage}
                                          for i, stage in enumerate(("Transformer", "Pooling", "Normalize"))])
            g = build_graph(p)
            self.assertEqual(g["output"], "normalize")
            self.assertEqual(g["descriptors"]["context_length"], 10)
            n = next(n for n in g["nodes"] if n["id"] == "positions")
            self.assertEqual(n["attributes"]["rule"], "nonpad_cumsum_plus_padding_index")
            with self.assertRaisesRegex(ValueError, "position"):
                build_graph(p, max_length=11)

    def test_missing_contract_and_invalid_tensor_shape(self):
        with TemporaryDirectory() as tmp:
            p = make_encoder(Path(tmp) / "bad", bad_shape=True)
            with self.assertRaisesRegex(ValueError, "pooling"):
                build_graph(p)
            with self.assertRaisesRegex(ValueError, "incompatible tensor"):
                build_graph(p, pooling="mean")


def _forward_error(directory, prefixes):
    """Run graph instruction-by-instruction against the independent Transformers CPU FP32 model."""
    import torch
    from torch.nn import functional as F
    from safetensors import safe_open
    from transformers import AutoTokenizer, AutoModel

    g = build_graph(directory, normalize=True, prefixes=prefixes)
    spec = {n["id"]: n for n in g["nodes"]}
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    roles = ["query", "passage"]
    texts = ["Весной сошёл снег.", "Люди вчера ехали по мосту домой, а сегодня идут пешком."]
    batch = tokenizer([prefixes[r] + t for r,t in zip(roles, texts)], padding=True,
                      truncation=True, max_length=spec["tokenize"]["attributes"]["max_length"], return_tensors="pt")
    ports = {}
    from collections import defaultdict
    bindings = defaultdict(list)
    for name, p in g["ports"].items():
        bindings[p["file"]].append((name, p))
    for filename, slots in bindings.items():
        path = directory / filename
        if path.suffix == ".safetensors":
            with safe_open(path, framework="pt", device="cpu") as f:
                for name, p in slots:
                    weight = f.get_tensor(p["alias_of"] or p["tensor"])
                    ports.setdefault(p["node"], {})[name.rsplit(".", 1)[-1]] = weight.float()
        elif path.suffix == ".bin":
            # Open only the pinned tensor-only state, converting BF16 storage to the FP32 compute contract.
            with path.open("rb") as f:
                zipped = f.read(4) == b"PK\x03\x04"
            state = torch.load(path, weights_only=True, map_location="cpu", mmap=zipped)
            for name, p in slots:
                weight = state[p["alias_of"] or p["tensor"]]
                ports.setdefault(p["node"], {})[name.rsplit(".", 1)[-1]] = weight.float()
            del state
        else:
            raise AssertionError(f"Unexpected checkpoint storage: {filename}")
    with torch.inference_mode():
        values = {"text": texts, "role": roles, "prompt": None, "tokenize": batch}
        for n in g["nodes"]:
            key, op, attr = n["id"], n["op"], n["attributes"]
            if key in values:
                continue
            inputs = [values[k] for k in n["inputs"]]
            x = inputs[0]
            w = ports.get(key, {})
            if op == "InputIds":
                y = x["input_ids"]
            elif op == "AttentionMask":
                y = x["attention_mask"].bool()
            elif op == "SegmentIdsOrZero":
                y = x.get("token_type_ids", torch.zeros_like(x["input_ids"]))
            elif op == "Positions":
                if attr["rule"] == "arange":
                    y = torch.arange(x.shape[1]).unsqueeze(0)
                else:
                    m = x.ne(attr["pad_token_id"]).long()
                    y = m * m.cumsum(dim=1) + attr["pad_token_id"]
            elif op == "EmbeddingLookup":
                y = F.embedding(x, w["weight"])
            elif op == "Add":
                y = sum(inputs)
            elif op == "LayerNorm":
                y = F.layer_norm(x, (x.shape[-1],), w["weight"], w["bias"], attr["epsilon"])
            elif op == "Linear":
                y = F.linear(x, w["weight"], w["bias"])
            elif op == "ScaledHeadDot":
                h, d = attr["heads"], attr["head_width"]
                q, k = [v.unflatten(-1,(h,d)).transpose(1,2) for v in inputs]
                y = (q @ k.transpose(-1,-2)) / (d**.5)
            elif op == "MaskedSoftmax":
                y = x.masked_fill(~inputs[1][:,None,None,:], -torch.inf).softmax(-1)
            elif op == "HeadWeightedSumAndConcat":
                v = inputs[1].unflatten(-1, (x.shape[1], -1)).transpose(1,2)
                y = (x @ v).transpose(1,2).flatten(-2)
            elif op == "Activation" and attr["function"] == "gelu":
                y = F.gelu(x)
            elif op == "PoolAndConcatenate":
                mask = inputs[1].unsqueeze(-1)
                y = (x*mask).sum(1)/mask.sum(1) if attr["modes"] == ["mean"] else x[:,0]
            elif op == "L2Normalize":
                y = F.normalize(x, dim=-1)
            else:
                raise AssertionError(f"Unrecognized oracle instruction {op}")
            values[key] = y
        model = AutoModel.from_pretrained(directory, local_files_only=True, trust_remote_code=False,
                                          weights_only=True, attn_implementation="eager").eval().float()
        reference = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1)
        # Select the oracle output by its independently published pooling config.
        pc = json.loads((directory/"1_Pooling/config.json").read_bytes())
        if pc["pooling_mode_mean_tokens"]:
            pooled = (reference*mask).sum(1)/mask.sum(1)
        elif pc["pooling_mode_cls_token"]:
            pooled = reference[:,0]
        else:
            raise AssertionError("Unrecognized reference pooling")
        return float((F.normalize(pooled, dim=-1) - values[g["output"]]).abs().max())


class LocalGraphOracle(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional CPU numerical conformance uses the frozen model runtime")
    def test_three_reference_checkpoints(self):
        paths = sorted(Path("research/language_resources/work/enrichment/probe-models").glob("*/*/*/model.safetensors"))
        if len(paths) != 3:
            self.skipTest("Install the three frozen encoder checkpoints")
        import torch
        torch.set_num_threads(1)
        for f in paths:
            e5 = f.parents[1].name == "multilingual-e5-small"
            prefixes = {"query": "query: " if e5 else "", "passage": "passage: " if e5 else ""}
            with self.subTest(model=f.parents[1].name):
                self.assertLess(_forward_error(f.parent, prefixes), 1e-5)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("transformers"),
                         "Optional panel conformance uses the frozen model runtime")
    def test_published_bert_roberta_xlmr_with_both_containers(self):
        root = Path("research/rumteb_benchmark_selection/work/model_representation/checkpoints")
        registry = json.loads(Path("research/model_representation/panel_manifest.json").read_bytes())["models"]
        cases = {"abhinand/MedEmbed-small-v0.1": "bert",
                 "ibm-granite/granite-embedding-30m-english": "roberta",
                 "ibm-granite/granite-embedding-107m-multilingual": "xlm-roberta"}
        paths = {m: root/m.replace("/", "--")/registry[m]["revision"] for m in cases}
        if any(not (p/"verified.json").is_file() for p in paths.values()):
            self.skipTest("Fetch the three pinned architecture conformance models")
        import torch
        torch.set_num_threads(1)
        formats = set()
        for m,p in paths.items():
            with self.subTest(model=m):
                self.assertEqual(json.loads((p/"config.json").read_bytes())["model_type"], cases[m])
                formats.update(f.suffix for f in p.iterdir() if f.suffix in (".safetensors", ".bin"))
                self.assertLess(_forward_error(p, registry[m]["prompts"]), 1e-5)
        self.assertEqual(formats, {".bin", ".safetensors"})


if __name__ == "__main__":
    unittest.main()
