"""Independent Russian same-graph control for two bare DeepPavlov WordPiece checkpoints."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from research.language_resources.storage import atomic_json, read_json
from . import panel
from .__main__ import task_moments
from .graph import build_graph
from .representation import checksum, package_model, runtime, source_hash
from .supplemental import MODULE, RULE as SNOWFLAKE_RULE, axes, compare


MANIFEST = MODULE / "supplemental_deeppavlov_manifest.json"
RULE = {k: SNOWFLAKE_RULE[k] for k in ("primary", "baselines", "diagnostics", "scoring")}
RULE.update({
    "population": "Prespecified DeepPavlov/rubert-base-cased and rubert-base-cased-sentence, "
                  "each with scores from four registered task versions. Independent of the Snowflake pair.",
    "recipe": "Bare BERT; standard SentenceTransformers fallback is mask-aware mean pooling. Both model "
              "registrations use no instructions or custom loader. Use empty prefixes, L2 for cosine, "
              "512 tokens and 768 dimensions. Historical result JSONs do not record optional runtime overrides.",
    "pooling_source": "https://github.com/UKPLab/sentence-transformers/blob/v2.2.2/sentence_transformers/SentenceTransformer.py#L715-L722",
    "mteb_source": "https://github.com/embeddings-benchmark/mteb/blob/1.39.1/mteb/models/ru_sentence_models.py",
    "conversion": "Both original vocab.txt graphs and both runtime-serialized fast-tokenizer graphs must "
                  "each be strictly identical within the pair. Verify all vocabulary IDs and re-encoded "
                  "fixed sentences. No generated file is written into a source checkpoint.",
    "inference": "One Russian-model lineage. Four benchmark scores share two query collections; descriptive only.",
})
SOURCES = ("supplemental_wordpiece.py", "supplemental_tokenizer.py", "supplemental.py", "representation.py", "comparison.py", "panel.py", "__main__.py")


def freeze(work, registry):
    root = work / "model_representation"
    folder = root / "supplemental_deeppavlov"
    folder.mkdir(parents=True, exist_ok=True)
    moments = task_moments(work, registry["task_axes"])
    entries = {}
    for name, spec in sorted(registry["models"].items()):
        source, _ = panel._directories(work, name, spec)
        panel._verify(source, spec)
        graph = build_graph(source, pooling="mean", prefixes=spec["prompts"], normalize=True)
        with TemporaryDirectory(dir=folder) as tmp:
            view = Path(tmp) / "model"
            view.mkdir()
            for rel in spec["files"]:
                dest = view / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source/rel, dest)
            audit = Path(tmp) / "tokenizer_audit.json"
            subprocess.run([str(runtime()), "-X", "utf8", "-m", "research.model_representation.supplemental_tokenizer",
                            str(source), str(view), str(audit)], check=True)
            conversion = read_json(audit)
            key, p = package_model(dict(model_id=name, path=view, **spec), root)
        panel._verify(source, spec)
        entries[name] = {"revision": spec["revision"], "package": key, "sha256": checksum(p),
                         "structure": p["graph"]["structure_sha256"], "raw_structure": graph["structure_sha256"],
                         "conversion": conversion, "predictions": axes(p, moments)}
    if len(entries) != 2 or any(len({checksum(v[k]) for v in entries.values()}) != 1 for k in
                                ("structure", "raw_structure", "conversion")):
        raise ValueError("DeepPavlov models differ in the native or canonical Graph/tokenizer")
    record = {"registry": checksum(registry), "rule": RULE, "models": entries, "moments": moments,
              "code": {p: source_hash(MODULE/p) for p in SOURCES}}
    key = checksum(record)
    atomic_json(folder/"freezes"/(key+".json"), record)
    atomic_json(folder/"frozen.json", {"id": key})
    return key


def evaluate(work, registry):
    root = work/"model_representation/supplemental_deeppavlov"
    key = read_json(root/"frozen.json")["id"]
    record = read_json(root/"freezes"/(key+".json"))
    if (checksum(record) != key or record["registry"] != checksum(registry) or record["rule"] != RULE
            or any(record["code"][p] != source_hash(MODULE/p) for p in SOURCES)):
        raise ValueError("DeepPavlov preregistration changed")
    labels = {}
    for name, spec in registry["models"].items():
        _, path = panel._directories(work, name, spec)
        labels[name] = {t: panel._target(path/(t+".json"), t, registry["task_axes"][t], receipt)
                        for t, receipt in spec["targets"].items()}
    result = {"freeze": key, "rule": RULE, **compare(record["models"], labels)}
    path = root/"releases"/checksum(result)/"results.json"
    atomic_json(path, result)
    atomic_json(root/"active.json", {"id": path.parent.name})
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "freeze", "evaluate"))
    parser.add_argument("--work", type=Path, default=panel.DEFAULT_WORK)
    args = parser.parse_args()
    manifest = read_json(MANIFEST)
    if args.command == "fetch":
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda n: panel._fetch_model(args.work, manifest, n), manifest["models"]))
    elif args.command == "freeze":
        print(freeze(args.work, manifest))
    else:
        print(evaluate(args.work, manifest))
