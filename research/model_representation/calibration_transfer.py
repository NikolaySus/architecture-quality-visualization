"""Read only features before each calibration freeze; open exact-version target receipts separately."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from filelock import FileLock

from research.language_resources.storage import atomic_json, read_json
from . import panel
from .comparison import signals
from .representation import checksum, load_package, package_model, runtime, source_hash


MODULE = Path(__file__).resolve().parent
BLIND = MODULE / "calibration_blind_manifest.json"
RETRO = (
    ("supplemental", "supplemental_manifest.json", "5ba46e40ef4c636cdf3ec2aa7571236de942ba80e14b9b41809c1b0c89477e7d", "minilm-e5-arctic"),
    ("supplemental_deeppavlov", "supplemental_deeppavlov_manifest.json", "e1c44f06ed245ae3e42823f4d52d819e01826be516db5f5cb4caddd699682d73", "deeppavlov-rubert"),
    ("equivalent_graph", "equivalent_graph_manifest.json", "335b8c7542be4bc6a59f9757a61181638e95870aac66c35b62a72dd7cb925685", "sbert-ru-nlu"),
)
# The LaBSE base differs from RuBERT-tiny; both downstream 'turbo' releases share a training series.
DONOR_FAMILIES = {"sergeyzh/LaBSE-ru-turbo": "rubert-tiny"}
KEYS = ("revision", "package", "sha256")
# Digest of the six model-only extraction files in the original 22-model feature freeze 8aef8232.
EXTRACTION_RULES = "7a7c476ca2c643b69a0205f6772abf3f8742bc9609ff8331cb10fbb8359178b2"


def _checked_package(root, name, row):
    package = load_package(root, row["package"])
    contract = read_json(root/"packages"/row["package"]/"receipt.json")["contract"]
    if checksum(contract["rules"]) != EXTRACTION_RULES:
        raise ValueError(f"Different G/W/probe protocol for {name}")
    if (package["model"] != name or package["revision"] != row["revision"] or
            checksum(package) != row["sha256"]):
        raise ValueError(f"Incompatible feature package for {name}")
    return package


def _retro_specs(root):
    primary = read_json(panel.REGISTRY)["models"]
    rows, sources = {}, {}
    for folder, regfile, key, family in RETRO:
        reg = read_json(MODULE/regfile)
        frozen = read_json(root/folder/"freezes"/(key+".json"))
        if checksum(frozen) != key or frozen["registry"] != checksum(reg):
            raise ValueError(f"Changed retrospective input: {folder}")
        for name, old in frozen["models"].items():
            if name in primary:
                if name != "ai-forever/sbert_large_nlu_ru":
                    raise ValueError(f"Unexpected overlap with primary calibration data: {name}")
                continue
            spec = reg["models"][name]
            if name in rows or spec["revision"] != old["revision"]:
                raise ValueError("Duplicate transfer model or mismatched revision")
            rows[name] = {"package": old["package"], "revision": old["revision"], "family": family,
                          "sha256": old.get("sha256") or old["representation_sha256"]}
            sources[name] = (reg, spec)
    if len(rows) != 5:
        raise ValueError("Retrospective transfer requires the five disjoint checkpoints")
    return rows, sources


def _build_one(work, registry, name):
    """Materialize the registered encoder; a missing fast tokenizer is derived only in a temporary view."""
    spec = registry["models"][name]
    original, _ = panel._directories(work, name, spec)
    panel._verify(original, spec)
    root = work / "model_representation"
    def extract(path):
        return package_model(dict(model_id=name, path=path, **spec), root)
    if spec["tokenizer"] == "published_fast":
        return (*extract(original), None)
    if spec["tokenizer"] != "fast-from-cased-wordpiece" or "tokenizer.json" in spec["files"]:
        raise ValueError("Unregistered tokenizer recipe")
    with TemporaryDirectory(dir=root/"calibration_transfer") as tmp:
        directory = Path(tmp)/"model"
        directory.mkdir()
        for filename in spec["files"]:
            dest = directory/filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original/filename, dest)
        audit = Path(tmp)/"tokenizer-audit.json"
        subprocess.run([str(runtime()), "-X", "utf8", "-m", "research.model_representation.supplemental_tokenizer",
                        str(original), str(directory), str(audit)], check=True)
        key, package = extract(directory)
        conversion = read_json(audit)
    panel._verify(original, spec)
    return key, package, conversion


def _build_contract(registry):
    return {"registry": checksum(registry), "extraction_rules": EXTRACTION_RULES, "scripts": {k: source_hash(MODULE/k) for k in
            ("calibration_transfer.py", "representation.py", "graph.py", "weights.py", "probes.py", "supplemental_tokenizer.py")}}


def build_blind(work):
    work = Path(work)
    root = work/"model_representation"
    base = root/"calibration_transfer"
    base.mkdir(parents=True, exist_ok=True)
    reg = read_json(BLIND)
    old, _ = _retro_specs(root)
    if set(reg["models"]) & (set(old) | set(read_json(panel.REGISTRY)["models"])):
        raise ValueError("A blind model was already used in an earlier G/W panel")
    entries = {}
    with FileLock(str(base/"build.lock")):
        for name, spec in sorted(reg["models"].items()):
            key, p, conversion = _build_one(work, reg, name)
            entries[name] = {"revision": spec["revision"], "family": DONOR_FAMILIES.get(name, spec["family"]),
                             "package": key, "sha256": checksum(p), "tokenizer_audit": conversion}
        receipt = {"contract": _build_contract(reg), "models": entries}
        key = checksum(receipt)
        atomic_json(base/"features"/(key+".json"), receipt)
        atomic_json(base/"blind_features.json", {"id": key})
    return key


def _blind_specs(root):
    reg = read_json(BLIND)
    base = root/"calibration_transfer"
    pointer = read_json(base/"blind_features.json")
    if not pointer:
        raise FileNotFoundError("Build the four registered blind packages first")
    receipt = read_json(base/"features"/(pointer["id"]+".json"))
    if checksum(receipt) != pointer["id"] or receipt["contract"] != _build_contract(reg):
        raise ValueError("Changed blind feature receipt or code")
    rows = receipt["models"]
    if set(rows) != set(reg["models"]) or any(v["revision"] != reg["models"][n]["revision"] for n,v in rows.items()):
        raise ValueError("Blind transfer membership or revision differs from the protocol")
    return rows, {n: (reg, s) for n,s in reg["models"].items()}


def _inputs(work, cohort):
    root = Path(work)/"model_representation"
    if cohort == "retrospective":
        return _retro_specs(root)
    if cohort == "blind":
        return _blind_specs(root)
    raise ValueError("Unknown transfer cohort")


def transfer_features(work, cohort):
    """Return ID -> revision, package, sha256, family, raw signals. Requires no score files."""
    root = Path(work)/"model_representation"
    rows, _ = _inputs(work, cohort)
    return {name: {**{k: row[k] for k in (*KEYS, "family")}, "signals": signals(_checked_package(root, name, row))}
            for name, row in sorted(rows.items())}


def _validate_seal(rows, sealed):
    if set(rows) != set(sealed) or any(any(sealed[n].get(k) != row[k] for k in KEYS) for n, row in rows.items()):
        raise ValueError("Target set is different from the sealed calibration feature IDs")


def transfer_targets(work, cohort, sealed):
    """Open four targets per registered checkpoint only after the caller seals its forecasts.

    sealed is a mapping {model_id: {revision, package, sha256, ...}} from that freeze.
    """
    rows, sources = _inputs(work, cohort)
    _validate_seal(rows, sealed)
    result = {}
    for name, (reg, spec) in sources.items():
        _, directory = panel._directories(work, name, spec)
        if set(reg["task_axes"]) != set(spec["targets"]) or len(spec["targets"]) != 4:
            raise ValueError("Missing registered transfer task")
        result[name] = {t: panel._target(directory/(t+".json"), t, reg["task_axes"][t], receipt)
                        for t, receipt in spec["targets"].items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fetch", "build", "verify"))
    parser.add_argument("--work", type=Path, default=panel.DEFAULT_WORK)
    args = parser.parse_args()
    if args.command == "fetch":
        reg = read_json(BLIND)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda n: panel._fetch_model(args.work, reg, n), reg["models"]))
    elif args.command == "build":
        print(build_blind(args.work))
    else:
        for cohort in ("retrospective", "blind"):
            print(cohort, sorted(transfer_features(args.work, cohort)))
