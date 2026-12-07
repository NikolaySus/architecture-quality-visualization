"""Reproducible research packages and the published view of a fixed graph generation."""

from contextlib import contextmanager
import hashlib
import importlib
import inspect
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock

from .correspondences import correspondence_issue, correspondence_path
from .lexeme_profiles import lexical_profiles
from .lexical_count_probes import probe_lexical_counts
from .storage import MODULE, atomic_json, digest_file, json_text, read_json, safe_target
from .tensor_export import MAX_BYTES, _generation_key


PROTOCOL = MODULE / "enrichment_protocol.json"
STAGES = {0: "enrichment", 1: "enrichment_frequency", 2: "enrichment_dependencies",
          3: "enrichment_frequency", 4: "enrichment_roles"}
REFERENCE = "8d60b424e6dc42c695ecce0e6d8bc88a"


def _sha(value):
    return hashlib.sha256(json_text(value).encode("utf-8")).hexdigest()


def _size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def package_bytes(workspace, generation):
    database = workspace.database(generation)
    paths = (workspace.root / "tensor").glob(generation["id"] + "*")
    return database.stat().st_size + _size(correspondence_path(database)) + sum(_size(p) for p in paths)


def _inputs(workspace, generation):
    tensor = workspace.root / "tensor" / generation["id"]
    manifest = read_json(tensor / "manifest.json")
    if not manifest or manifest["generation"] != _generation_key(generation):
        raise ValueError("Нужен базовый тензор этого поколения. Выполните tensor-prepare.")
    layer = correspondence_path(workspace.database(generation))
    issue = correspondence_issue(workspace.database(generation))
    if issue:
        raise ValueError(issue)
    return {"generation": _generation_key(generation), "topology": digest_file(tensor / "manifest.json"),
            "text_order": digest_file(tensor.with_name(tensor.name + "-text") / "manifest.json"),
            "base_profiles": digest_file(tensor.with_name(tensor.name + "-lexemes.npz")),
            "correspondences": digest_file(layer) if layer.is_file() else None,
            "snapshots": generation["inputs"]["snapshots"], "protocol": read_json(PROTOCOL)}


def _receipt(directory, filenames):
    result = {}
    for name in sorted(set(filenames)):
        path = safe_target(directory, name)
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Отсутствует файл канала {name}")
        result[name] = {"bytes": path.stat().st_size, "sha256": digest_file(path)}
    return result


def _verify(directory, record):
    if _receipt(directory, record["files"]) != record["files"]:
        raise ValueError(f"Отпечаток файлов канала расходится с манифестом: {directory}")
    result = read_json(directory / "build-result.json")
    if not result or _sha(result) != record["result_sha256"]:
        raise ValueError(f"Повреждён отчёт этапа: {directory}")
    return result


def _baseline(workspace, generation, directory):
    root = workspace.root / "tensor"
    profile = root / (generation["id"] + "-lexemes.npz")
    with TemporaryDirectory(dir=directory) as temp:
        fresh = Path(temp) / "profile.npz"
        data = lexical_profiles(root / generation["id"], fresh)
        if not fresh.is_file() or digest_file(fresh) != digest_file(profile):
            raise ValueError("Контрольный пересчёт профиля разошёлся с тензором")
    sql = probe_lexical_counts(workspace.database(generation), profile)
    stats = data.get("control_comparison", {})
    if generation["id"] == REFERENCE:
        expected = (26598, 20226, 8, 19946, 9)
        actual = (stats["controls"], stats["directed"]["wins"], stats["directed"]["ties"],
                  stats["direction_pooled"]["wins"], stats["direction_pooled"]["ties"])
        if actual != expected or sql["passed"] != 3:
            raise ValueError("Контрольная точка v14 не воспроизводится")
    return {"stage": 0, "status": "ok", "decision": "baseline", "artifacts": [],
            "metrics": stats, "sql": sql, "profile_sha256": digest_file(profile),
            "original_bytes": package_bytes(workspace, generation) - _size(root / (generation["id"] + "-enriched"))}


def _build(workspace, generation, stage, directory):
    if stage == 0:
        return _baseline(workspace, generation, directory)
    module = importlib.import_module("." + STAGES[stage], __package__)
    if stage in (1, 3):
        return module.build_frequency(workspace, generation, stage, directory)
    builder = module.build_dependencies if stage == 2 else module.build_roles
    return builder(workspace, generation, directory)


def _run_root(workspace, generation):
    return workspace.root / "enrichment-runs" / generation["id"]


@contextmanager
def _stage_lock(root, stage):
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / f"stage-{stage}.lock"), timeout=0):
        yield


def _check_generation(workspace, generation):
    active = workspace.generation()
    if not active or _generation_key(active) != _generation_key(generation):
        raise ValueError("Во время эксперимента сменилось поколение графа")


def _space_check(workspace, generation, stage):
    # Temporary sort runs, corpus matrices and the independently published copy may coexist.
    # These planning estimates are followed by the exact byte check before publication.
    size = generation["counts"]["fact_relation"]
    estimate = max(2_000_000, size * (1, 48, 40, 100, 20)[stage])
    if package_bytes(workspace, generation) > MAX_BYTES:
        raise ValueError("Активный комплект уже превышает лимит")
    if shutil.disk_usage(workspace.root).free < 2 * estimate + 64_000_000:
        raise OSError(f"Оценка места на промежуточную сборку этапа {stage}: {2 * estimate + 64_000_000} байт")


def run_stage(workspace, generation, stage, inputs=None):
    """A complete stage is immutable. Unsuccessful or interrupted builds can be resumed."""
    inputs = inputs or _inputs(workspace, generation)
    root = _run_root(workspace, generation)
    sources = {STAGES[stage]}
    if stage in (0, 2):
        sources.update(("lexeme_profiles", "lexical_count_probes"))
    if stage == 4:
        sources.update(("lexeme_profiles", "enrichment_dependencies", "enrichment_role_spans"))
    code = {name: hashlib.sha256((MODULE / (name + ".py")).read_text(encoding="utf-8").encode()).hexdigest()
            for name in sources if name != "enrichment"}
    if stage == 4:
        code["semantic_normalization.json"] = _sha(read_json(MODULE / "semantic_normalization.json"))
    if stage == 0:
        code["baseline"] = _sha(inspect.getsource(_baseline))
    signature = _sha([stage, inputs, code])
    target = root / f"stage-{stage}" / signature
    with _stage_lock(root, stage):
        existing = None
        if target.exists():
            try:
                receipt = read_json(target / "receipt.json")
                if not receipt or receipt["signature"] != signature or receipt["inputs"] != inputs:
                    raise ValueError("Несовместимый пакет этапа")
                existing = _verify(target, receipt)
            except (OSError, ValueError, KeyError, TypeError):
                # Preserve the original for diagnosis. The independently published copy stays readable.
                target.rename(target.with_name(f"invalid-{signature[:12]}-{uuid4().hex}"))
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            _space_check(workspace, generation, stage)
            with TemporaryDirectory(dir=target.parent, prefix="building-") as temp:
                candidate = Path(temp) / "package"
                candidate.mkdir()
                result = _build(workspace, generation, stage, candidate)
                if stage == 3 and any(d.startswith("RUSSE unavailable:") for d in result.get("diagnostics", [])):
                    raise OSError("Эталон RUSSE недоступен. Повторите tensor-enrich после восстановления доступа.")
                if result.get("decision") not in {"accept", "reject", "inconclusive", "baseline"}:
                    raise ValueError(f"У этапа {stage} отсутствует решение по протоколу")
                if result["decision"] == "accept" and not result["artifacts"]:
                    raise ValueError("Подтверждённый канал не содержит потребляемых файлов")
                files = _receipt(candidate, result["artifacts"])
                atomic_json(candidate / "build-result.json", result)
                atomic_json(candidate / "receipt.json", {"stage": stage, "signature": signature, "inputs": inputs,
                            "code": code, "files": files, "result_sha256": _sha(result)})
                _check_generation(workspace, generation)
                candidate.rename(target)
        receipt = read_json(target / "receipt.json")
        if not receipt or receipt["signature"] != signature or receipt["inputs"] != inputs:
            raise ValueError("Несовместимый пакет этапа")
        result = existing if existing is not None else _verify(target, receipt)
        atomic_json(root / f"latest-{stage}.json", {"directory": target.relative_to(root).as_posix(),
                    "receipt_sha256": digest_file(target / "receipt.json")})
        return target, receipt, result


def _score_stage(workspace, generation, stage, directory, triplets):
    module = importlib.import_module("." + STAGES[stage], __package__)
    if stage in (1, 3):
        return module.score_probes(workspace, generation, stage, directory, triplets, with_support=True)
    return module.score_probes(workspace, generation, directory, triplets, with_support=True)


def _enabled(result):
    if result["decision"] != "accept":
        return False
    ranges = result.get("accepted_support")
    if ranges is not None:
        if not ranges or not all(isinstance(lo, int) and lo >= 0 and
                                 (hi is None or isinstance(hi, int) and hi >= lo) for lo, hi in ranges):
            raise ValueError("Неверная область поддержки принятого канала")
    return True


def _applicable_probes(data, result):
    """Apply the publication scope on the same independent support axis as the scorer."""
    ranges = result.get("accepted_support") if _enabled(result) else None
    if ranges is None:
        return data
    return {key: row if any(lo <= row["support"] and (hi is None or row["support"] <= hi)
                            for lo, hi in ranges) else {"margin": None, "support": row["support"]}
            for key, row in data.items()}


def _window_diagnostic(workspace, generation, package):
    from .enrichment_window_controls import window_controls
    directory, receipt, _ = package
    # The triplets are rebuilt by the same helper as the directed baseline.
    signature = _sha([receipt["signature"], receipt["result_sha256"],
                      digest_file(MODULE / "enrichment_window_controls.py"),
                      digest_file(MODULE / "lexeme_profiles.py")])
    root = _run_root(workspace, generation) / "window-controls"
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / "controls.lock")):
        path = root / f"{signature}.json"
        try:
            previous = read_json(path)
        except (ValueError, UnicodeError):
            previous = None
        if (previous and previous.get("signature") == signature and "data" in previous
                and _sha(previous["data"]) == previous.get("sha256")):
            return previous["data"]
        data = window_controls(workspace, generation, directory)
        atomic_json(path, {"signature": signature, "sha256": _sha(data), "data": data})
        return data


def active_enrichment(workspace, generation=None):
    """Resolve the selected channels to sparse files and their applicability in this generation."""
    generation = generation or workspace.generation()
    if not generation:
        return {}
    folder = workspace.root / "tensor" / (generation["id"] + "-enriched")
    manifest = read_json(folder / "active.json")
    if not manifest:
        return {}
    if manifest["generation"] != _generation_key(generation):
        raise ValueError("Представление относится к другому графу")
    if manifest["input_sha256"] != _sha(_inputs(workspace, generation)):
        raise ValueError("Изменились входы обогащения. Выполните tensor-enrich.")
    release = safe_target(folder, manifest["release"])
    return {int(stage): {**entry, "directory": release / ("stage-" + stage)}
            for stage, entry in manifest["channels"].items()}


def _margins(data):
    # Reduction-order roundoff is smaller than the tie tolerance.
    return {key: round(float(row["margin"]), 12) if row["margin"] is not None else None
            for key, row in data.items()}


def enriched_margins(workspace, triplets):
    """Score text contrasts using the published package and its support ranges offline."""
    from .enrichment_comparison import baseline, combine
    triplets = list(triplets)
    ids = [row["id"] for row in triplets]
    if len(set(ids)) != len(ids):
        raise ValueError("Тройкам нужны уникальные ID")
    generation = workspace.generation()
    if not generation:
        raise ValueError("Требуется активное поколение графа")
    scores, weights = [baseline(triplets)], [None]
    for stage, entry in sorted(active_enrichment(workspace, generation).items()):
        rows = _score_stage(workspace, generation, stage, entry["directory"], triplets)
        rows = _applicable_probes(rows, {"decision":"accept", "accepted_support":entry["accepted_support"]})
        scores.append(_margins(rows))
        weights.append({key: row["support"] for key, row in rows.items()})
    return combine(ids, scores, weights)


def _publish(workspace, generation, packages, report_path):
    root = workspace.root / "tensor" / (generation["id"] + "-enriched")
    channels = {}
    for stage, (directory, receipt, result) in sorted(packages.items()):
        if _enabled(result):
            files = {**receipt["files"], **_receipt(directory, ["build-result.json"])}
            channels[str(stage)] = {"signature": receipt["signature"], "files": files,
                                    "scope": result.get("scope", "all"),
                                    "accepted_support": result.get("accepted_support"),
                                    "result_sha256": receipt["result_sha256"]}
    release = _sha(channels)
    manifest = {"version": 1, "generation": _generation_key(generation), "release": release,
                "input_sha256": _sha(packages[0][1]["inputs"]),
                "channels": channels, "report": report_path.relative_to(workspace.root).as_posix()}
    with workspace.lock():
        _check_generation(workspace, generation)
        # Recheck frozen source identity after long-running independent stages.
        if _inputs(workspace, generation) != packages[0][1]["inputs"]:
            raise ValueError("Изменились входы эксперимента")
        old = root / "active.json"
        manifest_bytes = len((json_text(manifest) + "\n").encode("utf-8")) + 2
        delta = manifest_bytes - (old.stat().st_size if old.exists() else 0)
        target = root / release
        added = sum(f["bytes"] for stage in channels.values() for f in stage["files"].values())
        if target.exists():
            added = 0
        if package_bytes(workspace, generation) + delta + added > MAX_BYTES:
            raise ValueError("Публикация превысила бы лимит 50 ГБ")
        if shutil.disk_usage(workspace.root).free <= added + manifest_bytes:
            raise OSError("Недостаточно места для атомарной публикации")
        root.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with TemporaryDirectory(dir=root) as temp:
                candidate = Path(temp) / "release"
                candidate.mkdir()
                for stage, entry in channels.items():
                    source = packages[int(stage)][0]
                    destination = candidate / f"stage-{stage}"
                    destination.mkdir()
                    for name in entry["files"]:
                        copied = safe_target(destination, name)
                        copied.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(safe_target(source, name), copied)
                    if _receipt(destination, entry["files"]) != entry["files"]:
                        raise ValueError("Контрольная сумма при публикации не совпала")
                candidate.rename(target)
        else:
            for stage, entry in channels.items():
                if _receipt(target / f"stage-{stage}", entry["files"]) != entry["files"]:
                    raise ValueError("Повреждён опубликованный пакет")
        atomic_json(old, manifest)
    return old


def enrich(workspace, stage=None):
    generation = workspace.generation()
    if not generation:
        raise ValueError("Требуется активное поколение графа")
    inputs = _inputs(workspace, generation)
    if stage is not None:
        path, _, result = run_stage(workspace, generation, stage, inputs)
        return {"generation": generation["id"], "stage": stage, "decision": result["decision"],
                "report": str(path / "build-result.json")}
    packages = {s: run_stage(workspace, generation, s, inputs) for s in STAGES}
    from .enrichment_comparison import comparison
    from .enrichment_probes import prepare_probes
    probe_summary = prepare_probes(workspace)
    rows = read_json(Path(probe_summary["bank_path"]))["triplets"]
    responses = read_json(Path(probe_summary["responses_path"]))["responses"]
    decisions = {stage: result["decision"] for stage, (_, _, result) in packages.items() if stage}
    detailed = {stage: _applicable_probes(_score_stage(workspace, generation, stage, packages[stage][0], rows),
                                           packages[stage][2]) for stage in decisions}
    scores = {stage: _margins(data) for stage, data in detailed.items()}
    supports = {stage: {key: row["support"] for key,row in data.items()} for stage,data in detailed.items()}
    evaluated = comparison(rows, scores, decisions, responses, supports)
    portable = {key: Path(value).relative_to(workspace.root).as_posix() if key.endswith("_path") else value
                for key, value in probe_summary.items()}
    report = {"generation": generation["id"], "graph_sha256": generation["fingerprints"]["graph"],
              "protocol": read_json(PROTOCOL), "stages": {str(stage): result for stage, (_, _, result) in packages.items()},
              "packages": {str(stage): path.relative_to(workspace.root).as_posix() for stage, (path, _, _) in packages.items()},
              "window_ruwordnet": _window_diagnostic(workspace, generation, packages[3]),
              "probe_summary": portable, "probe_comparison": evaluated}
    target = workspace.root / "analysis" / f"enrichment-{generation['id']}-{_sha(report)[:16]}.json"
    atomic_json(target, report)
    from .enrichment_report import write_report
    write_report(target.with_suffix(".md"), report)
    manifest = _publish(workspace, generation, packages, target)
    return {"generation": generation["id"], "decisions": decisions, "bytes": package_bytes(workspace, generation),
            "report": str(target), "overview": str(target.with_suffix(".md")), "manifest": str(manifest)}
