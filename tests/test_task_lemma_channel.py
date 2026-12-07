from dataclasses import replace
import gzip
from hashlib import sha256
import json

import pytest

from research.language_resources.storage import atomic_json, digest_file
from research.rumteb_benchmark_selection import task_lemma_channel as channel
from research.rumteb_benchmark_selection.task_data import Query, Task


def _lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
    return digest_file(path)


def _release(work, monkeypatch, fault=None):
    qs = (Query("a", "Кто?", (1, 0), (1,), {0: 1}, "dev", "g1"),
          Query("b", "Где?", (1, 0), (), {0: 0}, "control", "g2"))
    task = Task("Toy", "reranking", "ndcg_at_10", "v1", ("0", "1"), ("кот", "дом"), qs, {})
    h = channel._hash
    observations = []
    features = []
    for q, size, nrel, score in zip(qs, (1, 2), (1, 0), (0.6, 0.0), strict=True):
        coordinates = dict(qid=q.qid, group=q.group, split=q.split, pool_size=size, nrel=nrel)
        form = dict(neutral=score, official=score)
        observations.append(dict(coordinates, population="original", form=form.copy(),
                                 lemma=dict(neutral=score / 2, official=score / 3)))
        features.append(dict(coordinates, metrics={"bm25": form.copy()}))
    # A query ID in a separate population must never be substituted for its historical row.
    observations.append(dict(observations[0], population="external", lemma={"neutral": 1, "official": 1}))
    if fault == "duplicate":
        observations.append(observations[0])
    if fault == "missing":
        observations.pop(0)
    if fault == "block":
        observations[0]["group"] = "other"
    if fault == "feature":
        features[0]["metrics"]["bm25"]["official"] = 0.75
    feat = h("original features")
    directory = work / "features" / task.name / feat
    fhash = _lines(directory / "queries.jsonl.gz", reversed(features))
    atomic_json(directory / "manifest.json", {"signature": feat, "files": {"queries.jsonl.gz": fhash}})
    atomic_json(directory.parent / "active.json", {"signature": feat, "manifest_sha256": digest_file(directory / "manifest.json")})
    first_freeze = {"features": {task.name: {"signature": feat, "files": {"queries.jsonl.gz": fhash}}}}
    f_id = h(first_freeze)
    atomic_json(work / "cycles" / f_id / "freeze.json", first_freeze)

    base = work / "model_validation"
    catalog = h("catalog")
    axis = base / catalog / "axis"
    atomic_json(axis, {})
    coords = digest_file(axis)
    enc = {"models": {}, "tasks": {task.name: {}}, "axes": {task.name: {"path": "axis", "sha256": coords}},
           "catalog": catalog}
    for model in ("test/one", "test/two"):
        vectors = h(model)
        details = {"model": model, "revision": model + "-rev", "pooling": "cls"}
        enc["models"][model] = {"complete": True, "sha256": vectors, "signature": h(details),
                                "contract": {"model": details, "catalog_sha256": catalog}}
        rows = {q.qid: {"neutral": 0.1 * i, "official": 0.2 * i, "pool_size": size}
                for i, (q, size) in enumerate(zip(qs, (1, 2), strict=True))}
        if fault == "encoder_ids":
            rows["x"] = rows.pop("b")
        rhash = sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        contract = {"vectors_sha256": vectors, "coordinates_sha256": coords, "task_sha256": channel._content_id(task)}
        path = base / (model + ".json")
        atomic_json(path, {"contract": contract, "rows": rows, "rows_sha256": h(0) if fault == "inner_hash" else rhash})
        enc["tasks"][task.name][model] = {"path": path.relative_to(base).as_posix(), "sha256": digest_file(path)}
    atomic_json(base / "active.json", enc)
    evaluation = {"model_control_sha256": h(enc), "freeze": f_id}
    e_id = h(evaluation)
    atomic_json(work / "evaluation.json", evaluation)
    first = {"evaluation": "evaluation.json", "evaluation_sha256": digest_file(work / "evaluation.json"),
             "freeze": f_id, "tasks": {task.name: {"kind": task.kind, "metric": task.metric, "revision": task.revision,
                                                   "queries": 2, "feature_package": feat}}}
    path = work / "representations" / e_id / "manifest.json"
    atomic_json(path, first)
    atomic_json(work / "representations/active.json", {"release": e_id, "sha256": digest_file(path)})

    second = work / "bm25_second"
    freeze = {"protocol": {"first_freeze": f_id, "first_release": e_id},
              "inputs": {task.name: {"feature_package": feat, "original": channel.task_digest(task)}}}
    freeze_id = h(freeze)
    atomic_json(second / "freezes" / (freeze_id + ".json"), freeze)
    name = task.name + ".jsonl.gz"
    checks = _lines(second / name, observations)
    result = {"query_files": {name: checks}, "freeze": freeze_id}
    second_id = h(result)
    data = second / "releases" / second_id
    atomic_json(data / "results.json", result)
    (second / name).rename(data / name)
    atomic_json(second / "active.json", {"release": second_id, "results_sha256": digest_file(data / "results.json"),
                                         "freeze": freeze_id})
    monkeypatch.setattr(channel, "BM25_RELEASE", second_id)
    return task


def test_reads_all_matched_historical_queries_and_encoder_metadata(tmp_path, monkeypatch):
    task = _release(tmp_path, monkeypatch)
    rows, source = channel.load_lemma_channel(task, tmp_path)
    assert rows["a"] == {"form": 0.6, "lemma": 0.3, "official_form": 0.6, "official_lemma": 0.6 / 3}
    assert rows["b"] == dict.fromkeys(rows["a"], 0.0)
    targets, receipt = channel.load_encoder_targets(task, tmp_path)
    assert targets == dict.fromkeys(("test/one", "test/two"), {"a": 0.0, "b": 0.1})
    assert source["first_release"] == receipt["first_release"]
    for model in targets:
        info = receipt["models"][model]
        assert info["encoder"]["revision"] == model + "-rev"
        assert len(info["result_sha256"]) == len(info["rows_sha256"]) == 64
    with pytest.raises(ValueError, match="identity"):
        channel.load_lemma_channel(replace(task, doc_texts=("лес", "дом")), tmp_path)


@pytest.mark.parametrize(("fault", "diagnostic"), [("missing", "coverage"), ("block", "group"),
                                                  ("duplicate", "duplicate"), ("feature", "differs")])
def test_refuses_misaligned_lexical_channels(tmp_path, monkeypatch, fault, diagnostic):
    task = _release(tmp_path, monkeypatch, fault)
    with pytest.raises(ValueError, match=diagnostic):
        channel.load_lemma_channel(task, tmp_path)


@pytest.mark.parametrize(("fault", "diagnostic"), [("encoder_ids", "query IDs"), ("inner_hash", "SHA-256")])
def test_refuses_misaligned_or_corrupted_targets(tmp_path, monkeypatch, fault, diagnostic):
    task = _release(tmp_path, monkeypatch, fault)
    with pytest.raises(ValueError, match=diagnostic):
        channel.load_encoder_targets(task, tmp_path)


def test_rejects_tampered_release_and_target_ledger(tmp_path, monkeypatch):
    task = _release(tmp_path, monkeypatch)
    path = tmp_path / "bm25_second/releases" / channel.BM25_RELEASE / "Toy.jsonl.gz"
    with path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        channel.load_lemma_channel(task, tmp_path)
    atomic_json(tmp_path / "model_validation/active.json", {})
    with pytest.raises(ValueError, match="control receipt"):
        channel.load_encoder_targets(task, tmp_path)
