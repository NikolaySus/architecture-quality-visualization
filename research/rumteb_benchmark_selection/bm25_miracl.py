"""Independent Russian MIRACL topics and judgments for the second BM25 experiment."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess

from filelock import FileLock
import pyarrow.parquet as parquet

from research.language_resources.storage import digest_file
from .task_data import Query, Task, _normal


OFFICIAL = "5be20db9509754dadad47689368639fcec739c00"
PASSAGES = "9b453f1e93e8d385b583c46c6b7b0843ddfea296"
SOURCE_ROOT = f"https://huggingface.co/datasets/miracl/miracl/resolve/{OFFICIAL}/miracl-v1.0-ru"
FILES = {
    "topics": (
        f"{SOURCE_ROOT}/topics/topics.miracl-v1.0-ru-train.tsv",
        "19c64bbd6cc0a689dbece3a684e8ab87e42e20aa2b0897fdc552235090d95628",
    ),
    "old_topics": (
        f"{SOURCE_ROOT}/topics/topics.miracl-v1.0-ru-dev.tsv",
        "91a7c3b6d21f79a12b5330f0a62811962f9370a0bf539cba8b3fecaa095f0616",
    ),
    "old_judgments": (
        f"{SOURCE_ROOT}/qrels/qrels.miracl-v1.0-ru-dev.tsv",
        "f877b43c7f53b76aab25e406e5a607ef1c5adba4ffaa11e1b252a4326735a19b",
    ),
    "old_passages": (
        f"https://huggingface.co/datasets/crystina-z/miracl/resolve/{PASSAGES}/ru/dev-00000-of-00001.parquet",
        "72d94f781e829c4c027ec4dd2fc17c18f0dd47951605e40012267f701663c9a1",
    ),
    "judgments": (
        f"{SOURCE_ROOT}/qrels/qrels.miracl-v1.0-ru-train.tsv",
        "bf1f737cda0d66bc38fef5f9d91843f7a89428c5c5a8a3dce4764f527ec344ef",
    ),
    "passages": (
        f"https://huggingface.co/datasets/crystina-z/miracl/resolve/{PASSAGES}/ru/train-00000-of-00001.parquet",
        "2cbf7c34b154d5fdb5636ba69d24f29e4292322c283b7241a5b62bf0337c458a",
    ),
}
OFFICIAL_RERANKER = (
    "https://huggingface.co/datasets/miracl/mmteb-miracl-reranking/blob/"
    "6d1962c527217f8927fca80f890f14f36b2802af/mmteb-miracl-reranking.py"
)
MTEB_RERANKER = (
    "https://github.com/embeddings-benchmark/mteb/blob/9da45fb6e02d0b44ab9a0ab777ba14d56cc52d56/"
    "mteb/evaluation/evaluators/RerankingEvaluator.py"
)


def _acquire(work):
    base = Path(work) / "bm25_second" / "sources" / "miracl"
    base.mkdir(parents=True, exist_ok=True)
    files = {}
    with FileLock(str(base / "acquire.lock")):
        for role, (url, expected) in FILES.items():
            path = base / url.rsplit("/", 1)[1]
            if not path.exists() or digest_file(path) != expected:
                with TemporaryDirectory(dir=base) as tmp:
                    new = Path(tmp) / path.name
                    subprocess.run([
                        "curl.exe" if os.name == "nt" else "curl", "--fail", "--location",
                        "--silent", "--show-error", "--retry", "3", "--connect-timeout", "20",
                        "--max-time", "600", "--output", str(new), url,
                    ], check=True)
                    if digest_file(new) != expected:
                        raise ValueError(f"Incorrect MIRACL source checksum: {path.name}")
                    new.replace(path)
            files[role] = path
    return files


def _topics(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        qid, content = line.split("\t")
        if qid in result or not content.strip():
            raise ValueError(f"Invalid MIRACL topic {qid}")
        result[qid] = content
    return result


def _annotations(topics, judgment_path, passage_path):
    judgments = defaultdict(dict)
    for line in judgment_path.read_text(encoding="utf-8").splitlines():
        qid, zero, doc, grade = line.split("\t")
        if qid not in topics or doc in judgments[qid] or zero != "Q0" or grade not in {"0", "1"}:
            raise ValueError(f"Invalid native MIRACL judgment {qid}/{doc}")
        judgments[qid][doc] = int(grade)
    if set(judgments) != set(topics):
        raise ValueError("MIRACL topic/judgment coverage differs")
    docs = {}
    verified = set()
    for batch in parquet.ParquetFile(passage_path).iter_batches(batch_size=128):
        for row in batch.to_pylist():
            qid = row["query_id"]
            if qid in verified or topics.get(qid) != row["query"]:
                raise ValueError(f"MIRACL passage release disagrees on topic {qid}")
            seen = {}
            for field, grade in (("negative_passages", 0), ("positive_passages", 1)):
                for passage in row[field]:
                    doc = passage["docid"]
                    text = f"{passage['title']} {passage['text']}".strip()
                    if doc in seen or docs.setdefault(doc, text) != text or not text:
                        raise ValueError(f"Inconsistent MIRACL passage {qid}/{doc}")
                    seen[doc] = grade
            if seen != judgments[qid]:
                raise ValueError(f"MIRACL passage release disagrees on native qrels {qid}")
            verified.add(qid)
    if verified != set(topics):
        raise ValueError("Missing MIRACL topics in passage release")
    return judgments, docs


def _read(files):
    topics = _topics(files["topics"])
    previous = _topics(files["old_topics"])
    if topics.keys() & previous.keys():
        raise ValueError("MIRACL train and dev native IDs overlap")
    judgments, texts = _annotations(topics, files["judgments"], files["passages"])
    return topics, judgments, texts, previous


def _verify_reference(files, previous, task):
    """Replay binary judgments from native dev passages on the frozen MTEB reranking text."""
    grades, texts = _annotations(previous, files["old_judgments"], files["old_passages"])
    by_text = defaultdict(list)
    for qid, text in previous.items():
        by_text[text].append(qid)
    checked = positives = 0
    included = set()
    for query in task.queries:
        ids = by_text[query.text]
        if len(ids) != 1:
            raise ValueError(f"Ambiguous or absent native MIRACL dev query {query.qid}")
        included.add(ids[0])
        relevant = {texts[d] for d, g in grades[ids[0]].items() if g > 0}
        for i in query.candidates:
            label = int(task.doc_texts[i] in relevant)
            if label != query.gold[i]:
                raise ValueError(f"Published MIRACL dev relevance differs for {query.qid}/{task.doc_ids[i]}")
            positives += label
            checked += 1
    eligible = {q for q, judged in grades.items() if set(judged.values()) == {0, 1}}
    if included != eligible or len(included) != len(task.queries):
        raise ValueError("Published MIRACL dev query selection differs from the native positive/negative rule")
    return {"matched_queries": len(task.queries), "excluded_by_native_selection": len(previous) - len(included),
            "checked_candidate_labels": checked,
            "matched_positive_labels": positives, "rule": "exact query and title + space + passage text"}


def _retrieval(task, topics, judgments):
    indices = {d: i for i, d in enumerate(task.doc_ids)}
    queries = []
    for qid in sorted(topics):
        grades = judgments[qid]
        if not any(grades.values()):
            continue
        in_pool = {indices[d]: g for d, g in grades.items() if d in indices}
        outside = {d: g for d, g in grades.items() if d not in indices}
        queries.append(Query(qid, topics[qid], None, (), in_pool, "external", "miracl.ru.native/" + qid, outside))
    return replace(task, queries=tuple(queries), revision=task.revision + "+miracl-train-" + OFFICIAL,
                   protocol={**task.protocol, "hf_split": "external MIRACL ru train",
                             "idcg": "all published train positives, including outside the frozen corpus"})


def _reranking(task, topics, judgments, texts, pools, pool_rule):
    """Each published candidate occurrence contributes one document to reranking DF."""
    doc_ids, doc_texts, queries = [], [], []
    seen_queries = set()
    for qid, entries in pools:
        if qid not in topics or qid in seen_queries:
            raise ValueError(f"Unexpected candidate pool for {qid}")
        seen_queries.add(qid)
        # Reorder by text hash and native ID. Publication rank and gold never enter scoring.
        docs = sorted(((sha256(s.encode()).digest(), d, s) for d, s in entries))
        if len({doc for _, doc, _ in docs}) != len(docs):
            raise ValueError(f"Duplicate candidate in {qid}")
        start = len(doc_ids)
        grades = {}
        positive_texts = {texts[d] for d, g in judgments[qid].items() if g > 0}
        for _, doc, text in docs:
            grades[len(doc_ids)] = int(text in positive_texts)
            doc_ids.append(f"{qid}/{doc}")
            doc_texts.append(text)
        queries.append(Query(qid, topics[qid], tuple(range(start, len(doc_ids))), (), grades,
                             "external", "miracl.ru.native/" + qid))
    if seen_queries != set(topics):
        raise ValueError("Missing MIRACL train candidate pools")
    return Task(task.name, task.kind, task.metric, task.revision + "+miracl-train-" + OFFICIAL + "+" + pool_rule,
                tuple(doc_ids), tuple(doc_texts), tuple(queries),
                {**task.protocol, "hf_split": "external MIRACL ru train", "candidates": pool_rule,
                 "idcg": "only positives in this query's candidate list"})


def external(work, retrieval_task, reranking_task, *, pool_method="native_bm25_top100"):
    """Use an explicitly selected candidate policy; never fall back on load failure."""
    if pool_method not in ("native_bm25_top100", "judged_only"):
        raise ValueError(f"Unknown MIRACL candidate policy: {pool_method}")
    files = _acquire(work)
    topics, judgments, texts, old = _read(files)
    reference_check = _verify_reference(files, old, reranking_task)
    common = 0
    for doc, text in zip(retrieval_task.doc_ids, retrieval_task.doc_texts, strict=True):
        if doc in texts:
            if texts[doc] != text:
                raise ValueError(f"Published and frozen MIRACL text differ for {doc}")
            common += 1
    retrieval = _retrieval(retrieval_task, topics, judgments)
    rr_topics = {qid: text for qid, text in topics.items() if set(judgments[qid].values()) == {0, 1}}
    if pool_method == "judged_only":
        rule = pool_method
        pools = ((qid, [(d, texts[d]) for d in judgments[qid]]) for qid in sorted(rr_topics))
        candidate_source = {"rule": rule, "pool_fidelity": "alternative_judged_lists",
                            "definition": "All and only human-judged passages of eligible MIRACL train questions; "
                            "membership depends on which passages were judged. Sizes differ from MTEB BM25 top100."}
    else:
        from .bm25_miracl_pool import native_pools
        pools, candidate_source = native_pools(work, topics)
        rule = candidate_source["rule"]
        if rule != pool_method:
            raise ValueError("Native pool receipt identifies another candidate policy")
    identity_differences = Counter()

    def checked_pools():
        for qid, entries in pools:
            if qid not in topics:
                raise ValueError(f"Unrecognized MIRACL native pool {qid}")
            if qid not in rr_topics:
                continue
            entries = list(entries)
            if pool_method == "native_bm25_top100" and len(entries) > 100:
                raise ValueError(f"Native first-stage pool exceeds top 100 for {qid}")
            if any(doc in texts and texts[doc] != content for doc, content in entries):
                raise ValueError(f"Native first-stage passage differs from published text for {qid}")
            positive_texts = {texts[d] for d, g in judgments[qid].items() if g > 0}
            alternate = sum((judgments[qid].get(d, 0) > 0) != (content in positive_texts)
                            for d, content in entries)
            identity_differences["queries"] += bool(alternate)
            identity_differences["candidate_labels"] += alternate
            yield qid, entries
    reranking = _reranking(reranking_task, rr_topics, judgments, texts, checked_pools(), rule)
    reachable = sum(any(q.gold.values()) for q in retrieval.queries)
    sizes = Counter(len(q.candidates) for q in reranking.queries)
    audit = {
        "pool_fidelity": candidate_source["pool_fidelity"],
        "original_dev_verification": reference_check,
        "sources": {k: {"url": u, "sha256": sha, "bytes": files[k].stat().st_size}
                    for k, (u, sha) in FILES.items()},
        "native_topics": len(topics), "native_dev_topics": len(old), "native_dev_id_overlap": 0,
        "native_dev_normalized_text_overlap": len({_normal(x) for x in topics.values()} &
                                                  {_normal(x) for x in old.values()}),
        "native_judgments": sum(map(len, judgments.values())),
        "native_positive_judgments": sum(sum(grades.values()) for grades in judgments.values()),
        "unique_judged_documents": len(texts), "verified_texts_in_frozen_corpus": common,
        "retrieval": {"corpus_documents": len(retrieval.doc_ids), "positive_queries": len(retrieval.queries),
                      "queries_with_reachable_positive": reachable,
                      "outside_positives": sum(sum(q.outside_gold.values()) for q in retrieval.queries)},
        "reranking": {"official_dev_pool_loader": OFFICIAL_RERANKER, "candidate_source": candidate_source,
                      "selection_rule": MTEB_RERANKER + "#L62-L68",
                      "candidate_label_rule": MTEB_RERANKER + "#L312-L323",
                      "eligible_questions_before_overlap_filter": len(rr_topics),
                      "excluded_without_native_positive_and_negative": len(topics) - len(rr_topics),
                      "labels_differing_by_native_id_vs_equal_positive_text": dict(identity_differences),
                      "pool_size_distribution": {str(k): v for k, v in sorted(sizes.items())},
                      "zero_ideal_lists": sum(not any(q.gold.values()) for q in reranking.queries),
                      "mixed_lists": sum(0 < sum(q.gold.values()) < len(q.candidates) for q in reranking.queries)},
    }
    return {retrieval.name: retrieval, reranking.name: reranking}, audit
