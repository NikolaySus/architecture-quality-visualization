"""External RuBQ controls from the authors' dev questions and original numbered paragraphs."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from filelock import FileLock

from research.language_resources.storage import digest_file
from .task_data import MODULE, Query


REVISION = "fade3eae6a4807c35b19cfce20dfa805fc8c0cdf"
UPSTREAM = f"https://raw.githubusercontent.com/vladislavneon/RuBQ/{REVISION}/RuBQ_2.0/"
SOURCE_SHA256 = {
    "RuBQ_2.0_dev.json": "6cd20dcfad3404736691c5dcee271d19f579b6c5755a1aad4c4de644bc9dfd05",
    "RuBQ_2.0_test.json": "63d9e32a1bdefb2de713a9ccf3a0f9f0a4a48f2fdddd35b3908d6846b63dc85b",
    "RuBQ_2.0_paragraphs.json": "f91c2fd1d688b1d9f0f89f33c61d678c834e4e52ed9e1324bb76477374c5a6ab",
}
RULE = "rubq-external-dev-v1"


def _sources(work):
    base = Path(work) / "sources" / REVISION
    base.mkdir(parents=True, exist_ok=True)
    result = {}
    with FileLock(str(base / "download.lock")):
        for name, checksum in SOURCE_SHA256.items():
            if name.endswith("_paragraphs.json"):
                path = base / name
                if not path.exists():
                    with TemporaryDirectory(dir=base) as directory:
                        temporary = Path(directory) / name
                        curl = "curl.exe" if os.name == "nt" else "curl"
                        subprocess.run(
                            [curl, "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                             "--connect-timeout", "15", "--max-time", "600",
                             "--output", str(temporary), UPSTREAM + name],
                            check=True,
                        )
                        if digest_file(temporary) != checksum:
                            raise ValueError(f"Invalid RuBQ download: {name}")
                        temporary.replace(path)
            else:
                path = MODULE / "evidence" / name
            if digest_file(path) != checksum:
                raise ValueError(f"Invalid pinned RuBQ input: {name}")
            result[name] = json.loads(path.read_bytes())
    return result


def _entries(rows):
    seen = set()
    for item in rows:
        uid = str(item["uid"])
        pool = set(map(str, item["paragraphs_uids"]["all_related"]))
        positives = set(map(str, item["paragraphs_uids"]["with_answer"]))
        if uid in seen or not positives <= pool:
            raise ValueError(f"Invalid RuBQ question UID or paragraph judgments: {uid}")
        seen.add(uid)
        yield uid, item["question_text"], pool, positives


def _included(pool, positives):
    return bool(positives) and len(pool - positives) >= 9


def _retrieval_keys(rows, passages, retrieval):
    # The published RuBQ corpus deduplicates the raw text before stripping outer
    # whitespace. Stripping first conflates another 53 distinct published documents.
    canonical = {passages[doc]: doc for doc in retrieval.doc_ids}
    if len(canonical) != len(retrieval.doc_ids):
        raise ValueError("Reference RuBQ corpus is not deduplicated by raw text")
    grouped = {}
    for uid, question, _, positives in _entries(rows):
        if positives:
            aliases, native = grouped.setdefault(question, ([], set()))
            aliases.append(uid)
            native.update(positives)
    return canonical, grouped


def _verify_reference(rows, passages, retrieval, reranking):
    # Check native identifiers against the entire existing retrieval corpus.
    for document, text in zip(retrieval.doc_ids, retrieval.doc_texts, strict=True):
        if passages[document].strip() != text:
            raise ValueError(f"RuBQ paragraph ID points to a different text: {document}")
    canonical, grouped = _retrieval_keys(rows, passages, retrieval)
    if len(grouped) != len(retrieval.queries):
        raise ValueError("Different number of RuBQ reference retrieval questions")
    for q in retrieval.queries:
        _, native = grouped[q.text]
        projected = {canonical[passages[d]] for d in native}
        published = {retrieval.doc_ids[i] for i, grade in q.gold.items() if grade > 0}
        if projected != published:
            raise ValueError(f"RuBQ retrieval gold reconstruction failed: {q.qid}")
    # Independently replay the conversion on the original test split, including
    # grade multiplicity when two distinct document IDs have the same text.
    selected = [row for row in _entries(rows) if _included(row[2], row[3])]
    if len(selected) != len(reranking.queries):
        raise ValueError("Different number of RuBQ reference reranking questions")
    by_id = {q.qid: q for q in reranking.queries}
    for number, (_, question, pool, positives) in enumerate(selected):
        q = by_id[f"test_query{number}"]
        expected = Counter((passages[doc].strip(), int(doc in positives)) for doc in pool)
        actual = Counter((reranking.doc_texts[i], q.gold[i]) for i in q.candidates)
        if q.text != question or expected != actual:
            raise ValueError(f"RuBQ source reconstruction failed: {q.qid}")
    return {"matched_paragraph_ids_and_texts": len(retrieval.doc_ids),
            "matched_test_retrieval_questions_and_qrels": len(retrieval.queries),
            "matched_test_questions_pools_and_grades": len(selected)}


def _adapt(rows, passages, retrieval, reranking):
    positions = {uid: i for i, uid in enumerate(retrieval.doc_ids)}
    canonical, groups = _retrieval_keys(rows, passages, retrieval)
    retrieval_queries, rerank_queries, rerank_ids, rerank_texts = [], [], [], []
    outside, remapped, aliases = {}, {}, {}
    for question, (uids, positives) in groups.items():
        uid = uids[0]
        if len(uids) > 1:
            aliases[uid] = uids[1:]
        targets = {d: canonical.get(passages[d]) for d in sorted(positives)}
        gold = {positions[target]: 1 for target in targets.values() if target is not None}
        missing = {d: 1 for d, target in targets.items() if target is None}
        merged = {d: target for d, target in targets.items() if target is not None and d != target}
        if missing:
            outside[uid] = list(missing)
        if merged:
            remapped[uid] = merged
        retrieval_queries.append(Query(uid, question, None, (), gold, "external", "rubq.uid/" + uid, missing))
    extra = 0
    for uid, question, pool, positives in _entries(rows):
        if not _included(pool, positives):
            continue
        # The original protocol repeats a passage in the corpus for each question
        # that lists it. Preserve multiplicity. Neither order nor IDs encode grade.
        ordered = sorted(pool, key=lambda d: (sha256(passages[d].strip().encode("utf-8")).digest(), d))
        start = len(rerank_ids)
        candidates = tuple(range(start, start + len(ordered)))
        for d in ordered:
            rerank_ids.append(f"ru/{uid}/paragraph/{d}")
            rerank_texts.append(passages[d].strip())
            extra += d not in positions
        grades = {i: int(d in positives) for i, d in zip(candidates, ordered, strict=True)}
        rerank_queries.append(Query(uid, question, candidates, (), grades, "external", "rubq.uid/" + uid))

    def make_task(task, queries, documents, texts):
        protocol = dict(task.protocol, hf_split="RuBQ 2.0 dev (external)", ignore_identical_ids=False,
                        question_id_namespace="rubq.uid", upstream_revision=REVISION)
        protocol["candidates"] = ("all documents in the prior pinned retrieval corpus" if task is retrieval
                                   else "all original related paragraph UIDs, at least 9 negatives")
        return replace(task, queries=tuple(queries), doc_ids=documents, doc_texts=texts,
                       revision=f"{task.revision}/{REVISION}/{RULE}", protocol=protocol)

    return {
        retrieval.name: make_task(retrieval, retrieval_queries, retrieval.doc_ids, retrieval.doc_texts),
        reranking.name: make_task(reranking, rerank_queries, tuple(rerank_ids), tuple(rerank_texts)),
    }, {
        "source_questions": len(rows),
        "positive_questions_before_overlap_filter": len(retrieval_queries),
        "retrieval_corpus_rows": len(positions),
        "retrieval_positive_judgments_outside": outside,
        "retrieval_positive_uid_to_canonical_uid": remapped,
        "retrieval_merged_question_aliases": aliases,
        "retrieval_conversion": "union gold for identical raw questions; canonical document UID by identical raw paragraph text",
        "retrieval_idcg": "all source positives including those outside the fixed corpus",
        "retrieval_id_namespaces": "question UID and paragraph UID are distinct; no self-match exclusion",
        "reranking_questions_before_overlap_filter": len(rerank_queries),
        "reranking_rows_before_overlap_filter": len(rerank_ids),
        "reranking_positives_before_overlap_filter": sum(sum(q.gold.values()) for q in rerank_queries),
        "reranking_rows_outside_retrieval_corpus_before_overlap_filter": extra,
        "reranking_selection": "nonempty with_answer and at least 9 distinct all_related minus with_answer",
        "reranking_corpus": "one row per (source question UID, paragraph UID), original text stripped",
    }


def external(work, retrieval_task, reranking_task):
    """Build the external raw tasks. The common cycle runner excludes seen question groups."""
    sources = _sources(work)
    rows = sources["RuBQ_2.0_paragraphs.json"]
    passages = {str(row["uid"]): row["text"] for row in rows}
    if len(passages) != len(rows):
        raise ValueError("Duplicate paragraph UID in the original RuBQ collection")
    verification = _verify_reference(
        sources["RuBQ_2.0_test.json"], passages, retrieval_task, reranking_task
    )
    tasks, provenance = _adapt(sources["RuBQ_2.0_dev.json"], passages, retrieval_task, reranking_task)
    provenance.update({
        "rule": RULE, "native_revision": REVISION, "license": "CC-BY-SA-4.0",
        "files": {name: {"url": UPSTREAM + name, "sha256": digest} for name, digest in SOURCE_SHA256.items()},
        "retrieval_revision": retrieval_task.revision, "reranking_revision": reranking_task.revision,
        "native_paragraphs": len(passages), "original_test_verification": verification,
    })
    return tasks, provenance
