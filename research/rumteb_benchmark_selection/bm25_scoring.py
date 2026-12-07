"""Fixed BM25 form/lemma comparison on original and independent Russian questions."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json

import numpy as np

from research.language_resources.enrichment import active_enrichment
from research.language_resources.storage import Workspace, digest_file, read_json
from .task_data import Task
from .task_features import _positive_positions, _signature, feature_directory
from .task_index import Bags, tokens
from .task_metrics import DISCOUNT, score_query


@lru_cache(maxsize=1)
def _clean_lemmas(checksum):
    directory = active_enrichment(Workspace())[1]["directory"]
    path = directory / "scoring-vocabulary.npz"
    if digest_file(path) != checksum:
        raise ValueError("The active lemma vocabulary differs from the first cycle")
    with np.load(path, allow_pickle=False) as archive:
        words = archive["vocabulary"].tolist()
        resolved = archive["unique_lemma"]
        return {words[i]: words[resolved[i]] for i in np.flatnonzero(resolved >= 0)}


@dataclass
class Scorer:
    reference: Task
    form: Bags
    lemma: Bags
    mapping: dict
    package: str


def build_scorer(original, work):
    """Read cycle one's verified document TFs; reference IDF is derived from these rows."""
    root = feature_directory(original, work)
    manifest = read_json(root / "manifest.json")
    if manifest["signature"] != _signature(original, manifest["language"]):
        raise ValueError("The supplied original benchmark differs from its stored document index")
    vocabulary = root / "vocabulary.jsonl.gz"
    counts = root / "document-bags.npz"
    for path in (vocabulary, counts):
        if digest_file(path) != manifest["files"][path.name]:
            raise ValueError(f"Corrupt BM25 input {path.name}")

    views = {"form": Bags(), "lemma": Bags()}
    with gzip.open(vocabulary, "rt", encoding="utf-8") as stream:
        for line in stream:
            view, term, label, *_ = json.loads(line)
            bag = views[view]
            if term != len(bag.vocabulary):
                raise ValueError("Unexpected term coordinate in the document index")
            bag.vocabulary[label] = term
    with np.load(counts, allow_pickle=False) as archive:
        for view, bag in views.items():
            bag.term, bag.tf, bag.ptr = (archive[f"{view}_{field}"] for field in ("term", "tf", "ptr"))
            if len(bag.ptr) != len(original.doc_ids) + 1:
                raise ValueError("Wrong document axis in the BM25 index")
            bag.finish()
    mapping = _clean_lemmas(manifest["language"]["lexical_sha256"])
    return Scorer(original, views["form"], views["lemma"], mapping, manifest["signature"])


def _external_bags(task, mapping):
    """Only tokenize documents occurring in actual fixed reranking lists."""
    used = sorted({i for q in task.queries for i in q.candidates})
    if any(i < 0 or i >= len(task.doc_texts) for i in used):
        raise ValueError("Out-of-range external document")
    forms, lemmas = Bags(), Bags()
    text_rows = {}
    coordinates = {}
    for i in used:
        text = task.doc_texts[i]
        if text in text_rows:
            coordinates[i] = text_rows[text]
            continue
        coordinates[i] = text_rows[text] = len(text_rows)
        words = tokens(text)
        forms.add(Counter(words))
        lemmas.add(Counter(mapping.get(w, "?" + w) for w in words))
    forms.finish()
    lemmas.finish()
    return forms, lemmas, coordinates


def _idf(view, reference):
    if view is reference:
        return reference.bm_idf
    # The test document can contain a word absent from the frozen reference statistics.
    unseen = np.log1p((len(reference.length) + 0.5) / 0.5)
    result = np.full(len(view.vocabulary), unseen)
    for word, term in view.vocabulary.items():
        original_term = reference.vocabulary.get(word)
        if original_term is not None:
            result[term] = reference.bm_idf[original_term]
    return result


def _score_terms(words, bag, idf, length_penalty, candidates):
    """Add distinct terms in the given order, identically for both paired rankers."""
    size = len(bag.length) if candidates is None else len(candidates)
    scores = np.zeros(size)
    penalty = length_penalty if candidates is None else length_penalty[candidates]
    for word in words:
        term = bag.vocabulary.get(word)
        if term is None:
            continue
        rows, tf = bag.postings(term, candidates)
        denominator = tf + penalty[rows]
        scores[rows] += idf[term] * tf * 2.2 / denominator
    return scores


def score_task(scorer, task):
    """Return paired per-query metrics. Primary external statistics remain frozen on B."""
    original = scorer.reference
    if task.kind != original.kind or task.metric != original.metric:
        raise ValueError("The scoring protocol differs from the reference task")
    if len(task.doc_ids) != len(task.doc_texts):
        raise ValueError("Mismatched document IDs and texts")
    for q in task.queries:
        if (q.candidates is None) != (task.kind == "retrieval"):
            raise ValueError("Expected full collection for retrieval and fixed lists for reranking")

    if original.doc_texts == task.doc_texts and original.doc_ids == task.doc_ids:
        forms, lemmas, local_rows = scorer.form, scorer.lemma, None
    elif task.kind == "reranking":
        forms, lemmas, local_rows = _external_bags(task, scorer.mapping)
    else:
        raise ValueError("An independent retrieval query must use the full original corpus")
    form_idf = _idf(forms, scorer.form)
    lemma_idf = _idf(lemmas, scorer.lemma)
    avgdl = max(1.0, scorer.form.length.mean())
    penalty = 1.2 * (0.25 + 0.75 * forms.length / avgdl)
    all_rows = np.arange(len(task.doc_ids), dtype=np.int32)
    if len(set(task.doc_ids)) != len(all_rows):
        raise ValueError("Document IDs must be unique for official tie resolution")
    id_order = np.empty_like(all_rows)
    id_order[np.argsort(np.asarray(task.doc_ids))] = all_rows

    results = []
    for q in task.queries:
        candidates = None
        rows = all_rows
        if q.candidates is not None:
            rows = np.array(q.candidates, dtype=np.int32)
            if len(np.unique(rows)) != len(rows) or np.any(rows < 0) or np.any(rows >= len(all_rows)):
                raise ValueError("Invalid or duplicate reranking candidate")
            candidates = (rows if local_rows is None else
                          np.array([local_rows[i] for i in q.candidates], dtype=np.int32))
        words = sorted(set(tokens(q.text)))
        # Retain the first corresponding word's position if multiple forms merge.
        # A change of term names alone must not perturb floating-point score ties.
        lemma_words = dict.fromkeys(scorer.mapping.get(w, "?" + w) for w in words)
        pair = {
            "form": _score_terms(words, forms, form_idf, penalty, candidates),
            "lemma": _score_terms(lemma_words, lemmas, lemma_idf, penalty, candidates),
        }
        # IDs and gold first enter after both score arrays have been completed.
        if q.excluded:
            keep = ~np.isin(rows, q.excluded)
            rows = rows[keep]
            pair = {name: values[keep] for name, values in pair.items()}
        pos, _ = _positive_positions(q, rows)
        if any(g not in (0, 1) for g in q.outside_gold.values()):
            raise ValueError("Expected binary outside-corpus judgments")
        outside = sum(q.outside_gold.values())
        total = len(pos) + outside
        factor = 1.
        if outside:
            factor = (DISCOUNT[min(10, len(pos))] / DISCOUNT[min(10, total)]
                      if task.metric == "ndcg_at_10" else len(pos) / total)
        record = {"qid": q.qid, "group": q.group, "split": q.split, "pool_size": len(rows),
                  "nrel": len(pos), "nrel_outside": outside, "nrel_total": total}
        ids = id_order if rows is all_rows else id_order[rows]
        for name, scores in pair.items():
            metrics = score_query(scores, pos, task.metric, ids=ids)
            record[name] = {mode: float(value * factor) for mode, value in metrics.items()}
        results.append(record)
    return results
