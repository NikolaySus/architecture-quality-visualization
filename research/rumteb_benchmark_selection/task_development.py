"""Development-only BM25 diagnostics for fixed reranking pools; excluded from promotion."""

from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from research.language_resources.storage import atomic_json, digest_file
from .task_data import load_task
from .task_features import MODULE, _positive_positions, feature_directory
from .task_index import Bags, attenuate, tokens
from .task_metrics import score_query


def _bm25(terms, bag, candidates, lidf):
    length = bag.length[candidates]
    k = 1.2*(.25+.75*length/max(1.,bag.length.mean()))
    baseline = np.zeros(len(candidates))
    language = np.zeros(len(candidates))
    for word in sorted(terms):
        term = bag.vocabulary.get(word)
        if term is None:
            continue
        match, tf = bag.postings(term, candidates)
        saturated = 2.2*tf/(tf+k[match])
        baseline[match] += bag.bm_idf[term]*saturated
        language[match] += lidf[term]*saturated
    return baseline, language


def _paired_interval(trials, old, new):
    """Resample entire dev groups while retaining the per-query estimand."""
    groups, indices = np.unique([v["group"] for v in trials], return_inverse=True)
    counts = np.bincount(indices)
    differences = [v[new]-v[old] for v in trials]
    sums = np.bincount(indices, weights=differences)
    rng = np.random.default_rng(440044)
    replicates = []
    for _ in range(32):
        draw = rng.integers(len(groups), size=(256, len(groups)))
        replicates.extend(sums[draw].sum(axis=1)/counts[draw].sum(axis=1))
    return {"delta":float(np.mean(differences)), "ci95":np.quantile(replicates,[.025,.975]).tolist(),
            "groups":len(groups), "resamples":8192, "seed":440044}


def development_diagnostic(task, work):
    if task.kind != "reranking":
        raise ValueError("This predeclared diagnostic examines reranking pools only")
    path = feature_directory(task, work)
    package = json.loads((path/"manifest.json").read_bytes())
    archive = path/"document-bags.npz"
    voc = path/"vocabulary.jsonl.gz"
    if any(digest_file(p) != package["files"][p.name] for p in (archive, voc, path/"queries.jsonl.gz")):
        raise ValueError("Diagnostic requires verified published bags and vocabulary")
    qdev = [q for q in task.queries if q.split == "dev"]
    need = {w for q in qdev for w in tokens(q.text)}
    # Load the pinned lexical mapping for query tokens absent as forms of corpus
    # documents as well: the official scorer does not require form-level postings.
    from research.language_resources.storage import Workspace
    from research.language_resources.enrichment import active_enrichment
    ws = Workspace()
    lexical = active_enrichment(ws)[1]["directory"]/"scoring-vocabulary.npz"
    if digest_file(lexical) != package["language"]["lexical_sha256"]:
        raise ValueError("Development diagnostic language channel changed")
    with np.load(lexical, allow_pickle=False) as data:
        words = data["vocabulary"]
        mapping = data["unique_lemma"]
        forms = {}
        for word in need:
            i = int(words.searchsorted(word))
            if i < len(words) and words[i] == word and mapping[i] >= 0:
                forms[word] = str(words[mapping[i]])
    bag = Bags()
    support = []
    with gzip.open(voc, "rt", encoding="utf8") as stream:
        for line in stream:
            rec = json.loads(line)
            if rec[0] == "lemma":
                _, term, lemma, n, _ = rec
                if term != len(support):
                    raise ValueError("Corrupt lemma index")
                bag.vocabulary[lemma] = term
                support.append(n)
    with np.load(archive, allow_pickle=False) as data:
        bag.tf = data["lemma_tf"]
        bag.term = data["lemma_term"]
        bag.ptr = data["lemma_ptr"]
        published = data["lemma_idf"]
    bag.finish()
    lidf = bag.bm_idf+attenuate(support)*(published-bag.bm_idf)
    ref = {}
    with gzip.open(path/"queries.jsonl.gz", "rt", encoding="utf8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["split"] == "dev":
                ref[r["qid"]] = r["metrics"]
    trials = []
    for q in qdev:
        terms = Counter(forms.get(w, "?"+w) for w in tokens(q.text))
        excluded = set(q.excluded)
        rows = np.asarray([d for d in q.candidates if d not in excluded], dtype="int32")
        x, y = _bm25(terms, bag, rows, lidf)
        pos, _ = _positive_positions(q, rows)
        query_metric = lambda scores: score_query(scores, pos, task.metric)["neutral"]
        trials.append({"qid":q.qid, "group":q.group, "form_bm25":ref[q.qid]["bm25"]["neutral"],
                       "published_tfidf":ref[q.qid]["tfidf"]["neutral"],
                       "lemma_bm25_B":query_metric(x), "lemma_bm25_B_L":query_metric(y)})
    names = ("form_bm25", "published_tfidf", "lemma_bm25_B", "lemma_bm25_B_L")
    compared = [("form_bm25","lemma_bm25_B"), ("lemma_bm25_B","lemma_bm25_B_L")]
    return {"task":task.name, "package":package["signature"], "metric":task.metric, "queries":len(qdev),
            "groups":len({q.group for q in qdev}),
            "paired_group_bootstrap":{new+" minus "+old:_paired_interval(trials,old,new) for old,new in compared},
            "mean":{n:float(np.mean([x[n] for x in trials])) for n in names}, "per_query":trials}


def run(work):
    work = Path(work)
    names = ("MIRACLReranking", "RuBQReranking")
    rows = [development_diagnostic(load_task(work, name), work) for name in names]
    summary = {"purpose":"development-only interpretation; never used to open another control or change promotion",
               "scope":"reranking only, dev split, fixed official pools, neutral tie expectation",
               "variants":["BM25(k1=1.2,b=.75) with the same normalized lemmas and corpus document frequency",
                           "same BM25, replacing each IDF by B-IDF + g(UD support) * (L-IDF − B-IDF)"],
               "tasks":rows}
    target = work/"analysis"/"reranking-bm25-development.json"
    atomic_json(target, summary)
    return target


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=MODULE/"work")
    print(run(parser.parse_args().work))
