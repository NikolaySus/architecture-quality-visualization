"""Build frozen benchmark representations separately from encoder measurements."""

from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from uuid import uuid4

from filelock import FileLock
import numpy as np

from research.language_resources.storage import atomic_json, digest_file, read_json
from .task_index import Index, RANKERS
from .task_lexicon import read_language
from .task_metrics import score_query


MODULE = Path(__file__).resolve().parent
GRAM_SIZE = 32


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


@contextmanager
def _gzip_write(path):
    with path.open("wb") as stream, gzip.GzipFile(filename="", fileobj=stream, mode="wb",
                                                  compresslevel=3, mtime=0) as zipped:
        yield zipped


def _put(stream, value):
    stream.write((_json(value)+"\n").encode("utf8"))


def _signature(task, identity):
    h = hashlib.sha256()
    for value in (task.name, task.metric, task.revision, task.protocol, identity):
        h.update(_json(value).encode("utf8"))
    for name in ("task_features.py", "task_lexicon.py", "task_metrics.py", "task_index.py"):
        # Canonical newlines make the signature stable across Git checkouts.
        h.update((MODULE/name).read_text(encoding="utf8").encode("utf8"))
    for doc_id, text in zip(task.doc_ids, task.doc_texts, strict=True):
        h.update(_json([doc_id, text]).encode("utf8"))
    for q in task.queries:
        h.update(_json([q.qid, q.text, q.split, q.group, q.candidates, q.excluded,
                        sorted(q.gold.items()),sorted(q.outside_gold.items())]).encode("utf8"))
    return h.hexdigest()


def _language():
    protocol = read_json(MODULE/"task_protocol.json")
    return read_language(protocol["language_generation"], protocol["language_release"])


def _positive_positions(query, rows):
    judgments = sorted(query.gold.items())
    if not judgments:
        empty = np.array([], dtype=np.intp)
        return empty, empty
    if np.all(rows[1:] >= rows[:-1]):
        ordered = rows
        order = None
    else:
        order = np.argsort(rows)
        ordered = rows[order]
    pos = []
    zero = []
    for doc, grade in judgments:
        if grade not in (0, 1):
            raise ValueError("Unexpected grade in the four pinned binary tasks")
        i = int(ordered.searchsorted(doc))
        if i < len(ordered) and ordered[i] == doc:
            (pos if grade else zero).append(i if order is None else int(order[i]))
        elif grade and doc not in query.excluded:
            raise ValueError("Gold positive is outside the declared candidate pool")
    return np.array(pos, dtype=np.intp), np.array(zero, dtype=np.intp)


def _distribution(positive, negative):
    """Exact moments, signs and worst rival across a Cartesian contrast without storing it."""
    if not len(positive) or not len(negative):
        return {"pairs": 0, "mean": None, "sd": None, "strongest_margin": None,
                "harder_fraction": None, "ties_fraction": None}
    stronger = sum(np.count_nonzero(negative > x) for x in positive)
    ties = sum(np.count_nonzero(negative == x) for x in positive)
    size = len(positive)*len(negative)
    return {"pairs": size, "mean": float(positive.mean()-negative.mean()),
            "sd": float(np.sqrt(positive.var()+negative.var())),
            "strongest_margin": float(positive.mean()-negative.max()),
            "harder_fraction": float(stronger/size), "ties_fraction": float(ties/size)}


def _recall_at_cutoff(scores, positives, k):
    if not len(positives):
        return None
    probability = []
    for p in positives:
        greater = int(np.sum(scores > scores[p]))
        tied = int(np.sum(scores == scores[p]))
        probability.append(min(1., max(0., (k-greater)/tied)))
    return float(np.mean(probability))


def _features(task, query, index, scored, id_order, local):
    s = scored.scores
    rows = scored.indices
    pos, zero = _positive_positions(query, rows)
    other = np.ones(len(rows), dtype=bool)
    other[pos] = False
    unknown = other.copy()
    unknown[zero] = False
    source_ids = id_order if rows is index.rows else id_order[rows]
    metrics = {k: score_query(s[k], pos, task.metric, ids=source_ids) for k in RANKERS}
    contrasts = {}
    for k in ("binary_lemma", "tfidf", "synset"):
        positives = s[k][pos]
        contrasts[k] = {
            "protocol_other": _distribution(positives, s[k][other]),
            "published_zero": _distribution(positives, s[k][zero]),
            "unjudged": _distribution(positives, s[k][unknown]),
        }
    local_rows = rows[local]
    gram = index.geometry(local_rows)
    if len(local) >= 2:
        similarities = gram[np.triu_indices(len(gram), k=1)]
        density = float(similarities.mean())
        near = float((similarities >= .90).mean())
        top = np.partition(s["tfidf"][local], -2)[-2:]
        gap = float(top.max()-top.min())
    else:
        density = near = gap = None
    tab = {
        "lemma_coverage": scored.lemma_coverage, "query_support": scored.support,
        "lexical_margin": contrasts["tfidf"]["protocol_other"]["strongest_margin"],
        "lexical_hard_negative_frac": contrasts["tfidf"]["protocol_other"]["harder_fraction"],
        "synset_margin": contrasts["synset"]["protocol_other"]["strongest_margin"],
        "synset_covered": float(scored.synset_rows > 0), "geo_density": density,
        "geo_near_duplicate": near, "geo_gap": gap, "geometry_available": int(len(local) >= 2),
        "recall_at_100": _recall_at_cutoff(s["bm25"], pos, 100),
    }
    for label, old, new in (("lemma","binary_form","binary_lemma"), ("idf","binary_lemma","tfidf"),
                            ("synset","tfidf","synset")):
        diff = s[new][local]-s[old][local]
        # RMS change in every pair's signed margin: E[(z_i-z_j)^2]=2 Var(z).
        tab["sensitivity_"+label] = float(np.sqrt(2.)*diff.std()) if len(diff) else None
        tab["sensitivity_"+label+"_metric"] = metrics[new]["neutral"]-metrics[old]["neutral"]
    coverage = index.doc_lemma_coverage[rows]
    return ({"qid": query.qid, "group": query.group, "split": query.split, "pool_size":len(rows),
             "qlen":scored.words, "nrel":len(pos), "doclen_mean":float(index.forms.length[rows].mean()) if len(rows) else 0.,
             "metrics":metrics, "features":tab, "contrasts":contrasts,
             "coverage":{"query_lemma_fraction":scored.lemma_coverage, "positive_documents":len(pos),
                         "other_documents":int(other.sum()), "explicit_zero":len(zero), "unjudged":int(unknown.sum()),
                         "mean_positive_lemma_fraction":float(coverage[pos].mean()) if len(pos) else None,
                         "mean_other_lemma_fraction":float(coverage[other].mean()) if other.any() else None,
                         "query_monosemous_terms":scored.senses, "new_synset_matches":scored.synset_rows},
             "matched_lemmas":scored.matched_lemmas}, gram)


def _write_index(target, index):
    # With raw task rows these CSR bags and the vocabulary are sufficient to reconstruct
    # every positive-vs-rival margin. No dense score grid is persisted.
    bag_data = {}
    for name, bag in (("form", index.forms), ("lemma", index.lemmas)):
        for key in ("term", "tf", "ptr"):
            bag_data[name+"_"+key] = getattr(bag, key)
    bag_data.update(lemma_idf=index.idf, lemma_norm=index.norm, content_sha256=index.hashes)
    np.savez_compressed(target/"document-bags.npz", **bag_data)
    with _gzip_write(target/"vocabulary.jsonl.gz") as stream:
        for word, term in index.forms.vocabulary.items():
            _put(stream, ["form", term, word, index.language.forms.get(word)])
        for word, term in index.lemmas.vocabulary.items():
            _put(stream, ["lemma", term, word, index.language.support.get(word, 0), index.language.senses.get(word)])


def _build(task, language, target):
    index = Index(task.doc_texts, language)
    print(f"{task.name}: {len(index.rows)} documents indexed", flush=True)
    _write_index(target, index)
    id_order = np.empty(len(index.rows), dtype="int32")
    id_order[np.argsort(np.asarray(task.doc_ids))] = index.rows
    # For retrieval reuse the canonical document order in checksums across queries.
    canon = np.argsort(index.hashes, kind="stable")
    canonical_hashes = hashlib.sha256(index.hashes[canon].tobytes()).digest()
    shape = (len(task.queries), GRAM_SIZE)
    gram_rows = np.full(shape, -1, dtype="int32")
    grams = np.zeros((*shape, GRAM_SIZE), dtype="float32")
    replay = []
    check_positions = {0, len(task.queries)//2, len(task.queries)-1}
    with _gzip_write(target/"queries.jsonl.gz") as out, _gzip_write(target/"local-scores.jsonl.gz") as pool_out:
        for i, q in enumerate(task.queries):
            # Neither IDs, qrels, nor query split are exposed to Index.score.
            scored = index.score(q.text, q.candidates, q.excluded)
            s = scored.scores
            local = index.shortlist(scored, 100 if task.kind == "retrieval" else len(scored.indices))
            if scored.indices is index.rows:
                order = canon
                h = hashlib.sha256(canonical_hashes)
            elif q.candidates is None and len(q.excluded):
                # Removal preserves corpus order. Map the cached canonical permutation
                # to the post-exclusion score vector without sorting the corpus again.
                present = np.ones(len(index.rows), dtype=bool)
                present[list(q.excluded)] = False
                ordered_rows = canon[present[canon]]
                order = np.searchsorted(scored.indices, ordered_rows)
                h = hashlib.sha256(hashlib.sha256(index.hashes[ordered_rows].tobytes()).digest())
            else:
                order = np.argsort(index.hashes[scored.indices], kind="stable")
                h = hashlib.sha256(hashlib.sha256(index.hashes[scored.indices[order]].tobytes()).digest())
            for name in RANKERS:
                s[name].flags.writeable = False
                h.update(np.asarray(s[name][order], dtype="<f8").tobytes())
            checksum = h.hexdigest()
            if i in check_positions:
                reversed_scores = index.score(q.text, scored.indices[::-1])
                for name in RANKERS:
                    if not np.array_equal(s[name], reversed_scores.scores[name][::-1]):
                        raise ValueError(f"Order-dependent scoring in {task.name} / {name}")
                replay.append({"qid":q.qid,"scores":checksum,"reversed_complete_pool":len(scored.indices)})
            # Gold access begins only after the score arrays are frozen and hashed.
            record, gram = _features(task, q, index, scored, id_order, local)
            record["blind_score_sha256"] = checksum
            _put(out, record)
            _put(pool_out, {"qid":q.qid,"doc_rows":scored.indices[local].tolist(),
                            "scores":{name: s[name][local].tolist() for name in RANKERS}})
            k = min(len(local), GRAM_SIZE)
            gram_rows[i,:k] = scored.indices[local[:k]]
            grams[i,:k,:k] = gram[:k,:k]
            if (i+1)%400 == 0:
                print(f"{task.name}: {i+1}/{len(task.queries)} queries", flush=True)
    np.savez_compressed(target/"geometry.npz", qids=[q.qid for q in task.queries],
                        doc_rows=gram_rows, gram=grams)
    return replay


def _root(task, work):
    if task.name != Path(task.name).name or task.name in (".",".."):
        raise ValueError("Unsafe task name")
    return Path(work)/"features"/task.name


def _verified(directory):
    manifest = read_json(directory/"manifest.json")
    if not manifest or manifest["signature"] != directory.name:
        raise ValueError("Incompatible task-feature manifest")
    for name, expected in manifest["files"].items():
        if name != Path(name).name or digest_file(directory/name) != expected:
            raise ValueError(f"Task feature checksum differs: {name}")
    return manifest


def build_features(task, work, *, language=None):
    """Build/replay this task only. The four-way common decision is a separate operation."""
    language = language or _language()
    root = _root(task, work)
    root.mkdir(parents=True, exist_ok=True)
    signature = _signature(task, language.identity)
    target = root/signature
    with FileLock(str(root/"build.lock")):
        if target.is_dir():
            try:
                manifest = _verified(target)
            except (OSError, ValueError, KeyError, TypeError):
                target.rename(root/f"invalid-{signature[:12]}-{uuid4().hex}")
        if not target.is_dir():
            estimate = max(64 << 20, 8 * sum(len(text) for text in task.doc_texts))
            if shutil.disk_usage(root).free < estimate:
                raise OSError(f"Insufficient scratch space for {task.name}, need {estimate} bytes")
            with TemporaryDirectory(dir=root, prefix=".building-") as tmp:
                staged = Path(tmp)/"package"
                staged.mkdir()
                replay = _build(task, language, staged)
                manifest = {"signature":signature, "task":task.name, "revision":task.revision,
                            "language":language.identity, "metric":task.metric, "queries":len(task.queries),
                            "documents":len(task.doc_texts), "rankers":list(RANKERS),
                            "local_pool":"BM25 top 100 of full corpus for retrieval, entire published list for reranking",
                            "geometry":"exact L TF-IDF cosine, first 32 in local pool ordered by NFC text SHA-256",
                            "sense_mix":{"synset":.25,"synset_strong":.5},
                            "permutation_checks":replay,
                            "features":{
                                "form":"binary cosine and corpus BM25 k1=1.2,b=.75, unit query terms",
                                "lemma":"clean unambiguous UD lemma, otherwise separate literal namespace",
                                "tfidf":"binary lemma cosine + max-shared-support g(n) times the deviation of "
                                        "UD TF-IDF cosine; unseen words have weight 1",
                                "synset":"extra cosine numerator only for different monosemous lemmas sharing "
                                         "an explicit RuWordNet synset, weighted by g(min supports); "
                                         "final score = TF-IDF + alpha*(1-TF-IDF)*clipped bonus",
                                "contrast":"positive minus rival means, SD, strongest rival and fractions of "
                                           "strictly harder/tied rivals, both overall and by judgement status",
                                "sensitivity":"RMS of pairwise margin changes on the fixed local pool "
                                              "and separate changes in the full neutral metric",
                                "empty":"Missing gold contrasts or too-small geometry are JSON null; observed zeros are numeric"
                            },
                            "tie_rule":"uniform expected within tied ranks; local cutoff by independent text hash",
                            "dimensions":"global document row = ordinal in the pinned Task.doc_ids",
                            "files":{p.name:digest_file(p) for p in sorted(staged.iterdir())}}
                atomic_json(staged/"manifest.json", manifest)
                staged.rename(target)
        atomic_json(root/"active.json", {"signature":signature, "manifest_sha256":digest_file(target/"manifest.json")})
    return manifest


def feature_directory(task, work):
    root = _root(task, work)
    pointer = read_json(root/"active.json")
    if not pointer:
        raise FileNotFoundError(f"Build task features first: {task.name}")
    signature = pointer["signature"]
    if len(signature) != 64 or any(c not in "0123456789abcdef" for c in signature):
        raise ValueError("Invalid task feature reference")
    target = root/signature
    if digest_file(target/"manifest.json") != pointer["manifest_sha256"]:
        raise ValueError("Changed task feature manifest")
    return target


def feature_manifest(task, work):
    manifest = _verified(feature_directory(task, work))
    if manifest["task"] != task.name or manifest["revision"] != task.revision:
        raise ValueError("Task and feature package differ")
    return manifest


def load_feature_rows(task, work):
    path = feature_directory(task, work)
    manifest = read_json(path/"manifest.json")
    p = path/"queries.jsonl.gz"
    if digest_file(p) != manifest["files"][p.name]:
        raise ValueError("Corrupted task features")
    with gzip.open(p, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]


def iter_geometry(task, work, query_ids):
    path = feature_directory(task, work)
    p = path/"geometry.npz"
    if digest_file(p) != read_json(path/"manifest.json")["files"][p.name]:
        raise ValueError("Corrupted task geometry")
    wanted = set(query_ids)
    with np.load(p, allow_pickle=False) as archive:
        qids, doc_rows, grams = (archive[k] for k in ("qids","doc_rows","gram"))
        for i, qid in enumerate(qids):
            if qid in wanted:
                n = int(np.count_nonzero(doc_rows[i] >= 0))
                yield str(qid), doc_rows[i,:n], grams[i,:n,:n]
