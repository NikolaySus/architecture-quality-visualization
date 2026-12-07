"""Sparse document bags and blind lexical rankers shared by all four tasks."""

from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
import unicodedata

import numpy as np

from research.language_resources.text import WORD_PATTERN


RANKERS = ("binary_form", "bm25", "binary_lemma", "tfidf", "synset", "synset_strong")


def tokens(text):
    return WORD_PATTERN.findall(unicodedata.normalize("NFC", text).casefold())


def attenuate(n):
    n = np.asarray(n, dtype="float64")
    return n*n / (n*n + 100.)


def text_hash(text):
    return hashlib.sha256(unicodedata.normalize("NFC", text).encode("utf8")).digest()


class Bags:
    """CSR by document for geometry, by term for full-corpus retrieval."""

    def __init__(self):
        self.vocabulary = {}
        self.term = array("I")
        self.tf = array("I")
        self.ptr = array("I", [0])

    def add(self, counts):
        for word, tf in counts.items():
            self.term.append(self.vocabulary.setdefault(word, len(self.vocabulary)))
            self.tf.append(tf)
        self.ptr.append(len(self.term))

    def finish(self):
        self.term = np.asarray(self.term, dtype="uint32")
        self.tf = np.asarray(self.tf, dtype="uint32")
        self.ptr = np.asarray(self.ptr, dtype="uint32")
        self.unique = np.diff(self.ptr)
        self.df = np.bincount(self.term, minlength=len(self.vocabulary))
        order = np.argsort(self.term, kind="stable")
        self.post_ptr = np.r_[0, np.cumsum(self.df)]
        rows = np.repeat(np.arange(len(self.unique), dtype="int32"), self.unique.astype(np.intp))
        self.post_doc = rows[order]
        self.post_tf = self.tf[order]
        self.length = np.bincount(rows, weights=self.tf, minlength=len(self.unique))
        self.bm_idf = np.log1p((len(self.unique) - self.df + .5) / (self.df + .5))

    def postings(self, term, candidates):
        start, end = self.post_ptr[term:term+2]
        doc = self.post_doc[start:end]
        tf = self.post_tf[start:end]
        if candidates is None:
            return doc, tf
        positions = np.searchsorted(doc, candidates)
        query_positions = np.flatnonzero(positions < len(doc))
        matched = query_positions[doc[positions[query_positions]] == candidates[query_positions]]
        return matched, tf[positions[matched]]

    def lengths(self, rows):
        return self.length if rows is None else self.length[rows]


def canonical_lemma(word, language):
    # Preserve literal overlap for unknown/ambiguous forms in a distinct namespace.
    return language.forms.get(word, "?" + word)


@dataclass
class QueryScores:
    scores: dict
    indices: np.ndarray
    lemma_coverage: float
    support: int
    senses: int
    synset_rows: int
    words: int
    matched_lemmas: dict


class Index:
    def __init__(self, documents, language):
        self.language = language
        self.forms, self.lemmas = Bags(), Bags()
        self.hashes = np.empty(len(documents), dtype="V32")
        for i, text in enumerate(documents):
            form = Counter(tokens(text))
            lem = Counter()
            for word, count in form.items():
                lem[canonical_lemma(word, language)] += count
            self.forms.add(form)
            self.lemmas.add(lem)
            self.hashes[i] = text_hash(text)
        self.forms.finish()
        self.lemmas.finish()
        self.rows = np.arange(len(documents), dtype="int32")
        self.avgdl = max(1., self.forms.length.mean())
        self.idf = np.asarray([language.idf.get(w, 1.) for w in self.lemmas.vocabulary])
        weights = self.lemmas.tf * self.idf[self.lemmas.term]
        # A cumulative sum difference loses precision for short rows late in a large corpus.
        self.norm = np.sqrt(np.bincount(
            np.repeat(self.rows, self.lemmas.unique.astype(np.intp)), weights=weights**2, minlength=len(self.rows)))
        self.doc_lemma_coverage = np.zeros(len(self.rows))
        known = np.array([not w.startswith("?") for w in self.lemmas.vocabulary])
        if len(known):
            self.doc_lemma_coverage = np.bincount(
                np.repeat(self.rows, self.lemmas.unique.astype(np.intp)),
                weights=self.lemmas.tf * known[self.lemmas.term], minlength=len(self.rows)) / np.maximum(1, self.forms.length)
        self.by_synset = defaultdict(list)
        for lemma, term in self.lemmas.vocabulary.items():
            path = language.senses.get(lemma)
            if path:
                self.by_synset[path[-1]].append((lemma, term))
        for alternatives in self.by_synset.values():
            alternatives.sort()

    def score(self, query_text, candidates=None, excluded=()):
        """Only the text, admissible rows and self-match exclusions enter this computation."""
        if candidates is not None:
            candidates = np.asarray(candidates, dtype="int32")
        rows = self.rows if candidates is None else candidates
        form = Counter(tokens(query_text))
        lem = Counter()
        for word, tf in form.items():
            lem[canonical_lemma(word, self.language)] += tf
        binary_form = np.zeros(len(rows))
        bm25 = np.zeros(len(rows))
        binary_lemma = np.zeros(len(rows))
        weighted = np.zeros(len(rows))
        support = np.zeros(len(rows), dtype="uint32")
        novelty = np.zeros(len(rows))
        qnorm = math.sqrt(sum((tf * self.language.idf.get(w, 1.))**2 for w, tf in lem.items())) or 1.
        lengths = self.forms.lengths(candidates)
        for w, qt in sorted(form.items()):
            term = self.forms.vocabulary.get(w)
            if term is None:
                continue
            match, tf = self.forms.postings(term, candidates)
            binary_form[match] += 1.
            bm25[match] += (self.forms.bm_idf[term] * tf * 2.2 /
                             (tf + 1.2*(.25 + .75*lengths[match]/self.avgdl)))
        if form:
            binary_form /= np.sqrt(np.maximum(1, self.forms.unique[rows].astype(float) * len(form)))
        matched_lemmas = {}
        for w, qt in sorted(lem.items()):
            term = self.lemmas.vocabulary.get(w)
            if term is None:
                continue
            match, tf = self.lemmas.postings(term, candidates)
            binary_lemma[match] += 1.
            weighted[match] += self.idf[term]**2 * qt * tf
            n = self.language.support.get(w, 0)
            support[match] = np.maximum(support[match], n)
            if not w.startswith("?"):
                matched_lemmas[w] = {"idf": self.idf[term], "support": n, "documents": len(match)}
        resolved = 0
        for w, qt in sorted(lem.items()):
            path = self.language.senses.get(w)
            if not path:
                continue
            resolved += 1
            for other, term in self.by_synset.get(path[-1], ()):
                if other in lem:
                    continue
                match, tf = self.lemmas.postings(term, candidates)
                evidence = min(self.language.support.get(w, 0), self.language.support.get(other, 0))
                novelty[match] += (qt * self.language.idf.get(w, 1.) * tf * self.idf[term] *
                                   float(attenuate(evidence)))
        binary_lemma /= np.sqrt(np.maximum(1, self.lemmas.unique[rows].astype(float)*len(lem)))
        denominator = np.maximum(1e-12, self.norm[rows] * qnorm)
        weighted /= denominator
        tfidf = binary_lemma + attenuate(support) * (weighted - binary_lemma)
        novelty = np.clip(novelty / denominator, 0., 1.)
        scores = dict(binary_form=binary_form, bm25=bm25, binary_lemma=binary_lemma, tfidf=tfidf,
                      synset=tfidf+.25*(1.-tfidf)*novelty, synset_strong=tfidf+.5*(1.-tfidf)*novelty)
        if len(excluded):
            keep = ~np.isin(rows, np.asarray(excluded))
            rows = rows[keep]
            scores = {name: value[keep] for name, value in scores.items()}
            novelty = novelty[keep]
        return QueryScores(scores, rows, sum(tf for w, tf in lem.items() if not w.startswith("?")) /
                           max(1, sum(lem.values())), max((self.language.support.get(w, 0) for w in lem), default=0),
                           resolved, int(np.count_nonzero(novelty)), sum(form.values()), matched_lemmas)

    def shortlist(self, scored, count):
        """Indices into scored.indices. Ties limited by canonical text SHA, never by source ID."""
        values = scored.scores["bm25"]
        if len(values) <= count:
            take = np.arange(len(values))
        else:
            threshold = np.partition(values, len(values) - count)[-count]
            better = np.flatnonzero(values > threshold)
            tied = np.flatnonzero(values == threshold)
            rank = np.argsort(self.hashes[scored.indices[tied]], kind="stable")
            take = np.r_[better, tied[rank[:count-len(better)]]]
        return take[np.argsort(self.hashes[scored.indices[take]], kind="stable")]

    def geometry(self, rows):
        """Exact cosine Gram of L-weighted document bags on the selected local pool."""
        ptr = self.lemmas.ptr
        chunks = [self.lemmas.term[ptr[r]:ptr[r+1]] for r in rows]
        if not chunks or not any(map(len, chunks)):
            return np.zeros((len(rows), len(rows)), dtype="float32")
        terms = np.concatenate(chunks)
        counts = np.concatenate([self.lemmas.tf[ptr[r]:ptr[r+1]] for r in rows])
        _, inverse = np.unique(terms, return_inverse=True)
        row = np.repeat(np.arange(len(rows)), [len(c) for c in chunks])
        # Work proportional to the local vocabulary, with no full corpus cosine matrix.
        mat = np.zeros((len(rows), int(inverse.max())+1), dtype="float32")
        mat[row, inverse] = counts * self.idf[terms] / np.maximum(1e-12, self.norm[rows][row])
        return np.clip(mat @ mat.T, 0., 1.)
