"""Read-only language features from one verified graph generation."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from research.language_resources.enrichment import active_enrichment
from research.language_resources.enrichment_dependencies import _arrays
from research.language_resources.lexeme_profiles import _parts
from research.language_resources.queries import connect
from research.language_resources.storage import Workspace, digest_file


@dataclass
class Language:
    forms: dict
    idf: dict
    support: dict
    senses: dict
    identity: dict


def _senses(base, database):
    manifest, arrays = _arrays(base)
    vocab = manifest["dictionaries"]
    predicates = vocab["predicate"]
    kinds = arrays["node_kind"]
    sense, synset, lexeme = [vocab["node_kind"].index(k) for k in ("sense", "synset", "lexeme")]
    anchor, membership = [predicates.index(k) for k in ("lexical:lemma_match", "ruwordnet:sense_of")]
    sense_lex, sense_syn = defaultdict(set), defaultdict(set)
    for edges in _parts(arrays["edge_index"], arrays["edge_source"], vocab["edge_source"].index("ruwordnet")):
        for predicate, target, store in ((anchor, lexeme, sense_lex), (membership, synset, sense_syn)):
            mask = (edges[:, 1] == predicate) & (kinds[edges[:, 0]] == sense) & (kinds[edges[:, 2]] == target)
            for left, right in edges[mask][:, (0, 2)].tolist():
                store[right if predicate == anchor else left].add(left if predicate == anchor else right)
    ids = arrays["node_ids"]
    paths = {}
    for lex, senses in sense_lex.items():
        if len(senses) != 1:
            continue
        s = next(iter(senses))
        if len(sense_syn[s]) == 1:
            paths[ids[lex].tobytes().hex()] = (ids[s].tobytes().hex(),
                                                ids[next(iter(sense_syn[s]))].tobytes().hex())
    result = {}
    with connect(database) as db:
        for identifier, label in db.execute(
                "SELECT id,label FROM graph_entity INDEXED BY graph_filter WHERE source IS NULL AND kind='lexeme'"):
            if identifier in paths:
                result[label] = (identifier, *paths[identifier])
    return result


@lru_cache(maxsize=1)
def read_language(generation_id, release, home=None):
    workspace = Workspace(home)
    generation = workspace.generation()
    if generation["id"] != generation_id:
        raise ValueError("Language graph generation changed")
    entry = active_enrichment(workspace, generation)[1]
    directory = entry["directory"]
    if directory.parent.name != release:
        raise ValueError("Published language channel changed")
    path = directory / "scoring-vocabulary.npz"
    fingerprint = digest_file(path)
    if fingerprint != entry["files"][path.name]["sha256"]:
        raise ValueError("Published lexical vocabulary failed checksum")
    with np.load(path, allow_pickle=False) as data:
        labels = data["vocabulary"].tolist()
        if data["graph"].item() != generation["fingerprints"]["graph"]:
            raise ValueError("Lexical scores belong to another graph")
        valid = data["unique_lemma"]
        forms = {labels[i]: labels[int(valid[i])] for i in np.flatnonzero(valid >= 0)}
        weight = data["lemma_idf"]
        counts = data["lemma_support"]
        idf = {labels[i]: float(weight[i]) for i in np.flatnonzero(counts)}
        support = {labels[i]: int(counts[i]) for i in np.flatnonzero(counts)}
    base = workspace.root / "tensor" / generation_id
    senses = _senses(base, workspace.database(generation))
    identity = {"generation": generation_id, "release": release, "graph": generation["fingerprints"]["graph"],
                "lexical_sha256": fingerprint, "topology_sha256": digest_file(base / "manifest.json"),
                "path": ["lexical:lemma_match (inverse)", "ruwordnet:sense_of",
                         "ruwordnet:sense_of (inverse)", "lexical:lemma_match"],
                "sense_resolution": "one published Russian sense per lemma and one synset per sense"}
    return Language(forms, idf, support, senses, identity)
