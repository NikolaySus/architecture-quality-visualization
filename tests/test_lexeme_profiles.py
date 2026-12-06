import numpy as np

from research.language_resources.lexeme_profiles import _compare, _memberships, _profile_counts


def test_directed_anchors_ignore_conflicts_and_hold_out_wordnet():
    vocab = {"node_kind": ["lexeme", "sense", "synset", "token"],
             "edge_source": ["ruwordnet", "ud"],
             "predicate": ["lexical:lemma_match", "ruwordnet:sense_of", "ud:nsubj", "ud:obj"]}
    kinds = np.array([0, 0, 0, 1, 1, 2, 3, 3, 3])
    edges = np.array([(6, 0, 0), (6, 0, 0), (7, 0, 1), (8, 0, 1), (8, 0, 2),
                      (6, 2, 7), (6, 3, 8), (3, 0, 0), (3, 1, 5), (4, 0, 1), (4, 1, 5)])
    sources = np.array([1] * 7 + [0] * 4)
    lexemes, predicates, counts, stats = _profile_counts(edges, sources, kinds, vocab)
    assert predicates == ["ud:nsubj", "ud:obj"]
    assert counts.tolist() == [[1, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 0]]
    assert stats["anchored_endpoints"] == 3 and stats["dependency_endpoints"] == 4
    assert stats["tokens_with_conflicting_anchors"] == 1
    assert _memberships(edges, sources, kinds, vocab, lexemes) == {5: {0, 1}}


def test_synset_probe_uses_covered_words_and_frequency_matched_controls():
    counts = np.array([[7, 3], [7, 3], [10, 0], [1, 0]], dtype="uint32")
    result = _compare(counts, {9: {0, 1, 3}, 10: {2}})
    assert result["eligible_shared_synset_pairs"] == result["controls"] == 1
    assert result["directed"]["wins"] == 1
    assert result["direction_pooled"]["ties"] == 1
