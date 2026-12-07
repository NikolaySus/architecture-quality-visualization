from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from research.language_resources.enrichment_frequency import (
    _bag_scores, _certify, _components, _expected_ap, _form_dictionary, _frequency_arrays,
    _selection_rows, _weight, _window_cells, _window_pair,
)


def test_binary_ties_use_expected_ap_and_absent_positive_is_unknown():
    scores=np.array([1.,0.,0.,0.])
    y=np.array([True,False,True,False])
    exhaustive=[]
    for suffix in permutations(y[1:]):
        rel=np.array([True,*suffix])
        exhaustive.append(np.mean(np.cumsum(rel)[rel]/np.arange(1,5)[rel]))
    assert _expected_ap(scores,y)==pytest.approx(np.mean(exhaustive))
    assert np.isnan(_expected_ap(scores,~np.ones(4,dtype=bool)))
    assert _weight(0)==0 and _weight(10)==.5


def test_frequency_view_counts_stable_vocabulary_and_separate_source_coverage(tmp_path):
    pack=dict(vocabulary=np.array(["а","б","в"]),graph=np.array("sample"),root=np.array([0,0,0,1,2]),
              root_nodes=np.array([3,4,5]),stratum=np.array([0,1,0]),strata=np.array(["ud:x","semontocor"]),
              form=np.array([0,0,1,0,2]),lemma=np.array([0,1,-1,0,2]),
              soc_secondary_root=np.array([True,False,False]),dedup=np.array([True,False,True]),
              document=np.array([0,1,0]),confirmed_document=np.array([True,False,True]),
              soc_document=np.array([2,2,0]),soc_confirmed_document=np.array([True,True,False]),
              document_keys=np.array(["D","r","S"]))
    _frequency_arrays(pack,tmp_path)
    with np.load(tmp_path/"frequencies.npz") as data:
        assert data["form_tf"][:,0].tolist()==[2,3,2]
        assert data["form_root_df"][:,0].tolist()==[1,2,1]
        assert data["form_support"][:,0].tolist()==[1,1,1]
        assert data["lemma_tf"][:,0].tolist()==[1,2,1]
    lm,ambiguity=_form_dictionary(pack)
    assert ambiguity==1 and lm.tolist()==[-1,-1,2]


def test_window_counts_distinguish_repeated_observations_and_missing_support():
    keys,c,n=_window_cells(np.array([2,2,2,1]),np.array([3,3,3,1]),np.array([8,8,9,10]),4)
    assert list(zip(keys.tolist(),c.tolist(),n.tolist()))==[(5,1,1),(11,3,2)]
    a=(np.array([1]),np.array([[.1,.3]]),np.array([10]))
    b=(np.array([2]),np.array([[.2,.4]]),np.array([20]))
    scores,n=_window_pair(a,b)
    assert n==0 and not np.any(scores)
    scores,n=_window_pair(a,a)
    assert n==10 and scores==pytest.approx([.01,.09])
    assert .45+.5*_weight(0)*(0-.45)==.45


def test_bm25_uses_fixed_external_document_length_in_single_candidate_scoring():
    q=Counter(["читать"])
    short=Counter(["читать"]);long=Counter(["читать"]+["ещё"]*8)
    prior={"читать":(100,2.)}
    short_bm=_bag_scores(q,[short],prior,avgdl=4)[2][0]
    long_bm=_bag_scores(q,[long],prior,avgdl=4)[2][0]
    assert short_bm>long_bm
    assert _bag_scores(q,[short,long],prior,avgdl=4)[2]==pytest.approx([short_bm,long_bm])
    sample=[("k","id",2,.1,.2,.3,.4,.5,.6,33)]
    assert _selection_rows(sample,4)[0][2]==33
    assert _selection_rows(sample,1)[0][2]==2


def test_russe_split_groups_do_not_share_lexemes():
    assert _components([("б","а",.6),("б","в",.5),("з","ж",.1)])==["а","а","ж"]


def test_inference_excludes_typo_only_ambiguous_and_disagreed_forms():
    words=np.array(["а","б","в","г"])
    clean={"а":"а","б":None,"в":"г"}
    result,report=_certify(words,np.arange(4),clean)
    assert result.tolist()==[0,-1,-1,-1]
    assert report["counts"]=={"verified":1,"ambiguous_in_clean_forms":1,
                              "conflicting_clean_lemma":1,"absent_from_clean_forms":1}
