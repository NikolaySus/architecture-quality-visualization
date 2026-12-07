"""Independent controls for directed lexicalized contexts and masked role retrieval."""

import numpy as np
import pytest

from research.language_resources import enrichment_dependencies as deps
from research.language_resources import enrichment_roles as roles
from research.language_resources.enrichment_role_spans import amr_witnesses


def test_feature_support_is_distinct_docs_and_preserves_arc_direction_and_occurrences():
    # Two occurrences from the same document plus the same published dependency in a second document.
    events=np.array([[1,2,3,10,19],[1,2,3,10,27],[1,2,3,11,98],[3,2,1,10,70]],dtype="<u4")
    ptr,feature,count,support=deps._features(events,np.array([1,3]),10)
    assert list(ptr)==[0,2,4]
    assert list(zip(feature[:2],count[:2],support[:2]))==[(43,3,2),(53,1,1)]
    assert list(zip(feature[2:],count[2:],support[2:]))==[(41,1,1),(51,3,2)]


def test_confidence_is_applied_to_each_shared_cell_and_to_final_pair():
    ptr=np.array([0,2,4]); feature=np.array([2,3,2,3])
    norm=np.full(4,2**-.5); support=np.array([1,150,1,200])
    value,n=deps._known_pair_score(0,1,ptr,feature,norm,support)
    assert n==150
    assert deps.weight(n)*value==pytest.approx((deps.weight(1)+deps.weight(150))/2)
    assert deps.weight(0)==0 and deps.weight(10)==.5


def test_old_control_formation_excludes_synset_overlap_and_keeps_group_split_stable():
    counts=np.tile(np.array([13,10]),(12,1))
    shared={i:{i,i+1} for i in range(0,12,2)}
    desc,triplets=deps.profiles._control_triplets(counts,shared)
    assert desc["controls"]==6 and all(a//2==b//2!=c//2 for a,b,c in triplets)
    assert deps.profiles._compare(counts,shared)["directed"]["win_rate_half_ties"]==.5
    assert deps.control_group("lemma 5")==deps.control_group("lemma 5")


def test_frame_support_counts_independent_schemata_not_repeated_slots_or_examples():
    facts=np.array([[100,2,40,0,2],[100,2,41,1,2],[101,2,45,2,2],[101,3,42,3,3]],dtype="<u4")
    keys,counts,prior=roles._profiles(facts,np.array([[100,55],[101,55],[101,80]]),[2,3])
    assert list(keys)==[55,80]
    assert counts.tolist()==[[2,0],[1,0]]
    assert prior.tolist()==[2,0]
    base,delta,n=roles._scores([55],{},keys,counts,prior,["core:agent","core:time"])
    assert n==2 and delta[0]==pytest.approx(deps.weight(2)*(1-base[0]))
    assert delta[1]==0


def test_role_polarity_requires_published_minus_at_exact_semantic_node():
    vocab={"node_kind":["sentence","semantic_node","literal"],
           "predicate":["amr:contains","amr:polarity","amr:ARG0"],
           "edge_source":["amr"]}
    arrays={"edge_index":np.array([[0,0,1],[0,0,2],[1,1,3],[2,1,4],[1,2,2]],dtype="<u4"),
            "edge_source":np.zeros(5,dtype="<u4"),"node_kind":np.array([0,1,1,2,1])}
    facts,owner,_,negative,_=roles._extract(arrays,vocab,[],np.array([False,False,False,True,False]))
    assert list(negative)==[(1,2)] and list(owner)==[0]
    assert facts.tolist()==[[1,2,2,4,1]]


def test_recall_control_observability_and_document_macro_denominators():
    docs=dict(enumerate("doc-"+str(i) for i in range(84)))
    gold={i:{"core:agent"} for i in range(84)}
    hints={i:{"core:agent":1} for i in range(72)}
    report=roles._evaluate(gold,docs,{},hints,{},np.array([],dtype=int),
                           np.zeros((0,2)),np.array([3,1]),["core:agent","core:time"])
    assert report["metrics"]["eligible_documents"]==72
    assert report["evaluation_coverage"]=={"no_document_or_UD_features":12,"eligible_sentences":72,
                                          "observed_sentence_role_pairs":72}
    assert report["metrics"]["test"]["combined"]==1.
    assert report["decision"]=="inconclusive"


def test_grounded_amr_names_do_not_imply_event_or_role_intervals():
    amr='(v / visit-01 :ARG1 (p / person :name (n / name :op1 "Анна")))'
    _,grounded,rolespan=amr_witnesses("Приехала Анна","Приехала [person : Анна]",amr)
    assert list(grounded)==["p"] and grounded["p"][0]["span"]==[9,13]
    assert not rolespan and grounded["p"][0]["basis"]=="unique_annot_utt_slot_and_name_ops"
    _,grounded,_=amr_witnesses("Анна Анна","[person : Анна] [person : Анна]",amr)
    assert not grounded
    tagged='(v / visit-01~e.0 :ARG1~e.0 (p / person~e.1))'
    _,nodes,markers=amr_witnesses("Приехала Анна","",tagged,["Приехала","Анна"])
    assert nodes["p"][0]["span"]==[9,13] and list(markers.values())[0]["span"]==[0,8]
    _,nodes,markers=amr_witnesses("Приехала Анна","",tagged,None)
    assert not nodes and not markers


def test_low_support_attested_role_remains_bounded_after_normalization(tmp_path,monkeypatch):
    import json
    import types
    from research.language_resources.warehouse import stable_id
    from research.language_resources.enrichment_dependencies import probe_answer
    names=["кот","пёс","кит"]
    labels=sorted(names,key=lambda x:stable_id(None,"lexicon:ru","lexeme",x))
    ids=np.frombuffer(b"".join(bytes.fromhex(stable_id(None,"lexicon:ru","lexeme",x)) for x in labels),dtype="V32")
    np.savez(tmp_path/"frame-role-priors.npz",lexeme_ids=ids,count=np.eye(3,dtype="<u4"),prior=np.ones(3),roles=np.array(names))
    (tmp_path/"build-result.json").write_text(json.dumps({"status":"ok","metrics":{"dev":{"chosen_mix":1.}}}))
    monkeypatch.setattr(deps,"probe_forms",lambda *a:{x:x for x in names})
    probes=[{"id":"q","anchor":"пёс","positive":"пёс","negative":"кот"},
            {"id":"missing","anchor":"кит","positive":"пёс","negative":"бульдог"}]
    scores=roles.score_probes(types.SimpleNamespace(),{},tmp_path,probes,with_support=True)
    assert 0<scores["q"]["margin"]<=deps.weight(1) and scores["q"]["support"]==1
    assert scores["missing"]==probe_answer(None,0,True)
