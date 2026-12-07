"""Scoped, sourced event/participant facts and masked, document-held-out role retrieval."""

from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np

from . import enrichment_dependencies as dep
from .enrichment_role_spans import role_spans
from .correspondences import correspondence_coordinates
from .queries import connect
from .storage import MODULE, atomic_json
from .text import WORD_PATTERN
from .text_projection import SOC_ID


SCOPES = ["semontocor_text", "amr_text", "framebank_construction_schema", "framebank_example_annotation"]
ARC_HINTS = {"ud:nsubj":"core:agent", "ud:iobj":"core:beneficiary", "ud:obl:tmod":"core:time",
             "ud:nmod:tmod":"core:time", "ud:advcl:cond":"core:condition", "ud:obl:agent":"core:agent"}


def _extract(arrays,vocab,role_names,negative_literal):
    edges,src,kinds=(arrays[n] for n in ("edge_index","edge_source","node_kind"))
    preds=vocab["predicate"]; kind=vocab["node_kind"]
    by_rel={p:i for i,p in enumerate(preds)}
    common=set(role_names); want=lambda names: np.array([p in names for p in preds],dtype=bool)
    role_select={
        "semontocor":want(common),
        "amr":want(common|{p for p in preds if re.fullmatch(r"amr:ARG[0-9]+",p)}),
        "framebank":want(common|{p for p in preds if p.startswith("role:framebank_")}),
    }
    ids={s:vocab["edge_source"].index(s) for s in role_select if s in vocab["edge_source"]}
    core_owners=np.full(len(kinds),-1,dtype=np.int32)
    owner_edges=[(ids[s],by_rel[s+":contains"]) for s in ("amr","semontocor") if s in ids and s+":contains" in by_rel]
    polarity=[]; frames=[]; facts=[]; unselected_soc=0
    for start in range(0,len(edges),250000):
        part=edges[start:start+250000]; sources=src[start:start+len(part)]
        for source_code,pred in owner_edges:
            selected=part[(sources==source_code)&(part[:,1]==pred)]
            core_owners[selected[:,2]]=selected[:,0]
        for s,sc in ids.items():
            relevant=(sources==sc)&role_select[s][part[:,1]]
            if s=="semontocor":
                semantic=kind.index("semantic_node") if "semantic_node" in kind else -1
                unselected_soc+=int(np.sum((sources==sc)&(kinds[part[:,0]]==semantic)&(kinds[part[:,2]]==semantic)&~relevant))
            if s=="framebank":
                elem=kind.index("construction_element") if "construction_element" in kind else -1
                for owner,scope in (("construction",2),("example",3)):
                    if owner not in kind: continue
                    pos=np.flatnonzero(relevant&(kinds[part[:,0]]==kind.index(owner))&(kinds[part[:,2]]==elem))
                    if len(pos): facts.append(np.column_stack((part[pos],start+pos,np.full(len(pos),scope))))
                if "construction" in kind and "lexeme" in kind and "lexical:lemma_match" in by_rel:
                    anchor=part[(sources==sc)&(part[:,1]==by_rel["lexical:lemma_match"])&
                                (kinds[part[:,0]]==kind.index("construction"))&(kinds[part[:,2]]==kind.index("lexeme"))]
                    if len(anchor): frames.append(anchor[:,(0,2)])
            else:
                pos=np.flatnonzero(relevant)
                if len(pos): facts.append(np.column_stack((part[pos],start+pos,np.full(len(pos),int(s=="amr")))))
        if negative_literal is not None and "amr" in ids and "amr:polarity" in by_rel:
            pos=np.flatnonzero((sources==ids["amr"])&(part[:,1]==by_rel["amr:polarity"])&negative_literal[part[:,2]])
            polarity.extend(zip(part[pos,0].tolist(),(start+pos).tolist()))
    facts=np.concatenate(facts).astype("<u4") if facts else np.empty((0,5),dtype="<u4")
    facts=facts[np.argsort(facts[:,3])]
    owners=np.where(facts[:,4]<2,core_owners[facts[:,0]],facts[:,0]).astype("<i8")
    if np.any(owners<0): raise ValueError("Role assertions missing their graph context")
    return facts,owners,np.unique(np.concatenate(frames),axis=0) if frames else np.empty((0,2),dtype="<u4"),polarity,unselected_soc


def _ud_inputs(arrays,vocab,base,soc_roots,equivalent):
    """Features depend on UD only. Gold role names/participants never enter this function."""
    owners=np.full(len(arrays["node_ids"]),-1,dtype=np.int32)
    order=base.with_name(base.name+"-text")
    roots,ptr,tokens=(np.load(order/(name+".npy"),mmap_mode="r") for name in ("roots","indptr","tokens"))
    owners[tokens]=np.repeat(roots,np.diff(ptr).astype(np.intp))
    required=np.zeros(len(owners),dtype=bool)
    for root in soc_roots: required[equivalent.get(root,root)]=True
    token_ok=(owners>=0)&required[owners]
    edges,src,kinds=(arrays[n] for n in ("edge_index","edge_source","node_kind"))
    pred,kind=vocab["predicate"],vocab["node_kind"]
    if not {"token","lexeme"}.issubset(kind) or "ud" not in vocab["edge_source"] or "lexical:lemma_match" not in pred:
        return {},{}
    labels=np.full(len(owners),-1,dtype=np.int32)
    conflicts=set()
    basic=np.array([p.startswith("ud:") and p!="ud:root" for p in pred])
    token,lexeme=kind.index("token"),kind.index("lexeme")
    kept=[]
    for part in dep.profiles._parts(edges,src,vocab["edge_source"].index("ud")):
        part=part[token_ok[part[:,0]]]
        anchors=part[(part[:,1]==pred.index("lexical:lemma_match"))&(kinds[part[:,2]]==lexeme)]
        for s,_,o in anchors:
            if labels[s]>=0 and labels[s]!=o: conflicts.add(s)
            labels[s]=o
        arc=part[basic[part[:,1]]&(kinds[part[:,2]]==token)&(owners[part[:,0]]==owners[part[:,2]])]
        if len(arc): kept.append(arc)
    if conflicts: labels[list(conflicts)]=-1
    hints,heads=defaultdict(Counter),defaultdict(set)
    for s,p,_ in np.concatenate(kept) if kept else ():
        root=int(owners[s]); p=pred[p]
        if p in ARC_HINTS: hints[root][ARC_HINTS[p]]+=1
        if labels[s]>=0 and p in ("ud:obj","ud:nsubj","ud:nsubj:pass","ud:ccomp","ud:xcomp","ud:iobj"):
            heads[root].add(int(labels[s]))
    return hints,heads


def _profiles(facts,frame_pairs,role_codes):
    # Each construction contributes once per distinct role and lexeme; examples never train schema priors.
    by_owner=defaultdict(set)
    role_index={p:i for i,p in enumerate(role_codes)}
    for s,p,_,_,scope in facts:
        if scope==2 and p in role_index: by_owner[int(s)].add(role_index[p])
    keys=sorted({int(x) for _,x in frame_pairs})
    lookup={x:i for i,x in enumerate(keys)}
    count=np.zeros((len(keys),len(role_codes)),dtype="<u4")
    prior=np.zeros(len(role_codes),dtype="<u4")
    for roles in by_owner.values(): prior[list(roles)]+=1
    for frame,lex in frame_pairs:
        if int(frame) in by_owner: count[lookup[int(lex)],list(by_owner[int(frame)])]+=1
    return np.asarray(keys,dtype="<u4"),count,prior


def _scores(heads,hints,keys,count,prior,roles):
    # Uniform smoothing fixes ties for all-zero priors. Include predicative UD signals, never test roles.
    baseline=(prior+1.)/(prior.sum()+len(roles))
    baseline=baseline.copy()
    for i,p in enumerate(roles):
        if hints.get(p,0): baseline[i]+=.45
    baseline/=baseline.sum()
    indices=[i for h in heads if (i:=int(keys.searchsorted(h)))<len(keys) and keys[i]==h]
    if not indices:
        return baseline,np.zeros(len(roles)),0
    # An uncertain head list may refer to overlapping schemata. Per-role maximum avoids counting a schema twice.
    evidence=count[indices].max(axis=0)
    if not evidence.any(): return baseline,np.zeros(len(roles)),0
    posterior=evidence/evidence.sum()
    deviation=dep.weight(evidence)*(posterior-baseline)
    return baseline,deviation,int(evidence.max())


def _document_bootstrap(values):
    if not len(values): return None
    values=np.asarray(values,dtype=float)
    rng=np.random.default_rng(440044)
    means=[]
    for _ in range(32):
        means.extend(values[rng.integers(len(values),size=(256,len(values)))].mean(axis=1))
    lo,hi=np.quantile(means,[.025,.975])
    return {"samples":8192,"seed":440044,"documents":len(values),"mean":float(values.mean()),
            "ci":[float(lo),float(hi)],"method":"descriptive paired document percentile bootstrap"}


def _evaluate(gold,documents,equivalent,hints,heads,keys,count,prior,roles):
    trials={0.:defaultdict(list),.5:defaultdict(list),1.:defaultdict(list)}
    support=defaultdict(list)
    masked=Counter()
    strict=defaultdict(list)
    strict_coverage=Counter()
    for root,labels in sorted(gold.items()):
        target=equivalent.get(root,root)
        if root not in documents or target not in heads and target not in hints:
            masked["no_document_or_UD_features"]+=1
            continue
        raw,deviation,n=_scores(heads.get(target,()),hints.get(target,{}),keys,count,prior,roles)
        doc=documents[root]
        support[doc].append(n)
        masked["eligible_sentences"]+=1
        masked["observed_sentence_role_pairs"]+=len(labels)
        for lam,storage in trials.items():
            ranked=np.argsort(-(raw+lam*deviation),kind="stable")[:3]
            storage[doc].append(sum(roles[i] in labels for i in ranked)/len(labels))
        if not dep.control_group(doc):
            # Check distinct supported head lemmas using only source-side features.
            supported_heads=[x for x in heads.get(target,()) if (i:=int(keys.searchsorted(x)))<len(keys)
                             and keys[i]==x and count[i].any()]
            strict_coverage["dev_sentences"]+=1
            if len(supported_heads)==1: strict_coverage["one_frame_head"]+=1
            strict[doc].append(len(supported_heads)==1)
    groups=sorted(trials[0.])
    if not groups:
        return {"decision":"inconclusive","noninferior":False,"scope":"all","metrics":{"eligible_documents":0},
                "evaluation_coverage":dict(masked)}
    hold=np.array([dep.control_group(g) for g in groups],dtype=bool)
    avg={lam:np.array([np.mean(by_doc[d]) for d in groups]) for lam,by_doc in trials.items()}
    groups=np.asarray(groups)
    baseline=avg[0.]
    dev={str(lam):dep.paired((avg[lam]-baseline)[~hold],groups[~hold]) for lam in (.5,1.)}
    mix=max((.5,1.),key=lambda lam: dev[str(lam)]["gain"] if dev[str(lam)]["gain"] is not None else -2)
    delta=avg[mix]-baseline
    # Predeclared support of a document is the maximum number of distinct supporting schemata in any sentence.
    bands=np.digitize([max(support[x]) for x in groups],[1,3,10,30])
    local={b:dep.paired(delta[(~hold)&(bands==i)],groups[(~hold)&(bands==i)],6) for i,b in enumerate(dep.BINS)}
    scope="all"
    if dev[str(mix)]["ci"][0]<=0:
        eligible=[(s["ci"][0],b) for b,s in local.items() if s["ci"][0]>0]
        if eligible: scope=max(eligible)[1]
    enable=np.ones(len(hold),dtype=bool) if scope=="all" else bands==dep.BINS.index(scope)
    chosen=dep.paired(delta[hold&enable],groups[hold&enable],6)
    overall=dep.paired((delta*enable)[hold],groups[hold])
    strict_delta=np.array([np.mean(np.where(strict[d],np.asarray(trials[mix][d])-trials[0.][d],0.))
                           for d in groups[~hold]])
    return {"decision":"accept" if chosen["ci"][0]>0 and overall["ci"][0]>=-.01 else "inconclusive",
            "scope":scope,"noninferior":overall["ci"][0]>=-.01,"evaluation_coverage":dict(masked),
            "metrics":{"primary":"document-macro mean sentence Recall@3 on observed common roles",
                       "eligible_documents":len(groups),"dev":{"trials":dev,"chosen_mix":mix,"support":local},
                       "dev_only_single_frame_head":{"coverage":dict(strict_coverage),
                              "comparison_to_baseline":dep.paired(strict_delta,groups[~hold]),
                              "gain_over_initial":dep.paired(strict_delta-delta[~hold],groups[~hold]),
                              "disposition":"exploratory; requires fresh independent documents before promotion"},
                       "test":{"eligible_documents":int(hold.sum()),"baseline":float(baseline[hold].mean()) if hold.any() else None,
                               "combined":float((baseline+delta*enable)[hold].mean()) if hold.any() else None,
                               "overall":overall,"chosen_scope_adjusted":chosen,
                               "document_bootstrap_95":_document_bootstrap((delta*enable)[hold]),
                               "support":{b:dep.paired(delta[hold&(bands==i)],groups[hold&(bands==i)],6)
                                          for i,b in enumerate(dep.BINS)}}}}


def build_roles(workspace,generation,directory):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    base=workspace.root/"tensor"/generation["id"]
    manifest,arrays=dep._arrays(base)
    if manifest["generation"]["fingerprint"]!=generation["fingerprints"]["graph"]:
        raise ValueError("Role topology generation mismatch")
    vocab=manifest["dictionaries"]; preds=vocab["predicate"]
    if not {"ud","semontocor","framebank"}.issubset(vocab["edge_source"]) or not (base.with_name(base.name+"-text")/"tokens.npy").is_file():
        return {"stage":4,"decision":"inconclusive","status":"unavailable","scope":"all","noninferior":False,
                "reason":"role comparison requires aligned UD, SemOntoCor and FrameBank with text order",
                "metrics":{},"coverage":{},"artifacts":[]}
    mapping=json.loads((MODULE/"semantic_normalization.json").read_text(encoding="utf-8"))
    roles=sorted({"core:"+p for p in mapping["core_roles"].values()}|{"core:condition"})
    codes=[preds.index(p) if p in preds else -1 for p in roles]
    ids=arrays["node_ids"];database=workspace.database(generation)
    negative=np.zeros(len(ids),dtype=bool);documents={}
    with connect(database) as db:
        neg=db.execute("SELECT id FROM graph_entity INDEXED BY graph_filter WHERE source='amr' AND kind='literal' AND label='-'")
        for row in neg:
            key=np.void(bytes.fromhex(row[0])); i=int(ids.searchsorted(key))
            if i>=len(ids) or ids[i]!=key: raise ValueError("Missing polarity literal")
            negative[i]=True
        for key,local in db.execute("""SELECT u.active_id,e.local_id FROM entity e INDEXED BY entity_filter
                             CROSS JOIN text_unit u ON u.unit_id=e.id
                             WHERE e.source='semontocor' AND e.kind='sentence' AND u.status='root'"""):
            m=SOC_ID.fullmatch(local)
            if key and m: documents[int(ids.searchsorted(np.void(bytes.fromhex(key))))]=m[1]
    facts,owners,frame_pairs,polarity,excluded=_extract(arrays,vocab,roles,negative)
    keys,count,prior=_profiles(facts,frame_pairs,codes)
    gold=defaultdict(set)
    for i in np.flatnonzero(facts[:,4]==0): gold[int(owners[i])].add(preds[facts[i,1]])
    supplementary=correspondence_coordinates(database)
    equivalent={int(s):int(o) for s,p,o in supplementary["edge_index"]
                if supplementary["predicates"][int(p)]=="alignment:same_sentence_occurrence"}
    hints,heads=_ud_inputs(arrays,vocab,base,gold,equivalent)
    ev=_evaluate(gold,documents,equivalent,hints,heads,keys,count,prior,roles)
    spans,witnesses,span_report=role_spans(database,ids,vocab,facts,owners,mapping["amr"])
    np.savez_compressed(directory/"role-events.npz",facts=facts,context=owners,scopes=np.array(SCOPES),
                        negative_polarity=np.asarray(polarity,dtype="<u4").reshape(-1,2),**spans)
    atomic_json(directory/"span-evidence.json",witnesses)
    np.savez_compressed(directory/"frame-role-priors.npz",lexeme_ids=ids[keys],count=count,prior=prior,roles=np.array(roles))
    report={"stage":4,"generation":generation["id"],"status":"ok" if len(facts) else "unavailable",**ev,
            "artifacts":["role-events.npz","frame-role-priors.npz","span-evidence.json"],"text_grounding":span_report,
            "coverage":{"scope_counts":{s:int(np.sum(facts[:,4]==i)) for i,s in enumerate(SCOPES)},
                        "negative_polarity_facts":len(polarity),"gold_sentences_any_common_role":len(gold),
                        "other_soc_semantic_relations_outside_candidate_set":excluded,"frame_lexemes":len(keys),
                        "frame_lexemes_with_observed_shared_role":int(np.any(count,axis=1).sum())},
            "columns":["event_or_schema_or_example","role","participant_or_slot","base_edge_row","scope"],
            "support":"Distinct FrameBank construction IDs are a schema-level fallback, not occurrences in independent text documents.",
            "observation":"Only published positive roles score recall. No unannotated participant or missing polarity is a negative. "
                          "Exact participant anchoring is unavailable in SemOntoCor: the masked target is a set per sentence. "
                          "Gold role IDs and participant nodes are excluded from predictor inputs."}
    if ev["scope"]!="all": report["accepted_support"]=[dep.BIN_RANGES[dep.BINS.index(ev["scope"])]]
    atomic_json(directory/"build-result.json",report)
    return report


def score_probes(workspace,generation,directory,triplets,with_support=False):
    """Role profiles of attested frame lexemes; no invented event grounding for external sentences."""
    directory=Path(directory)
    report=json.loads((directory/"build-result.json").read_text(encoding="utf-8"))
    if report["status"]!="ok": return {t["id"]:dep.probe_answer(None,0,with_support) for t in triplets}
    forms=dep.probe_forms(workspace,generation,triplets)
    mix=report["metrics"].get("dev",{}).get("chosen_mix",.5)
    with np.load(directory/"frame-role-priors.npz") as data:
        ids,count,prior=(data[k] for k in ("lexeme_ids","count","prior"))
        cache={}
        def vector(text):
            if text not in cache:
                lemmas=[forms.get(dep.lexical_key(form)) for form in WORD_PATTERN.findall(text)]
                indices={i for lemma in lemmas if lemma and (i:=dep._point(ids,lemma))>=0}
                if indices:
                    n=count[list(indices)].max(axis=0)
                    if n.any():
                        back=(prior+1.)/(prior.sum()+len(prior))
                        projection=back+mix*dep.weight(n)*(n/n.sum()-back)
                        cache[text]=(projection/np.linalg.norm(projection),int(n.max()))
            return cache.get(text)
        results={}
        for t in triplets:
            a,b,c=(vector(t[k]) for k in ("anchor","positive","negative"))
            n=0 if any(x is None for x in (a,b,c)) else min(a[1],b[1],c[1])
            # Terminal shrinkage follows vector normalization; even an almost-zero vector cannot amplify low support.
            margin=(float(dep.weight(n)*(np.dot(a[0],b[0])-np.dot(a[0],c[0])))
                    if n and dep.in_scope(max(a[1],b[1],c[1]),report) else None)
            results[t["id"]]=dep.probe_answer(margin,n,with_support)
        return results
