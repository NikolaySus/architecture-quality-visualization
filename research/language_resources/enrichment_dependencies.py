"""Lexicalized basic UD arcs, independently attested documents and held-out lexical controls."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np

from . import lexeme_profiles as profiles
from .queries import connect
from .storage import atomic_json
from .warehouse import stable_id, lexical_key
from .text import WORD_PATTERN


BINS = ("0", "1-2", "3-9", "10-29", "30+")
BIN_RANGES = [[0,0],[1,2],[3,9],[10,29],[30,None]]
GEN = "8d60b424e6dc42c695ecce0e6d8bc88a"


def weight(n):
    n = np.asarray(n, dtype=float)
    return n*n / (n*n + 100)


def control_group(group):
    return int.from_bytes(sha256(("linguistic-control-v1:" + str(group)).encode()).digest()[:4], "big") % 3 == 0


def paired(delta, groups, comparisons=1):
    """Cluster-robust interval for the paired mean; conservative output for small samples."""
    delta, groups = np.asarray(delta, dtype=float), np.asarray(groups)
    if not len(delta):
        return {"items": 0, "groups": 0, "gain": None, "ci": [-1., 1.]}
    keys, inverse = np.unique(groups, return_inverse=True)
    m = len(keys)
    mean = float(delta.mean())
    interval = [-1., 1.]
    if m >= 20:
        influence = np.bincount(inverse, weights=delta-mean, minlength=m)
        se = float(np.sqrt(np.sum(influence**2) * m/(m-1)) / len(delta))
        width = NormalDist().inv_cdf(1-.025/comparisons) * se
        interval = [max(-1.,mean-width), min(1.,mean+width)]
    return {"items": len(delta), "groups": m, "gain": mean, "ci": interval}


def _arrays(base):
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf-8"))
    return manifest, {name: np.load(base / (name+".npy"), mmap_mode="r") for name in
                      ("node_ids","node_kind","edge_index","edge_source")}


def _point(ids, text):
    raw = np.void(bytes.fromhex(stable_id(None,"lexicon:ru","lexeme",lexical_key(text))))
    i = int(ids.searchsorted(raw))
    return i if i<len(ids) and ids[i]==raw else -1


def probe_forms(workspace,generation,triplets):
    wanted={lexical_key(w) for t in triplets for field in ("anchor","positive","negative")
            for w in WORD_PATTERN.findall(t[field])}
    chosen=defaultdict(set)
    snapshot_id=generation["inputs"]["snapshots"].get("ud")
    if snapshot_id:
        path,_=workspace.snapshot("ud",snapshot_id)
        for file in sorted((path/"payload").rglob("ru_*-ud-*.conllu")):
            if "not-to-release" in file.parts: continue
            with file.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    fields=line.rstrip("\n").split("\t")
                    if len(fields)!=10 or not fields[0].isdigit(): continue
                    form=lexical_key(fields[1])
                    if form in wanted and fields[2] not in ("","_") and "Typo=Yes" not in fields[5].split("|"):
                        chosen[form].add(lexical_key(fields[2]))
    return {form:(next(iter(values)) if len(values)==1 else None) for form,values in chosen.items()}


def in_scope(support,report):
    spans=report.get("accepted_support")
    return spans is None or any(lo<=support and (hi is None or support<=hi) for lo,hi in spans)


def probe_answer(margin,support,with_support):
    if margin is None or support<=0:
        margin,support=None,0
    return {"margin":margin,"support":int(support)} if with_support else margin


def _document_codes(database, node_ids, token_order):
    by_root = np.full(len(node_ids), -1, dtype=np.int32)
    docs = {}
    with connect(database) as db:
        cursor = db.execute("""
           SELECT u.active_id,u.document,e.namespace,json_extract(e.attributes,'$.source_file')
           FROM entity e INDEXED BY entity_filter CROSS JOIN text_unit u ON u.unit_id=e.id
           WHERE e.source='ud' AND e.kind='sentence' AND u.status='root' ORDER BY e.id""")
        while batch := cursor.fetchmany(8192):
            roots = np.frombuffer(b"".join(bytes.fromhex(r[0]) for r in batch),dtype="V32")
            pos = node_ids.searchsorted(roots)
            if np.any(pos >= len(node_ids)) or not np.array_equal(node_ids[pos], roots):
                raise ValueError("Missing UD root")
            for i, (root, document, ns, _) in zip(pos,batch):
                unit = ("document", ns, document) if document else ("sentence", ns, root)
                by_root[i] = docs.setdefault(unit,len(docs))
    owners = np.load(token_order/"roots.npy",mmap_mode="r")
    ptr = np.load(token_order/"indptr.npy",mmap_mode="r")
    tokens = np.load(token_order/"tokens.npy",mmap_mode="r")
    by_token = np.full(len(node_ids),-1,dtype=np.int32)
    by_token[tokens] = np.repeat(by_root[owners],np.diff(ptr).astype(np.intp))
    return by_token,list(docs)


def _events(arrays,vocab,doc):
    edges,src,kinds = (arrays[k] for k in ("edge_index","edge_source","node_kind"))
    pred, kind = vocab["predicate"],vocab["node_kind"]
    ud = vocab["edge_source"].index("ud")
    tok,lex = kind.index("token"),kind.index("lexeme")
    anchors = pred.index("lexical:lemma_match")
    tokens = np.full(len(kinds), len(kinds),dtype=np.int32)
    maximum = np.full(len(kinds),-1,dtype=np.int32)
    for batch in profiles._parts(edges,src,ud):
        pairs = batch[(batch[:,1]==anchors)&(kinds[batch[:,0]]==tok)&(kinds[batch[:,2]]==lex)]
        np.minimum.at(tokens,pairs[:,0],pairs[:,2])
        np.maximum.at(maximum,pairs[:,0],pairs[:,2])
    tokens[tokens!=maximum] = -1
    rel = np.array([p.startswith("ud:") and p not in ("ud:root","ud:multiword_member") for p in pred])
    events = []
    candidates = unanchored = 0
    for start in range(0,len(edges),profiles.CHUNK):
        part = edges[start:start+profiles.CHUNK]
        loc = np.flatnonzero((src[start:start+len(part)]==ud)&rel[part[:,1]]
                             &(kinds[part[:,0]]==tok)&(kinds[part[:,2]]==tok))
        arcs=part[loc]
        candidates += len(arcs)
        good=(tokens[arcs[:,0]]>=0)&(tokens[arcs[:,2]]>=0)
        unanchored += int(np.sum(~good))
        arcs,loc=arcs[good],loc[good]
        if np.any(doc[arcs[:,0]]<0) or np.any(doc[arcs[:,0]]!=doc[arcs[:,2]]):
            raise ValueError("UD dependency without one resolved document/sentence unit")
        if len(arcs):
            events.append(np.column_stack((tokens[arcs[:,0]],arcs[:,1],tokens[arcs[:,2]],
                                           doc[arcs[:,0]],start+loc)).astype("<u4"))
    return (np.concatenate(events) if events else np.empty((0,5),dtype="<u4")),candidates,unanchored


def _features(events, lexemes, node_count):
    # Two directed views of each published event. Feature IDs encode relation/direction/other lexeme.
    root, p, dep, doc = (events[:,i] for i in range(4))
    row = np.searchsorted(lexemes,np.concatenate((root,dep))).astype("<u4")
    feature = np.concatenate((2*p.astype(np.uint64)*node_count+dep,
                              (2*p.astype(np.uint64)+1)*node_count+root))
    document=np.tile(doc,2)
    idx=np.lexsort((document,feature,row))
    row,feature,document=row[idx],feature[idx],document[idx]
    if not len(row):
        return np.zeros(len(lexemes)+1,dtype="<u8"),feature,np.array([],dtype="<u4"),np.array([],dtype="<u4")
    fresh=np.r_[True,(row[1:]!=row[:-1])|(feature[1:]!=feature[:-1])]
    starts=np.flatnonzero(fresh)
    distinct=fresh.copy()
    distinct[1:] |= document[1:]!=document[:-1]
    docs=np.add.reduceat(distinct.astype(np.uint32),starts,dtype="<u4")
    ptr=np.r_[np.uint64(0),np.cumsum(np.bincount(row[starts],minlength=len(lexemes)),dtype="<u8")]
    return ptr,feature[starts],np.diff(np.r_[starts,len(row)]).astype("<u4"),docs


def _known_pair_score(a,b,ptr,feature,normalized,docs):
    ia,ja=map(int,ptr[a:a+2]); ib,jb=map(int,ptr[b:b+2])
    f1,f2=feature[ia:ja],feature[ib:jb]
    if not len(f1) or not len(f2):
        return 0.,0
    if len(f1)>len(f2):
        return _known_pair_score(b,a,ptr,feature,normalized,docs)
    hits=f2.searchsorted(f1)
    positions=np.flatnonzero(hits<len(f2))
    positions=positions[f1[positions]==f2[hits[positions]]]
    if not len(positions):
        return 0.,0
    x,y=ia+positions,ib+hits[positions]
    joint=np.minimum(docs[x],docs[y])
    support=int(joint.max())
    # Each normalized cell contributes according to its own document support.
    # After multiplication by the pair gate this equals sum(g(n_c)*sqrt(p_c*q_c)).
    affinity=float(np.dot(normalized[x]*weight(joint),normalized[y])/weight(support))
    return affinity,support


def _normalize(count,ptr):
    sums=np.diff(np.r_[0,np.cumsum(count,dtype=np.int64)][ptr.astype(np.intp)])
    return np.sqrt(count/np.repeat(np.maximum(1,sums),np.diff(ptr).astype(np.intp)))


def _pref(margin):
    return .5+.5*np.sign(np.where(abs(margin)<=1e-12,0.,margin))


def _evaluate(lexemes,baseline,groups,ptr,features,counts,docs,node_ids):
    _,triples=profiles._control_triplets(baseline,groups)
    if not triples:
        return {"decision":"inconclusive","scope":"all","noninferior":False,"metrics":{"controls":0}}
    triples=np.asarray(triples)
    anchors=triples[:,0]
    directed=np.sqrt(baseline/np.maximum(1,baseline.sum(axis=1))[:,None])
    normalized=_normalize(counts,ptr)
    base=np.empty((len(triples),2))
    novelty=np.empty_like(base)
    support=np.empty(base.shape,dtype="<u4")
    for i,(a,b,c) in enumerate(triples):
        for k,j in enumerate((b,c)):
            base[i,k]=np.dot(directed[a],directed[j])
            novelty[i,k],support[i,k]=_known_pair_score(a,j,ptr,features,normalized,docs)
    old=_pref(base[:,0]-base[:,1])
    support_bin=np.digitize(support.max(axis=1),[1,3,10,30])
    hold=np.array([control_group(node_ids[lexemes[a]].tobytes().hex()) for a in anchors])
    # Two predeclared development alternatives, attenuated on the final similarity scale.
    trials=[]
    for mix in (.5,1.):
        updated=base+mix*weight(support)*(novelty-base)
        prediction=_pref(updated[:,0]-updated[:,1])
        trials.append((mix,prediction,paired((prediction-old)[~hold],anchors[~hold])))
    mix,pred,dev=max(trials,key=lambda x:x[2]["gain"] if x[2]["gain"] is not None else -2)
    delta=pred-old
    subgroup_dev={name:paired(delta[(~hold)&(support_bin==i)],anchors[(~hold)&(support_bin==i)],6)
                  for i,name in enumerate(BINS)}
    scope="all"
    if dev["ci"][0]<=0:
        options=[(item["ci"][0],name) for name,item in subgroup_dev.items() if item["ci"][0]>0]
        if options: scope=max(options)[1]
    enabled=np.ones(len(old),dtype=bool) if scope=="all" else support_bin==BINS.index(scope)
    specific=hold&enabled
    adjusted=paired(delta[specific],anchors[specific],6)
    overall=paired((delta*enabled)[hold],anchors[hold])
    accept=adjusted["ci"][0]>0 and overall["ci"][0]>=-.01
    # Diagnostic, restricted to development after inspecting the initial experiment.
    # Reduce the contribution of neighbor/relation features that are common to many head lemmas.
    _,inverse,df=np.unique(features,return_inverse=True,return_counts=True)
    weighted=counts*(1+np.log((len(lexemes)+1)/(df[inverse]+1)))
    cumulative=np.r_[0.,np.cumsum(weighted)]
    norms=np.repeat(np.maximum(1.,np.diff(cumulative[ptr.astype(np.intp)])),np.diff(ptr).astype(np.intp))
    idf_norm=np.sqrt(weighted/norms)
    diagnostic=[]
    for i in np.flatnonzero(~hold):
        a,b,c=triples[i]
        arms=[]
        for k,j in enumerate((b,c)):
            alt,n=_known_pair_score(a,j,ptr,features,idf_norm,docs)
            arms.append(base[i,k]+mix*weight(n)*(alt-base[i,k]))
        diagnostic.append(float(_pref(arms[0]-arms[1])))
    diagnostic=np.asarray(diagnostic)
    alt_gain=paired(diagnostic-old[~hold],anchors[~hold])
    metrics={"primary":"RuWordNet matched-triplet half-tie win rate","controls":len(old),
             "old_directed_half_tie":float(old.mean()),"dev":{"count":int((~hold).sum()),"trials":[
               {"mix":m,**score} for m,_,score in trials],"support":subgroup_dev,"chosen_mix":mix},
             "dev_only_context_idf":{"comparison_to_baseline":alt_gain,"trials":len(diagnostic),
                 "nonnull_context":int((support[~hold].max(axis=1)>0).sum()),
                 "half_tie_rate":float(diagnostic.mean()) if len(diagnostic) else None,
                 "gain_over_initial":paired(diagnostic-pred[~hold],anchors[~hold]),
                 "disposition":"exploratory; requires fresh independent controls before promotion"},
             "test":{"baseline":float(old[hold].mean()) if hold.any() else None,
                     "combined":float((old+delta*enabled)[hold].mean()) if hold.any() else None,
                     "overall":overall,"chosen_scope_adjusted":adjusted,
                     "support":{name:paired(delta[hold&(support_bin==i)],anchors[hold&(support_bin==i)],6)
                                for i,name in enumerate(BINS)}}}
    return {"decision":"accept" if accept else "reject" if overall["ci"][1]<-.01 or adjusted["ci"][1]<0 else "inconclusive","scope":scope,
            "noninferior":overall["ci"][0]>=-.01,"metrics":metrics}


def build_dependencies(workspace,generation,directory):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    base=workspace.root/"tensor"/generation["id"]
    manifest,arrays=_arrays(base)
    if manifest["generation"]["fingerprint"]!=generation["fingerprints"]["graph"]:
        raise ValueError("Dependency topology generation mismatch")
    vocab=manifest["dictionaries"]
    old_path=base.with_name(base.name+"-lexemes.npz")
    if ("ud" not in vocab["edge_source"] or "lexical:lemma_match" not in vocab["predicate"]
            or not {"token","lexeme"}.issubset(vocab["node_kind"]) or not old_path.is_file()
            or not (base.with_name(base.name+"-text")/"tokens.npy").is_file()):
        return {"stage":2,"status":"unavailable","reason":"requires UD tokens, published lemmas and prepared baseline/text tensors",
                "decision":"inconclusive","scope":"all","noninferior":False,"metrics":{},"coverage":{},"artifacts":[]}
    ids=arrays["node_ids"]
    by_token,doc_names=_document_codes(workspace.database(generation),ids,base.with_name(base.name+"-text"))
    events,candidates,unanchored=_events(arrays,vocab,by_token)
    lexemes=np.flatnonzero(arrays["node_kind"]==vocab["node_kind"].index("lexeme")).astype("<u4")
    ptr,feature,count,docs=_features(events,lexemes,len(ids))
    with np.load(old_path) as old:
        if str(old["graph_fingerprint"])!=generation["fingerprints"]["graph"] or not np.array_equal(old["lexeme_ids"],ids[lexemes]):
            raise ValueError("Baseline lexical vocabulary mismatch")
        standard=np.zeros((len(lexemes),len(old["relations"])*2),dtype="<u8")
        standard[old["row"],old["column"]]=old["count"]
    membership=(profiles._memberships(arrays["edge_index"],arrays["edge_source"],arrays["node_kind"],vocab,lexemes)
                if "ruwordnet:sense_of" in vocab["predicate"] else {})
    evaluation=_evaluate(lexemes,standard,membership,ptr,feature,count,docs,ids)
    p=vocab["predicate"]
    selected=events[(events[:,0]==_point(ids,"читать")) & (events[:,1]==(p.index("ud:obj") if "ud:obj" in p else -1))]
    checks={"читать/obj":len(selected),**{x:int(np.sum(selected[:,2]==_point(ids,x))) for x in ("книга","лекция")}}
    if generation["id"]==GEN and (list(checks.values())!=[406,33,24] or evaluation["metrics"]["controls"]!=26598):
        raise ValueError(f"Required dependency regression failed: {checks}, {evaluation['metrics']['controls']}")
    np.save(directory/"events.npy",events,allow_pickle=False)
    np.savez_compressed(directory/"profiles.npz",lexeme_ids=ids[lexemes],ptr=ptr,feature=feature,count=count,docs=docs)
    atomic_json(directory/"documents.json",doc_names)
    report={"stage":2,"status":"ok","generation":generation["id"],**evaluation,
            "artifacts":["events.npy","profiles.npz","documents.json"],
            "coverage":{"basic_token_arcs":candidates,"events":len(events),"excluded_missing_lemma":unanchored,
                        "nonzero_cells":len(count),"support_units":len(doc_names),
                        "sentence_fallbacks":sum(d[0]=="sentence" for d in doc_names)},
            "checks":checks,"columns":["head_lexeme_node","base_predicate","dependent_lexeme_node","document_code","base_edge_row"],
            "direction":"even feature: outgoing; odd: incoming; feature=(2*predicate+direction)*node_count+neighbor",
            "support":"distinct source documents per lexicalized triple; explicitly flagged sentence fallback for missing document IDs",
            "score_support":"maximum over matching contexts of the lesser of the two document counts",
            "control_history":"A preliminary file-grouped version produced aggregate control results before the specified "
                              "sentence fallback and per-cell support corrections. This is a reused control set.",
            "group":"first lexeme of a RuWordNet triple; held-out anchors. Other lexemes and synsets can overlap between splits."}
    if report["scope"]!="all": report["accepted_support"]=[BIN_RANGES[BINS.index(report["scope"])]]
    atomic_json(directory/"build-result.json",report)
    return report


def score_probes(workspace,generation,directory,triplets,with_support=False):
    """Text-only adapter: exact lexicalized heads; inflected forms without an unambiguous input are unobserved."""
    directory=Path(directory)
    report=json.loads((directory/"build-result.json").read_text(encoding="utf-8"))
    if report["status"]!="ok": return {t["id"]:probe_answer(None,0,with_support) for t in triplets}
    forms=probe_forms(workspace,generation,triplets)
    old_path=workspace.root/"tensor"/(generation["id"]+"-lexemes.npz")
    with np.load(directory/"profiles.npz") as data, np.load(old_path) as old:
        ids,ptr,feature,count,docs=(data[k] for k in ("lexeme_ids","ptr","feature","count","docs"))
        normalized=_normalize(count,ptr)
        standard=np.zeros((len(ids),2*len(old["relations"])),dtype=float)
        standard[old["row"],old["column"]]=old["count"]
        standard=np.sqrt(standard/np.maximum(1,standard.sum(axis=1))[:,None])
        mix=report["metrics"].get("dev",{}).get("chosen_mix",.5)
        cache={}
        def similarity(first,second):
            for text in (first,second):
                if text not in cache:
                    lemmas=[forms.get(lexical_key(form)) for form in WORD_PATTERN.findall(text)]
                    cache[text]={i for lemma in lemmas if lemma and (i:=_point(ids,lemma))>=0 and ptr[i+1]>ptr[i]}
            left,right=cache[first],cache[second]
            if not left or not right: return None
            best_support=0
            def side(a,b):
                nonlocal best_support
                strongest=[]
                for x in a:
                    options=[]
                    for y in b:
                        val,n=_known_pair_score(x,y,ptr,feature,normalized,docs)
                        best_support=max(best_support,n)
                        previous=float(np.dot(standard[x],standard[y]))
                        options.append(previous+mix*float(weight(n))*(val-previous))
                    strongest.append(max(options))
                return sum(strongest)/len(strongest)
            score=.5*(side(left,right)+side(right,left))
            return score,best_support
        result={}
        for t in triplets:
            a,b=similarity(t["anchor"],t["positive"]),similarity(t["anchor"],t["negative"])
            n=min(a[1],b[1]) if a and b else 0
            magnitude=(a[0]-b[0]) if n and in_scope(max(a[1],b[1]),report) else None
            result[t["id"]]=probe_answer(magnitude,n,with_support)
        return result
