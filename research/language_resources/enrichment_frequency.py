"""Empirical text frequencies and directional lexical windows in one immutable graph."""

from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
import math
import inspect
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

import numpy as np
from filelock import FileLock

from .queries import connect
from .storage import atomic_json, digest_file, safe_target
from .text import WORD_PATTERN, word_matches
from .warehouse import lexical_key


HJ_URL = "https://raw.githubusercontent.com/nlpub/russe-evaluation/master/russe/evaluation/hj.csv"
HJ_SHA256 = "b03a3854b0bf423a9f35307b9e8a8c6ca4a293c77d60e02404c4be604ce1e5a3"
BINS = ("0", "1–2", "3–9", "10–29", "30+")
BOOT = 1999


def _bucket(n):
    return int(np.searchsorted([1, 3, 10, 30], n, side="right"))


def _weight(n):
    n = np.asarray(n, dtype=np.float64)
    return n*n / (n*n + 100)


def _ngrams(text):
    return [lexical_key(m.group()) for m in word_matches(text)]


def _load(directory, name):
    return np.load(directory / (name + ".npy"), mmap_mode="r", allow_pickle=False)


def _sorted_dictionary(codes):
    keys = sorted(codes)
    reorder = np.empty(len(keys), dtype=np.int32)
    for i, item in enumerate(keys):
        reorder[codes[item]] = i
    return np.asarray(keys, dtype=str), reorder


def _term_matrix(root, term, n):
    ok = term >= 0
    packed = root[ok].astype(np.int64)*n + term[ok]
    keys, hits = np.unique(packed, return_counts=True)
    return (keys//n).astype("i4"), (keys%n).astype("i4"), hits.astype("u4")


def _canonical(workspace, generation, directory):
    """Each text root contributes one ordered sequence, including shared corpus roots once."""
    base = workspace.root / "tensor" / generation["id"]
    text = base.with_name(base.name + "-text")
    manifest = json.loads((base / "manifest.json").read_text(encoding="utf8"))
    tm = json.loads((text / "manifest.json").read_text(encoding="utf8"))
    fingerprint = generation["fingerprints"]["graph"]
    if manifest["generation"]["fingerprint"] != fingerprint or tm["topology_manifest_sha256"] != digest_file(base/"manifest.json"):
        raise ValueError("Frequency inputs belong to different generations")
    ids, kinds = _load(base, "node_ids"), _load(base, "node_kind")
    roots, tokens = _load(text, "roots"), _load(text, "tokens")
    ptr, starts, ends = (_load(text, name) for name in ("indptr", "starts", "ends"))
    vocab = manifest["dictionaries"]
    root_by_id = {x.tobytes().hex():i for i,x in enumerate(ids[roots])}
    lex_by_id = {x.tobytes().hex():i for i,x in enumerate(ids[kinds==vocab["node_kind"].index("lexeme")])} if "lexeme" in vocab["node_kind"] else {}
    terms = {}
    form = np.full(len(tokens), -1, dtype="i4")
    lex_to_term = np.empty(len(lex_by_id), dtype="i4")
    strata, documents = {}, {}
    stratum = np.full(len(roots), -1, dtype="i4")
    document = np.full(len(roots), -1, dtype="i4")
    true_doc = np.zeros(len(roots),dtype=bool)
    with connect(workspace.database(generation)) as db:
        for row in db.execute("""SELECT id,label FROM graph_entity INDEXED BY graph_filter
                                 WHERE source IS NULL AND kind='lexeme'"""):
            lex_to_term[lex_by_id[row[0]]] = terms.setdefault(row[1],len(terms))
        # Probe known roots by PK, avoiding full scans of both native and projected entities.
        query = """SELECT g.id,g.label,g.namespace,g.local_id,u.document,u.document_position
            FROM text_root t CROSS JOIN graph_entity g ON g.id=t.id
            CROSS JOIN text_unit u ON u.unit_id=t.basis_id ORDER BY t.id"""
        for identifier, label, namespace, local_id, doc, position in db.execute(query):
            r = root_by_id[identifier]
            name = namespace
            if namespace == "amr":
                name = "amr:" + local_id.rsplit(":",1)[-1]
            if namespace == "ruwordnet":
                name += ":" + local_id.rsplit("/",1)[-1]
            stratum[r] = strata.setdefault(name,len(strata))
            # Use only confirmed document order. Other roots supply sentence/field support.
            true_doc[r] = (namespace.startswith("ud:") and bool(doc) and position is not None)
            key = (name, doc) if true_doc[r] else (name, identifier)
            document[r] = documents.setdefault(key,len(documents))
            for i in range(ptr[r],ptr[r+1]):
                value = label[starts[i]:ends[i]]
                if WORD_PATTERN.fullmatch(value):
                    word = lexical_key(value)
                    form[i] = terms.setdefault(word,len(terms))
    if np.any(stratum<0):
        raise ValueError("Some canonical text roots are missing")
    words, remap = _sorted_dictionary(terms)
    form[form>=0] = remap[form[form>=0]]
    strata_names, remap_strata = _sorted_dictionary(strata)
    stratum = remap_strata[stratum]
    n = len(kinds)
    low = np.full(n,n,dtype="i4")
    high = np.full(n,-1,dtype="i4")
    edges = _load(base,"edge_index")
    match = vocab["predicate"].index("lexical:lemma_match") if "lexical:lemma_match" in vocab["predicate"] else -1
    for start in range(0,len(edges),200_000):
        chunk=edges[start:start+200_000]
        use=chunk[chunk[:,1]==match]
        np.minimum.at(low,use[:,0],use[:,2])
        np.maximum.at(high,use[:,0],use[:,2])
    lex_nodes=np.flatnonzero(kinds==vocab["node_kind"].index("lexeme")) if lex_by_id else np.array([],int)
    lemma=np.full(len(tokens),-1,dtype="i4")
    ok=(low[tokens]==high[tokens]) & (form>=0)
    if np.any(ok):
        lemma[ok]=remap[lex_to_term[np.searchsorted(lex_nodes,low[tokens[ok]])]]
    root=np.repeat(np.arange(len(roots),dtype="i4"),np.diff(ptr).astype(int))
    np.savez(directory/"text-coordinates.npz", graph=np.array(fingerprint), vocabulary=words, strata=strata_names,
             root_nodes=roots, indptr=ptr, root=root, form=form, lemma=lemma, stratum=stratum,
             document=document, confirmed_document=true_doc, lexeme_nodes=lex_nodes.astype("u4"),
             lexeme_words=remap[lex_to_term], document_keys=np.asarray([json.dumps(x,ensure_ascii=False)
                 for x in documents],dtype=str))
    return {"roots":len(roots),"tokens":len(tokens),"vocabulary":len(words),"strata":list(strata_names),
            "lexical_positions":int((form>=0).sum()),"unambiguous_lemma_positions":int(ok.sum())}


def _frequency_arrays(pack, directory):
    vocab, root, corp=pack["vocabulary"],pack["root"],pack["stratum"]
    documents=pack["document"]
    n=max(1,len(vocab))
    fields={}
    names=list(pack["strata"])+["ru:deduplicated"]
    secondary=pack["soc_secondary_root"]
    dedup=pack["dedup"]
    for field in ("form","lemma"):
        terms=pack[field]
        rr,cc,tf=_term_matrix(root,terms,n)
        fields.update({field+"_row":rr,field+"_column":cc,field+"_count":tf})
        # Distinct original roots, independent documents where known, marked root fallback elsewhere.
        support=np.zeros((len(names),n),dtype="u4")
        rdf=np.zeros_like(support)
        total=np.zeros_like(support)
        for i,name in enumerate(names):
            select=dedup[rr] if name=="ru:deduplicated" else corp[rr]==i
            if name=="semontocor":
                select |= secondary[rr]
            r,c=rr[select],cc[select]
            rdf[i]=np.bincount(c,minlength=n)
            np.add.at(total[i],c,tf[select])
            doc=pack["soc_document"][r] if name=="semontocor" else documents[r]
            keys=np.unique(doc.astype("i8")*n+c)
            support[i]=np.bincount(keys%n,minlength=n)
        fields.update({field+"_root_df":rdf,field+"_tf":total,field+"_support":support})
    np.savez_compressed(directory/"frequencies.npz", graph=pack["graph"],vocabulary=vocab,strata=np.array(names),
                        root_nodes=pack["root_nodes"],stratum=corp,secondary_semontocor=secondary,
                        count_once_russian=dedup,document=documents,confirmed_document=pack["confirmed_document"],
                        soc_document=pack["soc_document"],soc_confirmed_document=pack["soc_confirmed_document"],
                        document_keys=pack["document_keys"],**fields)


def _window_cells(left, right, doc, size):
    """A repeated pair within a document adds occurrences, but only one support unit."""
    pair=left.astype("i8")*size+right
    order=np.lexsort((doc,pair))
    key, docs=pair[order],doc[order]
    starts=np.flatnonzero(np.r_[True,key[1:]!=key[:-1]]) if len(key) else np.empty(0,int)
    unique=key[starts]
    hits=np.diff(np.r_[starts,len(key)]).astype("u4")
    first=np.r_[True,(key[1:]!=key[:-1]) | (docs[1:]!=docs[:-1])] if len(key) else np.empty(0,bool)
    support=np.add.reduceat(first.astype("u4"),starts).astype("u4") if len(key) else np.empty(0,"u4")
    return unique,hits,support


def _window_arrays(pack, directory):
    terms, roots, docs=pack["lemma"],pack["root"],pack["document"]
    strata, root_stratum, words=pack["strata"],pack["stratum"],pack["vocabulary"]
    n=len(words)
    files=[]
    names=list(strata)+["ru:deduplicated"]
    for code,name in enumerate(names):
        eligible=pack["dedup"] if name=="ru:deduplicated" else root_stratum==code
        if name=="semontocor":
            eligible |= pack["soc_secondary_root"]
        doc=pack["soc_document"] if name=="semontocor" else docs
        total=0
        for distance in range(1,6):
            l,r=terms[:-distance],terms[distance:]
            allowed=(l>=0)&(r>=0)&(roots[:-distance]==roots[distance:])&eligible[roots[:-distance]]
            # The reverse coordinate is an exact transpose with the opposite signed distance.
            keys,count,support=_window_cells(l[allowed],r[allowed],doc[roots[:-distance][allowed]],max(1,n))
            left,right=(keys//max(1,n)).astype("u4"),(keys%max(1,n)).astype("u4")
            filename=f"window-{code:02}-{distance}.npz"
            np.savez_compressed(directory/filename,left=left,right=right,count=count,support=support,
                                row_sum=np.bincount(left,count,minlength=n).astype("u4"),
                                col_sum=np.bincount(right,count,minlength=n).astype("u4"))
            files.append(filename)
            total+=len(keys)
        print(f"window {name}: {total} cells",flush=True)
    np.savez_compressed(directory/"window-vocabulary.npz",graph=pack["graph"],strata=np.array(names),vocabulary=words)
    return files+["window-vocabulary.npz"]


def _pct_interval(sample, simultaneous=1):
    a=(.05/max(1,simultaneous))/2
    return [float(x) for x in np.quantile(sample,[a,1-a])]


def _expected_ap(scores, relevant):
    """Average precision averaged exactly over all orders within tied scores."""
    if not np.any(relevant):
        return float("nan")
    order=np.argsort(-scores,kind="stable")
    ranked=scores[order]
    y=relevant[order].astype(float)
    starts=np.flatnonzero(np.r_[True,ranked[1:]!=ranked[:-1]])
    sizes=np.diff(np.r_[starts,len(y)])
    hits=np.add.reduceat(y,starts)
    previous=np.cumsum(hits)-hits
    j=np.arange(len(y))-np.repeat(starts,sizes)
    numerator=np.repeat(hits/sizes,sizes)*(np.repeat(previous+1,sizes)
               +j*np.repeat((hits-1)/np.maximum(sizes-1,1),sizes))
    return float(np.sum(numerator/(np.arange(len(y))+1))/np.sum(y))


def _massive_rows(workspace,generation):
    sid=generation["inputs"]["snapshots"].get("amr")
    if not sid:
        return [],None
    directory,manifest=workspace.snapshot("amr",sid)
    infos=[x for x in manifest["files"] if Path(x["path"]).name=="ru-RU.jsonl"]
    if len(infos)!=1:
        return [],None
    info=infos[0]
    path=safe_target(directory/"payload",info["path"])
    if info["sha256"]!=digest_file(path) or path.stat().st_size!=info["size"]:
        raise ValueError("Pinned MASSIVE file changed")
    with path.open(encoding="utf-8-sig") as stream:
        rows=[json.loads(line) for line in stream if line.strip()]
    return rows,{"snapshot":sid,"file":info["path"],"sha256":info["sha256"]}


def _match_word(words,value):
    i=int(words.searchsorted(value))
    return i if i<len(words) and words[i]==value else -1


def _bag_scores(query, candidates, prior, *, avgdl, k1=1.2,b=.75):
    """Bound score changes after cosine/BM25 normalization by independent lexical support."""
    n=len(candidates)
    lengths=np.array([sum(c.values()) for c in candidates],float)
    bw=np.array([len(c) for c in candidates],float)
    idf=lambda word:prior.get(word,(0,1.))[1]
    qnorm=math.sqrt(sum((v*idf(k))**2 for k,v in query.items()))
    cnorm=np.array([math.sqrt(sum((v*idf(k))**2 for k,v in c.items())) for c in candidates])
    binary, tfidf, bm=np.zeros(n),np.zeros(n),np.zeros(n)
    K=k1*(1-b+b*lengths/max(1.,avgdl))
    for j,c in enumerate(candidates):
        intersection=c.keys() & query.keys()
        if not intersection:
            continue
        binary[j]=len(intersection)/math.sqrt(len(query)*bw[j])
        tfidf[j]=sum(query[k]*c[k]*idf(k)**2 for k in intersection)/max(qnorm*cnorm[j],1e-12)
        bm[j]=sum(idf(k)*c[k]*(k1+1)/(c[k]+K[j]) for k in intersection)
    bm/=max((k1+1)*sum(idf(k) for k in query),1e-12)
    return binary,tfidf,bm


def _massive_scores(rows, prior, *, same_scenario=False, lemmas=None):
    """Evaluate a fixed Russian candidate collection; labels enter only the evaluation."""
    partitions=defaultdict(lambda:defaultdict(list))
    seen=set()
    for split in ("train","dev","test"):
        for row in rows:
            if row["partition"]!=split:
                continue
            words=tuple(_ngrams(row["utt"]))
            if not words or words in seen:  # identical inputs occur once across all three partitions
                continue
            seen.add(words)
            bag=Counter(words if lemmas is None else [lemmas.get(w,"?"+w) for w in words])
            key=row["scenario"] if same_scenario else "all"
            partitions[split][key].append((row["intent"],bag,str(row["id"])))
    results={"dev":[],"test":[]}; skipped=Counter()
    for scenario, train in sorted(partitions["train"].items()):
        labels=np.array([x[0] for x in train])
        N=len(train)
        postings=defaultdict(list)
        lengths=np.zeros(N); norm=np.zeros(N); unique=np.zeros(N)
        idf=lambda word:prior.get(word,(0,1.))[1]
        for i,(_,bag,_) in enumerate(train):
            lengths[i]=sum(bag.values()); unique[i]=len(bag)
            norm[i]=math.sqrt(sum((tf*idf(w))**2 for w,tf in bag.items()))
            for word,tf in bag.items():
                postings[word].append((i,tf))
        K=1.2*(.25+.75*lengths/max(1.,lengths.mean()))
        postings={w:np.asarray(v,int).T for w,v in postings.items()}
        for split in results:
            for intent,bag,ident in partitions[split][scenario]:
                relevant=labels==intent
                if not relevant.any() or relevant.all():
                    skipped[split]+=1
                    continue
                binary=np.zeros(N);weighted=np.zeros(N);bm=np.zeros(N);known=np.zeros(N)
                querynorm=math.sqrt(sum((tf*idf(w))**2 for w,tf in bag.items()))
                for word,tf in bag.items():
                    if word not in postings:
                        continue
                    idx,ctf=postings[word]
                    binary[idx]+=1
                    weighted[idx]+=tf*ctf*idf(word)**2
                    bm[idx]+=idf(word)*ctf*2.2/(ctf+K[idx])
                    known[idx]=np.maximum(known[idx],prior.get(word,(0,0))[0])
                confidence=_weight(known)
                binary/=np.sqrt(len(bag)*unique)
                weighted/=np.maximum(1e-12, norm*querynorm)
                bm/=max(2.2*sum(idf(w) for w in bag),1e-12)
                variants=[binary,binary+confidence*(weighted-binary),binary+confidence*(bm-binary)]
                scores=[_expected_ap(v,relevant) for v in variants]
                results[split].append((intent,ident,int(known.max(initial=0)),*scores))
    return results,dict(skipped)


def _cluster_means(rows, col):
    groups=defaultdict(list)
    for row in rows:
        groups[row[0]].append(row[col])
    return {k:float(np.mean(v)) for k,v in sorted(groups.items())}


def _macro_result(rows, choice, names):
    if not rows:
        return {"queries":0}
    metrics=[_cluster_means(rows,3+i) for i in range(len(names))]
    baseline=np.array(list(metrics[0].values()))
    delta=np.array(list(metrics[choice].values()))-baseline
    ix=np.random.default_rng(20261207).integers(len(delta),size=(BOOT,len(delta)))
    common=[r for r in rows if r[2]>0]
    return {"queries":len(rows),"intent_groups":len(delta),"macro_MAP":{
            name:float(np.mean(list(values.values()))) for name,values in zip(names,metrics)},
            "delta":float(np.mean(delta)),"ci95":_pct_interval(delta[ix].mean(axis=1)),
            "common_queries":len(common),"common_macro_MAP":{k:float(np.mean(list(_cluster_means(common,j).values())))
            for k,j in (("binary",3),("selected",3+choice))} if common else {},
            "support_bins":_macro_bins(rows,choice)}


def _macro_bins(rows, choice):
    table={}
    for i,label in enumerate(BINS):
        subset=[r for r in rows if _bucket(r[2])==i]
        if not subset:
            table[label]={"queries":0};continue
        old,cand=(_cluster_means(subset,j) for j in (3,3+choice))
        delta=np.array([cand[k]-v for k,v in old.items()])
        ix=np.random.default_rng(20261207).integers(len(delta),size=(BOOT,len(delta)))
        table[label]={"queries":len(subset),"groups":len(delta),"delta":float(delta.mean()),
                      "simultaneous_ci":_pct_interval(delta[ix].mean(axis=1),5) if len(delta)>1 else None}
        restricted=[(r[0],r[3+choice]-r[3] if _bucket(r[2])==i else 0.) for r in rows]
        by_intent=defaultdict(list)
        for k,d in restricted: by_intent[k].append(d)
        overall=np.array([np.mean(v) for v in by_intent.values()])
        draw=np.random.default_rng(20261207).integers(len(overall),size=(BOOT,len(overall)))
        table[label]["overall_ci_with_fallback"]=_pct_interval(overall[draw].mean(axis=1),5)
    return table


def _rank(x):
    distinct, inv, counts=np.unique(x,return_inverse=True,return_counts=True)
    return (np.cumsum(counts)-(counts-1)/2)[inv]


def _rho(x,y):
    if len(x)<3:
        return None
    a,b=_rank(x),_rank(y)
    a-=a.mean(); b-=b.mean()
    norm=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/norm) if norm else None


def _hj(workspace):
    path=workspace.root/"cache"/"russe-hj.csv"
    if not path.is_file():
        with urlopen(HJ_URL,timeout=25) as response:
            payload=response.read()
        if hashlib.sha256(payload).hexdigest()!=HJ_SHA256:
            raise ValueError("Unexpected RUSSE HJ payload")
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(payload)
    if digest_file(path)!=HJ_SHA256:
        raise ValueError("Unexpected RUSSE HJ SHA-256")
    with path.open(encoding="utf-8-sig") as f:
        return [(lexical_key(r["word1"]),lexical_key(r["word2"]),float(r["sim"])) for r in csv.DictReader(f)]


def _components(pairs):
    roots={}
    def parent(x):
        roots.setdefault(x,x)
        while roots[x]!=x:
            x=roots[x]
        return x
    for a,b,_ in pairs:
        p,q=sorted((parent(a),parent(b)))
        roots[q]=p
    return [parent(a) for a,b,_ in pairs]


def _windows(directory,word_ids):
    """Compute both observed association profiles for requested vocabulary rows only."""
    with np.load(directory/"window-vocabulary.npz",allow_pickle=False) as meta:
        names=meta["strata"]; n=len(meta["vocabulary"])
    result={w:[[],[],[]] for w in sorted(set(word_ids)) if w>=0}
    target=np.array(list(result),int)
    if not len(target):
        return {}
    block=0
    for i,name in enumerate(names):
        if not name.startswith("ud:"):
            continue
        for distance in range(1,6):
            with np.load(directory/f"window-{i:02}-{distance}.npz",allow_pickle=False) as f:
                left,right,count,support,rs,cs=[f[k] for k in ("left","right","count","support","row_sum","col_sum")]
            total=rs.sum()
            for reverse in (False,True):
                x,y,rm,cm=(right,left,cs,rs) if reverse else (left,right,rs,cs)
                select=np.flatnonzero(np.isin(x,target))
                if len(select):
                    select=select[np.argsort(x[select],kind="stable")]
                    src=x[select]
                    bounds=np.r_[0,np.flatnonzero(src[1:]!=src[:-1])+1,len(src)]
                    for a,b in zip(bounds[:-1],bounds[1:]):
                        idx=select[a:b]; word=int(src[a])
                        cols=y[idx]
                        ppmi=np.maximum(0,np.log((count[idx].astype(float)*total)/(rm[word].astype(float)*cm[cols])))
                        # PLMI = positive local mutual information, retaining the empirical cell frequency.
                        plmi=ppmi*count[idx]
                        use=ppmi>0
                        if np.any(use):
                            q=result[word]
                            q[0].append(cols[use].astype("i8")+block*n)
                            q[1].append(np.column_stack((ppmi[use],plmi[use])))
                            q[2].append(support[idx[use]])
                block+=1
    profiles={}
    for word,(cols,values,support) in result.items():
        if cols:
            ids=np.concatenate(cols); vals=np.vstack(values); w=_weight(np.concatenate(support))
            order=np.argsort(ids)
            vals/=np.maximum(np.sqrt((vals*vals).sum(axis=0)),1e-12)
            profiles[word]=(ids[order],vals[order]*w[order,None],np.concatenate(support)[order])
    return profiles


def _similarity(a,b):
    idx,ia,ib=np.intersect1d(a[0],b[0],assume_unique=True,return_indices=True)
    return (a[1][ia]*b[1][ib]).sum(axis=0)


def _window_pair(a,b):
    _,ia,ib=np.intersect1d(a[0],b[0],assume_unique=True,return_indices=True)
    support=int(np.minimum(a[2][ia],b[2][ib]).max(initial=0))
    return (a[1][ia]*b[1][ib]).sum(axis=0),support


def _directed_profiles(workspace,generation,words):
    from .warehouse import stable_id
    path=workspace.root/"tensor"/(generation["id"]+"-lexemes.npz")
    if not path.exists():
        return {}
    with np.load(path,allow_pickle=False) as data:
        if str(data["graph_fingerprint"])!=generation["fingerprints"]["graph"]:
            raise ValueError("Earlier lexical profile generation mismatch")
        ids,rr,cc,v=(data[k] for k in ("lexeme_ids","row","column","count"))
    out={}
    for w in words:
        identifier=np.void(bytes.fromhex(stable_id(None,"lexicon:ru","lexeme",w)))
        row=int(ids.searchsorted(identifier))
        if row==len(ids) or ids[row]!=identifier:
            continue
        lo,hi=rr.searchsorted([row,row+1])
        if hi>lo:
            f=np.bincount(cc[lo:hi],v[lo:hi],minlength=int(cc.max())+1)
            out[w]=np.sqrt(f/f.sum())
    return out


def _correlation_interval(rows, choice):
    """Paired word-component bootstrap. Resample connected lexical groups together."""
    if len(rows)<3:
        return {"pairs":len(rows),"rho":None,"delta":None,"ci95":None}
    arr=np.array([[r[2],r[3],r[4],r[5],r[6]] for r in rows],float)
    truth,base,ppmi,plmi,support=arr.T
    cand=(ppmi,plmi)[choice]
    score=base+.5*_weight(support)*(cand-base)
    rho=_rho(score,truth); prior=_rho(base,truth)
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        groups[r[0]].append(i)
    groups=[np.array(v) for v in groups.values()]
    rng=np.random.default_rng(20261207)
    samples=[]
    conditional={i:[] for i in range(len(BINS))}
    falls_back={i:[] for i in range(len(BINS))}
    bins=np.array([_bucket(v) for v in support])
    if len(groups)>=2:
        for draw in rng.integers(len(groups),size=(BOOT,len(groups))):
            ix=np.concatenate([groups[j] for j in draw])
            b,c=_rho(base[ix],truth[ix]),_rho(score[ix],truth[ix])
            if b is not None and c is not None:
                samples.append(c-b)
                for i in np.unique(bins[ix]):
                    active=bins[ix]==i
                    if int(active.sum())<3:
                        continue
                    rb,rc=_rho(base[ix][active],truth[ix][active]),_rho(score[ix][active],truth[ix][active])
                    if rb is not None and rc is not None:
                        conditional[i].append(rc-rb)
                    gated=_rho(np.where(active,score[ix],base[ix]),truth[ix])
                    if gated is not None:
                        falls_back[i].append(gated-b)
    sparse={}
    for i, name in enumerate(BINS):
        sel=np.array([_bucket(v)==i for v in support])
        sparse[name]={"pairs":int(sel.sum()),"groups":len({row[0] for row,k in zip(rows,sel) if k}),
                      "baseline":_rho(base[sel],truth[sel]),"combined":_rho(score[sel],truth[sel]),
                      "simultaneous_ci":_pct_interval(conditional[i],5) if len(conditional[i])>=BOOT*.9 else None,
                      "overall_ci_with_fallback":_pct_interval(falls_back[i],5) if len(falls_back[i])>=BOOT*.9 else None}
    return {"pairs":len(rows),"word_groups":len(groups),"largest_group":max(map(len,groups)),"rho":rho,
            "baseline":prior,"alone":_rho(cand,truth),"delta":None if rho is None or prior is None else rho-prior,
            "ci95":_pct_interval(samples) if len(samples)>100 else None,"bootstrap_draws_valid":len(samples),
            "support_bins":sparse}


def _eval_windows(workspace,generation,directory,freq):
    pairs=_hj(workspace)
    components=_components(pairs)
    words=freq["vocabulary"]; names=freq["strata"]
    lookup={w:_match_word(words,w) for a,b,_ in pairs for w in (a,b)}
    directed=_directed_profiles(workspace,generation,lookup)
    vector=_windows(directory,lookup.values())
    sets={"dev":[],"test":[]};evaluation={"dev":[],"test":[]};missing=Counter()
    coverage=defaultdict(Counter)
    for (a,b,truth),group in zip(pairs,components):
        dev=int.from_bytes(hashlib.sha256(group.encode()).digest()[:4],"little")%4==0
        split="dev" if dev else "test"
        ia,ib=lookup[a],lookup[b]
        coverage[split]["all"]+=1
        coverage[split]["baseline"]+=int(a in directed and b in directed)
        coverage[split]["window"]+=int(ia in vector and ib in vector)
        coverage[split]["common"]+=int(ia in vector and ib in vector and a in directed and b in directed)
        if a not in directed or b not in directed:
            missing[split]+=1
            continue
        base=float(directed[a]@directed[b])
        if ia not in vector or ib not in vector:
            missing[split]+=1
            evaluation[split].append((group,(a,b),truth,base,base,base,0))
            continue
        s,n=_window_pair(vector[ia],vector[ib])
        sets[split].append((group,(a,b),truth,base,float(s[0]),float(s[1]),n))
        evaluation[split].append(sets[split][-1])
    devs=[_correlation_interval(sets["dev"],j) for j in range(2)]
    choice=max(range(2),key=lambda j: (devs[j].get("rho") if devs[j].get("rho") is not None else -2))
    test=_correlation_interval(evaluation["test"],choice)
    common=_correlation_interval(sets["test"],choice) if len(sets["test"])!=len(evaluation["test"]) else test
    return {"dev":devs,"selected":("PPMI","PLMI")[choice],"test":test,"common":common,"uncovered":dict(missing),
            "total_pairs":len(pairs),"reference_url":HJ_URL,"reference_sha256":HJ_SHA256,
            "coverage":{k:dict(v) for k,v in coverage.items()},
            "baseline":"directional UD dependency profile Hellinger affinity",
            "bootstrap":"paired connected components of lexemes, 1999 draws",
            "held_out":"word connected components, SHA-256 assignment before consulting scores",
            "pair_support":"max over shared exact context cells of min(distinct support units on each side)",
            "combined":"previous + 0.5*g(pair_support)*(window_score-previous)"}


def _raw_key(generation):
    return hashlib.sha256((generation["fingerprints"]["graph"]+inspect.getsource(_canonical)
                           +inspect.getsource(_sorted_dictionary)+str(WORD_PATTERN.pattern)).encode()).hexdigest()


def _sparse_input(workspace,generation):
    from .correspondences import correspondence_path, _layer
    base=workspace.root/"tensor"/generation["id"]
    cache=workspace.root/"cache"/"enrichment-frequency"/_raw_key(generation)
    cache.mkdir(parents=True,exist_ok=True)
    path=cache/"text-coordinates.npz"
    with FileLock(str(cache/"raw.lock")):
        receipt=cache/"raw.json"
        if not receipt.exists():
            with tempfile.TemporaryDirectory(dir=cache) as tmp:
                _canonical(workspace,generation,Path(tmp))
                artifact=Path(tmp)/path.name
                digest=digest_file(artifact)
                artifact.replace(path)
                atomic_json(receipt,{"sha256":digest,"graph":generation["fingerprints"]["graph"]})
        if digest_file(path)!=json.loads(receipt.read_text(encoding="utf8"))["sha256"]:
            raise ValueError("Cached lexical coordinates failed SHA-256 verification")
    with np.load(path,allow_pickle=False) as raw:
        data={k:raw[k] for k in raw.files if k!="document_keys"}
        doc_keys=raw["document_keys"]
    if data["graph"].item()!=generation["fingerprints"]["graph"]:
        raise ValueError("Canonical lexical coordinates refer to another graph")
    flat=_load(base,"node_ids")
    n=len(flat)
    to_root=np.full(n,-1,dtype="i4");to_root[data["root_nodes"]]=np.arange(len(data["root_nodes"]))
    to_slot=np.full(n,-1,dtype="i4")
    node_tokens=_load(base.with_name(base.name+"-text"),"tokens")
    to_slot[node_tokens]=np.arange(len(node_tokens))
    to_word=np.full(n,-1,dtype="i4");to_word[data["lexeme_nodes"]]=data["lexeme_words"]
    stratum=data["stratum"]
    names=data["strata"]
    if "semontocor" not in names:
        names=np.append(names,"semontocor");data["strata"]=names
    soc_secondary=np.zeros(len(stratum),bool)
    soc_document=data["document"].copy()
    soc_has_doc=np.zeros(len(stratum),bool)
    distinct={}
    with connect(workspace.database(generation)) as db:
        for active,identifier,local,doc,pos in db.execute("""
                SELECT u.active_id,e.id,e.local_id,u.document,u.document_position
                FROM entity e INDEXED BY entity_filter CROSS JOIN text_unit u ON u.unit_id=e.id
                WHERE e.source='semontocor' AND e.kind='sentence' AND u.status='root'"""):
            axis=int(flat.searchsorted(np.void(bytes.fromhex(active))))
            row=to_root[axis]; soc_secondary[row]=identifier!=active
            if doc and pos is not None:
                code=len(doc_keys)+distinct.setdefault(doc,len(distinct))
                soc_document[row]=code;soc_has_doc[row]=True
                if not soc_secondary[row]:
                    data["document"][row]=code;data["confirmed_document"][row]=True
    dedup=names[stratum]!="amr:en-US"
    counts=Counter(); fingerprint=None
    with _layer(workspace.database(generation)) as layer:
        if layer is None and correspondence_path(workspace.database(generation)).is_file():
            raise ValueError("Installed correspondence layer is incompatible")
        if layer is not None:
            fingerprint=layer.execute("SELECT value FROM metadata WHERE key='sha256'").fetchone()[0]
            checks=layer.execute("""SELECT e.subject,e.object,p.name FROM edge e JOIN predicate p ON p.axis=e.predicate
                                    ORDER BY e.id""")
            for subject,obj,pred in checks:
                counts[pred]+=1
                if pred=="alignment:same_sentence_occurrence":
                    so,ud=to_root[subject],to_root[obj]
                    if min(so,ud)<0 or so==ud:
                        raise ValueError("Invalid sentence equivalence")
                    dedup[so]=False
                elif pred=="alignment:same_token_occurrence":
                    so,ud=to_slot[subject],to_slot[obj]
                    if min(so,ud)<0 or data["form"][so]!=data["form"][ud]:
                        raise ValueError("Invalid surface occurrence equivalence")
                elif pred=="alignment:contextual_ud_lemma":
                    slot=to_slot[subject];w=to_word[obj]
                    if min(slot,w)<0 or data["lemma"][slot] not in (-1,w):
                        raise ValueError("Conflicting contextual word assignment")
                    data["lemma"][slot]=w
    data.update(soc_secondary_root=soc_secondary,soc_document=soc_document,dedup=dedup,
                soc_confirmed_document=soc_has_doc,document_keys=np.concatenate((doc_keys,np.array(
                    [json.dumps(["semontocor",k],ensure_ascii=False) for k in distinct],dtype=str))))
    metadata={}
    for i,name in enumerate(list(names)+["ru:deduplicated"]):
        keep=dedup.copy() if name=="ru:deduplicated" else stratum==i
        confirmed=data["confirmed_document"]
        doc=data["document"]
        if name=="semontocor":
            keep|=soc_secondary;doc=soc_document;confirmed=soc_has_doc
        metadata[str(name)]={"roots":int(keep.sum()),"support_units":len(np.unique(doc[keep])),
                             "confirmed_document_roots":int((keep & confirmed).sum()),
                             "root_fallbacks":int((keep & ~confirmed).sum())}
    receipt={"strata":metadata,"shared_native_roots":int(soc_secondary.sum()),"correspondences":dict(counts),
             "correspondences_sha256":fingerprint,"raw_sha256":digest_file(path),"reference_strata":"UD only",
             "documents":"source-local confirmed document ID; a single sentence/text field when unavailable"}
    return data,receipt


def _form_dictionary(pack):
    allowed=np.array([s.startswith("ud:") for s in pack["strata"]])[pack["stratum"]]
    valid=allowed[pack["root"]] & (pack["form"]>=0) & (pack["lemma"]>=0)
    n=len(pack["vocabulary"])
    low=np.full(n,n,"i4");high=np.full(n,-1,"i4")
    np.minimum.at(low,pack["form"][valid],pack["lemma"][valid])
    np.maximum.at(high,pack["form"][valid],pack["lemma"][valid])
    return np.where(low==high,low,-1).astype("i4"),int(((low<n)&(low!=high)).sum())


def _clean_forms(workspace,generation):
    sid=generation["inputs"]["snapshots"].get("ud")
    published={}
    checked={};typos=0
    if not sid:
        return published,{"files":checked,"excluded_typos":typos}
    path,manifest=workspace.snapshot("ud",sid)
    for info in sorted(manifest["files"],key=lambda x:x["path"]):
        name=Path(info["path"])
        if "not-to-release" in name.parts or not name.match("ru_*-ud-*.conllu"):
            continue
        h=hashlib.sha256()
        with safe_target(path/"payload",info["path"]).open("rb") as f:
            for line in f:
                h.update(line)
                if not line[:1].isdigit():
                    continue
                fields=line.decode("utf8").rstrip("\r\n").split("\t")
                if len(fields)!=10 or not fields[0].isdecimal():
                    continue
                if "Typo=Yes" in fields[5].split("|"):
                    typos+=1
                    continue
                if fields[2] in ("","_"):
                    continue
                word,lemma=lexical_key(fields[1]),lexical_key(fields[2])
                if published.setdefault(word,lemma)!=lemma:
                    published[word]=None
        if h.hexdigest()!=info["sha256"]:
            raise ValueError(f"Pinned UD file changed: {info['path']}")
        checked[info["path"]]=h.hexdigest()
    return published,{"files":checked,"excluded_typos":typos,"snapshot":sid}


def _certify(vocabulary,mapping,published):
    result=mapping.copy()
    counts=Counter();examples=[]
    for i in np.flatnonzero(mapping>=0):
        w,lemma=str(vocabulary[i]),str(vocabulary[mapping[i]])
        if w not in published:
            reason="absent_from_clean_forms"
        elif published[w] is None:
            reason="ambiguous_in_clean_forms"
        elif published[w]!=lemma:
            reason="conflicting_clean_lemma"
        else:
            reason="verified"
        counts[reason]+=1
        if reason!="verified":
            result[i]=-1
            if len(examples)<8:
                examples.append({"form":w,"projection":lemma,"reason":reason})
    return result,{"counts":dict(counts),"examples":examples}


def _lexicon(pack,frequency,meta,directory,published):
    n=len(pack["vocabulary"]); labels=pack["vocabulary"]
    names=frequency["strata"]
    active=np.array([k.startswith("ud:") for k in names])
    docs=sum(meta["strata"][str(k)]["support_units"] for k in names[active])
    forms,ambig=_form_dictionary(pack)
    forms,checks=_certify(labels,forms,published)
    result={"vocabulary":labels,"unique_lemma":forms,"graph":pack["graph"],"documents":np.asarray(docs)}
    for field in ("form","lemma"):
        supp=frequency[field+"_support"][active].sum(axis=0).astype("u4")
        result[field+"_support"]=supp
        result[field+"_idf"]=np.log1p((docs-supp.astype(float)+.5)/(supp+.5))
    np.savez_compressed(directory/"scoring-vocabulary.npz",**result)
    return result,{"ambiguous_projected_forms":ambig,**checks}


def _prior(scorer, names, field):
    vocab=scorer["vocabulary"];result={}
    for w in names:
        idx=_match_word(vocab,w)
        if idx>=0:
            supp=int(scorer[field+"_support"][idx])
            if supp:
                result[w]=(supp,float(scorer[field+"_idf"][idx]))
    return result


FREQUENCY_NAMES=("binary_form","tfidf_form","bm25_form","binary_lemma","tfidf_lemma","bm25_lemma")


def _frequency_trial(rows,scorer,need,scenario):
    voc=scorer["vocabulary"];lm=scorer["unique_lemma"]
    lmap={}
    for word in need:
        i=_match_word(voc,word)
        if i>=0 and lm[i]>=0:
            lmap[word]=str(voc[lm[i]])
    form, skipped=_massive_scores(rows,_prior(scorer,need,"form"),same_scenario=scenario)
    lemma,_=_massive_scores(rows,_prior(scorer,set(lmap.values()),"lemma"),same_scenario=scenario,lemmas=lmap)
    sets={}
    for split in form:
        lem_by_id={r[1]:r for r in lemma[split]}
        sets[split]=[(*r,*lem_by_id[r[1]][3:],lem_by_id[r[1]][2]) for r in form[split]]
    return sets,skipped


def _selection_rows(rows,j):
    return [(*r[:2],r[-1] if j>=3 else r[2],*r[3:-1]) for r in rows]


def _specific_frequency_ci(rows,j):
    """Isolate weighting from changes in lexical representation."""
    comparator=6 if j>=3 else 3
    groups=defaultdict(list)
    for r in rows:
        groups[r[0]].append(r[j+3]-r[comparator])
    deltas=np.array([np.mean(v) for _,v in sorted(groups.items())])
    indices=np.random.default_rng(20261207).integers(len(deltas),size=(BOOT,len(deltas)))
    return {"comparator":FREQUENCY_NAMES[comparator-3],"delta":float(deltas.mean()),
            "ci95":_pct_interval(deltas[indices].mean(axis=1))}


def _decision(ci):
    if not ci: return "inconclusive"
    if ci[0]>0: return "accept"
    if ci[1]<=0: return "reject"
    return "inconclusive"


def _limited_decision(metrics):
    global_decision=_decision(metrics["test"].get("ci95"))
    if global_decision=="accept":
        return global_decision,None
    dev=metrics["dev"][int(metrics["selected"]=="PLMI")].get("support_bins",{})
    intervals=((0,0),(1,2),(3,9),(10,29),(30,None))
    for name,interval in reversed(list(zip(BINS,intervals))):
        d=dev.get(name,{})
        if d.get("combined") is None or d.get("baseline") is None or d["combined"]<=d["baseline"]:
            continue
        c=metrics["test"]["support_bins"][name]
        ci,overall=c["simultaneous_ci"],c["overall_ci_with_fallback"]
        if c["groups"]>=2 and ci and overall and ci[0]>0 and overall[0]>=-.01:
            return "accept",[list(interval)]
    return global_decision,None


def _count_probe(pack,meta,frequency):
    word=_match_word(pack["vocabulary"],"купить")
    if word<0:
        return {"status":"absent"}
    ud=np.array([str(x).startswith("ud:") for x in frequency["strata"]])
    hits=int(frequency["lemma_tf"][ud,word].sum()); roots=int(frequency["lemma_root_df"][ud,word].sum())
    check=(pack["lemma"]==word)&np.array([x.startswith("ud:") for x in pack["strata"]])[pack["stratum"][pack["root"]]]
    if (hits,roots)!=(int(check.sum()),len(np.unique(pack["root"][check]))):
        raise ValueError("Canonical lexical TF/DF disagrees with text matrix")
    return {"lemma":"купить","strata":"UD","occurrences":hits,"distinct_sentences":roots,
            "support_units":int(frequency["lemma_support"][ud,word].sum())}


def build_frequency(workspace,generation,stage,directory):
    if stage not in (1,3):
        raise ValueError("Expected stage 1 or 3")
    directory=Path(directory)
    directory.mkdir(exist_ok=True,parents=True)
    pack,metadata=_sparse_input(workspace,generation)
    _frequency_arrays(pack,directory)
    with np.load(directory/"frequencies.npz",allow_pickle=False) as frequency:
        published,pinned=_clean_forms(workspace,generation)
        scorer,checks=_lexicon(pack,frequency,metadata,directory,published)
        probe=_count_probe(pack,metadata,frequency)
    audit={**metadata,"form_verification":checks,"verified_UD":pinned,"count_probe":probe,
           "support_bins":list(BINS),"post_normalization":"g(n)=n²/(n²+100)"}
    result={"stage":stage,"scope":"all","accepted_support":None,"status":"ok","audit":audit,"metrics":{},
            "artifacts":[],"decision":"inconclusive","diagnostics":[]}
    if stage==1:
        rows,reference=_massive_rows(workspace,generation)
        if not rows:
            result["diagnostics"].append("MASSIVE gold unavailable")
        else:
            need={w for r in rows for w in _ngrams(r["utt"])}
            print("Evaluating global MASSIVE candidates",flush=True)
            main,skipped=_frequency_trial(rows,scorer,need,False)
            if main["dev"] and main["test"]:
                # Choose once on official dev before looking at test metrics.
                dev=[float(np.mean(list(_cluster_means(main["dev"],i+3).values()))) for i in range(6)]
                choice=max((1,2,4,5),key=lambda j:dev[j])
                test=_macro_result(_selection_rows(main["test"],choice),choice,FREQUENCY_NAMES)
                isolate=_specific_frequency_ci(main["test"],choice)
                scope,other_skipped=_frequency_trial(rows,scorer,need,True)
                result["metrics"]={"primary":"macro-intent MAP, all train candidates","global_test":test,
                   "global_dev":dict(zip(FREQUENCY_NAMES,dev)),"selected":FREQUENCY_NAMES[choice],
                   "same_scenario":_macro_result(_selection_rows(scope["test"],choice),choice,FREQUENCY_NAMES),
                   "frequency_effect_same_representation":isolate,"reference":reference,
                   "skipped_no_contrast":{"global":skipped,"same_scenario":other_skipped}}
                result["decision"]=_decision(test.get("ci95")) if isolate["ci95"][0]>0 else "inconclusive"
                result["diagnostics"]=["Form and uniquely resolved lemma representations compared on dev",
                                       "Cosine TF-IDF and bounded BM25 compared on dev; selected pipeline fixed on test"]
                result["artifacts"]=["frequencies.npz","scoring-vocabulary.npz"]
                lengths={tuple(_ngrams(r["utt"])) for r in rows if r["partition"]=="train"}
                avgdl=float(np.mean([len(bag) for bag in lengths if bag]))
                atomic_json(directory/"frequency-choice.json",{"selected":FREQUENCY_NAMES[choice],"avgdl":avgdl})
                result["artifacts"].append("frequency-choice.json")
            else:
                result["diagnostics"].append("MASSIVE split lacks gold positives and negatives")
    else:
        key=hashlib.sha256((inspect.getsource(_window_arrays)+inspect.getsource(_window_cells)+inspect.getsource(_sparse_input)
             +metadata["raw_sha256"]+str(metadata["correspondences_sha256"])).encode()).hexdigest()
        cache=workspace.root/"cache"/"enrichment-frequency"/"windows"/key
        cache.mkdir(parents=True,exist_ok=True)
        with FileLock(str(cache/"window.lock")):
            receipt=cache/"files.json"
            if not receipt.is_file():
                files=_window_arrays(pack,cache)
                atomic_json(receipt,{f:digest_file(cache/f) for f in files})
            files=json.loads(receipt.read_text(encoding="utf8"))
            for f,expected in files.items():
                if digest_file(cache/f)!=expected:
                    raise ValueError("Window cache checksum mismatch")
                shutil.copyfile(cache/f,directory/f)
        with np.load(directory/"frequencies.npz",allow_pickle=False) as freq:
            try:
                metrics=_eval_windows(workspace,generation,directory,freq)
            except OSError as exc:
                result["diagnostics"].append("RUSSE unavailable: "+str(exc))
            else:
                result["metrics"]=metrics
                result["decision"],result["accepted_support"]=_limited_decision(metrics)
                if result["accepted_support"]:
                    result["scope"]="support "+str(result["accepted_support"])
                result["diagnostics"]=["PPMI and PLMI compared on dev word groups; statistical association attenuated after row normalization"]
                result["artifacts"]=list(sorted(files))+["scoring-vocabulary.npz","window-choice.json"]
                atomic_json(directory/"window-choice.json",{"selected":metrics["selected"]})
    atomic_json(directory/"build-result.json",result)
    return result


def score_probes(workspace,generation,stage,directory,triplets,*,with_support=False):
    """A bounded signed margin per fixed text triplet; unknown input yields None."""
    directory=Path(directory)
    unavailable={r["id"]:({"margin":None,"support":0} if with_support else None) for r in triplets}
    choice_path=directory/("frequency-choice.json" if stage==1 else "window-choice.json")
    if not choice_path.exists():
        return unavailable
    choice=json.loads(choice_path.read_text(encoding="utf8"))
    selected=choice["selected"]
    texts=sorted({r[k] for r in triplets for k in ("anchor","positive","negative")})
    bags={t:Counter(_ngrams(t)) for t in texts}
    need={w for bag in bags.values() for w in bag}
    with np.load(directory/"scoring-vocabulary.npz",allow_pickle=False) as f:
        if f["graph"].item()!=generation["fingerprints"]["graph"]:
            raise ValueError("Frequency scoring vocabulary graph mismatch")
        words=f["vocabulary"];lm=f["unique_lemma"]
        field="lemma" if selected.endswith("_lemma") or stage==3 else "form"
        mapped={}
        for w in need:
            i=_match_word(words,w)
            if i>=0 and (field=="form" or lm[i]>=0):
                mapped[w]=w if field=="form" else str(words[lm[i]])
        prior=_prior(f,set(mapped.values()),field)
    normalized={t:Counter(mapped.get(w,"?"+w) for w in _ngrams(t)) for t in texts}
    profiles=None
    if stage==3:
        idx={w:_match_word(words,w) for w in prior}
        profiles=_windows(directory,idx.values())
    def score(a,b):
        ba,bb=normalized[a],normalized[b]
        va,vb=[sorted(w for w in bag if w in prior) for bag in (ba,bb)]
        if not va or not vb:
            return None,0
        if stage==1:
            binary,tf,bm=_bag_scores(ba,[bb],prior,avgdl=choice["avgdl"])
            column=0 if selected.startswith("binary") else (1 if selected.startswith("tfidf") else 2)
            value=(binary,tf,bm)[column][0]
            overlap=ba.keys() & bb.keys()
            n=max((prior.get(w,(0,0))[0] for w in overlap),default=0)
            return float(binary[0]+_weight(n)*(value-binary[0])),n
        vals=[_window_pair(profiles[idx[x]],profiles[idx[y]])
              for x in va for y in vb if idx[x] in profiles and idx[y] in profiles]
        if not vals:
            return None,0
        n=max(n for _,n in vals)
        return float(np.mean([v[int(selected=="PLMI")] for v,_ in vals])),n
    out={}
    for row in triplets:
        (pos,np_), (neg,nn)=score(row["anchor"],row["positive"]),score(row["anchor"],row["negative"])
        margin=None if pos is None or neg is None else pos-neg
        # One attested contrast against a lexically disjoint foil can support the margin.
        n=max(np_,nn) if margin is not None else 0
        out[row["id"]]={"margin":margin,"support":n} if with_support else margin
    return out


probe_frequency=score_probes
