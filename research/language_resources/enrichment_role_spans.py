"""Conservative character offsets for scoped facts. Unknown spans stay explicitly masked."""

from collections import Counter, defaultdict
import json
import re
import unicodedata

import numpy as np
import penman
from penman.models.amr import model as amr_model
from penman.surface import alignments, role_alignments

from .queries import connect
from .text_projection import LOT, slot_coordinates
from .warehouse import stable_id


def _surface(text):
    return " ".join(unicodedata.normalize("NFC",text).split())


def amr_witnesses(text,annotation,raw_graph,token_basis=None):
    """Ground variables by explicit PENMAN alignment or one unique annot_utt / :name witness."""
    graph=penman.decode(raw_graph,model=amr_model)
    graphname={s:c for s,_,c in graph.instances()}
    attrs=defaultdict(dict)
    owner=defaultdict(list)
    for s,r,o in graph.triples:
        if r==":name" and graphname.get(o)=="name":
            owner[o].append(s)
        elif match:=re.fullmatch(r":op([1-9][0-9]*)",r):
            try: word=json.loads(o)
            except (ValueError,TypeError): continue
            if isinstance(word,str): attrs[s][int(match[1])]=word
    names=defaultdict(list)
    for name,ops in attrs.items():
        if set(ops)==set(range(1,len(ops)+1)) and len(owner.get(name,()))==1:
            names[_surface(" ".join(ops[i] for i in sorted(ops)))].append((owner[name][0],name))
    coordinates=slot_coordinates(annotation,text)
    slots=defaultdict(list)
    for match in LOT.finditer(annotation):
        value=_surface(match[2])
        slots[value].append((match,coordinates.get(match.start())))
    evidence=defaultdict(list)
    for value,witnesses in slots.items():
        if len(witnesses)!=1 or len(names.get(value,()))!=1: continue
        match,span=witnesses[0]
        if span and value and _surface(text[slice(*span)])==value:
            variable,name=names[value][0]
            evidence[variable].append({"span":list(span),"basis":"unique_annot_utt_slot_and_name_ops",
                "variable":variable,"name_variable":name,"slot_type":match[1].strip(),
                "annotation_offset":match.start(),"surface":text[slice(*span)]})
    explicit=alignments(graph)
    explicit_roles=role_alignments(graph)
    role_proof={}
    basis=token_basis or graph.metadata.get("tok")
    if isinstance(basis,str): basis=basis.split()
    words=list(re.finditer(r"\S+",text))
    if basis and [w.group() for w in words]==basis:
        def interval(alignment):
            seq=alignment.indices
            if seq and 0<=seq[0]<=seq[-1]<len(words) and list(seq)==list(range(seq[0],seq[-1]+1)):
                lo,hi=words[seq[0]].start(),words[seq[-1]].end()
                return {"span":[lo,hi],"token_indices":list(seq),"surface":text[lo:hi]}
        for triple,alignment in explicit.items():
            proof=interval(alignment)
            if proof and triple[1]==":instance":
                evidence[triple[0]].append({**proof,"basis":"explicit_penman_instance_alignment","variable":triple[0]})
        for triple,alignment in explicit_roles.items():
            proof=interval(alignment)
            if proof: role_proof[triple]={**proof,"basis":"explicit_penman_role_alignment"}
    verified={key:items for key,items in evidence.items() if len({tuple(it["span"]) for it in items})==1}
    return graph,verified,role_proof


def role_spans(database,ids,vocab,facts,owners,amr_mapping):
    pred=vocab["predicate"]; by_pred={p:i for i,p in enumerate(pred)}
    def code(key):
        raw=np.void(bytes.fromhex(key));pos=int(ids.searchsorted(raw))
        return pos if pos<len(ids) and ids[pos]==raw else -1
    def stable(nodes):
        return [ids[n].tobytes().hex() for n in nodes]
    def chunks(items):
        for start in range(0,len(items),400): yield items[start:start+400]
    spans=np.full((len(facts),4,2),-1,dtype="<i4") # context, event, role marker, participant
    span_roots=np.full((len(facts),4),-1,dtype="<i4")
    node_proof={};relation_proof={};root_bounds={};witnesses={}
    with connect(database) as db:
        # FB schema owners are abstract; only text roots with explicit basis coordinates receive a span.
        for batch in chunks(np.unique(owners[facts[:,4]<2])):
            marks=",".join("?" for _ in batch)
            for key,lo,hi in db.execute(f"""SELECT r.id,u.start,u.end FROM text_root r
                       JOIN text_unit u ON u.unit_id=r.basis_id WHERE r.id IN ({marks})""",stable(batch)):
                if lo==0 and hi is not None and hi>0: root_bounds[code(key)]=(lo,hi)
        if "framebank:example_text" in by_pred:
            for key,root in db.execute("""SELECT subject_id,object_id FROM graph_relation INDEXED BY graph_source
                                          WHERE source='framebank' AND predicate='framebank:example_text'"""):
                row=db.execute("SELECT length(label) FROM graph_entity WHERE id=?",(root,)).fetchone()
                if row and row[0]: node_proof[key]=(code(root),[0,row[0]],"framebank_example_text")
            for batch in chunks(np.unique(facts[facts[:,4]==3,2])):
                marks=",".join("?" for _ in batch)
                for key,root,lo,hi,status,value,text in db.execute(f"""SELECT u.unit_id,u.root_id,u.start,u.end,
                    u.status,e.label,r.label FROM text_unit u JOIN entity e ON e.id=u.unit_id
                    JOIN graph_entity r ON r.id=u.root_id WHERE u.unit_id IN ({marks})
                    AND u.status IN ('single','group')""",stable(batch)):
                    if lo is not None and hi is not None and _surface(text[lo:hi])==_surface(value):
                        node_proof[key]=(code(root),[lo,hi],"framebank_grounded_"+status)
        for key,local,text,encoded in db.execute("""SELECT id,local_id,label,attributes FROM entity INDEXED BY entity_filter
                                      WHERE source='amr' AND kind='sentence'"""):
            attrs=json.loads(encoded); raw=attrs["raw"]
            graph_text=attrs.get("localized_amr") or raw.get("raw_amr")
            if not graph_text: continue
            graph,grounded,role_markers=amr_witnesses(text,raw.get("annot_utt",""),graph_text,raw.get("tokens"))
            root=code(key)
            if root<0: continue
            source=[list(r) for r in db.execute("""SELECT file,record,rule FROM entity_evidence
                      WHERE entity_id=? AND source='amr' ORDER BY file,record,rule""",(key,))]
            def identifier(variable):
                return stable_id("amr","amr","semantic_node",local+"/"+variable)
            for var,proof in grounded.items():
                node=identifier(var)
                if code(node)>=0:
                    node_proof[node]=(root,proof[0]["span"],proof[0]["basis"])
                    witnesses[node]={"root":key,"locale":raw.get("locale"),"records":source,"proofs":proof}
            for number,(s,r,o) in enumerate(graph.triples):
                proof=role_markers.get((s,r,o))
                p=amr_mapping.get(r[1:],"amr:"+r[1:])
                if proof and p in by_pred:
                    target=(identifier(o) if o in graph.variables() else
                            stable_id("amr","amr","literal",local+"/literal/"+str(number)))
                    endpoints=(code(identifier(s)),by_pred[p],code(target))
                    if min(endpoints)>=0:
                        relation_proof[endpoints]=(root,proof["span"],proof["basis"])
                        witnesses["role/" + "/".join(map(str,endpoints))]={"root":key,"records":source,"proof":proof}
    numeric={code(key):value for key,value in node_proof.items()}
    bases=Counter()
    for i,(s,p,o,_,scope) in enumerate(facts):
        root=int(owners[i])
        if root in root_bounds:
            spans[i,0]=root_bounds[root];span_roots[i,0]=root
        elif scope==3 and root in numeric and numeric[root][2]=="framebank_example_text":
            span_roots[i,0],spans[i,0],_=numeric[root]
        for col,item in ((1,numeric.get(s)),(2,relation_proof.get((s,p,o))),(3,numeric.get(o))):
            if item and item[2]!="framebank_example_text":
                span_roots[i,col],spans[i,col],basis=item
                bases[basis]+=1
    presence=span_roots>=0
    return {"bounds":spans,"root":span_roots,"present":presence},witnesses,{
        "columns":["context_text","event_mention","role_marker","participant_mention"],
        "known_per_column":list(map(int,presence.sum(axis=0))),"uses_by_evidence":dict(bases),
        "offsets":"half-open Unicode character offsets; separate text-root index per span; -1 and mask=false are unknown",
        "geometric_binding":"SemOntoCor semantic nodes lack an explicit text-fragment binding in the active graph."}
