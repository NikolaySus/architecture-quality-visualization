"""Remove previously seen question groups before comparing either BM25 ranker."""

from collections import Counter, defaultdict
from dataclasses import replace
from hashlib import sha256
import json
import unicodedata

from .task_data import MODULE, _normal


def canonical(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join("".join(c if c.isalnum() else " " for c in text).split())


def _similar_pairs(texts):
    """Exact set-Jaccard >= 4/5 via a common global ordering of trigram prefixes."""
    grams = {}
    for text in texts:
        padded = " " + text + " "
        grams[text] = {padded[i : i + 3] for i in range(len(padded) - 2)}
    frequency = Counter(g for group in grams.values() for g in group)
    index = defaultdict(list)
    for text, group in grams.items():
        prefix_size = len(group) - (4 * len(group) + 4) // 5 + 1
        prefix = sorted(group, key=lambda g: (frequency[g], g))[:prefix_size]
        for other in {t for g in prefix for t in index[g]}:
            prior = grams[other]
            if 5 * min(len(group), len(prior)) < 4 * max(len(group), len(prior)):
                continue
            overlap = len(group & prior)
            if 9 * overlap >= 4 * (len(group) + len(prior)):
                yield text, other
        for g in prefix:
            index[g].append(text)


def independent_groups(original, external, *, rubq_test=None):
    if rubq_test is None:
        rubq_test = json.loads((MODULE / "evidence/RuBQ_2.0_test.json").read_bytes())
    rubq_native = defaultdict(set)
    for row in rubq_test:
        rubq_native[_normal(row["question_text"])].add("rubq.uid/" + str(row["uid"]))

    parents = {}

    def root(k):
        parents.setdefault(k, k)
        while parents[k] != k:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    def join(a, b):
        a, b = root(a), root(b)
        parents[max(a, b)] = min(a, b)

    text_nodes = set()
    for historical, tasks in ((True, original), (False, external)):
        for name, task in tasks.items():
            for q in task.queries:
                text = canonical(q.text)
                if not text:
                    raise ValueError(f"Empty normalized question {name}/{q.qid}")
                node = "text/" + text
                text_nodes.add(text)
                words = set(text.split())
                if len(words) >= 4:
                    join(node, "word-set/" + " ".join(sorted(words)))
                if historical:
                    join(node, "old/" + q.group)
                    if name.startswith("RuBQ"):
                        for uid in rubq_native[_normal(q.text)]:
                            join(node, "native/" + uid)
                    if name == "MIRACLRetrievalHardNegatives.v2":
                        join(node, "native/miracl.ru.native/" + q.qid)
                else:
                    join(node, "native/" + q.group)
    for left, right in _similar_pairs(sorted(text_nodes)):
        join("text/" + left, "text/" + right)

    members = defaultdict(list)
    for key in parents:
        members[root(key)].append(key)
    blocked = {r for r, keys in members.items() if any(k.startswith("old/") for k in keys)}
    ids = {r: sha256("\n".join(sorted(keys)).encode()).hexdigest() for r, keys in members.items()}
    result, audit = {}, {}
    for name, task in external.items():
        eligible, excluded = [], []
        for q in task.queries:
            r = root("text/" + canonical(q.text))
            if r in blocked:
                excluded.append(
                    {
                        "qid": q.qid,
                        "native": q.group,
                        "cycle_one_groups": sorted(k[4:] for k in members[r] if k.startswith("old/")),
                    }
                )
            else:
                eligible.append(replace(q, group=ids[r], split="external"))
        if not eligible:
            raise ValueError(f"No fresh question group remains for {name}")
        audit[name] = {
            "before": len(task.queries),
            "excluded": excluded,
            "kept": len(eligible),
            "groups": len({q.group for q in eligible}),
        }
        result[name] = replace(task, queries=tuple(eligible))
    return result, audit
