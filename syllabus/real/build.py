"""Build the real-text task from 2WikiMultihopQA (dev split).

Every kept question is a two-step question over two real Wikipedia paragraphs:

    "Who is the mother of the director of film X?"   X --director--> Y --mother--> Z

The dataset gives the two base facts as triples and points at the Wikipedia sentence that states each.
From that we write, for every question, the same knowledge in two ways:

  * prose:  the original Wikipedia sentence (or whole paragraph) under its article title, untouched;
  * roles:  each fact as a question cut off right after the fact (the winning format of the invented worlds).

Filters (all applied before any training run, none looks at a model):
  1. two-step questions only (types compositional and inference), exactly two facts and two supporting sentences;
  2. the middle entity Y appears word for word in the first supporting sentence and the answer Z word for word
     in the second, so the prose really does state both facts in the same words the exam expects;
  3. the article title of X appears in the question (case-insensitively); the question is rewritten to use the
     title's own casing, so the prose arms see the same name in the question and in the article;
  4. no contradictions: one Y per (X, relation), one article per Y, one Z per (Y, relation), one answer per question;
  5. each supporting sentence at most MAX_UNIT tokens, and question + both sentences + answer fit in MAX_SEQ tokens,
     so the recitation baseline can always write its whole answer;
  6. held-out questions whose conclusion (X together with Z) shows up in any training text of any arm are dropped.

usage: python build.py path/to/dev.json out.json
"""
import collections, json, re, sys, zlib

import tiktoken

MAX_UNIT, CHUNK, MAX_SEQ = 150, 220, 384
enc = tiktoken.get_encoding("gpt2")


def h(s):
    return zlib.crc32(s.encode("utf-8"))


def ntok(s):
    return len(enc.encode(s))


def chunks(title, sents):
    """A paragraph as consecutive-sentence pieces of at most CHUNK tokens, each under the article title."""
    out, cur = [], []
    for s in sents:
        if cur and ntok(" ".join(cur + [s])) > CHUNK:
            out.append(title + "\n" + " ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(title + "\n" + " ".join(cur))
    return out


def main(src, dst):
    raw = json.load(open(src, encoding="utf-8"))
    drop = collections.Counter()
    qs = []
    for x in raw:
        if x["type"] not in ("compositional", "inference"):
            continue
        ev, sf = x["evidences"], x["supporting_facts"]
        if len(ev) != 2 or len(sf) != 2:
            drop["not two facts"] += 1
            continue
        (e1, r1, e2), (e2b, r2, e3) = ev
        if e2 != e2b or e3 != x["answer"]:
            drop["triples do not chain to the answer"] += 1
            continue
        ctx = {t: s for t, s in x["context"]}
        pick = None
        for a, b in ((0, 1), (1, 0)):
            (ta, ia), (tb, ib) = sf[a], sf[b]
            if ta != tb and ta in ctx and tb in ctx and ia < len(ctx[ta]) and ib < len(ctx[tb]) \
                    and e2 in ctx[ta][ia] and e3 in ctx[tb][ib]:
                pick = (ta, ia, tb, ib)
                break
        if not pick:
            drop["fact not word for word in its sentence"] += 1
            continue
        t1, i1, t2, i2 = pick
        m = re.search(re.escape(t1), x["question"], flags=re.I)
        if not m or len(t1) < 4:
            drop["title not in question"] += 1
            continue
        q = x["question"][:m.start()] + t1 + x["question"][m.end():]
        q_some = x["question"][:m.start()] + "someone" + x["question"][m.end():]
        s1, s2 = ctx[t1][i1].strip(), ctx[t2][i2].strip()
        u1, u2 = t1 + "\n" + s1, t2 + "\n" + s2
        if ntok(u1) > MAX_UNIT or ntok(u2) > MAX_UNIT or ntok(q) + ntok(u1) + ntok(u2) + ntok(e3) + 12 > MAX_SEQ:
            drop["sentence too long"] += 1
            continue
        qs.append(dict(id=x["_id"], type=x["type"], q=q, q_some=q_some, t1=t1, t2=t2, e2=e2, r1=r1, r2=r2, ans=e3,
                       u1=u1, u2=u2, p1=chunks(t1, [s.strip() for s in ctx[t1]]), p2=chunks(t2, [s.strip() for s in ctx[t2]])))

    # 4. contradictions
    def clash(key, val):
        seen = collections.defaultdict(set)
        for x in qs:
            seen[key(x)].add(val(x))
        return {k for k, v in seen.items() if len(v) > 1}
    bad_q = clash(lambda x: x["q"], lambda x: (x["e2"], x["ans"]))
    bad_1 = clash(lambda x: (x["t1"], x["r1"]), lambda x: (x["e2"], x["t2"]))
    bad_e = clash(lambda x: x["e2"], lambda x: x["t2"])
    bad_2 = clash(lambda x: (x["e2"], x["r2"]), lambda x: x["ans"])
    bad_s = clash(lambda x: x["q_some"] + "|" + x["e2"], lambda x: x["ans"])
    keep, seen_q = [], set()
    for x in qs:
        if x["q"] in bad_q or (x["t1"], x["r1"]) in bad_1 or x["e2"] in bad_e or (x["e2"], x["r2"]) in bad_2 \
                or x["q_some"] + "|" + x["e2"] in bad_s:
            drop["contradiction"] += 1
        elif x["q"] in seen_q:
            drop["duplicate question"] += 1
        else:
            seen_q.add(x["q"])
            keep.append(x)
    qs = keep

    # split by the first article, so a held-out X never appears in any worked question
    for x in qs:
        k = h("real:" + x["t1"]) % 10
        x["split"] = "val" if k == 0 else "final" if k == 1 else "train"

    # 6. the conclusion of a held-out question must not be readable from any single training text
    texts = set()
    for x in qs:
        texts.update(x["p1"]), texts.update(x["p2"])
        texts.update((x["u1"], x["u2"], x["q_some"] + " " + x["e2"] + " " + x["ans"]))
        if x["split"] == "train":
            texts.add(x["q"] + " " + x["e2"] + " " + x["ans"])
    texts = list(texts)
    keep = []
    for x in qs:
        if x["split"] != "train" and any(x["t1"] in t and x["ans"] in t for t in texts):
            drop["held-out conclusion readable in one text"] += 1
        else:
            keep.append(x)
    qs = keep

    # does a worked training question already show the second fact of a held-out question?
    shown = {(x["e2"], x["r2"]) for x in qs if x["split"] == "train"}
    for x in qs:
        x["second_fact_worked"] = x["split"] != "train" and (x["e2"], x["r2"]) in shown

    vocab = set()
    for x in qs:
        for t in [x["q"], " " + x["e2"], " " + x["ans"], x["q_some"], "\n" + x["u1"], "\n" + x["u2"], x["u1"], x["u2"]] + x["p1"] + x["p2"]:
            vocab.update(enc.encode(t))
    stats = dict(
        source_questions=len(raw), dropped=dict(drop), kept=len(qs),
        split=dict(collections.Counter(x["split"] for x in qs)),
        types=dict(collections.Counter(x["type"] for x in qs)),
        relation_pairs=len({(x["r1"], x["r2"]) for x in qs}),
        distinct_first_articles=len({x["t1"] for x in qs}), distinct_middle_entities=len({x["e2"] for x in qs}),
        sentence_units=len({u for x in qs for u in (x["u1"], x["u2"])}),
        paragraph_units=len({u for x in qs for u in x["p1"] + x["p2"]}),
        tokens_sentence_units=sum(ntok(u) for u in {u for x in qs for u in (x["u1"], x["u2"])}),
        tokens_paragraph_units=sum(ntok(u) for u in {u for x in qs for u in x["p1"] + x["p2"]}),
        tokens_role_lessons=sum(ntok(x["q"]) + ntok(" " + x["e2"]) + ntok(x["q_some"]) + ntok(" " + x["e2"]) + ntok(" " + x["ans"]) for x in qs),
        heldout_with_second_fact_worked=sum(x["second_fact_worked"] for x in qs),
        vocab=len(vocab),
    )
    json.dump(dict(stats=stats, vocab=sorted(vocab), questions=qs), open(dst, "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
