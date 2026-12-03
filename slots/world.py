"""Invented-people world for the Slots kill test (rules in PREREG.md).

Builds a token stream of biographies and question-answer lines, and the exam.
Deterministic for a given seed. Word-level tokens.
"""
import random, zlib
import numpy as np

ATTRS = ["city", "year", "employer", "university", "major"]
SIZES = {"city": 200, "year": 100, "employer": 300, "university": 150, "major": 100}
PREFIX = {"city": "c", "employer": "e", "university": "u", "major": "m"}

BIO = {
    "city": ["{N} was born in {V} .", "{N} came into the world in {V} .", "the birthplace of {N} is {V} .",
             "{N} first saw the light in {V} .", "{N} is a native of {V} .", "the home town of {N} is {V} ."],
    "year": ["{N} was born in the year {V} .", "the birth year of {N} is {V} .", "{N} entered life in {V} .",
             "{N} has been alive since {V} .", "{N} arrived on earth in {V} .", "the year {N} was born was {V} ."],
    "employer": ["{N} works for {V} .", "{N} is employed at {V} .", "the employer of {N} is {V} .",
                 "{N} earns a living at {V} .", "{N} has a job with {V} .", "{N} draws a salary from {V} ."],
    "university": ["{N} studied at {V} .", "{N} graduated from {V} .", "the university of {N} was {V} .",
                   "{N} took a degree at {V} .", "{N} attended {V} .", "{N} went to college at {V} ."],
    "major": ["{N} majored in {V} .", "the field of study of {N} was {V} .", "{N} specialised in {V} .",
              "{N} earned a degree in {V} .", "{N} focused studies on {V} .", "the subject {N} chose was {V} ."],
}
QA_TRAIN = {
    "city": ["question : where was {N} born ? answer : {V}", "question : what is the birth city of {N} ? answer : {V}"],
    "year": ["question : when was {N} born ? answer : {V}", "question : what year was {N} born ? answer : {V}"],
    "employer": ["question : who employs {N} ? answer : {V}", "question : where does {N} work ? answer : {V}"],
    "university": ["question : where did {N} study ? answer : {V}", "question : which university did {N} attend ? answer : {V}"],
    "major": ["question : what did {N} major in ? answer : {V}", "question : what was the field of study of {N} ? answer : {V}"],
}
QA_EXAM = {
    "city": ["question : in which city did {N} come into the world ? answer : {V}",
             "question : which city is {N} from by birth ? answer : {V}"],
    "year": ["question : in what year did {N} enter life ? answer : {V}",
             "question : which year is the birth year of {N} ? answer : {V}"],
    "employer": ["question : which company pays {N} ? answer : {V}", "question : for whom does {N} work ? answer : {V}"],
    "university": ["question : where did {N} get a degree ? answer : {V}",
                   "question : which school did {N} graduate from ? answer : {V}"],
    "major": ["question : what subject did {N} specialise in ? answer : {V}",
              "question : which field did {N} focus on ? answer : {V}"],
}
BINS = [1, 2, 4, 8, 16, 32, 64, 128, 320]
PEOPLE = [1000, 1000, 1000, 1000, 500, 250, 125, 64, 48]


def value_word(a, i):
    return f"y{1900 + i}" if a == "year" else f"{PREFIX[a]}{i}"


def fill(t, name, v):
    return t.replace("{N}", name).replace("{V}", v).split()


def build(seed=0, scale=1):
    rng = random.Random(seed)
    people = []  # dict(name, attrs, sightings, role)
    names = set()
    for b, n in zip(BINS, PEOPLE):
        for _ in range(n * scale):
            while True:
                nm = f"f{rng.randrange(400)} l{rng.randrange(1000)}"
                if nm not in names:
                    names.add(nm); break
            people.append({"name": nm, "k": b,
                           "attrs": {a: value_word(a, rng.randrange(SIZES[a])) for a in ATTRS}})
    # half QA, half exam, within each bin
    for b in BINS:
        grp = [p for p in people if p["k"] == b]
        rng.shuffle(grp)
        for i, p in enumerate(grp):
            p["role"] = "qa" if i < len(grp) // 2 else "exam"
            if p["role"] == "exam":
                p["split"] = "dev" if zlib.crc32(p["name"].encode()) % 5 == 0 else "test"
    docs = []
    for pid, p in enumerate(people):
        for _ in range(p["k"]):
            order = ATTRS[:]; rng.shuffle(order)
            toks = []
            for a in order:
                toks += fill(rng.choice(BIO[a]), p["name"], p["attrs"][a])
            docs.append((toks, pid))
        if p["role"] == "qa":
            for a in ATTRS:
                for t in QA_TRAIN[a]:
                    docs.append((fill(t, p["name"], p["attrs"][a]), -1))
    rng.shuffle(docs)
    exam = []  # (prompt tokens, answer word, bin, split, attr)
    for p in people:
        if p["role"] != "exam":
            continue
        for a in ATTRS:
            for t in QA_EXAM[a]:
                toks = fill(t, p["name"], p["attrs"][a])
                exam.append((toks[:-1], toks[-1], p["k"], p["split"], a, p))
            # diagnostic (not a line): the fact asked in a biography pattern seen in training
            toks = fill(BIO[a][0], p["name"], p["attrs"][a])
            exam.append((toks[:-2], toks[-2], p["k"], "bio", a, p))
    # vocabulary
    words = {"<eos>"}
    for d, _ in docs:
        words.update(d)
    for e in exam:
        words.update(e[0]); words.add(e[1])
    vocab = sorted(words)
    idx = {w: i for i, w in enumerate(vocab)}
    stream = []
    for d, pid in docs:
        stream.append(idx["<eos>"])
        if pid >= 0:
            people[pid]["last"] = len(stream)
        stream += [idx[w] for w in d]
    stream = np.array(stream, dtype=np.int64)
    ex = [(np.array([idx["<eos>"]] + [idx[w] for w in q]), idx[ans], k, s, a, pp["last"]) for q, ans, k, s, a, pp in exam]
    return {"vocab": vocab, "stream": stream, "exam": ex, "people": people, "docs": docs}


if __name__ == "__main__":
    w = build()
    print("vocab", len(w["vocab"]), "tokens", len(w["stream"]), "docs", len(w["docs"]), "exam items", len(w["exam"]))
    from collections import Counter
    print(Counter((e[2], e[3]) for e in w["exam"]))
    print(" ".join(w["vocab"][i] for i in w["stream"][:80]))
