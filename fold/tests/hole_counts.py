"""Is the hole in the text at all? Counts from the training text, no model.

"i know what the dog found ." against "i know that the dog found .": after
[a verb like know] what/that ... [a verb like found], how often does the sentence end,
and how often does an object follow? Counted at several widths of the pattern.

    python tests/hole_counts.py
"""
import sys, os, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import data as D, fold as F
from frames import VT, MX

fsym, starts, words = D.full_stream()
train, held = D.split(fsym, starts)
model = F.Fold(train, words, C=400, rules=None, log=lambda *a: None)
ks = model.kind[train].astype(np.int64)
wid = model.wid
kv = sorted(set(int(model.kind[wid[v]]) for v in VT))
km = sorted(set(int(model.kind[wid[m.split()[1]]]) for m in MX))
ends = [int(model.kind[wid[w]]) for w in (".", "?", "!")]
print("kinds of the verbs like found: %s | kinds of the verbs like know: %s" % (kv, km))
isv = np.isin(ks, kv)
ism = np.isin(ks, km)
isend = np.isin(ks, ends)
n = len(ks)
for name in ("what", "that"):
    w = wid[name]
    at = np.nonzero(train == w)[0]
    at = at[(at > 0) & (at < n - 8)]
    for left in ("any word before", "a verb like know before"):
        a = at if left.startswith("any") else at[ism[at - 1]]
        for gap in (2, 3, 4, 5):
            # the verb like found stands `gap` places after what/that, no sentence end between
            ok = isv[a + gap]
            for j in range(1, gap):
                ok &= ~isend[a + j]
            b = a[ok]
            nxt = ks[b + gap + 1]
            stop = (nxt == ends[0]).sum()
            q = (nxt == ends[1]).sum()
            print("%-5s | %-24s | verb %d places later: %6d places, then a full stop %5.1f%%, a question mark %5.1f%%" % (
                name, left, gap, len(b), 100 * stop / max(len(b), 1), 100 * q / max(len(b), 1)))
