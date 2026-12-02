"""Rhyme: a predictor with no weights.

It keeps the whole stream (the tape) and counts of what followed each short
run of words (its pooled memory, the same counts a 5-gram keeps). Each
moment stores up to K links ("rhymes") to earlier moments it resembles.

A word may stand in another word's seat if it has earned it. Every word
keeps a short list of stand-ins on trial. At each sighting of the word,
each of them is tested on both sides: would the stand-in have fitted what
came before, and does what follows the stand-in fit what came after? The
ones that keep fitting on both sides are the word's kin. Kin are used
three ways: a rhyme may align two kin, a word is expected where its kin
are expected, and what usually follows a word's kin is expected after the
word.

Kinds grow from kin. Every word follows its best stand-in, and that word
its own, up to a root, which names the word's kind. The pooled memory
also counts which kind followed each run of words and which word followed
each run of kinds. When the kinds are drawn again, the tape is gone over
again so that these counts match the kinds as they now stand.

Votes are mixed by shares that are running averages of who was right.
Nothing here is trained by gradient descent: every number is a count or a
running average of settled bets. See PREREG.md for the test.
"""
import numpy as np
from numba import njit
from kn import ORDER, M1, M2, S33, ONE, ZERO, find, gram_key, prob as kn_prob, prob_parts, update as kn_update

# ---- rhyme classes ------------------------------------------------------
# 0..4  the last 1, 2, 3, 4, 5+ words match exactly
# 5     the last word differs (one word stands in another's seat)
# 6     the last words match but an earlier one differed or was skipped
NCLS = 7
# ---- vote routes --------------------------------------------------------
R_LIT = 0            # 0..6  the word that literally came next, by class
R_POOL = NCLS        # 7, 8  what usually followed the old moment's own words (classes 5, 6)
R_SOFT = NCLS + 2    # 9     words of the same kind as the words expected here
R_SEAT = NCLS + 3    # 10    the seat rule (binding)
R_WAIT = NCLS + 4    # 11    postponed expectations
R_KIN1 = NCLS + 5    # 12    what follows the kin of the last word
R_KIN2 = NCLS + 6    # 13    what follows the kin of the word before it
R_KIND = NCLS + 7    # 14    the kind of word these words expect, then the word's share of its kind
R_KCTX = NCLS + 8    # 15    what followed the kinds of the last words
NR = NCLS + 9
ROUTES = ["next word, 1 word matched", "next word, 2 matched", "next word, 3 matched", "next word, 4 matched",
          "next word, 5+ matched", "next word, stand-in now", "next word, stand-in earlier",
          "pooled, stand-in now", "pooled, stand-in earlier", "same-kind words", "seat", "wait",
          "kin of the last word", "kin of the word before", "the kind expected here", "what follows these kinds"]

(P_CTX, P_REC, P_JUMP, P_INH, P_SKIP, P_RESUME, P_PATIENCE, P_S0, P_ALPHA, P_TAU,
 P_WMIN, P_USE_SAME, P_USE_SEAT, P_USE_WAIT, P_USE_INH, P_LAMCAP, P_AMAX, P_NREC,
 P_NINH, P_BACK, P_WND, P_MINE, P_NBMIN, P_USE_SOFT, P_USE_JUMP, P_USE_POOL,
 P_USE_LEVELS, P_DOUBT, P_RARER, P_SUB, P_NBTRY, P_CLIP, P_NPROP, P_USE_KIN, P_SELF,
 P_RETRO, P_KINKIN, P_CAP, P_SOFTALL, P_USE_KIND, P_USE_KCTX, P_REKIND, P_DEPTH, P_KINDALL, P_LEADMIN, P_REGROW) = range(46)
NPARAM = 46
NLEV = ORDER             # how many of the last words the pooled memory knows as a context: 0..4
NAMES = ["ctx", "rec", "jump", "inh", "skip", "resume", "patience", "s0", "alpha", "tau",
         "wmin", "use_same", "use_seat", "use_wait", "use_inh", "lamcap", "amax", "nrec",
         "ninh", "back", "wnd", "mine", "nbmin", "use_soft", "use_jump", "use_pool",
         "use_levels", "doubt", "rarer", "sub", "nbtry", "clip", "nprop", "use_kin", "self",
         "retro", "kinkin", "cap", "softall", "use_kind", "use_kctx", "rekind", "depth", "kindall", "leadmin", "regrow"]


def default_params():
    p = np.zeros(NPARAM)
    p[P_CTX] = 0.30       # score of the last moment with the longest matching context
    p[P_REC] = 0.10       # score shared by the most recent moments of the same word
    p[P_JUMP] = 0.30      # score shared by moments where a kin of the word stood after the same context
    p[P_INH] = 0.20       # share passed on to rhymes of rhymes
    p[P_SKIP] = 0.30      # the old episode had one extra word
    p[P_RESUME] = 1.0     # a postponed expectation that came true
    p[P_PATIENCE] = 0.70  # fading of a postponed expectation per step
    p[P_S0] = 0.1         # sameness of a pair never tested
    p[P_ALPHA] = 2.0      # trials that count against a stand-in before it has had any
    p[P_TAU] = 20000.0    # memory of the vote shares, in votes
    p[P_WMIN] = 0.02      # weakest rhyme allowed to wait
    p[P_USE_SAME] = 1.0
    p[P_USE_SEAT] = 1.0
    p[P_USE_WAIT] = 1.0
    p[P_USE_INH] = 1.0
    p[P_LAMCAP] = 0.95
    p[P_AMAX] = 6         # steps an expectation may wait
    p[P_NREC] = 2         # recent moments of the same word recalled
    p[P_NINH] = 3         # candidates whose rhymes are inherited
    p[P_BACK] = 3         # seats filled backwards from a recalled rhyme
    p[P_WND] = 64         # window for look-backs and seats
    p[P_MINE] = 1         # words that must match before an untested pair may be tried
    p[P_NBMIN] = 0.25     # bits per sighting a stand-in must earn on each side of the word to be its kin
    p[P_USE_SOFT] = 1.0
    p[P_USE_JUMP] = 0.0
    p[P_USE_POOL] = 1.0
    p[P_USE_LEVELS] = 1.0 # separate vote shares by how well the pooled memory knows the context
    p[P_DOUBT] = 1.0      # votes share the pooled memory's doubt (0: a fixed share of everything)
    p[P_RARER] = 1.0      # a word may only stand in for a word at least as common
    p[P_SUB] = 0.3        # weight of a stand-in next to an exact continuation
    p[P_NBTRY] = 2.0      # least trials to count as kin
    p[P_CLIP] = 4.0       # most bits one side of one sighting can take from a stand-in
    p[P_NPROP] = 2        # new stand-ins put on trial per sighting
    p[P_USE_KIN] = 1.0
    p[P_SELF] = 4.0       # a word's standing as its own kin, in bits
    p[P_RETRO] = 8        # earlier sightings of the word a new stand-in is tested on at once
    p[P_KINKIN] = 1.0     # also put the kin of the word's best kin on trial
    p[P_CAP] = 4.0        # most bits one side of one sighting can add
    p[P_SOFTALL] = 1.0    # the same-kind route takes its share from everything, not only from the doubt
    p[P_USE_KIND] = 1.0
    p[P_USE_KCTX] = 1.0
    p[P_REKIND] = 2000    # words read before the kinds are first drawn
    p[P_REGROW] = 1.25    # each later drawing waits this many times longer
    p[P_LEADMIN] = 0.5    # bits per sighting, on each side, a stand-in must earn to be followed
    p[P_DEPTH] = 8        # how far a word follows best stand-ins to find its kind
    p[P_KINDALL] = 0.0    # the kind route takes its share from everything (1) or from the doubt (0)
    return p


@njit(cache=True)
def hfind(keys, key):
    mask = np.uint64(keys.shape[0] - 1)
    h = key * M1
    h ^= h >> np.uint64(32)
    s = h & mask
    while True:
        k = keys[s]
        if k == key or k == ZERO:
            return np.int64(s)
        s = (s + ONE) & mask


@njit(cache=True)
def ctx_key(sym, i, n, w):
    """Key of the n words: the n-1 words before position i, then word w."""
    h = np.uint64(n) * M2
    for k in range(i - n + 1, i):
        h = (h ^ (np.uint64(sym[k]) + M1)) * M2
        h ^= h >> S33
    h = (h ^ (np.uint64(w) + M1)) * M2
    h ^= h >> S33
    if h == ZERO:
        h = ONE
    return h


@njit(cache=True)
def same(Nb, NbL, NbR, a, b, s0, untested, cap):
    """How far word a may stand in word b's seat: 1 if equal, else what a earned there."""
    if a == b:
        return 1.0
    for k in range(Nb.shape[1]):
        if Nb[a, k] == b:
            v = (NbL[a, k] + NbR[a, k]) / (2.0 * cap)
            return v if v > 0.25 * s0 else 0.25 * s0
    return untested


@njit(cache=True)
def trial(Nb, NbL, NbR, CsL, CsR, Cn, W, uni, par, a, k, bl, br):
    """Stand-in k of word a was tested at one more sighting of a.

    bl: bits by which the words before a expected the stand-in more than
    its plain frequency does. br: bits by which the word after a was
    expected more with the stand-in in a's place. Each side keeps its own
    standing, because each is used on its own side: NbL[a, k] says the
    stand-in is found where a is found (so a is expected where the
    stand-in is), NbR[a, k] says what follows the stand-in follows a.
    W[b] is the sum of NbL[a, k] * uni[a] over every entry that names b;
    it is kept exact so that the same-kind route never hands out more than 1.
    """
    CsL[a, k] += bl
    CsR[a, k] += br
    Cn[a, k] += 1.0
    n = Cn[a, k]
    ml = CsL[a, k] / (n + par[P_ALPHA])
    mr = CsR[a, k] / (n + par[P_ALPHA])
    newl = 0.0
    newr = 0.0
    if n >= par[P_NBTRY] and ml >= par[P_NBMIN] and mr >= par[P_NBMIN]:
        newl = float(np.float32(ml))
        newr = float(np.float32(mr))
    W[Nb[a, k]] += (newl - NbL[a, k]) * uni[a]
    NbL[a, k] = newl
    NbR[a, k] = newr


@njit(cache=True)
def propose(Nb, NbL, NbR, CsL, CsR, Cn, a, b):
    """Put word b on trial as a stand-in for a, if there is room or a failed one to drop.
    Returns its place in a's list, or -1."""
    free = -1
    worst = -1
    wmean = 1e9
    for k in range(Nb.shape[1]):
        if Nb[a, k] == b:
            return -1
        if Nb[a, k] < 0:
            free = k
        elif Cn[a, k] >= 3.0 and NbL[a, k] == 0.0 and NbR[a, k] == 0.0:
            m = (CsL[a, k] + CsR[a, k]) / Cn[a, k]
            if m < wmean:
                wmean = m
                worst = k
    if free < 0:
        if worst < 0:
            return -1
        free = worst
    Nb[a, free] = b
    CsL[a, free] = 0.0
    CsR[a, free] = 0.0
    Cn[a, free] = 0.0
    NbL[a, free] = 0.0
    NbR[a, free] = 0.0
    return free


@njit(cache=True)
def relive(keys, cnt, tot, n1, n2, n3, nk, sym, prev_occ, Nb, NbL, NbR, CsL, CsR, Cn, W, uni, par, vb,
           x, k, o, t, lo, ntok, ntyp, vt, nmax):
    """Test stand-in k of word x on the word's earlier sightings, which the tape still holds.

    o is the latest earlier sighting. At each one: would the stand-in have
    fitted the words before it, and do the words after it fit the stand-in?
    """
    b = Nb[x, k]
    clip = par[P_CLIP]
    cap = par[P_CAP]
    pub = (uni[b] + ntyp / vt) / (ntok + ntyp)
    done = 0
    while o >= lo and done < nmax:
        if o + 1 <= t:
            nxt = sym[o + 1]
            av = 3 if 3 < o - lo else o - lo
            for d in range(av):
                vb[2 - d] = sym[o - 1 - d]
            vb[3] = b
            fit = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, o, lo, b, vt) / pub
            fol = kn_prob(keys, cnt, tot, n1, n2, n3, nk, vb, 4, 3 - av, nxt, vt) / ((uni[nxt] + ntyp / vt) / (ntok + ntyp))
            trial(Nb, NbL, NbR, CsL, CsR, Cn, W, uni, par, x, k,
                  clipped_log2(fit, clip, cap), clipped_log2(fol, clip, cap))
            done += 1
        o = prev_occ[o]
    return done


@njit(cache=True)
def best_lead(Nb, NbL, NbR, uni, a, leadmin):
    """The word a follows: its best stand-in among those that are more common than it."""
    best = a
    bs = 0.0
    for k in range(Nb.shape[1]):
        b = Nb[a, k]
        if b >= 0 and (uni[b] > uni[a] or (uni[b] == uni[a] and b < a)):
            m = NbL[a, k] if NbL[a, k] < NbR[a, k] else NbR[a, k]
            if m >= leadmin and m > bs:
                bs = m
                best = b
    return best


@njit(cache=True)
def redraw_kinds(Nb, NbL, NbR, uni, kind, U, nmem, lead, depth, leadmin):
    """Every word follows its best stand-in, and that word its own, up to a
    root: the root names the word's kind. U[k] is how often the words of
    kind k have been seen, so a word's share of its kind is uni / U."""
    V = Nb.shape[0]
    for a in range(V):
        lead[a] = best_lead(Nb, NbL, NbR, uni, a, leadmin)
    for a in range(V):
        r = a
        for d in range(depth):
            r2 = lead[r]
            if r2 == r:
                break
            r = r2
        kind[a] = r
    for a in range(V):
        U[a] = 0.0
        nmem[a] = 0
    for a in range(V):
        U[kind[a]] += uni[a]
        if kind[a] != a:
            nmem[kind[a]] += 1


@njit(cache=True)
def recount(sym, n, kind, k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk, k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk):
    """Go over the tape again with the kinds as they are now: count which kind
    followed each run of words, and which word followed each run of kinds."""
    k2keys[:] = 0
    k2cnt[:] = 0
    k2tot[:] = 0
    k2n1[:] = 0
    k2n2[:] = 0
    k2n3[:] = 0
    k2nk[:, :] = 0
    k3keys[:] = 0
    k3cnt[:] = 0
    k3tot[:] = 0
    k3n1[:] = 0
    k3n2[:] = 0
    k3n3[:] = 0
    k3nk[:, :] = 0
    wb = np.zeros(8, dtype=np.int32)
    kb = np.zeros(8, dtype=np.int32)
    for i in range(n):
        avail = 4 if i > 4 else i
        for d in range(avail):
            wb[3 - d] = sym[i - 1 - d]
            kb[3 - d] = kind[sym[i - 1 - d]]
        wb[4] = kind[sym[i]]
        kb[4] = sym[i]
        kn_update(k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk, wb, 4, 4 - avail)
        kn_update(k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk, kb, 4, 4 - avail)


@njit(cache=True)
def clipped_log2(v, down, up):
    if v <= 0.0:
        return -down
    r = np.log2(v)
    if r > up:
        return up
    if r < -down:
        return -down
    return r


@njit(cache=True)
def cand_add(ck, cs, cr, ce, co, used, nused, pos, score, run, ex, org):
    """Add score to candidate moment pos. org: 0 inherit, 1 recall, 2 continue."""
    mask = ck.shape[0] - 1
    s = (pos * 40503) & mask
    while True:
        k = ck[s]
        if k == pos:
            cs[s] += score
            if run > cr[s]:
                cr[s] = run
            if ex > ce[s]:
                ce[s] = ex
            if org > co[s]:
                co[s] = org
            return nused
        if k == -1:
            if nused >= used.shape[0]:
                return nused
            ck[s] = pos
            cs[s] = score
            cr[s] = run
            ce[s] = ex
            co[s] = org
            used[nused] = s
            return nused + 1
        s = (s + 1) & mask


@njit(cache=True)
def run(sym, keys, cnt, tot, n1, n2, n3, nk, where,
        Rp, Rw, Rr, Re, Rc, Rn, prev_occ, last_occ, aligned,
        Nb, NbL, NbR, CsL, CsR, Cn, W, uni,
        kind, U, nmem, k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk, k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk,
        lamA, lamB, lamN, par, sc, isc,
        wp, ww, wa, wr, stats, undo_k, undo_i, undo_v,
        start, end, learn, fresh, out):
    """Read sym[start:end]. Writes log2 P(word) into out, each predicted
    before the word is taken in. If learn is False nothing permanent
    changes: the rhymes written at these (temporary) positions do not
    matter, and last_occ and aligned are restored at the end. If fresh,
    position start-1 opens a new stretch: nothing before it is context.
    """
    K = Rp.shape[1]
    vt = uni.shape[0]
    NB = Nb.shape[1]
    WN = wp.shape[0]
    s0 = par[P_S0]
    alpha = par[P_ALPHA]
    use_same = par[P_USE_SAME] > 0.5
    use_seat = par[P_USE_SEAT] > 0.5
    use_wait = par[P_USE_WAIT] > 0.5
    use_inh = par[P_USE_INH] > 0.5
    use_soft = use_same and par[P_USE_SOFT] > 0.5
    use_jump = use_same and par[P_USE_JUMP] > 0.5
    use_pool = par[P_USE_POOL] > 0.5
    use_lev = par[P_USE_LEVELS] > 0.5
    use_doubt = par[P_DOUBT] > 0.5
    rarer = par[P_RARER] > 0.5
    use_kin = use_same and par[P_USE_KIN] > 0.5
    clip = par[P_CLIP]
    cap = par[P_CAP]
    selfw = par[P_SELF]
    retro = int(par[P_RETRO])
    kinkin = par[P_KINKIN] > 0.5
    softall = par[P_SOFTALL] > 0.5
    use_kind = use_same and par[P_USE_KIND] > 0.5
    use_kctx = use_same and par[P_USE_KCTX] > 0.5
    kinds_on = use_kind or use_kctx
    kindall = par[P_KINDALL] > 0.5
    depth = int(par[P_DEPTH])
    leadmin = par[P_LEADMIN]
    wb = np.zeros(8, dtype=np.int32)      # the last words, then the kind of the word to come
    kb = np.zeros(8, dtype=np.int32)      # the kinds of the last words, then the word to come
    lead = np.zeros(vt if (learn and kinds_on) else 1, dtype=np.int32)
    vb2 = np.zeros(8, dtype=np.int32)
    nprop = int(par[P_NPROP])
    tau = par[P_TAU]
    lam = np.zeros(NR)
    vb = np.zeros(8, dtype=np.int32)
    v1 = np.zeros(NB)
    amax = int(par[P_AMAX])
    nrec = int(par[P_NREC])
    ninh = int(par[P_NINH])
    back = int(par[P_BACK])
    wnd = int(par[P_WND])
    mine = int(par[P_MINE])

    CM = 1024
    ck = np.full(CM, -1, dtype=np.int64)
    cs = np.zeros(CM)
    cr = np.zeros(CM, dtype=np.int64)
    ce = np.zeros(CM, dtype=np.int64)
    co = np.zeros(CM, dtype=np.int64)
    used = np.zeros(512, dtype=np.int64)
    tkp = np.zeros(K, dtype=np.int64)
    tks = np.zeros(K)
    tkr = np.zeros(K, dtype=np.int64)
    tke = np.zeros(K, dtype=np.int64)
    tko = np.zeros(K, dtype=np.int64)
    q = np.zeros(NR)
    mass = np.zeros(NR)
    r_lit = np.zeros(K)
    r_pool = np.zeros(K)
    r_seatm = np.full(K, -1, dtype=np.int64)
    r_seatlb = np.full(K, -1, dtype=np.int64)
    nundo = 0

    first = start
    lo = 0
    if fresh:
        first = start - 1
        lo = first
        isc[0] = 0

    for t in range(first, end):
        x = sym[t]
        prev = t - 1
        nprev = 0
        if prev >= lo and not (fresh and t == first):
            nprev = Rn[prev]
        nw = isc[0]

        # ---------------- 1. predict x from the rhymes of the last moment
        if t >= start:
            base, low, gam, lev, p1, G = prob_parts(keys, cnt, tot, n1, n2, n3, nk, sym, t, lo, x, vt)
            if not use_doubt:
                low = base
                gam = 1.0
                p1 = base
                G = 1.0
            if not use_lev:
                lev = 0
            ntok = sc[0]
            ntyp = sc[1]
            pfb = (uni[x] + ntyp / vt) / (ntok + ntyp) if ntok > 0 else 1.0 / vt
            for r in range(NR):
                q[r] = 0.0
                mass[r] = 0.0
            for i in range(nprev):
                j = Rp[prev, i]
                w = Rw[prev, i]
                c = Rc[prev, i]
                p = j + 1
                hit = 1.0 if sym[p] == x else 0.0
                r_lit[i] = hit
                mass[R_LIT + c] += w
                q[R_LIT + c] += w * hit
                r_pool[i] = 0.0
                if c >= 5:
                    pj = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, p, lo if j >= lo else 0, x, vt)
                    r_pool[i] = pj
                    if use_pool:
                        mass[R_POOL + c - 5] += w
                        q[R_POOL + c - 5] += w * pj
                r_seatm[i] = -1
                r_seatlb[i] = -1
                if use_seat:
                    lb = prev_occ[p]
                    if lb >= 0 and p - lb <= wnd:
                        m = aligned[lb]
                        if m >= lo and m <= prev and prev - m <= wnd and sym[m] != sym[p]:
                            r_seatm[i] = m
                            r_seatlb[i] = lb
                            mass[R_SEAT] += w
                            if sym[m] == x:
                                q[R_SEAT] += w
            if use_soft:
                mass[R_SOFT] = 1.0
                ux = uni[x]
                if ux > 0.0:
                    # the word keeps its share of its own expectation, and gets a share
                    # of the expectation of each word it can stand in for
                    q[R_SOFT] = base * selfw * ux / (W[x] * (1.0 + 1e-6))
                    for k in range(NB):
                        b = Nb[x, k]
                        if b >= 0 and NbL[x, k] > 0.0 and W[b] > 1e-6:
                            pb = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, t, lo, b, vt)
                            q[R_SOFT] += pb * NbL[x, k] * ux / (W[b] * (1.0 + 1e-6))
            # what would the pooled memory say if a kin stood where the last word stands?
            avail = ORDER - 1 if ORDER - 1 < t - lo else t - lo
            if use_same and avail >= 1:
                for d in range(avail):
                    vb[3 - d] = sym[t - 1 - d]
                a_ = sym[prev]
                ksum = 0.0
                kq = 0.0
                for k in range(NB):
                    v1[k] = 0.0
                    b = Nb[a_, k]
                    if b >= 0 and (learn or NbR[a_, k] > 0.0):
                        vb[3] = b
                        v1[k] = kn_prob(keys, cnt, tot, n1, n2, n3, nk, vb, 4, 4 - avail, x, vt)
                        if NbR[a_, k] > 0.0:
                            ksum += NbR[a_, k]
                            kq += NbR[a_, k] * v1[k]
                if ksum > 0.0 and use_kin:
                    mass[R_KIN1] = 1.0
                    q[R_KIN1] = kq / ksum
                vb[3] = a_
                if avail >= 2 and use_kin:
                    a2 = sym[prev - 1]
                    ksum = 0.0
                    kq = 0.0
                    for k in range(NB):
                        b = Nb[a2, k]
                        if b >= 0 and NbR[a2, k] > 0.0:
                            vb[2] = b
                            ksum += NbR[a2, k]
                            kq += NbR[a2, k] * kn_prob(keys, cnt, tot, n1, n2, n3, nk, vb, 4, 4 - avail, x, vt)
                    if ksum > 0.0:
                        mass[R_KIN2] = 1.0
                        q[R_KIN2] = kq / ksum
            if kinds_on:
                for d in range(avail):
                    wb[3 - d] = sym[t - 1 - d]
                    kb[3 - d] = kind[sym[t - 1 - d]]
                if use_kind and ntok > 0:
                    # the kind these words expect, then this word's share of its kind
                    mass[R_KIND] = 1.0
                    c = kind[x]
                    if uni[x] > 0.0 and U[c] > 0.0:
                        q[R_KIND] = kn_prob(k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk, wb, 4, 4 - avail, c, vt) \
                            * uni[x] / (U[c] * (1.0 + 1e-9))
                if use_kctx and avail >= 1:
                    mass[R_KCTX] = 1.0
                    q[R_KCTX] = kn_prob(k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk, kb, 4, 4 - avail, x, vt)
            if use_wait and nw > 0:
                tw = 0.0
                for k in range(nw):
                    tw += ww[k]
                if tw < 1.0:
                    tw = 1.0
                for k in range(nw):
                    u = ww[k] / tw
                    mass[R_WAIT] += u
                    if sym[wp[k]] == x:
                        q[R_WAIT] += u
            lsum = 0.0
            for r in range(NR):
                if mass[r] > 0.0:
                    lam[r] = (lamA[lev, r] + 0.25) / (lamB[lev, r] + 5.0)
                    lsum += lam[r]
            scale = 1.0
            if lsum > par[P_LAMCAP]:
                scale = par[P_LAMCAP] / lsum
            # The votes take a share of the pooled memory's doubt: what its longest
            # known context hands down to shorter ones. The same-kind route instead
            # takes a share of what falls all the way down to plain word frequency.
            pm = 0.0
            ps = 0.0
            Gs = G
            pref = p1
            if softall:
                Gs = 1.0
                pref = base
            pe = 0.0
            for r in range(NR):
                if mass[r] > 0.0:
                    if r == R_SOFT:
                        ps = scale * lam[r] * (q[r] - pref)
                    elif r == R_KIND and kindall:
                        pe = scale * lam[r] * (q[r] - base)
                    else:
                        pm += scale * lam[r] * (q[r] - mass[r] * low)
            P = base + gam * pm + Gs * ps + pe
            out[t - start] = np.log2(P)

            # ------------ 2. settle the bets
            if learn:
                # the votes share what the pooled memory was unsure about, by who was right
                ppool = gam * (low + pm) / P
                stats[NR] += 1.0
                for r in range(NR):
                    if mass[r] > 0.0:
                        # a short memory at first, so the shares settle fast, then a long one
                        lamN[lev, r] += 1.0
                        mem = 0.5 * lamN[lev, r]
                        if mem < 100.0:
                            mem = 100.0
                        if mem > tau:
                            mem = tau
                        rho = 1.0 - 1.0 / mem
                        if r == R_SOFT:
                            post = Gs * scale * lam[r] * q[r] / P
                            lamA[lev, r] = rho * lamA[lev, r] + post
                            lamB[lev, r] = rho * lamB[lev, r] + Gs * (pref + ps) / P
                        elif r == R_KIND and kindall:
                            post = scale * lam[r] * q[r] / P
                            lamA[lev, r] = rho * lamA[lev, r] + post
                            lamB[lev, r] = rho * lamB[lev, r] + (base + pe) / P
                        else:
                            post = gam * scale * lam[r] * (q[r] + (1.0 - mass[r]) * low) / P
                            lamA[lev, r] = rho * lamA[lev, r] + post
                            lamB[lev, r] = rho * lamB[lev, r] + ppool
                        stats[r] += post
                        stats[NR] -= post
                stats[NR + 1] += 1.0
                # every stand-in on trial for the last word is tested on both sides of it
                if use_same and avail >= 1:
                    a_ = sym[prev]
                    for k in range(NB):
                        b = Nb[a_, k]
                        if b >= 0:
                            pub = (uni[b] + ntyp / vt) / (ntok + ntyp)
                            fit = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, prev, lo, b, vt) / pub
                            trial(Nb, NbL, NbR, CsL, CsR, Cn, W, uni, par, a_, k,
                                  clipped_log2(fit, clip, cap), clipped_log2(v1[k] / (pfb + 1e-300), clip, cap))
                # new stand-ins for this word: the words that followed the same past last time
                if use_same and nprev > 0:
                    done = 0
                    last = 2.0
                    while done < nprop:
                        bi = -1
                        bw = -1.0
                        for i in range(nprev):
                            w = Rw[prev, i]
                            if w > bw and w < last:
                                bw = w
                                bi = i
                        if bi < 0:
                            break
                        last = bw
                        y = sym[Rp[prev, bi] + 1]
                        if y != x and (not rarer or uni[y] >= uni[x]):
                            kk = propose(Nb, NbL, NbR, CsL, CsR, Cn, x, y)
                            if kk >= 0:
                                done += 1
                                if retro > 0:
                                    relive(keys, cnt, tot, n1, n2, n3, nk, sym, prev_occ, Nb, NbL, NbR, CsL, CsR, Cn, W, uni,
                                           par, vb2, x, kk, last_occ[x], t, lo, ntok, ntyp, vt, retro)
                    if kinkin:
                        # the kin of this word's best kin are likely kin too: try one
                        bk = -1
                        bs = 0.0
                        for k in range(NB):
                            if Nb[x, k] >= 0 and NbL[x, k] + NbR[x, k] > bs:
                                bs = NbL[x, k] + NbR[x, k]
                                bk = Nb[x, k]
                        if bk >= 0:
                            ck2 = -1
                            cs2 = 0.0
                            for k in range(NB):
                                c2 = Nb[bk, k]
                                if c2 >= 0 and c2 != x and NbL[bk, k] + NbR[bk, k] > cs2 and (not rarer or uni[c2] >= uni[x]):
                                    known = False
                                    for k3 in range(NB):
                                        if Nb[x, k3] == c2:
                                            known = True
                                    if not known:
                                        cs2 = NbL[bk, k] + NbR[bk, k]
                                        ck2 = c2
                            if ck2 >= 0:
                                kk = propose(Nb, NbL, NbR, CsL, CsR, Cn, x, ck2)
                                if kk >= 0 and retro > 0:
                                    relive(keys, cnt, tot, n1, n2, n3, nk, sym, prev_occ, Nb, NbL, NbR, CsL, CsR, Cn, W, uni,
                                           par, vb2, x, kk, last_occ[x], t, lo, ntok, ntyp, vt, retro)
                if uni[x] == 0.0:
                    sc[1] += 1.0
                if kinds_on and kind[x] == x and nmem[x] == 0 and uni[x] > 0.0:
                    # a word still on its own joins the kind of its best stand-in
                    b = best_lead(Nb, NbL, NbR, uni, x, leadmin)
                    if b != x:
                        c = kind[b]
                        kind[x] = c
                        nmem[c] += 1
                        U[c] += uni[x]
                        U[x] = 0.0
                uni[x] += 1.0
                sc[0] += 1.0
                if kinds_on:
                    # count which kind followed these words, and which word followed these kinds
                    U[kind[x]] += 1.0
                    wb[4] = kind[x]
                    kn_update(k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk, wb, 4, 4 - avail)
                    kb[4] = x
                    kn_update(k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk, kb, 4, 4 - avail)
                    if sc[0] >= sc[3]:
                        # now and then, less and less often: draw the kinds again from the
                        # kin as they stand, and go over the tape again with the new kinds
                        redraw_kinds(Nb, NbL, NbR, uni, kind, U, nmem, lead, depth, leadmin)
                        recount(sym, t + 1, kind, k2keys, k2cnt, k2tot, k2n1, k2n2, k2n3, k2nk,
                                k3keys, k3cnt, k3tot, k3n1, k3n2, k3n3, k3nk)
                        sc[3] = sc[3] * par[P_REGROW] if sc[3] * par[P_REGROW] > sc[3] + 1000.0 else sc[3] + 1000.0
                W[x] += selfw
                for k in range(NB):
                    b = Nb[x, k]
                    if b >= 0:
                        W[b] += NbL[x, k]

        # ---------------- 3. find the rhymes of this moment
        nused = 0
        # postponed expectations: resume or fade
        if use_wait and nw > 0:
            keep = 0
            for k in range(nw):
                if sym[wp[k]] == x:
                    nused = cand_add(ck, cs, cr, ce, co, used, nused, wp[k], ww[k] * par[P_RESUME], wr[k] + 2, 1, 2)
                else:
                    wa[k] += 1
                    ww[k] *= par[P_PATIENCE]
                    if wa[k] <= amax:
                        wp[keep] = wp[k]
                        ww[keep] = ww[k]
                        wa[keep] = wa[k]
                        wr[keep] = wr[k]
                        keep += 1
            nw = keep
        # continue: what came after the old moment comes after this one
        for i in range(nprev):
            j = Rp[prev, i]
            w = Rw[prev, i]
            rl = Rr[prev, i]
            ex = Re[prev, i]
            p = j + 1
            if p >= t:
                continue
            if sym[p] == x:
                nused = cand_add(ck, cs, cr, ce, co, used, nused, p, w, rl + 1, ex + 1, 2)
            else:
                if use_same:
                    y = sym[p]
                    sm = same(Nb, NbL, NbR, x, y, s0,
                              s0 if (ex >= mine and (not rarer or uni[y] >= uni[x])) else 0.0, cap)
                    if sm > 0.0:
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, p, w * sm * par[P_SUB], rl + 1, 0, 2)
                if p + 1 < t and sym[p + 1] == x:
                    nused = cand_add(ck, cs, cr, ce, co, used, nused, p + 1, w * par[P_SKIP], rl + 2, 1, 2)
                if use_wait and rl >= 1 and w >= par[P_WMIN]:
                    if nw < WN:
                        slot = nw
                        nw += 1
                    else:
                        slot = 0
                        for k in range(1, WN):
                            if ww[k] < ww[slot]:
                                slot = k
                        if ww[slot] >= w:
                            slot = -1
                    if slot >= 0:
                        wp[slot] = p
                        ww[slot] = w
                        wa[slot] = 0
                        wr[slot] = rl
        isc[0] = nw
        # recall: the last moments that ended with the same words
        got = 0
        top = ORDER if ORDER < t - lo + 1 else t - lo + 1
        n = top
        while n >= 1 and got < 2:
            key = gram_key(sym, t, n)
            s = find(keys, key)
            if keys[s] == key and where[s] > 0:
                nused = cand_add(ck, cs, cr, ce, co, used, nused, where[s] - 1,
                                 par[P_CTX] * (2.0 if got == 0 else 1.0) / 3.0, n, n, 1)
                got += 1
            n -= 1
        o = last_occ[x]
        got = 0
        while o >= 0 and got < nrec:
            nused = cand_add(ck, cs, cr, ce, co, used, nused, o, par[P_REC] / nrec, 1, 1, 1)
            o = prev_occ[o]
            got += 1
        # jump: a moment where a word of the same kind stood after these same words
        if use_jump:
            ksum = 0.0
            for k in range(NB):
                if Nb[x, k] >= 0:
                    ksum += NbL[x, k]
            for k in range(NB):
                b = Nb[x, k]
                if b < 0 or ksum <= 0.0 or NbL[x, k] <= 0.0:
                    continue
                n = 3 if 3 < t - lo + 1 else t - lo + 1
                while n >= 1:
                    key = ctx_key(sym, t, n, b)
                    s = find(keys, key)
                    if keys[s] == key and where[s] > 0:
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, where[s] - 1,
                                         par[P_JUMP] * NbL[x, k] / ksum, n, 0, 1)
                        break
                    n -= 1
        # inherit: rhymes of the strongest candidates
        if use_inh and nused > 0:
            n0 = nused
            for a in range(ninh):
                bi = -1
                bsc = 0.0
                for u in range(n0):
                    s = used[u]
                    if cs[s] > bsc:
                        taken = False
                        for b2 in range(a):
                            if tkp[b2] == s:
                                taken = True
                        if not taken:
                            bsc = cs[s]
                            bi = s
                if bi < 0:
                    break
                tkp[a] = bi
                jj = ck[bi]
                for i in range(Rn[jj]):
                    j2 = Rp[jj, i]
                    if sym[j2] != x:
                        if not use_same:
                            continue
                        y = sym[j2]
                        sm = same(Nb, NbL, NbR, x, y, s0,
                                  s0 if (not rarer or uni[y] >= uni[x]) else 0.0, cap)
                        if sm > 0.0:
                            nused = cand_add(ck, cs, cr, ce, co, used, nused, j2,
                                             bsc * Rw[jj, i] * par[P_INH] * sm, 1, 0, 0)
                    else:
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, j2, bsc * Rw[jj, i] * par[P_INH], 1, 1, 0)
        # keep the strongest K
        kn_ = 0
        for u in range(nused):
            s = used[u]
            scv = cs[s]
            if kn_ < K:
                tkp[kn_] = ck[s]
                tks[kn_] = scv
                tkr[kn_] = cr[s]
                tke[kn_] = ce[s]
                tko[kn_] = co[s]
                kn_ += 1
            else:
                mn = 0
                for i in range(1, K):
                    if tks[i] < tks[mn]:
                        mn = i
                if scv > tks[mn]:
                    tkp[mn] = ck[s]
                    tks[mn] = scv
                    tkr[mn] = cr[s]
                    tke[mn] = ce[s]
                    tko[mn] = co[s]
            ck[s] = -1
        tsum = 0.0
        for i in range(kn_):
            tsum += tks[i]
        Rn[t] = kn_
        for i in range(kn_):
            pos = tkp[i]
            Rp[t, i] = pos
            Rw[t, i] = tks[i] / tsum
            rl = tkr[i]
            ex = tke[i]
            if rl > 250:
                rl = 250
            if ex > 250:
                ex = 250
            if sym[pos] != x:
                ex = 0
                c = 5
            elif ex < 1:
                ex = 1
                c = 6 if rl > 1 else 0
            elif rl > ex and ex < 4:
                c = 6
            else:
                c = (ex if ex < 5 else 5) - 1
            Rr[t, i] = rl
            Re[t, i] = ex
            Rc[t, i] = c
            # seats: this moment sits where that old moment sat
            if not learn and nundo < undo_k.shape[0]:
                undo_k[nundo] = 0
                undo_i[nundo] = pos
                undo_v[nundo] = aligned[pos]
                nundo += 1
            aligned[pos] = t
            if tko[i] == 1:
                for d in range(1, back + 1):
                    if pos - d < 0 or t - d < lo:
                        break
                    am = aligned[pos - d]
                    if am < 0 or t - am > wnd:
                        if not learn and nundo < undo_k.shape[0]:
                            undo_k[nundo] = 0
                            undo_i[nundo] = pos - d
                            undo_v[nundo] = am
                            nundo += 1
                        aligned[pos - d] = t - d
        prev_occ[t] = last_occ[x]
        if not learn and nundo < undo_k.shape[0]:
            undo_k[nundo] = 1
            undo_i[nundo] = x
            undo_v[nundo] = last_occ[x]
            nundo += 1
        last_occ[x] = t
        # take the word into the pooled memory
        if learn:
            kn_update(keys, cnt, tot, n1, n2, n3, nk, sym, t, lo)
            for n in range(1, top + 1):
                key = gram_key(sym, t, n)
                s = find(keys, key)
                if keys[s] == key:
                    where[s] = t + 1

    # undo what a frozen read touched
    if not learn:
        for u in range(nundo - 1, -1, -1):
            if undo_k[u] == 0:
                aligned[undo_i[u]] = undo_v[u]
            else:
                last_occ[undo_i[u]] = undo_v[u]
    return nundo


class Rhyme:
    def __init__(self, vocab, capacity, K=16, NB=16, bits=24, params=None):
        self.vocab = vocab
        self.cap = capacity
        self.n = 0
        self.par = default_params() if params is None else params.copy()
        c = capacity
        size = 1 << bits
        self.sym = np.zeros(c, dtype=np.int32)
        self.keys = np.zeros(size, dtype=np.uint64)
        self.cnt = np.zeros(size, dtype=np.int32)
        self.tot = np.zeros(size, dtype=np.int32)
        self.n1 = np.zeros(size, dtype=np.int32)
        self.n2 = np.zeros(size, dtype=np.int32)
        self.n3 = np.zeros(size, dtype=np.int32)
        self.nk = np.zeros((ORDER + 1, 6), dtype=np.int64)
        self.where = np.zeros(size, dtype=np.int32)
        self.Rp = np.zeros((c, K), dtype=np.int32)
        self.Rw = np.zeros((c, K), dtype=np.float32)
        self.Rr = np.zeros((c, K), dtype=np.uint8)
        self.Re = np.zeros((c, K), dtype=np.uint8)
        self.Rc = np.zeros((c, K), dtype=np.uint8)
        self.Rn = np.zeros(c, dtype=np.uint8)
        self.prev_occ = np.full(c, -1, dtype=np.int32)
        self.last_occ = np.full(vocab, -1, dtype=np.int32)
        self.aligned = np.full(c, -1, dtype=np.int32)
        self.Nb = np.full((vocab, NB), -1, dtype=np.int32)
        self.NbL = np.zeros((vocab, NB), dtype=np.float32)
        self.NbR = np.zeros((vocab, NB), dtype=np.float32)
        self.CsL = np.zeros((vocab, NB), dtype=np.float32)
        self.CsR = np.zeros((vocab, NB), dtype=np.float32)
        self.Cn = np.zeros((vocab, NB), dtype=np.float32)
        self.W = np.zeros(vocab)
        self.uni = np.zeros(vocab)
        self.kind = np.arange(vocab, dtype=np.int32)
        self.U = np.zeros(vocab)
        self.nmem = np.zeros(vocab, dtype=np.int32)
        for p in ("k2", "k3"):               # which kind followed these words; which word followed these kinds
            setattr(self, p + "keys", np.zeros(size, dtype=np.uint64))
            for a in ("cnt", "tot", "n1", "n2", "n3"):
                setattr(self, p + a, np.zeros(size, dtype=np.int32))
            setattr(self, p + "nk", np.zeros((ORDER + 1, 6), dtype=np.int64))
        self.lamA = np.zeros((NLEV, NR))
        self.lamB = np.zeros((NLEV, NR))
        self.lamN = np.zeros((NLEV, NR))
        self.sc = np.zeros(4)
        self.sc[3] = self.par[P_REKIND]
        self.isc = np.zeros(4, dtype=np.int64)   # waiting count, sameness pairs
        WN = 32
        self.wp = np.zeros(WN, dtype=np.int64)
        self.ww = np.zeros(WN)
        self.wa = np.zeros(WN, dtype=np.int64)
        self.wr = np.zeros(WN, dtype=np.int64)
        self.stats = np.zeros(NR + 2)
        UL = 1 << 16
        self.undo_k = np.zeros(UL, dtype=np.int8)
        self.undo_i = np.zeros(UL, dtype=np.int64)
        self.undo_v = np.zeros(UL, dtype=np.int64)

    def _args(self):
        return (self.sym, self.keys, self.cnt, self.tot, self.n1, self.n2, self.n3, self.nk, self.where,
                self.Rp, self.Rw, self.Rr, self.Re, self.Rc, self.Rn, self.prev_occ, self.last_occ,
                self.aligned, self.Nb, self.NbL, self.NbR, self.CsL, self.CsR, self.Cn, self.W, self.uni,
                self.kind, self.U, self.nmem, self.k2keys, self.k2cnt, self.k2tot, self.k2n1, self.k2n2, self.k2n3, self.k2nk,
                self.k3keys, self.k3cnt, self.k3tot, self.k3n1, self.k3n2, self.k3n3, self.k3nk,
                self.lamA, self.lamB, self.lamN, self.par, self.sc, self.isc, self.wp, self.ww, self.wa, self.wr,
                self.stats, self.undo_k, self.undo_i, self.undo_v)

    def read(self, toks):
        """Live through these words: predict each, then take it in. Returns log2 P per word."""
        toks = np.asarray(toks, dtype=np.int32)
        a, b = self.n, self.n + len(toks)
        assert b <= self.cap - 4096, "tape full"
        assert np.count_nonzero(self.keys) + ORDER * len(toks) < 0.92 * len(self.keys), "count table too small"
        self.sym[a:b] = toks
        out = np.zeros(len(toks))
        run(*self._args(), a, b, True, False, out)
        self.n = b
        return out

    def score(self, toks):
        """Frozen: log2 P of toks[1:], with toks[0] as the start of a new stretch."""
        toks = np.asarray(toks, dtype=np.int32)
        a, b = self.n, self.n + len(toks)
        assert b <= self.cap, "tape full"
        self.sym[a:b] = toks
        saved = (self.isc[0], self.wp.copy(), self.ww.copy(), self.wa.copy(), self.wr.copy())
        out = np.zeros(len(toks) - 1)
        run(*self._args(), a + 1, b, False, True, out)
        self.isc[0] = saved[0]
        self.wp[:], self.ww[:], self.wa[:], self.wr[:] = saved[1:]
        return out

    def kin(self, itos, word, side="both"):
        """The word's kin: (stand-in, standing before the word, standing after it, trials)."""
        i = itos.index(word) if isinstance(word, str) else word
        rows = [(itos[b], round(float(l), 2), round(float(r), 2), int(n))
                for b, l, r, n in zip(self.Nb[i], self.NbL[i], self.NbR[i], self.Cn[i])
                if b >= 0 and ((l > 0 and side != "R") or (r > 0 and side != "L"))]
        return sorted(rows, key=lambda z: -(z[1] + z[2]))

    def kinds(self, itos, top=25, show=12):
        """The largest kinds: (root word, words in it, times seen, its most common words)."""
        seen = np.nonzero(self.uni > 0)[0]
        members = {}
        for w in seen:
            members.setdefault(int(self.kind[w]), []).append(int(w))
        big = sorted(members, key=lambda r: -len(members[r]))[:top]
        return [(itos[r], len(members[r]), int(self.U[r]),
                 " ".join(itos[m] for m in sorted(members[r], key=lambda m: -self.uni[m])[:show])) for r in big]

    def report(self, itos, words=("he", "dog", "dogs", "big", "ran", "two", "is", "london", "happy", "eat", "on", "this")):
        n = max(self.stats[NR + 1], 1.0)
        lam = (self.lamA + 0.25) / (self.lamB + 5.0)
        rep = {"shares": {ROUTES[r]: [round(float(v), 3) for v in lam[:, r]] for r in range(NR)},
               "credit": {ROUTES[r]: round(float(self.stats[r] / n), 4) for r in range(NR)},
               "credit_pooled_memory": round(float(self.stats[NR] / n), 4),
               "stand_ins_on_trial": int((self.Nb >= 0).sum()),
               "words_with_kin_before": int(((self.NbL > 0).sum(1) > 0).sum()),
               "words_with_kin_after": int(((self.NbR > 0).sum(1) > 0).sum()),
               "kin_pairs_before": int((self.NbL > 0).sum()),
               "kin_pairs_after": int((self.NbR > 0).sum()),
               "words_in_a_kind_not_their_own": int(((self.kind != np.arange(len(self.kind))) & (self.uni > 0)).sum()),
               "kinds": self.kinds(itos),
               "kin": {w: self.kin(itos, w) for w in words if w in itos}}
        return rep


def make(vocab, cap, n, sets):
    par = default_params()
    for k, v in sets.items():
        par[NAMES.index(k)] = v
    bits = max(18, int(np.ceil(np.log2(4.2 * n))))
    return Rhyme(vocab, cap, bits=bits, params=par)
