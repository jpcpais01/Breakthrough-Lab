"""Rhyme: a predictor with no weights.

It keeps the whole stream (the tape) and counts of what followed each short
run of words (its pooled memory, the same counts a 5-gram keeps). Each
moment stores up to K links ("rhymes") to earlier moments it resembles. A
rhyme may align words that differ, if those two words have earned it: the
sameness of a pair is the share of such bets that paid. Rhymes vote for
the next word, and the votes are mixed by shares that are themselves
running averages of who was right.

Nothing here is trained by gradient descent: every number is a count or a
running share of paid bets. See PREREG.md for the test.
"""
import numpy as np
from numba import njit
from kn import ORDER, M1, M2, S33, ONE, ZERO, find, gram_key, prob as kn_prob, update as kn_update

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
NR = NCLS + 5
ROUTES = ["next word, 1 word matched", "next word, 2 matched", "next word, 3 matched", "next word, 4 matched",
          "next word, 5+ matched", "next word, stand-in now", "next word, stand-in earlier",
          "pooled, stand-in now", "pooled, stand-in earlier", "same-kind words", "seat", "wait"]

(P_CTX, P_REC, P_JUMP, P_INH, P_SKIP, P_RESUME, P_PATIENCE, P_S0, P_ALPHA, P_ETA,
 P_WMIN, P_USE_SAME, P_USE_SEAT, P_USE_WAIT, P_USE_INH, P_LAMCAP, P_AMAX, P_NREC,
 P_NINH, P_BACK, P_WND, P_MINE, P_NBMIN, P_NBTRY, P_USE_SOFT, P_USE_JUMP, P_USE_POOL,
 P_FLOW, P_USE_LEVELS) = range(29)
NPARAM = 29
NLEV = ORDER             # how many of the last words the pooled memory knows as a context: 0..4
NAMES = ["ctx", "rec", "jump", "inh", "skip", "resume", "patience", "s0", "alpha", "eta",
         "wmin", "use_same", "use_seat", "use_wait", "use_inh", "lamcap", "amax", "nrec",
         "ninh", "back", "wnd", "mine", "nbmin", "nbtry", "use_soft", "use_jump", "use_pool",
         "flow", "use_levels"]


def default_params():
    p = np.zeros(NPARAM)
    p[P_CTX] = 0.30       # score of the last moment with the longest matching context
    p[P_REC] = 0.10       # score shared by the most recent moments of the same word
    p[P_JUMP] = 0.30      # score of a moment where a same-kind word stood after the same context
    p[P_INH] = 0.20       # share passed on to rhymes of rhymes
    p[P_SKIP] = 0.30      # the old episode had one extra word
    p[P_RESUME] = 1.0     # a postponed expectation that came true
    p[P_PATIENCE] = 0.70  # fading of a postponed expectation per step
    p[P_S0] = 0.03        # sameness of a pair never tested
    p[P_ALPHA] = 2.0      # weight of that guess, in trials
    p[P_ETA] = 0.002      # slowest speed of the route shares
    p[P_WMIN] = 0.02      # weakest rhyme allowed to wait
    p[P_USE_SAME] = 1.0
    p[P_USE_SEAT] = 1.0
    p[P_USE_WAIT] = 1.0
    p[P_USE_INH] = 1.0
    p[P_LAMCAP] = 0.90
    p[P_AMAX] = 6         # steps an expectation may wait
    p[P_NREC] = 2         # recent moments of the same word recalled
    p[P_NINH] = 3         # candidates whose rhymes are inherited
    p[P_BACK] = 3         # seats filled backwards from a recalled rhyme
    p[P_WND] = 64         # window for look-backs and seats
    p[P_MINE] = 1         # words that must match before an untested pair may be tried
    p[P_NBMIN] = 0.08     # least sameness to be listed as a word's kin
    p[P_NBTRY] = 1        # least trials to be listed
    p[P_USE_SOFT] = 1.0
    p[P_USE_JUMP] = 1.0
    p[P_USE_POOL] = 1.0
    p[P_FLOW] = 0.5       # share of a settled bet that also counts for the kin of each word
    p[P_USE_LEVELS] = 1.0 # separate vote shares by how well the pooled memory knows the context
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
def ctx_level(keys, tot, sym, i, lo):
    """How many of the words before position i the pooled memory has seen as a context."""
    hist = ORDER - 1 if ORDER - 1 < i - lo else i - lo
    lev = 0
    for n in range(1, hist + 1):
        ckey = gram_key(sym, i - 1, n)
        s = find(keys, ckey)
        if keys[s] != ckey or tot[s] == 0:
            break
        lev = n
    return lev


@njit(cache=True)
def pair_slot(Skeys, a, b, vt):
    if a < b:
        key = np.uint64(a) * np.uint64(vt) + np.uint64(b) + ONE
    else:
        key = np.uint64(b) * np.uint64(vt) + np.uint64(a) + ONE
    s = hfind(Skeys, key)
    return s, key


@njit(cache=True)
def same(Skeys, Spaid, Stried, a, b, vt, s0, alpha, untested):
    """How far word a may stand in word b's seat: 1 if equal, else what the pair earned."""
    if a == b:
        return 1.0
    s, key = pair_slot(Skeys, a, b, vt)
    if Skeys[s] == key:
        return (Spaid[s] + alpha * s0) / (Stried[s] + alpha)
    return untested


@njit(cache=True)
def kin_set(Nb, Nbs, W, uni, a, b, s, listed):
    """Keep word a's short list of kin up to date with the pair (a, b) at sameness s.

    W[b] is the sum of Nbs[a, k] * uni[a] over every list entry that names b;
    it is kept exact so that the same-kind route never hands out more than 1.
    """
    NB = Nb.shape[1]
    s = float(np.float32(s))
    at = -1
    low = 0
    for k in range(NB):
        if Nb[a, k] == b:
            at = k
        if Nb[a, k] < 0:
            low = k
        elif Nb[a, low] >= 0 and Nbs[a, k] < Nbs[a, low]:
            low = k
    if at >= 0:
        if listed:
            W[b] += (s - Nbs[a, at]) * uni[a]
            Nbs[a, at] = s
        else:
            W[b] -= Nbs[a, at] * uni[a]
            Nb[a, at] = -1
            Nbs[a, at] = 0.0
        return
    if not listed:
        return
    if Nb[a, low] >= 0:
        if Nbs[a, low] >= s:
            return
        W[Nb[a, low]] -= Nbs[a, low] * uni[a]
    Nb[a, low] = b
    Nbs[a, low] = s
    W[b] += s * uni[a]


@njit(cache=True)
def pay_one(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, a, b, vt, amount, f):
    """Count f of a trial for the pair (a, b), with `amount` of it paid."""
    if a == b:
        return
    s, key = pair_slot(Skeys, a, b, vt)
    if Skeys[s] != key:
        if isc[1] * 10 > Skeys.shape[0] * 6:
            return                    # table nearly full: open no new pairs
        Skeys[s] = key
        isc[1] += 1
    Stried[s] += f
    Spaid[s] += amount * f
    val = (Spaid[s] + par[P_ALPHA] * par[P_S0]) / (Stried[s] + par[P_ALPHA])
    listed = Stried[s] >= par[P_NBTRY] and val >= par[P_NBMIN]
    kin_set(Nb, Nbs, W, uni, a, b, val, listed)
    kin_set(Nb, Nbs, W, uni, b, a, val, listed)


@njit(cache=True)
def pay(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, a, b, vt, amount):
    """Settle one bet that a and b are the same kind of thing.

    Part of the result also counts for the kin of each word: if a could
    stand in b's seat, that says something about a and the words like b.
    """
    if a == b:
        return
    pay_one(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, a, b, vt, amount, 1.0)
    flow = par[P_FLOW]
    if flow > 0.0:
        NB = Nb.shape[1]
        for k in range(NB):
            z = Nb[b, k]
            if z >= 0 and z != a:
                pay_one(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, a, z, vt, amount, flow * Nbs[b, k])
        for k in range(NB):
            z = Nb[a, k]
            if z >= 0 and z != b:
                pay_one(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, z, b, vt, amount, flow * Nbs[a, k])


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
        Skeys, Spaid, Stried, Nb, Nbs, W, uni, lam, lamn, par, sc, isc,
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
            base = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, t, lo, x, vt)
            lev = ctx_level(keys, tot, sym, t, lo) if use_lev else 0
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
                    for k in range(NB):
                        b = Nb[x, k]
                        if b >= 0 and W[b] > 1e-6:
                            pb = kn_prob(keys, cnt, tot, n1, n2, n3, nk, sym, t, lo, b, vt)
                            q[R_SOFT] += pb * Nbs[x, k] * ux / (W[b] * (1.0 + 1e-6))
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
                    lsum += lam[lev, r]
            scale = 1.0
            if lsum > par[P_LAMCAP]:
                scale = par[P_LAMCAP] / lsum
            pm = 0.0
            used_mass = 0.0
            for r in range(NR):
                if mass[r] > 0.0:
                    pm += scale * lam[lev, r] * q[r]
                    used_mass += scale * lam[lev, r] * mass[r]
            P = pm + (1.0 - used_mass) * base
            out[t - start] = np.log2(P)

            # ------------ 2. settle the bets
            if learn:
                for r in range(NR):
                    if mass[r] > 0.0:
                        post = scale * lam[lev, r] * (q[r] + (1.0 - mass[r]) * base) / P
                        eta = 1.0 / (lamn[lev, r] + 50.0)
                        if eta < par[P_ETA]:
                            eta = par[P_ETA]
                        lam[lev, r] += eta * (post - lam[lev, r])
                        lamn[lev, r] += 1.0
                        stats[r] += post
                stats[NR] += (1.0 - scale * lsum) * base / P
                stats[NR + 1] += 1.0
                if use_same:
                    for i in range(nprev):
                        j = Rp[prev, i]
                        if Rc[prev, i] == 5 and sym[prev] != sym[j]:
                            pi = r_lit[i]
                            if pi < 1.0:
                                ratio = r_pool[i] / (pfb + 1e-12)
                                if ratio > 1.0:
                                    pi = (ratio - 1.0) / (ratio + 1.0)
                            pay(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par, sym[prev], sym[j], vt, pi)
                        if r_seatm[i] >= 0:
                            hs = 1.0 if sym[r_seatm[i]] == x else 0.0
                            pay(Skeys, Spaid, Stried, Nb, Nbs, W, uni, isc, par,
                                sym[r_seatm[i]], sym[r_seatlb[i]], vt, hs)
                if uni[x] == 0.0:
                    sc[1] += 1.0
                uni[x] += 1.0
                sc[0] += 1.0
                for k in range(NB):
                    b = Nb[x, k]
                    if b >= 0:
                        W[b] += Nbs[x, k]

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
                    sm = same(Skeys, Spaid, Stried, x, sym[p], vt, s0, alpha, s0 if ex >= mine else 0.0)
                    if sm > 0.0:
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, p, w * sm, rl + 1, 0, 2)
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
            for k in range(NB):
                b = Nb[x, k]
                if b < 0:
                    continue
                n = 3 if 3 < t - lo + 1 else t - lo + 1
                while n >= 1:
                    key = ctx_key(sym, t, n, b)
                    s = find(keys, key)
                    if keys[s] == key and where[s] > 0:
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, where[s] - 1,
                                         par[P_JUMP] * Nbs[x, k], n, 0, 1)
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
                        nused = cand_add(ck, cs, cr, ce, co, used, nused, j2, bsc * Rw[jj, i] * par[P_INH], 1, 0, 0)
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
    def __init__(self, vocab, capacity, K=16, NB=8, bits=24, sbits=22, params=None):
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
        self.Skeys = np.zeros(1 << sbits, dtype=np.uint64)
        self.Spaid = np.zeros(1 << sbits, dtype=np.float32)
        self.Stried = np.zeros(1 << sbits, dtype=np.float32)
        self.Nb = np.full((vocab, NB), -1, dtype=np.int32)
        self.Nbs = np.zeros((vocab, NB), dtype=np.float32)
        self.W = np.zeros(vocab)
        self.uni = np.zeros(vocab)
        self.lam = np.full((NLEV, NR), 0.02)
        self.lamn = np.zeros((NLEV, NR))
        self.sc = np.zeros(4)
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
                self.aligned, self.Skeys, self.Spaid, self.Stried, self.Nb, self.Nbs, self.W, self.uni,
                self.lam, self.lamn, self.par, self.sc, self.isc, self.wp, self.ww, self.wa, self.wr,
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

    def kin(self, itos, word):
        i = itos.index(word) if isinstance(word, str) else word
        return [(itos[b], round(float(s), 3)) for b, s in zip(self.Nb[i], self.Nbs[i]) if b >= 0]

    def report(self, itos, words=("he", "dog", "dogs", "big", "ran", "two", "is", "london", "happy", "eat", "on", "this")):
        n = max(self.stats[NR + 1], 1.0)
        rep = {"shares": {ROUTES[r]: [round(float(v), 3) for v in self.lam[:, r]] for r in range(NR)},
               "credit": {ROUTES[r]: round(float(self.stats[r] / n), 4) for r in range(NR)},
               "credit_pooled_memory": round(float(self.stats[NR] / n), 4),
               "pairs_tried": int(self.isc[1]),
               "words_with_kin": int((self.Nb[:, 0] >= 0).sum() + 0),
               "kin": {w: self.kin(itos, w) for w in words if w in itos}}
        return rep


def make(vocab, cap, n, sets):
    par = default_params()
    for k, v in sets.items():
        par[NAMES.index(k)] = v
    bits = max(18, int(np.ceil(np.log2(4.2 * n))))
    return Rhyme(vocab, cap, bits=bits, sbits=max(16, bits - 1), params=par)
