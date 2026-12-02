"""Rhyme v0: a predictor with no weights.

It keeps the whole stream (the tape). Each moment stores up to K links
("rhymes") to earlier moments it resembled. Rhymes are proposed by four
moves (continue, recall, inherit, wait), vote for the next word, and are
paid when the vote comes true. Nothing here is trained by gradient
descent: every number is a count or a running share of paid bets.

See PREREG.md for the test and the write-up linked there for the idea.
"""
import numpy as np
from numba import njit

# ---- rhyme classes and vote routes -------------------------------------
NCLS = 7            # 0 recall, 1 inherit, 2..5 run length 1,2,3,4+, 6 substitution
R_LIT = 0           # routes 0..6: literal next word, by class
R_POOL = NCLS       # routes 7..13: pooled next-word counts, by class
R_SEAT = 2 * NCLS   # route 14: the seat rule (binding)
R_WAIT = 2 * NCLS + 1   # route 15: postponed expectations
NR = 2 * NCLS + 2

# ---- parameters (index into the float64 parameter vector) ---------------
(P_REC, P_BEST, P_INH, P_SKIP, P_RESUME, P_PATIENCE, P_S0, P_ALPHA, P_ETA,
 P_WMIN, P_USE_SAME, P_USE_SEAT, P_USE_WAIT, P_USE_INH, P_LAMCAP, P_TOPM,
 P_AMAX, P_NREC, P_NINH, P_BACK, P_WND) = range(21)
NPARAM = 21

M1 = np.uint64(0x9E3779B97F4A7C15)
S32 = np.uint64(32)
ONE = np.uint64(1)
ZERO = np.uint64(0)


def default_params():
    p = np.zeros(NPARAM)
    p[P_REC] = 0.15       # total score given to recent occurrences of the word
    p[P_BEST] = 0.15      # total score given to its best-paid occurrences
    p[P_INH] = 0.20       # share passed on to rhymes of rhymes
    p[P_SKIP] = 0.30      # old episode had one extra word
    p[P_RESUME] = 1.0     # a postponed expectation that came true
    p[P_PATIENCE] = 0.70  # fading of a postponed expectation per step
    p[P_S0] = 0.03        # sameness of a pair never tested
    p[P_ALPHA] = 2.0      # prior weight of that guess, in trials
    p[P_ETA] = 0.002      # speed of the route shares
    p[P_WMIN] = 0.02      # weakest rhyme allowed to wait
    p[P_USE_SAME] = 1.0
    p[P_USE_SEAT] = 1.0
    p[P_USE_WAIT] = 1.0
    p[P_USE_INH] = 1.0
    p[P_LAMCAP] = 0.98
    p[P_TOPM] = 4         # rhymes whose old moment records what came next
    p[P_AMAX] = 6         # steps an expectation may wait
    p[P_NREC] = 3         # recent occurrences recalled
    p[P_NINH] = 3         # candidates whose rhymes are inherited
    p[P_BACK] = 3         # seats filled backwards from a recalled rhyme
    p[P_WND] = 64         # window for look-backs and seats
    return p


@njit(cache=True)
def hfind(keys, key):
    mask = np.uint64(keys.shape[0] - 1)
    h = key * M1
    h ^= h >> S32
    s = h & mask
    while True:
        k = keys[s]
        if k == key or k == ZERO:
            return np.int64(s)
        s = (s + ONE) & mask


@njit(cache=True)
def same(Skeys, Spaid, Stried, a, b, vt, s0, alpha, use_same):
    """How far word a may stand in word b's seat: 1 if equal, else earned."""
    if a == b:
        return 1.0
    if not use_same:
        return 0.0
    if a < b:
        key = np.uint64(a) * np.uint64(vt) + np.uint64(b) + ONE
    else:
        key = np.uint64(b) * np.uint64(vt) + np.uint64(a) + ONE
    s = hfind(Skeys, key)
    if Skeys[s] == key:
        return (Spaid[s] + alpha * s0) / (Stried[s] + alpha)
    return s0


@njit(cache=True)
def pay(Skeys, Spaid, Stried, isc, a, b, vt, amount):
    """Settle one bet that a and b are the same kind of thing."""
    if a == b:
        return
    if a < b:
        key = np.uint64(a) * np.uint64(vt) + np.uint64(b) + ONE
    else:
        key = np.uint64(b) * np.uint64(vt) + np.uint64(a) + ONE
    s = hfind(Skeys, key)
    if Skeys[s] != key:
        if isc[1] * 10 > Skeys.shape[0] * 6:
            return                    # table nearly full: open no new pairs
        Skeys[s] = key
        isc[1] += 1
    Stried[s] += 1.0
    Spaid[s] += amount


@njit(cache=True)
def cand_add(ck, cs, cr, co, used, nused, pos, score, run, org):
    """Add score to candidate moment pos. org: 0 inherit, 1 recall, 2 continue."""
    mask = ck.shape[0] - 1
    s = (pos * 40503) & mask
    while True:
        k = ck[s]
        if k == pos:
            cs[s] += score
            if run > cr[s]:
                cr[s] = run
            if org > co[s]:
                co[s] = org
            return nused
        if k == -1:
            if nused >= used.shape[0]:
                return nused
            ck[s] = pos
            cs[s] = score
            cr[s] = run
            co[s] = org
            used[nused] = s
            return nused + 1
        s = (s + 1) & mask


@njit(cache=True)
def run(sym, Rp, Rw, Rc, Rr, Rn, prev_occ, last_occ, trust, best, aligned,
        Hkeys, Hval, HC, HT, Skeys, Spaid, Stried, uni, lam, par, sc, isc,
        wp, ww, wa, wr, stats, undo_k, undo_i, undo_v,
        start, end, learn, fresh, out):
    """Read sym[start:end]. Writes log2 P(word) into out, predicted before
    the word is taken in. If learn is False nothing permanent changes
    except the rhymes stored for these (temporary) positions; last_occ and
    aligned are logged in the undo arrays so the caller can restore them.
    If fresh, position start-1 is treated as the first moment of a new
    stretch: it gets rhymes by recall only, and nothing waits.
    """
    K = Rp.shape[1]
    vt = uni.shape[0]
    B = best.shape[1]
    WN = wp.shape[0]
    s0 = par[P_S0]
    alpha = par[P_ALPHA]
    eta = par[P_ETA]
    use_same = par[P_USE_SAME] > 0.5
    use_seat = par[P_USE_SEAT] > 0.5
    use_wait = par[P_USE_WAIT] > 0.5
    use_inh = par[P_USE_INH] > 0.5
    topm = int(par[P_TOPM])
    amax = int(par[P_AMAX])
    nrec = int(par[P_NREC])
    ninh = int(par[P_NINH])
    back = int(par[P_BACK])
    wnd = int(par[P_WND])
    vtu = np.uint64(vt)

    CM = 1024
    ck = np.full(CM, -1, dtype=np.int64)
    cs = np.zeros(CM)
    cr = np.zeros(CM, dtype=np.int64)
    co = np.zeros(CM, dtype=np.int64)
    used = np.zeros(512, dtype=np.int64)
    tkp = np.zeros(K, dtype=np.int64)
    tks = np.zeros(K)
    tkr = np.zeros(K, dtype=np.int64)
    tko = np.zeros(K, dtype=np.int64)
    q = np.zeros(NR)
    mass = np.zeros(NR)
    r_lit = np.zeros(K)
    r_pool = np.zeros(K)
    r_seatm = np.full(K, -1, dtype=np.int64)
    r_seatlb = np.full(K, -1, dtype=np.int64)
    nundo = 0

    first = start
    if fresh:
        first = start - 1
        isc[0] = 0

    for t in range(first, end):
        x = sym[t]
        prev = t - 1
        scoring = t >= start
        nprev = 0
        if prev >= 0 and not (fresh and t == first):
            nprev = Rn[prev]
        nw = isc[0]

        # ---------------- 1. predict x from the rhymes of the last moment
        if scoring:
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
                hc = HC[j]
                ht = HT[j]
                pool = pfb
                if hc > 0.0:
                    key = np.uint64(j) * vtu + np.uint64(x) + ONE
                    s = hfind(Hkeys, key)
                    cjx = Hval[s] if Hkeys[s] == key else 0.0
                    mass[R_POOL + c] += w * hc / (hc + ht)
                    q[R_POOL + c] += w * cjx / (hc + ht)
                    pool = (cjx + ht * pfb) / (hc + ht)
                r_pool[i] = pool
                r_seatm[i] = -1
                r_seatlb[i] = -1
                if use_seat:
                    lb = prev_occ[p]
                    if lb >= 0 and p - lb <= wnd:
                        m = aligned[lb]
                        if m >= 0 and m <= prev and prev - m <= wnd and sym[m] != sym[p]:
                            r_seatm[i] = m
                            r_seatlb[i] = lb
                            mass[R_SEAT] += w
                            if sym[m] == x:
                                q[R_SEAT] += w
            if use_wait and nw > 0:
                tot = 0.0
                for k in range(nw):
                    tot += ww[k]
                if tot < 1.0:
                    tot = 1.0
                for k in range(nw):
                    u = ww[k] / tot
                    mass[R_WAIT] += u
                    if sym[wp[k]] == x:
                        q[R_WAIT] += u
            lsum = 0.0
            for r in range(NR):
                if mass[r] > 0.0:
                    lsum += lam[r]
            scale = 1.0
            if lsum > par[P_LAMCAP]:
                scale = par[P_LAMCAP] / lsum
            pm = 0.0
            used_mass = 0.0
            for r in range(NR):
                if mass[r] > 0.0:
                    pm += scale * lam[r] * q[r]
                    used_mass += scale * lam[r] * mass[r]
            P = pm + (1.0 - used_mass) * pfb
            out[t - start] = np.log2(P)

            # ------------ 2. settle the bets
            if learn:
                for r in range(NR):
                    if mass[r] > 0.0:
                        post = scale * lam[r] * (q[r] + (1.0 - mass[r]) * pfb) / P
                        lam[r] += eta * (post - lam[r])
                        stats[r] += scale * lam[r] * q[r] / P
                stats[NR] += (1.0 - used_mass) * pfb / P
                stats[NR + 1] += 1.0
                # the old moments of the strongest rhymes record what came next
                if nprev > 0:
                    mtop = topm if topm < nprev else nprev
                    wsum = 0.0
                    for a in range(mtop):
                        bi = -1
                        bw = -1.0
                        for i in range(nprev):
                            if Rw[prev, i] > bw:
                                taken = False
                                for b2 in range(a):
                                    if tkp[b2] == i:
                                        taken = True
                                if not taken:
                                    bw = Rw[prev, i]
                                    bi = i
                        tkp[a] = bi
                        wsum += bw
                    for a in range(mtop):
                        i = tkp[a]
                        j = Rp[prev, i]
                        frac = Rw[prev, i] / wsum
                        key = np.uint64(j) * vtu + np.uint64(x) + ONE
                        s = hfind(Hkeys, key)
                        if Hkeys[s] != key:
                            if isc[2] * 10 > Hkeys.shape[0] * 7:
                                continue
                            Hkeys[s] = key
                            isc[2] += 1
                            HT[j] += frac
                        Hval[s] += frac
                        HC[j] += frac
                for i in range(nprev):
                    j = Rp[prev, i]
                    w = Rw[prev, i]
                    own = 0.5 * r_lit[i] + 0.5 * r_pool[i]
                    gain = np.log2((own + 1e-9) / (pfb + 1e-9))
                    if gain > 6.0:
                        gain = 6.0
                    if gain < -2.0:
                        gain = -2.0
                    trust[j] += w * gain
                    v = sym[j]
                    inb = False
                    mn = 0
                    for b in range(B):
                        if best[v, b] == j:
                            inb = True
                        if best[v, b] < 0:
                            mn = b
                        elif best[v, mn] >= 0 and trust[best[v, b]] < trust[best[v, mn]]:
                            mn = b
                    if not inb:
                        if best[v, mn] < 0 or trust[j] > trust[best[v, mn]]:
                            best[v, mn] = j
                    if use_same:
                        a_ = sym[prev]
                        b_ = sym[j]
                        if a_ != b_:
                            pi = r_lit[i]
                            if pi < 1.0:
                                pi = same(Skeys, Spaid, Stried, x, sym[j + 1], vt, s0, alpha, True)
                                ratio = r_pool[i] / (pfb + 1e-12)
                                if ratio > 1.0:
                                    alt = (ratio - 1.0) / (ratio + 1.0)
                                    if alt > pi:
                                        pi = alt
                            pay(Skeys, Spaid, Stried, isc, a_, b_, vt, pi)
                    if r_seatm[i] >= 0 and use_same:
                        hitseat = 1.0 if sym[r_seatm[i]] == x else 0.0
                        pay(Skeys, Spaid, Stried, isc, sym[r_seatm[i]], sym[r_seatlb[i]], vt, hitseat)
                if uni[x] == 0.0:
                    sc[1] += 1.0
                uni[x] += 1.0
                sc[0] += 1.0

        # ---------------- 3. find the rhymes of this moment
        nused = 0
        # postponed expectations: resume or fade
        if use_wait and nw > 0:
            keep = 0
            for k in range(nw):
                if sym[wp[k]] == x:
                    nused = cand_add(ck, cs, cr, co, used, nused, wp[k], ww[k] * par[P_RESUME], wr[k] + 1, 2)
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
        # continue
        for i in range(nprev):
            j = Rp[prev, i]
            w = Rw[prev, i]
            rl = Rr[prev, i]
            p = j + 1
            if p >= t:
                continue
            if sym[p] == x:
                nused = cand_add(ck, cs, cr, co, used, nused, p, w, rl + 1, 2)
            else:
                sm = same(Skeys, Spaid, Stried, x, sym[p], vt, s0, alpha, use_same)
                if sm > 0.0:
                    nused = cand_add(ck, cs, cr, co, used, nused, p, w * sm, rl + 1, 2)
                if p + 1 < t and sym[p + 1] == x:
                    nused = cand_add(ck, cs, cr, co, used, nused, p + 1, w * par[P_SKIP], rl, 2)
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
        # recall: recent occurrences and best-paid occurrences of this word
        o = last_occ[x]
        got = 0
        while o >= 0 and got < nrec:
            nused = cand_add(ck, cs, cr, co, used, nused, o, par[P_REC] / nrec, 0, 1)
            o = prev_occ[o]
            got += 1
        for b in range(B):
            bj = best[x, b]
            if bj >= 0 and bj < t:
                nused = cand_add(ck, cs, cr, co, used, nused, bj, par[P_BEST] / B, 0, 1)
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
                    if not use_same and sym[j2] != x:
                        continue
                    nused = cand_add(ck, cs, cr, co, used, nused, j2, bsc * Rw[jj, i] * par[P_INH], 0, 0)
        # keep the strongest K
        nk = 0
        for u in range(nused):
            s = used[u]
            scv = cs[s]
            if nk < K:
                tkp[nk] = ck[s]
                tks[nk] = scv
                tkr[nk] = cr[s]
                tko[nk] = co[s]
                nk += 1
            else:
                mn = 0
                for i in range(1, K):
                    if tks[i] < tks[mn]:
                        mn = i
                if scv > tks[mn]:
                    tkp[mn] = ck[s]
                    tks[mn] = scv
                    tkr[mn] = cr[s]
                    tko[mn] = co[s]
            ck[s] = -1
        tot = 0.0
        for i in range(nk):
            tot += tks[i]
        Rn[t] = nk
        for i in range(nk):
            pos = tkp[i]
            Rp[t, i] = pos
            Rw[t, i] = tks[i] / tot
            rl = tkr[i]
            if rl > 250:
                rl = 250
            Rr[t, i] = rl
            if sym[pos] != x:
                c = 6
            elif rl == 0:
                c = 1 if tko[i] == 0 else 0
            else:
                c = rl + 1 if rl < 4 else 5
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
                    if pos - d < 0 or t - d < 0:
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

    # undo what a frozen read touched
    if not learn:
        for u in range(nundo - 1, -1, -1):
            if undo_k[u] == 0:
                aligned[undo_i[u]] = undo_v[u]
            else:
                last_occ[undo_i[u]] = undo_v[u]
    return nundo


class Rhyme:
    def __init__(self, vocab, capacity, K=16, B=3, hbits=24, sbits=22, params=None):
        self.vocab = vocab
        self.cap = capacity
        self.n = 0
        self.par = default_params() if params is None else params.copy()
        c = capacity
        self.sym = np.zeros(c, dtype=np.int32)
        self.Rp = np.zeros((c, K), dtype=np.int32)
        self.Rw = np.zeros((c, K), dtype=np.float32)
        self.Rc = np.zeros((c, K), dtype=np.uint8)
        self.Rr = np.zeros((c, K), dtype=np.uint8)
        self.Rn = np.zeros(c, dtype=np.uint8)
        self.prev_occ = np.full(c, -1, dtype=np.int32)
        self.last_occ = np.full(vocab, -1, dtype=np.int32)
        self.trust = np.zeros(c, dtype=np.float32)
        self.best = np.full((vocab, B), -1, dtype=np.int32)
        self.aligned = np.full(c, -1, dtype=np.int32)
        self.Hkeys = np.zeros(1 << hbits, dtype=np.uint64)
        self.Hval = np.zeros(1 << hbits, dtype=np.float32)
        self.HC = np.zeros(c, dtype=np.float32)
        self.HT = np.zeros(c, dtype=np.float32)
        self.Skeys = np.zeros(1 << sbits, dtype=np.uint64)
        self.Spaid = np.zeros(1 << sbits, dtype=np.float32)
        self.Stried = np.zeros(1 << sbits, dtype=np.float32)
        self.uni = np.zeros(vocab, dtype=np.float64)
        self.lam = np.full(NR, 0.05)
        self.sc = np.zeros(4)
        self.isc = np.zeros(4, dtype=np.int64)   # waiting count, S entries, H entries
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
        return (self.sym, self.Rp, self.Rw, self.Rc, self.Rr, self.Rn, self.prev_occ,
                self.last_occ, self.trust, self.best, self.aligned, self.Hkeys, self.Hval,
                self.HC, self.HT, self.Skeys, self.Spaid, self.Stried, self.uni, self.lam,
                self.par, self.sc, self.isc, self.wp, self.ww, self.wa, self.wr, self.stats,
                self.undo_k, self.undo_i, self.undo_v)

    def read(self, toks):
        """Live through these words: predict each, then take it in. Returns log2 P per word."""
        toks = np.asarray(toks, dtype=np.int32)
        a, b = self.n, self.n + len(toks)
        assert b <= self.cap - 4096, "tape full"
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

    def sameness_pairs(self, itos, min_tried=20, top=40):
        """The word pairs with the best record of standing in for each other."""
        idx = np.nonzero(self.Skeys)[0]
        tried = self.Stried[idx]
        paid = self.Spaid[idx]
        keep = tried >= min_tried
        idx, tried, paid = idx[keep], tried[keep], paid[keep]
        rate = paid / tried
        order = np.argsort(-rate)[:top]
        res = []
        for o in order:
            key = int(self.Skeys[idx[o]]) - 1
            a, b = key // self.vocab, key % self.vocab
            res.append((itos[a], itos[b], float(rate[o]), float(tried[o])))
        return res
