"""Status and verdict, read straight off the result files.

    python -m galileo.report            # short status, paste-able from a phone
    python -m galileo.report --md FILE  # also write the full tables as Markdown

The verdict rules are the ones in PREREG.md, coded before any result existed.
"""
import argparse
import glob
import json
import os
from .gen import HELD_LAWS, HELD_LINKS

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, 'runs')
BRUTE = os.path.join(HERE, 'results', 'brute.json')
BRUTE_SOLVE = os.path.join(HERE, 'results', 'brute_solve.json')
STAGE_B = os.path.join(RUNS, 'stageB_full', 'result.json')
STAGE_B_CONTROL = os.path.join(RUNS, 'stageB_control', 'result.json')
REUSE = os.path.join(RUNS, 'reuse_long.json')
ARMS = ['full', 'ceiling', 'single:mechanics', 'single:waves', 'single:relativity',
        'single:quantum', 'random', 'full-norandom']
SINGLE = {'mechanics.damped_oscillator': 'single:mechanics', 'waves.klein_gordon': 'single:waves',
          'relativity.relativistic_force': 'single:relativity', 'quantum.ground_state': 'single:quantum'}
K = 'solve@10'


def _dir(a):
    return os.path.join(RUNS, a.replace(':', '_'))


def _load(a):
    f = os.path.join(_dir(a), 'result.json')
    return json.load(open(f)) if os.path.exists(f) else None


def _last(path, n=1):
    try:
        lines = open(path).read().strip().splitlines()
        return lines[-n:]
    except OSError:
        return []


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _pct(x):
    return '  -  ' if x is None else '%4.0f%%' % (100 * x)


def _line(value, win, kill, higher=True):
    """WIN / KILL / between, and 'repeat' when within 5 points of a line."""
    if value is None:
        return 'waiting'
    verdict = 'WIN' if value >= win else 'KILL' if value < kill else 'between'
    near_win = abs(value - win) < 0.05
    near_kill = (kill / 2 <= value <= kill * 2) if kill < 0.05 else abs(value - kill) < 0.05
    if near_win or near_kill:
        verdict += ' (at the line: repeat with 2 more seeds)'
    return verdict


def _stage_b(path, title, label, names):
    """Round-by-round table and the Test 3 / Test 4 line: gain over 8 rounds against the control."""
    if not os.path.exists(path):
        return []
    hist = json.load(open(path))['history']
    ctrl = json.load(open(STAGE_B_CONTROL))['history'] if os.path.exists(STAGE_B_CONTROL) else []
    names = [n for n in names if n in hist[0]['scores']]
    ctrl_ok = bool(ctrl) and all(n in ctrl[0]['scores'] for n in names)
    out = ['', title, 'round  bank  ' + '  '.join('%8s' % n.split('.')[1][:8] for n in names)]
    mean = lambda h: _mean([h['scores'][n] for n in names])
    for i, h in enumerate(hist):
        c = ctrl[i] if ctrl_ok and i < len(ctrl) else None
        out.append('%5d %5d  ' % (h['round'], h['bank']) + '  '.join('%8s' % _pct(h['scores'][n]) for n in names)
                   + '   mean %s, control %s' % (_pct(mean(h)), _pct(mean(c)) if c else '  -  '))
    if len(hist) > 1:
        gain = mean(hist[-1]) - mean(hist[0])
        cgain = mean(ctrl[min(len(ctrl), len(hist)) - 1]) - mean(ctrl[0]) if ctrl_ok and len(ctrl) > 1 else None
        v = 'WIN' if gain >= 0.15 and (cgain is None or gain - cgain >= 0.10) else \
            'KILL' if gain < 0.05 or (cgain is not None and gain - cgain < 0.05) else 'between'
        if cgain is None:
            v += ' (control not finished)'
        out.append('%s gain %+.0f pts (control %s) -> %s' % (
            label, 100 * gain, '%+.0f pts' % (100 * cgain) if cgain is not None else '-', v))
    return out


def status():
    out = []
    for a in ARMS:
        r = _load(a)
        if r:
            out.append('%-18s done  %5d steps  %4.1fM problems (%2.0f%% fresh)'
                       % (a, r['steps'], (r['fresh'] + r['repeat']) / 1e6,
                          100 * r['fresh'] / max(1, r['fresh'] + r['repeat'])))
        elif os.path.exists(os.path.join(_dir(a), 'train.log')):
            last = _last(os.path.join(_dir(a), 'train.log'))
            out.append('%-18s RUNNING  %s' % (a, last[0][:90] if last else ''))
        else:
            out.append('%-18s waiting' % a)
    q = _last(os.path.join(RUNS, 'queue.log'), 3)
    if q:
        out.append('queue: ' + ' | '.join(l[:120] for l in q))
    return out


def verdict():
    res = {a: _load(a) for a in ARMS}
    sc = {a: (r['scores'] if r else {}) for a, r in res.items()}

    def get(a, n, k=K):
        return sc[a].get(n, {}).get(k)

    out = ['', 'TEST 1  unseen laws, solved in 10 tries (1 try)']
    out.append('%-30s %-5s %11s %11s %11s %7s %9s' % ('law', 'tier', 'full', 'ceiling', 'one domain', 'random',
                                                      'no random'))
    for n, tier in HELD_LAWS.items():
        out.append('%-30s %-5s %s (%s) %s (%s) %s (%s) %s %9s' % (
            n, tier, _pct(get('full', n)), _pct(get('full', n, 'solve@1')),
            _pct(get('ceiling', n)), _pct(get('ceiling', n, 'solve@1')),
            _pct(get(SINGLE[n], n)), _pct(get(SINGLE[n], n, 'solve@1')), _pct(get('random', n)),
            _pct(get('full-norandom', n))))
    bs = json.load(open(BRUTE_SOLVE))['laws'] if os.path.exists(BRUTE_SOLVE) else {}
    if bs:
        out.append('same first 50 problems: model (10 tries) vs brute force (10 s each)')
        for n in HELD_LAWS:
            ranks = sc['full'].get(n, {}).get('first_valid_rank')
            per = bs.get(n, {}).get('per_problem')
            m50 = None if ranks is None else _mean([r >= 0 for r in ranks[:50]])
            b50 = None if not per else _mean([bool(x) for x in per])
            fp_m, fp_b = sc['full'].get(n, {}).get('fingerprint50'), bs.get(n, {}).get('fingerprint50')
            warn = '  WARNING: different problems' if fp_m and fp_b and fp_m != fp_b else ''
            out.append('  %-30s model %s  brute %s%s' % (n, _pct(m50), _pct(b50), warn))
    near = _mean([get('full', n) for n, t in HELD_LAWS.items() if t == 'near'])
    far = _mean([get('full', n) for n, t in HELD_LAWS.items() if t == 'far'])
    diffs = [get('full', n) - get(SINGLE[n], n) for n in HELD_LAWS
             if get('full', n) is not None and get(SINGLE[n], n) is not None]
    transfer = _mean(diffs) if len(diffs) == len(HELD_LAWS) else None
    ceil = _mean([get('ceiling', n) for n in HELD_LAWS]) if sc['ceiling'] else None
    full4 = _mean([get('full', n) for n in HELD_LAWS]) if sc['full'] else None
    rand4 = _mean([get('random', n) for n in HELD_LAWS]) if sc['random'] else None
    out.append('near tier  %s  -> %s' % (_pct(near), _line(near, 0.50, 0.15)))
    out.append('far tier   %s  -> %s' % (_pct(far), _line(far, 0.20, 0.01)))
    out.append('transfer   %s  -> %s' % ('  -  ' if transfer is None else '%+4.0f pts' % (100 * transfer),
                                         _line(transfer, 0.15, 0.05)))
    if ceil is not None:
        out.append('ceiling    %s  -> %s' % (_pct(ceil), 'VOID: rerun at 60 min' if ceil < 0.5 else 'test valid'))
    if full4 is not None and rand4 is not None:
        out.append('sceptic    random %s vs full %s -> %s' % (
            _pct(rand4), _pct(full4), 'REDESIGN: physics content is not what generalises'
            if full4 - rand4 < 0.05 else 'physics content helps'))

    out += _stage_b(STAGE_B, 'STAGE B  self-training on the held-out laws from the full model, checker only (10 tries)',
                    'stage B', list(HELD_LAWS))
    brute = json.load(open(BRUTE))['links'] if os.path.exists(BRUTE) else {}
    if sc['full'] or brute:
        out += ['', 'TEST 2  unseen bridges: model (10 tries) vs brute force (10 s), same first 50 problems']
        out.append('%-24s %-5s %7s %7s %9s' % ('link', 'tier', 'model', 'brute', 'model@200'))
        tiers = {'near': ([], []), 'far': ([], []), 'long': ([], [])}
        for n, tier in HELD_LINKS.items():
            ranks = sc['full'].get(n, {}).get('first_valid_rank')
            b = brute.get(n, {}).get('per_problem')
            m50 = None if ranks is None else _mean([r >= 0 for r in ranks[:50]])
            fp_m = sc['full'].get(n, {}).get('fingerprint50')
            fp_b = brute.get(n, {}).get('fingerprint50')
            if fp_m and fp_b and fp_m != fp_b:
                out.append('WARNING %s: model and brute force saw different problems' % n)
            b50 = None if not b else _mean([bool(x) for x in b])
            tiers[tier][0].append(m50)
            tiers[tier][1].append(b50)
            out.append('%-24s %-5s %7s %7s %9s' % (n[5:], tier, _pct(m50), _pct(b50), _pct(get('full', n))))
        for tier, (m, b) in tiers.items():
            mm, bb = _mean(m), _mean(b)
            if tier == 'near':
                v = _line(mm, 0.50, 0.15)
            elif tier == 'long':
                if mm is None:
                    v = 'waiting'
                elif mm < 0.02:
                    v = 'KILL'
                elif mm >= 0.20 and (bb is None or mm > bb):
                    v = 'WIN' if bb is not None else 'WIN on rate (brute force not run)'
                else:
                    v = 'between'
            else:
                v = 'no line (cost comparison)'
            out.append('%-5s tier  model %s  brute %s  -> %s' % (tier, _pct(mm), _pct(bb), v))
    out += _families()
    return out


def _families():
    """Test 4: long families cracked (kept laws solve half the test pairs or more), model against brute force."""
    if not os.path.exists(REUSE):
        return []
    fam = json.load(open(REUSE))['families']
    out = ['', 'TEST 4  cracking a long law from 50 fresh pairs, then reusing it on the 200 test pairs',
           '%-24s %22s %22s' % ('link', 'brute force (10 s)', 'model (24 tries)'),
           '%-24s %11s %10s %11s %10s' % ('', 'pairs', 'test', 'pairs', 'test')]
    cracked = {'brute': set(), 'model': set()}
    for n, row in fam.items():
        cells = []
        for who in ('brute', 'model'):
            r = row.get(who)
            cells += [_pct(r and r['cracked']), _pct(r and r['reuse_solve'])]
            if r and r['reuse_solve'] >= 0.5:
                cracked[who].add(n)
        out.append('%-24s %11s %10s %11s %10s' % (n[5:], *cells))
    only_model = cracked['model'] - cracked['brute']
    v = 'WIN' if len(only_model) >= 2 else 'KILL' if not only_model else 'between'
    out.append('families cracked: brute force %d, model %d, model only %d -> %s'
               % (len(cracked['brute']), len(cracked['model']), len(only_model), v))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--md')
    a = ap.parse_args()
    lines = status() + verdict()
    print('\n'.join(lines))
    if a.md:
        with open(a.md, 'w') as f:
            f.write('# Galileo results\n\n```\n' + '\n'.join(lines) + '\n```\n')
            for arm in ARMS:
                r = _load(arm)
                if r:
                    f.write('\n## %s\n\n%d steps in %.0f minutes, %d fresh and %d repeated problems, '
                            '%.1fM weights\n\n' % (arm, r['steps'], r['minutes'], r['fresh'],
                                                   r['repeat'], r['weights'] / 1e6))
                    f.write('| test set | n | solve@1 | solve@10 | exact@1 |\n|---|---|---|---|---|\n')
                    for n, s in r['scores'].items():
                        f.write('| %s | %d | %.3f | %.3f | %.3f |\n'
                                % (n, s['n'], s['solve@1'], s[K], s['exact@1']))


if __name__ == '__main__':
    main()
