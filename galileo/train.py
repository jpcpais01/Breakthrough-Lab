"""Train one arm for a fixed number of minutes, then score it.

    python -m galileo.train --arm full --minutes 30 --out runs/full
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import signal
import sys
import time
import torch
from .gen import arm, cpus, HELD_LAWS, HELD_LINKS, DEV_LAWS, DEV_LINKS
from .data import Feeder
from .model import Seq2Seq, n_params
from .evaluate import build_tests, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True)
    ap.add_argument('--minutes', type=float, default=30)
    ap.add_argument('--out', required=True)
    ap.add_argument('--width', type=int, default=512)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--workers', type=int, default=max(1, min(24, cpus() - 1)))
    ap.add_argument('--looks', type=int, default=6, help='quick checks during training')
    ap.add_argument('--n-law', type=int, default=300)
    ap.add_argument('--n-link', type=int, default=200)
    ap.add_argument('--beam', type=int, default=10)
    ap.add_argument('--threads', type=int, default=0, help='torch CPU threads (0: default)')
    ap.add_argument('--init', help='start from this checkpoint')
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    os.makedirs(a.out, exist_ok=True)
    done = os.path.join(a.out, 'result.json')
    if os.path.exists(done):
        print('already done:', done)
        return
    log = open(os.path.join(a.out, 'train.log'), 'a')

    def say(*parts):
        line = ' '.join(str(p) for p in parts)
        print(line, flush=True)
        log.write(line + '\n')
        log.flush()

    torch.manual_seed(a.seed)
    # A stop signal must still run the clean-up below, or the data workers outlive the run.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    feeder = Feeder(arm(a.arm), a.seed, a.workers, a.batch)      # start workers before CUDA
    pool = mp.get_context('spawn').Pool(max(1, a.workers))
    try:
        # Test sets: held-out laws for every arm; held-out links only where bridges are trained.
        dev = a.arm.startswith('dev')            # development arms never see the test sets
        laws, links_ = (DEV_LAWS, DEV_LINKS) if dev else (HELD_LAWS, HELD_LINKS)
        links = dev or a.arm in ('full', 'ceiling')
        names = list(laws) + (list(links_) if links else [])
        mix = [n for n, _ in arm(a.arm) if n not in names]        # what this arm trains on
        seen = mix[::max(1, len(mix) // 6)][:6]                   # a spread of it, as a sanity check
        if mix[-1] not in seen:
            seen.append(mix[-1])
        say('arm', a.arm, '| building test sets for', len(names) + len(seen), 'generators')
        tests = build_tests(names + seen, a.n_law, a.n_link, a.workers)
        quick = {n: tests[n][:40] for n in list(laws) + seen}

        model = Seq2Seq(a.width, a.layers, a.heads).to(device)
        if a.init:
            model.load_state_dict(torch.load(a.init, map_location=device)['model'])
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.98), weight_decay=0.01)
        say('model %.1fM weights | device %s | workers %d | batch %d | %.1f minutes'
            % (n_params(model) / 1e6, device, a.workers, a.batch, a.minutes))

        budget = a.minutes * 60
        spent, step, curve = 0.0, 0, []
        next_look = budget / a.looks
        run_loss, run_n = 0.0, 0
        while spent < budget:
            t0 = time.time()
            frac = spent / budget
            lr = a.lr * min(1.0, (step + 1) / 500) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
            for g in opt.param_groups:
                g['lr'] = lr
            src, tgt = feeder.next(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                loss = model(src, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            run_loss += loss.item()
            run_n += 1
            spent += time.time() - t0                            # scoring time is not counted
            if step % 100 == 0:
                total = feeder.fresh + feeder.repeat
                say('step %6d | %5.1f min | loss %.4f | %5.0f problems/s | fresh %3.0f%%'
                    % (step, spent / 60, run_loss / run_n, total / max(spent, 1e-9),
                       100 * feeder.fresh / max(total, 1)))
                run_loss, run_n = 0.0, 0
            if spent >= next_look and spent < budget:
                next_look += budget / a.looks
                r = score(model, device, quick, 1, pool)
                look = {n: v['solve@1'] for n, v in r.items()}
                curve.append({'minutes': round(spent / 60, 2), 'step': step, 'solve@1': look})
                say('look at %.1f min |' % (spent / 60),
                    ' '.join('%s %.0f%%' % (n.split('.')[1], 100 * v) for n, v in look.items()))

        torch.save({'model': model.state_dict(), 'cfg': model.cfg, 'arm': a.arm, 'step': step},
                   os.path.join(a.out, 'model.pt'))
        say('training done: %d steps, %d fresh and %d repeated problems' % (step, feeder.fresh, feeder.repeat))
        res = score(model, device, tests, a.beam, pool)
        for n, r in res.items():
            say('%-34s' % n, ' '.join('%s %s' % kv for kv in r.items()))
        json.dump({'arm': a.arm, 'args': vars(a), 'weights': n_params(model), 'steps': step,
                   'minutes': a.minutes, 'fresh': feeder.fresh, 'repeat': feeder.repeat,
                   'device': str(device), 'curve': curve, 'trained_laws_shown': seen, 'scores': res},
                  open(done, 'w'), indent=1)
        say('wrote', done)
    finally:
        feeder.close()
        pool.terminate()


if __name__ == '__main__':
    main()
