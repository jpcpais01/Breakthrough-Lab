"""Training data, made fresh while the model trains.

Worker processes draw problems without end. The training loop never waits
for them: when fresh problems run short it repeats recent ones from a pool,
and it reports how much of each it used. A worker that dies hands its error
to the training loop instead of leaving it waiting.
"""
import collections
import multiprocessing as mp
import queue
import random
import traceback
import numpy as np
import torch
from .lang import encode, PAD, BOS, EOS
from .gen import sampler


def _work(mixture, seed, out, chunk):
    try:
        stream = sampler(mixture, seed)
        while True:
            items = []
            for _ in range(chunk):
                p = next(stream)
                items.append((np.array(encode(p.src()), np.int16), np.array(encode(p.tgt()), np.int16)))
            out.put(items)
    except KeyboardInterrupt:
        pass
    except BaseException:
        out.put(traceback.format_exc())


def collate(items, device):
    """Pad a list of (src, tgt) id arrays into two tensors; tgt gets BOS and EOS."""
    S = max(len(s) for s, _ in items)
    T = max(len(t) for _, t in items) + 2
    src = np.full((len(items), S), PAD, np.int64)
    tgt = np.full((len(items), T), PAD, np.int64)
    for i, (s, t) in enumerate(items):
        src[i, :len(s)] = s
        tgt[i, 0] = BOS
        tgt[i, 1:1 + len(t)] = t
        tgt[i, 1 + len(t)] = EOS
    return torch.from_numpy(src).to(device), torch.from_numpy(tgt).to(device)


class Feeder:
    def __init__(self, mixture, seed, workers, batch, pool=300_000, window=16, chunk=64):
        ctx = mp.get_context('spawn')
        self.q = ctx.Queue(maxsize=4 * max(1, workers) + 8)
        self.procs = [ctx.Process(target=_work, args=(mixture, seed * 1000 + i, self.q, chunk),
                                  daemon=True) for i in range(workers)]
        for p in self.procs:
            p.start()
        self.batch, self.window = batch, window
        self.fresh_items = []
        self.pool, self.pool_cap, self.pool_at = [], pool, 0     # ring of recent problems
        self.ready = collections.deque()
        self.rng = random.Random(seed)
        self.fresh = self.repeat = 0

    def _take(self, block):
        try:
            got = self.q.get(timeout=120) if block else self.q.get_nowait()
        except queue.Empty:
            if block or not all(p.is_alive() for p in self.procs):
                raise RuntimeError('data workers stopped producing')
            return False
        if isinstance(got, str):
            raise RuntimeError('a data worker failed:\n' + got)
        self.fresh_items.extend(got)
        return True

    def _refill(self):
        need = self.batch * self.window
        while self._take(False):
            if len(self.fresh_items) >= need:
                break
        while len(self.fresh_items) + len(self.pool) < need:     # start-up only
            self._take(True)
        items, self.fresh_items = self.fresh_items[:need], self.fresh_items[need:]
        self.fresh += len(items)
        again = self.rng.choices(self.pool, k=need - len(items)) if len(items) < need else []
        self.repeat += len(again)
        for it in items:                                       # remember the fresh ones
            if len(self.pool) < self.pool_cap:
                self.pool.append(it)
            else:
                self.pool[self.pool_at] = it
                self.pool_at = (self.pool_at + 1) % self.pool_cap
        items = items + again
        items.sort(key=lambda it: len(it[0]))                  # similar lengths share a batch
        cuts = [items[i:i + self.batch] for i in range(0, need, self.batch)]
        self.rng.shuffle(cuts)
        self.ready.extend(cuts)

    def next_items(self):
        """The next batch as a list of (src ids, tgt ids) arrays."""
        if not self.ready:
            self._refill()
        return self.ready.popleft()

    def next(self, device):
        return collate(self.next_items(), device)

    def close(self):
        for p in self.procs:
            p.terminate()
