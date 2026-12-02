"""The published model of the closest paper as an opponent and a reference
line: PFLM (arXiv 2610.05879, weights lennartcb/pflm1, Apache-2.0), 300M
parameters, trained only on synthetic data, learns by reading with frozen
weights.

Two measurements on exactly our bytes:
  static   the race protocol: read S[:N], then score held-out windows. One
           full pass per window, so at large N only the first windows are
           scored, within a time budget; the count is recorded.
  streams  that paper's own protocol: cost of each byte given all bytes before
           it, on the same 2^20-byte streams our models read.

Runs last and in its own process, so a failure here cannot touch the race.
"""
import json
import os
import subprocess
import sys
import time

import numpy as np
import torch

BUDGET = 300          # seconds per N for the static protocol


def edges_for(n):
    e = [256]
    while e[-1] * 2 <= n:
        e.append(e[-1] * 2)
    return e


def costs(model, data: bytes):
    with torch.no_grad():
        b = model.bits_per_byte(data)
    return np.asarray(b.float().cpu() if torch.is_tensor(b) else b, dtype=np.float64).reshape(-1)


def save(res, out):
    json.dump(res, open(out + ".tmp", "w"), indent=1)
    os.replace(out + ".tmp", out)


def main(data, out, seg, sizes):
    con = out + ".constraints.txt"
    open(con, "w").write(f"torch=={torch.__version__.split('+')[0]}\n")   # never let pip swap the GPU build
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pflm1[hf]", "-c", con])
    import pflm1  # noqa: F401  (registers the model class)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained("lennartcb/pflm1", dtype="bfloat16").cuda().eval()
    res = {"static": {}, "streams": {}}
    S = np.load(f"{data}/fi_S.npy").tobytes()
    T = np.load(f"{data}/fi_T.npy").tobytes()
    Tw = [T[i:i + seg] for i in range(0, len(T) - seg + 1, seg)]
    for N in [0] + sizes:
        t0, each = time.time(), []
        for w in Tw:
            each.append(float(costs(model, S[:N] + w)[-(seg - 1):].mean()))
            if time.time() - t0 > BUDGET and len(each) >= 4:
                break
        res["static"][str(N)] = {"test": float(np.mean(each)), "windows": len(each), "test_windows": each}
        print(f"static N={N}: {np.mean(each):.3f} bits/byte on {len(each)} windows, {time.time() - t0:.0f} s", flush=True)
        save(res, out)
    for f in sorted(os.listdir(f"{data}/preq")):
        lang = f[:-4]
        X = np.load(f"{data}/preq/{f}")
        ed = edges_for(X.shape[1])
        rows = []
        for x in X:
            b = costs(model, x.tobytes())
            if len(b) == len(x) - 1:
                b = np.concatenate([[0.0], b])
            rows.append([float(b[(ed[i - 1] if i else 1):e].mean()) for i, e in enumerate(ed)])
        res["streams"][lang] = {"edges": ed, "bits": [float(v) for v in np.mean(rows, 0)], "streams": len(rows)}
        print(lang, [round(v, 2) for v in res["streams"][lang]["bits"]], flush=True)
        save(res, out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split(",")])
