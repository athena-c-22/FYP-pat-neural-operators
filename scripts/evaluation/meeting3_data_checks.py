"""Task 1 consistency checks on Meeting 3 triplets.

1. Recomputing A x for 10 stored x reproduces the stored y.
2. Array shapes and the sensor-by-time order (data from a point source must mirror about the
   sensor above it, with nothing arriving before the travel time).
3. A is linear on stored data: A(x1 - x2) = y1 - y2.
4. Adjoint identity |<A x, y> - <x, A* y>| / (||A x|| ||y||) on 100 image pairs (x of one
   image, y of another; no new k-Wave calls) and 100 white-noise pairs.

Example::

    python -m scripts.evaluation.meeting3_data_checks --data data/meeting3/small
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np

from scripts.evaluation.adjoint_consistency import apply_adjoint, apply_forward, make_setting

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261207


def forward(x, s):
    return np.asarray(apply_forward("kwave", x, s), dtype=np.float64)


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def adjoint_error(ax, y, x, aty):
    return float(abs(np.vdot(ax, y) - np.vdot(x, aty)) / (np.linalg.norm(ax) * np.linalg.norm(y)))


def summary(v):
    v = np.asarray(v)
    return f"mean {v.mean():.2e}, median {np.median(v):.2e}, max {v.max():.2e}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "meeting3" / "small")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "meeting3" / "task1_checks.md")
    ap.add_argument("--noise-pairs", type=int, default=100)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose another --out")
    rng = np.random.default_rng(SEED)
    s = make_setting("periodic_theta89")

    x, y, z, family = [], [], [], []
    for path in sorted(args.data.glob("*.h5")):
        with h5py.File(path) as h:
            x += list(h["x"][:])
            y += list(h["y"][:])
            z += list(h["z"][:])
            family += [f.decode() for f in h["family"][:]]
    x, y, z = np.stack(x), np.stack(y), np.stack(z)
    n = len(x)
    lines = ["# Task 1 consistency checks", "",
             f"Data: `{args.data.name}`, {n} triplets, setting periodic_theta89, seed {SEED}.", ""]

    def report(text):
        lines.append(text)
        print(text, flush=True)

    report(f"- Shapes: x {x.shape[1:]}, y {y.shape[1:]}, z {z.shape[1:]}; dtype {x.dtype}.")
    for fam in dict.fromkeys(family):
        m = np.array([f == fam for f in family])
        report(f"- {fam} ({m.sum()}): x in [{x[m].min():.3f}, {x[m].max():.3f}], "
               f"y in [{y[m].min():.3f}, {y[m].max():.3f}], z in [{z[m].min():.3f}, {z[m].max():.3f}].")

    picks = rng.choice(n, 10, replace=False)
    diffs = [rel(forward(x[i], s), y[i]) for i in picks]
    report(f"- Recomputed A x vs stored y (10 images): max relative difference {max(diffs):.2e} "
           f"(pass < 1e-5: {max(diffs) < 1e-5}).")

    row, col = 20, 11  # depth below the sensor, position along it
    point = np.zeros((64, 64))
    point[row, col] = 1.0
    d = forward(point, s)
    # Periodic domain: sensors equally far either side of the source must record the same signal.
    k = np.arange(64)
    asym = float(np.linalg.norm(d[(col + k) % 64] - d[(col - k) % 64]) / np.linalg.norm(d))
    early = float(np.abs(d[:, : row - 4]).max() / np.abs(d).max())  # nothing before the travel time
    ok = d.shape == (64, 91) and asym < 1e-3 and early < 0.02
    report(f"- Point source at depth row {row}, column {col}: y has shape {d.shape}; mirror "
           f"difference about sensor {col} is {asym:.1e}; largest value before sample {row - 4} is "
           f"{early:.1e} of the peak. Order is (sensor, time): {ok}.")

    lin = [rel(forward(x[i] - x[j], s), (y[i] - y[j]).astype(np.float64))
           for i, j in (rng.choice(n, 2, replace=False) for _ in range(3))]
    report(f"- Linearity A(x1 - x2) vs y1 - y2 (3 pairs): max relative difference {max(lin):.2e}.")

    errs = {}
    for _ in range(100):
        i, j = rng.choice(n, 2, replace=False)
        errs.setdefault("images", []).append(adjoint_error(y[i], y[j], x[i], z[j]))
    for k in range(args.noise_pairs):
        xr, yr = rng.standard_normal((64, 64)), rng.standard_normal((64, 91))
        aty = np.asarray(apply_adjoint("kwave", yr, s), dtype=np.float64)
        errs.setdefault("white noise", []).append(adjoint_error(forward(xr, s), yr, xr, aty))
        if (k + 1) % 25 == 0:
            print(f"  noise pairs {k + 1}/{args.noise_pairs}", flush=True)
    for name, v in errs.items():
        report(f"- k-Wave adjoint identity, {name} ({len(v)} pairs): {summary(v)}.")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(
        {"seed": SEED, "git_commit": commit, "command": " ".join(sys.argv),
         "data": str(args.data), "n_triplets": n}, indent=2))


if __name__ == "__main__":
    main()
