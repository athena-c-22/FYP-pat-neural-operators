"""Task 3: power method on A*A (k-Wave only for now).

k-Wave only: the learned variants (G o F, A* o F, G o A) need the Task 2 networks.

    python -m scripts.evaluation.meeting3_power_method --out results/meeting3/task3_kwave.json

Later the same function will be called with other operators (G o F, A* o F, G o A): you only
need to change what ``apply_M`` does.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from scripts.evaluation.adjoint_consistency import apply_adjoint, apply_forward, make_setting

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261207
SHAPE = (64, 64)  # image domain


def power_method(apply_M, shape, seed, tol=1e-4, max_iter=50):
    """Dominant eigenpair of the operator M = apply_M, by power iteration.

    apply_M(q) takes an image of ``shape`` and returns an image of the same shape.
    Returns (lam, q, history), where q has unit norm and history is the list of Rayleigh
    quotients, one per iteration.

    Steps:
      1. Start from a seeded random image q (np.random.default_rng(seed)) and scale it to
         unit norm: q / np.linalg.norm(q).
      2. Loop up to max_iter times:
           a. w = apply_M(q)
           b. Rayleigh quotient lam = <q, w> = np.vdot(q, w)   (q has norm 1)
           c. stop if lam has changed by less than tol relative to the previous lam
           d. q = w / ||w||
         Append every lam to history.
      3. Return lam, q, history.
    Think about: why does repeating q <- M q / ||M q|| find the largest eigenvalue? What happens
    to the components of q along the other eigenvectors after k steps?
    """
    rng = np.random.default_rng(seed)
    q = rng.standard_normal(shape)
    q /= np.linalg.norm(q)
    history, lam_prev = [], None
    for _ in range(max_iter):
        w = apply_M(q)
        lam = float(np.vdot(q, w))  # Rayleigh quotient, ||q|| = 1
        history.append(lam)
        if lam_prev is not None and abs(lam - lam_prev) < tol * abs(lam):
            break  # q is the vector this lam was computed from
        lam_prev = lam
        q = w / np.linalg.norm(w)
    return lam, q, history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "meeting3" / "task3_kwave.json")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--max-iter", type=int, default=50)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} exists; choose another --out")
    s = make_setting("periodic_theta89")

    def apply_M(q):  # A* A q with k-Wave: one forward and one adjoint call (~3.3 s)
        y = np.asarray(apply_forward("kwave", q, s), dtype=np.float64)
        return np.asarray(apply_adjoint("kwave", y, s), dtype=np.float64)

    t0 = time.time()
    lam, q, history = power_method(apply_M, SHAPE, args.seed, args.tol, args.max_iter)
    elapsed = time.time() - t0

    # Rayleigh quotient of A*A is ||A q||^2, so lam is already sigma_max^2. Do not square again.
    sigma = float(np.sqrt(lam))
    # Independent check: lam = <q, A*A q> should equal ||A q||^2 (to the adjoint mismatch).
    aq = np.asarray(apply_forward("kwave", q, s), dtype=np.float64)
    check = float(np.vdot(aq, aq))
    print(f"check ||A q||^2 = {check:.6g}, relative difference from lambda {abs(check - lam) / lam:.2e}")
    print(f"lambda_max(A*A) = {lam:.6g} (= sigma_max^2), sigma_max = ||A|| = {sigma:.6g}, "
          f"{len(history)} iterations, {elapsed:.0f}s")

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out.with_suffix(".npy"), q)
    args.out.write_text(json.dumps({
        "operator": "A*A (k-Wave)", "lambda_max": float(lam), "sigma_max": sigma,
        "norm_Aq_squared": check, "iterations": len(history), "history": [float(h) for h in history], "tol": args.tol,
        "max_iter": args.max_iter, "seed": args.seed, "git_commit": commit,
        "command": " ".join(sys.argv), "seconds": elapsed}, indent=2))


if __name__ == "__main__":
    main()
