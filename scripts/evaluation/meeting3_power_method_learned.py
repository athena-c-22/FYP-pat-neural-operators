"""Task 3 with the learned operators: power method on G o F, A* o F and G o A.

Model sets (each gives a learned forward F and a learned adjoint G):
    separate : checkpoints/meeting3/forward_seed0.pt + adjoint_seed0.pt
    C0, C10  : the joint checkpoints joint_C0_matched_seed0.pt / joint_C10_matched_seed0.pt

Operators M (all map a 64x64 image to a 64x64 image):
    GF  = G(F(q))        both learned     (no k-Wave calls)
    AtF = A*(F(q))       learned forward, k-Wave adjoint  (1 k-Wave call)
    GA  = G(A(q))        k-Wave forward, learned adjoint  (1 k-Wave call)

For each (set, operator, seed, iteration cap) the dominant eigenpair is found with the same
``power_method`` as the k-Wave run. Each result is its own file in ``--out-dir`` (JSON with seed,
git commit, command and the Rayleigh-quotient history, plus the vector as .npy); existing files
are skipped, never overwritten. For every (set, operator) a *probe* is also stored: the Rayleigh
quotient <q, M q> at the dominant vector q of the k-Wave long run, which does not depend on the
learned operator converging.

G o F is not symmetric unless G is the adjoint of F, and F and G are nonlinear networks, so what
the iteration finds is the fixed point of a normalised map, not necessarily a true eigenvector.

    python -m scripts.evaluation.meeting3_power_method_learned --sets C10 --ops GF --seeds 20261207 --max-iter 5 --out-dir <tmp>
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from pat_fno.models.learned_adjoint import LearnedAdjoint
from pat_fno.models.learned_forward import LearnedForward
from scripts.evaluation.adjoint_consistency import make_setting
from scripts.evaluation.meeting3_power_method import SEED, SHAPE, power_method
from scripts.evaluation.meeting3_reconstruction import CONDITION, Operators, load_model

ROOT = Path(__file__).resolve().parents[2]
CK = ROOT / "checkpoints" / "meeting3"
SETS = {"separate": ("forward_seed0.pt", "adjoint_seed0.pt", None),
        "C0": ("joint_C0_matched_seed0.pt", "joint_C0_matched_seed0.pt", ("F", "G")),
        "C10": ("joint_C10_matched_seed0.pt", "joint_C10_matched_seed0.pt", ("F", "G"))}
OPS = ("GF", "AtF", "GA")
KWAVE_VECTOR = ROOT / "results" / "meeting3" / "task3_kwave_long_seed20261207"  # .npy / .json


def build_ops(set_name: str, setting) -> Operators:
    f_file, g_file, keys = SETS[set_name]
    if keys is None:
        fm = load_model(CK / f_file, LearnedForward)[0]
        gm = load_model(CK / g_file, LearnedAdjoint)[0]
    else:
        fm = load_model(CK / f_file, LearnedForward, keys[0])[0]
        gm = load_model(CK / g_file, LearnedAdjoint, keys[1])[0]
    return Operators(setting, fm, gm)


def operator(ops: Operators, name: str):
    return {"GF": lambda q: ops.G(ops.F(q)),
            "AtF": lambda q: ops.At(ops.F(q)),
            "GA": lambda q: ops.G(ops.A(q))}[name]


def git_commit() -> str:
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=list(SETS), choices=list(SETS))
    ap.add_argument("--ops", nargs="+", default=list(OPS), choices=OPS)
    ap.add_argument("--seeds", nargs="+", type=int, default=[SEED, 1, 2])
    ap.add_argument("--max-iter", type=int, default=50)
    ap.add_argument("--tol", type=float, default=1e-4)
    ap.add_argument("--no-probe", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "meeting3" / "task3_learned")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    setting = make_setting(CONDITION)
    commit = git_commit()
    q_kw = np.load(KWAVE_VECTOR.with_suffix(".npy"))
    lam_kw = json.loads(KWAVE_VECTOR.with_suffix(".json").read_text())["lambda_max"]

    for set_name in args.sets:
        ops = build_ops(set_name, setting)
        for op_name in args.ops:
            M = operator(ops, op_name)
            if not args.no_probe:  # Rayleigh quotient of M at the k-Wave dominant vector
                path = args.out_dir / f"{set_name}_{op_name}_probe.json"
                if not path.exists():
                    mq = M(q_kw)
                    path.write_text(json.dumps({
                        "set": set_name, "operator": op_name, "probe": "k-Wave long-run dominant vector",
                        "rayleigh_at_kwave_vector": float(np.vdot(q_kw, mq)), "kwave_lambda": lam_kw,
                        "ratio": float(np.vdot(q_kw, mq)) / lam_kw,
                        "norm_Mq": float(np.linalg.norm(mq)), "git_commit": commit,
                        "command": " ".join(sys.argv)}, indent=2))
                    print(f"{set_name} {op_name} probe: <q,Mq> = {np.vdot(q_kw, mq):.4g} "
                          f"(k-Wave {lam_kw:.4g})", flush=True)
            for seed in args.seeds:
                stem = f"{set_name}_{op_name}_seed{seed}_it{args.max_iter}"
                path = args.out_dir / f"{stem}.json"
                if path.exists():
                    print(f"{stem}: exists, skipped", flush=True)
                    continue
                t0 = time.time()
                lam, q, history = power_method(M, SHAPE, seed, args.tol, args.max_iter)
                elapsed = time.time() - t0
                np.save(path.with_suffix(".npy"), q)
                path.write_text(json.dumps({
                    "set": set_name, "operator": op_name, "lambda": float(lam), "iterations": len(history),
                    "converged": len(history) > 1 and abs(history[-1] - history[-2]) < args.tol * abs(history[-1]), "history": [float(h) for h in history],
                    "tol": args.tol, "max_iter": args.max_iter, "seed": seed, "git_commit": commit,
                    "command": " ".join(sys.argv), "seconds": elapsed,
                    "note": "if converged, q is the vector lambda was computed from; at the iteration cap, "
                            "q is one update ahead of lambda"}, indent=2))
                print(f"{stem}: lambda {lam:.5g} after {len(history)} iterations, {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()
