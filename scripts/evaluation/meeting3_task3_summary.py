"""Summary table and figure for the power method on the learned operators.

Reads ``results/meeting3/task3_learned/`` (written by ``meeting3_power_method_learned``) and the
k-Wave reference runs, and writes ``task3_learned_summary.md`` and ``task3_learned_vectors.png``.

    python -m scripts.evaluation.meeting3_task3_summary
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results" / "meeting3"
SETS = ("separate", "C0", "C10")
OPS = ("GF", "AtF", "GA")
OP_NAME = {"GF": "G∘F", "AtF": "A*∘F", "GA": "G∘A"}
SEEDS = (20261207, 1, 2)
LONG_SEED = 20261207


def load(d: Path, stem: str):
    p = d / f"{stem}.json"
    return (json.loads(p.read_text()), np.load(p.with_suffix(".npy")).ravel()) if p.exists() else (None, None)


def unit(v):
    return v / np.linalg.norm(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=RES / "task3_learned")
    ap.add_argument("--out-md", type=Path, default=RES / "task3_learned_summary.md")
    ap.add_argument("--out-png", type=Path, default=RES / "task3_learned_vectors.png")
    args = ap.parse_args()
    for p in (args.out_md, args.out_png):
        if p.exists():
            raise SystemExit(f"{p} exists; refusing to overwrite")
    d = args.dir
    kw_json = json.loads((RES / "task3_kwave_long_seed20261207.json").read_text())
    lam_kw = kw_json["lambda_max"]
    q_kw = unit(np.load(RES / "task3_kwave_long_seed20261207.npy").ravel())
    kw50 = [json.loads((RES / f"task3_kwave_seed{s}.json").read_text())["lambda_max"] for s in SEEDS]

    L = ["# Task 3: power method on the learned operators", "",
         "Setting periodic_theta89, images 64x64. Models: `separate` = forward_seed0 + adjoint_seed0; "
         "`C0`, `C10` = joint_C0 / joint_C10 (matched y', seed 0). One trained seed of each model set; "
         "3 power-method seeds at 50 iterations (tol 1e-4) and 1 seed for the long runs (tol 1e-6). "
         "Code: `scripts/evaluation/meeting3_power_method_learned.py`, raw files in "
         "`results/meeting3/task3_learned/`.", "",
         f"k-Wave reference: lambda = <q, A*A q> = {lam_kw:.4f} from the 300-iteration run "
         f"(still rising, so a lower bound); the 50-iteration runs gave "
         f"{', '.join(f'{x:.3f}' for x in kw50)}. lambda is the largest eigenvalue of the operator "
         "itself, not squared again.", "",
         "G o F is not symmetric, and F and G are nonlinear networks. What the iteration finds is the fixed "
         "point of a normalised map. 'conv' means the Rayleigh quotient changed by less than the "
         "tolerance between the last two iterations.", ""]

    # ---- 50 iterations -----------------------------------------------------------------------
    L += ["## 50 iterations, 3 seeds", "",
          "| Set | Operator | lambda per seed (iterations, conv) | mean lambda | mean / k-Wave | "
          "|cos| between seeds |", "|---|---|---|---|---|---|"]
    for s in SETS:
        for o in OPS:
            r = [load(d, f"{s}_{o}_seed{sd}_it50") for sd in SEEDS]
            lam = [x[0]["lambda"] for x in r]
            cs = [abs(unit(r[i][1]) @ unit(r[j][1])) for i in range(3) for j in range(i + 1, 3)]
            per = ", ".join(f"{x[0]['lambda']:.2f} ({x[0]['iterations']}, {'y' if x[0]['converged'] else 'n'})"
                            for x in r)
            L.append(f"| {s} | {OP_NAME[o]} | {per} | {np.mean(lam):.2f} | {np.mean(lam) / lam_kw:.2f} | "
                     f"{min(cs):.2f}-{max(cs):.2f} |")
    L.append("")

    # ---- long runs ---------------------------------------------------------------------------
    L += ["## Long runs (seed 20261207, tol 1e-6)", "",
          "| Set | Operator | iterations cap | lambda | conv | lambda at it 50 / 100 / 200 / last | "
          "|cos| 300-run vs its 50-run vector | lambda / k-Wave |", "|---|---|---|---|---|---|---|---|"]
    long_vec = {}
    for s in SETS:
        for o in OPS:
            for cap in (300, 2000):
                j, v = load(d, f"{s}_{o}_seed{LONG_SEED}_it{cap}")
                if j is None:
                    continue
                h = j["history"]
                at = " / ".join(f"{h[i - 1]:.3f}" if len(h) >= i else "-" for i in (50, 100, 200)) + f" / {h[-1]:.3f}"
                _, v50 = load(d, f"{s}_{o}_seed{LONG_SEED}_it50")
                L.append(f"| {s} | {OP_NAME[o]} | {cap} | {j['lambda']:.3f} | {'y' if j['converged'] else 'n'} "
                         f"({j['iterations']}) | {at} | {abs(unit(v) @ unit(v50)):.2f} | {j['lambda'] / lam_kw:.2f} |")
                if cap == 300 or (s, o) not in long_vec:
                    long_vec[(s, o)] = unit(v)
    L.append("")

    # ---- probe -------------------------------------------------------------------------------
    L += ["## Probe: Rayleigh quotient of each operator at the k-Wave dominant vector", "",
          "<q, M q> with q the dominant vector of the 300-iteration k-Wave run; k-Wave itself gives "
          f"{lam_kw:.3f}. This does not depend on the learned operator converging.", "",
          "| Set | " + " | ".join(OP_NAME[o] for o in OPS) + " |", "|---|---|---|---|"]
    for s in SETS:
        L.append(f"| {s} | " + " | ".join(
            f"{json.loads((d / f'{s}_{o}_probe.json').read_text())['rayleigh_at_kwave_vector']:.3f}" for o in OPS) + " |")
    L += ["", "## |cosine| of each long-run dominant vector with the k-Wave long-run vector", "",
          "(k-Wave's own vector differs between seeds, |cosine| 0.09-0.28 after 50 iterations, so this is "
          "weak evidence by itself; the probe above is the more direct test.)", "",
          "| Set | " + " | ".join(OP_NAME[o] for o in OPS) + " |", "|---|---|---|---|"]
    for s in SETS:
        L.append(f"| {s} | " + " | ".join(
            f"{abs(long_vec[(s, o)] @ q_kw):.3f}" if (s, o) in long_vec else "-" for o in OPS) + " |")
    L += ["", "## |cosine| between model sets (long-run vectors, same operator)", "",
          "| Operator | separate vs C0 | separate vs C10 | C0 vs C10 |", "|---|---|---|---|"]
    for o in OPS:
        v = [long_vec.get((s, o)) for s in SETS]
        L.append(f"| {OP_NAME[o]} | " + " | ".join(
            f"{abs(v[i] @ v[j]):.2f}" if v[i] is not None and v[j] is not None else "-"
            for i, j in ((0, 1), (0, 2), (1, 2))) + " |")
    args.out_md.write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---- figure ------------------------------------------------------------------------------
    fig, axes = plt.subplots(len(SETS), len(OPS) + 1, figsize=(10, 7.6))
    for i, s in enumerate(SETS):
        panels = [("k-Wave A*A", q_kw)] + [(OP_NAME[o], long_vec.get((s, o))) for o in OPS]
        for j, (title, v) in enumerate(panels):
            ax = axes[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            if v is None:
                ax.axis("off")
                continue
            v = v.copy()
            if v[np.argmax(np.abs(v))] < 0:  # sign is arbitrary; fix it for display
                v = -v
            m = np.abs(v).max()
            ax.imshow(v.reshape(64, 64), cmap="RdBu_r", vmin=-m, vmax=m)
            if i == 0:
                ax.set_title(title, fontsize=11)
            if j == 0:
                ax.set_ylabel(s, fontsize=11)
    fig.suptitle("Dominant vectors (long runs; each panel scaled to its own maximum; sign arbitrary)", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out_png, dpi=140)
    print(f"wrote {args.out_md} and {args.out_png}")


if __name__ == "__main__":
    main()
