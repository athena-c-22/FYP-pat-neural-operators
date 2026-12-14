"""Meeting 3, Task 4: four-way iterative reconstruction (forward x adjoint combinations).

    R     residual from k-Wave A,  direction from k-Wave A*     (reference)
    LA    residual from k-Wave A,  direction from learned G
    LF    residual from learned F, direction from k-Wave A*
    LFLA  residual from learned F, direction from learned G     (no k-Wave needed to run it)

Gradient descent x <- x - alpha g with g = D(r), r = K(x) - b, where K is the combination's
forward operator (A or F) and D its adjoint (A* or G), and an exact line search with the
combination's own forward (decision D4):

    alpha = max(0, <r, K g> / ||K g||^2).

F is a network and not exactly linear, so K g = F(g) is used as if it were. Starts:
    zero            x_0 = 0
    backprojection  x_0 = alpha_0 D(b), alpha_0 from the same line search (each combination
                    builds its own start from its own D and K).
b is always the true k-Wave data A(x_true).

Everything that is *logged* is measured with k-Wave: the physical loss 0.5||A x_k - b||^2 (kept by
linearity, r <- r - alpha A g; the drift against a fresh A x is recorded at the end), the
relative image error, and the cosine between the combination's direction and the reference
direction A*(A x_k - b) at the same x_k. A trajectory that stalls (alpha = 0) stops and its last
row is repeated, since nothing would change. ``t_method`` is the time the method itself needs
(its residual, direction and line-search forward); ``t_tracking`` is the logging overhead.
Times are only meaningful when this runs alone on the machine.

Images: the 20 held-out MNIST digits of ``select_images`` (smoothed like the training data), and
the first n test images of ellipses and vessels from ``data/meeting3/full``. Results are one
CSV and one npz of iterates per image, so an interrupted run resumes with ``--resume``.

    python -m scripts.evaluation.meeting3_reconstruction --n-per-family 5 --out results/meeting3/task4/pilot_separate
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from pat_fno.models.learned_adjoint import LearnedAdjoint
from pat_fno.models.learned_forward import LearnedForward
from scripts.data.meeting3_phantoms import smooth_image
from scripts.evaluation.adjoint_consistency import apply_adjoint, apply_forward, make_setting
from scripts.evaluation.heldout_gradient_comparison import select_images
from scripts.train.meeting3_train_operators import load_split

ROOT = Path(__file__).resolve().parents[2]
CONDITION = "periodic_theta89"
MNIST = ROOT / "outputs" / "datasets" / "mnist_large_v1" / CONDITION
FAMILIES = ("mnist", "ellipses", "vessels")
# name: (residual from learned F?, direction from learned G?)
COMBOS = {"R": (False, False), "LA": (False, True), "LF": (True, False), "LFLA": (True, True)}
STARTS = ("zero", "backprojection")


class Operators:
    """k-Wave A and A*, and the learned F and G, all as float64 numpy functions."""

    def __init__(self, setting, forward_model, adjoint_model):
        self.setting, self.fm, self.gm = setting, forward_model, adjoint_model

    def A(self, x):
        return np.asarray(apply_forward("kwave", x, self.setting), dtype=np.float64)

    def At(self, y):
        return np.asarray(apply_adjoint("kwave", y, self.setting), dtype=np.float64)

    @torch.no_grad()
    def F(self, x):
        return self.fm(torch.from_numpy(x[None].astype(np.float32)))[0].numpy().astype(np.float64)

    @torch.no_grad()
    def G(self, y):
        return self.gm(torch.from_numpy(y[None].astype(np.float32)))[0].numpy().astype(np.float64)


def load_model(path: Path, cls, key: str = "model"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["arguments"]
    model = cls(a["modes"], a["width"], a["layers"])
    model.load_state_dict(ck[key])
    return model.eval(), ck


def line_search(r, kg):
    """alpha = max(0, <r, K g> / ||K g||^2) and a status string."""
    denominator = float(np.sum(kg**2))
    if denominator == 0.0:
        return 0.0, "zero_denominator"
    alpha = float(np.sum(r * kg)) / denominator
    if alpha <= 0.0:
        return 0.0, "zero_step"
    return alpha, "ok"


def cosine(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    return float("nan") if nu == 0.0 or nv == 0.0 else float(np.sum(u * v) / (nu * nv))


def trajectory(name, start, x_true, b, ops, iterations):
    """Run one combination from one start. Returns (rows, iterates)."""
    f_res, g_dir = COMBOS[name]
    K = ops.F if f_res else ops.A
    D = ops.G if g_dir else ops.At
    if start == "zero":
        x, r_true = np.zeros_like(x_true), -b
    else:
        d0 = D(b)
        kd0 = K(d0)
        a0, _ = line_search(b, kd0)
        x = a0 * d0
        r_true = a0 * (ops.A(d0) if f_res else kd0) - b
    rows, images = [], []
    for k in range(iterations + 1):
        t0 = time.perf_counter()
        r_c = K(x) - b if f_res else r_true  # the method's own residual
        g = D(r_c)
        kg = K(g)
        alpha, status = line_search(r_c, kg)
        t_method = time.perf_counter() - t0
        t0 = time.perf_counter()
        g_ref = g if name == "R" else ops.At(r_true)  # reference direction at this x
        ag = kg if not f_res else ops.A(g)
        t_tracking = time.perf_counter() - t0
        rows.append({
            "combo": name, "start": start, "iteration": k,
            "physical_loss": 0.5 * float(np.sum(r_true**2)),
            "model_loss": 0.5 * float(np.sum(r_c**2)),
            "image_rel_l2": float(np.linalg.norm(x - x_true) / np.linalg.norm(x_true)),
            "cos_vs_reference": cosine(g, g_ref),
            "alpha": alpha if k < iterations else float("nan"),
            "step_status": status if k < iterations else "final",
            "t_method": t_method, "t_tracking": t_tracking, "repeated": False, "drift": "",
        })
        images.append(x.copy())
        if k == iterations:
            break
        if status != "ok":  # stalled: the state never changes again
            for j in range(k + 1, iterations + 1):
                rows.append(dict(rows[-1], iteration=j, repeated=True, alpha=float("nan"),
                                 step_status="final" if j == iterations else status,
                                 t_method=0.0, t_tracking=0.0))
                images.append(x.copy())
            break
        x = x - alpha * g
        r_true = r_true - alpha * ag
    fresh = ops.A(x) - b  # drift of the linearity-tracked residual against a fresh k-Wave call
    rows[-1]["drift"] = float(np.linalg.norm(fresh - r_true) / np.linalg.norm(fresh))
    return rows, np.stack(images)


def test_images(families, n, ops):
    """Per family: list of dicts with x_true (smoothed), b = A x_true and a source id."""
    out = {}
    if "mnist" in families:
        picks = select_images(MNIST)
        order = picks[0::2] + picks[1::2]  # nested subsets cover different digits
        items = []
        for rec in order[:n]:
            with h5py.File(MNIST / rec["shard"]) as h:
                p0 = h["p0"][rec["shard_offset"]]
            x = smooth_image(p0).astype(np.float64)
            items.append({"x_true": x, "b": ops.A(x), "source": rec["source_index"]})
        out["mnist"] = items
    split = load_split(ROOT / "data" / "meeting3" / "full", "test")
    for fam in ("ellipses", "vessels"):
        if fam in families:
            idx = np.flatnonzero(split["family"] == fam)[:n]
            out[fam] = [{"x_true": split["x"][i].astype(np.float64),
                         "b": split["y"][i].astype(np.float64), "source": int(i)} for i in idx]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--forward", type=Path, default=ROOT / "checkpoints/meeting3/forward_seed0.pt")
    ap.add_argument("--adjoint", type=Path, default=ROOT / "checkpoints/meeting3/adjoint_seed0.pt")
    ap.add_argument("--joint", type=Path, default=None,
                    help="joint checkpoint holding both F and G (overrides --forward and --adjoint)")
    ap.add_argument("--n-per-family", type=int, default=5)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--combos", nargs="+", default=list(COMBOS), choices=list(COMBOS))
    ap.add_argument("--starts", nargs="+", default=list(STARTS), choices=STARTS)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="continue in an existing --out folder")
    args = ap.parse_args()

    cfg_path = args.out / "config.json"
    if cfg_path.exists() and not args.resume:
        raise SystemExit(f"{args.out} already has a run; use --resume to continue it")
    (args.out / "rows").mkdir(parents=True, exist_ok=True)
    (args.out / "iterates").mkdir(exist_ok=True)

    if args.joint:
        fm, gm = load_model(args.joint, LearnedForward, "F")[0], load_model(args.joint, LearnedAdjoint, "G")[0]
    else:
        fm, gm = load_model(args.forward, LearnedForward)[0], load_model(args.adjoint, LearnedAdjoint)[0]
    ops = Operators(make_setting(CONDITION), fm, gm)
    ops.A(np.zeros((64, 64)))  # warm-up
    images = test_images(args.families, args.n_per_family, ops)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    if not cfg_path.exists():
        cfg_path.write_text(json.dumps({
            "arguments": {k: str(v) for k, v in vars(args).items()},
            "n_images": {f: len(v) for f, v in images.items()},
            "sources": {f: [it["source"] for it in v] for f, v in images.items()},
            "smoothing": "k-Wave Blackman, restore_max=False, also applied to the MNIST test digits",
            "git_commit": commit, "command": " ".join(sys.argv), "torch": torch.__version__,
        }, indent=2))

    t_start = time.time()
    for i in range(args.n_per_family):  # interleave families so a partial run stays balanced
        for fam in args.families:
            if i >= len(images[fam]):
                continue
            stem = f"{fam}_{i:03d}"
            csv_path = args.out / "rows" / f"{stem}.csv"
            if csv_path.exists():
                print(f"skip {stem}", flush=True)
                continue
            item, rows, iterates = images[fam][i], [], {}
            for start in args.starts:
                for name in args.combos:
                    r, imgs = trajectory(name, start, item["x_true"], item["b"], ops, args.iterations)
                    for row in r:
                        row.update(family=fam, image=i, source=item["source"])
                    rows += r
                    iterates[f"{start}__{name}"] = imgs
                    print(f"  {stem} {start:14s} {name:5s} final error {r[-1]['image_rel_l2']:.3f}  "
                          f"stalled {any(x['repeated'] for x in r)}", flush=True)
            np.savez_compressed(args.out / "iterates" / f"{stem}.npz", x_true=item["x_true"],
                                b=item["b"], **iterates)
            tmp = csv_path.with_suffix(".partial")
            with tmp.open("w", newline="") as h:
                w = csv.DictWriter(h, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            tmp.rename(csv_path)
            print(f"{stem} done, {time.time() - t_start:.0f}s elapsed", flush=True)


if __name__ == "__main__":
    main()
