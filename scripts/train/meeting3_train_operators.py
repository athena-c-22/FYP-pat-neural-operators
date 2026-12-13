"""Meeting 3, Task 2 (separate training): learned forward F or learned adjoint G.

    forward : F(x) -> y     trained on the clean triplets (x, y = A x)
    adjoint : G(y) -> z     trained on the clean triplets (y, z = A* y) *and* the residual pairs
                            (r, A* r) collected along gradient-descent paths

Loss: per-sample relative squared error ||pred - target||^2 / ||target||^2, averaged over the
batch (so that small residuals count as much as large clean data). Optimiser as in the earlier
G training: Adam, lr 2e-3, cosine decay, batch 16, best checkpoint on the validation split.
Architecture: the FNO of the earlier G (8 modes, width 16, 3 layers), for both networks.

Data splits are the ones stored by ``meeting3_generate.py`` and ``meeting3_residual_pairs.py``
(split by source). Normalisation statistics come from the training split only and are stored in
the checkpoint. Existing checkpoints and results are never overwritten.

    python -m scripts.train.meeting3_train_operators --mode forward --seed 0
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch

from pat_fno.models.learned_adjoint import LearnedAdjoint
from pat_fno.models.learned_forward import LearnedForward

ROOT = Path(__file__).resolve().parents[2]
FAMILIES = ("mnist", "ellipses", "vessels")


def load_split(folder: Path, split: str) -> dict[str, np.ndarray]:
    """All shards of one split: x, y, z (float32) and the family of each sample."""
    files = sorted(folder.glob(f"*_{split}_*.h5"))
    if not files:
        raise FileNotFoundError(f"no {split} shards in {folder}")
    cols = {"x": [], "y": [], "z": [], "family": []}
    for path in files:
        with h5py.File(path) as h:
            for k in ("x", "y", "z"):
                cols[k].append(h[k][:])
            cols["family"] += [f.decode() for f in h["family"][:]]
    out = {k: np.concatenate(cols[k]) for k in ("x", "y", "z")}
    out["family"] = np.array(cols["family"])
    return out


def concat(parts: list[dict[str, np.ndarray]], names: list[str]) -> dict[str, np.ndarray]:
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("x", "y", "z", "family")}
    out["kind"] = np.concatenate([[n] * len(p["x"]) for p, n in zip(parts, names)])
    return out


def rel_l2_and_cosine(pred: np.ndarray, target: np.ndarray):
    """Per-sample relative L2 error and cosine similarity (flattened images / data)."""
    p, t = pred.reshape(len(pred), -1), target.reshape(len(target), -1)
    rel = np.linalg.norm(p - t, axis=1) / np.linalg.norm(t, axis=1)
    cos = (p * t).sum(1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1) + 1e-12)
    return rel, cos


def summarise(v: np.ndarray) -> dict:
    """Mean and median with interquartile range."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(med),
            "q25": float(q1), "q75": float(q3)}


@torch.no_grad()
def predict(model, inputs: np.ndarray, batch: int = 64) -> np.ndarray:
    model.eval()
    return np.concatenate([model(torch.from_numpy(inputs[i : i + batch])).numpy()
                           for i in range(0, len(inputs), batch)])


def adjointness_pairs(x: np.ndarray, y: np.ndarray, learned_x_of_y=None, learned_y_of_x=None,
                      z: np.ndarray | None = None) -> np.ndarray:
    """Cauchy-Schwarz-normalised adjointness error over all pairs (i, j) of one split.

    With G:  | <y_i, y_j> - <x_i, G(y_j)> | / (||y_i|| ||y_j||)    (y_i = A x_i, so the left
             side is <A x_i, y_j>)
    With F:  | <F(x_i), y_j> - <x_i, z_j> | / (||y_i|| ||y_j||)    (z_j = A* y_j, k-Wave)
    No k-Wave calls are needed; only stored triplets.
    """
    xf, yf = x.reshape(len(x), -1).astype(np.float64), y.reshape(len(y), -1).astype(np.float64)
    ny = np.linalg.norm(yf, axis=1)
    if learned_x_of_y is not None:  # G
        lhs, rhs = yf @ yf.T, xf @ learned_x_of_y.reshape(len(x), -1).astype(np.float64).T
    else:  # F
        lhs = learned_y_of_x.reshape(len(x), -1).astype(np.float64) @ yf.T
        rhs = xf @ z.reshape(len(z), -1).astype(np.float64).T
    return (np.abs(lhs - rhs) / (ny[:, None] * ny[None, :])).ravel()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--mode", choices=("forward", "adjoint"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--modes", type=int, default=8)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--no-residual", action="store_true", help="adjoint: clean triplets only")
    ap.add_argument("--triplets", type=Path, default=ROOT / "data" / "meeting3" / "full")
    ap.add_argument("--residual", type=Path, default=ROOT / "data" / "meeting3" / "residual")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "meeting3")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "meeting3")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    name = f"{args.mode}_{args.tag}seed{args.seed}"
    ckpt_path, log_path = args.ckpt_dir / f"{name}.pt", args.results_dir / f"{name}.json"
    if ckpt_path.exists() or log_path.exists():
        raise SystemExit(f"{name} already exists; refusing to overwrite")
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- data -------------------------------------------------------------------------------
    use_resid = args.mode == "adjoint" and not args.no_residual
    sets = {}
    for split in ("train", "validation", "test"):
        parts, names = [load_split(args.triplets, split)], ["clean"]
        if use_resid:
            parts.append(load_split(args.residual, split))
            names.append("residual")
        sets[split] = concat(parts, names)
    src, tgt = ("x", "y") if args.mode == "forward" else ("y", "z")
    tr = sets["train"]
    stats = (float(tr[src].mean()), float(tr[src].std()), float(tr[tgt].mean()), float(tr[tgt].std()))
    if args.mode == "forward":
        model = LearnedForward(args.modes, args.width, args.layers)
    else:
        model = LearnedAdjoint(args.modes, args.width, args.layers)
    model.set_stats(*stats)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_params} parameters; train {len(tr['x'])}, validation "
          f"{len(sets['validation']['x'])}, test {len(sets['test']['x'])} samples", flush=True)

    # ---- training ---------------------------------------------------------------------------
    inp, out = torch.from_numpy(tr[src]), torch.from_numpy(tr[tgt])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    val = sets["validation"]
    hist, best, best_state, t0 = [], (np.inf, -1), None, time.time()
    for ep in range(args.epochs):
        model.train()
        order = torch.randperm(len(inp), generator=gen)
        total, nb = 0.0, 0
        for s in range(0, len(order) - args.batch_size + 1, args.batch_size):
            b = order[s : s + args.batch_size]
            err = (model(inp[b]) - out[b]).flatten(1).pow(2).sum(1)
            loss = (err / out[b].flatten(1).pow(2).sum(1).clamp_min(1e-12)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, nb = total + float(loss.detach()), nb + 1
        sched.step()
        v_rel = float(rel_l2_and_cosine(predict(model, val[src]), val[tgt])[0].mean())
        hist.append({"epoch": ep, "train_rel_sq": total / nb, "val_rel_l2": v_rel})
        if v_rel < best[0]:
            best, best_state = (v_rel, ep), {k: v.detach().clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep + 1}/{args.epochs}  train {total / nb:.4f}  val rel L2 {v_rel:.4f}  "
                  f"{time.time() - t0:.0f}s", flush=True)
    model.load_state_dict(best_state)

    # ---- held-out metrics on the test split -------------------------------------------------
    te = sets["test"]
    pred = predict(model, te[src])
    rel, cos = rel_l2_and_cosine(pred, te[tgt])
    metrics = {}
    for kind in dict.fromkeys(te["kind"]):
        for fam in (*FAMILIES, "all"):
            m = (te["kind"] == kind) & ((te["family"] == fam) | (fam == "all"))
            metrics[f"{kind}/{fam}"] = {"rel_l2": summarise(rel[m]), "cosine": summarise(cos[m])}
    clean = te["kind"] == "clean"
    if args.mode == "adjoint":  # G against the true k-Wave forward, via stored pairs
        err = adjointness_pairs(te["x"][clean], te["y"][clean], learned_x_of_y=pred[clean])
    else:  # F against the k-Wave adjoint
        err = adjointness_pairs(te["x"][clean], te["y"][clean], learned_y_of_x=pred[clean],
                                z=te["z"][clean])
    metrics["adjointness_vs_kwave_clean_test_pairs"] = summarise(err)
    ref = adjointness_pairs(te["x"][clean], te["y"][clean], learned_x_of_y=te["z"][clean])
    metrics["adjointness_of_stored_kwave_adjoint_same_pairs"] = summarise(ref)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    torch.save({"model": best_state, "arguments": vars(args) | {k: str(v) for k, v in vars(args).items()
                                                                if isinstance(v, Path)},
                "stats": stats, "best_epoch": best[1], "mode": args.mode}, ckpt_path)
    log_path.write_text(json.dumps({
        "name": name, "mode": args.mode, "n_params": n_params, "seed": args.seed,
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "n": {k: len(v["x"]) for k, v in sets.items()}, "stats": stats,
        "best_epoch": best[1], "best_val_rel_l2": best[0], "test_metrics": metrics,
        "git_commit": commit, "command": " ".join(sys.argv), "seconds": time.time() - t0,
        "python": platform.python_version(), "torch": torch.__version__, "history": hist,
    }, indent=1))
    print(f"{name}: best epoch {best[1]}, val {best[0]:.4f}, test (all clean) rel L2 "
          f"{metrics['clean/all']['rel_l2']['mean']:.4f}, cosine {metrics['clean/all']['cosine']['mean']:.4f}")


if __name__ == "__main__":
    main()
