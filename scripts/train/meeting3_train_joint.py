"""Joint training of the learned forward F and learned adjoint G with an adjointness penalty.

Per training sample, with (x, y = A x, z = A* y) a triplet:

    L = ||y - F(x)||^2 / ||y||^2  +  ||z - G(y)||^2 / ||z||^2
        + C * ( <F(x), y'> - <x, G(y')> )^2 / (||x|| ||y'||)^2

* The F term uses the clean triplets only (as in the separate F run).
* The G term uses the clean triplets and the residual pairs (r, A* r) (as in the separate G run).
* The penalty uses the clean triplets only. ``--pairing matched`` takes y' = y (the data of the
  same image); ``--pairing shuffled`` takes y' from another image of the batch.
* The checkpoint is chosen on the validation split by (mean F error + mean G error).

Optimiser, architecture and splits are those of ``meeting3_train_operators.py`` (Adam, lr 2e-3,
cosine decay, batch 16, 8 modes, width 16, 3 layers). Existing outputs are never overwritten.

    python -m scripts.train.meeting3_train_joint --C 1 --pairing matched --seed 0
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from pat_fno.models.learned_adjoint import LearnedAdjoint
from pat_fno.models.learned_forward import LearnedForward
from scripts.train.meeting3_train_operators import (
    FAMILIES, ROOT, adjointness_pairs, concat, load_split, predict, rel_l2_and_cosine, summarise)


def rel_sq(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-sample ||pred - target||^2 / ||target||^2."""
    return (pred - target).flatten(1).pow(2).sum(1) / target.flatten(1).pow(2).sum(1).clamp_min(1e-12)


def inner(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return (a.flatten(1) * b.flatten(1)).sum(1)


def penalty(F_x: torch.Tensor, x: torch.Tensor, y_prime: torch.Tensor, G_yp: torch.Tensor):
    """(<F(x), y'> - <x, G(y')>)^2 / (||x|| ||y'||)^2, per sample."""
    scale = inner(x, x) * inner(y_prime, y_prime)
    return (inner(F_x, y_prime) - inner(x, G_yp)).pow(2) / scale.clamp_min(1e-12)


def pair_adjointness(F_x: np.ndarray, x: np.ndarray, y: np.ndarray, G_y: np.ndarray):
    """|<F(x_i), y_j> - <x_i, G(y_j)>| / (||x_i|| ||y_j||) for all pairs (i, j).

    Returns (matched = diagonal, shuffled = off-diagonal)."""
    f = lambda a: a.reshape(len(a), -1).astype(np.float64)
    Fx, X, Y, G = f(F_x), f(x), f(y), f(G_y)
    err = np.abs(Fx @ Y.T - X @ G.T) / (np.linalg.norm(X, axis=1)[:, None] * np.linalg.norm(Y, axis=1)[None, :])
    off = ~np.eye(len(x), dtype=bool)
    return np.diag(err), err[off]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--C", type=float, required=True, help="weight of the adjointness penalty")
    ap.add_argument("--pairing", choices=("matched", "shuffled"), default="matched")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--modes", type=int, default=8)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--max-train", type=int, default=0, help="debug: use only this many training samples")
    ap.add_argument("--triplets", type=Path, default=ROOT / "data" / "meeting3" / "full")
    ap.add_argument("--residual", type=Path, default=ROOT / "data" / "meeting3" / "residual")
    ap.add_argument("--ckpt-dir", type=Path, default=ROOT / "checkpoints" / "meeting3")
    ap.add_argument("--results-dir", type=Path, default=ROOT / "results" / "meeting3")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    name = f"joint_C{args.C:g}_{args.pairing}_{args.tag}seed{args.seed}"
    ckpt_path, log_path = args.ckpt_dir / f"{name}.pt", args.results_dir / f"{name}.json"
    if ckpt_path.exists() or log_path.exists():
        raise SystemExit(f"{name} already exists; refusing to overwrite")
    args.ckpt_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ---- data: clean triplets + residual pairs (kind = clean / residual) --------------------
    sets = {s: concat([load_split(args.triplets, s), load_split(args.residual, s)], ["clean", "residual"])
            for s in ("train", "validation", "test")}
    tr = sets["train"]
    if args.max_train:
        keep = np.random.default_rng(args.seed).permutation(len(tr["x"]))[: args.max_train]
        tr = {k: v[keep] for k, v in tr.items()}
    clean_tr = tr["kind"] == "clean"
    F = LearnedForward(args.modes, args.width, args.layers)
    G = LearnedAdjoint(args.modes, args.width, args.layers)
    F.set_stats(float(tr["x"][clean_tr].mean()), float(tr["x"][clean_tr].std()),
                float(tr["y"][clean_tr].mean()), float(tr["y"][clean_tr].std()))
    G.set_stats(float(tr["y"].mean()), float(tr["y"].std()), float(tr["z"].mean()), float(tr["z"].std()))
    n_params = sum(p.numel() for p in F.parameters()) + sum(p.numel() for p in G.parameters())
    print(f"{name}: {n_params} parameters; train {len(tr['x'])} ({int(clean_tr.sum())} clean), "
          f"validation {len(sets['validation']['x'])}, test {len(sets['test']['x'])}", flush=True)

    X, Y, Z = (torch.from_numpy(tr[k]) for k in ("x", "y", "z"))
    CL = torch.from_numpy(clean_tr)
    params = list(F.parameters()) + list(G.parameters())
    opt = torch.optim.Adam(params, lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    gen = torch.Generator().manual_seed(args.seed)
    val = sets["validation"]
    vclean = val["kind"] == "clean"

    # ---- training -------------------------------------------------------------------------------
    hist, best, best_state, t0 = [], (np.inf, -1), None, time.time()
    for ep in range(args.epochs):
        F.train(); G.train()
        order = torch.randperm(len(X), generator=gen)
        acc, nb = np.zeros(4), 0
        for s in range(0, len(order) - args.batch_size + 1, args.batch_size):
            b = order[s : s + args.batch_size]
            x, y, z, cl = X[b], Y[b], Z[b], CL[b]
            G_y = G(y)
            l_g = rel_sq(G_y, z).mean()
            if cl.any():
                xc, yc = x[cl], y[cl]
                F_x = F(xc)
                l_f = rel_sq(F_x, yc).mean()
                if args.pairing == "matched" or len(yc) < 2:
                    yp, G_yp = yc, G_y[cl]
                else:  # y' from the next clean image of the batch
                    yp = yc.roll(1, dims=0)
                    G_yp = G(yp)
                l_p = penalty(F_x, xc, yp, G_yp).mean()
            else:
                l_f = l_p = torch.zeros(())
            loss = l_f + l_g + args.C * l_p
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc += [float(loss.detach()), float(l_f.detach()), float(l_g.detach()), float(l_p.detach())]
            nb += 1
        sched.step()
        v_f = float(rel_l2_and_cosine(predict(F, val["x"][vclean]), val["y"][vclean])[0].mean())
        v_g = float(rel_l2_and_cosine(predict(G, val["y"]), val["z"])[0].mean())
        acc /= nb
        hist.append({"epoch": ep, "train_loss": acc[0], "train_F": acc[1], "train_G": acc[2],
                     "train_penalty": acc[3], "val_F_rel_l2": v_f, "val_G_rel_l2": v_g})
        if v_f + v_g < best[0]:
            best = (v_f + v_g, ep)
            best_state = ({k: v.detach().clone() for k, v in F.state_dict().items()},
                          {k: v.detach().clone() for k, v in G.state_dict().items()})
        if ep % 10 == 0 or ep == args.epochs - 1:
            print(f"epoch {ep + 1}/{args.epochs}  F {acc[1]:.4f}  G {acc[2]:.4f}  penalty {acc[3]:.2e}  "
                  f"val F {v_f:.4f} G {v_g:.4f}  {time.time() - t0:.0f}s", flush=True)
    F.load_state_dict(best_state[0])
    G.load_state_dict(best_state[1])

    # ---- held-out metrics on the test split --------------------------------------------------
    te = sets["test"]
    clean = te["kind"] == "clean"
    pred_F, pred_G = predict(F, te["x"][clean]), predict(G, te["y"])
    metrics = {}
    for label, pred, tgt, mask in (("F", pred_F, te["y"][clean], clean),
                                   ("G", pred_G, te["z"], np.ones(len(te["x"]), bool))):
        rel, cos = rel_l2_and_cosine(pred, tgt)
        for kind in dict.fromkeys(te["kind"][mask]):
            for fam in (*FAMILIES, "all"):
                m = (te["kind"][mask] == kind) & ((te["family"][mask] == fam) | (fam == "all"))
                metrics[f"{label}/{kind}/{fam}"] = {"rel_l2": summarise(rel[m]), "cosine": summarise(cos[m])}
    xc, yc, zc = te["x"][clean], te["y"][clean], te["z"][clean]
    G_clean = pred_G[clean]
    metrics["G_adjointness_vs_kwave_clean_test_pairs"] = summarise(
        adjointness_pairs(xc, yc, learned_x_of_y=G_clean))
    metrics["F_adjointness_vs_kwave_clean_test_pairs"] = summarise(
        adjointness_pairs(xc, yc, learned_y_of_x=pred_F, z=zc))
    matched, shuffled = pair_adjointness(pred_F, xc, yc, G_clean)
    metrics["learned_pair_adjointness_matched"] = summarise(matched)
    metrics["learned_pair_adjointness_shuffled"] = summarise(shuffled)

    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    torch.save({"F": best_state[0], "G": best_state[1], "arguments": arguments,
                "best_epoch": best[1]}, ckpt_path)
    log_path.write_text(json.dumps({
        "name": name, "n_params": n_params, "seed": args.seed, "C": args.C, "pairing": args.pairing,
        "arguments": arguments, "n": {k: len(v["x"]) for k, v in sets.items()},
        "best_epoch": best[1], "best_val_F_plus_G": best[0], "test_metrics": metrics,
        "git_commit": commit, "command": " ".join(sys.argv), "seconds": time.time() - t0,
        "python": platform.python_version(), "torch": torch.__version__, "history": hist,
    }, indent=1))
    print(f"{name}: best epoch {best[1]}; test clean F rel L2 {metrics['F/clean/all']['rel_l2']['mean']:.4f}, "
          f"G rel L2 {metrics['G/clean/all']['rel_l2']['mean']:.4f}; pair adjointness matched "
          f"{metrics['learned_pair_adjointness_matched']['median']:.2e}, shuffled "
          f"{metrics['learned_pair_adjointness_shuffled']['median']:.2e}")


if __name__ == "__main__":
    main()
