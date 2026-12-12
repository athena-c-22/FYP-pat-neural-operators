"""Residual pairs (r_k, A* r_k) along exact gradient-descent paths, for the Meeting 3 families.

For each new source image x_true (smoothed as in ``meeting3_generate``) with b = A x_true, run
gradient descent from x = 0 with the k-Wave adjoint and an exact line search (the existing
``generate_residual_pairs.trajectory`` with the "reference" policy), and store at every iterate

    y = r_k = A x_k - b,   z = A* r_k,   x = x_k - x_true   (so that y = A x, A being linear).

Source images are *new*: MNIST digits after the ones used for the triplets in the same split,
ellipses and vessel crops from per-image seeds offset by ``--offset``. Splits are by source
(vessels by retina), and all iterations of one source stay in one split.

Run isolated (it reads downloaded DRIVE files)::

    python -I scripts/data/meeting3_residual_pairs.py --n 40 --out data/meeting3/residual
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]  # -I ignores PYTHONPATH

import h5py  # noqa: E402
import numpy as np  # noqa: E402

from scripts.data import meeting3_phantoms as ph  # noqa: E402
from scripts.data.generate_residual_pairs import forward, trajectory  # noqa: E402
from scripts.data.meeting3_generate import FAMILIES, SPLITS, VERSION, mnist_images  # noqa: E402
from scripts.evaluation.adjoint_consistency import make_setting  # noqa: E402

CONDITION = "periodic_theta89"
OFFSET = 10_000  # per-image seed offset, so these images differ from the triplet images


def counts(n: int) -> dict[str, int]:
    n_val = n_test = round(n * SPLITS["validation"])
    return {"train": n - n_val - n_test, "validation": n_val, "test": n_test}


def sources(family: str, split: str, n: int, n_triplet: int, seed: int):
    """n new unsmoothed (image, source_index) pairs for a family and split."""
    if family == "mnist":  # skip the digits already used for the triplets of this split
        used = counts(n_triplet)[split]
        return mnist_images(split, used + n)[used:]
    code = [seed, FAMILIES.index(family), list(SPLITS).index(split)]
    if family == "ellipses":
        return [(ph.ellipses(np.random.default_rng(code + [OFFSET + i])), OFFSET + i)
                for i in range(n)]
    maps, retinas = ph.load_vessel_maps(), ph.retina_split(seed)[split]
    out = []
    for i in range(n):
        rid = retinas[i % len(retinas)]
        out.append((ph.vessel_crop(maps[rid], np.random.default_rng(code + [OFFSET + i])), rid))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=40, help="source images per family, split 70/15/15")
    ap.add_argument("--n-triplet", type=int, default=1000, help="--n used for the triplet data")
    ap.add_argument("--iterations", type=int, default=12)
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--shard", type=int, default=5, help="source images per shard")
    ap.add_argument("--seed", type=int, default=ph.SEED)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "meeting3" / "residual")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setting = make_setting(CONDITION)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    meta = {"setting": CONDITION, "smoothing": "k-Wave Blackman, restore_max=False, applied to x",
            "policy": "reference (exact line search, k-Wave adjoint)", "seed": args.seed,
            "seed_offset": OFFSET, "iterations": args.iterations, "n_per_family": args.n,
            "n_triplet_per_family": args.n_triplet, "generator_version": VERSION,
            "git_commit": commit, "command": " ".join(sys.argv),
            "note": "y = r_k = A x_k - b, z = A* r_k, x = x_k - x_true"}

    forward(np.zeros((64, 64)), setting)  # warm-up
    t0 = time.time()
    for family in args.families:
        for split, n in counts(args.n).items():
            todo = sources(family, split, n, args.n_triplet, args.seed)
            for start in range(0, n, args.shard):
                path = args.out / f"{family}_{split}_{start:05d}.h5"
                if path.exists():
                    print(f"skip existing {path.name}", flush=True)
                    continue
                cols = {k: [] for k in ("x", "y", "z", "source_index", "group", "iteration")}
                for j, (img, src) in enumerate(todo[start : start + args.shard]):
                    x_true = ph.smooth_image(img).astype(np.float64)
                    b = forward(x_true, setting)
                    steps = trajectory(x_true, b, setting, "reference", None, args.iterations)
                    for k, (e, r, g, _) in enumerate(steps):
                        for key, v in zip(cols, (e, r, g, src, start + j, k)):
                            cols[key].append(v)
                tmp = path.with_suffix(".partial")
                with h5py.File(tmp, "w") as h:
                    for key, v in cols.items():
                        h.create_dataset(key, data=np.stack(v).astype(
                            np.float32 if key in "xyz" else np.int64))
                    h.create_dataset("family", data=[family] * len(cols["x"]),
                                     dtype=h5py.string_dtype())
                    h.attrs.update({k: str(v) if isinstance(v, str) else v for k, v in meta.items()})
                    h.attrs["split"] = split
                tmp.rename(path)
                print(f"{path.name}: {len(cols['x'])} pairs, {time.time() - t0:.0f}s", flush=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    meta["retina_split"] = ph.retina_split(args.seed)
    (args.out / f"config_{stamp}.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
