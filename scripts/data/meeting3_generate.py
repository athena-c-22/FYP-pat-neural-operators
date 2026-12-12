"""Generate Meeting 3 triplets (x, y = A x, z = A* y) for MNIST, ellipses and vessels.

x is smoothed *before* the k-Wave calls (see ``meeting3_phantoms.smooth_image``), and the stored
x is the smoothed image, so A and A* are used unchanged. No normalisation is applied.

Splits are by source: MNIST uses its stored train/validation/test shards (the final 20-image
``select_images`` set is excluded), ellipses are independent draws, vessels split by retina.
Each image has its own seed, so a larger run starts with the same images as a smaller one.
Existing files are never overwritten.

It reads downloaded files (DRIVE), so run it isolated::

    python -I scripts/data/meeting3_generate.py --n 20 --out data/meeting3/small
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
from scripts.evaluation.adjoint_consistency import apply_adjoint, apply_forward, make_setting  # noqa: E402
from scripts.evaluation.heldout_gradient_comparison import select_images  # noqa: E402

CONDITION = "periodic_theta89"
MNIST = ROOT / "outputs" / "datasets" / "mnist_large_v1" / CONDITION
FAMILIES = ("mnist", "ellipses", "vessels")
SPLITS = {"train": 0.70, "validation": 0.15, "test": 0.15}
VERSION = "meeting3-v1"


def mnist_images(split: str, n: int):
    """First n digits of a stored split as (p0, source_index), skipping the final test set."""
    excluded = {r["source_index"] for r in select_images(MNIST)} if split == "test" else set()
    out = []
    for path in sorted(MNIST.glob(f"{split}_*.h5")):
        with h5py.File(path) as f:
            for p0, idx in zip(f["p0"][:], f["source_index"][:], strict=True):
                if int(idx) not in excluded:
                    out.append((p0, int(idx)))
                    if len(out) == n:
                        return out
    raise ValueError(f"only {len(out)} MNIST {split} images")


def images(family: str, split: str, n: int, seed: int):
    """Unsmoothed (image, source_index) pairs. For vessels source_index is the retina id."""
    if family == "mnist":
        return mnist_images(split, n)
    code = [seed, FAMILIES.index(family), list(SPLITS).index(split)]
    out = []
    if family == "ellipses":
        for i in range(n):
            out.append((ph.ellipses(np.random.default_rng(code + [i])), i))
    else:
        maps, retinas = ph.load_vessel_maps(), ph.retina_split(seed)[split]
        for i in range(n):
            rid = retinas[i % len(retinas)]
            out.append((ph.vessel_crop(maps[rid], np.random.default_rng(code + [i])), rid))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--n", type=int, default=20, help="images per family, split 70/15/15")
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=FAMILIES)
    ap.add_argument("--shard", type=int, default=50)
    ap.add_argument("--seed", type=int, default=ph.SEED)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "meeting3" / "small")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    setting = make_setting(CONDITION)
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    meta = {"setting": CONDITION, "smoothing": "k-Wave Blackman, restore_max=False, applied to x",
            "normalisation": "none", "seed": args.seed, "generator_version": VERSION,
            "git_commit": commit, "command": " ".join(sys.argv), "n_per_family": args.n}

    n_val = n_test = round(args.n * SPLITS["validation"])
    counts = {"train": args.n - n_val - n_test, "validation": n_val, "test": n_test}
    forward_s, adjoint_s = [], []
    apply_forward("kwave", np.zeros((64, 64)), setting)  # warm-up, not timed
    t0 = time.time()
    for family in args.families:
        for split, n in counts.items():
            todo = images(family, split, n, args.seed)
            for start in range(0, n, args.shard):
                path = args.out / f"{family}_{split}_{start:05d}.h5"
                if path.exists():
                    print(f"skip existing {path.name}", flush=True)
                    continue
                cols = {"x": [], "y": [], "z": [], "source_index": []}
                for img, src in todo[start : start + args.shard]:
                    x = ph.smooth_image(img)
                    t = time.perf_counter()
                    y = np.asarray(apply_forward("kwave", x, setting), dtype=np.float32)
                    forward_s.append(time.perf_counter() - t)
                    t = time.perf_counter()
                    z = np.asarray(apply_adjoint("kwave", y, setting), dtype=np.float32)
                    adjoint_s.append(time.perf_counter() - t)
                    for key, value in zip(cols, (x, y, z, src)):
                        cols[key].append(value)
                tmp = path.with_suffix(".partial")
                with h5py.File(tmp, "w") as h:
                    for key, value in cols.items():
                        h.create_dataset(key, data=np.stack(value))
                    h.create_dataset("family", data=[family] * len(cols["x"]),
                                     dtype=h5py.string_dtype())
                    h.attrs.update(meta)
                    h.attrs["split"] = split
                tmp.rename(path)
                print(f"{path.name}: {len(cols['x'])} triplets, {time.time() - t0:.0f}s", flush=True)
    if forward_s:
        meta["timing_s"] = {"n": len(forward_s), "forward_median": float(np.median(forward_s)),
                            "adjoint_median": float(np.median(adjoint_s))}
        meta["retina_split"] = ph.retina_split(args.seed)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        (args.out / f"config_{stamp}.json").write_text(json.dumps(meta, indent=2))
        print("timing:", meta["timing_s"])


if __name__ == "__main__":
    main()
