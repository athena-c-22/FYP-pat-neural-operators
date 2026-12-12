"""Image families for Meeting 3: random ellipses and DRIVE retinal vessel crops (64x64).

Layout follows Pan & Betcke (arXiv:2204.10001, Sec. 6.1 and 7): content sits in the upper half
of the image, next to the line sensor (row 0 in our k-Wave setting), and values are in [0, 1].
Choices the paper does not fix (ellipse sizes and contrasts, DRIVE crop sizes) are the
constants below.

Smoothing uses k-Wave's own Blackman filter with ``restore_max=False``, so it is linear. It is
applied on the same mirrored grid that the forward operator builds. (k-Wave's ``smooth_p0``
flag rescales to the original maximum, which would make the forward operator nonlinear.)

Running this file writes a preview of 16 samples per family. It reads downloaded files, so
run it isolated::

    python -I scripts/data/meeting3_phantoms.py --out results/meeting3/preview
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from kwave.utils.filters import smooth
from PIL import Image

N = 64
SEED = 20261207
ROOT = Path(__file__).resolve().parents[2]
DRIVE = ROOT / "data" / "raw" / "DRIVE" / "training" / "1st_manual"

# ellipses
N_ELLIPSES = (15, 20)  # from the paper
SEMI_AXIS = (1.5, 10.0)  # pixels; our choice
CONTRAST = (0.1, 1.0)  # our choice; overlaps add up
# vessels
CROP_WIDTH = (192, 384)  # DRIVE pixels (images are 565 wide); height is half the width
MIN_VESSEL_FRACTION = 0.06  # reject crops that are mostly background


def ellipses(rng: np.random.Generator) -> np.ndarray:
    """15-20 overlapping ellipses with centres in the upper half, scaled to max 1."""
    row, col = np.mgrid[0:N, 0:N].astype(float)
    img = np.zeros((N, N))
    for _ in range(rng.integers(N_ELLIPSES[0], N_ELLIPSES[1] + 1)):
        r0, c0 = rng.uniform(0, N / 2), rng.uniform(0, N)
        a, b = rng.uniform(*SEMI_AXIS, size=2)
        t = rng.uniform(0, np.pi)
        u = (row - r0) * np.cos(t) + (col - c0) * np.sin(t)
        v = -(row - r0) * np.sin(t) + (col - c0) * np.cos(t)
        img[(u / a) ** 2 + (v / b) ** 2 <= 1] += rng.uniform(*CONTRAST)
    return (img / img.max()).astype(np.float32)


def load_vessel_maps() -> dict[int, np.ndarray]:
    """Hand-drawn vessel maps keyed by retina id (21-40). The DRIVE test set has none."""
    maps = {
        int(p.name.split("_")[0]): np.asarray(Image.open(p).convert("L"), dtype=np.float32) / 255
        for p in sorted(DRIVE.glob("*_manual1.gif"))
    }
    if len(maps) != 20:
        raise FileNotFoundError(f"expected 20 vessel maps in {DRIVE}, found {len(maps)}")
    return maps


def retina_split(seed: int = SEED) -> dict[str, list[int]]:
    """Split the retinas 14/3/3, so crops of one retina never cross splits."""
    ids = np.random.default_rng(seed).permutation(np.arange(21, 41))
    return {
        name: sorted(int(i) for i in part)
        for name, part in zip(("train", "validation", "test"), np.split(ids, [14, 17]))
    }


def vessel_crop(vessels: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random 2:1 crop, area-averaged to 32x64, placed in the top half of a 64x64 image."""
    h, w = vessels.shape
    while True:
        cw = int(rng.integers(CROP_WIDTH[0], CROP_WIDTH[1] + 1))
        ch = cw // 2
        r, c = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
        crop = vessels[r : r + ch, c : c + cw]
        if crop.mean() >= MIN_VESSEL_FRACTION:
            break
    small = np.asarray(Image.fromarray(crop).resize((N, N // 2), Image.BOX), dtype=np.float32)
    img = np.zeros((N, N), dtype=np.float32)
    img[: N // 2] = small / small.max()
    return img


def smooth_image(x: np.ndarray) -> np.ndarray:
    """Linear k-Wave smoothing on the mirrored grid used by the forward operator."""
    mirrored = np.vstack((np.flipud(x), x)).astype(np.float64)
    return smooth(mirrored, False)[x.shape[0] :].astype(np.float32)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "meeting3" / "preview")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    maps, split = load_vessel_maps(), retina_split(args.seed)
    rng = np.random.default_rng(args.seed)
    families = {
        "ellipses": [ellipses(rng) for _ in range(16)],
        "vessels": [vessel_crop(maps[int(rng.choice(split["train"]))], rng) for _ in range(16)],
    }
    for name, images in families.items():
        for suffix, imgs in (("", images), ("_smoothed", [smooth_image(x) for x in images])):
            fig, axes = plt.subplots(4, 4, figsize=(8, 8), constrained_layout=True)
            for ax, x in zip(axes.flat, imgs):
                ax.imshow(x, cmap="gray", vmin=0, vmax=1)
                ax.set_xticks([])
                ax.set_yticks([])
            fig.suptitle(f"{name}{suffix.replace('_', ', ')} (sensor along the top edge)")
            fig.savefig(args.out / f"{name}{suffix}.png", dpi=130)
            plt.close(fig)
        sm = np.stack([smooth_image(x) for x in images])
        print(f"{name}: smoothed range [{sm.min():.3f}, {sm.max():.3f}], "
              f"median peak {np.median(sm.max((1, 2))):.3f}")
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                            text=True).stdout.strip()
    (args.out / "config.json").write_text(json.dumps({
        "seed": args.seed, "retina_split": split, "n_ellipses": N_ELLIPSES, "semi_axis_px": SEMI_AXIS,
        "contrast": CONTRAST, "crop_width_px": CROP_WIDTH, "min_vessel_fraction": MIN_VESSEL_FRACTION,
        "git_commit": commit, "command": " ".join(sys.argv),
    }, indent=2))


if __name__ == "__main__":
    main()
