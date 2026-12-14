"""Summary tables and figures for a four-way reconstruction run (meeting3_reconstruction.py).

Reads ``<run>/rows/*.csv`` and ``<run>/iterates/*.npz`` and writes into ``<run>/``:
    summary.md          tables: error at iterations 5/10/20, reaching the reference's 10-iteration
                        error, stalls, cosine, linearity drift
    curves_error.png    median and IQR of relative image error against iteration
    curves_cosine.png   median and IQR of the cosine with the reference direction
    best_worst_<combo>.png   the 2 best and 2 worst images (by final error) per combination,
                        backprojection start: x_true, reconstruction, difference

Numbers are medians with interquartile range over the images; n is always stated.

    python -m scripts.evaluation.meeting3_task4_summary --run results/meeting3/task4/pilot_separate
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

COMBOS = ("R", "LA", "LF", "LFLA")
STARTS = ("zero", "backprojection")
FAMILIES = ("mnist", "ellipses", "vessels")
FLOAT = ("iteration", "physical_loss", "model_loss", "image_rel_l2", "cos_vs_reference", "alpha",
         "t_method", "t_tracking", "drift")


def load_rows(run: Path):
    rows = []
    for path in sorted((run / "rows").glob("*.csv")):
        for r in csv.DictReader(path.open()):
            for k in FLOAT:
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
            r["image"], r["repeated"] = int(r["image"]), r["repeated"] == "True"
            rows.append(r)
    return rows


def arrays(rows, key):
    """(family, start, combo) -> (n_images, n_iterations+1) array of a column, ordered by image."""
    out = {}
    for r in rows:
        out.setdefault((r["family"], r["start"], r["combo"]), {}).setdefault(r["image"], {})[
            int(r["iteration"])] = r[key]
    return {k: np.array([[v[i][j] for j in sorted(v[i])] for i in sorted(v)]) for k, v in out.items()}


def med_iqr(v):
    q1, m, q3 = np.nanpercentile(v, [25, 50, 75])
    return f"{m:.3f} [{q1:.3f}-{q3:.3f}]"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    run = args.run
    rows = load_rows(run)
    err, cos = arrays(rows, "image_rel_l2"), arrays(rows, "cos_vs_reference")
    t_cum = {k: np.cumsum(v, axis=1) for k, v in arrays(rows, "t_method").items()}
    cfg = json.loads((run / "config.json").read_text())
    n_iter = next(iter(err.values())).shape[1] - 1
    fams = [f for f in FAMILIES if any(k[0] == f for k in err)]
    pooled = {(s, c): np.concatenate([err[(f, s, c)] for f in fams]) for s in STARTS for c in COMBOS}
    pooled_cos = {(s, c): np.concatenate([cos[(f, s, c)] for f in fams]) for s in STARTS for c in COMBOS}
    pooled_t = {(s, c): np.concatenate([t_cum[(f, s, c)] for f in fams]) for s in STARTS for c in COMBOS}
    n_img = {f: len(err[(f, "zero", "R")]) for f in fams}
    args = cfg["arguments"]
    if args.get("joint") not in (None, "None"):
        models = f"joint checkpoint `{Path(args['joint']).name}`"
    else:
        models = f"`{Path(args['forward']).name}`, `{Path(args['adjoint']).name}`"
    L = ["# Four-way reconstruction summary", "",
         f"Run `{run.name}`: images per family {n_img}, {n_iter} iterations, one seed of F and G "
         f"({models}). "
         "Values are median [IQR] over images; with 5 images per family the IQR is a rough guide, "
         "not an interval. All errors are relative L2 to x_true.", ""]

    # --- error at iterations -----------------------------------------------------------------
    for start in STARTS:
        L += [f"## Relative image error, {start} start", "",
              "| Family (n) | Combo | k=0 | k=5 | k=10 | k=20 |", "|---|---|---|---|---|---|"]
        for fam in (*fams, "all"):
            for c in COMBOS:
                v = pooled[(start, c)] if fam == "all" else err[(fam, start, c)]
                n = len(v)
                L.append(f"| {fam} ({n}) | {c} | " + " | ".join(med_iqr(v[:, k]) for k in (0, 5, 10, n_iter)) + " |")
        L.append("")

    # --- reaching the reference's 10-iteration error ----------------------------------------
    L += ["## Reaching the reference's 10-iteration error", "",
          "For each image, the target is R's error at k=10 from the same start. A combination "
          "reaches it at the first iteration with error <= target. `time` is the cumulative "
          "method time (`t_method`, excludes the logging calls), single process.", "",
          "| Start | Combo | reached (of all) | median iteration (reached) | median time s (reached) |",
          "|---|---|---|---|---|"]
    for start in STARTS:
        target = pooled[(start, "R")][:, 10]
        for c in COMBOS:
            e, t = pooled[(start, c)], pooled_t[(start, c)]
            hit = [(np.argmax(e[i] <= target[i]), i) for i in range(len(e)) if (e[i] <= target[i]).any()]
            its = [h for h, _ in hit]
            ts = [t[i, h] for h, i in hit]
            L.append(f"| {start} | {c} | {len(hit)}/{len(e)} | "
                     f"{np.median(its) if its else float('nan'):.0f} | "
                     f"{np.median(ts) if ts else float('nan'):.1f} |")
    L.append("")

    # --- stalls -------------------------------------------------------------------------------
    first = {}  # iteration at which the stall happened = first repeated row - 1
    for r in rows:
        key = (r["family"], r["start"], r["combo"], r["image"])
        if r["repeated"]:
            first[key] = min(first.get(key, 10**9), int(r["iteration"]) - 1)
    L += ["## Stalls (step size reached zero; the trajectory stops changing)", "",
          "| Start | Combo | stalled / trajectories | median iteration of stall | reasons |", "|---|---|---|---|---|"]
    for start in STARTS:
        for c in COMBOS:
            keys = [k for k in first if k[1] == start and k[2] == c]
            total = len(pooled[(start, c)])
            reasons = sorted({next(r["step_status"] for r in rows if (r["family"], r["start"], r["combo"],
                              r["image"]) == k and r["iteration"] == first[k]) for k in keys})
            L.append(f"| {start} | {c} | {len(keys)}/{total} | "
                     f"{np.median([first[k] for k in keys]) if keys else float('nan'):.0f} | "
                     f"{', '.join(reasons) or '-'} |")
    L.append("")

    # --- cosine -------------------------------------------------------------------------------
    L += ["## Cosine between the direction used and the reference direction A*(A x_k - b)", "",
          "Measured at each combination's own iterates. After a stall the trajectory no longer changes, "
          "so its last measured cosine is carried forward.", "", "| Start | Combo | k=0 | k=5 | k=10 |", "|---|---|---|---|---|"]
    for start in STARTS:
        for c in COMBOS[1:]:
            v = pooled_cos[(start, c)]
            L.append(f"| {start} | {c} | " + " | ".join(med_iqr(v[:, k]) for k in (0, 5, 10)) + " |")
    L.append("")

    drift = [r["drift"] for r in rows if r["drift"] == r["drift"]]
    L += ["## Checks", "",
          f"- Tracked residual vs a fresh k-Wave forward call at the final iterate: median "
          f"{np.median(drift):.1e}, max {np.max(drift):.1e} over {len(drift)} trajectories.",
          "- Timings are valid only if the run had the machine to itself."]
    (run / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # --- figures ------------------------------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = {"R": "#1f77b4", "LA": "#d62728", "LF": "#2ca02c", "LFLA": "#9467bd"}
    for name, data, label in (("error", err, "relative image error"), ("cosine", cos, "cosine with reference direction")):
        fig, ax = plt.subplots(len(STARTS), len(fams), figsize=(4.2 * len(fams), 6.5), squeeze=False,
                               constrained_layout=True)
        for i, start in enumerate(STARTS):
            for j, fam in enumerate(fams):
                for c in COMBOS:
                    if name == "cosine" and c == "R":
                        continue
                    v = data[(fam, start, c)]
                    q1, m, q3 = np.nanpercentile(v, [25, 50, 75], axis=0)
                    ax[i, j].plot(m, color=colours[c], label=c)
                    ax[i, j].fill_between(range(len(m)), q1, q3, color=colours[c], alpha=0.15)
                ax[i, j].set_title(f"{fam} ({n_img[fam]} images), {start}", fontsize=9)
                ax[i, j].set_xlabel("iteration")
                ax[i, j].set_ylabel(label)
                ax[i, j].grid(alpha=0.3)
        ax[0, 0].legend(fontsize=8)
        fig.suptitle(f"Median and IQR of {label}")
        fig.savefig(run / f"curves_{name}.png", dpi=130)
        plt.close(fig)

    start = "backprojection"
    for c in COMBOS:
        ends = {(f, i): err[(f, start, c)][i, -1] for f in fams for i in range(len(err[(f, start, c)]))}
        order = sorted(ends, key=ends.get)
        picks = order[:2] + order[-2:]
        fig, ax = plt.subplots(3, 4, figsize=(11, 8), constrained_layout=True)
        for j, (f, i) in enumerate(picks):
            d = np.load(run / "iterates" / f"{f}_{i:03d}.npz")
            x, rec = d["x_true"], d[f"{start}__{c}"][-1]
            v = max(x.max(), rec.max())
            for r_, (img, ttl, kw) in enumerate(((x, "x_true", {"vmin": 0, "vmax": v}),
                                                  (rec, "reconstruction", {"vmin": 0, "vmax": v}),
                                                  (rec - x, "difference", {"vmin": -v / 2, "vmax": v / 2}))):
                ax[r_, j].imshow(img, cmap="gray" if r_ < 2 else "RdBu_r", **kw)
                ax[r_, j].set_xticks([])
                ax[r_, j].set_yticks([])
                ax[r_, j].set_title(f"{ttl}\n{f} {i}, error {ends[(f, i)]:.2f}" if r_ == 0 else ttl, fontsize=8)
        fig.suptitle(f"{c}, {start} start: 2 best (left) and 2 worst (right) of "
                     f"{len(ends)} images by final error")
        fig.savefig(run / f"best_worst_{c}.png", dpi=130)
        plt.close(fig)
    print(f"wrote summary.md and figures to {run}")


if __name__ == "__main__":
    main()
