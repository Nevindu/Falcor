"""Render saved angular-extension measurements; does not invoke the renderer."""
import argparse
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main(out):
    data = json.loads((out / "results.json").read_text())
    rows = sorted(data["records"], key=lambda r:r["sigma"])
    sigma = [r["sigma"] for r in rows]
    base = next(r for r in rows if r["sigma"] == 2)
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.7), layout="constrained")
    fig.suptitle("PrunedRace angular sigma sweep — fixed cutoff 2", fontsize=17, fontweight="bold")
    for ax, metric, title in zip(axes[0], ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel"),
                                 ("MAPE — lower is better", "RMSE — lower is better", "Relative RMSE — lower is better")):
        values = [r["meanMetrics"][metric] for r in rows]
        ax.plot(sigma, values, "o-", color="#166b86", lw=2)
        for x, y in zip(sigma, values):
            if len(sigma) > 5 and x not in (1, 2, max(sigma)):
                continue
            offset = 24 if x == 2.5 and metric != "rmse_subpixel" else 9
            ax.annotate(f"{y:.6f}", (x,y), xytext=(0,offset), textcoords="offset points", ha="center", fontsize=8)
        ax.set_title(title)
        ax.margins(x=.15, y=.25)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax = axes[1,0]
    candidates = [r for r in rows if r["sigma"] > 2]
    changes, errors = [], []
    denominator = base["meanMetrics"]["relrmse_subpixel"]
    for row in candidates:
        delta = np.array([a["relrmse_subpixel"]-b["relrmse_subpixel"] for a,b in zip(row["perSeed"], base["perSeed"])])
        changes.append(100*delta.mean()/denominator)
        errors.append(100*2.364624251*delta.std(ddof=1)/np.sqrt(8)/denominator)
    ax.errorbar([r["sigma"] for r in candidates], changes, yerr=errors, fmt="o", color="#9b4e16", capsize=6)
    ax.axhline(0, color="#555", lw=1, ls="--")
    ax.set_title("Relative RMSE change vs sigma 2\nPaired 95% CI; lower is better")
    ax.set_ylabel("Change (%)")
    ax.set_xlim(2.2, max(sigma)+.3)
    ax.set_xticks([r["sigma"] for r in candidates])
    ax = axes[1,1]
    medians = [statistics.median(t["median"] for t in r["timingProcesses"]) for r in rows]
    ax.plot(sigma, medians, "o-", color="#166b86")
    for row in rows:
        ax.scatter([row["sigma"]]*3, [t["median"] for t in row["timingProcesses"]], color="#166b86", alpha=.35, s=20)
    final = data["driftControls"][-1]
    ax.axhline(final["median"], color="#777", ls="--", lw=1, label="Final sigma-2 control")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Frame time — 3 process medians")
    ax.set_ylabel("Milliseconds")
    ax = axes[1,2]
    ax.plot(sigma, [r["selection"]["distinct"] for r in rows], "o-", color="#166b86")
    ax.set_title("Distinct neighbours across 3 rounds")
    ax.set_ylabel("Mean distinct IDs")
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.set_xlabel("Angular sigma" + (" (log scale)" if max(sigma) > 4 else ""))
        if max(sigma) > 4:
            ax.set_xscale("log", base=2)
            ax.minorticks_off()
        if ax is not axes[1,0]:
            ax.set_xticks(sigma, labels=[f"{s:g}" for s in sigma])
        else:
            ax.set_xticks([r["sigma"] for r in candidates], labels=[f"{r['sigma']:g}" for r in candidates])
    footer = f"original sweep stopped at 3; requested checks through sigma {max(sigma):g} added" if max(sigma) > 3 else "stopped at sigma 3 by the practical plateau rule"
    fig.supxlabel("Cornell 1440 × 2560 · spatial sigma 6 · cutoff 2 · X/Y offsets −1, 0, 1 · 63 queries\n8 paired seeds · 1 tree · 6 neighbours × 3 rounds · " + footer, fontsize=10)
    fig.savefig(out / "results.png", dpi=170)
    fig.savefig(out / "results.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
