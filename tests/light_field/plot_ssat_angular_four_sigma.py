"""Plot saved four-sigma versus fixed-two-cutoff benchmark measurements."""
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
    fixed = {r["sigma"]:r for r in json.loads((out / "fixed-two-results.json").read_text())["records"]}
    sigmas = [r["sigma"] for r in rows]
    plt.rcParams.update({"font.size":10, "axes.spines.top":False, "axes.spines.right":False})
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), layout="constrained")
    fig.suptitle("PrunedRace: scaling the angular cutoff with sigma", fontsize=17, fontweight="bold")
    four_color, fixed_color = "#086d87", "#ae6339"
    for ax, metric, title in zip(axes[0], ("mape_subpixel", "rmse_subpixel", "relrmse_subpixel"),
                                 ("MAPE — lower is better", "RMSE — lower is better", "Relative RMSE — lower is better")):
        ax.plot(sigmas, [r["meanMetrics"][metric] for r in rows], "o-", color=four_color, lw=2, label="Cutoff = 4σ")
        ax.plot(sigmas, [fixed[s]["meanMetrics"][metric] for s in sigmas], "s--", color=fixed_color, lw=1.4, label="Cutoff = 2")
        ax.set_title(title)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
        ax.margins(y=.17)
        ax.legend(fontsize=9)
    ax = axes[1,0]
    for records, color, label in ((rows,four_color,"Cutoff = 4σ"),([fixed[s] for s in sigmas],fixed_color,"Cutoff = 2 (earlier run)")):
        ax.plot(sigmas, [statistics.median(t["median"] for t in r["timingProcesses"]) for r in records],
            "o-" if color==four_color else "s--", color=color, label=label)
    ax.set_title("Frame time — 3 process medians")
    ax.set_ylabel("Milliseconds")
    ax.legend(fontsize=8)
    ax = axes[1,1]
    ax.plot(sigmas, [r["selection"]["distinct"] for r in rows], "o-", color=four_color, label="Cutoff = 4σ")
    ax.plot(sigmas, [fixed[s]["selection"]["distinct"] for s in sigmas], "s--", color=fixed_color, label="Cutoff = 2")
    ax.set_title("Distinct neighbours across 3 rounds")
    ax.set_ylabel("Mean distinct IDs")
    ax.legend(fontsize=9)
    ax = axes[1,2]
    changes, errors = [], []
    for row in rows:
        old = fixed[row["sigma"]]
        delta = np.array([a["relrmse_subpixel"]-b["relrmse_subpixel"] for a,b in zip(row["perSeed"],old["perSeed"])])
        denominator = old["meanMetrics"]["relrmse_subpixel"]
        changes.append(100*delta.mean()/denominator)
        errors.append(100*2.364624251*delta.std(ddof=1)/np.sqrt(8)/denominator)
    ax.errorbar(sigmas, changes, yerr=errors, fmt="o", color=four_color, capsize=5)
    ax.axhline(0, color="#555", ls="--", lw=1)
    ax.set_title("Relative RMSE: 4σ vs fixed cutoff 2\nPaired 95% CI; negative is better")
    ax.set_ylabel("Change (%)")
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.set_xscale("log", base=2)
        ax.minorticks_off()
        ax.set_xticks(sigmas, labels=[f"{s:g}" for s in sigmas])
        ax.set_xlabel("Angular sigma (log scale)")
    fig.supxlabel("Cornell 1440 × 2560 · spatial sigma 6 · X/Y offsets −1, 0, 1 · 63 queries\n8 paired seeds · 1 tree · 6 neighbours × 3 rounds · fixed workload, not equal-time PT", fontsize=10)
    fig.savefig(out / "results.png", dpi=170)
    fig.savefig(out / "results.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
