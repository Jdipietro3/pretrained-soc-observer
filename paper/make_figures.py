# Figures for the paper, from the scored results in results/09_evaluate and results/13_panasonic_evaluate.
# The example trace reruns one HG2 test file through four estimators on the CPU (a few seconds).
# Run from the repo root: python paper/make_figures.py
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train
from soc_observer.metrics import soc_metrics
from soc_observer.model import Encoder, RawTokens, SocFilter

OUT = Path("paper/figures")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIX Two Text", "STIXGeneral", "Times New Roman"],
                     "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                     "ytick.major.width": 0.6, "axes.edgecolor": "#666666", "xtick.color": "#444444",
                     "ytick.color": "#444444", "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02})

# categorical slots in fixed order; the EKFs are greys so the learned methods carry the colour
STYLE = {
    "pretrained": dict(color="#257de0", marker="o", ls="-", label="Pretrained, 835k (2000 cells)"),
    "gru_head": dict(color="#f47230", marker="s", ls="-", label="Pretrained, 19k"),
    "scratch": dict(color="#00b894", marker="^", ls="-", label="From scratch, 835k"),
    "fnn": dict(color="#f2a600", marker="D", ls="-", label="FNN (Vidal et al.)"),
    "ekf_tsched": dict(color="#333333", marker="v", ls="--", label="EKF, 1-RC scheduled"),
    "ekf_2rc": dict(color="#8a8a8a", marker="x", ls=":", label="EKF, 2-RC scheduled"),
}
COL_W, PAGE_W = 3.45, 7.1

# ---------------------------------------------------------------- scores

scores = {"HG2": pd.read_csv("results/09_evaluate/results.csv"),
          "Panasonic": pd.read_csv("results/13_panasonic_evaluate/results.csv")}
for k in scores:
    d = scores[k]
    scores[k] = d[d.condition == "corrupted"]


def rows(d, methods, n_files):
    """rmse_settled per (file, seed, start), averaged over the listed methods (e.g. three backbones)."""
    x = d[d.method.isin(methods) & (d.n_files == n_files)]
    x = x.groupby(["name", "seed", "soc0_offset"]).rmse_settled.mean().reset_index()
    return x


def mean_ci(x, n_boot=4000, rng=np.random.default_rng(0)):
    """Mean over every row, with a 95% bootstrap over test files."""
    per_file = x.groupby("name").rmse_settled.mean().to_numpy() * 100
    boots = rng.choice(per_file, (n_boot, len(per_file))).mean(1)
    return per_file.mean(), *np.percentile(boots, [2.5, 97.5])


CURVE_METHODS = {"pretrained": ["pretrained_large", "pretrained_large_s1", "pretrained_large_s2"],
                 "gru_head": ["pretrained_gru_head", "pretrained_gru_head_s1", "pretrained_gru_head_s2"], "scratch": ["scratch"], "fnn": ["fnn"],
                 "ekf_tsched": ["ekf_tsched"], "ekf_2rc": ["ekf_2rc"]}
curve = []
for cell, d in scores.items():
    for key, methods in CURVE_METHODS.items():
        for n in [1, 2, 4, 8]:
            x = rows(d, methods, n)
            m, lo, hi = mean_ci(x)
            curve.append({"cell": cell, "method": key, "n_files": n, "mean": m, "lo": lo, "hi": hi})
curve = pd.DataFrame(curve)
curve.to_csv(OUT / "curve.csv", index=False)
print(curve.pivot_table(index=["cell", "n_files"], columns="method", values="mean").round(2))

# the pretrained models before any fine-tuning. Kept out of curve.csv, which site/make_site_data.py
# reads and adds its own zero-file rows to.
ZERO_SHOT = {"pretrained": ["zero_shot_large", "zero_shot_large_s1", "zero_shot_large_s2"],
             "gru_head": ["zero_shot_gru_head", "zero_shot_gru_head_s1", "zero_shot_gru_head_s2"]}
zero = {}
for cell, d in scores.items():
    for key, methods in ZERO_SHOT.items():
        assert set(methods) <= set(d.method), (cell, key)
        zero[cell, key] = mean_ci(rows(d, methods, -1))
        print(f"{cell} {key} with no real files: {zero[cell, key][0]:.2f} ({zero[cell, key][1]:.2f} to {zero[cell, key][2]:.2f})")

# ---------------------------------------------------------------- figure: learning curves

fig, axes = plt.subplots(1, 2, figsize=(PAGE_W, 2.45), sharey=False)
offsets = dict(zip(STYLE, np.linspace(-0.09, 0.09, len(STYLE))))
for ax, cell in zip(axes, ["HG2", "Panasonic"]):
    for key, st in STYLE.items():
        c = curve[(curve.cell == cell) & (curve.method == key)]
        x = np.log2(c.n_files) + offsets[key]
        ax.errorbar(x, c["mean"], yerr=[c["mean"] - c.lo, c.hi - c["mean"]], color=st["color"], marker=st["marker"],
                    ls=st["ls"], lw=1.4, ms=4.5, capsize=0, elinewidth=0.7, label=st["label"],
                    mfc="white" if key.startswith("ekf") else st["color"], mew=1.0)
        if (cell, key) in zero:  # a slot of its own left of 1, since a log axis has no zero
            m, lo, hi = zero[cell, key]
            x0 = -1 + offsets[key]
            ax.errorbar([x0], [m], yerr=[[m - lo], [hi - m]], color=st["color"], marker=st["marker"], ls="none",
                        ms=4.5, capsize=0, elinewidth=0.7, mew=1.0)
            ax.plot([x0, x.iloc[0]], [m, c["mean"].iloc[0]], color=st["color"], ls=(0, (3, 2)), lw=1.0)
    ax.set_xticks(range(-1, 4), ["0", "1", "2", "4", "8"])
    ax.set_xlim(-1.35, 3.3)
    at_axis = dict(transform=ax.get_xaxis_transform(), clip_on=False)
    ax.plot([-0.56, -0.44], [0, 0], color="white", lw=2.5, zorder=9, **at_axis)  # the break in the axis
    for x_break in [-0.56, -0.44]:
        ax.plot([x_break - 0.04, x_break + 0.04], [-0.025, 0.025], color="#666666", lw=0.7, zorder=10, **at_axis)
    ax.set_xlabel("Real drive files used for fitting or fine-tuning")
    ax.set_yscale("log")
    ax.set_yticks([1, 2, 4, 8, 16], ["1", "2", "4", "8", "16"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(1.0, 22)
    ax.set_title(f"{'LG HG2 (NMC)' if cell == 'HG2' else 'Panasonic 18650PF (NCA)'}", fontsize=8.5)
axes[0].set_ylabel("SoC RMSE after 20 min (%)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 1.07),
           handlelength=2.2, columnspacing=1.2)
fig.savefig(OUT / "fig_curves.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure: simulated-cell scaling

SCALE = [(200, ["pretrained", "pretrained_bb1", "pretrained_bb2"], ["zero_shot", "zero_shot_bb1", "zero_shot_bb2"]),
         (500, ["pretrained_c500"], ["zero_shot_c500"]), (1000, ["pretrained_c1000"], ["zero_shot_c1000"]),
         (2000, ["pretrained_large", "pretrained_large_s1", "pretrained_large_s2"],
          ["zero_shot_large", "zero_shot_large_s1", "zero_shot_large_s2"]),
         (5000, ["pretrained_c5000"], ["zero_shot_c5000"]), (10000, ["pretrained_c10000"], ["zero_shot_c10000"])]
scale = []
for cell, d in scores.items():
    for cells, ft, zs in SCALE:
        scale.append({"cell": cell, "sim_cells": cells, "budget": "0 files (zero-shot)", "seeds": len(zs),
                      "mean": rows(d, zs, -1).rmse_settled.mean() * 100})
        for n in [1, 8]:
            scale.append({"cell": cell, "sim_cells": cells, "budget": f"{n} file{'s' if n > 1 else ''}",
                          "seeds": len(ft), "mean": rows(d, ft, n).rmse_settled.mean() * 100})
scale = pd.DataFrame(scale)
scale.to_csv(OUT / "scaling.csv", index=False)
print(scale.pivot_table(index=["cell", "sim_cells"], columns="budget", values="mean").round(2))

fig, axes = plt.subplots(1, 2, figsize=(COL_W, 1.95), sharey=True)
BUDGET_STYLE = {"0 files (zero-shot)": ("#6a4ce2", "o"), "1 file": ("#257de0", "s"), "8 files": ("#00b894", "^")}
for ax, cell in zip(axes, ["HG2", "Panasonic"]):
    for budget, (col, mk) in BUDGET_STYLE.items():
        c = scale[(scale.cell == cell) & (scale.budget == budget)]
        ax.plot(c.sim_cells, c["mean"], color=col, lw=1.3, label=budget)
        three = c.seeds == 3
        ax.plot(c.sim_cells[three], c["mean"][three], mk, color=col, ms=4.5)
        ax.plot(c.sim_cells[~three], c["mean"][~three], mk, color=col, ms=4.5, mfc="white", mew=1.0)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks([200, 1000, 10000], ["200", "1k", "10k"])
    ax.set_yticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_ylim(0.9, 14)
    ax.set_title("LG HG2" if cell == "HG2" else "Panasonic", fontsize=8)
    ax.set_xlabel("Simulated cells")
axes[0].set_ylabel("RMSE after 20 min (%)")
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, fontsize=6.5, handlelength=1.6,
           bbox_to_anchor=(0.55, 1.1), columnspacing=1.0)
fig.savefig(OUT / "fig_scaling.pdf")
plt.close(fig)

# ---------------------------------------------------------------- figure: one example trace

# HG2 1-file budget, file draw 0, test file 0degC_HWFET, started 20 points high. This draw's
# per-file means order the methods the same way as this file does.
device = "cpu"
hg2 = data.hg2_drive_runs()
pool = [r for r in hg2 if not data.is_test(r)]
clean = next(r for r in hg2 if r["name"] == "0degC_HWFET")
files = [pool[i] for i in np.random.default_rng([0, 1]).choice(len(pool), 1, replace=False)]
circuit_at = train.hg2_circuits(files)
ocv_tables = data.hg2_ocv_tables()
run = data.corrupt_inputs(clean, data.test_rng(clean), 1.0)
run = {**run, "ecm": circuit_at(clean["ambient_c"])}
start = int(np.argmax(clean["soc"] <= 0.8))
soc0 = float(np.clip(clean["soc"][start] + 0.2, 0, 1))
tail = {k: run[k][start:] for k in ["V", "I"]} | {"q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}


def load_filter(path, build):
    model = build().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=False)["model"])
    return model


big = lambda: SocFilter(Encoder(128, 4, 4), 128, 0.002, "gru", False)
head = lambda: SocFilter(RawTokens(), 30, 0.002, "gru", False)
traces = {
    "Coulomb counting": ecm.coulomb_count(tail, soc0),
    "ekf_tsched": (lambda s: ecm.run_ekf(tail, soc0, s[0][0], q_soc=1e-10, q_bias=0.0, r_v=1.0, schedule=s))(
        ecm.temperature_schedule(run["T"][start:], circuit_at, ocv_tables)),
    "scratch": train.model_on_file(load_filter("results/05_finetune_hg2/n1_seed0_scratch/checkpoint.pt", big),
                                   run, start, soc0, device),
    "pretrained": train.model_on_file(load_filter(
        "results/05g_finetune_large/hg2/n1_seed0_pretrained_large/checkpoint.pt", big), run, start, soc0, device),
    "gru_head": train.model_on_file(load_filter(
        "results/05j_small_models/hg2/n1_seed0_pretrained_gru_head/checkpoint.pt", head), run, start, soc0, device),
}
truth = clean["soc"][start:]
for k, est in traces.items():
    r = soc_metrics(est[:len(truth)], truth[:len(est)])
    print(f"trace {k}: rmse_settled {r['rmse_settled'] * 100:.2f}%")

fig, ax = plt.subplots(figsize=(COL_W, 2.1))
t = np.arange(len(truth)) / 60
ax.axvspan(0, 20, color="#f3f3f3", lw=0, zorder=0)
ax.text(10, 1, "first 20 min\n(not scored)", ha="center", va="bottom", fontsize=6.5, color="#666666")
ax.plot(t, truth * 100, color="black", lw=1.8, label="True SoC", zorder=5)
ax.plot(t[:len(traces["Coulomb counting"])], traces["Coulomb counting"][:len(t)] * 100, color="#bbbbbb", lw=1.0,
        label="Coulomb counting")
for k in ["ekf_tsched", "scratch", "pretrained", "gru_head"]:
    est = traces[k][:len(t)]
    st = STYLE[k]
    ax.plot(t[:len(est)], est * 100, color=st["color"], ls=st["ls"], lw=1.2, label=st["label"])
ax.set_xlabel("Minutes from start of estimation")
ax.set_ylabel("State of charge (%)")
ax.set_ylim(-2, 105)
ax.set_xlim(0, t[-1])
ax.legend(frameon=False, fontsize=6, loc="upper right", handlelength=1.8, borderaxespad=0.2)
fig.savefig(OUT / "fig_trace.pdf")
plt.close(fig)
print("figures written to", OUT)
