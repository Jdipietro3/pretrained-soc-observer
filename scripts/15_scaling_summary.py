# Does real-cell accuracy improve with more simulated pretraining data, or more chemistries (04e),
# and does pretraining still pay for the small models (04f, 05j)? Reads 09's and 13's
# scores for backbones pretrained on 200 (04), 500, 1000, 2000 (04c), 5000 and 10,000 simulated
# cells (04d), each fine-tuned at 1/2/4/8 files (05, 11, 05g, 05h), next to scratch on the same
# files. Also checks hardware: 05's HG2 runs repeated on the MI300X (05r) against the laptop's.
# Post hoc on Panasonic and exploratory on HG2: none of this is a pre-registered check.
# Run from the repo root after 09 and 13: python scripts/15_scaling_summary.py
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/15_scaling_summary")
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
rng = np.random.default_rng(0)
backbones = [("pretrained", 200), ("pretrained_c500", 500), ("pretrained_c1000", 1000),
             ("pretrained_large", 2000), ("pretrained_c5000", 5000), ("pretrained_c10000", 10000)]
zero_shots = [("zero_shot", 200), ("zero_shot_c500", 500), ("zero_shot_c1000", 1000),
              ("zero_shot_large", 2000), ("zero_shot_c5000", 5000), ("zero_shot_c10000", 10000)]
lines = []


def show(title, table):
    print(f"\n{title}\n{table.to_string()}")
    lines.append(f"\n### {title}\n\n```\n{table.to_string()}\n```\n")


def boot_diff(a, b, n_names):
    """Bootstrap of mean(a) - mean(b): files resampled together, seeds separately."""
    out = np.empty(N_BOOT)
    for k in range(N_BOOT):
        f = rng.integers(n_names, size=n_names)
        out[k] = (np.nanmean(a[rng.integers(len(a), size=len(a))][:, f])
                  - np.nanmean(b[rng.integers(len(b), size=len(b))][:, f]))
    return out


fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)
for ax, (cell, path) in zip(axes, [("hg2", "results/09_evaluate/results.csv"),
                                   ("panasonic", "results/13_panasonic_evaluate/results.csv")]):
    df = pd.read_csv(path)
    settled = (df[df.condition == "corrupted"].groupby(["method", "n_files", "seed", "name"], as_index=False)
               .rmse_settled.mean())
    names = sorted(settled.name.unique())
    c = {(m, n): g.pivot_table(index="seed", columns="name", values="rmse_settled").reindex(columns=names).to_numpy()
         for (m, n), g in settled.groupby(["method", "n_files"])}

    # ---------------------------------------------------------------- error against simulated cells
    rows = []
    for m, n_cells in backbones:
        for n in [1, 2, 4, 8]:
            if (m, n) not in c:
                continue
            b = boot_diff(c[m, n], c["pretrained", n], len(names))
            s = boot_diff(c[m, n], c["scratch", n], len(names))
            rows.append({"backbone": m, "sim_cells": n_cells, "n_files": n, "rmse_settled": np.nanmean(c[m, n]) * 100,
                         "minus 200-cell": np.mean(b) * 100, "ci_low": np.percentile(b, 2.5) * 100,
                         "ci_high": np.percentile(b, 97.5) * 100, "minus scratch": np.mean(s) * 100,
                         "scratch ci_low": np.percentile(s, 2.5) * 100, "scratch ci_high": np.percentile(s, 97.5) * 100})
    for m, n_cells in zero_shots:
        if (m, -1) in c:
            rows.append({"backbone": m, "sim_cells": n_cells, "n_files": 0, "rmse_settled": np.nanmean(c[m, -1]) * 100})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / f"{cell}_scaling.csv", index=False)
    show(f"{cell}: RMSE after 20 minutes, all starts (%), by simulated cells in pretraining. Differences are "
         "against the 200-cell backbone and against scratch on the same files (negative means better)",
         table.round(2))

    for n, colour in zip([1, 2, 4, 8], ["tab:red", "tab:orange", "tab:green", "tab:blue"]):
        d = table[(table.n_files == n)]
        if len(d):
            ax.plot(d.sim_cells, d.rmse_settled, "o-", c=colour, label=f"{n} files")
            if ("scratch", n) in c:
                ax.axhline(np.nanmean(c["scratch", n]) * 100, c=colour, ls=":", lw=1)
    d = table[table.n_files == 0]
    if len(d):
        ax.plot(d.sim_cells, d.rmse_settled, "s--", c="k", label="no real files (zero-shot)")
    ax.set(xscale="log", xlabel="simulated cells in pretraining", ylabel="RMSE after 20 min (%)", title=cell)
    ax.legend(fontsize=8)

    # ---------------------------------------------------------------- multi-chemistry
    # 04e against 04c: the same 2000 cells' worth of simulation, one chemistry or several
    rows = []
    for m in ["pretrained", "pretrained_large", "pretrained_multichem", "pretrained_multichem_no_nca"]:
        for n in [1, 2, 4, 8]:
            if (m, n) not in c:
                continue
            b = boot_diff(c[m, n], c["pretrained_large", n], len(names))
            rows.append({"backbone": m, "n_files": n, "rmse_settled": np.nanmean(c[m, n]) * 100,
                         "minus NMC811-2000": np.mean(b) * 100, "ci_low": np.percentile(b, 2.5) * 100,
                         "ci_high": np.percentile(b, 97.5) * 100,
                         "minus scratch": np.nanmean(c[m, n]) * 100 - np.nanmean(c["scratch", n]) * 100})
    for m in ["zero_shot", "zero_shot_large", "zero_shot_multichem", "zero_shot_multichem_no_nca"]:
        if (m, -1) in c:
            rows.append({"backbone": m, "n_files": 0, "rmse_settled": np.nanmean(c[m, -1]) * 100})
    if any(r["backbone"].endswith(("multichem", "multichem_no_nca")) for r in rows):
        mc = pd.DataFrame(rows)
        mc.to_csv(OUT / f"{cell}_multichem.csv", index=False)
        show(f"{cell}: one chemistry or six, RMSE after 20 minutes, all starts (%). Differences against the "
             "NMC811 backbone with the same 2000 cells (negative means better)", mc.round(2))

    # ---------------------------------------------------------------- small models (05j)
    # does pretraining still pay when the deployed model is small? Each pretrained small model
    # against the same model from scratch on the same files, and against the big pretrained model.
    rows = []
    for pre, scr, big in [("pretrained_gru_head", "scratch_gru_head", "pretrained_large"),
                          ("pretrained_small_tf", "scratch_small", "pretrained_large")]:
        for n in [1, 2, 4, 8]:
            if (pre, n) not in c or (scr, n) not in c:
                continue
            b = boot_diff(c[pre, n], c[scr, n], len(names))
            row = {"model": pre, "n_files": n, "pretrained": np.nanmean(c[pre, n]) * 100,
                   "from scratch": np.nanmean(c[scr, n]) * 100, "pretraining gain": -np.mean(b) * 100,
                   "ci_low": -np.percentile(b, 97.5) * 100, "ci_high": -np.percentile(b, 2.5) * 100}
            if (big, n) in c:
                row["big pretrained (2000 cells)"] = np.nanmean(c[big, n]) * 100
            rows.append(row)
    if rows:
        sm = pd.DataFrame(rows)
        sm.to_csv(OUT / f"{cell}_small_models.csv", index=False)
        show(f"{cell}: small models pretrained on 2000 simulated cells against the same models from scratch, "
             "RMSE after 20 minutes (%). Gain is scratch minus pretrained (positive means pretraining helps)", sm.round(2))

    # ---------------------------------------------------------------- outside-review controls (05k)
    # 10x data on three pretraining seeds each: seeds stacked, so the bootstrap resamples backbones too
    small3 = ["pretrained", "pretrained_bb1", "pretrained_bb2"]
    large3 = ["pretrained_large", "pretrained_large_s1", "pretrained_large_s2"]
    rows = []
    for n in [1, 2, 4, 8]:
        if all((m, n) in c for m in small3 + large3):
            a, b = np.vstack([c[m, n] for m in large3]), np.vstack([c[m, n] for m in small3])
            d = boot_diff(a, b, len(names))
            rows.append({"n_files": n, "200 cells (3 backbones)": np.nanmean(b) * 100,
                         "2000 cells (3 backbones)": np.nanmean(a) * 100, "difference": np.mean(d) * 100,
                         "ci_low": np.percentile(d, 2.5) * 100, "ci_high": np.percentile(d, 97.5) * 100})
    z_small = [m for m in ["zero_shot", "zero_shot_bb1", "zero_shot_bb2"] if (m, -1) in c]
    z_large = [m for m in ["zero_shot_large", "zero_shot_large_s1", "zero_shot_large_s2"] if (m, -1) in c]
    if len(z_small) == 3 and len(z_large) == 3:
        rows.append({"n_files": 0, "200 cells (3 backbones)": np.mean([np.nanmean(c[m, -1]) for m in z_small]) * 100,
                     "2000 cells (3 backbones)": np.mean([np.nanmean(c[m, -1]) for m in z_large]) * 100})
    if rows:
        show(f"{cell}: 10x simulated data on three pretraining seeds each, RMSE after 20 minutes (%); "
             "difference is 2000 minus 200 cells, negative means more data helps", pd.DataFrame(rows).round(2))
    # resistance prior and chemistry variety, each against the backbone that differs in that alone
    rows = []
    for m, ref, what in [("pretrained_centered", "pretrained_large", "NMC811 prior centred on 1 vs shifted to HG2"),
                         ("pretrained_multichem", "pretrained_centered", "six chemistries vs NMC811, same centred prior"),
                         ("pretrained_multichem_no_nca", "pretrained_centered", "five (no NCA) vs NMC811, same centred prior"),
                         ("pretrained_multichem", "pretrained_multichem_no_nca", "NCA included vs left out"),
                         ("pretrained_gru_head_lr1e4", "pretrained_gru_head", "GRU head fine-tuned at 1e-4 vs 3e-4"),
                         ("pretrained_small_tf_lr1e4", "pretrained_small_tf", "small transformer at 1e-4 vs 3e-4")]:
        for n in [1, 2, 4, 8]:
            if (m, n) in c and (ref, n) in c:
                d = boot_diff(c[m, n], c[ref, n], len(names))
                rows.append({"comparison": what, "n_files": n, "rmse": np.nanmean(c[m, n]) * 100,
                             "reference": np.nanmean(c[ref, n]) * 100, "difference": np.mean(d) * 100,
                             "ci_low": np.percentile(d, 2.5) * 100, "ci_high": np.percentile(d, 97.5) * 100})
    if rows:
        ctl = pd.DataFrame(rows)
        ctl.to_csv(OUT / f"{cell}_controls.csv", index=False)
        show(f"{cell}: controls, RMSE after 20 minutes (%); difference is first minus second, negative means "
             "the first is better", ctl.round(2))

    # ---------------------------------------------------------------- hardware
    if cell == "hg2":
        rows = []
        for m in ["pretrained", "scratch"]:
            for n in [1, 2, 4, 8]:
                if (f"{m}_mi300x", n) not in c:
                    continue
                b = boot_diff(c[f"{m}_mi300x", n], c[m, n], len(names))
                rows.append({"method": m, "n_files": n, "laptop": np.nanmean(c[m, n]) * 100,
                             "MI300X": np.nanmean(c[f"{m}_mi300x", n]) * 100, "difference": np.mean(b) * 100,
                             "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
        if rows:
            hw = pd.DataFrame(rows)
            hw.to_csv(OUT / "hardware.csv", index=False)
            show("HG2: 05's fine-tunes on the laptop against the same runs repeated on the MI300X, RMSE after "
                 "20 minutes (%)", hw.round(2))
        # pretraining gap (scratch minus pretrained) on each machine, the quantity the claims rest on
        rows = []
        for n in [1, 2, 4, 8]:
            if ("pretrained_mi300x", n) in c and ("scratch_mi300x", n) in c:
                for label, p, s in [("laptop", "pretrained", "scratch"), ("MI300X", "pretrained_mi300x", "scratch_mi300x")]:
                    b = boot_diff(c[s, n], c[p, n], len(names))
                    rows.append({"machine": label, "n_files": n, "scratch minus pretrained": np.mean(b) * 100,
                                 "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
        if rows:
            show("HG2: the pretraining gain on each machine (%)", pd.DataFrame(rows).round(2))

fig.tight_layout()
fig.savefig(OUT / "scaling.png", dpi=120)
(OUT / "tables.md").write_text("# Simulated-data scaling and hardware check (post hoc)\n" + "".join(lines), encoding="utf-8")
print(f"\nSaved tables and scaling.png to {OUT}")
