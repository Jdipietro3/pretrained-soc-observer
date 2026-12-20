# Second cell, part 4: tables, intervals, the pre-registered checks and the long-horizon table,
# from 13's scores. Same machinery as 10. CPU only, a minute or two.
# Headline metric, as pre-registered: RMSE after the first 20 minutes, averaged over the true
# start and ±20% starts, corrupted inputs. Intervals are 95% bootstraps over test files and seeds.
# Deviations 2 to 7 of the pre-registration add the stronger baselines (ekf_v2, fnn_v2,
# scratch_small, scratch on all files). Each pre-registered check is judged as written and
# again against the stronger version of its baseline; both are reported.
# Run from the repo root after 13: python scripts/14_panasonic_summary.py
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/14_panasonic_summary")
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
rng = np.random.default_rng(0)

df = pd.read_csv("results/13_panasonic_evaluate/results.csv")
learned = ["pretrained", "pretrained_bb1", "pretrained_bb2", "pretrained_large", "pretrained_head", "scratch", "scratch_small", "fnn", "fnn_v2", "ekf", "ekf_tsched", "ekf_v2", "ekf_2rc"]
names = sorted(df.name.unique())
ambient = df.drop_duplicates("name").set_index("name").ambient_c.reindex(names).to_numpy()
POOL_N = int(df[df.method == "fnn"].n_files.max())


def cube(d, metric):
    """method × n_files → array [seed, file] of the metric."""
    return {(m, n): g.pivot_table(index="seed", columns="name", values=metric).reindex(columns=names).to_numpy()
            for (m, n), g in d.groupby(["method", "n_files"])}


def boot_diff(other, p):
    """Bootstrap of mean(other) - mean(p) over files (shared) and seeds (each array its own)."""
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        f = rng.integers(len(names), size=len(names))
        so = rng.integers(len(other), size=len(other))
        sp = rng.integers(len(p), size=len(p))
        out[b] = np.nanmean(other[so][:, f]) - np.nanmean(p[sp][:, f])
    return out


def boot_mean(a):
    out = np.empty(N_BOOT)
    for b in range(N_BOOT):
        out[b] = np.nanmean(a[rng.integers(len(a), size=len(a))][:, rng.integers(len(names), size=len(names))])
    return out


lines = []


def show(title, table):
    print(f"\n{title}\n{table.to_string()}")
    lines.append(f"\n### {title}\n\n```\n{table.to_string()}\n```\n")


corr = df[df.condition == "corrupted"]
settled = corr.groupby(["method", "n_files", "seed", "name"], as_index=False).rmse_settled.mean()
true_start = corr[corr.soc0_offset == 0]

# ---------------------------------------------------------------- learning curves

for metric, label, d in [("rmse_settled", "RMSE after 20 minutes, all three starts", settled),
                         ("rmse", "RMSE, true start", true_start)]:
    c = cube(d, metric)
    rows = []
    for (m, n), a in sorted(c.items()):
        lo, hi = np.percentile(boot_mean(a), [2.5, 97.5])
        rows.append({"method": m, "n_files": n, "mean": np.nanmean(a) * 100, "ci_low": lo * 100, "ci_high": hi * 100,
                     "temperature_balanced": pd.Series(np.nanmean(a, 0), index=names).groupby(ambient).mean().mean() * 100})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / f"curve_{metric}.csv", index=False)
    show(f"Corrupted inputs, {label} (%); n_files -1 means no real training files",
         curve.pivot(index="n_files", columns="method", values="mean").round(2))
    show("Same, temperature-balanced (each test temperature weighted equally)",
         curve.pivot(index="n_files", columns="method", values="temperature_balanced").round(2))
    show("Same, 95% intervals", curve.assign(ci=lambda t: t.ci_low.round(2).astype(str) + " to " + t.ci_high.round(2).astype(str))
         .pivot(index="n_files", columns="method", values="ci"))

    rows = []
    for (m, n), a in sorted(c.items()):
        if m in learned and m != "pretrained" and ("pretrained", n) in c:
            b = boot_diff(a, c["pretrained", n])
            rows.append({"n_files": n, "vs": m, "other minus pretrained": np.nanmean(a) * 100 - np.nanmean(c["pretrained", n]) * 100,
                         "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
    references = [("ekf_tsched_pool", -1), ("ekf_pool", -1), ("ekf_v2_pool", -1), ("ekf_2rc_pool", -1), ("zero_shot", -1),
                  ("fnn", POOL_N), ("fnn_v2", POOL_N), ("scratch", POOL_N), ("scratch_long", POOL_N),
                  ("scratch_small", POOL_N)]
    for other, n in references:
        if (other, n) not in c:
            continue
        b = boot_diff(c[other, n], c["pretrained", 8])
        rows.append({"n_files": 8, "vs": other if n == -1 else f"{other}, all {n} files",
                     "other minus pretrained": np.mean(b) * 100,
                     "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
    diffs = pd.DataFrame(rows)
    diffs.to_csv(OUT / f"paired_{metric}.csv", index=False)
    show(f"Paired difference, {label} (points; positive means pretrained is better)", diffs.round(2))

    if metric == "rmse_settled":
        # the three pre-registered checks
        get = lambda vs, n: diffs[(diffs.vs == vs) & (diffs.n_files == n)].iloc[0]
        checks = [
            {"check": "1. pretrained beats scratch, 1 file", "lower bound": get("scratch", 1).ci_low,
             "passed": get("scratch", 1).ci_low > 0},
            {"check": "1. pretrained beats scratch, 2 files", "lower bound": get("scratch", 2).ci_low,
             "passed": get("scratch", 2).ci_low > 0},
        ] + [{"check": f"2. pretrained beats FNN, {n} files", "lower bound": get("fnn", n).ci_low,
              "passed": get("fnn", n).ci_low > 0} for n in [1, 2, 4, 8]] + [
            {"check": "3. pretrained (8 files) not over 0.5 points worse than scheduled pool EKF",
             "lower bound": get("ekf_tsched_pool", 8).ci_low, "passed": -get("ekf_tsched_pool", 8).ci_low < 0.5}]
        # the same checks against the stronger baselines added in deviations 3 and 4
        checks += [{"check": f"1b. pretrained beats small scratch model, {n} file(s)",
                    "lower bound": get("scratch_small", n).ci_low, "passed": get("scratch_small", n).ci_low > 0}
                   for n in [1, 2]]
        checks += [{"check": f"2b. pretrained beats fnn_v2, {n} files", "lower bound": get("fnn_v2", n).ci_low,
                    "passed": get("fnn_v2", n).ci_low > 0} for n in [1, 2, 4, 8]]
        checks += [{"check": "3b. pretrained (8 files) not over 0.5 points worse than ekf_v2_pool",
                    "lower bound": get("ekf_v2_pool", 8).ci_low, "passed": -get("ekf_v2_pool", 8).ci_low < 0.5}]
        show("Pre-registered checks (lower bound of other minus pretrained, points)", pd.DataFrame(checks).round(2))

        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m, colour in zip(learned, ["tab:blue", "cornflowerblue", "lightsteelblue", "darkviolet", "navy", "tab:orange", "gold",
                                       "tab:green", "olive", "tab:gray", "tab:red", "tab:purple", "tab:brown"]):
            t = curve[(curve.method == m) & (curve.n_files > 0)]
            ax.plot(t.n_files, t["mean"], "o-", c=colour, label=m)
            ax.fill_between(t.n_files, t.ci_low, t.ci_high, color=colour, alpha=0.15)
        for m, style in [("zero_shot", "--"), ("ekf_tsched_pool", ":"), ("ekf_v2_pool", "-."), ("ekf_2rc_pool", (0, (5, 1, 1, 1)))]:
            ax.axhline(d[d.method == m][metric].mean() * 100, ls=style, c="k", lw=1, label=m)
        ax.set(xscale="log", xlabel="real Panasonic files used for training", ylabel="RMSE after 20 min, all starts (%)",
               xticks=[1, 2, 4, 8, POOL_N], xticklabels=["1", "2", "4", "8", str(POOL_N)])
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "learning_curve.png", dpi=130)

# ---------------------------------------------------------------- noise sweep, temperature, worst case

d = df[(df.soc0_offset == 0) & df.n_files.isin([-1, 8, POOL_N])]
show("Noise sweep, true start, RMSE (%)",
     (d.groupby(["method", "n_files", "condition"]).rmse.mean().unstack() * 100)[["clean", "noise_x0.5", "corrupted", "noise_x2"]].round(2))
s8 = settled[settled.n_files.isin([-1, 8])].merge(df[["name", "ambient_c"]].drop_duplicates(), on="name")
show("No files or 8 files: RMSE after 20 min, all starts, by ambient temperature (%)",
     (s8.pivot_table(index="ambient_c", columns="method", values="rmse_settled") * 100).round(2))
w = corr[corr.n_files.isin([-1, 8, POOL_N])]
per_seed = w.groupby(["method", "n_files", "seed"]).max_err_settled.agg(["mean", "max"])
show("Worst error after 20 minutes, all starts (%). mean = average over traces; "
     "worst = each seed's worst trace, median over seeds",
     (per_seed.groupby(["method", "n_files"]).agg(mean=("mean", "mean"), worst=("max", "median")) * 100).round(1))

offset_path = Path("results/13_panasonic_evaluate/voltage_offset.csv")
if offset_path.exists():
    x = pd.read_csv(offset_path)
    base = settled.groupby(["method", "n_files"]).rmse_settled.mean().rename("usual errors")
    t = x.groupby(["method", "n_files", "condition"]).rmse_settled.mean().unstack()
    show("Voltage-sensor offset of ±5 mV on top of the usual errors, and two more corruption draws: RMSE after 20 min, all starts (%)",
         (t.join(base) * 100).round(2))

# ---------------------------------------------------------------- long horizon

long_path = Path("results/13_panasonic_evaluate/long.csv")
if long_path.exists():
    long = pd.read_csv(long_path)
    for suffix, label in [("", "labels from 2.997 Ah"), ("_aged", "labels from the aged 2.58 Ah")]:
        g = long.groupby(["method", "n_files", "name"])
        table = pd.DataFrame({
            "true_start": g.apply(lambda t: t[t.soc0_offset == 0][f"rmse{suffix}"].mean()),
            "settled_all_starts": g[f"rmse_settled{suffix}"].mean(),
            "worst_settled_median_seed": g.apply(lambda t: t.groupby("seed")[f"max_err_settled{suffix}"].max().median()),
        }).unstack("name") * 100
        show(f"Long-horizon files (23 and 27 hours), corrupted, {label}: RMSE (%)", table.round(2))

# ---------------------------------------------------------------- three backbones (deviation 10)

# The pre-registered checks use 04's backbone, as written. Here the same comparisons with the
# average of three backbones that differ only in the pretraining seed (04b, 05f).
c = cube(settled, "rmse_settled")
rows = []
for n in [1, 2, 4, 8]:
    bbs = [m for m in ["pretrained", "pretrained_bb1", "pretrained_bb2"] if (m, n) in c]
    if len(bbs) < 3:
        continue
    avg = np.mean([c[m, n] for m in bbs], 0)
    row = {"n_files": n, **{f"backbone {i}": np.nanmean(c[m, n]) * 100 for i, m in enumerate(bbs)},
           "average": np.nanmean(avg) * 100}
    for other in ["scratch", "scratch_small", "fnn", "fnn_v2"]:
        if (other, n) in c:
            b = boot_diff(c[other, n], avg)
            row[f"{other} minus average (95% CI)"] = (f"{np.mean(b) * 100:.2f} ({np.percentile(b, 2.5) * 100:.2f} "
                                                     f"to {np.percentile(b, 97.5) * 100:.2f})")
    rows.append(row)
if rows:
    bb_table = pd.DataFrame(rows)
    bb_table.to_csv(OUT / "backbones.csv", index=False)
    show("Three pretraining seeds: RMSE after 20 minutes, all starts (%); positive differences mean the "
         "backbone average is better", bb_table.round(2))

# ---------------------------------------------------------------- ablations (post hoc)

# 05d's variants on this cell, each against scratch (the full model) at the same file count.
# Added after the protocol was frozen, so exploratory, like the HG2 ablations.
c = cube(settled, "rmse_settled")
rows = []
for m in ["scratch", "scratch_small", "abl_linear", "abl_no_encoder", "abl_gru_encoder", "abl_open_loop"]:
    for n in [8, POOL_N]:
        if (m, n) not in c or ("scratch", n) not in c:
            continue
        b = boot_diff(c[m, n], c["scratch", n])
        rows.append({"variant": m, "n_files": n, "rmse_settled": np.nanmean(c[m, n]) * 100,
                     "minus full model": np.mean(b) * 100,
                     "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
if rows:
    abl = pd.DataFrame(rows)
    abl.to_csv(OUT / "ablations.csv", index=False)
    show("Ablations (post hoc), from scratch: RMSE after 20 minutes, all starts (%), and difference from the "
         "full model (positive means the variant is worse)", abl.round(2))

(OUT / "tables.md").write_text("".join(lines), encoding="utf-8")
print(f"\nSaved tables.md, CSVs and learning_curve.png to {OUT}")
