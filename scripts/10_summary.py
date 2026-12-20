# Tables, intervals and plots from 09's scores. CPU only, a minute or two.
# The headline metric is RMSE after the first 20 minutes, averaged over the true start and
# ±20% starts. True-start RMSE is also reported, but it favours the learned models: the EKF
# starts with a wide covariance (it can't know its start is right) and moves early, and coulomb
# counting handed the true start beats everything over these 33 to 182 minute windows.
# Intervals are 95% bootstrap intervals that resample both the 16 test files and the 5 seeds
# (file draws), so they cover "a different set of drive cycles" and "a different set of
# training files". Differences are paired: each resample scores both methods on the same
# files and seeds.
# After outside review (December 18) it also compares pretrained at 8 files with every
# reference trained on all pool files (EKFs, FNNs, scratch), gives temperature-balanced means
# (11 of 16 test files are at 0 °C), worst cases as a median over seeds of each seed's worst
# trace (so every method has the same number of traces), and the voltage-offset and 25 °C-OCV
# checks. Caveat on the intervals: the five file draws overlap (all from one 48-file pool, one
# cell), so treating them as independent makes the intervals somewhat too narrow.
# Run from the repo root after 09: python scripts/10_summary.py
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("results/10_summary")
OUT.mkdir(parents=True, exist_ok=True)
N_BOOT = 2000
rng = np.random.default_rng(0)

df = pd.read_csv("results/09_evaluate/results.csv")
learned = ["pretrained", "pretrained_bb1", "pretrained_bb2", "pretrained_large", "pretrained_head", "pretrained_fixed", "scratch", "scratch_small", "fnn", "fnn_v2", "ekf", "ekf_tsched", "ekf_v2", "ekf_2rc"]
# references trained on every pool file, or on none, compared with pretrained at 8 files
references = [("ekf_pool", -1), ("ekf_tsched_pool", -1), ("ekf_v2_pool", -1), ("ekf_2rc_pool", -1), ("zero_shot", -1),
              ("fnn", 48), ("fnn_v2", 48), ("scratch", 48), ("scratch_long", 48), ("scratch_small", 48)]
names = sorted(df.name.unique())
ambient = df.drop_duplicates("name").set_index("name").ambient_c.reindex(names).to_numpy()


def cube(d, metric):
    """method × n_files → array [seed, file] of the metric (NaN where missing)."""
    out = {}
    for (m, n), g in d.groupby(["method", "n_files"]):
        out[m, n] = g.pivot_table(index="seed", columns="name", values=metric).reindex(columns=names).to_numpy()
    return out


def boot(arrays):
    """Bootstrap means of several [seed, file] arrays with shared resamples. Returns [N_BOOT, len(arrays)]."""
    n_seed, n_file = arrays[0].shape
    out = np.empty((N_BOOT, len(arrays)))
    for b in range(N_BOOT):
        s = rng.integers(n_seed, size=n_seed)
        f = rng.integers(n_file, size=n_file)
        out[b] = [np.nanmean(a[s][:, f]) for a in arrays]
    return out


lines = []


def show(title, table):
    print(f"\n{title}\n{table.to_string()}")
    lines.append(f"\n### {title}\n\n```\n{table.to_string()}\n```\n")


# ---------------------------------------------------------------- main learning curve

for metric, label, d in [("rmse", "RMSE, true start", df[(df.condition == "corrupted") & (df.soc0_offset == 0)]),
                         ("rmse_settled", "RMSE after 20 minutes, all three starts",
                          df[df.condition == "corrupted"].groupby(["method", "n_files", "seed", "name"], as_index=False)
                          .rmse_settled.mean())]:
    c = cube(d, metric)
    rows = []
    for (m, n), a in sorted(c.items()):
        if m not in learned:
            continue
        lo, hi = np.percentile(boot([a])[:, 0], [2.5, 97.5])
        by_temp = pd.Series(np.nanmean(a, 0), index=names).groupby(ambient).mean().mean()
        rows.append({"method": m, "n_files": n, "mean": np.nanmean(a) * 100, "ci_low": lo * 100, "ci_high": hi * 100,
                     "temperature_balanced": by_temp * 100,
                     "seed_sd": np.nanstd(np.nanmean(a, 1), ddof=1) * 100, "seeds": int((~np.isnan(a).all(1)).sum())})
    curve = pd.DataFrame(rows)
    curve.to_csv(OUT / f"curve_{metric}.csv", index=False)
    show(f"Corrupted inputs, {label} (%), mean and 95% interval over files and seeds",
         curve.pivot(index="n_files", columns="method", values="mean").round(2))
    show(f"Same, temperature-balanced (each test temperature weighted equally)",
         curve.pivot(index="n_files", columns="method", values="temperature_balanced").round(2))
    show(f"Same, as interval", curve.assign(ci=lambda t: t.ci_low.round(2).astype(str) + " to " + t.ci_high.round(2).astype(str))
         .pivot(index="n_files", columns="method", values="ci"))

    # pretrained against each other method, paired
    rows = []
    for (m, n), a in sorted(c.items()):
        if m in learned and m != "pretrained" and ("pretrained", n) in c:
            p = c["pretrained", n]
            if p.shape != a.shape:  # different seed counts (e.g. at 48 files): compare per-file seed means
                a, p = np.nanmean(a, 0, keepdims=True), np.nanmean(p, 0, keepdims=True)
            b = boot([a - p])[:, 0]
            rows.append({"n_files": n, "vs": m, "other minus pretrained": np.nanmean(a - p) * 100,
                         "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100,
                         "P(pretrained better)": (b > 0).mean()})
    # pretrained at 8 files against the references. A reference's seeds (if any) are averaged
    # per file, so only pretrained's seeds and the files are resampled.
    p = c["pretrained", 8]
    for m, n in references:
        if (m, n) not in c:
            continue
        a = np.tile(np.nanmean(c[m, n], 0), (p.shape[0], 1))
        b = boot([a - p])[:, 0]
        rows.append({"n_files": 8, "vs": f"{m} ({'no files' if n == -1 else f'{n} files'})",
                     "other minus pretrained": np.nanmean(a - p) * 100,
                     "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100,
                     "P(pretrained better)": (b > 0).mean()})
    diffs = pd.DataFrame(rows)
    diffs.to_csv(OUT / f"paired_{metric}.csv", index=False)
    show(f"Paired difference, {label} (percentage points; positive means pretrained is better)", diffs.round(2))

    if metric == "rmse_settled":  # the headline: no credit for being handed the right start
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for m, colour in zip(learned, ["tab:blue", "cornflowerblue", "lightsteelblue", "darkviolet", "navy", "tab:cyan", "tab:orange", "gold", "tab:green", "olive",
                                       "tab:gray", "tab:red", "tab:purple", "tab:brown"]):
            t = curve[curve.method == m]
            ax.plot(t.n_files, t["mean"], "o-", c=colour, label=m)
            ax.fill_between(t.n_files, t.ci_low, t.ci_high, color=colour, alpha=0.15)
        for m, style in [("zero_shot", "--"), ("ekf_tsched_pool", ":"), ("ekf_v2_pool", "-."), ("ekf_2rc_pool", (0, (5, 1, 1, 1)))]:
            ax.axhline(d[d.method == m][metric].mean() * 100, ls=style, c="k", lw=1, label=m)
        ax.set(xscale="log", xlabel="real HG2 files used for training", ylabel="RMSE after 20 min, all starts (%)",
               xticks=[1, 2, 4, 8, 48], xticklabels=["1", "2", "4", "8", "48"])
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "learning_curve.png", dpi=130)

# ---------------------------------------------------------------- noise sweep

d = df[df.soc0_offset == 0]
sweep = d[(d.n_files.isin([-1, 8, 48]))].groupby(["method", "n_files", "condition"]).rmse.mean().unstack() * 100
show("Noise sweep, true start, RMSE (%); n_files -1 means no real training files", sweep[
    ["clean", "noise_x0.5", "corrupted", "noise_x2"]].round(2))

# ---------------------------------------------------------------- by temperature and worst case

d8 = df[(df.condition == "corrupted") & (df.soc0_offset == 0) & df.n_files.isin([-1, 8])]
show("8 files, corrupted, true start: RMSE by ambient temperature (%)",
     (d8.pivot_table(index="ambient_c", columns="method", values="rmse") * 100).round(2))
w = df[(df.condition == "corrupted") & df.n_files.isin([-1, 8, 48])]
per_seed = w.groupby(["method", "n_files", "seed"]).max_err_settled.agg(["mean", "max"])
show("Corrupted, all starts: worst error after 20 minutes (%). mean = average over traces; "
     "worst = each seed's worst of its 48 traces, median over seeds",
     (per_seed.groupby(["method", "n_files"]).agg(mean=("mean", "mean"), worst=("max", "median")) * 100).round(1))

# ---------------------------------------------------------------- extra checks

for file, title in [("voltage_offset.csv", "Voltage-sensor offset of ±5 mV on top of the usual errors, and two more corruption draws"),
                    ("ocv_25c_only.csv", "Only the 25 °C OCV table at test time, all methods")]:
    path = Path("results/09_evaluate") / file
    if not path.exists():
        continue
    x = pd.read_csv(path)
    base = df[(df.condition == "corrupted")].groupby(["method", "n_files"]).rmse_settled.mean().rename("usual errors")
    t = x.groupby(["method", "n_files", "condition"]).rmse_settled.mean().unstack()
    show(f"{title}: RMSE after 20 minutes, all starts (%)", (t.join(base) * 100).round(2))

# ---------------------------------------------------------------- three backbones (04b, 05f)

# Backbone 0 is 04's; 1 and 2 differ only in the pretraining seed. Same file draws per seed, so
# the backbone average pairs seed by seed with scratch.
c = cube(df[df.condition == "corrupted"].groupby(["method", "n_files", "seed", "name"], as_index=False)
         .rmse_settled.mean(), "rmse_settled")
rows = []
for n in [1, 2, 4, 8]:
    bbs = [m for m in ["pretrained", "pretrained_bb1", "pretrained_bb2"] if (m, n) in c]
    if len(bbs) < 3 or ("scratch", n) not in c:
        continue
    avg = np.mean([c[m, n] for m in bbs], 0)
    b = boot([c["scratch", n] - avg])[:, 0]
    rows.append({"n_files": n, **{f"backbone {i}": np.nanmean(c[m, n]) * 100 for i, m in enumerate(bbs)},
                 "average": np.nanmean(avg) * 100, "scratch": np.nanmean(c["scratch", n]) * 100,
                 "scratch minus average": np.nanmean(c["scratch", n] - avg) * 100,
                 "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
if rows:
    bb_table = pd.DataFrame(rows)
    bb_table.to_csv(OUT / "backbones.csv", index=False)
    show("Three pretraining seeds: RMSE after 20 minutes, all starts (%); positive difference means the "
         "backbone average beats scratch", bb_table.round(2))

# ---------------------------------------------------------------- ablations (05d)

# Each variant changes one part of the model and trains from scratch, so it's compared with
# scratch (the full model) at the same file count. Seeds are averaged per file where the seed
# counts differ (scratch has 5 at 8 files). Exploratory: HG2's test set has been seen many times.
c = cube(df[df.condition == "corrupted"].groupby(["method", "n_files", "seed", "name"], as_index=False)
         .rmse_settled.mean(), "rmse_settled")
rows = []
for m in ["scratch", "scratch_small", "abl_linear", "abl_no_encoder", "abl_gru_encoder", "abl_open_loop"]:
    for n in [8, 48]:
        if (m, n) not in c or ("scratch", n) not in c:
            continue
        a, ref = c[m, n], c["scratch", n]
        if a.shape != ref.shape:
            a, ref = np.nanmean(a, 0, keepdims=True), np.nanmean(ref, 0, keepdims=True)
        b = boot([a - ref])[:, 0]
        rows.append({"variant": m, "n_files": n, "rmse_settled": np.nanmean(c[m, n]) * 100,
                     "temperature_balanced": pd.Series(np.nanmean(c[m, n], 0), index=names).groupby(ambient).mean().mean() * 100,
                     "minus full model": np.nanmean(a - ref) * 100,
                     "ci_low": np.percentile(b, 2.5) * 100, "ci_high": np.percentile(b, 97.5) * 100})
if rows:
    abl = pd.DataFrame(rows)
    abl.to_csv(OUT / "ablations.csv", index=False)
    show("Ablations, from scratch: RMSE after 20 minutes, all starts (%), and difference from the full model "
         "(positive means the variant is worse)", abl.round(2))

(OUT / "tables.md").write_text("".join(lines), encoding="utf-8")
print(f"\nSaved tables.md, CSVs and learning_curve.png to {OUT}")
