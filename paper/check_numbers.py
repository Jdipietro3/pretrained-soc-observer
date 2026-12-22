# Extra numbers for the revision, from the scored CSVs: paired bootstraps, convergence, file durations.
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data

S = {"HG2": pd.read_csv("results/09_evaluate/results.csv"), "Panasonic": pd.read_csv("results/13_panasonic_evaluate/results.csv")}
S = {k: d[d.condition == "corrupted"] for k, d in S.items()}
BIG = ["pretrained_large", "pretrained_large_s1", "pretrained_large_s2"]


def grid(d, methods, n):
    x = d[d.method.isin(methods) & (d.n_files == n)]
    return x.groupby(["name", "seed", "soc0_offset"]).rmse_settled.mean()


def paired(d, a, b, n, nb=4000, rng=np.random.default_rng(0)):
    ga, gb = grid(d, a, n), grid(d, b, n)
    diff = (ga - gb).dropna().reset_index()
    t = diff.pivot_table(index="name", columns="seed", values="rmse_settled", aggfunc="mean") * 100
    arr = t.to_numpy()
    nf, ns = arr.shape
    boots = [arr[rng.integers(0, nf, nf)][:, rng.integers(0, ns, ns)].mean() for _ in range(nb)]
    return arr.mean(), *np.percentile(boots, [2.5, 97.5])


def show(label, r):
    print(f"{label:55s} {r[0]:+.2f} ({r[1]:+.2f} to {r[2]:+.2f})")


for cell, d in S.items():
    ekf = "ekf_tsched" if cell == "HG2" else "ekf_2rc"
    print(f"== {cell}")
    show("check: big vs best EKF at 8 (HG2 2rc)", paired(d, BIG, ["ekf_2rc"] if cell == "HG2" else ["ekf_2rc"], 8))
    show("big vs scratch 1", paired(d, BIG, ["scratch"], 1))
    for n in [1, 2, 4]:
        show(f"big vs {ekf} n={n}", paired(d, BIG, [ekf], n))
    show("big n=1 vs zero-shot (3 seeds)", (lambda a, b: (a - b, np.nan, np.nan))(
        grid(d, BIG, 1).mean() * 100, d[d.method.isin(["zero_shot_large", "zero_shot_large_s1", "zero_shot_large_s2"])].rmse_settled.mean() * 100))
    nall = 48 if cell == "HG2" else 33
    show(f"pretrained(200) vs scratch, all {nall}", paired(d, ["pretrained"], ["scratch"], nall))
    for m in ["ekf", "ekf_v2", "ekf_tsched", "ekf_2rc", "scratch_small", "scratch_gru_head", "pretrained_small_tf", "pretrained_head", "pretrained_gru_head"]:
        vals = [grid(d, [m], n).mean() * 100 for n in [1, 2, 4, 8]]
        print(f"  {m:22s}", " ".join(f"{v:6.2f}" for v in vals))
    # worst EKF draw at 1 file
    x = d[(d.method == ekf) & (d.n_files == 1)].groupby("seed").rmse_settled.mean() * 100
    print("  EKF per-draw means at 1 file:", x.round(2).tolist())
    # convergence: time to stay within 2 points, from ±20 starts
    for m, lab in [(BIG, "big"), (["pretrained_gru_head"], "gru"), ([ekf], ekf), (["scratch"], "scratch")]:
        for n in [1, 8]:
            x = d[d.method.isin(m) & (d.n_files == n) & (d.soc0_offset != 0)]
            ct = x.conv_time_s / 60
            print(f"  conv {lab:10s} n={n}: median {ct.median():5.1f} min, within 20 min {np.mean(ct <= 20) * 100:4.0f}%, never {np.mean(ct.isna()) * 100:3.0f}%")

# file durations (hours) and scored length after the 80% start and 20 minute skip
for cell, runs, is_test in [("HG2", data.hg2_drive_runs(), data.is_test), ("Panasonic", data.pana_drive_runs(), data.pana_is_test)]:
    pool = [len(r["soc"]) / 3600 for r in runs if not is_test(r)]
    scored = [(len(r["soc"]) - int(np.argmax(r["soc"] <= 0.8))) / 60 - 20 for r in runs if is_test(r)]
    print(f"{cell}: pool file hours median {np.median(pool):.2f} (range {min(pool):.2f} to {max(pool):.2f}, total {sum(pool):.0f} h); "
          f"test scored minutes median {np.median(scored):.0f} (range {min(scored):.0f} to {max(scored):.0f})")

# RMSE over the first 20 minutes from the ±20 starts, rebuilt from whole-run and settled RMSE:
# rmse^2 * N = first^2 * 1200 + settled^2 * (N - 1200), with N the scored length in seconds.
print("\nFirst-20-minute RMSE from ±20-point starts (%), median over runs, and share of runs whose error over the first 20 min is under 5 points")
for cell, runs, is_test in [("HG2", data.hg2_drive_runs(), data.is_test), ("Panasonic", data.pana_drive_runs(), data.pana_is_test)]:
    n_len = {r["name"]: len(r["soc"]) - int(np.argmax(r["soc"] <= 0.8)) for r in runs if is_test(r)}
    d = S[cell]
    ekf = "ekf_tsched" if cell == "HG2" else "ekf_2rc"
    for m, lab in [(BIG, "big 835k"), (["pretrained_gru_head"], "GRU 19k"), ([ekf], ekf), (["scratch"], "scratch"), (["fnn"], "fnn")]:
        for n in [1, 8]:
            x = d[d.method.isin(m) & (d.n_files == n) & (d.soc0_offset != 0)].copy()
            N = x.name.map(n_len)
            first = np.sqrt(np.clip((x.rmse ** 2 * N - x.rmse_settled ** 2 * (N - 1200)) / 1200, 0, None)) * 100
            print(f"  {cell:9s} {lab:10s} n={n}: mean {first.mean():5.2f}, median {first.median():5.2f}")
    x = d[(d.method == "cc") & (d.soc0_offset != 0)]
    N = x.name.map(n_len)
    first = np.sqrt(np.clip((x.rmse ** 2 * N - x.rmse_settled ** 2 * (N - 1200)) / 1200, 0, None)) * 100
    print(f"  {cell:9s} coulomb count: mean {first.mean():5.2f}")

# ---------------------------------------------------------------- three GRU-head pretraining seeds (04h/05l)
# Seed 0 is 05j's original fine-tunes; s1 and s2 are new pretraining seeds. s0r reruns seed 0 on the
# rebuilt simulated set, so s0r against seed 0 shows how much a rerun of the same seed moves.
GRU3 = ["pretrained_gru_head", "pretrained_gru_head_s1", "pretrained_gru_head_s2"]
print("\nThree GRU-head pretraining seeds")
for cell, d in S.items():
    ekf = "ekf_tsched" if cell == "HG2" else "ekf_2rc"
    print(f"== {cell}")
    for m in GRU3 + ["pretrained_gru_head_s0r"]:
        print(f"  {m:26s}", " ".join(f"{grid(d, [m], n).mean() * 100:6.2f}" for n in [1, 2, 4, 8]))
    print(f"  {'mean of three':26s}", " ".join(f"{grid(d, GRU3, n).mean() * 100:6.2f}" for n in [1, 2, 4, 8]))
    for n in [1, 2, 4, 8]:
        show(f"gru3 vs {ekf} n={n}", paired(d, GRU3, [ekf], n))
        show(f"gru3 vs big n={n}", paired(d, GRU3, BIG, n))
        show(f"gru3 vs scratch_gru_head n={n}", paired(d, GRU3, ["scratch_gru_head"], n))
    for n in [1, 8]:
        show(f"rerun s0r vs seed 0 n={n}", paired(d, ["pretrained_gru_head_s0r"], ["pretrained_gru_head"], n))
    zs = ["zero_shot_gru_head", "zero_shot_gru_head_s1", "zero_shot_gru_head_s2", "zero_shot_gru_head_s0r"]
    print("  zero-shot:", {m: round(d[d.method == m].rmse_settled.mean() * 100, 2) for m in zs})
    # convergence and first-20-minute error, three seeds
    for n in [1, 8]:
        x = d[d.method.isin(GRU3) & (d.n_files == n) & (d.soc0_offset != 0)]
        ct = x.conv_time_s / 60
        print(f"  conv gru3 n={n}: median {ct.median():5.1f} min, within 20 min {np.mean(ct <= 20) * 100:4.0f}%, never {np.mean(ct.isna()) * 100:3.0f}%")
for cell, runs, is_test in [("HG2", data.hg2_drive_runs(), data.is_test), ("Panasonic", data.pana_drive_runs(), data.pana_is_test)]:
    n_len = {r["name"]: len(r["soc"]) - int(np.argmax(r["soc"] <= 0.8)) for r in runs if is_test(r)}
    for n in [1, 8]:
        x = S[cell][S[cell].method.isin(GRU3) & (S[cell].n_files == n) & (S[cell].soc0_offset != 0)].copy()
        N = x.name.map(n_len)
        first = np.sqrt(np.clip((x.rmse ** 2 * N - x.rmse_settled ** 2 * (N - 1200)) / 1200, 0, None)) * 100
        print(f"  first 20 min {cell:9s} gru3 n={n}: mean {first.mean():5.2f}")

# ---------------------------------------------------------------- do the main comparisons survive pretraining-seed spread?
# Same paired bootstrap, but the three pretraining seeds are resampled too. Three seeds is few, so this is a rough check.
def cube(d, methods, n):
    x = d[d.method.isin(methods) & (d.n_files == n)]
    return np.stack([x[x.method == m].pivot_table(index="name", columns="seed", values="rmse_settled", aggfunc="mean").to_numpy() * 100
                     for m in methods])


def paired_seeds(d, a, b, n, nb=4000):
    rng = np.random.default_rng(0)
    A, B = cube(d, a, n), cube(d, b, n)
    boots = []
    for _ in range(nb):
        x = A[rng.integers(0, len(A), len(A))].mean(0) - B[rng.integers(0, len(B), len(B))].mean(0)
        nf, ns = x.shape
        boots.append(x[rng.integers(0, nf, nf)][:, rng.integers(0, ns, ns)].mean())
    return A.mean() - B.mean(), *np.percentile(boots, [2.5, 97.5])


print("\nIntervals with pretraining seeds resampled")
for cell, d in S.items():
    print(f"== {cell}")
    for n in [1, 2, 4, 8]:
        ekf = "ekf_2rc" if cell == "Panasonic" or n == 8 else "ekf_tsched"
        for lab, m in [("big", BIG), ("gru3", GRU3)]:
            means = cube(d, m, n).mean((1, 2))
            print(f"  {lab} n={n}: seed means", means.round(2), f"spread {means.max() - means.min():.2f}")
        show(f"big vs {ekf} n={n}", paired_seeds(d, BIG, [ekf], n))
        show(f"big vs scratch n={n}", paired_seeds(d, BIG, ["scratch"], n))
        show(f"gru3 vs {ekf} n={n}", paired_seeds(d, GRU3, [ekf], n))
        show(f"gru3 vs scratch_gru_head n={n}", paired_seeds(d, GRU3, ["scratch_gru_head"], n))
        show(f"gru3 vs big n={n}", paired_seeds(d, GRU3, BIG, n))

# one HG2 file without the draw whose EKF circuit fit failed
d = S["HG2"]
bad = (d[(d.method == "ekf_tsched") & (d.n_files == 1)].groupby("seed").rmse_settled.mean()).idxmax()
print(f"\nHG2 one file without draw {bad}:",
      {lab: round(grid(d[d.seed != bad], m, 1).mean() * 100, 2) for lab, m in [("ekf_tsched", ["ekf_tsched"]), ("big", BIG), ("gru3", GRU3)]})

# ---------------------------------------------------------------- the true start, against coulomb counting (Table "truestart")
TRUE = {k: d[d.soc0_offset == 0] for k, d in S.items()}
print("\nTrue start only, RMSE after 20 minutes (%), and the difference from coulomb counting")
for cell, d in TRUE.items():
    count = d[d.method == "cc"].set_index("name").rmse_settled * 100
    print(f"== {cell}: coulomb counting {count.mean():.2f}")
    ekf1 = "ekf_tsched" if cell == "HG2" else "ekf_2rc"
    for lab, m, n in [("big", BIG, 1), ("gru3", GRU3, 1), (ekf1, [ekf1], 1), ("big", BIG, 8), ("gru3", GRU3, 8), ("ekf_2rc", ["ekf_2rc"], 8)]:
        a = d[d.method.isin(m) & (d.n_files == n)].pivot_table(index="name", columns="seed", values="rmse_settled") * 100
        x = a.sub(count, axis=0).to_numpy()
        rng = np.random.default_rng(0)
        boots = [x[rng.integers(0, len(x), len(x))][:, rng.integers(0, x.shape[1], x.shape[1])].mean() for _ in range(4000)]
        show(f"  {lab} n={n}: {a.to_numpy().mean():.2f}, minus coulomb counting", (x.mean(), *np.percentile(boots, [2.5, 97.5])))

# ---------------------------------------------------------------- how many real files from-scratch training needs for the same error
# Log-log interpolation on the from-scratch 835k curve (1, 2, 4, 8 and every pool file). Bootstrap over test files and draws.
def equal_files(target, curve, counts):
    """Files at which the from-scratch curve first reaches target; the ends of the curve if it never does."""
    c = np.minimum.accumulate(curve)
    return float(np.exp(np.interp(-np.log(target), -np.log(c), np.log(counts))))


print("\nFrom-scratch files needed to match the pretrained 835k model")
for cell, d in S.items():
    counts = [1, 2, 4, 8, 48 if cell == "HG2" else 33]
    table = lambda m, n: d[d.method.isin(m) & (d.n_files == n)].pivot_table(index="name", columns="seed", values="rmse_settled").to_numpy()
    scratch, pre = [table(["scratch"], n) for n in counts], {n: table(BIG, n) for n in [1, 2, 4, 8]}
    rng = np.random.default_rng(0)
    draws = []
    for _ in range(4000):
        f, s = rng.integers(0, len(scratch[0]), len(scratch[0])), rng.integers(0, 5, 5)
        curve = [t[f][:, s].mean() if t.shape[1] == 5 else t[f].mean() for t in scratch]
        draws.append([equal_files(pre[n][f][:, s].mean(), curve, counts) for n in pre])
    for i, n in enumerate(pre):
        e = equal_files(pre[n].mean(), [t.mean() for t in scratch], counts)
        lo, hi = np.percentile(np.array(draws)[:, i], [2.5, 97.5])
        print(f"  {cell:9s} pretrained on {n}: from scratch needs {e:.1f} ({lo:.1f} to {hi:.1f}), ratio {e / n:.1f}")

# ---------------------------------------------------------------- scheduled 1-RC EKF, start and tuning (17c)
v = pd.read_csv("results/17c_ekf_sensitivity/results.csv")
print("\nScheduled 1-RC EKF: as scored, with the RC voltage started from earlier current, and with noise retuned as well")
print((v.pivot_table(index=["cell", "variant"], columns="n", values="rmse") * 100).round(2).to_string())
for n in [2, 4]:
    show(f"HG2 big vs ekf_2rc n={n}", paired(S["HG2"], BIG, ["ekf_2rc"], n))

# ---------------------------------------------------------------- long files and recharge sequences
long = pd.read_csv("results/13_panasonic_evaluate/long.csv")
long = long[long.method.isin(["cc", "ekf_tsched_pool", "ekf_2rc_pool", "pretrained", "scratch", "fnn", "zero_shot"])]
print("\nPanasonic 23 and 27 hour files, all starts, against the start-of-campaign labels and aged-capacity labels (%)")
print((long.groupby(["method", "n_files"])[["rmse_settled", "rmse_settled_aged"]].mean() * 100).round(2).to_string())
recharge = pd.read_csv("results/06_recharging/hg2_recharge.csv")
print("\nHG2 drive, recharge, drive sequences, all starts (%)", recharge.name.nunique(), "sequences")
print((recharge.groupby(["condition", "method"])[["rmse", "rmse_settled"]].mean() * 100).round(2).to_string())
