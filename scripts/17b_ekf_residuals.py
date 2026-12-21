# Follow-up to 17: where does the scheduled EKF's SoC error come from on the US06 test files?
# Reruns the scored filter (1-RC on HG2, 2-RC on Panasonic, corrupted inputs, true start) and
# splits its SoC error into the part from integrating current (current offset, gain and capacity
# errors the bias state didn't remove) and the part the voltage corrections added. Next to that,
# the circuit's voltage residual at the true SoC: if that residual has a mean or follows the
# current, the filter reads it as SoC error. CPU only. Run from the repo root.
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from soc_observer import data, ecm, train

OUT = Path("results/17b_ekf_residuals")
OUT.mkdir(parents=True, exist_ok=True)
SETTLE = 1200  # the scored metric drops the first 20 minutes


def traced_ekf(run, clean, start, soc0, circuit_at, ocv_tables, q_soc, q_bias, r_v, n_rc):
    """ecm.run_ekf (with a schedule, n_rc=1) or ecm.run_ekf_2rc (n_rc=2), step for step, keeping
    what they throw away. Also runs the same scheduled circuit on the clean current from the true
    SoC, so V - that is the circuit's own voltage residual on this file."""
    V, I, Ic = run["V"][start:], run["I"][start:], clean["I"][start:]
    soc_true = clean["soc"][start:]
    schedule = ecm.temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
    m0 = schedule[0][0]
    rs, taus = ["r1", "r2"][:n_rc], ["tau", "tau2"][:n_rc]
    # the 1-RC filter in 09 starts its RC voltage from rest, the 2-RC one from the history
    if n_rc == 2 and start > 0:
        vrc = [float(m0[r] * ecm.rc_current(run["I"][:start], m0[t])[-1]) for r, t in zip(rs, taus)]
        vrc_true = [float(m0[r] * ecm.rc_current(clean["I"][:start], m0[t])[-1]) for r, t in zip(rs, taus)]
    else:
        vrc, vrc_true = [0.0] * n_rc, [0.0] * n_rc
    k = 1.0 / 3600 / run["q_nom"]
    k_true = 1.0 / 3600 / clean["q_nom"]
    nx = n_rc + 2
    s, b = soc0, 0.0
    P = [[0.0] * nx for _ in range(nx)]
    for i, p in enumerate([0.3 ** 2] + [0.02 ** 2] * n_rc + [0.03 ** 2]):
        P[i][i] = p
    Q = [q_soc] + [1e-6] * n_rc + [q_bias]
    rows = np.empty((len(V), 7))
    drift, corr = 0.0, 0.0

    for t in range(len(V)):
        model, table = schedule[t]
        n = len(table) - 1
        r0 = model["r0"]
        a = [math.exp(-1.0 / model[tk]) for tk in taus]
        rr = [model[rk] for rk in rs]
        i_true = I[t] - b
        if t > 0:
            s -= k * i_true
            drift += -k * i_true + k_true * Ic[t]
            vrc = [a[m] * vrc[m] + rr[m] * (1 - a[m]) * i_true for m in range(n_rc)]
            vrc_true = [a[m] * vrc_true[m] + rr[m] * (1 - a[m]) * Ic[t] for m in range(n_rc)]
            F = [[0.0] * nx for _ in range(nx)]
            F[0][0], F[0][nx - 1], F[nx - 1][nx - 1] = 1.0, k, 1.0
            for m in range(n_rc):
                F[1 + m][1 + m], F[1 + m][nx - 1] = a[m], -rr[m] * (1 - a[m])
            FP = [[sum(F[i][m] * P[m][j] for m in range(nx)) for j in range(nx)] for i in range(nx)]
            P = [[sum(FP[i][m] * F[j][m] for m in range(nx)) + (Q[i] if i == j else 0.0) for j in range(nx)] for i in range(nx)]

        x = s * n
        j = min(max(int(math.floor(x)), 0), n - 1)
        slope = (table[j + 1] - table[j]) * n
        v_pred = table[j] + slope * (x - j) / n - sum(vrc) - r0 * i_true
        # the same circuit at the true SoC and clean current
        xt = soc_true[t] * n
        jt = min(max(int(math.floor(xt)), 0), n - 1)
        slope_t = (table[jt + 1] - table[jt]) * n
        v_true = table[jt] + slope_t * (xt - jt) / n - sum(vrc_true) - r0 * Ic[t]

        H = [slope] + [-1.0] * n_rc + [r0]
        PH = [sum(P[i][m] * H[m] for m in range(nx)) for i in range(nx)]
        S = sum(H[m] * PH[m] for m in range(nx)) + r_v
        K = [ph / S for ph in PH]
        innov = V[t] - v_pred
        s += K[0] * innov
        corr += K[0] * innov
        vrc = [vrc[m] + K[1 + m] * innov for m in range(n_rc)]
        b += K[nx - 1] * innov
        P = [[P[i][j] - K[i] * PH[j] for j in range(nx)] for i in range(nx)]
        rows[t] = [s, drift, corr, b, innov, V[t] - v_true, slope_t]
    return pd.DataFrame(rows, columns=["est", "drift", "vcorr", "bias", "innov", "resid", "ocv_slope"])


def true_errors(clean):
    """The current offset, gain and capacity factor corrupt_inputs gave this file (same draws)."""
    rng = data.test_rng(clean)
    bias = rng.uniform(-0.02, 0.02) * clean["q_nom"]
    gain = rng.uniform(0.99, 1.01)
    rng.normal(0, 0.002, len(clean["V"]))
    rng.uniform(-2, 2)
    return bias, gain, rng.uniform(0.95, 1.05)


# ---------------------------------------------------------------- run

hg2 = data.hg2_drive_runs()
pana = data.pana_drive_runs()
CELLS = [
    ("HG2", hg2, data.is_test, data.hg2_ocv_tables(), {"q_soc": 1e-10, "q_bias": 0.0, "r_v": 1.0}, 1, ecm.fit_ecm,
     "results/09_evaluate/results.csv", "ekf_tsched"),
    ("Panasonic", pana, data.pana_is_test, {25: data.pana_ocv_table()[1]},
     json.loads(Path("results/01c_ekf_2rc/panasonic_noise.json").read_text()), 2, ecm.fit_ecm2,
     "results/13_panasonic_evaluate/results.csv", "ekf_2rc"),
]
csv_path = OUT / "per_run.csv"
rows = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
done = {(r["cell"], r["n_files"], r["seed"], r["test_file"]) for r in rows}

for cell, runs, is_test, ocv_tables, noise, n_rc, fit, score_path, method in CELLS:
    pool = [r for r in runs if not is_test(r)]
    test = [r for r in runs if is_test(r) and r["profile"] == "US06"]
    scores = pd.read_csv(score_path)
    scores = scores[(scores.condition == "corrupted") & (scores.method == method) & (scores.soc0_offset == 0)]
    for n_files in [2, 4, 8]:
        for seed in range(5):
            files = [pool[i] for i in np.random.default_rng([seed, n_files]).choice(len(pool), n_files, replace=False)]
            circuit_at = train.hg2_circuits(files, fit)
            for clean in test:
                if (cell, n_files, seed, clean["name"]) in done:
                    continue
                run = data.corrupt_inputs(clean, data.test_rng(clean))
                start = int(np.argmax(clean["soc"] <= 0.8))
                soc0 = float(clean["soc"][start])
                tr = traced_ekf(run, clean, start, soc0, circuit_at, ocv_tables, n_rc=n_rc, **noise)
                err = tr.est.to_numpy() - clean["soc"][start:]
                s = slice(SETTLE, None)
                I_c = clean["I"][start:][s]
                # least squares: residual = c + d * I over the scored part
                d, c = np.polyfit(I_c, tr.resid.to_numpy()[s], 1)
                bias_true, gain, qf = true_errors(clean)
                scored = scores[(scores.n_files == n_files) & (scores.seed == seed) & (scores.name == clean["name"])]
                rows.append({
                    "cell": cell, "method": method, "n_files": n_files, "seed": seed, "test_file": clean["name"],
                    "ambient_c": clean["ambient_c"], "minutes": len(err) / 60,
                    "rmse_settled": float(np.sqrt(np.mean(err[s] ** 2))) * 100,
                    "rmse_settled_09_13": float(scored.rmse_settled.iloc[0]) * 100 if len(scored) else np.nan,
                    "mean_err": float(np.mean(err[s])) * 100,
                    "end_err": float(err[-1]) * 100,
                    "end_drift": float(tr.drift.iloc[-1]) * 100,
                    "end_corr": float(tr.vcorr.iloc[-1]) * 100,
                    "bias_est_ma": float(tr.bias.iloc[-1]) * 1000,
                    "bias_true_ma": bias_true * 1000,
                    "gain_true": gain, "capacity_factor": qf,
                    "mean_innov_mv": float(tr.innov.to_numpy()[s].mean()) * 1000,
                    "resid_mean_mv": float(tr.resid.to_numpy()[s].mean()) * 1000,
                    "resid_rmse_mv": float(np.sqrt(np.mean(tr.resid.to_numpy()[s] ** 2))) * 1000,
                    "resid_per_amp_mohm": d * 1000, "resid_at_zero_a_mv": c * 1000,
                    "mean_current_a": float(I_c.mean()),
                    # SoC error the residual would cause if the filter trusted voltage fully
                    "resid_as_soc": float(np.mean(tr.resid.to_numpy()[s] / np.maximum(tr.ocv_slope.to_numpy()[s], 0.05))) * 100,
                    "corr_err_vs_resid_soc": float(np.corrcoef(err[s], tr.resid.to_numpy()[s] / np.maximum(tr.ocv_slope.to_numpy()[s], 0.05))[0, 1]),
                })
                pd.DataFrame(rows).to_csv(csv_path, index=False)
            print(f"{cell} n{n_files} seed {seed} done")
table = pd.DataFrame(rows)

# ---------------------------------------------------------------- summaries

print("\nTraced filter against the scored one (should match to rounding):",
      round(float((table.rmse_settled - table.rmse_settled_09_13).abs().max()), 4))
table = table.assign(group=np.where(table.ambient_c < 0, "cold US06", "other US06"))
cols = ["rmse_settled", "mean_err", "end_err", "end_drift", "end_corr", "bias_est_ma", "bias_true_ma",
        "resid_mean_mv", "resid_per_amp_mohm", "resid_at_zero_a_mv", "resid_as_soc", "corr_err_vs_resid_soc"]
for cell in ["HG2", "Panasonic"]:
    t = table[table.cell == cell]
    print(f"\n== {cell} ({t.method.iloc[0]}); errors in SoC points, signed = estimate minus truth")
    print(t.groupby(["group", "n_files"])[cols].mean().round(2).T.to_string())
    cold = t[t.group == "cold US06"]
    print("Cold US06, per file and draw:")
    print(cold[["n_files", "seed", "test_file"] + cols].round(2).to_string(index=False))
