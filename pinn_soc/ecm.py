"""OCV lookup, the 1-RC and 2-RC equivalent circuit models, coulomb counting and the EKF baselines.

Estimates are 1 Hz arrays where est[0] is the starting SoC and each later step uses
that second's current, matching how run["soc"] is defined.
"""
import math

import numpy as np
from scipy.optimize import nnls
from scipy.signal import lfilter


def ocv(soc, run):
    return np.interp(soc, run["ocv_soc"], run["ocv_v"])


def rc_current(I, tau, dt=1.0):
    """Current through the RC branch's resistor (V_RC / R1), starting from rest."""
    a = math.exp(-dt / tau)
    return lfilter([1 - a], [1, -a], I)


def fit_ecm(runs):
    """Least-squares R0, R1 and tau of a 1-RC model, using each run's reference SoC and OCV table.

    For a fixed tau the model is linear in R0 and R1, so it's a grid over tau with a
    non-negative linear solve at each point.
    """
    best = None
    y = np.concatenate([ocv(r["soc"], r) - r["V"] for r in runs])
    for tau in np.logspace(0, 3.3, 50):
        A = np.vstack([np.c_[r["I"], rc_current(r["I"], tau)] for r in runs])
        coef = nnls(A, y)[0]
        rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
        if best is None or rmse < best["fit_rmse_v"]:
            best = {"r0": float(coef[0]), "r1": float(coef[1]), "tau": float(tau), "fit_rmse_v": rmse}
    return best


def fit_ecm2(runs):
    """Least-squares R0, R1, tau, R2 and tau2 of a 2-RC model: a fast branch (tau 1 to 60 s,
    charge transfer) and a slow one (60 to 3000 s, diffusion). Linear in the resistances for
    fixed time constants, so a grid over both with a non-negative solve at each point.

    The slow branch is capped at 3000 s on purpose, and the fit lands on that cap. Fit error
    keeps falling slowly past it, by at most 3 mV out to tau = 1e6 s, which is no longer an RC
    branch but an integrator of charge removed: it soaks up OCV-table mismatch and makes SoC
    hard to tell apart from the slow RC voltage inside the filter (profiled December 19)."""
    y = np.concatenate([ocv(r["soc"], r) - r["V"] for r in runs])
    i0 = np.concatenate([r["I"] for r in runs])
    fast, slow = np.logspace(0, 1.78, 15), np.logspace(1.78, 3.48, 15)
    branch = {tau: np.concatenate([rc_current(r["I"], tau) for r in runs]) for tau in np.r_[fast, slow]}
    best = None
    for tau1 in fast:
        for tau2 in slow:
            A = np.c_[i0, branch[tau1], branch[tau2]]
            coef = nnls(A, y)[0]
            rmse = float(np.sqrt(np.mean((A @ coef - y) ** 2)))
            if best is None or rmse < best["fit_rmse_v"]:
                best = {"r0": float(coef[0]), "r1": float(coef[1]), "tau": float(tau1),
                        "r2": float(coef[2]), "tau2": float(tau2), "fit_rmse_v": rmse}
    return best


def ecm_at(models, ambient_c):
    """Circuit parameters at a temperature, from fits at other temperatures if it has none.

    log R0, log R1 and log tau are linear in 1/T (Arrhenius) between the two nearest fitted
    temperatures. This is how the held-out temperature gets a circuit model.
    """
    if ambient_c in models:
        return models[ambient_c]
    lo, hi = sorted(models, key=lambda c: abs(c - ambient_c))[:2]
    inv = lambda c: 1 / (c + 273.15)
    f = (inv(ambient_c) - inv(lo)) / (inv(hi) - inv(lo))
    return {k: float(np.exp(np.log(models[lo][k]) + f * (np.log(models[hi][k]) - np.log(models[lo][k]))))
            for k in ["r0", "r1", "tau", "r2", "tau2", "fit_rmse_v"] if k in models[lo]}


def ecm_nearest(fits, ambient_c, ea=30e3):
    """Circuit parameters at a temperature for a simulated cell, from fits of its other runs.

    Each run of a simulated cell is at a different random temperature, and a single run
    doesn't pin down R1 and tau separately, so fitting a line through them extrapolates
    wildly. Instead take the run nearest in temperature and scale its resistances with a
    fixed 30 kJ/mol activation energy. fits is a list of (ambient_c, params).
    """
    c, m = min(fits, key=lambda f: abs(f[0] - ambient_c))
    scale = math.exp(ea / 8.314 * (1 / (ambient_c + 273.15) - 1 / (c + 273.15)))
    return {"r0": m["r0"] * scale, "r1": m["r1"] * scale, "tau": m["tau"]} | (
        {"r2": m["r2"] * scale, "tau2": m["tau2"]} if "r2" in m else {}) | (
        {"fit_rmse_v": m["fit_rmse_v"]} if "fit_rmse_v" in m else {})


def ecm_voltage_rmse(run, model):
    """How well a fitted circuit model explains a run's voltage, given the true SoC."""
    v = ocv(run["soc"], run) - model["r0"] * run["I"] - model["r1"] * rc_current(run["I"], model["tau"])
    return float(np.sqrt(np.mean((v - run["V"]) ** 2)))


def coulomb_count(run, soc0):
    k = 1.0 / 3600 / run["q_nom"]
    return soc0 - np.r_[0.0, np.cumsum(run["I"][1:])] * k


def temperature_schedule(T, circuit_at, ocv_tables):
    """Per-second (circuit, OCV table) from the measured temperature in 1 °C steps, the way a
    BMS uses look-up tables. ocv_tables maps a temperature to a 101-point table; between two
    tables it interpolates linearly, outside them it takes the nearest."""
    temps = sorted(ocv_tables)
    cache, out = {}, []
    for c in np.round(T).astype(int).tolist():
        if c not in cache:
            x = min(max(c, temps[0]), temps[-1])
            hi = next(t for t in temps if t >= x)
            lo = max(t for t in temps if t <= x)
            f = 0.0 if hi == lo else (x - lo) / (hi - lo)
            table = (1 - f) * np.asarray(ocv_tables[lo]) + f * np.asarray(ocv_tables[hi])
            cache[c] = (circuit_at(c), [float(v) for v in table])
        out.append(cache[c])
    return out


def run_ekf(run, soc0, model, q_soc, q_bias, r_v, schedule=None, v1_0=0.0, r_v_scaled=False):
    """EKF on a 1-RC model with three states: SoC, RC voltage and current-sensor bias.

    The bias state lets it correct a current offset the way the learned model is meant
    to, which makes it a fair baseline on corrupted data. Written with plain floats
    because it runs one step at a time. With a schedule (from temperature_schedule, one
    entry per second of run) the circuit and OCV table follow the measured temperature;
    otherwise they're fixed at model and run["ocv_v"]. v1_0 starts the RC voltage somewhere
    other than rest. With r_v_scaled, r_v multiplies each circuit's own squared fit error, so
    the filter trusts voltage less where the circuit model is worse (the cold).
    """
    V, I = run["V"], run["I"]
    table = [float(v) for v in run["ocv_v"]]  # uniform grid on [0, 1]
    n = len(table) - 1
    r0, r1 = model["r0"], model["r1"]
    a = math.exp(-1.0 / model["tau"])
    k = 1.0 / 3600 / run["q_nom"]

    s, v1, b = soc0, v1_0, 0.0
    rv = r_v * model["fit_rmse_v"] ** 2 if r_v_scaled else r_v
    P = [[0.3 ** 2, 0.0, 0.0], [0.0, 0.02 ** 2, 0.0], [0.0, 0.0, 0.03 ** 2]]
    Q = (q_soc, 1e-6, q_bias)
    F = [[1.0, 0.0, k], [0.0, a, -r1 * (1 - a)], [0.0, 0.0, 1.0]]
    est = np.empty(len(V))

    for t in range(len(V)):
        if schedule is not None:
            model, table = schedule[t]
            r0, r1 = model["r0"], model["r1"]
            a = math.exp(-1.0 / model["tau"])
            F = [[1.0, 0.0, k], [0.0, a, -r1 * (1 - a)], [0.0, 0.0, 1.0]]
            if r_v_scaled:
                rv = r_v * model["fit_rmse_v"] ** 2
        i_true = I[t] - b
        if t > 0:
            s -= k * i_true
            v1 = a * v1 + r1 * (1 - a) * i_true
            FP = [[sum(F[i][m] * P[m][j] for m in range(3)) for j in range(3)] for i in range(3)]
            P = [[sum(FP[i][m] * F[j][m] for m in range(3)) + (Q[i] if i == j else 0.0) for j in range(3)] for i in range(3)]

        # linear interpolation on the OCV table, extrapolating past the ends
        x = s * n
        j = min(max(int(math.floor(x)), 0), n - 1)
        slope = (table[j + 1] - table[j]) * n
        v_pred = table[j] + slope * (x - j) / n - v1 - r0 * i_true

        H = (slope, -1.0, r0)
        PH = [P[i][0] * H[0] + P[i][1] * H[1] + P[i][2] * H[2] for i in range(3)]
        S = H[0] * PH[0] + H[1] * PH[1] + H[2] * PH[2] + rv
        K = [ph / S for ph in PH]
        innov = V[t] - v_pred
        s += K[0] * innov
        v1 += K[1] * innov
        b += K[2] * innov
        P = [[P[i][j] - K[i] * PH[j] for j in range(3)] for i in range(3)]
        est[t] = s
    return est


def run_ekf_v2(run, start, soc0, circuit_at, ocv_tables, q_soc, q_bias, r_v):
    """The stronger EKF baseline, added after outside review. Circuit, OCV table and
    measurement noise follow the measured cell temperature each second (circuit_at should be
    keyed by cell temperature, see train.cell_temp_circuits); the RC voltage starts from the
    current history before `start` instead of from rest; r_v scales each circuit's fit error."""
    schedule = temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
    m0 = schedule[0][0]
    v1_0 = float(m0["r1"] * rc_current(run["I"][:start], m0["tau"])[-1]) if start > 0 else 0.0
    tail = {"V": run["V"][start:], "I": run["I"][start:], "q_nom": run["q_nom"], "ocv_v": run["ocv_v"]}
    return run_ekf(tail, soc0, m0, q_soc, q_bias, r_v, schedule=schedule, v1_0=v1_0, r_v_scaled=True)


def run_ekf_2rc(run, start, soc0, circuit_at, ocv_tables, q_soc, q_bias, r_v):
    """EKF on a 2-RC model with four states: SoC, fast and slow RC voltages, and current-sensor
    bias. Added after the literature review (December 19): a reviewer would expect a 2-RC filter
    as the model-based baseline. Built like ekf_tsched (circuit and OCV table follow the measured
    temperature each second, circuits keyed by chamber temperature), with both RC voltages
    started from the current history before `start` rather than from rest."""
    V, I = run["V"][start:], run["I"][start:]
    schedule = temperature_schedule(run["T"][start:], circuit_at, ocv_tables)
    m0 = schedule[0][0]
    hist = run["I"][:start]
    v1 = float(m0["r1"] * rc_current(hist, m0["tau"])[-1]) if start > 0 else 0.0
    v2 = float(m0["r2"] * rc_current(hist, m0["tau2"])[-1]) if start > 0 else 0.0
    k = 1.0 / 3600 / run["q_nom"]
    s, b = soc0, 0.0
    P = [[0.3 ** 2, 0, 0, 0], [0, 0.02 ** 2, 0, 0], [0, 0, 0.02 ** 2, 0], [0, 0, 0, 0.03 ** 2]]
    Q = (q_soc, 1e-6, 1e-6, q_bias)
    est = np.empty(len(V))

    for t in range(len(V)):
        model, table = schedule[t]
        n = len(table) - 1
        r0, r1, r2 = model["r0"], model["r1"], model["r2"]
        a1, a2 = math.exp(-1.0 / model["tau"]), math.exp(-1.0 / model["tau2"])
        i_true = I[t] - b
        if t > 0:
            s -= k * i_true
            v1 = a1 * v1 + r1 * (1 - a1) * i_true
            v2 = a2 * v2 + r2 * (1 - a2) * i_true
            F = [[1.0, 0.0, 0.0, k], [0.0, a1, 0.0, -r1 * (1 - a1)], [0.0, 0.0, a2, -r2 * (1 - a2)], [0.0, 0.0, 0.0, 1.0]]
            FP = [[sum(F[i][m] * P[m][j] for m in range(4)) for j in range(4)] for i in range(4)]
            P = [[sum(FP[i][m] * F[j][m] for m in range(4)) + (Q[i] if i == j else 0.0) for j in range(4)] for i in range(4)]

        x = s * n
        j = min(max(int(math.floor(x)), 0), n - 1)
        slope = (table[j + 1] - table[j]) * n
        v_pred = table[j] + slope * (x - j) / n - v1 - v2 - r0 * i_true

        H = (slope, -1.0, -1.0, r0)
        PH = [sum(P[i][m] * H[m] for m in range(4)) for i in range(4)]
        S = sum(H[m] * PH[m] for m in range(4)) + r_v
        K = [ph / S for ph in PH]
        innov = V[t] - v_pred
        s += K[0] * innov
        v1 += K[1] * innov
        v2 += K[2] * innov
        b += K[3] * innov
        P = [[P[i][j] - K[i] * PH[j] for j in range(4)] for i in range(4)]
        est[t] = s
    return est
