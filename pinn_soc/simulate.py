"""PyBaMM drive-cycle simulations of randomized cells around Chen2020 (LG M50, NMC811/graphite-SiOx),
and, for the multi-chemistry backbone (02f), around five other published parameter sets.

One cell is one randomized parameter set (a plain dict, so it can be saved and sent to
worker processes). Each run is a 1 Hz run dict in the same format as data.hg2_drive_runs().
This is the only module that imports PyBaMM.
"""
import os

os.environ.setdefault("PYBAMM_DISABLE_TELEMETRY", "true")  # PyBaMM ships PostHog telemetry

from pathlib import Path

import numpy as np
import pybamm

EPA_DIR = Path("data/drive_cycles")
# US06 is held out on HG2, so the simulator never sees it
DRIVE_CYCLES = ["udds", "hwfet", "la92"]
V_MIN, V_MAX = 2.8, 4.2  # HG2's limits, which also define 0 and 100% SoC
V_EVENT_MAX = 4.4  # stop a run only if regen drives the voltage well past 4.2 V
R_GAS = 8.314
F = 96485.33212


# Published parameter sets for 02f's multi-chemistry cells: PyBaMM name -> chemistry, 0% and 100%
# SoC voltages (each set's own cut-offs; Chen2020 keeps HG2's 2.8 V), and anything the set lacks
# for the lumped thermal model (Prada2013 has no cell geometry, so an A123 26650's is used; any
# other missing current-collector or thermal property comes from Chen2020).
CHEMISTRIES = {
    "Chen2020": ("NMC811", 2.8, 4.2, {}),
    "Mohtat2020": ("NMC532", 2.8, 4.2, {}),
    "Ecker2015": ("NMC (Kokam)", 2.5, 4.2, {}),
    "NCA_Kim2011": ("NCA", 2.7, 4.2, {}),
    "Marquis2019": ("LCO", 3.105, 4.1, {}),
    "Prada2013": ("LFP", 2.0, 3.6, {"Cell volume [m3]": 3.45e-5, "Cell cooling surface area [m2]": 6.4e-3}),
}


def arrhenius(ea, T):
    return np.exp(ea / R_GAS * (1 / 298.15 - 1 / T))


def random_cell(rng, cell_id):
    """Draw one cell's parameters. Ranges are wide on purpose: this is domain randomization."""
    log_u = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    return {
        "cell_id": cell_id,
        "capacity_scale": rng.uniform(0.9, 1.1),
        "contact_ohm_ah": rng.uniform(0.0, 0.02),  # contact resistance times capacity
        # Chen2020 is a thick-electrode energy cell with 1.5x HG2's resistance, so the
        # transport and kinetics multipliers are centred above 1 (pilot comparison, 02)
        "diff_mult_n": log_u(1, 10), "diff_mult_p": log_u(1, 10),
        "diff_ea_n": rng.uniform(20e3, 50e3), "diff_ea_p": rng.uniform(20e3, 50e3),
        "j0_mult_n": log_u(1, 10), "j0_mult_p": log_u(1, 10),
        # Chen2020's kinetics already have an activation energy; this shifts it
        "j0_dea_n": rng.uniform(0, 30e3), "j0_dea_p": rng.uniform(0, 30e3),
        "elyte_mult": log_u(1, 3), "elyte_ea": rng.uniform(15e3, 35e3),
        # OCPs are evaluated at a*sto + b: a small stretch and shift of each curve
        "ocp_a_n": rng.uniform(0.97, 1.03), "ocp_b_n": rng.uniform(-0.015, 0.015),
        "ocp_a_p": rng.uniform(0.97, 1.03), "ocp_b_p": rng.uniform(-0.015, 0.015),
        # negative-electrode hysteresis; a fifth of cells get none
        "hyst_v": 0.0 if rng.uniform() < 0.2 else rng.uniform(0.0, 0.02),
        "hyst_gamma": log_u(10, 100),
        "heat_transfer": log_u(30, 150),  # W/m2/K; HG2 warmed only 1.5 to 4 °C in its chamber
    }


def random_cell_chem(rng, cell_id, chemistry):
    """A cell around another published set. Same draws as random_cell, but the transport and
    kinetics multipliers are centred on 1: the Chen2020 shift came from comparing it with HG2."""
    cell = random_cell(rng, cell_id)
    log_u = lambda lo, hi: float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
    for k in ["diff_mult_n", "diff_mult_p", "j0_mult_n", "j0_mult_p"]:
        cell[k] = log_u(1 / 3, 3)
    cell["elyte_mult"] = log_u(1 / 2, 2)
    return {**cell, "chemistry": chemistry}


def cell_parameters(cell):
    """PyBaMM parameter values, OCV table and capacity for a cell, before any run settings."""
    chem = cell.get("chemistry", "Chen2020")  # cells from before 02f are all Chen2020
    _, v_min, v_max, extra = CHEMISTRIES[chem]
    pv = pybamm.ParameterValues(chem)
    pv.update(extra)
    if chem != "Chen2020":  # current collectors and thermal properties a set may lack come from Chen2020
        chen = pybamm.ParameterValues("Chen2020")
        pv.update({k: chen[k] for k in chen.keys() if k not in pv.keys()})
    base = lambda f, *args: f(*args) if callable(f) else f  # some sets give constants
    u_n0, u_p0 = pv["Negative electrode OCP [V]"], pv["Positive electrode OCP [V]"]
    u_n = lambda sto: u_n0(cell["ocp_a_n"] * sto + cell["ocp_b_n"])
    u_p = lambda sto: u_p0(cell["ocp_a_p"] * sto + cell["ocp_b_p"])

    d_n, d_p = pv["Negative particle diffusivity [m2.s-1]"], pv["Positive particle diffusivity [m2.s-1]"]
    j0_n = pv["Negative electrode exchange-current density [A.m-2]"]
    j0_p = pv["Positive electrode exchange-current density [A.m-2]"]
    kappa, d_e = pv["Electrolyte conductivity [S.m-1]"], pv["Electrolyte diffusivity [m2.s-1]"]
    h = cell["hyst_v"]
    pv.update({
        "Lower voltage cut-off [V]": v_min,
        "Upper voltage cut-off [V]": v_max,
        # PyBaMM's SoC window comes from these, not the cut-offs; Chen2020 has 2.5 V for 0%
        "Open-circuit voltage at 0% SOC [V]": v_min,
        "Open-circuit voltage at 100% SOC [V]": v_max,
        "Electrode width [m]": pv["Electrode width [m]"] * cell["capacity_scale"],
        "Negative electrode OCP [V]": u_n,
        "Positive electrode OCP [V]": u_p,
        "Negative particle diffusivity [m2.s-1]":
            lambda sto, T: base(d_n, sto, T) * cell["diff_mult_n"] * arrhenius(cell["diff_ea_n"], T),
        "Positive particle diffusivity [m2.s-1]":
            lambda sto, T: base(d_p, sto, T) * cell["diff_mult_p"] * arrhenius(cell["diff_ea_p"], T),
        "Negative electrode exchange-current density [A.m-2]":
            lambda c_e, c_s, c_max, T: j0_n(c_e, c_s, c_max, T) * cell["j0_mult_n"] * arrhenius(cell["j0_dea_n"], T),
        "Positive electrode exchange-current density [A.m-2]":
            lambda c_e, c_s, c_max, T: j0_p(c_e, c_s, c_max, T) * cell["j0_mult_p"] * arrhenius(cell["j0_dea_p"], T),
        "Electrolyte conductivity [S.m-1]":
            lambda c_e, T: base(kappa, c_e, T) * cell["elyte_mult"] * arrhenius(cell["elyte_ea"], T),
        "Electrolyte diffusivity [m2.s-1]":
            lambda c_e, T: base(d_e, c_e, T) * cell["elyte_mult"] * arrhenius(cell["elyte_ea"], T),
        "Total heat transfer coefficient [W.m-2.K-1]": cell["heat_transfer"],
        "Negative electrode lithiation OCP [V]": lambda sto: u_n(sto) - h / 2,
        "Negative electrode delithiation OCP [V]": lambda sto: u_n(sto) + h / 2,
        "Negative particle lithiation hysteresis decay rate": cell["hyst_gamma"],
        "Negative particle delithiation hysteresis decay rate": cell["hyst_gamma"],
        "Initial hysteresis state in negative electrode": 0.0,
    })

    # 0% and 100% SoC are where the (mean) OCV crosses 2.8 V and 4.2 V
    x0, x100, y100, y0 = pybamm.lithium_ion.get_min_max_stoichiometries(pv)
    area = pv["Electrode height [m]"] * pv["Electrode width [m]"]
    q_neg = (F * pv["Negative electrode active material volume fraction"] * pv["Negative electrode thickness [m]"]
             * area * pv["Maximum concentration in negative electrode [mol.m-3]"] / 3600)
    capacity = float(q_neg * (x100 - x0))
    pv.update({"Contact resistance [Ohm]": cell["contact_ohm_ah"] / capacity})

    soc = np.linspace(0, 1, 101)
    ocv = u_p(y0 - soc * (y0 - y100)) - u_n(x0 + soc * (x100 - x0))
    stoich = {"x0": x0, "x100": x100, "y0": y0, "y100": y100}
    return pv, soc, np.asarray(ocv, float), capacity, stoich


def current_limits(ambient_c):
    """Peak discharge and regen C-rates, roughly HG2's limits at each temperature."""
    if ambient_c <= -15:
        return 3.0, 0.5
    if ambient_c <= -5:
        return 5.0, 1.0
    if ambient_c <= 5:
        return 6.0, 1.0
    return 6.0, 2.0


def load_profile(rng, ambient_c, soc0, charge=False, seconds=3600):
    """A random C-rate profile at 1 Hz (positive = discharge), built from EPA drive cycles,
    pulse trains and rests. Drive cycles go through a simple compact-EV power model and are
    time-warped; driving is scaled to a random peak C-rate within the limits.

    With charge=True, plug-in charging stops are mixed in: constant current for 5 to 30
    minutes, stopped early so coulomb-counted SoC stays under 95%.
    """
    max_dis, max_regen = current_limits(ambient_c)
    peak = rng.uniform(1.0, max_dis)
    regen = rng.uniform(0.25, max_regen)
    kinds, probs = ["drive", "pulses", "rest"], [0.6, 0.25, 0.15]
    if charge:
        kinds, probs = kinds + ["charge"], [0.45, 0.2, 0.15, 0.2]
    pieces, soc = [], soc0
    while sum(len(p) for p in pieces) < seconds:
        kind = rng.choice(kinds, p=probs)
        if kind == "drive":
            trace = np.loadtxt(EPA_DIR / f"{rng.choice(DRIVE_CYCLES)}.txt", skiprows=2)
            warp = rng.uniform(0.7, 1.3)
            t = np.arange(0, trace[-1, 0] / warp)
            v = np.interp(t * warp, trace[:, 0], trace[:, 1]) * 0.44704  # mph to m/s
            a = np.gradient(v)
            power = (1500 * a + 1500 * 9.81 * 0.01 + 0.5 * 1.2 * 0.6 * v ** 2) * v  # mass, rolling, drag
            power = np.where(power < 0, 0.6 * power, power)  # only part of braking is recovered
            piece = np.clip(power / power.max() * peak, -regen, peak)
        elif kind == "pulses":
            segment = []
            while len(segment) < rng.uniform(120, 600):
                level = 0.0 if rng.uniform() < 0.3 else rng.uniform(-1, 1)
                segment += [level] * int(rng.uniform(5, 60))
            piece = np.clip(np.array(segment) * peak, -regen, peak)
        elif kind == "charge":
            rate = rng.uniform(0.1, 0.3) if ambient_c <= -5 else rng.uniform(0.2, 1.0)
            room = max(0.95 - soc, 0.0) * 3600 / rate  # no room when already above 95%
            piece = -rate * np.ones(int(min(rng.uniform(300, 1800), room)))
        else:
            piece = np.zeros(int(rng.uniform(30, 600)))
        soc -= piece.sum() / 3600
        pieces.append(piece)
    return np.concatenate(pieces)[:seconds]


def simulate_run(pv, capacity, crate, ambient_c, soc0, hyst0, stoich):
    """One run of SPMe with a lumped thermal model. Returns 1 Hz arrays, or raises on solver failure.

    A run stops early at the 0% voltage (2.8 V for Chen2020), or if regen pushes it 0.2 V past 100%.
    """
    pv = pv.copy()
    t = np.arange(len(crate), dtype=float)
    pv.update({
        "Ambient temperature [K]": ambient_c + 273.15,
        "Initial temperature [K]": ambient_c + 273.15,
        "Upper voltage cut-off [V]": pv["Open-circuit voltage at 100% SOC [V]"] + (V_EVENT_MAX - V_MAX),
        "Initial concentration in negative electrode [mol.m-3]":
            (stoich["x0"] + soc0 * (stoich["x100"] - stoich["x0"])) * pv["Maximum concentration in negative electrode [mol.m-3]"],
        "Initial concentration in positive electrode [mol.m-3]":
            (stoich["y0"] - soc0 * (stoich["y0"] - stoich["y100"])) * pv["Maximum concentration in positive electrode [mol.m-3]"],
        "Initial hysteresis state in negative electrode": hyst0,
        "Current function [A]": pybamm.Interpolant(t, crate * capacity, pybamm.t),
    })
    model = pybamm.lithium_ion.SPMe({
        "thermal": "lumped",
        "heat of mixing": "false",
        "contact resistance": "true",
        "open-circuit potential": ("one-state hysteresis", "single"),
    })
    sim = pybamm.Simulation(model, parameter_values=pv, solver=pybamm.IDAKLUSolver())
    sol = sim.solve([0, t[-1]], t_interp=t)
    n = len(sol.t)
    # sample at the end of each second, like the HG2 bins
    return {
        "t": sol.t[1:n],
        "V": sol["Voltage [V]"].entries[1:n],
        "I": sol["Current [A]"].entries[1:n],
        "T": sol["Volume-averaged cell temperature [K]"].entries[1:n] - 273.15,
        "soc": soc0 - sol["Discharge capacity [A.h]"].entries[1:n] / capacity,
    }


def simulate_cell(cell, n_runs, rng, charge=False):
    """All runs for one cell. Failed or too-short runs are recorded, not hidden."""
    pv, ocv_soc, ocv_v, capacity, stoich = cell_parameters(cell)
    runs, failures = [], []
    for j in range(n_runs):
        ambient = float(rng.uniform(-20, 45))
        soc0 = float(rng.uniform(0.3, 1.0))
        crate = load_profile(rng, ambient, soc0, charge)
        try:
            out = simulate_run(pv, capacity, crate, ambient, soc0, float(rng.uniform(-1, 1)), stoich)
        except Exception as e:  # solver failures cluster in the cold, high-rate corner
            failures.append({"run": j, "ambient_c": ambient, "peak_c": float(crate.max()), "reason": type(e).__name__})
            continue
        if len(out["t"]) < 1200:
            failures.append({"run": j, "ambient_c": ambient, "peak_c": float(crate.max()), "reason": "short"})
            continue
        runs.append({
            **out, "name": f"cell{cell['cell_id']:05d}_run{j}", "q_nom": capacity,
            "ocv_soc": ocv_soc, "ocv_v": ocv_v, "ambient_c": ambient, "profile": "sim",
            "cell_id": cell["cell_id"], "chemistry": CHEMISTRIES[cell.get("chemistry", "Chen2020")][0],
        })
    return runs, failures
