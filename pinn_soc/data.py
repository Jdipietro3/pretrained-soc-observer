"""Loading the LG HG2 dataset, and sensor corruption shared by sim and real runs.

A run is a dict: 1 Hz arrays t, V, I (positive = discharge), T, soc, plus q_nom,
an OCV table (ocv_soc, ocv_v), name, ambient_c and profile.
"""
import json
import os
import zlib
from pathlib import Path

import numpy as np
import scipy.io as sio

HG2_DIR = Path("data/hg2")
CACHE_DIR = Path("data/hg2_1hz")  # delete this folder after changing the loader

# 25 °C C/20 discharge capacity (549_C20DisCh_25degC). SoC is measured against it at
# every temperature; code-plan.md explains why.
Q_REF_AH = 2.781

TEMPS = {"n20degC": -20, "n10degC": -10, "0degC": 0, "10degC": 10, "25degC": 25, "40degC": 40}
PROFILES = ["UDDS", "HWFET", "LA92", "US06"] + [f"Mixed{i}" for i in range(1, 9)]
# 25 °C HWFET is 10 minutes at zero current; 40 °C Mixed4-8 ran with the cell at 23 °C
EXCLUDE = [("25degC", "HWFET")] + [("40degC", f"Mixed{i}") for i in range(4, 9)]

# Held out for testing. Fixed before any results.
TEST_AMBIENT_C = 0
TEST_PROFILE = "US06"


def read_mat(path):
    """One HG2 test as raw arrays, NaN rows dropped and current flipped so discharge is positive."""
    m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)["meas"]
    raw = {
        "t": np.asarray(m.Time, float),
        "V": np.asarray(m.Voltage, float),
        "I": -np.asarray(m.Current, float),
        "Ah": np.asarray(m.Ah, float),
        "T": np.asarray(m.Battery_Temp_degC, float),
    }
    ok = np.all([~np.isnan(v) for v in raw.values()], axis=0)
    return {k: v[ok] for k, v in raw.items()}


def longest_piece(raw):
    """Keep the longest stretch with no time reversal and no gap over 5 s.

    The 10 °C LA92 file starts with two aborted starts logged over each other, and the
    -10 °C Mixed4 file is missing 7 minutes. Ah stays right because it's the cycler's count.
    """
    dt = np.diff(raw["t"])
    cuts = np.r_[0, np.where((dt < 0) | (dt > 5))[0] + 1, len(raw["t"])]
    i = np.argmax(np.diff(cuts))
    return {k: v[cuts[i]:cuts[i + 1]] for k, v in raw.items()}


def to_1hz(raw):
    """Average V, I, T into 1 s bins (no aliasing of current spikes) and read Ah at each bin's end."""
    t = raw["t"] - raw["t"][0]
    n = int(t[-1])
    bins = t.astype(int)
    keep = bins < n
    counts = np.bincount(bins[keep], minlength=n)
    has = counts > 0
    centres = np.arange(n) + 0.5
    out = {"t": np.arange(1, n + 1, dtype=float)}
    for k in ["V", "I", "T"]:
        mean = np.bincount(bins[keep], weights=raw[k][keep], minlength=n)[has] / counts[has]
        out[k] = np.interp(centres, centres[has], mean)  # fills the odd empty bin
    out["Ah"] = np.interp(out["t"], t, raw["Ah"])
    return out


def hg2_ocv_table(temp, base=None):
    """101-point OCV curve from a temperature's C/20 test, the mean of its discharge and charge branches.

    The cycler counts about 7% more charge in than out at 25 °C (a few mA of offset over
    38 hours), so the charge branch is stretched to end at full. Below the lowest SoC the
    discharge reached, the base curve (25 °C) is used, shifted to meet it.
    """
    return ocv_from_c20(read_mat(next((HG2_DIR / temp).glob("*C20DisCh*.mat"))), Q_REF_AH, base)


def ocv_from_c20(raw, q_ref, base=None):
    """The OCV table from one C/20 discharge-then-charge test; see hg2_ocv_table."""
    i_end = np.argmin(raw["Ah"])
    idx = np.arange(len(raw["t"]))
    dis = (idx <= i_end) & (raw["I"] > 0.1)
    chg = (idx > i_end) & (raw["I"] < -0.1)

    soc_dis = 1 + raw["Ah"][dis] / q_ref
    soc_low = soc_dis.min()
    ah_chg = raw["Ah"][chg]
    soc_chg = soc_low + (1 - soc_low) * (ah_chg - ah_chg[0]) / (ah_chg[-1] - ah_chg[0])

    grid = np.linspace(0, 1, 101)
    v = 0.5 * (np.interp(grid, soc_dis[::-1], raw["V"][dis][::-1]) + np.interp(grid, soc_chg, raw["V"][chg]))
    if base is not None and soc_low > 0:
        below = grid < soc_low
        first = np.argmax(~below)
        v[below] = base[below] + v[first] - base[first]
    return grid, v


def hg2_drive_runs():
    """Every usable HG2 drive-cycle file as a 1 Hz run (64 of them), cached in data/hg2_1hz."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _, base = hg2_ocv_table("25degC")
    runs = []
    for temp, ambient in TEMPS.items():
        ocv_soc, ocv_v = hg2_ocv_table(temp, base)
        for profile in PROFILES:
            files = list((HG2_DIR / temp).glob(f"*_{profile}_*.mat"))
            if (temp, profile) in EXCLUDE or not files:  # Mixed3 is missing at 0 and 10 °C
                continue
            cache = CACHE_DIR / f"{temp}_{profile}.npz"
            if cache.exists():
                d = dict(np.load(cache))
            else:
                d = to_1hz(longest_piece(read_mat(files[0])))
                np.savez(cache, **d)
            runs.append({
                "name": f"{temp}_{profile}",
                "t": d["t"], "V": d["V"], "I": d["I"], "T": d["T"],
                "soc": 1 + d["Ah"] / Q_REF_AH,  # every file starts from a full charge
                "q_nom": Q_REF_AH,
                "q_usable": -d["Ah"][-1],  # for converting errors to per-temperature capacity units
                "ocv_soc": ocv_soc, "ocv_v": ocv_v,
                "ambient_c": ambient, "profile": profile,
            })
    return runs


def hg2_ocv_tables():
    """Every temperature's OCV table, keyed by ambient °C, for a temperature-scheduled EKF."""
    _, base = hg2_ocv_table("25degC")
    return {ambient: hg2_ocv_table(temp, base)[1] for temp, ambient in TEMPS.items()}


def hg2_recharge_runs(drive_tail_s=3600, next_head_s=3600):
    """Real drive, recharge, drive sequences from HG2's test files.

    Each test drive file is followed on the cycler by a charge file (1C to 4.2 V, then a
    constant-voltage taper, then rest) and then the next drive file. Charging always happens
    at 25 °C, so in the cold sessions the cell warms up to charge and cools down again.
    A run here is the last hour of a test drive, the whole charge, and the first hour of the
    next drive file. The charge's amp-hours are rescaled by under 1% so it ends at exactly
    100%, where the next file starts. Only cycles followed by a charge and another drive
    file are used. The run's OCV table and ambient temperature are the drive's.
    """
    _, base = hg2_ocv_table("25degC")
    out = []
    for temp, ambient in TEMPS.items():
        files = sorted((HG2_DIR / temp).glob("*.mat"))  # names start with the cycler's start time
        ocv_soc, ocv_v = hg2_ocv_table(temp, base)
        for i, f in enumerate(files[:-2]):
            profile = next((p for p in PROFILES if f"_{p}_" in f.name), None)
            run_name = f"{temp}_{profile}"
            nxt = next((p for p in PROFILES if f"_{p}_" in files[i + 2].name), None)
            if (profile is None or "Charge" not in files[i + 1].name or nxt is None
                    or (temp, profile) in EXCLUDE or (temp, nxt) in EXCLUDE
                    or not is_test({"ambient_c": ambient, "profile": profile})):
                continue
            a, b = (to_1hz(longest_piece(read_mat(x))) for x in (files[i], files[i + 2]))
            # charge files are logged about once a minute; the current is constant and then a
            # smooth taper, so linear interpolation to 1 Hz is fine
            raw = read_mat(files[i + 1])
            grid = np.arange(raw["t"][0] + 1, raw["t"][-1] + 1)
            c = {k: np.interp(grid, raw["t"], raw[k]) for k in ["V", "I", "T"]}
            charged = np.cumsum(-c["I"]) / 3600  # some charge files log no Ah, so integrate
            if len(charged) == 0 or charged[-1] < 0.5:
                continue
            soc_a = 1 + a["Ah"] / Q_REF_AH
            soc_c = soc_a[-1] + charged * (1 - soc_a[-1]) / charged[-1]
            soc_b = 1 + b["Ah"] / Q_REF_AH
            a_s = slice(max(len(soc_a) - drive_tail_s, 0), None)
            b_s = slice(0, next_head_s)
            parts = [(a, a_s, soc_a), (c, slice(None), soc_c), (b, b_s, soc_b)]
            run = {k: np.concatenate([p[k][s] for p, s, _ in parts]) for k in ["V", "I", "T"]}
            run["soc"] = np.concatenate([soc[s] for _, s, soc in parts])
            run["t"] = np.arange(1, len(run["soc"]) + 1, dtype=float)
            run["phase"] = np.concatenate([np.full(len(soc[s]), ph) for (_, s, soc), ph in zip(parts, [0, 1, 2])])
            out.append({**run, "name": f"{run_name}_recharge_{nxt}", "q_nom": Q_REF_AH, "q_usable": Q_REF_AH,
                        "ocv_soc": ocv_soc, "ocv_v": ocv_v, "ambient_c": ambient, "profile": profile})
    return out


def is_test(run):
    return run["ambient_c"] == TEST_AMBIENT_C or run["profile"] == TEST_PROFILE


SIM_ARRAYS = ["t", "V", "I", "T", "soc"]


def save_sim_cell(path, cell, runs, failures):
    """One simulated cell's runs in one file. Written to a temporary name and then renamed,
    so a shutdown mid-write never leaves a half-written file behind."""
    arrays = {f"{j}_{k}": r[k].astype(np.float32) for j, r in enumerate(runs) for k in SIM_ARRAYS}
    if runs:
        arrays["ocv_soc"], arrays["ocv_v"] = runs[0]["ocv_soc"], runs[0]["ocv_v"]
    meta = {"cell": cell, "failures": failures,
            "runs": [{k: r[k] for k in ["name", "q_nom", "ambient_c", "profile", "cell_id", "chemistry"] if k in r}
                     for r in runs]}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, meta=json.dumps(meta), **arrays)
    os.replace(tmp, path)


def load_sim_cells(folder):
    """All simulated runs in a folder, plus the cell parameters and failures for each cell."""
    runs, cells = [], []
    for path in sorted(Path(folder).glob("cell_*.npz")):
        if path.name.endswith(".tmp.npz"):
            continue
        d = np.load(path)
        meta = json.loads(str(d["meta"]))
        cells.append({**meta["cell"], "n_runs": len(meta["runs"]), "failures": meta["failures"]})
        for j, info in enumerate(meta["runs"]):
            runs.append({**info, **{k: d[f"{j}_{k}"].astype(float) for k in SIM_ARRAYS},
                         "ocv_soc": d["ocv_soc"], "ocv_v": d["ocv_v"]})
    return runs, cells


def is_sim_test(run):
    """Every tenth simulated cell is held out, so no cell is in both train and test."""
    return run["cell_id"] % 10 == 0


def corrupt_inputs(run, rng, scale=1.0):
    """Production-BMS sensor errors on the inputs only; the SoC labels stay clean.

    Each error is fixed for the whole run. q_nom gets a ±5% capacity error, the same
    range the simulator uses. scale multiplies every error size (the 1 mV voltage rounding
    stays); it draws the same random numbers at any scale, so a file's errors keep their
    direction and only grow or shrink.
    """
    out = dict(run)
    bias = rng.uniform(-0.02 * scale, 0.02 * scale) * run["q_nom"]  # up to 20 mA per Ah
    out["I"] = rng.uniform(1 - 0.01 * scale, 1 + 0.01 * scale) * run["I"] + bias
    out["V"] = np.round((run["V"] + rng.normal(0, 0.002 * scale, len(run["V"]))) / 0.001) * 0.001
    out["T"] = run["T"] + rng.uniform(-2 * scale, 2 * scale)
    out["q_nom"] = run["q_nom"] * rng.uniform(1 - 0.05 * scale, 1 + 0.05 * scale)
    return out


def test_rng(run):
    """Seeded by the run's name, so a test run gets the same corruption every time."""
    return np.random.default_rng(zlib.crc32(run["name"].encode()))


# ---------------------------------------------------------------- Panasonic 18650PF (second cell)

PANA_DIR = Path("data/panasonic")
PANA_CACHE_DIR = Path("data/panasonic_1hz")  # delete this folder after changing the loader
PANA_C20 = PANA_DIR / "25degC/C20 OCV and 1C discharge tests_start_of_tests/05-08-17_13.26 C20 OCV Test_C20_25dC.mat"
# 25 °C C/20 discharge capacity to 2.5 V (May 2017, after the 25 and 10 °C drive tests).
# The cell lost about 0.5 Ah at 1C over the whole campaign; SoC stays measured against this.
PANA_Q_REF_AH = 2.997
# The long files ran in July, near the end. 1C capacity fell from 2.78 Ah (March, mean of two
# discharges) to 2.39 Ah (late July), a factor of 0.862, so their sensitivity labels use
# 2.997 × 0.862 = 2.58 Ah. Estimators are still told 2.997 Ah, like a BMS with a stale capacity.
PANA_Q_AGED_AH = 2.58
PANA_TEMPS = {"-20degC": -20, "-10degC": -10, "0degC": 0, "10degC": 10, "25degC": 25}
PANA_PROFILES = ["Cycle_1", "Cycle_2", "Cycle_3", "Cycle_4", "US06", "HWFET", "UDDS", "LA92", "NN",
                 "HWFTa", "HWFTb"]  # 25 °C has two full HWFET runs


def pana_ocv_table():
    """The only OCV test in the dataset is at 25 °C, so every temperature uses it."""
    return ocv_from_c20(read_mat(PANA_C20), PANA_Q_REF_AH)


def pana_drive_runs():
    """Every single-profile Panasonic drive file as a 1 Hz run (46 of them), cached.

    Files that combine several profiles repeat the single-profile ones and are skipped. Some
    single-profile files were split from long logs and still hold the charge before the drive
    at a slower logging rate; the longest stretch without a gap is the drive itself, which
    starts full with the Ah counter at zero. Cold tests stop at 80, 70 and 60% depth of
    discharge (0, -10, -20 °C), and there is no regen below 10 °C.
    """
    PANA_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    ocv_soc, ocv_v = pana_ocv_table()
    runs = []
    for folder, ambient in PANA_TEMPS.items():
        for path in sorted((PANA_DIR / folder).glob("Drive*/*_Pan18650PF.mat")):
            descriptor = path.name.split(" ", 1)[1].removesuffix("_Pan18650PF.mat")
            profile = descriptor.split("_", 1)[1]
            if profile not in PANA_PROFILES:
                continue
            name = f"{descriptor.split('_', 1)[0]}_{profile}"
            cache = PANA_CACHE_DIR / f"{name}.npz"
            if cache.exists():
                d = dict(np.load(cache))
            else:
                d = to_1hz(longest_piece(read_mat(path)))
                np.savez(cache, **d)
            runs.append({
                "name": name, "t": d["t"], "V": d["V"], "I": d["I"], "T": d["T"],
                "soc": 1 + d["Ah"] / PANA_Q_REF_AH, "q_nom": PANA_Q_REF_AH, "q_usable": PANA_Q_REF_AH,
                "ocv_soc": ocv_soc, "ocv_v": ocv_v, "ambient_c": ambient, "profile": profile,
            })
    return runs


def pana_is_test(run):
    """Held out, fixed before any results: all of 0 °C plus US06 at the other temperatures."""
    return run["ambient_c"] == 0 or run["profile"] == "US06"


def pana_long_runs():
    """The two contiguous files of Cycles 1 to 4 with 1 to 3 hour pauses and the charges between
    them (23 and 27 hours), with the chamber drifting up from -20 or 10 °C.

    The cycler resets its Ah counter at each charge and each drive, so SoC is rebuilt piece by
    piece: a discharge piece starts at 100% (every charge ends full) and a charge piece is
    scaled to end at exactly 100%, as for the HG2 recharge runs. Logged at 0.1 s while
    driving and about once a minute when charging; averaged to 1 Hz, gaps interpolated. The
    -20 °C file logged nothing during its 1, 2 and 3 hour pauses. Interpolating there would
    invent current (the last sample before each pause reads about 73 mA, which over hours is
    0.1 Ah that never flowed; the Ah counter doesn't move), so inside any gap over 10 minutes
    the current is set to zero and "observed" is False, and those seconds aren't scored.
    """
    ocv_soc, ocv_v = pana_ocv_table()
    out = []
    for folder, ambient in [("-20degC Trise with pause", -20), ("10degC Trise with pause", 10)]:
        raw = read_mat(next((PANA_DIR / folder).glob("*.mat")))
        cuts = np.r_[0, np.where(np.abs(np.diff(raw["Ah"])) > 0.05)[0] + 1, len(raw["t"])]
        labels = {}
        for key, q in [("soc", PANA_Q_REF_AH), ("soc_aged", PANA_Q_AGED_AH)]:
            soc = np.empty(len(raw["t"]))
            level = 1.0
            for a, b in zip(cuts[:-1], cuts[1:]):
                ah = raw["Ah"][a:b] - raw["Ah"][a]
                if ah[-1] > 0.05:  # a charge
                    soc[a:b] = level + ah * (1 - level) / ah[-1]
                    level = 1.0
                else:
                    soc[a:b] = 1.0 + raw["Ah"][a:b] / q if a > 0 else level + ah / q
                    level = soc[b - 1]
            labels[key] = to_1hz({**raw, "Ah": soc})["Ah"]  # same averaging as Ah
        d = to_1hz(raw)
        t_raw = raw["t"] - raw["t"][0]
        j = np.clip(np.searchsorted(t_raw, d["t"]), 1, len(t_raw) - 1)
        observed = (t_raw[j] - t_raw[j - 1]) <= 600  # the logged gap this second falls in
        d["I"] = np.where(observed, d["I"], 0.0)
        out.append({"name": f"{folder.split()[0]}_long", "t": d["t"], "V": d["V"], "I": d["I"], "T": d["T"],
                    "soc": labels["soc"], "soc_aged": labels["soc_aged"], "q_nom": PANA_Q_REF_AH, "q_usable": PANA_Q_REF_AH,
                    "ocv_soc": ocv_soc, "ocv_v": ocv_v, "ambient_c": ambient, "profile": "long",
                    "observed": observed})
    return out
