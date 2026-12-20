"""SoC error metrics, shared by the baselines and the learned models."""
import numpy as np


def soc_metrics(est, ref, settle_s=1200):
    """RMSE, RMSE and max error after the first 20 minutes, max error, and convergence time.

    Convergence time is the first second after which the error stays under 2%; NaN if it
    never does. With a wrong starting SoC the plain max error is just the starting
    offset, so max_err_settled is the one that shows occasional large misses.
    """
    err = np.abs(est - ref)
    above = np.where(err >= 0.02)[0]
    if len(above) == 0:
        conv = 0.0
    elif above[-1] == len(err) - 1:
        conv = np.nan
    else:
        conv = float(above[-1] + 1)
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "rmse_settled": float(np.sqrt(np.mean(err[settle_s:] ** 2))) if len(err) > settle_s else np.nan,
        "max_err": float(err.max()),
        "max_err_settled": float(err[settle_s:].max()) if len(err) > settle_s else np.nan,
        "conv_time_s": conv,
    }
