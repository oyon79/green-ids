"""Shared energy measurement used by EVERY experiment (proposal section 7.1).

Two functions:
  measure_inference(predict_fn, X)  -> J per 1,000 flows, ms per flow, g CO2 (mean/std over repeats)
  measure_training(fit_fn)          -> total J, seconds, g CO2 for one training run (mean/std)

Why the loop? One prediction pass over a few thousand flows takes milliseconds, far below what
CodeCarbon can resolve. So we call predict again and again for at least `min_seconds`,
read the total energy, then divide by the number of flows predicted.
"""
import time
import numpy as np
from codecarbon import OfflineEmissionsTracker
from src.config import COUNTRY_ISO, N_REPEATS

KWH_TO_JOULE = 3.6e6


def _tracker():
    # Offline tracker: no internet needed. BGD applies Bangladesh's grid carbon intensity.
    return OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO,
        measure_power_secs=1,      # sample power every second
        save_to_file=False,        # we write our own results CSV
        log_level="error",
        tracking_mode="process",   # count only this Python process, not background programs
    )


def _read(tracker):
    """Stop the tracker and return (joules, grams of CO2)."""
    tracker.stop()
    data = tracker.final_emissions_data
    return data.energy_consumed * KWH_TO_JOULE, data.emissions * 1000.0  # emissions are kg


def _mean_std(values):
    return float(np.mean(values)), float(np.std(values, ddof=1)) if len(values) > 1 else 0.0


def measure_inference(predict_fn, X, n_repeats=N_REPEATS, min_seconds=3.0):
    """Measure inference cost.

    predict_fn : function taking X and returning predictions (e.g. model.predict)
    X          : the flows to predict (the SAME array for every model being compared)
    min_seconds: each repeat loops predict_fn until at least this much time has passed
    """
    predict_fn(X)                                  # warm-up (not measured)
    n_flows = len(X)
    j_per_1000, ms_per_flow, g_co2_per_1000 = [], [], []
    for _ in range(n_repeats):
        tracker = _tracker()
        loops = 0
        tracker.start()
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < min_seconds:
            predict_fn(X)
            loops += 1
        elapsed = time.perf_counter() - t0
        joules, grams = _read(tracker)
        flows = loops * n_flows
        j_per_1000.append(joules / flows * 1000)
        g_co2_per_1000.append(grams / flows * 1000)
        ms_per_flow.append(elapsed / flows * 1000)
    out = {}
    for name, vals in [("energy_j_per_1000", j_per_1000),
                       ("latency_ms_per_flow", ms_per_flow),
                       ("co2_g_per_1000", g_co2_per_1000)]:
        out[name], out[name + "_std"] = _mean_std(vals)
    out["n_repeats"] = n_repeats
    return out


def measure_training(fit_fn, n_repeats=N_REPEATS):
    """Measure training cost. fit_fn must build and train a NEW model each call."""
    joules_l, secs_l, grams_l = [], [], []
    for _ in range(n_repeats):
        tracker = _tracker()
        tracker.start()
        t0 = time.perf_counter()
        fit_fn()
        secs = time.perf_counter() - t0
        joules, grams = _read(tracker)
        joules_l.append(joules); secs_l.append(secs); grams_l.append(grams)
    out = {}
    for name, vals in [("train_energy_j", joules_l), ("train_seconds", secs_l),
                       ("train_co2_g", grams_l)]:
        out[name], out[name + "_std"] = _mean_std(vals)
    out["n_repeats"] = n_repeats
    return out
