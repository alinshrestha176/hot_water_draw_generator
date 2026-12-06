"""
simulation.py
=============
Probabilistic domestic hot water (DHW) draw simulator for the 12
Edwards et al. (2015) household archetypes. Needs only numpy and pandas,
plus the parameter file dhw_parameters.json (built by generate_parameters.py).

Output resolution: litres per 15-minute interval, 96 intervals per day.

Houses and categories
---------------------
    average    : 14, 38, 73
    median     : 5, 49, 69
    profligate : 35, 52, 59
    sparing    : 11, 16, 43

Day-classes
-----------
Each house has 7 parameter sets, one per day-class (day index mod 7 of the
source year). The weekly structure is real, but which class is Monday is not
recoverable from the source data. The names Monday..Sunday used for output
files are nominal labels for classes 1..7, kept for compatibility with the
first installment. Do not re-align them to a calendar.

Quick use from Python
---------------------
    import simulation as sim
    P = sim.load_parameters()                    # dhw_parameters.json next to this file
    rng = np.random.default_rng(42)
    day  = sim.simulate_day(P, house=52, day_class=1, rng=rng)   # (96,) litres
    week = sim.simulate_week(P, house=52, seed=42)               # DataFrame, 672 rows
    year = sim.simulate_year(P, house=52, seed=42)               # DataFrame, 365*96 rows

Command line
------------
    python simulation.py --mode week --out sim_output --seed 42
        -> sim_output/House52/Monday.csv ... Sunday.csv (one folder per house),
           same columns as the first installment: Time, Simulated volume, Day
    python simulation.py --mode year --out sim_output --seed 42
        -> sim_output/House52_year.csv (Day_of_year, Day, Time, Simulated volume)
    --houses 5 52 16   restricts to some houses (default: all 12)

Algorithm (per house, day-class, and stratum A-D)
-------------------------------------------------
    with probability p_use:
        (log F, log V) ~ N(log_mean, log_cov)       # bivariate lognormal
        n = max(1, round(V / F))                    # number of 5-min draws
        counts ~ Multinomial(n, time_weights)       # spread over 96 intervals
        volume[k] += counts[k] * F
    otherwise the stratum contributes nothing that day.
The day's profile is the sum of the four strata.
sampling="truncnormal" reproduces the original method (normal on the raw
scale, negative draws rejected) for comparison only; it biases volumes upward.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

HOUSES = [5, 11, 14, 16, 35, 38, 43, 49, 52, 59, 69, 73]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]          # nominal labels, classes 1-7
TIME = np.arange(0.25, 24.01, 0.25)                   # interval end, hours (0.25 ... 24.0)
DEFAULT_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "dhw_parameters.json")


# ---------------------------------------------------------------- parameters
def load_parameters(path=DEFAULT_PARAMS):
    with open(path) as f:
        P = json.load(f)
    # convert lists to arrays once
    for h in P["houses"].values():
        for dc in h["day_classes"].values():
            for s in dc["strata"]:
                s["time_weights"] = np.asarray(s["time_weights"], dtype=float)
                for k in ("log_mean", "log_cov", "mean", "cov"):
                    if s.get(k) is not None:
                        s[k] = np.asarray(s[k], dtype=float)
    return P


def _strata(P, house, day_class):
    """day_class is 1..7 (Day column convention)."""
    if not 1 <= day_class <= 7:
        raise ValueError("day_class must be 1..7")
    return P["houses"][str(house)]["day_classes"][str(day_class - 1)]["strata"]


# ---------------------------------------------------------------- sampling
def _draw_FV(s, rng, sampling):
    """One (F, V) draw for a stratum on a usage day."""
    if sampling == "lognormal":
        mu, cov = s["log_mean"], s["log_cov"]
        z = mu if cov is None else rng.multivariate_normal(mu, cov)
        return float(np.exp(z[0])), float(np.exp(z[1]))
    if sampling == "truncnormal":
        mu, cov = s["mean"], s["cov"]
        if cov is None:
            return float(mu[0]), float(mu[1])
        for _ in range(10000):
            z = rng.multivariate_normal(mu, cov)
            if z[0] > 0 and z[1] > 0:
                return float(z[0]), float(z[1])
        return float(mu[0]), float(mu[1])
    raise ValueError("sampling must be 'lognormal' or 'truncnormal'")


def simulate_day(P, house, day_class, rng=None, sampling="lognormal"):
    """Simulate one day. Returns a (96,) array of litres per 15-min interval."""
    rng = np.random.default_rng() if rng is None else rng
    vol = np.zeros(96)
    for s in _strata(P, house, day_class):
        if s["n_days_used"] == 0 or rng.random() >= s["p_use"]:
            continue
        F, V = _draw_FV(s, rng, sampling)
        n = max(1, int(round(V / F)))
        vol += rng.multinomial(n, s["time_weights"]) * F
    return vol


# ---------------------------------------------------------------- batches
def simulate_week(P, house, seed=None, sampling="lognormal"):
    """Seven days, classes 1..7. Columns: Time, Simulated volume, Day."""
    rng = np.random.default_rng(seed)
    frames = [pd.DataFrame({"Time": TIME,
                            "Simulated volume": simulate_day(P, house, d, rng, sampling),
                            "Day": float(d)})
              for d in range(1, 8)]
    return pd.concat(frames, ignore_index=True)


def simulate_year(P, house, n_days=365, start_class=1, seed=None, sampling="lognormal"):
    """n_days consecutive days cycling through classes from start_class.
    Columns: Day_of_year, Day, Time, Simulated volume."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_days, 96))
    classes = [(start_class - 1 + i) % 7 + 1 for i in range(n_days)]
    for i, d in enumerate(classes):
        out[i] = simulate_day(P, house, d, rng, sampling)
    return pd.DataFrame({
        "Day_of_year": np.repeat(np.arange(1, n_days + 1), 96),
        "Day": np.repeat(classes, 96),
        "Time": np.tile(TIME, n_days),
        "Simulated volume": out.ravel(),
    })


# ---------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Simulate DHW profiles for the 12 archetype houses.")
    ap.add_argument("--mode", choices=["week", "year"], default="week")
    ap.add_argument("--houses", type=int, nargs="*", default=HOUSES)
    ap.add_argument("--out", default="sim_output")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed; house h uses seed + h so houses are independent")
    ap.add_argument("--days", type=int, default=365, help="year mode: number of days")
    ap.add_argument("--params", default=DEFAULT_PARAMS)
    ap.add_argument("--sampling", choices=["lognormal", "truncnormal"], default="lognormal")
    a = ap.parse_args()

    P = load_parameters(a.params)
    os.makedirs(a.out, exist_ok=True)
    for h in a.houses:
        if h not in HOUSES:
            raise SystemExit(f"unknown house {h}; choose from {HOUSES}")
        seed = None if a.seed is None else a.seed + h
        if a.mode == "week":
            wk = simulate_week(P, h, seed, a.sampling)
            d = os.path.join(a.out, f"House{h}")
            os.makedirs(d, exist_ok=True)
            for k, name in enumerate(DAY_NAMES, start=1):
                wk[wk.Day == k].to_csv(os.path.join(d, f"{name}.csv"), index=False)
        else:
            yr = simulate_year(P, h, a.days, seed=seed, sampling=a.sampling)
            yr.to_csv(os.path.join(a.out, f"House{h}_year.csv"), index=False)
        print(f"House {h}: done")


if __name__ == "__main__":
    main()
