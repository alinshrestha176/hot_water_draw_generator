"""
generate_parameters.py
======================
Builds the probabilistic parameter file used by simulation.py.

Source data
-----------
Edwards, Beausoleil-Morrison & Laperriere (2015), Solar Energy 111, 43-52.
Twelve representative DHW draw profiles (4 consumption levels x 3 temporal
patterns). One text file per house: 105,120 rows = 365 days x 288 five-minute
readings, litres per 5 min, starting January 1. The raw Carleton text files
are used directly (not the Excel workbooks), so no timestamp parsing happens.

Model (per house h, per day-class c = day_index mod 7)
------------------------------------------------------
1. Pool every positive 5-min reading on days of class c. Split the positive
   range into 4 volume strata A-D with Dalenius-Hodges cumulative sqrt(f)
   boundaries.
2. For stratum x:
   - time_weights[k] = share of stratum-x readings falling in 15-min slot k
     (96 slots, sums to 1).
   - For each day: V = total litres in stratum x, F = mean litres per
     5-min reading in stratum x (only days with at least one reading).
   - p_use = (days with a stratum-x reading) / (days of class c).
   - Fit a bivariate normal to (log F, log V)  -> log_mean, log_cov
     (the lognormal model used by default), and also to (F, V) on the
     original scale -> mean, cov (kept only to reproduce the original
     truncated-normal method for comparison in the paper).

Output
------
dhw_parameters.json   parameters for all 12 houses x 7 day-classes
strata_diagnostics.csv  boundaries and sample sizes, one row per stratum

Usage
-----
    python generate_parameters.py --data "<folder with the 12 House*.txt files>"
The folder is searched recursively, so the unzipped archive root works.
"""

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HOUSES = {  # house number -> consumption category (Edwards et al. Table 3)
    14: "average", 38: "average", 73: "average",
    5: "median", 49: "median", 69: "median",
    35: "profligate", 52: "profligate", 59: "profligate",
    11: "sparing", 16: "sparing", 43: "sparing",
}
N_STRATA = 4
N_BINS = 30            # histogram bins for cum-sqrt-f
SLOTS_PER_DAY = 288    # 5-min readings
SLOTS_15 = 96          # 15-min intervals
STRATUM_LABELS = "ABCD"


# ---------------------------------------------------------------- data
def load_house(path):
    """Return a (365, 288) array of litres per 5-min interval."""
    v = np.loadtxt(path, dtype=float)
    if v.size % SLOTS_PER_DAY:
        raise ValueError(f"{path}: {v.size} rows is not a whole number of days")
    return v.reshape(-1, SLOTS_PER_DAY)


def find_house_files(data_dir):
    files = {}
    for f in glob.glob(os.path.join(data_dir, "**", "House*.txt"), recursive=True):
        h = int(os.path.basename(f)[5:-4])
        files[h] = f
    missing = set(HOUSES) - set(files)
    if missing:
        raise FileNotFoundError(f"missing house files: {sorted(missing)}")
    return files


# ---------------------------------------------------------------- strata
def cum_sqrt_f_boundaries(values, n_strata=N_STRATA, n_bins=N_BINS):
    """Dalenius-Hodges cum-sqrt(f) cut points on positive readings.

    Returns n_strata-1 increasing cut points. Stratum 1 is (0, b1],
    stratum k is (b_{k-1}, b_k], last stratum is (b_{n-1}, max].
    """
    values = np.asarray(values, dtype=float)
    vmax = values.max()
    edges = np.linspace(0.0, vmax, n_bins + 1)
    freq, _ = np.histogram(values, bins=edges)
    csf = np.cumsum(np.sqrt(freq))
    targets = csf[-1] * np.arange(1, n_strata) / n_strata
    idx = np.minimum(np.searchsorted(csf, targets), n_bins - 1)
    b = edges[1:][idx].astype(float)
    for i in range(1, len(b)):          # keep strictly increasing
        if b[i] <= b[i - 1]:
            b[i] = b[i - 1] + 1e-6
    return b.tolist()


def stratum_masks(day_matrix, bounds):
    """Boolean masks (days x 288) for each stratum."""
    edges = [0.0] + list(bounds) + [np.inf]
    return [(day_matrix > edges[k]) & (day_matrix <= edges[k + 1])
            for k in range(N_STRATA)]


# ---------------------------------------------------------------- fitting
def fit_stratum(days, mask):
    """Fit one stratum. days, mask: (n_days, 288)."""
    n_days = days.shape[0]
    counts = mask.sum(axis=1)                        # readings per day
    totals = np.where(mask, days, 0.0).sum(axis=1)   # litres per day
    used = counts > 0
    n_used = int(used.sum())

    # time weights over 96 fifteen-minute slots
    per_slot = mask.reshape(n_days, SLOTS_15, 3).sum(axis=(0, 2)).astype(float)
    tw = per_slot / per_slot.sum() if per_slot.sum() > 0 else np.zeros(SLOTS_15)

    out = dict(
        p_use=n_used / n_days,
        time_weights=tw.tolist(),
        n_days=n_days,
        n_days_used=n_used,
        n_readings=int(counts.sum()),
    )
    if n_used == 0:
        out.update(log_mean=None, log_cov=None, mean=None, cov=None)
        return out

    F = totals[used] / counts[used]   # mean litres per 5-min reading
    V = totals[used]                  # daily litres in this stratum
    X_log = np.column_stack([np.log(F), np.log(V)])
    X_lin = np.column_stack([F, V])
    out["log_mean"] = X_log.mean(axis=0).tolist()
    out["mean"] = X_lin.mean(axis=0).tolist()
    if n_used >= 2:
        out["log_cov"] = np.cov(X_log, rowvar=False).tolist()
        out["cov"] = np.cov(X_lin, rowvar=False).tolist()
    else:                             # one day: simulator uses the point itself
        out["log_cov"] = None
        out["cov"] = None
    return out


def fit_house(daily):
    """daily: (365, 288). Returns {day_class: {...}} and diagnostic rows."""
    day_idx = np.arange(daily.shape[0])
    classes, diag = {}, []
    for c in range(7):
        days = daily[day_idx % 7 == c]
        pos = days[days > 0]
        bounds = cum_sqrt_f_boundaries(pos)
        strata = []
        edges = [0.0] + bounds + [float(pos.max())]
        for k, m in enumerate(stratum_masks(days, bounds)):
            s = fit_stratum(days, m)
            s.update(label=STRATUM_LABELS[k], lo=edges[k], hi=edges[k + 1])
            strata.append(s)
            singular = (s["log_cov"] is None or
                        np.linalg.eigvalsh(np.array(s["log_cov"])).min() <= 1e-10)
            diag.append(dict(day_class=c, stratum=STRATUM_LABELS[k],
                             lo=edges[k], hi=edges[k + 1],
                             n_days=s["n_days"], n_days_used=s["n_days_used"],
                             n_readings=s["n_readings"], p_use=s["p_use"],
                             log_cov_singular=singular))
        classes[str(c)] = dict(n_days=int(days.shape[0]), boundaries=bounds,
                               strata=strata)
    return classes, diag


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder containing House*.txt")
    ap.add_argument("--out", default="dhw_parameters.json")
    ap.add_argument("--diag", default="strata_diagnostics.csv")
    args = ap.parse_args()

    files = find_house_files(args.data)
    params = dict(
        meta=dict(
            source="Edwards, Beausoleil-Morrison & Laperriere (2015), Solar Energy 111:43-52",
            units="litres",
            stratification="Dalenius-Hodges cumulative sqrt(f), 4 strata, 30 bins",
            day_class="day_index mod 7 (day_index 0 = first row of the file, Jan 1); "
                      "calendar weekday of each class is not recoverable",
            fit_variables="(F, V): F = mean litres per 5-min reading, V = daily litres in stratum",
            default_sampling="lognormal: (log F, log V) ~ bivariate normal",
            time_resolution_minutes=15,
        ),
        houses={},
    )
    diag_rows = []
    for h in sorted(HOUSES):
        daily = load_house(files[h])
        classes, diag = fit_house(daily)
        params["houses"][str(h)] = dict(category=HOUSES[h], day_classes=classes)
        for r in diag:
            r.update(house=h, category=HOUSES[h])
        diag_rows += diag
        print(f"House {h:>2} ({HOUSES[h]:<10}) fitted: 7 day-classes x {N_STRATA} strata")

    with open(args.out, "w") as f:
        json.dump(params, f)
    cols = ["house", "category", "day_class", "stratum", "lo", "hi", "n_days",
            "n_days_used", "n_readings", "p_use", "log_cov_singular"]
    diag_df = pd.DataFrame(diag_rows)[cols]
    diag_df.to_csv(args.diag, index=False)

    print(f"\nWrote {args.out} and {args.diag}")
    print(f"Strata with < 30 days of use: {(diag_df.n_days_used < 30).sum()} / {len(diag_df)}")
    print(f"Strata with singular log-covariance: {diag_df.log_cov_singular.sum()} / {len(diag_df)}")


if __name__ == "__main__":
    main()
