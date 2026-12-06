"""
generate_parameters_v3.py
=========================
Fits the v3 (event-based, activity-template) simulator to the 12 Edwards et al. (2015) profiles
and writes dhw_parameters_v3.json, used by simulation_v3.py.

Usage
-----
    python generate_parameters_v3.py --data "<folder with the 12 House*.txt files>"
The folder is searched recursively (the unzipped Carleton archive works as is).
Each file: 105,120 rows = 365 days x 288 five-minute readings, litres, from Jan 1.
Fitting is deterministic (seed fixed for the subsample of stored event shapes).
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

import simulation_v3 as sim

CATEGORIES = {14: "average", 38: "average", 73: "average",
              5: "median", 49: "median", 69: "median",
              35: "profligate", 52: "profligate", 59: "profligate",
              11: "sparing", 16: "sparing", 43: "sparing"}


def find_house_files(data_dir):
    files = {}
    for f in glob.glob(os.path.join(data_dir, "**", "House*.txt"), recursive=True):
        files[int(os.path.basename(f)[5:-4])] = f
    missing = set(CATEGORIES) - set(files)
    if missing:
        raise FileNotFoundError(f"missing house files: {sorted(missing)}")
    return files


def load_house(path):
    v = np.loadtxt(path, dtype=float)
    if v.size % sim.SLOTS:
        raise ValueError(f"{path}: {v.size} rows is not a whole number of days")
    return v.reshape(-1, sim.SLOTS)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="dhw_parameters_v3.json")
    ap.add_argument("--diag", default="strata_diagnostics_v3.csv")
    ap.add_argument("--no-season", action="store_true", help="fit without the seasonal factor")
    a = ap.parse_args()

    files = find_house_files(a.data)
    fits, diag = {}, []
    for h in sorted(CATEGORIES):
        daily = load_house(files[h])
        idx = np.arange(daily.shape[0])
        P = sim.fit_house(daily, idx, use_season=not a.no_season, seed=h)
        fits[h] = P
        for c, cl in P["classes"].items():
            for k, st in enumerate(cl["strata"]):
                diag.append(dict(house=h, category=CATEGORIES[h], day_class=c, stratum="ABCD"[k],
                                 lo=st["lo"], hi=st["hi"], n_days_used=st["n_days_used"],
                                 p_use=st["p_use"], n_shapes=len(st.get("shapes", [])),
                                 copula_rho=st.get("copula_rho")))
        amp = np.exp(np.hypot(*P["season"])) if P["season"] else 1.0
        print(f"House {h:>2} ({CATEGORIES[h]:<10}) fitted; seasonal peak factor {amp:.2f}")
    with open(a.out, "w") as f:
        json.dump(sim.to_json(fits, CATEGORIES), f)
    d = pd.DataFrame(diag)
    d.to_csv(a.diag, index=False)
    print(f"\nWrote {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB) and {a.diag}")
    print(f"Strata with < 30 days of use: {(d.n_days_used < 30).sum()} / {len(d)}")


if __name__ == "__main__":
    main()
