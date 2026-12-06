"""Sensitivity of v3 hold-out performance to the number of volume strata L (Paper A, Table 3).
Usage: python strata_sensitivity.py --data <Edwards folder> --out <results folder>"""
import sys, os
import numpy as np
import pandas as pd

import _paths
DATADIR, OUTDIR = _paths.data_out()
import validate as vd             # reuses metrics(); its main() only runs as a script
import simulation_v3 as sim2
import generate_parameters as gp

K = 15
rows = []
files = gp.find_house_files(DATADIR)
for L in [2, 3, 4, 5, 6]:
    sim2.N_STRATA = L
    sim2.cum_sqrt_f_boundaries.__defaults__ = (L, sim2.N_BINS)
    master = np.random.default_rng(100 + L)
    for h in sorted(gp.HOUSES):
        daily = gp.load_house(files[h]); idx = np.arange(365)
        train = (idx // 7) % 2 == 0
        tr5, te5, tri, tei = daily[train], daily[~train], idx[train], idx[~train]
        P = sim2.fit_house(tr5, tri, use_season=True)
        rng = np.random.default_rng(master.integers(1 << 32))
        doy = np.repeat(tei, K)
        simd = np.array([sim2.simulate_day(P, int(d % 7), int(d), rng) for d in doy])
        r = vd.metrics(vd.to15(te5), tei, simd, doy, daily.sum(1).max())
        r.update(house=h, L=L)
        rows.append(r)
    print("L =", L, "done", flush=True)
df = pd.DataFrame(rows)
os.makedirs(OUTDIR, exist_ok=True)
df.to_csv(os.path.join(OUTDIR, "strata_sensitivity_by_house.csv"), index=False)
cols = ["ks_daily", "mean_err", "sd_err", "peak_w1", "ks_max", "ks_active", "ks_gap", "month_err", "p_extreme"]
summ = df.groupby("L")[cols].agg(lambda x: np.nanmedian(np.abs(x)))
summ.to_csv(os.path.join(OUTDIR, "strata_sensitivity_summary.csv"))
pd.set_option("display.width", 200)
print(summ.round(3))
