"""
Hold-out validation (Paper A, Section 5 and Table 2): v1, the v2 ablation steps and v3.
Usage: python validate.py --data <Edwards folder> --out <results folder>  Split: even weeks train, odd weeks test.
Every method simulates K replicate days for each held-out test day, with that
day's day-class and day-of-year, so monthly (seasonal) means can be compared.

Methods
  bootstrap : real train days of the same day-class within +-28 days of the date
  v1        : original simulator (simulation.py), refit on train
  v2_events : event-based placement only
  v2_sep    : + events kept apart by >= 1 empty 5-min reading
  v2_copula : + (F, V) from a Gaussian copula on empirical marginals
  v2_full   : + seasonal factor
  v3        : + day activity templates (the released generator)
  ritchie   : simplified Ritchie-style independent-interval baseline
  meanprof  : mean train profile per day-class
Extra metrics
  month_err : RMS relative error of the 12 monthly mean daily totals
  p_extreme : share of simulated days above the largest real day of the year
"""
import sys, os
import numpy as np
import pandas as pd
from scipy import stats

import _paths
DATADIR, OUTDIR = _paths.data_out()
import generate_parameters as gp          # legacy/v1: data loading and v1 fitting
import simulation as sim1                 # legacy/v1
import simulation_v2 as sim2              # legacy/v2
import simulation_v3 as sim3              # simulator/ (v3)
K = 15
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])


def to15(m):
    return m.reshape(m.shape[0], 96, 3).sum(axis=2)


def fit_v1(daily, day_idx):
    classes = {}
    for c in range(7):
        days = daily[day_idx % 7 == c]
        bounds = gp.cum_sqrt_f_boundaries(days[days > 0])
        strata = []
        for m in gp.stratum_masks(days, bounds):
            s = gp.fit_stratum(days, m)
            for key in ("time_weights", "log_mean", "log_cov", "mean", "cov"):
                if s.get(key) is not None:
                    s[key] = np.asarray(s[key], float)
            strata.append(s)
        classes[str(c)] = dict(strata=strata)
    return classes


def ritchie_fit(tr5, tri):
    out = {}
    for c in range(7):
        d = tr5[tri % 7 == c]
        cnt = (d > 0).reshape(d.shape[0], 96, 3).sum(axis=2).mean(axis=0)
        allpos = d[d > 0]
        vols = {}
        for hr in range(24):
            seg = d[:, hr * 12:(hr + 1) * 12]
            vols[hr] = seg[seg > 0] if (seg > 0).any() else allpos
        out[c] = (cnt, vols)
    return out


def gen_ritchie(R, c, n, rng):
    cnt, vols = R[c]
    k = rng.poisson(cnt, size=(n, 96))
    out = np.zeros((n, 96))
    for j in range(96):
        tot = k[:, j].sum()
        if tot:
            draws = rng.choice(vols[j // 4], tot)
            out[:, j] = np.bincount(np.repeat(np.arange(n), k[:, j]), weights=draws, minlength=n)
    return out


def gaps(x):
    g = []
    for row in x:
        nz = np.flatnonzero(row > 0)
        if nz.size > 1:
            g.extend(np.diff(nz))
    return np.asarray(g)


def ks(a, b):
    return stats.ks_2samp(a, b).statistic if len(a) and len(b) else np.nan


def metrics(real, real_doy, simd, sim_doy, year_max):
    rt, st = real.sum(1), simd.sum(1)
    rp, sp = real.mean(0), simd.mean(0)
    rpk = (real.argmax(1)[real.max(1) > 0] + 1) * 0.25
    spk = (simd.argmax(1)[simd.max(1) > 0] + 1) * 0.25
    rm = np.array([rt[MONTH[real_doy] == m].mean() for m in range(12)])
    sm = np.array([st[MONTH[sim_doy] == m].mean() for m in range(12)])
    return dict(
        ks_daily=ks(rt, st), mean_err=st.mean() / rt.mean() - 1,
        sd_err=st.std(ddof=1) / rt.std(ddof=1) - 1,
        prof_nrmse=np.sqrt(((sp - rp) ** 2).mean()) / rp.mean(),
        peak_w1=stats.wasserstein_distance(rpk, spk),
        ks_max=ks(real.max(1), simd.max(1)),
        ks_active=ks((real > 0).sum(1), (simd > 0).sum(1)),
        ks_gap=ks(gaps(real), gaps(simd)),
        month_err=np.sqrt(np.mean((sm / rm - 1) ** 2)),
        p_extreme=(st > year_max).mean(),
    )


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    files = gp.find_house_files(DATADIR)
    master = np.random.default_rng(2026)
    rows, store = [], {}
    for h in sorted(gp.HOUSES):
        daily = gp.load_house(files[h])
        idx = np.arange(daily.shape[0])
        train = (idx // 7) % 2 == 0
        tr5, te5, tri, tei = daily[train], daily[~train], idx[train], idx[~train]
        tr15, te15 = to15(tr5), to15(te5)
        year_max = daily.sum(1).max()
        P1 = {"houses": {str(h): {"day_classes": fit_v1(tr5, tri)}}}
        P2ns = sim2.fit_house(tr5, tri, use_season=False)
        P2s = sim2.fit_house(tr5, tri, use_season=True)
        P3 = sim3.fit_house(tr5, tri, use_season=True) if sim3 else None
        R = ritchie_fit(tr5, tri)
        rng = np.random.default_rng(master.integers(1 << 32))
        doy = np.repeat(tei, K)
        cls = doy % 7
        gens = {m: np.zeros((len(doy), 96)) for m in
                ["bootstrap", "v1", "v2_events", "v2_sep", "v2_copula", "v2_full", "ritchie", "meanprof"]
                + (["v3"] if sim3 else [])}
        for i, (d, c) in enumerate(zip(doy, cls)):
            dist = np.abs(tri - d); dist = np.minimum(dist, 365 - dist)
            pool = np.flatnonzero((tri % 7 == c) & (dist <= 28))
            gens["bootstrap"][i] = tr15[rng.choice(pool)]
            gens["v1"][i] = sim1.simulate_day(P1, h, int(c) + 1, rng)
            gens["v2_events"][i] = sim2.simulate_day(P2ns, int(c), int(d), rng, truncate=False, separate=False)
            gens["v2_sep"][i] = sim2.simulate_day(P2ns, int(c), int(d), rng, truncate=False, separate=True)
            gens["v2_copula"][i] = sim2.simulate_day(P2ns, int(c), int(d), rng, truncate="copula", separate=True)
            gens["v2_full"][i] = sim2.simulate_day(P2s, int(c), int(d), rng, truncate="copula", separate=True)
            if sim3:
                gens["v3"][i] = sim3.simulate_day(P3, int(c), int(d), rng)
        for c in range(7):
            sel = cls == c
            gens["ritchie"][sel] = gen_ritchie(R, c, sel.sum(), rng)
            gens["meanprof"][sel] = tr15[tri % 7 == c].mean(0)
        for m, simd in gens.items():
            r = metrics(te15, tei, simd, doy, year_max)
            r.update(house=h, category=gp.HOUSES[h], method=m)
            rows.append(r)
            store[f"{h}_{m}"] = simd
        store[f"{h}_real_test"] = te15
        store[f"{h}_doy_sim"] = doy
        store[f"{h}_doy_test"] = tei
        print(f"house {h} done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, "validation_by_house.csv"), index=False)
    np.savez_compressed(os.path.join(OUTDIR, "sim_store.npz"), **store)
    cols = ["ks_daily", "mean_err", "sd_err", "prof_nrmse", "peak_w1", "ks_max",
            "ks_active", "ks_gap", "month_err", "p_extreme"]
    order = ["bootstrap", "v1", "v2_events", "v2_sep", "v2_copula", "v2_full"] + (["v3"] if sim3 else []) + ["ritchie", "meanprof"]
    summ = df.groupby("method")[cols].agg(lambda x: np.nanmedian(np.abs(x))).loc[order]
    summ.to_csv(os.path.join(OUTDIR, "validation_summary.csv"))
    signed = df.groupby("method")[["mean_err", "sd_err"]].median().loc[order]
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print("\nMedian |metric| over 12 houses:\n", summ.round(3))
    print("\nSigned median mean_err / sd_err:\n", signed.round(3))


if __name__ == "__main__":
    main()
