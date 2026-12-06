"""
Application: does the draw-profile model change water-heater answers? (Paper A, Section 6)
Usage: python tank_fleet.py --data <Edwards folder> --out <results folder>

Tank: one-node (fully mixed) 189 L (50 gal) electric resistance tank, 4.5 kW
element, thermostat on below 49 C / off at 52 C, UA = 1.7 W/K, ambient 20 C,
inlet water 10 C +- 5 C (coldest mid-February). One-minute steps; each
15-minute draw volume is spread evenly over its 15 minutes (the generator's
output resolution), for every input including the real days.

Inputs (all models fitted on even weeks; evaluated on winter test dates):
  real     : held-out real days of the same house and day-class within +-56 days
  bootstrap: training real days of the same house and day-class within +-56 days
  v2       : event-based generator
  v1       : reading-level generator
  meanprof : mean training day of the day-class (identical for every copy)

Fleet: 12 archetypes x COPIES copies (env COPIES, default 25), each copy with
its own input days; real/bootstrap days are drawn without replacement when the
pool allows, so copies do not share a real day. Each fleet-day simulates the previous day as warm-up. Fleet-days: all
held-out (odd-week) dates in Dec-Feb.
Control: baseline thermostat, and a 06:00-09:00 shed (element off unless the
tank falls below 45 C).
"""
import sys, os
import numpy as np
import pandas as pd

import _paths
DATADIR, OUTDIR = _paths.data_out()
import simulation_v3 as sim3
import generate_parameters as gp
import simulation as sim1
import simulation_v2 as sim2

M_L, P_KW, T_SET, T_ON, T_MIN = 189.0, 4.5, 52.0, 49.0, 45.0
UA_KW = 1.7e-3
T_AMB = 20.0
C_L = 4186.0 / 3.6e6          # kWh per litre per K
CAP = M_L * C_L               # kWh per K
COPIES = int(os.environ.get("COPIES", 6))      # Paper A uses 6 (72 heaters)
SHED = (6 * 60, 9 * 60)
rng_master = np.random.default_rng(55)


def t_inlet(doy):
    return 10.0 - 5.0 * np.cos(2 * np.pi * (doy - 45) / 365.0)


def run_tanks(draws15, doys, shed, T0):
    """draws15: (H, n_days, 96) litres; returns power (H, n_days*1440) kW,
    delivered kWh, final T, min T per day."""
    H, nd, _ = draws15.shape
    per_min = np.repeat(draws15 / 15.0, 15, axis=2).reshape(H, nd * 1440)
    T = T0.copy(); on = np.zeros(H, bool)
    P = np.zeros((H, nd * 1440))
    Tmin = np.full((H, nd), 99.0)
    for t in range(nd * 1440):
        d, m = divmod(t, 1440)
        tin = t_inlet(doys[d])
        v = per_min[:, t]
        T = (T * (M_L - v) + tin * v) / M_L
        on = np.where(T < T_ON, True, np.where(T >= T_SET, False, on))
        allow = np.ones(H, bool)
        if shed and SHED[0] <= m < SHED[1]:
            allow = T < T_MIN
        p = np.where(on & allow, P_KW, 0.0)
        T = T + (p / 60.0 - UA_KW * (T - T_AMB) / 60.0) / CAP
        T = np.minimum(T, T_SET + 0.5)
        P[:, t] = p
        Tmin[:, d] = np.minimum(Tmin[:, d], T)
    return P, T, Tmin


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    files = gp.find_house_files(DATADIR)
    houses = sorted(gp.HOUSES)
    data, fits1, fits2, fits3, meanp, test_idx, train_idx = {}, {}, {}, {}, {}, {}, {}
    for h in houses:
        daily = gp.load_house(files[h]); idx = np.arange(365)
        train = (idx // 7) % 2 == 0
        tr5, tri = daily[train], idx[train]
        data[h] = daily.reshape(365, 96, 3).sum(2)
        import validate as vd
        fits1[h] = {"houses": {str(h): {"day_classes": vd.fit_v1(tr5, tri)}}}
        fits2[h] = sim2.fit_house(tr5, tri, use_season=True)
        fits3[h] = sim3.fit_house(tr5, tri, use_season=True)
        tr15 = data[h][train]
        meanp[h] = {c: tr15[tri % 7 == c].mean(0) for c in range(7)}
        test_idx[h] = idx[~train]
        train_idx[h] = idx[train]
    test_all = np.arange(365)[(np.arange(365) // 7) % 2 == 1]
    dates = [d for d in test_all if d < 59 or d >= 334 and d >= 1]
    dates = [d for d in dates if d >= 1]
    methods = ["real", "bootstrap", "v3", "v2", "v1", "meanprof"]
    H = len(houses) * COPIES
    house_of = np.repeat(houses, COPIES)
    fleet_rows, indiv_rows = [], []
    curves = {(m, s): [] for m in methods for s in (False, True)}
    for D in dates:
        rng = np.random.default_rng(rng_master.integers(1 << 32))
        for m in methods:
            draws = np.zeros((H, 2, 96))
            picks = {}
            if m in ("real", "bootstrap"):
                src = test_idx if m == "real" else train_idx
                for h in houses:
                    for k, dd in enumerate((D - 1, D)):
                        ti = src[h]
                        dist = np.minimum(np.abs(ti - dd), 365 - np.abs(ti - dd))
                        pool = ti[(dist <= 56) & (ti % 7 == dd % 7)]
                        rep = len(pool) < COPIES          # without replacement when possible
                        picks[(h, k)] = list(rng.choice(pool, COPIES, replace=rep))
            for j, h in enumerate(house_of):
                for k, dd in enumerate((D - 1, D)):
                    c = dd % 7
                    if m in ("real", "bootstrap"):
                        draws[j, k] = data[h][picks[(h, k)].pop()]
                    elif m == "v3":
                        draws[j, k] = sim3.simulate_day(fits3[h], int(c), int(dd), rng)
                    elif m == "v2":
                        draws[j, k] = sim2.simulate_day(fits2[h], int(c), int(dd), rng)
                    elif m == "v1":
                        draws[j, k] = sim1.simulate_day(fits1[h], h, int(c) + 1, rng)
                    else:
                        draws[j, k] = meanp[h][c]
            T0 = rng.uniform(T_ON, T_SET, H)
            for shed in (False, True):
                P, T, Tmin = run_tanks(draws, [D - 1, D], shed, T0)
                Pd = P[:, 1440:]                                   # analysis day
                fleet = Pd.mean(0)                                 # kW per heater
                f15 = fleet.reshape(96, 15).mean(1)
                curves[(m, shed)].append(f15)
                fleet_rows.append(dict(
                    date=D, method=m, shed=shed,
                    peak_kw=f15.max(),
                    peak_time=(f15.argmax() + 1) * 0.25,
                    kw_6_9=fleet[SHED[0]:SHED[1]].mean(),
                    kw_9_11=fleet[SHED[1]:SHED[1] + 120].mean(),
                    peak_9_12=f15[36:48].max(),
                    ramp_max=np.abs(np.diff(f15)).max(),
                    energy_kwh=Pd.sum(1).mean() / 60.0,
                    share_below_45=(Tmin[:, 1] < T_MIN).mean(),
                ))
                if not shed:
                    e = Pd.sum(1) / 60.0
                    on = Pd > 0
                    starts = (np.diff(on.astype(int), axis=1) == 1).sum(1)
                    longest = np.array([max((len(r) for r in np.split(row, np.flatnonzero(np.diff(row.astype(int)) != 0) + 1) if r[0]), default=0) for row in on])
                    morning = Pd[:, SHED[0]:SHED[1]].sum(1) / 60.0
                    for j in range(H):
                        indiv_rows.append(dict(date=D, method=m, house=house_of[j], kwh=e[j],
                                               cycles=starts[j], longest_min=longest[j],
                                               kwh_6_9=morning[j]))
        print("date", D, "done", flush=True)
    F = pd.DataFrame(fleet_rows); I = pd.DataFrame(indiv_rows)
    F.to_csv(f"{OUTDIR}/app_fleet_by_day.csv", index=False)
    I.to_csv(f"{OUTDIR}/app_individual.csv", index=False)
    np.savez_compressed(f"{OUTDIR}/app_curves.npz",
                        **{f"{m}_{int(s)}": np.array(v) for (m, s), v in curves.items()})

    # ---- summaries
    ind = I.groupby("method").agg(kwh_mean=("kwh", "mean"), kwh_sd=("kwh", "std"),
                                  kwh_p95=("kwh", lambda x: np.quantile(x, .95)),
                                  kwh69_mean=("kwh_6_9", "mean"), kwh69_sd=("kwh_6_9", "std"),
                                  cycles=("cycles", "mean"), longest=("longest_min", "mean")).loc[methods]
    base = F[~F.shed].set_index(["date", "method"]); dr = F[F.shed].set_index(["date", "method"])
    shed_kw = (base.kw_6_9 - dr.kw_6_9).unstack()
    rebound = (dr.peak_9_12 - base.peak_9_12).unstack()
    rows = []
    for m in methods:
        b = base.xs(m, level="method")
        rows.append(dict(method=m,
                         peak_kw=b.peak_kw.mean(), peak_kw_p5=b.peak_kw.quantile(.05), peak_kw_p95=b.peak_kw.quantile(.95),
                         kw_6_9=b.kw_6_9.mean(),
                         shed_kw=shed_kw[m].mean(), shed_p5=shed_kw[m].quantile(.05), shed_p95=shed_kw[m].quantile(.95),
                         rebound_peak=dr.xs(m, level="method").peak_9_12.mean(),
                         rebound_increase=rebound[m].mean(),
                         ramp=b.ramp_max.mean(),
                         below45_dr=dr.xs(m, level="method").share_below_45.mean()))
    fl = pd.DataFrame(rows).set_index("method")
    ind.to_csv(f"{OUTDIR}/app_individual_summary.csv"); fl.to_csv(f"{OUTDIR}/app_fleet_summary.csv")
    pd.set_option("display.width", 220)
    print("\nIndividual heater (winter held-out days):\n", ind.round(2))
    print("\nFleet of 300 (kW per heater):\n", fl.round(3))
    print("\nfleet days:", len(dates))


if __name__ == "__main__":
    main()
