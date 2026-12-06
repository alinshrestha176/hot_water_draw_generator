"""
simulation_v3.py
================
Event-based stratified DHW simulator, v3 = v2 + day activity templates.

v3 change (4): Day activity templates.  Events in v2 are timed independently,
so small events end up scattered over almost every hour, and quiet mornings
(no use at all) are too rare.  v3 links the timing of all events on a
simulated day: it picks one training day of the same day-class, takes that
day's smoothed activity pattern g(k) (share of nearby 15-min intervals with
any use, triangular kernel of half-width h intervals), and multiplies every
stratum's start-time weights by rho(k) = (g(k) + eps) / (gbar(k) + eps),
where gbar is the mean pattern over training days.  Averaged over templates
rho is about 1, so the overall time-of-day pattern is kept; within a day,
events gather in the hours that the template day was active.

Changes from simulation.py / generate_parameters.py (v1)
--------------------------------------------------------
1. Events, not readings.  An event is an unbroken run of positive 5-min
   readings (e.g. a shower).  Strata are formed on EVENT volumes
   (Dalenius-Hodges, 4 strata).  Per stratum and day:
       F = mean event volume, V = daily litres in the stratum,
       n = max(1, round(V / F)) events, each of volume F.
   Each event's start slot is drawn from that stratum's start-time weights,
   and its split over consecutive 5-min readings is copied from a randomly
   chosen observed event of the same stratum (its proportions only).
   Events are kept at least one empty 5-min reading apart, as in the data
   (a start is redrawn if it would touch an event already placed).
2. (F, V) sampling.  Default: a Gaussian copula on the empirical marginals of
   F and V (keeps their rank correlation, never leaves the observed range,
   keeps the mean).  Also available for comparison: the v1 bivariate
   lognormal (truncate=False) and a lognormal truncated to the observed
   support (truncate=True; removes extreme days but biases the mean down).
3. Season (optional).  Per house, log(daily total) ~ a + b cos(2 pi d/365)
   + c sin(2 pi d/365).  V is divided by s(d) = exp(b cos + c sin) before
   fitting and multiplied by s(d) when simulating day-of-year d.

All functions take a (n_days, 288) array of litres per 5-min reading and
the day indices (0 = Jan 1) of those rows.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

SLOTS = 288
HOUSES = [5, 11, 14, 16, 35, 38, 43, 49, 52, 59, 69, 73]
DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]          # nominal labels, classes 1-7
TIME = np.arange(0.25, 24.01, 0.25)
DEFAULT_PARAMS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "dhw_parameters_v3.json")
N_STRATA = 4
N_BINS = 30
MAX_SHAPES = 400        # observed event shapes kept per stratum
TEMPLATE_H = 2          # activity-template kernel half-width, in 15-min intervals (30 min)
TEMPLATE_EPS = 0.02


# ------------------------------------------------------------------ helpers
def cum_sqrt_f_boundaries(values, n_strata=N_STRATA, n_bins=N_BINS):
    values = np.asarray(values, float)
    edges = np.linspace(0.0, values.max(), n_bins + 1)
    freq, _ = np.histogram(values, bins=edges)
    csf = np.cumsum(np.sqrt(freq))
    idx = np.minimum(np.searchsorted(csf, csf[-1] * np.arange(1, n_strata) / n_strata), n_bins - 1)
    b = edges[1:][idx].astype(float)
    for i in range(1, len(b)):
        if b[i] <= b[i - 1]:
            b[i] = b[i - 1] + 1e-6
    return b.tolist()


def _normal_scores(x):
    """Van der Waerden scores Phi^-1(rank/(n+1)), average ranks for ties."""
    from statistics import NormalDist
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):                      # average ties
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    nd = NormalDist()
    return np.array([nd.inv_cdf(r / (len(x) + 1)) for r in ranks])


def find_events(row):
    """Return list of (start_index, readings array) for one day (288,)."""
    d = np.diff(np.r_[0, (row > 0).astype(int), 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return [(a, row[a:b].copy()) for a, b in zip(s, e)]


def season_fit(daily, day_idx):
    t = 2 * np.pi * day_idx / 365.0
    y = daily.sum(1)
    ok = y > 0
    X = np.column_stack([np.ones(ok.sum()), np.cos(t[ok]), np.sin(t[ok])])
    coef, *_ = np.linalg.lstsq(X, np.log(y[ok]), rcond=None)
    return [float(coef[1]), float(coef[2])]


def season_factor(season, doy):
    if season is None:
        return 1.0
    t = 2 * np.pi * np.asarray(doy) / 365.0
    return np.exp(season[0] * np.cos(t) + season[1] * np.sin(t))


# ------------------------------------------------------------------ fitting
def activity_templates(days, h=TEMPLATE_H):
    """Smoothed activity pattern of each day: (n, 96) values in [0, 1]."""
    act = (days.reshape(days.shape[0], 96, 3).sum(2) > 0).astype(float)
    if h <= 0:
        return act
    ker = 1.0 - np.abs(np.arange(-h, h + 1)) / (h + 1)
    ker = ker / ker.sum()
    return np.array([np.convolve(a, ker, mode="same") for a in act])


def fit_class(days, idx, season, rng, template_h=TEMPLATE_H):
    """days: (n, 288) rows of one day-class; idx: their day indices."""
    n = days.shape[0]
    ev = [[(a, r) for a, r in find_events(days[i])] for i in range(n)]
    vols = np.array([r.sum() for day in ev for _, r in day])
    bounds = cum_sqrt_f_boundaries(vols)
    edges = [0.0] + bounds + [np.inf]
    sf = np.broadcast_to(season_factor(season, idx), (n,))
    strata = []
    for k in range(N_STRATA):
        lo, hi = edges[k], edges[k + 1]
        starts = np.zeros(96)
        shapes, F, V = [], [], []
        for i, day in enumerate(ev):
            sel = [(a, r) for a, r in day if lo < r.sum() <= hi]
            if not sel:
                continue
            tot = sum(r.sum() for _, r in sel)
            F.append(tot / len(sel))
            V.append(tot / sf[i])
            for a, r in sel:
                starts[a // 3] += 1
                shapes.append(np.round(r / r.sum(), 5))                 # rounded as stored
        s = dict(lo=lo, hi=float(vols[(vols > lo) & (vols <= hi)].max()) if len(F) else hi,
                 p_use=len(F) / n, n_days_used=len(F))
        if len(F) == 0:
            strata.append(s)
            continue
        s["start_weights"] = starts / starts.sum()
        s["start_cdf"] = np.cumsum(s["start_weights"])
        if len(shapes) > MAX_SHAPES:
            shapes = [shapes[j] for j in rng.choice(len(shapes), MAX_SHAPES, replace=False)]
        s["shapes"] = shapes
        X = np.log(np.column_stack([F, V]))
        s["log_mean"] = X.mean(0)
        s["log_cov"] = np.cov(X, rowvar=False) if len(F) >= 2 else None
        # Gaussian copula on empirical marginals
        s["F_sorted"], s["V_sorted"] = np.sort(F), np.sort(V)
        if len(F) >= 3:
            zF = _normal_scores(F)
            zV = _normal_scores(V)
            r = np.corrcoef(zF, zV)[0, 1]
            s["copula_rho"] = 0.0 if not np.isfinite(r) else float(np.clip(r, -0.99, 0.99))
        else:
            s["copula_rho"] = 0.0
        s["F_range"] = (lo, s["hi"])
        s["V_max"] = float(np.max(V))
        strata.append(s)
    G = np.round(activity_templates(days, template_h), 4)       # rounded as stored
    return dict(boundaries=bounds, strata=strata, templates=G,
                template_mean=np.round(G.mean(0), 6))


def fit_house(daily, day_idx, use_season=True, seed=0, template_h=TEMPLATE_H):
    rng = np.random.default_rng(seed)
    season = season_fit(daily, day_idx) if use_season else None
    classes = {c: fit_class(daily[day_idx % 7 == c], day_idx[day_idx % 7 == c], season, rng,
                            template_h=template_h)
               for c in range(7)}
    return dict(season=season, classes=classes)


# ------------------------------------------------------------------ simulation
def _empirical_quantile(sorted_x, u):
    """Linear interpolation of the empirical quantile function, bounded by min/max."""
    n = len(sorted_x)
    if n == 1:
        return float(sorted_x[0])
    pos = u * (n - 1)
    i = int(np.floor(pos))
    i = min(i, n - 2)
    return float(sorted_x[i] + (pos - i) * (sorted_x[i + 1] - sorted_x[i]))


def _draw_FV(s, rng, truncate):
    if truncate == "copula":
        from math import erf, sqrt
        rho = s["copula_rho"]
        z1 = rng.standard_normal()
        z2 = rho * z1 + sqrt(1 - rho ** 2) * rng.standard_normal()
        u1, u2 = 0.5 * (1 + erf(z1 / sqrt(2))), 0.5 * (1 + erf(z2 / sqrt(2)))
        return _empirical_quantile(s["F_sorted"], u1), _empirical_quantile(s["V_sorted"], u2)
    mu, cov = s["log_mean"], s["log_cov"]
    if cov is None:
        return float(np.exp(mu[0])), float(np.exp(mu[1]))
    for _ in range(1000):
        z = np.exp(rng.multivariate_normal(mu, cov))
        if not truncate:
            return float(z[0]), float(z[1])
        lo, hi = s["F_range"]
        if lo < z[0] <= hi and z[1] <= s["V_max"]:
            return float(z[0]), float(z[1])
    return float(np.exp(mu[0])), float(np.exp(mu[1]))


def simulate_day(params, day_class, doy, rng, truncate="copula", resolution=15,
                 separate=True, max_tries=50, templates=True, eps=TEMPLATE_EPS):
    """day_class 0..6 (day index mod 7), doy 0..364. Returns litres per slot.
    truncate: False (lognormal), True (lognormal truncated to observed support)
              or "copula" (Gaussian copula on empirical marginals; default).
    separate: keep events apart by at least one empty 5-min reading, as in the
              data (an event's start is redrawn if it would touch another).
    templates: link event timing through a training day's activity pattern (v3)."""
    out = np.zeros(SLOTS)
    busy = np.zeros(SLOTS + 2, bool)          # padded occupancy
    sf = season_factor(params["season"], doy)
    cl = params["classes"][day_class]
    rho = None
    if templates and "templates" in cl:
        G = cl["templates"]
        rho = (G[rng.integers(len(G))] + eps) / (cl["template_mean"] + eps)
    # place the largest strata first, so big events get first pick of times
    for s in reversed(cl["strata"]):
        if s["n_days_used"] == 0 or rng.random() >= s["p_use"]:
            continue
        cdf = s["start_cdf"]
        if rho is not None:
            w = s["start_weights"] * rho
            if w.sum() > 0:
                cdf = np.cumsum(w / w.sum())
        F, V = _draw_FV(s, rng, truncate)
        V *= sf
        n = max(1, int(round(V / F)))
        for _ in range(n):
            shape = s["shapes"][rng.integers(len(s["shapes"]))]
            L = len(shape)
            for t in range(max_tries if separate else 1):
                k = min(int(np.searchsorted(cdf, rng.random())), 95)
                a = min(3 * k + rng.integers(3), SLOTS - L)
                # busy[a] .. busy[a+L+1] covers readings a-1 .. a+L (padding offset 1)
                if not separate or not busy[a:a + L + 2].any():
                    break
            busy[a + 1:a + L + 1] = True
            out[a:a + L] += F * shape
    if resolution == 5:
        return out
    return out.reshape(96, 3).sum(1)


# ------------------------------------------------------------------ parameter file
def to_json(houses_params, categories):
    """houses_params: {house: fit_house(...) output}. Returns a JSON-ready dict."""
    def strat(st):
        out = {}
        for k, v in st.items():
            if k == "shapes":
                out[k] = [np.round(np.asarray(x), 5).tolist() for x in v]
            elif k in ("start_cdf",):
                continue                                   # rebuilt on load
            elif isinstance(v, np.ndarray):
                out[k] = v.tolist()
            elif isinstance(v, tuple):
                out[k] = list(v)
            elif isinstance(v, float) and not np.isfinite(v):
                out[k] = None
            else:
                out[k] = v
        return out
    return {
        "meta": {
            "version": 3,
            "source": "Edwards, Beausoleil-Morrison & Laperriere (2015), Solar Energy 111:43-52",
            "units": "litres",
            "unit_of_model": "event = unbroken run of positive 5-min readings",
            "stratification": "Dalenius-Hodges cumulative sqrt(f) on event volumes, 4 strata, 30 bins",
            "fv_sampling": "Gaussian copula on empirical marginals of (F, V)",
            "season": "log daily total ~ a + b cos(2 pi d/365) + c sin(2 pi d/365); V scaled by exp(b cos + c sin)",
            "day_class": "day_index mod 7 (day_index 0 = Jan 1); calendar weekday not recoverable",
            "templates": f"activity templates: triangular kernel half-width {TEMPLATE_H} x 15 min, eps {TEMPLATE_EPS}",
        },
        "houses": {
            str(h): {"category": categories[h], "season": P["season"],
                     "classes": {str(c): {"boundaries": cl["boundaries"],
                                          "templates": np.round(cl["templates"], 4).tolist(),
                                          "template_mean": np.round(cl["template_mean"], 6).tolist(),
                                          "strata": [strat(st) for st in cl["strata"]]}
                                 for c, cl in P["classes"].items()}}
            for h, P in houses_params.items()},
    }


def load_parameters(path=DEFAULT_PARAMS):
    """Returns {house: params} usable by simulate_day."""
    with open(path) as f:
        J = json.load(f)
    out = {}
    for h, H in J["houses"].items():
        classes = {}
        for c, cl in H["classes"].items():
            strata = []
            for st in cl["strata"]:
                st = dict(st)
                if st["n_days_used"] > 0:
                    for k in ("start_weights", "log_mean", "F_sorted", "V_sorted"):
                        st[k] = np.asarray(st[k], float)
                    st["log_cov"] = None if st["log_cov"] is None else np.asarray(st["log_cov"], float)
                    st["shapes"] = [np.asarray(x, float) for x in st["shapes"]]
                    st["start_cdf"] = np.cumsum(st["start_weights"])
                strata.append(st)
            classes[int(c)] = dict(boundaries=cl["boundaries"], strata=strata,
                                   templates=np.asarray(cl["templates"], float),
                                   template_mean=np.asarray(cl["template_mean"], float))
        out[int(h)] = dict(season=H["season"], classes=classes, category=H["category"])
    return out


# ------------------------------------------------------------------ batches
def simulate_year(P, house, n_days=365, seed=None, start_doy=0):
    """n_days consecutive days from day-of-year start_doy (0 = Jan 1).
    Columns: Day_of_year (1..), Day (class 1..7), Time, Simulated volume."""
    rng = np.random.default_rng(seed)
    doys = (start_doy + np.arange(n_days)) % 365
    out = np.array([simulate_day(P[house], int(d % 7), int(d), rng) for d in doys])
    return pd.DataFrame({
        "Day_of_year": np.repeat(doys + 1, 96),
        "Day": np.repeat(doys % 7 + 1, 96),
        "Time": np.tile(TIME, n_days),
        "Simulated volume": out.ravel(),
    })


def simulate_week(P, house, seed=None, doy=0):
    """Seven days, classes 1..7, all at the season of day-of-year doy.
    Columns: Time, Simulated volume, Day."""
    rng = np.random.default_rng(seed)
    frames = [pd.DataFrame({"Time": TIME,
                            "Simulated volume": simulate_day(P[house], c, doy, rng),
                            "Day": float(c + 1)}) for c in range(7)]
    return pd.concat(frames, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description="Simulate DHW profiles (v3) for the 12 archetype houses.")
    ap.add_argument("--mode", choices=["week", "year"], default="year")
    ap.add_argument("--houses", type=int, nargs="*", default=HOUSES)
    ap.add_argument("--out", default="sim_output_v3")
    ap.add_argument("--seed", type=int, default=None,
                    help="base seed; house h uses seed + h so houses are independent")
    ap.add_argument("--days", type=int, default=365, help="year mode: number of days")
    ap.add_argument("--start-day", type=int, default=1, help="year mode: first day of year (1 = Jan 1)")
    ap.add_argument("--week-day", type=int, default=1,
                    help="week mode: day of year whose season the week uses (1 = Jan 1)")
    ap.add_argument("--params", default=DEFAULT_PARAMS)
    a = ap.parse_args()
    P = load_parameters(a.params)
    os.makedirs(a.out, exist_ok=True)
    for h in a.houses:
        if h not in P:
            raise SystemExit(f"unknown house {h}; choose from {sorted(P)}")
        seed = None if a.seed is None else a.seed + h
        if a.mode == "week":
            wk = simulate_week(P, h, seed, a.week_day - 1)
            d = os.path.join(a.out, f"House{h}")
            os.makedirs(d, exist_ok=True)
            for k, name in enumerate(DAY_NAMES, start=1):
                wk[wk.Day == k].to_csv(os.path.join(d, f"{name}.csv"), index=False)
        else:
            yr = simulate_year(P, h, a.days, seed, a.start_day - 1)
            yr.to_csv(os.path.join(a.out, f"House{h}_year.csv"), index=False)
        print(f"House {h}: done")


if __name__ == "__main__":
    main()
