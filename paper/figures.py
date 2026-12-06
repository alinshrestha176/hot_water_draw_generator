"""Figures for the Paper A manuscript (vector PDF): run after validate.py and tank_fleet.py.
Usage: python figures.py --data <Edwards folder> --out <results folder>"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import _paths
DATA, VAL = _paths.data_out()
OUT = os.path.join(VAL, "figures")
import simulation_v3 as s2
import generate_parameters_v3 as g

os.makedirs(OUT, exist_ok=True)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif"})
files = g.find_house_files(DATA)
MONTH = np.repeat(np.arange(12), [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])

# ---------------------------------------------------------------- Fig 1: example week
h = 38
d = g.load_house(files[h]); idx = np.arange(365)
P = s2.fit_house(d, idx, seed=h)
rng = np.random.default_rng(7)
days = np.arange(14, 21)                       # Jan 15-21
real = d[days].reshape(7, 96, 3).sum(2)
sim = np.array([s2.simulate_day(P, int(i % 7), int(i), rng) for i in days])
fig, ax = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True, sharey=True)
x = np.arange(7 * 96) / 96
for a, y, lab, col in [(ax[0], real, "Real (Edwards et al. profile)", INK), (ax[1], sim, "Simulated (v3)", BLUE)]:
    a.bar(x, y.ravel(), width=1 / 96, color=col, linewidth=0)
    a.set_title(lab, loc="left", fontsize=9, color=INK); a.set_ylabel("Litres / 15 min")
    a.grid(axis="y", color=GRID, lw=0.6)
ax[1].set_xticks(np.arange(8)); ax[1].set_xlabel("Day (15 to 21 January, day-classes as in the source year)")
fig.tight_layout(); fig.savefig(f"{OUT}/fig1_example_week.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 3: validation, house 38
S = np.load(f"{VAL}/sim_store.npz")
C = {"Real (held-out days)": INK, "v1": ORANGE, "v3": BLUE}
D = dict(zip(C, [S[f"{h}_real_test"], S[f"{h}_v1"], S[f"{h}_v3"]]))
fig, ax = plt.subplots(2, 2, figsize=(7, 5.2))
def ecdf(a, f, xl, t, xmax=None):
    for k, xx in D.items():
        v = np.sort(f(xx)); a.plot(v, np.arange(1, len(v) + 1) / len(v), color=C[k], lw=1.6, label=k,
                                   zorder=3 if k.startswith("Real") else 2)
    a.set_xlabel(xl); a.set_ylabel("ECDF"); a.grid(color=GRID, lw=0.6)
    a.set_title(t, loc="left", fontsize=9, color=INK)
    if xmax: a.set_xlim(0, xmax)
ecdf(ax[0, 0], lambda z: z.sum(1), "Daily total (L)", "(a) Daily total", 800)
t = np.arange(0.25, 24.01, 0.25)
for k, xx in D.items():
    ax[0, 1].plot(t, xx.mean(0) * 4, color=C[k], lw=1.4, zorder=3 if k.startswith("Real") else 2)
ax[0, 1].set_xticks(range(0, 25, 6)); ax[0, 1].set_xlabel("Hour of day"); ax[0, 1].set_ylabel("Mean L / h")
ax[0, 1].grid(color=GRID, lw=0.6); ax[0, 1].set_title("(b) Mean daily profile", loc="left", fontsize=9, color=INK)
ecdf(ax[1, 0], lambda z: (z > 0).sum(1), "Active 15-min intervals per day", "(c) Active intervals")
ecdf(ax[1, 1], lambda z: z.max(1), "Largest 15-min volume of the day (L)", "(d) Daily peak interval", 120)
hh, ll = ax[0, 0].get_legend_handles_labels()
fig.legend(hh, ll, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/fig3_validation_house38.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 4: per-house metrics
V = pd.read_csv(f"{VAL}/validation_by_house.csv")
mets = [("ks_active", "Active intervals\n(KS)"), ("ks_max", "Daily peak interval\n(KS)"),
        ("ks_gap", "Gaps between active\nintervals (KS)"), ("month_err", "Monthly means\n(RMS rel. error)")]
meth = [("bootstrap", "Bootstrap (reference)", GRAY, "s"), ("v1", "v1", ORANGE, "o"), ("v3", "v3", BLUE, "D")]
houses = sorted(V.house.unique())
fig, ax = plt.subplots(1, 4, figsize=(7.2, 3.4), sharey=True)
for a, (m, lab) in zip(ax, mets):
    for j, (mm, ml, col, mk) in enumerate(meth):
        y = V[V.method == mm].set_index("house").loc[houses, m].abs()
        a.scatter(y.values, np.arange(len(houses)) + (j - 1) * 0.22, color=col, marker=mk, s=14, label=ml, zorder=3)
    a.set_title(lab, fontsize=8, color=INK, loc="left"); a.grid(axis="x", color=GRID, lw=0.6)
    a.set_xlim(left=0)
ax[0].set_yticks(np.arange(len(houses))); ax[0].set_yticklabels([f"House {x}" for x in houses])
hh, ll = ax[0].get_legend_handles_labels()
fig.legend(hh, ll, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.93)); fig.savefig(f"{OUT}/fig4_metrics_by_house.pdf"); plt.close(fig)

# ---------------------------------------------------------------- Fig 5: season
fig, ax = plt.subplots(3, 4, figsize=(7.2, 4.8), sharex=True, sharey=True)
dd = np.arange(365)
for a, h in zip(ax.ravel(), sorted(g.CATEGORIES)):
    d = g.load_house(files[h]); tt = d.sum(1)
    P = s2.fit_house(d, dd, seed=h)
    mm = np.array([tt[MONTH == m].mean() for m in range(12)]) / tt.mean()
    mid = np.array([dd[MONTH == m].mean() for m in range(12)])
    sf = s2.season_factor(P["season"], dd); sf = sf / sf.mean()
    a.plot(mid, mm, "o", color=INK, ms=3, label="Real monthly mean / annual mean")
    a.plot(dd, sf, color=BLUE, lw=1.4, label="Fitted seasonal factor (normalised)")
    a.axhline(1, color=GRAY, lw=0.6)
    a.set_title(f"House {h} ({g.CATEGORIES[h]})", fontsize=8, loc="left", color=INK)
    a.grid(color=GRID, lw=0.5)
for a in ax[-1]:
    a.set_xticks(mid[::2]); a.set_xticklabels(list("JMMJSN"))
hh, ll = ax[0, 0].get_legend_handles_labels()
fig.legend(hh, ll, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{OUT}/fig5_season.pdf"); plt.close(fig)
# ---------------------------------------------------------------- Fig 6: fleet

src, out = f"{VAL}/app_curves.npz", f"{OUT}/fig6_fleet.pdf"
C = np.load(src)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
col = {"real": INK, "v3": "#257de0", "v1": "#f47230", "meanprof": "#00a888"}
lab = {"real": "Real days (held out)", "v3": "v3", "v1": "v1", "meanprof": "Mean profile"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                     "axes.spines.right": False, "font.family": "serif"})
t = np.arange(0.25, 24.01, 0.25)
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
for a, s, title in [(ax[0], 0, "(a) Thermostat only"), (ax[1], 1, "(b) Element off 06:00-09:00")]:
    for m in ["meanprof", "v1", "v3", "real"]:
        y = C[f"{m}_{s}"]
        a.plot(t, y.mean(0), color=col[m], lw=1.5 if m != "real" else 1.9, label=lab[m],
               zorder=3 if m == "real" else 2)
    if s:
        a.axvspan(6, 9, color="#f0f0f0", zorder=0)
    a.set_title(title, loc="left", fontsize=9, color=INK)
    a.set_xticks(range(0, 25, 6)); a.set_xlabel("Hour of day"); a.grid(color=GRID, lw=0.6)
ax[0].set_ylabel("Fleet load (kW per heater)")
h, l = ax[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(out)

print("figures written to", OUT)
