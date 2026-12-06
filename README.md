# Hot water draw generator

Event-based, volume-stratified stochastic profiles of household hot water use
for the 12 Edwards et al. (2015) archetypes (version 3).

Generates probabilistic, year-long domestic hot water (DHW) draw profiles at
15-minute resolution for the 12 Edwards et al. (2015) household archetypes,
for use in EnergyPlus, water-heater fleet and demand-response simulations.

The model works with **events** (unbroken runs of draws, such as a shower),
samples daily volumes from the observed range, adds a seasonal cycle, and
(new in v3) links the timing of a day's events through the activity pattern of
a real day, so events gather in the hours a household is active. In hold-out
tests it matches real days about as well as resampled real days on most
measures (see the manuscript, Section 5).

## What's in this repository

| Folder / file | What it is |
|---|---|
| `simulator/simulation_v3.py` | The generator (and the fitting functions it shares with the fitter) |
| `simulator/dhw_parameters_v3.json` | Fitted parameters for 12 houses x 7 day-classes, ready to use |
| `simulator/generate_parameters_v3.py` | Rebuilds the parameter file from the source profiles |
| `paper/` | Scripts that reproduce every table and figure of the paper ([paper/README.md](paper/README.md)) |
| `legacy/` | Earlier model versions (v1, v2), kept for the comparisons in the paper |
| `data/` | Where to put the source profiles if you refit or reproduce ([data/README.md](data/README.md)) |

**Requirements:** Python 3 with `numpy` and `pandas` (`pip install numpy pandas`).

## Quick start

```
python simulator/simulation_v3.py --mode year --out sim_output_v3 --seed 42
```

Writes `sim_output_v3/House<N>_year.csv` for all 12 houses (35,040 rows each:
365 days x 96 fifteen-minute intervals), with columns

| Column | Meaning |
|---|---|
| `Day_of_year` | 1 to 365 |
| `Day` | Day-class 1 to 7 (nominal, see below) |
| `Time` | Hour at the end of the interval: 0.25 ... 24.0 |
| `Simulated volume` | Litres of hot water drawn in that interval |

### Options

| Option | What it does |
|---|---|
| `--mode year` | Consecutive days with the seasonal cycle (default) |
| `--mode week` | Seven single-day files per house (`House<N>/Monday.csv` ... `Sunday.csv`) |
| `--houses 5 52 16` | Only the listed houses (default: all 12) |
| `--seed <n>` | Reproducible output; house *h* uses seed *n + h* |
| `--days <n>` | Year mode: number of days (default 365) |
| `--start-day <d>` | Year mode: first day of year, 1 = Jan 1 (default 1) |
| `--week-day <d>` | Week mode: the day of year whose season the week uses (default 1) |

For Monte Carlo runs, repeat with different seeds (1, 2, 3, ...) or no seed.

### From Python

```python
import numpy as np, simulation_v3 as sim
P = sim.load_parameters()                         # dhw_parameters_v3.json
year = sim.simulate_year(P, house=52, seed=0)     # DataFrame, 35,040 rows
rng = np.random.default_rng(1)
day = sim.simulate_day(P[52], day_class=0, doy=15, rng=rng)            # (96,) litres
day5 = sim.simulate_day(P[52], 0, 15, rng, resolution=5)               # (288,) litres
```

## Houses

| Consumption level | Houses |
|---|---|
| Average | 14, 38, 73 |
| Median | 5, 49, 69 |
| Profligate | 35, 52, 59 |
| Sparing | 11, 16, 43 |

## Day labels are nominal

Each house has seven parameter sets, one per day-class (day index mod 7 of the
source year). The source data do not record which class is Monday, so the
weekday names in week mode are labels only.

## How the model works

For each house and day-class, the positive 5-minute readings are grouped into
events (maximal runs of consecutive positive readings). Event volumes are split
into four strata with Dalenius-Hodges cumulative sqrt(f) boundaries. On each
simulated day, for each stratum:

1. Decide whether the stratum is used that day (probability `p_use`).
2. Draw the mean event volume F and the stratum's daily volume V from a Gaussian
   copula on their observed distributions, then scale V by the house's seasonal
   factor for that day of the year.
3. Place n = round(V / F) events of volume F. Each start time is drawn from the
   stratum's observed start-time distribution, reweighted by the day's activity
   template (below); each event's split over consecutive 5-minute readings is
   copied from an observed event of the same stratum. Events are kept at least
   one empty 5-minute reading apart.

**Activity template (v3).** At the start of each simulated day, one training day
of the same day-class is picked at random. Its pattern of active 15-minute
intervals, smoothed over +-30 minutes, multiplies every stratum's start-time
weights relative to the average pattern, so the overall time-of-day profile is
kept but the day's events cluster in the hours that day was active (for
example, a day with a quiet morning).

The day's profile is the sum over strata, aggregated to 15 minutes.

## Rebuilding the parameter file

The source profiles are public (see [data/README.md](data/README.md)). Put them
in `data/edwards/` and run

```
cd simulator
python generate_parameters_v3.py --data ../data/edwards
```

This writes `dhw_parameters_v3.json` and `strata_diagnostics_v3.csv`. Fitting is
deterministic and takes a few seconds.

## Reproducing the paper

```
pip install -r requirements.txt
bash paper/reproduce.sh data/edwards results
```

## Citation

If you use the generator, please cite the accompanying paper (Shrestha & Khan,
in preparation) and this software (see `CITATION.cff`), as well as the source
data below.

## Acknowledgements

This work was supported by the Energy Production and Infrastructure Center
(EPIC) at the University of North Carolina at Charlotte.

## License

Code: MIT (see `LICENSE`). The source profiles belong to their authors and are
not redistributed here.

## Source data

Edwards, S., Beausoleil-Morrison, I., & Laperriere, A. (2015). Representative hot
water draw profiles at high temporal resolution for simulating the performance of
solar thermal systems. *Solar Energy*, 111, 43-52.
