# Reproducing the paper

```
pip install -r requirements.txt
bash paper/reproduce.sh data/edwards results
```

| Script | Paper | Output in `results/` |
|---|---|---|
| `validate.py` | Section 5, Table 2, Figures 2-3 | `validation_summary.csv`, `validation_by_house.csv`, `sim_store.npz` |
| `strata_sensitivity.py` | Table 3 | `strata_sensitivity_summary.csv` |
| `tune_templates.py` | Section 5, "Choice of template settings" | printed table, `template_tuning_by_house.csv` |
| `tank_fleet.py` | Section 6, Table 4 | `app_individual_summary.csv`, `app_fleet_summary.csv`, `app_curves.npz` |
| `figures.py` | Figures 1-6 | `figures/*.pdf` |

All scripts use fixed random seeds, so the numbers repeat exactly on the same
NumPy version. `tank_fleet.py` reads the environment variable `COPIES`
(copies per archetype, default 6 as in the paper).
