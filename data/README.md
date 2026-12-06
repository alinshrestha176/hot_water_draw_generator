# Source data (not included)

The generator was fitted to the 12 representative hot water draw profiles of
Edwards, Beausoleil-Morrison & Laperrière (2015), *Solar Energy* 111:43-52,
doi:10.1016/j.solener.2014.10.026.

The fitted parameters are already in `simulator/dhw_parameters_v3.json`, so you
do **not** need the data to simulate. You need it only to refit the model or to
reproduce the paper.

The profiles are published by Carleton University's Sustainable Building Energy
Systems group: <https://carleton.ca/sbes/publications/hot-water-demand-profiles-downloadable/>.
Download the archive, unzip it, and put the folders (or the 12 `House*.txt`
files) in `data/edwards/`. The scripts search that folder recursively. Please
cite Edwards et al. (2015) when you use the data.
