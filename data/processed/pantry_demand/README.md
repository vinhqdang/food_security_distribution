# Observed food-pantry demand

`weekly_visits.csv` (site, order of observation, count per week)

- `lakeview_al`, `aumc_al`: client visits at two Alabama food pantries, January 2016 to June 2022. Read from the vector charts on slides 3 and 4 of Y. Sun, "Demand Forecasting at Alabama Food Pantries Using Machine Learning Methods", Auburn University, 2022 (http://webhome.auburn.edu/~yzs0078/202211_PAWC_YinSun.pdf). Recovered values lie within 0.1 of an integer. Weeks missing from the Lakeview chart are not filled in. Zeros at AUMC are treated as closures.
- `mesa_az`: households served per week by United Food Bank in Mesa, Arizona, March 2020 to March 2021. City of Mesa open data, datasets p4v3-2bab and mf65-6nx7.

`virginia_monthly_households.csv`: households served per month and locality, January 2019 to June 2021. Virginia Open Data Portal, "Federation of VA Food Banks" datasets (Link2Feed agencies; Blue Ridge Area Food Bank).

These are people served, not latent need. Demand that was turned away is not recorded.
