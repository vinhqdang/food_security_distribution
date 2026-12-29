# Public data behind the parameter values

`fetch.py FOLDER` downloads the raw files, `estimate.py FOLDER` prints the numbers (saved as `estimates.txt`). Raw files are not
kept here. One model period is taken as one day (one ration feeds one person for one day).

| Source | Used for | Terms | Main weakness |
|---|---|---|---|
| Main Roads Western Australia, historic incidents 2016-2019 (ArcGIS layer in `fetch.py`) | days a rural road stays under a flood record: reopening b | CC BY 4.0 | a record's end is when staff closed it; only 19 of 140 rural incidents mention a closure, and those last longer |
| City of Charleston, flood closures since October 2015 (ArcGIS layer in `fetch.py`) | how unequal streets are in closing on a flood day: closing a | no licence stated | city streets and tides; closed for hours, not days; a flood day is a day with at least 5 streets closed, so shares are high by selection |
| GloFAS river discharge through the Open-Meteo flood API, seven floods | rising and falling water: u, v | see Open-Meteo terms | modelled, not gauged; dates and points chosen by hand |
| IOM DTM, sites after Cyclone Idai, daily tracking 2019 (Humanitarian Data Exchange) | site sizes and day-to-day jumps, as a check on g | licence "Other", not checked for redistribution | starts 39 days after landfall, so the first arrivals are missing; 88% of daily figures repeat the day before, and some jumps look like corrections |
| Virginia DOT, HB 1217 report, January 2022, p. 6 | check on b: mean closure 88 hours for flood incidents at places closed more than four times, 2008-2019 | public report | the report itself warns about the quality of the records |

The loss rate of about 1 in 1,000 flights is a parachute-landing figure: "Today in Rwanda, it's around one in a thousand flights" (K. Rinaudo, chief
executive of Zipline, in E. Ackerman, "Zipline emphasizes safety with its delivery drones in preparation for U.S. operations", IEEE Spectrum,
1 March 2019, https://spectrum.ieee.org/zipline-emphasizes-safety-with-its-delivery-drones-in-preparation-for-us-operations). The article does not count lost drones and does not mention weather;
taking the figure as the loss rate in calm weather is our reading. The load of a drone in the model (90 rations) is assumed and is far more than such a small delivery aircraft carries, so rate and load do not come from the same kind of drone.

Not found: a loss rate per flight for relief drones in storms, and headcounts per site in the first days of a flood.
