"""Estimates of the model's transition probabilities per day from public data (see README.md).
python estimate.py FOLDER, after fetch.py FOLDER; needs pandas and openpyxl; downloads river discharge itself."""
import datetime as dt
import glob
import json
import os
import re
import sys
import urllib.request

import numpy as np
import openpyxl
import pandas as pd

F = sys.argv[1]
MONTH = dict(apr=4, april=4, may=5, jun=6, jul=7, aug=8, sep=9, oct=10, nov=11)
EVENTS = {"Taquari-Jacui, Brazil 2024": (-29.95, -51.35, "2024-04-25", "2024-06-05"),
          "Buzi-Pungwe, Mozambique 2019": (-19.9, 34.4, "2019-03-05", "2019-04-10"),
          "Vu Gia-Thu Bon, Viet Nam 2020": (15.88, 108.15, "2020-10-01", "2020-11-20"),
          "Huong, Viet Nam 2020": (16.4, 107.55, "2020-10-01", "2020-11-20"),
          "Gianh, Viet Nam 2020": (17.72, 106.3, "2020-10-01", "2020-11-10"),
          "Red River, Viet Nam 2024": (21.0, 105.9, "2024-09-05", "2024-09-30"),
          "Kabul-Indus, Pakistan 2022": (34.0, 72.0, "2022-07-20", "2022-09-20")}


def rural_reopening():
    """One row per incident ID (the layer repeats an incident for every road segment)."""
    w = pd.DataFrame(json.load(open(os.path.join(F, "wa.json"))))
    f = w[(w.Incident_Type == "Flooding") & w.UTC_END.notna()]
    text = f[["TrafficCondition", "Location", "Description"]].fillna("").agg(" ".join, axis=1)
    f = f.assign(d=(f.UTC_END - f.UTC_Start) / 86400e3, closed=text.str.contains("closed", case=False))
    f = f.assign(closed=f.groupby("ID").closed.transform("any")).drop_duplicates("ID")
    rural = f[f.Operations_Centre != "Metro"]
    rng = np.random.default_rng(1)
    for name, g in (("city", f[f.Operations_Centre == "Metro"]), ("rural", rural),
                    ("rural, text mentions a closure", rural[rural.closed])):
        n = np.ceil(g.d.clip(lower=1e-6)).to_numpy()
        bs = [1 / rng.choice(n, len(n)).mean() for _ in range(1000)]
        print("  %s: n %d, median %.1f days, mean %.1f; P(over within day k | not before), k = 1, 2, 3: %s; first three "
              "days together %.2f; constant daily probability %.2f (95%% %.2f to %.2f)" % (
                  name, len(g), g.d.median(), g.d.mean(), ", ".join(
                      "%.2f" % ((n == k).sum() / max(1, (n >= k).sum())) for k in (1, 2, 3)),
                  (n <= 3).sum() / np.minimum(n, 3).sum(), 1 / n.mean(), *np.quantile(bs, [.025, .975])))


def street_closing():
    d = pd.DataFrame(json.load(open(os.path.join(F, "charleston.json"))))
    d = d[(d.TYPE == "CLOSED") & d.RoadClosureDate.notna() & d.RoadClosureEnd.notna()]
    d = d.assign(s=pd.to_datetime(d.RoadClosureDate, unit="ms"), h=(d.RoadClosureEnd - d.RoadClosureDate) / 3600e3)
    d = d[(d.s > "2015-09-30") & (d.h > 0) & (d.h < 14 * 24)]
    d = d.assign(day=d.s.dt.floor("D"), STREET=d.STREET.str.upper().str.split().str.join(" "))
    n = d.groupby("day").STREET.nunique()
    big = n[n >= 5].index
    p = (d[d.day.isin(big)].groupby("STREET").day.nunique() / len(big)).reindex(d.STREET.unique(), fill_value=0)
    p = p.sort_values(ascending=False)
    print("  %d closures, %d streets, %d days with at least 5 streets closed; hours closed 10/50/90%%: %s" % (
        len(d), len(p), len(big), d.h.quantile([.1, .5, .9]).round(1).tolist()))
    print("  share of those days a street is closed: ten worst %.2f to %.2f; mean of these %.2f; quantiles 50/90/95%%: %s" % (
        p.iloc[9], p.iloc[0], p.iloc[:10].mean(), p.quantile([.5, .9, .95]).round(2).tolist()))


def water():
    tot = np.zeros((2, 2))
    for k, (la, lo, a, z) in EVENTS.items():
        u = ("https://flood-api.open-meteo.com/v1/flood?latitude=%g&longitude=%g&daily=river_discharge&start_date=%s"
             "&end_date=%s" % (la, lo, a, z))
        q = np.array(json.load(urllib.request.urlopen(u, timeout=40))["daily"]["river_discharge"], float)
        r, c = (np.diff(q) > 0).astype(int), np.zeros((2, 2))
        np.add.at(c, (r[:-1], r[1:]), 1)
        tot += c
        print("  %s: P(rising | falling) %.2f, P(rising | rising) %.2f" % (k, c[0, 1] / c[0].sum(), c[1, 1] / c[1].sum()))
    print("  pooled: %.2f and %.2f, %d day pairs" % (tot[0, 1] / tot[0].sum(), tot[1, 1] / tot[1].sum(), tot.sum()))


def headcounts():
    rows = []
    for f in glob.glob(os.path.join(F, "moz", "*.xlsx")):
        m = re.search(r"(\d+)_([a-z]+)", re.sub("daily_update_|copy-of-|moz_site_dailytracking_", "", os.path.basename(f).lower()))
        day = dt.date(2019, MONTH[m[2]], int(m[1]))
        for ws in openpyxl.load_workbook(f, data_only=True).worksheets:
            r = [list(x) for x in ws.iter_rows(values_only=True)]
            i = next((i for i, x in enumerate(r[:6]) if any(str(c).strip().upper() == "SSID" for c in x)), None)
            if i is None:
                continue
            h = [str(c).strip().lower().replace("_", " ") for c in r[i]]
            p = next(j for j, c in enumerate(h) if c in ("individuals", "total ind"))
            for x in r[i + 1:]:
                if re.fullmatch(r"MOZ_[SR]\d+", str(x[h.index("ssid")]).strip()):
                    v = pd.to_numeric(str(x[p]).replace(",", ""), errors="coerce")
                    rows.append((str(x[h.index("ssid")]).strip(), pd.Timestamp(day), v))
    x = pd.DataFrame(rows, columns=["id", "date", "n"]).dropna().groupby(["id", "date"]).n.max().reset_index()
    x["p"], x["gap"] = x.groupby("id").n.shift(), (x.date - x.groupby("id").date.shift()).dt.days
    y = x[(x.gap == 1) & (x.p > 0) & (x.n > 0)]
    print("  site sizes 10/50/90%%: %s; consecutive-day pairs %d at %d sites; at least doubled %d (%.3f); at most half %d; "
          "unchanged %.3f" % (
        x[x.n > 0].groupby("id").n.median().quantile([.1, .5, .9]).round().tolist(), len(y), y.id.nunique(),
        (y.n >= 2 * y.p).sum(), (y.n >= 2 * y.p).mean(), (y.n <= y.p / 2).sum(), (y.n == y.p).mean()))


for title, fn in (("Rural road reopening, Western Australia 2016-2019", rural_reopening),
                  ("Street closing on flood days, Charleston 2015-2026", street_closing),
                  ("Rising and falling water, modelled daily discharge of seven floods", water),
                  ("Displacement sites after Cyclone Idai, 23 April to 8 November 2019", headcounts)):
    print(title)
    fn()
