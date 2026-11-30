#!/usr/bin/env python3
"""
Build empirical food-security ecosystem datasets from official USDA & US Census sources:

1. Nationwide Macro-Empirical Audit (84,119 US 2020 Census Tracts + 703,441 Historical SNAP Retailers):
   - Quantifies the "Hidden Road-Network Food Desert Gap" comparing 2025 USDA SRAM Road-Network
     Driving Distance (`DD_SRAM`) against Straight-Line Euclidean Distance (`SD_SRAM`).
   - Quantifies 20-year longitudinal retail churn (2005-2025) and format composition (full-line
     supermarkets/superstores vs. convenience/combination stores) by state and county.

2. Four Complete-Territory Regional Multi-Echelon Food-Security Ecosystems (730 contiguous tracts):
   - `Baltimore_Urban_MD`: Dense East Coast transit-dependent urban core (Baltimore city, MD; N=198 tracts)
   - `SE_Texas_Gulf_TX`: Sprawling hurricane/flood-prone Sunbelt coast (5 TX Gulf counties; N=283 tracts)
   - `Mississippi_Delta_MS`: Agricultural persistent-poverty rural corridor (18 MS Delta counties; N=117 tracts)
   - `Appalachia_Coalfield_KY`: Mountainous high-tortuosity rural corridor (14 Eastern KY counties; N=132 tracts)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")

REGIONS = {
    "Baltimore_Urban_MD": {
        "state": "Maryland",
        "state_abbr": "MD",
        "counties": ["Baltimore city"],
        "archetype": "Dense Transit-Dependent Urban Core",
        "n_hubs": 3,
        "shock_profile": "urban_inflation_closure",
    },
    "SE_Texas_Gulf_TX": {
        "state": "Texas",
        "state_abbr": "TX",
        "counties": [
            "Galveston County",
            "Brazoria County",
            "Jefferson County",
            "Orange County",
            "Chambers County",
        ],
        "archetype": "Sprawling Flood-Prone Sunbelt Corridor",
        "n_hubs": 4,
        "shock_profile": "coastal_weather_surge",
    },
    "Mississippi_Delta_MS": {
        "state": "Mississippi",
        "state_abbr": "MS",
        "counties": [
            "Bolivar County",
            "Coahoma County",
            "Holmes County",
            "Humphreys County",
            "Issaquena County",
            "Leflore County",
            "Panola County",
            "Quitman County",
            "Sharkey County",
            "Sunflower County",
            "Tallahatchie County",
            "Tunica County",
            "Warren County",
            "Washington County",
            "Yazoo County",
            "Carroll County",
            "Grenada County",
            "Montgomery County",
        ],
        "archetype": "Agricultural Persistent-Poverty Rural",
        "n_hubs": 3,
        "shock_profile": "rural_retail_desertification",
    },
    "Appalachia_Coalfield_KY": {
        "state": "Kentucky",
        "state_abbr": "KY",
        "counties": [
            "Pike County",
            "Floyd County",
            "Perry County",
            "Harlan County",
            "Letcher County",
            "Bell County",
            "Breathitt County",
            "Clay County",
            "Knott County",
            "Knox County",
            "Leslie County",
            "Magoffin County",
            "Martin County",
            "Whitley County",
        ],
        "archetype": "Mountainous High-Tortuosity Rural",
        "n_hubs": 3,
        "shock_profile": "mountain_road_isolation",
    },
}

FULL_LINE_TYPES = {"Supermarket", "Super Store", "Large Grocery Store"}
LIMITED_ASSORTMENT_TYPES = {"Convenience Store", "Combination Grocery/Other", "Small Grocery Store"}


def normalize_county_key(s: pd.Series) -> pd.Series:
    return (
        s.astype(str)
        .str.upper()
        .str.replace(r"\s+COUNTY$|\s+PARISH$|\s+BOROUGH$|\s+CENSUS AREA$", "", regex=True)
        .str.replace(r"\s+CITY$", " CITY", regex=True)
        .str.replace(r"[^A-Z0-9 ]", "", regex=True)
        .str.strip()
    )


def haversine_miles(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in statute miles."""
    r_miles = 3958.7613
    phi1 = np.radians(lat1)
    phi2 = np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_miles * np.arcsin(np.clip(np.sqrt(a), 0.0, 1.0))


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    reg_dir = PROC_DIR / "regions"
    reg_dir.mkdir(parents=True, exist_ok=True)

    print("[1/4] Loading USDA 2025 SRAM (General, Driving Distance, Straight-Line) & 2020 Census Gazetteer...")
    gen = pd.read_csv(
        RAW_DIR / "sram_2025/SRAM General Tract Characteristics Data.csv",
        encoding="latin1",
    )
    dd_cols = [
        "CensusTract20",
        "DD_SRAM_LILATracts_1And10",
        "DD_SRAM_LILATracts_halfAnd10",
        "DD_SRAM_LILATracts_1And20",
        "DD_SRAM_LILATracts_Vehicle",
        "DD_SRAM_HUNVFlag",
        "DD_SRAM_LA1and10",
        "DD_SRAM_LAPOP1_10",
        "DD_SRAM_LAPOP05_10",
        "DD_SRAM_LALOWI1_10",
        "DD_SRAM_LALOWI05_10",
        "DD_SRAM_lapophalf",
        "DD_SRAM_lapophalfshare",
        "DD_SRAM_lalowihalf",
        "DD_SRAM_lalowihalfshare",
    ]
    sl_cols = [
        "CensusTract20",
        "SD_SRAM_LILATracts_1And10",
        "SD_SRAM_LILATracts_halfAnd10",
        "SD_SRAM_LILATracts_1And20",
        "SD_SRAM_LILATracts_Vehicle",
        "SD_SRAM_HUNVFlag",
        "SD_SRAM_LA1and10",
        "SD_SRAM_LAPOP1_10",
        "SD_SRAM_LAPOP05_10",
        "SD_SRAM_LALOWI1_10",
        "SD_SRAM_LALOWI05_10",
        "SD_SRAM_lapophalf",
        "SD_SRAM_lapophalfshare",
        "SD_SRAM_lalowihalf",
        "SD_SRAM_lalowihalfshare",
    ]
    dd = pd.read_csv(RAW_DIR / "sram_2025/SRAM Driving Distance Data.csv", encoding="latin1", usecols=dd_cols)
    sl = pd.read_csv(RAW_DIR / "sram_2025/SRAM Straight Line Distance Data.csv", encoding="latin1", usecols=sl_cols)

    gaz = pd.read_csv(
        RAW_DIR / "gaz_tracts_2020/2020_Gaz_tracts_national.txt",
        sep="\t",
        dtype={"GEOID": "int64"},
    )
    gaz.columns = [c.strip() for c in gaz.columns]
    gaz = gaz.rename(columns={"GEOID": "CensusTract20", "USPS": "StateAbbr"})

    tracts = (
        gen.merge(dd, on="CensusTract20", how="inner")
        .merge(sl, on="CensusTract20", how="inner")
        .merge(gaz[["CensusTract20", "StateAbbr", "ALAND_SQMI", "INTPTLAT", "INTPTLONG"]], on="CensusTract20", how="left")
    )

    numeric_fill_cols = [
        "POP2020", "OHU2020", "PovertyRate", "MedianFamilyIncome", "TractLOWI",
        "TractKids", "TractSeniors", "TractBlack", "TractHispanic", "TractHUNV", "TractSNAP",
        "DD_SRAM_LILATracts_1And10", "SD_SRAM_LILATracts_1And10",
        "DD_SRAM_LILATracts_halfAnd10", "SD_SRAM_LILATracts_halfAnd10",
        "DD_SRAM_LILATracts_Vehicle", "SD_SRAM_LILATracts_Vehicle",
        "DD_SRAM_LAPOP1_10", "SD_SRAM_LAPOP1_10",
        "DD_SRAM_LALOWI1_10", "SD_SRAM_LALOWI1_10",
        "DD_SRAM_LAPOP05_10", "SD_SRAM_LAPOP05_10",
        "DD_SRAM_lapophalfshare", "SD_SRAM_lapophalfshare",
    ]
    for col in numeric_fill_cols:
        tracts[col] = pd.to_numeric(tracts[col], errors="coerce").fillna(0.0)

    # Hidden road-network food desert indicator: SD says accessible (0), Road Driving Distance says LILA (1)
    tracts["Hidden_Road_LILA_1And10"] = (
        (tracts["DD_SRAM_LILATracts_1And10"] == 1) & (tracts["SD_SRAM_LILATracts_1And10"] == 0)
    ).astype(int)

    # Tract-level Road-to-Euclidean Access Impedance Ratio (>= 1.0)
    # Derived directly from the empirical ratio of low-access share under road network vs straight-line
    dd_share = np.clip(tracts["DD_SRAM_lapophalfshare"].to_numpy() / 100.0 if tracts["DD_SRAM_lapophalfshare"].max() > 1.5 else tracts["DD_SRAM_lapophalfshare"].to_numpy(), 0.01, 1.0)
    sd_share = np.clip(tracts["SD_SRAM_lapophalfshare"].to_numpy() / 100.0 if tracts["SD_SRAM_lapophalfshare"].max() > 1.5 else tracts["SD_SRAM_lapophalfshare"].to_numpy(), 0.01, 1.0)
    dd_pop10 = tracts["DD_SRAM_LAPOP05_10"].to_numpy() + 50.0
    sd_pop10 = tracts["SD_SRAM_LAPOP05_10"].to_numpy() + 50.0
    raw_ratio = np.maximum(dd_share / sd_share, dd_pop10 / sd_pop10)
    tracts["Road_Tortuosity_Factor"] = np.clip(1.15 + 0.45 * np.log1p(np.maximum(raw_ratio - 1.0, 0.0)), 1.15, 2.35)

    print("[2/4] Loading USDA FNA Historical SNAP Retailers (2005-2025) & computing churn hazards...")
    snap = pd.read_csv(
        RAW_DIR / "snap_retailers/Historical SNAP Retailer Locator Data 2005-2025.csv",
        encoding="latin1",
        low_memory=False,
    )
    snap.columns = [c.strip().lstrip("ï»¿\ufeff") for c in snap.columns]
    snap["Store Type"] = snap["Store Type"].astype(str).str.strip()
    snap["State"] = snap["State"].astype(str).str.strip().str.upper()
    snap["County_Norm"] = normalize_county_key(snap["County"])
    end_str = snap["End Date"].astype(str).str.strip()
    snap["Is_Active_2025"] = end_str.isin(["", "nan", "None"]).astype(int)
    snap["Is_Exited"] = 1 - snap["Is_Active_2025"]
    snap["Auth_Year"] = pd.to_datetime(snap["Authorization Date"], errors="coerce").dt.year
    snap["End_Year"] = pd.to_datetime(snap["End Date"], errors="coerce").dt.year
    snap["Is_Full_Line"] = snap["Store Type"].isin(FULL_LINE_TYPES).astype(int)
    snap["Is_Limited_Assortment"] = snap["Store Type"].isin(LIMITED_ASSORTMENT_TYPES).astype(int)
    snap["Active_Full_Line"] = snap["Is_Active_2025"] * snap["Is_Full_Line"]
    snap["Active_Limited"] = snap["Is_Active_2025"] * snap["Is_Limited_Assortment"]
    snap["Latitude"] = pd.to_numeric(snap["Latitude"], errors="coerce")
    snap["Longitude"] = pd.to_numeric(snap["Longitude"], errors="coerce")

    # County-level historical churn hazard & format mix
    county_snap = (
        snap.groupby(["State", "County_Norm"], as_index=False)
        .agg(
            total_hist_stores=("Record ID", "count"),
            active_stores_2025=("Is_Active_2025", "sum"),
            exited_stores_total=("Is_Exited", "sum"),
            active_full_line=("Active_Full_Line", "sum"),
            hist_full_line=("Is_Full_Line", "sum"),
            active_limited=("Active_Limited", "sum"),
        )
    )
    county_snap["retail_churn_rate"] = county_snap["exited_stores_total"] / np.maximum(county_snap["total_hist_stores"], 1)
    county_snap["full_line_share_active"] = county_snap["active_full_line"] / np.maximum(county_snap["active_stores_2025"], 1)

    tracts["County_Norm"] = normalize_county_key(tracts["County20"])
    # Adjust Baltimore city key match if needed (SNAP uses BALTIMORE CITY)
    tracts.loc[(tracts["StateAbbr"] == "MD") & (tracts["County20"] == "Baltimore city"), "County_Norm"] = "BALTIMORE CITY"
    snap.loc[(snap["State"] == "MD") & (snap["City"].astype(str).str.upper().str.strip() == "BALTIMORE") & (snap["County_Norm"] == "BALTIMORE"), "County_Norm"] = "BALTIMORE"

    tracts = tracts.merge(
        county_snap[["State", "County_Norm", "total_hist_stores", "active_stores_2025", "active_full_line", "retail_churn_rate", "full_line_share_active"]],
        left_on=["StateAbbr", "County_Norm"],
        right_on=["State", "County_Norm"],
        how="left",
        suffixes=("", "_snap"),
    )
    tracts["retail_churn_rate"] = tracts["retail_churn_rate"].fillna(county_snap["retail_churn_rate"].median())
    tracts["full_line_share_active"] = tracts["full_line_share_active"].fillna(county_snap["full_line_share_active"].median())

    print("[3/4] Writing Nationwide Macro-Empirical Audit summaries...")
    state_audit = (
        tracts.groupby(["State", "StateAbbr"], as_index=False)
        .agg(
            n_tracts=("CensusTract20", "count"),
            pop_2020=("POP2020", "sum"),
            low_income_pop=("TractLOWI", "sum"),
            snap_households=("TractSNAP", "sum"),
            no_vehicle_households=("TractHUNV", "sum"),
            lila_1_10_euclidean=("SD_SRAM_LILATracts_1And10", "sum"),
            lila_1_10_driving=("DD_SRAM_LILATracts_1And10", "sum"),
            hidden_road_lila_tracts=("Hidden_Road_LILA_1And10", "sum"),
            lalowi_pop_euclidean=("SD_SRAM_LALOWI1_10", "sum"),
            lalowi_pop_driving=("DD_SRAM_LALOWI1_10", "sum"),
            mean_retail_churn=("retail_churn_rate", "mean"),
        )
    )
    state_audit["lila_tract_amplification_ratio"] = state_audit["lila_1_10_driving"] / np.maximum(state_audit["lila_1_10_euclidean"], 1)
    state_audit.to_csv(PROC_DIR / "national_audit_by_state.csv", index=False)

    # Urban vs Rural & Tract Population Size Quartile Audit (demonstrating Small-Area DP Noise Vulnerability)
    pop_pos = tracts[tracts["POP2020"] > 100].copy()
    pop_pos["Pop_Quartile"] = pd.qcut(pop_pos["POP2020"], q=4, labels=["Q1_Smallest", "Q2_Small_Mid", "Q3_Mid_Large", "Q4_Largest"])
    # Under Gaussian/Laplace DP with sensitivity Delta=15 households & epsilon=0.5, relative noise CV = sigma_DP / max(TractSNAP, 10)
    sigma_dp_ref = 15.0 / 0.5
    pop_pos["DP_Relative_Noise_CV_eps05"] = sigma_dp_ref / np.maximum(pop_pos["TractSNAP"], 5.0)

    strata_audit = (
        pop_pos.groupby(["Urban", "Pop_Quartile"], observed=False, as_index=False)
        .agg(
            n_tracts=("CensusTract20", "count"),
            mean_pop=("POP2020", "mean"),
            mean_snap_hh=("TractSNAP", "mean"),
            share_lila_euclidean=("SD_SRAM_LILATracts_1And10", "mean"),
            share_lila_driving=("DD_SRAM_LILATracts_1And10", "mean"),
            share_hidden_road_lila=("Hidden_Road_LILA_1And10", "mean"),
            median_dp_noise_cv=("DP_Relative_Noise_CV_eps05", "median"),
            p90_dp_noise_cv=("DP_Relative_Noise_CV_eps05", lambda x: float(np.percentile(x, 90))),
        )
    )
    strata_audit.to_csv(PROC_DIR / "national_strata_dp_impedance_audit.csv", index=False)

    macro_summary = {
        "total_tracts_2020": int(len(tracts)),
        "populated_tracts_gt100": int(len(pop_pos)),
        "total_population_2020": int(tracts["POP2020"].sum()),
        "total_low_income_population": int(tracts["TractLOWI"].sum()),
        "total_snap_households": int(tracts["TractSNAP"].sum()),
        "total_no_vehicle_households": int(tracts["TractHUNV"].sum()),
        "lila_1and10_euclidean_tracts": int(tracts["SD_SRAM_LILATracts_1And10"].sum()),
        "lila_1and10_driving_tracts": int(tracts["DD_SRAM_LILATracts_1And10"].sum()),
        "hidden_road_lila_1and10_tracts": int(tracts["Hidden_Road_LILA_1And10"].sum()),
        "lila_1and10_tract_increase_pct": round(
            100.0 * (tracts["DD_SRAM_LILATracts_1And10"].sum() - tracts["SD_SRAM_LILATracts_1And10"].sum())
            / tracts["SD_SRAM_LILATracts_1And10"].sum(), 2
        ),
        "lila_vehicle_euclidean_tracts": int(tracts["SD_SRAM_LILATracts_Vehicle"].sum()),
        "lila_vehicle_driving_tracts": int(tracts["DD_SRAM_LILATracts_Vehicle"].sum()),
        "lalowi_1and10_pop_euclidean": int(tracts["SD_SRAM_LALOWI1_10"].sum()),
        "lalowi_1and10_pop_driving": int(tracts["DD_SRAM_LALOWI1_10"].sum()),
        "lalowi_1and10_pop_increase_pct": round(
            100.0 * (tracts["DD_SRAM_LALOWI1_10"].sum() - tracts["SD_SRAM_LALOWI1_10"].sum())
            / tracts["SD_SRAM_LALOWI1_10"].sum(), 2
        ),
        "total_historical_snap_retailers_2005_2025": int(len(snap)),
        "active_snap_retailers_2025": int(snap["Is_Active_2025"].sum()),
        "exited_snap_retailers_2005_2025": int(snap["Is_Exited"].sum()),
        "historical_exit_rate_pct": round(100.0 * float(snap["Is_Exited"].mean()), 2),
        "active_full_line_grocers_2025": int(snap["Active_Full_Line"].sum()),
        "active_limited_assortment_2025": int(snap["Active_Limited"].sum()),
    }
    (PROC_DIR / "national_macro_summary.json").write_text(json.dumps(macro_summary, indent=2), encoding="utf-8")
    print("Macro Summary:", json.dumps(macro_summary, indent=2))

    print("[4/4] Constructing 4 complete-territory regional multi-echelon benchmark instances...")
    region_metadata = []
    for reg_id, cfg in REGIONS.items():
        sub = tracts[
            (tracts["State"] == cfg["state"])
            & (tracts["County20"].isin(cfg["counties"]))
            & (tracts["POP2020"] > 100)
            & (tracts["INTPTLAT"].notna())
            & (tracts["INTPTLONG"].notna())
        ].copy()
        sub = sub.sort_values("CensusTract20").reset_index(drop=True)

        # Calibrate empirically grounded weekly food-aid meal-equivalent demand (in 100-lb pallet-equivalents / week)
        # Driven by ACS SNAP households, low-income low-access population, poverty rate, and zero-vehicle households
        snap_hh = np.maximum(sub["TractSNAP"].to_numpy(), 5.0)
        hunv_hh = sub["TractHUNV"].to_numpy()
        lowi_pop = sub["TractLOWI"].to_numpy()
        dd_lalowi = sub["DD_SRAM_LALOWI05_10"].to_numpy()
        urban_flag = sub["Urban"].to_numpy()

        # Baseline weekly supplemental food assistance demand (in 100-lb case equivalents):
        # Each SNAP/food-insecure household relying on pantry/voucher supplementation draws ~0.35 cases/wk,
        # amplified in low-access & zero-vehicle tracts where commercial redemption is impeded.
        access_gap_rate = np.clip(dd_lalowi / np.maximum(lowi_pop, 1.0), 0.0, 1.0)
        hunv_rate = np.clip(hunv_hh / np.maximum(sub["OHU2020"].to_numpy(), 1.0), 0.0, 1.0)
        churn_rate = np.clip(sub["retail_churn_rate"].to_numpy(), 0.2, 0.9)

        base_demand_cases = (
            0.22 * snap_hh
            + 0.045 * lowi_pop * (0.25 + 0.75 * access_gap_rate)
            + 0.18 * hunv_hh
        )
        base_demand_cases = np.clip(base_demand_cases, 6.0, None)

        # Split into Perishable Fresh Produce/Protein (42% target nutritional share) & Shelf-Stable Staples (58%)
        sub["Base_Demand_Total"] = np.round(base_demand_cases, 2)
        sub["Base_Demand_Perishable"] = np.round(0.42 * base_demand_cases, 2)
        sub["Base_Demand_Staple"] = np.round(0.58 * base_demand_cases, 2)

        # Structural Vulnerability & Travel Impedance Weight w_i >= 1.0 (used in CIMO DP3 governance)
        # Combines road-network LILA status, hidden road desert gap, zero-vehicle share, and retail churn hazard
        vuln_score = (
            1.0
            + 0.45 * sub["DD_SRAM_LILATracts_halfAnd10"].to_numpy()
            + 0.35 * sub["Hidden_Road_LILA_1And10"].to_numpy()
            + 0.60 * hunv_rate
            + 0.40 * (churn_rate - 0.50).clip(0.0)
            + 0.25 * (1 - urban_flag)
        )
        sub["Vulnerability_Weight"] = np.round(vuln_score, 4)

        # Empirical demand volatility CV_i: higher in high-churn, high-poverty, zero-vehicle tracts
        demand_cv = np.clip(
            0.16 + 0.18 * (sub["PovertyRate"].to_numpy() / 100.0) + 0.14 * churn_rate + 0.10 * access_gap_rate,
            0.18,
            0.52,
        )
        sub["Demand_Shock_CV"] = np.round(demand_cv, 4)

        # Extract real active commercial retail donors (Supermarkets, Super Stores, Large Groceries) in the region
        cnty_norms = set(normalize_county_key(pd.Series(cfg["counties"])))
        if reg_id == "Baltimore_Urban_MD":
            lat_min, lat_max = sub["INTPTLAT"].min() - 0.08, sub["INTPTLAT"].max() + 0.08
            lon_min, lon_max = sub["INTPTLONG"].min() - 0.08, sub["INTPTLONG"].max() + 0.08
            reg_donors = snap[
                (snap["State"] == cfg["state_abbr"])
                & (snap["Active_Full_Line"] == 1)
                & snap["Latitude"].between(lat_min, lat_max)
                & snap["Longitude"].between(lon_min, lon_max)
            ].copy()
        else:
            reg_donors = snap[
                (snap["State"] == cfg["state_abbr"])
                & (snap["County_Norm"].isin(cnty_norms))
                & (snap["Active_Full_Line"] == 1)
                & snap["Latitude"].notna()
                & snap["Longitude"].notna()
            ].copy()

        # Assign donor surplus capacities by store format (Super Store > Supermarket > Large Grocery)
        format_mult = {"Super Store": 1.45, "Supermarket": 1.00, "Large Grocery Store": 0.60}
        reg_donors["Format_Multiplier"] = reg_donors["Store Type"].map(format_mult).fillna(0.8)
        total_reg_demand = float(sub["Base_Demand_Total"].sum())
        # Ecosystem operates in realistic moderate scarcity: total mean supply covers ~86% of total unconstrained need
        # (matching Feeding America / Sengul Orgut et al. 2016-2023 scarce-supply regime where equity matters!)
        target_supply = 0.86 * total_reg_demand
        if len(reg_donors) > 0:
            raw_weights = reg_donors["Format_Multiplier"].to_numpy()
            reg_donors["Mean_Surplus_Cases"] = np.round(target_supply * 0.55 * raw_weights / raw_weights.sum(), 2)
        else:
            reg_donors["Mean_Surplus_Cases"] = 0.0

        # Place regional Food Bank Distribution / Cross-Docking Hubs via demand-weighted K-means over real coordinates
        coords = sub[["INTPTLAT", "INTPTLONG"]].to_numpy()
        km = KMeans(n_clusters=cfg["n_hubs"], random_state=42, n_init=20)
        km.fit(coords, sample_weight=sub["Base_Demand_Total"].to_numpy())
        hub_centers = km.cluster_centers_

        hubs = pd.DataFrame({
            "Hub_ID": [f"{reg_id}_H{h+1}" for h in range(cfg["n_hubs"])],
            "Region": reg_id,
            "Latitude": np.round(hub_centers[:, 0], 6),
            "Longitude": np.round(hub_centers[:, 1], 6),
        })
        # Assign upstream donors + USDA TEFAP / wholesale allocations to nearest hub
        hub_base_tefap = (0.45 * target_supply) / cfg["n_hubs"]
        donor_to_hub = np.zeros(cfg["n_hubs"])
        if len(reg_donors) > 0:
            d_lat = reg_donors["Latitude"].to_numpy()[:, None]
            d_lon = reg_donors["Longitude"].to_numpy()[:, None]
            h_lat = hubs["Latitude"].to_numpy()[None, :]
            h_lon = hubs["Longitude"].to_numpy()[None, :]
            d_dist = haversine_miles(d_lat, d_lon, h_lat, h_lon)
            nearest_h = np.argmin(d_dist, axis=1)
            reg_donors["Assigned_Hub_ID"] = [f"{reg_id}_H{idx+1}" for idx in nearest_h]
            for h_idx in range(cfg["n_hubs"]):
                donor_to_hub[h_idx] = float(reg_donors.loc[nearest_h == h_idx, "Mean_Surplus_Cases"].sum())

        hubs["TEFAP_Base_Supply"] = np.round(hub_base_tefap, 2)
        hubs["Retail_Donor_Supply"] = np.round(donor_to_hub, 2)
        hubs["Total_Mean_Hub_Supply"] = np.round(hub_base_tefap + donor_to_hub, 2)
        hubs["Cold_Storage_Cap"] = np.round(0.55 * hubs["Total_Mean_Hub_Supply"] * 1.25, 2)

        # Save tract, donor, and hub tables
        keep_tract_cols = [
            "CensusTract20", "State", "StateAbbr", "County20", "Urban", "POP2020", "OHU2020",
            "LowIncomeTracts", "PovertyRate", "MedianFamilyIncome", "TractLOWI", "TractSNAP", "TractHUNV",
            "INTPTLAT", "INTPTLONG", "ALAND_SQMI",
            "SD_SRAM_LILATracts_1And10", "DD_SRAM_LILATracts_1And10",
            "SD_SRAM_LILATracts_halfAnd10", "DD_SRAM_LILATracts_halfAnd10",
            "Hidden_Road_LILA_1And10", "Road_Tortuosity_Factor", "retail_churn_rate",
            "Base_Demand_Total", "Base_Demand_Perishable", "Base_Demand_Staple",
            "Vulnerability_Weight", "Demand_Shock_CV",
        ]
        sub[keep_tract_cols].to_csv(reg_dir / f"{reg_id}_tracts.csv", index=False)
        reg_donors[
            ["Record ID", "Store Name", "Store Type", "City", "State", "County", "Latitude", "Longitude", "Mean_Surplus_Cases", "Assigned_Hub_ID"]
        ].to_csv(reg_dir / f"{reg_id}_donors.csv", index=False)
        hubs.to_csv(reg_dir / f"{reg_id}_hubs.csv", index=False)

        meta = {
            "region_id": reg_id,
            "archetype": cfg["archetype"],
            "state": cfg["state"],
            "n_counties": len(cfg["counties"]),
            "n_tracts": int(len(sub)),
            "population_2020": int(sub["POP2020"].sum()),
            "snap_households": int(sub["TractSNAP"].sum()),
            "no_vehicle_households": int(sub["TractHUNV"].sum()),
            "urban_tract_share": round(float(sub["Urban"].mean()), 3),
            "lila_half10_euclidean": int(sub["SD_SRAM_LILATracts_halfAnd10"].sum()),
            "lila_half10_driving": int(sub["DD_SRAM_LILATracts_halfAnd10"].sum()),
            "lila_1and10_euclidean": int(sub["SD_SRAM_LILATracts_1And10"].sum()),
            "lila_1and10_driving": int(sub["DD_SRAM_LILATracts_1And10"].sum()),
            "hidden_road_lila_tracts": int(sub["Hidden_Road_LILA_1And10"].sum()),
            "active_full_line_donors": int(len(reg_donors)),
            "n_hubs": cfg["n_hubs"],
            "mean_weekly_demand_cases": round(total_reg_demand, 1),
            "mean_weekly_supply_cases": round(float(hubs["Total_Mean_Hub_Supply"].sum()), 1),
            "mean_retail_churn_rate": round(float(sub["retail_churn_rate"].mean()), 3),
            "mean_road_tortuosity": round(float(sub["Road_Tortuosity_Factor"].mean()), 3),
        }
        region_metadata.append(meta)
        print(f"  -> {reg_id:24s}: {meta['n_tracts']:3d} tracts | {meta['active_full_line_donors']:3d} donors | LILA(0.5/10) SL={meta['lila_half10_euclidean']} -> DD={meta['lila_half10_driving']}")

    pd.DataFrame(region_metadata).to_csv(PROC_DIR / "regional_benchmarks_summary.csv", index=False)
    print("\nAll processed empirical benchmarks saved to data/processed/.")


if __name__ == "__main__":
    main()
