#!/usr/bin/env python3
"""
Reproducible downloader for official US federal food-access, longitudinal SNAP retailer,
and Census Bureau geographic coordinate datasets used in this study:

1. USDA ERS (2026) 2025 SNAP-authorized Retailer Access Map (SRAM) Data (released July 2026)
2. USDA ERS (2021) 2019 Large Retailer Access Map (LRAM / FARA) Data
3. USDA FNA (2026) Historical SNAP Retailer Locator Data (2005-2025, STARS)
4. US Census Bureau (2020) National Census Tract Gazetteer (exact tract centroids & land area)
"""

from __future__ import annotations

import zipfile
from pathlib import Path
import requests

RAW_DIR = Path("data/raw")

SOURCES = [
    {
        "name": "USDA ERS 2025 SRAM Data",
        "url": "https://www.ers.usda.gov/media/29395/2025-snap-authorized-retailer-access-map-sram-data.zip",
        "zip_name": "sram_2025.zip",
        "extract_dir": "sram_2025",
    },
    {
        "name": "USDA ERS 2019 LRAM Data",
        "url": "https://www.ers.usda.gov/media/5627/2019-large-retailer-access-map-lram-formerly-known-as-the-food-access-research-atlas-fara-data.zip",
        "zip_name": "lram_2019.zip",
        "extract_dir": "lram_2019",
    },
    {
        "name": "USDA FNA Historical SNAP Retailer Data (2005-2025)",
        "url": "https://www.fna.usda.gov/sites/default/files/resource-files/snap-retailer-locator-data2005-2025.zip",
        "zip_name": "snap_retailers_2005_2025.zip",
        "extract_dir": "snap_retailers",
    },
    {
        "name": "US Census 2020 Tract Gazetteer",
        "url": "https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2020_Gazetteer/2020_Gaz_tracts_national.zip",
        "zip_name": "gaz_tracts_2020.zip",
        "extract_dir": "gaz_tracts_2020",
    },
]


def download_and_extract() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for src in SOURCES:
        zip_path = RAW_DIR / src["zip_name"]
        extract_path = RAW_DIR / src["extract_dir"]
        if not zip_path.exists():
            print(f"[DOWNLOAD] {src['name']} -> {zip_path}")
            with requests.get(src["url"], stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(zip_path, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
        else:
            print(f"[CACHED]   {src['name']} ({zip_path.stat().st_size / 1e6:.2f} MB)")

        if not extract_path.exists() or not any(extract_path.iterdir()):
            print(f"[EXTRACT]  {zip_path} -> {extract_path}")
            extract_path.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(extract_path)


if __name__ == "__main__":
    download_and_extract()
