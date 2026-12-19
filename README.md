# KoridorLab v1 — Automated Wildfire Spread & Triage Feed (Türkiye)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25419748.svg)](https://doi.org/10.5281/zenodo.25419748)
[![Live Feed Workflow](https://github.com/dhrrgzz/koridorlab-feed/actions/workflows/update-feed.yml/badge.svg)](https://github.com/dhrrgzz/koridorlab-feed/actions/workflows/update-feed.yml)
[![Platform](https://img.shields.io/badge/Platform-koridorlab.com-C84B1F)](https://koridorlab.com)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-4A6B5D.svg)](https://creativecommons.org/licenses/by/4.0/)

**KoridorLab v1** is an open-data reproducibility audit and zero-cost, CPU-deployable dual-engine system for **12-hour directional wildfire spread forecasting** and **first-pass thermal anomaly triage** across Türkiye.

Every **3 hours**, a GitHub Actions CPU runner ingests near-real-time satellite thermal detections (**NASA FIRMS `VIIRS_NOAA20_NRT`**) and 6-hour fire-weather forecasts (**Open-Meteo**), filters cross-border detections and **583 persistent industrial heat sources**, runs frozen **LightGBM** + **17-channel Attention U-Net (8.09 MB ONNX)** models over a 375 m national terrain/fuel grid, and publishes calibrated GeoJSON probability corridors consumed directly by [**koridorlab.com**](https://koridorlab.com).

> **Türkçe Özet:** KoridorLab v1, Türkiye için tamamen açık uydu ve meteoroloji verileriyle eğitilmiş, sunucu maliyetsiz, CPU üzerinde her 3 saatte bir otomatik çalışan 12 saatlik yangın yayılım koridoru ve termal anomali ayrıştırma (orman / anız / sanayi) motorudur.

---

## Live JSON Endpoints

All public outputs are served directly via GitHub Raw (CORS-friendly, no API key required):

| Endpoint | Description | Update Cadence |
| :--- | :--- | :--- |
| [`public/live_feed.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/live_feed.json) | Active filtered Türkiye thermal clusters + calibrated 12h spread corridor polygons | Every 3 hours (automated) |
| [`public/archive_2025_demo.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/archive_2025_demo.json) | Curated 2025 summer blind-test archive (for off-season map exploration) | Frozen v1 release |
| [`public/audit_2025.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/audit_2025.json) | Exact 2025 blind-test benchmark metrics & regime stratifications | Frozen v1 release |

---

## 2025 Blind-Test Benchmark (Strict Chronological Split)

All models were trained strictly on **2016–2022**, validated and calibrated on **2023–2024**, and evaluated untouched on the **2025 blind test year** (homogeneous S-NPP VIIRS 375 m + ERA5-Land + GLO-30 DEM + ESA WorldCover + EFFIS).

### Engine 1: First-Pass Risk Triage (`LightGBM`, $N=10,672$ unseen 2025 events)

| Target (2025 Positives) | Baseline (FRP + Pixels) | **KoridorLab LightGBM** | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: |
| **Escape ≥ 50 ha** ($n=393$) | PR-AUC `0.3691` | **PR-AUC `0.5335` (+44.5%)** | **0.9183** | 0.02380 |
| **Nocturnal Survival** ($n=133$) | PR-AUC `0.2838` | **PR-AUC `0.3540` (+24.7%)** | **0.9261** | 0.00963 |

### Engine 2: 12-Hour Spatial Spread Corridors (`Attention U-Net v1`, $N=2,164$ blind 2025 patches)

| Model | Overall PR-AUC | **New-Pixel PR-AUC ($m_0<0.5$)** | Gain vs. Baseline | ROC-AUC | Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Baseline 1: Isotropic Persistence | 0.0189 | 0.0129 | 1.00× | 0.9306 | 0.00059 |
| Baseline 2: Wind + Fuel Advection | 0.0157 | 0.0118 | 0.91× | 0.9365 | 0.00057 |
| **KoridorLab Attention U-Net v1** | **0.0448** | **0.0432** | **3.35×** | **0.9901** | **0.00037** |

* **Nocturnal Window Highlight ($N=572$):** New-Pixel PR-AUC **`0.0575`** vs. `0.0140` isotropic baseline (**4.11× gain**).
* **Forest / Maquis Highlight ($N=292$):** New-Pixel PR-AUC **`0.0597`** vs. `0.0260` (**2.30× gain**).
* **EFFIS Area Calibration:** Single-satellite VIIRS footprints underestimate EFFIS burned area by a median factor of **3.34×** (IQR: `1.61×–8.82×`).
* **Operational Sensor Transition:** Following NASA's permanent retirement of `VIIRS_SNPP_NRT` on **2 November 2026**, live operational ingestion seamlessly transitioned to **`VIIRS_NOAA20_NRT`**, preserving identical 375 m single-satellite overpass geometry.

---

## Repository Structure

```text
koridorlab-feed/
├── .github/workflows/
│   └── update-feed.yml                    # Automated 3-hour CPU inference workflow
├── assets/
│   ├── koridorlab_unet_v1.onnx            # 8.09 MB single-file CPU Attention U-Net (max diff 2.86e-6)
│   ├── koridorlab_lgbm_escape_50ha.txt    # Frozen LightGBM 50+ ha escape classifier
│   ├── koridorlab_lgbm_nocturnal_survival.txt # Frozen LightGBM nocturnal survival classifier
│   ├── tr_statik_375m.npz                 # 375 m national DEM, slope, gradients & fuel grid (EPSG:3035)
│   ├── industrial_mask.csv                # 583 persistent industrial heat sources (1.5 km exclusion)
│   └── turkey_border.geojson              # Buffered national boundary mask
├── scripts/
│   └── update_live_feed.py                # End-to-end NOAA-20 + Open-Meteo inference & GeoJSON builder
└── public/
    ├── live_feed.json                     # Auto-updated live GeoJSON feed
    ├── archive_2025_demo.json             # 2025 summer blind-test showcase feed
    └── audit_2025.json                    # 2025 blind-test evaluation ledger
```

---

## Citation

If you use the KoridorLab v1 dataset audit, industrial exclusion mask, frozen weights, or live feed schema, please cite the Zenodo preprint:

**APA:**
> Atican, F. (2026). *KoridorLab v1: An Open-Data Reproducibility Audit and CPU-Deployable Dual-Engine System for 12-Hour Wildfire Spread and Thermal Anomaly Triage in Türkiye (2016–2025)*. Zenodo. https://doi.org/10.5281/zenodo.25419748

**BibTeX:**
```bibtex
@misc{atican2026koridorlab,
  author       = {Atican, Fehmi},
  title        = {{KoridorLab v1: An Open-Data Reproducibility Audit and CPU-Deployable Dual-Engine System for 12-Hour Wildfire Spread and Thermal Anomaly Triage in Türkiye (2016--2025)}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.0.0},
  doi          = {10.5281/zenodo.25419748},
  url          = {[https://doi.org/10.5281/zenodo.25419748](https://doi.org/10.5281/zenodo.25419748)}
}
```

---

## Disclaimer & Open-Data Licenses

> **Operational Disclaimer:** KoridorLab is an experimental open-data scientific research layer. It must **never** be used as a sole basis for firefighting command, dispatch, or evacuation decisions. Official directives from **OGM (General Directorate of Forestry)**, **AFAD**, and **112** remain the sole emergency authorities in Türkiye.

* **Code & Model Release:** CC BY 4.0 (Fehmi Atican)
* **Upstream Data Sources:** NASA FIRMS (Public Domain), Copernicus ERA5-Land & DEM GLO-30 (Copernicus Open License), Copernicus EFFIS (EU / JRC), ESA WorldCover (CC BY 4.0), Open-Meteo (CC BY 4.0).
