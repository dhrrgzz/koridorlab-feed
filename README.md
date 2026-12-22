# KoridorLab v1 — Automated Wildfire Spread & Triage Feed (Türkiye)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25508192.svg)](https://doi.org/10.5281/zenodo.25508192)
[![Live Feed Workflow](https://github.com/dhrrgzz/koridorlab-feed/actions/workflows/update-feed.yml/badge.svg)](https://github.com/dhrrgzz/koridorlab-feed/actions/workflows/update-feed.yml)
[![Platform](https://img.shields.io/badge/Platform-koridorlab.com-C84B1F)](https://koridorlab.com)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-4A6B5D.svg)](https://creativecommons.org/licenses/by/4.0/)

**KoridorLab v1** is an experimental open-data, CPU-deployable system for **12-hour wildfire spread** and **first-pass thermal anomaly triage** across Türkiye. The corrected preprint is v1.1; the frozen models are still v1.

Every **3 hours**, a GitHub Actions CPU runner ingests near-real-time satellite thermal detections (**NASA FIRMS `VIIRS_NOAA20_NRT`**) and 6-hour fire-weather forecasts (**Open-Meteo**), filters cross-border detections and **583 persistent heat cells (1 km², mostly industrial)**, runs frozen **LightGBM** + **17-channel Attention U-Net (8.09 MB ONNX)** models over a 375 m national terrain/fuel grid, and publishes GeoJSON model-score corridors consumed directly by [**koridorlab.com**](https://koridorlab.com).

> **Türkçe Özet:** KoridorLab v1, Türkiye için tamamen açık uydu ve meteoroloji verileriyle eğitilmiş, sunucu maliyetsiz, CPU üzerinde yaklaşık 3 saatte bir çalışan deneysel 12 saatlik yangın yayılım koridoru ve termal anomali ayrıştırma (orman / anız / sanayi) motorudur.

---

## Live JSON Endpoints

All public outputs are served directly via GitHub Raw (CORS-friendly, no API key required):

| Endpoint | Description | Update Cadence |
| :--- | :--- | :--- |
| [`public/live_feed.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/live_feed.json) | Active filtered Türkiye thermal clusters + 12h spread corridor polygons | Every 3 hours (automated) |
| [`public/archive_2025_demo.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/archive_2025_demo.json) | Curated 2025 summer blind-test archive (for off-season map exploration) | Frozen v1 release |
| [`public/audit_2025.json`](https://raw.githubusercontent.com/dhrrgzz/koridorlab-feed/main/public/audit_2025.json) | v1.0 test summary, kept as released. Its "nocturnal" group and gains over hand-set baselines are superseded by the v1.1 preprint | Frozen v1 release |

---

## 2025 Test Results (v1.1 preprint)

Trained on 2012–2022 archives (spread patches from 2016), tuned on 2023–2024, tested on 2025 with S-NPP VIIRS and ERA5-Land. Brackets are 95% bootstrap intervals. The v1.1 analyses reuse the 2025 test year and are not a new blind test.

### Event triage (LightGBM, 10,672 events)

| Target | Thermal-only baseline PR-AUC | LightGBM PR-AUC, no leak | ROC-AUC |
| :--- | :---: | :---: | :---: |
| Escape ≥ 50 ha (393 positives) | 0.369 | 0.467 (0.378–0.530) | 0.893 |
| Day-and-night persistence (133 positives) | 0.284 | 0.319 (0.172–0.444), gain not clear | 0.915 |

The released LightGBM files are the v1.0 models. Their training used `ag_frac` computed from all detections of an event, including later ones, which raised the v1.0 scores to 0.534 and 0.354. The scores above come from refitted models.

### 12-hour spread (Attention U-Net v1, 2,164 patches)

| Group | Tuned wind baseline | U-Net new-pixel PR-AUC | Ratio |
| :--- | :---: | :---: | :---: |
| All patches | 0.024 | 0.043 | 1.8× (1.4–2.4) |
| Fires that continued (742) | 0.039 | 0.058 | 1.5× (1.1–1.9) |

**Withdrawn from v1.0:** the 4.11× "nocturnal window" gain, the 3.35× headline gain (measured against a hand-set baseline) and the 3.34× burned-area factor.

### Live feed limits

- The live feed uses NOAA-20 detections and Open-Meteo forecasts. Its accuracy has **not** been measured; the 2025 scores should not be assumed to hold.
- Since feed schema 1.1, live inputs follow the training definitions more closely: nominal/high-confidence detections, 1.5 km linking, first-pass features, recurrent-agriculture cells, component-wise wind averaging and roughly 0–7 cm soil moisture.
- `effis_calibrated_median` and `effis_iqr` remain only for older clients and now repeat the raw VIIRS pixel area.
- Detections within 1.5 km of a persistent heat cell are removed, so a real fire near such a site can be missed.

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
│   ├── industrial_mask.csv                # 583 persistent heat cells (1.5 km exclusion)
│   ├── recurring_ag_cells.csv             # 22,080 recurrent cells learned from 2012–2022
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
> Atican, F. (2026). *KoridorLab v1.1: An Open-Data Audit and Experimental CPU-Deployable System for 12-Hour Wildfire Spread and Thermal-Anomaly Triage in Türkiye*. Zenodo. https://doi.org/10.5281/zenodo.25508192

**BibTeX:**
```bibtex
@misc{atican2026koridorlab,
  author       = {Atican, Fehmi},
  title        = {{KoridorLab v1.1: An Open-Data Audit and Experimental CPU-Deployable System for 12-Hour Wildfire Spread and Thermal-Anomaly Triage in Türkiye}},
  month        = dec,
  year         = 2026,
  publisher    = {Zenodo},
  version      = {1.1.0},
  doi          = {10.5281/zenodo.25508192},
  url          = {https://doi.org/10.5281/zenodo.25508192}
}
```

---

## Disclaimer & Open-Data Licenses

> **Operational Disclaimer:** KoridorLab is an experimental open-data scientific research layer. It must **never** be used as a sole basis for firefighting command, dispatch, or evacuation decisions. Official directives from **OGM (General Directorate of Forestry)**, **AFAD**, and **112** remain the sole emergency authorities in Türkiye.

* **Code & Model Release:** CC BY 4.0 (Fehmi Atican)
* **Upstream Data Sources:** NASA FIRMS (Public Domain), Copernicus ERA5-Land & DEM GLO-30 (Copernicus Open License), Copernicus EFFIS (EU / JRC), ESA WorldCover (CC BY 4.0), Open-Meteo (CC BY 4.0).
