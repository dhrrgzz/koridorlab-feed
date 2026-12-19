import os, json, math, requests
from io import StringIO
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import onnxruntime as ort
import lightgbm as lgb
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.spatial import cKDTree
from skimage import measure
from shapely.geometry import shape, Point
from shapely.prepared import prep
from pyproj import Transformer

FIRMS_KEY  = os.environ["FIRMS_MAP_KEY"].strip()
LOOKBACK_D = int(os.environ.get("FIRMS_DAYS", "1"))  # Canlı: 1 gün (24s), test için 5 verilebilir
ASSETS_DIR = Path("assets")
OUT_JSON   = Path("public/live_feed.json")

TR_BBOX = "25.5,35.5,45.0,42.5"
T_CAL, B_CAL = 0.999, -2.000
PATCH_SIZE, HALF = 64, 32
IND_MASK_RADIUS_M = 1500.0  # 583 kalıcı sanayi tesisi için 1.5 km dışlama yarıçapı

to_3035  = Transformer.from_crs("EPSG:4326", "EPSG:3035", always_xy=True)
to_wgs84 = Transformer.from_crs("EPSG:3035", "EPSG:4326", always_xy=True)

# 1) Statik harita, modeller, Türkiye sınırı ve sanayi maskesi
z = np.load(ASSETS_DIR / "tr_statik_375m.npz")
xmin, ymax, res_m = float(z["xmin"]), float(z["ymax"]), float(z["res_m"])
H_grid, W_grid = z["dem"].shape
static = {k: z[k].astype(np.float32) for k in
          ["dem", "slope", "dz_dx", "dz_dy", "frac_tree", "frac_shrub", "frac_crop", "frac_urban"]}

ort_sess = ort.InferenceSession(str(ASSETS_DIR / "koridorlab_unet_v1.onnx"), providers=["CPUExecutionProvider"])
lgb_esc  = lgb.Booster(model_file=str(ASSETS_DIR / "koridorlab_lgbm_escape_50ha.txt"))
lgb_noct = lgb.Booster(model_file=str(ASSETS_DIR / "koridorlab_lgbm_nocturnal_survival.txt"))

tr_data = json.loads((ASSETS_DIR / "turkey_border.geojson").read_text(encoding="utf-8"))
tr_prep = prep(shape(tr_data["features"][0]["geometry"]).buffer(0.03))

ind_df = pd.read_csv(ASSETS_DIR / "industrial_mask.csv")
ind_tree = cKDTree(np.column_stack([ind_df["x_m"].values, ind_df["y_m"].values])) if len(ind_df) > 0 else None

# 2) NASA FIRMS (NOAA-20 VIIRS NRT — S-NPP 2 Kasım 2026'da durdurulduğu için güncel sensör)
url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_KEY}/VIIRS_NOAA20_NRT/{TR_BBOX}/{LOOKBACK_D}"
resp = requests.get(url, timeout=30)
resp.raise_for_status()
txt = resp.text.strip()
if txt.startswith("Invalid") or (txt and "latitude" not in txt.splitlines()[0].lower()):
    raise ValueError(f"FIRMS API hatası: {txt[:200]}")
df = pd.read_csv(StringIO(txt)) if txt else pd.DataFrame()

n_raw = len(df)
n_out_tr = 0
n_ind = 0

if not df.empty:
    # (a) Türkiye sınırı filtresi
    in_tr = [tr_prep.contains(Point(lo, la)) for lo, la in zip(df["longitude"].values, df["latitude"].values)]
    n_out_tr = int(len(df) - sum(in_tr))
    df = df[in_tr].copy().reset_index(drop=True)

if not df.empty:
    xs, ys = to_3035.transform(df["longitude"].values, df["latitude"].values)
    df["x_m"], df["y_m"] = xs, ys
    # (b) 583 kalıcı sanayi tesisi filtresi
    if ind_tree is not None:
        dists, _ = ind_tree.query(np.column_stack([xs, ys]), k=1)
        keep = dists > IND_MASK_RADIUS_M
        n_ind = int((~keep).sum())
        df = df[keep].copy().reset_index(drop=True)

def fetch_open_meteo(lat, lon):
    r = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": round(lat, 4), "longitude": round(lon, 4),
            "hourly": "temperature_2m,dew_point_2m,wind_speed_10m,wind_direction_10m,soil_moisture_0_to_1cm",
            "wind_speed_unit": "ms", "forecast_hours": 6, "timezone": "UTC",
        },
        timeout=15,
    ).json()["hourly"]
    t_c   = float(np.nanmean(r["temperature_2m"]))
    td_c  = float(np.nanmean(r["dew_point_2m"]))
    w_spd = float(np.nanmean(r["wind_speed_10m"]))
    w_dir = float(np.nanmean(r["wind_direction_10m"]))
    sm_vals = [v for v in r.get("soil_moisture_0_to_1cm", []) if v is not None]
    swvl = float(np.mean(sm_vals)) if sm_vals else 0.15
    rad = math.radians(w_dir)
    u10, v10 = -w_spd * math.sin(rad), -w_spd * math.cos(rad)
    es = 0.6108 * math.exp(17.27 * t_c / (t_c + 237.3))
    ea = 0.6108 * math.exp(17.27 * td_c / (td_c + 237.3))
    return {
        "t_c": t_c, "rh": max(0.0, min(100.0, 100.0 * ea / max(es, 1e-6))),
        "vpd": max(0.0, es - ea), "swvl1": swvl, "u10": u10, "v10": v10, "w_spd": w_spd,
    }

def contour_polys(prob_2d, level, px_xmin, px_ymax):
    smooth = gaussian_filter(prob_2d.astype(np.float32), sigma=0.8)
    polys = []
    for cnt in measure.find_contours(smooth, level=level):
        if len(cnt) < 4: continue
        xm = px_xmin + (cnt[:, 1] + 0.5) * res_m
        ym = px_ymax - (cnt[:, 0] + 0.5) * res_m
        lons, lats = to_wgs84.transform(xm, ym)
        ring = [[round(float(lo), 5), round(float(la), 5)] for lo, la in zip(lons, lats)]
        if ring[0] != ring[-1]: ring.append(ring[0])
        if len(ring) >= 4: polys.append([ring])
    return polys

features = []
now_utc = datetime.now(timezone.utc)

if not df.empty:
    df["dt"] = pd.to_datetime(
        df["acq_date"].astype(str) + " " + df["acq_time"].astype(str).str.zfill(4),
        format="%Y-%m-%d %H%M", utc=True
    )
    ref_t = now_utc if LOOKBACK_D == 1 else df["dt"].max()
    df["age_h"] = (ref_t - df["dt"]).dt.total_seconds() / 3600.0

    pts = np.column_stack([df["x_m"].values, df["y_m"].values])
    pairs = cKDTree(pts).query_pairs(r=3000.0)
    parent = list(range(len(df)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb: parent[ra] = rb
    df["cluster"] = [find(i) for i in range(len(df))]

    ACTIVE_H = 14.0 if LOOKBACK_D == 1 else 24.0
    LEVELS = [
        ("low",    0.015, "Olası Yayılım (12s)"),
        ("medium", 0.040, "Orta Risk Koridoru (12s)"),
        ("high",   0.080, "Yüksek Risk Çekirdeği (12s)"),
    ]

    for cid, g in df.groupby("cluster"):
        g_now = g[g["age_h"] <= ACTIVE_H]
        if g_now.empty: continue
        xc_m, yc_m = float(g_now["x_m"].mean()), float(g_now["y_m"].mean())
        cc, rc = int(round((xc_m - xmin) / res_m)), int(round((ymax - yc_m) / res_m))
        r0, r1, c0, c1 = rc - HALF, rc + HALF, cc - HALF, cc + HALF
        if r0 < 0 or r1 > H_grid or c0 < 0 or c1 > W_grid: continue

        px_xmin, px_ymax = xmin + c0 * res_m, ymax - r0 * res_m
        clon, clat = to_wgs84.transform(xc_m, yc_m)
        met = fetch_open_meteo(clat, clon)

        m0 = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        frp0 = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        mprev = np.zeros((PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        for row in g.itertuples(index=False):
            c_i = int(math.floor((row.x_m - px_xmin) / res_m))
            r_i = int(math.floor((px_ymax - row.y_m) / res_m))
            if 0 <= r_i < PATCH_SIZE and 0 <= c_i < PATCH_SIZE:
                if row.age_h <= ACTIVE_H:
                    m0[r_i, c_i] = 1.0
                    frp0[r_i, c_i] = max(frp0[r_i, c_i], math.log1p(max(0.0, float(row.frp))))
                else:
                    mprev[r_i, c_i] = 1.0
        if m0.sum() == 0: continue

        dem, slp = static["dem"][r0:r1, c0:c1], static["slope"][r0:r1, c0:c1]
        wsa = met["u10"] * static["dz_dx"][r0:r1, c0:c1] + met["v10"] * static["dz_dy"][r0:r1, c0:c1]
        is_night = 1.0 if ((now_utc.hour + 6) % 24 >= 17 or (now_utc.hour + 6) % 24 <= 4) else 0.0

        X = np.zeros((1, 17, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        X[0, 0], X[0, 1], X[0, 2] = m0, frp0 / 5.0, mprev
        X[0, 3], X[0, 4] = dem / 3000.0, np.clip(slp, 0.0, 1.0)
        X[0, 5] = static["frac_tree"][r0:r1, c0:c1]
        X[0, 6] = static["frac_shrub"][r0:r1, c0:c1]
        X[0, 7] = static["frac_crop"][r0:r1, c0:c1]
        X[0, 8] = static["frac_urban"][r0:r1, c0:c1]
        X[0, 9], X[0, 10], X[0, 11] = (met["t_c"] - 25.0) / 15.0, met["vpd"] / 5.0, met["swvl1"] * 2.0
        X[0, 12], X[0, 13] = met["u10"] / 10.0, met["v10"] / 10.0
        X[0, 14] = np.clip(wsa / 2.0, -3.0, 3.0)
        X[0, 15] = is_night
        X[0, 16] = np.exp(-distance_transform_edt(~(m0 > 0.5)) / 8.0)

        sp_log, aux_log = ort_sess.run(None, {"input_patch": X})
        prob_map = 1.0 / (1.0 + np.exp(-(sp_log[0, 0] / T_CAL + B_CAL)))
        p_surv_unet = float(1.0 / (1.0 + math.exp(-float(aux_log[0, 0]))))

        fmask = m0 > 0.5
        f_tree, f_shrub, f_crop = float(X[0, 5][fmask].mean()), float(X[0, 6][fmask].mean()), float(X[0, 7][fmask].mean())
        f_urb = float(X[0, 8][24:40, 24:40].mean())

        lgb_row = np.array([[
            len(g_now), int(m0.sum()), float(g_now["frp"].sum()), float(g_now["frp"].max()),
            float(g_now["frp"].mean()), float(g_now["bright_ti4"].mean()), int(is_night),
            f_crop, math.sin(2*math.pi*now_utc.month/12.0), math.cos(2*math.pi*now_utc.month/12.0),
            met["t_c"], met["rh"], met["vpd"], met["swvl1"], met["u10"], met["v10"], met["w_spd"],
            float(dem[32, 32]), float(slp[32, 32]), float(wsa[32, 32]),
            f_tree, f_shrub, f_crop, f_urb,
        ]], dtype=np.float32)

        p_esc_lgb  = float(lgb_esc.predict(lgb_row)[0])
        p_noct_lgb = float(lgb_noct.predict(lgb_row)[0])

        triage = "Orman / Maki" if (f_tree + f_shrub) >= 0.45 else ("Tarım / Anız Adayı" if f_crop >= 0.35 else "Karma / Kıraç")
        raw_ha = int(m0.sum()) * 14.0625
        fid = f"KL-{now_utc.strftime('%Y%m%d')}-{int(cid)}"
        w_to_deg = (math.degrees(math.atan2(met["u10"], met["v10"])) + 360.0) % 360.0

        features.append({
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(float(clon), 5), round(float(clat), 5)]},
            "properties": {
                "fire_id": fid, "layer": "active_fire_point",
                "timestamp_utc": str(g_now["dt"].max()), "triage_class": triage,
                "scores": {
                    "escape_50ha_prob": round(p_esc_lgb, 3),
                    "nocturnal_survival_prob": round(p_noct_lgb, 3),
                    "survive_12h_prob": round(p_surv_unet, 3),
                    "peak_spread_prob": round(float(prob_map.max()), 3),
                    "is_night_window": bool(is_night > 0.5),
                },
                "area_estimate_ha": {
                    "viirs_raw": round(raw_ha, 1),
                    "effis_calibrated_median": round(raw_ha * 3.34),
                    "effis_iqr": [round(raw_ha * 1.61), round(raw_ha * 8.82)],
                },
                "weather": {
                    "temp_c": round(met["t_c"], 1), "vpd_kpa": round(met["vpd"], 2),
                    "soil_moisture_m3m3": round(met["swvl1"], 3),
                    "wind_speed_ms": round(met["w_spd"], 1), "wind_to_deg": round(w_to_deg, 0),
                },
                "fuel_and_wui": {
                    "forest_pct": round(f_tree * 100, 1), "shrub_grass_pct": round(f_shrub * 100, 1),
                    "crop_pct": round(f_crop * 100, 1), "wui_urban_6km_pct": round(f_urb * 100, 2),
                },
            },
        })

        for tier, lvl, label_tr in LEVELS:
            polys = contour_polys(prob_map, lvl, px_xmin, px_ymax)
            if polys:
                features.append({
                    "type": "Feature",
                    "geometry": {"type": "MultiPolygon", "coordinates": polys},
                    "properties": {"fire_id": fid, "layer": "spread_corridor_12h", "risk_tier": tier, "tier_label": label_tr, "prob_threshold": lvl},
                })

n_pts = sum(1 for f in features if f["properties"]["layer"] == "active_fire_point")
feed = {
    "type": "FeatureCollection",
    "metadata": {
        "schema_version": "1.0-live",
        "updated_utc": now_utc.isoformat(),
        "sensor": "VIIRS_NOAA20_NRT",
        "model": "KoridorLab v1 (Attention U-Net 17ch ONNX + LightGBM)",
        "pipeline_filter_stats": {
            "raw_firms_detections": n_raw,
            "filtered_outside_turkey": n_out_tr,
            "filtered_industrial_583": n_ind,
            "active_fire_clusters": n_pts,
        },
        "disclaimer_tr": "Açık uydu verisine dayalı deneysel bilimsel tahmin katmanıdır. Resmî ihbar ve tahliye kararları için yalnızca OGM / AFAD / 112 esas alınmalıdır.",
        "live_audit_summary": {
            "blind_test_year": 2025,
            "spread_pr_auc": 0.0448, "baseline_pr_auc": 0.0189,
            "new_pixel_pr_auc": 0.0432, "new_pixel_gain_x": 3.35,
            "night_gain_x": 4.11, "roc_auc": 0.9901, "brier_score": 0.00037,
            "lgbm_escape_roc_auc": 0.9183, "lgbm_nocturnal_roc_auc": 0.9261,
        },
    },
    "features": features,
}
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(feed, ensure_ascii=False), encoding="utf-8")
print(f"TAMAM | Ham: {n_raw} | Sınır dışı elenen: {n_out_tr} | Sanayi elenen: {n_ind} | Kalan aktif odak: {n_pts} ({len(features)} katman)")
