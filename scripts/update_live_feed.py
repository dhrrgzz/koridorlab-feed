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
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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

# Yinelenen tarım hücreleri (2012-2022, 1 km): eğitimdeki ag_frac tanımı
ag_df = pd.read_csv(ASSETS_DIR / "recurring_ag_cells.csv")
ag_cells = set(zip(ag_df["cell_x"], ag_df["cell_y"]))

# 2) NASA FIRMS (NOAA-20 VIIRS NRT — S-NPP 2 Kasım 2026'da durdurulduğu için güncel sensör)
# FIRMS "1 gün"ü UTC takvim günü sayar; gece yarısından sonra harita boşalmasın diye 2 gün istenip son 24 saat seçilir
req_days = 2 if LOOKBACK_D == 1 else LOOKBACK_D
url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{FIRMS_KEY}/VIIRS_NOAA20_NRT/{TR_BBOX}/{req_days}"
resp = requests.get(url, timeout=30)
resp.raise_for_status()
txt = resp.text.strip()
if txt.startswith("Invalid") or (txt and "latitude" not in txt.splitlines()[0].lower()):
    raise ValueError(f"FIRMS API hatası: {txt[:200]}")
df = pd.read_csv(StringIO(txt)) if txt else pd.DataFrame()

if not df.empty and LOOKBACK_D == 1:
    acq = pd.to_datetime(df["acq_date"].astype(str) + " " + df["acq_time"].astype(str).str.zfill(4), format="%Y-%m-%d %H%M", utc=True)
    df = df[acq >= pd.Timestamp.now(tz="UTC") - pd.Timedelta(hours=24)].copy().reset_index(drop=True)

n_raw = len(df)
n_out_tr = 0
n_ind = 0

if not df.empty:
    # Eğitimde yalnız nominal ve yüksek güvenli tespitler kullanıldı
    df = df[df["confidence"].astype(str).str.lower().str[0].isin(["n", "h"])].copy().reset_index(drop=True)
n_low_conf = n_raw - len(df)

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

# Tek bir hava isteğinin zaman aşımı bütün güncellemeyi durdurmasın; hata sürerse yine de yükselir
http = requests.Session()
http.mount("https://api.open-meteo.com", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))

def fetch_open_meteo(lat, lon):
    resp = http.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": round(lat, 4), "longitude": round(lon, 4),
            "hourly": "temperature_2m,dew_point_2m,wind_speed_10m,wind_direction_10m,soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm",
            "wind_speed_unit": "ms", "forecast_hours": 6, "timezone": "UTC",
        },
        timeout=15,
    )
    resp.raise_for_status()
    r = resp.json()["hourly"]
    t_c   = float(np.nanmean(r["temperature_2m"]))
    td_c  = float(np.nanmean(r["dew_point_2m"]))
    # Rüzgâr yönü derece olarak ortalanamaz (350° ile 10° → 180° çıkar); bileşenler ortalanır
    spd = np.array(r["wind_speed_10m"], dtype=float)
    rad = np.radians(np.array(r["wind_direction_10m"], dtype=float))
    u10, v10 = float(np.nanmean(-spd * np.sin(rad))), float(np.nanmean(-spd * np.cos(rad)))
    w_spd = math.hypot(u10, v10)
    # Eğitimdeki ERA5-Land 0-7 cm katmanına derinlik ağırlıklı yaklaşım
    layers = [(1, "soil_moisture_0_to_1cm"), (2, "soil_moisture_1_to_3cm"), (4, "soil_moisture_3_to_9cm")]
    sm = [(w, np.mean([v for v in r.get(k, []) if v is not None])) for w, k in layers if any(v is not None for v in r.get(k, []))]
    swvl = float(sum(w * v for w, v in sm) / sum(w for w, _ in sm)) if sm else 0.15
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
    pairs = cKDTree(pts).query_pairs(r=1500.0)  # eğitimdeki olay bağlama mesafesi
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
        # Eğitimde 15. kanal: adımın ilk tespiti + 6 saat, 17:00-04:59 UTC (gerçek gece bayrağı değildir)
        mid_h = (g_now["dt"].min() + pd.Timedelta(hours=6)).hour
        window_flag = 1.0 if (mid_h >= 17 or mid_h <= 4) else 0.0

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
        X[0, 15] = window_flag
        X[0, 16] = np.exp(-distance_transform_edt(~(m0 > 0.5)) / 8.0)

        sp_log, aux_log = ort_sess.run(None, {"input_patch": X})
        prob_map = 1.0 / (1.0 + np.exp(-(sp_log[0, 0] / T_CAL + B_CAL)))
        p_surv_unet = float(1.0 / (1.0 + math.exp(-float(aux_log[0, 0]))))

        fmask = m0 > 0.5
        f_tree, f_shrub, f_crop = float(X[0, 5][fmask].mean()), float(X[0, 6][fmask].mean()), float(X[0, 7][fmask].mean())
        f_urb = float(X[0, 8][24:40, 24:40].mean())

        # LightGBM yalnız ilk 2 saatin tespitleriyle ve merkez çevresindeki 3x3 / 9x9 hücreyle eğitildi
        g1 = g[g["dt"] <= g["dt"].min() + pd.Timedelta(hours=2)]
        c1 = int(np.clip(round((float(g1["x_m"].mean()) - xmin) / res_m), 4, W_grid - 5))
        r1c = int(np.clip(round((ymax - float(g1["y_m"].mean())) / res_m), 4, H_grid - 5))
        around = lambda k, h: float(static[k][r1c - h:r1c + h + 1, c1 - h:c1 + h + 1].mean())
        first_night = int((g1["daynight"] == "N").mean() >= 0.5)
        ag_frac = float(np.mean([(int(x // 1000), int(y // 1000)) in ag_cells for x, y in zip(g1["x_m"], g1["y_m"])]))
        n_px1 = len(set(zip((g1["x_m"] // 375).astype(int), (g1["y_m"] // 375).astype(int))))
        month = g1["dt"].min().month
        wsa1 = met["u10"] * float(static["dz_dx"][r1c, c1]) + met["v10"] * float(static["dz_dy"][r1c, c1])

        lgb_row = np.array([[
            len(g1), n_px1, float(g1["frp"].sum()), float(g1["frp"].max()),
            float(g1["frp"].mean()), float(g1["bright_ti4"].max()), first_night,
            ag_frac, math.sin(2*math.pi*month/12.0), math.cos(2*math.pi*month/12.0),
            met["t_c"], met["rh"], met["vpd"], met["swvl1"], met["u10"], met["v10"], met["w_spd"],
            float(static["dem"][r1c, c1]), float(static["slope"][r1c, c1]), wsa1,
            around("frac_tree", 1), around("frac_shrub", 1), around("frac_crop", 1), around("frac_urban", 4),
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
                    "is_night_window": bool(g_now.loc[g_now["dt"].idxmax(), "daynight"] == "N"),
                },
                "area_estimate_ha": {
                    "viirs_raw": round(raw_ha, 1),
                    # 3,34 katsayısı v1.1'de geri çekildi. Alan adları eski istemciler için duruyor, değer ham alandır.
                    "effis_calibrated_median": round(raw_ha, 1),
                    "effis_iqr": [round(raw_ha, 1), round(raw_ha, 1)],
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
        "schema_version": "1.1-live",
        "updated_utc": now_utc.isoformat(),
        "sensor": "VIIRS_NOAA20_NRT",
        "model": "KoridorLab v1 (Attention U-Net 17ch ONNX + LightGBM)",
        "pipeline_filter_stats": {
            "raw_firms_detections": n_raw,
            "filtered_low_confidence": n_low_conf,
            "filtered_outside_turkey": n_out_tr,
            "filtered_industrial_583": n_ind,
            "active_fire_clusters": n_pts,
        },
        "disclaimer_tr": "Açık uydu verisine dayalı deneysel bilimsel tahmin katmanıdır. Resmî ihbar ve tahliye kararları için yalnızca OGM / AFAD / 112 esas alınmalıdır.",
        "area_note": "Alanlar ham VIIRS piksel alanıdır; EFFIS düzeltme katsayısı (3,34) v1.1'de geri çekildi.",
        "live_audit_summary": {
            "source": "10.5281/zenodo.25508192 (2025 S-NPP testi; canlı NOAA-20 akışı için ölçülmedi)",
            "blind_test_year": 2025,
            "spread_pr_auc": 0.0448, "baseline_pr_auc": 0.0189,
            "new_pixel_pr_auc": 0.0432, "new_pixel_gain_x": 1.78,
            "night_gain_x": 1.45, "roc_auc": 0.9901, "brier_score": 0.00037,
            "lgbm_escape_roc_auc": 0.893, "lgbm_nocturnal_roc_auc": 0.915,
        },
    },
    "features": features,
}
OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
OUT_JSON.write_text(json.dumps(feed, ensure_ascii=False), encoding="utf-8")
print(f"TAMAM | Ham: {n_raw} | Sınır dışı elenen: {n_out_tr} | Sanayi elenen: {n_ind} | Kalan aktif odak: {n_pts} ({len(features)} katman)")
