import os
import io
import json
import base64
import threading
import webbrowser
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats, optimize
from scipy.spatial import ConvexHull, Delaunay
from scipy.spatial.distance import pdist, squareform, cdist
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CSV = os.path.join(BASE_DIR, "Data_Kualitas_Udara_Manado_2026-12-07.csv")

PILIHAN_VARIABEL = [
    'PM2.5 (µg/m³)', 'PM10 (µg/m³)', 'CO (mg/m³)',
    'CO2 (ppm)', 'HCHO (ppm)', 'TVOC (mg/m³)'
]

# Informasi Lengkap Setiap Parameter Kualitas Udara
INFO_PARAMETER = {
    'PM2.5 (µg/m³)': {
        'nama': 'Particulate Matter 2.5 (Debu Halus ≤ 2,5 Mikrometer)',
        'baku_mutu': 55.0,
        'satuan_bm': '55 µg/m³ (PP No. 22 Tahun 2021 - 24 Jam)',
        'sumber': 'Asap knalpot kendaraan bermotor, pembakaran sampah/bahan bakar, dan aktivitas industri.',
        'dampak': 'Karena ukurannya sangat mikroskopis (lebih kecil dari 1/30 diameter rambut manusia), partikel ini dapat menembus jauh ke dalam paru-paru hingga masuk ke aliran darah dan memicu gangguan pernapasan maupun kardiovaskular.'
    },
    'PM10 (µg/m³)': {
        'nama': 'Particulate Matter 10 (Partikel Debu ≤ 10 Mikrometer)',
        'baku_mutu': 75.0,
        'satuan_bm': '75 µg/m³ (PP No. 22 Tahun 2021 - 24 Jam)',
        'sumber': 'Debu jalanan yang terangkat lalu lintas, aktivitas konstruksi bangunan, tanah kering, dan asap pembakaran.',
        'dampak': 'Dapat terhirup masuk ke saluran pernapasan atas hingga bronkus, menyebabkan iritasi tenggorokan, batuk, serta memperparah gejala asma.'
    },
    'CO (mg/m³)': {
        'nama': 'Karbon Monoksida (Carbon Monoxide)',
        'baku_mutu': 10.0,
        'satuan_bm': '10 mg/m³ / 10.000 µg/m³ (PP No. 22 Tahun 2021 - 1 Jam)',
        'sumber': 'Pembakaran tidak sempurna pada mesin kendaraan bermotor berbahan bakar bensin/solar terutama saat kemacetan lalu lintas.',
        'dampak': 'Gas tidak berwarna dan tidak berbau yang mengikat hemoglobin darah jauh lebih kuat daripada oksigen, sehingga dapat menyebabkan pusing, kelelahan, dan berkurangnya suplai oksigen ke otak maupun jantung.'
    },
    'CO2 (ppm)': {
        'nama': 'Karbon Dioksida (Carbon Dioxide)',
        'baku_mutu': 1000.0,
        'satuan_bm': '1.000 ppm (Batas Kenyamanan & Kualitas Udara Ambien/Ruang)',
        'sumber': 'Emisi kendaraan bermotor, pembakaran bahan bakar fosil, aktivitas perkotaan padat, serta respirasi makhluk hidup.',
        'dampak': 'Menjadi indikator utama kepadatan emisi pembakaran dan sirkulasi udara di kawasan perkotaan; konsentrasi tinggi memicu rasa pengap, kantuk, dan penurunan konsentrasi.'
    },
    'HCHO (ppm)': {
        'nama': 'Formaldehida (Formaldehyde)',
        'baku_mutu': 0.1,
        'satuan_bm': '0,1 ppm (Ambang Batas Paparan Udara)',
        'sumber': 'Emisi gas buang kendaraan, asap pembakaran, pelarut kimia, cat, lem bangunan, serta penguapan material sintetis.',
        'dampak': 'Senyawa organik mudah menguap yang dapat menimbulkan iritasi pada mata, hidung, tenggorokan, serta reaksi alergi pernapasan jika terhirup melebihi ambang batas.'
    },
    'TVOC (mg/m³)': {
        'nama': 'Total Volatile Organic Compounds (Total Senyawa Organik Mudah Menguap)',
        'baku_mutu': 0.6,
        'satuan_bm': '0,6 mg/m³ (Standar Kualitas Udara Ambien/Lingkungan)',
        'sumber': 'Penguapan bahan bakar minyak (SPBU/kendaraan), cat, pelarut industri, asap kendaraan, dan aktivitas komersial perkotaan.',
        'dampak': 'Gabungan berbagai gas hidrokarbon/organik di udara yang berkontribusi pada pembentukan kabut asap fotokimia serta dapat menyebabkan sakit kepala dan iritasi saluran pernapasan.'
    }
}

# ==========================================
# MODEL SEMIVARIOGRAM & FITTING AMAN
# ==========================================
def sph_model(h, c0, c, a):
    return np.where(h == 0, 0.0, np.where(h <= a, c0 + c * (1.5*(h/a) - 0.5*(h/a)**3), c0 + c))

def exp_model(h, c0, c, a):
    return np.where(h == 0, 0.0, c0 + c * (1 - np.exp(-3*h/a)))

def gau_model(h, c0, c, a):
    return np.where(h == 0, 0.0, c0 + c * (1 - np.exp(-3*(h/a)**2)))

def safe_fit(model_func, h_in, g_in, n_in, var_s, max_d):
    scale = max(var_s, 1e-10)
    g_norm = g_in / scale
    p0 = [0.7, 0.3, max_d * 0.35]
    bounds = ([0.0, 1e-6, 1e-4], [2.5, 2.5, max_d * 1.5])
    try:
        popt_norm, _ = optimize.curve_fit(
            model_func, h_in, g_norm, p0=p0,
            sigma=1/np.sqrt(n_in), bounds=bounds, maxfev=50000
        )
        return np.array([popt_norm[0] * scale, popt_norm[1] * scale, popt_norm[2]])
    except Exception:
        c0_est = max(0.0, min(g_in[0], scale * 0.8))
        c_est = max(scale * 0.1, scale - c0_est)
        idx_sill = np.argmin(np.abs(g_in - scale))
        a_est = max(h_in[idx_sill], h_in[0])
        return np.array([c0_est, c_est, a_est])

def hitung_loocv(d_mat, vals_in, model_func, params):
    N = len(vals_in)
    preds = np.zeros(N)
    G_full = model_func(d_mat, *params)
    np.fill_diagonal(G_full, 0.0)
    for i in range(N):
        idx = np.arange(N) != i
        m = N - 1
        A = np.ones((m + 1, m + 1))
        A[:m, :m] = G_full[np.ix_(idx, idx)]
        A[m, m] = 0.0
        B = np.append(G_full[idx, i], 1.0)
        try:
            w = np.linalg.solve(A, B)[:m]
        except np.linalg.LinAlgError:
            w = (np.linalg.pinv(A) @ B)[:m]
        preds[i] = np.dot(w, vals_in[idx])
    mse = np.mean((vals_in - preds)**2)
    return mse, np.sqrt(mse)

def fig_to_base64(fig, transparent=False):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0, transparent=transparent, dpi=180)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")

# ==========================================
# TEMPLATE HTML + CSS + LEAFLET WEBGIS
# ==========================================
HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="id">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>WebGIS Ordinary Kriging - Kota Manado</title>
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <style>
        * { box-sizing: border-box; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
        body { margin: 0; background-color: #EEF6FF; color: #1E293B; }
        .navbar {
            background: linear-gradient(135deg, #1D4ED8 0%, #38BDF8 100%);
            color: white; padding: 20px 38px;
            box-shadow: 0 4px 18px rgba(29, 78, 216, 0.22);
            display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
        }
        .navbar h1 { margin: 0; font-size: 24px; letter-spacing: 0.2px; }
        .navbar p { margin: 4px 0 0 0; color: #E0F2FE; font-size: 13.5px; }
        .nav-badge {
            background: rgba(255,255,255,0.2); border: 1px solid rgba(255,255,255,0.35);
            padding: 8px 14px; border-radius: 12px; font-size: 13px; font-weight: 600;
        }
        .container { max-width: 1280px; margin: 20px auto; padding: 0 18px; }
        .card {
            background: #FFFFFF; border-radius: 16px; padding: 20px 24px;
            margin-bottom: 20px; border: 1px solid #DBEAFE;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.06);
        }
        .card h2 {
            margin-top: 0; color: #1E3A8A; font-size: 18px;
            border-bottom: 2px solid #EFF6FF; padding-bottom: 10px;
        }
        .form-grid {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
            gap: 14px; align-items: end;
        }
        label { display: block; font-size: 12.5px; font-weight: 600; color: #1E40AF; margin-bottom: 5px; }
        select, input[type="number"], input[type="text"] {
            width: 100%; padding: 9px 11px; border: 1.5px solid #BFDBFE;
            border-radius: 10px; background: #F8FAFC; color: #0F172A; font-size: 13.5px;
        }
        button {
            background: linear-gradient(135deg, #2563EB, #0284C7);
            color: white; border: none; padding: 10px 16px; border-radius: 10px;
            font-weight: 600; font-size: 13.5px; cursor: pointer; width: 100%;
            box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
        }
        button:hover { background: linear-gradient(135deg, #1D4ED8, #0369A1); }

        /* Kotak Penjelasan Parameter Polutan */
        .param-info-box {
            margin-top: 16px;
            background: linear-gradient(135deg, #EFF6FF 0%, #F0F9FF 100%);
            border: 1px solid #BAE6FD;
            border-left: 5px solid #0284C7;
            border-radius: 12px;
            padding: 14px 18px;
            font-size: 13.5px;
            line-height: 1.55;
        }
        .param-info-title {
            font-weight: 700; color: #1E3A8A; font-size: 15px; margin-bottom: 6px;
            display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
        }
        .param-bm-tag {
            background: #DBEAFE; color: #1D4ED8; padding: 3px 10px;
            border-radius: 8px; font-size: 12px; font-weight: 600;
        }

        .metrics {
            display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 14px;
        }
        .metric-box {
            background: linear-gradient(180deg, #FFFFFF 0%, #F0F9FF 100%);
            border: 1px solid #BAE6FD; border-left: 5px solid #2563EB;
            border-radius: 12px; padding: 14px 16px;
        }
        .metric-box span { font-size: 12.5px; color: #475569; font-weight: 600; }
        .metric-box strong { display: block; font-size: 20px; color: #1D4ED8; margin-top: 4px; }
        .two-col { display: grid; grid-template-columns: 1fr 1.15fr; gap: 20px; }
        @media (max-width: 950px) { .two-col { grid-template-columns: 1fr; } }
        table { width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 13px; }
        th { background-color: #DBEAFE; color: #1E3A8A; text-align: left; padding: 9px; }
        td { padding: 8px 9px; border-bottom: 1px solid #E2E8F0; }
        tr.best-row { background-color: #EFF6FF; font-weight: 700; color: #1D4ED8; }
        .badge-ok { background: #DBEAFE; color: #1E40AF; padding: 6px 12px; border-radius: 8px; display: inline-block; font-weight: 600; font-size: 13px; }
        .badge-warn { background: #FEE2E2; color: #991B1B; padding: 6px 12px; border-radius: 8px; display: inline-block; font-weight: 600; font-size: 13px; }
        img.plot-img { width: 100%; border-radius: 10px; border: 1px solid #E2E8F0; }

        .map-wrapper { position: relative; width: 100%; }
        #map {
            height: 540px; width: 100%; border-radius: 14px;
            border: 2px solid #93C5FD; z-index: 1;
        }
        .map-search-box {
            position: absolute; top: 14px; left: 54px; z-index: 1000;
            width: 310px; max-width: 72%;
        }
        .map-search-box input {
            width: 100%; padding: 10px 14px; border-radius: 12px;
            border: 1.5px solid #93C5FD; background: rgba(255,255,255,0.96);
            box-shadow: 0 4px 12px rgba(15, 23, 42, 0.14);
            font-size: 13.5px; color: #1E293B; outline: none;
        }
        .map-search-box input:focus { border-color: #2563EB; }
        .search-results {
            background: white; border-radius: 10px; margin-top: 4px;
            box-shadow: 0 6px 16px rgba(15,23,42,0.15); border: 1px solid #DBEAFE;
            max-height: 190px; overflow-y: auto; display: none;
        }
        .search-item {
            padding: 8px 12px; font-size: 13px; cursor: pointer;
            border-bottom: 1px solid #F1F5F9; color: #1E3A8A;
        }
        .search-item:hover { background-color: #EFF6FF; }

        .legend-bar {
            display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 10px;
            background: #F8FAFC; border: 1px solid #DBEAFE; border-radius: 10px;
            padding: 10px 14px; margin-top: 10px; font-size: 12.5px; color: #1E3A8A;
        }
        .grad-blue { height: 12px; width: 200px; border-radius: 6px; background: linear-gradient(90deg, #E0F2FE, #38BDF8, #2563EB, #1E3A8A); }
        .grad-aqi  { height: 12px; width: 200px; border-radius: 6px; background: linear-gradient(90deg, #22C55E, #EAB308, #F97316, #EF4444); }
        .map-controls {
            display: flex; gap: 14px; align-items: center; margin-bottom: 10px; flex-wrap: wrap;
            font-size: 13px; color: #1E40AF; font-weight: 600;
        }
    </style>
</head>
<body>
    <div class="navbar">
        <div>
            <h1>💎 WebGIS Estimasi Spasial Kualitas Udara Kota Manado</h1>
            <p>Layering Interpolasi Geostatistik <b>Ordinary Kriging (OK)</b> di Atas Peta Wilayah Administrasi Manado</p>
        </div>
        <div class="nav-badge">🩵 Dataset Kualitas Udara Manado</div>
    </div>

    <div class="container">
        <!-- PANEL PENGATURAN & PENJELASAN PARAMETER -->
        <div class="card">
            <h2>🩵 Pengaturan Parameter & Titik Target Prediksi</h2>
            <form id="krigingForm" method="POST">
                <div class="form-grid">
                    <div>
                        <label>Parameter Kualitas Udara</label>
                        <select name="var_col">
                            {% for v in pilihan_variabel %}
                            <option value="{{ v }}" {% if v == var_col %}selected{% endif %}>{{ v }}</option>
                            {% endfor %}
                        </select>
                    </div>
                    <div>
                        <label>Batas Z-Test Outlier (|Z|)</label>
                        <input type="number" step="0.1" min="2.0" max="3.5" name="z_thresh" value="{{ z_thresh }}">
                    </div>
                    <div>
                        <label>Latitude Target (LU)</label>
                        <input type="number" step="0.000001" id="input_lat" name="target_lat" value="{{ target_lat }}">
                    </div>
                    <div>
                        <label>Longitude Target (BT)</label>
                        <input type="number" step="0.000001" id="input_lon" name="target_lon" value="{{ target_lon }}">
                    </div>
                    <div>
                        <label>Tema Warna Layer Peta</label>
                        <select name="cmap">
                            <option value="blue" {% if cmap == 'blue' %}selected{% endif %}>Biru Estetik (Sky - Royal Blue)</option>
                            <option value="aqi" {% if cmap == 'aqi' %}selected{% endif %}>Indeks Udara (Hijau - Kuning - Merah)</option>
                        </select>
                    </div>
                    <div>
                        <button type="submit">🔍 Proses & Hitung Kriging</button>
                    </div>
                </div>
            </form>

            <!-- KOTAK PENJELASAN PARAMETER YANG DIPILIH -->
            <div class="param-info-box">
                <div class="param-info-title">
                    <span>📘 Mengenal Parameter: {{ info_param.nama }}</span>
                    <span class="param-bm-tag">Baku Mutu Acuan: {{ info_param.satuan_bm }}</span>
                </div>
                <div>• <b>Sumber Utama:</b> {{ info_param.sumber }}</div>
                <div>• <b>Pengaruh & Dampak:</b> {{ info_param.dampak }}</div>
            </div>
        </div>

        <!-- PETA WEBGIS INTERAKTIF DENGAN LAYERING WILAYAH -->
        <div class="card">
            <h2>🗺️ 1. Peta Wilayah Kota Manado & Layer Interpolasi Ordinary Kriging ({{ best_model }})</h2>
            <div class="map-controls">
                <span>Transparansi Layer Kriging:</span>
                <input type="range" id="opacitySlider" min="0.20" max="0.90" step="0.05" value="0.58" style="width:150px;">
                <span id="opacityVal">58%</span>
                <span style="margin-left:auto; color:#0284C7; font-weight:normal;">
                    💡 <i>Ketik nama kelurahan di kotak pencarian peta atau klik langsung di wilayah mana saja.</i>
                </span>
            </div>

            <div class="map-wrapper">
                <div class="map-search-box">
                    <input type="text" id="kelurahanSearch" placeholder="🔍 Cari kelurahan di Manado (mis. Calaca, Sario)...">
                    <div id="searchResults" class="search-results"></div>
                </div>
                <div id="map"></div>
            </div>

            <div class="legend-bar">
                <span><b>Skala {{ var_col }}:</b> &nbsp; Rendah ({{ z_min }})</span>
                <div class="grad-{{ cmap }}"></div>
                <span>Tinggi ({{ z_max }})</span>
                <span>⭕ Titik Sampel Berbingkai Putih (n={{ n_clean }}) &nbsp;|&nbsp; 📍 Pin Target Prediksi</span>
            </div>
        </div>

        <!-- RINGKASAN METRIK & UJI ASUMSI -->
        <div class="card">
            <h2>💠 2. Ringkasan Data & Uji Asumsi Spasial ({{ var_col }})</h2>
            <div class="metrics">
                <div class="metric-box"><span>Titik Sampel Valid</span><strong>{{ n_clean }} titik</strong></div>
                <div class="metric-box"><span>Pencilan (Outlier) Dibuang</span><strong>{{ n_outlier }} titik</strong></div>
                <div class="metric-box"><span>Rata-rata / Variansi</span><strong>{{ mean_val }} / {{ var_val }}</strong></div>
                <div class="metric-box"><span>Model Terbaik (LOOCV)</span><strong>{{ best_model }}</strong></div>
            </div>
            <p style="margin-top:14px; font-size:13.5px;">
                • <b>Uji Normalitas Kolmogorov-Smirnov:</b> D = {{ ks_stat }}, p-value = {{ ks_p }}<br>
                • <b>Uji Stasioneritas (Korelasi Koordinat):</b> r_Latitude = {{ r_lat }} (p = {{ p_lat }}), r_Longitude = {{ r_lon }} (p = {{ p_lon }})
            </p>
        </div>

        <!-- SEMIVARIOGRAM & HASIL PREDIKSI -->
        <div class="two-col">
            <div class="card">
                <h2>📈 3. Fitting Semivariogram & Validasi LOOCV</h2>
                <table>
                    <tr>
                        <th>Model</th><th>Nugget (C0)</th><th>Partial Sill (C)</th>
                        <th>Range (a)</th><th>LOOCV RMSE</th>
                    </tr>
                    {% for row in eval_rows %}
                    <tr class="{% if row.model == best_model %}best-row{% endif %}">
                        <td>{{ row.model }}</td><td>{{ row.c0 }}</td><td>{{ row.c }}</td>
                        <td>{{ row.a }}</td><td>{{ row.rmse }}</td>
                    </tr>
                    {% endfor %}
                </table>
                <br>
                <img class="plot-img" src="data:image/png;base64,{{ img_semiv }}" alt="Grafik Semivariogram">
            </div>

            <div class="card">
                <h2>🔮 4. Hasil Estimasi Titik Target & 5 Tetangga Terdekat</h2>
                <div class="metrics" style="margin-bottom:14px;">
                    <div class="metric-box"><span>Estimasi {{ var_col }}</span><strong>{{ z_est }}</strong></div>
                    <div class="metric-box"><span>Variansi Kriging</span><strong>{{ krig_var }}</strong></div>
                    <div class="metric-box">
                        <span>Baku Mutu ({{ baku_mutu }})</span>
                        <div style="margin-top:6px;">
                            {% if aman %}
                            <span class="badge-ok">✅ Aman</span>
                            {% else %}
                            <span class="badge-warn">⚠️ Melebihi</span>
                            {% endif %}
                        </div>
                    </div>
                </div>
                <table>
                    <tr>
                        <th>Desa/Kelurahan</th><th>Jarak</th><th>Aktual</th><th>Bobot (w_i)</th><th>Z_i × w_i</th>
                    </tr>
                    {% for nb in neighbors %}
                    <tr>
                        <td>{{ nb.desa }}</td><td>{{ nb.dist }}</td><td>{{ nb.val }}</td>
                        <td>{{ nb.w }}</td><td>{{ nb.contrib }}</td>
                    </tr>
                    {% endfor %}
                </table>
            </div>
        </div>
    </div>

    <script>
        var targetLat = {{ target_lat }};
        var targetLon = {{ target_lon }};
        var cmapMode = "{{ cmap }}";
        var zMin = {{ z_min_num }};
        var zMax = {{ z_max_num }};

        // 1. Inisialisasi Peta Wilayah Kota Manado
        var map = L.map('map').setView([1.4820, 124.8550], 12);

        // Basemap Gratis Tanpa Watermark & Tanpa API Key (OpenStreetMap & Esri World Street)
        var osmStandard = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
            attribution: '&copy; OpenStreetMap contributors',
            maxZoom: 19
        });

        var esriStreet = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}', {
            attribution: 'Tiles &copy; Esri &mdash; Source: Esri, HERE, Garmin, OpenStreetMap',
            maxZoom: 19
        });

        osmStandard.addTo(map);

        // 2. Tempelkan Layer Kontur Ordinary Kriging (Sudah Terklip ke Wilayah Daratan Manado)
        var imageBounds = [[{{ lat_min }}, {{ lon_min }}], [{{ lat_max }}, {{ lon_max }}]];
        var krigingOverlay = L.imageOverlay(
            "data:image/png;base64,{{ img_overlay }}",
            imageBounds,
            { opacity: 0.58, interactive: false }
        ).addTo(map);

        // Pewarnaan Titik Sampel Sesuai Tingkat Konsentrasi
        function getPointColor(val) {
            var ratio = (val - zMin) / Math.max(zMax - zMin, 1e-9);
            ratio = Math.max(0, Math.min(1, ratio));
            if (cmapMode === "aqi") {
                if (ratio < 0.35) return "#16A34A";
                if (ratio < 0.65) return "#EAB308";
                if (ratio < 0.82) return "#F97316";
                return "#DC2626";
            } else {
                if (ratio < 0.35) return "#38BDF8";
                if (ratio < 0.65) return "#2563EB";
                if (ratio < 0.82) return "#1D4ED8";
                return "#1E1B4B";
            }
        }

        // 3. Plot Titik Sampel dengan Lingkaran Tepi Putih
        var samplePoints = {{ sample_json | safe }};
        var sampleLayer = L.layerGroup();
        samplePoints.forEach(function(pt) {
            L.circleMarker([pt.lat, pt.lon], {
                radius: 5,
                fillColor: getPointColor(pt.val),
                color: "#FFFFFF",
                weight: 1.5,
                opacity: 1.0,
                fillOpacity: 0.92
            }).bindPopup(
                "<div style='font-size:13px;'>" +
                "<b>Kelurahan: " + pt.desa + "</b><br>" +
                "Koordinat: " + pt.lat.toFixed(5) + ", " + pt.lon.toFixed(5) + "<br>" +
                "{{ var_col }}: <b>" + pt.val + "</b></div>"
            ).addTo(sampleLayer);
        });
        sampleLayer.addTo(map);

        // 4. Pin Marker Lokasi Target
        var targetMarker = L.marker([targetLat, targetLon], { draggable: true }).addTo(map)
            .bindPopup("<b>Titik Target Prediksi</b><br>Estimasi {{ var_col }}: <b>{{ z_est }}</b>")
            .openPopup();

        function updateCoords(lat, lng) {
            document.getElementById('input_lat').value = lat.toFixed(6);
            document.getElementById('input_lon').value = lng.toFixed(6);
            targetMarker.setLatLng([lat, lng]);
        }

        map.on('click', function(e) {
            updateCoords(e.latlng.lat, e.latlng.lng);
        });

        targetMarker.on('dragend', function(e) {
            var pos = targetMarker.getLatLng();
            updateCoords(pos.lat, pos.lng);
        });

        // 5. Pencarian Kelurahan di Pojok Kiri Atas Peta
        var searchInput = document.getElementById('kelurahanSearch');
        var resultsBox = document.getElementById('searchResults');

        var kelurahanMap = {};
        samplePoints.forEach(function(pt) {
            if (!kelurahanMap[pt.desa]) {
                kelurahanMap[pt.desa] = { lat: pt.lat, lon: pt.lon };
            }
        });
        var kelurahanList = Object.keys(kelurahanMap).sort();

        searchInput.addEventListener('input', function() {
            var q = this.value.toLowerCase().trim();
            resultsBox.innerHTML = '';
            if (!q) { resultsBox.style.display = 'none'; return; }

            var matches = kelurahanList.filter(k => k.toLowerCase().includes(q)).slice(0, 8);
            if (matches.length === 0) {
                resultsBox.style.display = 'none';
                return;
            }
            matches.forEach(function(name) {
                var div = document.createElement('div');
                div.className = 'search-item';
                div.textContent = "📍 " + name;
                div.onclick = function() {
                    var loc = kelurahanMap[name];
                    map.setView([loc.lat, loc.lon], 14);
                    updateCoords(loc.lat, loc.lon);
                    searchInput.value = name;
                    resultsBox.style.display = 'none';
                };
                resultsBox.appendChild(div);
            });
            resultsBox.style.display = 'block';
        });

        // Kontrol Layer Peta
        var baseMaps = {
            "Peta Jalan & Wilayah (OpenStreetMap)": osmStandard,
            "Peta Wilayah (Esri World Street)": esriStreet
        };
        var overlayMaps = {
            "Layer Interpolasi Kriging": krigingOverlay,
            "Titik Sampel Pengukuran": sampleLayer
        };
        L.control.layers(baseMaps, overlayMaps).addTo(map);

        // Slider Transparansi Layer
        var slider = document.getElementById('opacitySlider');
        var opVal = document.getElementById('opacityVal');
        slider.addEventListener('input', function() {
            krigingOverlay.setOpacity(this.value);
            opVal.textContent = Math.round(this.value * 100) + "%";
        });
    </script>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    var_col = request.form.get("var_col", "PM2.5 (µg/m³)")
    z_thresh = float(request.form.get("z_thresh", 2.5))
    target_lat = float(request.form.get("target_lat", 1.487500))
    target_lon = float(request.form.get("target_lon", 124.841000))
    cmap_mode = request.form.get("cmap", "blue")

    # Langsung baca dataset dari folder proyek
    df = pd.read_csv(DEFAULT_CSV)

    # 1. Praproses & Z-Test
    df_agg = df.groupby(['Latitude', 'Longitude'], as_index=False).agg({
        'Desa/Kelurahan': 'first',
        var_col: 'mean'
    })
    df_agg['Z_score'] = stats.zscore(df_agg[var_col])
    df_clean = df_agg[df_agg['Z_score'].abs() <= z_thresh].reset_index(drop=True)
    n_outlier = len(df_agg) - len(df_clean)

    data_std = (df_clean[var_col] - df_clean[var_col].mean()) / df_clean[var_col].std(ddof=1)
    ks_stat, ks_p = stats.kstest(data_std, 'norm')
    r_lat, p_lat = stats.pearsonr(df_clean['Latitude'], df_clean[var_col])
    r_lon, p_lon = stats.pearsonr(df_clean['Longitude'], df_clean[var_col])

    # 2. Semivariogram Eksperimental & Fitting Teoritis
    coords = df_clean[['Longitude', 'Latitude']].values
    vals = df_clean[var_col].values
    dists = pdist(coords, metric='euclidean')
    sq_diffs = 0.5 * pdist(vals[:, None], metric='sqeuclidean')

    k = int(round(1 + 3.3 * np.log10(len(df_clean))))
    bins = np.linspace(0, dists.max(), k + 1)
    h_arr, g_arr, n_arr = [], [], []
    for i in range(k):
        mask = (dists >= bins[i]) & (dists <= bins[i+1]) if i == 0 else (dists > bins[i]) & (dists <= bins[i+1])
        h_arr.append(dists[mask].mean())
        g_arr.append(sq_diffs[mask].mean())
        n_arr.append(mask.sum())
    h_arr, g_arr, n_arr = np.array(h_arr), np.array(g_arr), np.array(n_arr)

    var_samp = df_clean[var_col].var()
    popt_sph = safe_fit(sph_model, h_arr, g_arr, n_arr, var_samp, dists.max())
    popt_exp = safe_fit(exp_model, h_arr, g_arr, n_arr, var_samp, dists.max())
    popt_gau = safe_fit(gau_model, h_arr, g_arr, n_arr, var_samp, dists.max())

    # 3. Validasi Silang LOOCV
    dist_mat = squareform(dists)
    mse_sph, rmse_sph = hitung_loocv(dist_mat, vals, sph_model, popt_sph)
    mse_exp, rmse_exp = hitung_loocv(dist_mat, vals, exp_model, popt_exp)
    mse_gau, rmse_gau = hitung_loocv(dist_mat, vals, gau_model, popt_gau)

    models = {
        'Spherical': (sph_model, popt_sph, rmse_sph),
        'Exponential': (exp_model, popt_exp, rmse_exp),
        'Gaussian': (gau_model, popt_gau, rmse_gau)
    }
    best_model = min(models, key=lambda m: models[m][2])
    best_func, best_params, _ = models[best_model]

    eval_rows = [
        {'model': 'Spherical', 'c0': f"{popt_sph[0]:.5f}", 'c': f"{popt_sph[1]:.5f}", 'a': f"{popt_sph[2]:.5f}", 'rmse': f"{rmse_sph:.5f}"},
        {'model': 'Exponential', 'c0': f"{popt_exp[0]:.5f}", 'c': f"{popt_exp[1]:.5f}", 'a': f"{popt_exp[2]:.5f}", 'rmse': f"{rmse_exp:.5f}"},
        {'model': 'Gaussian', 'c0': f"{popt_gau[0]:.5f}", 'c': f"{popt_gau[1]:.5f}", 'a': f"{popt_gau[2]:.5f}", 'rmse': f"{rmse_gau:.5f}"},
    ]

    # Plot Grafik Semivariogram
    fig1, ax1 = plt.subplots(figsize=(6.2, 4.3))
    h_line = np.linspace(0.0001, dists.max(), 200)
    ax1.scatter(h_arr, g_arr, color='#0F172A', s=45, zorder=5, label=r'Eksperimental $\hat{\gamma}(h)$')
    ax1.plot(h_line, sph_model(h_line, *popt_sph), color='#2563EB', lw=2, label=f'Spherical (RMSE={rmse_sph:.4f})')
    ax1.plot(h_line, exp_model(h_line, *popt_exp), color='#06B6D4', ls='--', lw=2, label=f'Exponential (RMSE={rmse_exp:.4f})')
    ax1.plot(h_line, gau_model(h_line, *popt_gau), color='#6366F1', ls='-.', lw=2, label=f'Gaussian (RMSE={rmse_gau:.4f})')
    ax1.axhline(var_samp, color='#64748B', ls=':', label=f'Variansi ({var_samp:.4f})')
    ax1.set_title(f'Fitting Semivariogram ({var_col})', color='#1E3A8A', fontweight='bold')
    ax1.set_xlabel('Jarak Euclidean h (derajat)')
    ax1.set_ylabel(r'Semivarians $\gamma(h)$')
    ax1.legend(loc='lower right', fontsize=8)
    ax1.grid(True, alpha=0.3)
    img_semiv = fig_to_base64(fig1, transparent=False)

    # 4. Matriks Kriging & Layer Raster Halus Terklip ke Daratan Manado
    N = len(vals)
    G_full = best_func(dist_mat, *best_params)
    np.fill_diagonal(G_full, 0.0)
    A_full = np.ones((N + 1, N + 1))
    A_full[:N, :N] = G_full
    A_full[N, N] = 0.0
    A_inv = np.linalg.pinv(A_full)

    pad = 0.006
    lon_min, lon_max = float(coords[:, 0].min() - pad), float(coords[:, 0].max() + pad)
    lat_min, lat_max = float(coords[:, 1].min() - pad), float(coords[:, 1].max() + pad)

    grid_lon = np.linspace(lon_min, lon_max, 110)
    grid_lat = np.linspace(lat_min, lat_max, 110)
    GLON, GLAT = np.meshgrid(grid_lon, grid_lat)
    grid_pts = np.column_stack([GLON.ravel(), GLAT.ravel()])

    D_grid = cdist(coords, grid_pts, metric='euclidean')
    B_grid = np.vstack([best_func(D_grid, *best_params), np.ones((1, grid_pts.shape[0]))])
    Z_grid = ((A_inv @ B_grid)[:N, :].T @ vals).reshape(GLON.shape)

    hull = ConvexHull(coords)
    tri = Delaunay(coords[hull.vertices])
    inside_hull = tri.find_simplex(grid_pts) >= 0
    near_sample = D_grid.min(axis=0) <= 0.011
    mask_land = (inside_hull | near_sample).reshape(GLON.shape)
    Z_masked = np.ma.masked_where(~mask_land, Z_grid)

    if cmap_mode == "aqi":
        custom_cmap = LinearSegmentedColormap.from_list("aqi_cmap", ["#22C55E", "#84CC16", "#EAB308", "#F97316", "#EF4444"])
    else:
        custom_cmap = LinearSegmentedColormap.from_list("blue_cmap", ["#BAE6FD", "#38BDF8", "#2563EB", "#1D4ED8", "#1E1B4B"])

    fig2 = plt.figure(figsize=(6, 6))
    ax2 = fig2.add_axes([0, 0, 1, 1])
    ax2.axis('off')
    ax2.imshow(
        Z_masked,
        extent=[lon_min, lon_max, lat_min, lat_max],
        origin='lower',
        cmap=custom_cmap,
        interpolation='bilinear',
        aspect='auto'
    )
    img_overlay = fig_to_base64(fig2, transparent=True)

    # 5. Prediksi Titik Target
    d_target = cdist(coords, [[target_lon, target_lat]]).flatten()
    B_target = np.append(best_func(d_target, *best_params), 1.0)
    sol = A_inv @ B_target
    w_target = sol[:N]
    z_est = float(np.dot(w_target, vals))
    krig_var = float(np.dot(w_target, B_target[:N]) + sol[N])

    info_param = INFO_PARAMETER[var_col]
    baku_mutu = info_param['baku_mutu']

    df_nb = pd.DataFrame({
        'desa': df_clean['Desa/Kelurahan'],
        'dist': d_target,
        'val': [f"{x:.3f}" for x in vals],
        'w': [f"{x:.5f}" for x in w_target],
        'contrib': [f"{x:.4f}" for x in (vals * w_target)]
    }).sort_values('dist').head(5)
    df_nb['dist'] = df_nb['dist'].map(lambda x: f"{x:.5f}")

    sample_list = [
        {
            'desa': str(row['Desa/Kelurahan']),
            'lat': float(row['Latitude']),
            'lon': float(row['Longitude']),
            'val': round(float(row[var_col]), 4)
        }
        for _, row in df_clean.iterrows()
    ]

    z_valid_min = float(Z_masked.min())
    z_valid_max = float(Z_masked.max())

    return render_template_string(
        HTML_TEMPLATE,
        pilihan_variabel=PILIHAN_VARIABEL,
        var_col=var_col, info_param=info_param,
        z_thresh=z_thresh, target_lat=target_lat, target_lon=target_lon, cmap=cmap_mode,
        n_clean=N, n_outlier=n_outlier,
        mean_val=f"{df_clean[var_col].mean():.4f}", var_val=f"{var_samp:.4f}",
        ks_stat=f"{ks_stat:.4f}", ks_p=f"{ks_p:.4e}",
        r_lat=f"{r_lat:.4f}", p_lat=f"{p_lat:.4f}",
        r_lon=f"{r_lon:.4f}", p_lon=f"{p_lon:.4f}",
        best_model=best_model, eval_rows=eval_rows,
        img_semiv=img_semiv, img_overlay=img_overlay,
        lat_min=lat_min, lat_max=lat_max, lon_min=lon_min, lon_max=lon_max,
        z_min=f"{z_valid_min:.3f}", z_max=f"{z_valid_max:.3f}",
        z_min_num=z_valid_min, z_max_num=z_valid_max,
        sample_json=json.dumps(sample_list),
        z_est=f"{z_est:.4f}", krig_var=f"{krig_var:.4f}",
        baku_mutu=baku_mutu, aman=(z_est <= baku_mutu),
        neighbors=df_nb.to_dict(orient="records")
    )

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)