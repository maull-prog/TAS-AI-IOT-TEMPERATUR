"""Build a clean, self-contained, executable Jupyter Notebook for TAS BD002."""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(src: str):
    return nbf.v4.new_code_cell(src.strip())


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    nb_dir = root / "notebooks"
    nb_dir.mkdir(exist_ok=True)

    nb = nbf.v4.new_notebook()
    cells = [
        md(
            """
# TAS BD002 – Artificial Intelligence
## Sistem Cerdas Pemantauan Termal, Prediksi Suhu Ruangan, dan Deteksi Anomali IoT (`Room Admin`)

**Topik:** Prediksi Suhu Dalam Ruangan (*Time-Series Regression*) & Deteksi Anomali Termal Berbasis *Machine Learning* serta *Rule-Based Intelligent Agent*  
**Dataset:** *Temperature Readings: IoT Devices* (`IOT-temp.csv`)  
**Cakupan:** Tugas 1 (Identifikasi Masalah & Eksplorasi Data), Tugas 2 (Pendekatan AI & Eksperimen), Tugas 3 (Desain Sistem Cerdas), dan Tugas 4 (Uji Skenario & Analisis Kritis).
"""
        ),
        code(
            """
import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path("..").resolve() if Path("..").joinpath("src").exists() else Path(".").resolve()
sys.path.insert(0, str(ROOT / "src"))

from pipeline import (
    REGRESSION_FEATURES,
    ANOMALY_FEATURES,
    ThermalDecisionAgent,
    build_15min_dataset,
    load_and_clean_raw,
    resolve_dataset_path,
    run_default_scenarios,
    train_and_evaluate,
)

sns.set_theme(style="whitegrid")
print("Project root:", ROOT)
"""
        ),
        md(
            """
---
## Tugas 1. Problem Identification and Data Exploration

### 1.1 Permasalahan Nyata, Alasan Pemilihan, dan Penerima Manfaat
Pengelolaan kondisi termal pada ruang operasional gedung perkantoran/administrasi (`Room Admin`) menghadapi dua tantangan utama:
1. **Fluktuasi suhu eksternal yang tinggi** (suhu luar dapat mencapai 51°C) berisiko mendorong kenaikan suhu dalam ruangan melewati zona nyaman/aman perangkat elektronik, sementara pendinginan berlebih (overcooling hingga 21°C) memicu pemborosan energi listrik HVAC.
2. **Anomali mendadak & noise pembacaan sensor IoT** (seperti lonjakan/penurunan ekstrem dalam hitungan menit) dapat memicu keputusan kontrol AC yang keliru jika sistem hanya mengandalkan ambang batas statis tanpa konteks temporal dan deteksi anomali.

**Pihak yang Memperoleh Manfaat:**
- **Manajer Fasilitas & Tim Pemeliharaan Gedung:** Mendapatkan peringatan dini (*early warning*) risiko *overheat*, peluang *economizer*/ventilasi alami, serta deteksi dugaan gangguan sensor.
- **Penghuni & Pengguna Ruang Admin:** Mendapatkan stabilitas kenyamanan termal ruang kerja.
- **Organisasi/Pengelola Energi:** Menurunkan konsumsi listrik HVAC melalui keputusan adaptif berbasis prediksi 15 menit ke depan.

### 1.2 Audit & Pembersihan Dataset (Serta Koreksi Bug Notebook Referensi)
Pada notebook referensi Kaggle (`eda-on-temperature-readings-iot-devices.ipynb`), terdapat dua kekeliruan teknis yang kami perbaiki dalam eksplorasi mandiri ini:
1. **Kesalahan label `get_dummies`:** Urutan alfabet `'In'` lalu `'Out'` tertukar saat di-assign ke kolom `['outside', 'inside']`, sehingga laporan jumlah *In* dan *Out* menjadi terbalik.
2. **Kesalahan parsing tanggal:** `pd.to_datetime` tanpa format eksplisit `%d-%m-%Y %H:%M` mencampur format *DD-MM-YYYY* dengan *MM-DD-YYYY*, menghasilkan bulan 1–12 fiktif padahal data aktual hanya mencakup **28 Juli 2018 – 08 Desember 2018**.
"""
        ),
        code(
            """
csv_path = resolve_dataset_path(ROOT)
clean_df, audit = load_and_clean_raw(csv_path)

print(f"Baris mentah        : {audit['raw_rows']:,}")
print(f"Baris bersih (dedup): {audit['clean_rows']:,} (duplikat ID persis = {audit['exact_duplicate_rows']})")
print(f"Missing values      : {audit['missing_values']}")
print(f"Duplikat (waktu, out/in)      : {audit['duplicate_timestamp_location']:,}")
print(f"Duplikat (waktu, temp, out/in): {audit['duplicate_timestamp_temp_location']:,}")
print(f"Rentang waktu aktual: {audit['date_min']} s.d. {audit['date_max']} ({audit['span_days']} hari)")
print(f"Sebaran lokasi      : {audit['location_counts']}")

pd.DataFrame(audit["location_stats"]).T.round(3)
"""
        ),
        code(
            """
# Visualisasi EDA Utama
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
palette = {"In": "#1f77b4", "Out": "#d62728"}
sns.boxplot(data=clean_df, x="out/in", y="temp", hue="out/in", palette=palette, legend=False, ax=axes[0])
axes[0].set_title("Distribusi & Outlier Suhu Sensor In vs Out")
axes[0].set_ylabel("Suhu (°C)")

daily = clean_df.set_index("dt").groupby([pd.Grouper(freq="D"), "out/in"])["temp"].mean().unstack()
axes[1].plot(daily.index, daily["Out"], color="#d62728", label="Out (Rata-rata Harian)", alpha=0.85)
axes[1].plot(daily.index, daily["In"], color="#1f77b4", label="In (Rata-rata Harian)", linewidth=2)
axes[1].axhspan(24.0, 31.5, color="#2ca02c", alpha=0.1, label="Zona Nyaman (24–31.5°C)")
axes[1].set_title("Tren Suhu Harian (28 Jul – 08 Des 2018)")
axes[1].set_ylabel("Suhu (°C)")
axes[1].legend()
plt.tight_layout()
plt.show()
"""
        ),
        md(
            r"""
### 1.3 Pertanyaan Penelitian / Analitis
1. **RQ1 (Pola & Korelasi Data):** Bagaimana perbedaan karakteristik variansi, pola diurnal (jam), tren musiman, serta korelasi antara suhu dalam ruangan (`In`) dan luar ruangan (`Out`) setelah agregasi interval 15 menit?
2. **RQ2 (Perbandingan Model Prediksi):** Sejauh mana strategi peramalan *Residual/Delta* ($\Delta T$) dengan *Machine Learning* (*Random Forest*, *HistGradientBoosting*) maupun regresi linear (*Ridge*) mampu mengungguli *Persistence Baseline* dalam kondisi pergeseran distribusi suhu musiman (*seasonal shift*)?
3. **RQ3 (Deteksi Anomali & Keputusan Cerdas):** Bagaimana performa *Isolation Forest* multivariat dibandingkan *Z-Score* statistik dalam mengidentifikasi anomali termal, dan bagaimana integrasinya dengan *Rule-Based Intelligent Agent* menghasilkan keputusan aksi yang dapat dijelaskan?
"""
        ),
        md(
            """
---
## Tugas 2. AI Approach, Feature Engineering, dan Eksperimen

### 2.1 Representasi Masalah & Rekayasa Fitur (Interval 15-Menit)
Karena log IoT direkam tidak seragam pada resolusi sub-menit (menghasilkan >66 ribu entri pada menit yang sama), kami melakukan agregasi ke **slot 15-menit** agar deret waktu lebih stabil terhadap *noise* kuantisasi sensor (`temp` integer).  
Fitur yang dibangun untuk memprediksi suhu ruangan $T_{in}(t)$ tanpa kebocoran masa depan (*data leakage*) meliputi:
- **Autoregresif & Tren:** `in_lag1`, `in_lag2`, `in_diff1` ($T_{in,t-1} - T_{in,t-2}$), `in_roll4_mean`, `in_roll4_std` (jendela 1 jam terakhir).
- **Eksogen Luar Ruangan:** `out_temp`, `out_lag1`, `delta_in_out_lag1` ($T_{out,t-1} - T_{in,t-1}$).
- **Konteks Siklikal & Kontinuitas:** `gap_prev_min`, `hour_sin`, `hour_cos`, `day_of_week`, `is_weekend`.

### 2.2 Perbandingan Strategi *Direct* vs *Delta (Residual)* dan Evaluasi
Pembagian data dilakukan secara **kronologis 80% awal (latih) : 20% akhir (uji)**.
"""
        ),
        code(
            """
ds_15 = build_15min_dataset(clean_df)
artifacts = train_and_evaluate(ds_15)

split_info = artifacts["split_info"]
print(f"Total slot 15-menit valid: {split_info['total_rows']} | Train: {split_info['train_rows']} | Test: {split_info['test_rows']}")
print(f"Rentang suhu In Train: {split_info['train_in_range'][0]:.2f}–{split_info['train_in_range'][1]:.2f}°C")
print(f"Rentang suhu In Test : {split_info['test_in_range'][0]:.2f}–{split_info['test_in_range'][1]:.2f}°C")

reg_df = pd.DataFrame(artifacts["regression_results"]).sort_values("RMSE")
reg_df.round(4)
"""
        ),
        code(
            """
# Perbandingan Deteksi Anomali: Isolation Forest vs Z-Score Baseline
anom_metrics = artifacts["anomaly_metrics"]
pd.DataFrame([
    {"Metode": "Isolation Forest (Multivariat)", **anom_metrics["IsolationForest"]},
    {"Metode": "Z-Score Baseline (|z| > 2.5)", **anom_metrics["ZScore_Baseline"]},
]).round(4)
"""
        ),
        code(
            """
# Visualisasi Hasil Eksperimen Regresi & Deteksi Anomali
test_df = artifacts["test_df"]
preds = artifacts["predictions"]
n_show = 150

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
axes[0].plot(test_df.index[-n_show:], test_df["in_temp"].iloc[-n_show:], color="black", lw=2, label="Aktual (In)")
axes[0].plot(test_df.index[-n_show:], preds["Random Forest (Delta)"][-n_show:], color="#2ca02c", ls="--", label="RF Delta")
axes[0].plot(test_df.index[-n_show:], preds["Random Forest (Direct)"][-n_show:], color="#ff7f0e", ls=":", label="RF Direct")
axes[0].set_title("Perbandingan Prediksi RF Delta vs RF Direct pada Uji Desember")
axes[0].set_ylabel("Suhu (°C)")
axes[0].tick_params(axis="x", rotation=25)
axes[0].legend()

anom_df = artifacts["anom_df"]
norm = anom_df[anom_df["iso_label"] == 1]
anom = anom_df[anom_df["iso_label"] == -1]
axes[1].scatter(norm["out_temp"], norm["in_temp"], alpha=0.3, s=15, label="Normal")
axes[1].scatter(anom["out_temp"], anom["in_temp"], color="#d62728", marker="x", s=40, label="Anomali (IsoForest)")
axes[1].set_title("Deteksi Anomali Termal Multivariat (In vs Out)")
axes[1].set_xlabel("Suhu Out (°C)")
axes[1].set_ylabel("Suhu In (°C)")
axes[1].legend()
plt.tight_layout()
plt.show()
"""
        ),
        md(
            """
**Interpretasi Ilmiah & Keterbatasan Metode:**
- Pada uji kronologis November–Desember 2018, suhu `In` turun hingga **23,45°C** (di bawah minimum data latih **25,00°C**). Akibatnya model pohon berbasis target langsung (*Direct Random Forest*, RMSE=0,7798; *HistGBR Direct*, RMSE=0,8389) **gagal melakukan ekstrapolasi** dan kalah dari *Persistence Baseline* (RMSE=0,7667).
- Dengan memprediksi perubahan suhu (*Delta / Residual*), **Random Forest (Delta)** mampu beradaptasi terhadap pergeseran level dasar musiman dan mencapai performa terbaik (**RMSE = 0,7436°C, R² = 0,7953**).
- Untuk deteksi anomali, **Isolation Forest** menghasilkan skor Silhouette lebih tinggi (**0,3315** vs **0,3183**) dan tidak mudah menghasilkan alarm palsu pada pendinginan musiman Desember dibandingkan *Z-Score* univariat (36 vs 64 anomali pada set uji).

---
## Tugas 3 & 4. Intelligent System Design, Uji 4 Skenario Input, dan Analisis Kritis

Agen keputusan **`ThermalDecisionAgent`** menggabungkan prediksi *Random Forest (Delta)* dan skor *Isolation Forest* ke dalam 7 aturan berprioritas (`R1`–`R7`) untuk menghasilkan status, rekomendasi aksi HVAC/inspeksi, serta jejak penalaran (*explainable reasoning trace*).
"""
        ),
        code(
            """
agent = ThermalDecisionAgent(artifacts["bundle"])
scenarios = run_default_scenarios(agent)

for sc in scenarios:
    print("=" * 75)
    print(f"{sc['scenario_name']}")
    print(f"  Status        : {sc['status_code']} ({sc['priority_level']})")
    print(f"  Prediksi +15m : {sc['predicted_next_in_temp']}°C (Δ={sc['predicted_delta_temp']:+.2f}°C)")
    print(f"  Anomali IsoF  : {sc['anomaly_flag']} (score={sc['anomaly_score']}) | Z-Score Flag: {sc['z_score_flag']}")
    print(f"  Rekomendasi   : {sc['recommended_action']}")
    print("  Jejak Penalaran:")
    for t in sc["reasoning_trace"]:
        print("   -", t)

pd.DataFrame(scenarios)[["scenario_name", "predicted_next_in_temp", "anomaly_flag", "anomaly_score", "status_code", "priority_level"]]
"""
        ),
    ]

    nb["cells"] = cells
    nb_path = nb_dir / "TAS_AI_IoT_Temperature_Solution.ipynb"
    nbf.write(nb, nb_path)
    print("Notebook dibuat:", nb_path)


if __name__ == "__main__":
    main()
