"""Generate publication-quality EDA, model evaluation, architecture, and flowchart figures."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import seaborn as sns

from pipeline import load_and_clean_raw, resolve_dataset_path

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.8,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)


def make_eda_figures(clean_df: pd.DataFrame, ds_15: pd.DataFrame, fig_dir: Path) -> None:
    """Create 4 comprehensive EDA visualizations."""
    # Fig 1: Distribution & Boxplot In vs Out
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    palette = {"In": "#1f77b4", "Out": "#d62728"}
    sns.boxplot(data=clean_df, x="out/in", y="temp", hue="out/in", palette=palette, legend=False, ax=axes[0])
    axes[0].set_title("Distribusi & Outlier Suhu Sensor In vs Out", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Lokasi Sensor")
    axes[0].set_ylabel("Suhu (°C)")
    axes[0].grid(axis="y", alpha=0.3)

    counts = clean_df["out/in"].value_counts()
    bars = axes[1].bar(counts.index, counts.values, color=[palette[k] for k in counts.index], width=0.5)
    axes[1].set_title("Proporsi Observasi Bersih (n = 97.605)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Lokasi Sensor")
    axes[1].set_ylabel("Jumlah Observasi")
    axes[1].grid(axis="y", alpha=0.3)
    for bar in bars:
        h = bar.get_height()
        pct = h / len(clean_df) * 100
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 1200, f"{h:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10)
    axes[1].set_ylim(0, max(counts.values) * 1.18)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig1_eda_distribusi.png", dpi=200)
    plt.close()

    # Fig 2: Daily Time Series (Jul - Dec 2018) after DD-MM-YYYY date fix
    daily = clean_df.set_index("dt").groupby([pd.Grouper(freq="D"), "out/in"])["temp"].mean().unstack()
    fig, ax = plt.subplots(figsize=(12, 4.8))
    ax.plot(daily.index, daily["Out"], color="#d62728", linewidth=1.6, label="Out (Rata-rata Harian)", alpha=0.9)
    ax.plot(daily.index, daily["In"], color="#1f77b4", linewidth=2.0, label="In (Rata-rata Harian)")
    ax.axhspan(24.0, 31.5, color="#2ca02c", alpha=0.08, label="Zona Nyaman Ruang Admin (24–31.5°C)")
    ax.set_title("Tren Suhu Harian Ruang Admin (28 Jul – 08 Des 2018, Format DD-MM-YYYY Terkoreksi)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Tanggal Pengamatan")
    ax.set_ylabel("Suhu Rata-rata (°C)")
    ax.legend(loc="upper left", frameon=True)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig2_eda_timeseries_harian.png", dpi=200)
    plt.close()

    # Fig 3: Diurnal (Hourly) Profile & Monthly Comparison
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    hourly_prof = clean_df.groupby(["hour", "out/in"])["temp"].agg(["mean", "std"]).reset_index()
    for loc, col in palette.items():
        sub = hourly_prof[hourly_prof["out/in"] == loc]
        axes[0].plot(sub["hour"], sub["mean"], marker="o", markersize=4, color=col, label=f"{loc} (Mean ± 1 SD)")
        axes[0].fill_between(sub["hour"], sub["mean"] - sub["std"], sub["mean"] + sub["std"], color=col, alpha=0.14)
    axes[0].set_title("Profil Diurnal Suhu Berdasarkan Jam (00–23)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Jam (WIB/Lokal)")
    axes[0].set_ylabel("Suhu (°C)")
    axes[0].set_xticks(range(0, 24, 2))
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    monthly_prof = clean_df.groupby(["month", "out/in"])["temp"].mean().unstack()
    monthly_prof.plot(kind="bar", ax=axes[1], color=["#1f77b4", "#d62728"], width=0.7)
    axes[1].set_title("Rata-rata Suhu Bulanan (Juli – Desember 2018)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Bulan (2018)")
    axes[1].set_ylabel("Suhu Rata-rata (°C)")
    axes[1].set_xticklabels(["Jul", "Agu", "Sep", "Okt", "Nov", "Des"], rotation=0)
    axes[1].legend(title="Lokasi")
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_eda_diurnal_bulanan.png", dpi=200)
    plt.close()

    # Fig 4: Feature Correlation Heatmap on 15-min engineered dataset
    corr_cols = ["in_temp", "out_temp", "in_lag1", "in_roll4_mean", "in_diff1", "delta_in_out", "hour_sin", "hour_cos", "is_weekend"]
    corr = ds_15[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Matriks Korelasi Fitur Dataset Agregasi 15-Menit (n = 2.130)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_eda_korelasi_fitur.png", dpi=200)
    plt.close()


def make_model_figures(ds_15: pd.DataFrame, anom_df: pd.DataFrame, metrics: dict, bundle: dict, fig_dir: Path) -> None:
    """Create model evaluation and anomaly detection comparison visualizations."""
    split_idx = int(len(ds_15) * 0.8)
    test_df = ds_15.iloc[split_idx:].copy()
    X_test = test_df[bundle["regression_features"]]
    y_test = test_df["in_temp"].to_numpy()
    in_lag1 = test_df["in_lag1"].to_numpy()

    pred_pers = in_lag1
    pred_ridge = bundle["ridge_direct"].predict(bundle["reg_scaler"].transform(X_test))
    pred_rf_dir = bundle["rf_direct"].predict(X_test)
    pred_rf_delta = in_lag1 + bundle["rf_delta"].predict(X_test)

    # Fig 5: Model Benchmark Bar + Time-series Prediction vs Actual
    reg_df = pd.DataFrame(metrics["regression_results"])
    reg_df["Label"] = reg_df["Model"] + "\n(" + reg_df["Strategy"] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    order = reg_df.sort_values("RMSE", ascending=True)
    colors = ["#2ca02c" if "Delta" in l and "Random Forest" in l else "#1f77b4" if "Delta" in l else "#7f7f7f" if "Naive" in l else "#ff7f0e" for l in order["Label"]]
    axes[0].barh(order["Label"], order["RMSE"], color=colors)
    axes[0].set_title("Perbandingan RMSE pada Uji Kronologis (20% Akhir)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("RMSE (°C) — Lebih Rendah Lebih Baik")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)
    for idx, val in enumerate(order["RMSE"]):
        axes[0].text(val + 0.008, idx, f"{val:.4f}", va="center", fontsize=9)
    axes[0].set_xlim(0, order["RMSE"].max() * 1.15)

    # Show last 150 test points (~37 hours of readings) for visual clarity
    n_show = min(150, len(test_df))
    idx_show = test_df.index[-n_show:]
    axes[1].plot(idx_show, y_test[-n_show:], color="black", linewidth=2.0, label="Aktual (In)")
    axes[1].plot(idx_show, pred_rf_delta[-n_show:], color="#2ca02c", linestyle="--", linewidth=1.6, label="RF Delta (RMSE=0.7436)")
    axes[1].plot(idx_show, pred_rf_dir[-n_show:], color="#ff7f0e", linestyle=":", linewidth=1.6, label="RF Direct (RMSE=0.7798)")
    axes[1].set_title("Prediksi vs Aktual Uji Akhir (Pergeseran Suhu Desember)", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Waktu (Slot 15-Menit)")
    axes[1].set_ylabel("Suhu Dalam Ruangan (°C)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].legend(loc="upper right", fontsize=8.5)
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_model_perbandingan_regresi.png", dpi=200)
    plt.close()

    # Fig 6: Feature Importance (RF Delta) & Anomaly Detection Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    imp = pd.Series(bundle["rf_delta"].feature_importances_, index=bundle["regression_features"]).sort_values()
    imp.plot(kind="barh", color="#1f77b4", ax=axes[0])
    axes[0].set_title("Feature Importance: Random Forest (Delta)", fontsize=11.5, fontweight="bold")
    axes[0].set_xlabel("Kontribusi Relatif (Gini Importance)")
    axes[0].grid(axis="x", alpha=0.3)

    normal = anom_df[anom_df["iso_label"] == 1]
    anoms = anom_df[anom_df["iso_label"] == -1]
    axes[1].scatter(normal["out_temp"], normal["in_temp"], c="#1f77b4", alpha=0.3, s=16, label=f"Normal (n={len(normal)})")
    axes[1].scatter(anoms["out_temp"], anoms["in_temp"], c="#d62728", marker="x", s=45, linewidth=1.4, label=f"Anomali Isolation Forest (n={len(anoms)})")
    axes[1].set_title("Peta Deteksi Anomali Termal: Suhu In vs Out", fontsize=11.5, fontweight="bold")
    axes[1].set_xlabel("Suhu Luar Ruangan (°C)")
    axes[1].set_ylabel("Suhu Dalam Ruangan (°C)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_feature_importance_anomali.png", dpi=200)
    plt.close()


def _draw_box(ax, x, y, w, h, title, subtitle, facecolor="#eef5fc", edgecolor="#1f77b4"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.008,rounding_size=0.018",
        facecolor=facecolor, edgecolor=edgecolor, linewidth=1.8
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=9.8, fontweight="bold", color="#111111")
    ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center", fontsize=8.0, color="#333333")


def _draw_arrow(ax, x1, y1, x2, y2, label="", label_offset=(0.0, 0.02)):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="->,head_width=0.28,head_length=0.36", color="#444444", lw=1.6)
    )
    if label:
        ax.text(
            (x1 + x2) / 2 + label_offset[0],
            (y1 + y2) / 2 + label_offset[1],
            label,
            ha="center",
            va="center",
            fontsize=8.0,
            color="#222222",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#dddddd", alpha=0.95),
        )


def make_architecture_and_flowchart(fig_dir: Path) -> None:
    """Create crisp system architecture diagram and decision agent flowchart."""
    # Architecture Diagram
    fig, ax = plt.subplots(figsize=(13.5, 6.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.95, "Arsitektur Sistem Cerdas Pemantauan & Pengendalian Termal Room Admin",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0f2c59")

    # Layer 1: Input
    _draw_box(ax, 0.03, 0.57, 0.19, 0.25, "1. Input Data Sensor",
              "Log IoT Suhu (In & Out)\nnoted_date (DD-MM-YYYY)\nroom_id: Room Admin", "#f0f7ff", "#1f77b4")
    # Layer 2: Preprocessing & Feature Engineering
    _draw_box(ax, 0.27, 0.57, 0.21, 0.25, "2. Pengolahan Data",
              "Dedup ID & Agregasi 15m\nLag (t-1, t-2), Rolling 1j\nDelta T & Fitur Siklikal Jam", "#f3f9f1", "#2ca02c")
    # Layer 3: Dual AI Engine
    _draw_box(ax, 0.54, 0.70, 0.21, 0.19, "3a. Model Prediksi ML",
              "Random Forest (Delta)\nProyeksi T_in (t+15m)\nRMSE = 0.7436°C", "#fff7eb", "#ff7f0e")
    _draw_box(ax, 0.54, 0.43, 0.21, 0.19, "3b. Deteksi Anomali",
              "Isolation Forest Multivariat\nSkor Anomali & Flag\nSilhouette = 0.3315", "#fdf0f0", "#d62728")
    # Layer 4: Intelligent Agent
    _draw_box(ax, 0.54, 0.12, 0.21, 0.22, "4. Rule-Based Agent",
              "Penalaran Prioritas R1–R7\nIntegrasi Prediksi + Anomali\nExplainable Reasoning Trace", "#f5eef8", "#7b2cbf")
    # Layer 5: Output & User UI
    _draw_box(ax, 0.80, 0.43, 0.175, 0.40, "5. Output & Antarmuka",
              "Dashboard Streamlit\nStatus & Prioritas Aksi\nRekomendasi HVAC / Inspeksi\nUji Skenario Interaktif", "#eef9f9", "#008080")
    # User Feedback Box
    _draw_box(ax, 0.03, 0.12, 0.45, 0.22, "6. Pengguna & Tata Kelola (Manajer Fasilitas / Teknisi)",
              "Memvalidasi peringatan anomali fisik, mengeksekusi penyesuaian AC/ventilasi,\ndan melakukan audit log pemeliharaan prediktif (Human-in-the-Loop)", "#f8f9fa", "#555555")

    _draw_arrow(ax, 0.23, 0.695, 0.26, 0.695)
    _draw_arrow(ax, 0.49, 0.74, 0.53, 0.79)
    _draw_arrow(ax, 0.49, 0.64, 0.53, 0.53)
    # 3a & 3b feed into Agent (4) cleanly on left-side bus
    ax.plot([0.76, 0.775], [0.79, 0.79], color="#444444", lw=1.6)
    ax.plot([0.76, 0.775], [0.525, 0.525], color="#444444", lw=1.6)
    ax.plot([0.775, 0.775], [0.23, 0.79], color="#444444", lw=1.6)
    _draw_arrow(ax, 0.775, 0.23, 0.76, 0.23)
    # Agent feeds Output (5)
    _draw_arrow(ax, 0.76, 0.28, 0.85, 0.42, "Keputusan", label_offset=(0.04, -0.02))
    # Output (5) -> User (6) along clean bottom channel
    ax.plot([0.885, 0.885], [0.42, 0.06], color="#444444", lw=1.6)
    ax.plot([0.885, 0.255], [0.06, 0.06], color="#444444", lw=1.6)
    _draw_arrow(ax, 0.255, 0.06, 0.255, 0.11, "Rekomendasi & Trace", label_offset=(0.25, -0.005))
    # User (6) -> Sensor/Operations (1)
    _draw_arrow(ax, 0.125, 0.35, 0.125, 0.56, "Kalibrasi / Tindakan", label_offset=(0.075, 0.0))

    plt.tight_layout()
    plt.savefig(fig_dir / "fig7_arsitektur_sistem.png", dpi=200)
    plt.close()

    # Process Flowchart
    fig, ax = plt.subplots(figsize=(11, 9.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.5, 0.968, "Flowchart Proses Penalaran Thermal Decision Agent",
            ha="center", va="center", fontsize=13, fontweight="bold", color="#0f2c59")

    _draw_box(ax, 0.26, 0.875, 0.42, 0.062, "Mulai: Terima Input Sensor Terbaru",
              "T_in(t), T_out(t), T_in(t-1), T_in(t-2), Jam", "#eef5fc", "#1f77b4")
    _draw_box(ax, 0.23, 0.765, 0.48, 0.068, "Ekstraksi Fitur & Inferensi Dual AI",
              "RF Delta -> Proyeksi T_in(t+15m) | Isolation Forest -> Skor Anomali", "#f3f9f1", "#2ca02c")

    _draw_box(ax, 0.24, 0.64, 0.44, 0.072, "Cek R1: |ΔT aktual| ≥ 2.5°C & Anomali?",
              "Deteksi lonjakan/penurunan mendadak tidak wajar", "#fff7eb", "#ff7f0e")
    _draw_box(ax, 0.74, 0.64, 0.20, 0.072, "ANOMALI SENSOR",
              "Tahan HVAC, Cek Fisik", "#fdf0f0", "#d62728")

    _draw_box(ax, 0.24, 0.515, 0.44, 0.072, "Cek R2: T_in atau Prediksi ≥ 34.0°C?",
              "Evaluasi ambang batas overheat kritis Room Admin", "#fff7eb", "#ff7f0e")
    _draw_box(ax, 0.74, 0.515, 0.20, 0.072, "OVERHEAT KRITIS",
              "AC Daya Penuh", "#fdf0f0", "#d62728")

    _draw_box(ax, 0.24, 0.39, 0.44, 0.072, "Cek R3: Prediksi > 31.5°C & T_out < T_in-1.5°C?",
              "Peluang pendinginan pasif dengan udara luar", "#fff7eb", "#ff7f0e")
    _draw_box(ax, 0.74, 0.39, 0.20, 0.072, "VENTILASI ALAMI",
              "Mode Economizer", "#eef9f9", "#008080")

    _draw_box(ax, 0.24, 0.265, 0.44, 0.072, "Cek R4–R6: > 31.5°C / < 24.0°C / Anomali Ringan?",
              "Pre-cooling, hemat energi overcooling, atau monitoring", "#fff7eb", "#ff7f0e")
    _draw_box(ax, 0.74, 0.265, 0.20, 0.072, "AKSI ADAPTIF",
              "Pre-cool / Setpoint", "#f5eef8", "#7b2cbf")

    _draw_box(ax, 0.24, 0.145, 0.44, 0.068, "R7 (Default): Kondisi Optimal & Stabil",
              "Pertahankan operasi HVAC saat ini (24.0–31.5°C)", "#f3f9f1", "#2ca02c")
    _draw_box(ax, 0.26, 0.035, 0.42, 0.068, "Selesai: Tampilkan Keputusan + Reasoning Trace",
              "Log ke Dashboard Streamlit & Laporan Operator", "#eef5fc", "#1f77b4")

    _draw_arrow(ax, 0.47, 0.865, 0.47, 0.842)
    _draw_arrow(ax, 0.47, 0.755, 0.47, 0.722)
    _draw_arrow(ax, 0.69, 0.676, 0.73, 0.676, "Ya", label_offset=(0.0, 0.018))
    _draw_arrow(ax, 0.47, 0.630, 0.47, 0.597, "Tidak", label_offset=(0.035, 0.0))
    _draw_arrow(ax, 0.69, 0.551, 0.73, 0.551, "Ya", label_offset=(0.0, 0.018))
    _draw_arrow(ax, 0.47, 0.505, 0.47, 0.472, "Tidak", label_offset=(0.035, 0.0))
    _draw_arrow(ax, 0.69, 0.426, 0.73, 0.426, "Ya", label_offset=(0.0, 0.018))
    _draw_arrow(ax, 0.47, 0.380, 0.47, 0.347, "Tidak", label_offset=(0.035, 0.0))
    _draw_arrow(ax, 0.69, 0.301, 0.73, 0.301, "Ya", label_offset=(0.0, 0.018))
    _draw_arrow(ax, 0.47, 0.255, 0.47, 0.223, "Tidak", label_offset=(0.035, 0.0))
    _draw_arrow(ax, 0.47, 0.135, 0.47, 0.113)

    # Connect right-hand outputs cleanly to Selesai via x=0.975
    ax.plot([0.975, 0.975], [0.069, 0.676], color="#444444", lw=1.4, linestyle="--")
    for yy in [0.676, 0.551, 0.426, 0.301]:
        ax.plot([0.95, 0.975], [yy, yy], color="#444444", lw=1.4, linestyle="--")
    _draw_arrow(ax, 0.975, 0.069, 0.69, 0.069)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig8_flowchart_agent.png", dpi=200)
    plt.close()


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    fig_dir = root / "outputs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    clean_df, _ = load_and_clean_raw(resolve_dataset_path(root))
    ds_15 = pd.read_csv(root / "data" / "processed_15min.csv", index_col=0, parse_dates=True)
    anom_df = pd.read_csv(root / "data" / "anomaly_scored_15min.csv", index_col=0, parse_dates=True)
    metrics = json.loads((root / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    bundle = joblib.load(root / "models" / "thermal_ai_bundle.joblib")

    make_eda_figures(clean_df, ds_15, fig_dir)
    make_model_figures(ds_15, anom_df, metrics, bundle, fig_dir)
    make_architecture_and_flowchart(fig_dir)
    print("Semua 8 gambar berhasil dibuat di outputs/figures/")


if __name__ == "__main__":
    main()
