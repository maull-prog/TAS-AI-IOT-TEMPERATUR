"""Streamlit interactive prototype for Room Admin Thermal Decision Agent."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from pipeline import (  # noqa: E402
    ThermalDecisionAgent,
    build_15min_dataset,
    load_and_clean_raw,
    resolve_dataset_path,
    run_default_scenarios,
    train_and_evaluate,
)

st.set_page_config(
    page_title="TAS BD002 AI — Thermal Decision Agent",
    page_icon="🌡️",
    layout="wide",
)


@st.cache_resource
def load_resources():
    metrics = json.loads((ROOT / "outputs" / "metrics.json").read_text(encoding="utf-8"))
    bundle_path = ROOT / "models" / "thermal_ai_bundle.joblib"
    try:
        bundle = joblib.load(bundle_path)
    except Exception:
        clean_df, _ = load_and_clean_raw(resolve_dataset_path(ROOT))
        ds_15 = build_15min_dataset(clean_df)
        bundle = train_and_evaluate(ds_15)["bundle"]
    return bundle, metrics


bundle, metrics = load_resources()
agent = ThermalDecisionAgent(bundle)

PRESETS = {
    "Skenario 1: Normal Terkendali": {
        "in_temp": 30.0,
        "out_temp": 39.5,
        "in_lag1": 30.0,
        "in_lag2": 29.8,
        "out_lag1": 39.0,
        "hour": 13,
        "day_of_week": 2,
    },
    "Skenario 2: Overheat Ruang Admin": {
        "in_temp": 38.5,
        "out_temp": 44.0,
        "in_lag1": 36.5,
        "in_lag2": 34.0,
        "out_lag1": 43.0,
        "hour": 14,
        "day_of_week": 6,
    },
    "Skenario 3: Peluang Ventilasi Alami": {
        "in_temp": 32.2,
        "out_temp": 26.5,
        "in_lag1": 32.0,
        "in_lag2": 31.8,
        "out_lag1": 27.0,
        "hour": 21,
        "day_of_week": 3,
    },
    "Skenario 4: Anomali / Glitch Sensor": {
        "in_temp": 23.0,
        "out_temp": 42.5,
        "in_lag1": 30.0,
        "in_lag2": 30.0,
        "out_lag1": 42.0,
        "hour": 11,
        "day_of_week": 0,
    },
}

if "inputs" not in st.session_state:
    st.session_state["inputs"] = PRESETS["Skenario 1: Normal Terkendali"].copy()
    st.session_state["scenario_label"] = "Skenario 1: Normal Terkendali"

st.title("🌡️ Intelligent Thermal Monitoring & Decision Agent — Room Admin")
st.caption(
    "Prototipe TAS BD002 Artificial Intelligence | Prediksi Suhu (Random Forest Delta) + "
    "Deteksi Anomali (Isolation Forest) + Rule-Based Decision Agent"
)

with st.sidebar:
    st.header("Simulasi Input Sensor")
    st.write("Pilih preset skenario uji atau atur parameter manual:")
    for label, vals in PRESETS.items():
        if st.button(label, width="stretch"):
            st.session_state["inputs"] = vals.copy()
            st.session_state["scenario_label"] = label

    st.divider()
    inp = st.session_state["inputs"]
    in_temp = st.slider("Suhu Dalam Ruangan T_in (°C)", 18.0, 45.0, float(inp["in_temp"]), 0.1)
    out_temp = st.slider("Suhu Luar Ruangan T_out (°C)", 20.0, 55.0, float(inp["out_temp"]), 0.1)
    in_lag1 = st.slider("T_in 15 Menit Lalu (°C)", 18.0, 45.0, float(inp["in_lag1"]), 0.1)
    in_lag2 = st.slider("T_in 30 Menit Lalu (°C)", 18.0, 45.0, float(inp["in_lag2"]), 0.1)
    out_lag1 = st.slider("T_out 15 Menit Lalu (°C)", 20.0, 55.0, float(inp["out_lag1"]), 0.1)
    hour = st.slider("Jam Pengamatan (0–23)", 0, 23, int(inp["hour"]), 1)
    day_of_week = st.selectbox(
        "Hari",
        options=list(range(7)),
        index=int(inp["day_of_week"]),
        format_func=lambda d: ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"][d],
    )

decision = agent.evaluate(
    scenario_name=st.session_state["scenario_label"],
    in_temp=in_temp,
    out_temp=out_temp,
    in_lag1=in_lag1,
    in_lag2=in_lag2,
    out_lag1=out_lag1,
    hour=hour,
    day_of_week=day_of_week,
)

tab1, tab2, tab3 = st.tabs(
    ["🤖 Keputusan Agen & Uji Skenario", "📊 Evaluasi Model AI", "🗺️ EDA & Arsitektur Sistem"]
)

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Suhu Aktual (In)", f"{in_temp:.1f} °C", f"{in_temp - in_lag1:+.1f} °C (15m)")
    c2.metric("Prediksi +15 Menit", f"{decision.predicted_next_in_temp:.2f} °C", f"{decision.predicted_delta_temp:+.2f} °C")
    c3.metric("Skor Isolation Forest", f"{decision.anomaly_score:.4f}", "ANOMALI" if decision.anomaly_flag else "Normal")
    c4.metric("Status Agen", decision.status_code, decision.priority_level)

    if decision.status_code in {"ANOMALI_SENSOR_CEK_FISIK", "OVERHEAT_PENDINGIN_AKTIF"}:
        st.error(f"**Rekomendasi Aksi ({decision.priority_level}):** {decision.recommended_action}")
    elif decision.status_code == "OPTIMAL_STABIL":
        st.success(f"**Rekomendasi Aksi ({decision.priority_level}):** {decision.recommended_action}")
    else:
        st.warning(f"**Rekomendasi Aksi ({decision.priority_level}):** {decision.recommended_action}")

    st.subheader("Jejak Penalaran (Explainable Reasoning Trace)")
    for step in decision.reasoning_trace:
        st.markdown(f"- {step}")

    st.divider()
    st.subheader("Ringkasan Pengujian 4 Skenario Baku (Tugas 4)")
    scen_df = pd.DataFrame(run_default_scenarios(agent))[
        [
            "scenario_name",
            "predicted_next_in_temp",
            "predicted_delta_temp",
            "anomaly_flag",
            "anomaly_score",
            "status_code",
            "priority_level",
            "recommended_action",
        ]
    ]
    st.dataframe(scen_df, width="stretch", hide_index=True)

with tab2:
    st.subheader("Benchmark Model Regresi (Split Kronologis 80% Latih / 20% Uji)")
    reg_df = pd.DataFrame(metrics["regression_results"])
    st.dataframe(reg_df, width="stretch", hide_index=True)

    st.subheader("Perbandingan Deteksi Anomali: Isolation Forest vs Z-Score Baseline")
    anom = metrics["anomaly_metrics"]
    col_a, col_b = st.columns(2)
    col_a.metric("Isolation Forest Silhouette", f"{anom['IsolationForest']['silhouette_score']:.4f}", f"{anom['IsolationForest']['anomalies_total']} anomali ({anom['IsolationForest']['anomaly_rate_pct']:.2f}%)")
    col_b.metric("Z-Score Baseline Silhouette", f"{anom['ZScore_Baseline']['silhouette_score']:.4f}", f"{anom['ZScore_Baseline']['anomalies_total']} anomali ({anom['ZScore_Baseline']['anomaly_rate_pct']:.2f}%)")

    fig5 = ROOT / "outputs" / "figures" / "fig5_model_perbandingan_regresi.png"
    fig6 = ROOT / "outputs" / "figures" / "fig6_feature_importance_anomali.png"
    if fig5.exists():
        st.image(str(fig5), width="stretch")
    if fig6.exists():
        st.image(str(fig6), width="stretch")

with tab3:
    audit = metrics["audit"]
    st.write(
        f"**Dataset:** {audit['raw_rows']:,} observasi mentah ({audit['clean_rows']:,} bersih setelah dedup ID), "
        f"rentang **{audit['date_min']}** s.d. **{audit['date_max']}** ({audit['span_days']} hari)."
    )
    for fname, caption in [
        ("fig1_eda_distribusi.png", "Distribusi & Proporsi Sensor In vs Out"),
        ("fig2_eda_timeseries_harian.png", "Tren Suhu Harian (Juli–Desember 2018)"),
        ("fig3_eda_diurnal_bulanan.png", "Pola Diurnal & Rata-rata Bulanan"),
        ("fig4_eda_korelasi_fitur.png", "Matriks Korelasi Fitur 15-Menit"),
        ("fig7_arsitektur_sistem.png", "Arsitektur Sistem Cerdas"),
        ("fig8_flowchart_agent.png", "Flowchart Proses Thermal Decision Agent"),
    ]:
        fpath = ROOT / "outputs" / "figures" / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, width="stretch")
