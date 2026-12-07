"""Core AI pipeline for IoT room temperature forecasting, anomaly detection, and decision support."""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    IsolationForest,
    RandomForestRegressor,
)
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

REGRESSION_FEATURES = [
    "in_lag1",
    "in_lag2",
    "in_diff1",
    "in_roll4_mean",
    "in_roll4_std",
    "out_temp",
    "out_lag1",
    "delta_in_out_lag1",
    "gap_prev_min",
    "hour_sin",
    "hour_cos",
    "day_of_week",
    "is_weekend",
]

ANOMALY_FEATURES = [
    "in_temp",
    "out_temp",
    "in_diff1",
    "delta_in_out",
    "hour_sin",
    "hour_cos",
]


def resolve_dataset_path(base_dir: Path | None = None) -> Path:
    """Locate IOT-temp.csv whether stored directly or inside a folder of the same name."""
    root = base_dir or Path(__file__).resolve().parent.parent
    candidates = [
        root / "IOT-temp.csv" / "IOT-temp.csv",
        root / "data" / "IOT-temp.csv",
        root / "IOT-temp.csv",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError("Dataset IOT-temp.csv tidak ditemukan di direktori proyek.")


def load_and_clean_raw(csv_path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load raw IoT temperature CSV, fix DD-MM-YYYY parsing, and audit data quality."""
    raw = pd.read_csv(csv_path)
    audit = {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "missing_values": {col: int(raw[col].isnull().sum()) for col in raw.columns},
        "unique_ids": int(raw["id"].nunique()),
        "exact_duplicate_rows": int(raw.duplicated().sum()),
        "duplicate_timestamp_location": int(raw.duplicated(subset=["noted_date", "out/in"]).sum()),
        "duplicate_timestamp_temp_location": int(raw.duplicated(subset=["noted_date", "temp", "out/in"]).sum()),
        "unique_rooms": raw["room_id/id"].unique().tolist(),
    }

    clean = raw.drop_duplicates(subset=["id"]).copy()
    clean["dt"] = pd.to_datetime(clean["noted_date"], format="%d-%m-%Y %H:%M")
    clean = clean.sort_values("dt").reset_index(drop=True)
    clean["hour"] = clean["dt"].dt.hour
    clean["month"] = clean["dt"].dt.month
    clean["day_of_week"] = clean["dt"].dt.day_of_week

    audit["clean_rows"] = int(len(clean))
    audit["date_min"] = str(clean["dt"].min())
    audit["date_max"] = str(clean["dt"].max())
    audit["span_days"] = int((clean["dt"].max() - clean["dt"].min()).days)
    audit["location_counts"] = {k: int(v) for k, v in clean["out/in"].value_counts().items()}

    loc_stats = {}
    for loc in ["In", "Out"]:
        s = clean.loc[clean["out/in"] == loc, "temp"]
        q1, q3 = float(s.quantile(0.25)), float(s.quantile(0.75))
        iqr = q3 - q1
        low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = int(((s < low) | (s > high)).sum())
        loc_stats[loc] = {
            "count": int(len(s)),
            "mean": float(s.mean()),
            "std": float(s.std()),
            "var": float(s.var()),
            "min": float(s.min()),
            "q1": q1,
            "median": float(s.median()),
            "q3": q3,
            "max": float(s.max()),
            "iqr_bounds": [low, high],
            "iqr_outliers": outliers,
            "iqr_outlier_pct": float(outliers / len(s) * 100.0),
        }
    audit["location_stats"] = loc_stats
    return clean, audit


def build_15min_dataset(clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate sub-minute sensor logs into 15-minute intervals and engineer temporal/lag features."""
    tmp = clean_df.copy()
    tmp["slot"] = tmp["dt"].dt.floor("15min")

    in_agg = tmp[tmp["out/in"] == "In"].groupby("slot")["temp"].agg(["mean", "count"]).sort_index()
    out_agg = tmp[tmp["out/in"] == "Out"].groupby("slot")["temp"].agg(["mean", "count"]).sort_index()

    out_union = out_agg[["mean"]].rename(columns={"mean": "out_temp"}).reindex(
        in_agg.index.union(out_agg.index)
    ).sort_index()
    # Forward-fill short outdoor sensor gaps up to 60 minutes (4 x 15-min slots)
    out_union["out_temp_ffill"] = out_union["out_temp"].ffill(limit=4)

    ds = in_agg.rename(columns={"mean": "in_temp", "count": "in_readings"}).copy()
    ds["out_temp"] = out_union.loc[ds.index, "out_temp_ffill"]
    ds["gap_prev_min"] = ds.index.to_series().diff().dt.total_seconds() / 60.0
    ds["in_lag1"] = ds["in_temp"].shift(1)
    ds["in_lag2"] = ds["in_temp"].shift(2)
    ds["in_diff1"] = ds["in_lag1"] - ds["in_lag2"]
    ds["in_diff_current"] = ds["in_temp"] - ds["in_lag1"]
    ds["in_roll4_mean"] = ds["in_temp"].shift(1).rolling(4).mean()
    ds["in_roll4_std"] = ds["in_temp"].shift(1).rolling(4).std().fillna(0.0)
    ds["out_lag1"] = ds["out_temp"].shift(1)
    ds["delta_in_out"] = ds["out_temp"] - ds["in_temp"]
    ds["delta_in_out_lag1"] = ds["out_lag1"] - ds["in_lag1"]
    ds["hour"] = ds.index.hour
    ds["day_of_week"] = ds.index.day_of_week
    ds["is_weekend"] = (ds["day_of_week"] >= 5).astype(int)
    ds["hour_sin"] = np.sin(2.0 * np.pi * ds["hour"] / 24.0)
    ds["hour_cos"] = np.cos(2.0 * np.pi * ds["hour"] / 24.0)

    # Keep contiguous/near-contiguous intervals (max 30-min gap) for valid temporal lags
    ds_model = ds[ds["gap_prev_min"] <= 30.0].dropna().copy()
    ds_model["target_delta"] = ds_model["in_temp"] - ds_model["in_lag1"]
    return ds_model


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, R2, and MAPE consistently across models."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
        "MAPE_pct": float(mean_absolute_percentage_error(y_true, y_pred) * 100.0),
    }


def train_and_evaluate(ds: pd.DataFrame) -> dict[str, Any]:
    """Train chronological regression models (direct & delta) and anomaly detectors."""
    split_idx = int(len(ds) * 0.8)
    train_df = ds.iloc[:split_idx].copy()
    test_df = ds.iloc[split_idx:].copy()

    X_train, X_test = train_df[REGRESSION_FEATURES], test_df[REGRESSION_FEATURES]
    y_train, y_test = train_df["in_temp"].to_numpy(), test_df["in_temp"].to_numpy()
    yd_train = train_df["target_delta"].to_numpy()
    in_lag1_test = test_df["in_lag1"].to_numpy()

    reg_scaler = StandardScaler()
    X_train_s = reg_scaler.fit_transform(X_train)
    X_test_s = reg_scaler.transform(X_test)

    results_reg: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}

    # 1. Baseline: Persistence
    pred_pers = in_lag1_test
    predictions["Persistence (Baseline)"] = pred_pers
    results_reg.append({"Model": "Persistence (Baseline)", "Strategy": "Naive Lag-1", **_compute_regression_metrics(y_test, pred_pers)})

    # 2. Direct models
    ridge_direct = Ridge(alpha=1.0).fit(X_train_s, y_train)
    pred_ridge_dir = ridge_direct.predict(X_test_s)
    predictions["Ridge (Direct)"] = pred_ridge_dir
    results_reg.append({"Model": "Ridge Regression", "Strategy": "Direct", **_compute_regression_metrics(y_test, pred_ridge_dir)})

    rf_direct = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1).fit(X_train, y_train)
    pred_rf_dir = rf_direct.predict(X_test)
    predictions["Random Forest (Direct)"] = pred_rf_dir
    results_reg.append({"Model": "Random Forest", "Strategy": "Direct", **_compute_regression_metrics(y_test, pred_rf_dir)})

    hgb_direct = HistGradientBoostingRegressor(max_depth=5, learning_rate=0.05, max_iter=200, random_state=42).fit(X_train, y_train)
    pred_hgb_dir = hgb_direct.predict(X_test)
    predictions["HistGBR (Direct)"] = pred_hgb_dir
    results_reg.append({"Model": "HistGradientBoosting", "Strategy": "Direct", **_compute_regression_metrics(y_test, pred_hgb_dir)})

    # 3. Residual / Delta models (predict delta_T, add to T_in(t-1))
    ridge_delta = Ridge(alpha=10.0).fit(X_train_s, yd_train)
    pred_ridge_d = in_lag1_test + ridge_delta.predict(X_test_s)
    predictions["Ridge (Delta)"] = pred_ridge_d
    results_reg.append({"Model": "Ridge Regression", "Strategy": "Delta (Residual)", **_compute_regression_metrics(y_test, pred_ridge_d)})

    rf_delta = RandomForestRegressor(
        n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42, n_jobs=-1
    ).fit(X_train, yd_train)
    pred_rf_d = in_lag1_test + rf_delta.predict(X_test)
    predictions["Random Forest (Delta)"] = pred_rf_d
    results_reg.append({"Model": "Random Forest", "Strategy": "Delta (Residual)", **_compute_regression_metrics(y_test, pred_rf_d)})

    hgb_delta = HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=150, random_state=42).fit(X_train, yd_train)
    pred_hgb_d = in_lag1_test + hgb_delta.predict(X_test)
    predictions["HistGBR (Delta)"] = pred_hgb_d
    results_reg.append({"Model": "HistGradientBoosting", "Strategy": "Delta (Residual)", **_compute_regression_metrics(y_test, pred_hgb_d)})

    # Anomaly detection: fit on train, evaluate across full dataset
    anom_df = ds.copy()
    anom_df["in_diff1"] = anom_df["in_diff_current"]  # actual current step change for detection
    anom_scaler = StandardScaler()
    X_anom_train_s = anom_scaler.fit_transform(anom_df.iloc[:split_idx][ANOMALY_FEATURES])
    X_anom_all_s = anom_scaler.transform(anom_df[ANOMALY_FEATURES])

    iso = IsolationForest(contamination=0.03, n_estimators=200, random_state=42).fit(X_anom_train_s)
    iso_labels = iso.predict(X_anom_all_s)
    iso_scores = iso.decision_function(X_anom_all_s)

    # Z-score univariate baseline computed from training stats (no leakage)
    tr_anom = anom_df.iloc[:split_idx]
    in_mean, in_std = float(tr_anom["in_temp"].mean()), float(tr_anom["in_temp"].std())
    diff_mean, diff_std = float(tr_anom["in_diff1"].mean()), float(tr_anom["in_diff1"].std())

    z_in = np.abs((anom_df["in_temp"] - in_mean) / in_std)
    z_diff = np.abs((anom_df["in_diff1"] - diff_mean) / diff_std)
    z_labels = np.where((z_in > 2.5) | (z_diff > 2.5), -1, 1)

    anom_metrics = {
        "IsolationForest": {
            "anomalies_total": int((iso_labels == -1).sum()),
            "anomaly_rate_pct": float((iso_labels == -1).mean() * 100.0),
            "anomalies_test": int((iso_labels[split_idx:] == -1).sum()),
            "silhouette_score": float(silhouette_score(X_anom_all_s, iso_labels)),
        },
        "ZScore_Baseline": {
            "anomalies_total": int((z_labels == -1).sum()),
            "anomaly_rate_pct": float((z_labels == -1).mean() * 100.0),
            "anomalies_test": int((z_labels[split_idx:] == -1).sum()),
            "silhouette_score": float(silhouette_score(X_anom_all_s, z_labels)),
        },
        "overlap_count": int(((iso_labels == -1) & (z_labels == -1)).sum()),
        "train_stats": {
            "in_mean": in_mean,
            "in_std": in_std,
            "diff_mean": diff_mean,
            "diff_std": diff_std,
        },
    }

    return {
        "split_info": {
            "total_rows": int(len(ds)),
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "train_start": str(train_df.index.min()),
            "train_end": str(train_df.index.max()),
            "test_start": str(test_df.index.min()),
            "test_end": str(test_df.index.max()),
            "train_in_range": [float(y_train.min()), float(y_train.max())],
            "test_in_range": [float(y_test.min()), float(y_test.max())],
        },
        "regression_results": results_reg,
        "anomaly_metrics": anom_metrics,
        "test_df": test_df,
        "predictions": predictions,
        "anom_df": anom_df.assign(iso_label=iso_labels, iso_score=iso_scores, z_label=z_labels),
        "bundle": {
            "reg_scaler": reg_scaler,
            "rf_delta": rf_delta,
            "ridge_direct": ridge_direct,
            "rf_direct": rf_direct,
            "anom_scaler": anom_scaler,
            "iso_forest": iso,
            "z_stats": anom_metrics["train_stats"],
            "regression_features": REGRESSION_FEATURES,
            "anomaly_features": ANOMALY_FEATURES,
        },
    }


@dataclass
class AgentDecision:
    """Structured output returned by the Intelligent Thermal Decision Agent."""

    scenario_name: str
    predicted_next_in_temp: float
    predicted_delta_temp: float
    anomaly_flag: bool
    anomaly_score: float
    z_score_flag: bool
    status_code: str
    priority_level: str
    recommended_action: str
    reasoning_trace: list[str]


class ThermalDecisionAgent:
    """Hybrid AI agent combining ML temperature forecasting, Isolation Forest, and rule-based reasoning."""

    # Comfort & operational thresholds for Room Admin (enterprise indoor room)
    COMFORT_LOW = 24.0
    COMFORT_HIGH = 31.5
    OVERHEAT_CRITICAL = 34.0
    RAPID_CHANGE_THRESHOLD = 2.5

    def __init__(self, bundle: dict[str, Any]) -> None:
        self.bundle = bundle

    def evaluate(
        self,
        scenario_name: str,
        in_temp: float,
        out_temp: float,
        in_lag1: float,
        in_lag2: float,
        out_lag1: float,
        hour: int,
        day_of_week: int = 2,
        gap_prev_min: float = 15.0,
        in_roll4_mean: float | None = None,
        in_roll4_std: float | None = None,
    ) -> AgentDecision:
        """Predict next 15-min temperature, detect anomaly, and derive an explainable action."""
        roll_mean = in_roll4_mean if in_roll4_mean is not None else float(np.mean([in_temp, in_lag1, in_lag2]))
        roll_std = in_roll4_std if in_roll4_std is not None else float(np.std([in_temp, in_lag1, in_lag2]))
        hour_sin = float(np.sin(2.0 * np.pi * hour / 24.0))
        hour_cos = float(np.cos(2.0 * np.pi * hour / 24.0))
        is_weekend = int(day_of_week >= 5)

        # Next-step forecast features: current reading becomes lag1 for t+15m
        X_reg = pd.DataFrame(
            [
                {
                    "in_lag1": in_temp,
                    "in_lag2": in_lag1,
                    "in_diff1": in_temp - in_lag1,
                    "in_roll4_mean": roll_mean,
                    "in_roll4_std": roll_std,
                    "out_temp": out_temp,
                    "out_lag1": out_lag1,
                    "delta_in_out_lag1": out_temp - in_temp,
                    "gap_prev_min": gap_prev_min,
                    "hour_sin": hour_sin,
                    "hour_cos": hour_cos,
                    "day_of_week": day_of_week,
                    "is_weekend": is_weekend,
                }
            ]
        )[self.bundle["regression_features"]]

        pred_delta = float(self.bundle["rf_delta"].predict(X_reg)[0])
        pred_next_in = float(in_temp + pred_delta)

        # Anomaly evaluation
        in_step_diff = in_temp - in_lag1
        X_anom = pd.DataFrame(
            [
                {
                    "in_temp": in_temp,
                    "out_temp": out_temp,
                    "in_diff1": in_step_diff,
                    "delta_in_out": out_temp - in_temp,
                    "hour_sin": hour_sin,
                    "hour_cos": hour_cos,
                }
            ]
        )[self.bundle["anomaly_features"]]
        X_anom_s = self.bundle["anom_scaler"].transform(X_anom)
        iso_pred = int(self.bundle["iso_forest"].predict(X_anom_s)[0])
        iso_score = float(self.bundle["iso_forest"].decision_function(X_anom_s)[0])
        anomaly_flag = iso_pred == -1

        zs = self.bundle["z_stats"]
        z_in = abs((in_temp - zs["in_mean"]) / zs["in_std"])
        z_diff = abs((in_step_diff - zs["diff_mean"]) / zs["diff_std"])
        z_flag = bool(z_in > 2.5 or z_diff > 2.5)

        trace = [
            f"Input sensor: T_in={in_temp:.1f}°C (sebelumnya {in_lag1:.1f}°C), T_out={out_temp:.1f}°C, jam={hour:02d}:00.",
            f"Prediksi Random Forest (Delta): ΔT={pred_delta:+.2f}°C -> proyeksi 15 menit ke depan T_in={pred_next_in:.2f}°C.",
            f"Isolation Forest score={iso_score:.4f} -> {'ANOMALI' if anomaly_flag else 'Normal'} (Z-Score baseline: {'Flag' if z_flag else 'Normal'}).",
        ]

        # Rule-Based Reasoning Priority Hierarchy
        if abs(in_step_diff) >= self.RAPID_CHANGE_THRESHOLD and anomaly_flag:
            status_code = "ANOMALI_SENSOR_CEK_FISIK"
            priority = "KRITIS (Inspeksi Segera)"
            action = (
                "Tahan otomasi HVAC sementara dan kirim teknisi untuk memeriksa sensor/pintu Room Admin. "
                "Lonjakan/penurunan suhu mendadak melampaui laju termal wajar."
            )
            trace.append(f"Aturan R1 aktif: |ΔT aktual|={abs(in_step_diff):.2f}°C >= {self.RAPID_CHANGE_THRESHOLD}°C dan terdeteksi anomali multivariat.")
        elif in_temp >= self.OVERHEAT_CRITICAL or pred_next_in >= self.OVERHEAT_CRITICAL:
            status_code = "OVERHEAT_PENDINGIN_AKTIF"
            priority = "TINGGI"
            action = (
                "Aktifkan pendingin (AC) daya penuh pada Room Admin, periksa beban perangkat keras/okupansi, "
                "dan pantau ulang dalam 15 menit."
            )
            trace.append(f"Aturan R2 aktif: T_in atau prediksi ({pred_next_in:.2f}°C) >= ambang kritis {self.OVERHEAT_CRITICAL}°C.")
        elif pred_next_in > self.COMFORT_HIGH and out_temp < in_temp - 1.5 and out_temp <= 30.0:
            status_code = "PELUANG_VENTILASI_ALAMI"
            priority = "SEDANG (Hemat Energi)"
            action = (
                "Buka ventilasi/intake udara luar atau jalankan mode economizer: suhu luar lebih sejuk "
                f"({out_temp:.1f}°C) daripada dalam ruangan ({in_temp:.1f}°C)."
            )
            trace.append("Aturan R3 aktif: proyeksi suhu naik melewati batas nyaman, tetapi udara luar lebih sejuk >= 1.5°C.")
        elif pred_next_in > self.COMFORT_HIGH or (in_temp > self.COMFORT_HIGH and pred_delta >= 0):
            status_code = "PERINGATAN_NAIK_PRECOOLING"
            priority = "SEDANG"
            action = (
                "Jalankan pre-cooling ringan (setpoint AC diturunkan bertahap) untuk menahan tren kenaikan suhu ruangan."
            )
            trace.append(f"Aturan R4 aktif: T_in/prediksi ({pred_next_in:.2f}°C) > batas nyaman atas {self.COMFORT_HIGH}°C.")
        elif in_temp < self.COMFORT_LOW:
            status_code = "OVERCOOLING_HEMAT_ENERGI"
            priority = "RENDAH (Efisiensi)"
            action = (
                "Kurangi intensitas pendinginan / naikkan setpoint AC ke 25–26°C untuk mencegah pemborosan energi "
                "karena suhu ruangan di bawah batas nyaman bawah."
            )
            trace.append(f"Aturan R5 aktif: T_in ({in_temp:.1f}°C) < batas nyaman bawah {self.COMFORT_LOW}°C.")
        elif anomaly_flag:
            status_code = "ANOMALI_POLA_TERMAL"
            priority = "SEDANG (Monitoring)"
            action = (
                "Suhu masih dalam rentang operasional, namun kombinasi T_in, T_out, dan jam tidak lazim. "
                "Catat ke log pemeliharaan prediktif."
            )
            trace.append("Aturan R6 aktif: anomali multivariat terdeteksi tanpa lonjakan kritis.")
        else:
            status_code = "OPTIMAL_STABIL"
            priority = "NORMAL"
            action = "Pertahankan mode operasi HVAC saat ini; kondisi termal Room Admin stabil dan nyaman."
            trace.append("Aturan R7 (Default): seluruh indikator berada dalam batas nyaman dan pola normal.")

        return AgentDecision(
            scenario_name=scenario_name,
            predicted_next_in_temp=round(pred_next_in, 2),
            predicted_delta_temp=round(pred_delta, 2),
            anomaly_flag=anomaly_flag,
            anomaly_score=round(iso_score, 4),
            z_score_flag=z_flag,
            status_code=status_code,
            priority_level=priority,
            recommended_action=action,
            reasoning_trace=trace,
        )


def run_default_scenarios(agent: ThermalDecisionAgent) -> list[dict[str, Any]]:
    """Run 4 diverse input scenarios (exceeding the minimum 3 required) and return results."""
    scenarios = [
        {
            "scenario_name": "Skenario 1: Operasi Siang Normal Terkendali",
            "in_temp": 30.0,
            "out_temp": 39.5,
            "in_lag1": 30.0,
            "in_lag2": 29.8,
            "out_lag1": 39.0,
            "hour": 13,
            "day_of_week": 2,
        },
        {
            "scenario_name": "Skenario 2: Overheat Ruang Admin (Menyerupai Kejadian 16 Sep 2018)",
            "in_temp": 38.5,
            "out_temp": 44.0,
            "in_lag1": 36.5,
            "in_lag2": 34.0,
            "out_lag1": 43.0,
            "hour": 14,
            "day_of_week": 6,
        },
        {
            "scenario_name": "Skenario 3: Peluang Ventilasi Alami (Malam / Pagi Sejuk)",
            "in_temp": 32.2,
            "out_temp": 26.5,
            "in_lag1": 32.0,
            "in_lag2": 31.8,
            "out_lag1": 27.0,
            "hour": 21,
            "day_of_week": 3,
        },
        {
            "scenario_name": "Skenario 4: Anomali Penurunan Ekstrem / Dugaan Glitch Sensor (Menyerupai 03 Des 2018)",
            "in_temp": 23.0,
            "out_temp": 42.5,
            "in_lag1": 30.0,
            "in_lag2": 30.0,
            "out_lag1": 42.0,
            "hour": 11,
            "day_of_week": 0,
        },
    ]
    return [asdict(agent.evaluate(**sc)) for sc in scenarios]


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    (root / "data").mkdir(exist_ok=True)
    (root / "models").mkdir(exist_ok=True)
    (root / "outputs").mkdir(exist_ok=True)

    csv_path = resolve_dataset_path(root)
    clean_df, audit = load_and_clean_raw(csv_path)
    ds_15 = build_15min_dataset(clean_df)
    artifacts = train_and_evaluate(ds_15)

    ds_15.to_csv(root / "data" / "processed_15min.csv")
    artifacts["anom_df"].to_csv(root / "data" / "anomaly_scored_15min.csv")
    joblib.dump(artifacts["bundle"], root / "models" / "thermal_ai_bundle.joblib")

    agent = ThermalDecisionAgent(artifacts["bundle"])
    scenarios = run_default_scenarios(agent)
    pd.DataFrame(scenarios).to_csv(root / "outputs" / "scenario_results.csv", index=False)

    summary = {
        "audit": audit,
        "split_info": artifacts["split_info"],
        "regression_results": artifacts["regression_results"],
        "anomaly_metrics": artifacts["anomaly_metrics"],
        "scenarios": scenarios,
    }
    (root / "outputs" / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Pipeline selesai! Ringkasan tersimpan di outputs/metrics.json")


if __name__ == "__main__":
    main()
