"""
Clean, Spacious Dashboard for Drift-Adaptive Streaming Anomaly Detection.
Run with: streamlit run src/dashboard.py
"""
from __future__ import annotations

import importlib
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import src.detector as _detector_mod
importlib.reload(_detector_mod)
from src.config import load_config
from src.detector import (
    DRIFT_METHODS,
    THRESHOLD_METHODS,
    OnlineAnomalySystem,
    StaticBaselineDetector,
    evaluate_combination_matrix,
    evaluate_predictions,
)

CFG = load_config()


# ---------------------------------------------------------------------------
# Page Setup — Minimal, Airy Layout (Sidebar Collapsed by Default)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Drift-Adaptive Anomaly Detection",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2.0rem;
            padding-bottom: 3rem;
            max-width: 1220px;
        }
        h1, h2, h3 {
            font-family: "Inter", "Segoe UI", system-ui, sans-serif;
            color: #0F172A;
            letter-spacing: -0.02em;
        }
        .app-subtitle {
            color: #64748B;
            font-size: 0.95rem;
            margin-top: -0.5rem;
            margin-bottom: 1.4rem;
        }
        .summary-line {
            background: #F8FAFC;
            border-left: 3px solid #0F172A;
            padding: 0.75rem 1rem;
            border-radius: 0 6px 6px 0;
            color: #334155;
            font-size: 0.92rem;
            margin-top: 0.75rem;
        }
        .winner-banner {
            background: #F0FDF4;
            border: 1px solid #BBF7D0;
            border-left: 4px solid #16A34A;
            padding: 0.7rem 1rem;
            border-radius: 0 8px 8px 0;
            color: #14532D;
            font-size: 0.92rem;
            margin-top: 0.5rem;
            margin-bottom: 1.1rem;
        }
        .pipeline-strip {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
            margin-top: 0.35rem;
            margin-bottom: 0.65rem;
            font-size: 0.84rem;
            color: #334155;
        }
        .pipeline-step {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 0.24rem 0.6rem;
            font-weight: 500;
            color: #0F172A;
        }
        .pipeline-step.active {
            border-color: #2563EB;
            background: #EFF6FF;
            color: #1D4ED8;
        }
        .pipeline-arrow {
            color: #94A3B8;
            font-weight: 700;
        }
        .live-hud {
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            gap: 0.75rem;
            background: #0F172A;
            color: #F8FAFC;
            border-radius: 10px;
            padding: 0.65rem 1.05rem;
            margin-bottom: 0.55rem;
            font-family: "Consolas", "SFMono-Regular", monospace;
            font-size: 0.85rem;
        }
        .hud-badge {
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-weight: 700;
            font-size: 0.78rem;
            letter-spacing: 0.03em;
        }
        .hud-normal { background: #1E293B; color: #38BDF8; }
        .hud-drift  { background: #134E4A; color: #2DD4BF; }
        .hud-alarm  { background: #7F1D1D; color: #FCA5A5; }
        .hud-warmup { background: #334155; color: #CBD5E1; }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.95rem 1.15rem;
        }
        button[data-baseweb="tab"] {
            font-size: 0.95rem !important;
            padding-left: 1.1rem !important;
            padding-right: 1.1rem !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Scenarios, Method Labels & Visual Palette
# ---------------------------------------------------------------------------
NAB_STREAMS = {
    "NAB: Ambient Temperature (7,267 pts)": ("ambient_temperature_system_failure.csv", "°F"),
    "NAB: Machine Temperature (22,695 pts)": ("machine_temperature_system_failure.csv", "°F"),
    "NAB: CPU Utilization (18,050 pts)": ("cpu_utilization_asg_misconfiguration.csv", "%"),
}

DRIFT_UI_OPTIONS: Dict[str, str] = {
    "ADWIN (Adaptive Windowing)": "adwin",
    "Page-Hinkley (Sequential CUSUM)": "page_hinkley",
    "KSWIN (Kolmogorov-Smirnov)": "kswin",
    "No Drift Adaptation (Plain HST)": "none",
}

THRESHOLD_UI_OPTIONS: Dict[str, str] = {
    "Sliding k-σ (Mean + Std)": "sliding_gaussian",
    "EWMA (Exponential Moving)": "ewma",
    "Robust Median + MAD": "robust_mad",
    "POT / EVT Tail Quantile": "quantile_pot",
}

THRESHOLD_SHORT_NAMES: Dict[str, str] = {
    "sliding_gaussian": "Sliding k-σ",
    "ewma": "EWMA",
    "robust_mad": "Robust MAD",
    "quantile_pot": "POT / EVT",
}

THRESHOLD_COLORS: Dict[str, str] = {
    "sliding_gaussian": "#2563EB",
    "ewma": "#0D9488",
    "robust_mad": "#16A34A",
    "quantile_pot": "#7C3AED",
}

SCENARIOS: Dict[str, Dict[str, Any]] = {
    "Sudden Drift + 2 Faults": {
        "desc": "Sudden +3 °C baseline shift at t = 95, with real fault spikes at t = 55 and t = 145.",
        "warmup": 35,
        "k_sigma": 3.5,
        "adwin_delta": 0.002,
        "unit": "°C",
    },
    "Gradual Drift + 2 Faults": {
        "desc": "Slow upward drift (+3.2 °C ramp from t = 70), with real fault spikes at t = 50 and t = 150.",
        "warmup": 35,
        "k_sigma": 3.5,
        "adwin_delta": 0.002,
        "unit": "°C",
    },
    "Recurring Regime Shift": {
        "desc": "Operating level rises to a high-load regime (t = 70..130) and returns to normal, with faults at t = 45 and t = 105.",
        "warmup": 35,
        "k_sigma": 3.5,
        "adwin_delta": 0.002,
        "unit": "°C",
    },
    "Clean Normal Stream": {
        "desc": "Healthy stationary sensor stream with no faults and no drift.",
        "warmup": 35,
        "k_sigma": 3.5,
        "adwin_delta": 0.002,
        "unit": "°C",
    },
    "Real Benchmark: NAB Ambient Temp": {
        "desc": "Real 7,267-point NAB stream with ~10 °F seasonal drift and two labelled system failures.",
        "warmup": 200,
        "k_sigma": 2.75,
        "adwin_delta": 0.002,
        "unit": "°F",
        "nab_file": "ambient_temperature_system_failure.csv",
    },
    "Real Benchmark: NAB Machine Temp": {
        "desc": "Real 22,695-point NAB industrial machine temperature stream with four labelled failure windows.",
        "warmup": 200,
        "k_sigma": 3.5,
        "adwin_delta": 0.002,
        "unit": "°F",
        "nab_file": "machine_temperature_system_failure.csv",
    },
    "Real Benchmark: NAB CPU Utilization": {
        "desc": "Real 18,050-point NAB AWS CPU utilization stream with auto-scaling misconfiguration anomalies.",
        "warmup": 200,
        "k_sigma": 3.5,
        "adwin_delta": 0.001,
        "unit": "%",
        "nab_file": "cpu_utilization_asg_misconfiguration.csv",
    },
    "Custom Dataset / Inject Drift": {
        "desc": "Custom stream configured from the sidebar (click '>' at top-left to adjust).",
        "warmup": 35,
        "k_sigma": 3.0,
        "adwin_delta": 0.002,
        "unit": "Value",
    },
}


def build_preset_stream(scenario: str) -> pd.DataFrame:
    nab_file = SCENARIOS.get(scenario, {}).get("nab_file")
    if nab_file:
        return pd.read_csv(ROOT_DIR / "data" / "nab" / nab_file)

    rng = np.random.default_rng(7)
    n = 180
    t = np.arange(n)
    vals = 24.0 + 0.12 * np.sin(2 * np.pi * t / 30.0) + rng.normal(0.0, 0.22, size=n)
    labels = np.zeros(n, dtype=int)

    if scenario == "Sudden Drift + 2 Faults":
        vals[55] += 4.2
        labels[55] = 1
        vals[95:] += 3.0
        vals[145] += 4.2
        labels[145] = 1
    elif scenario == "Gradual Drift + 2 Faults":
        vals[50] += 4.2
        labels[50] = 1
        vals[70:] += np.linspace(0.0, 3.2, n - 70)
        vals[150] += 4.2
        labels[150] = 1
    elif scenario == "Recurring Regime Shift":
        vals[45] += 4.2
        labels[45] = 1
        vals[70:130] += 3.0
        vals[105] += 4.2
        labels[105] = 1

    return pd.DataFrame({"timestamp": t, "value": np.round(vals, 4), "label": labels})


def load_custom_stream(choice: str, uploaded_file) -> Tuple[pd.DataFrame, str]:
    data_dir = ROOT_DIR / "data"
    unit = "Value"
    if choice in NAB_STREAMS:
        fname, unit = NAB_STREAMS[choice]
        df = pd.read_csv(data_dir / "nab" / fname)
    elif choice == "Upload CSV" and uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    elif choice == "Normal Fixture (60 pts)":
        df = pd.read_csv(data_dir / "normal.csv")
    else:
        df = pd.read_csv(data_dir / "anomaly.csv")

    df = df.copy()
    if "value" in df.columns and df["value"].dtype == object:
        df["value"] = df["value"].astype(str).str.split("#").str[0].str.strip().astype(float)
    if "timestamp" not in df.columns:
        df["timestamp"] = np.arange(len(df))
    if "label" not in df.columns:
        df["label"] = 0
    return df, unit


def apply_injections(
    df: pd.DataFrame,
    drift_type: str,
    drift_start: int,
    drift_magnitude: float,
    inject_spike: bool,
    spike_idx: int,
    spike_magnitude: float,
) -> pd.DataFrame:
    out = df.copy()
    n = len(out)
    vals = out["value"].astype(float).to_numpy().copy()
    labels = out["label"].astype(int).to_numpy().copy()

    d_start = min(max(0, drift_start), n - 1)
    if drift_type == "Sudden Step":
        vals[d_start:] += drift_magnitude
    elif drift_type == "Gradual Ramp":
        vals[d_start:] += np.linspace(0.0, drift_magnitude, max(1, n - d_start))
    elif drift_type == "Recurring Toggle":
        mid = d_start + max(5, (n - d_start) // 2)
        vals[d_start:mid] += drift_magnitude

    if inject_spike and 0 <= spike_idx < n:
        vals[spike_idx] += spike_magnitude
        labels[spike_idx] = 1

    out["value"] = vals
    out["label"] = labels
    return out


def contiguous_spans(mask: np.ndarray, steps: np.ndarray) -> List[Tuple[int, int]]:
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return []
    splits = np.where(np.diff(idx) > 1)[0] + 1
    return [(int(steps[g[0]]), int(steps[g[-1]])) for g in np.split(idx, splits)]


# ---------------------------------------------------------------------------
# Cached Prequential Stream Runner & Full Drift × Threshold Matrix Evaluator
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Running active streaming detector...")
def run_active_stream(
    df: pd.DataFrame,
    warmup: int,
    k_sigma: float,
    adwin_delta: float,
    drift_method: str,
    threshold_method: str,
    cfg: dict,
    _engine_version: int = 11,
) -> pd.DataFrame:
    values = df["value"].astype(float).to_numpy()
    timestamps = df["timestamp"].to_numpy()
    y_true = df["label"].astype(int).to_numpy()

    adaptive_sys = OnlineAnomalySystem(
        warmup=warmup,
        k_sigma=k_sigma,
        adwin_delta=adwin_delta,
        adaptive=(drift_method != "none"),
        drift_method=drift_method,
        threshold_method=threshold_method,
        cfg=cfg,
    )
    records: List[dict] = []
    for idx, (val, ts, lbl) in enumerate(zip(values, timestamps, y_true)):
        res = adaptive_sys.step({"value": float(val)}, timestamp=ts)
        records.append(
            {
                "step": idx,
                "timestamp": str(ts),
                "value": float(val),
                "label": int(lbl),
                "score": round(res["score"], 4),
                "hst_score": round(res.get("hst_score", res["score"]), 4),
                "z_score": round(res.get("z_score", 0.0), 4),
                "threshold": round(res["threshold"], 4),
                "baseline_mean": round(res["baseline_mean"], 4),
                "baseline_std": round(res.get("baseline_std", 1.0), 4),
                "alarm": bool(res["alarm"]),
                "drift": bool(res["drift"]),
                "warmup": bool(res["warmup"]),
                "latency_ms": round(res["latency_ms"], 4),
            }
        )
    return pd.DataFrame(records)


@st.cache_data(show_spinner="Evaluating all 16 Drift × Threshold combinations...")
def run_full_matrix_and_baselines(
    df: pd.DataFrame,
    warmup: int,
    k_sigma: float,
    adwin_delta: float,
    cfg: dict,
    _engine_version: int = 11,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]], np.ndarray, float]:
    values = df["value"].astype(float).to_numpy()
    y_true = df["label"].astype(int).to_numpy()

    matrix_rows = evaluate_combination_matrix(
        values=values,
        y_true=y_true,
        warmup=warmup,
        k_sigma=k_sigma,
        adwin_delta=adwin_delta,
        cfg=cfg,
        parallel=True,
    )
    matrix_df = pd.DataFrame(matrix_rows)

    iforest_base = StaticBaselineDetector(method="iforest", warmup=warmup, cfg=cfg)
    ocsvm_base = StaticBaselineDetector(method="ocsvm", warmup=warmup, cfg=cfg)
    if_detail = iforest_base.run_stream_detailed(values)
    oc_alarms, oc_lat = ocsvm_base.run_stream(values)

    static_metrics = {
        "Static Isolation Forest": evaluate_predictions(
            if_detail["alarms"], y_true, if_detail["mean_latency_ms"], iforest_base
        ),
        "Static One-Class SVM": evaluate_predictions(oc_alarms, y_true, oc_lat, ocsvm_base),
    }
    return matrix_df, static_metrics, if_detail["alarms"], float(round(if_detail["baseline_mean"], 4))


@st.cache_data(show_spinner="Computing threshold trajectories across techniques...")
def run_threshold_trajectories(
    df: pd.DataFrame,
    warmup: int,
    k_sigma: float,
    adwin_delta: float,
    drift_method: str,
    cfg: dict,
    _engine_version: int = 11,
) -> Dict[str, np.ndarray]:
    values = df["value"].astype(float).to_numpy()
    curves: Dict[str, np.ndarray] = {}
    for tm in THRESHOLD_METHODS:
        det = OnlineAnomalySystem(
            warmup=warmup,
            k_sigma=k_sigma,
            adwin_delta=adwin_delta,
            adaptive=(drift_method != "none"),
            drift_method=drift_method,
            threshold_method=tm,
            cfg=cfg,
        )
        curves[tm] = np.array([float(det.step({"value": float(v)})["threshold"]) for v in values], dtype=float)
    return curves


@st.cache_data(show_spinner="Running multi-technique k sensitivity sweep...")
def run_sensitivity_sweep(
    df: pd.DataFrame,
    warmup: int,
    adwin_delta: float,
    drift_method: str,
    cfg: dict,
    _engine_version: int = 11,
) -> pd.DataFrame:
    values = df["value"].astype(float).to_numpy()
    y_true = df["label"].astype(int).to_numpy()
    k_grid = [2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 4.5]
    rows: List[Dict[str, Any]] = []
    for tm in THRESHOLD_METHODS:
        for k_val in k_grid:
            det = OnlineAnomalySystem(
                warmup=warmup,
                k_sigma=k_val,
                adwin_delta=adwin_delta,
                adaptive=(drift_method != "none"),
                drift_method=drift_method,
                threshold_method=tm,
                cfg=cfg,
            )
            t0 = time.perf_counter()
            preds = np.array([bool(det.step({"value": float(v)})["alarm"]) for v in values], dtype=bool)
            lat = (time.perf_counter() - t0) * 1000.0 / max(len(values), 1)
            m = evaluate_predictions(preds, y_true, lat, det)
            rows.append(
                {
                    "threshold_key": tm,
                    "Threshold Technique": THRESHOLD_METHODS[tm],
                    "k_sigma": k_val,
                    "F1 Score": m["F1 Score"],
                    "NAB Score": m["NAB Score"],
                    "False Alarms": m["False Alarms"],
                    "FA / 1k pts": m["FA / 1k pts"],
                    "Faults Caught": m["Faults Caught"],
                    "Mean Delay (steps)": m["Mean Delay (steps)"],
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Clean Single-Purpose Chart Builders
# ---------------------------------------------------------------------------
def build_single_stream_chart(view_df: pd.DataFrame, warmup_pts: int, unit: str) -> go.Figure:
    """Spacious, uncluttered chart for Tab 1 — shows the sensor stream, ±2σ adaptive envelope, and alarms."""
    fig = go.Figure()
    if len(view_df) == 0:
        return fig

    steps = view_df["step"].to_numpy()
    post_warmup = view_df[~view_df["warmup"]]

    w_end = int(steps[min(warmup_pts - 1, len(steps) - 1)])
    fig.add_vrect(
        x0=int(steps[0]),
        x1=w_end,
        fillcolor="#F1F5F9",
        opacity=0.8,
        layer="below",
        line_width=0,
        annotation_text="Warm-up",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#64748B"),
    )

    for s0, s1 in contiguous_spans(view_df["label"].to_numpy() == 1, steps):
        if s1 > s0:
            fig.add_vrect(
                x0=s0,
                x1=s1,
                fillcolor="#FEF3C7",
                opacity=0.65,
                layer="below",
                line_width=0,
            )

    if len(post_warmup) and "baseline_std" in post_warmup.columns:
        upper = post_warmup["baseline_mean"] + 2.0 * post_warmup["baseline_std"]
        lower = post_warmup["baseline_mean"] - 2.0 * post_warmup["baseline_std"]
        fig.add_trace(
            go.Scatter(
                x=post_warmup["step"],
                y=upper,
                mode="lines",
                line=dict(width=0),
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=post_warmup["step"],
                y=lower,
                mode="lines",
                fill="tonexty",
                fillcolor="rgba(16, 185, 129, 0.11)",
                line=dict(width=0),
                name="Adaptive ±2σ Band",
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=view_df["step"],
            y=view_df["value"],
            mode="lines",
            name=f"Sensor ({unit})",
            line=dict(color="#1E293B", width=2.0),
        )
    )

    if len(post_warmup):
        fig.add_trace(
            go.Scatter(
                x=post_warmup["step"],
                y=post_warmup["baseline_mean"],
                mode="lines",
                name="Adaptive Baseline",
                line=dict(color="#10B981", width=2.2, dash="dash"),
            )
        )

    tp_df = view_df[view_df["alarm"] & (view_df["label"] == 1)]
    fp_df = view_df[view_df["alarm"] & (view_df["label"] == 0)]

    if len(tp_df):
        fig.add_trace(
            go.Scatter(
                x=tp_df["step"],
                y=tp_df["value"],
                mode="markers",
                name="True Fault Caught",
                marker=dict(color="#16A34A", size=12, symbol="circle", line=dict(color="#FFFFFF", width=2)),
            )
        )
    if len(fp_df):
        fig.add_trace(
            go.Scatter(
                x=fp_df["step"],
                y=fp_df["value"],
                mode="markers",
                name="False Alarm",
                marker=dict(color="#EF4444", size=9, symbol="x"),
            )
        )

    drift_steps = [int(s) for s in view_df.loc[view_df["drift"], "step"]]
    spaced_drifts: List[int] = []
    min_gap = max(15, len(view_df) // 25)
    for s in drift_steps:
        if not spaced_drifts or s - spaced_drifts[-1] > min_gap:
            spaced_drifts.append(s)

    for d_step in spaced_drifts:
        fig.add_vline(x=d_step, line_width=1.5, line_dash="dot", line_color="#0D9488")

    if spaced_drifts:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="lines",
                name="Drift Adapted",
                line=dict(color="#0D9488", width=2, dash="dot"),
            )
        )

    fig.update_layout(
        height=410,
        margin=dict(l=10, r=10, t=35, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        hovermode="x unified",
        xaxis=dict(title="Time Step (t)", showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(title=unit, showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
    )
    return fig


def build_combination_comparison_figure(
    matrix_df: pd.DataFrame,
    static_metrics: Dict[str, Dict[str, Any]],
    metric_label: str,
    active_drift: str,
    active_threshold: str,
) -> go.Figure:
    """
    Side-by-side multi-combination comparison graph:
      Left:  Grouped Bar Chart across all 4 Drift Monitors × 4 Threshold Techniques (+ Static Baseline line).
      Right: Annotated 4 × 4 Interaction Heatmap showing exact metric + Faults Caught / False Alarms per cell.
    """
    metric_map = {
        "NAB Score ↑": ("NAB Score", "{:.1f}", False, [0, 108]),
        "F1 Score ↑": ("F1 Score", "{:.3f}", False, [0, 1.12]),
        "False Alarms ↓": ("False Alarms", "{:.0f}", True, None),
    }
    col_name, fmt_str, lower_is_better, y_range = metric_map[metric_label]

    drift_keys = list(DRIFT_METHODS.keys())
    drift_labels = [DRIFT_METHODS[dk] for dk in drift_keys]
    thresh_keys = list(THRESHOLD_METHODS.keys())
    thresh_short = [THRESHOLD_SHORT_NAMES[tk] for tk in thresh_keys]

    fig = make_subplots(
        rows=1,
        cols=2,
        column_widths=[0.56, 0.44],
        horizontal_spacing=0.11,
        subplot_titles=(
            f"{col_name} by Drift Monitor & Threshold Technique",
            f"4 × 4 Interaction Matrix ({col_name} & False Alarms)",
        ),
    )

    # 1. Left Panel: Grouped Bars (4 Threshold Techniques across 4 Drift Settings)
    for tk in thresh_keys:
        sub = matrix_df[matrix_df["threshold_key"] == tk].set_index("drift_key").reindex(drift_keys)
        y_vals = sub[col_name].astype(float).tolist()
        bar_texts = [fmt_str.format(v) for v in y_vals]
        border_widths = [2.4 if (tk == active_threshold and dk == active_drift) else 0.0 for dk in drift_keys]
        border_colors = ["#0F172A" if (tk == active_threshold and dk == active_drift) else THRESHOLD_COLORS[tk] for dk in drift_keys]
        custom_hover = [
            f"<b>{DRIFT_METHODS[dk]} + {THRESHOLD_METHODS[tk]}</b><br>"
            f"Faults Caught: {sub.loc[dk, 'Faults Caught']}<br>"
            f"False Alarms: {int(sub.loc[dk, 'False Alarms'])}<br>"
            f"F1 Score: {sub.loc[dk, 'F1 Score']:.3f}<br>"
            f"NAB Score: {sub.loc[dk, 'NAB Score']:.1f}"
            for dk in drift_keys
        ]
        fig.add_trace(
            go.Bar(
                x=drift_labels,
                y=y_vals,
                name=THRESHOLD_METHODS[tk],
                marker=dict(
                    color=THRESHOLD_COLORS[tk],
                    line=dict(color=border_colors, width=border_widths),
                ),
                text=bar_texts,
                textposition="outside",
                textfont=dict(size=10.5, color="#334155"),
                hovertemplate="%{customdata}<extra></extra>",
                customdata=custom_hover,
                cliponaxis=False,
            ),
            row=1,
            col=1,
        )

    # Static Isolation Forest reference line on Grouped Bar Chart
    stat_if_val = float(static_metrics["Static Isolation Forest"][col_name])
    if y_range is None:
        max_bar = max(float(matrix_df[col_name].max()), stat_if_val, 1.0)
        y_range = [0, max_bar * 1.18]
    fig.add_hline(
        y=stat_if_val,
        line_width=1.8,
        line_dash="dash",
        line_color="#EF4444",
        annotation_text=f"Static iForest ({fmt_str.format(stat_if_val)})",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#DC2626"),
        row=1,
        col=1,
    )

    # 2. Right Panel: 4 × 4 Annotated Heatmap
    z_mat = np.zeros((len(drift_keys), len(thresh_keys)), dtype=float)
    hover_mat: List[List[str]] = []
    for r_i, dk in enumerate(drift_keys):
        h_row: List[str] = []
        for c_i, tk in enumerate(thresh_keys):
            row_data = matrix_df[
                (matrix_df["drift_key"] == dk) & (matrix_df["threshold_key"] == tk)
            ].iloc[0]
            z_mat[r_i, c_i] = float(row_data[col_name])
            h_row.append(
                f"<b>{DRIFT_METHODS[dk]} + {THRESHOLD_METHODS[tk]}</b><br>"
                f"{col_name}: <b>{fmt_str.format(float(row_data[col_name]))}</b><br>"
                f"Faults Caught: {row_data['Faults Caught']} | False Alarms: {int(row_data['False Alarms'])}<br>"
                f"F1: {row_data['F1 Score']:.3f} | NAB: {row_data['NAB Score']:.1f}"
            )
        hover_mat.append(h_row)

    # Green = Better colorscale (reversed automatically when lower_is_better)
    good_high_scale = [
        [0.0, "#FEE2E2"],
        [0.35, "#FEF3C7"],
        [0.70, "#DCFCE7"],
        [1.0, "#16A34A"],
    ]
    good_low_scale = [
        [0.0, "#16A34A"],
        [0.30, "#DCFCE7"],
        [0.65, "#FEF3C7"],
        [1.0, "#FEE2E2"],
    ]
    cscale = good_low_scale if lower_is_better else good_high_scale

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=thresh_short,
            y=drift_labels,
            colorscale=cscale,
            showscale=False,
            xgap=3,
            ygap=3,
            hoverinfo="text",
            text=hover_mat,
        ),
        row=1,
        col=2,
    )

    z_min, z_max = float(z_mat.min()), float(z_mat.max())
    z_span = max(z_max - z_min, 1e-6)
    for r_i, dk in enumerate(drift_keys):
        for c_i, tk in enumerate(thresh_keys):
            row_data = matrix_df[
                (matrix_df["drift_key"] == dk) & (matrix_df["threshold_key"] == tk)
            ].iloc[0]
            val = float(row_data[col_name])
            norm_v = (val - z_min) / z_span
            goodness = (1.0 - norm_v) if lower_is_better else norm_v
            txt_color = "#FFFFFF" if goodness > 0.78 else "#0F172A"
            is_sel = (dk == active_drift) and (tk == active_threshold)
            caught_str = str(row_data["Faults Caught"])
            fp_cnt = int(row_data["False Alarms"])
            sub_line = (
                f"{caught_str} caught" if col_name == "False Alarms" and caught_str != "—"
                else f"{fp_cnt} FP"
            )
            marker_prefix = "★ " if is_sel else ""
            fig.add_annotation(
                x=thresh_short[c_i],
                y=drift_labels[r_i],
                text=f"<b>{marker_prefix}{fmt_str.format(val)}</b><br><span style='font-size:10px'>{sub_line}</span>",
                showarrow=False,
                font=dict(size=11.5, color=txt_color),
                xref="x2",
                yref="y2",
            )

    fig.update_layout(
        barmode="group",
        bargap=0.22,
        bargroupgap=0.08,
        height=415,
        margin=dict(l=10, r=10, t=58, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#334155"),
        legend=dict(orientation="h", yanchor="bottom", y=1.11, xanchor="left", x=0.0),
    )
    fig.update_xaxes(title_text="Concept Drift Detector", showgrid=False, linecolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text=col_name, range=y_range, showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0", row=1, col=1)
    fig.update_xaxes(title_text="Threshold Updation Technique", side="bottom", showgrid=False, row=1, col=2)
    fig.update_yaxes(autorange="reversed", showgrid=False, row=1, col=2)
    return fig


def build_static_vs_adaptive_chart(
    view_df: pd.DataFrame,
    warmup_pts: int,
    unit: str,
    active_combo_title: str,
) -> go.Figure:
    """Clean 2-panel comparison contrasting the selected Adaptive Combination vs. Static Baseline."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.14,
        subplot_titles=(
            f"Selected Detector ({active_combo_title}) — Baseline & Threshold Track Stream",
            "Static Detector (Isolation Forest) — Frozen Baseline Causes False-Alarm Flood",
        ),
    )
    post_warmup = view_df[~view_df["warmup"]]
    w_end = int(view_df["step"].iloc[min(warmup_pts - 1, len(view_df) - 1)])
    fig.add_vrect(x0=0, x1=w_end, fillcolor="#F1F5F9", opacity=0.8, layer="below", line_width=0, row="all", col=1)

    fig.add_trace(
        go.Scatter(x=view_df["step"], y=view_df["value"], mode="lines", name="Sensor", line=dict(color="#1E293B", width=1.7)),
        row=1, col=1,
    )
    if len(post_warmup):
        fig.add_trace(
            go.Scatter(x=post_warmup["step"], y=post_warmup["baseline_mean"], mode="lines", name="Adaptive Baseline", line=dict(color="#10B981", width=2, dash="dash")),
            row=1, col=1,
        )
    adap_fp = view_df[view_df["alarm"] & (view_df["label"] == 0)]
    adap_tp = view_df[view_df["alarm"] & (view_df["label"] == 1)]
    if len(adap_tp):
        fig.add_trace(
            go.Scatter(x=adap_tp["step"], y=adap_tp["value"], mode="markers", name="True Fault", marker=dict(color="#16A34A", size=11)),
            row=1, col=1,
        )
    if len(adap_fp):
        fig.add_trace(
            go.Scatter(x=adap_fp["step"], y=adap_fp["value"], mode="markers", name="False Alarm", marker=dict(color="#EF4444", size=8)),
            row=1, col=1,
        )

    fig.add_trace(
        go.Scatter(x=view_df["step"], y=view_df["value"], mode="lines", showlegend=False, line=dict(color="#475569", width=1.6)),
        row=2, col=1,
    )
    if len(post_warmup):
        fig.add_trace(
            go.Scatter(x=post_warmup["step"], y=post_warmup["static_if_mean"], mode="lines", name="Frozen Baseline", line=dict(color="#94A3B8", width=2, dash="dash")),
            row=2, col=1,
        )
    stat_fp = view_df[view_df["static_if_alarm"] & (view_df["label"] == 0)]
    stat_tp = view_df[view_df["static_if_alarm"] & (view_df["label"] == 1)]
    if len(stat_tp):
        fig.add_trace(
            go.Scatter(x=stat_tp["step"], y=stat_tp["value"], mode="markers", showlegend=False, marker=dict(color="#16A34A", size=11)),
            row=2, col=1,
        )
    if len(stat_fp):
        fig.add_trace(
            go.Scatter(x=stat_fp["step"], y=stat_fp["value"], mode="markers", showlegend=False, marker=dict(color="#EF4444", size=7, opacity=0.8)),
            row=2, col=1,
        )

    fig.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=45, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.06, xanchor="left", x=0.0),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0", row=1, col=1)
    fig.update_xaxes(title_text="Time Step (t)", showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0", row=2, col=1)
    fig.update_yaxes(title_text=unit, showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0", row=1, col=1)
    fig.update_yaxes(title_text=unit, showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0", row=2, col=1)
    return fig


def build_score_chart(
    view_df: pd.DataFrame,
    warmup_pts: int,
    active_threshold_method: str,
    show_components: bool = False,
    all_threshold_curves: Dict[str, np.ndarray] | None = None,
) -> go.Figure:
    """Dedicated Anomaly Score vs. Threshold chart for Tab 3 (with optional multi-threshold overlay)."""
    fig = go.Figure()
    post_warmup = view_df[~view_df["warmup"]]
    w_end = int(view_df["step"].iloc[min(warmup_pts - 1, len(view_df) - 1)])
    fig.add_vrect(x0=0, x1=w_end, fillcolor="#F1F5F9", opacity=0.8, layer="below", line_width=0)

    if show_components and "hst_score" in view_df.columns and "z_score" in view_df.columns:
        fig.add_trace(
            go.Scatter(
                x=view_df["step"],
                y=view_df["hst_score"],
                mode="lines",
                name="HST Mass Component",
                line=dict(color="#94A3B8", width=1.2, dash="dot"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=view_df["step"],
                y=view_df["z_score"],
                mode="lines",
                name="Z-Deviation Component",
                line=dict(color="#A855F7", width=1.2, dash="dot"),
            )
        )

    fig.add_trace(
        go.Scatter(
            x=view_df["step"],
            y=view_df["score"],
            mode="lines",
            name="Composite Score (sₜ)",
            line=dict(color="#334155", width=1.7),
        )
    )

    if all_threshold_curves is not None and len(post_warmup):
        post_idx = post_warmup.index.to_numpy()
        for tm, curve in all_threshold_curves.items():
            is_active = tm == active_threshold_method
            fig.add_trace(
                go.Scatter(
                    x=post_warmup["step"],
                    y=np.round(curve[post_idx], 4),
                    mode="lines",
                    name=f"{THRESHOLD_SHORT_NAMES[tm]} {'(Active)' if is_active else ''}".strip(),
                    line=dict(
                        color=THRESHOLD_COLORS[tm],
                        width=2.5 if is_active else 1.5,
                        dash="solid" if is_active else "dash",
                    ),
                    opacity=1.0 if is_active else 0.78,
                )
            )
    elif len(post_warmup):
        fig.add_trace(
            go.Scatter(
                x=post_warmup["step"],
                y=post_warmup["threshold"],
                mode="lines",
                name=f"Threshold ({THRESHOLD_METHODS[active_threshold_method]})",
                line=dict(color="#D97706", width=2.2, dash="dash"),
            )
        )

    alarms = view_df[view_df["alarm"]]
    if len(alarms):
        fig.add_trace(
            go.Scatter(
                x=alarms["step"],
                y=alarms["score"],
                mode="markers",
                name="Alarm Triggered",
                marker=dict(color="#DC2626", size=9),
            )
        )
    fig.update_layout(
        height=355,
        margin=dict(l=10, r=10, t=30, b=20),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        hovermode="x unified",
        xaxis=dict(title="Time Step (t)", showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
        yaxis=dict(title="Score [0–1]", range=[0, 1.05], showgrid=True, gridcolor="#F1F5F9", linecolor="#E2E8F0"),
    )
    return fig


def build_sensitivity_chart(sweep_df: pd.DataFrame) -> go.Figure:
    """Clean 2-panel k sensitivity comparison across all 4 Threshold Updation Techniques."""
    fig = make_subplots(
        rows=1,
        cols=2,
        horizontal_spacing=0.10,
        subplot_titles=(
            "Window-Adjusted F1 Across Sensitivity Multiplier (k)",
            "False Alarms Across Sensitivity Multiplier (k)",
        ),
    )
    for tm in THRESHOLD_METHODS:
        sub = sweep_df[sweep_df["threshold_key"] == tm]
        fig.add_trace(
            go.Scatter(
                x=sub["k_sigma"],
                y=sub["F1 Score"],
                mode="lines+markers",
                name=THRESHOLD_METHODS[tm],
                line=dict(color=THRESHOLD_COLORS[tm], width=2.2),
                marker=dict(size=7),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=sub["k_sigma"],
                y=sub["False Alarms"],
                mode="lines+markers",
                name=THRESHOLD_METHODS[tm],
                showlegend=False,
                line=dict(color=THRESHOLD_COLORS[tm], width=2.2, dash="dot"),
                marker=dict(size=7),
            ),
            row=1,
            col=2,
        )

    fig.update_layout(
        height=320,
        margin=dict(l=10, r=10, t=55, b=15),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.12, xanchor="left", x=0.0),
        hovermode="x unified",
    )
    fig.update_xaxes(title_text="Sensitivity Multiplier (k)", showgrid=True, gridcolor="#F1F5F9", row=1, col=1)
    fig.update_xaxes(title_text="Sensitivity Multiplier (k)", showgrid=True, gridcolor="#F1F5F9", row=1, col=2)
    fig.update_yaxes(title_text="Window-Adjusted F1 [0–1]", range=[0, 1.05], showgrid=True, gridcolor="#F1F5F9", row=1, col=1)
    fig.update_yaxes(title_text="False Alarms (count)", showgrid=True, gridcolor="#F1F5F9", row=1, col=2)
    return fig


def pick_best_combination(matrix_df: pd.DataFrame) -> pd.Series:
    """Rank combinations by Recall (faults caught), then NAB Score, then F1 Score, then fewest False Alarms."""
    ranked = matrix_df.sort_values(
        by=["Recall", "NAB Score", "F1 Score", "False Alarms"],
        ascending=[False, False, False, True],
    )
    return ranked.iloc[0]


# ---------------------------------------------------------------------------
# Clean Header + Primary Selector Strip (Scenario, Drift, Threshold, Replay)
# ---------------------------------------------------------------------------
st.markdown("## Drift-Adaptive Streaming Anomaly Detection")
st.markdown(
    '<div class="app-subtitle">Online Half-Space Trees &nbsp;•&nbsp; Interchangeable Drift Monitors × Threshold Updation Strategies &nbsp;•&nbsp; AIML Lab (IS353IA), RVCE</div>',
    unsafe_allow_html=True,
)

ctrl_c1, ctrl_c2, ctrl_c3, ctrl_c4 = st.columns([1.85, 1.35, 1.45, 0.78])
with ctrl_c1:
    selected_scenario = st.selectbox(
        "Stream Scenario",
        options=list(SCENARIOS.keys()),
        index=0,
    )
with ctrl_c2:
    drift_label = st.selectbox(
        "Concept Drift Detection",
        options=list(DRIFT_UI_OPTIONS.keys()),
        index=0,
    )
    drift_method = DRIFT_UI_OPTIONS[drift_label]
with ctrl_c3:
    threshold_label = st.selectbox(
        "Threshold Updation Technique",
        options=list(THRESHOLD_UI_OPTIONS.keys()),
        index=0,
    )
    threshold_method = THRESHOLD_UI_OPTIONS[threshold_label]
with ctrl_c4:
    st.markdown("<div style='height: 1.72rem'></div>", unsafe_allow_html=True)
    play_clicked = st.button("▶ Replay Live", width="stretch")

st.markdown(
    f'<div class="pipeline-strip">'
    f'<span class="pipeline-step">1. Stream xₜ &amp; Δroc</span>'
    f'<span class="pipeline-arrow">→</span>'
    f'<span class="pipeline-step">2. Native HST (25×8) + Z-Dev</span>'
    f'<span class="pipeline-arrow">→</span>'
    f'<span class="pipeline-step active">3. Threshold: {THRESHOLD_METHODS[threshold_method]}</span>'
    f'<span class="pipeline-arrow">→</span>'
    f'<span class="pipeline-step active">4. Drift Monitor: {DRIFT_METHODS[drift_method]}</span>'
    f'<span class="pipeline-arrow">→</span>'
    f'<span class="pipeline-step">5. Prequential learn_one()</span>'
    f'</div>',
    unsafe_allow_html=True,
)

preset = SCENARIOS[selected_scenario]


# ---------------------------------------------------------------------------
# Tucked-Away Sidebar (Hyperparameter Overrides & Custom Drift Injection)
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Hyperparameter Settings")

    if selected_scenario == "Custom Dataset / Inject Drift":
        custom_choice = st.selectbox(
            "Dataset",
            [
                *NAB_STREAMS.keys(),
                "Anomaly Fixture (60 pts)",
                "Normal Fixture (60 pts)",
                "Upload CSV",
            ],
        )
        uploaded = st.file_uploader("CSV File", type=["csv"]) if custom_choice == "Upload CSV" else None
        base_df, unit = load_custom_stream(custom_choice, uploaded)
    else:
        base_df = build_preset_stream(selected_scenario)
        unit = preset["unit"]

    if len(base_df) > 1000:
        max_pts = st.slider("Samples to Replay", 1000, len(base_df), len(base_df), step=500)
        base_df = base_df.head(max_pts).reset_index(drop=True)

    n_samples = len(base_df)
    value_std = max(float(base_df["value"].std()), 0.05)

    min_warmup = int(CFG["warmup"]["min_samples"])
    max_warmup = max(min_warmup + 5, n_samples // 2)
    raw_warmup = (
        int(CFG["warmup"]["samples_long_stream"])
        if selected_scenario == "Custom Dataset / Inject Drift" and n_samples > 1000
        else int(preset["warmup"])
    )
    warmup_pts = st.slider(
        "Warm-up Samples (N₀)",
        min_warmup,
        max_warmup,
        min(max(raw_warmup, min_warmup), max_warmup),
        key=f"w_{selected_scenario}",
    )
    k_sigma = st.slider(
        "Sensitivity Multiplier (k)",
        1.5,
        6.0,
        float(preset["k_sigma"]),
        step=0.25,
        key=f"k_{selected_scenario}",
    )
    delta_opts = sorted({float(d) for d in CFG["dashboard"]["adwin_delta_options"]} | {float(preset["adwin_delta"])})
    adwin_delta = st.select_slider(
        "Drift Sensitivity (δ)",
        options=delta_opts,
        value=float(preset["adwin_delta"]),
        key=f"d_{selected_scenario}",
    )

    if selected_scenario == "Custom Dataset / Inject Drift":
        st.markdown("---")
        st.markdown("### Drift & Fault Injection")
        drift_type = st.selectbox("Drift Type", ["None", "Sudden Step", "Gradual Ramp", "Recurring Toggle"])
        drift_start = st.slider(
            "Drift Start (t)",
            warmup_pts,
            max(warmup_pts + 1, n_samples - 5),
            min(max(warmup_pts + 10, n_samples // 2), n_samples - 5),
            disabled=(drift_type == "None"),
        )
        drift_sigma = st.slider("Drift Magnitude (× σ)", -5.0, 5.0, 2.0, 0.25, disabled=(drift_type == "None"))
        inject_spike = st.checkbox("Inject Point Fault", value=False)
        spike_idx = st.slider("Fault Step (t)", warmup_pts, n_samples - 1, min(warmup_pts + 20, n_samples - 1), disabled=not inject_spike)
        spike_sigma = st.slider("Fault Size (× σ)", 2.0, 12.0, 6.0, 0.5, disabled=not inject_spike)
        stream_df = apply_injections(
            base_df, drift_type, drift_start, drift_sigma * value_std, inject_spike, spike_idx, spike_sigma * value_std
        )
    else:
        stream_df = base_df


# ---------------------------------------------------------------------------
# Run Active Detector + Full 16-Combination Matrix
# ---------------------------------------------------------------------------
results_df = run_active_stream(
    stream_df,
    warmup=warmup_pts,
    k_sigma=k_sigma,
    adwin_delta=adwin_delta,
    drift_method=drift_method,
    threshold_method=threshold_method,
    cfg=CFG,
)

matrix_df, static_metrics, static_if_alarms, static_if_mean = run_full_matrix_and_baselines(
    stream_df,
    warmup=warmup_pts,
    k_sigma=k_sigma,
    adwin_delta=adwin_delta,
    cfg=CFG,
)

results_df = results_df.copy()
results_df["static_if_alarm"] = static_if_alarms
results_df["static_if_mean"] = static_if_mean

active_row = matrix_df[
    (matrix_df["drift_key"] == drift_method) & (matrix_df["threshold_key"] == threshold_method)
].iloc[0]
active_combo_name = str(active_row["Combination"])
stat_m = static_metrics["Static Isolation Forest"]

adap_fp = int(active_row["False Alarms"])
stat_fp = int(stat_m["False Alarms"])
n_drifts = int(results_df["drift"].sum())
gt_windows = contiguous_spans(results_df["label"].to_numpy() == 1, results_df["step"].to_numpy())
caught_windows = sum(1 for (s0, s1) in gt_windows if bool(results_df.loc[s0:s1, "alarm"].any()))


# ---------------------------------------------------------------------------
# 3 Clean Top-Level Tabs
# ---------------------------------------------------------------------------
tab_stream, tab_compare, tab_details = st.tabs(
    [
        "Stream Detection",
        "Drift × Threshold Comparison",
        "Scores & Event Log",
    ]
)

with tab_stream:
    st.write("")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Real Faults Caught",
        f"{caught_windows} / {len(gt_windows)}" if gt_windows else "0 Faults in Stream",
    )
    m2.metric(
        "False Alarms",
        f"{adap_fp}",
        delta=f"{adap_fp - stat_fp} vs Static ({stat_fp})" if stat_fp != adap_fp else None,
        delta_color="inverse",
    )
    m3.metric(
        "NAB Benchmark Score",
        f"{float(active_row['NAB Score']):.1f} / 100",
        delta=f"{float(active_row['NAB Score']) - float(stat_m['NAB Score']):+.1f} vs Static"
        if float(active_row["NAB Score"]) != float(stat_m["NAB Score"])
        else None,
    )
    m4.metric("Drift Adaptations", f"{n_drifts}")

    st.write("")
    hud_slot = st.empty()
    chart_slot = st.empty()
    if play_clicked:
        frame_ends = np.unique(np.linspace(min(warmup_pts, len(results_df)), len(results_df), 28, dtype=int))
        for end_idx in frame_ends:
            slice_df = results_df.iloc[:end_idx]
            cur = slice_df.iloc[-1]
            if bool(cur["warmup"]):
                badge_cls, badge_txt = "hud-warmup", "WARM-UP"
            elif bool(cur["alarm"]):
                badge_cls, badge_txt = "hud-alarm", "FAULT ALARM"
            elif bool(cur["drift"]):
                badge_cls, badge_txt = "hud-drift", "DRIFT ADAPTED"
            else:
                badge_cls, badge_txt = "hud-normal", "NORMAL"
            hud_slot.markdown(
                f'<div class="live-hud">'
                f'<span><b>LIVE REPLAY</b> &nbsp;|&nbsp; Step <b>t = {int(cur["step"])}</b> / {len(results_df) - 1}</span>'
                f'<span>Reading: <b>{float(cur["value"]):.2f} {unit}</b> &nbsp;|&nbsp; Baseline: <b>{float(cur["baseline_mean"]):.2f} ± {float(cur["baseline_std"]):.2f}</b></span>'
                f'<span>Score: <b>{float(cur["score"]):.3f}</b> / Thr: <b>{float(cur["threshold"]):.3f}</b></span>'
                f'<span class="hud-badge {badge_cls}">{badge_txt}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )
            chart_slot.plotly_chart(
                build_single_stream_chart(slice_df, warmup_pts, unit),
                width="stretch",
            )
            time.sleep(0.08)
    else:
        chart_slot.plotly_chart(
            build_single_stream_chart(results_df, warmup_pts, unit),
            width="stretch",
        )

    st.markdown(
        f'<div class="summary-line"><b>{selected_scenario} — {active_combo_name}:</b> {preset["desc"]} '
        f'Static Isolation Forest raised <b>{stat_fp}</b> false alarms (NAB: <b>{stat_m["NAB Score"]:.1f}</b>) vs. '
        f'<b>{adap_fp}</b> false alarms (NAB: <b>{float(active_row["NAB Score"]):.1f}</b>, F1: <b>{float(active_row["F1 Score"]):.3f}</b>) with <b>{active_combo_name}</b>.</div>',
        unsafe_allow_html=True,
    )

with tab_compare:
    st.write("")
    hdr_left, hdr_right = st.columns([2.4, 1.3])
    with hdr_left:
        st.markdown("#### All Combinations: Concept Drift Detection × Threshold Updation")
    with hdr_right:
        default_metric_idx = 0 if gt_windows else 2
        selected_metric = st.radio(
            "Comparison Metric",
            options=["NAB Score ↑", "F1 Score ↑", "False Alarms ↓"],
            index=default_metric_idx,
            horizontal=True,
            label_visibility="collapsed",
        )

    st.plotly_chart(
        build_combination_comparison_figure(
            matrix_df=matrix_df,
            static_metrics=static_metrics,
            metric_label=selected_metric,
            active_drift=drift_method,
            active_threshold=threshold_method,
        ),
        width="stretch",
    )

    best_combo = pick_best_combination(matrix_df)
    st.markdown(
        f'<div class="winner-banner">🏆 <b>Top Combination on {selected_scenario}:</b> '
        f'<b>{best_combo["Combination"]}</b> &nbsp;—&nbsp; '
        f'Faults Caught: <b>{best_combo["Faults Caught"]}</b> &nbsp;|&nbsp; '
        f'False Alarms: <b>{int(best_combo["False Alarms"])}</b> &nbsp;|&nbsp; '
        f'F1 Score: <b>{float(best_combo["F1 Score"]):.3f}</b> &nbsp;|&nbsp; '
        f'NAB Score: <b>{float(best_combo["NAB Score"]):.1f}</b> '
        f'<i>(★ marks your currently selected combination above)</i></div>',
        unsafe_allow_html=True,
    )

    st.markdown("#### Selected Combination vs. Static Baseline Trajectory")
    st.plotly_chart(
        build_static_vs_adaptive_chart(results_df, warmup_pts, unit, active_combo_name),
        width="stretch",
    )

    st.write("")
    tbl_c1, tbl_c2 = st.columns([3.2, 1.0])
    with tbl_c1:
        st.markdown("#### Complete Benchmark Table (16 Streaming Combinations + 2 Offline Baselines)")
    display_cols = [
        "Drift Monitor",
        "Threshold Technique",
        "Faults Caught",
        "False Alarms",
        "FA / 1k pts",
        "Precision",
        "Recall",
        "F1 Score",
        "NAB Score",
        "Mean Delay (steps)",
        "Latency (ms)",
        "Memory (KB)",
    ]
    baseline_rows_df = pd.DataFrame(
        [
            {
                "Drift Monitor": "Offline Static",
                "Threshold Technique": name,
                **metrics,
            }
            for name, metrics in static_metrics.items()
        ]
    )
    full_table = pd.concat([matrix_df[display_cols], baseline_rows_df[display_cols]], ignore_index=True)
    with tbl_c2:
        st.download_button(
            "⬇ Export Benchmark CSV",
            data=full_table.to_csv(index=False).encode("utf-8"),
            file_name=f"benchmark_18_models_{selected_scenario.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch",
        )
    st.dataframe(full_table, width="stretch", hide_index=True)

    with st.expander("Sensitivity Sweep Across k (All 4 Threshold Techniques)", expanded=False):
        sweep_df = run_sensitivity_sweep(
            stream_df, warmup=warmup_pts, adwin_delta=adwin_delta, drift_method=drift_method, cfg=CFG
        )
        st.plotly_chart(build_sensitivity_chart(sweep_df), width="stretch")
        st.dataframe(
            sweep_df.drop(columns=["threshold_key"]),
            width="stretch",
            hide_index=True,
        )

with tab_details:
    st.write("")
    hdr_c1, hdr_c2, hdr_c3 = st.columns([2.2, 1.3, 1.1])
    with hdr_c1:
        st.markdown("#### Anomaly Score vs. Adaptive Threshold")
    with hdr_c2:
        compare_all_thr = st.checkbox("Overlay All 4 Threshold Techniques", value=False)
    with hdr_c3:
        show_parts = st.checkbox("Show HST & Z Components", value=False)

    overlay_curves = (
        run_threshold_trajectories(
            stream_df, warmup=warmup_pts, k_sigma=k_sigma, adwin_delta=adwin_delta, drift_method=drift_method, cfg=CFG
        )
        if compare_all_thr
        else None
    )
    st.plotly_chart(
        build_score_chart(
            results_df,
            warmup_pts,
            active_threshold_method=threshold_method,
            show_components=show_parts,
            all_threshold_curves=overlay_curves,
        ),
        width="stretch",
    )

    st.write("")
    ev_c1, ev_c2 = st.columns([3.2, 1.0])
    with ev_c1:
        st.markdown("#### Notable Events (Alarms & Drift Shifts)")
    with ev_c2:
        st.download_button(
            "⬇ Export Telemetry CSV",
            data=results_df.to_csv(index=False).encode("utf-8"),
            file_name=f"telemetry_{drift_method}_{threshold_method}_{selected_scenario.lower().replace(' ', '_')}.csv",
            mime="text/csv",
            width="stretch",
        )
    ev_df = results_df.loc[
        results_df["alarm"] | results_df["drift"],
        ["step", "timestamp", "value", "label", "score", "threshold", "alarm", "drift"],
    ].copy()
    if len(ev_df) == 0:
        st.info("No alarms or drift adaptations occurred in this stream.")
    else:
        ev_df["Event"] = np.where(
            ev_df["alarm"] & (ev_df["label"] == 1),
            "True Fault Caught",
            np.where(ev_df["drift"], "Drift Adapted", "False Alarm"),
        )
        st.dataframe(
            ev_df[["step", "timestamp", "Event", "value", "score", "threshold"]],
            width="stretch",
            hide_index=True,
            height=260,
        )
