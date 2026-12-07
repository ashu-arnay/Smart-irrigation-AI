"""Streamlit interface for the Smart Irrigation decision-support system."""

from __future__ import annotations

import json
from datetime import date, time
import pickle
from pathlib import Path
import sys
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.irrigation import (
    SUPPORTED_CROPS,
    IrrigationDecisionEngine,
    IrrigationRecommendation,
)
from src.fuzzy_logic import FuzzyIrrigationEngine
from src.train_forecasting_model import (
    DEFAULT_MODEL_PATH,
    DEFAULT_RESULTS_PATH,
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    predict_with_artifact,
)


PAGE_OPTIONS = (
    "🌿  Overview",
    "💧  Irrigation Prediction",
    "🌦️  Scenario Simulation",
    "🧠  ML Prediction",
    "📊  Analytics",
    "ⓘ  About Project",
)

PAGE_HANDLERS = {
    PAGE_OPTIONS[0]: "overview",
    PAGE_OPTIONS[1]: "prediction",
    PAGE_OPTIONS[2]: "simulation",
    PAGE_OPTIONS[3]: "ml",
    PAGE_OPTIONS[4]: "analytics",
    PAGE_OPTIONS[5]: "about",
}
DEFAULTS = {
    "soil_moisture": 45,
    "temperature": 22.0,
    "humidity": 60,
    "rainfall": 0,
    "crop_type": "Wheat",
    "area_m2": 1.0,
    "maximum_water_depth_mm": 10.0,
}

SIMULATION_SCENARIOS = (
    {
        "name": "Dry soil",
        "icon": "☀️",
        "soil_moisture": 15,
        "temperature": 38.0,
        "humidity": 25,
        "rainfall": 0,
    },
    {
        "name": "Normal conditions",
        "icon": "🌤️",
        "soil_moisture": 60,
        "temperature": 25.0,
        "humidity": 55,
        "rainfall": 5,
    },
    {
        "name": "Wet soil",
        "icon": "🌧️",
        "soil_moisture": 90,
        "temperature": 20.0,
        "humidity": 75,
        "rainfall": 60,
    },
)

STATUS_COLORS = {
    "No Irrigation": "#238B57",
    "Low": "#78A94D",
    "Moderate": "#D99A2B",
    "High": "#C45B43",
}

STATUS_BADGES = {
    "No Irrigation": ("#E5F3E9", "#17613D"),
    "Low": ("#EDF5E4", "#446C2A"),
    "Moderate": ("#FFF3D9", "#8A5A08"),
    "High": ("#FBE9E3", "#913D2A"),
}


def _inject_theme() -> None:
    st.markdown(
        """
        <style>
        :root {
            --forest: #123D2A;
            --ag-green: #238B57;
            --lime: #A3D977;
            --canvas: #F5F7F4;
            --ink: #202923;
            --muted: #66746B;
            --line: #E1E9E2;
        }
        html, body, [class*="css"] {
            font-family: Inter, ui-sans-serif, system-ui, -apple-system,
                         BlinkMacSystemFont, "Segoe UI", sans-serif;
        }
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] { background: var(--canvas); color: var(--ink); }
        [data-testid="stHeader"] { background: rgba(245,247,244,.92); }
        .block-container { max-width: 1500px; padding-top: 1.6rem; padding-bottom: 3rem; }
        h1, h2, h3 { color: var(--forest); letter-spacing: -.025em; }
        h1 { font-size: clamp(2rem, 3vw, 2.8rem) !important; font-weight: 760 !important; }
        h2 { font-size: 1.45rem !important; font-weight: 700 !important; }
        p, li { color: var(--ink); }
        [data-testid="stCaptionContainer"] p { color: var(--muted); }

        [data-testid="stSidebar"],
        [data-testid="stSidebar"] > div:first-child {
            background: linear-gradient(180deg, #123D2A 0%, #0E3323 100%);
        }
        [data-testid="stSidebar"] {
            min-width: 17.5rem !important;
            border-right: 1px solid rgba(255,255,255,.09);
        }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            color: #E8F1EA;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            padding: .68rem .78rem;
            margin: .22rem 0;
            border-radius: 12px;
            border: 1px solid transparent;
            color: #D7E6DB;
            transition: background-color .15s ease, border-color .15s ease;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label p {
            color: #D7E6DB !important;
            font-weight: 580;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(255,255,255,.08);
            border-color: rgba(255,255,255,.12);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            color: #FFFFFF;
            background: #238B57;
            border-color: rgba(255,255,255,.18);
            box-shadow: 0 5px 16px rgba(0,0,0,.16);
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
        }
        [data-testid="stSidebarCollapseButton"],
        [data-testid="stSidebarExpandButton"] { display: none !important; }
        .brand-lockup {
            display: flex; align-items: center; gap: .75rem;
            padding: .6rem 0 1.25rem;
        }
        .brand-mark {
            display: grid; place-items: center; width: 2.75rem; height: 2.75rem;
            border-radius: 14px; background: var(--lime); color: var(--forest);
            font-size: 1.45rem; box-shadow: 0 6px 18px rgba(0,0,0,.18);
        }
        .brand-title { color: #FFFFFF; font-size: 1.05rem; font-weight: 750; line-height: 1.2; }
        .brand-subtitle { color: #BDD1C2; font-size: .72rem; margin-top: .2rem; }
        .side-kicker {
            color: #A3D977; text-transform: uppercase; letter-spacing: .13em;
            font-size: .67rem; font-weight: 750; margin: .65rem 0;
        }
        .sidebar-foot {
            border-top: 1px solid rgba(255,255,255,.14);
            margin-top: 1.2rem; padding-top: 1rem;
            color: #BDD1C2; font-size: .76rem; line-height: 1.55;
        }

        .page-hero {
            background: linear-gradient(115deg, #123D2A 0%, #1B6542 72%, #238B57 100%);
            color: white; border-radius: 22px; padding: 1.65rem 1.9rem;
            margin: .1rem 0 1.45rem; box-shadow: 0 12px 28px rgba(18,61,42,.14);
            position: relative; overflow: hidden;
        }
        .page-hero:after {
            content: ""; position: absolute; width: 240px; height: 240px;
            right: -72px; top: -118px; border-radius: 50%;
            border: 1px solid rgba(255,255,255,.18);
            box-shadow: 0 0 0 28px rgba(255,255,255,.035), 0 0 0 58px rgba(255,255,255,.025);
        }
        .hero-eyebrow {
            color: #C8E7B3; font-size: .72rem; text-transform: uppercase;
            letter-spacing: .14em; font-weight: 750; margin-bottom: .48rem;
        }
        .page-hero h1 { color: white !important; margin: 0 !important; }
        .page-hero p { color: #E0EEE4; margin: .45rem 0 0; font-size: 1rem; }
        .eyebrow {
            color: var(--ag-green); font-size: .72rem; text-transform: uppercase;
            letter-spacing: .13em; font-weight: 750; margin-bottom: .35rem;
        }
        .section-intro { color: var(--muted); margin: -.25rem 0 1rem; }
        .surface {
            background: #FFFFFF; border: 1px solid var(--line); border-radius: 18px;
            padding: 1.1rem 1.2rem; box-shadow: 0 6px 18px rgba(24,56,35,.045);
        }
        [data-testid="stMetric"] {
            background: #FFFFFF; border: 1px solid var(--line); border-radius: 16px;
            padding: 1rem 1.05rem; min-height: 112px;
            box-shadow: 0 5px 16px rgba(24,56,35,.045);
        }
        [data-testid="stMetricLabel"] p {
            color: var(--muted); font-weight: 630; font-size: .82rem;
        }
        [data-testid="stMetricValue"] { color: var(--forest); font-weight: 760; }
        [data-testid="stPlotlyChart"] {
            background: #FFFFFF; border: 1px solid var(--line);
            border-radius: 16px; padding: .4rem;
            box-shadow: 0 5px 16px rgba(24,56,35,.04);
        }
        [data-testid="stAlert"] { border-radius: 14px; }
        [data-testid="stVerticalBlockBorderWrapper"] {
            border-color: var(--line) !important; border-radius: 16px !important;
        }
        [data-testid="stBaseButton-primary"] {
            background: var(--ag-green); border: 1px solid var(--ag-green);
            color: #FFFFFF; border-radius: 12px; font-weight: 700;
            min-height: 2.8rem;
        }
        [data-testid="stBaseButton-primary"]:hover {
            background: var(--forest); border-color: var(--forest); color: #FFFFFF;
        }
        [data-testid="stBaseButton-secondary"] {
            border-radius: 12px; border-color: #C8D8CA; color: var(--forest);
        }
        [data-testid="stWidgetLabel"] p { color: var(--ink); font-weight: 620; }
        input, textarea, [data-baseweb="select"] > div { border-radius: 10px !important; }
        .status-badge {
            display: inline-flex; align-items: center; gap: .45rem;
            padding: .42rem .75rem; border-radius: 999px;
            font-weight: 730; font-size: .82rem; border: 1px solid transparent;
        }
        .muted-note { color: var(--muted); font-size: .85rem; }
        @media (max-width: 760px) {
            .block-container { padding: 1rem .85rem 2rem; }
            .page-hero { padding: 1.3rem; border-radius: 17px; }
            [data-testid="stSidebar"] { min-width: 16rem !important; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        (
            '<div class="page-hero"><div class="hero-eyebrow">{eyebrow}</div>'
            "<h1>{title}</h1><p>{subtitle}</p></div>"
        ).format(eyebrow=eyebrow, title=title, subtitle=subtitle),
        unsafe_allow_html=True,
    )


def _section_header(title: str, subtitle: Optional[str] = None) -> None:
    st.markdown('<div class="eyebrow">SMART IRRIGATION</div>', unsafe_allow_html=True)
    st.subheader(title)
    if subtitle:
        st.markdown('<p class="section-intro">{}</p>'.format(subtitle), unsafe_allow_html=True)


def _initialize_session_state() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value


def _calculate_recommendation(
    conditions: dict[str, float],
    crop_type: str,
    area_m2: float,
    maximum_water_depth_mm: float,
) -> Optional[IrrigationRecommendation]:
    try:
        engine = IrrigationDecisionEngine(
            area_m2=area_m2,
            maximum_water_depth_mm=maximum_water_depth_mm,
        )
        return engine.recommend_from_conditions(
            soil_moisture=conditions["soil_moisture"],
            temperature=conditions["temperature"],
            humidity=conditions["humidity"],
            rainfall=conditions["rainfall"],
            crop_type=crop_type,
        )
    except (TypeError, ValueError, RuntimeError) as error:
        st.error("Unable to calculate an irrigation recommendation: {}".format(error))
        return None


def _current_conditions() -> dict[str, float]:
    return {
        "soil_moisture": st.session_state["soil_moisture"],
        "temperature": st.session_state["temperature"],
        "humidity": st.session_state["humidity"],
        "rainfall": st.session_state["rainfall"],
    }


def _status_badge(status: str) -> None:
    background, foreground = STATUS_BADGES[status]
    st.markdown(
        (
            '<div class="status-badge" style="background:{background};'
            'color:{foreground};border-color:{background};">'
            '<span aria-hidden="true">●</span>{status}</div>'
        ).format(
            background=background,
            foreground=foreground,
            status=status,
        ),
        unsafe_allow_html=True,
    )


def _render_recommendation(result: IrrigationRecommendation) -> None:
    first, second, third = st.columns(3)
    first.metric("💧 Irrigation demand", "{:.1f}%".format(result.demand_percent))
    second.metric(
        "🚿 Estimated water",
        "{:,.1f} L".format(result.estimated_water_liters),
    )
    with third:
        st.markdown("**🌱 Irrigation status**")
        _status_badge(result.status)

    st.progress(min(max(result.demand_percent / 100.0, 0.0), 1.0))
    st.info(result.recommendation)
    st.caption(
        "Estimate assumptions: {:,.2f} m² of land, {:.2f} mm base depth, "
        "crop factor {:.2f}. This is a configurable estimate, not a validated "
        "crop water requirement.".format(
            result.area_m2,
            result.maximum_water_depth_mm,
            result.crop_adjustment_factor,
        )
    )


def _environment_figure(conditions: dict[str, float]) -> go.Figure:
    chart_items = (
        ("Soil moisture", "soil_moisture", "%", 100),
        ("Temperature", "temperature", "°C", 50),
        ("Humidity", "humidity", "%", 100),
        ("Rainfall", "rainfall", "mm", 100),
    )
    figure = make_subplots(
        rows=2,
        cols=2,
        specs=[
            [{"type": "indicator"}, {"type": "indicator"}],
            [{"type": "indicator"}, {"type": "indicator"}],
        ],
        subplot_titles=tuple(item[0] for item in chart_items),
        vertical_spacing=0.22,
        horizontal_spacing=0.12,
    )
    for index, (label, key, unit, maximum) in enumerate(chart_items):
        figure.add_trace(
            go.Indicator(
                mode="gauge+number",
                value=float(conditions[key]),
                number={"suffix": " " + unit, "valueformat": ".1f"},
                gauge={
                    "axis": {"range": [0, maximum]},
                    "bar": {"color": "#238B57"},
                    "bgcolor": "#E7F0E8",
                    "borderwidth": 0,
                },
            ),
            row=index // 2 + 1,
            col=index % 2 + 1,
        )
    figure.update_layout(
        height=380,
        margin={"l": 22, "r": 22, "t": 52, "b": 12},
        paper_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
    )
    return figure


def _demand_figure(result: IrrigationRecommendation) -> go.Figure:
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=result.demand_percent,
            number={"suffix": "%", "valueformat": ".1f"},
            title={"text": "Fuzzy irrigation demand"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": STATUS_COLORS[result.status]},
                "bgcolor": "#E7F0E8",
                "steps": [
                    {"range": [0, 10], "color": "#e9f2e9"},
                    {"range": [10, 35], "color": "#eff4e5"},
                    {"range": [35, 70], "color": "#fbf3dc"},
                    {"range": [70, 100], "color": "#f8e9e1"},
                ],
                "threshold": {
                    "line": {"color": "#24372b", "width": 3},
                    "thickness": 0.8,
                    "value": result.demand_percent,
                },
            },
        )
    )
    figure.update_layout(
        height=280,
        margin={"l": 26, "r": 26, "t": 45, "b": 12},
        paper_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
    )
    return figure


def _render_overview() -> None:
    _page_header(
        "SMART AGRICULTURE · DECISION SUPPORT",
        "Smart Irrigation Intelligence",
        "Make smarter irrigation decisions with explainable AI.",
    )
    conditions = _current_conditions()
    result = _calculate_recommendation(
        conditions,
        st.session_state["crop_type"],
        st.session_state["area_m2"],
        st.session_state["maximum_water_depth_mm"],
    )
    st.caption(
        "Current dashboard inputs · Illustrative defaults until edited · "
        "No live sensor readings are connected."
    )

    st.markdown("#### Field conditions")
    first_row = st.columns(3)
    first_row[0].metric("💧 Soil moisture", "{:.0f}%".format(conditions["soil_moisture"]))
    first_row[1].metric("🌡️ Temperature", "{:.1f} °C".format(conditions["temperature"]))
    first_row[2].metric("💨 Relative humidity", "{:.0f}%".format(conditions["humidity"]))

    if result is not None:
        second_row = st.columns(3)
        second_row[0].metric("🌧️ Rainfall", "{:.0f} mm".format(conditions["rainfall"]))
        second_row[1].metric(
            "📈 Irrigation demand", "{:.1f}%".format(result.demand_percent)
        )
        with second_row[2]:
            st.markdown("**🌱 Current status**")
            _status_badge(result.status)

        st.markdown("")
        chart_column, decision_column = st.columns([1.2, 0.8], gap="large")
        with chart_column:
            with st.container(border=True):
                _section_header(
                    "Environmental snapshot",
                    "Each gauge uses the appropriate range for its measurement.",
                )
                st.plotly_chart(
                    _environment_figure(conditions),
                    width="stretch",
                    config={"displayModeBar": False},
                )
        with decision_column:
            with st.container(border=True):
                _section_header("Irrigation outlook")
                st.plotly_chart(
                    _demand_figure(result),
                    width="stretch",
                    config={"displayModeBar": False},
                )
                st.markdown("**Recommendation**")
                st.write(result.recommendation)
                st.caption(
                    "Estimated for {:.2f} m² using {:.2f} mm base depth. "
                    "This is a configurable estimate.".format(
                        result.area_m2, result.maximum_water_depth_mm
                    )
                )
    else:
        st.warning("The current input values could not produce a recommendation.")


def _render_prediction() -> None:
    _page_header(
        "FUZZY DECISION ENGINE",
        "Irrigation Prediction",
        "Set field conditions and generate a transparent, crop-aware recommendation.",
    )
    st.markdown(
        "Inputs are processed by the existing fuzzy engine. Rainfall is total "
        "millimetres for an observation period you choose; keep that period consistent."
    )

    with st.form("irrigation_recommendation_form", border=True):
        _section_header(
            "Configure field conditions",
            "Enter current observations and the assumptions used for the volume estimate.",
        )
        left, right = st.columns(2, gap="large")
        with left:
            st.slider(
                "Soil moisture (%)",
                min_value=0,
                max_value=100,
                step=1,
                key="soil_moisture",
            )
            st.slider(
                "Temperature (°C)",
                min_value=0.0,
                max_value=50.0,
                step=0.5,
                key="temperature",
            )
        with right:
            st.slider(
                "Humidity (%)",
                min_value=0,
                max_value=100,
                step=1,
                key="humidity",
            )
            st.slider(
                "Rainfall (mm)",
                min_value=0,
                max_value=100,
                step=1,
                key="rainfall",
            )

        st.markdown("#### Crop and water estimate")
        settings_crop, settings_area, settings_depth = st.columns(3)
        with settings_crop:
            st.selectbox("Crop", SUPPORTED_CROPS, key="crop_type")
        with settings_area:
            st.number_input(
                "Land area (m²)",
                min_value=0.1,
                max_value=1_000_000.0,
                step=1.0,
                key="area_m2",
            )
        with settings_depth:
            st.number_input(
                "Base water depth (mm)",
                min_value=0.1,
                max_value=1_000.0,
                step=1.0,
                key="maximum_water_depth_mm",
                help=(
                    "A configurable estimate assumption, not a scientifically "
                    "validated crop requirement."
                ),
            )
        submitted = st.form_submit_button(
            "Generate Irrigation Recommendation",
            type="primary",
            width="stretch",
        )

    if submitted:
        result = _calculate_recommendation(
            _current_conditions(),
            st.session_state["crop_type"],
            st.session_state["area_m2"],
            st.session_state["maximum_water_depth_mm"],
        )
        st.session_state["last_irrigation_recommendation"] = result
    else:
        result = st.session_state.get("last_irrigation_recommendation")

    if result is None:
        st.info("Adjust the inputs and select **Generate Irrigation Recommendation**.")
        return

    st.markdown("### Recommendation")
    _render_recommendation(result)

    explanation, charts = st.columns([0.85, 1.15], gap="large")
    with explanation:
        with st.container(border=True):
            _section_header(
                "Why this recommendation?",
                "A high-level view of how the fuzzy system reasons about conditions.",
            )
            st.markdown(
                "- **Soil moisture** establishes the baseline demand.\n"
                "- **Rainfall** can lower demand, particularly when soil is not "
                "very dry.\n"
                "- **High temperature or low humidity** can raise demand when "
                "soil is dry; their combined effect is also considered when "
                "moisture is adequate.\n"
                "- Active Mamdani rule outputs are aggregated and converted to "
                "a crisp demand score by centroid defuzzification."
            )
            st.caption(
                "The backend does not expose individual rule firing strengths; "
                "this panel explains the rule design without inventing a list "
                "of rules that fired."
            )
    with charts:
        with st.container(border=True):
            _section_header("Input and demand profile")
            st.plotly_chart(
                _environment_figure(_current_conditions()),
                width="stretch",
                config={"displayModeBar": False},
            )
            st.plotly_chart(
                _demand_figure(result),
                width="stretch",
                config={"displayModeBar": False},
            )


def _simulation_figure(rows: list[dict[str, object]]) -> go.Figure:
    names = [str(row["Scenario"]) for row in rows]
    demands = [float(row["Demand (%)"]) for row in rows]
    water = [float(row["Estimated water (L)"]) for row in rows]
    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Irrigation demand", "Estimated water requirement"),
        horizontal_spacing=0.15,
    )
    figure.add_trace(
        go.Bar(
            x=names,
            y=demands,
            marker_color=[STATUS_COLORS[str(row["Status"])] for row in rows],
            hovertemplate="%{x}<br>%{y:.1f}% demand<extra></extra>",
        ),
        row=1,
        col=1,
    )
    figure.add_trace(
        go.Bar(
            x=names,
            y=water,
            marker_color="#238B57",
            hovertemplate="%{x}<br>%{y:.1f} L<extra></extra>",
        ),
        row=1,
        col=2,
    )
    figure.update_yaxes(title_text="Demand (%)", range=[0, 100], row=1, col=1)
    figure.update_yaxes(
        title_text="Estimated water (L)", rangemode="tozero", row=1, col=2
    )
    figure.update_xaxes(tickangle=-15)
    figure.update_layout(
        height=390,
        showlegend=False,
        margin={"l": 25, "r": 25, "t": 64, "b": 82},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
    )
    return figure


def _scenario_results(
    crop: str, area: float, depth: float
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    engine = IrrigationDecisionEngine(
        area_m2=area,
        maximum_water_depth_mm=depth,
    )
    for scenario in SIMULATION_SCENARIOS:
        result = engine.recommend_from_conditions(
            soil_moisture=scenario["soil_moisture"],
            temperature=scenario["temperature"],
            humidity=scenario["humidity"],
            rainfall=scenario["rainfall"],
            crop_type=crop,
        )
        rows.append(
            {
                "Scenario": scenario["name"],
                "Icon": scenario["icon"],
                "Soil moisture (%)": scenario["soil_moisture"],
                "Temperature (°C)": scenario["temperature"],
                "Humidity (%)": scenario["humidity"],
                "Rainfall (mm)": scenario["rainfall"],
                "Demand (%)": round(result.demand_percent, 1),
                "Status": result.status,
                "Estimated water (L)": round(result.estimated_water_liters, 1),
                "Recommendation": result.recommendation,
            }
        )
    return rows


def _render_simulation() -> None:
    _page_header(
        "WHAT-IF PLANNING",
        "Scenario Simulation",
        "Compare dry, normal, and wet field conditions using the same decision engine.",
    )
    st.warning(
        "These scenarios are simulated examples for demonstration only. "
        "They are not live sensor readings or field observations."
    )
    controls, context = st.columns([1, 2], vertical_alignment="bottom")
    with controls:
        crop = st.selectbox(
            "Crop",
            SUPPORTED_CROPS,
            index=SUPPORTED_CROPS.index(st.session_state["crop_type"]),
            key="simulation_crop",
        )
    area = st.session_state["area_m2"]
    depth = st.session_state["maximum_water_depth_mm"]
    with context:
        st.caption(
            "Estimate basis: {:,.2f} m² · {:.2f} mm base depth · neutral crop "
            "adjustment factor.".format(area, depth)
        )

    try:
        rows = _scenario_results(crop, area, depth)
    except (TypeError, ValueError, RuntimeError) as error:
        st.error("Unable to run the scenario simulation: {}".format(error))
        return

    cards = st.columns(3, gap="medium")
    for column, scenario, result in zip(cards, SIMULATION_SCENARIOS, rows):
        with column:
            with st.container(border=True):
                st.markdown(
                    '<div class="eyebrow">{}</div><h3>{} {}</h3>'.format(
                        "SIMULATED SCENARIO",
                        scenario["icon"],
                        scenario["name"],
                    ),
                    unsafe_allow_html=True,
                )
                st.caption(
                    "Soil {:.0f}% · Temp {:.1f} °C · Humidity {:.0f}% · "
                    "Rain {:.0f} mm".format(
                        scenario["soil_moisture"],
                        scenario["temperature"],
                        scenario["humidity"],
                        scenario["rainfall"],
                    )
                )
                _status_badge(str(result["Status"]))
                demand_column, water_column = st.columns(2)
                demand_column.metric("Demand", "{:.1f}%".format(result["Demand (%)"]))
                water_column.metric(
                    "Estimated water",
                    "{:.1f} L".format(result["Estimated water (L)"]),
                )
                st.write(str(result["Recommendation"]))

    st.markdown("### Scenario comparison")
    st.plotly_chart(
        _simulation_figure(rows),
        width="stretch",
        config={"displayModeBar": False},
    )
    with st.expander("View scenario inputs and recommendation details"):
        table_rows = [
            {key: value for key, value in row.items() if key != "Icon"}
            for row in rows
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)


def _environment_comparison_figure(rows: list[dict[str, object]]) -> go.Figure:
    rainfall_sizes = [
        12 + min(float(row["Rainfall (mm)"]), 100.0) * 0.22 for row in rows
    ]
    figure = go.Figure(
        go.Scatter(
            x=[row["Soil moisture (%)"] for row in rows],
            y=[row["Temperature (°C)"] for row in rows],
            mode="markers+text",
            text=[row["Scenario"] for row in rows],
            textposition="top center",
            customdata=[
                [row["Humidity (%)"], row["Rainfall (mm)"], row["Status"]]
                for row in rows
            ],
            marker={
                "size": rainfall_sizes,
                "color": [row["Humidity (%)"] for row in rows],
                "colorscale": [[0, "#A3D977"], [1, "#123D2A"]],
                "showscale": True,
                "colorbar": {"title": "Humidity (%)"},
                "line": {"color": "#FFFFFF", "width": 2},
                "opacity": 0.9,
            },
            hovertemplate=(
                "%{text}<br>Soil moisture: %{x:.0f}%"
                "<br>Temperature: %{y:.1f} °C"
                "<br>Humidity: %{customdata[0]:.0f}%"
                "<br>Rainfall: %{customdata[1]:.0f} mm"
                "<br>Status: %{customdata[2]}<extra></extra>"
            ),
        )
    )
    figure.update_xaxes(title_text="Soil moisture (%)", range=[0, 100])
    figure.update_yaxes(title_text="Temperature (°C)", range=[0, 50])
    figure.update_layout(
        height=370,
        margin={"l": 35, "r": 30, "t": 24, "b": 42},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
        showlegend=False,
    )
    return figure


def _demand_analysis_figure(rows: list[dict[str, object]]) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            x=[row["Scenario"] for row in rows],
            y=[row["Demand (%)"] for row in rows],
            marker_color=[STATUS_COLORS[str(row["Status"])] for row in rows],
            text=["{:.1f}%".format(row["Demand (%)"]) for row in rows],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.1f}% demand<extra></extra>",
        )
    )
    for level, label in ((10, "No irrigation"), (35, "Low"), (70, "Moderate")):
        figure.add_hline(
            y=level,
            line_dash="dot",
            line_color="#AAB8AC",
            annotation_text=label,
            annotation_position="top left",
            annotation_font_color="#66746B",
        )
    figure.update_yaxes(title_text="Irrigation demand (%)", range=[0, 110])
    figure.update_layout(
        height=370,
        margin={"l": 30, "r": 20, "t": 28, "b": 50},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
        showlegend=False,
    )
    return figure


def _water_comparison_figure(rows: list[dict[str, object]]) -> go.Figure:
    figure = go.Figure(
        go.Bar(
            y=[row["Scenario"] for row in rows],
            x=[row["Estimated water (L)"] for row in rows],
            orientation="h",
            marker_color="#238B57",
            text=["{:.1f} L".format(row["Estimated water (L)"]) for row in rows],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.1f} L estimated<extra></extra>",
        )
    )
    figure.update_xaxes(title_text="Estimated water (L)", rangemode="tozero")
    figure.update_layout(
        height=300,
        margin={"l": 30, "r": 45, "t": 20, "b": 42},
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"color": "#123D2A"},
        showlegend=False,
    )
    return figure


def _render_analytics() -> None:
    _page_header(
        "FIELD PERFORMANCE",
        "Analytics",
        "Explore how environmental conditions shape demand and estimated water use.",
    )
    st.info(
        "These charts compare the dashboard's three simulated scenarios using "
        "the current crop and estimate settings. They are not historical or live "
        "farm analytics."
    )
    crop = st.session_state["crop_type"]
    area = st.session_state["area_m2"]
    depth = st.session_state["maximum_water_depth_mm"]
    try:
        rows = _scenario_results(crop, area, depth)
    except (TypeError, ValueError, RuntimeError) as error:
        st.error("Unable to calculate analytics: {}".format(error))
        return

    st.caption(
        "Crop: {} · Area: {:,.2f} m² · Base depth: {:.2f} mm".format(
            crop, area, depth
        )
    )
    top, bottom = st.columns(2, gap="large")
    with top:
        with st.container(border=True):
            _section_header(
                "Environmental parameter comparison",
                "Soil moisture vs. temperature; humidity is color and rainfall is marker size.",
            )
            st.plotly_chart(
                _environment_comparison_figure(rows),
                width="stretch",
                config={"displayModeBar": False},
            )
        with st.container(border=True):
            _section_header(
                "Irrigation demand analysis",
                "Demand scores with the decision engine's status bands.",
            )
            st.plotly_chart(
                _demand_analysis_figure(rows),
                width="stretch",
                config={"displayModeBar": False},
            )
    with bottom:
        with st.container(border=True):
            _section_header(
                "Water requirement comparison",
                "Estimated quantities from the configured area and base depth.",
            )
            st.plotly_chart(
                _water_comparison_figure(rows),
                width="stretch",
                config={"displayModeBar": False},
            )
        with st.container(border=True):
            _section_header(
                "Scenario comparison",
                "Demand and estimated water shown on separate axes.",
            )
            st.plotly_chart(
                _simulation_figure(rows),
                width="stretch",
                config={"displayModeBar": False},
            )


def _render_about() -> None:
    _page_header(
        "PLATFORM GUIDE",
        "About Smart Irrigation AI",
        "A transparent decision-support workflow for smarter irrigation planning.",
    )
    st.markdown(
        "The system combines a generic Mamdani fuzzy inference engine with a "
        "separate crop-aware decision layer. It is designed to explain and "
        "compare recommendations—not to operate irrigation hardware."
    )

    module_cards = st.columns(2, gap="large")
    with module_cards[0]:
        with st.container(border=True):
            _section_header("🌿 Fuzzy Logic Engine")
            st.write(
                "Maps soil moisture, temperature, humidity, and rainfall to a "
                "0–100% irrigation-demand score using membership functions, "
                "Mamdani rules, and centroid defuzzification."
            )
    with module_cards[1]:
        with st.container(border=True):
            _section_header("💧 Irrigation Decision Engine")
            st.write(
                "Converts demand to an estimated water quantity using the "
                "configured field area, base depth, and crop settings. The "
                "calculation is an estimate, not a validated crop water demand."
            )
    module_cards = st.columns(2, gap="large")
    with module_cards[0]:
        with st.container(border=True):
            _section_header("🧠 Optional ML Module")
            st.write(
                "Compares Random Forest and Decision Tree regression only when "
                "a genuine, independently labeled dataset is available. ML "
                "metrics are evaluated on a held-out split."
            )
    with module_cards[1]:
        with st.container(border=True):
            _section_header("📡 Data and limitations")
            st.write(
                "No live sensor connection is configured. Simulation values "
                "are labelled examples. Crop factors and water depths are "
                "configurable assumptions; verify local agronomic guidance."
            )

    st.markdown("### Input ranges")
    st.dataframe(
        [
            {"Input": "Soil moisture", "Unit": "%", "Range": "0–100"},
            {"Input": "Temperature", "Unit": "°C", "Range": "0–50"},
            {"Input": "Humidity", "Unit": "% RH", "Range": "0–100"},
            {
                "Input": "Rainfall",
                "Unit": "mm over a consistent observation period",
                "Range": "0–100",
            },
        ],
        width="stretch",
        hide_index=True,
    )


@st.cache_resource(show_spinner="Loading the trained forecasting model...")
def _load_forecasting_model(model_path: str, modified_time_ns: int) -> object:
    return joblib.load(model_path)


def _render_ml_prediction() -> None:
    _page_header(
        "SOIL-MOISTURE FORECAST",
        "ML Prediction",
        "Enter a probe's latest readings to estimate soil moisture about 24 hours ahead.",
    )
    st.warning(
        "This is a sensor-based soil-moisture forecast, not a verified "
        "irrigation water-demand or water-volume prediction. Inputs are entered "
        "manually; no live sensor connection is configured."
    )

    if not DEFAULT_MODEL_PATH.is_file():
        st.error(
            "The trained forecasting model is missing. Expected file: `{}`."
            .format(DEFAULT_MODEL_PATH)
        )
        return

    try:
        artifact = _load_forecasting_model(
            str(DEFAULT_MODEL_PATH),
            DEFAULT_MODEL_PATH.stat().st_mtime_ns,
        )
    except (
        OSError,
        EOFError,
        ValueError,
        pickle.UnpicklingError,
        ImportError,
        AttributeError,
    ) as error:
        st.error("The forecasting model could not be loaded: {}".format(error))
        return

    if (
        not isinstance(artifact, dict)
        or artifact.get("artifact_version") != 1
        or artifact.get("target_name") != TARGET_COLUMN
        or artifact.get("feature_names") != list(FEATURE_COLUMNS)
    ):
        st.error(
            "The saved model metadata does not match the forecasting feature schema."
        )
        return

    evaluation = None
    if DEFAULT_RESULTS_PATH.is_file():
        try:
            evaluation = json.loads(
                DEFAULT_RESULTS_PATH.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as error:
            st.warning("Evaluation metrics could not be loaded: {}".format(error))
    if evaluation is not None and not isinstance(evaluation, dict):
        st.warning("Evaluation metrics file has an invalid format.")
        evaluation = None
    else:
        st.info("Evaluation metrics file is missing; predictions are still available.")

    st.caption(
        "Selected predictor: {} · Target: {} · Horizon: approximately 24 hours"
        .format(
            artifact["selected_predictor"].replace("_", " ").title(),
            TARGET_COLUMN,
        )
    )
    if (
        evaluation
        and isinstance(evaluation.get("test_metrics"), dict)
    ):
        test_metrics = evaluation["test_metrics"]
        if not all(
            isinstance(test_metrics.get(name), dict)
            for name in ("random_forest", "persistence")
        ):
            st.warning("Evaluation metrics do not match the saved model format.")
            test_metrics = None
    else:
        test_metrics = None

    if test_metrics:
        st.markdown("#### Held-out test-set metrics")
        metric_columns = st.columns(3)
        for column, metric_name in zip(
            metric_columns, ("mae", "rmse", "r2")
        ):
            selected_metrics = test_metrics.get(
                artifact["selected_predictor"], {}
            )
            value = selected_metrics.get(metric_name)
            label = {
                "mae": "Selected model MAE",
                "rmse": "Selected model RMSE",
                "r2": "Selected model R²",
            }[metric_name]
            column.metric(
                label,
                _format_ml_metric(value),
            )
        forest_metrics = test_metrics.get("random_forest", {})
        baseline_metrics = test_metrics.get("persistence", {})
        st.caption(
            "Random Forest — MAE {}, RMSE {}, R² {} · Persistence — MAE {}, "
            "RMSE {}, R² {}".format(
                _format_ml_metric(forest_metrics.get("mae")),
                _format_ml_metric(forest_metrics.get("rmse")),
                _format_ml_metric(forest_metrics.get("r2")),
                _format_ml_metric(baseline_metrics.get("mae")),
                _format_ml_metric(baseline_metrics.get("rmse")),
                _format_ml_metric(baseline_metrics.get("r2")),
            )
        )
        st.caption(
            "Metrics are from the prepared held-out test partition and are not "
            "independent agronomic validation."
        )
    else:
        st.info("Test metrics are unavailable.")

    st.markdown("#### Enter sensor history")
    probe_ids = ["SUT00001", "SUT00002", "SUT00003", "SUT00004", "SUT00005"]
    with st.form("soil_moisture_forecast_form"):
        sensor_id = st.selectbox("Soil-moisture sensor", probe_ids)
        first, second = st.columns(2)
        with first:
            current = st.number_input(
                "Current soil moisture (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
                help="Enter the latest valid reading for the selected sensor.",
            )
            lag_1 = st.number_input(
                "Previous reading 1 (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
            lag_2 = st.number_input(
                "Previous reading 2 (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
            lag_3 = st.number_input(
                "Previous reading 3 (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
            rolling_mean = st.number_input(
                "Trailing 6-hour mean (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
            rolling_min = st.number_input(
                "Trailing 6-hour minimum (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
            rolling_max = st.number_input(
                "Trailing 6-hour maximum (%)",
                min_value=0.0,
                max_value=100.0,
                value=None,
                step=0.1,
            )
        with second:
            trend = st.number_input(
                "Recent moisture trend (percentage points/hour)",
                min_value=-500.0,
                max_value=500.0,
                value=None,
                step=0.1,
            )
            elapsed = st.number_input(
                "Hours since previous reading",
                min_value=0.001,
                max_value=24.0,
                value=None,
                step=0.1,
            )
            feature_date = st.date_input("Feature date", value=date.today())
            feature_time = st.time_input(
                "Feature time", value=time(hour=12, minute=0)
            )
            st.caption(
                "Enter the 6-hour statistics from readings up to and including "
                "the current reading. The date/time generates calendar features."
            )
        submitted = st.form_submit_button("Predict soil moisture at ~24 hours")

    if not submitted:
        return

    required_values = {
        "Current moisture": current,
        "Previous reading 1": lag_1,
        "Previous reading 2": lag_2,
        "Previous reading 3": lag_3,
        "Trailing 6-hour mean": rolling_mean,
        "Trailing 6-hour minimum": rolling_min,
        "Trailing 6-hour maximum": rolling_max,
        "Moisture trend": trend,
        "Hours since previous reading": elapsed,
    }
    missing = [name for name, value in required_values.items() if value is None]
    if missing:
        st.error("Enter all required inputs: {}.".format(", ".join(missing)))
        return
    if rolling_min > rolling_mean or rolling_mean > rolling_max:
        st.error(
            "Trailing statistics must satisfy minimum ≤ mean ≤ maximum."
        )
        return
    if not rolling_min <= current <= rolling_max:
        st.error(
            "The current reading must fall between the trailing minimum and maximum."
        )
        return

    hour = (
        feature_time.hour
        + feature_time.minute / 60
        + feature_time.second / 3600
    )
    weekday = feature_date.weekday()
    feature_values = {
        "soil_moisture_current_pct": current,
        "soil_moisture_lag_1_pct": lag_1,
        "soil_moisture_lag_2_pct": lag_2,
        "soil_moisture_lag_3_pct": lag_3,
        "soil_moisture_rolling_6h_mean_pct": rolling_mean,
        "soil_moisture_rolling_6h_min_pct": rolling_min,
        "soil_moisture_rolling_6h_max_pct": rolling_max,
        "soil_moisture_trend_pct_points_per_hour": trend,
        "hours_since_previous_observation": elapsed,
        "time_of_day_hour": hour,
        "time_of_day_sin": float(np.sin(2 * np.pi * hour / 24)),
        "time_of_day_cos": float(np.cos(2 * np.pi * hour / 24)),
        "day_of_week": weekday,
        "day_of_week_sin": float(np.sin(2 * np.pi * weekday / 7)),
        "day_of_week_cos": float(np.cos(2 * np.pi * weekday / 7)),
        "current_moisture_is_zero": bool(current == 0),
    }
    features = pd.DataFrame(
        [[feature_values[column] for column in FEATURE_COLUMNS]],
        columns=list(FEATURE_COLUMNS),
    )
    try:
        selected_prediction = float(
            predict_with_artifact(artifact, features)[0]
        )
        forest = artifact.get("random_forest")
        forest_prediction = (
            float(forest.predict(features)[0]) if forest is not None else None
        )
    except (KeyError, TypeError, ValueError, RuntimeError, AttributeError) as error:
        st.error("Could not generate the forecast: {}".format(error))
        return

    st.success("Forecast generated for sensor {}.".format(sensor_id))
    result_column, detail_column = st.columns(2)
    result_column.metric(
        "Predicted soil moisture at ~24 hours",
        "{:.1f}%".format(selected_prediction),
    )
    detail_column.metric(
        "Random Forest estimate",
        (
            "{:.1f}%".format(forest_prediction)
            if forest_prediction is not None
            else "Unavailable"
        ),
    )
    st.caption(
        "The displayed forecast uses the predictor selected on validation MAE: "
        "{}. Sensor ID is for context; it is not an input feature."
        .format(artifact["selected_predictor"].replace("_", " ").title())
    )
    st.info(
        "This is a sensor-based forecast of a future moisture reading. It is "
        "not a verified irrigation water-demand recommendation, does not "
        "calculate water volume, and does not replace agronomic judgment."
    )


def _format_ml_metric(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "Unavailable"
    return "{:.3f}".format(number) if np.isfinite(number) else "Unavailable"


def main() -> None:
    st.set_page_config(
        page_title="Smart Irrigation AI",
        page_icon="🌱",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme()
    _initialize_session_state()

    with st.sidebar:
        st.markdown(
            '<div class="brand-lockup"><div class="brand-mark">🌱</div>'
            '<div><div class="brand-title">Smart Irrigation AI</div>'
            '<div class="brand-subtitle">AGRICULTURE INTELLIGENCE</div></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="side-kicker">Workspace</div>', unsafe_allow_html=True)
        page = st.radio(
            "Navigate",
            PAGE_OPTIONS,
            label_visibility="collapsed",
            key="active_page",
        )
        st.divider()
        st.markdown(
            '<div class="sidebar-foot">● &nbsp; Decision support only<br>'
            'No live sensor connection</div>',
            unsafe_allow_html=True,
        )

    renderers = {
        "overview": _render_overview,
        "prediction": _render_prediction,
        "simulation": _render_simulation,
        "ml": _render_ml_prediction,
        "analytics": _render_analytics,
        "about": _render_about,
    }
    renderers[PAGE_HANDLERS[page]]()


if __name__ == "__main__":
    main()
