"""
Evidence-Based Employee Pulse Survey Dashboard (v2.0)
-----------------------------------------------------
Interactive Streamlit + Plotly analytics application powered by `survey_schema.py`
and `analyzer.py`. Supports both the 35-item Annual Baseline and 15-17 item
Core + Rotating Module pulse exports.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import analyzer
from analyzer import (
    analyze_survey,
    compute_segment_matrix,
    load_survey_data,
    run_driver_analysis,
)
from survey_schema import (
    CONSTRUCTS,
    CYCLE_PRESETS,
    QUALITATIVE_PROMPTS,
    SCALES,
    SURVEY_ITEMS,
)

DEFAULT_MIN_GROUP_SIZE: int = getattr(analyzer, "MIN_GROUP_SIZE", 5)

NET_NEW_V2_CONSTRUCTS: set[str] = getattr(
    analyzer,
    "NET_NEW_V2_CONSTRUCTS",
    {
        "work_engagement",
        "burnout_risk",
        "operational_constraints",
        "workplace_telepressure",
        "org_support_autonomy",
        "perceived_justice",
    },
)

st.set_page_config(
    page_title="Pulse Survey v2.0 | People Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    .coaching-card {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        border-radius: 8px;
        padding: 14px 18px;
        margin-bottom: 12px;
    }
    .sarcasm-card {
        background-color: #fffbeb;
        border-left: 4px solid #d97706;
        border-radius: 8px;
        padding: 12px 16px;
        margin-bottom: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    """Read an attribute or dictionary key safely."""
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _fmt_score(val: Any, suffix: str = "") -> str:
    """Format numeric scores cleanly, returning 'N/A' when missing or NaN."""
    if val is None or pd.isna(val):
        return "N/A"
    return f"{float(val):.2f}{suffix}"


def _resolve_filtered_df(
    raw_df: pd.DataFrame,
    results: dict[str, Any],
    departments: Sequence[str] | None,
    work_modes: Sequence[str] | None,
    tenure_bands: Sequence[str] | None,
) -> pd.DataFrame:
    """
    Retrieve the filtered DataFrame from `analyze_survey` output regardless of
    analyzer version, falling back to `composites.index` or direct filtering.
    """
    for candidate_key in ("filtered_df", "df", "data"):
        candidate = results.get(candidate_key)
        if isinstance(candidate, pd.DataFrame):
            return candidate

    composites = results.get("composites")
    if isinstance(composites, pd.DataFrame) and not composites.empty:
        shared_idx = raw_df.index.intersection(composites.index)
        if len(shared_idx) > 0:
            return raw_df.loc[shared_idx].copy()

    mask = pd.Series(True, index=raw_df.index)
    if departments and "department" in raw_df.columns:
        mask &= raw_df["department"].astype(str).isin([str(v) for v in departments])
    if work_modes and "work_mode" in raw_df.columns:
        mask &= raw_df["work_mode"].astype(str).isin([str(v) for v in work_modes])
    if tenure_bands and "tenure_band" in raw_df.columns:
        mask &= raw_df["tenure_band"].astype(str).isin([str(v) for v in tenure_bands])
    return raw_df.loc[mask].copy()


@st.cache_data(show_spinner=False)
def _cached_load_csv(path_str: str) -> pd.DataFrame:
    return load_survey_data(Path(path_str))


def _load_selected_dataset() -> tuple[pd.DataFrame | None, str]:
    """Sidebar data-source selector supporting demo CSVs and custom uploads."""
    st.sidebar.header("1. Data & Cycle Architecture")

    source_options = {
        "Annual Full Baseline (35 items) — v2": "pulse_survey_v2_baseline.csv",
        "Q1 Rotating Pulse (Core + Module 1, 15 items) — v2": "pulse_survey_v2_q1.csv",
        "Upload Custom CSV": "__upload__",
    }
    choice = st.sidebar.selectbox("Dataset Source", list(source_options.keys()), index=0)
    selected_target = source_options[choice]

    if selected_target == "__upload__":
        uploaded = st.sidebar.file_uploader("Upload Pulse Survey v2 CSV", type=["csv"])
        if uploaded is None:
            return None, "No file uploaded"
        return load_survey_data(pd.read_csv(uploaded)), uploaded.name

    csv_path = Path(selected_target)
    if not csv_path.exists():
        st.sidebar.error(
            f"Demo file `{csv_path}` not found. Run `python generate_data.py` first."
        )
        return None, str(csv_path)

    return _cached_load_csv(str(csv_path)), csv_path.name


def _build_segment_heatmap(
    df: pd.DataFrame,
    composites: pd.DataFrame,
    group_col: str,
    min_group_size: int,
) -> go.Figure:
    """
    Build a scale-safe, polarity-aware Plotly heatmap:
      - Resources on top, dashed separator, Risk/Strain (*) on bottom
      - Cell text shows native construct mean or em-dash when suppressed
      - Cell color uses directional 0-100 Health Index
    """
    means_mat = compute_segment_matrix(
        df,
        group_col=group_col,
        composites=composites,
        min_group_size=min_group_size,
        value_mode="mean",
    )
    health_mat = compute_segment_matrix(
        df,
        group_col=group_col,
        composites=composites,
        min_group_size=min_group_size,
        value_mode="health_index",
    )

    present_cids = [c for c in composites.columns if c in CONSTRUCTS]
    resource_cids = [c for c in present_cids if CONSTRUCTS[c]["polarity"] == "resource"]
    stressor_cids = [c for c in present_cids if CONSTRUCTS[c]["polarity"] == "stressor"]
    ordered_cids = resource_cids + stressor_cids

    y_labels: list[str] = []
    for cid in ordered_cids:
        meta = CONSTRUCTS[cid]
        scale = SCALES[meta["scale_type"]]
        if meta["polarity"] == "stressor":
            tag = "risk" if meta["scale_type"] == "freq_5" else "strain"
            y_labels.append(f"{meta['short_name']}* ({scale['min']}-{scale['max']} {tag})")
        else:
            y_labels.append(f"{meta['short_name']} ({scale['min']}-{scale['max']})")

    x_labels: list[str] = []
    for grp_name, row in means_mat.iterrows():
        n_grp = int(row.get("n", 0))
        if bool(row.get("suppressed", False)):
            x_labels.append(f"{grp_name}*<br>(n={n_grp}, suppressed)")
        else:
            x_labels.append(f"{grp_name}<br>(n={n_grp})")

    z_vals: list[list[float | None]] = []
    text_vals: list[list[str]] = []
    hover_vals: list[list[str]] = []

    for cid in ordered_cids:
        meta = CONSTRUCTS[cid]
        scale_min = SCALES[meta["scale_type"]]["min"]
        scale_max = SCALES[meta["scale_type"]]["max"]
        z_row: list[float | None] = []
        t_row: list[str] = []
        h_row: list[str] = []
        for grp_name in means_mat.index:
            suppressed = bool(means_mat.loc[grp_name, "suppressed"])
            n_grp = int(means_mat.loc[grp_name, "n"])
            raw_m = means_mat.loc[grp_name, cid] if cid in means_mat.columns else np.nan
            raw_h = health_mat.loc[grp_name, cid] if cid in health_mat.columns else np.nan
            if suppressed or pd.isna(raw_m) or pd.isna(raw_h):
                z_row.append(None)
                t_row.append("—")
                h_row.append(
                    f"<b>{grp_name}</b> (n={n_grp})<br>"
                    f"Suppressed or unavailable (< {min_group_size})"
                )
            else:
                m_val = float(raw_m)
                h_val = float(raw_h)
                z_row.append(h_val)
                t_row.append(f"{m_val:.2f}")
                h_row.append(
                    f"<b>{grp_name}</b> (n={n_grp})<br>"
                    f"Construct: {meta['name']}<br>"
                    f"Native Mean: <b>{m_val:.2f}</b> ({scale_min}-{scale_max})<br>"
                    f"Favorability Index: <b>{h_val:.1f}/100</b>"
                )
        z_vals.append(z_row)
        text_vals.append(t_row)
        hover_vals.append(h_row)

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            text=text_vals,
            texttemplate="%{text}",
            textfont={"size": 12},
            hovertext=hover_vals,
            hoverinfo="text",
            colorscale="RdYlGn",
            zmin=15,
            zmax=85,
            xgap=2,
            ygap=2,
            colorbar=dict(title="Favorability<br>(0–100)", ticksuffix=""),
        )
    )

    if resource_cids and stressor_cids:
        split_y = len(resource_cids) - 0.5
        fig.add_hline(
            y=split_y,
            line_dash="dash",
            line_color="#0f172a",
            line_width=2,
        )

    fig.update_yaxes(autorange="reversed")
    fig.update_layout(
        title="Segment Construct Means (*Risk/Strain Scales Inverted for Color)",
        height=max(420, 34 * len(ordered_cids) + 120),
        margin=dict(l=10, r=10, t=55, b=20),
        xaxis=dict(side="bottom"),
    )
    return fig


def _build_rwa_chart(driver_res: dict[str, Any], criterion_label: str) -> go.Figure:
    """
    Build a horizontal bar chart of Relative Weight Analysis (% of R^2) or
    Spearman |r| color-coded by Net-New v2 Constructs vs. Upgraded Q4 Constructs.
    """
    tbl: pd.DataFrame = driver_res["table"].copy()
    is_rwa = driver_res.get("method") == "rwa_and_ols" and "rescaled_rwa_pct" in tbl.columns

    if is_rwa:
        x_col = "rescaled_rwa_pct"
        r2_pct = float(driver_res.get("r2", 0.0)) * 100.0
        x_title = f"Rescaled Relative Weight (% of Total R² = {r2_pct:.1f}%)"
        tbl = tbl.sort_values(x_col, ascending=True)
        betas = tbl["std_beta"] if "std_beta" in tbl.columns else [0.0] * len(tbl)
        text_labels = [f"{v:.1f}% (β={b:+.2f})" for v, b in zip(tbl[x_col], betas)]
    else:
        tbl["abs_spearman"] = tbl["spearman_r"].abs()
        x_col = "abs_spearman"
        x_title = "|Spearman Rank Correlation r| (Small-Sample Mode)"
        tbl = tbl.sort_values(x_col, ascending=True)
        p_vals = tbl["spearman_p"] if "spearman_p" in tbl.columns else [np.nan] * len(tbl)
        text_labels = [
            f"r={r:+.2f} (p={p:.3f})" if pd.notna(p) else f"r={r:+.2f}"
            for r, p in zip(tbl["spearman_r"], p_vals)
        ]

    is_v2 = (
        tbl["is_net_new_v2"]
        if "is_net_new_v2" in tbl.columns
        else tbl["construct_id"].isin(NET_NEW_V2_CONSTRUCTS)
    )
    tbl["construct_origin"] = np.where(
        is_v2,
        "Net-New v2 Construct",
        "Upgraded Q4 Construct",
    )

    hover_cfg: dict[str, Any] = {"construct_origin": False}
    if "module" in tbl.columns:
        hover_cfg["module"] = True
    if "spearman_r" in tbl.columns:
        hover_cfg["spearman_r"] = ":.3f"
    if "spearman_p" in tbl.columns:
        hover_cfg["spearman_p"] = ":.4f"

    fig = px.bar(
        tbl,
        x=x_col,
        y="short_name",
        color="construct_origin",
        orientation="h",
        text=text_labels,
        color_discrete_map={
            "Net-New v2 Construct": "#d95f02",
            "Upgraded Q4 Construct": "#386cb0",
        },
        hover_data=hover_cfg,
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        title=f"{criterion_label} Drivers — Orange = Net-New v2 | Blue = Upgraded Q4",
        xaxis_title=x_title,
        yaxis_title="",
        legend_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=max(400, 34 * len(tbl) + 120),
        margin=dict(l=10, r=70, t=65, b=30),
    )
    return fig


def main() -> None:
    raw_df, file_label = _load_selected_dataset()
    if raw_df is None:
        st.title("Evidence-Based Pulse Survey Analytics (v2.0)")
        st.info("Select a demo dataset or upload a pulse survey CSV in the sidebar to begin.")
        return

    st.sidebar.subheader("2. Module View & Cohort Filters")
    preset_choice = st.sidebar.selectbox(
        "Module Slice",
        ["Auto-Detect from CSV"] + list(CYCLE_PRESETS.keys()),
        index=0,
    )
    selected_modules = (
        CYCLE_PRESETS[preset_choice]["modules"]
        if preset_choice != "Auto-Detect from CSV"
        else None
    )

    dept_options = (
        sorted(raw_df["department"].dropna().unique())
        if "department" in raw_df.columns
        else []
    )
    mode_options = (
        sorted(raw_df["work_mode"].dropna().unique())
        if "work_mode" in raw_df.columns
        else []
    )
    tenure_options = (
        sorted(raw_df["tenure_band"].dropna().unique())
        if "tenure_band" in raw_df.columns
        else []
    )

    sel_depts = st.sidebar.multiselect("Department", dept_options, default=[])
    sel_modes = st.sidebar.multiselect("Work Mode", mode_options, default=[])
    sel_tenures = st.sidebar.multiselect("Tenure Band", tenure_options, default=[])

    st.sidebar.subheader("3. Privacy & Governance")
    min_group_size = st.sidebar.number_input(
        "Minimum Reporting Threshold (n)",
        min_value=3,
        max_value=20,
        value=DEFAULT_MIN_GROUP_SIZE,
        step=1,
    )
    strict_guard = st.sidebar.checkbox(
        "Complementary Subtraction Guard",
        value=True,
        help="Blocks filter selections whose excluded remainder leaves 0 < n < threshold.",
    )

    results = analyze_survey(
        raw_df,
        departments=sel_depts or None,
        work_modes=sel_modes or None,
        tenure_bands=sel_tenures or None,
        modules=selected_modules,
        min_group_size=int(min_group_size),
        strict_subtraction_guard=strict_guard,
    )

    val = results.get("validation")
    priv = results.get("privacy")

    detected_preset = _get_field(val, "detected_preset", "Custom")
    detected_modules = _get_field(val, "detected_modules", [])
    available_items = _get_field(val, "available_items", [])
    available_constructs = _get_field(val, "available_constructs", [])
    val_warnings = _get_field(val, "warnings", [])

    st.title("Evidence-Based Pulse Survey Diagnostic Dashboard (v2.0)")
    st.caption(
        f"Source: **{file_label}** · Preset: **{detected_preset}** · "
        f"Active Modules: **{', '.join(detected_modules)}** "
        f"({len(available_items)} items, {len(available_constructs)} constructs)"
    )

    if val_warnings:
        with st.expander(
            f"Schema & Privacy Governance Notices ({len(val_warnings)})", expanded=False
        ):
            for w in val_warnings:
                st.warning(w)

    priv_allowed = bool(_get_field(priv, "allowed", True))
    if not priv_allowed:
        priv_msg = _get_field(priv, "message", "Selection blocked by privacy threshold.")
        priv_min = _get_field(priv, "min_group_size", int(min_group_size))
        st.error(f"🔒 **{priv_msg}**")
        st.info(
            "Adjust your sidebar cohort filters (or select multiple departments/work modes) "
            "so both the selected slice and any excluded remainder contain at least "
            f"**n = {priv_min}** respondents."
        )
        st.stop()

    cs: pd.DataFrame = results.get("construct_summary", pd.DataFrame())
    composites: pd.DataFrame = results.get("composites", pd.DataFrame())
    filtered_df = _resolve_filtered_df(
        raw_df,
        results,
        departments=sel_depts or None,
        work_modes=sel_modes or None,
        tenure_bands=sel_tenures or None,
    )

    n_filtered = int(_get_field(priv, "n_filtered", len(filtered_df)))
    n_total = int(_get_field(priv, "n_total", len(raw_df)))

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Active Cohort Size",
        f"n = {n_filtered}",
        f"{n_filtered / max(1, n_total) * 100:.0f}% of {n_total} responses",
    )

    if not cs.empty and "construct_id" in cs.columns:
        cs_idx = cs.set_index("construct_id")
        if "work_engagement" in cs_idx.index:
            eng = cs_idx.loc["work_engagement"]
            fav_txt = (
                f"{eng['pct_favorable']:.1f}% Often/Always"
                if "pct_favorable" in eng and pd.notna(eng["pct_favorable"])
                else None
            )
            k2.metric("Work Engagement (1–5 Freq.)", f"{eng['mean']:.2f} / 5.00", fav_txt)
        if "burnout_risk" in cs_idx.index:
            bat = cs_idx.loc["burnout_risk"]
            alert_txt = (
                f"{bat['pct_alert']:.1f}% Elevated Risk"
                if "pct_alert" in bat and pd.notna(bat["pct_alert"])
                else None
            )
            k3.metric(
                "Burnout Risk (1–5 Freq.)",
                f"{bat['mean']:.2f} / 5.00",
                alert_txt,
                delta_color="inverse",
            )
        if "retention_attachment" in cs_idx.index:
            ret = cs_idx.loc["retention_attachment"]
            ret_fav = (
                f"{ret['pct_favorable']:.1f}% Favorable (5–6)"
                if "pct_favorable" in ret and pd.notna(ret["pct_favorable"])
                else None
            )
            k4.metric("Retention & Attachment (1–6)", f"{ret['mean']:.2f} / 6.00", ret_fav)

    st.divider()

    tab_overview, tab_segments, tab_drivers, tab_qual, tab_coaching = st.tabs(
        [
            "1. Construct Health & Psychometrics",
            "2. Departmental & Segment Heatmap",
            "3. Key Drivers & Simpson's Paradox",
            "4. Qualitative Themes & Sarcasm Audit",
            "5. Manager Coaching & Survey Preview",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Scale-Safe Construct Health & Psychometrics
    # ------------------------------------------------------------------
    with tab_overview:
        st.subheader("Scale-Separated Construct Profiles")
        st.caption(
            "1–5 behavioral frequency scales (UWES-3, BAT-4) and 1–6 agreement scales are plotted "
            "separately so raw means are never mixed on the same axis."
        )

        if cs.empty:
            st.info("No construct summary data available for the selected filters.")
        else:
            c_left, c_right = st.columns([1, 1.5])
            with c_left:
                freq_df = cs[cs["scale_type"] == "freq_5"].copy()
                if not freq_df.empty:
                    fig_freq = px.bar(
                        freq_df,
                        x="short_name",
                        y="mean",
                        color="polarity",
                        text=freq_df["mean"].map(lambda v: f"{v:.2f}"),
                        range_y=[1, 5.4],
                        color_discrete_map={"resource": "#16a34a", "stressor": "#dc2626"},
                        title="Core 5-Point Frequency Constructs (1–5)",
                    )
                    fig_freq.update_traces(textposition="outside")
                    fig_freq.update_layout(
                        xaxis_title="",
                        yaxis_title="Mean (1 = Never, 5 = Always)",
                        showlegend=True,
                        legend_title="Polarity",
                        height=380,
                    )
                    st.plotly_chart(fig_freq, use_container_width=True)

            with c_right:
                agree_df = cs[cs["scale_type"] == "agree_6"].copy()
                if not agree_df.empty:
                    sort_cols = [
                        c for c in ["polarity", "health_index"] if c in agree_df.columns
                    ]
                    if sort_cols:
                        agree_df = agree_df.sort_values(sort_cols, ascending=True)
                    fig_agree = px.bar(
                        agree_df,
                        x="mean",
                        y="short_name",
                        color="polarity",
                        orientation="h",
                        text=agree_df["mean"].map(lambda v: f"{v:.2f}"),
                        range_x=[1, 6.4],
                        color_discrete_map={"resource": "#2563eb", "stressor": "#ea580c"},
                        title="6-Point Agreement Constructs (1–6: Resources vs. Stressors)",
                    )
                    fig_agree.update_traces(textposition="outside")
                    fig_agree.update_layout(
                        xaxis_title="Mean (1 = Strongly Disagree, 6 = Strongly Agree)",
                        yaxis_title="",
                        legend_title="Polarity",
                        height=max(380, 32 * len(agree_df) + 100),
                    )
                    st.plotly_chart(fig_agree, use_container_width=True)

            st.subheader("Psychometric Reliability & Distribution Summary")
            desired_cols = [
                "short_name",
                "module",
                "scale_range",
                "polarity",
                "n_items",
                "mean",
                "sd",
                "health_index",
                "pct_favorable",
                "pct_alert",
                "reliability_metric",
                "reliability",
                "reliability_status",
            ]
            rename_map = {
                "short_name": "Construct",
                "module": "Module",
                "scale_range": "Scale",
                "polarity": "Polarity",
                "n_items": "Items",
                "mean": "Mean",
                "sd": "SD",
                "health_index": "Favorability (0–100)",
                "pct_favorable": "% Favorable",
                "pct_alert": "% Alert/Strain",
                "reliability_metric": "Reliability Metric",
                "reliability": "Coeff.",
                "reliability_status": "Status",
            }
            present_cols = [c for c in desired_cols if c in cs.columns]
            st.dataframe(
                cs[present_cols].rename(columns=rename_map),
                use_container_width=True,
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 2: Departmental & Segment Heatmap
    # ------------------------------------------------------------------
    with tab_segments:
        available_dims = [
            col
            for col in ["department", "work_mode", "tenure_band"]
            if col in filtered_df.columns
        ]
        dim_labels = {
            "department": "Department",
            "work_mode": "Work Mode (Remote / Hybrid / On-site)",
            "tenure_band": "Tenure Band",
        }
        if not available_dims:
            st.info("No demographic grouping columns found in this dataset.")
        else:
            chosen_dim = st.radio(
                "Group Breakdown Dimension",
                available_dims,
                format_func=lambda c: dim_labels.get(c, c),
                horizontal=True,
            )

            if filtered_df[chosen_dim].nunique() < 2 or composites.empty:
                st.info(
                    f"Only one `{chosen_dim}` is active in the current filter selection. "
                    "Clear sidebar filters to compare across groups."
                )
            else:
                fig_hm = _build_segment_heatmap(
                    filtered_df,
                    composites,
                    group_col=chosen_dim,
                    min_group_size=int(min_group_size),
                )
                st.plotly_chart(fig_hm, use_container_width=True)

        st.subheader("Item-Level Subfacet Drilldown")
        item_df: pd.DataFrame = results.get("item_summary", pd.DataFrame())
        if item_df.empty or cs.empty or "construct_id" not in item_df.columns:
            st.info("No item-level breakdown available for the current selection.")
        else:
            construct_choices = [c for c in cs["construct_id"] if c in CONSTRUCTS]
            sel_cid = st.selectbox(
                "Inspect Items for Construct",
                construct_choices,
                format_func=lambda c: f"{CONSTRUCTS[c]['name']} ({CONSTRUCTS[c]['module']})",
            )
            item_cols = [
                c
                for c in [
                    "code",
                    "subfacet",
                    "mean",
                    "sd",
                    "pct_high",
                    "pct_mid",
                    "pct_low",
                    "text",
                    "provenance",
                ]
                if c in item_df.columns
            ]
            sub_items = item_df[item_df["construct_id"] == sel_cid][item_cols]
            st.dataframe(sub_items, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: Key Drivers & Simpson's Paradox
    # ------------------------------------------------------------------
    with tab_drivers:
        criterion_candidates = [
            c
            for c in ["retention_attachment", "burnout_risk", "work_engagement"]
            if c in composites.columns
        ]
        if not criterion_candidates:
            st.info("No core outcome constructs available for driver analysis.")
        else:
            d_col1, d_col2 = st.columns([1.2, 1])
            with d_col1:
                target_cid = st.selectbox(
                    "Outcome Construct to Explain",
                    criterion_candidates,
                    format_func=lambda c: CONSTRUCTS[c]["name"],
                )
            with d_col2:
                mod_only = st.checkbox(
                    "Use Module Predictors Only (exclude Core predictors)",
                    value=(target_cid != "retention_attachment"),
                )

            drv_res = run_driver_analysis(
                composites,
                target=target_cid,
                module_predictors_only=mod_only,
            )

            if not drv_res.get("ok"):
                st.warning(drv_res.get("reason", "Driver model unavailable for current slice."))
            else:
                if drv_res.get("method") == "rwa_and_ols":
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Explained Variance (R²)", f"{drv_res['r2'] * 100:.1f}%")
                    m2.metric("Adjusted R²", f"{drv_res['adj_r2'] * 100:.1f}%")
                    m3.metric(
                        "Unexplained Variance",
                        f"{drv_res.get('unexplained_variance_pct', (1 - drv_res['r2']) * 100):.1f}%",
                    )
                    m4.metric("Max Predictor VIF", f"{drv_res.get('max_vif', 1.0):.2f}")
                else:
                    st.info(drv_res.get("note", ""))

                fig_rwa = _build_rwa_chart(drv_res, CONSTRUCTS[target_cid]["short_name"])
                st.plotly_chart(fig_rwa, use_container_width=True)

                with st.expander("Full RWA, Standardized OLS Beta & Spearman Table", expanded=False):
                    st.dataframe(drv_res["table"], use_container_width=True, hide_index=True)

            st.subheader("Simpson's Paradox & Aggregation Reversal Audit")
            simp_df: pd.DataFrame = results.get("simpsons_paradox", pd.DataFrame())
            if not isinstance(simp_df, pd.DataFrame) or simp_df.empty:
                st.success(
                    "No pooled-vs-within-department correlation reversals detected in the active slice."
                )
            else:
                st.warning(
                    "Pooled organization-wide correlations below diverge sharply from within-department "
                    "correlations—always inspect department-stratified drivers before acting on global averages."
                )
                st.dataframe(simp_df, use_container_width=True, hide_index=True)

            strat: dict[str, dict[str, Any]] = results.get("stratified_drivers", {})
            if isinstance(strat, dict) and strat and target_cid == "retention_attachment":
                st.subheader("Department-Stratified Retention Drivers (Top 3 per Unit)")
                cols = st.columns(len(strat))
                for col_box, (dept_name, d_info) in zip(cols, strat.items()):
                    with col_box:
                        st.markdown(f"**{dept_name}** (n={d_info.get('n', '?')})")
                        if d_info.get("suppressed") or not d_info.get("ok"):
                            st.caption(d_info.get("reason", "Suppressed"))
                        else:
                            top3 = d_info["table"].head(3)
                            has_rwa = "rescaled_rwa_pct" in top3.columns
                            for _, row_item in top3.iterrows():
                                sname = row_item["short_name"]
                                if has_rwa:
                                    val_txt = f"{row_item['rescaled_rwa_pct']:.1f}% RWA"
                                else:
                                    val_txt = f"r={row_item['spearman_r']:+.2f}"
                                st.write(f"- {sname}: **{val_txt}**")

    # ------------------------------------------------------------------
    # TAB 4: Qualitative Themes & Sarcasm Audit
    # ------------------------------------------------------------------
    with tab_qual:
        qual = results.get("qualitative", {})
        comments_df: pd.DataFrame = (
            qual.get("comments_df", pd.DataFrame())
            if isinstance(qual, dict)
            else pd.DataFrame()
        )
        if comments_df.empty:
            st.info("No open-text responses found in the active filter slice.")
        else:
            pstats = qual.get("prompt_stats", {})
            q1_stat = pstats.get("CORE_QUAL_1", {})
            q2_stat = pstats.get("CORE_QUAL_2", {})
            sarc_df: pd.DataFrame = qual.get("sarcasm_flags", pd.DataFrame())

            qc1, qc2, qc3, qc4 = st.columns(4)
            qc1.metric(
                "Working Well (CORE_QUAL_1)",
                f"{q1_stat.get('n_responses', 0)} comments",
                f"{q1_stat.get('response_rate_pct', 0):.1f}% response rate",
            )
            qc2.metric(
                "Top Blocker (CORE_QUAL_2)",
                f"{q2_stat.get('n_responses', 0)} comments",
                f"{q2_stat.get('response_rate_pct', 0):.1f}% response rate",
            )
            mean_sent = q2_stat.get("mean_sentiment", 0.0)
            sent_sub = f"Blocker mean: {mean_sent:+.2f}" if pd.notna(mean_sent) else "N/A"
            qc3.metric(
                "NLP Sentiment Engine",
                qual.get("sentiment_engine", "N/A"),
                sent_sub,
            )
            qc4.metric(
                "Sarcasm / Score Discordance",
                f"{len(sarc_df)} flagged",
                "Positive text + acute strain",
                delta_color="inverse",
            )

            theme_sum: pd.DataFrame = qual.get("theme_summary", pd.DataFrame())
            if not theme_sum.empty and "prompt_code" in theme_sum.columns:
                st.subheader("Quantitative-Validated Qualitative Themes")
                avail_prompts = [
                    p
                    for p in ["CORE_QUAL_2", "CORE_QUAL_1"]
                    if p in set(theme_sum["prompt_code"])
                ]
                if avail_prompts:
                    prompt_filter = st.radio(
                        "Prompt",
                        avail_prompts,
                        format_func=lambda k: f"{k}: {QUALITATIVE_PROMPTS[k]['label']}",
                        horizontal=True,
                    )
                    t_sub = theme_sum[theme_sum["prompt_code"] == prompt_filter].copy()
                    t_sorted = t_sub.sort_values("mentions", ascending=True)
                    bar_labels = t_sorted.apply(
                        lambda r: (
                            f"{int(r['mentions'])} ({r['pct_of_prompt']:.1f}%) | "
                            f"Ret={_fmt_score(r.get('mean_retention'))}"
                        ),
                        axis=1,
                    )
                    fig_th = px.bar(
                        t_sorted,
                        x="mentions",
                        y="theme",
                        orientation="h",
                        text=bar_labels,
                        color="mean_retention",
                        color_continuous_scale="RdYlGn",
                        range_color=[2.0, 5.0],
                        title=(
                            f"{QUALITATIVE_PROMPTS[prompt_filter]['label']} — "
                            "Mentions & Linked Retention Score"
                        ),
                    )
                    fig_th.update_traces(textposition="outside", cliponaxis=False)
                    fig_th.update_layout(
                        xaxis_title="Comment Mentions",
                        yaxis_title="",
                        coloraxis_colorbar_title="Mean Retention",
                        height=max(360, 36 * len(t_sub) + 100),
                        margin=dict(l=10, r=120, t=55, b=30),
                    )
                    st.plotly_chart(fig_th, use_container_width=True)

            if isinstance(sarc_df, pd.DataFrame) and not sarc_df.empty:
                st.subheader("Sarcasm & Sentiment-Score Discordance Audit")
                st.caption(
                    "Lexical sentiment analyzers score sarcastic praise as positive. "
                    "Cross-checking blocker text against respondents' quantitative Burnout, "
                    "Telepressure, and Retention scores surfaces masked burnout:"
                )
                for _, sr in sarc_df.iterrows():
                    sent_txt = f"{float(sr['sentiment_compound']):+.2f}"
                    bat_txt = _fmt_score(sr.get("burnout_risk"), "/5")
                    tel_txt = _fmt_score(sr.get("workplace_telepressure"), "/6")
                    ret_txt = _fmt_score(sr.get("retention_attachment"), "/6")
                    st.markdown(
                        f'<div class="sarcasm-card">'
                        f"<b>{sr.get('response_id', '')} · {sr.get('department', '')}</b> — "
                        f"Sentiment: <code>{sent_txt}</code> | "
                        f"Burnout: <b>{bat_txt}</b> | "
                        f"Telepressure: <b>{tel_txt}</b> | "
                        f"Retention: <b>{ret_txt}</b><br>"
                        f'<i>"{sr.get("text", "")}"</i>'
                        f"</div>",
                        unsafe_allow_html=True,
                    )

            with st.expander("Explore Individual Comments", expanded=False):
                search_q = st.text_input("Keyword filter", value="")
                view_c = comments_df.copy()
                if search_q.strip() and "text" in view_c.columns:
                    view_c = view_c[
                        view_c["text"].str.contains(search_q.strip(), case=False, na=False)
                    ]
                display_c_cols = [
                    c
                    for c in [
                        "response_id",
                        "department",
                        "prompt_label",
                        "sentiment_compound",
                        "burnout_risk",
                        "retention_attachment",
                        "text",
                    ]
                    if c in view_c.columns
                ]
                st.dataframe(view_c[display_c_cols], use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 5: Manager Coaching & Instrument Preview
    # ------------------------------------------------------------------
    with tab_coaching:
        st.subheader("Top Prioritized Manager Coaching Conversations")
        st.caption(
            "Ranked by combining each construct's Favorability Deficit (55%) with its "
            "Retention Driver Impact (45%), paired with evidence-based team discussion prompts."
        )

        pri_df: pd.DataFrame = results.get("coaching_priorities", pd.DataFrame())
        if not isinstance(pri_df, pd.DataFrame) or pri_df.empty:
            st.info("No actionable priority items available for the current slice.")
        else:
            for rank, (_, pr) in enumerate(pri_df.iterrows(), start=1):
                if pd.notna(pr.get("rescaled_rwa_pct")):
                    rwa_badge = f"Retention RWA: <b>{float(pr['rescaled_rwa_pct']):.1f}%</b>"
                elif pd.notna(pr.get("spearman_r")):
                    rwa_badge = f"Retention Spearman r: <b>{float(pr['spearman_r']):+.2f}</b>"
                else:
                    rwa_badge = "Retention Impact: <b>N/A</b>"
                st.markdown(
                    f'<div class="coaching-card">'
                    f"<b>#{rank} · {pr.get('short_name', '')}</b> ({pr.get('module', '')}) — "
                    f"Mean: <b>{_fmt_score(pr.get('mean'))}</b> ({pr.get('scale_range', '')}) · "
                    f"Favorability: <b>{float(pr.get('health_index', 0.0)):.1f}/100</b> · "
                    f"{rwa_badge} · "
                    f"Priority Score: <b>{float(pr.get('priority_score', 0.0)):.1f}</b><br><br>"
                    f'💬 <b>Team Coaching Prompt:</b> <i>"{pr.get("coaching_question", "")}"</i>'
                    f"</div>",
                    unsafe_allow_html=True,
                )

        st.divider()
        st.subheader("Active Survey Instrument Preview (Polarity-Separated Rendering)")
        st.caption(
            "Best-practice UI layout: positively framed Resource items and Demand/Stressor items "
            "are rendered under distinct section headers so respondents never misread scale direction."
        )

        active_codes = set(available_items) if available_items else set(raw_df.columns)
        resource_items = [
            it
            for it in SURVEY_ITEMS
            if it["code"] in active_codes
            and CONSTRUCTS[it["construct_id"]]["polarity"] == "resource"
        ]
        stressor_items = [
            it
            for it in SURVEY_ITEMS
            if it["code"] in active_codes
            and CONSTRUCTS[it["construct_id"]]["polarity"] == "stressor"
        ]

        p_col1, p_col2 = st.columns(2)
        with p_col1:
            st.markdown("#### Section A: Resources, Energy & Climate (Higher = Better)")
            for it in resource_items:
                c_meta = CONSTRUCTS[it["construct_id"]]
                s_name = SCALES[c_meta["scale_type"]]["name"]
                st.markdown(
                    f"- **`{it['code']}`** ({c_meta['short_name']} · *{s_name}*): {it['text']}"
                )

        with p_col2:
            st.markdown("#### Section B: Demands, Friction & Strain (Higher = Elevated Risk)")
            for it in stressor_items:
                c_meta = CONSTRUCTS[it["construct_id"]]
                s_name = SCALES[c_meta["scale_type"]]["name"]
                st.markdown(
                    f"- **`{it['code']}`** ({c_meta['short_name']} · *{s_name}*): {it['text']}"
                )


if __name__ == "__main__":
    main()