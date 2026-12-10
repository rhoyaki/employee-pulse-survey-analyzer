"""
Employee Pulse Survey & Theme Analyzer (Streamlit App)
------------------------------------------------------
Portfolio application bridging I/O Psychology and Computation:
- Privacy-first cohort filtering (minimum thresholds + subtraction guard)
- HR favorability breakdown and Spearman retention driver matrix
- Transparent keyword theme tagging + VADER sentiment with sarcasm alerts
- Downloadable 1-page Manager Action Brief (.md and printable .html)
"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analyzer import (
    MIN_COMMENT_N,
    MIN_SCORE_N,
    analyze_comments,
    apply_filters,
    clean_dataset,
    compute_favorability,
    compute_overall_favorability,
    compute_retention_drivers,
    evaluate_privacy_gate,
    format_scope_label,
    generate_manager_brief_markdown,
    markdown_brief_to_printable_html,
    validate_dataset,
)

DEMO_CSV_PATH = Path("pulse_survey_data.csv")

st.set_page_config(
    page_title="Employee Pulse Survey & Theme Analyzer",
    page_icon="📊",
    layout="wide",
)


@st.cache_data
def load_demo_csv(path_str: str) -> pd.DataFrame:
    return pd.read_csv(path_str)


def render_favorability_chart(fav_df: pd.DataFrame) -> go.Figure:
    """Horizontal 100% stacked bar chart (HR standard Favorable / Neutral / Unfavorable)."""
    ordered = fav_df.sort_values("pct_favorable", ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=ordered["label"],
            x=ordered["pct_favorable"],
            name="Favorable (4–5)",
            orientation="h",
            marker_color="#2E7D32",
            text=ordered["pct_favorable"].apply(lambda v: f"{v:.0f}%" if v >= 8 else ""),
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered["label"],
            x=ordered["pct_neutral"],
            name="Neutral (3)",
            orientation="h",
            marker_color="#B0BEC5",
            text=ordered["pct_neutral"].apply(lambda v: f"{v:.0f}%" if v >= 8 else ""),
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered["label"],
            x=ordered["pct_unfavorable"],
            name="Unfavorable (1–2)",
            orientation="h",
            marker_color="#C62828",
            text=ordered["pct_unfavorable"].apply(lambda v: f"{v:.0f}%" if v >= 8 else ""),
            textposition="inside",
        )
    )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title="% of Respondents", range=[0, 100]),
        yaxis=dict(title=""),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=10, r=10, t=40, b=20),
        height=390,
    )
    return fig


def render_priority_matrix(drivers_df: pd.DataFrame) -> go.Figure:
    """Scatter plot: Current % Favorable (X) vs. Spearman Correlation with Intent to Stay (Y)."""
    plot_df = drivers_df.dropna(subset=["spearman_r"]).copy()
    fig = px.scatter(
        plot_df,
        x="pct_favorable",
        y="spearman_r",
        text="label",
        color="construct",
        hover_data={"mean_score": ":.2f", "p_value": ":.3f"},
        labels={
            "pct_favorable": "Current Score (% Favorable)",
            "spearman_r": "Retention Impact (Spearman r with Intent to Stay)",
            "construct": "Construct",
        },
    )
    fig.update_traces(
        marker=dict(size=13, line=dict(width=1, color="#1f2937")),
        textposition="top center",
    )

    # Quadrant reference lines highlighting "Act First" (low favorability, high retention impact)
    median_fav = float(plot_df["pct_favorable"].median()) if not plot_df.empty else 60.0
    fig.add_vline(x=median_fav, line_dash="dash", line_color="#9ca3af")
    fig.add_hline(y=0.25, line_dash="dash", line_color="#9ca3af")
    fig.add_annotation(
        x=max(5, median_fav - 22),
        y=max(0.32, float(plot_df["spearman_r"].max()) if not plot_df.empty else 0.5),
        text="Act First<br>(Low Score, High Impact)",
        showarrow=False,
        font=dict(size=11, color="#991b1b"),
        bgcolor="rgba(254, 226, 226, 0.7)",
        borderpad=4,
    )
    fig.update_layout(
        xaxis=dict(range=[0, 105]),
        yaxis=dict(range=[-0.25, 0.95]),
        margin=dict(l=10, r=10, t=20, b=20),
        height=410,
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
    )
    return fig


def render_theme_chart(theme_summary_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of comment theme volume colored by average VADER sentiment."""
    ordered = theme_summary_df.sort_values("mentions", ascending=True)
    fig = px.bar(
        ordered,
        x="mentions",
        y="theme",
        orientation="h",
        color="avg_sentiment",
        color_continuous_scale=["#C62828", "#ECEFF1", "#2E7D32"],
        range_color=[-0.6, 0.6],
        hover_data={
            "pct_positive": True,
            "pct_negative": True,
            "top_keywords": True,
        },
        labels={
            "mentions": "Comment Mentions",
            "theme": "",
            "avg_sentiment": "Avg VADER Score",
        },
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=20, b=20),
        height=410,
    )
    return fig


# ---------------------------------------------------------------------------
# Sidebar: Data Source & Privacy-Gated Filters
# ---------------------------------------------------------------------------
st.sidebar.title("Pulse Survey Controls")

data_source = st.sidebar.radio(
    "Data Source",
    options=["Built-in Demo Dataset", "Upload Your Own CSV"],
)

raw_df: pd.DataFrame | None = None
if data_source == "Built-in Demo Dataset":
    if DEMO_CSV_PATH.exists():
        raw_df = load_demo_csv(str(DEMO_CSV_PATH))
    else:
        st.error(
            "Could not find `pulse_survey_data.csv` in this folder. "
            "Run `python generate_data.py` first or upload a CSV file."
        )
        st.stop()
else:
    uploaded = st.sidebar.file_uploader("Upload Pulse Survey CSV", type=["csv"])
    if uploaded is None:
        st.info("Upload a pulse survey CSV in the sidebar to begin, or switch to the Built-in Demo Dataset.")
        st.stop()
    raw_df = pd.read_csv(uploaded)

is_valid, validation_errors = validate_dataset(raw_df)
if not is_valid:
    st.error("Uploaded CSV does not match the expected pulse survey schema:")
    for err in validation_errors:
        st.write(f"- {err}")
    st.stop()

df_full = clean_dataset(raw_df)

st.sidebar.markdown("---")
st.sidebar.subheader("Cohort Filters")
st.sidebar.caption("Leave any filter blank to include all groups.")

selected_depts = st.sidebar.multiselect(
    "Department",
    options=sorted(df_full["department"].unique()),
    default=[],
)
selected_tenures = st.sidebar.multiselect(
    "Tenure Band",
    options=["<6 mo", "6-24 mo", "2+ yr"]
    if set(df_full["tenure_band"].unique()).issubset({"<6 mo", "6-24 mo", "2+ yr"})
    else sorted(df_full["tenure_band"].unique()),
    default=[],
)
selected_modes = st.sidebar.multiselect(
    "Work Mode",
    options=sorted(df_full["work_mode"].unique()),
    default=[],
)

# Evaluate privacy gate BEFORE rendering any metrics or charts
privacy = evaluate_privacy_gate(df_full, selected_depts, selected_tenures, selected_modes)
df_filtered = apply_filters(df_full, selected_depts, selected_tenures, selected_modes)
scope_label = format_scope_label(selected_depts, selected_tenures, selected_modes)
survey_cycle = (
    df_full["survey_cycle"].mode().iloc[0] if not df_full["survey_cycle"].empty else "Current Cycle"
)

st.sidebar.markdown("---")
st.sidebar.subheader("Anonymity Gate Status")
st.sidebar.metric("Selected Cohort (n)", f"{privacy['n_filtered']} / {len(df_full)}")

if privacy["status"] == "full":
    st.sidebar.success(f"**{privacy['badge']}**\n\n{privacy['reason']}")
elif privacy["status"] == "scores_only":
    st.sidebar.warning(f"**{privacy['badge']}**\n\n{privacy['reason']}")
else:
    st.sidebar.error(f"**{privacy['badge']}**\n\n{privacy['reason']}")

# ---------------------------------------------------------------------------
# Main Header & Psychology Methodology Panel
# ---------------------------------------------------------------------------
st.title("Employee Pulse Survey & Theme Analyzer")
st.caption(f"Scope: **{scope_label}** | Cycle: **{survey_cycle}**")

with st.expander("Psychology Methodology, Privacy Governance & Limitations"):
    st.markdown(
        f"""
- **Construct Design:** Eight 1–5 Likert items map to distinct I/O psychology constructs (*Workload & Burnout*, *Psychological Safety*, *Manager Support*, *Role Clarity*, *Career Growth*, *Belonging*, and *Intent to Stay*).
- **Tiered Anonymity Thresholds:** Quantitative metrics require at least **n ≥ {MIN_SCORE_N}** responses; open-text themes and comments require **n ≥ {MIN_COMMENT_N}** because writing style and specific work details identify individuals faster than numeric scores.
- **Complementary Subtraction Protection:** Filtering out a small group (1–{MIN_SCORE_N - 1} people) inside a larger cohort automatically locks reporting so no one can back-calculate the excluded subgroup's average.
- **Correlation vs. Causation:** Spearman rank correlations identify *associations* in a single pulse snapshot—they guide team conversations rather than proving causal impact.
- **NLP Limitations (VADER):** Rule-based sentiment scoring preserves negation and punctuation, making it transparent and auditable, but it frequently misclassifies **workplace sarcasm** (e.g., *"I just LOVE 9 PM Slack pings"*) and mixed-polarity comments. Flagged mismatches appear in Tab 3 for human review.
        """
    )

# Hard stop for suppressed cohorts
if not privacy["show_scores"]:
    st.error(f"**{privacy['badge']}** — {privacy['reason']}")
    st.info(
        "Broaden your sidebar filters (or clear a narrow demographic cut) to view "
        "aggregated scores safely. Try clearing the filter to compare with company-wide trends."
    )
    st.stop()

# Compute analytics once privacy gate passes
company_fav_df = compute_favorability(df_full)
company_overall_fav = compute_overall_favorability(company_fav_df)

fav_df = compute_favorability(df_filtered)
cohort_overall_fav = compute_overall_favorability(fav_df)
drivers_df = compute_retention_drivers(df_filtered, fav_df)
comments_df, theme_summary_df = analyze_comments(df_filtered)

# ---------------------------------------------------------------------------
# 4-Tab Dashboard
# ---------------------------------------------------------------------------
tab_overview, tab_drivers, tab_feedback, tab_brief = st.tabs(
    [
        "1. Pulse Overview",
        "2. Drivers & Themes",
        "3. Anonymized Feedback",
        "4. 1-Page Manager Brief",
    ]
)

# --- TAB 1: PULSE OVERVIEW ---
with tab_overview:
    stay_fav = float(fav_df.loc[fav_df["item_col"] == "q_intent_stay", "pct_favorable"].iloc[0])
    delta_company = round(cohort_overall_fav - company_overall_fav, 1)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cohort Responses", privacy["n_filtered"])
    c2.metric(
        "Overall % Favorable",
        f"{cohort_overall_fav:.1f}%",
        delta=f"{delta_company:+.1f} pts vs. Company",
    )
    c3.metric("Intent to Stay (4–5)", f"{stay_fav:.1f}%")
    c4.metric("Privacy Status", "Full Access" if privacy["show_comments"] else "Scores Only")

    st.subheader("Favorability Breakdown by Survey Item")
    st.plotly_chart(render_favorability_chart(fav_df), use_container_width=True)

    st.subheader("Itemized Pulse Metrics")
    display_fav = fav_df[
        ["construct", "label", "pct_favorable", "pct_neutral", "pct_unfavorable", "mean_score"]
    ].rename(
        columns={
            "construct": "Construct",
            "label": "Survey Item",
            "pct_favorable": "% Favorable",
            "pct_neutral": "% Neutral",
            "pct_unfavorable": "% Unfavorable",
            "mean_score": "Mean (1–5)",
        }
    )
    st.dataframe(display_fav, use_container_width=True, hide_index=True)

# --- TAB 2: DRIVERS & THEMES ---
with tab_drivers:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Action Priority Matrix")
        st.caption(
            "Items in the top-left combine lower favorability with strong Spearman "
            "correlation to Intent to Stay."
        )
        st.plotly_chart(render_priority_matrix(drivers_df), use_container_width=True)

        driver_table = drivers_df[["label", "pct_favorable", "spearman_r", "p_value"]].rename(
            columns={
                "label": "Item",
                "pct_favorable": "% Favorable",
                "spearman_r": "Spearman r",
                "p_value": "p-value",
            }
        )
        st.dataframe(driver_table, use_container_width=True, hide_index=True)

    with col_right:
        st.subheader("Open-Text Feedback Themes")
        if not privacy["show_comments"]:
            st.warning(
                f"Theme summaries are locked for cohorts smaller than n={MIN_COMMENT_N} "
                f"(current n={privacy['n_filtered']}) to prevent indirect identification."
            )
        elif theme_summary_df.empty:
            st.info("No open-text comments were submitted in this cohort.")
        else:
            st.caption(
                "Bar length shows comment mentions; color reflects average VADER polarity "
                "(-1 negative to +1 positive)."
            )
            st.plotly_chart(render_theme_chart(theme_summary_df), use_container_width=True)
            theme_table = theme_summary_df[
                ["theme", "mentions", "pct_positive", "pct_negative", "avg_sentiment", "top_keywords"]
            ].rename(
                columns={
                    "theme": "Theme",
                    "mentions": "Mentions",
                    "pct_positive": "% Pos",
                    "pct_negative": "% Neg",
                    "avg_sentiment": "Avg VADER",
                    "top_keywords": "Top Matched Terms",
                }
            )
            st.dataframe(theme_table, use_container_width=True, hide_index=True)

# --- TAB 3: ANONYMIZED FEEDBACK EXPLORER ---
with tab_feedback:
    st.subheader("Anonymized Comment Explorer")
    if not privacy["show_comments"]:
        st.warning(
            f"**Open-text explorer locked (n={privacy['n_filtered']}).** "
            f"At least n={MIN_COMMENT_N} respondents are required before displaying "
            f"individual comments."
        )
    elif comments_df.empty:
        st.info("No written comments available for this selection.")
    else:
        st.info(
            "**Confidentiality Reminder:** Never read verbatim comments aloud in small team "
            "meetings if they reference a unique shift, client, or niche role—summarize themes instead."
        )

        # Highlight sarcasm / score-sentiment mismatches for human review
        mismatches = comments_df[comments_df["mismatch_flag"]]
        if not mismatches.empty:
            with st.expander(
                f"Human Review Alert: {len(mismatches)} improvement comment(s) scored Positive by VADER despite low Likert ratings (possible sarcasm or mixed sentiment)"
            ):
                st.caption(
                    "Demonstrates why automated HR sentiment scores should never replace "
                    "human qualitative review."
                )
                for _, row in mismatches.iterrows():
                    st.markdown(
                        f"- **VADER `{row['vader_compound']:+.2f}`** *(Respondent Avg Likert: {row['respondent_avg_likert']}/5)* — \"{row['comment']}\""
                    )

        f1, f2, f3 = st.columns(3)
        all_themes = sorted({t for sub in comments_df["themes"] for t in sub})
        pick_theme = f1.selectbox("Filter by Theme", options=["All Themes"] + all_themes)
        pick_sent = f2.selectbox("Filter by VADER Sentiment", options=["All", "Positive", "Neutral", "Negative"])
        pick_prompt = f3.selectbox(
            "Filter by Prompt",
            options=["All", "What's Working Well", "Obstacle / Improvement"],
        )

        filtered_comments = comments_df.copy()
        if pick_theme != "All Themes":
            filtered_comments = filtered_comments[
                filtered_comments["themes"].apply(lambda lst: pick_theme in lst)
            ]
        if pick_sent != "All":
            filtered_comments = filtered_comments[filtered_comments["sentiment"] == pick_sent]
        if pick_prompt != "All":
            filtered_comments = filtered_comments[filtered_comments["prompt_type"] == pick_prompt]

        st.caption(f"Showing {len(filtered_comments)} of {len(comments_df)} anonymized comments.")
        display_comments = filtered_comments[
            ["prompt_type", "sentiment", "vader_compound", "themes_str", "comment"]
        ].rename(
            columns={
                "prompt_type": "Prompt",
                "sentiment": "VADER Label",
                "vader_compound": "Score",
                "themes_str": "Tagged Themes",
                "comment": "Anonymized Comment",
            }
        )
        st.dataframe(display_comments, use_container_width=True, hide_index=True)

# --- TAB 4: 1-PAGE MANAGER ACTION BRIEF ---
with tab_brief:
    st.subheader("Auto-Generated 1-Page Manager Action Brief")
    st.caption(
        "Dynamically populated from the currently selected cohort. Download as Markdown "
        "or a clean printable HTML sheet (open in any browser and Print → Save as PDF)."
    )

    brief_md = generate_manager_brief_markdown(
        scope_label=scope_label,
        survey_cycle=survey_cycle,
        n_responses=privacy["n_filtered"],
        privacy_result=privacy,
        fav_df=fav_df,
        company_overall_fav=company_overall_fav,
        drivers_df=drivers_df,
        theme_summary_df=theme_summary_df,
    )
    brief_html = markdown_brief_to_printable_html(
        brief_md, title=f"Manager Pulse Brief - {scope_label}"
    )

    safe_slug = "".join(c if c.isalnum() else "_" for c in scope_label.lower()).strip("_")[:40]
    dl1, dl2 = st.columns(2)
    dl1.download_button(
        label="Download Brief (.md)",
        data=brief_md,
        file_name=f"pulse_brief_{safe_slug}.md",
        mime="text/markdown",
        use_container_width=True,
    )
    dl2.download_button(
        label="Download Printable Brief (.html)",
        data=brief_html,
        file_name=f"pulse_brief_{safe_slug}.html",
        mime="text/html",
        use_container_width=True,
    )

    with st.container(border=True):
        st.markdown(brief_md)