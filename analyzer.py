"""
Core Analytics, Privacy Governance, and Manager Brief Engine
------------------------------------------------------------
Handles:
1. Schema validation for demo and user-uploaded CSVs.
2. Tiered anonymity governance (n >= 5 for scores, n >= 8 for comments/themes,
   plus complementary subtraction protection across stacked filters).
3. HR favorability metrics (% Favorable / Neutral / Unfavorable) and Spearman
   key-driver correlations against Intent to Stay.
4. Transparent keyword-based HR theme tagging + VADER sentiment analysis with
   automatic flagging of potential sarcasm / score-sentiment mismatches.
5. Auto-generated 1-page Manager Action Brief (Markdown and printable HTML).
"""

from __future__ import annotations

import html
import re
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

MIN_SCORE_N = 5
MIN_COMMENT_N = 8

REQUIRED_COLUMNS = [
    "response_id",
    "survey_cycle",
    "department",
    "tenure_band",
    "work_mode",
    "q_workload",
    "q_disconnect",
    "q_speak_up",
    "q_mgr_feedback",
    "q_clarity",
    "q_growth",
    "q_belonging",
    "q_intent_stay",
    "comment_positive",
    "comment_improve",
]

SURVEY_ITEMS: dict[str, dict[str, str]] = {
    "q_workload": {
        "construct": "Workload & Burnout",
        "label": "Sustainable Workload",
        "prompt": "My current workload is sustainable over the long term.",
        "coaching_question": (
            "Which recurring meetings, handoffs, or mid-sprint additions are creating "
            "the biggest workload bottleneck right now?"
        ),
    },
    "q_disconnect": {
        "construct": "Workload & Burnout",
        "label": "After-Hours Disconnection",
        "prompt": "I feel comfortable disconnecting from work outside business hours.",
        "coaching_question": (
            "What team norms or alert boundaries do we need so everyone can genuinely "
            "unplug outside core hours?"
        ),
    },
    "q_speak_up": {
        "construct": "Psychological Safety",
        "label": "Psychological Safety",
        "prompt": "I can raise concerns or mistakes on my team without fear of blame.",
        "coaching_question": (
            "Where do people still hesitate to raise risks early, and what would make "
            "candid feedback feel safer?"
        ),
    },
    "q_mgr_feedback": {
        "construct": "Manager Support",
        "label": "Actionable Manager Feedback",
        "prompt": "My manager gives me clear, actionable feedback that helps me improve.",
        "coaching_question": (
            "How can we make our 1-on-1 feedback more specific, timely, and aligned "
            "to your immediate goals?"
        ),
    },
    "q_clarity": {
        "construct": "Role Clarity",
        "label": "Quarterly Role Clarity",
        "prompt": "I have a clear understanding of what is expected of me this quarter.",
        "coaching_question": (
            "Which top two priorities need clearer ownership or success criteria "
            "before next month?"
        ),
    },
    "q_growth": {
        "construct": "Career Growth",
        "label": "Skill & Career Growth",
        "prompt": "I see meaningful opportunities to develop new skills here.",
        "coaching_question": (
            "What one skill, stretch project, or mentorship connection would make the "
            "biggest difference in your growth this quarter?"
        ),
    },
    "q_belonging": {
        "construct": "Belonging",
        "label": "Team Belonging",
        "prompt": "I feel valued as a member of my team.",
        "coaching_question": (
            "How can we make peer recognition and day-to-day collaboration feel even "
            "more inclusive across the team?"
        ),
    },
    "q_intent_stay": {
        "construct": "Retention",
        "label": "Intent to Stay (12 Mo)",
        "prompt": "I plan to still be working at this company a year from now.",
        "coaching_question": (
            "What single change over the next 90 days would strengthen your long-term "
            "enthusiasm about staying here?"
        ),
    },
}

LIKERT_COLS = list(SURVEY_ITEMS.keys())
PREDICTOR_COLS = [col for col in LIKERT_COLS if col != "q_intent_stay"]

# Transparent, auditable keyword taxonomy (a single comment can carry multiple themes)
THEME_TAXONOMY: dict[str, list[str]] = {
    "Workload & Burnout": [
        "workload", "meeting", "meetings", "focus time", "burnout", "burning",
        "after 7 pm", "after-hours", "9 pm", "weekend", "weekends", "on-call",
        "alerts", "disconnect", "sprint scope", "context switching", "calendar",
        "busy", "sync", "slack pings", "sustainable",
    ],
    "Career Growth": [
        "promotion", "career", "ladder", "develop new skills", "skills",
        "professional development", "training", "mentorship", "stretch projects",
        "internal openings", "growth", "transition", "rubric",
    ],
    "Manager Support": [
        "manager", "1-on-1", "check-ins", "feedback", "blockers", "lead",
        "leadership", "coach", "priorities", "recognizes",
    ],
    "Psychological Safety & Culture": [
        "psychological safety", "speak up", "blame", "constructive", "mistakes",
        "challenging assumptions", "teammates", "camaraderie", "peers",
        "supportive", "belonging", "care about each other", "mutual respect",
        "welcomed", "celebrate", "collaboration", "collaborative",
    ],
    "Role Clarity & Alignment": [
        "quarterly targets", "handoffs", "ownership", "expectations",
        "stakeholder", "alignment", "territory", "rework", "decision-making",
        "prioritized", "deprioritized",
    ],
    "Tools & Process": [
        "ticketing", "crm", "sync reliably", "double-entry", "approval",
        "workflows", "knowledge base", "automation", "documentation",
        "reporting", "onboarding", "routines",
    ],
    "Flexibility & Ways of Working": [
        "hybrid", "remote", "schedule", "offsites", "balance", "in-person",
        "workshops", "deep work",
    ],
}

_VADER = SentimentIntensityAnalyzer()


def validate_dataset(df: pd.DataFrame) -> tuple[bool, list[str]]:
    """Verify required columns and basic Likert validity."""
    errors: list[str] = []
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        errors.append(f"Missing required columns: {', '.join(missing)}")
        return False, errors

    for col in LIKERT_COLS:
        numeric_vals = pd.to_numeric(df[col], errors="coerce")
        if numeric_vals.isna().any():
            errors.append(f"Column '{col}' contains non-numeric or missing values.")
        elif ((numeric_vals < 1) | (numeric_vals > 5)).any():
            errors.append(f"Column '{col}' has values outside the 1-5 Likert range.")

    return len(errors) == 0, errors


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize data types and fill missing comment cells safely."""
    cleaned = df.copy()
    for col in LIKERT_COLS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("Int64")
    for col in ("comment_positive", "comment_improve"):
        cleaned[col] = cleaned[col].fillna("").astype(str)
    for col in ("department", "tenure_band", "work_mode", "survey_cycle"):
        cleaned[col] = cleaned[col].fillna("Unspecified").astype(str)
    return cleaned


def apply_filters(
    df: pd.DataFrame,
    departments: list[str] | None = None,
    tenures: list[str] | None = None,
    work_modes: list[str] | None = None,
) -> pd.DataFrame:
    """Apply combined sidebar demographic filters."""
    mask = pd.Series(True, index=df.index)
    if departments:
        mask &= df["department"].isin(departments)
    if tenures:
        mask &= df["tenure_band"].isin(tenures)
    if work_modes:
        mask &= df["work_mode"].isin(work_modes)
    return df.loc[mask].copy()


def evaluate_privacy_gate(
    df_full: pd.DataFrame,
    departments: list[str] | None = None,
    tenures: list[str] | None = None,
    work_modes: list[str] | None = None,
) -> dict[str, Any]:
    """
    Evaluate tiered HR anonymity rules on the final combined cohort:
    - n < MIN_SCORE_N (5): suppress all scores and comments.
    - Subtraction guard: if any active filter leaves an excluded remainder of
      1 to (MIN_SCORE_N - 1) inside its immediate parent cohort, suppress to
      prevent mathematical deduction of the small excluded group.
    - MIN_SCORE_N <= n < MIN_COMMENT_N (8): allow scores, suppress text/themes.
    - n >= MIN_COMMENT_N: allow scores, themes, and anonymized comments.
    """
    df_filtered = apply_filters(df_full, departments, tenures, work_modes)
    n_filtered = len(df_filtered)

    if n_filtered < MIN_SCORE_N:
        return {
            "status": "suppressed",
            "badge": "Suppressed (Anonymity Lock)",
            "show_scores": False,
            "show_comments": False,
            "n_filtered": n_filtered,
            "reason": (
                f"Reporting is locked because the selected cohort has n={n_filtered} "
                f"responses, below the minimum threshold of n={MIN_SCORE_N}."
            ),
        }

    parent_checks = [
        ("Department", departments, apply_filters(df_full, None, tenures, work_modes)),
        ("Tenure Band", tenures, apply_filters(df_full, departments, None, work_modes)),
        ("Work Mode", work_modes, apply_filters(df_full, departments, tenures, None)),
    ]
    for dim_name, active_vals, parent_df in parent_checks:
        if active_vals:
            remainder = len(parent_df) - n_filtered
            if 0 < remainder < MIN_SCORE_N:
                return {
                    "status": "suppressed",
                    "badge": "Suppressed (Subtraction Guard)",
                    "show_scores": False,
                    "show_comments": False,
                    "n_filtered": n_filtered,
                    "reason": (
                        f"Reporting is locked by complementary subtraction protection: "
                        f"filtering {dim_name} leaves an excluded subgroup of n={remainder} "
                        f"(below n={MIN_SCORE_N}) inside a parent cohort of n={len(parent_df)}. "
                        f"Showing this slice alongside the parent total would expose the "
                        f"excluded group's average."
                    ),
                }

    if n_filtered < MIN_COMMENT_N:
        return {
            "status": "scores_only",
            "badge": "Scores Only (Text Locked)",
            "show_scores": True,
            "show_comments": False,
            "n_filtered": n_filtered,
            "reason": (
                f"Quantitative scores are visible (n={n_filtered} >= {MIN_SCORE_N}), "
                f"but open-text comments and theme summaries require at least "
                f"n={MIN_COMMENT_N} respondents to protect writing-style anonymity."
            ),
        }

    return {
        "status": "full",
        "badge": "Privacy Check Passed",
        "show_scores": True,
        "show_comments": True,
        "n_filtered": n_filtered,
        "reason": (
            f"All reporting thresholds passed (n={n_filtered}; scores require "
            f"n>={MIN_SCORE_N}, comments/themes require n>={MIN_COMMENT_N})."
        ),
    }


def compute_favorability(df: pd.DataFrame) -> pd.DataFrame:
    """Compute HR-standard % Favorable (4-5), % Neutral (3), % Unfavorable (1-2), and Mean."""
    rows = []
    for col in LIKERT_COLS:
        series = df[col].dropna().astype(float)
        n = len(series)
        if n == 0:
            fav = neu = unfav = mean_val = np.nan
        else:
            fav = float((series >= 4).mean() * 100)
            neu = float((series == 3).mean() * 100)
            unfav = float((series <= 2).mean() * 100)
            mean_val = float(series.mean())

        meta = SURVEY_ITEMS[col]
        rows.append(
            {
                "item_col": col,
                "construct": meta["construct"],
                "label": meta["label"],
                "prompt": meta["prompt"],
                "pct_favorable": round(fav, 1),
                "pct_neutral": round(neu, 1),
                "pct_unfavorable": round(unfav, 1),
                "mean_score": round(mean_val, 2),
                "n": n,
            }
        )
    return pd.DataFrame(rows)


def compute_overall_favorability(fav_df: pd.DataFrame) -> float:
    """Average % Favorable across all 8 pulse items."""
    return round(float(fav_df["pct_favorable"].mean()), 1)


def compute_retention_drivers(df: pd.DataFrame, fav_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Spearman rank correlations between each predictor item and q_intent_stay.
    Merges with favorability scores to power the Action Priority Matrix.
    """
    driver_rows = []
    target = df["q_intent_stay"].astype(float)

    for col in PREDICTOR_COLS:
        x = df[col].astype(float)
        if x.nunique() < 2 or target.nunique() < 2 or len(df) < 3:
            rho, p_val = np.nan, np.nan
        else:
            rho, p_val = spearmanr(x, target, nan_policy="omit")
            rho = float(rho) if not np.isnan(rho) else np.nan
            p_val = float(p_val) if not np.isnan(p_val) else np.nan

        driver_rows.append(
            {
                "item_col": col,
                "spearman_r": round(rho, 2) if not np.isnan(rho) else np.nan,
                "p_value": round(p_val, 4) if not np.isnan(p_val) else np.nan,
            }
        )

    drivers_df = pd.DataFrame(driver_rows)
    merged = drivers_df.merge(
        fav_df[["item_col", "construct", "label", "pct_favorable", "mean_score"]],
        on="item_col",
        how="left",
    )
    return merged.sort_values(
        by=["spearman_r", "pct_favorable"], ascending=[False, True], na_position="last"
    ).reset_index(drop=True)


def _tag_themes(text: str) -> tuple[list[str], dict[str, list[str]]]:
    """Match an open-text comment to 1+ themes using transparent keyword rules."""
    text_lower = text.lower()
    matched_themes: list[str] = []
    matched_keywords: dict[str, list[str]] = {}

    for theme, keywords in THEME_TAXONOMY.items():
        hits = [
            kw for kw in keywords
            if re.search(r"\b" + re.escape(kw) + r"\b", text_lower)
        ]
        if hits:
            matched_themes.append(theme)
            matched_keywords[theme] = hits

    if not matched_themes:
        matched_themes = ["Other / General"]

    return matched_themes, matched_keywords


def _score_vader(text: str) -> tuple[float, str]:
    """Run VADER on near-raw text (preserving casing, negation, and punctuation)."""
    compound = float(_VADER.polarity_scores(text)["compound"])
    if compound >= 0.05:
        label = "Positive"
    elif compound <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return round(compound, 3), label


def analyze_comments(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Analyze non-empty positive and improvement comments with VADER + keyword themes.

    Returns:
        comments_df: One row per non-empty comment with sentiment, themes, and a
                     `mismatch_flag` highlighting potential sarcasm/mixed polarity.
        theme_summary_df: Aggregated theme volume, sentiment splits, and top keywords.
    """
    records = []
    theme_kw_tracker: dict[str, Counter[str]] = {}

    prompt_map = [
        ("comment_positive", "What's Working Well"),
        ("comment_improve", "Obstacle / Improvement"),
    ]

    for _, row in df.iterrows():
        avg_score = float(row[LIKERT_COLS].astype(float).mean())
        low_burnout_or_stay = (
            int(row["q_workload"]) <= 2
            or int(row["q_disconnect"]) <= 2
            or int(row["q_intent_stay"]) <= 2
        )

        for col, prompt_type in prompt_map:
            text = str(row[col]).strip()
            if not text:
                continue

            compound, sentiment = _score_vader(text)
            themes, kw_map = _tag_themes(text)

            for theme, kws in kw_map.items():
                theme_kw_tracker.setdefault(theme, Counter()).update(kws)

            # Flag improvement comments that VADER scored Positive despite low Likert ratings
            # (catches workplace sarcasm and mixed-polarity sentences like "I love my team, but...")
            mismatch_flag = (
                prompt_type == "Obstacle / Improvement"
                and sentiment == "Positive"
                and (low_burnout_or_stay or avg_score <= 3.3)
            )

            records.append(
                {
                    "prompt_type": prompt_type,
                    "comment": text,
                    "themes": themes,
                    "themes_str": ", ".join(themes),
                    "vader_compound": compound,
                    "sentiment": sentiment,
                    "respondent_avg_likert": round(avg_score, 2),
                    "mismatch_flag": mismatch_flag,
                }
            )

    if not records:
        empty_comments = pd.DataFrame(
            columns=[
                "prompt_type", "comment", "themes", "themes_str",
                "vader_compound", "sentiment", "respondent_avg_likert", "mismatch_flag",
            ]
        )
        empty_themes = pd.DataFrame(
            columns=[
                "theme", "mentions", "pct_positive", "pct_neutral",
                "pct_negative", "avg_sentiment", "top_keywords",
            ]
        )
        return empty_comments, empty_themes

    comments_df = pd.DataFrame(records)

    # Explode multi-tag comments to aggregate volume and sentiment per theme
    exploded = comments_df.explode("themes").rename(columns={"themes": "theme"})
    summary_rows = []
    for theme, grp in exploded.groupby("theme"):
        mentions = len(grp)
        top_kws = [
            kw for kw, _ in theme_kw_tracker.get(theme, Counter()).most_common(4)
        ]
        summary_rows.append(
            {
                "theme": theme,
                "mentions": mentions,
                "pct_positive": round(float((grp["sentiment"] == "Positive").mean() * 100), 1),
                "pct_neutral": round(float((grp["sentiment"] == "Neutral").mean() * 100), 1),
                "pct_negative": round(float((grp["sentiment"] == "Negative").mean() * 100), 1),
                "avg_sentiment": round(float(grp["vader_compound"].mean()), 2),
                "top_keywords": ", ".join(top_kws) if top_kws else "general feedback",
            }
        )

    theme_summary_df = (
        pd.DataFrame(summary_rows)
        .sort_values(by=["mentions", "avg_sentiment"], ascending=[False, True])
        .reset_index(drop=True)
    )
    return comments_df, theme_summary_df


def format_scope_label(
    departments: list[str], tenures: list[str], work_modes: list[str]
) -> str:
    """Create a human-readable scope title for headers and the 1-page Manager Brief."""
    parts = []
    if departments:
        parts.append(", ".join(departments))
    else:
        parts.append("All Departments (Company-Wide)")
    if tenures:
        parts.append(f"Tenure: {', '.join(tenures)}")
    if work_modes:
        parts.append(f"Work Mode: {', '.join(work_modes)}")
    return " | ".join(parts)


def generate_manager_brief_markdown(
    scope_label: str,
    survey_cycle: str,
    n_responses: int,
    privacy_result: dict[str, Any],
    fav_df: pd.DataFrame,
    company_overall_fav: float,
    drivers_df: pd.DataFrame,
    theme_summary_df: pd.DataFrame,
) -> str:
    """Build an auto-populated 1-page Manager Action Brief in Markdown."""
    cohort_overall = compute_overall_favorability(fav_df)
    delta = round(cohort_overall - company_overall_fav, 1)
    delta_str = f"+{delta} pts" if delta > 0 else f"{delta} pts"

    # Identify strongest and lowest predictor constructs (exclude outcome q_intent_stay)
    pred_fav = fav_df[fav_df["item_col"].isin(PREDICTOR_COLS)]
    strongest = pred_fav.sort_values("pct_favorable", ascending=False).iloc[0]
    watch_area = pred_fav.sort_values("pct_favorable", ascending=True).iloc[0]
    stay_row = fav_df[fav_df["item_col"] == "q_intent_stay"].iloc[0]

    # Top 2 retention drivers
    valid_drivers = drivers_df.dropna(subset=["spearman_r"])
    driver_lines = []
    for idx, (_, row) in enumerate(valid_drivers.head(2).iterrows(), start=1):
        driver_lines.append(
            f"{idx}. **{row['label']}** — Spearman *r* = {row['spearman_r']:.2f} "
            f"| Current Score: {row['pct_favorable']:.1f}% favorable"
        )
    if not driver_lines:
        driver_lines.append("1. *Insufficient score variance in this slice to estimate rank drivers.*")

    # Select dynamic coaching prompt from the lowest-scoring high-impact item
    priority_candidates = valid_drivers[valid_drivers["spearman_r"] > 0.15]
    if not priority_candidates.empty:
        focus_item_col = priority_candidates.sort_values("pct_favorable").iloc[0]["item_col"]
    else:
        focus_item_col = watch_area["item_col"]
    coaching_prompt = SURVEY_ITEMS[focus_item_col]["coaching_question"]
    focus_label = SURVEY_ITEMS[focus_item_col]["label"]

    # Theme section (strictly gated on show_comments)
    if privacy_result["show_comments"] and not theme_summary_df.empty:
        concern_theme = theme_summary_df.sort_values(
            by=["pct_negative", "mentions"], ascending=[False, False]
        ).iloc[0]
        bright_theme = theme_summary_df.sort_values(
            by=["pct_positive", "mentions"], ascending=[False, False]
        ).iloc[0]

        theme_lines = [
            (
                f"- **Primary Friction — {concern_theme['theme']}** "
                f"({int(concern_theme['mentions'])} mentions | {concern_theme['pct_negative']:.0f}% negative): "
                f"Recurring signals around *{concern_theme['top_keywords']}*."
            ),
            (
                f"- **Bright Spot — {bright_theme['theme']}** "
                f"({int(bright_theme['mentions'])} mentions | {bright_theme['pct_positive']:.0f}% positive): "
                f"Consistent appreciation around *{bright_theme['top_keywords']}*."
            ),
        ]
        privacy_line = (
            f"Passed (`n >= {MIN_SCORE_N}` scores; `n >= {MIN_COMMENT_N}` themes)"
        )
    else:
        theme_lines = [
            (
                f"- *Open-text theme summaries are withheld for this cohort "
                f"(n={n_responses}) because qualitative reporting requires at least "
                f"n={MIN_COMMENT_N} respondents to protect anonymity.*"
            )
        ]
        privacy_line = (
            f"Partial (`n >= {MIN_SCORE_N}` scores only; themes locked below n={MIN_COMMENT_N})"
        )

    brief = f"""# Team Pulse Action Brief — {scope_label}

**Survey Cycle:** {survey_cycle} | **Responses:** {n_responses} | **Privacy Check:** {privacy_line}

---

## 1. Pulse Snapshot
- **Overall Favorability:** {cohort_overall:.1f}% ({delta_str} vs. Company Avg of {company_overall_fav:.1f}%)
- **Intent to Stay (12 Mo):** {stay_row['pct_favorable']:.1f}% favorable (Mean: {stay_row['mean_score']:.2f} / 5.0)
- **Strongest Area:** {strongest['label']} ({strongest['pct_favorable']:.1f}% favorable)
- **Primary Watch Area:** {watch_area['label']} ({watch_area['pct_favorable']:.1f}% favorable)

## 2. Highest-Leverage Retention Drivers
*Survey items most strongly correlated with Intent to Stay in this cohort:*
{chr(10).join(driver_lines)}

## 3. Top Employee Feedback Themes
*(Aggregated to protect individual confidentiality; never attempt to identify comment authors)*
{chr(10).join(theme_lines)}

## 4. Recommended 30-Day Manager Next Steps
*Focus Area: **{focus_label}***
1. **Share back within 2 weeks:** Thank the team for participating and highlight one strength (**{strongest['label']}**) alongside one focus area (**{focus_label}**) without speculating about who wrote specific comments.
2. **Co-create one team experiment:** Open your next team meeting with this prompt: *"{coaching_prompt}"*
3. **Close the loop:** Commit to 1–2 concrete adjustments, assign an owner, and revisit progress in the next pulse cycle.

---

*Methodology & Ethics Note: Spearman correlations reflect cross-sectional associations in a single snapshot and do not prove causation. VADER sentiment tags are directional indicators that can misread workplace sarcasm or mixed-polarity phrasing; always pair automated summaries with human dialogue.*
"""
    return brief.strip()


def markdown_brief_to_printable_html(brief_md: str, title: str = "Team Pulse Action Brief") -> str:
    """Convert the Markdown brief into a clean, print-ready 1-page HTML report."""
    lines = brief_md.splitlines()
    html_parts: list[str] = []
    in_ul = False
    in_ol = False

    def close_lists() -> None:
        nonlocal in_ul, in_ol
        if in_ul:
            html_parts.append("</ul>")
            in_ul = False
        if in_ol:
            html_parts.append("</ol>")
            in_ol = False

    def inline_fmt(text: str) -> str:
        safe = html.escape(text)
        safe = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", safe)
        safe = re.sub(r"\*(.+?)\*", r"<em>\1</em>", safe)
        safe = re.sub(r"`(.+?)`", r"<code>\1</code>", safe)
        return safe

    for raw in lines:
        line = raw.strip()
        if not line:
            close_lists()
            continue
        if line == "---":
            close_lists()
            html_parts.append("<hr>")
        elif line.startswith("# "):
            close_lists()
            html_parts.append(f"<h1>{inline_fmt(line[2:])}</h1>")
        elif line.startswith("## "):
            close_lists()
            html_parts.append(f"<h2>{inline_fmt(line[3:])}</h2>")
        elif line.startswith("- "):
            if in_ol:
                html_parts.append("</ol>")
                in_ol = False
            if not in_ul:
                html_parts.append("<ul>")
                in_ul = True
            html_parts.append(f"<li>{inline_fmt(line[2:])}</li>")
        elif re.match(r"^\d+\.\s+", line):
            if in_ul:
                html_parts.append("</ul>")
                in_ul = False
            if not in_ol:
                html_parts.append("<ol>")
                in_ol = True
            item_text = re.sub(r"^\d+\.\s+", "", line)
            html_parts.append(f"<li>{inline_fmt(item_text)}</li>")
        else:
            close_lists()
            html_parts.append(f"<p>{inline_fmt(line)}</p>")

    close_lists()
    body = "\n".join(html_parts)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  body {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    color: #1f2937;
    max-width: 780px;
    margin: 32px auto;
    padding: 0 24px;
    line-height: 1.5;
    font-size: 14px;
  }}
  h1 {{ font-size: 20px; color: #111827; margin-bottom: 6px; }}
  h2 {{ font-size: 15px; color: #1e3a8a; margin-top: 18px; margin-bottom: 6px; }}
  hr {{ border: 0; border-top: 1px solid #d1d5db; margin: 14px 0; }}
  ul, ol {{ margin-top: 4px; padding-left: 20px; }}
  li {{ margin-bottom: 5px; }}
  code {{ background: #f3f4f6; padding: 1px 4px; border-radius: 4px; font-size: 12px; }}
  @media print {{
    body {{ margin: 0; max-width: 100%; }}
  }}
</style>
</head>
<body>
{body}
</body>
</html>
"""