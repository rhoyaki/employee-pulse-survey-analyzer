"""
Evidence-Based Employee Pulse Survey Analyzer (v2.0)
----------------------------------------------------
Analytics engine for the 14-construct, 35-item psychometric pulse survey
defined in `survey_schema.py`. Supports both the full Annual Baseline (35 items)
and 15-17 item Core + Rotating Module quarterly exports.

Usage:
    python analyzer.py pulse_survey_v2_baseline.csv
    python analyzer.py pulse_survey_v2_q1.csv
    python analyzer.py pulse_survey_v2_baseline.csv --dept "Product & Engineering"
    python analyzer.py pulse_survey_v2_baseline.csv --dept "People & Operations" --work-mode Hybrid On-site
"""

from __future__ import annotations

import argparse
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from survey_schema import (
    ALL_ITEM_CODES,
    CONSTRUCTS,
    CYCLE_PRESETS,
    DEMOGRAPHIC_COLUMNS,
    QUALITATIVE_PROMPTS,
    SCALES,
    SURVEY_ITEMS,
    get_construct_items,
    get_constructs_for_modules,
    get_item_scale,
    get_items_for_modules,
)

MIN_GROUP_SIZE = 5
DEFAULT_CRITERION = "retention_attachment"

# Qualitative theme taxonomy mapped directly to v2 constructs
THEME_TAXONOMY: dict[str, dict[str, Any]] = {
    "Telepressure & After-Hours Boundaries": {
        "construct_id": "workplace_telepressure",
        "keywords": [
            "slack", "after hours", "after-hours", "9 pm", "7 pm", "late-night",
            "late at night", "weekend", "on-call", "disconnect", "response norms",
            "immediately", "pings",
        ],
    },
    "Workload, Scope Creep & Meeting Overload": {
        "construct_id": "workload_scope",
        "keywords": [
            "workload", "sprint scope", "deprioritized", "context switching",
            "burning", "burnout", "sync", "meeting", "meetings", "calendar invites",
            "focus time", "focus blocks", "uninterrupted",
        ],
    },
    "Career Growth & Promotion Clarity": {
        "construct_id": "career_growth",
        "keywords": [
            "career", "promotion", "rubric", "ladder", "stretch projects",
            "internal job", "develop new skills", "transition into", "advancement",
            "growth criteria",
        ],
    },
    "Operational, Tooling & Approval Friction": {
        "construct_id": "operational_constraints",
        "keywords": [
            "crm", "sync", "double-entry", "documentation", "docs", "approval",
            "workflows", "ci pipelines", "deployments", "automation", "manual",
            "contract clause", "ticketing", "handoffs",
        ],
    },
    "Role Ambiguity & Competing Demands": {
        "construct_id": "role_stressors",
        "keywords": [
            "targets shifted", "conflicting expectations", "expectations vary",
            "competing demands", "lack clear ownership", "alignment on top priorities",
            "rework", "compliance crunches",
        ],
    },
    "Perceived Fairness & Transparency": {
        "construct_id": "perceived_justice",
        "keywords": [
            "transparency", "transparent", "fairness", "fair ", "fairly",
            "territory", "opaque", "written criteria", "upfront",
        ],
    },
    "Psychological Safety & Constructive Culture": {
        "construct_id": "psychological_safety",
        "keywords": [
            "psychological safety", "fear of blame", "mistakes", "learning opportunities",
            "challenging architectural", "candid", "differing viewpoints", "asking for help",
            "code reviews", "flag technical risks",
        ],
    },
    "Manager Feedback & Coaching": {
        "construct_id": "supervisor_feedback",
        "keywords": [
            "manager", "team lead", "1-on-1", "coaching", "feedback",
            "clears cross-team blockers", "recognizes", "supportive management",
        ],
    },
    "Peer Camaraderie & Inclusion": {
        "construct_id": "work_group_inclusion",
        "keywords": [
            "teammates", "peers", "camaraderie", "mutual respect", "welcomed",
            "colleagues", "root for each other", "shared purpose", "offsites",
            "remote teammates", "silos",
        ],
    },
    "Schedule Flexibility & Autonomy": {
        "construct_id": "org_support_autonomy",
        "keywords": [
            "flexible", "flexibility", "autonomy", "scheduling swaps",
            "hybrid routines", "personal appointments", "family commitments",
            "respects our boundaries",
        ],
    },
}

# Fallback workplace sentiment lexicon (used only if VADER is unavailable)
_FALLBACK_POS_WORDS: dict[str, float] = {
    "love": 3.2, "great": 3.1, "best": 3.2, "strong": 2.3, "helpful": 2.0,
    "supportive": 2.2, "constructive": 2.1, "actionable": 1.6, "flexible": 1.8,
    "enjoy": 2.2, "respect": 2.1, "care": 2.0, "welcomed": 2.1, "celebrate": 2.4,
    "wins": 2.2, "open": 1.4, "openly": 1.4, "clear": 1.5, "smooth": 1.6,
    "fair": 1.8, "improved": 1.9, "steadily": 1.1, "easy": 1.5, "comfortable": 1.7,
    "encouraged": 2.0, "approachable": 1.8, "recognizes": 1.7, "collaborative": 1.9,
    "appreciate": 1.9, "good": 1.9, "sure": 1.1, "makes": 0.4, "sustainable": 1.4,
    "success": 2.4, "energy": 1.5, "thoughtful": 1.9, "trust": 2.1, "protect": 1.2,
}
_FALLBACK_NEG_WORDS: dict[str, float] = {
    "impossible": -2.4, "burning": -2.1, "burnout": -2.6, "frustrating": -2.4,
    "opaque": -1.7, "outdated": -1.6, "slow": -1.5, "flaky": -1.9, "delay": -1.5,
    "delays": -1.5, "avoidable": -1.2, "conflicting": -1.8, "competing": -1.2,
    "rework": -1.4, "scattered": -1.3, "crunches": -1.6, "blame": -2.0,
    "stress": -1.9, "bugs": -1.4, "urgent": -0.7, "behind": -1.1, "blockers": -1.3,
    "lack": -1.5, "hard": -1.1, "zero": -1.0, "rarely": -1.1, "pushed": -0.7,
    "silos": -1.5, "not": -0.6, "no": -0.7, "never": -1.2, "without": -0.6,
    "unreliable": -2.1, "forcing": -1.4, "manual": -0.6, "repetitive": -1.1,
}


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class PrivacyStatus:
    """Result of anonymity and complementary-subtraction privacy evaluation."""

    allowed: bool
    reason: str  # "ok", "small_cell", "complementary_subtraction"
    message: str
    n_filtered: int
    n_total: int
    min_group_size: int = MIN_GROUP_SIZE
    violating_dimension: str | None = None
    parent_n: int | None = None
    complement_n: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    """Schema, completeness, and scale-bounds validation report for an uploaded CSV."""

    is_valid: bool
    n_rows: int
    n_cols: int
    detected_modules: list[str]
    detected_preset: str
    available_constructs: list[str]
    available_items: list[str]
    missing_demographics: list[str] = field(default_factory=list)
    duplicate_response_ids: int = 0
    out_of_range_items: dict[str, int] = field(default_factory=dict)
    null_quant_counts: dict[str, int] = field(default_factory=dict)
    qual_response_rates: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# Loading, Schema Detection & Validation
# ---------------------------------------------------------------------------

def load_survey_data(source: str | Path | pd.DataFrame) -> pd.DataFrame:
    """Load survey data from a CSV path or copy an existing DataFrame."""
    df = source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(Path(source))

    for code in ALL_ITEM_CODES:
        if code in df.columns:
            df[code] = pd.to_numeric(df[code], errors="coerce")

    for qcol in QUALITATIVE_PROMPTS:
        if qcol in df.columns:
            df[qcol] = df[qcol].fillna("").astype(str).str.strip()

    return df


def detect_available_modules(df: pd.DataFrame) -> tuple[list[str], str]:
    """Identify which survey modules and preset best match the DataFrame's columns."""
    module_order = ["Core", "Module 1", "Module 2", "Module 3", "Module 4"]
    present_modules = [
        mod
        for mod in module_order
        if any(code in df.columns for code in get_items_for_modules([mod]))
    ]

    matched_preset = "Custom Module Selection"
    for preset_name, meta in CYCLE_PRESETS.items():
        if set(meta["modules"]) == set(present_modules):
            matched_preset = preset_name
            break

    return present_modules, matched_preset


def get_available_constructs(
    df: pd.DataFrame,
    modules: Sequence[str] | None = None,
) -> list[str]:
    """Return construct IDs that have at least one item column present in `df`."""
    allowed = (
        set(get_constructs_for_modules(list(modules)))
        if modules is not None
        else set(CONSTRUCTS.keys())
    )
    return [
        cid
        for cid in CONSTRUCTS
        if cid in allowed and any(c in df.columns for c in get_construct_items(cid))
    ]


def validate_survey_df(df: pd.DataFrame) -> ValidationReport:
    """Run structural, scale-range, uniqueness, and completeness checks."""
    detected_modules, detected_preset = detect_available_modules(df)
    available_constructs = get_available_constructs(df)
    available_items = [c for c in ALL_ITEM_CODES if c in df.columns]

    missing_demos = [c for c in DEMOGRAPHIC_COLUMNS if c not in df.columns]
    dup_ids = int(df["response_id"].duplicated().sum()) if "response_id" in df.columns else 0

    out_of_range: dict[str, int] = {}
    null_quants: dict[str, int] = {}
    warnings: list[str] = []

    for code in available_items:
        scale = get_item_scale(code)
        s = df[code]
        n_null = int(s.isna().sum())
        if n_null > 0:
            null_quants[code] = n_null

        valid = s.dropna()
        invalid_mask = (valid < scale["min"]) | (valid > scale["max"]) | (valid % 1 != 0)
        n_invalid = int(invalid_mask.sum())
        if n_invalid > 0:
            out_of_range[code] = n_invalid

    qual_rates: dict[str, float] = {}
    for qcol in QUALITATIVE_PROMPTS:
        if qcol in df.columns and len(df) > 0:
            non_empty = df[qcol].fillna("").astype(str).str.strip().ne("").sum()
            qual_rates[qcol] = round(float(non_empty / len(df) * 100.0), 1)

    if missing_demos:
        warnings.append(f"Missing demographic columns: {', '.join(missing_demos)}")
    if dup_ids > 0:
        warnings.append(f"Detected {dup_ids} duplicate response_id entries.")
    if out_of_range:
        warnings.append(f"Out-of-range or non-integer values detected in: {list(out_of_range.keys())}")
    if "department" in df.columns:
        dept_counts = df["department"].value_counts()
        for dept, cnt in dept_counts[dept_counts < MIN_GROUP_SIZE].items():
            warnings.append(
                f"Privacy governance: '{dept}' has n={cnt} (< {MIN_GROUP_SIZE}) "
                f"and will be suppressed in public breakdowns."
            )

    is_valid = (len(available_items) > 0) and (len(missing_demos) == 0) and (len(out_of_range) == 0)

    return ValidationReport(
        is_valid=is_valid,
        n_rows=int(len(df)),
        n_cols=int(df.shape[1]),
        detected_modules=detected_modules,
        detected_preset=detected_preset,
        available_constructs=available_constructs,
        available_items=available_items,
        missing_demographics=missing_demos,
        duplicate_response_ids=dup_ids,
        out_of_range_items=out_of_range,
        null_quant_counts=null_quants,
        qual_response_rates=qual_rates,
        warnings=warnings,
    )


# ---------------------------------------------------------------------------
# Privacy & Anonymity Guard (Small-Cell + Complementary Subtraction)
# ---------------------------------------------------------------------------

def _normalize_filter_selection(
    df: pd.DataFrame,
    col: str,
    values: Sequence[str] | None,
) -> list[str] | None:
    """Return active subset of filter values, or None if unfiltered / all selected."""
    if values is None or col not in df.columns:
        return None
    unique_all = set(df[col].dropna().astype(str).unique())
    selected = [str(v) for v in values]
    if not selected or set(selected) >= unique_all:
        return None
    return selected


def apply_filters_with_privacy(
    df: pd.DataFrame,
    departments: Sequence[str] | None = None,
    tenure_bands: Sequence[str] | None = None,
    work_modes: Sequence[str] | None = None,
    min_group_size: int = MIN_GROUP_SIZE,
    strict_subtraction_guard: bool = True,
) -> tuple[pd.DataFrame, PrivacyStatus]:
    """
    Filter the survey DataFrame and enforce two-layer HR anonymity protection:
      1. Direct small-cell lock: blocks any slice with n < min_group_size.
      2. Complementary subtraction lock: blocks any slice whose excluded remainder
         within its parent cohort has 0 < complement_n < min_group_size (e.g.,
         People & Operations filtered to Hybrid + On-site leaves 3 Remote).
    """
    active_filters: dict[str, list[str]] = {}
    for col, vals in [
        ("department", departments),
        ("tenure_band", tenure_bands),
        ("work_mode", work_modes),
    ]:
        norm = _normalize_filter_selection(df, col, vals)
        if norm is not None:
            active_filters[col] = norm

    mask = pd.Series(True, index=df.index)
    for col, vals in active_filters.items():
        mask &= df[col].astype(str).isin(vals)

    filtered = df.loc[mask].copy()
    n_filtered = int(len(filtered))
    n_total = int(len(df))

    # Layer 1: Direct small-cell check
    if n_filtered < min_group_size:
        filter_desc = (
            ", ".join(f"{k}={v}" for k, v in active_filters.items())
            if active_filters
            else "full dataset"
        )
        return filtered, PrivacyStatus(
            allowed=False,
            reason="small_cell",
            message=(
                f"Anonymity Lock: Current selection ({filter_desc}) contains n={n_filtered} "
                f"responses, below the minimum reporting threshold of n={min_group_size}."
            ),
            n_filtered=n_filtered,
            n_total=n_total,
            min_group_size=min_group_size,
        )

    # Layer 2: Complementary subtraction protection
    if strict_subtraction_guard and active_filters:
        for dim in active_filters:
            parent_mask = pd.Series(True, index=df.index)
            for other_dim, other_vals in active_filters.items():
                if other_dim != dim:
                    parent_mask &= df[other_dim].astype(str).isin(other_vals)
            parent_n = int(parent_mask.sum())
            complement_n = parent_n - n_filtered
            if parent_n >= min_group_size and 0 < complement_n < min_group_size:
                excluded_vals = sorted(
                    set(df.loc[parent_mask, dim].astype(str).unique()) - set(active_filters[dim])
                )
                return filtered, PrivacyStatus(
                    allowed=False,
                    reason="complementary_subtraction",
                    message=(
                        f"Complementary Subtraction Lock: Filtering '{dim}' to {active_filters[dim]} "
                        f"(n={n_filtered}) within a parent cohort of n={parent_n} leaves an excluded "
                        f"remainder of n={complement_n} ({excluded_vals}), which is below n={min_group_size} "
                        f"and could allow back-calculating the hidden group's scores."
                    ),
                    n_filtered=n_filtered,
                    n_total=n_total,
                    min_group_size=min_group_size,
                    violating_dimension=dim,
                    parent_n=parent_n,
                    complement_n=complement_n,
                )

        org_complement = n_total - n_filtered
        if n_total >= min_group_size and 0 < org_complement < min_group_size:
            return filtered, PrivacyStatus(
                allowed=False,
                reason="complementary_subtraction",
                message=(
                    f"Complementary Subtraction Lock: Current selection (n={n_filtered} of {n_total}) "
                    f"excludes only n={org_complement} respondents (< {min_group_size}), risking "
                    f"identification of the excluded group via subtraction."
                ),
                n_filtered=n_filtered,
                n_total=n_total,
                min_group_size=min_group_size,
                violating_dimension="org_total",
                parent_n=n_total,
                complement_n=org_complement,
            )

    return filtered, PrivacyStatus(
        allowed=True,
        reason="ok",
        message=f"Privacy check passed (n={n_filtered}).",
        n_filtered=n_filtered,
        n_total=n_total,
        min_group_size=min_group_size,
    )


# ---------------------------------------------------------------------------
# Construct Composites, Reliability & Scale-Safe Summaries
# ---------------------------------------------------------------------------

def compute_construct_composites(
    df: pd.DataFrame,
    modules: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute per-respondent mean composite scores for every available construct."""
    construct_ids = get_available_constructs(df, modules=modules)
    composites = pd.DataFrame(index=df.index)
    for cid in construct_ids:
        cols = [c for c in get_construct_items(cid) if c in df.columns]
        composites[cid] = df[cols].mean(axis=1)
    return composites


def _cronbach_alpha(item_df: pd.DataFrame) -> float:
    clean = item_df.dropna()
    k = clean.shape[1]
    if k < 2 or len(clean) < 3:
        return float("nan")
    item_vars = clean.var(axis=0, ddof=1).sum()
    total_var = clean.sum(axis=1).var(ddof=1)
    if total_var == 0 or np.isnan(total_var):
        return float("nan")
    return float((k / (k - 1)) * (1.0 - item_vars / total_var))


def _spearman_brown(item_df: pd.DataFrame) -> float:
    clean = item_df.dropna()
    if clean.shape[1] != 2 or len(clean) < 3:
        return float("nan")
    r = float(clean.iloc[:, 0].corr(clean.iloc[:, 1]))
    if np.isnan(r) or (1.0 + r) == 0:
        return float("nan")
    return float((2.0 * r) / (1.0 + r))


def _mean_inter_item_r(item_df: pd.DataFrame) -> float:
    clean = item_df.dropna()
    if clean.shape[1] < 2 or len(clean) < 3:
        return float("nan")
    corr = clean.corr().to_numpy(dtype=float)
    iu = np.triu_indices_from(corr, k=1)
    vals = corr[iu]
    return float(np.nanmean(vals)) if len(vals) > 0 else float("nan")


def _to_health_index(mean_val: float, scale_type: str, polarity: str) -> float:
    """Normalize a construct mean onto a directional 0-100 health scale (100 = optimal)."""
    if np.isnan(mean_val):
        return float("nan")
    scale = SCALES[scale_type]
    span = float(scale["max"] - scale["min"])
    if polarity == "stressor":
        return round(float((scale["max"] - mean_val) / span * 100.0), 1)
    return round(float((mean_val - scale["min"]) / span * 100.0), 1)


def compute_construct_summary(
    df: pd.DataFrame,
    composites: pd.DataFrame | None = None,
    modules: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build a scale-safe, polarity-aware summary table for every available construct."""
    if composites is None:
        composites = compute_construct_composites(df, modules=modules)

    rows: list[dict[str, Any]] = []
    for cid in composites.columns:
        meta = CONSTRUCTS[cid]
        scale_type = meta["scale_type"]
        scale = SCALES[scale_type]
        polarity = meta["polarity"]
        cols = [c for c in get_construct_items(cid) if c in df.columns]

        comp_s = composites[cid].dropna()
        item_vals = df[cols].to_numpy(dtype=float).ravel()
        item_vals = item_vals[~np.isnan(item_vals)]

        pct_high = float(np.isin(item_vals, scale["high_values"]).mean() * 100.0) if len(item_vals) else np.nan
        pct_mid = float(np.isin(item_vals, scale["mid_values"]).mean() * 100.0) if len(item_vals) else np.nan
        pct_low = float(np.isin(item_vals, scale["low_values"]).mean() * 100.0) if len(item_vals) else np.nan

        if polarity == "stressor":
            pct_favorable = pct_low
            pct_alert = pct_high
            alert_label = "% Elevated Risk/Strain"
        else:
            pct_favorable = pct_high
            pct_alert = pct_low
            alert_label = "% Unfavorable"

        if len(cols) == 2:
            rel_val = _spearman_brown(df[cols])
            rel_metric = "Spearman-Brown"
        elif len(cols) >= 3:
            rel_val = _cronbach_alpha(df[cols])
            rel_metric = "Cronbach's alpha"
        else:
            rel_val = float("nan")
            rel_metric = "Single-Item"

        mean_r = _mean_inter_item_r(df[cols])
        if np.isnan(rel_val):
            rel_status = "N/A"
        elif rel_val >= 0.80:
            rel_status = "Strong"
        elif rel_val >= 0.70:
            rel_status = "Acceptable"
        else:
            rel_status = "Marginal (<0.70)"

        mean_val = float(comp_s.mean()) if len(comp_s) else float("nan")
        rows.append(
            {
                "construct_id": cid,
                "name": meta["name"],
                "short_name": meta["short_name"],
                "module": meta["module"],
                "role": meta["role"],
                "scale_type": scale_type,
                "scale_range": f"{scale['min']}-{scale['max']}",
                "polarity": polarity,
                "n_items": len(cols),
                "n_valid": int(len(comp_s)),
                "mean": round(mean_val, 2),
                "sd": round(float(comp_s.std(ddof=1)), 2) if len(comp_s) > 1 else np.nan,
                "median": round(float(comp_s.median()), 2) if len(comp_s) else np.nan,
                "pct_high": round(pct_high, 1),
                "pct_mid": round(pct_mid, 1),
                "pct_low": round(pct_low, 1),
                "pct_favorable": round(pct_favorable, 1),
                "pct_alert": round(pct_alert, 1),
                "alert_label": alert_label,
                "health_index": _to_health_index(mean_val, scale_type, polarity),
                "reliability": round(rel_val, 3) if not np.isnan(rel_val) else np.nan,
                "reliability_metric": rel_metric,
                "mean_inter_item_r": round(mean_r, 3) if not np.isnan(mean_r) else np.nan,
                "reliability_status": rel_status,
                "citation": meta["citation"],
            }
        )

    return pd.DataFrame(rows)


def compute_item_summary(
    df: pd.DataFrame,
    modules: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Compute descriptive statistics for every present individual survey item."""
    allowed_items = (
        set(get_items_for_modules(list(modules))) if modules is not None else set(ALL_ITEM_CODES)
    )
    rows: list[dict[str, Any]] = []

    for item in SURVEY_ITEMS:
        code = item["code"]
        if code not in df.columns or code not in allowed_items:
            continue
        cid = item["construct_id"]
        meta = CONSTRUCTS[cid]
        scale_type = meta["scale_type"]
        scale = SCALES[scale_type]
        s = df[code].dropna()

        rows.append(
            {
                "code": code,
                "construct_id": cid,
                "construct_name": meta["short_name"],
                "module": meta["module"],
                "subfacet": item["subfacet"],
                "scale_type": scale_type,
                "polarity": meta["polarity"],
                "n_valid": int(len(s)),
                "mean": round(float(s.mean()), 2) if len(s) else np.nan,
                "sd": round(float(s.std(ddof=1)), 2) if len(s) > 1 else np.nan,
                "min": int(s.min()) if len(s) else np.nan,
                "max": int(s.max()) if len(s) else np.nan,
                "pct_high": round(float(s.isin(scale["high_values"]).mean() * 100.0), 1) if len(s) else np.nan,
                "pct_mid": round(float(s.isin(scale["mid_values"]).mean() * 100.0), 1) if len(s) else np.nan,
                "pct_low": round(float(s.isin(scale["low_values"]).mean() * 100.0), 1) if len(s) else np.nan,
                "text": item["text"],
                "provenance": item["provenance"],
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Segmented Breakdowns (with Anonymity Suppression)
# ---------------------------------------------------------------------------

def compute_segment_matrix(
    df: pd.DataFrame,
    group_col: str = "department",
    composites: pd.DataFrame | None = None,
    modules: Sequence[str] | None = None,
    min_group_size: int = MIN_GROUP_SIZE,
    value_mode: str = "mean",
) -> pd.DataFrame:
    """
    Compute construct scores grouped by a demographic segment (`department`,
    `work_mode`, or `tenure_band`), automatically suppressing groups with
    n < min_group_size. `value_mode` is "mean" or "health_index".
    """
    if group_col not in df.columns:
        return pd.DataFrame()
    if composites is None:
        composites = compute_construct_composites(df, modules=modules)

    joined = composites.copy()
    joined[group_col] = df[group_col].astype(str)

    counts = joined[group_col].value_counts()
    grouped_means = joined.groupby(group_col)[list(composites.columns)].mean()

    out_rows: list[dict[str, Any]] = []
    for group_name in counts.index:
        n_grp = int(counts[group_name])
        suppressed = n_grp < min_group_size
        row: dict[str, Any] = {
            group_col: group_name,
            "n": n_grp,
            "suppressed": suppressed,
        }
        for cid in composites.columns:
            if suppressed:
                row[cid] = np.nan
            else:
                raw_mean = float(grouped_means.loc[group_name, cid])
                if value_mode == "health_index":
                    meta = CONSTRUCTS[cid]
                    row[cid] = _to_health_index(raw_mean, meta["scale_type"], meta["polarity"])
                else:
                    row[cid] = round(raw_mean, 2)
        out_rows.append(row)

    return pd.DataFrame(out_rows).set_index(group_col)


# ---------------------------------------------------------------------------
# Driver Analysis: Johnson's RWA, OLS, VIF, Spearman & Simpson's Paradox
# ---------------------------------------------------------------------------

def _compute_vifs(X_std: np.ndarray) -> np.ndarray:
    """Compute Variance Inflation Factors for standardized design matrix X_std."""
    p = X_std.shape[1]
    if p <= 1:
        return np.ones(p, dtype=float)
    Rxx = np.corrcoef(X_std, rowvar=False)
    try:
        inv_Rxx = np.linalg.inv(Rxx)
        return np.diag(inv_Rxx)
    except np.linalg.LinAlgError:
        inv_Rxx = np.linalg.pinv(Rxx)
        return np.diag(inv_Rxx)


def run_driver_analysis(
    composites: pd.DataFrame,
    target: str = DEFAULT_CRITERION,
    predictors: Sequence[str] | None = None,
    module_predictors_only: bool = False,
) -> dict[str, Any]:
    """
    Run Johnson's Relative Weight Analysis (RWA), OLS regression (standardized
    betas, p-values, VIF, R^2, Adj R^2), and Spearman rank correlations predicting
    `target` from available constructs.
    """
    if target not in composites.columns:
        return {
            "ok": False,
            "reason": f"Target construct '{target}' not present in dataset.",
            "table": pd.DataFrame(),
        }

    if predictors is None:
        if module_predictors_only:
            pred_cols = [
                c
                for c in composites.columns
                if c != target and CONSTRUCTS[c]["role"] == "module_predictor"
            ]
        else:
            pred_cols = [c for c in composites.columns if c != target]
    else:
        pred_cols = [c for c in predictors if c in composites.columns and c != target]

    if not pred_cols:
        return {"ok": False, "reason": "No predictor constructs available.", "table": pd.DataFrame()}

    work = composites[[target] + pred_cols].dropna()
    n = len(work)
    active_preds = [c for c in pred_cols if work[c].std(ddof=1) > 1e-9]
    k = len(active_preds)

    if n < 5 or k == 0 or work[target].std(ddof=1) <= 1e-9:
        return {
            "ok": False,
            "reason": f"Insufficient sample size or variance (n={n}, k={k}).",
            "n": n,
            "table": pd.DataFrame(),
        }

    y_raw = work[target].to_numpy(dtype=float)
    bivariate_rows: list[dict[str, Any]] = []
    for c in active_preds:
        x_raw = work[c].to_numpy(dtype=float)
        sp_r, sp_p = stats.spearmanr(x_raw, y_raw)
        pe_r, _ = stats.pearsonr(x_raw, y_raw)
        meta = CONSTRUCTS[c]
        bivariate_rows.append(
            {
                "construct_id": c,
                "short_name": meta["short_name"],
                "module": meta["module"],
                "polarity": meta["polarity"],
                "spearman_r": round(float(sp_r), 3),
                "spearman_p": round(float(sp_p), 4),
                "pearson_r": round(float(pe_r), 3),
            }
        )
    res_df = pd.DataFrame(bivariate_rows)

    if n < k + 5:
        res_df = res_df.sort_values(
            by="spearman_r", key=lambda s: s.abs(), ascending=False
        ).reset_index(drop=True)
        return {
            "ok": True,
            "method": "spearman_only",
            "note": f"n={n} is small relative to k={k} predictors; showing bivariate Spearman drivers only.",
            "target": target,
            "n": n,
            "k": k,
            "r2": np.nan,
            "adj_r2": np.nan,
            "table": res_df,
        }

    X_df = work[active_preds]
    X_std = ((X_df - X_df.mean()) / X_df.std(ddof=1)).to_numpy(dtype=float)
    y_std = ((work[target] - work[target].mean()) / work[target].std(ddof=1)).to_numpy(dtype=float)

    # Johnson's RWA via eigen-decomposition of R_xx
    Rxx = np.corrcoef(X_std, rowvar=False) if k > 1 else np.array([[1.0]])
    Rxy = np.array([np.corrcoef(X_std[:, i], y_std)[0, 1] for i in range(k)], dtype=float)

    eigvals, eigvecs = np.linalg.eigh(Rxx)
    eigvals = np.clip(eigvals, 1e-10, None)
    lam = eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T
    beta_star = np.linalg.lstsq(lam, Rxy, rcond=None)[0]
    raw_weights = (lam ** 2) @ (beta_star ** 2)
    r2_rwa = float(np.sum(raw_weights))
    rescaled_rwa = (raw_weights / r2_rwa * 100.0) if r2_rwa > 0 else np.zeros(k)

    # OLS standardized regression + two-sided t-test p-values
    X_design = np.column_stack([np.ones(n), X_std])
    coef, *_ = np.linalg.lstsq(X_design, y_std, rcond=None)
    residuals = y_std - (X_design @ coef)
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_std - y_std.mean()) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    dof = n - k - 1
    adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / dof) if dof > 0 else np.nan

    mse = ss_res / dof if dof > 0 else np.nan
    cov_beta = mse * np.linalg.pinv(X_design.T @ X_design)
    se_beta = np.sqrt(np.clip(np.diag(cov_beta)[1:], 1e-12, None))
    std_betas = coef[1:]
    t_stats = std_betas / se_beta
    p_vals = 2.0 * (1.0 - stats.t.cdf(np.abs(t_stats), df=dof))
    vifs = _compute_vifs(X_std)

    res_df["std_beta"] = np.round(std_betas, 3)
    res_df["ols_p"] = np.round(p_vals, 4)
    res_df["vif"] = np.round(vifs, 2)
    res_df["raw_rwa"] = np.round(raw_weights, 4)
    res_df["rescaled_rwa_pct"] = np.round(rescaled_rwa, 1)
    res_df = res_df.sort_values("rescaled_rwa_pct", ascending=False).reset_index(drop=True)

    return {
        "ok": True,
        "method": "rwa_and_ols",
        "target": target,
        "target_name": CONSTRUCTS[target]["short_name"],
        "n": n,
        "k": k,
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "unexplained_variance_pct": round((1.0 - r2) * 100.0, 1),
        "max_vif": round(float(np.max(vifs)), 2),
        "table": res_df,
    }


def run_stratified_drivers(
    df: pd.DataFrame,
    composites: pd.DataFrame,
    group_col: str = "department",
    target: str = DEFAULT_CRITERION,
    min_group_size: int = MIN_GROUP_SIZE,
    module_predictors_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """Run driver analysis separately per segment, respecting n >= min_group_size."""
    if group_col not in df.columns:
        return {}

    results: dict[str, dict[str, Any]] = {}
    for grp_name, idx in df.groupby(group_col).groups.items():
        n_grp = len(idx)
        if n_grp < min_group_size:
            results[str(grp_name)] = {
                "ok": False,
                "suppressed": True,
                "n": n_grp,
                "reason": f"Suppressed (n={n_grp} < {min_group_size}).",
                "table": pd.DataFrame(),
            }
            continue
        drv = run_driver_analysis(
            composites.loc[idx],
            target=target,
            module_predictors_only=module_predictors_only,
        )
        drv["suppressed"] = False
        results[str(grp_name)] = drv

    return results


def detect_simpsons_paradox(
    df: pd.DataFrame,
    composites: pd.DataFrame,
    group_col: str = "department",
    min_pooled_abs_r: float = 0.20,
    min_shift: float = 0.20,
) -> pd.DataFrame:
    """Flag construct pairs whose pooled correlation reverses or collapses within groups."""
    empty_cols = [
        "construct_a", "construct_b", "pooled_r", "within_group_r", "delta_r", "sign_reversal"
    ]
    if group_col not in df.columns or composites.shape[1] < 2:
        return pd.DataFrame(columns=empty_cols)

    cols = list(composites.columns)
    pooled_corr = composites.corr()
    group_means = composites.groupby(df[group_col]).transform("mean")
    within_corr = (composites - group_means).corr()

    alerts: list[dict[str, Any]] = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            r_pool = float(pooled_corr.loc[c1, c2])
            r_within = float(within_corr.loc[c1, c2])
            if np.isnan(r_pool) or np.isnan(r_within):
                continue
            sign_flipped = (r_pool * r_within) < 0
            shift = abs(r_pool - r_within)
            if abs(r_pool) >= min_pooled_abs_r and shift >= min_shift and (sign_flipped or abs(r_within) < 0.12):
                alerts.append(
                    {
                        "construct_a": CONSTRUCTS[c1]["short_name"],
                        "construct_b": CONSTRUCTS[c2]["short_name"],
                        "pooled_r": round(r_pool, 3),
                        "within_group_r": round(r_within, 3),
                        "delta_r": round(r_within - r_pool, 3),
                        "sign_reversal": sign_flipped,
                    }
                )

    if not alerts:
        return pd.DataFrame(columns=empty_cols)

    return pd.DataFrame(alerts).sort_values(
        "delta_r", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Qualitative NLP, Theme Tagging & Sarcasm-Discordance Detection
# ---------------------------------------------------------------------------

def _init_sentiment_scorer() -> tuple[str, Any]:
    """Initialize VADER sentiment scorer with graceful fallback chain."""
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore
        analyzer = SentimentIntensityAnalyzer()
        return "vaderSentiment", lambda text: float(analyzer.polarity_scores(text)["compound"])
    except Exception:
        pass

    try:
        from nltk.sentiment.vader import SentimentIntensityAnalyzer  # type: ignore
        analyzer = SentimentIntensityAnalyzer()
        return "nltk_vader", lambda text: float(analyzer.polarity_scores(text)["compound"])
    except Exception:
        pass

    def _lexicon_compound(text: str) -> float:
        tokens = re.findall(r"[A-Za-z0-9'-]+", text)
        if not tokens:
            return 0.0
        score = 0.0
        for tok in tokens:
            low = tok.lower()
            boost = 1.35 if (tok.isupper() and len(tok) >= 3) else 1.0
            if low in _FALLBACK_POS_WORDS:
                score += _FALLBACK_POS_WORDS[low] * boost
            elif low in _FALLBACK_NEG_WORDS:
                score += _FALLBACK_NEG_WORDS[low] * boost
        if "!" in text:
            score += 0.35 if score >= 0 else -0.35
        return float(score / np.sqrt(score * score + 15.0))

    return "lexicon_fallback", _lexicon_compound


def _match_themes(text: str) -> list[str]:
    low = text.lower()
    matched = [
        theme_name
        for theme_name, cfg in THEME_TAXONOMY.items()
        if any(kw in low for kw in cfg["keywords"])
    ]
    return matched if matched else ["General / Other"]


def analyze_qualitative_comments(
    df: pd.DataFrame,
    composites: pd.DataFrame | None = None,
    sarcasm_sentiment_threshold: float = 0.25,
) -> dict[str, Any]:
    """
    Analyze `CORE_QUAL_1` (strengths) and `CORE_QUAL_2` (blockers):
      - VADER sentiment polarity (with built-in fallback)
      - Multi-label theme extraction aligned to v2 constructs
      - Score-to-comment quantitative validation per theme
      - Sarcasm / VADER limitation detection (positive blocker text paired with
        acute quantitative burnout/telepressure/retention strain)
    """
    if composites is None:
        composites = compute_construct_composites(df)

    engine_name, score_fn = _init_sentiment_scorer()
    records: list[dict[str, Any]] = []

    for qcol, qmeta in QUALITATIVE_PROMPTS.items():
        if qcol not in df.columns:
            continue
        for idx, raw_text in df[qcol].items():
            text = str(raw_text).strip() if pd.notna(raw_text) else ""
            if not text:
                continue
            compound = round(score_fn(text), 3)
            themes = _match_themes(text)

            bat = float(composites.loc[idx, "burnout_risk"]) if "burnout_risk" in composites.columns else np.nan
            ret = float(composites.loc[idx, "retention_attachment"]) if "retention_attachment" in composites.columns else np.nan
            wld = float(composites.loc[idx, "workload_scope"]) if "workload_scope" in composites.columns else np.nan
            tel = float(composites.loc[idx, "workplace_telepressure"]) if "workplace_telepressure" in composites.columns else np.nan

            acute_quant_strain = (
                (not np.isnan(bat) and bat >= 3.25)
                or (not np.isnan(ret) and ret <= 2.5)
                or (not np.isnan(wld) and wld <= 3.0)
                or (not np.isnan(tel) and tel >= 4.5)
            )
            sarcasm_suspected = (
                qcol == "CORE_QUAL_2"
                and compound >= sarcasm_sentiment_threshold
                and acute_quant_strain
            )

            records.append(
                {
                    "response_id": df.loc[idx, "response_id"] if "response_id" in df.columns else str(idx),
                    "department": df.loc[idx, "department"] if "department" in df.columns else "Unknown",
                    "prompt_code": qcol,
                    "prompt_label": qmeta["label"],
                    "text": text,
                    "sentiment_compound": compound,
                    "sentiment_label": (
                        "Positive" if compound >= 0.15 else ("Negative" if compound <= -0.15 else "Neutral")
                    ),
                    "themes": themes,
                    "burnout_risk": round(bat, 2) if not np.isnan(bat) else np.nan,
                    "retention_attachment": round(ret, 2) if not np.isnan(ret) else np.nan,
                    "workload_scope": round(wld, 2) if not np.isnan(wld) else np.nan,
                    "workplace_telepressure": round(tel, 2) if not np.isnan(tel) else np.nan,
                    "sarcasm_suspected": sarcasm_suspected,
                }
            )

    comments_df = pd.DataFrame(records)
    if comments_df.empty:
        return {
            "sentiment_engine": engine_name,
            "comments_df": comments_df,
            "theme_summary": pd.DataFrame(),
            "sarcasm_flags": pd.DataFrame(),
            "prompt_stats": {},
        }

    prompt_stats: dict[str, dict[str, Any]] = {}
    for qcol in QUALITATIVE_PROMPTS:
        sub = comments_df[comments_df["prompt_code"] == qcol]
        prompt_stats[qcol] = {
            "n_responses": int(len(sub)),
            "response_rate_pct": round(float(len(sub) / len(df) * 100.0), 1) if len(df) else 0.0,
            "unique_comments": int(sub["text"].nunique()),
            "mean_sentiment": round(float(sub["sentiment_compound"].mean()), 3) if len(sub) else np.nan,
        }

    exploded = comments_df.explode("themes").rename(columns={"themes": "theme"})
    theme_rows: list[dict[str, Any]] = []
    for (pcode, theme), grp in exploded.groupby(["prompt_code", "theme"]):
        linked_cid = THEME_TAXONOMY.get(theme, {}).get("construct_id")
        linked_mean = np.nan
        if linked_cid and linked_cid in composites.columns and "response_id" in df.columns:
            mask = df["response_id"].isin(set(grp["response_id"]))
            linked_mean = round(float(composites.loc[mask, linked_cid].mean()), 2)

        theme_rows.append(
            {
                "prompt_code": pcode,
                "theme": theme,
                "mentions": int(len(grp)),
                "pct_of_prompt": round(
                    float(len(grp) / max(1, prompt_stats[pcode]["n_responses"]) * 100.0), 1
                ),
                "mean_sentiment": round(float(grp["sentiment_compound"].mean()), 3),
                "linked_construct": CONSTRUCTS[linked_cid]["short_name"] if linked_cid in CONSTRUCTS else "—",
                "linked_construct_mean": linked_mean,
                "mean_retention": round(float(grp["retention_attachment"].mean()), 2),
                "mean_burnout": round(float(grp["burnout_risk"].mean()), 2),
            }
        )

    theme_summary = (
        pd.DataFrame(theme_rows)
        .sort_values(["prompt_code", "mentions"], ascending=[True, False])
        .reset_index(drop=True)
    )
    sarcasm_flags = comments_df[comments_df["sarcasm_suspected"]].copy().reset_index(drop=True)

    return {
        "sentiment_engine": engine_name,
        "comments_df": comments_df,
        "theme_summary": theme_summary,
        "sarcasm_flags": sarcasm_flags,
        "prompt_stats": prompt_stats,
    }


# ---------------------------------------------------------------------------
# Manager Action & Coaching Prioritizer
# ---------------------------------------------------------------------------

def generate_coaching_priorities(
    construct_summary: pd.DataFrame,
    driver_result: dict[str, Any],
    top_n: int = 4,
) -> pd.DataFrame:
    """
    Rank actionable constructs by combining low Health Index (100 - health_index)
    with retention driver impact (RWA % or |Spearman r|), paired with each
    construct's coaching question from `survey_schema.py`.
    """
    if construct_summary.empty:
        return pd.DataFrame()

    actionable = construct_summary[construct_summary["role"] != "criterion"].copy()
    if actionable.empty:
        return pd.DataFrame()

    drv_table = driver_result.get("table", pd.DataFrame())
    if not drv_table.empty and "construct_id" in drv_table.columns:
        merge_cols = ["construct_id", "spearman_r"]
        if "rescaled_rwa_pct" in drv_table.columns:
            merge_cols.append("rescaled_rwa_pct")
        actionable = actionable.merge(drv_table[merge_cols], on="construct_id", how="left")
    else:
        actionable["spearman_r"] = np.nan
        actionable["rescaled_rwa_pct"] = np.nan

    deficit = (100.0 - actionable["health_index"].fillna(50.0)) / 100.0
    if "rescaled_rwa_pct" in actionable.columns and actionable["rescaled_rwa_pct"].notna().any():
        impact = actionable["rescaled_rwa_pct"].fillna(0.0) / max(
            float(actionable["rescaled_rwa_pct"].max()), 1.0
        )
    else:
        impact = actionable["spearman_r"].abs().fillna(0.0)

    actionable["priority_score"] = np.round((0.55 * deficit + 0.45 * impact) * 100.0, 1)
    actionable["coaching_question"] = actionable["construct_id"].map(
        lambda cid: CONSTRUCTS[cid]["coaching_question"]
    )

    cols = [
        "construct_id", "short_name", "module", "mean", "scale_range",
        "health_index", "pct_alert", "alert_label", "rescaled_rwa_pct",
        "spearman_r", "priority_score", "coaching_question",
    ]
    existing_cols = [c for c in cols if c in actionable.columns]
    return (
        actionable[existing_cols]
        .sort_values("priority_score", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# High-Level Orchestrator
# ---------------------------------------------------------------------------

def analyze_survey(
    source: str | Path | pd.DataFrame,
    departments: Sequence[str] | None = None,
    tenure_bands: Sequence[str] | None = None,
    work_modes: Sequence[str] | None = None,
    modules: Sequence[str] | None = None,
    min_group_size: int = MIN_GROUP_SIZE,
    strict_subtraction_guard: bool = True,
) -> dict[str, Any]:
    """End-to-end analysis pipeline for dashboards, notebooks, and CLI reports."""
    raw_df = load_survey_data(source)
    validation = validate_survey_df(raw_df)

    filtered_df, privacy = apply_filters_with_privacy(
        raw_df,
        departments=departments,
        tenure_bands=tenure_bands,
        work_modes=work_modes,
        min_group_size=min_group_size,
        strict_subtraction_guard=strict_subtraction_guard,
    )

    if not privacy.allowed:
        return {
            "validation": validation,
            "privacy": privacy,
            "composites": pd.DataFrame(),
            "construct_summary": pd.DataFrame(),
            "item_summary": pd.DataFrame(),
            "segments": {},
            "drivers": {},
            "stratified_drivers": {},
            "simpsons_paradox": pd.DataFrame(),
            "qualitative": {},
            "coaching_priorities": pd.DataFrame(),
        }

    composites = compute_construct_composites(filtered_df, modules=modules)
    construct_summary = compute_construct_summary(filtered_df, composites=composites, modules=modules)
    item_summary = compute_item_summary(filtered_df, modules=modules)

    segments = {
        "department_means": compute_segment_matrix(
            filtered_df, "department", composites=composites, min_group_size=min_group_size, value_mode="mean"
        ),
        "department_health": compute_segment_matrix(
            filtered_df, "department", composites=composites, min_group_size=min_group_size, value_mode="health_index"
        ),
        "work_mode_means": compute_segment_matrix(
            filtered_df, "work_mode", composites=composites, min_group_size=min_group_size, value_mode="mean"
        ),
        "tenure_band_means": compute_segment_matrix(
            filtered_df, "tenure_band", composites=composites, min_group_size=min_group_size, value_mode="mean"
        ),
    }

    drivers = {
        "retention_full": run_driver_analysis(
            composites, target="retention_attachment", module_predictors_only=False
        ),
        "retention_modules_only": run_driver_analysis(
            composites, target="retention_attachment", module_predictors_only=True
        ),
        "burnout_modules": run_driver_analysis(
            composites, target="burnout_risk", module_predictors_only=True
        ),
        "engagement_modules": run_driver_analysis(
            composites, target="work_engagement", module_predictors_only=True
        ),
    }

    stratified_drivers = run_stratified_drivers(
        filtered_df,
        composites,
        group_col="department",
        target="retention_attachment",
        min_group_size=min_group_size,
    )

    simpsons = (
        detect_simpsons_paradox(filtered_df, composites, group_col="department")
        if "department" in filtered_df.columns and filtered_df["department"].nunique() > 1
        else pd.DataFrame()
    )

    qualitative = analyze_qualitative_comments(filtered_df, composites=composites)
    coaching_priorities = generate_coaching_priorities(
        construct_summary, drivers["retention_full"], top_n=4
    )

    return {
        "validation": validation,
        "privacy": privacy,
        "composites": composites,
        "construct_summary": construct_summary,
        "item_summary": item_summary,
        "segments": segments,
        "drivers": drivers,
        "stratified_drivers": stratified_drivers,
        "simpsons_paradox": simpsons,
        "qualitative": qualitative,
        "coaching_priorities": coaching_priorities,
    }


# ---------------------------------------------------------------------------
# CLI Reporting Interface
# ---------------------------------------------------------------------------

def print_cli_report(results: dict[str, Any], csv_path: Path) -> None:
    """Print a concise, structured executive diagnostic report to stdout."""
    val: ValidationReport = results["validation"]
    priv: PrivacyStatus = results["privacy"]

    print("=" * 84)
    print(f"PULSE SURVEY v2.0 DIAGNOSTIC REPORT  |  {csv_path.name}")
    print("=" * 84)
    print(f"Preset Detected : {val.detected_preset}")
    print(
        f"Modules Present : {', '.join(val.detected_modules)} "
        f"({len(val.available_items)} items, {len(val.available_constructs)} constructs)"
    )
    print(f"Rows x Columns  : {val.n_rows} x {val.n_cols} | Valid Schema: {val.is_valid}")
    for w in val.warnings:
        print(f"  [!] {w}")

    status_label = "ALLOWED" if priv.allowed else "LOCKED"
    print(f"\nPrivacy Status  : {status_label} ({priv.reason}) — {priv.message}")
    if not priv.allowed:
        return

    cs = results["construct_summary"]
    print("\n--- 1. CONSTRUCT SCORES & INTERNAL CONSISTENCY (NATIVE SCALES) ---")
    disp_cols = [
        "short_name", "module", "scale_range", "polarity",
        "mean", "sd", "health_index", "pct_alert", "reliability", "reliability_status",
    ]
    print(cs[disp_cols].to_string(index=False))

    ret_drv = results["drivers"]["retention_full"]
    print("\n--- 2. RETENTION & ATTACHMENT DRIVER ANALYSIS (RWA + OLS + SPEARMAN) ---")
    if ret_drv.get("ok"):
        if ret_drv["method"] == "rwa_and_ols":
            print(
                f"Model Fit: R^2 = {ret_drv['r2']:.3f} | Adj. R^2 = {ret_drv['adj_r2']:.3f} | "
                f"Unexplained = {ret_drv['unexplained_variance_pct']:.1f}% | Max VIF = {ret_drv['max_vif']:.2f}"
            )
        else:
            print(ret_drv.get("note", ""))
        print(ret_drv["table"].to_string(index=False))

    for key, label in [
        ("burnout_modules", "Burnout Risk (BAT-4)"),
        ("engagement_modules", "Work Engagement (UWES-3)"),
    ]:
        drv = results["drivers"].get(key, {})
        if drv.get("ok") and drv.get("method") == "rwa_and_ols":
            top3 = ", ".join(
                f"{r['short_name']} ({r['rescaled_rwa_pct']:.1f}%)"
                for _, r in drv["table"].head(3).iterrows()
            )
            print(f"  -> {label}: R^2 = {drv['r2']:.3f} (Adj. {drv['adj_r2']:.3f}) | Top Drivers: {top3}")

    simp = results["simpsons_paradox"]
    if not simp.empty:
        print("\n--- 3. SIMPSON'S PARADOX ALERTS (POOLED vs. WITHIN-DEPARTMENT) ---")
        print(simp.head(6).to_string(index=False))

    dept_mat = results["segments"].get("department_means", pd.DataFrame())
    if not dept_mat.empty:
        print("\n--- 4. DEPARTMENT BREAKDOWN (NATIVE MEANS, n < 5 SUPPRESSED) ---")
        print(dept_mat.to_string())

    qual = results["qualitative"]
    if qual:
        print(f"\n--- 5. QUALITATIVE THEMES & SARCASM AUDIT (engine={qual['sentiment_engine']}) ---")
        blockers = qual["theme_summary"]
        if not blockers.empty:
            top_b = blockers[blockers["prompt_code"] == "CORE_QUAL_2"].head(6)
            print("Top Blocker Themes (CORE_QUAL_2):")
            print(
                top_b[
                    ["theme", "mentions", "pct_of_prompt", "linked_construct", "linked_construct_mean", "mean_retention"]
                ].to_string(index=False)
            )
        sarc = qual["sarcasm_flags"]
        print(f"\nSarcasm / Sentiment-Score Discordance Flags: {len(sarc)}")
        for _, r in sarc.iterrows():
            print(
                f"  [{r['response_id']} | {r['department']}] sentiment={r['sentiment_compound']:+.2f}, "
                f"BAT={r['burnout_risk']}, TEL={r['workplace_telepressure']}, RET={r['retention_attachment']} "
                f"-> \"{r['text']}\""
            )

    pri = results["coaching_priorities"]
    if not pri.empty:
        print("\n--- 6. TOP MANAGER COACHING PRIORITIES ---")
        for _, r in pri.iterrows():
            rwa_str = (
                f"RWA={r['rescaled_rwa_pct']:.1f}%"
                if pd.notna(r.get("rescaled_rwa_pct"))
                else f"r={r['spearman_r']:+.2f}"
            )
            print(
                f"  * {r['short_name']} (mean={r['mean']}/{r['scale_range']}, health={r['health_index']}/100, "
                f"{rwa_str}, priority={r['priority_score']})"
            )
            print(f"    Ask team: \"{r['coaching_question']}\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze v2.0 employee pulse survey CSV.")
    parser.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path("pulse_survey_v2_baseline.csv"),
        help="Path to pulse survey v2 CSV (baseline or rotating cycle).",
    )
    parser.add_argument("--dept", nargs="*", default=None, help="Filter by department(s).")
    parser.add_argument("--work-mode", nargs="*", default=None, help="Filter by work mode(s).")
    parser.add_argument("--tenure", nargs="*", default=None, help="Filter by tenure band(s).")
    parser.add_argument(
        "--preset",
        choices=list(CYCLE_PRESETS.keys()),
        default=None,
        help="Optional module preset slice.",
    )
    args = parser.parse_args()

    modules = CYCLE_PRESETS[args.preset]["modules"] if args.preset else None
    results = analyze_survey(
        args.csv_path,
        departments=args.dept,
        work_modes=args.work_mode,
        tenure_bands=args.tenure,
        modules=modules,
    )
    print_cli_report(results, args.csv_path)


if __name__ == "__main__":
    main()