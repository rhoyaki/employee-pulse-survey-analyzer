"""
Synthetic Employee Pulse Survey Data Generator (v2.0)
-----------------------------------------------------
Generates a 140-row synthetic CSV (`pulse_survey_v2_baseline.csv`) matching the
14-construct, 35-item psychometric architecture in `survey_schema.py`, plus
2 qualitative prompts and demographic columns.

Key Upgrades over v1.0:
1. Latent construct modeling: Items within each construct are sampled from a
   shared latent factor + item-level measurement error, producing realistic
   internal consistency (Cronbach's alpha / Spearman-Brown ~ 0.68-0.93).
2. Theory-aligned JD-R relationships: Telepressure, operational constraints,
   role stressors, burnout, career growth, manager feedback, and perceived
   justice meaningfully drive Engagement and Retention & Attachment (R^2 ~ 0.63).
3. Strictly department-scoped qualitative comment pools (eliminates v1
   cross-department template leakage) with 3 sarcastic burnout comments in
   Product & Engineering for VADER limitation testing.
4. Preserves all HR privacy edge cases:
   - Legal & Compliance (n=4): triggers n < 5 anonymity lock.
   - People & Operations (n=18, with exactly 3 Remote): triggers complementary
     subtraction protection when filtering to Hybrid + On-site.

Usage:
    python generate_data.py                  # Full 35-item Annual Baseline CSV
    python generate_data.py --cycle cycle_1  # Optional 15-item rotating CSV
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from survey_schema import (
    CONSTRUCTS,
    CYCLE_PRESETS,
    SCALES,
    get_construct_items,
    get_items_for_modules,
)

SEED = 42
DEFAULT_OUTPUT = Path("pulse_survey_v2_baseline.csv")
SURVEY_CYCLE_LABEL = "Annual Baseline 2027"

TENURE_BANDS = ["<6 mo", "6-24 mo", "2+ yr"]
WORK_MODES = ["Remote", "Hybrid", "On-site"]

# Construct baseline means by department on each construct's native scale:
# - freq_5 (1-5): work_engagement (higher=better), burnout_risk (higher=risk)
# - agree_6 (1-6): stressors (role_stressors, operational_constraints, workplace_telepressure: higher=strain)
#                  resources (all others: higher=better)
DEPARTMENT_PROFILES: dict[str, dict[str, Any]] = {
    "Product & Engineering": {
        "n": 48,
        "means": {
            "workload_scope": 2.4,
            "role_stressors": 3.4,
            "operational_constraints": 3.6,
            "workplace_telepressure": 4.9,
            "psychological_detachment": 2.2,
            "org_support_autonomy": 3.6,
            "supervisor_feedback": 4.5,
            "career_growth": 4.6,
            "psychological_safety": 5.2,
            "work_group_inclusion": 4.8,
            "perceived_justice": 4.3,
        },
        "stay_weights": {
            "burnout_risk": -0.34,
            "workload_scope": 0.20,
            "psychological_detachment": 0.16,
            "workplace_telepressure": -0.10,
            "supervisor_feedback": 0.10,
            "work_engagement": 0.10,
        },
        "tenure_probs": [0.20, 0.45, 0.35],
        "work_mode_probs": [0.65, 0.30, 0.05],
    },
    "Customer Support": {
        "n": 42,
        "means": {
            "workload_scope": 4.1,
            "role_stressors": 3.1,
            "operational_constraints": 4.8,
            "workplace_telepressure": 3.1,
            "psychological_detachment": 4.3,
            "org_support_autonomy": 3.8,
            "supervisor_feedback": 4.2,
            "career_growth": 2.1,
            "psychological_safety": 4.4,
            "work_group_inclusion": 5.0,
            "perceived_justice": 2.7,
        },
        "stay_weights": {
            "career_growth": 0.36,
            "perceived_justice": 0.22,
            "operational_constraints": -0.16,
            "supervisor_feedback": 0.14,
            "work_engagement": 0.12,
        },
        "tenure_probs": [0.30, 0.50, 0.20],
        "work_mode_probs": [0.45, 0.40, 0.15],
    },
    "Sales & Marketing": {
        "n": 28,
        "means": {
            "workload_scope": 3.7,
            "role_stressors": 4.7,
            "operational_constraints": 4.3,
            "workplace_telepressure": 4.1,
            "psychological_detachment": 3.4,
            "org_support_autonomy": 4.0,
            "supervisor_feedback": 4.0,
            "career_growth": 4.2,
            "psychological_safety": 4.0,
            "work_group_inclusion": 4.1,
            "perceived_justice": 2.9,
        },
        "stay_weights": {
            "perceived_justice": 0.26,
            "role_stressors": -0.24,
            "supervisor_feedback": 0.22,
            "operational_constraints": -0.14,
            "work_engagement": 0.14,
        },
        "tenure_probs": [0.25, 0.45, 0.30],
        "work_mode_probs": [0.35, 0.50, 0.15],
    },
    "People & Operations": {
        "n": 18,
        "means": {
            "workload_scope": 4.6,
            "role_stressors": 2.5,
            "operational_constraints": 3.2,
            "workplace_telepressure": 2.6,
            "psychological_detachment": 4.7,
            "org_support_autonomy": 4.9,
            "supervisor_feedback": 4.9,
            "career_growth": 4.4,
            "psychological_safety": 5.0,
            "work_group_inclusion": 5.0,
            "perceived_justice": 4.8,
        },
        "stay_weights": {
            "career_growth": 0.24,
            "supervisor_feedback": 0.22,
            "perceived_justice": 0.20,
            "burnout_risk": -0.18,
            "work_engagement": 0.16,
        },
        "tenure_probs": [0.15, 0.45, 0.40],
        # Explicitly set to 3 Remote, 10 Hybrid, 5 On-site for subtraction guard testing
        "work_mode_probs": None,
    },
    "Legal & Compliance": {
        "n": 4,
        "means": {
            "workload_scope": 4.1,
            "role_stressors": 2.7,
            "operational_constraints": 3.4,
            "workplace_telepressure": 2.9,
            "psychological_detachment": 4.3,
            "org_support_autonomy": 4.5,
            "supervisor_feedback": 4.5,
            "career_growth": 4.2,
            "psychological_safety": 4.7,
            "work_group_inclusion": 4.6,
            "perceived_justice": 4.6,
        },
        "stay_weights": {
            "workload_scope": 0.25,
            "career_growth": 0.25,
            "perceived_justice": 0.25,
            "supervisor_feedback": 0.25,
        },
        "tenure_probs": [0.25, 0.25, 0.50],
        "work_mode_probs": [0.25, 0.75, 0.00],
    },
}

# Strictly department-scoped positive comments (eliminates cross-department leakage)
DEPT_POSITIVE_COMMENTS: dict[str, list[str]] = {
    "Product & Engineering": [
        "Our team has strong psychological safety—people flag technical risks early without fear of blame.",
        "Code reviews and sprint retros are genuinely constructive; mistakes are treated as learning opportunities.",
        "I feel comfortable challenging architectural assumptions in planning meetings, and engineering leads actually listen.",
        "Very open and supportive technical culture where pairing and asking for help are actively encouraged.",
        "My engineering manager gives specific, actionable coaching in 1-on-1s and clears cross-team blockers.",
        "Strong autonomy over how we structure our technical approach once quarterly priorities are agreed.",
    ],
    "Customer Support": [
        "My teammates always jump in to help clear ticket spikes—best group of peers I have ever worked with!",
        "Strong camaraderie across the support team; we celebrate wins and back each other up on tough escalations.",
        "People genuinely care about each other here, and new support hires feel welcomed from week one.",
        "Team collaboration and mutual respect are the biggest reasons I enjoy logging in each day.",
        "My team lead is approachable for informal coaching and recognizes great customer problem-solving.",
        "Flexible scheduling swaps make it much easier to handle personal appointments without stress.",
    ],
    "Sales & Marketing": [
        "Cross-functional teammates jump in quickly to help prep high-stakes customer pitches.",
        "My manager gives helpful informal feedback after client calls and recognizes strong campaign wins.",
        "Good schedule flexibility around deep focus blocks and family commitments.",
        "Colleagues share playbooks and creative assets openly rather than working in silos.",
        "Strong energy when launching new campaigns together—people genuinely root for each other's success.",
    ],
    "People & Operations": [
        "Flexible hybrid routines make it easy to balance deep focus work and team collaboration.",
        "Our team openly invites differing viewpoints before rolling out new policies or processes.",
        "My manager gives clear, timely feedback and protects sustainable boundaries during busy cycles.",
        "Strong sense of shared purpose and fair workload distribution across our operations team.",
        "Documentation and onboarding routines have improved steadily over the past two quarters.",
    ],
    "Legal & Compliance": [
        "Clear expectations and thoughtful peer review make complex contract reviews smooth.",
        "Leadership respects our boundaries and values candid risk assessments.",
        "Collaborative working relationships with internal partners and supportive management.",
    ],
}

# Strictly department-scoped blocker/improvement comments aligned to new v2 constructs
DEPT_IMPROVE_COMMENTS: dict[str, dict[str, list[str]]] = {
    "Product & Engineering": {
        "burnout_telepressure": [
            "Too many recurring status meetings leave zero focus time, so I end up finishing core engineering work after 7 PM.",
            "On-call alerts and late-night Slack pings make it impossible to mentally disconnect on weekends.",
            "Sprint scope keeps growing mid-week without anything being deprioritized—the workload is not sustainable.",
            "Constant context switching between urgent production bugs and back-to-back syncs is burning the team out.",
            "There is an unspoken expectation to reply to Slack messages immediately after hours; we need explicit response norms.",
            "We need protected no-meeting focus blocks so engineers do not have to catch up late at night.",
        ],
        "sarcastic_burnout": [
            "Oh sure, I just LOVE getting urgent 9 PM Slack pings on a Friday night—really makes my weekend!",
            "Nothing says sustainable workload like adding three more mandatory sync meetings to discuss why we are behind.",
            "Great job keeping us busy; who needs uninterrupted focus time when you can live in calendar invites all day?",
        ],
        "constraints": [
            "Flaky CI pipelines and outdated internal technical docs slow down everyday deployments.",
            "Multi-step vendor and infrastructure approvals delay small engineering fixes by days.",
        ],
    },
    "Customer Support": {
        "growth_justice": [
            "There is no clear promotion rubric or transparent career ladder for moving beyond Senior Support Specialist.",
            "I love my team, but I do not see a realistic path to develop new skills or transition into Operations or QA.",
            "High performers in support rarely get visible access to stretch projects or internal job openings.",
            "Career conversations keep getting pushed back; without fair growth criteria it is hard to picture staying another year.",
            "Promotion decisions feel opaque—we need written criteria so everyone knows how advancement actually works.",
        ],
        "constraints": [
            "Our ticketing system and CRM do not sync reliably, causing frustrating manual double-entry every single day.",
            "Outdated help-center documentation forces agents to hunt through scattered chat threads during live escalations.",
            "Slow escalation approval workflows delay simple customer credits and create avoidable repeat tickets.",
        ],
    },
    "Sales & Marketing": {
        "role_justice": [
            "Quarterly targets shifted twice in six weeks, leaving conflicting expectations across stakeholders.",
            "Territory reassignments happened with very little transparency—clearer upfront fairness criteria would build trust.",
            "Handoffs between marketing and sales lack clear ownership, so competing demands create frustrating rework.",
            "Expectations vary depending on which leader you ask; we need tighter quarterly alignment on top priorities.",
        ],
        "constraints": [
            "Our CRM and marketing automation tools do not sync cleanly, forcing hours of manual reporting cleanup.",
            "Discount and vendor approval workflows take too many steps and slow down active deals.",
        ],
    },
    "People & Operations": {
        "general": [
            "Better automation for monthly HR reporting would free up time for more strategic planning.",
            "Would appreciate occasional in-person offsites to stay connected with remote teammates.",
            "Approval workflows for routine vendor renewals could be streamlined with fewer handoffs.",
            "No major blockers right now—hoping we protect focus time and fair processes as headcount grows.",
        ],
    },
    "Legal & Compliance": {
        "general": [
            "Updating our contract clause repository would cut down repetitive review time.",
            "Earlier visibility into upcoming product launches would prevent last-minute compliance crunches.",
        ],
    },
}


def _to_unit(value: float, scale_type: str) -> float:
    """Normalize a value on its native scale to [0, 1]."""
    scale = SCALES[scale_type]
    return float(np.clip((value - scale["min"]) / (scale["max"] - scale["min"]), 0.0, 1.0))


def _from_unit(unit_val: float, scale_type: str) -> float:
    """Convert a [0, 1] score back to its native scale range."""
    scale = SCALES[scale_type]
    clipped = float(np.clip(unit_val, 0.0, 1.0))
    return scale["min"] + clipped * (scale["max"] - scale["min"])


def _clamp_discrete(value: float, scale_type: str) -> int:
    """Round continuous item score to valid integer within scale bounds."""
    scale = SCALES[scale_type]
    return int(np.clip(np.round(value), scale["min"], scale["max"]))


def _pick_comments(
    dept: str,
    construct_scores: dict[str, float],
    rng: np.random.Generator,
    sarcastic_queue: list[str],
) -> tuple[str, str]:
    """Select realistic, strictly department-scoped open-text comments."""
    if rng.random() < 0.14:
        pos_comment = ""
    else:
        pos_comment = str(rng.choice(DEPT_POSITIVE_COMMENTS[dept]))

    if (
        dept == "Product & Engineering"
        and sarcastic_queue
        and (construct_scores["workload_scope"] <= 2.8 or construct_scores["workplace_telepressure"] >= 4.5)
    ):
        return pos_comment, sarcastic_queue.pop(0)

    if rng.random() < 0.10:
        return pos_comment, ""

    pools = DEPT_IMPROVE_COMMENTS[dept]
    if dept == "Product & Engineering":
        if construct_scores["operational_constraints"] >= 4.5 and rng.random() < 0.30:
            imp_comment = str(rng.choice(pools["constraints"]))
        else:
            imp_comment = str(rng.choice(pools["burnout_telepressure"]))
    elif dept == "Customer Support":
        if construct_scores["operational_constraints"] >= 4.4 and rng.random() < 0.42:
            imp_comment = str(rng.choice(pools["constraints"]))
        else:
            imp_comment = str(rng.choice(pools["growth_justice"]))
    elif dept == "Sales & Marketing":
        if construct_scores["operational_constraints"] >= 4.3 and rng.random() < 0.38:
            imp_comment = str(rng.choice(pools["constraints"]))
        else:
            imp_comment = str(rng.choice(pools["role_justice"]))
    else:
        imp_comment = str(rng.choice(pools["general"]))

    return pos_comment, imp_comment


def generate_pulse_v2_dataset(
    seed: int = SEED,
    modules: list[str] | None = None,
    survey_cycle_label: str = SURVEY_CYCLE_LABEL,
) -> pd.DataFrame:
    """Generate the 140-row v2.0 synthetic employee pulse survey dataset."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    sarcastic_queue = list(DEPT_IMPROVE_COMMENTS["Product & Engineering"]["sarcastic_burnout"])

    for dept, cfg in DEPARTMENT_PROFILES.items():
        n_dept = cfg["n"]

        if dept == "People & Operations":
            # Exactly 3 Remote employees to demonstrate complementary subtraction protection
            dept_work_modes = ["Remote"] * 3 + ["Hybrid"] * 10 + ["On-site"] * 5
            rng.shuffle(dept_work_modes)
        else:
            dept_work_modes = list(rng.choice(WORK_MODES, size=n_dept, p=cfg["work_mode_probs"]))

        dept_tenures = list(rng.choice(TENURE_BANDS, size=n_dept, p=cfg["tenure_probs"]))

        for i in range(n_dept):
            person_morale = rng.normal(0.0, 0.45)
            person_strain = rng.normal(0.0, 0.45)

            latent: dict[str, float] = {}

            # 1. Generate Module 1-4 latent construct scores (1-6 scale)
            for cid, base_mean in cfg["means"].items():
                polarity = CONSTRUCTS[cid]["polarity"]
                if polarity == "stressor":
                    val = base_mean + 0.55 * person_strain - 0.25 * person_morale + rng.normal(0.0, 0.65)
                else:
                    val = base_mean + 0.55 * person_morale - 0.20 * person_strain + rng.normal(0.0, 0.65)
                latent[cid] = float(np.clip(val, 1.0, 6.0))

            # JD-R coupling: high telepressure suppresses psychological detachment
            latent["psychological_detachment"] = float(
                np.clip(
                    0.70 * latent["psychological_detachment"]
                    + 0.30 * (7.0 - latent["workplace_telepressure"])
                    + rng.normal(0.0, 0.25),
                    1.0,
                    6.0,
                )
            )

            # 2. Core Burnout Risk (BAT-4, 1-5 freq) driven by demands & low detachment
            demand_index = (
                0.28 * _to_unit(latent["workplace_telepressure"], "agree_6")
                + 0.26 * (1.0 - _to_unit(latent["workload_scope"], "agree_6"))
                + 0.20 * (1.0 - _to_unit(latent["psychological_detachment"], "agree_6"))
                + 0.14 * _to_unit(latent["role_stressors"], "agree_6")
                + 0.12 * _to_unit(latent["operational_constraints"], "agree_6")
            )
            latent["burnout_risk"] = float(
                np.clip(_from_unit(demand_index, "freq_5") + rng.normal(0.0, 0.35), 1.0, 5.0)
            )

            # 3. Core Work Engagement (UWES-3, 1-5 freq) driven by resources minus burnout
            resource_index = (
                0.25 * _to_unit(latent["career_growth"], "agree_6")
                + 0.22 * _to_unit(latent["supervisor_feedback"], "agree_6")
                + 0.18 * _to_unit(latent["org_support_autonomy"], "agree_6")
                + 0.15 * _to_unit(latent["work_group_inclusion"], "agree_6")
                + 0.10 * _to_unit(latent["psychological_safety"], "agree_6")
                + 0.10 * (1.0 - _to_unit(latent["burnout_risk"], "freq_5"))
            )
            latent["work_engagement"] = float(
                np.clip(_from_unit(resource_index, "freq_5") + rng.normal(0.0, 0.35), 1.0, 5.0)
            )

            # 4. Core Retention & Affective Attachment (1-6 agree)
            retention_unit = 0.0
            total_abs_w = sum(abs(w) for w in cfg["stay_weights"].values())
            for cid, weight in cfg["stay_weights"].items():
                c_scale = CONSTRUCTS[cid]["scale_type"]
                u = _to_unit(latent[cid], c_scale)
                contrib = u if weight >= 0 else (1.0 - u)
                retention_unit += (abs(weight) / total_abs_w) * contrib

            latent["retention_attachment"] = float(
                np.clip(_from_unit(retention_unit, "agree_6") + rng.normal(0.0, 0.42), 1.0, 6.0)
            )

            # 5. Observed item scores around latent construct scores
            item_values: dict[str, int] = {}
            for cid, meta in CONSTRUCTS.items():
                scale_type = meta["scale_type"]
                item_sd = 0.42 if scale_type == "freq_5" else 0.50
                for code in get_construct_items(cid):
                    offset = -0.35 if (dept == "Customer Support" and code == "M4_INC_2") else 0.0
                    raw_item = latent[cid] + offset + rng.normal(0.0, item_sd)
                    item_values[code] = _clamp_discrete(raw_item, scale_type)

            qual_1, qual_2 = _pick_comments(dept, latent, rng, sarcastic_queue)

            rows.append(
                {
                    "response_id": "",
                    "survey_cycle": survey_cycle_label,
                    "department": dept,
                    "tenure_band": dept_tenures[i],
                    "work_mode": dept_work_modes[i],
                    **item_values,
                    "CORE_QUAL_1": qual_1,
                    "CORE_QUAL_2": qual_2,
                }
            )

    df = pd.DataFrame(rows)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["response_id"] = [f"RESP-{idx:03d}" for idx in range(1, len(df) + 1)]

    if modules is not None:
        keep_items = get_items_for_modules(modules)
        keep_cols = (
            ["response_id", "survey_cycle", "department", "tenure_band", "work_mode"]
            + keep_items
            + ["CORE_QUAL_1", "CORE_QUAL_2"]
        )
        df = df[keep_cols]

    return df


def _cronbach_alpha(item_df: pd.DataFrame) -> float:
    k = item_df.shape[1]
    if k < 2:
        return np.nan
    item_vars = item_df.var(axis=0, ddof=1).sum()
    total_var = item_df.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return float((k / (k - 1)) * (1.0 - item_vars / total_var))


def _spearman_brown(item_df: pd.DataFrame) -> float:
    r = float(item_df.iloc[:, 0].corr(item_df.iloc[:, 1]))
    if np.isnan(r) or (1.0 + r) == 0:
        return np.nan
    return float((2.0 * r) / (1.0 + r))


def print_verification_summary(df: pd.DataFrame, output_path: Path) -> None:
    """Print psychometric reliability, department profiles, and retention R^2 checks."""
    print(f"Saved {len(df)} rows x {df.shape[1]} columns to {output_path.resolve()}\n")

    print("Department Counts:")
    print(df["department"].value_counts().to_string())

    print("\nPeople & Operations Work Modes (3 Remote tests subtraction guard):")
    print(
        df.loc[df["department"] == "People & Operations", "work_mode"]
        .value_counts()
        .to_string()
    )

    print("\nPsychometric Internal Consistency (All 14 Constructs):")
    composites = pd.DataFrame(index=df.index)
    for cid, meta in CONSTRUCTS.items():
        cols = [c for c in get_construct_items(cid) if c in df.columns]
        if not cols:
            continue
        composites[cid] = df[cols].mean(axis=1)
        if len(cols) == 2:
            rel = _spearman_brown(df[cols])
            metric = "Spearman-Brown"
        else:
            rel = _cronbach_alpha(df[cols])
            metric = "Cronbach alpha"
        print(f"  {meta['short_name']:28s} ({len(cols)} items, {metric:14s}) = {rel:.2f}")

    predictors = [c for c in composites.columns if c != "retention_attachment"]
    if "retention_attachment" in composites.columns and predictors:
        X = composites[predictors].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(X)), X])
        y = composites["retention_attachment"].to_numpy(dtype=float)
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        y_hat = X @ beta
        r2 = 1.0 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2)
        print(f"\nCompany-Wide Retention & Attachment Explained Variance (OLS R^2): {r2:.3f}")

    key_cols = [
        c for c in [
            "work_engagement",
            "burnout_risk",
            "retention_attachment",
            "workload_scope",
            "workplace_telepressure",
            "operational_constraints",
            "career_growth",
            "perceived_justice",
        ]
        if c in composites.columns
    ]
    print("\nMean Construct Scores by Department (native scales):")
    comp_with_dept = composites[key_cols].assign(department=df["department"])
    print(comp_with_dept.groupby("department")[key_cols].mean().round(2).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate v2.0 synthetic employee pulse survey CSV.")
    parser.add_argument(
        "--cycle",
        choices=["baseline", "cycle_1", "cycle_2", "cycle_3", "cycle_4"],
        default="baseline",
        help="Which survey architecture slice to export (default: full 35-item baseline).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional custom output CSV path.",
    )
    args = parser.parse_args()

    cycle_map = {
        "baseline": ("Annual Full Baseline (35 items)", "Annual Baseline 2027", DEFAULT_OUTPUT),
        "cycle_1": ("Cycle 1: Core + Demands & Friction (15 items)", "Q1 2027 (Module 1)", Path("pulse_survey_v2_q1.csv")),
        "cycle_2": ("Cycle 2: Core + Recovery & Hybrid Support (15 items)", "Q2 2027 (Module 2)", Path("pulse_survey_v2_q2.csv")),
        "cycle_3": ("Cycle 3: Core + Leadership & Growth (15 items)", "Q3 2027 (Module 3)", Path("pulse_survey_v2_q3.csv")),
        "cycle_4": ("Cycle 4: Core + Safety, Inclusion & Justice (17 items)", "Q4 2027 (Module 4)", Path("pulse_survey_v2_q4.csv")),
    }
    preset_key, cycle_label, default_path = cycle_map[args.cycle]
    modules = CYCLE_PRESETS[preset_key]["modules"]
    out_path = args.output or default_path

    survey_df = generate_pulse_v2_dataset(
        seed=SEED,
        modules=modules,
        survey_cycle_label=cycle_label,
    )
    survey_df.to_csv(out_path, index=False)
    print_verification_summary(survey_df, out_path)


if __name__ == "__main__":
    main()