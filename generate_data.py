"""
Synthetic Employee Pulse Survey Data Generator
----------------------------------------------
Generates a 140-row CSV (`pulse_survey_data.csv`) with 8 Likert items (1-5),
2 open-text comments, demographic slices, and planted departmental patterns
for an HR People Analytics portfolio project.

Planted Stories:
1. Product & Engineering (n=48): High psychological safety, low workload/disconnect
   scores, and meeting/after-hours burnout comments (including 3 sarcastic comments
   to demonstrate VADER sentiment limitations).
2. Customer Support (n=42): Strong team belonging, low career growth & intent to stay,
   and comments highlighting unclear promotion paths.
3. Sales & Marketing (n=28): Moderate baseline with quarterly role-clarity friction.
4. People & Operations (n=18): Healthy benchmark group, intentionally containing
   exactly 3 Remote employees so filtering to Non-Remote triggers subtraction protection.
5. Legal & Compliance (n=4): Below the n=5 anonymity threshold to trigger privacy locks.
"""

from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
OUTPUT_FILE = Path("pulse_survey_data.csv")
SURVEY_CYCLE = "Q4 2026"

LIKERT_COLS = [
    "q_workload",
    "q_disconnect",
    "q_speak_up",
    "q_mgr_feedback",
    "q_clarity",
    "q_growth",
    "q_belonging",
    "q_intent_stay",
]

# Department counts sum to exactly 140 rows
DEPARTMENT_PROFILES = {
    "Product & Engineering": {
        "n": 48,
        "means": {
            "q_workload": 2.2,
            "q_disconnect": 2.1,
            "q_speak_up": 4.4,
            "q_mgr_feedback": 3.8,
            "q_clarity": 3.7,
            "q_growth": 3.9,
            "q_belonging": 4.1,
        },
        "stay_weights": {
            "q_workload": 0.38,
            "q_disconnect": 0.27,
            "q_belonging": 0.15,
            "q_mgr_feedback": 0.10,
            "q_growth": 0.10,
        },
        "tenure_probs": [0.20, 0.45, 0.35],
        "work_mode_probs": [0.65, 0.30, 0.05],  # Remote, Hybrid, On-site
    },
    "Customer Support": {
        "n": 42,
        "means": {
            "q_workload": 3.5,
            "q_disconnect": 3.7,
            "q_speak_up": 3.9,
            "q_mgr_feedback": 3.5,
            "q_clarity": 3.8,
            "q_growth": 2.0,
            "q_belonging": 4.3,
        },
        "stay_weights": {
            "q_growth": 0.50,
            "q_mgr_feedback": 0.20,
            "q_belonging": 0.15,
            "q_workload": 0.15,
        },
        "tenure_probs": [0.30, 0.50, 0.20],
        "work_mode_probs": [0.45, 0.40, 0.15],
    },
    "Sales & Marketing": {
        "n": 28,
        "means": {
            "q_workload": 3.2,
            "q_disconnect": 3.1,
            "q_speak_up": 3.6,
            "q_mgr_feedback": 3.4,
            "q_clarity": 2.8,
            "q_growth": 3.6,
            "q_belonging": 3.7,
        },
        "stay_weights": {
            "q_clarity": 0.30,
            "q_mgr_feedback": 0.25,
            "q_growth": 0.20,
            "q_workload": 0.15,
            "q_belonging": 0.10,
        },
        "tenure_probs": [0.25, 0.45, 0.30],
        "work_mode_probs": [0.35, 0.50, 0.15],
    },
    "People & Operations": {
        "n": 18,
        "means": {
            "q_workload": 3.9,
            "q_disconnect": 4.0,
            "q_speak_up": 4.2,
            "q_mgr_feedback": 4.1,
            "q_clarity": 4.0,
            "q_growth": 3.8,
            "q_belonging": 4.2,
        },
        "stay_weights": {
            "q_growth": 0.25,
            "q_workload": 0.25,
            "q_mgr_feedback": 0.20,
            "q_belonging": 0.15,
            "q_clarity": 0.15,
        },
        "tenure_probs": [0.15, 0.45, 0.40],
        # Handled explicitly below to plant exactly 3 Remote respondents (subtraction test)
        "work_mode_probs": None,
    },
    "Legal & Compliance": {
        "n": 4,
        "means": {
            "q_workload": 3.3,
            "q_disconnect": 3.5,
            "q_speak_up": 4.0,
            "q_mgr_feedback": 3.8,
            "q_clarity": 4.0,
            "q_growth": 3.4,
            "q_belonging": 3.8,
        },
        "stay_weights": {
            "q_workload": 0.30,
            "q_growth": 0.30,
            "q_mgr_feedback": 0.20,
            "q_belonging": 0.20,
        },
        "tenure_probs": [0.25, 0.25, 0.50],
        "work_mode_probs": [0.25, 0.75, 0.00],
    },
}

TENURE_BANDS = ["<6 mo", "6-24 mo", "2+ yr"]
WORK_MODES = ["Remote", "Hybrid", "On-site"]

# Near-raw comment pools preserving punctuation, casing, and negation for VADER
POSITIVE_COMMENTS = {
    "psych_safety": [
        "Our team has great psychological safety—people speak up early when a release looks risky without fear of blame.",
        "Code reviews and retros are genuinely constructive. Mistakes are treated as learning opportunities, not personal failures.",
        "I feel really comfortable challenging assumptions in planning meetings, and leadership actually listens.",
        "Very open and supportive engineering culture where asking for help is encouraged.",
    ],
    "belonging": [
        "My teammates always jump in to help clear queue spikes—best group of peers I have ever worked with!",
        "Strong sense of camaraderie on the support floor; we celebrate wins and back each other up on tough escalations.",
        "People genuinely care about each other here, and new hires feel welcomed from week one.",
        "Team collaboration and mutual respect are the biggest reasons I enjoy logging in each day.",
    ],
    "manager_support": [
        "My manager gives clear, actionable feedback in every 1-on-1 and actively removes blockers.",
        "Weekly check-ins are super helpful—my lead is transparent about priorities and recognizes good work.",
        "Supportive leadership that trusts us to own our schedules and focus on outcomes.",
        "My manager makes time to coach me through tricky stakeholder conversations.",
    ],
    "general": [
        "Flexible hybrid schedule makes it much easier to balance deep work and family commitments.",
        "Cross-functional partners have been responsive and collaborative on our Q4 initiatives.",
        "Our onboarding documentation has improved noticeably over the last two quarters.",
        "Clear documentation and solid team routines keep day-to-day operations running smoothly.",
    ],
}

IMPROVE_COMMENTS = {
    "workload_burnout": [
        "Too many recurring status meetings leave zero focus time, so I end up finishing core engineering work after 7 PM.",
        "On-call alerts and late-night Slack pings make it impossible to truly disconnect on weekends.",
        "Sprint scope keeps growing mid-week without anything being deprioritized—the workload is not sustainable.",
        "Constant context switching between urgent bugs and back-to-back meetings is burning the team out.",
        "We need no-meeting focus blocks and clearer boundaries around after-hours messages.",
    ],
    "sarcastic_burnout": [
        "Oh sure, I just LOVE getting urgent 9 PM Slack pings on a Friday night—really makes my weekend!",
        "Nothing says sustainable workload like adding three more mandatory sync meetings to discuss why we are behind.",
        "Great job keeping us busy; who needs uninterrupted focus time when you can live in calendar invites all day?",
    ],
    "career_growth": [
        "There is no clear promotion rubric or career ladder for moving beyond Senior Support Specialist.",
        "I love my team, but I do not see a realistic path to develop new skills or transition into operations or QA.",
        "Professional development feels like an afterthought here—training budgets and mentorship programs are unclear.",
        "High performers in support rarely get stretch projects or visibility into internal openings.",
        "Career conversations keep getting pushed back; without growth opportunities it is hard to picture staying another year.",
    ],
    "role_clarity": [
        "Quarterly targets shifted twice in six weeks, making it confusing to know which campaigns actually matter most.",
        "Handoffs between marketing and sales lack clear ownership, so leads sometimes fall through the cracks.",
        "Expectations vary a lot depending on which stakeholder you ask—we need tighter quarterly alignment.",
        "More transparent decision-making around territory changes would cut down on rework.",
    ],
    "tools_process": [
        "Our ticketing tool and CRM do not sync reliably, causing frustrating manual double-entry every day.",
        "Approval workflows for routine vendor requests take too many steps and slow down small projects.",
        "Updating our internal knowledge base would save hours of searching across scattered docs.",
        "Better automation for monthly reporting would free up time for more strategic work.",
    ],
    "minor_general": [
        "Overall things are going well; a bit more advance notice before cross-team workshops would help.",
        "Would appreciate occasional in-person offsites to stay connected across remote teammates.",
        "No major blockers right now—just hoping we keep protecting focus time as headcount grows.",
    ],
}


def clamp_likert(value: float) -> int:
    """Round continuous latent score to integer Likert scale [1, 5]."""
    return int(np.clip(np.round(value), 1, 5))


def pick_positive_comment(
    dept: str, scores: dict, rng: np.random.Generator
) -> str:
    """Select an internally consistent positive comment (with realistic skip rate)."""
    if rng.random() < 0.14:
        return ""

    if dept == "Product & Engineering" and scores["q_speak_up"] >= 4:
        pool = POSITIVE_COMMENTS["psych_safety"] + POSITIVE_COMMENTS["manager_support"][:2]
    elif dept == "Customer Support" and scores["q_belonging"] >= 4:
        pool = POSITIVE_COMMENTS["belonging"] + POSITIVE_COMMENTS["general"][:2]
    elif scores["q_mgr_feedback"] >= 4:
        pool = POSITIVE_COMMENTS["manager_support"] + POSITIVE_COMMENTS["general"]
    else:
        pool = POSITIVE_COMMENTS["general"] + POSITIVE_COMMENTS["belonging"][:2]

    return str(rng.choice(pool))


def pick_improve_comment(
    dept: str,
    scores: dict,
    rng: np.random.Generator,
    sarcastic_queue: list[str],
) -> str:
    """Select an improvement comment tied to the respondent's lowest scores."""
    # Plant 3 sarcastic workload comments inside Product & Engineering for VADER caveat demo
    if dept == "Product & Engineering" and sarcastic_queue and scores["q_workload"] <= 2:
        return sarcastic_queue.pop(0)

    if rng.random() < 0.12:
        return ""

    if dept == "Product & Engineering" and (
        scores["q_workload"] <= 3 or scores["q_disconnect"] <= 3
    ):
        pool = IMPROVE_COMMENTS["workload_burnout"] + IMPROVE_COMMENTS["tools_process"][:1]
    elif dept == "Customer Support" and scores["q_growth"] <= 3:
        pool = IMPROVE_COMMENTS["career_growth"] + IMPROVE_COMMENTS["tools_process"][:1]
    elif dept == "Sales & Marketing" and scores["q_clarity"] <= 3:
        pool = IMPROVE_COMMENTS["role_clarity"] + IMPROVE_COMMENTS["workload_burnout"][:1]
    elif scores["q_workload"] <= 2:
        pool = IMPROVE_COMMENTS["workload_burnout"]
    elif scores["q_growth"] <= 2:
        pool = IMPROVE_COMMENTS["career_growth"]
    else:
        pool = IMPROVE_COMMENTS["tools_process"] + IMPROVE_COMMENTS["minor_general"]

    return str(rng.choice(pool))


def generate_pulse_dataset(seed: int = SEED) -> pd.DataFrame:
    """Generate the 140-row synthetic employee pulse survey DataFrame."""
    rng = np.random.default_rng(seed)
    rows = []
    sarcastic_queue = list(IMPROVE_COMMENTS["sarcastic_burnout"])
    respondent_idx = 1

    for dept, cfg in DEPARTMENT_PROFILES.items():
        n_dept = cfg["n"]

        # Explicit work_mode split for People & Operations to ensure exactly 3 Remote
        # employees (demonstrates complementary subtraction protection when filtering)
        if dept == "People & Operations":
            dept_work_modes = (
                ["Remote"] * 3 + ["Hybrid"] * 10 + ["On-site"] * 5
            )
            rng.shuffle(dept_work_modes)
        else:
            dept_work_modes = list(
                rng.choice(WORK_MODES, size=n_dept, p=cfg["work_mode_probs"])
            )

        dept_tenures = list(
            rng.choice(TENURE_BANDS, size=n_dept, p=cfg["tenure_probs"])
        )

        for i in range(n_dept):
            # Shared individual latent disposition + construct-level correlations
            person_sentiment = rng.normal(0.0, 0.42)
            burnout_factor = rng.normal(0.0, 0.35)

            raw_scores = {}
            for item, base_mean in cfg["means"].items():
                noise = rng.normal(0.0, 0.65)
                if item in ("q_workload", "q_disconnect"):
                    val = base_mean + 0.45 * person_sentiment + burnout_factor + noise
                else:
                    val = base_mean + 0.60 * person_sentiment + noise
                raw_scores[item] = float(np.clip(val, 1.0, 5.0))

            # Construct q_intent_stay from weighted predictors + noise so driver analysis works
            weighted_stay = sum(
                raw_scores[col] * weight
                for col, weight in cfg["stay_weights"].items()
            )
            raw_scores["q_intent_stay"] = weighted_stay + rng.normal(0.0, 0.50)

            likert_scores = {
                col: clamp_likert(raw_scores[col]) for col in LIKERT_COLS
            }

            comment_pos = pick_positive_comment(dept, likert_scores, rng)
            comment_imp = pick_improve_comment(
                dept, likert_scores, rng, sarcastic_queue
            )

            rows.append(
                {
                    "response_id": f"RESP-{respondent_idx:03d}",
                    "survey_cycle": SURVEY_CYCLE,
                    "department": dept,
                    "tenure_band": dept_tenures[i],
                    "work_mode": dept_work_modes[i],
                    **likert_scores,
                    "comment_positive": comment_pos,
                    "comment_improve": comment_imp,
                }
            )
            respondent_idx += 1

    df = pd.DataFrame(rows)

    # Shuffle row order so departments are mixed naturally like a real CSV export
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["response_id"] = [f"RESP-{i:03d}" for i in range(1, len(df) + 1)]
    return df


def print_verification_summary(df: pd.DataFrame) -> None:
    """Print quick sanity checks verifying counts, stories, and retention correlations."""
    print(f"Saved {len(df)} rows to {OUTPUT_FILE.resolve()}\n")

    print("Department Counts:")
    print(df["department"].value_counts().to_string())

    print("\nPeople & Operations Work Modes (3 Remote tests subtraction guard):")
    po_modes = df.loc[df["department"] == "People & Operations", "work_mode"]
    print(po_modes.value_counts().to_string())

    print("\nMean Likert Scores by Department:")
    summary = (
        df.groupby("department")[["q_workload", "q_disconnect", "q_speak_up", "q_growth", "q_belonging", "q_intent_stay"]]
        .mean()
        .round(2)
    )
    print(summary.to_string())

    print("\nCompany-Wide Spearman Correlations with q_intent_stay:")
    predictors = [c for c in LIKERT_COLS if c != "q_intent_stay"]
    corrs = (
        df[predictors]
        .corrwith(df["q_intent_stay"], method="spearman")
        .sort_values(ascending=False)
        .round(2)
    )
    print(corrs.to_string())


if __name__ == "__main__":
    survey_df = generate_pulse_dataset(seed=SEED)
    survey_df.to_csv(OUTPUT_FILE, index=False)
    print_verification_summary(survey_df)