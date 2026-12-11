"""
Evidence-Based Pulse Survey Schema (v2.0)
-----------------------------------------
Single source of truth for the 14-construct, 35-item psychometric architecture
grounded in Job Demands-Resources (JD-R) Theory, Self-Determination Theory (SDT),
Fairness Heuristic Theory, and voluntary turnover meta-analyses.

Architecture:
- Core Vital Signs Anchor (9 items + 2 open-text prompts): Administered every cycle
- 4 Rotating Diagnostic Modules (6-8 items each): Paired with Core for 15-17 item
  quarterly pulses, or administered together as a 35-item annual baseline.
"""

from __future__ import annotations

from typing import Any

# Scale definitions (never mix raw 1-5 and 1-6 means on the same chart axis)
SCALES: dict[str, dict[str, Any]] = {
    "freq_5": {
        "name": "5-Point Frequency",
        "min": 1,
        "max": 5,
        "anchors": {1: "Never", 2: "Rarely", 3: "Sometimes", 4: "Often", 5: "Always"},
        "high_values": (4, 5),      # Favorable for resources; Elevated Risk for stressors
        "mid_values": (3,),
        "low_values": (1, 2),
    },
    "agree_6": {
        "name": "6-Point Agreement",
        "min": 1,
        "max": 6,
        "anchors": {
            1: "Strongly Disagree",
            2: "Disagree",
            3: "Slightly Disagree",
            4: "Slightly Agree",
            5: "Agree",
            6: "Strongly Agree",
        },
        "high_values": (5, 6),      # Favorable for resources; Elevated Strain for stressors
        "mid_values": (3, 4),
        "low_values": (1, 2),
    },
}

DEMOGRAPHIC_COLUMNS = [
    "response_id",
    "survey_cycle",
    "department",
    "tenure_band",
    "work_mode",
]

QUALITATIVE_PROMPTS: dict[str, dict[str, str]] = {
    "CORE_QUAL_1": {
        "label": "What's Working Well",
        "prompt": "What practice, routine, or support is working best for your team right now?",
    },
    "CORE_QUAL_2": {
        "label": "Highest-Impact Blocker",
        "prompt": "What is the single highest-impact blocker or change leadership should address before the next cycle?",
    },
}

# Construct-level metadata (14 constructs)
CONSTRUCTS: dict[str, dict[str, Any]] = {
    "work_engagement": {
        "name": "Work Engagement (UWES-3)",
        "short_name": "Work Engagement",
        "module": "Core",
        "scale_type": "freq_5",
        "polarity": "resource",   # Higher = better
        "role": "core_predictor",
        "citation": "Schaufeli et al. (2019); Bakker et al. (2023)",
        "coaching_question": (
            "Which parts of our day-to-day work feel most energizing right now, "
            "and what drains momentum before we can get into flow?"
        ),
    },
    "burnout_risk": {
        "name": "Burnout Risk (BAT-4)",
        "short_name": "Burnout Risk",
        "module": "Core",
        "scale_type": "freq_5",
        "polarity": "stressor",   # Higher = elevated risk
        "role": "core_predictor",
        "citation": "Hadzibajramovic et al. (2024); Bakker et al. (2023)",
        "coaching_question": (
            "Where are energy drains and cognitive overload hitting hardest this month, "
            "and what one demand can we pause or redistribute immediately?"
        ),
    },
    "retention_attachment": {
        "name": "Retention & Affective Attachment",
        "short_name": "Retention & Attachment",
        "module": "Core",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "criterion",      # Outcome predicted by RWA / Spearman drivers
        "citation": "Rubenstein et al. (2015, 2018); Weng & McElroy (2012)",
        "coaching_question": (
            "What single change over the next 90 days would most strengthen your "
            "long-term excitement about growing your career here?"
        ),
    },
    "workload_scope": {
        "name": "Quantitative Workload & Scope Control",
        "short_name": "Workload & Scope Control",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Bakker et al. (2023) JD-R Workload Model",
        "coaching_question": (
            "When new requests arrive mid-cycle, what explicit trade-off rule should "
            "we use so existing priorities get deprioritized?"
        ),
    },
    "role_stressors": {
        "name": "Role Ambiguity & Role Conflict",
        "short_name": "Role Stressors",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Bowling et al. (2017)",
        "coaching_question": (
            "Which competing stakeholder requests or unclear quarterly expectations "
            "need an explicit owner and decision rule this week?"
        ),
    },
    "operational_constraints": {
        "name": "Operational & Tooling Constraints",
        "short_name": "Operational Constraints",
        "module": "Module 1",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Pindek & Spector (2016a)",
        "coaching_question": (
            "Which single broken tool handoff, approval step, or doc gap wastes the "
            "most team hours every week?"
        ),
    },
    "workplace_telepressure": {
        "name": "Workplace Telepressure",
        "short_name": "Workplace Telepressure",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "stressor",
        "role": "module_predictor",
        "citation": "Barber & Santuzzi (2015)",
        "coaching_question": (
            "What explicit response-time expectations should we agree on for Slack, "
            "email, and after-hours pings so urgency is clear?"
        ),
    },
    "psychological_detachment": {
        "name": "Psychological Detachment & Focus",
        "short_name": "Psych. Detachment",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Sonnentag & Fritz (2007); Wendsche & Lohmann-Haislah (2017)",
        "coaching_question": (
            "Which recurring meetings can we convert to async updates to protect "
            "uninterrupted focus blocks and off-hours recovery?"
        ),
    },
    "org_support_autonomy": {
        "name": "Perceived Org. Support & Autonomy",
        "short_name": "Org. Support & Autonomy",
        "module": "Module 2",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Kurtessis et al. (2017); Gajendran et al. (2024); Van den Broeck et al. (2016)",
        "coaching_question": (
            "How can we better support flexible deep-work schedules while keeping "
            "remote and hybrid teammates visibly connected?"
        ),
    },
    "supervisor_feedback": {
        "name": "Supervisor Feedback Environment",
        "short_name": "Manager Feedback",
        "module": "Module 3",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Steelman et al. (2004); Katz et al. (2021); Bakker (2014)",
        "coaching_question": (
            "How can our 1-on-1s and informal check-ins be more useful for removing "
            "blockers and giving actionable coaching?"
        ),
    },
    "career_growth": {
        "name": "Organizational Career Growth",
        "short_name": "Career Growth",
        "module": "Module 3",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Weng & McElroy (2012); Bakker (2014)",
        "coaching_question": (
            "What concrete skill, stretch project, or promotion-criteria clarity would "
            "most move your career goals forward this quarter?"
        ),
    },
    "psychological_safety": {
        "name": "Psychological Safety",
        "short_name": "Psychological Safety",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Edmondson & Bransby (2023); Frazier et al. (2017)",
        "coaching_question": (
            "Where do people still hesitate to surface risks or mistakes early, and "
            "what team norm would make candid feedback safer?"
        ),
    },
    "work_group_inclusion": {
        "name": "Work Group Inclusion",
        "short_name": "Work Group Inclusion",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Chung et al. (2020); Shore et al. (2011)",
        "coaching_question": (
            "How can we make sure dissenting viewpoints and quieter voices are actively "
            "invited before team decisions lock in?"
        ),
    },
    "perceived_justice": {
        "name": "Perceived Overall Justice (POJ)",
        "short_name": "Perceived Justice",
        "module": "Module 4",
        "scale_type": "agree_6",
        "polarity": "resource",
        "role": "module_predictor",
        "citation": "Ambrose & Schminke (2009)",
        "coaching_question": (
            "Which decisions around promotions, territories, or project assignments "
            "would benefit most from clearer upfront criteria?"
        ),
    },
}

# All 35 quantitative items (uniform polarity within every construct)
SURVEY_ITEMS: list[dict[str, str]] = [
    # --- Core Vital Signs Anchor (9 items) ---
    {
        "code": "CORE_ENG_1",
        "construct_id": "work_engagement",
        "subfacet": "Vigor",
        "text": "At my work, I feel bursting with energy.",
        "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]",
    },
    {
        "code": "CORE_ENG_2",
        "construct_id": "work_engagement",
        "subfacet": "Dedication",
        "text": "I am enthusiastic about my job.",
        "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]",
    },
    {
        "code": "CORE_ENG_3",
        "construct_id": "work_engagement",
        "subfacet": "Absorption",
        "text": "I am immersed in my work.",
        "provenance": "Schaufeli et al. (2019) UWES-3 [Published Verbatim]",
    },
    {
        "code": "CORE_BAT_1",
        "construct_id": "burnout_risk",
        "subfacet": "Exhaustion",
        "text": "At work, I feel physically and mentally exhausted.",
        "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]",
    },
    {
        "code": "CORE_BAT_2",
        "construct_id": "burnout_risk",
        "subfacet": "Mental Distance",
        "text": "I feel mentally distant or indifferent toward my work tasks.",
        "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]",
    },
    {
        "code": "CORE_BAT_3",
        "construct_id": "burnout_risk",
        "subfacet": "Cognitive Impairment",
        "text": "At work, I struggle to stay focused and think clearly.",
        "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]",
    },
    {
        "code": "CORE_BAT_4",
        "construct_id": "burnout_risk",
        "subfacet": "Emotional Impairment",
        "text": "At work, I find it difficult to control my emotional reactions.",
        "provenance": "Hadzibajramovic et al. (2024) BAT-4 [Construct-Aligned Adaptation]",
    },
    {
        "code": "CORE_RET_1",
        "construct_id": "retention_attachment",
        "subfacet": "Retention Intent",
        "text": "I plan to continue building my career with this organization for the foreseeable future.",
        "provenance": "Reframed from Weng & McElroy (2012) [Construct-Aligned Adaptation]",
    },
    {
        "code": "CORE_RET_2",
        "construct_id": "retention_attachment",
        "subfacet": "Affective Attachment",
        "text": "I feel a strong sense of pride and personal attachment to working at this organization.",
        "provenance": "Weng & McElroy (2012); Rubenstein et al. (2015) [Construct-Aligned Adaptation]",
    },
    # --- Module 1: Demands & Operational Friction (6 items) ---
    {
        "code": "M1_WLD_1",
        "construct_id": "workload_scope",
        "subfacet": "Quantitative Workload",
        "text": "My current workload can be completed sustainably within normal working hours.",
        "provenance": "Bakker et al. (2023) JD-R [Construct-Aligned Adaptation]",
    },
    {
        "code": "M1_WLD_2",
        "construct_id": "workload_scope",
        "subfacet": "Scope & Focus Control",
        "text": "When new priorities are added mid-cycle, existing work is appropriately deprioritized.",
        "provenance": "JD-R Scope-Creep Diagnostic [Construct-Aligned Adaptation]",
    },
    {
        "code": "M1_ROL_1",
        "construct_id": "role_stressors",
        "subfacet": "Role Ambiguity",
        "text": "I am not sure what is expected of me at work.",
        "provenance": "Bowling et al. (2017) [Published Verbatim]",
    },
    {
        "code": "M1_ROL_2",
        "construct_id": "role_stressors",
        "subfacet": "Role Conflict",
        "text": "I have to deal with competing demands at work.",
        "provenance": "Bowling et al. (2017) [Published Verbatim]",
    },
    {
        "code": "M1_CON_1",
        "construct_id": "operational_constraints",
        "subfacet": "Tooling Constraints",
        "text": "Unreliable tools, system sync errors, or manual double-entry slow down my daily work.",
        "provenance": "Pindek & Spector (2016a) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M1_CON_2",
        "construct_id": "operational_constraints",
        "subfacet": "Process Constraints",
        "text": "Slow approval workflows or outdated documentation delay my ability to get work done.",
        "provenance": "Pindek & Spector (2016a) [Construct-Aligned Adaptation]",
    },
    # --- Module 2: Digital Boundaries, Recovery & Hybrid Support (6 items) ---
    {
        "code": "M2_TEL_1",
        "construct_id": "workplace_telepressure",
        "subfacet": "Message Preoccupation",
        "text": "I can't stop thinking about a message until I've responded.",
        "provenance": "Barber & Santuzzi (2015) [Published Verbatim]",
    },
    {
        "code": "M2_TEL_2",
        "construct_id": "workplace_telepressure",
        "subfacet": "Response Urgency",
        "text": "I feel a strong urge to respond immediately to work messages, even outside normal hours.",
        "provenance": "Barber & Santuzzi (2015) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M2_DET_1",
        "construct_id": "psychological_detachment",
        "subfacet": "Off-Hours Switch-Off",
        "text": "During non-work hours and weekends, I am able to mentally switch off from work.",
        "provenance": "Sonnentag & Fritz (2007) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M2_DET_2",
        "construct_id": "psychological_detachment",
        "subfacet": "Workday Focus Protection",
        "text": "I get sufficient uninterrupted focus time during the workday to avoid late-evening catch-up.",
        "provenance": "Recovery & Focus Protection [Construct-Aligned Adaptation]",
    },
    {
        "code": "M2_POS_1",
        "construct_id": "org_support_autonomy",
        "subfacet": "Perceived Org. Support",
        "text": "This organization genuinely cares about my well-being and protects sustainable work boundaries.",
        "provenance": "Kurtessis et al. (2017) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M2_AUT_1",
        "construct_id": "org_support_autonomy",
        "subfacet": "Work & Schedule Autonomy",
        "text": "I have the autonomy to structure my schedule around deep focus work and personal commitments.",
        "provenance": "Van den Broeck et al. (2016); Gajendran et al. (2024) [Construct-Aligned Adaptation]",
    },
    # --- Module 3: Leadership Feedback & Career Architecture (6 items) ---
    {
        "code": "M3_FBK_1",
        "construct_id": "supervisor_feedback",
        "subfacet": "Feedback Quality",
        "text": "My manager provides specific, actionable feedback that helps me improve my work.",
        "provenance": "Steelman et al. (2004); Katz et al. (2021) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M3_FBK_2",
        "construct_id": "supervisor_feedback",
        "subfacet": "Blocker Removal",
        "text": "My supervisor uses his/her influence to help me solve problems at work.",
        "provenance": "Bakker (2014) JD-RQ [Published Verbatim]",
    },
    {
        "code": "M3_FBK_3",
        "construct_id": "supervisor_feedback",
        "subfacet": "Informal Coaching & Recognition",
        "text": "My manager is consistently available for informal coaching and recognizes good work.",
        "provenance": "Katz et al. (2021) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M3_GRW_1",
        "construct_id": "career_growth",
        "subfacet": "Career Goal Progress",
        "text": "My present job moves me closer to my career goals.",
        "provenance": "Weng & McElroy (2012) [Published Verbatim]",
    },
    {
        "code": "M3_GRW_2",
        "construct_id": "career_growth",
        "subfacet": "Professional Ability Development",
        "text": "In my work, I have the opportunity to develop my strong points.",
        "provenance": "Bakker (2014) JD-RQ; Weng & McElroy (2012) [Published Verbatim]",
    },
    {
        "code": "M3_GRW_3",
        "construct_id": "career_growth",
        "subfacet": "Promotion & Mobility Clarity",
        "text": "Criteria for promotions, stretch projects, and internal role mobility are transparent and achievable.",
        "provenance": "Weng & McElroy (2012) Org. Rewards [Construct-Aligned Adaptation]",
    },
    # --- Module 4: Psychological Safety, Inclusion & Justice (8 items) ---
    {
        "code": "M4_PSY_1",
        "construct_id": "psychological_safety",
        "subfacet": "Safe Risk-Voicing",
        "text": "Members of my team can challenge assumptions and bring up tough issues without fear of blame.",
        "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M4_PSY_2",
        "construct_id": "psychological_safety",
        "subfacet": "Error Learning",
        "text": "On this team, mistakes and uncertainty are treated as opportunities to learn rather than held against us.",
        "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M4_PSY_3",
        "construct_id": "psychological_safety",
        "subfacet": "Leader Openness",
        "text": "Leaders on my team actively invite differing viewpoints and listen with openness.",
        "provenance": "Edmondson & Bransby (2023) [Construct-Aligned Adaptation]",
    },
    {
        "code": "M4_INC_1",
        "construct_id": "work_group_inclusion",
        "subfacet": "Belongingness",
        "text": "I am treated as a valued member of my work group.",
        "provenance": "Chung et al. (2020) [Published Verbatim]",
    },
    {
        "code": "M4_INC_2",
        "construct_id": "work_group_inclusion",
        "subfacet": "Uniqueness",
        "text": "I can share a perspective on work issues that is different from my group members.",
        "provenance": "Chung et al. (2020) [Published Verbatim]",
    },
    {
        "code": "M4_JUS_1",
        "construct_id": "perceived_justice",
        "subfacet": "Overall Treatment Fairness",
        "text": "Overall, I'm treated fairly by my organization.",
        "provenance": "Ambrose & Schminke (2009) [Published Verbatim]",
    },
    {
        "code": "M4_JUS_2",
        "construct_id": "perceived_justice",
        "subfacet": "Organizational Fairness Trust",
        "text": "In general, I can count on this organization to be fair.",
        "provenance": "Ambrose & Schminke (2009) [Published Verbatim]",
    },
    {
        "code": "M4_JUS_3",
        "construct_id": "perceived_justice",
        "subfacet": "Day-to-Day Fair Treatment",
        "text": "In general, the treatment I receive around here is fair.",
        "provenance": "Ambrose & Schminke (2009) [Published Verbatim]",
    },
]

# View presets for the Core + Rotating deployment architecture
CYCLE_PRESETS: dict[str, dict[str, Any]] = {
    "Annual Full Baseline (35 items)": {
        "modules": ["Core", "Module 1", "Module 2", "Module 3", "Module 4"],
        "description": "All 14 constructs (35 items) administered once per year as an organizational baseline.",
    },
    "Cycle 1: Core + Demands & Friction (15 items)": {
        "modules": ["Core", "Module 1"],
        "description": "9 Core Vital Signs + 6 items on Workload/Scope, Role Stressors, and Operational Constraints.",
    },
    "Cycle 2: Core + Recovery & Hybrid Support (15 items)": {
        "modules": ["Core", "Module 2"],
        "description": "9 Core Vital Signs + 6 items on Telepressure, Detachment, Org. Support, and Autonomy.",
    },
    "Cycle 3: Core + Leadership & Growth (15 items)": {
        "modules": ["Core", "Module 3"],
        "description": "9 Core Vital Signs + 6 items on Supervisor Feedback Environment and Career Growth.",
    },
    "Cycle 4: Core + Safety, Inclusion & Justice (17 items)": {
        "modules": ["Core", "Module 4"],
        "description": "9 Core Vital Signs + 8 items on Psychological Safety, Work Group Inclusion, and Perceived Justice.",
    },
}

# Convenience lookups
ITEM_BY_CODE: dict[str, dict[str, str]] = {item["code"]: item for item in SURVEY_ITEMS}
ALL_ITEM_CODES: list[str] = [item["code"] for item in SURVEY_ITEMS]


def get_construct_items(construct_id: str) -> list[str]:
    """Return ordered item codes belonging to a construct."""
    return [item["code"] for item in SURVEY_ITEMS if item["construct_id"] == construct_id]


def get_constructs_for_modules(modules: list[str]) -> list[str]:
    """Return construct IDs belonging to any of the requested modules."""
    return [cid for cid, meta in CONSTRUCTS.items() if meta["module"] in modules]


def get_items_for_modules(modules: list[str]) -> list[str]:
    """Return ordered item codes belonging to any of the requested modules."""
    valid_constructs = set(get_constructs_for_modules(modules))
    return [item["code"] for item in SURVEY_ITEMS if item["construct_id"] in valid_constructs]


def get_item_scale(item_code: str) -> dict[str, Any]:
    """Return scale metadata (min, max, anchors, cutoffs) for a given item."""
    cid = ITEM_BY_CODE[item_code]["construct_id"]
    return SCALES[CONSTRUCTS[cid]["scale_type"]]