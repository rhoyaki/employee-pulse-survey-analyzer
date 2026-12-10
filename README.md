# Employee Pulse Survey & Theme Analyzer

**A privacy-first People Analytics dashboard that turns raw employee pulse surveys into actionable, 1-page Manager Action Briefs.**

**Live Interactive Demo:** `[https://employee-pulse-survey-analyzer-pxvc3457yfcd7bmccwr4jm.streamlit.app/]`

---

## Why I Built This

HR and People Operations teams regularly run employee pulse surveys, only to spend hours manually reading open-ended comments—or worse, sharing team-level reports that accidentally compromise employee anonymity.

I built this project to bridge human-centered measurement with practical automation:

- **Psychology & Measurement Rigor:** Grounded in Industrial/Organizational (I/O) psychology constructs (burnout, psychological safety, role clarity, belonging, and retention), paired with strict anonymity governance and honest methodological caveats.
- **Practical Computation:** Uses transparent, auditable Python analytics (`pandas`, `scipy`, `vaderSentiment`, `plotly`, and `streamlit`)

---

## Key Features

### 1. Built-In HR Privacy & Anonymity Safeguards

Before any chart, metric, or comment is displayed, the app runs a tiered confidentiality check on the active cohort:

- **Minimum Score Threshold (`n ≥ 5`):** Suppresses all quantitative scores for small teams.
- **Higher Qualitative Threshold (`n ≥ 8`):** Locks open-text comments and theme summaries for smaller cohorts, since writing style and specific work details identify individuals faster than numeric scores.
- **Complementary Subtraction Protection:** Automatically blocks a filtered view if excluding a small subgroup (1–4 employees) from a larger department would allow someone to back-calculate that excluded group's average.

### 2. HR-Standard Analytics & Key Driver Matrix

- **Favorability Scoring:** Reports **% Favorable (4–5)**, **% Neutral (3)**, and **% Unfavorable (1–2)** rather than relying only on averages that hide polarization.
- **Action Priority Matrix:** Uses Spearman rank correlations against _Intent to Stay_ to separate high-impact retention drivers from lower-priority friction.

### 3. Transparent Theme Tagging & Human-in-the-Loop NLP

- Maps open-text responses to HR themes (_Workload & Burnout_, _Career Growth_, _Manager Support_, _Psychological Safety & Culture_, _Role Clarity_, _Tools & Process_) using an auditable keyword taxonomy.
- Scores sentiment with **VADER** while automatically flagging **score-sentiment mismatches** (such as workplace sarcasm) for human review—demonstrating why automated NLP should guide, not replace, HR judgment.

### 4. One-Click 1-Page Manager Action Brief

- Dynamically generates a concise, non-technical **Manager Action Brief** tailored to the selected department, complete with top retention drivers, theme summaries, and a coaching question mapped to the team's lowest-scoring high-impact area.
- Exportable as **Markdown (`.md`)** or a **print-ready HTML sheet (`.html`)** to save directly as a PDF.

---

## Try These 4 Scenarios in the Live Demo

The built-in dataset (`pulse_survey_data.csv`) contains **140 synthetic employee responses** with planted organizational patterns so you can test every feature in under 60 seconds:

1. **Test the Anonymity Lock (`n < 5`):** Filter **Department → `Legal & Compliance`** (`n = 4`). All charts and exports lock automatically.
2. **Test Complementary Subtraction Protection:** Filter **Department → `People & Operations`** (`n = 18`) and **Work Mode → `Hybrid` + `On-site`** (`n = 15`). Because this leaves exactly 3 `Remote` employees excluded, the subtraction guard locks the view.
3. **Test the Scores-Only Tier (`5 ≤ n < 8`):** Filter **Department → `People & Operations`** and **Tenure Band → `2+ yr`** (`n = 7`). Quantitative scores display, while open-text themes remain protected.
4. **Explore Real Retention Drivers & Sarcasm Detection:** Filter **Department → `Product & Engineering`** (`n = 48`). View the **Action Priority Matrix** to see burnout drivers surface, then open **Tab 3 → Human Review Alert** to see sarcastic workload comments flagged where VADER misread negative experiences as Positive.

---

## Limitations

- **Correlation ≠ Causation:** Single-cycle pulse correlations highlight areas for team dialogue rather than proving causal impact.
- **Synthetic Data Only:** All 140 records are programmatically generated via `generate_data.py` with a fixed random seed—no real employee data is used or stored.

---

## Project Structure

```text
pulse-survey-analyzer/
├── app.py                  # Streamlit dashboard UI, Plotly charts, and Brief export
├── analyzer.py             # Privacy gates, favorability, Spearman drivers, VADER + themes
├── generate_data.py        # Reproducible synthetic dataset generator (140 rows)
├── pulse_survey_data.csv   # Pre-generated demo dataset
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
