# Employee Pulse Survey & Theme Analyzer

**A privacy-first People Analytics dashboard that turns raw employee pulse surveys into actionable, 1-page Manager Action Briefs.**

**Live Interactive Demo:** `[https://employee-pulse-survey-analyzer-pxvc3457yfcd7bmccwr4jm.streamlit.app/]`

---

## Why I Built This

HR and People Operations teams regularly run employee pulse surveys, only to spend hours manually reading open-ended comments—or worse, sharing team-level reports that accidentally compromise employee anonymity.

I built this project to bridge human-centered measurement with practical automation:

- **Psychology & Measurement Rigor:** Grounded in Industrial/Organizational (I/O) psychology constructs (burnout, work engagement, psychological safety, role stressors, operational constraints, inclusion, organizational justice, and retention), paired with strict anonymity governance and honest methodological caveats.
- **Practical Computation:** Uses transparent, auditable Python analytics (`pandas`, `scipy`, `vaderSentiment`, `plotly`, and `streamlit`).

---

## Key Features

### 1. Built-In HR Privacy & Anonymity Safeguards

Before any chart, metric, or comment is displayed, the app runs a tiered confidentiality check on the active cohort:

- **Minimum Score Threshold (`n ≥ 5`):** Suppresses all quantitative scores for small teams.
- **Higher Qualitative Threshold (`n ≥ 8`, v1.0):** Locks open-text comments and theme summaries for smaller cohorts, since writing style and specific work details identify individuals faster than numeric scores.
- **Complementary Subtraction Protection:** Automatically blocks a filtered view if excluding a small subgroup (1–4 employees) from a larger department would allow someone to back-calculate that excluded group's average.

### 2. HR-Standard Analytics & Key Driver Matrix

- **Favorability Scoring:** Reports **% Favorable**, **% Neutral/Moderate**, and **% Unfavorable/Elevated Strain** rather than relying only on averages that hide polarization.
- **Action Priority & Driver Modeling:** Uses Spearman rank correlations and Johnson's Relative Weight Analysis (RWA) against _Retention & Attachment_ to separate high-impact retention drivers from lower-priority friction, while auditing for Simpson's Paradox aggregation reversals across departments.

### 3. Transparent Theme Tagging & Human-in-the-Loop NLP

- Maps open-text responses to HR themes (_Workload & Burnout_, _Telepressure & Boundaries_, _Career Growth_, _Manager Support_, _Psychological Safety & Culture_, _Role Ambiguity & Conflict_, _Operational & Tooling Friction_, _Fairness & Transparency_) using an auditable keyword taxonomy.
- Scores sentiment with **VADER** while automatically flagging **score-sentiment mismatches** (such as workplace sarcasm) for human review—demonstrating why automated NLP should guide, not replace, HR judgment.

### 4. One-Click Manager Action Brief & Coaching Prompts

- Dynamically generates concise, non-technical **Manager Action Briefs** and prioritized coaching prompts tailored to the selected cohort, pairing each team's highest-priority deficit with an evidence-based discussion question.
- Exportable as **Markdown (`.md`)** or a **print-ready HTML sheet (`.html`)** to save directly as a PDF.

---

## Research Methodology & Psychometric Architecture (v2.0)

To move beyond informal check-in items toward a scientifically defensible organizational diagnostic, the v2.0 survey architecture was developed through a two-stage process: (1) an empirical psychometric and qualitative audit of the v1.0 baseline instrument ($N = 140$), followed by (2) a systematic synthesis of peer-reviewed Industrial/Organizational (I/O) psychology literature grounded in **Job Demands–Resources (JD-R) Theory** (Bakker et al., 2023), **Self-Determination Theory (SDT)** (Van den Broeck et al., 2016), **Fairness Heuristic Theory** (Ambrose & Schminke, 2009), and **meta-analytic voluntary turnover models** (Rubenstein et al., 2015, 2018).

### 1. Empirical Diagnostic Audit of the Baseline Instrument (v1.0)

Prior to redesigning the instrument, ordinary least squares (OLS) regression, variance inflation factor (VIF) diagnostics, and Johnson's Relative Weight Analysis (RWA; Tonidandel & LeBreton, 2015) were executed on the v1.0 Q4 2026 dataset (`pulse_survey_data.csv`, $N = 140$, eight single-item 1–5 indicators) with `q_intent_stay` as the criterion variable. Despite low predictor multicollinearity ($\text{VIF} = 1.09\text{–}1.56$), the seven predictors accounted for only **$R^2 = 0.295$ (29.5%)** of the variance in retention intent (`q_growth` = 31.1% of $R^2$, $\beta = 0.382$; `q_mgr_feedback` = 25.2%, $r = 0.314$; `q_disconnect` = 20.6%; `q_workload` = 19.9%; `q_belonging` = 2.4%; `q_speak_up` = 0.7%; `q_clarity` = 0.1%), leaving **70.5% of retention-intent variance unmeasured**.

Triangulating row-level quantitative profiles with open-ended text responses identified three structural limitations that directly shaped the v2.0 specification:

1. **Construct Deficiency:** The baseline survey omitted direct indicators for core motivational and health-impairment states (work engagement and burnout syndrome), operational tooling constraints, workplace telepressure, perceived organizational justice, and remote/hybrid autonomy support—constructs with well-established meta-analytic links to strain, commitment, and voluntary turnover.
2. **Aggregation Paradoxes (Simpson's Paradox):** Company-wide averages and pooled correlations concealed opposing departmental dynamics. Most notably, `q_clarity` yielded a near-zero global correlation with retention intent ($r = 0.003$, $p = 0.973$, RWA = 0.1%) because severe role conflict in Sales & Marketing ($M = 2.68$) was offset by task clarity in Product & Engineering. Similarly, Customer Support exhibited high belonging ($M = 4.24$) alongside acute career stagnation (`q_growth` $M = 1.90$), whereas Product & Engineering paired strong growth ($M = 3.90$) with severe workload and disconnection strain (`q_workload` $M = 2.33$; `q_disconnect` $M = 1.98$).
3. **Unmeasured Operational & Fairness Friction:** Across 132 non-empty improvement comments, 25 responses (18.9%) cited structural infrastructure bottlenecks—broken ticketing-to-CRM synchronization, multi-step approval delays, and outdated documentation—without any corresponding quantitative item. Additional comments raised distributive and procedural fairness concerns regarding territory reallocations and opaque promotion criteria.

### 2. Core + Rotating Modular Architecture

Expanding from 8 single items to a **14-construct, 35-item** battery resolves construct deficiency, but administering 35 items every pulse cycle introduces respondent fatigue and depresses response rates. The v2.0 instrument therefore adopts a **Core + Rotating Module** design:

- **Core Vital Signs Anchor (9 quantitative items + 2 optional qualitative prompts):** Administered every cycle to maintain longitudinal continuity across Work Engagement, Burnout Risk, and Retention & Affective Attachment.
- **Four Rotating Diagnostic Modules (6–8 items each):** Paired individually with the Core Anchor on a quarterly cadence, holding routine administrations to **15–17 quantitative items** (under five minutes to complete) while administering the complete 35-item battery once annually as an organizational baseline.

### 3. Construct Inclusion Rationale

Each construct in the 14-construct taxonomy was selected to address either a documented theoretical pathway in the JD-R/turnover literature or an empirically observed blind spot in the v1.0 audit.

| Tier / Module | Construct | Items | Scale & Polarity | Primary Theoretical & Validation Basis | Rationale for Inclusion |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Core Anchor** | Work Engagement (`UWES-3`) | 3 | 1–5 Freq. (Resource) | Schaufeli et al. (2019); Bakker et al. (2023) | Captures the JD-R motivational pathway (vigor, dedication, absorption; $\alpha = 0.77\text{–}0.85$) omitted in v1.0. |
| **Core Anchor** | Burnout Risk (`BAT-4`) | 4 | 1–5 Freq. (Stressor) | Hadžibajramović et al. (2024); Bakker et al. (2023) | Group-level screening of JD-R's health-impairment pathway across exhaustion, mental distance, cognitive impairment, and emotional impairment (explicitly non-clinical). |
| **Core Anchor** | Retention & Affective Attachment | 2 | 1–6 Agree (Resource) | Rubenstein et al. (2015, 2018); Weng & McElroy (2012) | Upgrades single-item `q_intent_stay` by pairing proximal stay intent ($\rho = 0.56$ with turnover) with affective organizational attachment ($\rho = -0.27$). |
| **Module 1: Demands & Friction** | Quantitative Workload & Scope Control | 2 | 1–6 Agree (Resource) | Bakker et al. (2023) | Addresses v1.0's 4th-largest driver (19.9% RWA) by separating sustainable workload pace from mid-cycle scope creep and deprioritization discipline. |
| **Module 1: Demands & Friction** | Role Ambiguity & Role Conflict | 2 | 1–6 Agree (Stressor) | Bowling et al. (2017) | Resolves v1.0's null `q_clarity` signal by separating unclear expectations from incompatible stakeholder demands (distinct stressors, $r = 0.47$). |
| **Module 1: Demands & Friction** | Operational & Tooling Constraints | 2 | 1–6 Agree (Stressor) | Pindek & Spector (2016a) | Quantifies tooling, sync, approval, and documentation friction representing 18.9% of v1.0 comments; meta-analytically linked to role conflict ($r = 0.51$) and overload ($r = 0.39$). |
| **Module 2: Recovery & Hybrid** | Workplace Telepressure | 2 | 1–6 Agree (Stressor) | Barber & Santuzzi (2015) | Measures cognitive preoccupation and urge to respond immediately to asynchronous messages ($\alpha = 0.87\text{–}0.92$), capturing hyper-responsiveness masked as engagement. |
| **Module 2: Recovery & Hybrid** | Psychological Detachment & Focus | 2 | 1–6 Agree (Resource) | Sonnentag & Fritz (2007); Wendsche & Lohmann-Haislah (2017) | Captures off-hours mental switch-off and protected workday focus mediating telepressure's effect on exhaustion and sleep across 91 meta-analytic samples ($N > 38,000$). |
| **Module 2: Recovery & Hybrid** | Perceived Org. Support & Autonomy | 2 | 1–6 Agree (Resource) | Kurtessis et al. (2017); Gajendran et al. (2024); Van den Broeck et al. (2016) | Evaluates dual remote/hybrid pathways (85.7% distributed workforce): POS strongly predicts commitment ($\rho = 0.67$, 558 studies), while autonomy satisfies SDT needs and buffers isolation. |
| **Module 3: Leadership & Growth** | Supervisor Feedback Environment | 3 | 1–6 Agree (Resource) | Steelman et al. (2004); Bakker (2014); Katz et al. (2021) | Expands v1.0's strongest bivariate correlate ($r = 0.314$, 25.2% RWA) into actionable feedback quality, blocker removal, and informal coaching ($r_c = 0.81$ with LMX; $r_c = 0.74$ with supervisor trust). |
| **Module 3: Leadership & Growth** | Organizational Career Growth | 3 | 1–6 Agree (Resource) | Weng & McElroy (2012); Bakker (2014) | Decomposes v1.0's top RWA driver (31.1% RWA) into career goal progress ($\beta = -0.31$ on turnover intent), professional ability development ($\beta = -0.16$), and transparent promotion/mobility criteria. |
| **Module 4: Climate & Justice** | Psychological Safety | 3 | 1–6 Agree (Resource) | Frazier et al. (2017); Edmondson & Bransby (2023) | Mitigates v1.0's `q_speak_up` ceiling ($M = 3.86$) by distinguishing safe risk-voicing, non-punitive error learning, and leader openness to dissent. |
| **Module 4: Climate & Justice** | Work Group Inclusion | 2 | 1–6 Agree (Resource) | Shore et al. (2011); Chung et al. (2020) | Corrects v1.0's `q_belonging` ceiling ($M = 4.01$) via optimal distinctiveness theory, pairing *belongingness* with valued *uniqueness*. |
| **Module 4: Climate & Justice** | Perceived Overall Justice (`POJ`) | 3 | 1–6 Agree (Resource) | Ambrose & Schminke (2009) | Captures unmeasured fairness complaints (territory changes, promotion rubrics) using a 3-item personally focused short form that mediates distributive, procedural, and interactional justice onto attitudes and performance. |

### 4. Psychometric Measurement & Analytical Design Decisions

Four methodological rules govern item operationalization, scoring, and statistical reporting in `v2/`:

1. **Ultra-Short Multi-Item Scales Over Single Items:** Although validated single-item measures offer utility in constrained settings (Matthews et al., 2022), relying exclusively on single items precludes internal consistency estimation and collapses multidimensional constructs into ambiguous averages. Utilizing 2- to 4-item validated scales permits empirical reliability auditing on every survey cut—computing **Cronbach's $\alpha$** for constructs with $\ge 3$ items and the **Spearman–Brown prophecy coefficient** for 2-item constructs—alongside mean inter-item correlations.
2. **Scale Format Selection & Strict Axis Separation:** Attitudinal, climate, and stressor-perception constructs employ a **6-point agreement scale** (`1 = Strongly Disagree` to `6 = Strongly Agree`). Empirical testing across 2- to 11-point formats indicates that psychometric precision improves up to 6 response options ($\alpha = 0.83$ vs. $\alpha = 0.80$ for 4- and 5-point scales) with no reliability gains beyond 6 points, while removing the neutral midpoint reduces ambiguity between moderate standing and satisficing (Simms et al., 2019; Weijters et al., 2010; Chung et al., 2020). Conversely, **Work Engagement (UWES-3)** and **Burnout Risk (BAT-4)** retain their validated **5-point behavioral frequency scale** (`1 = Never` to `5 = Always`) to preserve international construct comparability. In the analytics engine and dashboard, raw 1–5 and 1–6 means are strictly isolated onto separate chart axes; cross-construct heatmaps and priority indices normalize values onto a polarity-adjusted **0–100 Favorability/Health Index** while preserving native-scale means in cell annotations.
3. **Elimination of Mixed Reverse-Coded Polarity:** Psychometric studies demonstrate that mixing positively and negatively worded items within a single scale attenuates internal consistency and induces spurious method factors (Netemeyer et al., 2003; Weijters et al., 2010; Dalal & Carter, 2014). Accordingly, all items within every construct share **100% uniform directionality**. To prevent respondent disorientation across resource versus demand scales (Bowling et al., 2017), the survey instrument physically separates positively valenced *Resource* blocks from negatively valenced *Demand/Stressor* blocks under explicit section headers.
4. **Multivariate Driver Decomposition & Cross-Modal Validation:** Because workplace constructs are naturally intercorrelated, standard OLS regression coefficients alone can misattribute explanatory importance. The v2.0 analytics engine pairs standardized OLS betas with **Johnson's Relative Weight Analysis (RWA)** (Tonidandel & LeBreton, 2015) to partition total $R^2$ cleanly across correlated predictors, automatically falling back to bivariate Spearman rank correlations when subgroup sample sizes are small relative to predictor count ($n < k + 5$). To prevent flawed global interventions, the pipeline computes pooled versus within-department de-meaned correlations to automatically flag **Simpson's Paradox** reversals, and cross-checks positive VADER sentiment on blocker comments (`CORE_QUAL_2`) against respondent-level quantitative strain (Burnout, Telepressure, Workload, Retention) to flag masked sarcasm for human review.

### 5. Key References

- Ambrose, M. L., & Schminke, M. (2009). The role of overall justice judgments in organizational justice research: A test of mediation. *Journal of Applied Psychology*, 94(2), 491–500.
- Bakker, A. B. (2014). *The Job Demands–Resources Questionnaire*. Erasmus University Rotterdam.
- Bakker, A. B., Demerouti, E., & Sanz-Vergel, A. (2023). Job demands–resources theory: Ten years later. *Annual Review of Organizational Psychology and Organizational Behavior*, 10, 25–53.
- Barber, L. K., & Santuzzi, A. M. (2015). Please respond ASAP: Workplace telepressure and employee recovery. *Journal of Occupational Health Psychology*, 20(2), 172–189.
- Bowling, N. A., Khazon, S., Alarcon, G. M., Blackmore, C. E., Bragg, C. B., Hoepf, M. R., Barelka, A., Kennedy, K., Wang, Q., & Li, H. (2017). Building better measures of role ambiguity and role conflict: The validation of new role stressor scales. *Work & Stress*, 31(1), 1–23.
- Chung, B. G., Ehrhart, K. H., Shore, L. M., Randel, A. E., Dean, M. A., & Kedharnath, U. (2020). Work group inclusion: Test of a scale and model. *Group & Organization Management*, 45(1), 75–102.
- Dalal, D. K., & Carter, N. T. (2014). Consequences of ignoring ideal point items for applied decisions and criterion-related validity estimates. *Journal of Business and Psychology*, 30(3), 483–498.
- Edmondson, A. C., & Bransby, D. P. (2023). Psychological safety comes of age: Observed themes in an established literature. *Annual Review of Organizational Psychology and Organizational Behavior*, 10, 55–78.
- Frazier, M. L., Fainshmidt, S., Klinger, R. L., Pezeshkan, A., & Vracheva, V. (2017). Psychological safety: A meta-analytic review and extension. *Personnel Psychology*, 70(1), 113–165.
- Gajendran, R. S., Ponnapalli, A. R., Wang, C., & Javalagi, A. A. (2024). A dual pathway model of remote work intensity: A meta-analysis of its simultaneous positive and negative effects. *Personnel Psychology*, 77(4), 1351–1386.
- Hadžibajramović, E., Schaufeli, W., & De Witte, H. (2024). The ultra-short version of the Burnout Assessment Tool (BAT4)—Development, validation, and measurement invariance across countries, age and gender. *PLOS ONE*, 19(2), e0297843.
- Katz, I. M., Rauvola, R. S., & Rudolph, C. W. (2021). Feedback environment: A meta-analysis. *International Journal of Selection and Assessment*, 29(3–4), 305–325.
- Kurtessis, J. N., Eisenberger, R., Ford, M. T., Buffardi, L. C., Stewart, K. A., & Adis, C. S. (2017). Perceived organizational support: A meta-analytic evaluation of organizational support theory. *Journal of Management*, 43(6), 1854–1884.
- Matthews, R. A., Pineault, L., & Hong, Y.-H. (2022). Normalizing the use of single-item measures: Validation of the single-item compendium for organizational psychology. *Journal of Business and Psychology*, 37(4), 639–673.
- Netemeyer, R. G., Bearden, W. O., & Sharma, S. (2003). *Scaling procedures: Issues and applications*. Sage Publications.
- Pindek, S., & Spector, P. E. (2016a). Organizational constraints: A meta-analysis of a major stressor. *Work & Stress*, 30(1), 7–34.
- Rubenstein, A. L., Eberly, M. B., Lee, T. W., & Mitchell, T. R. (2018). Surveying the forest: A meta-analysis, moderator investigation, and future-oriented discussion of the antecedents of voluntary employee turnover. *Personnel Psychology*, 71(1), 23–65.
- Schaufeli, W. B., Shimazu, A., Hakanen, J., Salanova, M., & De Witte, H. (2019). An ultra-short measure for work engagement: The UWES-3 validation across five countries. *European Journal of Psychological Assessment*, 35(4), 577–591.
- Shore, L. M., Randel, A. E., Chung, B. G., Dean, M. A., Holcombe Ehrhart, K., & Singh, G. (2011). Inclusion and diversity in work groups: A review and model for future research. *Journal of Management*, 37(4), 1262–1289.
- Simms, L. J., Zelazny, K., Williams, T. F., & Bernstein, L. (2019). Does the number of response options matter? Psychometric perspectives using personality questionnaire data. *Psychological Assessment*, 31(4), 557–566.
- Sonnentag, S., & Fritz, C. (2007). The Recovery Experience Questionnaire: Development and validation of a measure for assessing recuperation and unwinding from work. *Journal of Occupational Health Psychology*, 12(3), 204–221.
- Steelman, L. A., Levy, P. E., & Snell, A. F. (2004). The Feedback Environment Scale: Construct definition, measurement, and validation. *Educational and Psychological Measurement*, 64(1), 165–184.
- Tonidandel, S., & LeBreton, J. M. (2015). RWA Web: A free, comprehensive, web-based, and user-friendly tool for relative weight analyses. *Journal of Business and Psychology*, 30(2), 207–216.
- Van den Broeck, A., Ferris, D. L., Chang, C.-H., & Rosen, C. C. (2016). A review of Self-Determination Theory's basic psychological needs at work. *Journal of Management*, 42(5), 1195–1229.
- Weijters, B., Cabooter, E., & Schillewaert, N. (2010). The effect of rating scale format on response styles: The number of response categories and response category labels. *International Journal of Research in Marketing*, 27(3), 236–247.
- Wendsche, J., & Lohmann-Haislah, A. (2017). A meta-analysis on antecedents and outcomes of detachment from work. *Frontiers in Psychology*, 7, 2072.
- Weng, Q., & McElroy, J. C. (2012). Organizational career growth, affective occupational commitment and turnover intentions. *Journal of Vocational Behavior*, 80(2), 256–265.

---

## Try These 4 Scenarios in the Live Demo

The built-in dataset (`pulse_survey_data.csv` in v1.0; `v2/pulse_survey_v2_baseline.csv` in v2.0) contains **140 synthetic employee responses** with planted organizational patterns so you can test every feature in under 60 seconds:

1. **Test the Anonymity Lock (`n < 5`):** Filter **Department → `Legal & Compliance`** (`n = 4`). All charts and exports lock automatically.
2. **Test Complementary Subtraction Protection:** Filter **Department → `People & Operations`** (`n = 18`) and **Work Mode → `Hybrid` + `On-site`** (`n = 15`). Because this leaves exactly 3 `Remote` employees excluded, the subtraction guard locks the view.
3. **Test the Scores-Only Tier (`5 ≤ n < 8`, v1.0):** Filter **Department → `People & Operations`** and **Tenure Band → `2+ yr`** (`n = 7`). Quantitative scores display, while open-text themes remain protected.
4. **Explore Real Retention Drivers & Sarcasm Detection:** Filter **Department → `Product & Engineering`** (`n = 48`). View the **Key Driver / RWA Analysis** to see burnout and telepressure drivers surface, then open the **Sarcasm / Human Review Audit** to see sarcastic workload comments flagged where VADER misread acute strain as positive prose.

---

## Limitations

- **Correlation ≠ Causation:** Single-cycle cross-sectional pulse correlations and relative weights highlight priorities for structured team dialogue rather than proving causal impact; longitudinal trajectory tracking and validation against realized voluntary exits are required for causal inference.
- **Non-Clinical Screening:** Burnout Risk (`BAT-4`) is operationalized strictly as an aggregated organizational risk indicator and is not intended for individual clinical assessment.
- **Synthetic Data Only:** All 140 records are programmatically generated via `generate_data.py` with a fixed random seed—no real employee data is used or stored.

---

## Project Structure

```text
pulse-survey-analyzer/
├── app.py                          # v1.0 Streamlit dashboard UI, Plotly charts, and Brief export
├── analyzer.py                     # v1.0 Privacy gates, favorability, Spearman drivers, VADER + themes
├── generate_data.py                # v1.0 Reproducible synthetic dataset generator (140 rows)
├── pulse_survey_data.csv           # v1.0 Pre-generated demo dataset
├── v2/
│   ├── survey_schema.py            # v2.0 14-construct, 35-item psychometric schema & module presets
│   ├── analyzer.py                 # v2.0 Reliability (α / Spearman-Brown), RWA, Simpson's Paradox & NLP
│   ├── app.py                      # v2.0 Scale-safe Streamlit + Plotly diagnostic dashboard
│   ├── generate_data.py            # v2.0 Latent-construct synthetic generator (Annual + Rotating cycles)
│   └── pulse_survey_v2_baseline.csv # v2.0 Pre-generated 35-item Annual Baseline demo dataset
├── requirements.txt                # Python dependencies
└── README.md                       # Project documentation
```

## Run Locally

```bash
pip install -r requirements.txt

# Launch v1.0 dashboard
streamlit run app.py

# Launch v2.0 psychometric diagnostic dashboard
cd v2
streamlit run app.py
```