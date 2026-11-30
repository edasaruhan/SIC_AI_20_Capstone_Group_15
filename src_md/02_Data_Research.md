---
title: "ErkenDestek — Data Research"
subtitle: "Exploring PISA 2022 Türkiye data for predicting below-minimum mathematics proficiency (SDG 4.1.1)"
author: "Group 15 · Semih Bekdaş, Umut Çağlar Çelik, Efe Kağan Önem · Samsung Innovation Campus, AI Course, SDG 4 Capstone"
date: "30 November 2026"
---

# 1. Introduction

ErkenDestek aims to identify 15-year-olds in Türkiye who are at risk of scoring below PISA Level 2 in mathematics, the minimum-proficiency benchmark of SDG indicator 4.1.1. It also aims to separate the factors linked to that risk that schools can influence from those they cannot. The project depends entirely on one dataset, the OECD PISA 2022 database, so understanding that dataset is the first real piece of work.

**Research questions.** The data research is organized around three questions:

- **RQ1:** How many students in Türkiye are below Level 2, and how is that risk distributed across groups (socio-economic status, gender, programme type, school sector and location)?
- **RQ2:** Which questionnaire variables differ most between at-risk and not-at-risk students, and which of them are malleable?
- **RQ3:** Is there enough signal in the data to build a useful classifier, and how much of it remains when only malleable factors are used?

**Why the research questions matter.** RQ1 tells us whether the problem is large and who it affects; this is the basis for the SDG 4.1.1 and 4.5 (equity) framing. RQ2 tells us which features to build the model on and what an explanation tool can reasonably say. RQ3 is a feasibility check before eight weeks of modelling work.

**Why a thorough exploration is necessary.** PISA is not an ordinary tabular dataset, and a careless analysis gives wrong answers. Six properties have to be understood before modelling:

1. Mathematics ability is given as ten *plausible values* (PVs), not one score, so a student's label can change between PVs.
2. Students are sampled through schools with unequal probabilities, so population figures require *sampling weights* and standard errors require *replicate weights*.
3. Students are clustered in schools, which can leak information between training and test sets.
4. Questionnaire indices have their own missing-data patterns, including planned missingness.
5. Some variables (school type, familiarity with mathematics concepts) partly encode prior achievement and can inflate model performance.
6. Plausible values are drawn from a latent-regression model that conditions on questionnaire responses (OECD, 2024, Ch. 11). Part of the association between questionnaire predictors and the label is therefore built into the target, which we report as a limitation.

We downloaded the raw OECD files and did the analysis ourselves in Python. All population estimates in this report are weighted with the final student weight, use all ten PVs, and have standard errors from the 80 replicate weights combined with the between-PV variance (OECD, 2009, 2024). Our headline numbers reproduce the official OECD figures exactly, which confirms that the pipeline is correct.

# 2. Organization

The report moves from the data to the findings:

- **Section 3** describes the main dataset (source, format, size, design, variables), explains why we chose it, and reviews complementary datasets.
- **Section 4** presents the analysis in six steps: (4.1) the national picture, (4.2) who is at risk, (4.3) which features separate at-risk students, (4.4) data quality, (4.5) clustering and correlation structure, and (4.6) a preliminary signal check.
- **Section 5** summarizes the findings and the design decisions they lead to.

# 3. Data description

## 3.1 Main dataset: OECD PISA 2022 database

*Table 1. Main dataset at a glance.*

| Item | Value |
|----------------------|------------------------------------------------------------------------------|
| Source | OECD, PISA 2022 Database, public-use files (OECD, 2023c). https://www.oecd.org/en/data/datasets/pisa-2022-database.html |
| Files used | Student questionnaire `CY08MSP_STU_QQQ.SAV`; school questionnaire `CY08MSP_SCH_QQQ.SAV` |
| Format | SPSS `.sav` (also available as SAS); tabular, with variable labels and user-defined missing codes |
| Size (all countries) | Student file: 682 MB zip, 2.1 GB uncompressed, **613,744 students × 1,278 variables**. School file: 19.7 MB, **21,629 schools × 431 variables** |
| Coverage | 81 countries and economies (80 country codes in the public file), about 690,000 students representing about 29 million 15-year-olds |
| Türkiye subset | **7,250 students in 196 schools** (60 provinces, 12 regions), tested 19 April – 13 May 2022 on computer. All 196 schools returned the school questionnaire |
| Population represented | 933,402 15-year-olds (sum of weights); Coverage Index 3 = 0.737, i.e. 74% of all 15-year-olds in Türkiye (OECD, 2024) |
| Our working file | `data/pisa2022_tur.parquet`: 7,250 rows × 152 columns (IDs, 10 PVs, final and 80 replicate weights, 43 student variables, 14 school variables); 2.3 MB |
| Licence | PISA public-use-file terms: free for research use, but the data "must not be distributed, disclosed, or made available to any third party"; only aggregated results that do not identify students or schools may be published; re-identification is prohibited; the OECD must be acknowledged as "Programme for International Student Assessment (PISA), Organisation for Economic Co-operation and Development (OECD), Paris" (OECD, n.d.). We therefore keep all microdata, including our Türkiye subset, out of the public repository and the web app |
| Personal data | None. IDs are anonymous and PISA nulls personally identifiable fields before release (OECD, 2024). The analysis uses no personal data under the Turkish data-protection law KVKK (Kişisel Verilerin Korunması Kanunu, 2016) |

**Sampling design.** PISA used a two-stage sample in Türkiye. Schools were drawn by stratified random sampling within 36 explicit strata (school type by performance band), and then about 42 students were drawn at random within each school. The median number of tested students per school in our file is 40 (range 2–42). School and student response rates were 99.4% and 98.0% (OECD, 2024).

**Plausible values and weights.** Each student has ten plausible values for mathematics (`PV1MATH`–`PV10MATH`), random draws from the distribution of that student's likely ability. The final student weight is `W_FSTUWT`. The 80 replicate weights `W_FSTURWT1`–`W_FSTURWT80` implement Fay's balanced repeated replication with factor 0.5, so the sampling variance of any statistic is 0.05 × Σ(θ_r − θ)². For PV-based statistics the between-PV variance is added following Rubin's rules (OECD, 2009, 2024).

**Questionnaire indices.** Most of our predictors are scaled indices built with item response theory and reported as weighted likelihood estimates. New 2022 scales are standardized to an OECD mean of 0 and standard deviation of 1. Trend scales (ANXMAT, MATHEFF, DISCLIM, TEACHSUP) keep the metric of the cycle they are linked to. In 2022 each student answered only a random subset of five items per construct, so some missingness is planned by design (OECD, 2024, Ch. 19).

**Target variable.** Level 2 starts at 420.07 points (OECD, 2024, Annex 17.A.2). For each PV *m*, the label is `risk_m = 1 if PVmMATH < 420.07, else 0`. We keep ten labels and never average the PVs first, because averaging biases estimates (von Davier et al., 2009).

*Table 2. PISA 2022 mathematics proficiency levels (lower bounds).*

| Level | 1c | 1b | 1a | **2** | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|---|---|
| Score ≥ | 233.17 | 295.47 | 357.77 | **420.07** | 482.38 | 544.68 | 606.99 | 669.30 |

## 3.2 Variables selected

We selected 43 student-level variables and 14 school-level variables, grouped by whether a school can influence them. Variable names, labels and scale directions come from the PISA 2022 codebook and technical report (OECD, 2023c, 2024).

*Table 3. Candidate features (selection).*

| Group | Variables | Meaning and direction |
|--------------------|----------------------------------------|----------------------------------------|
| Non-malleable background | ESCS, HOMEPOS, HISEI, PAREDINT; ST004D01T (gender); ST001D01T (grade); ISCEDP (general vs vocational programme); REPEAT; IMMIG; AGE | Higher ESCS, HOMEPOS, HISEI, PAREDINT = more advantaged. ESCS is a composite of HISEI, PAREDINT and HOMEPOS |
| Malleable: school and classroom | DISCLIM, TEACHSUP, COGACRCO, COGACMCO, EXPOFA, EXPO21ST, BELONG, BULLIED, FEELSAFE, RELATST, SCHRISK, FAMCON | Higher DISCLIM = *better* climate (fewer disruptions); higher BULLIED and SCHRISK = unfavourable; others: higher = more of the named construct |
| Malleable: student | ANXMAT, MATHEFF, MATHEF21, MATHPERS, GROSAGR, PERSEVAGR, CURIOAGR, SKIPPING, TARDYSD, STUDYHMW, MATHPREF, MATHEASE, MATHMOT, SDLEFF | Higher ANXMAT = more anxiety; SKIPPING = 1 if a class or day was skipped in the last two weeks; TARDYSD 0–2 lateness; others: higher = more |
| Context (out-of-school) | FAMSUP, WORKPAY, WORKHOME, ICTHOME, ICTSCH, ICTRES, EXERPRAC | Kept separate; whether to include them in the malleable set is a team decision |
| School-level (school file) | SC001Q01TA (location), SC013Q01TA (public/private), SCHLTYPE, SCHSIZE, STRATIO, EDUSHORT, STAFFSHORT, NEGSCLIM, STUBEHA, TEACHBEHA, MCLSIZE, ABGMATH, SCHSEL, MACTIV | Principal-reported; merged to students through `CNTSCHID` |

## 3.3 Why we chose this dataset

- **It measures our target directly.** UNESCO aligns PISA mathematics Level 2 with the minimum proficiency level used to report SDG 4.1.1(c). Our label is therefore a student-level version of that PISA-based proxy, not the official population indicator. In Türkiye, 94% of PISA students are already in grade 10, and the official UIS series for Türkiye used TIMSS grade 8 until 2023 and PISA from 2025 (see Table 4).
- **It has the predictors we need at student level.** Background, attitudes, classroom climate and school characteristics are all measured for the same students.
- **It is representative.** The weighted sample represents 74% of Türkiye's 15-year-olds, with high response rates.
- **It is free, anonymous and well documented.** Research use is free (only redistributing the microdata is forbidden), there are no privacy obstacles, and the technical report documents every index.
- **Mathematics was the major domain in 2022.** The mathematics questionnaire scales (anxiety, self-efficacy, classroom practices) are richest in this cycle.

## 3.4 Complementary datasets

*Table 4. Other datasets considered.*

| Dataset | Source, format, size | Use for ErkenDestek |
|------------------|-------------------------------------|---------------------------------------------|
| **PISA 2025** | OECD, released 8 Sep 2026; SPSS, student file 2.2 GB. Türkiye: 7,702 students, 203 schools; mathematics mean 462 (OECD 463); 64% at Level 2 or above (OECD, 2026; MEB, 2026) | Best candidate for **temporal validation**: does a model trained on 2022 still work on 2025? Secondary because mathematics is a minor domain in 2025 and some indices differ |
| PISA 2018 | OECD; SPSS, 1.9 GB. Türkiye: 6,890 students, 186 schools; 63% at Level 2 or above | Robustness check of patterns; reading was the major domain and indices differ |
| TIMSS 2019 / 2023 | IEA; SPSS/SAS. Türkiye grade 8 mathematics 496 (2019) and 509 (2023) (Mullis et al., 2020; von Davier et al., 2024) | Different grades and benchmarks, cannot be linked to PISA students. TIMSS 2023 Türkiye results are not comparable with earlier cycles because earthquake-related exclusions exceeded 10% |
| UNESCO UIS SDG 4.1.1 | UIS Data API; country-year aggregates | Shows the official series: Türkiye's value came from TIMSS until 2023 ("TIMSS over PISA was chosen by the country"), and from PISA from 2025 (64.29%) (UNESCO UIS, 2026). No student-level data |
| MEB statistics and LGS reports | MEB; PDF/Excel aggregates | Context (e.g. 39.5% of upper-secondary students are in vocational programmes in 2025–26). Individual results are not public |
| World Bank learning poverty | WDI indicator SE.LPV.PRIM | Türkiye 18.5% (2021, reading at age 10) (World Bank, 2026). Context only |

## 3.5 Processing pipeline

1. Read only the needed columns from the 2.1 GB student file with `pyreadstat` (16 seconds) and the school file in full.
2. Convert PISA missing codes (95 valid skip, 97 not applicable, 98 invalid, 99 no response) to missing values; `pyreadstat` does this by default for user-defined missing codes.
3. Keep `CNT == "TUR"`, merge the school file on `CNTSCHID`, and save to Parquet.
4. Compute all statistics with a small weighted-statistics module (point estimate × 81 weights × 10 PVs, then Fay BRR and Rubin's rules).

The scripts are `analysis/eda_pisa2022_tur.py`, `analysis/sensitivity_check.py` and `analysis/make_figures.py`, so every number in this report can be reproduced.

# 4. Data analysis and insights

## 4.1 The national picture

*Table 5. Headline statistics: our estimates compared with the official figures.*

| Statistic | Our estimate (SE) | Official figure |
|----------------------------------------|----------------------------|--------------------------------|
| Mean mathematics score, Türkiye | 453.15 (1.59) | 453.15 (1.59) (OECD, 2024) |
| Standard deviation of scores | 89.8 | — |
| **Share below Level 2, Türkiye** | **38.7% (0.95)** | 61.3% at Level 2+, i.e. 38.7% below (MEB, 2023) |
| Share below Level 2, OECD average (37 countries) | 31.1% | 31% (OECD, 2023a) |
| Share at Level 5–6 (top performers), Türkiye | 5.4% | 5.4% (MEB, 2023) |
| Rank by mean mathematics score | 39th of 80 systems; 32nd of 37 OECD countries | 39th of 81 (MEB, 2023) |
| Unweighted share below Level 2 in the sample | 39.0% | — |

![Figure 1. Distribution of students across mathematics proficiency levels, Türkiye vs OECD average.](../figures/fig1_proficiency_levels.png){width=85%}

**Insights.**

- **The problem is large.** About 39% of Türkiye's 15-year-old students (roughly 361,000 of the 933,000 the sample represents; PISA covers 74% of the age cohort) are below the SDG minimum, against 31% on average in the OECD. Türkiye's gap is concentrated in Levels 1a and 1b (36% vs 28% in the OECD), not at the very bottom: below Level 1b the shares are almost identical (2.5% vs 2.6%). Most at-risk students are therefore close to the threshold, which is good news for early support.
- **The class balance is moderate.** A positive rate of about 39% is imbalanced but not extreme. Accuracy is still misleading as a metric, and recall, F1 and ROC-AUC are appropriate.
- **The labels are uncertain for many students.** 23.1% of students are below 420.07 on all ten PVs and 45.3% on none. For the remaining **31.6%**, the label changes between PVs. Nearly a third of the sample sits close enough to the threshold that measurement uncertainty decides the label. This is the strongest argument for training on all ten PVs instead of averaging them, and for presenting the tool's output as a risk probability rather than a verdict.

![Figure 2. Weighted distribution of mathematics scores (all ten PVs pooled) with the Level 2 threshold.](../figures/fig2_score_distribution.png){width=85%}

## 4.2 Who is at risk?

*Table 6. Share below Level 2 by group (weighted, 10 PVs; SE in parentheses).*

| Group | Share of population | Share below Level 2 | Mean score |
|----------------------------------------|--------------------|-------------------------|---------------|
| ESCS quartile 1 (lowest) | 25% | **53.3% (1.9)** | 420 |
| ESCS quartile 2 | 25% | 43.7% (1.5) | 438 |
| ESCS quartile 3 | 25% | 37.4% (1.7) | 453 |
| ESCS quartile 4 (highest) | 25% | **20.3% (1.4)** | 502 |
| Female | 50% | 39.4% (1.6) | 450 |
| Male | 50% | 38.0% (1.4) | 456 |
| General programme (ISCED 344) | 74% | **28.9% (1.0)** | 474 |
| Vocational programme (ISCED 354) | 26% | **66.7% (2.1)** | 395 |
| Public school | 87% | 37.9% (1.3) | 454 |
| Private school | 13% | 42.8% (5.1) | 447 |
| Town (15,000–100,000) | 22% | 44.3% (4.5) | 440 |
| Large city (1–10 million) | 35% | 35.4% (3.0) | 465 |

![Figure 3. Share below Level 2 by group, with 95% confidence intervals.](../figures/fig3_risk_by_subgroup.png){width=100%}

**Insights.**

- **Programme type is the sharpest divide.** Two in three students in vocational programmes are below Level 2, against fewer than one in three in general programmes. Vocational students are a quarter of the population but **44% of all at-risk students**. Because students are placed into programmes by exam results, programme type partly reflects prior achievement. It is a strong predictor, but not a cause and not something a teacher can change.
- **A steep socio-economic gradient.** Risk falls from 53% in the lowest ESCS quartile to 20% in the highest. The lowest quartile holds 34% of at-risk students. Türkiye's ESCS distribution is low by international standards (weighted mean −1.19 on the OECD scale).
- **No gender gap at the threshold.** Girls (39.4%) and boys (38.0%) are equally likely to be below Level 2, in line with OECD (2023b). This makes gender a useful *fairness* axis: there is no base-rate difference to justify different error rates.
- **Sector and location differences are small and uncertain.** Private-school students are not better off (42.8% vs 37.9%; the difference is within the confidence intervals). Students in towns have higher risk than those in large cities, but the confidence intervals overlap.

## 4.3 Which features separate at-risk students?

For each candidate feature we computed the weighted correlation with the mathematics score and the standardized mean difference (Cohen's d) between at-risk and not-at-risk students, both averaged over the ten PVs.

*Table 7. Strongest and weakest associations (weighted, averaged over 10 PVs).*

| Feature | Group | r with score | d (at-risk − not) |
|--------------------------------------------|------------------------|--------------|------------------|
| HOMEPOS (home possessions) | Non-malleable | .41 | −0.71 |
| MATHEFF (mathematics self-efficacy) | Malleable (student) | .40 | −0.65 |
| ESCS | Non-malleable | .35 | −0.56 |
| HISEI (parental occupation) | Non-malleable | .32 | −0.50 |
| FAMCON (familiarity with maths concepts) | Malleable (school) | .30 | −0.50 |
| NEGSCLIM (negative school climate, principal) | School-level | −.27 | +0.43 |
| WORKPAY (works for pay) | Context | −.22 | +0.39 |
| MATHPERS (effort and persistence) | Malleable (student) | .19 | −0.31 |
| DISCLIM (disciplinary climate) | Malleable (school) | .16 | −0.25 |
| ANXMAT (mathematics anxiety) | Malleable (student) | −.14 | +0.18 |
| BELONG (sense of belonging) | Malleable (school) | .08 | −0.14 |
| SKIPPING (skipped a class or day) | Malleable (student) | .07 | −0.15 |
| GROSAGR (growth mindset) | Malleable (student) | .04 | −0.10 |
| TEACHSUP (teacher support) | Malleable (school) | .00 | +0.03 |
| ICTHOME, ICTSCH (ICT availability) | Context | .00 | −0.01 |

![Figure 4. Standardized mean differences between at-risk and not-at-risk students for every candidate feature, coloured by group.](../figures/fig5_effect_sizes.png){width=100%}

**Insights.**

- **Home resources and self-efficacy lead.** Home possessions (d = −0.71) and mathematics self-efficacy (d = −0.65) separate the groups most clearly, ahead of the composite ESCS index. This matches the closest prior study (Eren & Niksarlı, 2026). Self-efficacy is the strongest *malleable* signal, but it partly reflects past achievement.
- **Classroom factors are weaker than expected.** Disciplinary climate is moderately related (d = −0.25). Teacher support and the "encourage mathematical thinking" form of cognitive activation are unrelated to risk (d ≈ 0). Belonging and growth mindset show only small differences. A model built only on classroom-process variables would be weak.
- **Some directions are counter-intuitive.** Skipping classes is *more* common among students who are *not* at risk (65.9% vs 58.5%; overall 63%). In Türkiye, skipping may be linked to exam preparation among stronger students rather than disengagement. We will not assume that skipping signals risk; the model and SHAP dependence plots must show the direction. Larger mathematics classes are also associated with *lower* risk (d = −0.38), most likely because academic high schools have larger classes.
- **Out-of-school work is a risk marker.** Students who work for pay (17% of the population) or do household work are more often at risk (d = +0.39 and +0.23).
- **FAMCON needs caution.** "Familiarity with mathematics concepts" behaves almost like a knowledge measure. We will test the malleable model with and without it.

## 4.4 Data quality

![Figure 5. Share of Türkiye students with a missing value, by candidate feature.](../figures/fig4_missingness.png){width=100%}

- **Missingness is low.** All candidate features but two have less than 3% missing values; 89.6% of students have complete data on the 18 core indices.
- **Two exceptions.** SDLEFF (self-directed learning efficacy) is missing for 23.9% of students because it belongs to a rotated questionnaire module. STUBEHA (student behaviour hindering learning, principal-reported) is missing for all Türkiye schools and cannot be used.
- **Missingness is related to the target.** Students with a missing value are much more often below Level 2: 69% of students without an ANXMAT value and 72% of those without a DISCLIM value, against 38% of students with a value. Dropping incomplete rows would remove the students the tool is meant to find. Tree models handle missing values natively; for logistic regression and the MLP we will impute inside the cross-validation pipeline and add missing-indicator columns.
- **No duplicate student IDs and no out-of-range values** were found after the PISA missing codes were converted (for example, ESCS ranges from −5.4 to 2.9 and AGE from 15.3 to 16.3).

## 4.5 Structure: clustering and correlations

![Figure 6. Distribution of school-level shares of students below Level 2 (196 schools).](../figures/fig7_school_risk.png){width=85%}

- **Risk is concentrated in schools.** The intraclass correlation of the mathematics score is **0.57**, meaning 57% of score variance lies between schools; MEB (2023) reports 55% from the official analysis, against 32% across the OECD. For the binary risk label the intraclass correlation is 0.36. In 22% of schools fewer than 10% of sampled students are below Level 2; in 17% of schools more than 75% are.
- **Implication for validation.** Students from the same school must never appear in both training and test data, otherwise the model can "recognize" schools. We will use school-grouped splits (`GroupKFold`, groups = `CNTSCHID`).
- **Multicollinearity is limited but real.** ESCS and HOMEPOS correlate at r = .76 (HOMEPOS is a component of ESCS), MATHEFF and MATHPERS at .42, and MATHEFF and ANXMAT at −.33. Including ESCS together with its components would split SHAP credit arbitrarily, so we will use either ESCS or its components, and group correlated affective indices when computing SHAP values.

![Figure 7. Weighted correlations among key indices.](../figures/fig6_correlations.png){width=85%}

## 4.6 Preliminary signal check

To answer RQ3 before the main modelling phase, we trained two untuned models on the three feature sets of the project. We used school-grouped 5-fold cross-validation and repeated it for each of the ten PV labels. The aim was a feasibility check only; these are not the final models.

*Table 8. Out-of-fold ROC-AUC (mean over 10 PVs; min–max in brackets).*

| Feature set | Logistic regression | Histogram gradient boosting |
|------------------------------------|--------------------------------|--------------------------------|
| C: ESCS only (1 feature) | 0.654 [0.649–0.660] | 0.633 [0.626–0.639] |
| B: malleable only (26 features) | 0.735 [0.730–0.741] | 0.779 [0.771–0.784] |
| A: all (44 features) | 0.825 [0.820–0.829] | **0.841** [0.835–0.844] |

*Sensitivity checks (gradient boosting):* B without FAMCON 0.771; B without FAMCON and the two self-efficacy indices 0.736; A without programme type and school sector 0.826.

![Figure 8. Preliminary signal check: ROC-AUC by feature set and model.](../figures/fig8_feasibility_auc.png){width=85%}

**Insights.**

- **There is enough signal.** With all features, an untuned gradient-boosting model reaches AUC ≈ 0.84 on unseen schools. This is in the realistic range reported in the literature (AUC .79–.83).
- **The school's leverage is substantial.** The malleable-only set (AUC 0.78) predicts risk much better than socio-economic status alone (0.65). Even without FAMCON and self-efficacy, the malleable set (0.74) still beats ESCS alone. This is the quantity our project is designed to measure, and the first result is encouraging. It is also consistent with Trejo-Macotela (2026), who found that psychological variables alone explained more score variance than ESCS alone across 19 systems (R² .31 vs .18). It describes association, not causation.
- **Gradient boosting helps most where relationships are non-linear.** The gain over logistic regression is small for the full set (+0.016) but larger for the malleable set (+0.044).
- **Results are stable across PVs.** AUC varies by less than 0.015 across the ten PV labels, even though 31.6% of students change label. The between-PV range should still be reported.
- **The leakage check was reassuring but not conclusive.** On PV1, random 5-fold cross-validation gave AUC 0.846 against 0.844 for school-grouped folds. With these student-level features, school leakage inflates the score only slightly. This may change with school-level features or tuned models, so grouped validation stays the rule.

# 5. Conclusion

**Key findings.**

1. **38.7% of Türkiye's 15-year-old students are below the PISA-based SDG 4.1.1 minimum in mathematics** (SE 0.95), against 31.1% on average in the OECD. Our pipeline reproduces the official mean (453.15) and the official share exactly.
2. **Risk is structured by programme and background, not gender.** Vocational students (67% at risk) make up 44% of at-risk students; risk falls from 53% to 20% across ESCS quartiles; girls and boys are equally at risk.
3. **Self-efficacy and home resources separate at-risk students most strongly.** Disciplinary climate matters moderately; teacher support, cognitive activation, belonging and growth mindset hardly matter at the bivariate level; skipping classes runs in the opposite direction to what we expected.
4. **The data are clean but clustered.** Missingness is below 3% for almost all features, 57% of score variance lies between schools, and 31.6% of students change label across PVs.
5. **The project is feasible.** Untuned models reach AUC ≈ 0.84 on unseen schools with all features and ≈ 0.78 with malleable features only, against 0.65 for ESCS alone.

**Importance for the project.** The data research has turned several assumptions in our proposal into checked facts and changed a few design decisions:

- We train and evaluate one model per PV and report mean and range, because a third of labels are uncertain.
- We use school-grouped splits, because risk clusters strongly in schools.
- We report models with and without programme type and FAMCON, because both partly encode prior achievement.
- We use either ESCS or its components, and group correlated affective indices for SHAP.
- We impute inside the pipeline with missing indicators, because missingness is related to the target.
- We drop STUBEHA (no data for Türkiye) and treat SDLEFF as optional (24% missing).
- We let the data decide the direction of each factor in the what-if tool (for example, skipping).
- We plan PISA 2025 as a temporal validation set.
- We keep all microdata, including the Türkiye subset, out of the public GitHub repository and the web app, as the PISA terms of use require; only aggregated results are published.

We also corrected one claim from our proposal: the "one in five students lacks basic proficiency" figure refers to students below Level 2 in *all three* domains (18.5%), not to mathematics (ERG, 2023). The mathematics figure is 38.7%.

# References

Eğitim Reformu Girişimi [ERG]. (2023, December 8). *Bir bakışta PISA 2022*. https://www.egitimreformugirisimi.org/bir-bakista-pisa-2022/

Eren, B., & Niksarlı, T. (2026). Benchmarking and interpreting a tabular foundation model for PISA 2022 mathematical literacy. *International Journal of Assessment Tools in Education, 13*(3), 957–977. https://doi.org/10.21449/ijate.1856645

Kişisel Verilerin Korunması Kanunu, Kanun No. 6698. (2016, April 7). *Resmî Gazete* (No. 29677). https://www.mevzuat.gov.tr/mevzuat?MevzuatNo=6698&MevzuatTur=1&MevzuatTertip=5

Millî Eğitim Bakanlığı [MEB]. (2023). *PISA 2022 Türkiye raporu*. Ölçme, Değerlendirme ve Sınav Hizmetleri Genel Müdürlüğü. https://pisa.meb.gov.tr/meb_iys_dosyalar/2024_03/21120745_26152640_pisa2022_rapor.pdf

Millî Eğitim Bakanlığı [MEB]. (2026, September 8). *PISA 2025 sonuçlarına göre Türkiye, her alanda "en fazla yükselen ülke" oldu*. https://www.meb.gov.tr/pisa-2025-sonuclarina-gore-turkiye-her-alanda-en-fazla-yukselen-ulke-oldu/haber/41822/tr

Mullis, I. V. S., Martin, M. O., Foy, P., Kelly, D. L., & Fishbein, B. (2020). *TIMSS 2019 international results in mathematics and science*. TIMSS & PIRLS International Study Center, Boston College. https://timss2019.org/reports/

OECD. (2009). *PISA data analysis manual: SPSS* (2nd ed.). OECD Publishing. https://doi.org/10.1787/9789264056275-en

OECD. (2023a). *PISA 2022 results (Volume I): The state of learning and equity in education*. OECD Publishing. https://doi.org/10.1787/53f23881-en

OECD. (2023b). *PISA 2022 results (Volume I and II) – Country notes: Türkiye*. OECD Publishing. https://www.oecd.org/en/publications/pisa-2022-results-volume-i-and-ii-country-notes_ed6fbcc5-en/turkiye_d67e6c05-en.html

OECD. (2023c). *PISA 2022 database* [Data set]. https://www.oecd.org/en/data/datasets/pisa-2022-database.html (files: https://webfs.oecd.org/pisa2022/index.html; accessed 30 November 2026)

OECD. (2024). *PISA 2022 technical report*. OECD Publishing. https://doi.org/10.1787/01820d6d-en

OECD. (2026). *PISA 2025 results (Volume I): Future-ready students*. OECD Publishing. https://doi.org/10.1787/73451bc5-en

OECD. (n.d.). *PISA public use files: Terms of use*. https://survey.oecd.org/index.php?lang=en&r=survey/index&sid=197663 (accessed 30 November 2026)

Trejo-Macotela, F. R. (2026). Comparing the predictive importance of mathematics self-efficacy, socioeconomic status and ICT access: A SHAP analysis of PISA 2022 across 19 education systems. *Education Sciences, 16*(9), Article 1447. https://doi.org/10.3390/educsci16091447

UNESCO Institute for Statistics. (2026). *UIS data API: Indicator MATH.LOWERSEC, Türkiye* [Data set]. https://api.uis.unesco.org/api/public/data/indicators?indicator=MATH.LOWERSEC&geoUnit=TUR

von Davier, M., Gonzalez, E., & Mislevy, R. J. (2009). What are plausible values and why are they useful? *IERI Monograph Series: Issues and Methodologies in Large-Scale Assessments, 2*, 9–36. https://ierinstitute.org/fileadmin/Documents/IERI_Monograph/Volume_2/IERI_Monograph_Volume_02_Chapter_01.pdf

von Davier, M., Kennedy, A., Reynolds, K., Fishbein, B., Khorramdel, L., Aldrich, C., Bookbinder, A., Bezirhan, U., & Yin, L. (2024). *TIMSS 2023 international results in mathematics and science*. TIMSS & PIRLS International Study Center, Boston College. https://doi.org/10.6017/lse.tpisc.timss.rs6460

World Bank. (2026). *Learning poverty (SE.LPV.PRIM), Türkiye* [Data set]. https://data.worldbank.org/indicator/SE.LPV.PRIM?locations=TR
