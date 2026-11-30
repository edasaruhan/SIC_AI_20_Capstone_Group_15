---
title: "ErkenDestek — Literature Review"
subtitle: "Predicting below-minimum mathematics proficiency (SDG 4.1.1) among Türkiye's 15-year-olds with explainable machine learning"
author: "Group 15 · Semih Bekdaş, Umut Çağlar Çelik, Efe Kağan Önem · Samsung Innovation Campus, AI Course, SDG 4 Capstone"
date: "30 November 2026"
---

# 1. Introduction

## 1.1 Why this research matters

In PISA 2022, about 39% of Türkiye's 15-year-old students scored below Level 2 in mathematics, against an OECD average of 31% (OECD, 2023c). Level 2 is not an arbitrary line. UNESCO aligns PISA Level 2 with the minimum proficiency level used to report SDG indicator 4.1.1(c), the share of young people at the end of lower secondary who reach minimum proficiency in reading and mathematics. The share of students below Level 2 is therefore the PISA-based proxy for the SDG's own measure of learning quality. Our own weighted estimate from the PISA microdata is 38.7%, which matches the official figure (see the Data Research report). In addition, 18.5% of students were below Level 2 in mathematics, reading and science at the same time (ERG, 2023). This 18.5% is the "one in five" figure often quoted in Turkish media; it is not a mathematics-only statistic.

Two facts make the problem interesting for machine learning. First, socio-economic status (the ESCS index) explains only 13% of the variance in mathematics scores in Türkiye (OECD, 2023c). Most of the variation is therefore associated with something other than family background. Second, 55% of the variance lies between schools, far above the OECD average of 32% (MEB, 2023). Both facts point to school-level and classroom-level factors, some of which teachers and school leaders can influence.

ErkenDestek ("early support") asks two questions:

1. **Prediction.** Can we identify which students are at risk of falling below the SDG 4.1.1 threshold, using only the questionnaire information PISA collects?
2. **Interpretation.** Which of the factors linked to that risk are *malleable* (math anxiety, self-efficacy, disciplinary climate, teacher support, belonging, truancy) and which are *non-malleable* (socio-economic status, gender, grade, school type)? And how much predictive signal is left once the non-malleable factors are removed?

The first question matters for early support: a guidance counsellor cannot help a student they have not identified. The second matters for action: telling a school that "poor students do worse" is true but not useful, because a school cannot change a family's income.

## 1.2 Why a review of the literature is necessary

A review is needed for four reasons.

- **The field is moving fast.** We found at least ten machine-learning (ML) studies on Turkish PISA or TIMSS data published since 2016, and at least five studies of PISA 2022 Türkiye published in 2025–2026. One of them, Eren and Niksarlı (2026), uses the same dataset and the same binary Level 2 target as our project. Our original proposal said that no study had targeted the threshold. That is no longer true, so our contribution has to be stated more precisely.
- **Common methodological shortcuts.** Many studies average the ten plausible values, ignore sampling weights, or use random cross-validation on students who are clustered in schools. The methodological literature shows that each of these choices biases results (Rutkowski et al., 2010; von Davier et al., 2009). We need to know what to avoid.
- **The evidence disagrees.** Some studies find that socio-economic status dominates prediction; others find that mathematics self-efficacy does. Which pattern holds for Türkiye, and why, shapes our malleable versus non-malleable design.
- **Fairness and deployment are rarely addressed.** Very few studies audit whether a model misses at-risk students more often in one group than another, and almost none turn their results into a tool that teachers can use.

## 1.3 Scope and search strategy

We searched Google Scholar, DergiPark and TR Dizin, Crossref, Semantic Scholar, OpenAlex, arXiv and the OECD publications library in November 2026. Search terms combined *PISA*, *TIMSS*, *mathematics achievement*, *low performers*, *Level 2* and *Türkiye/Turkey* with *machine learning*, *random forest*, *XGBoost*, *SHAP*, *explainable*, *early warning*, *fairness*, *plausible values* and *sampling weights*. We included peer-reviewed journal articles, peer-reviewed conference papers and official OECD, MEB and ERG publications from 1999 to 2026. Every source was checked against its DOI or publisher page. Preprints were excluded, except one widely cited methods paper available only on arXiv (Hardt et al., 2016). The final set contains 72 sources. Twelve empirical ML studies are compared in detail in Table 1.

# 2. Organization of the review

The review is organized **thematically**. Within each theme, studies are presented **chronologically**, so that the evolution of methods is visible.

| Theme | Question it answers for ErkenDestek |
|----------------------------------------|------------------------------------------------------------|
| 1. ML prediction of achievement with international assessment data | Which models and designs work, and what performance is realistic? |
| 2. Studies on Türkiye | What has already been done with Turkish data, and what is the closest prior work? |
| 3. Non-malleable and malleable factors | Which factors are linked to low performance, and which can schools act on? |
| 4. Explainable AI, early warning and fairness | How should predictions be explained, evaluated and used responsibly? |
| 5. Methodology of large-scale assessment data | Which statistical rules must an ML pipeline on PISA follow? |

# 3. Thematic review

## 3.1 Theme 1 — Machine-learning prediction of achievement with international assessment data

**Early work: support vector machines and feature selection (2019–2022).** The first ML studies on PISA framed achievement as a classification of high versus low performers and used support vector machines (SVM) with recursive feature elimination (RFE) to find a compact set of predictors. Dong and Hu (2019) classified 4,015 Singaporean students in PISA 2015 as high or low readers from 49 contextual factors and reached an accuracy of .78 with 15 selected factors. Chen et al. (2021) applied the same approach to 380,771 students in 58 systems, separating top performers in science (Level 5–6) from the rest. Their optimal set of 20 features included teachers' instructional practices, parental education and occupation, and disciplinary climate. Hu et al. (2022) contrasted 49,924 high performers with 30,039 low performers in PISA 2015 science and found that 30 of 127 school, classroom and student factors jointly separated the two groups. The contribution of this strand is the *threshold classification* design itself. ErkenDestek mirrors it at the bottom of the distribution.

**Tree-based models and the school hierarchy (2018–2022).** Tree ensembles soon replaced SVMs. Gabriel et al. (2018) used boosted regression trees on PISA 2012 Australia and confirmed "the primacy of mathematics self-efficacy", while showing non-linear interactions between self-efficacy, anxiety and socio-economic status. Masci et al. (2018) combined multilevel regression trees, to estimate school value-added in nine countries, with boosting, to relate value-added to school characteristics. Their main methodological point is that students are nested in schools and models must respect that structure. Gamazo and Martínez-Abad (2020) grouped 21,903 PISA 2018 schools into three performance levels and grew a C4.5 decision tree. The first split was school mean socio-economic status. Below it, metacognitive strategies and motivation mattered in advantaged schools, while country-level indicators dominated in disadvantaged schools, so socio-economic status changes which other factors matter. Lezhnina and Kismihók (2022) paired random forests with hierarchical linear models on German PISA data, an example of using ML for discovery and multilevel statistics for confirmation.

**Low-performer classification with SHAP (2021–2023).** A series of studies on the Philippines, where 81% of students were below Level 2 in reading, shifted the focus to low performers. Bernardo et al. (2021) classified Filipino students into low and higher reading proficiency; an SVM reached 81.2% test accuracy, and the most influential variables covered home resources, motivation, mindsets and classroom experiences. Bernardo et al. (2022) built separate models for public and private schools on 7,091 students, with "below Level 1 in mathematics" as the target. Random forests performed best (public schools: F1 = .79; private schools: F1 = .65), and SHAP showed that truancy and grade repetition mattered in public schools but not in private ones. Bernardo et al. (2023) reported one of the few AUC values for a PISA low-proficiency classifier: a random forest reached AUC = .83 for science, with sense of belonging, being bullied and disciplinary noise among the top SHAP predictors. These studies are the closest methodological templates for a binary low-performer target.

**PISA 2022, boosting and SHAP (2024–2026).** With PISA 2022, gradient boosting with SHAP became the standard design. Huang et al. (2024) modelled 34,495 students in six East Asian systems. XGBoost reached R² = .60, and mathematics self-efficacy accounted for 16.2% of the mean absolute SHAP value against 5.0% for ESCS. Djekourmane et al. (2026) analysed about 26,700 students in the same region and obtained a similar ranking (XGBoost R² = .57; self-efficacy first, socio-economic indicators "positive but modest"). Trejo-Macotela (2026) trained weighted XGBoost models per plausible value on 141,563 students in 19 education systems. Self-efficacy accounted for 42.3% of SHAP importance against 30.9% for ESCS, and a model with psychological variables only explained more variance than an ESCS-only model (R² = .31 vs .18). Öz et al. (2025) compared stacking, boosting and blending ensembles on all 80 PISA 2022 systems and found stacking the most accurate and stable. Delprato (2026) is the closest international analogue to our project. Using PISA 2022 data from ten Latin American countries, he defined two binary targets around Level 2 and explained a stacking model with SHAP. For the Level 1 versus Level 2 boundary, family socio-economic status and family educational support were the top two features. Grade repetition appeared in the top ten in all ten countries.

**Evolution of the theme.** The field has moved from linear models to SVMs to boosted trees with SHAP, and from describing average achievement to classifying students against a threshold. Two things have stayed constant: most studies ignore the survey design (see Theme 5), and almost none audit fairness or deploy their models.

## 3.2 Theme 2 — Studies on Türkiye

**Decision trees and affective variables (2016–2020).** Aksu and Güzeller (2016) classified 1,391 students from PISA 2012 Türkiye as successful or unsuccessful in mathematics with CHAID and J48 decision trees, using only affective predictors. Self-efficacy, attitude towards mathematics and study discipline were the most important variables, and the two algorithms performed almost identically. This is an early precursor of our malleable-only model. Bezek Güre et al. (2020) compared an MLP neural network with a random forest on 4,422 students from PISA 2015 Türkiye. The random forest had lower error, and mathematics anxiety was its most important predictor, followed by Turkish-language achievement, mother's education and disciplinary climate. Karaboğa et al. (2022) classified the mathematical literacy of 5,895 students from PISA 2015 Türkiye; a random forest was the best classifier, with 76.32% accuracy. İnal and Turabik (2017) reported 89.1% accuracy with a neural network on PISA 2012 Türkiye data, but science achievement, itself a test score, was the strongest predictor. Very high accuracies in this literature often signal that an outcome-like variable has leaked into the predictors.

**Socio-economic status and school type (2020).** Two non-ML studies set the structural context. Suna, Tanberkan, Gür et al. (2020) analysed about two million students in ten years of Turkish national transition exams. The private-school advantage shrank sharply once socio-economic status was controlled, and the negative effect of socio-economic status peaked when all students were tracked into high schools by a national exam. Suna, Tanberkan and Özer (2020) traced the share of students reaching basic proficiency (Level 2) in PISA 2003–2018 by school type. Almost all science-high-school students reached it in every cycle; the share was rising in Anatolian high schools. For our project this means that school type alone separates a large part of the below-Level-2 population, and that school type partly encodes prior achievement through exam-based placement. OECD (2022) confirms the large between-school variance in Turkish PISA results and links it to selective upper-secondary admission.

**Home resources first (2023–2024).** Yalçın et al. (2023) applied CHAID to 5,293 students from PISA 2018 Türkiye; the number of books at home was the first split, followed by parental education and home ICT access. Erdoğan and Taştan (2024) merged student and school questionnaires for 3,876 students in 160 schools from PISA 2018 and compared bagging, random forests and boosted regression trees. Boosting performed best in all three domains (test MSE for mathematics = 2,746, i.e. RMSE ≈ 52 points). School programme type (general versus vocational) was the strongest predictor, followed by high-school type and ESCS. They also showed that predictors differ by school type. Arpa and Çavur (2024) compared models for Türkiye, Bulgaria, Mexico and Thailand in PISA 2018 and reported random-forest classification accuracies of 73–83%, with ESCS as the key factor. Their regression R² of 71–84% is far above every other PISA study, so we treat that figure with caution.

**PISA 2022 Türkiye (2025–2026).** Yılmaz and Atalay Kabasakal (2025) benchmarked multiple regression, LASSO, random forest, XGBoost, a neural network and a stacking ensemble on 6,427 students with 13 indices. Out-of-fold R² ranged from .27 (linear models) to .32 (stacking), with XGBoost at .31. ESCS ranked first in four of five methods, followed by self-efficacy and disciplinary climate; belonging, bullying and teacher–student relations ranked last. Yüksel and Kayır (2026) used a Chow test to justify separate regressions for low and high performers in PISA 2022 Türkiye. Disciplinary climate, curiosity and feeling safe predicted achievement among high performers, while curiosity, empathy, patience and socio-economic status predicted it among low performers. In other words, the factors that matter near the bottom of the distribution are not the same as those across the whole distribution.

Yildirim et al. (2026) is the first Türkiye study with a binary below-versus-above Level 2 target. On PISA 2018 (6,863 students, 186 schools, 62 variables), they compared Boruta, mutual-information and ReliefF feature selection with five classifiers, evaluated with repeated stratified cross-validation across plausible values, and explained results with conditional SHAP, PDP, ICE and ALE plots. A random forest with the top 20 mutual-information features gave the best balance of accuracy and simplicity. Socio-economic background, perceived test difficulty, occupational expectations, school stratum and behaviours that hinder learning were the top features.

Erduran et al. (2026) is the closest *methodological* precedent. They modelled academic resilience among 1,885 disadvantaged students in PISA 2022 Türkiye with one label per plausible value, sampling weights and school-grouped cross-validation. ExtraTrees reached a PR-AUC of .332 against .302 for logistic regression. Their target (resilience among the poorest quarter) differs from ours, but their design shows that the survey rules can be followed in an ML pipeline on Turkish data.

**The closest prior work: Eren and Niksarlı (2026).** This study uses the same data and target as ErkenDestek: all 7,250 PISA 2022 Türkiye students, classified as below or above Level 2 in mathematics. It compares the tabular foundation model TabPFN with XGBoost, LightGBM, a random forest, a stacking ensemble and logistic regression, using 14 student-level predictors and stratified 10-fold cross-validation. The results (mean AUC over folds) were: logistic regression .792, LightGBM .805, random forest .812, XGBoost .812, stacking .816 and TabPFN .818. The difference between TabPFN and XGBoost was not significant (p = .083), and the gain of the best model over logistic regression was only .026. Mathematics self-efficacy and home possessions ranked first and second in every model; curiosity and disciplinary climate formed a second tier; teacher support, cognitive activation, anxiety and perseverance had almost no importance. The authors list four limitations: they averaged the ten plausible values into one label, did not use sampling weights, used stratified rather than school-grouped folds, and did not audit fairness or calibration. They name school-grouped validation, fairness audits and teacher-facing dashboards as future work. These limitations are where ErkenDestek can contribute.

## 3.3 Theme 3 — Non-malleable and malleable factors

**Socio-economic status.** Sirin's (2005) meta-analysis of 74 samples (101,157 students) established a medium-to-strong association between socio-economic status and achievement, moderated by how status is measured and by the unit of analysis. Wang et al. (2023) systematically reviewed 156 PISA studies and identified seven consistent predictors of mathematics achievement: grade level and family socio-economic status (positive), and absenteeism or lateness, school repetition and dropout rates, school-level misbehaviour, staff shortage and student-centred instruction (negative). For Türkiye, the gap between the most and least advantaged quarters of students is 82 score points in mathematics (OECD average: 93), and ESCS explains 13% of the variance (OECD, 2023c).

**Self-efficacy and anxiety.** Ma's (1999) meta-analysis of 26 studies found a population correlation of −.27 between mathematics anxiety and achievement, smaller on standardized tests than on teacher grades. Barroso et al. (2021) updated this with 747 effect sizes and obtained r = −.28, with a smaller relation in low-ability samples. Lee (2009) showed across 41 PISA 2003 countries that self-concept, self-efficacy and anxiety form three distinct but correlated factors, and that their predictive importance varies by country. Bakan Kalaycıoğlu (2015) estimated structural equation models for six countries including Turkey in PISA 2012: self-efficacy was the strongest predictor everywhere, and anxiety mattered only in the lower-achieving countries (Turkey, Greece and the USA). Lee and Stankov (2018) compared 65 non-cognitive variables in TIMSS and PISA and found self-beliefs to be the strongest predictors, followed by educational aspirations. OECD (2024a) adds that mathematics anxiety rose between 2012 and 2022 in most systems and that self-efficacy is linked to performance even after accounting for socio-economic status. Self-efficacy is, however, partly a *consequence* of past achievement, which limits how far it can be read as a lever.

**Classroom climate and teacher support.** Liu et al. (2024) compared PISA 2012 and 2022 in ten European countries. In 2022, teacher support and disciplinary climate were positively related to achievement, while two aspects of cognitive activation had opposite signs. Teacher support, disciplinary climate and cognitive activation consistently benefited low-SES students. Cheema and Kitsantas (2014) reached a similar conclusion on US PISA data: an orderly classroom may help disadvantaged students most. In Türkiye, Çağlayan and Gelbal (2026) analysed all 7,250 PISA 2022 students with the ten plausible values combined by Rubin's rules and 80 replicate weights, and found that teacher support predicted mathematics achievement only for girls. Overall, 42% of Turkish students say they cannot work well in most or all mathematics lessons (OECD average: 23%), and 56% say their teacher gives extra help when needed (OECD average: 70%) (OECD, 2023c).

**Belonging, mindset and truancy.** Korpershoek et al. (2020) meta-analysed 82 studies and found only a small positive correlation between school belonging and achievement, but a negative one with absence and dropout. Growth mindset is a weak predictor: Sisk et al. (2018) found weak overall effects in two meta-analyses (273 and 43 studies), and Macnamara and Burgoyne (2023) found an intervention effect of d = 0.05 that became non-significant after correcting for publication bias. Truancy, by contrast, is one of the seven consistent predictors in Wang et al. (2023). In Türkiye more than 60% of students had skipped a class or a day in the two weeks before the test (OECD, 2023b).

## 3.4 Theme 4 — Explainable AI, early warning and fairness

**Explaining predictions.** SHAP assigns each feature a share of an individual prediction based on Shapley values from game theory; it unified six earlier explanation methods under one set of properties (Lundberg & Lee, 2017). TreeSHAP made exact computation fast for tree ensembles and added interaction values (Lundberg et al., 2020). Khosravi et al. (2022) proposed the XAI-ED framework for education, which asks who the stakeholders are, how explanations are presented and what the pitfalls are, including over-trust in a model. Romero and Ventura (2020) and Albreiki et al. (2021) surveyed educational data mining and student-performance prediction. Both show that most at-risk prediction work uses university records or online-course logs, not K-12 large-scale assessment data.

**Early warning.** Bowers et al. (2013) evaluated 110 dropout flags from 36 studies with ROC analysis. Most flags were precise but missed many students; the most accurate came from longitudinal data. This is a reminder that a cross-sectional survey like PISA supports *risk profiling* rather than true early warning. Lakkaraju et al. (2015) built an ML framework with two US school districts (about 200,000 students) and argued that evaluation metrics should match how schools act, for example how many truly at-risk students are found among the top-k flagged.

**Fairness.** Hardt et al. (2016) defined *equal opportunity* (equal true-positive rates across groups) and *equalized odds* (equal true- and false-positive rates). Gardner et al. (2019) introduced ABROCA, a threshold-free measure of the accuracy gap between groups, and found no strict trade-off between fairness and performance. Baker and Hawn (2022) reviewed algorithmic bias in education and noted that evidence on socio-economic bias is much thinner than on race or gender. Kizilcec and Lee (2022) discussed the trade-offs between fairness definitions. Le Quy et al. (2023) showed that fairness conclusions depend on the chosen metric and on the grade threshold, which is relevant for a model defined by a cut-score. El Jihaoui et al. (2026) built an early-warning model for 451,852 students. An MLP reached a recall of .867 at a precision of .751, and an equal-opportunity post-processing step raised recall to .910, which shows that fairness constraints can also help an early-warning goal. Trejo-Macotela et al. (2026) audited ML models of academic resilience on all PISA 2022 students. Gender had low feature importance, yet the models still gave boys 1.40 times as many positive predictions as girls. Low importance of a sensitive attribute does not mean the predictions are fair.

## 3.5 Theme 5 — Methodological requirements of large-scale assessment data

von Davier et al. (2009) explain that plausible values are multiple imputations of each student's latent proficiency, not individual test scores. Averaging them before analysis "produces biased estimates and should be discouraged"; each analysis should be run once per plausible value and combined with Rubin's rules. They also note that large-scale assessments are not designed for decisions about individual students. Rutkowski et al. (2010) summarize the rules of secondary analysis: use sampling weights, estimate standard errors with replicate weights, use all plausible values and respect the clustered sample. The OECD data-analysis manual and the PISA 2022 technical report give the exact procedures: final student weight, 80 Fay balanced-repeated-replication weights with factor 0.5, and the Level 2 cut-score of 420.07 (OECD, 2009, 2024b). Roberts et al. (2017) showed that random cross-validation on structured data underestimates prediction error, and that blocked cross-validation (for example by school) is almost always more appropriate when the goal is to predict new units. Recent work shows that these rules can be built into ML pipelines. Liu and Dai (2026) used final and replicate weights, all ten plausible values and a school hold-out set for 74,235 students in PISA 2018 (CatBoost weighted R² = .358). Hamid et al. (2026) proposed a survey-aware evaluation protocol for 29,786 Spanish students, with one model per plausible value, Rubin's rules, Fay replication and school-grouped nested cross-validation. In their study, 47–60% of the variance of performance estimates came from the plausible values, a direct measure of how much the PV choice matters. Kaufman et al. (2012) formalized data leakage, including leakage through non-independent observations and preprocessing fitted outside the training folds.

# 4. Summary and synthesis

## 4.1 Comparison of the most relevant empirical studies

*Table 1. ML studies most relevant to ErkenDestek (n.r. = not reported or not retrievable).*

| Study | Data | Target | Best result | Top predictors | Survey design (PVs / weights / grouped CV) |
|---------------|---------------|-----------|--------------------|--------------------|-------------------|
| Eren & Niksarlı (2026) | PISA 2022 TR, 7,250 | Below Level 2 | AUC .818 (TabPFN), .812 (XGB), .792 (LR) | Self-efficacy ≈ home possessions | Mean of 10 / No / No |
| Yildirim et al. (2026) | PISA 2018 TR, 6,863 | Below Level 2 | RF + 20 features (n.r.) | SES, test difficulty, school stratum | Across PVs / n.r. / No |
| Yılmaz & Atalay Kabasakal (2025) | PISA 2022 TR, 6,427 | Score | R² .32 (stacking) | ESCS ≫ self-efficacy, discipline | Mean of 10 / Yes / No |
| Erdoğan & Taştan (2024) | PISA 2018 TR, 3,876 | Score | Boosting best | Programme type, school type, ESCS | PV1 only / n.r. / No |
| Bezek Güre et al. (2020) | PISA 2015 TR, 4,422 | Score | RF lower error | Anxiety, Turkish ach., mother's educ. | n.r. / n.r. / n.r. |
| Delprato (2026) | PISA 2022, 10 LatAm countries | Level 1 vs 2 | Stacking | SES, family support | n.r. / n.r. / No |
| Bernardo et al. (2023) | PISA 2018 PH, 7,145 | Low proficiency | AUC .83 (RF) | Metacognition, belonging, bullying | PV-based / n.r. / No |
| Bernardo et al. (2022) | PISA 2018 PH, 7,091 | Below Level 1 | F1 .65–.79 (RF) | SES items, truancy, repetition | PV1 / n.r. / No |
| Huang et al. (2024) | PISA 2022 E. Asia, 34,495 | Score | R² .60 (XGB) | Self-efficacy ≫ ESCS | PV1 / No / No |
| Djekourmane et al. (2026) | PISA 2022 E. Asia, ~26,700 | Score | R² .57 (XGB) | Self-efficacy ≫ others | Mean of 10 / n.r. / No |
| Trejo-Macotela et al. (2026) | PISA 2022, 80 systems | Resilience | AUC .94 (CatBoost) | Migration, ESCS, repetition | PV1 / No / No |
| Erduran et al. (2026) | PISA 2022 TR, 1,885 disadvantaged | Resilience | PR-AUC .332 (ExtraTrees) vs .302 (LR) | n.r. | One model per PV / Yes / Yes |

## 4.2 Commonalities

1. **Tree ensembles win, but by small margins.** Random forests, XGBoost, LightGBM and stacking beat linear models in almost every study, but against a well-specified logistic regression the gain is small: about .03 AUC for the Level 2 classification in Türkiye (Eren & Niksarlı, 2026) and about .05 R² for score prediction (Yılmaz & Atalay Kabasakal, 2025). Filiz and Öz (2019) even found logistic regression among the best classifiers on Turkish TIMSS data. The logistic baseline is a serious competitor, not a straw man.
2. **A realistic performance band.** Binary low-performer classifiers on PISA reach AUC of about .80–.83 and accuracy of about .74–.81. This is the band ErkenDestek should expect, and a result far above it should be checked for leakage (İnal and Turabik's 89.1% accuracy, for example, used science achievement as a predictor).
3. **A stable core of predictors.** Self-efficacy, home socio-economic resources, disciplinary climate, grade repetition, school type or track (in Türkiye) and truancy recur across studies, matching the systematic review of Wang et al. (2023).
4. **Weak predictors.** Teacher support, cognitive activation, perseverance, belonging, growth mindset and (once self-efficacy is included) anxiety receive little ML importance, even though meta-analyses report non-trivial bivariate links.
5. **Methodological shortcuts are the norm.** Most ML studies average plausible values or use only the first one, ignore weights and use random or stratified folds. The few survey-aware exceptions (Erduran et al., 2026; Hamid et al., 2026; Liu & Dai, 2026; Trejo-Macotela, 2026) study other outcomes or countries. Fairness is rarely audited, and none of the PISA studies we found deploys a tool.

## 4.3 Differences and contradictions

- **Socio-economic status or self-efficacy?** In Türkiye, socio-economic status or school structure usually ranks first (Erdoğan & Taştan, 2024; Yalçın et al., 2023; Yildirim et al., 2026; Yılmaz & Atalay Kabasakal, 2025), and Delprato (2026) finds the same at the Level 1/Level 2 boundary in Latin America. In East Asia and across 19 systems, self-efficacy dominates (Djekourmane et al., 2026; Huang et al., 2024; Trejo-Macotela, 2026). Eren and Niksarlı (2026) find a tie. Four explanations fit the evidence. (a) *Context:* Türkiye has early exam-based tracking and large between-school differences, so background and school type carry more signal. (b) *Target location:* near the Level 2 threshold, socio-economic status matters more than across the whole distribution (Yüksel & Kayır, 2026). (c) *Feature coding:* splitting ESCS into its components spreads its credit across several features, while one self-efficacy index keeps its credit together. (d) *Reverse causality:* self-efficacy partly reflects past achievement.
- **Anxiety.** Anxiety is consistently correlated with achievement (r ≈ −.28) and, in Türkiye, was the top predictor in PISA 2015 (Bezek Güre et al., 2020), yet it has almost no importance in PISA 2022 models that also include self-efficacy (Eren & Niksarlı, 2026). The likely reason is that the two indices overlap and importance measures split shared credit. This argues for grouped SHAP values and for a separate malleable-only model.
- **Teacher support and cognitive activation.** These are positive in multilevel models adjusted for socio-economic status (Liu et al., 2024) but near zero in ML importance, and the cognitive-activation sub-indices can have opposite signs. Their direction must be checked, not assumed.
- **Gender.** Gender matters little as a predictor (Eren & Niksarlı, 2026; Huang et al., 2024), and in Türkiye the share below Level 2 is similar for boys (38%) and girls (39%) (OECD, 2023c). Yet a model can still treat genders differently (Trejo-Macotela et al., 2026). Low importance is not evidence of fairness.

## 4.4 The research gap

*Table 2. What ErkenDestek adds relative to the closest studies.*

| Feature | Eren & Niksarlı (2026) | Yildirim et al. (2026) | Yılmaz & Atalay Kabasakal (2025) | ErkenDestek |
|----------------------------|------------------|------------------|------------------|------------------|
| PISA 2022 Türkiye | Yes | No (2018) | Yes | Yes |
| Binary SDG 4.1.1 target | Yes | Yes | No | Yes |
| One model per plausible value | No (mean) | Yes | No (mean) | Yes |
| Sampling weights | No | n.r. | Yes | Yes |
| School-grouped validation | No | No | No | Yes |
| Malleable-only vs ESCS-only comparison | No | No | No | Yes |
| Fairness audit (gender, ESCS) | No | No | No | Yes |
| Calibration | No | n.r. | n.a. | Yes |
| Deployed what-if tool | No | No | No | Yes |

*Note.* Erduran et al. (2026) already combined per-PV models, sampling weights and school-grouped validation on PISA 2022 Türkiye, but for academic resilience among disadvantaged students rather than the Level 2 threshold.

# 5. Conclusion

**Key takeaways.** Five points stand out from the literature.

1. Predicting PISA low performance is a well-studied task. For Türkiye in 2022, the reference result is AUC ≈ .79–.82 under stratified, unweighted cross-validation on averaged plausible values (Eren & Niksarlı, 2026).
2. Tree ensembles beat logistic regression only slightly, so methodological care matters more than the choice of algorithm.
3. In Türkiye, socio-economic status and school type carry much of the predictive signal, but self-efficacy and disciplinary climate are consistently strong; other malleable factors are weak or unstable as predictors.
4. Most studies break the statistical rules of large-scale assessment data. Few check fairness, and none deploy a usable tool.
5. SHAP explains a model, not the world. Every finding about malleable factors is an association, not a causal effect.

**Why our research is important.** Close to four in ten 15-year-old students in Türkiye are below the SDG minimum in mathematics. Knowing who they are and which school-level conditions accompany their risk can help guidance services and school leaders decide where to focus. It also helps policy makers judge how much of the gap schools can address and how much requires broader social policy.

**How ErkenDestek contributes.** Because the task itself is not new, our contribution is methodological, interpretive and practical:

- **More honest performance estimates.** We train and evaluate one model per plausible value, use sampling weights and validate on schools the model has never seen. We expect lower AUC than Eren and Niksarlı (2026) and will present that as a more realistic estimate of performance in new schools.
- **A measure of the school's leverage.** Comparing the all-features model, the malleable-only model and the ESCS-only model quantifies how much of the predictable risk is linked to factors schools can influence. Trejo-Macotela (2026) compared psychological-only and ESCS-only models for score prediction (R² .31 vs .18); we found no study that does this for a below-Level-2 classifier or with a feature set restricted to factors schools can act on.
- **A fairness and calibration audit** by gender and ESCS quartile, using equal-opportunity gaps, ABROCA and calibration by group.
- **A deployed what-if tool** that lets teachers explore how predicted risk changes when malleable factors change. It will carry clear warnings that results are associations and that PISA scores are not individual diagnoses.

The review also changed our plan. We will no longer claim to be the first to classify the Level 2 threshold. We will report school type with and without it in the model, because it partly encodes prior achievement. We will group correlated affective indices when computing SHAP values. And we will not present growth mindset as an effective lever in the dashboard.

# References

Aksu, G., & Güzeller, C. O. (2016). Classification of PISA 2012 mathematical literacy scores using decision-tree method: Turkey sampling. *Eğitim ve Bilim, 41*(185), 101–122. https://doi.org/10.15390/EB.2016.4766

Albreiki, B., Zaki, N., & Alashwal, H. (2021). A systematic literature review of student' performance prediction using machine learning techniques. *Education Sciences, 11*(9), Article 552. https://doi.org/10.3390/educsci11090552

Arpa, T., & Çavur, M. (2024). A comparative analysis of machine learning techniques to explore factors affecting mathematics success in developing countries: Turkey, Mexico, Thailand, and Bulgaria case studies. *Journal of Information Systems and Management Research, 6*(2), 24–36. https://doi.org/10.59940/jismar.1514958

Bakan Kalaycıoğlu, D. (2015). The influence of socioeconomic status, self-efficacy, and anxiety on mathematics achievement in England, Greece, Hong Kong, the Netherlands, Turkey, and the USA. *Educational Sciences: Theory & Practice, 15*(5), 1391–1401. https://doi.org/10.12738/estp.2015.5.2731

Baker, R. S., & Hawn, A. (2022). Algorithmic bias in education. *International Journal of Artificial Intelligence in Education, 32*(4), 1052–1092. https://doi.org/10.1007/s40593-021-00285-9

Barroso, C., Ganley, C. M., McGraw, A. L., Geer, E. A., Hart, S. A., & Daucourt, M. C. (2021). A meta-analysis of the relation between math anxiety and math achievement. *Psychological Bulletin, 147*(2), 134–168. https://doi.org/10.1037/bul0000307

Bernardo, A. B. I., Cordel, M. O., Calleja, M. O., Teves, J. M. M., Yap, S. A., & Chua, U. C. (2023). Profiling low-proficiency science students in the Philippines using machine learning. *Humanities and Social Sciences Communications, 10*, Article 192. https://doi.org/10.1057/s41599-023-01705-y

Bernardo, A. B. I., Cordel, M. O., II, Lapinid, M. R. C., Teves, J. M. M., Yap, S. A., & Chua, U. C. (2022). Contrasting profiles of low-performing mathematics students in public and private schools in the Philippines: Insights from machine learning. *Journal of Intelligence, 10*(3), Article 61. https://doi.org/10.3390/jintelligence10030061

Bernardo, A. B. I., Cordel, M. O., Lucas, R. I. G., Teves, J. M. M., Yap, S. A., & Chua, U. C. (2021). Using machine learning approaches to explore non-cognitive variables influencing reading proficiency in English among Filipino learners. *Education Sciences, 11*(10), Article 628. https://doi.org/10.3390/educsci11100628

Bezek Güre, Ö., Kayri, M., & Erdoğan, F. (2020). Analysis of factors effecting PISA 2015 mathematics literacy via educational data mining. *Eğitim ve Bilim, 45*(202), 393–415. https://doi.org/10.15390/EB.2020.8477

Bowers, A. J., Sprott, R., & Taff, S. A. (2013). Do we know who will drop out? A review of the predictors of dropping out of high school: Precision, sensitivity, and specificity. *The High School Journal, 96*(2), 77–100. https://doi.org/10.1353/hsj.2013.0000

Çağlayan, N., & Gelbal, S. (2026). Öğrencilerin matematik başarısını yordayan faktörler: PISA 2022 Türkiye örneği [Factors predicting students' mathematics achievement: The case of PISA 2022 Türkiye]. *Ahi Evran Üniversitesi Kırşehir Eğitim Fakültesi Dergisi, 27*(2), 758–792. https://doi.org/10.29299/kefad.1687058

Cheema, J. R., & Kitsantas, A. (2014). Influences of disciplinary classroom climate on high school student self-efficacy and mathematics achievement: A look at gender and racial–ethnic differences. *International Journal of Science and Mathematics Education, 12*(5), 1261–1279. https://doi.org/10.1007/s10763-013-9454-4

Chen, J., Zhang, Y., Wei, Y., & Hu, J. (2021). Discrimination of the contextual features of top performers in scientific literacy using a machine learning approach. *Research in Science Education, 51*(Suppl. 1), 129–158. https://doi.org/10.1007/s11165-019-9835-y

Delprato, M. (2026). Identifying the post-pandemic determinants of low performing students in Latin America through interpretable machine learning methods. *Engineering Applications of Artificial Intelligence, 179*, Article 115154. https://doi.org/10.1016/j.engappai.2026.115154

Djekourmane, D., Zhang, W., Aziku, M., Wu, D., & Zhang, Y. (2026). Using machine learning to predict student mathematics performance in six East Asian countries: Evidence from PISA 2022. *Frontiers in Psychology, 17*, Article 1840049. https://doi.org/10.3389/fpsyg.2026.1840049

Dong, X., & Hu, J. (2019). An exploration of impact factors influencing students' reading literacy in Singapore with machine learning approaches. *International Journal of English Linguistics, 9*(5), 52–65. https://doi.org/10.5539/ijel.v9n5p52

Eğitim Reformu Girişimi [ERG]. (2023, December 8). *Bir bakışta PISA 2022*. https://www.egitimreformugirisimi.org/bir-bakista-pisa-2022/

El Jihaoui, M., Abra, O. E. K., & Mansouri, K. (2026). Towards a fair and transparent early warning system for identifying students at risk of academic failure. *Frontiers in Education, 11*, Article 1878686. https://doi.org/10.3389/feduc.2026.1878686

Erdoğan, S., & Taştan, H. (2024). Predicting student achievement via machine learning: Evidence from Turkish subset of PISA. *Yildiz Social Science Review, 10*(1), 7–27. https://doi.org/10.51803/yssr.1461030

Erduran, M., Kuzu Demir, E. B., & Demir, K. (2026). Explainable machine learning analysis of academic resilience among disadvantaged students in Türkiye using Programme for International Student Assessment 2022 data. *Discover Education, 5*, Article 825. https://doi.org/10.1007/s44217-026-02089-2

Eren, B., & Niksarlı, T. (2026). Benchmarking and interpreting a tabular foundation model for PISA 2022 mathematical literacy. *International Journal of Assessment Tools in Education, 13*(3), 957–977. https://doi.org/10.21449/ijate.1856645

Filiz, E., & Öz, E. (2019). Finding the best algorithms and effective factors in classification of Turkish science student success. *Journal of Baltic Science Education, 18*(2), 239–253. https://doi.org/10.33225/jbse/19.18.239

Gabriel, F., Signolet, J., & Westwell, M. (2018). A machine learning approach to investigating the effects of mathematics dispositions on mathematical literacy. *International Journal of Research & Method in Education, 41*(3), 306–327. https://doi.org/10.1080/1743727X.2017.1301916

Gamazo, A., & Martínez-Abad, F. (2020). An exploration of factors linked to academic performance in PISA 2018 through data mining techniques. *Frontiers in Psychology, 11*, Article 575167. https://doi.org/10.3389/fpsyg.2020.575167

Gardner, J., Brooks, C., & Baker, R. (2019). Evaluating the fairness of predictive student models through slicing analysis. In *Proceedings of the 9th International Conference on Learning Analytics & Knowledge* (pp. 225–234). ACM. https://doi.org/10.1145/3303772.3303791

Hamid, O. A., Singh, D., Qamar, F., & Bakar, A. A. (2026). A survey-aware evaluation protocol for feature selection in educational data mining: Variable-length particle swarm optimisation benchmarked on PISA 2018. *Applied System Innovation, 9*(11), Article 228. https://doi.org/10.3390/asi9110228

Hardt, M., Price, E., & Srebro, N. (2016). *Equality of opportunity in supervised learning* (arXiv:1610.02413) [Preprint]. arXiv. https://arxiv.org/abs/1610.02413

Hu, J., Peng, Y., & Ma, H. (2022). Examining the contextual factors of science effectiveness: A machine learning-based approach. *School Effectiveness and School Improvement, 33*(1), 21–50. https://doi.org/10.1080/09243453.2021.1929346

Huang, Y., Zhou, Y., Chen, J., & Wu, D. (2024). Applying machine learning and SHAP method to identify key influences on middle-school students' mathematics literacy performance. *Journal of Intelligence, 12*(10), Article 93. https://doi.org/10.3390/jintelligence12100093

İnal, H., & Turabik, T. (2017). Matematik başarısını etkileyen bazı faktörlerin yordama gücünün yapay sinir ağları ile belirlenmesi [Determining the predictive power of some factors affecting mathematics achievement with artificial neural networks]. *Uşak Üniversitesi Eğitim Araştırmaları Dergisi, 3*(1), 23–50. https://doi.org/10.29065/usakead.287754

Karaboğa, H. A., Akogul, S., & Demir, İ. (2022). Classification of students' mathematical literacy score using educational data mining: PISA 2015 Turkey application. *Cumhuriyet Science Journal, 43*(3), 543–549. https://doi.org/10.17776/csj.1136733

Kaufman, S., Rosset, S., Perlich, C., & Stitelman, O. (2012). Leakage in data mining: Formulation, detection, and avoidance. *ACM Transactions on Knowledge Discovery from Data, 6*(4), Article 15. https://doi.org/10.1145/2382577.2382579

Khosravi, H., Buckingham Shum, S., Chen, G., Conati, C., Tsai, Y.-S., Kay, J., Knight, S., Martinez-Maldonado, R., Sadiq, S., & Gašević, D. (2022). Explainable artificial intelligence in education. *Computers and Education: Artificial Intelligence, 3*, Article 100074. https://doi.org/10.1016/j.caeai.2022.100074

Kizilcec, R. F., & Lee, H. (2022). Algorithmic fairness in education. In W. Holmes & K. Porayska-Pomsta (Eds.), *The ethics of artificial intelligence in education* (pp. 174–202). Routledge. https://doi.org/10.4324/9780429329067-10

Korpershoek, H., Canrinus, E. T., Fokkens-Bruinsma, M., & de Boer, H. (2020). The relationships between school belonging and students' motivational, social-emotional, behavioural, and academic outcomes in secondary education: A meta-analytic review. *Research Papers in Education, 35*(6), 641–680. https://doi.org/10.1080/02671522.2019.1615116

Lakkaraju, H., Aguiar, E., Shan, C., Miller, D., Bhanpuri, N., Ghani, R., & Addison, K. L. (2015). A machine learning framework to identify students at risk of adverse academic outcomes. In *Proceedings of the 21th ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1909–1918). ACM. https://doi.org/10.1145/2783258.2788620

Le Quy, T., Nguyen, T. H., Friege, G., & Ntoutsi, E. (2023). Evaluation of group fairness measures in student performance prediction problems. In *Machine Learning and Principles and Practice of Knowledge Discovery in Databases: ECML PKDD 2022 Workshops* (pp. 119–136). Springer. https://doi.org/10.1007/978-3-031-23618-1_8

Lee, J. (2009). Universals and specifics of math self-concept, math self-efficacy, and math anxiety across 41 PISA 2003 participating countries. *Learning and Individual Differences, 19*(3), 355–365. https://doi.org/10.1016/j.lindif.2008.10.009

Lee, J., & Stankov, L. (2018). Non-cognitive predictors of academic achievement: Evidence from TIMSS and PISA. *Learning and Individual Differences, 65*, 50–64. https://doi.org/10.1016/j.lindif.2018.05.009

Lezhnina, O., & Kismihók, G. (2022). Combining statistical and machine learning methods to explore German students' attitudes towards ICT in PISA. *International Journal of Research & Method in Education, 45*(2), 180–199. https://doi.org/10.1080/1743727X.2021.1963226

Liu, L., & Dai, R. (2026). Explainable AI for predicting and interpreting mathematics achievement: A cross-national analysis of PISA 2018. *Large-scale Assessments in Education, 14*, Article 46. https://doi.org/10.1186/s40536-026-00320-y

Liu, X., Yang Hansen, K., Valcke, M., & De Neve, J. (2024). A decade of PISA: Student perceived instructional quality and mathematics achievement across European countries. *ZDM – Mathematics Education, 56*(5), 859–891. https://doi.org/10.1007/s11858-024-01630-7

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30*. https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

Ma, X. (1999). A meta-analysis of the relationship between anxiety toward mathematics and achievement in mathematics. *Journal for Research in Mathematics Education, 30*(5), 520–540. https://doi.org/10.2307/749772

Macnamara, B. N., & Burgoyne, A. P. (2023). Do growth mindset interventions impact students' academic achievement? A systematic review and meta-analysis with recommendations for best practices. *Psychological Bulletin, 149*(3–4), 133–173. https://doi.org/10.1037/bul0000352

Masci, C., Johnes, G., & Agasisti, T. (2018). Student and school performance across countries: A machine learning approach. *European Journal of Operational Research, 269*(3), 1072–1085. https://doi.org/10.1016/j.ejor.2018.02.031

Millî Eğitim Bakanlığı [MEB]. (2023). *PISA 2022 Türkiye raporu*. Ölçme, Değerlendirme ve Sınav Hizmetleri Genel Müdürlüğü. https://pisa.meb.gov.tr/meb_iys_dosyalar/2024_03/21120745_26152640_pisa2022_rapor.pdf

OECD. (2009). *PISA data analysis manual: SPSS* (2nd ed.). OECD Publishing. https://doi.org/10.1787/9789264056275-en

OECD. (2022). *Student achievement in Türkiye: Findings from PISA and TIMSS international assessments*. OECD Publishing. https://doi.org/10.1787/c8a84283-en

OECD. (2023a). *PISA 2022 results (Volume I): The state of learning and equity in education*. OECD Publishing. https://doi.org/10.1787/53f23881-en

OECD. (2023b). *PISA 2022 results (Volume II): Learning during – and from – disruption*. OECD Publishing. https://doi.org/10.1787/a97db61c-en

OECD. (2023c). *PISA 2022 results (Volume I and II) – Country notes: Türkiye*. OECD Publishing. https://www.oecd.org/en/publications/pisa-2022-results-volume-i-and-ii-country-notes_ed6fbcc5-en/turkiye_d67e6c05-en.html

OECD. (2024a). *PISA 2022 results (Volume V): Learning strategies and attitudes for life*. OECD Publishing. https://doi.org/10.1787/c2e44201-en

OECD. (2024b). *PISA 2022 technical report*. OECD Publishing. https://doi.org/10.1787/01820d6d-en

Öz, E., Bulut, O., Cellat, Z. F., & Yürekli, H. (2025). Stacking: An ensemble learning approach to predict student performance in PISA 2022. *Education and Information Technologies, 30*(6), 7753–7779. https://doi.org/10.1007/s10639-024-13110-2

Roberts, D. R., Bahn, V., Ciuti, S., Boyce, M. S., Elith, J., Guillera-Arroita, G., Hauenstein, S., Lahoz-Monfort, J. J., Schröder, B., Thuiller, W., Warton, D. I., Wintle, B. A., Hartig, F., & Dormann, C. F. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. *Ecography, 40*(8), 913–929. https://doi.org/10.1111/ecog.02881

Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery, 10*(3), Article e1355. https://doi.org/10.1002/widm.1355

Rutkowski, L., Gonzalez, E., Joncas, M., & von Davier, M. (2010). International large-scale assessment data: Issues in secondary analysis and reporting. *Educational Researcher, 39*(2), 142–151. https://doi.org/10.3102/0013189X10363170

Sirin, S. R. (2005). Socioeconomic status and academic achievement: A meta-analytic review of research. *Review of Educational Research, 75*(3), 417–453. https://doi.org/10.3102/00346543075003417

Sisk, V. F., Burgoyne, A. P., Sun, J., Butler, J. L., & Macnamara, B. N. (2018). To what extent and under which circumstances are growth mind-sets important to academic achievement? Two meta-analyses. *Psychological Science, 29*(4), 549–571. https://doi.org/10.1177/0956797617739704

Suna, H. E., Tanberkan, H., Gür, B. S., Perc, M., & Özer, M. (2020). Socioeconomic status and school type as predictors of academic achievement. *Journal of Economy Culture and Society, 61*, 41–64. https://doi.org/10.26650/jecs2020-0034

Suna, H. E., Tanberkan, H., & Özer, M. (2020). Changes in literacy of students in Turkey by years and school types: Performance of students in PISA applications. *Journal of Measurement and Evaluation in Education and Psychology, 11*(1), 76–97. https://doi.org/10.21031/epod.702191

Trejo-Macotela, F. R. (2026). Comparing the predictive importance of mathematics self-efficacy, socioeconomic status and ICT access: A SHAP analysis of PISA 2022 across 19 education systems. *Education Sciences, 16*(9), Article 1447. https://doi.org/10.3390/educsci16091447

Trejo-Macotela, F. R., González-Peralta, M. F., Godínez-Flores, G. C., & Olivares-Escorza, M. (2026). Artificial intelligence, academic resilience, and gender equity in education systems: Ethical challenges, predictive bias, and governance implications. *Education Sciences, 16*(4), Article 605. https://doi.org/10.3390/educsci16040605

von Davier, M., Gonzalez, E., & Mislevy, R. J. (2009). What are plausible values and why are they useful? *IERI Monograph Series: Issues and Methodologies in Large-Scale Assessments, 2*, 9–36. https://ierinstitute.org/fileadmin/Documents/IERI_Monograph/Volume_2/IERI_Monograph_Volume_02_Chapter_01.pdf

Wang, X. S., Perry, L. B., Malpique, A., & Ide, T. (2023). Factors predicting mathematics achievement in PISA: A systematic review. *Large-scale Assessments in Education, 11*, Article 24. https://doi.org/10.1186/s40536-023-00174-8

Yalçın, E., Zeybekoğlu, Ş., Bilicioğlu Güneş, A., & Çokluk-Bökeoğlu, Ö. (2023). The examination of variables explaining mathematics literacy by CHAID analysis: PISA 2018 Turkey. *Uluslararası Anadolu Sosyal Bilimler Dergisi, 7*(4), 1042–1063. https://doi.org/10.47525/ulasbid.1386408

Yildirim, U. H., Kayhan Atilgan, Y., & Turfan, D. (2026). Understanding students' mathematical achievement through feature selection and machine learning: Evidence from PISA 2018. *Revista de Psicodidáctica (English ed.), 31*(2), Article 500187. https://doi.org/10.1016/j.psicoe.2026.500187

Yılmaz, T., & Atalay Kabasakal, K. (2025). Comparison of statistical and machine learning approaches for predicting mathematical literacy: Evidence from PISA 2022 Türkiye. *Journal of Measurement and Evaluation in Education and Psychology, 16*(4), 241–263. https://doi.org/10.21031/epod.1782727

Yüksel, M., & Kayır, G. (2026). Determining the predictors of mathematics performance in Türkiye: Implications for low and high performing learners from PISA 2022. *Bayburt Eğitim Fakültesi Dergisi, 21*(49), 355–385. https://doi.org/10.35675/befdergi.1733554
