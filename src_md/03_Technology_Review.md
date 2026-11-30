---
title: "ErkenDestek — Technology Review"
subtitle: "Tools for an explainable, fair and deployable at-risk model on PISA 2022 Türkiye data"
author: "Group 15 · Semih Bekdaş, Umut Çağlar Çelik, Efe Kağan Önem · Samsung Innovation Campus, AI Course, SDG 4 Capstone"
date: "30 November 2026"
---

# 1. Introduction

ErkenDestek builds a classifier that flags 15-year-olds in Türkiye who are likely to be below PISA Level 2 in mathematics (SDG indicator 4.1.1). SHAP explanations separate malleable from non-malleable factors, and a "what-if" web tool lets teachers explore the results. The pipeline has six layers: reading survey data, estimating population statistics, training models, explaining them, checking fairness and calibration, and deploying an interactive app.

**Why a technology review matters here.** Our data are small: 7,250 students and about 45 features. Every candidate model trains in seconds on a laptop, so compute is not the constraint. The real risks are correctness and usability:

- **Plausible values.** PISA gives ten plausible values per student, and no machine-learning library knows how to use them.
- **Survey weights.** Population figures need sampling weights and replicate weights.
- **School clustering.** Students in the same school are similar, so random cross-validation can be optimistic.
- **Interpretation.** SHAP values can be misread as causal effects.
- **Fairness.** Missing at-risk students more often in one group would undermine the SDG 4.5 equity goal.
- **Hosting.** Free hosting options changed in 2025–2026.

Choosing tools that handle these issues, and knowing where they fall short, decides whether the project produces trustworthy results.

**Relevance to the project goal.** The review answers four practical questions for a team of three students with laptops, free Google Colab, zero budget and eight weeks:

1. Which tools should we use at each layer?
2. Which alternatives did we reject, and why?
3. Where have similar tools been used successfully?
4. What do we have to build or customize ourselves?

Software versions, licences and hosting limits were checked on PyPI, CRAN and official documentation on 30 November 2026.

# 2. Technology overview

## 2.1 Data access and survey statistics

**pyreadstat** (v1.3.8, Apache-2.0) is a Python wrapper around the ReadStat C library. It reads SPSS, Stata and SAS files into pandas DataFrames, keeps variable and value labels, converts user-defined missing codes to missing values, and can read selected columns or chunks of very large files. It is the standard way to read survey data in Python. We used it to read 138 columns of the 2.1 GB PISA student file in 16 seconds. `pandas.read_spss` is a thin wrapper around it but loses the metadata object, and R's **haven** package offers the same functionality in R.

**pandas** (v3.1, BSD-3) and **Apache Parquet** via **pyarrow** (v26.0, Apache-2.0) store the Türkiye subset as a typed, compressed 2.3 MB file. **Polars** (v2.2, MIT) is faster on multi-gigabyte data, but that advantage is irrelevant at our size, and the rest of the ecosystem (scikit-learn, SHAP, Streamlit) expects pandas.

**Large-scale-assessment software** computes statistics correctly with plausible values and replicate weights:

- **IEA IDB Analyzer** (v5.0, free, Windows) is a point-and-click tool that generates SPSS, SAS or R code.
- The R packages **intsvy** (v2.9; Caro & Biecek, 2017), **EdSurvey** (v4.0.7), **BIFIEsurvey** (v3.8), **RALSA** (v1.7.3; Mirazchiyski, 2021) and OECD's own **Rrepest** (v1.6.14) wrap the same estimators.
- **repest** is the Stata equivalent; Stata itself is commercial.

These tools are used by OECD analysts, national centres and education researchers to produce official PISA figures. **No mature Python package does this.** Package names that appear in some tutorials ("pisatools", "pypisa") do not exist on PyPI, and the generic survey package `svy` (v0.37, beta) does not document Fay's replication or plausible-value pooling.

## 2.2 Classical machine learning and gradient boosting

**scikit-learn** (v1.9.1, BSD-3; Pedregosa et al., 2011) is the general-purpose ML library for Python. It provides the logistic-regression baseline, random forests (Breiman, 2001), histogram gradient boosting and an MLP. It also provides pipelines that fit imputation and scaling inside each fold, school-grouped cross-validation (`GroupKFold`, `StratifiedGroupKFold`), weighted metrics, calibration tools and permutation importance. It is the most widely used ML library in education research and teaching.

Gradient-boosted decision trees build an ensemble of small trees, each correcting the errors of the previous ones. Three libraries dominate:

- **XGBoost** (v3.4.1, Apache-2.0; Chen & Guestrin, 2016) adds regularization and sparsity-aware splits that learn where missing values should go. It supports sample weights, a class-imbalance parameter (`scale_pos_weight`), monotonic constraints and built-in TreeSHAP (`pred_contribs=True`).
- **LightGBM** (v4.7.0, MIT; Ke et al., 2017) grows trees leaf-wise on histogram-binned features. With gradient-based sampling and feature bundling, the authors report training up to 20 times faster than conventional boosting at similar accuracy. It also handles missing values and computes SHAP values natively.
- **CatBoost** (v1.2.10, Apache-2.0; Prokhorenkova et al., 2018) uses ordered boosting to avoid target leakage and has the best native handling of categorical variables.

All three are standard in Kaggle competitions and industry, and they are the most common models in recent ML studies on PISA (Djekourmane et al., 2026; Eren & Niksarlı, 2026; Huang et al., 2024).

## 2.3 Deep learning for tabular data

- **Multilayer perceptron (MLP).** The simplest deep-learning option is scikit-learn's `MLPClassifier`, which supports sample weights since version 1.7. **PyTorch** (v2.15) and **Keras 3** (v3.15) offer full control (dropout, embeddings, weighted losses) at the cost of much more code.
- **Architectures designed for tables.** **TabNet** (Arik & Pfister, 2021) uses sequential attention to select features. **FT-Transformer** (Gorishniy et al., 2021) turns each feature into a token for a Transformer.
- **TabPFN** (Hollmann et al., 2023, 2025) is a different kind of model: a foundation model pre-trained on millions of synthetic datasets that predicts in a single forward pass without training. It is designed for small tables, up to 10,000 rows in its Nature version, which is exactly our size. Newer versions (2.5 and later) carry non-commercial licences and need a GPU for datasets of our size.

## 2.4 Explainability and what-if analysis

**SHAP** (v0.54.1, MIT) assigns each feature a share of an individual prediction based on Shapley values (Lundberg & Lee, 2017). Its TreeExplainer computes exact values quickly for tree ensembles and adds interaction values (Lundberg et al., 2020). It produces global importance (beeswarm), single-student explanations (waterfall) and dependence plots. It is the most widely used explanation method in health, finance and education. The alternatives are:

- **LIME** (Ribeiro et al., 2016) fits local linear surrogates. It is unstable and has had no release since 2020.
- **Permutation importance** (Fisher et al., 2019) is model-agnostic and simple, but unreliable with correlated features.
- **Partial dependence and ICE plots** (Friedman, 2001; Goldstein et al., 2015) show how predictions change with one feature. An ICE curve is a static version of our what-if slider.
- **DiCE** (Mothilal et al., 2020) generates counterfactual explanations ("what would have to change for this student to leave the risk group?") and can lock immutable features such as gender.
- **InterpretML's Explainable Boosting Machine (EBM)** (Nori et al., 2019) is a glass-box additive model whose per-feature shape functions are exact, with no post-hoc approximation.

## 2.5 Fairness, calibration and tuning

**Fairlearn** (v0.15.0, MIT; Weerts et al., 2023) computes any metric separately for sensitive groups through `MetricFrame` (with sample weights), reports demographic-parity and equalized-odds differences, and offers mitigation methods such as threshold post-processing. **AIF360** (v0.6.1, Apache-2.0; Bellamy et al., 2019) offers more than 70 metrics and many mitigation algorithms, but its last release was in April 2024 and its data abstraction is heavier.

Scikit-learn provides the rest of the toolkit:

- **Calibration.** `CalibratedClassifierCV` (with school-grouped folds, otherwise calibration leaks school information), calibration curves and the Brier score check whether a predicted risk of 0.7 really means about 70% (Niculescu-Mizil & Caruana, 2005).
- **Decision threshold.** `TunedThresholdClassifierCV` chooses a threshold that meets a recall target.

**Optuna** (v5.1.0, MIT; Akiba et al., 2019) searches hyperparameters with a Tree-structured Parzen Estimator and can prune unpromising trials. **MLflow** (v3.18) tracks experiments, but it is more than a small team needs.

## 2.6 Dashboard and deployment

Several Python frameworks turn a model into an interactive web app:

- **Streamlit** (v1.67.0, Apache-2.0) turns a Python script into a web app. Every widget interaction re-runs the script, and caching keeps the model in memory.
- **Gradio** (v6.32.0) is function-centred and popular for ML demos on Hugging Face.
- **Plotly Dash** (v4.5) uses callbacks and gives fine layout control.
- **Shiny for Python** (v1.9) brings R Shiny's reactive model to Python.

For hosting, there are four main options in late 2026:

- **Hugging Face Spaces.** Spaces still offer free "CPU Basic" hardware (2 vCPU, 16 GB RAM; the app sleeps after 48 hours without visitors). However, the built-in Streamlit option was removed on 30 April 2025, so Streamlit apps now need the Docker template. Since mid-2026, the official documentation says that "Gradio and Docker Spaces run on compute and require a paid plan to create". Only static Spaces stay free for everyone, plus up to two Gradio Spaces on ZeroGPU for free accounts in good standing (Hugging Face, 2026).
- **Streamlit Community Cloud.** Free deployment from a GitHub repository (about 2.7 GB RAM; apps sleep after 12 hours without traffic) (Streamlit, 2026).
- **stlite.** Runs Streamlit entirely in the browser through WebAssembly (Pyodide), so it can be served from a free static Space or GitHub Pages.
- **Posit Connect Cloud.** Hosts Streamlit, Dash and Shiny apps on a free plan.

Development runs on **Google Colab** (free; the 2026.01 runtime uses Python 3.12) and **GitHub**.

# 3. Relevance to our project

*Table 1. Project challenges and the tools that address them.*

| Challenge in ErkenDestek | Tool(s) | How it helps |
|----------------------------------|------------------------------|------------------------------------|
| Read a 2.1 GB international SPSS file and keep Türkiye | pyreadstat + pandas + Parquet | Column selection and missing-code handling; the working file shrinks to 2.3 MB |
| Correct population figures (e.g. "38.7% below Level 2") with standard errors | Our own Python function (Fay BRR + Rubin's rules); one planned cross-check in R `intsvy`/`Rrepest` | Already reproduces the official OECD mean (453.15, SE 1.59) exactly |
| Label differs across 10 plausible values for 31.6% of students | Custom loop over PVs around any scikit-learn-compatible model | One model and one evaluation per PV; report mean and range |
| School clustering (57% of score variance between schools) | `GroupKFold` / `StratifiedGroupKFold` with `groups = CNTSCHID` | Models are always tested on schools they have not seen |
| Non-linear, mixed-quality questionnaire features with missing values | XGBoost, LightGBM, scikit-learn HistGradientBoosting | Native missing-value handling, sample weights, strong accuracy on tabular data |
| Course requirement for a deep-learning model | scikit-learn `MLPClassifier` (optionally TabPFN as a benchmark) | Minimal extra code; same API and pipeline as the other models |
| Separate malleable from non-malleable factors | SHAP (TreeExplainer), grouped SHAP, three feature sets | Global and per-student explanations; grouped values avoid splitting credit between correlated indices |
| Missing an at-risk student is the costly error | `TunedThresholdClassifierCV`, calibration tools | Choose a threshold for recall ≥ 0.80; check that risks are calibrated |
| Equal treatment of girls and boys, and of ESCS quartiles | Fairlearn `MetricFrame` | Weighted recall, false-positive rate and calibration by group |
| A tool teachers can try | Streamlit on Streamlit Community Cloud | Slider-based what-if page in a few days of work, free hosting |

Our own preliminary analysis supports these choices. With school-grouped cross-validation on all ten PV labels, an untuned histogram-gradient-boosting model reached AUC 0.841 with all features, against 0.825 for logistic regression. With malleable features only, it reached 0.779 against 0.735. Boosting therefore helps most where relationships are non-linear, which is exactly the malleable-factor analysis at the heart of the project.

# 4. Comparison and evaluation

## 4.1 Models

*Table 2. Model families compared (suitability for ErkenDestek on a 1–5 scale).*

| Tool | Cost / licence | Ease of use | Scalability | Performance on our type of data | Main weakness for us | Suitability |
|--------------|------------|----------|-----------|--------------------|---------------------|------------|
| Logistic regression (scikit-learn) | Free, BSD-3 | Very high | High | Strong baseline (our check: AUC 0.825 with all features) | Needs imputation and scaling; misses non-linearity | 5 (baseline) |
| Random forest (scikit-learn) | Free, BSD-3 | High | Medium | Good; usually slightly below boosting | Larger models; importance biased with correlated features (Strobl et al., 2007) | 4 |
| XGBoost | Free, Apache-2.0 | Medium | High (GPU) | State of the art on medium tabular data | Many hyperparameters; needs Python ≥ 3.12 | 5 |
| LightGBM | Free, MIT | Medium | Very high | State of the art; very fast | Leaf-wise growth overfits small data unless constrained | 5 |
| CatBoost | Free, Apache-2.0 | High (good defaults) | High | Strong, robust | Main advantage (categoricals) matters little for numeric PISA indices | 4 |
| MLP (scikit-learn) | Free, BSD-3 | High | Medium | Usually trails boosting on tables | No dropout or embeddings; needs scaling | 4 (required) |
| TabNet / FT-Transformer | Free | Low | Needs GPU | No consistent advantage over boosting | Slowed maintenance (TabNet); overkill for 7,000 rows | 2 |
| TabPFN | Code free; newer weights non-commercial | High (no training) | GPU advised | Best on ≤10,000 rows in its own benchmark; on PISA 2022 Türkiye, AUC .818 vs .812 for XGBoost (n.s.) | Licence; GPU; no sample-weight support in released models; expensive explanations | 3 (optional) |

**What the benchmark evidence says.**

- **Trees lead on medium-sized tables.** Grinsztajn et al. (2022) tested 45 datasets of about 10,000 rows. Tree-based models stayed ahead of deep learning, because neural networks struggle with uninformative features and irregular functions, both typical of questionnaire data.
- **XGBoost beat the deep models.** Shwartz-Ziv and Armon (2022) found that XGBoost outperformed TabNet and other deep models, even on the datasets those models were proposed with, and needed far less tuning.
- **Tuning matters more than the model family.** McElfresh et al. (2023) compared 19 algorithms on 176 datasets and concluded that light tuning of a boosted-tree model matters more than choosing between neural networks and trees.
- **Foundation models are the exception.** The TabArena benchmark found that tabular foundation models are strongest on small datasets (Erickson et al., 2025), and TabPFN outperformed tuned ensembles on datasets of up to 10,000 samples (Hollmann et al., 2025).
- **PISA Türkiye confirms this.** On the same data as ours, TabPFN beat XGBoost by only .006 AUC, a non-significant difference (Eren & Niksarlı, 2026).

We therefore make XGBoost and LightGBM the main models, keep logistic regression as a serious baseline, run the MLP to satisfy the course requirement, and treat TabPFN as an optional benchmark.

## 4.2 Explainability, fairness and survey statistics

*Table 3. Supporting tools compared.*

| Tool | Purpose | Cost / licence | Ease of use | Maintenance | Main weakness | Suitability |
|---------------|---------------|------------|-----------|--------------|---------------------|------------|
| SHAP (TreeExplainer) | Local and global explanations | Free, MIT | High | Very active (Oct 2026) | Splits credit among correlated features; not causal | 5 |
| Permutation importance / PDP / ICE | Global checks, what-if curves | Free (scikit-learn) | High | Active | Unreliable with correlated features | 4 |
| EBM (InterpretML) | Glass-box comparison model | Free, MIT | High | Active | Sometimes slightly less accurate | 4 |
| DiCE | Counterfactuals with locked features | Free, MIT | Medium | Last release Jul 2025 | Can produce unrealistic profiles; slower | 3 |
| LIME | Local surrogates | Free, BSD-2 | Medium | No release since 2020 | Unstable explanations | 2 |
| Fairlearn | Group metrics, mitigation | Free, MIT | High | Active (Oct 2026) | Mitigation can cost accuracy | 5 |
| AIF360 | Broad fairness toolkit | Free, Apache-2.0 | Medium–low | Last release Apr 2024 | Heavier data structures | 3 |
| Optuna | Model tuning | Free, MIT | High | Active (Nov 2026) | Can overfit cross-validation without a held-out set | 5 |
| Own Python BRR + Rubin function | Population statistics with PVs | Free | Medium (must be written and tested) | — | Must be validated once | 5 |
| R intsvy / Rrepest | Reference PISA estimates | Free, GPL-2 / MIT | Medium (R) | 2024 / Jun 2026 | Separate language | 4 (check) |
| IEA IDB Analyzer | Official GUI tool | Free | High (GUI) | v5.0 | Windows only; outside the Python pipeline | 2 |

## 4.3 Dashboard and hosting

*Table 4. App frameworks and hosting compared.*

| Option | Cost | Ease of use | Scalability | Fit with what-if sliders + SHAP | Status / limits (Nov 2026) | Suitability |
|---------------|------------|------------|-------------|------------------|------------------|------------|
| Streamlit | Free, Apache-2.0 | Very high | Moderate | Excellent (`st.slider`, cached model, plots) | Active (v1.67, Nov 2026) | 5 |
| Gradio | Free, Apache-2.0 | Very high | Moderate (queueing) | Good, weaker for multi-page dashboards | Active | 3 |
| Plotly Dash | Free, MIT | Medium–low | High | Excellent but verbose | Active | 3 |
| Shiny for Python | Free, MIT | Medium | High | Good | Active | 3 |
| **Streamlit Community Cloud** | Free | Very high (deploy from GitHub) | Low–moderate (~2.7 GB RAM) | Full Python (shap, xgboost 3.x) | Sleeps after 12 h idle | **5** |
| Hugging Face Docker Space | PRO plan, USD 9/month | Medium (Dockerfile) | Moderate (16 GB RAM) | Full Python | Paid plan required to create since mid-2026 | 2 |
| Static HF Space + stlite | Free | Medium | Runs in the visitor's browser | Partial: no `shap` package; older xgboost (2.1.4) | Slow first load | 3 (fallback) |
| Posit Connect Cloud | Free plan | High | Moderate | Full Python | Free-plan limits not confirmed | 3 |

**Evaluation.** Our proposal planned Streamlit on Hugging Face Spaces. That route is no longer free for new apps, so we switch the primary deployment to **Streamlit Community Cloud** and keep **stlite on a static Hugging Face Space** as a free fallback. For the fallback, the per-student explanations will come from XGBoost's native `pred_contribs` output rather than the `shap` package, which is not available in the browser. If a team member already has a Hugging Face PRO account, the original plan remains possible.

# 5. Use cases and examples

## 5.1 The same tools on PISA and TIMSS

- **Eren and Niksarlı (2026)** classified all 7,250 PISA 2022 Türkiye students as below or above Level 2 with TabPFN, XGBoost, LightGBM, random forests, stacking and logistic regression. TabPFN reached AUC .818 and XGBoost .812; logistic regression trailed by only .026. This is the direct benchmark for our model.
- **Yildirim et al. (2026)** used Boruta and mutual-information feature selection, random forests and conditional SHAP, PDP, ICE and ALE plots for the same binary target on PISA 2018 Türkiye. Twenty selected features performed as well as all 62.
- **Huang et al. (2024)** combined XGBoost and TreeSHAP (beeswarm, dependence, waterfall and force plots) on 34,495 East Asian students in PISA 2022 (R² = .60), a good template for reporting SHAP results.
- **Trejo-Macotela et al. (2026)** trained logistic regression, random forests, XGBoost, LightGBM and CatBoost on all PISA 2022 students and audited fairness. CatBoost reached AUC .94, and a demographic-parity ratio of 1.40 between boys and girls revealed bias despite gender's low importance. This shows why a fairness tool belongs in the stack.
- **Delprato (2026)** explained a stacking model with SHAP for Level 1 versus Level 2 classification in ten Latin American countries.
- **Erduran et al. (2026)** used one model per plausible value, sampling weights and school-grouped cross-validation on PISA 2022 Türkiye (academic resilience). ExtraTrees beat logistic regression only slightly (PR-AUC .332 vs .302). It is a working example of the survey-aware pipeline we plan.

## 5.2 Deployed early-warning systems in education

- **Wisconsin Dropout Early Warning System (DEWS).** A statewide ensemble of statistical and ML models chosen by ROC-AUC produces risk scores for more than 225,000 students in grades 6–9 (Knowles, 2015). A later evaluation found that the scores rank students accurately, but the system's effect on graduation was small and uncertain. Simple school-level information targeted students about as well as individual risk scores (Perdomo et al., 2023). Accuracy alone does not create impact.
- **Purdue Course Signals.** Traffic-light alerts were built from grades, effort and prior academic data (Arnold & Pistilli, 2012). Its claimed retention gains were later criticized as a selection effect, a reminder not to make causal claims from observational data (Straumsheim, 2013).
- **Chicago Freshman On-Track indicator.** A transparent rule (enough credits and at most one core-course failure in grade 9) predicted graduation better than test scores or background (Allensworth & Easton, 2005). It shows that a simple, transparent model can rival complex ones, which is the role of our logistic baseline.
- **Georgia State University GPS Advising.** Daily monitoring against hundreds of risk flags was paired with 42 additional advisers. Most of the cost was staff, not software (NPR, 2016). Prediction only helps if someone acts on it.
- **Türkiye, MEB.** In 2022 the Ministry announced an early-warning and tracking system for students at risk of dropping out (MEB, 2022). Its ODAP project (2022–2024, 50 pilot schools in 14 provinces) included early-warning work on attendance and dropout (MEB OGM, n.d.), and news reports describe a further pilot under the EKİP attendance programme. Public sources do not show whether these systems use machine learning. ErkenDestek is a research prototype on anonymous PISA data, not an operational tool.

## 5.3 SHAP and Streamlit in decision-support apps

- **Health, Alzheimer's disease.** Govindarajan et al. (2025) deployed a gradient-boosting model with SHAP explanations as an interactive Streamlit app. Its architecture is the same as ours.
- **Health, COVID-19.** Fabrizzio et al. (2023) built a Streamlit app to predict intensive-care admission for COVID-19 patients. They reported its modest accuracy (AUC 0.67) honestly and found Streamlit a feasible way to present research results.
- **Public-sector training.** NHS analyst training programmes in the UK teach Streamlit for interactive models.

We found no deployed public SHAP dashboard for PISA data. This is part of the gap ErkenDestek fills.

# 6. Gaps and research opportunities

*Table 5. Limitations of the tools and the customizations we will build.*

| # | Gap | Why it matters | Customization in ErkenDestek |
|-----|-------------------------|------------------------------|----------------------------------------|
| 1 | No ML library understands plausible values | The label changes across PVs for 31.6% of students | Loop over the ten PVs; report mean and range of every metric; final model = average of the ten PV-specific models' predicted probabilities |
| 2 | Survey weights are not automatic | Unweighted metrics describe the sample, not Türkiye's students | Pass `W_FSTUWT` as `sample_weight` to training (as a sensitivity check) and to every metric; compare weighted and unweighted training |
| 3 | No Python package for PISA standard errors | Population claims need uncertainty | Our own Fay-BRR + Rubin function (already written and checked against official figures); one cross-check in R `intsvy` |
| 4 | Default cross-validation ignores schools | Optimistic scores and leakage | `StratifiedGroupKFold` by `CNTSCHID`, with a held-out set of schools for the final estimate |
| 5 | SHAP splits credit among correlated features and is not causal | ESCS vs HOMEPOS (r = .76); self-efficacy vs anxiety | Use ESCS or its components, not both; grouped SHAP for the affective block; state the TreeSHAP variant; "association, not cause" wording everywhere |
| 6 | What-if sliders can create unrealistic students | Off-distribution inputs give meaningless predictions | Restrict sliders to the 5th–95th percentile in Türkiye; lock non-malleable features; show a warning far from real profiles |
| 7 | Some features encode prior achievement | Programme type and FAMCON can inflate performance | Report models with and without them |
| 8 | Free hosting changed | Hugging Face Docker/Gradio Spaces need a paid plan; free apps sleep | Streamlit Community Cloud as primary, stlite fallback; open the app before demos; small model files (XGBoost JSON, LightGBM text) |
| 9 | Version and serialization fragility | Pickled models break across versions | Pin versions in `requirements.txt`; save models in native formats; Python 3.12 |
| 10 | Deep learning on small data | An MLP will probably trail boosting | Present it honestly as a replication of benchmark findings |
| 11 | PISA microdata may not be redistributed | The public-use-file terms forbid sharing the data with third parties | Keep raw and derived student-level files out of GitHub and out of the app bundle; publish only aggregated results and the trained model; give a download script instead |

**Research opportunities.** Three improvements go beyond standard tools:

1. **Plausible-value-aware ML.** Training one model per PV and pooling predictions is simple, and recent studies show it is practical (Erduran et al., 2026; Hamid et al., 2026; Liu & Dai, 2026). A cleaner alternative is to stack all ten PV labels with weights divided by ten, keeping each student's copies in the same fold. We can compare both.
2. **Temporal validation.** PISA 2025 data were released in September 2026. Testing the 2022 model on the 2025 Türkiye sample would show whether the risk profile is stable over time, something no prior Türkiye study has done.
3. **Fairness at the threshold.** Fairness results depend on the cut-score and the metric (Le Quy et al., 2023). We can report equal-opportunity gaps and ABROCA (Gardner et al., 2019) at two thresholds.

# 7. Conclusion

**Key takeaways.**

1. For a dataset of 7,250 students, the difficult part is statistical correctness and responsible interpretation, not compute.
2. **Gradient-boosted trees (XGBoost, LightGBM) are the right main models.** The benchmark literature and our own check agree; logistic regression is a strong baseline; deep learning is unlikely to win; TabPFN is an interesting but restricted benchmark.
3. **No standard tool handles plausible values, survey weights and school clustering together**, so we write a small custom layer and validate it. It already reproduces the official OECD figures exactly.
4. **SHAP and Fairlearn are mature, free and well documented.** They make the malleable-factor analysis and the fairness audit feasible, but their outputs must be framed as associations.
5. **Deployment needs a change of plan.** Hugging Face no longer offers free Streamlit or Docker Spaces, so we will deploy on Streamlit Community Cloud with a free stlite fallback.

*Table 6. Recommended technology stack.*

| Layer | Primary choice | Backup / optional |
|------------------------|------------------------------------------|----------------------------------|
| Data access | pyreadstat 1.3.8, pandas 3.1, Parquet (pyarrow) | — |
| Survey statistics | Own Fay-BRR + Rubin function | R intsvy / Rrepest for validation |
| Models | scikit-learn 1.9.1 (logistic regression, random forest, MLP), XGBoost 3.4.1, LightGBM 4.7.0 | CatBoost 1.2.10; TabPFN (benchmark only) |
| Tuning and validation | Optuna 5.1.0, StratifiedGroupKFold | — |
| Explanations | SHAP 0.54.1, PDP/ICE | EBM (InterpretML 0.7.8), DiCE |
| Fairness and calibration | Fairlearn 0.15.0, scikit-learn calibration | AIF360 |
| App and hosting | Streamlit 1.67 on Streamlit Community Cloud | stlite on a static Hugging Face Space |
| Development | Google Colab (Python 3.12), GitHub | Kaggle notebooks |

**How these tools benefit the project.** The stack is entirely free and runs on student laptops and Colab. It follows the best-performing approach in both the benchmark literature and the closest PISA studies. It adds the statistical layer most ML studies on PISA leave out. Together, these tools let us deliver what the literature review identified as missing: honest performance estimates on unseen schools, a measure of how much risk is linked to factors schools can influence, a fairness audit, and a working tool that teachers can try.

# References

Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A next-generation hyperparameter optimization framework. In *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining* (pp. 2623–2631). https://doi.org/10.1145/3292500.3330701

Allensworth, E. M., & Easton, J. Q. (2005). *The on-track indicator as a predictor of high school graduation*. Consortium on Chicago School Research. https://consortium.uchicago.edu/publications/track-indicator-predictor-high-school-graduation

Arik, S. Ö., & Pfister, T. (2021). TabNet: Attentive interpretable tabular learning. *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(8), 6679–6687. https://doi.org/10.1609/aaai.v35i8.16826

Arnold, K. E., & Pistilli, M. D. (2012). Course Signals at Purdue: Using learning analytics to increase student success. In *Proceedings of the 2nd International Conference on Learning Analytics and Knowledge* (pp. 267–270). https://doi.org/10.1145/2330601.2330666

Bellamy, R. K. E., Dey, K., Hind, M., Hoffman, S. C., Houde, S., Kannan, K., Lohia, P., Martino, J., et al. (2019). AI Fairness 360: An extensible toolkit for detecting and mitigating algorithmic bias. *IBM Journal of Research and Development, 63*(4/5), 4:1–4:15. https://doi.org/10.1147/JRD.2019.2942287

Breiman, L. (2001). Random forests. *Machine Learning, 45*(1), 5–32. https://doi.org/10.1023/A:1010933404324

Caro, D. H., & Biecek, P. (2017). intsvy: An R package for analyzing international large-scale assessment data. *Journal of Statistical Software, 81*(7). https://doi.org/10.18637/jss.v081.i07

Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 785–794). https://doi.org/10.1145/2939672.2939785

Delprato, M. (2026). Identifying the post-pandemic determinants of low performing students in Latin America through interpretable machine learning methods. *Engineering Applications of Artificial Intelligence, 179*, Article 115154. https://doi.org/10.1016/j.engappai.2026.115154

Djekourmane, D., Zhang, W., Aziku, M., Wu, D., & Zhang, Y. (2026). Using machine learning to predict student mathematics performance in six East Asian countries: Evidence from PISA 2022. *Frontiers in Psychology, 17*, Article 1840049. https://doi.org/10.3389/fpsyg.2026.1840049

Erduran, M., Kuzu Demir, E. B., & Demir, K. (2026). Explainable machine learning analysis of academic resilience among disadvantaged students in Türkiye using Programme for International Student Assessment 2022 data. *Discover Education, 5*, Article 825. https://doi.org/10.1007/s44217-026-02089-2

Eren, B., & Niksarlı, T. (2026). Benchmarking and interpreting a tabular foundation model for PISA 2022 mathematical literacy. *International Journal of Assessment Tools in Education, 13*(3), 957–977. https://doi.org/10.21449/ijate.1856645

Erickson, N., Purucker, L., Tschalzev, A., Holzmüller, D., Desai, P. M., Salinas, D., & Hutter, F. (2025). TabArena: A living benchmark for machine learning on tabular data. In *Advances in Neural Information Processing Systems 38* (Datasets and Benchmarks Track). https://arxiv.org/abs/2506.16791

Fabrizzio, G. C., Erdmann, A. L., & Oliveira, L. M. (2023). Web app for prediction of hospitalisation in intensive care unit by covid-19. *Revista Brasileira de Enfermagem, 76*(6), e20220740. https://doi.org/10.1590/0034-7167-2022-0740

Fisher, A., Rudin, C., & Dominici, F. (2019). All models are wrong, but many are useful: Learning a variable's importance by studying an entire class of prediction models simultaneously. *Journal of Machine Learning Research, 20*(177), 1–81. https://jmlr.org/papers/v20/18-760.html

Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *The Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451

Gardner, J., Brooks, C., & Baker, R. (2019). Evaluating the fairness of predictive student models through slicing analysis. In *Proceedings of the 9th International Conference on Learning Analytics & Knowledge* (pp. 225–234). https://doi.org/10.1145/3303772.3303791

Goldstein, A., Kapelner, A., Bleich, J., & Pitkin, E. (2015). Peeking inside the black box: Visualizing statistical learning with plots of individual conditional expectation. *Journal of Computational and Graphical Statistics, 24*(1), 44–65. https://doi.org/10.1080/10618600.2014.907095

Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. In *Advances in Neural Information Processing Systems 34* (pp. 18932–18943). https://proceedings.neurips.cc/paper/2021/hash/9d86d83f925f2149e9edb0ac3b49229c-Abstract.html

Govindarajan, R., Thirunadanasikamani, K., Napa, K. K., Sathya, S., Murugan, J. S., & Priya, K. G. C. (2025). Development of an explainable machine learning model for Alzheimer's disease prediction using clinical and behavioural features. *MethodsX, 15*, 103491. https://doi.org/10.1016/j.mex.2025.103491

Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? In *Advances in Neural Information Processing Systems 35* (Datasets and Benchmarks Track, pp. 507–520). https://doi.org/10.52202/068431-0037

Hamid, O. A., Singh, D., Qamar, F., & Bakar, A. A. (2026). A survey-aware evaluation protocol for feature selection in educational data mining: Variable-length particle swarm optimisation benchmarked on PISA 2018. *Applied System Innovation, 9*(11), Article 228. https://doi.org/10.3390/asi9110228

Hollmann, N., Müller, S., Eggensperger, K., & Hutter, F. (2023). TabPFN: A transformer that solves small tabular classification problems in a second. In *International Conference on Learning Representations*. https://openreview.net/forum?id=cp5PvcI6w8_

Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T., & Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature, 637*(8045), 319–326. https://doi.org/10.1038/s41586-024-08328-6

Huang, Y., Zhou, Y., Chen, J., & Wu, D. (2024). Applying machine learning and SHAP method to identify key influences on middle-school students' mathematics literacy performance. *Journal of Intelligence, 12*(10), Article 93. https://doi.org/10.3390/jintelligence12100093

Hugging Face. (2026). *Spaces overview* [Documentation]. https://huggingface.co/docs/hub/spaces-overview (accessed 30 November 2026)

Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30* (pp. 3146–3154). https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree

Knowles, J. E. (2015). Of needles and haystacks: Building an accurate statewide dropout early warning system in Wisconsin. *Journal of Educational Data Mining, 7*(3), 18–67. https://doi.org/10.5281/zenodo.3554725

Le Quy, T., Nguyen, T. H., Friege, G., & Ntoutsi, E. (2023). Evaluation of group fairness measures in student performance prediction problems. In *Machine Learning and Principles and Practice of Knowledge Discovery in Databases: ECML PKDD 2022 Workshops* (pp. 119–136). Springer. https://doi.org/10.1007/978-3-031-23618-1_8

Liu, L., & Dai, R. (2026). Explainable AI for predicting and interpreting mathematics achievement: A cross-national analysis of PISA 2018. *Large-scale Assessments in Education, 14*, Article 46. https://doi.org/10.1186/s40536-026-00320-y

Lundberg, S. M., Erion, G., Chen, H., DeGrave, A., Prutkin, J. M., Nair, B., Katz, R., Himmelfarb, J., Bansal, N., & Lee, S.-I. (2020). From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence, 2*(1), 56–67. https://doi.org/10.1038/s42256-019-0138-9

Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30*. https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html

McElfresh, D., Khandagale, S., Valverde, J., Prasad C, V., Feuer, B., Hegde, C., Ramakrishnan, G., Goldblum, M., & White, C. (2023). When do neural nets outperform boosted trees on tabular data? In *Advances in Neural Information Processing Systems 36* (Datasets and Benchmarks Track). https://arxiv.org/abs/2305.02997

Millî Eğitim Bakanlığı [MEB]. (2022, December 16). *Bakan Özer: Erken uyarı ve takip sistemiyle kayıt dışı öğrenci kalmayacak*. https://www.meb.gov.tr/bakan-ozer-erken-uyari-ve-takip-sistemiyle-kayit-disi-ogrenci-kalmayacak/haber/28490/tr

Millî Eğitim Bakanlığı Ortaöğretim Genel Müdürlüğü [MEB OGM]. (n.d.). *Ortaöğretimde devam ve okullaşma oranlarının artırılması teknik destek projesi (ODAP)*. https://ogm.meb.gov.tr/www/ortaogretimde-devam-ve-okullasma-oranlarinin-artirilmasi-teknik-destek-projesi/icerik/2392

Mirazchiyski, P. V. (2021). RALSA: The R analyzer for large-scale assessments. *Large-scale Assessments in Education, 9*, 21. https://doi.org/10.1186/s40536-021-00114-4

Mothilal, R. K., Sharma, A., & Tan, C. (2020). Explaining machine learning classifiers through diverse counterfactual explanations. In *Proceedings of the 2020 Conference on Fairness, Accountability, and Transparency* (pp. 607–617). https://doi.org/10.1145/3351095.3372850

Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. In *Proceedings of the 22nd International Conference on Machine Learning* (pp. 625–632). https://doi.org/10.1145/1102351.1102430

Nori, H., Jenkins, S., Koch, P., & Caruana, R. (2019). *InterpretML: A unified framework for machine learning interpretability* (arXiv:1909.09223). arXiv. https://arxiv.org/abs/1909.09223

NPR. (2016, October 30). *How one university used big data to boost graduation rates*. https://www.npr.org/sections/ed/2016/10/30/499200614/how-one-university-used-big-data-to-boost-graduation-rates

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html

Perdomo, J. C., Britton, T., Hardt, M., & Abebe, R. (2023). *Difficult lessons on social prediction from Wisconsin public schools* (arXiv:2304.06205). arXiv. https://arxiv.org/abs/2304.06205

Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. In *Advances in Neural Information Processing Systems 31*. https://proceedings.neurips.cc/paper/2018/file/14491b756b3a51daac41c24863285549-Paper.pdf

Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). "Why should I trust you?": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135–1144). https://doi.org/10.1145/2939672.2939778

Shwartz-Ziv, R., & Armon, A. (2022). Tabular data: Deep learning is not all you need. *Information Fusion, 81*, 84–90. https://doi.org/10.1016/j.inffus.2021.11.011

Straumsheim, C. (2013, November 11). Student retention software comes under microscope. *Times Higher Education*. https://www.timeshighereducation.com/news/student-retention-software-comes-under-microscope/2008904.article

Streamlit. (2026). *Streamlit Community Cloud documentation*. https://docs.streamlit.io/deploy/streamlit-community-cloud (accessed 30 November 2026)

Strobl, C., Boulesteix, A.-L., Zeileis, A., & Hothorn, T. (2007). Bias in random forest variable importance measures: Illustrations, sources and a solution. *BMC Bioinformatics, 8*, 25. https://doi.org/10.1186/1471-2105-8-25

Trejo-Macotela, F. R., González-Peralta, M. F., Godínez-Flores, G. C., & Olivares-Escorza, M. (2026). Artificial intelligence, academic resilience, and gender equity in education systems: Ethical challenges, predictive bias, and governance implications. *Education Sciences, 16*(4), Article 605. https://doi.org/10.3390/educsci16040605

Weerts, H., Dudík, M., Edgar, R., Jalali, A., Lutz, R., & Madaio, M. (2023). Fairlearn: Assessing and improving fairness of AI systems. *Journal of Machine Learning Research, 24*(257), 1–8. https://jmlr.org/papers/v24/23-0389.html

Yildirim, U. H., Kayhan Atilgan, Y., & Turfan, D. (2026). Understanding students' mathematical achievement through feature selection and machine learning: Evidence from PISA 2018. *Revista de Psicodidáctica (English ed.), 31*(2), Article 500187. https://doi.org/10.1016/j.psicoe.2026.500187

**Software (official documentation, versions checked 30 November 2026):** pyreadstat 1.3.8 (https://github.com/Roche/pyreadstat); pandas 3.1 (https://pandas.pydata.org); scikit-learn 1.9.1 (https://scikit-learn.org); XGBoost 3.4.1 (https://xgboost.readthedocs.io); LightGBM 4.7.0 (https://lightgbm.readthedocs.io); CatBoost 1.2.10 (https://catboost.ai); SHAP 0.54.1 (https://shap.readthedocs.io); InterpretML 0.7.8 (https://interpret.ml); Fairlearn 0.15.0 (https://fairlearn.org); Optuna 5.1.0 (https://optuna.org); Streamlit 1.67.0 (https://streamlit.io); Gradio 6.32.0 (https://gradio.app); TabPFN 10.3.0 (https://github.com/PriorLabs/TabPFN); stlite (https://github.com/whitphx/stlite); R intsvy 2.9 and Rrepest 1.6.14 (https://cran.r-project.org).
