# ErkenDestek: early support for students at risk in mathematics

**Samsung Innovation Campus · AI Course (SIC AI 20) · Capstone, Group 15 · SDG 4 Quality Education**

**Team:** Semih Bekdaş · Umut Çağlar Çelik · Efe Kağan Önem

ErkenDestek ("early support") identifies 15-year-olds in Türkiye who are at risk of falling below **PISA Level 2 in mathematics**, the minimum-proficiency benchmark of **SDG indicator 4.1.1**. It uses explainable machine learning to separate the factors linked to that risk that schools can influence (anxiety, self-efficacy, disciplinary climate, belonging, truancy and others) from those they cannot (socio-economic status, gender, programme type). The planned outcome is a Streamlit "what-if" tool for teachers. All results describe associations in cross-sectional data, not causal effects.

## Key numbers (PISA 2022, Türkiye, our own weighted calculations)

| | |
|---|---|
| Students / schools | 7,250 / 196 (representing 933,402 15-year-olds) |
| Mean mathematics score | 453.15 (SE 1.59); OECD average 472 |
| **Below Level 2 (< 420.07)** | **38.7% (SE 0.95)**; OECD average 31.1% |
| Below Level 2 by programme | general 28.9% · vocational 66.7% |
| Below Level 2 by ESCS quartile | 53.3% (lowest) → 20.3% (highest) |
| Score variance between schools | 57% (intraclass correlation) |
| Students whose label changes across the 10 plausible values | 31.6% |
| Preliminary AUC, school-grouped CV (all / malleable only / ESCS only) | 0.84 / 0.78 / 0.65 |

## Deliverables

| Deliverable | Word file | Source (renders on GitHub) |
|---|---|---|
| Literature Review | [`reports/ErkenDestek_1_Literature_Review.docx`](reports/ErkenDestek_1_Literature_Review.docx) | [`src_md/01_Literature_Review.md`](src_md/01_Literature_Review.md) |
| Data Research | [`reports/ErkenDestek_2_Data_Research.docx`](reports/ErkenDestek_2_Data_Research.docx) | [`src_md/02_Data_Research.md`](src_md/02_Data_Research.md) |
| Technology Review | [`reports/ErkenDestek_3_Technology_Review.docx`](reports/ErkenDestek_3_Technology_Review.docx) | [`src_md/03_Technology_Review.md`](src_md/03_Technology_Review.md) |
| Concept Note and Implementation Plan | [`reports/ErkenDestek_Concept_Note_and_Implementation_Plan.docx`](reports/ErkenDestek_Concept_Note_and_Implementation_Plan.docx) | |
| Data Preparation and Model Exploration | [`reports/ErkenDestek_4_Data_Preparation_and_Model_Exploration.docx`](reports/ErkenDestek_4_Data_Preparation_and_Model_Exploration.docx) | code in [`modeling/`](modeling/) |

## Repository structure

```
analysis/        Python scripts: data extraction + weighted statistics, sensitivity checks, figures, report build
modeling/        Preparation, grouped cross-validation, models, evaluation and fairness code
tools/           Check that stops PISA microdata from being published
tests/           Automated tests (synthetic data, no PISA files needed)
.githooks/       pre-push hook that runs the microdata check
figures/         Charts used in the reports
outputs/         Result tables (CSV/JSON) behind every number in the reports
reports/         Final Word documents
src_md/          Markdown sources of the reports (+ Word style template)
data/            (not in git) Türkiye subset, school split and student-level predictions
```

## Reproducing the analysis

1. Download the PISA 2022 student and school questionnaire files (SPSS) from the OECD and unzip them into one folder: https://webfs.oecd.org/pisa2022/index.html (`STU_QQQ_SPSS.zip`, `SCH_QQQ_SPSS.zip`).
2. Use **Python 3.12** and install the requirements: `pip install -r requirements.txt`.
3. Run:
   ```bash
   python analysis/eda_pisa2022_tur.py <folder with the .SAV files>   # writes data/ and outputs/ (about 4 minutes)
   python analysis/sensitivity_check.py
   python analysis/make_figures.py
   python analysis/build_docs.py                                     # optional, needs pandoc
   ```

4. Train and evaluate the models (about 8 minutes on a laptop with 8 free cores):
   ```bash
   python -m modeling.prepare            # labels, feature sets, fixed split (39 hold-out schools)
   python -m modeling.train_baselines    # logistic regression
   python -m modeling.evaluate           # metrics, calibration and fairness of the baselines
   python -m modeling.train_trees        # random forest, XGBoost, LightGBM + comparison table
   python -m modeling.train_mlp          # multilayer perceptron
   python -m modeling.report_figures     # figures 10 and 11
   python -m pytest                      # tests
   ```
   Everyone must get the same split: compare the `sha256` value printed by `modeling.prepare` with `outputs/split_summary.json`.

The results in the Data Research report were produced with Python 3.11 and earlier package versions. With the versions now pinned, all population figures are identical and the preliminary AUC values differ by at most about 0.004.

Population estimates use the final student weight `W_FSTUWT`, standard errors use the 80 Fay BRR replicate weights combined with the between-plausible-value variance (Rubin's rules), and every statistic involving the mathematics score uses all ten plausible values.

## Before your first push: switch on the microdata check

Run this once on each computer, inside the repository:

```bash
git config core.hooksPath .githooks
```

From then on every `git push` is stopped if a commit contains raw data, student or school identifiers, weights or plausible values. To run the check by hand: `python tools/check_microdata.py`.

## Data source and licence

Programme for International Student Assessment (PISA), Organisation for Economic Co-operation and Development (OECD), Paris. *PISA 2022 Database*: https://www.oecd.org/en/data/datasets/pisa-2022-database.html

The PISA public-use-file terms of use state that the data must not be distributed or made available to third parties, and that only aggregated results that do not identify students or schools may be published. This repository therefore contains **no microdata**: no raw files, no Türkiye subset, and no school-level results with school IDs. It holds only code, aggregated tables and figures. Download the data yourself from the OECD and accept its terms.
