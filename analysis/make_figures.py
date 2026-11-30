"""Figures for the ErkenDestek Data Research report (run after eda_pisa2022_tur.py)."""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT, FIG, DATA = (os.path.join(ROOT, d) for d in ("outputs", "figures", "data"))
R = json.load(open(os.path.join(OUT, "eda_results.json")))

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GREY, INK, INK2, GRID, AXIS = "#a6a6a6", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LEVEL2 = 420.07
PV = [f"PV{i}MATH" for i in range(1, 11)]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
    "figure.facecolor": "white"})


def source(ax, text="Source: OECD PISA 2022 database; authors' calculations (weighted, 10 PVs).",
           offset=-42):
    ax.annotate(text, xy=(0, 0), xycoords="axes fraction", xytext=(-40, offset),
                textcoords="offset points", fontsize=7.5, color=INK2, ha="left", va="top",
                annotation_clip=False)


LABELS = {
    "NEGSCLIM": "negative school climate", "WORKPAY": "works for pay", "WORKHOME": "household work / care",
    "EDUSHORT": "shortage of materials", "TARDYSD": "arriving late", "REPEAT": "repeated a grade",
    "SCHRISK": "school safety risks", "ANXMAT": "mathematics anxiety", "EXERPRAC": "exercise / sport",
    "BULLIED": "being bullied", "ABGMATH": "ability grouping (maths)", "ST001D01T": "grade",
    "STAFFSHORT": "staff shortage", "TEACHBEHA": "teacher behaviour hindering learning",
    "TEACHSUP": "teacher support", "COGACMCO": "cognitive activation: maths thinking",
    "STUDYHMW": "studying / homework", "MATHMOT": "more motivated in maths",
    "ICTSCH": "ICT available at school", "SCHSIZE": "school size",
    "ICTHOME": "ICT available outside school", "EXPO21ST": "exposure: maths reasoning tasks",
    "FEELSAFE": "feeling safe", "AGE": "age", "RELATST": "teacher-student relations",
    "MATHEASE": "maths seen as easier", "STRATIO": "student-teacher ratio",
    "GROSAGR": "growth mindset", "COGACRCO": "cognitive activation: reasoning",
    "BELONG": "sense of belonging", "PERSEVAGR": "perseverance", "FAMSUP": "family support",
    "SKIPPING": "skipped a class or day", "SDLEFF": "self-directed learning efficacy",
    "EXPOFA": "exposure: formal / applied maths", "MATHPREF": "prefers maths",
    "PAREDINT": "parental education (years)", "MACTIV": "maths extracurricular activities",
    "DISCLIM": "disciplinary climate", "MATHPERS": "effort & persistence in maths",
    "CURIOAGR": "curiosity", "MCLSIZE": "maths class size", "MATHEF21": "self-efficacy: reasoning tasks",
    "SCHSEL": "school selectivity", "HISEI": "parental occupational status",
    "FAMCON": "familiarity with maths concepts", "ESCS": "socio-economic status (ESCS)",
    "ICTRES": "ICT resources at home", "MATHEFF": "mathematics self-efficacy",
    "HOMEPOS": "home possessions"}


def flab(c):
    return f"{LABELS.get(c, c)}  [{c}]"


def pct(x, d=0):
    if d == 0 and 0 < x < 0.01:
        d = 1
    return f"{100 * x:.{d}f}%"


# 1 ------------------------------------------------------------ proficiency levels
lv = pd.read_csv(os.path.join(OUT, "proficiency_levels.csv"))
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(lv))
bw = 0.38
ax.axvspan(-0.5, 3.5, color="#f7f7f7", zorder=0)
ax.bar(x - bw / 2 - 0.01, lv.tur_share, bw, color=BLUE, label="Türkiye", zorder=2)
ax.bar(x + bw / 2 + 0.01, lv.oecd_avg_share, bw, color=GREY, label="OECD average", zorder=2)
for xi, v in zip(x, lv.tur_share):
    ax.text(xi - bw / 2, v + 0.004, pct(v), ha="center", va="bottom", fontsize=8, color=INK)
ax.set_xticks(x, ["<1c" if n == "Below 1c" else n for n in lv.level])
ax.set_xlabel("PISA mathematics proficiency level")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.grid(axis="x", visible=False)
ax.text(1.0, 0.205, f"Below Level 2 (SDG 4.1.1 'not proficient')\n"
        f"Türkiye {pct(R['tur_share_below_L2'], 1)} · OECD avg {pct(R['oecd_avg_share_below_L2'], 1)}",
        ha="center", va="top", fontsize=8.5, color=INK)
ax.set_title("Share of 15-year-olds at each mathematics level")
ax.legend(loc="upper right")
source(ax)
fig.savefig(os.path.join(FIG, "fig1_proficiency_levels.png"))
plt.close(fig)

# 2 ------------------------------------------------------------ score distribution
tr = pd.read_parquet(os.path.join(DATA, "pisa2022_tur_analysis.parquet"))
scores = tr[PV].to_numpy().ravel()
weights = np.repeat(tr["W_FSTUWT"].to_numpy(), len(PV)) / len(PV)
fig, ax = plt.subplots(figsize=(8, 3.8))
bins = np.arange(150, 801, 10)
h, e = np.histogram(scores, bins=bins, weights=weights)
h = h / h.sum()
cent = (e[:-1] + e[1:]) / 2
ax.bar(cent, h, width=9, color=np.where(cent < LEVEL2, ORANGE, BLUE), zorder=2)
ax.axvline(LEVEL2, color=INK, lw=1.2, ls="--", zorder=3)
ax.text(LEVEL2 - 6, h.max() * 1.02, f"Level 2 threshold = {LEVEL2}\nat risk (label 1)",
        ha="right", va="bottom", fontsize=8.5, color=INK)
ax.text(LEVEL2 + 6, h.max() * 1.02, "not at risk (label 0)", ha="left", va="bottom",
        fontsize=8.5, color=INK)
ax.set_ylim(0, h.max() * 1.22)
ax.set_xlabel("Mathematics score (all 10 plausible values pooled)")
ax.set_ylabel("Share of students")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.grid(axis="x", visible=False)
ax.set_title(f"Türkiye mathematics score distribution (mean {R['tur_mean_math']:.0f}, "
             f"SD {R['tur_sd_math']:.0f})")
source(ax)
fig.savefig(os.path.join(FIG, "fig2_score_distribution.png"))
plt.close(fig)

# 3 ------------------------------------------------------------ risk by subgroup
sub = pd.read_csv(os.path.join(OUT, "risk_by_subgroup.csv"))
sub = sub[sub.n >= 100].copy()
rename = {"Q1 (lowest)": "Q1 (lowest)", "Q4 (highest)": "Q4 (highest)"}
sub["group"] = sub.group.map(lambda g: "General (ISCED 344)" if g.startswith("344") else
                             "Vocational (ISCED 354)" if g.startswith("354") else g)
order = {"LOCATION": ["Small town", "Town", "City", "Large city", "Megacity"],
         "GRADE": ["Grade 9", "Grade 10"], "SECTOR": ["Public", "Private"],
         "GENDER": ["Female", "Male"], "PROGRAMME": ["General (ISCED 344)", "Vocational (ISCED 354)"],
         "ESCS_Q": ["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]}
layout = [[("ESCS_Q", "Socio-economic status (ESCS quartile)"), ("LOCATION", "School location")],
          [("PROGRAMME", "Programme"), ("GENDER", "Gender")],
          [("SECTOR", "School sector"), ("GRADE", "Grade (Grade 11, n = 32, not shown)")]]
nat = R["tur_share_below_L2"]
fig = plt.figure(figsize=(10, 6.6))
gs = fig.add_gridspec(3, 2, height_ratios=[5, 2, 2], hspace=0.65, wspace=0.75)
for r, row in enumerate(layout):
    for c, (g, title) in enumerate(row):
        ax = fig.add_subplot(gs[r, c])
        d = sub[sub.grouping == g].set_index("group").loc[order[g]].reset_index()
        y = np.arange(len(d))[::-1]
        ax.barh(y, d.share_below_L2, height=0.62, color=BLUE, zorder=2)
        ax.errorbar(d.share_below_L2, y, xerr=1.96 * d.se, fmt="none", ecolor=INK, lw=0.9,
                    capsize=2, zorder=3)
        for yi, v, s in zip(y, d.share_below_L2, d.se):
            ax.text(min(v + 1.96 * s + 0.015, 0.9), yi, pct(v), va="center", fontsize=8, color=INK)
        ax.axvline(nat, color=ORANGE, lw=1.1, ls="--", zorder=4)
        ax.set_yticks(y, [f"{s}  (n={n:,})" for s, n in zip(d.group, d.n)], fontsize=8)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
        ax.tick_params(axis="x", labelsize=8)
        ax.set_title(title, fontsize=9.5)
        ax.grid(axis="y", visible=False)
fig.suptitle("Who is below minimum mathematics proficiency in Türkiye?", x=0.01, y=1.0,
             ha="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.01, 0.955, f"Share below Level 2, with 95% confidence intervals (BRR + plausible-value "
         f"variance). Dashed line = national share ({pct(nat, 1)}).", fontsize=8.5, color=INK2)
fig.text(0.01, 0.0, "Source: OECD PISA 2022 database; authors' calculations (weighted, 10 PVs).",
         fontsize=7.5, color=INK2)
fig.savefig(os.path.join(FIG, "fig3_risk_by_subgroup.png"))
plt.close(fig)

# 4 + 5 ------------------------------------------------------- missingness & effect sizes
fv = pd.read_csv(os.path.join(OUT, "feature_vs_risk.csv"))
gcol = {"non-malleable": BLUE, "malleable (school/class)": ORANGE,
        "malleable (student)": AQUA, "out-of-school": GREY, "school-level": GREY}
glab = {"non-malleable": "Non-malleable (background)", "malleable (school/class)":
        "Malleable: school / classroom", "malleable (student)": "Malleable: student",
        "out-of-school": "Context (out-of-school / school-level)"}

d = fv.sort_values("pct_missing")
fig, ax = plt.subplots(figsize=(8, 0.17 * len(d) + 1.2))
ax.barh([flab(c) for c in d.feature], d.pct_missing / 100, color=[gcol[g] for g in d.group], height=0.65, zorder=2)
for yi, v in enumerate(d.pct_missing):
    ax.text(v / 100 + 0.005, yi, f"{v:.1f}%", va="center", fontsize=7.5, color=INK)
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("Share of Türkiye students with a missing value (unweighted)")
ax.tick_params(axis="y", labelsize=8)
ax.grid(axis="y", visible=False)
ax.set_title("Missing data by candidate feature")
handles = [plt.Rectangle((0, 0), 1, 1, color=gcol[k]) for k in glab]
ax.legend(handles, glab.values(), loc="lower right", fontsize=8)
source(ax, "Source: OECD PISA 2022 database; authors' calculations. STUBEHA (100% missing for "
           "Türkiye) not shown.", offset=-34)
fig.savefig(os.path.join(FIG, "fig4_missingness.png"))
plt.close(fig)

d = fv.sort_values("cohens_d_atrisk_vs_not")
fig, ax = plt.subplots(figsize=(8.5, 0.17 * len(d) + 1.4))
y = np.arange(len(d))
ax.hlines(y, 0, d.cohens_d_atrisk_vs_not, color=GRID, lw=2, zorder=1)
ax.scatter(d.cohens_d_atrisk_vs_not, y, s=46, c=[gcol[g] for g in d.group],
           edgecolors="white", linewidths=1.5, zorder=3)
ax.axvline(0, color=AXIS, lw=1)
ax.set_yticks(y, [flab(c) for c in d.feature], fontsize=7.5)
ax.set_xlabel("Standardised mean difference (Cohen's d): at-risk minus not-at-risk students")
ax.grid(axis="y", visible=False)
lim = np.abs(d.cohens_d_atrisk_vs_not).max() * 1.15
ax.set_xlim(-lim, lim)
ax.set_ylim(-1, len(d) + 0.8)
ax.text(-lim * 0.97, len(d) + 0.1, "lower among at-risk students", fontsize=8, color=INK2, va="center")
ax.text(lim * 0.97, len(d) + 0.1, "higher among at-risk students", fontsize=8, color=INK2,
        va="center", ha="right")
handles = [plt.Line2D([], [], marker="o", ls="", color=gcol[k], markersize=7) for k in glab]
ax.legend(handles, glab.values(), loc="lower right", fontsize=8)
ax.set_title("How at-risk students differ, feature by feature")
source(ax, offset=-34)
fig.savefig(os.path.join(FIG, "fig5_effect_sizes.png"))
plt.close(fig)

# 6 ------------------------------------------------------------ correlation heatmap
corr = pd.read_csv(os.path.join(OUT, "correlations.csv"), index_col=0)
cmap = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef",
                                                 "#f19a9a", "#c42f30"])
fig, ax = plt.subplots(figsize=(7.6, 6.6))
im = ax.imshow(corr.values, cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr)), corr.index, fontsize=8)
ax.grid(False)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        if i != j and abs(v) >= 0.3:
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(v) > 0.6 else INK)
cb = fig.colorbar(im, ax=ax, shrink=0.75)
cb.outline.set_visible(False)
cb.ax.tick_params(labelsize=8)
ax.set_title("Weighted correlations among key indices (|r| ≥ 0.30 labelled)")
source(ax, "Source: OECD PISA 2022 database; authors' calculations (W_FSTUWT, pairwise).",
       offset=-78)
fig.savefig(os.path.join(FIG, "fig6_correlations.png"))
plt.close(fig)

# 7 ------------------------------------------------------------ school-level risk
sr = pd.read_csv(os.path.join(OUT, "school_risk_rates.csv"))
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(sr.share_below_L2, bins=np.linspace(0, 1, 21), color=BLUE, edgecolor="white",
        linewidth=2, zorder=2)
ax.axvline(R["tur_share_below_L2"], color=ORANGE, lw=1.2, ls="--")
ax.text(R["tur_share_below_L2"] + 0.01, ax.get_ylim()[1] * 0.95,
        f"national {pct(R['tur_share_below_L2'], 1)}", color=ORANGE, fontsize=8, va="top")
ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
ax.set_xlabel("Share of a school's sampled students below Level 2")
ax.set_ylabel("Number of schools")
ax.grid(axis="x", visible=False)
ax.set_title(f"Risk is concentrated in schools (ICC of math score = {R['icc_math_score']:.2f})")
source(ax)
fig.savefig(os.path.join(FIG, "fig7_school_risk.png"))
plt.close(fig)

# 8 ------------------------------------------------------------ feasibility
fe = pd.read_csv(os.path.join(OUT, "feasibility_auc.csv"))
sets = list(dict.fromkeys(fe.feature_set))
models = list(dict.fromkeys(fe.model))
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(sets))
for k, (mname, col) in enumerate(zip(models, [BLUE, ORANGE])):
    d = fe[fe.model == mname].set_index("feature_set").loc[sets]
    xs = x + (k - 0.5) * 0.36
    ax.bar(xs, d.auc_mean, 0.34, color=col, label=mname, zorder=2)
    ax.errorbar(xs, d.auc_mean, yerr=[d.auc_mean - d.auc_min, d.auc_max - d.auc_mean],
                fmt="none", ecolor=INK, lw=1, capsize=2, zorder=3)
    for xi, v in zip(xs, d.auc_mean):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8, color=INK)
ax.set_xticks(x, sets)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("ROC-AUC (school-grouped 5-fold CV)")
ax.grid(axis="x", visible=False)
ax.legend(loc="upper left")
ax.set_title("Preliminary signal check: how well can each feature set flag risk?")
source(ax, "Source: OECD PISA 2022; authors' calculations. Bars = mean over 10 PVs, "
           "whiskers = min-max. Not tuned; not the final model.")
fig.savefig(os.path.join(FIG, "fig8_feasibility_auc.png"))
plt.close(fig)
print("figures written to", FIG)
