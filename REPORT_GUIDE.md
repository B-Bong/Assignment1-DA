# Submission & Pair Review Guide — Group A1

- **Course:** KIE4033 Exploratory Data Analytics — Assignment 1 (Theme 1: SDG 2 Zero Hunger)
- **Group:** Group A1
- **Members:** Justin Lau Jun Wei (`23005120`) & Bong Jiong Zhi (`23005094`)
- **Compiled Report:** `KIE4033_Asgn1_GroupA1.pdf` (`outputs/KIE4033_Asgn1_GroupA1.html`)
- **GitHub Repository:** https://github.com/B-Bong/Assignment1-DA

## Final Pre-Submission Checklist

1. **Verify Compiled PDF (`KIE4033_Asgn1_GroupA1.pdf`):**
   - Group A1, both student names and matric numbers (`Justin Lau Jun Wei 23005120`, `Bong Jiong Zhi 23005094`), and the GitHub repository link are stamped in the title banner on Page 1.

2. **Push Changes to GitHub:**
   - Verify your remote URL (`https://github.com/B-Bong/Assignment1-DA` is already linked in the report banner and Section 7).
   - Commit and push `analysis.py`, `Food_Security_Analysis.ipynb`, `KIE4033_Asgn1_GroupA1.pdf`, `README.md`, `data/`, and `outputs/` so your repository matches the submitted PDF.

## Rubric Coverage Summary (KIE4033 Assignment 1)

| Rubric Criterion (Weight) | Section in Report | Key Evidence Included |
|---|---|---|
| **Introduction (10%)** | Section 1 | SDG 2 Target 2.1 context, Sen's entitlement framing, Table 1 WDI indicator metadata, explicit Aim, 3 Objectives & 3 Research Questions |
| **Data Understanding & Preparation (15%)** | Section 2 | 266 -> 217 -> 130 sovereign audit, empirical proof of 2023–2025 centered FIES window (Table 2), zero-imputation missingness audit, regional $\chi^2$ test ($p=0.0056$), $\log_{10}$ preprocessing |
| **Exploratory Data Analysis (25%)** | Section 3 | Parametric & non-parametric stats (Table 3), marginal KDE/Q-Q diagnostics (Fig. 1), raw vs. $\log_{10}$ functional form (Fig. 2), Top/Bottom 15 extremes (Fig. 3), Income & Regional stratification (Table 4, Fig. 4) |
| **Statistical Analysis (25%)** | Section 4 | Shapiro-Wilk & Brown-Forsythe Levene assumption checks, Spearman $\rho=-0.7952$ (permutation $p=0.00005$, bootstrap CI), HC3 log-OLS & Theil-Sen slopes (Table 5), Kruskal-Wallis $H(3)=74.76$ + **6 Holm-Bonferroni post-hoc Mann-Whitney $U$ tests** (Table 6), standardized residuals, rank-gaps, Cook's $D$ & multi-window sensitivity (Table 7, Figs. 5–6) |
| **Discussion (15%)** | Section 5 | Integration of diminishing returns & regional attenuation, 4 structural mechanisms behind departures (enclave oil/mining GDP, Gini inequality, conflict/inflation, staple stabilization), methodological limitations |
| **Conclusion (5%)** | Section 6 | Direct numbered answers to RQ1–RQ3 and actionable SDG 2 policy implications |
| **Structure, Code & References (5%)** | Section 7 + Repo | Clean ~10-page typography, reproducible `analysis.py` & `Food_Security_Analysis.ipynb` (`SEED=4033`), 10 formal citations & GitHub URL |

## Recommended Pair Review Division

| Component | Justin Lau Jun Wei (`23005120`) | Bong Jiong Zhi (`23005094`) |
|---|---|---|
| Data Pipeline & Audits | Lead walkthrough of Sections 1–2 (`geography_audit.csv`, `coverage_by_year.csv`) | Verify missingness counts (`country_missingness_audit.csv`) & 3-year alignment |
| Exploratory Data Analysis | Lead univariate & income/regional comparisons (Figs. 1, 3, 4) | Lead bivariate functional form & diminishing returns (Fig. 2) |
| Statistical Inference & Sensitivity | Review assumption checks & Kruskal-Wallis / Holm post-hoc tests | Lead Spearman permutation/bootstrap, HC3 regression & departure diagnostics (Figs. 5, 6) |
| Final Verification | Proofread PDF formatting, citations & group details | Verify clean execution of `python analysis.py` and GitHub repository state |
