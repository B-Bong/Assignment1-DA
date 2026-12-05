# Economic Prosperity and Food Insecurity: An Exploratory and Statistical Analysis Across Countries Worldwide

**KIE4033 Exploratory Data Analytics — Assignment 1 | Theme 1: SDG 2 (Zero Hunger)**  
**Group A1:** Justin Lau Jun Wei (`23005120`) &bull; Bong Jiong Zhi (`23005094`)  
**GitHub Repository:** https://github.com/B-Bong/Assignment1-DA

**[View the interactive food security report](https://raw.githack.com/B-Bong/Assignment1-DA/main/outputs/KIE4033_Asgn1_GroupA1.html)**

---

## Project Overview

Achieving **UN Sustainable Development Goal 2 (Zero Hunger)** requires understanding how national macroeconomic output relates to household access to sufficient, nutritious food. Because national **GDP per capita** is an aggregate output mean rather than a direct measure of household disposable income, food affordability, or social safety-net coverage, this project investigates the cross-country relationship between economic prosperity and moderate or severe food insecurity worldwide using reproducible Exploratory Data Analysis (EDA) and statistical hypothesis testing in Python.

### Aim & Research Questions
- **Aim:** Examine the association between GDP per capita (PPP, constant 2021 international $) and the prevalence of moderate or severe food insecurity (%) across sovereign economies worldwide.
- **RQ1 (Distributions & Cross-Country Variation):** How do GDP per capita and moderate/severe food insecurity vary across countries, World Bank income groups, and geographic regions in the selected reporting period?
- **RQ2 (Association & Statistical Inference):** What is the direction, functional form, and strength of the association between GDP per capita and food insecurity, and is this association statistically significant?
- **RQ3 (Country Departures & Sensitivity):** Which countries depart substantially from the overall relationship, and how sensitive are the findings to influential observations and period-alignment choices?

---

## Repository Structure

```text
Assignment1-DA/
├── analysis.py                              # End-to-end reproducible data, EDA & statistical pipeline
├── Food_Security_Analysis.ipynb             # Executed Jupyter Notebook with inline tables & figures
├── KIE4033_Asgn1_GroupA1.pdf                # Compiled 10-page submission report (Group A1)
├── REPORT_GUIDE.md                          # Rubric mapping & pair review guide
├── requirements.txt                         # Python package dependencies
├── data/
│   ├── raw/                                 # Frozen World Bank WDI ZIP archives (updated 2026-10-08)
│   │   ├── API_NY.GDP.PCAP.PP.KD_DS2_en_csv_v2_260391.zip
│   │   └── API_SN.ITK.MSFI.ZS_DS2_en_csv_v2_2046.zip
│   └── processed/
│       └── analysis_ready.csv               # Clean merged dataset (n = 130 sovereign economies)
└── outputs/
    ├── KIE4033_Asgn1_GroupA1.html           # Self-contained print-ready HTML report source
    ├── run_manifest.json                    # SHA-256 hashes, versions, random seeds & headline metrics
    ├── figures/                             # Seven 300-DPI publication-grade visualizations
    │   ├── 03_01_distributions.png             # Marginal histograms, KDEs & Shapiro-Wilk Q-Q plots
    │   ├── 03_02_gdp_food_scatter.png          # Linear vs. log10 GDP scatter, HC3 OLS & local smooth
    │   ├── 03_03_country_ranking.png           # Top 15 highest & 15 lowest food-insecurity economies
    │   ├── 03_04_regional_boxplots.png         # Stratification across Income Groups & World Regions
    │   ├── 04_01_departures_and_influence.png  # Standardized residuals, departures & Cook's Distance
    │   └── 04_02_sensitivity_checks.png     # GDP timing and influence sensitivity
    └── tables/                              # 12 audit, summary, post-hoc & sensitivity CSV tables
        ├── geography_audit.csv
        ├── coverage_by_year.csv
        ├── country_missingness_audit.csv
        ├── missingness_by_group.csv
        ├── descriptive_statistics.csv
        ├── income_group_summary.csv
        ├── regional_descriptive_results.csv
        ├── correlation_results.csv
        ├── income_group_posthoc.csv
        ├── country_departures_and_influence.csv
        ├── leave_one_out_sensitivity.csv
        └── timing_sensitivity.csv
```

---

## Quick Start & Reproducibility

1. **Install dependencies:**
   ```bash
   python -m pip install -r requirements.txt
   ```
2. **Run the complete analysis pipeline** (rebuilds `data/processed/`, all 12 CSV tables, all 7 300-DPI figures, and `outputs/run_manifest.json`):
   ```bash
   python analysis.py
   ```
3. **Explore interactively in Jupyter:**
   ```bash
   jupyter notebook Food_Security_Analysis.ipynb
   ```

No live API key, internet connection, or external statistical software is required; all results are reproduced deterministically (`SEED = 4033`) from the frozen WDI archives in `data/raw/`.

---

## Verified Key Findings

- **Geographical & Missingness Audit:** Out of `266` WDI entries, `49` regional/income/demographic aggregates and unclassified rows are excluded, leaving `217` candidate economies (`193` UN member states + `24` territories/SARs). Exactly `130` sovereign UN states have complete primary observations (`55` lack 2024 food insecurity—including China and India; `27` lack both; `5` report 2024 food insecurity but lack complete 2023–2025 GDP: Afghanistan, Lebanon, UAE, South Sudan, and Yemen).
- **Verified 3-Year Reference Window:** In `SN.ITK.MSFI.ZS` (`2026-10-08` release), `0` individual economies report values in `2014` while country series start in `2015` (`2014–2016`), and country trajectories match FAO SOFI triennial annexes—confirming that the `2024` label represents the centered **`2023–2025`** window, aligned with 2023–2025 arithmetic mean PPP GDP per capita.
- **Univariate Skewness & Inequality (RQ1):** Raw GDP per capita spans a **128.5-fold range** ($1,049 in Burundi to $134,813 in Singapore; median $18,236 vs. mean $27,957; skewness = 1.59; Shapiro-Wilk $W = 0.841, p = 1.51 \times 10^{-10}$). Moderate/severe food insecurity spans **1.0% (Belarus) to 88.1% (Sierra Leone)** (median 19.4% vs. mean 27.3%; IQR = 31.8 pp; $W = 0.882, p = 9.20 \times 10^{-9}$).
- **Monotonic Association & Semi-Elasticity (RQ2):**
  - **Primary Spearman's $\rho = -0.7952$**; two-sided 19,999-permutation $p = 0.00005$ (resolution floor); paired-economy percentile bootstrap 95% CI **$[-0.8464, -0.7205]$**; Kendall's $\tau_b = -0.5921$.
  - **Log-Linear OLS with HC3 Robust SEs:** $\widehat{\text{FIES}} = 184.48 - 37.26 \log_{10}(\text{GDP}_{\text{PPP}})$ ($\text{SE}_{\text{HC3}} = 2.43, p = 8.74 \times 10^{-31}, R^2 = 0.6480$), corroborated by non-parametric **Theil-Sen** slope ($-33.99$ pp per 10-fold GDP, 95% CI $[-39.03, -29.23]$).
  - **Income-Group Kruskal-Wallis & Post-Hoc Tests:** Rejecting homoscedasticity via Brown-Forsythe Levene ($W = 17.61, p = 1.32 \times 10^{-9}$), Kruskal-Wallis confirms strong stratification across World Bank income groups ($H(3) = 74.76, p = 4.08 \times 10^{-16}, \varepsilon^2 = 0.580$), with **all 6 Holm-Bonferroni pairwise Mann-Whitney $U$ comparisons significant at $\alpha = 0.05$** (medians: Low `61.1%` > Lower-middle `43.7%` > Upper-middle `19.6%` > High `8.9%`).
- **Departures & Sensitivity (RQ3):**
  - **Over-insecure departures:** Angola (`+37.7 pp`), Nigeria (`+37.4 pp`), Sierra Leone (`+33.7 pp`), Haiti (`+27.5 pp`), Kenya (`+27.6 pp`), Eswatini (`+26.9 pp`), Botswana (`+26.3 pp`), and oil-booming Guyana (`+62` rank gap).
  - **Food-resilient departures:** Mali (`-34.7 pp`), Kyrgyz Republic (`-33.3 pp`, `-72` rank gap), Indonesia (`-25.3 pp`, `-66` rank gap), Tajikistan (`-23.5 pp`), Mongolia (`-22.2 pp`), Thailand (`-47` rank gap), and Belarus (`-47` rank gap).
  - **Robustness:** Leave-One-Out $\rho \in [-0.8092, -0.7906]$; simultaneous exclusion of all 8 high-Cook's-$D$ ($D_i > 4/n$) economies yields $\rho = -0.7963$ ($n = 122$); same-year 2024 GDP yields $\rho = -0.8039$ ($n = 133$); historical 2021–2023 centered windows yield $\rho \in [-0.8391, -0.8281]$.

---

## Data Attribution & References

- **GDP per capita, PPP (constant 2021 international $):** World Bank International Comparison Program (ICP), World Development Indicators (`NY.GDP.PCAP.PP.KD`), https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD
- **Prevalence of moderate or severe food insecurity (%):** Food and Agriculture Organization of the United Nations (FAO), via World Bank WDI (`SN.ITK.MSFI.ZS`), https://data.worldbank.org/indicator/SN.ITK.MSFI.ZS
- **WDI Metadata Glossary:** https://databank.worldbank.org/metadataglossary/world-development-indicators/series/SN.ITK.MSFI.ZS
