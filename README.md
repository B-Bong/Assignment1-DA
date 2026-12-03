# Economic Prosperity and Food Insecurity

KIE4033 Assignment 1 | Topic 1: SDG 2 (Zero Hunger)

## Start here

1. Extract this entire project ZIP; keep the folders together.
2. Install Python packages: `python -m pip install -r requirements.txt`.
3. Start Jupyter: `jupyter notebook`.
4. Open `Food_Security_Analysis.ipynb` inside this project folder. Read the explanations, then run cells in order.
5. Alternatively run `python analysis.py` from this folder. This recreates the CSV tables and PNG figures without Jupyter.

The notebook contains outputs from a verified run. No network download, account, API key or R installation is needed to reproduce the supplied analysis.

## Research scope

**Title:** Economic Prosperity and Food Insecurity: An Exploratory and Statistical Analysis Across Countries Worldwide.

**Problem:** National prosperity does not directly describe household access to food. This study examines whether economies with higher GDP per capita tend to have lower moderate or severe food insecurity. It describes association, not a causal effect of GDP.

**Objectives / research questions:**

1. Describe how the two indicators vary across included economies.
2. Estimate and statistically assess their monotonic association.
3. Examine sensitivity to timing choices and individual observations.

The geographical unit is a World Bank country/economy, including separately reported territories; it is not restricted to sovereign countries. Region and income classifications are those supplied with the frozen downloads, not necessarily historical classifications at the observation date.

## What the package contains

- `data/raw/`: the user's two original World Bank ZIP downloads, unchanged.
- `data/processed/analysis_ready.csv`: one row per complete economy in the primary analysis.
- `outputs/tables/`: geography and missingness audits, year coverage, summary statistics, correlation results and sensitivity results.
- `outputs/figures/`: distributions, GDP-food scatterplot, country ranking and descriptive regional boxplots.
- `outputs/run_manifest.json`: input SHA-256 hashes, sample counts, seeds and package versions.
- `REPORT_GUIDE.md`: report structure, interpretation prompts and division of work.
- `analysis.py`: executable analysis with teaching comments.
- `Food_Security_Analysis.ipynb`: the same workflow as a readable notebook.

## Timing decision: provisional interpretation must be disclosed

The public World Bank glossary says the food-insecurity series uses centered three-year averages (its example assigns 2014-2016 to 2015). The local ZIP's indicator note does not itself specify the three-year window. This first pass therefore **assumes** the 2024 label represents 2023-2025 and pairs it with the arithmetic mean of GDP per capita over those three years, requiring every GDP year to be available. Verify this convention for this particular data release before final submission. If its label convention differs, change the reference-period construction and rerun; do not call the current timing convention confirmed.

2025 GDP observations are used as supplied and may be provisional/revised. Same-year 2024 GDP is supplied as a sensitivity analysis, on the identical primary sample and on all available same-year pairs. These comparisons are not proof that the reference-period assumption is correct.

The latest food label is chosen to examine recent conditions, not to maximize statistical significance. Earlier years have more complete observations and their coverage is supplied for transparency.

## Initial verified results (conditional on this timing interpretation)

- 266 input geographical rows; 217 have a nonempty Region and are retained as candidate economies.
- 49 aggregate/unclassified rows excluded (see geography_audit.csv).
- 135 economies have 2024-labelled food-insecurity data.
- 133 have both food insecurity and same-year GDP; 130 have all three GDP years.
- Primary exclusions among 217 candidates: 55 missing food only, 27 missing food and period GDP, 5 incomplete GDP periods only.
- Spearman rho = -0.7952; paired-economy percentile bootstrap 95% CI approximately [-0.8464, -0.7205].
- Two-sided independence permutation test: 19,999 permutations, p = 0.00005 (the resolution floor; not zero).
- Same-year GDP on all 133 complete pairs: rho = -0.8039.
- Leave-one-out primary rho range approximately -0.8092 to -0.7906.

Interpretation: higher GDP per capita tends to accompany lower food insecurity among included economies. The global pooled pattern does not prove the same relationship within every region, establish causation, or imply a representative world-population estimate.

## Statistical reasoning and limitations

Primary analysis is rank-based Spearman association. Check the scatterplot for monotonicity, ties and unusual observations. Marginal normality is not required. A fixed-seed two-sided permutation test is used because the sample is below the very-large-sample regime discussed by SciPy. Re-pairing tests independence/exchangeability, a stronger null than merely zero correlation in all conceivable dependent distributions.

Paired bootstrap confidence intervals resample economies, not individual residents. Inference is conditional on treating economies as independent/exchangeable units. Geography, common shocks and trade create possible dependence. Nonrandom availability and uncertainty in modelled country estimates are not captured by these resampling methods.

No missing outcomes are filled; no genuine extreme observation is deleted. Leave-one-out results are diagnostics, not a way of selecting a preferred finding. Pearson on log GDP is descriptive only. Regional plots have no associated hypothesis test in this version; do not describe them as statistically significant differences.

## GitHub

Create a repository and upload this project with original data, scripts, notebook, requirements, and README. Replace team/group placeholders in the report. A repository has **not** been created or published automatically. Include your actual GitHub URL in the report. Preserve attribution to World Bank / FAO; check original data-use terms before redistribution. Do not claim this code was adapted from the RPubs example: this implementation was written for these inputs.

## References

- World Bank, World Development Indicators: https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD
- FAO via World Bank, food insecurity: https://data.worldbank.org/indicator/SN.ITK.MSFI.ZS
- Food-insecurity definitions and reference-period convention: https://databank.worldbank.org/metadataglossary/world-development-indicators/series/SN.ITK.MSFI.ZS
- GDP definitions: https://databank.worldbank.org/metadataglossary/world-development-indicators/series/NY.GDP.PCAP.PP.KD
- SciPy Spearman documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
- SciPy permutation documentation: https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html

The ZIPs state an update date of 2026-10-08. They are frozen source files; current web values may differ. Check your course policy for acknowledging AI assistance.
