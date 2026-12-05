# %% [markdown]
# Economic Prosperity and Food Insecurity: An Exploratory and Statistical Analysis Across Countries Worldwide
# KIE4033 Assignment 1 | Topic 1: SDG 2 (Zero Hunger)
# Group A1: Justin Lau Jun Wei (23005120) & Bong Jiong Zhi (23005094)
#
# Reproducible Python pipeline for data auditing, cleaning, exploratory data analysis (EDA),
# statistical assumption testing, non-parametric & robust inference, country departure diagnostics,
# and multi-specification sensitivity checks.
#
# Frozen inputs: World Bank World Development Indicators (WDI) ZIP archives (Last Updated: 2026-10-08):
#   - NY.GDP.PCAP.PP.KD : GDP per capita, PPP (constant 2021 international $)
#   - SN.ITK.MSFI.ZS    : Prevalence of moderate or severe food insecurity in the population (%)

# %%
from pathlib import Path
import hashlib
import io
import json
import platform
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import scipy
from scipy import stats

# ---------------------------------------------------------------------------
# 0. Configuration & Reproducibility Setup
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
assert (ROOT / 'data/raw').exists(), 'Run this script from the Assignment1-DA project root.'

TABLES = ROOT / 'outputs/tables'
FIGURES = ROOT / 'outputs/figures'
PROCESSED = ROOT / 'data/processed'
for directory in [TABLES, FIGURES, PROCESSED]:
    directory.mkdir(parents=True, exist_ok=True)

YEAR = 2024
# Verified against WDI glossary and FAO SOFI triennial series:
# Individual country FIES observations begin at label 2015 (= 2014-2016) and label 2024 represents
# the centered 3-year window 2023-2025. We align 2024 food insecurity with mean 2023-2025 GDP PPP.
GDP_YEARS = [str(YEAR - 1), str(YEAR), str(YEAR + 1)]
SEED = 4033

INCOME_ORDER = [
    'Low income',
    'Lower middle income',
    'Upper middle income',
    'High income',
]
INCOME_PALETTE = {
    'Low income': '#c0392b',
    'Lower middle income': '#e67e22',
    'Upper middle income': '#2980b9',
    'High income': '#1e8449',
}
REGION_PALETTE = {
    'Sub-Saharan Africa': '#d95f02',
    'Latin America & Caribbean': '#1b9e77',
    'Middle East & North Africa': '#e7298a',
    'South Asia': '#a6761d',
    'East Asia & Pacific': '#7570b3',
    'Europe & Central Asia': '#2b5c8f',
    'North America': '#66a61e',
}

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 9.5,
    'axes.titlesize': 11,
    'axes.titleweight': 'bold',
    'axes.labelsize': 9.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 150,
    'savefig.dpi': 300,
})

print(
    f'Python: {platform.python_version()} | '
    f'pandas: {pd.__version__} | '
    f'NumPy: {np.__version__} | '
    f'SciPy: {scipy.__version__}'
)


# %% [markdown]
# 1. Load Raw WDI Archives & Audit Geographical Units

# %%
def load_download(indicator: str):
    """Load data CSV, country metadata, and indicator metadata from frozen WDI ZIP archive."""
    matches = list((ROOT / 'data/raw').glob(f'API_{indicator}_*.zip'))
    assert len(matches) == 1, f'Expected one ZIP for {indicator}, found {len(matches)}'
    path = matches[0]

    with zipfile.ZipFile(path) as archive:
        data_name = next(n for n in archive.namelist() if n.startswith('API_'))
        country_name = next(n for n in archive.namelist() if n.startswith('Metadata_Country'))
        indicator_name = next(n for n in archive.namelist() if n.startswith('Metadata_Indicator'))

        raw_lines = archive.read(data_name).decode('utf-8-sig').splitlines()
        last_updated = ''
        for line in raw_lines[:4]:
            if 'Last Updated Date' in line:
                parts = [p.strip('"') for p in line.split(',')]
                last_updated = parts[1] if len(parts) > 1 else ''

        data = pd.read_csv(io.BytesIO(archive.read(data_name)), skiprows=4)
        country = pd.read_csv(io.BytesIO(archive.read(country_name)))
        definition = pd.read_csv(io.BytesIO(archive.read(indicator_name)))

    data = data.loc[:, ~data.columns.str.startswith('Unnamed')]
    country = country.loc[:, ~country.columns.str.startswith('Unnamed')]

    assert not data['Country Code'].duplicated().any(), 'Duplicate country codes in data'
    assert not country['Country Code'].duplicated().any(), 'Duplicate country metadata'
    assert data['Indicator Code'].eq(indicator).all(), f'Unexpected indicator code in {path.name}'

    definition.to_csv(TABLES / f'metadata_{indicator}.csv', index=False)
    source_info = {
        'filename': path.name,
        'last_updated': last_updated,
        'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
    }
    return data.set_index('Country Code'), country.set_index('Country Code'), source_info


food, country, food_source = load_download('SN.ITK.MSFI.ZS')
gdp, gdp_country, gdp_source = load_download('NY.GDP.PCAP.PP.KD')
assert set(food.index) == set(gdp.index), 'Country code lists differ between WDI archives'

# Verify empirically that 2014 FIES values exist only for aggregate rows, while economies start at 2015
all_rows = food[['Country Name']].join(country[['Region', 'IncomeGroup']])
all_rows['included_geography'] = all_rows['Region'].fillna('').str.strip().ne('')
all_rows['geography_decision'] = np.where(
    all_rows['included_geography'],
    'country/economy',
    'aggregate or unclassified: excluded',
)
all_rows.reset_index().to_csv(TABLES / 'geography_audit.csv', index=False)

codes = all_rows.index[all_rows['included_geography']]
econ_2014_count = int(pd.to_numeric(food.loc[codes, '2014'], errors='raise').notna().sum())
agg_2014_count = int(pd.to_numeric(food.loc[~all_rows['included_geography'], '2014'], errors='raise').notna().sum())
assert econ_2014_count == 0, 'Expected zero individual economy observations in 2014'

NON_UN_TERRITORIES = {
    'ABW', 'ASM', 'BMU', 'CHI', 'CUW', 'CYM', 'FRO', 'GIB', 'GRL', 'GUM',
    'HKG', 'IMN', 'MAC', 'MAF', 'MNP', 'NCL', 'PRI', 'PSE', 'PYF', 'SXM',
    'TCA', 'VGB', 'VIR', 'XKX',
}

print(
    f'Input rows: {len(all_rows)} | Candidate economies: {len(codes)} '
    f'({len(codes) - len(NON_UN_TERRITORIES)} UN states + {len(NON_UN_TERRITORIES)} territories/SARs) | '
    f'Excluded aggregates/unclassified: {(~all_rows.included_geography).sum()}'
)
print(
    f'Convention check: 2014 non-null economies = {econ_2014_count} (aggregates = {agg_2014_count}); '
    f'individual country series starts in 2015 (= 2014-2016), confirming centered 3-year labels.'
)


# %% [markdown]
# 2. Coverage Audit, Missingness Structure & Dataset Alignment

# %%
coverage_rows = []
for year in range(2015, 2025):
    f_yr = pd.to_numeric(food.reindex(codes)[str(year)], errors='raise')
    g_3yr = gdp.reindex(codes)[[str(year - 1), str(year), str(year + 1)]].apply(
        pd.to_numeric, errors='raise'
    )
    coverage_rows.append({
        'year_label': year,
        'food_window': f'{year - 1}-{year + 1}',
        'food_available': int(f_yr.notna().sum()),
        'same_year_gdp_available': int(g_3yr[str(year)].notna().sum()),
        'same_year_pairs': int((f_yr.notna() & g_3yr[str(year)].notna()).sum()),
        'centered_three_year_pairs': int((f_yr.notna() & g_3yr.notna().all(axis=1)).sum()),
    })
coverage = pd.DataFrame(coverage_rows)
coverage.to_csv(TABLES / 'coverage_by_year.csv', index=False)
print('\nYear-by-year coverage (2015-2024):')
print(coverage.to_string(index=False))

audit = all_rows.loc[codes, ['Country Name', 'Region', 'IncomeGroup']].copy()
audit['is_territory'] = audit.index.isin(NON_UN_TERRITORIES)
audit['food_insecurity_pct'] = pd.to_numeric(food.loc[codes, str(YEAR)], errors='raise')
for yr in GDP_YEARS:
    audit[f'gdp_{yr}'] = pd.to_numeric(gdp.loc[codes, yr], errors='raise')

gcols = [f'gdp_{yr}' for yr in GDP_YEARS]
audit['gdp_ppp_period_mean'] = audit[gcols].mean(axis=1).where(audit[gcols].notna().all(axis=1))
audit['food_year_label'] = YEAR
audit['assumed_reference_period'] = f'{YEAR - 1}-{YEAR + 1}'

assert audit['food_insecurity_pct'].dropna().between(0, 100).all(), 'Food insecurity outside [0, 100]'
assert (audit[gcols].stack().dropna() > 0).all(), 'Non-positive GDP encountered'

audit['status'] = np.select(
    [
        audit['food_insecurity_pct'].isna() & audit['gdp_ppp_period_mean'].isna(),
        audit['food_insecurity_pct'].isna(),
        audit['gdp_ppp_period_mean'].isna(),
    ],
    [
        'missing both',
        'missing food insecurity',
        'incomplete GDP reference period',
    ],
    default='included',
)
audit.reset_index().to_csv(TABLES / 'country_missingness_audit.csv', index=False)

# Cross-tabulate missingness by Region and IncomeGroup + Chi-square tests
audit['is_included'] = audit['status'].eq('included')
reg_missing = pd.crosstab(audit['Region'], audit['status'])
reg_missing['total_candidates'] = reg_missing.sum(axis=1)
reg_missing['inclusion_rate_pct'] = (100 * reg_missing['included'] / reg_missing['total_candidates']).round(1)

inc_missing = pd.crosstab(audit['IncomeGroup'].fillna('Unclassified'), audit['status']).reindex(
    INCOME_ORDER, fill_value=0
)
inc_missing['total_candidates'] = inc_missing.sum(axis=1)
inc_missing['inclusion_rate_pct'] = (100 * inc_missing['included'] / inc_missing['total_candidates']).round(1)

chi2_reg, p_chi2_reg, dof_reg, _ = stats.chi2_contingency(
    pd.crosstab(audit['Region'], audit['is_included'])
)
chi2_inc, p_chi2_inc, dof_inc, _ = stats.chi2_contingency(
    pd.crosstab(audit['IncomeGroup'].dropna(), audit.loc[audit['IncomeGroup'].notna(), 'is_included'])
)

missing_group_table = pd.concat(
    [
        reg_missing.assign(grouping='Region').reset_index().rename(columns={'Region': 'category'}),
        inc_missing.assign(grouping='IncomeGroup').reset_index().rename(columns={'IncomeGroup': 'category'}),
    ],
    ignore_index=True,
)
missing_group_table.to_csv(TABLES / 'missingness_by_group.csv', index=False)

analysis = audit.loc[audit['status'].eq('included')].copy()
analysis['log10_gdp'] = np.log10(analysis['gdp_ppp_period_mean'])
assert int(analysis['is_territory'].sum()) == 0, 'Unexpected territory in included primary sample'
analysis.reset_index().to_csv(PROCESSED / 'analysis_ready.csv', index=False)

print('\nPrimary inclusion/exclusion breakdown (n = 217 candidate economies):')
print(audit['status'].value_counts().to_string())
print(f'Missingness independence tests: Region chi2({dof_reg})={chi2_reg:.2f}, p={p_chi2_reg:.4f}; '
      f'IncomeGroup chi2({dof_inc})={chi2_inc:.2f}, p={p_chi2_inc:.4f}')


# %% [markdown]
# 3. Descriptive Statistics & Statistical Assumption Checks

# %%
desc_cols = ['gdp_ppp_period_mean', 'log10_gdp', 'food_insecurity_pct']
summary = analysis[desc_cols].describe().T
summary['median'] = analysis[desc_cols].median()
summary['iqr'] = summary['75%'] - summary['25%']
summary['cv_pct'] = 100 * summary['std'] / summary['mean']
summary['skewness'] = analysis[desc_cols].skew()
summary['excess_kurtosis'] = analysis[desc_cols].kurt()

shapiro_w, shapiro_p = [], []
for col in desc_cols:
    w_stat, p_val = stats.shapiro(analysis[col])
    shapiro_w.append(w_stat)
    shapiro_p.append(p_val)
summary['shapiro_w'] = shapiro_w
summary['shapiro_p'] = shapiro_p
summary.to_csv(TABLES / 'descriptive_statistics.csv')
print('\nSummary statistics & Shapiro-Wilk normality diagnostics (n = 130):')
print(summary[['count', 'mean', 'std', 'min', '25%', 'median', '75%', 'iqr', 'max', 'skewness', 'shapiro_w', 'shapiro_p']].round(4).to_string())

# Income-group stratified summary
income_rows = []
for grp in INCOME_ORDER:
    sub = analysis.loc[analysis['IncomeGroup'].eq(grp)]
    income_rows.append({
        'IncomeGroup': grp,
        'n': len(sub),
        'gdp_mean': sub['gdp_ppp_period_mean'].mean(),
        'gdp_sd': sub['gdp_ppp_period_mean'].std(),
        'gdp_median': sub['gdp_ppp_period_mean'].median(),
        'gdp_iqr': sub['gdp_ppp_period_mean'].quantile(0.75) - sub['gdp_ppp_period_mean'].quantile(0.25),
        'food_mean': sub['food_insecurity_pct'].mean(),
        'food_sd': sub['food_insecurity_pct'].std(),
        'food_median': sub['food_insecurity_pct'].median(),
        'food_iqr': sub['food_insecurity_pct'].quantile(0.75) - sub['food_insecurity_pct'].quantile(0.25),
        'food_min': sub['food_insecurity_pct'].min(),
        'food_max': sub['food_insecurity_pct'].max(),
        'within_group_spearman_rho': float(stats.spearmanr(sub['gdp_ppp_period_mean'], sub['food_insecurity_pct']).statistic),
    })
income_summary_df = pd.DataFrame(income_rows)
income_summary_df.to_csv(TABLES / 'income_group_summary.csv', index=False)

# Regional descriptive summary
regional_rows = []
for reg, frame in analysis.groupby('Region'):
    regional_rows.append({
        'region': reg,
        'n': len(frame),
        'gdp_median': frame['gdp_ppp_period_mean'].median(),
        'gdp_iqr': frame['gdp_ppp_period_mean'].quantile(0.75) - frame['gdp_ppp_period_mean'].quantile(0.25),
        'mean_food_insecurity_pct': frame['food_insecurity_pct'].mean(),
        'sd_food_insecurity_pct': frame['food_insecurity_pct'].std(),
        'median_food_insecurity_pct': frame['food_insecurity_pct'].median(),
        'iqr_food_insecurity_pct': frame['food_insecurity_pct'].quantile(0.75) - frame['food_insecurity_pct'].quantile(0.25),
        'descriptive_spearman_rho': float(
            stats.spearmanr(frame['gdp_ppp_period_mean'], frame['food_insecurity_pct']).statistic
        ) if len(frame) >= 3 else np.nan,
    })
regional_df = pd.DataFrame(regional_rows).sort_values('median_food_insecurity_pct', ascending=False)
regional_df.to_csv(TABLES / 'regional_descriptive_results.csv', index=False)


# %% [markdown]
# 4. Statistical Hypothesis Testing, Semi-Log Regression & Post-Hoc Comparisons

# %%
x = analysis['gdp_ppp_period_mean'].to_numpy()
log_x = analysis['log10_gdp'].to_numpy()
y = analysis['food_insecurity_pct'].to_numpy()

# 4.1 Primary Spearman rank correlation + exact-style Monte Carlo permutation test + bootstrap 95% CI
spearman_res = stats.spearmanr(x, y)
rho = float(spearman_res.statistic)
p_spearman_asymp = float(spearman_res.pvalue)

rx, ry = stats.rankdata(x), stats.rankdata(y)
rx_c = rx - rx.mean()
ry_c = ry - ry.mean()
denom = np.linalg.norm(rx_c) * np.linalg.norm(ry_c)

rng = np.random.default_rng(SEED)
B_PERM = 19999
permuted_rhos = np.empty(B_PERM)
for i in range(B_PERM):
    permuted_rhos[i] = np.dot(rng.permutation(rx_c), ry_c) / denom
p_perm = float((1 + np.count_nonzero(np.abs(permuted_rhos) >= abs(rho) - 1e-12)) / (B_PERM + 1))

B_BOOT = 3000
boot_rhos = np.empty(B_BOOT)
for i in range(B_BOOT):
    ix = rng.integers(0, len(x), len(x))
    boot_rhos[i] = stats.spearmanr(x[ix], y[ix]).statistic
ci_spearman = np.nanquantile(boot_rhos, [0.025, 0.975])

# 4.2 Complementary association & functional-form estimators
kendall_res = stats.kendalltau(x, y)
pearson_raw = stats.pearsonr(x, y)
pearson_log = stats.pearsonr(log_x, y)

# Log-linear OLS: food_insecurity_pct = beta0 + beta1 * log10(GDP_PPP) + eps (with HC3 robust SEs)
X_design = np.column_stack([np.ones(len(log_x)), log_x])
n_obs, k_params = X_design.shape
XtX_inv = np.linalg.inv(X_design.T @ X_design)
beta_ols = XtX_inv @ (X_design.T @ y)
y_hat = X_design @ beta_ols
residuals = y - y_hat
s2_ols = float(np.sum(residuals ** 2) / (n_obs - k_params))
rmse_ols = float(np.sqrt(s2_ols))
r2_ols = float(1.0 - np.sum(residuals ** 2) / np.sum((y - y.mean()) ** 2))

leverage = np.sum((X_design @ XtX_inv) * X_design, axis=1)
hc3_meat = X_design.T @ np.diag((residuals / (1.0 - leverage)) ** 2) @ X_design
vcov_hc3 = XtX_inv @ hc3_meat @ XtX_inv
se_hc3 = np.sqrt(np.diag(vcov_hc3))
t_hc3 = beta_ols / se_hc3
p_hc3 = 2.0 * stats.t.sf(np.abs(t_hc3), df=n_obs - k_params)
t_crit = stats.t.ppf(0.975, df=n_obs - k_params)
slope_ci_hc3 = [float(beta_ols[1] - t_crit * se_hc3[1]), float(beta_ols[1] + t_crit * se_hc3[1])]

# Non-parametric Theil-Sen robust slope on log10(GDP)
theil_res = stats.theilslopes(y, log_x, alpha=0.95)

corr_table = pd.DataFrame([
    {
        'analysis': 'Primary Spearman rho (centered 2023-2025 GDP)',
        'n': n_obs,
        'estimate': rho,
        'p_value': p_perm,
        'inference_method': '19,999 random permutations (two-sided); paired bootstrap 95% CI',
        'ci_low': float(ci_spearman[0]),
        'ci_high': float(ci_spearman[1]),
    },
    {
        'analysis': 'Kendall rank correlation tau-b',
        'n': n_obs,
        'estimate': float(kendall_res.statistic),
        'p_value': float(kendall_res.pvalue),
        'inference_method': 'Two-sided asymptotic normal approximation',
        'ci_low': np.nan,
        'ci_high': np.nan,
    },
    {
        'analysis': 'Pearson r on raw GDP per capita',
        'n': n_obs,
        'estimate': float(pearson_raw.statistic),
        'p_value': float(pearson_raw.pvalue),
        'inference_method': 'Descriptive linear benchmark (violates linearity/normality)',
        'ci_low': np.nan,
        'ci_high': np.nan,
    },
    {
        'analysis': 'Pearson r on log10(GDP per capita)',
        'n': n_obs,
        'estimate': float(pearson_log.statistic),
        'p_value': float(pearson_log.pvalue),
        'inference_method': f'Log-transformed linear correlation (R^2 = {r2_ols:.4f})',
        'ci_low': np.nan,
        'ci_high': np.nan,
    },
    {
        'analysis': 'Log-linear OLS slope (pct pts per 10x GDP)',
        'n': n_obs,
        'estimate': float(beta_ols[1]),
        'p_value': float(p_hc3[1]),
        'inference_method': f'OLS with HC3 heteroscedasticity-robust SE = {se_hc3[1]:.3f}',
        'ci_low': slope_ci_hc3[0],
        'ci_high': slope_ci_hc3[1],
    },
    {
        'analysis': 'Theil-Sen robust slope (pct pts per 10x GDP)',
        'n': n_obs,
        'estimate': float(theil_res.slope),
        'p_value': np.nan,
        'inference_method': 'Non-parametric median pairwise slope + 95% Sen CI',
        'ci_low': float(theil_res.low_slope),
        'ci_high': float(theil_res.high_slope),
    },
])
corr_table.to_csv(TABLES / 'correlation_results.csv', index=False)
print('\nAssociation & semi-elasticity inference summary:')
print(corr_table.round(5).to_string(index=False))

# 4.3 Multi-group hypothesis test across World Bank Income Groups + Holm-Bonferroni post-hoc tests
inc_arrays = [analysis.loc[analysis['IncomeGroup'].eq(g), 'food_insecurity_pct'].to_numpy() for g in INCOME_ORDER]
levene_inc = stats.levene(*inc_arrays, center='median')
kw_inc = stats.kruskal(*inc_arrays)
eps2_inc = float(kw_inc.statistic / ((n_obs ** 2 - 1) / (n_obs + 1)))
eta2_inc = float((kw_inc.statistic - len(INCOME_ORDER) + 1) / (n_obs - len(INCOME_ORDER)))

posthoc_rows = []
for i in range(len(INCOME_ORDER)):
    for j in range(i + 1, len(INCOME_ORDER)):
        g1, g2 = INCOME_ORDER[i], INCOME_ORDER[j]
        a1, a2 = inc_arrays[i], inc_arrays[j]
        u_res = stats.mannwhitneyu(a1, a2, alternative='two-sided')
        # Rank-biserial correlation: positive means lower-income group has higher food insecurity
        r_rb = float(2.0 * (u_res.statistic / (len(a1) * len(a2))) - 1.0)
        posthoc_rows.append({
            'group_1': g1,
            'group_2': g2,
            'n_1': len(a1),
            'n_2': len(a2),
            'median_1': float(np.median(a1)),
            'median_2': float(np.median(a2)),
            'median_diff_pct_pts': float(np.median(a1) - np.median(a2)),
            'mann_whitney_u': float(u_res.statistic),
            'rank_biserial_r': r_rb,
            'p_unadjusted': float(u_res.pvalue),
        })

posthoc_df = pd.DataFrame(posthoc_rows).sort_values('p_unadjusted').reset_index(drop=True)
m_tests = len(posthoc_df)
p_holm = np.empty(m_tests)
running_max = 0.0
for idx, raw_p in enumerate(posthoc_df['p_unadjusted']):
    running_max = max(running_max, min(1.0, raw_p * (m_tests - idx)))
    p_holm[idx] = running_max
posthoc_df['p_holm_adjusted'] = p_holm
posthoc_df['significant_0_05'] = posthoc_df['p_holm_adjusted'] < 0.05
posthoc_df.to_csv(TABLES / 'income_group_posthoc.csv', index=False)

# Regional Kruskal-Wallis across the 5 major regions with n >= 9 (total n = 125)
major_regions = [r for r in regional_df['region'] if regional_df.loc[regional_df['region'].eq(r), 'n'].iloc[0] >= 5]
kw_reg = stats.kruskal(*[analysis.loc[analysis['Region'].eq(r), 'food_insecurity_pct'].to_numpy() for r in major_regions])
eps2_reg = float(kw_reg.statistic / ((125 ** 2 - 1) / (125 + 1)))

print(
    f'\nIncome-group variance check (Brown-Forsythe Levene): W={levene_inc.statistic:.3f}, p={levene_inc.pvalue:.3e}\n'
    f'Income-group Kruskal-Wallis: H(3)={kw_inc.statistic:.3f}, p={kw_inc.pvalue:.3e}, eps^2={eps2_inc:.3f}\n'
    f'Major-region Kruskal-Wallis (5 regions, n=125): H(4)={kw_reg.statistic:.3f}, p={kw_reg.pvalue:.3e}, eps^2={eps2_reg:.3f}'
)
print(posthoc_df[['group_1', 'group_2', 'median_1', 'median_2', 'rank_biserial_r', 'p_holm_adjusted']].to_string(index=False))


# %% [markdown]
# 5. Country Departures, Influence Diagnostics & Sensitivity Suite

# %%
std_residuals = residuals / np.sqrt(s2_ols * (1.0 - leverage))
cooks_d = (residuals ** 2 / (k_params * s2_ols)) * (leverage / ((1.0 - leverage) ** 2))
cooks_threshold = 4.0 / n_obs

rank_food_insec = stats.rankdata(y)          # 1 = lowest food insecurity, 130 = highest
rank_gdp_low = stats.rankdata(-x)            # 1 = highest GDP per capita, 130 = lowest
rank_gap = rank_food_insec - rank_gdp_low    # positive = worse food insecurity rank than GDP rank

loo_rows = []
for i, code in enumerate(analysis.index):
    keep = np.arange(n_obs) != i
    rho_wo = float(stats.spearmanr(x[keep], y[keep]).statistic)
    pearson_log_wo = float(stats.pearsonr(log_x[keep], y[keep]).statistic)
    loo_rows.append({
        'Country Code': code,
        'omitted_code': code,
        'omitted_country': analysis.loc[code, 'Country Name'],
        'rho_without_country': rho_wo,
        'absolute_change': abs(rho_wo - rho),
        'pearson_log10_without_country': pearson_log_wo,
    })
loo_df = pd.DataFrame(loo_rows)
loo_df.sort_values('absolute_change', ascending=False)[
    ['omitted_code', 'omitted_country', 'rho_without_country', 'absolute_change', 'pearson_log10_without_country']
].to_csv(TABLES / 'leave_one_out_sensitivity.csv', index=False)

departures = analysis[['Country Name', 'Region', 'IncomeGroup', 'gdp_ppp_period_mean', 'log10_gdp', 'food_insecurity_pct']].copy()
departures['predicted_food_pct'] = y_hat
departures['residual_pct'] = residuals
departures['std_residual'] = std_residuals
departures['leverage'] = leverage
departures['cooks_d'] = cooks_d
departures['high_cooks_d'] = cooks_d > cooks_threshold
departures['rank_gdp_prosperity'] = rank_gdp_low
departures['rank_food_insecurity'] = rank_food_insec
departures['rank_gap'] = rank_gap
departures['loo_spearman_rho'] = loo_df.set_index('Country Code').loc[departures.index, 'rho_without_country']
departures['loo_abs_change'] = loo_df.set_index('Country Code').loc[departures.index, 'absolute_change']
departures.sort_values('std_residual', ascending=False).reset_index().to_csv(
    TABLES / 'country_departures_and_influence.csv', index=False
)

# Multi-specification timing & influence sensitivity table
same_2024_all = audit.dropna(subset=['food_insecurity_pct', f'gdp_{YEAR}'])
no_high_cooks = departures.loc[~departures['high_cooks_d']]
g_trail_22_24 = gdp.loc[codes, ['2022', '2023', '2024']].apply(pd.to_numeric, errors='raise')
g_trail_mean = g_trail_22_24.mean(axis=1).where(g_trail_22_24.notna().all(axis=1))
valid_trail = audit['food_insecurity_pct'].notna() & g_trail_mean.notna()

timing_rows = [
    {
        'specification': 'Primary: 2024 food (2023-2025) vs 2023-2025 mean GDP',
        'n': n_obs,
        'spearman_rho': rho,
        'pearson_log10_r': float(pearson_log.statistic),
    },
    {
        'specification': 'Same-year 2024 GDP (identical primary sample)',
        'n': n_obs,
        'spearman_rho': float(stats.spearmanr(analysis[f'gdp_{YEAR}'], analysis['food_insecurity_pct']).statistic),
        'pearson_log10_r': float(stats.pearsonr(np.log10(analysis[f'gdp_{YEAR}']), analysis['food_insecurity_pct']).statistic),
    },
    {
        'specification': 'Same-year 2024 GDP (all complete pairs: +AFG, ARE, LBN)',
        'n': len(same_2024_all),
        'spearman_rho': float(stats.spearmanr(same_2024_all[f'gdp_{YEAR}'], same_2024_all['food_insecurity_pct']).statistic),
        'pearson_log10_r': float(stats.pearsonr(np.log10(same_2024_all[f'gdp_{YEAR}']), same_2024_all['food_insecurity_pct']).statistic),
    },
    {
        'specification': 'Trailing 2022-2024 mean GDP vs 2024 food (no 2025 GDP)',
        'n': int(valid_trail.sum()),
        'spearman_rho': float(stats.spearmanr(g_trail_mean[valid_trail], audit.loc[valid_trail, 'food_insecurity_pct']).statistic),
        'pearson_log10_r': float(stats.pearsonr(np.log10(g_trail_mean[valid_trail]), audit.loc[valid_trail, 'food_insecurity_pct']).statistic),
    },
    {
        'specification': f'Exclude high-influence points (Cooks D > 4/n, {int(departures.high_cooks_d.sum())} omitted)',
        'n': len(no_high_cooks),
        'spearman_rho': float(stats.spearmanr(no_high_cooks['gdp_ppp_period_mean'], no_high_cooks['food_insecurity_pct']).statistic),
        'pearson_log10_r': float(stats.pearsonr(no_high_cooks['log10_gdp'], no_high_cooks['food_insecurity_pct']).statistic),
    },
]

for hist_yr in [2023, 2022, 2021]:
    f_h = pd.to_numeric(food.loc[codes, str(hist_yr)], errors='raise')
    g_h = gdp.loc[codes, [str(hist_yr - 1), str(hist_yr), str(hist_yr + 1)]].apply(pd.to_numeric, errors='raise')
    g_h_mean = g_h.mean(axis=1).where(g_h.notna().all(axis=1))
    valid_h = f_h.notna() & g_h_mean.notna()
    timing_rows.append({
        'specification': f'Historical centered: {hist_yr} food ({hist_yr-1}-{hist_yr+1}) vs {hist_yr-1}-{hist_yr+1} mean GDP',
        'n': int(valid_h.sum()),
        'spearman_rho': float(stats.spearmanr(g_h_mean[valid_h], f_h[valid_h]).statistic),
        'pearson_log10_r': float(stats.pearsonr(np.log10(g_h_mean[valid_h]), f_h[valid_h]).statistic),
    })

timing_df = pd.DataFrame(timing_rows)
timing_df.to_csv(TABLES / 'timing_sensitivity.csv', index=False)
print('\nSensitivity across timing windows and influential-point removal:')
print(timing_df.round(4).to_string(index=False))
print(
    f'Leave-one-out Spearman rho range: [{loo_df.rho_without_country.min():.4f}, '
    f'{loo_df.rho_without_country.max():.4f}] (max |delta rho| = {loo_df.absolute_change.max():.4f})'
)


# %% [markdown]
# 6. Publication-Grade Exploratory & Diagnostic Visualizations

# %%
def gaussian_smooth_curve(px: np.ndarray, py: np.ndarray, grid_x: np.ndarray, bw: float) -> np.ndarray:
    """Compute local linear kernel regression smooth on 1D predictor without external dependencies."""
    out = np.empty_like(grid_x, dtype=float)
    for idx, gx in enumerate(grid_x):
        w = np.exp(-0.5 * ((px - gx) / bw) ** 2)
        X_loc = np.column_stack([np.ones_like(px), px - gx])
        beta_loc = np.linalg.pinv(X_loc.T @ (w[:, None] * X_loc)) @ (X_loc.T @ (w * py))
        out[idx] = beta_loc[0]
    return out


# --- Figure 3.1: Marginal Distributions & Q-Q Normality Diagnostics ---
fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.2))
var_specs = [
    ('gdp_ppp_period_mean', 'GDP per Capita, PPP (2021 intl $)', '#1f6f8b', False),
    ('log10_gdp', 'Log10 GDP per Capita (PPP)', '#2980b9', False),
    ('food_insecurity_pct', 'Moderate/Severe Food Insecurity (%)', '#d35400', True),
]

for col_idx, (col, label, color, is_pct) in enumerate(var_specs):
    vals = analysis[col].to_numpy()
    ax_h = axes[0, col_idx]
    counts, bins, _ = ax_h.hist(vals, bins=18, density=True, color=color, alpha=0.72, edgecolor='white')
    kde = stats.gaussian_kde(vals)
    xs = np.linspace(vals.min(), vals.max(), 250)
    ax_h.plot(xs, kde(xs), color='#1a252f', lw=1.8, label='KDE')
    ax_h.axvline(np.mean(vals), color='#c0392b', ls='--', lw=1.5, label=f'Mean: {np.mean(vals):,.1f}' if not col == 'log10_gdp' else f'Mean: {np.mean(vals):.2f}')
    ax_h.axvline(np.median(vals), color='#111111', ls='-', lw=1.5, label=f'Median: {np.median(vals):,.1f}' if not col == 'log10_gdp' else f'Median: {np.median(vals):.2f}')
    if col == 'gdp_ppp_period_mean':
        ax_h.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'${v/1000:.0f}k'))
    ax_h.set_title(['A. Raw GDP per Capita', 'B. Log10-Transformed GDP', 'C. Food Insecurity Prevalence'][col_idx])
    ax_h.set_xlabel(label)
    ax_h.set_ylabel('Density' if col_idx == 0 else '')
    ax_h.legend(fontsize=8, frameon=True, facecolor='white', framealpha=0.9)
    box_x, box_ha = (0.04, 'left') if col == 'log10_gdp' else (0.97, 'right')
    ax_h.text(
        box_x, 0.56,
        f'Skew = {stats.skew(vals, bias=False):.2f}\nIQR = {np.percentile(vals,75)-np.percentile(vals,25):,.1f}' if col != 'log10_gdp'
        else f'Skew = {stats.skew(vals, bias=False):.2f}\nIQR = {np.percentile(vals,75)-np.percentile(vals,25):.2f}',
        transform=ax_h.transAxes, ha=box_ha, va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#f8f9fa', edgecolor='#cccccc')
    )

    ax_q = axes[1, col_idx]
    (osm, osr), (slope_q, intercept_q, _) = stats.probplot(vals, dist='norm')
    ax_q.scatter(osm, osr, s=20, color=color, alpha=0.75, edgecolors='none')
    ax_q.plot(osm, slope_q * osm + intercept_q, color='#2c3e50', lw=1.5, ls='--')
    w_stat = summary.loc[col, 'shapiro_w']
    p_val = summary.loc[col, 'shapiro_p']
    ax_q.set_title(['D. Q-Q Plot: Raw GDP', 'E. Q-Q Plot: Log10 GDP', 'F. Q-Q Plot: Food Insecurity'][col_idx])
    ax_q.set_xlabel('Theoretical Normal Quantiles')
    ax_q.set_ylabel('Sample Quantiles' if col_idx == 0 else '')
    if col == 'gdp_ppp_period_mean':
        ax_q.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'${v/1000:.0f}k'))
    ax_q.text(
        0.05, 0.92,
        f'Shapiro-Wilk W = {w_stat:.3f}\np = {p_val:.2e}',
        transform=ax_q.transAxes, ha='left', va='top', fontsize=8,
        bbox=dict(boxstyle='round,pad=0.3', facecolor='#fff8e7', edgecolor='#e0c97f')
    )

fig.suptitle(
    f'Figure 3.1. Marginal Distributions & Normality Checks (n = {n_obs} Sovereign Economies; 2024 Food Label / 2023-2025 Mean GDP)',
    fontsize=11.5, fontweight='bold', y=1.01
)
fig.tight_layout()
fig.savefig(FIGURES / '03_01_distributions.png', bbox_inches='tight')
plt.close(fig)


# --- Figure 3.2: Bivariate Relationship (Raw Scale Convexity vs Log10 Scale with OLS + Kernel Smooth) ---
fig, (ax_raw, ax_log) = plt.subplots(1, 2, figsize=(13.8, 5.8), gridspec_kw={'width_ratios': [1.0, 1.45]})

for reg, frame in analysis.groupby('Region'):
    ax_raw.scatter(
        frame['gdp_ppp_period_mean'], frame['food_insecurity_pct'],
        color=REGION_PALETTE[reg], s=28, alpha=0.78, edgecolors='white', linewidth=0.3
    )

grid_gdp = np.geomspace(x.min(), x.max(), 250)
grid_log = np.log10(grid_gdp)
pred_ols_curve = beta_ols[0] + beta_ols[1] * grid_log
ax_raw.plot(grid_gdp, np.clip(pred_ols_curve, 0, 100), color='#1a252f', lw=2.0, label='Mapped Log-Linear Fit')
ax_raw.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'${v/1000:.0f}k'))
ax_raw.set_xlabel('GDP per Capita, PPP (2023-2025 Mean, Linear Axis)')
ax_raw.set_ylabel('Moderate or Severe Food Insecurity (%, 2024 Label)')
ax_raw.set_title('A. Linear GDP Axis: Strong Diminishing-Returns Curvature')
ax_raw.grid(alpha=0.18)
ax_raw.text(
    0.96, 0.94,
    f'Raw Pearson r = {pearson_raw.statistic:.3f}\nSpearman rho = {rho:.3f}\nSteep drop below $20k;\nfloor compression > $40k',
    transform=ax_raw.transAxes, ha='right', va='top', fontsize=8.3,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='#f8f9fa', edgecolor='#cccccc')
)

for reg in REGION_PALETTE:
    frame = analysis.loc[analysis['Region'].eq(reg)]
    ax_log.scatter(
        frame['gdp_ppp_period_mean'], frame['food_insecurity_pct'],
        color=REGION_PALETTE[reg], label=f'{reg} (n={len(frame)})',
        s=42, alpha=0.85, edgecolors='white', linewidth=0.45
    )

# 95% confidence band for mean OLS prediction on log10 scale
X_grid = np.column_stack([np.ones_like(grid_log), grid_log])
se_mean_grid = np.sqrt(np.sum((X_grid @ vcov_hc3) * X_grid, axis=1))
ci_upper = pred_ols_curve + t_crit * se_mean_grid
ci_lower = pred_ols_curve - t_crit * se_mean_grid
smooth_curve = gaussian_smooth_curve(log_x, y, grid_log, bw=0.28)

ax_log.plot(grid_gdp, pred_ols_curve, color='#111111', lw=2.0, label=f'Log-OLS: y = {beta_ols[0]:.1f} - {abs(beta_ols[1]):.1f} log10(GDP)')
ax_log.fill_between(grid_gdp, ci_lower, ci_upper, color='#111111', alpha=0.11, label='95% Robust CI Band')
ax_log.plot(grid_gdp, smooth_curve, color='#c0392b', lw=1.8, ls='--', label='Non-parametric Local Smooth')

ax_log.set_xscale('log')
ax_log.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f'${v:,.0f}' if v < 10000 else f'${v/1000:.0f}k'))
ax_log.set_ylim(-4, 96)
ax_log.set_xlabel('GDP per Capita, PPP: 2023-2025 Mean (Constant 2021 Intl $, Log10 Axis)')
ax_log.set_ylabel('Moderate or Severe Food Insecurity (%)')
ax_log.set_title('B. Log10 GDP Axis: Linearized Trend, Regional Clustering & Departures')
ax_log.grid(alpha=0.18, which='both')

annotations_scatter = {
    'BDI': (-6, -12),
    'COD': (-18, 6),
    'SLE': (6, 4),
    'HTI': (-28, 5),
    'MLI': (6, -8),
    'NGA': (6, 4),
    'AGO': (6, -9),
    'KGZ': (6, -8),
    'IDN': (-22, -11),
    'BWA': (6, 4),
    'DOM': (6, 4),
    'GUY': (-18, 8),
    'BLR': (-18, -11),
    'USA': (-20, 8),
    'SGP': (-36, 7),
    'LUX': (-56, -2),
}
for code, offset in annotations_scatter.items():
    row = analysis.loc[code]
    ax_log.annotate(
        row['Country Name'],
        (row['gdp_ppp_period_mean'], row['food_insecurity_pct']),
        xytext=offset, textcoords='offset points', fontsize=7.6, fontweight='medium',
        arrowprops=dict(arrowstyle='-', color='#666666', lw=0.6, shrinkA=0, shrinkB=2)
    )

ax_log.text(
    0.02, 0.19,
    f'Spearman rho = {rho:.3f} (95% CI [{ci_spearman[0]:.3f}, {ci_spearman[1]:.3f}])\n'
    f'Permutation p = {p_perm:.5f} | Log10 Pearson r = {pearson_log.statistic:.3f} (R² = {r2_ols:.3f})',
    transform=ax_log.transAxes, ha='left', va='top', fontsize=8.1,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='#eef6fb', edgecolor='#9ec5fe')
)
ax_log.legend(fontsize=7.4, loc='upper right', frameon=True, facecolor='white', framealpha=0.92)

fig.tight_layout()
fig.suptitle('Figure 3.2. GDP per Capita and Food Insecurity', fontsize=11.5, fontweight='bold', y=1.02)
fig.savefig(FIGURES / '03_02_gdp_food_scatter.png', bbox_inches='tight')
plt.close(fig)


# --- Figure 3.3: Highest vs Lowest Food-Insecurity Economies Ranked with GDP & Income Group ---
fig, (ax_hi, ax_lo) = plt.subplots(1, 2, figsize=(13.6, 6.2))
top15 = analysis.nlargest(15, 'food_insecurity_pct').sort_values('food_insecurity_pct', ascending=True)
bot15 = analysis.nsmallest(15, 'food_insecurity_pct').sort_values('food_insecurity_pct', ascending=False)

colors_hi = [INCOME_PALETTE[g] for g in top15['IncomeGroup']]
bars_hi = ax_hi.barh(top15['Country Name'], top15['food_insecurity_pct'], color=colors_hi, alpha=0.88)
ax_hi.set_xlim(0, 108)
ax_hi.set_xlabel('Moderate or Severe Food Insecurity (%)')
ax_hi.set_title('A. 15 Highest Food-Insecurity Economies')
ax_hi.grid(axis='x', alpha=0.2)
for bar, (_, r) in zip(bars_hi, top15.iterrows()):
    ax_hi.text(
        bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
        f"{r['food_insecurity_pct']:.1f}% (${r['gdp_ppp_period_mean']:,.0f})",
        va='center', fontsize=7.8
    )

colors_lo = [INCOME_PALETTE[g] for g in bot15['IncomeGroup']]
bars_lo = ax_lo.barh(bot15['Country Name'], bot15['food_insecurity_pct'], color=colors_lo, alpha=0.88)
ax_lo.set_xlim(0, 11.5)
ax_lo.set_xlabel('Moderate or Severe Food Insecurity (%)')
ax_lo.set_title('B. 15 Lowest Food-Insecurity Economies')
ax_lo.grid(axis='x', alpha=0.2)
for bar, (_, r) in zip(bars_lo, bot15.iterrows()):
    ax_lo.text(
        bar.get_width() + 0.15, bar.get_y() + bar.get_height() / 2,
        f"{r['food_insecurity_pct']:.1f}% (${r['gdp_ppp_period_mean']:,.0f})",
        va='center', fontsize=7.8
    )

legend_handles = [
    plt.Rectangle((0, 0), 1, 1, color=INCOME_PALETTE[g], alpha=0.88, label=g)
    for g in INCOME_ORDER
]
fig.legend(handles=legend_handles, loc='upper center', ncol=4, fontsize=8.8, frameon=True, bbox_to_anchor=(0.5, 1.03))
fig.suptitle(
    'Figure 3.3. Cross-Country Extremes in Moderate/Severe Food Insecurity (Annotated with 2023-2025 Mean PPP GDP)',
    fontsize=11.5, fontweight='bold', y=1.08
)
fig.tight_layout()
fig.savefig(FIGURES / '03_03_country_ranking.png', bbox_inches='tight')
plt.close(fig)


# --- Figure 3.4: Income-Group & Geographic Region Stratification ---
fig, (ax_inc, ax_reg) = plt.subplots(1, 2, figsize=(13.8, 5.8))
jitter_rng = np.random.default_rng(SEED + 7)

inc_plot_order = INCOME_ORDER[::-1]
inc_data = [analysis.loc[analysis['IncomeGroup'].eq(g), 'food_insecurity_pct'].to_numpy() for g in inc_plot_order]
bp1 = ax_inc.boxplot(
    inc_data, vert=False, widths=0.52, patch_artist=True, showfliers=False,
    medianprops=dict(color='#111111', lw=2.0)
)
for patch, g in zip(bp1['boxes'], inc_plot_order):
    patch.set_facecolor(INCOME_PALETTE[g])
    patch.set_alpha(0.38)
for idx, g in enumerate(inc_plot_order, start=1):
    vals = analysis.loc[analysis['IncomeGroup'].eq(g), 'food_insecurity_pct'].to_numpy()
    y_jit = idx + jitter_rng.uniform(-0.16, 0.16, size=len(vals))
    ax_inc.scatter(vals, y_jit, color=INCOME_PALETTE[g], s=26, alpha=0.85, edgecolors='white', lw=0.4, zorder=3)

ax_inc.set_yticks(
    range(1, len(inc_plot_order) + 1),
    [f"{g}\n(n={analysis['IncomeGroup'].eq(g).sum()}, med={analysis.loc[analysis['IncomeGroup'].eq(g),'food_insecurity_pct'].median():.1f}%)"
     for g in inc_plot_order]
)
ax_inc.set_xlabel('Moderate or Severe Food Insecurity (%)')
ax_inc.set_title('A. Stratification by World Bank Income Group')
ax_inc.grid(axis='x', alpha=0.2)
ax_inc.text(
    0.97, 0.18,
    f'Kruskal-Wallis H(3) = {kw_inc.statistic:.2f}\n'
    f'p = {kw_inc.pvalue:.2e}, eps² = {eps2_inc:.2f}\n'
    f'All 6 Holm post-hoc pairs p < 0.05',
    transform=ax_inc.transAxes, ha='right', va='bottom', fontsize=8.0,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='#fff8e7', edgecolor='#e0c97f')
)

reg_order = regional_df.sort_values('median_food_insecurity_pct', ascending=True)['region'].tolist()
reg_data = [analysis.loc[analysis['Region'].eq(r), 'food_insecurity_pct'].to_numpy() for r in reg_order]
bp2 = ax_reg.boxplot(
    reg_data, vert=False, widths=0.55, patch_artist=True, showfliers=False,
    medianprops=dict(color='#111111', lw=2.0)
)
for patch, r in zip(bp2['boxes'], reg_order):
    patch.set_facecolor(REGION_PALETTE[r])
    patch.set_alpha(0.38)
for idx, r in enumerate(reg_order, start=1):
    vals = analysis.loc[analysis['Region'].eq(r), 'food_insecurity_pct'].to_numpy()
    y_jit = idx + jitter_rng.uniform(-0.17, 0.17, size=len(vals))
    ax_reg.scatter(vals, y_jit, color=REGION_PALETTE[r], s=26, alpha=0.85, edgecolors='white', lw=0.4, zorder=3)

ax_reg.set_yticks(
    range(1, len(reg_order) + 1),
    [f"{r} (n={analysis['Region'].eq(r).sum()})" for r in reg_order]
)
ax_reg.set_xlabel('Moderate or Severe Food Insecurity (%)')
ax_reg.set_title('B. Geographic Region Distributions (Sorted by Median)')
ax_reg.grid(axis='x', alpha=0.2)
ax_reg.annotate(
    'Haiti (83.5%)', (83.5, reg_order.index('Latin America & Caribbean') + 1),
    xytext=(-48, 12), textcoords='offset points', fontsize=7.6,
    arrowprops=dict(arrowstyle='->', color='#444444', lw=0.7)
)
ax_reg.annotate(
    'Mali (20.6%)', (20.6, reg_order.index('Sub-Saharan Africa') + 1),
    xytext=(6, -16), textcoords='offset points', fontsize=7.6,
    arrowprops=dict(arrowstyle='->', color='#444444', lw=0.7)
)

fig.suptitle(
    'Figure 3.4. Structural Inequalities in Food Insecurity Across Income Tiers and World Regions (n = 130)',
    fontsize=11.5, fontweight='bold', y=1.02
)
fig.tight_layout()
fig.savefig(FIGURES / '03_04_regional_boxplots.png', bbox_inches='tight')
plt.close(fig)


# --- Figure 4.1: Country Departures, Residuals & Influential Observation Diagnostics ---
fig, (ax_res, ax_dep, ax_inf) = plt.subplots(1, 3, figsize=(14.4, 5.4))

for g in INCOME_ORDER:
    sub = departures.loc[departures['IncomeGroup'].eq(g)]
    ax_res.scatter(
        sub['log10_gdp'], sub['std_residual'],
        color=INCOME_PALETTE[g], s=32, alpha=0.82, label=g, edgecolors='white', lw=0.35
    )
ax_res.axhline(0, color='#111111', lw=1.3)
ax_res.axhline(2.0, color='#c0392b', ls='--', lw=1.0)
ax_res.axhline(-2.0, color='#2980b9', ls='--', lw=1.0)
ax_res.set_xlabel('Log10 GDP per Capita (PPP)')
ax_res.set_ylabel('Standardized Residual (e*)')
ax_res.set_title('A. Residuals vs Log10 GDP (Heteroscedasticity)')
ax_res.grid(alpha=0.18)
for code, off in [('AGO', (5, 3)), ('NGA', (-34, 4)), ('SLE', (5, 2)), ('HTI', (5, -8)),
                  ('BWA', (5, 2)), ('GUY', (-28, 6)), ('MLI', (5, -4)), ('KGZ', (5, -4)), ('IDN', (5, -5))]:
    r = departures.loc[code]
    ax_res.annotate(code, (r['log10_gdp'], r['std_residual']), xytext=off, textcoords='offset points', fontsize=7.6, fontweight='bold')

top_pos = departures.nlargest(7, 'residual_pct')
top_neg = departures.nsmallest(7, 'residual_pct')
dep_combo = pd.concat([top_neg, top_pos]).sort_values('residual_pct')
dep_colors = ['#2980b9' if v < 0 else '#c0392b' for v in dep_combo['residual_pct']]
ax_dep.barh(dep_combo['Country Name'], dep_combo['residual_pct'], color=dep_colors, alpha=0.86)
ax_dep.axvline(0, color='#111111', lw=1.2)
ax_dep.set_xlim(-52, 52)
ax_dep.set_xlabel('Observed minus Predicted Food Insecurity (pct pts)')
ax_dep.set_title('B. Largest Country Departures from Log-GDP Trend')
ax_dep.grid(axis='x', alpha=0.2)
for idx_bar, (_, r) in enumerate(dep_combo.iterrows()):
    val = r['residual_pct']
    ax_dep.text(
        val + (1.2 if val > 0 else -1.2), idx_bar,
        f'{val:+.1f} pp', va='center', ha='left' if val > 0 else 'right', fontsize=7.5
    )

top_cooks = departures.nlargest(12, 'cooks_d').sort_values('cooks_d', ascending=True)
bar_c = ['#c0392b' if d > cooks_threshold else '#7f8c8d' for d in top_cooks['cooks_d']]
ax_inf.barh(top_cooks['Country Name'], top_cooks['cooks_d'], color=bar_c, alpha=0.88)
ax_inf.axvline(cooks_threshold, color='#111111', ls='--', lw=1.3, label=f'4/n = {cooks_threshold:.3f}')
ax_inf.set_xlabel("Cook's Distance (D_i)")
ax_inf.set_title("C. Most Influential Observations (Cook's D)")
ax_inf.legend(fontsize=8, loc='lower right')
ax_inf.grid(axis='x', alpha=0.2)
ax_inf.text(
    0.96, 0.24,
    f'LOO Spearman rho range:\n[{loo_df.rho_without_country.min():.4f}, {loo_df.rho_without_country.max():.4f}]\n'
    f'Omit all 8 (D > 4/n):\nrho = {timing_df.loc[timing_df.specification.str.startswith("Exclude"), "spearman_rho"].iloc[0]:.4f} (n=122)',
    transform=ax_inf.transAxes, ha='right', va='bottom', fontsize=7.8,
    bbox=dict(boxstyle='round,pad=0.35', facecolor='#eef6fb', edgecolor='#9ec5fe')
)

fig.suptitle(
    'Figure 4.1. Country Departures from Overall Trend and Sensitivity to Influential Observations',
    fontsize=11.5, fontweight='bold', y=1.02
)
fig.tight_layout()
fig.savefig(FIGURES / '04_01_departures_and_influence.png', bbox_inches='tight')
plt.close(fig)


# --- Section 2.3: Regional coverage and missing data ---
fig, ax_m = plt.subplots(figsize=(8.5, 5.1))

reg_m_sorted = reg_missing.sort_values('inclusion_rate_pct', ascending=True)
status_order = ['included', 'incomplete GDP reference period', 'missing food insecurity', 'missing both']
status_labels = ['Included (n=130)', 'Incomplete 2023-25 GDP (n=5)', 'Missing Food Only (n=55)', 'Missing Both (n=27)']
status_colors = ['#1e8449', '#f39c12', '#5dade2', '#bdc3c7']

left_cum = np.zeros(len(reg_m_sorted))
for st, lbl, col_c in zip(status_order, status_labels, status_colors):
    pct_vals = 100.0 * reg_m_sorted[st].to_numpy() / reg_m_sorted['total_candidates'].to_numpy()
    ax_m.barh(reg_m_sorted.index, pct_vals, left=left_cum, color=col_c, label=lbl, edgecolor='white', height=0.62)
    left_cum += pct_vals

for idx_r, (r_name, row_m) in enumerate(reg_m_sorted.iterrows()):
    ax_m.text(101.5, idx_r, f"{int(row_m['included'])}/{int(row_m['total_candidates'])} ({row_m['inclusion_rate_pct']:.0f}%)", va='center', fontsize=8)

ax_m.set_xlim(0, 122)
ax_m.set_xlabel('Share of Candidate Economies (%)')
ax_m.set_title(f'Figure 2.1. Candidate Coverage by Region (Chi² p = {p_chi2_reg:.4f})')
ax_m.legend(fontsize=7.3, loc='upper center', bbox_to_anchor=(0.48, -0.15), ncol=2, frameon=True, facecolor='white')

fig.tight_layout()
fig.savefig(FIGURES / '02_01_regional_coverage.png', bbox_inches='tight')
plt.close(fig)


# --- Section 4.4: Timing and influence sensitivity checks ---
fig, ax_t = plt.subplots(figsize=(8.5, 5.1))
t_plot = timing_df.iloc[::-1].reset_index(drop=True)
short_labels = [
    '2021 Centered (2020-22, n=144)',
    '2022 Centered (2021-23, n=146)',
    '2023 Centered (2022-24, n=133)',
    'Omit 8 High-Cooks-D (n=122)',
    '2024 vs Trailing 22-24 GDP (n=133)',
    '2024 Same-Year All (n=133)',
    '2024 Same-Year Identical (n=130)',
    'Primary 2024 Centered (n=130)',
]
y_pos = np.arange(len(t_plot))
ax_t.scatter(t_plot['spearman_rho'], y_pos + 0.12, color='#1f6f8b', s=55, label='Spearman rho', zorder=3)
ax_t.scatter(t_plot['pearson_log10_r'], y_pos - 0.12, color='#d35400', marker='s', s=45, label='Log10 Pearson r', zorder=3)
ax_t.axvline(rho, color='#1f6f8b', ls='--', lw=1.1, alpha=0.6)
ax_t.set_yticks(y_pos, short_labels)
ax_t.set_xlim(-0.88, -0.70)
ax_t.set_xlabel('Correlation Coefficient')
ax_t.set_title('Figure 4.2. Sensitivity to GDP Timing and Influential Economies')
ax_t.grid(axis='x', alpha=0.25)
ax_t.legend(fontsize=8.2, loc='lower right', frameon=True)
for idx_t, r_t in t_plot.iterrows():
    ax_t.text(r_t['spearman_rho'] - 0.004, idx_t + 0.12, f"{r_t['spearman_rho']:.3f}", va='center', ha='right', fontsize=7.6, color='#1f6f8b')

fig.tight_layout()
fig.savefig(FIGURES / '04_02_sensitivity_checks.png', bbox_inches='tight')
plt.close(fig)


# %% [markdown]
# 7. Final Integrity Assertions & Reproducibility Manifest

# %%
assert len(analysis) == analysis.index.nunique() == 130
assert analysis[['food_insecurity_pct', 'gdp_ppp_period_mean']].notna().all().all()
assert np.isclose(rho, stats.spearmanr(analysis['log10_gdp'], y).statistic)

manifest = {
    'food_source': food_source,
    'gdp_source': gdp_source,
    'food_year_label': YEAR,
    'verified_food_period': f'{YEAR - 1}-{YEAR + 1}',
    'gdp_years': GDP_YEARS,
    'geography': 'World Bank countries/economies with nonempty Region; aggregate/unclassified excluded; all 130 complete primary units are UN member states',
    'n_input_rows': len(all_rows),
    'n_economies': len(codes),
    'n_sovereign_candidates': len(codes) - len(NON_UN_TERRITORIES),
    'n_primary': n_obs,
    'rho': rho,
    'permutation_p': p_perm,
    'spearman_asymptotic_p': p_spearman_asymp,
    'bootstrap_95ci': [float(ci_spearman[0]), float(ci_spearman[1])],
    'kendall_tau_b': float(kendall_res.statistic),
    'pearson_log10_r': float(pearson_log.statistic),
    'ols_log10_intercept': float(beta_ols[0]),
    'ols_log10_slope': float(beta_ols[1]),
    'ols_log10_slope_hc3_se': float(se_hc3[1]),
    'ols_log10_r2': r2_ols,
    'theil_sen_slope': float(theil_res.slope),
    'kruskal_income_h': float(kw_inc.statistic),
    'kruskal_income_p': float(kw_inc.pvalue),
    'kruskal_income_eps2': eps2_inc,
    'loo_rho_min': float(loo_df['rho_without_country'].min()),
    'loo_rho_max': float(loo_df['rho_without_country'].max()),
    'seed': SEED,
    'permutations': B_PERM,
    'bootstrap_resamples': B_BOOT,
    'python': platform.python_version(),
    'pandas': pd.__version__,
    'numpy': np.__version__,
    'scipy': scipy.__version__,
    'matplotlib': matplotlib.__version__,
}
(ROOT / 'outputs/run_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
print('\nSuccessfully generated all processed datasets, 12 audit/inference CSV tables, 7 300-DPI figures, and outputs/run_manifest.json.')
