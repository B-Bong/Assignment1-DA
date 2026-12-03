# %% [markdown]
# Economic Prosperity and Food Insecurity Across Countries Worldwide
# KIE4033 Assignment 1 | SDG 2: Zero Hunger | Python analysis
# Run this script from its project folder, or use the accompanying notebook.
# The supplied downloads are frozen inputs (updated 2026-10-08), not live API data.
# Primary question: Is GDP per capita associated with food insecurity?
# H0 for the permutation test: country-level GDP and food-insecurity observations
# are independent/exchangeable under random re-pairing. HA: an association exists.
# Spearman rho measures monotonic association; this is an observational analysis.

# %%
from pathlib import Path
import io
import json
import zipfile
import hashlib
import platform
import numpy as np
import pandas as pd
import scipy
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
assert (ROOT / 'data/raw').exists(), 'Open the notebook inside food_security_project.'
TABLES = ROOT / 'outputs/tables'
FIGURES = ROOT / 'outputs/figures'
for directory in [TABLES, FIGURES, ROOT / 'data/processed']:
    directory.mkdir(parents=True, exist_ok=True)
YEAR = 2024
# Explicit interpretation of the public glossary's centered 3-year convention.
# Verify this convention for the particular release before submitting the report.
GDP_YEARS = [str(YEAR-1), str(YEAR), str(YEAR+1)]
SEED = 4033
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 130})
print('Python:', platform.python_version(), '| pandas:', pd.__version__,
      '| NumPy:', np.__version__, '| SciPy:', scipy.__version__)

# %% [markdown]
# 1. Load and understand the original files
# The data CSV has four introductory lines before its column header.
# Country metadata contains Region and IncomeGroup. A nonempty Region marks
# individual country/economy entries; blank-region group totals are excluded.
# Territories are retained as economies. Results are NOT a population-weighted
# world food-insecurity estimate. Each included economy receives equal weight.

# %%
def load_download(indicator):
    matches = list((ROOT / 'data/raw').glob(f'API_{indicator}_*.zip'))
    assert len(matches) == 1, f'Expected one ZIP for {indicator}, found {len(matches)}'
    path = matches[0]
    with zipfile.ZipFile(path) as archive:
        data_name = next(n for n in archive.namelist() if n.startswith('API_'))
        country_name = next(n for n in archive.namelist() if n.startswith('Metadata_Country'))
        indicator_name = next(n for n in archive.namelist() if n.startswith('Metadata_Indicator'))
        data = pd.read_csv(io.BytesIO(archive.read(data_name)), skiprows=4)
        country = pd.read_csv(io.BytesIO(archive.read(country_name)))
        definition = pd.read_csv(io.BytesIO(archive.read(indicator_name)))
    data = data.loc[:, ~data.columns.str.startswith('Unnamed')]
    country = country.loc[:, ~country.columns.str.startswith('Unnamed')]
    assert not data['Country Code'].duplicated().any(), 'Duplicate country codes in data'
    assert not country['Country Code'].duplicated().any(), 'Duplicate country metadata'
    assert data['Indicator Code'].eq(indicator).all(), 'Wrong indicator'
    definition.to_csv(TABLES / f'metadata_{indicator}.csv', index=False)
    return data.set_index('Country Code'), country.set_index('Country Code'), {
        'filename': path.name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}

food, country, food_source = load_download('SN.ITK.MSFI.ZS')
gdp, gdp_country, gdp_source = load_download('NY.GDP.PCAP.PP.KD')
assert set(food.index) == set(gdp.index), 'Input code lists differ; inspect before merging'
all_rows = food[['Country Name']].join(country[['Region', 'IncomeGroup']])
all_rows['included_geography'] = all_rows['Region'].fillna('').str.strip().ne('')
all_rows['geography_decision'] = np.where(all_rows['included_geography'],
    'country/economy', 'aggregate or unclassified: excluded')
all_rows.reset_index().to_csv(TABLES / 'geography_audit.csv', index=False)
codes = all_rows.index[all_rows['included_geography']]
print('Input rows:', len(all_rows), '| countries/economies:', len(codes),
      '| aggregate/unclassified rows excluded:', (~all_rows.included_geography).sum())
print('GDP measure: constant 2021 international dollars per person (PPP).')
print('Food measure: moderate or severe food insecurity, percent of population.')

# %% [markdown]
# 2. Check coverage, clean and merge
# Missing values remain missing: no zero-filling, mean imputation, interpolation,
# or substitution of each country's latest year. Numeric values outside the valid
# domain trigger an error rather than silent deletion. Genuine extreme values stay.
# Compare same-year and fully observed centered three-year GDP coverage.

# %%
coverage = []
for year in range(2019, 2025):
    f = pd.to_numeric(food.reindex(codes)[str(year)], errors='raise')
    g = gdp.reindex(codes)[[str(year-1), str(year), str(year+1)]].apply(pd.to_numeric, errors='raise')
    coverage.append({'year_label': year, 'food_available': int(f.notna().sum()),
        'same_year_gdp_available': int(g[str(year)].notna().sum()),
        'same_year_pairs': int((f.notna() & g[str(year)].notna()).sum()),
        'centered_three_year_pairs': int((f.notna() & g.notna().all(axis=1)).sum())})
coverage = pd.DataFrame(coverage)
coverage.to_csv(TABLES / 'coverage_by_year.csv', index=False)
print(coverage.to_string(index=False))
audit = all_rows.loc[codes, ['Country Name', 'Region', 'IncomeGroup']].copy()
audit['food_insecurity_pct'] = pd.to_numeric(food.loc[codes, str(YEAR)], errors='raise')
for year in GDP_YEARS:
    audit[f'gdp_{year}'] = pd.to_numeric(gdp.loc[codes, year], errors='raise')
gcols = [f'gdp_{year}' for year in GDP_YEARS]
audit['gdp_ppp_period_mean'] = audit[gcols].mean(axis=1).where(audit[gcols].notna().all(axis=1))
audit['food_year_label'] = YEAR
audit['assumed_reference_period'] = f'{YEAR-1}-{YEAR+1}'
assert audit.food_insecurity_pct.dropna().between(0, 100).all(), 'Invalid food percentage'
assert (audit[gcols].stack().dropna() > 0).all(), 'Nonpositive GDP: inspect before log transform'
audit['status'] = np.select([
    audit.food_insecurity_pct.isna() & audit.gdp_ppp_period_mean.isna(),
    audit.food_insecurity_pct.isna(), audit.gdp_ppp_period_mean.isna()],
    ['missing both', 'missing food insecurity', 'incomplete GDP reference period'], default='included')
audit.reset_index().to_csv(TABLES / 'country_missingness_audit.csv', index=False)
analysis = audit.loc[audit.status.eq('included')].copy()
analysis['log10_gdp'] = np.log10(analysis.gdp_ppp_period_mean)
analysis.reset_index().to_csv(ROOT / 'data/processed/analysis_ready.csv', index=False)
print('\nPrimary status counts:\n', audit.status.value_counts().to_string())
print('\nRegional sample sizes:\n', analysis.groupby('Region').size().to_string())

# %% [markdown]
# 3. Descriptive statistics and visual assumption checks
# GDP is usually right-skewed; show both original and log-scaled distributions.
# Inspect the scatterplot for a monotonic relationship and unusual observations.
# Spearman is primary because it ranks observations and does not assume a linear
# relationship or normally distributed marginal variables. It still requires
# meaningful independent/exchangeable units; shared regional shocks challenge this.
# No statistical normality test is used as an automatic test-selection switch.

# %%
summary = analysis[['gdp_ppp_period_mean', 'food_insecurity_pct']].describe().T
summary['median'] = analysis[['gdp_ppp_period_mean', 'food_insecurity_pct']].median()
summary['skewness'] = analysis[['gdp_ppp_period_mean', 'food_insecurity_pct']].skew()
summary.to_csv(TABLES / 'descriptive_statistics.csv')
print(summary.round(3).to_string())
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
axes[0].hist(analysis.gdp_ppp_period_mean, bins=18, color='#287c8e', edgecolor='white')
axes[0].set(xlabel='GDP per capita (2021 international $)', ylabel='Economies', title='GDP distribution')
axes[1].hist(analysis.log10_gdp, bins=18, color='#287c8e', edgecolor='white')
axes[1].set(xlabel='log10 GDP per capita', title='GDP after log transformation')
axes[2].hist(analysis.food_insecurity_pct, bins=18, color='#d8853c', edgecolor='white')
axes[2].set(xlabel='Moderate or severe food insecurity (%)', title='Food insecurity distribution')
fig.suptitle(f'Included economies: n={len(analysis)} | food label {YEAR}; GDP mean {GDP_YEARS[0]}-{GDP_YEARS[-1]}')
fig.tight_layout(); fig.savefig(FIGURES / '01_distributions.png', bbox_inches='tight'); plt.close(fig)
fig, ax = plt.subplots(figsize=(10, 6))
for region, frame in analysis.groupby('Region'):
    ax.scatter(frame.gdp_ppp_period_mean, frame.food_insecurity_pct, label=region, s=35, alpha=.8)
ax.set(xscale='log', xlabel=f'GDP per capita, PPP: {YEAR-1}-{YEAR+1} mean (2021 international $, log axis)',
       ylabel=f'Moderate or severe food insecurity (%, {YEAR} label)', title='Economic prosperity and food insecurity')
for code in set(analysis.nlargest(3, 'gdp_ppp_period_mean').index) | set(analysis.nlargest(3, 'food_insecurity_pct').index):
    row = analysis.loc[code]
    ax.annotate(row['Country Name'], (row.gdp_ppp_period_mean, row.food_insecurity_pct), xytext=(4,4), textcoords='offset points', fontsize=8)
ax.legend(fontsize=8, loc='upper right'); ax.grid(alpha=.15)
fig.tight_layout(); fig.savefig(FIGURES / '02_gdp_food_scatter.png', bbox_inches='tight'); plt.close(fig)
ranked = analysis.nlargest(15, 'food_insecurity_pct').sort_values('food_insecurity_pct')
fig, ax = plt.subplots(figsize=(9,6))
ax.barh(ranked['Country Name'], ranked.food_insecurity_pct, color='#d8853c')
ax.set(xlabel='Food insecurity (%)', title=f'Highest food-insecurity rates among included economies ({YEAR} label)')
fig.tight_layout(); fig.savefig(FIGURES / '03_country_ranking.png', bbox_inches='tight'); plt.close(fig)
regions = sorted(analysis.Region.unique())
fig, ax = plt.subplots(figsize=(10,5))
ax.boxplot([analysis.loc[analysis.Region.eq(r), 'food_insecurity_pct'] for r in regions], vert=False)
ax.set_yticks(range(1,len(regions)+1), [f'{r} (n={analysis.Region.eq(r).sum()})' for r in regions])
ax.set(xlabel='Food insecurity (%)', title='Regional distributions: descriptive comparison only')
fig.tight_layout(); fig.savefig(FIGURES / '04_regional_boxplots.png', bbox_inches='tight'); plt.close(fig)

# %% [markdown]
# 4. Primary hypothesis test and uncertainty
# Use fixed-seed random permutations of GDP ranks against fixed food ranks.
# Under independence the pairings are exchangeable. Two-sided p is the corrected
# fraction of |permuted rho| >= |observed rho|; 19,999 permutations give minimum
# p=0.00005, not zero. This avoids relying on Spearman's large-sample p approximation.
# Bootstrap economies as paired units for a percentile 95% CI (3,000 resamples).
# These resampling assumptions ignore regional dependence and do not remove
# nonrandom missingness, measurement uncertainty or confounding.

# %%
x = analysis.gdp_ppp_period_mean.to_numpy()
y = analysis.food_insecurity_pct.to_numpy()
rho = float(stats.spearmanr(x,y).statistic)
rx, ry = stats.rankdata(x), stats.rankdata(y)
rx = rx-rx.mean(); ry = ry-ry.mean()
denominator = np.linalg.norm(rx)*np.linalg.norm(ry)
rng = np.random.default_rng(SEED)
B = 19999
permuted = np.empty(B)
for i in range(B):
    permuted[i] = np.dot(rng.permutation(rx), ry)/denominator
p_perm = (1+np.count_nonzero(np.abs(permuted) >= abs(rho)-1e-12))/(B+1)
boot = np.empty(3000)
for i in range(len(boot)):
    ix = rng.integers(0,len(x),len(x))
    boot[i] = stats.spearmanr(x[ix],y[ix]).statistic
ci = np.nanquantile(boot,[.025,.975])
pearson = stats.pearsonr(np.log10(x),y)
results = pd.DataFrame([
    {'analysis':'Primary Spearman; centered GDP', 'n':len(x),'coefficient':rho,
     'p_value':p_perm, 'p_method':'19,999 random permutations, two-sided absolute statistic',
     'ci_low':ci[0],'ci_high':ci[1]},
    {'analysis':'Exploratory Pearson; log10 GDP', 'n':len(x),'coefficient':pearson.statistic,
     'p_value':np.nan,'p_method':'Coefficient only; no additional confirmatory test',
     'ci_low':np.nan,'ci_high':np.nan}])
results.to_csv(TABLES / 'correlation_results.csv',index=False)
print(results.to_string(index=False))
print('Permutation p-value has finite resolution; do not report it as zero.')

# %% [markdown]
# 5. Sensitivity and reproducibility checks
# Leave one economy out at a time without changing the primary full sample.
# Compare same-year GDP on identical countries, then on all complete same-year
# pairs; this separates timing effects from changes in the composition of data.
# Also show within-region rank associations as descriptive context (no extra tests).

# %%
loo=[]
for i,code in enumerate(analysis.index):
    keep=np.arange(len(x))!=i
    loo.append({'omitted_code':code, 'omitted_country':analysis.loc[code,'Country Name'],
                'rho_without_country':float(stats.spearmanr(x[keep],y[keep]).statistic)})
loo=pd.DataFrame(loo)
loo['absolute_change']=abs(loo.rho_without_country-rho)
loo.sort_values('absolute_change',ascending=False).to_csv(TABLES / 'leave_one_out_sensitivity.csv',index=False)
same = audit.dropna(subset=['food_insecurity_pct',f'gdp_{YEAR}'])
timing=pd.DataFrame([
 {'comparison':'Centered GDP: primary','n':len(analysis),'rho':rho},
 {'comparison':'Same-year GDP: identical primary sample','n':len(analysis),
  'rho':stats.spearmanr(analysis[f'gdp_{YEAR}'],analysis.food_insecurity_pct).statistic},
 {'comparison':'Same-year GDP: all available pairs','n':len(same),
  'rho':stats.spearmanr(same[f'gdp_{YEAR}'],same.food_insecurity_pct).statistic}])
timing.to_csv(TABLES / 'timing_sensitivity.csv',index=False)
regional=[]
for region,frame in analysis.groupby('Region'):
    regional.append({'region':region,'n':len(frame),
      'median_food_insecurity_pct':frame.food_insecurity_pct.median(),
      'descriptive_spearman_rho':stats.spearmanr(frame.gdp_ppp_period_mean,frame.food_insecurity_pct).statistic if len(frame)>=3 else np.nan})
pd.DataFrame(regional).to_csv(TABLES / 'regional_descriptive_results.csv',index=False)
print('Leave-one-out rho range:',loo.rho_without_country.min(),loo.rho_without_country.max())
print(timing.to_string(index=False))
assert len(analysis)==analysis.index.nunique()
assert analysis[['food_insecurity_pct','gdp_ppp_period_mean']].notna().all().all()
assert np.isclose(rho,stats.spearmanr(analysis.log10_gdp,y).statistic)
manifest={'food_source':food_source,'gdp_source':gdp_source,'food_year_label':YEAR,
 'assumed_food_period':f'{YEAR-1}-{YEAR+1}', 'gdp_years':GDP_YEARS,
 'geography':'World Bank countries/economies with nonempty Region; aggregate/unclassified excluded',
 'n_input_rows':len(all_rows),'n_economies':len(codes),'n_primary':len(analysis),
 'rho':rho,'permutation_p':p_perm,'bootstrap_95ci':ci.tolist(),
 'seed':SEED,'permutations':B,'bootstrap_resamples':len(boot),
 'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,
 'scipy':scipy.__version__,'matplotlib':matplotlib.__version__}
(ROOT/'outputs/run_manifest.json').write_text(json.dumps(manifest,indent=2))
print('Saved data, audit tables, four figures and reproducibility manifest.')

# %% [markdown]
# 6. Interpretation and report checklist
# Interpret rho's sign, magnitude, CI and p-value together. Do not say GDP causes
# reduced insecurity. A significant result does not establish causation or rule
# out poverty distribution, conflict, social protection or food-price effects.
# Available economies are not a random sample of all economies. Missingness can
# bias the relationship. Shared regional exposures can invalidate simple
# independent-economy inference. Estimates and bootstrap intervals do not model
# the uncertainty in FAO's country estimates. Period alignment remains conditional
# on the glossary convention and must be described in Methods.
# Country medians and means here are unweighted; do not call them world population
# prevalence. Country GDP per capita is not household income.
# Figures: inspect visually before interpreting patterns. Regional boxplots are
# descriptive, not a completed ANOVA. No post-hoc test is required for the one
# primary correlation question.
# References:
# https://data.worldbank.org/indicator/SN.ITK.MSFI.ZS
# https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD
# https://databank.worldbank.org/metadataglossary/world-development-indicators/series/SN.ITK.MSFI.ZS
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.spearmanr.html
# https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html
