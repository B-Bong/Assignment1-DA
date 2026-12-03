# Report and teamwork guide

This is an analysis package and writing guide, not a final submitted report.

## Approximately ten pages

| Section | Suggested space | Content / evidence |
|---|---:|---|
| Introduction | 1 page | SDG 2 context, problem, aim and three questions |
| Data understanding and preparation | 2 pages | Definitions, frozen source versions, candidate economy count, aggregate exclusions, missingness, period alignment and merging |
| EDA | 2 pages | Summary table and selected labelled plots; interpret each |
| Statistical analysis | 2 pages | Hypotheses, why Spearman, visual checks, permutation test, bootstrap CI and sensitivity |
| Discussion | 1.5 pages | Integrate EDA and statistics, departures, geographic context, missingness and non-causal interpretation |
| Conclusion | 0.5 page | Answer objectives directly |
| References | 1 page | Dataset metadata and statistical-method sources |

Adjust to the lecturer's pagination rules. Report filename: KIE4033_Asgn1_GroupXY.pdf; replace XY with your assigned group. Include the real GitHub URL. Do not insert the full code into the ten-page report.

## Tasks for two students

| Task | Person 1 | Person 2 |
|---|---|---|
| Scope and period decision | Joint | Joint |
| Source loading, audit and merge | Lead; explain notebook sections 1-2 | Cross-check codes and exclusions |
| Descriptive EDA | Lead; section 3 and figure interpretation | Review scatterplot and regional context |
| Statistical inference | Review assumptions and reproduce results | Lead; sections 4-5 |
| Writing | Introduction, data preparation, descriptive EDA | Statistical methods/results, discussion |
| Final integration | Joint conclusion and references | Joint code run, figure and report checks |

Both students should understand the whole workflow. The scripts already provide a starting implementation; reviewing the assumptions and independently explaining the results are the team's work.

## First learning session

1. Open the notebook and read the aim and hypotheses.
2. Run the loading cell. Explain why skiprows=4 is used.
3. Inspect geography_audit.csv: why is World excluded but Malaysia retained?
4. Inspect country_missingness_audit.csv: distinguish missing food from incomplete GDP periods.
5. Explain why there are 133 same-year pairs but 130 centered-period pairs.
6. Before accepting the main dataset, verify the food indicator's year-window convention.

## Interpretation prompts

- Explain skewness using the original and log-GDP histograms.
- Explain what each point and each colour in the scatterplot mean.
- Interpret rho=-0.795 as a strong negative rank association among observed economies; do not infer a fixed percentage reduction in food insecurity per dollar of GDP.
- State that p=0.00005 is the minimum attainable value in this random-permutation run, not an exact probability or zero.
- Explain what the paired bootstrap CI describes and what uncertainty it omits.
- Explain why the pooled result may reflect regional differences and why small-region estimates are unstable.
- Discuss important omitted variables as possible explanations, not effects established by this analysis.
- Do not claim causation, global representativeness or a population-weighted world prevalence.

## Remaining work before submission

- Confirm reference periods for this release; rerun if needed.
- Agree on whether separately reported territories remain in the unit definition.
- Independently review and explain the cleaning audit and sensitivity results.
- Write the report in your own words using the outputs; confirm required AI acknowledgement.
- Upload to your actual GitHub repository and insert its URL.
- Add student names and group number; export and review the final PDF.
