# An Exploratory and Statistical Analysis on Economic Prosperity and Food Insecurity Across Countries Worldwide

KIE4033 Data Analytics, Assignment 1 · Semester 1, Session 2026/2027

Department of Electrical Engineering, Universiti Malaya

Group A1 · Bong Jiong Zhi (23005094/1) and Justin Lau Jun Wei (23005120/1)

**[Read the submission report (PDF)](outputs/KIE4033_Asgn1_GroupA1.pdf)** · [Open the interactive report](https://raw.githack.com/B-Bong/Assignment1-DA/main/outputs/KIE4033_Asgn1_GroupA1.html)

The [HTML file](outputs/KIE4033_Asgn1_GroupA1.html) can also be downloaded and opened locally. Its Methods Overview links each statistical technique to the relevant section of the report.

## Study and findings

The study compares moderate or severe food insecurity with purchasing-power-adjusted GDP per capita across economies. The 2024 food-insecurity label covers 2023–2025, so the primary analysis pairs it with mean GDP per capita over the same three years.

- Of 217 candidate economies, 130 had complete observations. Each economy receives equal weight. The median prevalence of food insecurity was 19.4%, with individual estimates ranging from 1.0% to 88.1%.
- Higher GDP per capita was associated with lower prevalence. Spearman’s rank correlation was −0.7952 (95% paired bootstrap interval −0.8464 to −0.7205). In the fitted model, doubling GDP per capita corresponded to 11.2 percentage points lower predicted prevalence.
- Angola’s reported prevalence was 37.7 percentage points above its fitted value, while Mali’s was 34.7 points below. Regional coverage varies, and the cross-sectional comparison cannot establish cause and effect.

## Reproduce the analysis

From the repository root, install the dependencies and run the analysis. The recorded run used Python 3.11.9 and random seed 4033. Exact package versions and input hashes are in the [run manifest](outputs/run_manifest.json).

```sh
python -m pip install -r requirements.txt
python analysis.py
```

The script reads the two archived World Development Indicators downloads in [data/raw](data/raw) and rebuilds the [analysis dataset](data/processed/analysis_ready.csv), [14 CSV tables](outputs/tables), [seven figures](outputs/figures), and run manifest. The submission documents are maintained separately.

To explore the results after running the script, open the notebook from the same directory.

```sh
jupyter notebook Food_Security_Analysis.ipynb
```

## Data sources

- [World Bank — GDP per capita, PPP (constant 2021 international dollars)](https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD)
- [FAO via World Bank — prevalence of moderate or severe food insecurity](https://data.worldbank.org/indicator/SN.ITK.MSFI.ZS)
