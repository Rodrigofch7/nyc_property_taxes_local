# NYC Property Tax: Horizontal-Equity Audit

Do comparable New York City properties carry comparable assessments? This project compares each property's FY2026
assessed value per square foot with the median of a peer group of similar properties, labels it as above, within or
below 15% of that median, and trains classifiers to predict the FY2026 label from FY2020 to FY2025 history.

A course project for CAPP 30254, Machine Learning for Public Policy, at the University of Chicago, Spring 2026, by
Ahmed Raza Khan Lodhi, Muhammad Faizan Imran and Rodrigo França Chaves. Rodrigo França Chaves designed the
peer-group labeling method and wrote the data pipeline and model training code.

**Dashboard: [rodrigofch7.github.io/nyc-property-tax](https://rodrigofch7.github.io/nyc-property-tax/)**

[![The dashboard's property lookup: one Staten Island home's FY2026 value per square foot against its peer group, and its assessed value and label from FY2020 to FY2026](images/dashboard.jpg)](https://rodrigofch7.github.io/nyc-property-tax/)

The original Streamlit dashboard (`app_deploy/app.py`, at nycpropertytaxes.streamlit.app) now redirects to the
page above. Its code is in the git history at commit `ceef528`.

## Finding

Of the 1,097,559 properties that receive a label, **43% sit outside 15% of their peer-group median**: 245,256 above
it and 227,273 below it.

| FY2026 label | Properties | Share |
|---|---:|---:|
| Within 15% of the peer median (`fairly_valued`) | 625,030 | 56.3% |
| More than 15% above (`overvalued`) | 245,256 | 22.1% |
| More than 15% below (`undervalued`) | 227,273 | 20.5% |
| No label (`unknown`) | 12,886 | 1.2% |
| **Total** | **1,110,445** | |

**What the labels mean.** The peer definition and the 15% threshold are our choices. A property outside the band
has an assessment far from the median of the group we defined for it, so the labels measure dispersion within
comparable groups, not proven misassessment. The code's names (`overvalued`, `undervalued`) refer to the assessment
relative to peers, not to market value. A property has no label when it has no positive FY2026 assessed value or
no peer group of at least 10 properties even at the coarsest level.

## Peer groups

`classifying_data.py` compares assessed value per square foot (`FINACTTOT / GROSS_SQFT`) within peer groups defined
on six dimensions, with a five-level fallback when a group has fewer than 10 properties:

1. Borough, building class, tax class, decade built, size band, market value band
2. The same without size band
3. The same without decade built
4. Borough, building class, tax class
5. Borough, building class

93.2% of labeled properties resolve at the finest level. Two choices shape the groups:

- **Size bands are nearly empty.** The code asks for five quintiles of residential floor area, but 73.4% of properties
  record none, so only two bands exist, split at 791 sq ft, and every one- and two-family home falls in the lower
  one. For most homes the size dimension does not separate peers.
- **Value bands are ventiles.** FY2025 market value is cut into 20 bands across all properties (properties with no
  FY2025 market value get the median, so they share one band). Twenty bands instead of five keep peers close in
  value. For example, of the 951 two-family homes (class B2) in Queens built in the 1940s, the five-band group holding
  the median home spans $398,000 of market value; with 20 bands, its 396 homes split into four groups spanning
  $61,000 to $149,000.

The same method labels each earlier year, FY2020 to FY2025, and those labels become features.

## Models

The models predict the FY2026 label. Their scores measure how well earlier history predicts these labels; they
are not a test of whether assessments are accurate.

**Features.** `feature_engineering.py` builds 138 features with no FY2026 information. Six were removed: three
duplicates or near duplicates (`ASSESS_PER_SQFT`, `LAND_TO_TOTAL`, `LOG_PYACTTOT`) and three ZIP code sale
aggregates with zero LightGBM importance (`ZIP_MEDIAN_SALE_PRICE`, `ZIP_SALE_VOLUME`, `SALE_VS_ZIP_MEDIAN`).

| Group | Examples |
|---|---|
| Property structure | `LOG_GROSS_SQFT`, `SQFT_PER_UNIT`, `COVERAGE_RATIO`, `BUILDING_AGE`, `BUILDING_ERA` |
| FY2025 assessment | `LOG_ASSESS_PER_SQFT`, `MKT_TO_ASSESS`, `LOG_MKT_TO_ASSESS` |
| ZIP code aggregates | `ZIP_MEAN_ASSESS`, `ZIP_ASSESS_STD`, `ASSESS_VS_ZIP_MEDIAN` |
| Building class aggregates | `ASSESS_VS_BLDG_CLASS_MEDIAN` |
| Year-over-year change | `ASSESS_YOY_FY{yr}`, `MKT_YOY_FY{yr}`, `LAND_YOY_FY{yr}` |
| Change in the change | `ASSESS_ACCEL_FY{yr}` |
| Trend and volatility | `ASSESS_TREND`, `ASSESS_VOLATILITY`, `MKT_VS_ASSESS_TREND_SPREAD` |
| Linear projection to FY2026 | `PROJ_FINACTTOT_FY2026`, `PROJ_RATIO_*`, `PROJ_RESID_*` |
| Earlier labels | `overvalued_{yr}`, `undervalued_{yr}`, `fairly_valued_{yr}` |
| Label consistency | `CONSISTENT_OVERVALUED`, `DOMINANT_CLASS`, `ASSESS_AT_CAP` |
| Sales (30.9% of properties match one) | `LAST_SALE_PRICE`, `SALE_TO_ASSESS_RATIO`, `SALE_PRICE_PER_SQFT`, `LOG_SALE_TO_ASSESS` |
| Interaction | `AGE_X_ASSESS_PER_SQFT` |
| Categorical codes | `BORO_CODE`, `BLDG_CLASS_CODE`, `ZIP_CODE_CODE`, `ZONING_CODE` |

**Split.** 80% train (878,047) and 20% test (219,512), stratified by label.

| Model | Test accuracy | Test macro F1 |
|---|---:|---:|
| LightGBM | **0.8761** | **0.8672** |
| SGD, L2 penalty | 0.8149 | 0.8027 |
| SGD, elastic net | 0.8143 | 0.8024 |
| SGD, L1 penalty | 0.7909 | 0.7733 |
| Majority class (always "within 15%") | 0.5695 | 0.2419 |

- **LightGBM** (`non_linear_ml_models.py`). The hyperparameters in `models/best_params.json` come from a search
  (20 candidates, 5-fold cross-validation on a 300,000-property subsample) run on an earlier version of the labels
  that used five value bands. With those cached hyperparameters, the final model is also fit on a 300,000-property
  subsample. Set `FORCE_RETUNE = True` to search again.
- **Linear models** (`linear_ml_models.py`). Standardized features, PCA to 60 components (about 99.2% of the
  variance), then `SGDClassifier`; tuned and fit on a 100,000-property subsample of the training set.
- **Retrain check (30 December 2026).** Retraining LightGBM from the committed data reproduces the scores above
  (0.8761 and 0.8672), and the confusion matrix and feature importance plots in `outputs/` come out byte for byte the
  same. The fitted model (134 MB) is therefore no longer committed; `non_linear_ml_models.py` rebuilds it in
  `models/lgbm_model.pkl`.

## Data

| Source | Coverage used |
|---|---|
| [NYC Department of Finance, Property Assessment Roll archives](https://www.nyc.gov/site/finance/property/property-assessment-roll-archives.page) | Final rolls FY2020 to FY2026, tab-delimited text, one file for tax class 1 and one for classes 2 to 4 each year |
| [NYC Department of Finance, Annualized Sales](https://www.nyc.gov/site/finance/property/property-annualized-sales-update.page) | 2015 to 2024, one Excel file per borough and year |

- FY2026 is the base: 1,162,601 roll records, of which 52,156 with no gross floor area are dropped, leaving
  1,110,445. Earlier years are joined by BBL (borough, block and lot).
- `sales_data.py` keeps sales above $10,000 (576,368). The sales features use only sales of $50,000 or more.

## Setup

Requires Python 3.13, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com/), which stores the
parquet files.

```bash
git lfs install
git clone https://github.com/Rodrigofch7/nyc_property_taxes_local.git
cd nyc_property_taxes_local
uv sync
```

The clone includes the labeled panel (`data/processed_labeled_data.parquet`) and the cleaned sales
(`data/sales_clean.parquet`), so the model scripts run without the raw data:

```bash
uv run python python_scripts/non_linear_ml_models.py   # LightGBM: models/, outputs/
uv run python python_scripts/linear_ml_models.py       # SGD models: models/, outputs/
uv run python python_scripts/diagnostics.py            # checks on data and models, no training
```

## Rebuilding the data from the raw files

Download the roll and sales files for the years above and unzip each roll archive into a folder of the same name
(`for f in *.zip; do unzip "$f" -d "${f%.zip}"; done`). Put the sales files in a folder named `01.sales_data`, with
names that start with the year (for example `2015_bronx.xls`). The scripts look for the raw files in `data/raw/`,
or in the folder named by `NYC_RAW_DIR`:

```text
<NYC_RAW_DIR>/
  tc1_20/propmast_tc1_2020.txt             tc24_20/propmast_tc24_2020.txt
  tc1_21/tc1_21.txt                        tc234_21/tc234_21.txt
  tc1_22/tc1_22.txt                        tc234_22/tc1234_22.txt
  final_tc1_2023/final_tc1_2023.txt        final_tc234_2023/final_tc234_2023.txt
  fy24_tc1/fy24_tc1.txt                    fy24_tc234/fy24_tc234.txt
  fy25_tc1/PROPMAST_TC1_T2025_FIN.TXT      fy25_tc234/PROPMAST_TC234_T2025_FIN.TXT
  fy26_tc1/PROPMAST_TC1_T2026_FIN.TXT      fy26_tc234/PROPMAST_TC234_T2026_FIN.TXT
  01.sales_data/2015_bronx.xls ... 2024_statenisland.xlsx
```

Then run, in order:

```bash
export NYC_RAW_DIR=/path/to/raw/files
uv run python python_scripts/processing_assessment_data.py   # data/interim/assessment_FY2020.parquet to FY2026
uv run python python_scripts/merging_assessment_data.py      # data/assessment_wide.parquet
uv run python python_scripts/sales_data.py                   # data/sales_clean.parquet
uv run python python_scripts/classifying_data.py             # data/processed_labeled_data.parquet
```

`processing_assessment_data.py` reads the rolls in 100,000-row chunks, keeps real property records
(`RECTYPE == "1"`) and 27 columns, and builds the BBL key. Paths are set in `python_scripts/project_paths.py`.

## Repository layout

```text
python_scripts/
  project_paths.py                 data, model and output folders; NYC_RAW_DIR
  processing_assessment_data.py    raw rolls to one parquet per fiscal year
  merging_assessment_data.py       FY2026 base with FY2020 to FY2025 values joined by BBL
  sales_data.py                    sales files to one clean parquet
  classifying_data.py              peer groups and labels, FY2020 to FY2026
  feature_engineering.py           the 138 features, shared by the model scripts
  hyperparameter_tuning.py         search with checkpoints that survive interruption
  non_linear_ml_models.py          LightGBM
  linear_ml_models.py              SGD with L2, L1 and elastic net penalties
  diagnostics.py                   checks on data and models
data/                              labeled panel and cleaned sales (Git LFS)
models/                            fitted linear models, scaler, encoders, feature list, cached hyperparameters
outputs/                           confusion matrices, feature importance, linear model results
app_deploy/
  app.py                           redirect page for the old Streamlit address
  sample_properties.json           the first dashboard's 100 example properties, kept in the new lookup
```

`models/linear_features.pkl` is the same 138-feature list as `models/features.pkl`.
