<p align="center">
  <img src="Exoplanet_Statistics_Presentation.jpg" width="100%">
</p>

### An End-to-End Statistical Research Project Using NASA Exoplanet Archive Data

[![R](https://img.shields.io/badge/R-Statistical_Analysis-276DC3?logo=r&logoColor=white)](https://www.r-project.org/)
[![Python](https://img.shields.io/badge/Python-Data_Analysis-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Interactive_Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NASA](https://img.shields.io/badge/Data-NASA_Exoplanet_Archive-0B3D91)](https://exoplanetarchive.ipac.caltech.edu/)

## Overview

How do planetary characteristics relate to one another, and to the stars they orbit? Do discovery methods influence the types of exoplanets we observe?

This project investigates these questions through a comprehensive statistical analysis of confirmed exoplanets using data from NASA's Exoplanet Archive.

Rather than limiting the investigation to descriptive summaries, the project combines exploratory data analysis, non-parametric hypothesis testing, correlation analysis, multiple regression models, logistic regression, model diagnostics, and sensitivity analysis to examine relationships within planetary systems and identify patterns in exoplanet discoveries.

The research is accompanied by an interactive Streamlit dashboard that allows users to explore the dataset, statistical findings, model results, and discovery trends.

## Research Objectives

The investigation focuses on six primary research questions:

1. How are planetary radius, mass, and orbital period distributed?
2. What statistical relationships exist between planetary characteristics?
3. How are host-star properties associated with planetary characteristics?
4. Do planetary characteristics differ across exoplanet discovery methods?
5. How have exoplanet discoveries evolved over time?
6. Does planetary system multiplicity influence observed planetary characteristics?

## Dataset

**Source:** [NASA Exoplanet Archive — Planetary Systems Composite Parameters (PSCompPars)](https://exoplanetarchive.ipac.caltech.edu/)

| Dataset characteristic | Description |
|---|---|
| Observations | 6,473 confirmed planets |
| Original variables | 325 |
| Selected research variables | 22 |
| Unit of observation | One confirmed planet |
| Data download date | November 21, 2026 |

The research dataset contains planetary characteristics, host-star properties, discovery information, system-level variables, and a planetary controversy flag.

### Key variables

- **Planetary:** Radius, mass, density, orbital period, semi-major axis, eccentricity, equilibrium temperature and insolation.
- **Host stars:** Effective temperature, stellar mass, stellar radius and stellar age.
- **Discovery:** Discovery method, year, facility and discovery location.
- **System characteristics:** Number of stars, number of planets and system distance.

## Methodology

The analysis follows a structured statistical research workflow.

### 1. Data Cleaning and Preparation

- Selected 22 research-relevant variables from the original 325-column dataset.
- Standardised text fields and missing-value placeholders.
- Converted measurement and count variables into appropriate numeric types.
- Applied physical validity checks to scientific measurements.
- Inspected duplicate planet identifiers.
- Screened potential outliers using the Interquartile Range (IQR) method.
- Preserved observations rather than automatically deleting extreme values or imputing missing scientific measurements.

**Data preservation:** All 6,473 planet records were retained.

### 2. Descriptive Statistics and Exploratory Data Analysis

- Mean, median, variance and standard deviation.
- Quartiles, range and interquartile range.
- Skewness and excess kurtosis.
- Distribution analysis using histograms and boxplots.
- Logarithmic transformations to investigate highly skewed variables.
- Discovery-method and discovery-location frequency analysis.
- Outlier identification and examination.

### 3. Correlation Analysis

Investigated relationships using:

- Spearman's rank correlation.
- Pearson correlation on logarithmically transformed variables.
- Confidence intervals and multiple-testing adjustments.
- Correlation matrices and heatmaps.

### 4. Inferential Statistics

Applied statistical tests to investigate group differences and associations:

- Shapiro-Wilk normality test.
- Levene's test for homogeneity of variance.
- Mann-Whitney U test.
- Kruskal-Wallis test.
- Dunn's post-hoc comparisons with Holm adjustment.
- Chi-square test of independence.
- Fisher's exact test.
- Effect-size measures, including rank-biserial correlation, epsilon-squared and Cramér's V.

### 5. Regression Modelling

Developed and evaluated multiple regression models:

| Model | Research focus |
|---|---|
| M1 | Planetary mass predicted by planetary radius |
| M1b | Mass-radius relationship incorporating discovery method |
| M2 | Equilibrium temperature explained by stellar and orbital characteristics |
| M3 | Planetary radius explained by orbital period, stellar temperature, stellar age and discovery method |

Logarithmic transformations were used to examine nonlinear power-law relationships through linear regression.

### 6. Regression Diagnostics

Evaluated model assumptions and reliability using:

- Breusch-Pagan heteroscedasticity testing.
- Shapiro-Wilk residual normality testing.
- Variance Inflation Factor (VIF).
- Cook's distance and influential-observation analysis.
- Ramsey RESET test.
- Residual and diagnostic plots.

HC3 heteroscedasticity-robust standard errors were used when interpreting regression coefficients.

### 7. Logistic Regression

Developed a binary logistic regression model to investigate factors associated with controversial exoplanet records.

Model evaluation included:

- Adjusted odds ratios.
- Confidence intervals.
- Likelihood-ratio testing.
- McFadden's pseudo-\(R^2\).
- Receiver Operating Characteristic (ROC) curve.
- Area Under the Curve (AUC).
- 10-fold cross-validation.

### 8. Discovery Trends and Sensitivity Analysis

- Examined annual and cumulative exoplanet discoveries.
- Compared discovery methods across different periods.
- Identified the most productive discovery facilities.
- Compared planetary characteristics across discovery eras.
- Tested the robustness of findings after excluding controversial records and examining extreme observations.

## Key Findings

The analysis revealed several interesting patterns:

| Finding | Statistical result |
|---|---|
| Mass-radius relationship | Spearman's ρ = 0.930 |
| Orbital period and semi-major axis | Spearman's ρ = 0.991 |
| Mass-radius regression | R² = 0.841 |
| Equilibrium-temperature regression | R² = 0.690 |
| Planetary-radius regression | R² = 0.253 |
| Logistic regression | AUC = 0.857 |
| Peak discovery year | 2016: 1,504 planets |
| Most productive facility | Kepler: 2,787 planets |

### Interpretation

- Planetary mass and radius demonstrate a strong positive association.
- Orbital period and semi-major axis exhibit an exceptionally strong relationship.
- Host-star properties generally show weaker associations with planetary characteristics than planetary variables show with one another.
- Discovery methods are associated with substantial differences in observed planetary characteristics, reflecting observational and detection biases.
- Kepler-era discoveries account for a substantial proportion of the dataset.
- Sensitivity analysis indicates that excluding controversial records does not materially change the main findings.

**An important research consideration:** These results describe statistical associations within the analysed archive. They should not automatically be interpreted as causal relationships or as representative of all existing planetary systems.

## Interactive Streamlit Dashboard

The project includes an interactive dashboard built in Python and Streamlit, translating the statistical investigation into an accessible exploration experience.

The dashboard contains 11 sections:

1. Project Overview
2. Data Exploration and Quality
3. Descriptive Statistics
4. Inferential Statistics
5. Regression Models
6. Regression Diagnostics
7. Logistic Regression
8. Discovery Trends
9. Discovery Eras
10. Sensitivity and Robustness
11. Findings and Conclusions

### Dashboard capabilities

- Interactive filters for discovery year, method and location.
- Dynamic statistical tables and visualisations.
- Interactive Plotly charts.
- Regression results and diagnostic visualisations.
- Statistical hypothesis testing and effect-size interpretation.
- Downloadable CSV results.
- Research findings presented alongside statistical outputs.

The dashboard computes its results from the cleaned dataset rather than relying on manually entered result tables.

## Technologies and Tools

| Technology | Application |
|---|---|
| R | Statistical computing and research analysis |
| R Markdown | Reproducible analytical reporting |
| Python | Dashboard development and statistical computing |
| Pandas & NumPy | Data manipulation and numerical operations |
| SciPy | Statistical hypothesis testing |
| Statsmodels | Regression modelling and diagnostics |
| Scikit-learn | Logistic regression and model evaluation |
| Streamlit | Interactive dashboard development |
| Plotly | Interactive data visualisation |
| Git & GitHub | Project version control and documentation |

## Repository Structure

```text
exoplanet-statistical-analysis/
│
├── README.md
│
├── analysis/
│   ├── advanced stats projectrmd.Rmd
│   ├── advanced-stats-projectrmd.html
│   ├── figures/
│   └── tables/
│
├── data/
│   └── NASA_Exoplanets_Cleaned_Complete_Dataset.csv
│
├── dashboard/
│   ├── app.py
│   ├── requirements.txt
│   ├── utils/
│   ├── views/
│   ├── data/
│   ├── tests_harness.py
│   └── tests_sweep.py
│
└── Exoplanet_Statistics_Presentation.pptx
```

## Running the Interactive Dashboard

### Prerequisites

- Python 3.10 or higher.
- pip package manager.

### Installation

Clone the repository:

```bash
git clone https://github.com/YOUR-USERNAME/exoplanet-statistical-analysis.git
```

Navigate to the dashboard directory:

```bash
cd exoplanet-statistical-analysis/dashboard
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Launch the dashboard:

```bash
streamlit run app.py
```

Open the local address displayed in your terminal, usually:

```text
http://localhost:8501
```

## Research Limitations

Several considerations are important when interpreting the findings:

- Missing measurements result in different sample sizes across analyses.
- Measurement uncertainty is not explicitly modelled.
- Transit and Kepler discoveries dominate the available dataset.
- Detection and selection biases may influence observed distributions.
- Regression assumptions are not fully satisfied, requiring robust inference.
- The logistic regression analysis contains a relatively small number of controversial records.

### Future Research Directions

- Incorporating measurement uncertainty through weighted or Bayesian models.
- Accounting for survey completeness and detection bias.
- Investigating missing-data mechanisms and multiple imputation.
- Exploring nonlinear and mixed-effects models.
- Extending the investigation using future NASA Exoplanet Archive releases.

## Project Deliverables

- Statistical research analysis in R Markdown.
- Cleaned NASA exoplanet research dataset.
- Statistical tables and visualisations.
- Interactive Python Streamlit dashboard.
- Research presentation.

## Contributors

**Advanced Statistics Research Project**

- Mirha Shahzad
- Batool Zehra
- Rabia Sultan


---

*Academic research project exploring the statistical relationships between exoplanet characteristics, host stars and astronomical discovery patterns using NASA Exoplanet Archive data.*
