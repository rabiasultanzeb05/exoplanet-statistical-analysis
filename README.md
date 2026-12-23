<div align="center">

# 🪐 What Shapes an Exoplanet?

### 6,473 worlds. 22 variables. One question: does the star decide the planet?

![R](https://img.shields.io/badge/R-276DC3?style=for-the-badge&logo=r&logoColor=white) ![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white) ![Plotly](https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white)

| 🌍 **6,473** | 🔭 **11** | 🖥️ **11** | 🎯 **0.84** |
|:---:|:---:|:---:|:---:|
| planets analysed | discovery methods | dashboard pages | cross-validated AUC¹ |

</div>

> **The short answer:** only partly. Host-star properties are weakly related to planet properties, while the way a planet was discovered is linked to large differences in what we see.

<sub>¹ Predicting disputed status; based on 54 disputed cases.</sub>

## 🔍 What we found

| Question | Answer |
|---|---|
| Does discovery method matter? | **Yes, a lot** (ε² = 0.18–0.35) |
| Do hotter stars host bigger planets? | **Only weakly** (ρ = 0.20) |
| Do older stars host different-sized planets? | **No meaningful association** (ρ = −0.06) |
| Do crowded systems have smaller planets? | **Modestly** (ρ = −0.25) |
| Do disputed records change the results? | **Barely** (medians move ≤ 1.2%) |

## 📊 Gallery

| Discoveries over time | What correlates with what |
|:---:|:---:|
| <img src="Advanced%20Statistics/figures/Fig17_annual_cumulative.png" width="420"> | <img src="Advanced%20Statistics/figures/Fig06_correlation_heatmap.png" width="420"> |
| **Planets by discovery method** | **Predicting disputed planets** |
| <img src="Advanced%20Statistics/figures/Fig08_boxplots_by_method.png" width="420"> | <img src="Advanced%20Statistics/figures/Fig16_ROC.png" width="420"> |

## What we did
Data cleaning · exploratory analysis · non-parametric tests (Mann-Whitney, Kruskal-Wallis, Dunn) · chi-square and Fisher tests · linear and logistic regression · diagnostics · sensitivity analysis

**Tools:** R, R Markdown, Python, Streamlit, pandas, SciPy, statsmodels, scikit-learn, Plotly

## Run the dashboard
```bash
cd exoplanet_dashboard/exoplanet_dashboard
pip install -r requirements.txt
streamlit run app.py
```

## Project structure
| Folder | Contents |
|---|---|
| `Data/` | Original and cleaned datasets |
| `Cleaning Code/` | Data cleaning notebook |
| `Advanced Statistics/` | R analysis, report, figures and tables |
| `exoplanet_dashboard/` | Interactive dashboard |

## Limitations
These are observational associations, not causes. Detection methods favour certain kinds of planets, and some variables are related partly by definition.
