# Composite Systemic Stress Index (CSSI) for Vietnamese Commodity Markets

Quantitative framework for quantifying, aggregating, and monitoring systemic stress across Vietnam's key commodity sectors over the period 2003–2024 using Two-Layer PCA, 3-State Gaussian Hidden Markov Models (HMM), and Vector Autoregression (VAR) Granger causality.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![Model](https://img.shields.io/badge/Model-Gaussian%20HMM-orange?style=flat-square)](https://hmmlearn.readthedocs.io/)
[![Econometrics](https://img.shields.io/badge/Econometrics-statsmodels-brightgreen?style=flat-square)](https://www.statsmodels.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](LICENSE)

---

## Overview

Emerging commodity markets experience structural shifts, volatility spillovers, and liquidity pressures during macroeconomic disturbances. This project constructs a Composite Systemic Stress Index (CSSI) tailored to Vietnam across 5 core commodity groups:
1. **Coffee**: Domestic farmgate prices, realized FOB export unit values, and global Robusta/Arabica benchmarks.
2. **Energy**: Crude oil benchmarks (Brent/WTI), domestic refined products, and natural gas indicators.
3. **Metals**: Industrial metals (Copper, Aluminum, Iron Ore, Steel inputs).
4. **Domestic Agriculture (Agri_VN)**: Rice, rubber, cassava, and staple export commodities.
5. **Beverages**: Agricultural beverages including tea and cocoa.

The empirical sample spans **202 aligned monthly observations** from **September 2006 to December 2024**, following a 36-month burn-in period applied to raw historical data initialized in January 2003 (264 months total).

---

## Methodology

### 1. Two-Layer Aggregation Architecture

Stress aggregation is structured as follows:

- **Layer 1 (Sub-Index Construction)**: Continuous indicator series are transformed using a **36-month rolling z-score** ($z_t = (x_t - \mu_{36}) / \sigma_{36}$). The first principal component (PC1) is extracted via PCA for macroeconomic stress and supply stress sub-blocks. Each component is scaled using Min-Max normalization $[0, 1]$ and combined via a **70% macro / 30% supply** blend. *Metals* uses macro indicators only (100% macro). Empirical CDF (ECDF) transformations are not used.
- **Layer 2 (Cross-Sector Aggregation)**: The 5 sector indices are aggregated into the composite CSSI using **fixed, trade-based weights**:
  $$\text{CSSI}_t = 0.26 \times \text{Coffee}_t + 0.38 \times \text{Energy}_t + 0.19 \times \text{Metals}_t + 0.12 \times \text{Agri\_VN}_t + 0.05 \times \text{Beverages}_t$$
  Dynamic rolling correlations are not used in the primary index.

#### Robustness and Sensitivity Checks
- **Equal-weight aggregation**: Pearson correlation with baseline CSSI is $r = 0.886$.
- **PCA-based weights**: Pearson correlation with baseline CSSI is $r = 0.815$. First principal component loadings across sectors:
  - Coffee: **0.054**
  - Energy: **0.241**
  - Metals: **0.253**
  - Agri_VN: **0.390**
  - Beverages: **0.063**
- **Flipped coffee polarity check**: Yields $r = 0.721$, which falls below the $0.95$ robustness threshold designated in the pipeline.

---

### 2. Regime-Switching Modeling (Gaussian HMM)

A continuous-emission Gaussian Hidden Markov Model classifies the aggregated stress dynamics into 3 latent states:
- **State 0 (Low Stress)**: Normal market conditions, low volatility.
- **State 1 (Moderate Stress)**: Elevated cross-market volatility and transitional uncertainty.
- **State 2 (High Stress)**: Acute systemic disruption and liquidity contraction.

$K=3$ regimes is selected for economic interpretability. Model selection evaluates 30 random seeds across 3 covariance types (`full`, `diag`, `tied`), selecting the configuration minimizing the Bayesian Information Criterion (BIC).

When evaluating state selection by BIC on Coffee SSI, BIC decreases monotonically past $k=3$:

| States ($k$) | Coffee SSI BIC | Selection Note |
| :---: | :---: | :--- |
| $k=2$ | 93,988 | Under-segmented |
| $k=3$ | 83,835 | **Selected for economic interpretability** |
| $k=4$ | 81,543 | Intermediate fit |
| $k=5$ | 79,005 | Lowest BIC (flagged by optimization script) |

---

### 3. Model Benchmarks and Limitations

The Gaussian HMM is benchmarked against two alternatives:

- **Gaussian Mixture Model (GMM)**: Evaluates clustering performance without Markovian temporal transition priors. In terms of raw BIC, GMM reports values between $-96$ and $-214$, whereas HMM values range from $71,000$ to $90,000$. These BIC statistics reflect different likelihood formulations across continuous time-series models and independent density mixtures, making direct numerical comparison inappropriate.
- **ARIMA Baseline**: Auto-ARIMA benchmarks produce near-degenerate forecasts for binary crisis classification, yielding an AUC of **0.500** (equivalent to random assignment) in 3 of 5 sectors (Energy, Metals, Agri_VN), $0.461$ in Coffee, and $0.645$ in Beverages. HMM outperforms ARIMA on AUC in 5 of 5 sectors ($5/5$), primarily due to ARIMA's insensitivity to abrupt non-linear regime shifts.

---

### 4. Early Warning System (EWS) Performance

Posterior probabilities $P(\text{State } 2)$ serve as early warning indicators:
- **Per-Sector HMM AUC (1-month horizon)**:
  - Coffee: **0.965**
  - Energy: **0.980**
  - Metals: **0.935**
  - Agri_VN: **0.987**
  - Beverages: **0.989**
- **Composite CSSI AUC across forecast horizons**:
  - Horizon $h=1$ month: **0.973**
  - Horizon $h=3$ months: **0.876**
  - Horizon $h=6$ months: **0.754**
- **Bootstrap Stability**: 50 resamples drawing 80% of observations produce mean AUC scores ranging between **0.985 and 0.996** across sectors.

---

### 5. Spillover Transmission (Granger Causality)

Inter-sector transmission is evaluated through a Vector Autoregression (VAR) framework:
- Optimal lag order $p=3$ is selected via multivariate information criteria (AIC).
- Diagnostic testing includes multivariate Ljung-Box tests on VAR residuals and Durbin-Watson statistics to confirm residual whiteness before computing directional F-tests.

---

## Data Sources

The empirical pipeline utilizes the following sources (see [DATA.md](DATA.md) for full descriptions):
- **World Bank Commodity Price Data (Pink Sheet)**: International monthly price benchmarks.
- **USDA Foreign Agricultural Service (PSD)**: Ending stocks and domestic consumption for STU ratios.
- **NASA POWER Agroclimatology**: Monthly land surface temperature and weather anomalies (12.76°N, 108.02°E).
- **NOAA Climate Prediction Center**: Oceanic Niño Index (ONI).
- **Federal Reserve Bank of New York**: Global Supply Chain Pressure Index (GSCPI).
- **Baltic Exchange / Investing.com**: Baltic Dry Index historical freight data.
- **Federal Reserve Economic Data (FRED)**: VIX, Treasury yields, breakeven inflation, and risk spreads.
- **Yahoo Finance (`yfinance`)**: Commodity futures contracts.
- **Domestic Coffee Market Records**: Central Highlands raw bean prices and realized FOB export volume/value statistics.

---

## Limitations

1. **Fixed Trade Weights**: Sector aggregation weights (Coffee 0.26, Energy 0.38, Metals 0.19, Agri_VN 0.12, Beverages 0.05) are fixed heuristic weights rather than dynamically estimated time-varying weights.
2. **In-Sample Evaluation**: AUC metrics and EWS validation are conducted in-sample across historical shock windows.
3. **Event Labeling**: Binary crisis benchmarks used for ROC-AUC scoring are calibrated from realized tail-risk periods, introducing potential circularity.
4. **ARIMA Baseline**: The benchmark ARIMA models collapse to near-random walks ($d=1, p=0, q=0$) in multiple sectors, lowering the competitive baseline for comparison.

---

## Reproducing the Pipeline

### 1. Environment Setup

```bash
git clone https://github.com/KrisEvK/vietnam-commodity-stress-index.git
cd vietnam-commodity-stress-index
pip install -r requirements.txt
```

### 2. Data Directory Setup

Create a `Data/` folder in the repository root and populate it with the offline files listed in [DATA.md](DATA.md).

### 3. Execution Order

Run the notebooks sequentially:
1. `notebooks/01_cssi_data_pipeline.ipynb`: Preprocesses raw data, extracts rolling z-scores, computes PC1, and generates `Data/cssi_results.csv`.
2. `notebooks/02_cssi_hmm_modeling.ipynb`: Trains the 3-state Gaussian HMM, runs benchmark models (GMM, ARIMA), evaluates EWS AUC, and computes VAR Granger causality.

---

## Dashboard

An interactive Streamlit monitoring dashboard is provided in `app.py`:

```bash
streamlit run app.py
```

---

## Citation

```bibtex
@misc{nguyen2026cssi,
  title  = {Composite Systemic Stress Index (CSSI) for Vietnamese Commodity Markets},
  author = {Nguyen, Huu Tri},
  year   = {2026},
  url    = {https://github.com/KrisEvK/vietnam-commodity-stress-index}
}
```

---

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details (Copyright 2026 Nguyen Huu Tri).
