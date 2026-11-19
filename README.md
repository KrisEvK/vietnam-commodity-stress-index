# CSSI: Composite Systemic Stress Index for Vietnamese Commodity Markets

Quantitative framework for measuring, aggregating, and forecasting systemic stress across Vietnam's key commodity sectors (2003-2024) using Two-Layer Principal Component Analysis (PCA), 3-State Gaussian Hidden Markov Models (HMM), and Granger Causality networks.

[![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)](https://www.python.org/)
[![hmmlearn](https://img.shields.io/badge/Model-Gaussian%20HMM-orange?style=flat-square)](https://hmmlearn.readthedocs.io/)
[![statsmodels](https://img.shields.io/badge/Econometrics-statsmodels-brightgreen?style=flat-square)](https://www.statsmodels.org/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-yellow?style=flat-square&logo=scikit-learn)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green?style=flat-square)](https://opensource.org/licenses/MIT)

---

## Overview

Commodity markets in emerging economies experience non-linear regime shifts, sudden liquidity crunches, and cross-asset contagion during macroeconomic and geopolitical shocks. Traditional linear indices rely on static weights and assume normal distributions, failing to capture time-varying correlations and sudden stress transitions.

This project develops a Composite Systemic Stress Index (CSSI) tailored to Vietnam across 264 monthly observations (January 2003 to December 2024). The framework tracks 5 core commodity groups:
1. **Coffee**: Domestic FOB export prices and global Robusta benchmarks.
2. **Energy**: Crude oil, refined petroleum, and natural gas indicators.
3. **Metals**: Industrial metals and input commodities.
4. **Domestic Agriculture (Agri_VN)**: Rice, rubber, and key domestic agricultural exports.
5. **Beverages**: Agricultural beverage commodities and processing proxies.

---

## Methodology

### 1. Dynamic Stress Aggregation (Two-Layer PCA)

Rather than assigning subjective or static weights, systemic stress across individual sub-indicators is aggregated through a two-layer PCA architecture:
- **Layer 1 (Sub-Index Construction)**: Continuous variables within each commodity group are transformed through empirical cumulative distribution functions (ECDF) to project observations onto a uniform scale $[0, 1]$. PCA determines internal sub-market weights based on explained variance.
- **Layer 2 (Cross-Sector Aggregation)**: The 5 sector indices are combined using dynamic cross-correlation matrices computed over rolling estimation windows. This captures periods of cross-market contagion where simultaneous distress across sectors amplifies systemic risk.

### 2. Regime-Switching Modeling (Gaussian HMM)

A continuous-emission Gaussian Hidden Markov Model classifies the aggregated stress index into 3 discrete latent regimes:
- **Regime 0 (Low Stress)**: Normal market conditions characterized by low volatility and stable equilibrium pricing.
- **Regime 1 (Moderate Stress)**: Elevated cross-market volatility and transitional uncertainty.
- **Regime 2 (High Stress)**: Acute systemic disruption, liquidity contraction, and severe price shocks.

The optimal state count ($K=3$) was selected via Bayesian Information Criterion (BIC) minimization, demonstrating a BIC improvement exceeding 64 points over 2-state and 4-state alternatives.

### 3. Model Benchmark and Ablations

To isolate the value of temporal transition dynamics, the 3-state Gaussian HMM was benchmarked against:
- **Gaussian Mixture Model (GMM)**: Evaluates clustering performance without Markovian temporal transition priors.
- **ARIMA Baseline**: Autoregressive Integrated Moving Average model forecasting conditional index mean without regime switching.

Diagnostic checks include:
- Ljung-Box test for residual autocorrelation.
- Durbin-Watson statistic for serial correlation.
- Bootstrap stability analysis across rolling temporal splits.

### 4. Early Warning System (EWS) and Event Validation

Regime posterior probabilities are mapped into early warning indicators and validated against historical shock episodes in Vietnam:
- 2008 Global Financial Crisis and commodity spike.
- 2011 Domestic macroeconomic tightening and inflation surge.
- 2020 Pandemic supply chain freeze.
- 2022 Global energy and agricultural supply shocks.

The framework demonstrates Area Under the ROC Curve (AUC) values between 0.935 and 0.990 across historical crisis identification windows.

### 5. Spillover Transmission (Granger Causality)

Pairwise Granger Causality tests across all 5 commodity sub-indices determine directional lead-lag transmission paths, mapping which sectors act as primary stress transmitters versus receivers during crisis periods.

---

## Repository Structure

```
vietnam-commodity-stress-index/
├── notebooks/
│   ├── 01_cssi_data_pipeline.ipynb      # Multi-source data ingestion, ECDF, and Two-Layer PCA
│   └── 02_cssi_hmm_modeling.ipynb       # Gaussian HMM training, GMM/ARIMA baselines, EWS, Granger
│
├── requirements.txt                     # Scientific Python dependencies
├── .gitignore                           # Checkpoints and data ignore rules
└── README.md
```

---

## Data Sources

The empirical pipeline ingests and harmonizes data from:
- **World Bank Commodity Price Data (Pink Sheet)**: Monthly international commodity benchmark prices.
- **Vietnam General Department of Customs & Ministry of Industry and Trade**: Historical FOB export values and volumes.
- **Federal Reserve Economic Data (FRED)**: Global macroeconomic proxies, interest rates, and trade indices.
- **Market Data via yfinance**: Global commodity futures and equity market index proxies.

---

## Setup and Execution

### 1. Installation

Clone the repository and install dependencies:

```bash
git clone https://github.com/KrisEvK/vietnam-commodity-stress-index.git
cd vietnam-commodity-stress-index

pip install -r requirements.txt
```

### 2. Running the Pipeline

Execute the notebooks sequentially in Jupyter Lab, VS Code, or Google Colab:

1. **Step 1: Data Processing and Aggregation**
   Open `notebooks/01_cssi_data_pipeline.ipynb` to download commodity price series, apply ECDF transformations, compute the rolling correlation matrices, and output the aggregated CSSI composite index.

2. **Step 2: Regime-Switching Modeling and Analysis**
   Open `notebooks/02_cssi_hmm_modeling.ipynb` to fit the Gaussian HMM, compute transition probabilities, run GMM and ARIMA benchmark comparisons, evaluate EWS ROC curves, and execute Granger causality tests.

---

## Citation

```bibtex
@misc{nguyen2025cssi,
  title  = {Composite Systemic Stress Index (CSSI) for Vietnamese Commodity Markets},
  author = {Nguyen, Huu Tri},
  year   = {2025},
  url    = {https://github.com/KrisEvK/vietnam-commodity-stress-index}
}
```

---

## License

This project is licensed under the MIT License.
