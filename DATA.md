# Dataset Specification and Requirements

This document outlines the data requirements for reproducing the Composite Systemic Stress Index (CSSI) for Vietnamese commodity markets.

> **Note**: Files located in the `Data/` directory are local-only and are **not committed** to the version control repository. Users must place the required input files into `Data/` before running the pipeline.

---

## 1. Local Offline Data Files (`Data/`)

The following files are required in `Data/` for `01_cssi_data_pipeline.ipynb`:

| Filename | Source | Description & Role in Pipeline |
| :--- | :--- | :--- |
| `CMO-Historical-Data-Monthly.xlsx` | World Bank Commodity Price Data (Pink Sheet) | Monthly international benchmark commodity prices (2003–2024) across 19+ commodity series (Energy, Metals, Agriculture, Beverages). |
| `psd_alldata.csv` *(or `psd_coffee.csv`)* | USDA Foreign Agricultural Service (PSD Database) | Annual supply, ending stocks, and consumption figures used to compute Stock-to-Use (STU) ratios for Coffee, Cotton, Rice, and Sugar. |
| `giacaphe_nhanxo_trungbinh_taynguyen.xlsx` | Vietnam Domestic Market Records | Historical average farmgate prices for green coffee beans in the Central Highlands (Tây Nguyên) region (VND/kg converted to USD/tonne). |
| `Luong_va_giatri_xuatkhau_caphe_vietnam.xlsx` | Vietnam Coffee Export Statistics | Monthly export volumes (tonnes) and total turnover (USD) from 2009–2025, used to derive realized Vietnam FOB export prices. |
| `POWER_Point_Monthly_20100101_20251231_012d76N_108d02E_LST.csv` | NASA POWER Agroclimatology | Monthly Land Surface Temperature (LST) and climatological observations for coordinates 12.76°N, 108.02°E (Đắk Lắk province). |
| `Baltic Dry Index Historical Data.csv` | Investing.com / Baltic Exchange | Historical maritime shipping freight rates; serves as shipping cost proxy and offline fallback for global supply chain pressure. |
| `gia_caphe_robusta_nhanxo_vn.xlsx` | Domestic Price Archives | Historical spot price records for domestic robusta coffee beans. |
| `datadientichcaphe_vn.xlsx`, `data_sanluong_vn.xlsx` | Agricultural Census Series | Vietnam coffee planted area and production volume metrics. |
| `CMO-October 2025-*.xlsx` | World Bank Commodity Markets Outlook | Commodity outlook reports and commodity forecast reference tables. |

---

## 2. Dynamic Runtime Downloaded Series

The pipeline automatically fetches the following time series during notebook execution if network connectivity is available:

- **Federal Reserve Economic Data (FRED)**:
  - `VIXCLS`: CBOE Volatility Index (VIX)
  - `DCOILWTICO`, `DCOILBRENTEU`: WTI and Brent Crude Oil spot benchmarks
  - `DTWEXBGS`: Trade-weighted U.S. Dollar Index
  - `T10YIE`: 10-Year Breakeven Inflation Rate
  - `BAA10Y`: Moody's Seasoned Baa Corporate Bond Yield Relative to 10Y Treasury
  - `BAMLH0A0HYM2`: ICE BofA US High Yield Option-Adjusted Spread
  - `PRUBBUSDM`, `PCOPPUSDM`: World Bank commodity indices hosted on FRED

- **Yahoo Finance (`yfinance`)**:
  - Global futures contracts: `KC=F` (Coffee C), `RC=F` (Robusta), `HG=F` (Copper), `GC=F` (Gold), `CL=F` (Crude Oil), `NG=F` (Natural Gas), `ZC=F` (Corn), `ZR=F` (Rice), `ZS=F` (Soybeans), `SB=F` (Sugar), `CT=F` (Cotton), `CC=F` (Cocoa).

- **NOAA Climate Prediction Center**:
  - Oceanic Niño Index (ONI) monthly values tracking El Niño / Southern Oscillation anomalies.

- **Federal Reserve Bank of New York**:
  - Global Supply Chain Pressure Index (GSCPI) monthly excel data.

---

## 3. Pipeline Output Files

Running `notebooks/01_cssi_data_pipeline.ipynb` outputs:
- `Data/cssi_results.csv`: Aligned sub-indices (`SSI_Coffee`, `SSI_Energy`, `SSI_Metals`, `SSI_Agri_VN`, `SSI_Beverages`) and composite `CSSI`.
- `Data/cssi_vn_world_prices.csv`: Domestic vs. international coffee price comparisons and FOB spreads.

Running `notebooks/02_cssi_hmm_modeling.ipynb` outputs model evaluation tables:
- `cssi_model_results.csv`, `cssi_regimes.csv`, `cssi_ews.csv`, `cssi_concordance.csv`, `cssi_granger_pvalues.csv`.
