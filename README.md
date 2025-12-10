# Commodity Price Seasonality & Anomaly Detection

This project analyzes long-term commodity prices (Brent crude oil) to detect **seasonality** and identify **anomalies** that may correspond to **geopolitical or macroeconomic events**. It combines classical time-series preprocessing with **Fast Fourier Transform (FFT)**, seasonal decomposition, and residual-based anomaly detection.

---

## Project Goals

- Load ~20 years of daily commodity price data (e.g. Brent crude).
- Detect **annual (1-year)** and **semiannual (0.5-year)** seasonality using **FFT**.
- Build a **365-day seasonal pattern** by averaging detrended prices by day-of-year.
- Identify dates where prices **contradict** the expected seasonal behavior (large residuals).
- Visualize how actual prices deviate from **trend + seasonality** and highlight anomalies.

---

## Dataset & Kaggle Notebook

This work was first developed and tested in a Kaggle environment.

👉 **Kaggle project:** https://www.kaggle.com/code/chocosof/seasonality-analysis-project

---

## Methods

1. **Data loading & preprocessing**
   - Read CSV with `pandas`, parse dates, set `Date` as index.
   - Restrict to the last 20 calendar years using `pd.DateOffset(years=20)`.
   - Resample to **daily frequency** and interpolate missing days.

2. **Trend removal (detrending)**
   - Compute a **365-day centered rolling mean** as a smooth trend.
   - Subtract the trend from the price series to obtain a **detrended** series.

3. **Seasonality detection with FFT**
   - Apply **real-valued FFT** (`np.fft.rfft`) to the detrended series.
   - Convert frequencies from cycles/day to **cycles/year**.
   - Inspect amplitude near **1 cycle/year** and **2 cycles/year** (1-year and 0.5-year periods).
   - Plot the **Fourier spectrum** (amplitude vs cycles/year).

4. **Seasonal component (1-year pattern)**
   - Compute **day-of-year (1–365)** for each observation.
   - Handle leap years by mapping day 366 → 365.
   - Average detrended values by day-of-year to obtain a **365-day seasonal pattern**.
   - Map this seasonal pattern back to each date.

5. **Residuals & anomaly detection**
   - Compute **Residual = Detrended − Seasonal**.
   - Estimate residual standard deviation σ.
   - Flag anomalies where `|Residual| > 2σ`.
   - Visualize, for a selected year, the **actual price**, **trend + seasonal**, and **anomalies**.

---

## Repository Structure

```text
.
├─ data/
│  └─ BrentOilPrices.csv
├─ figures/
│  ├─ fft_spectrum.png
│  ├─ example_year_anomalies_2010.png
│  └─ example_year_anomalies_2022.png
├─ src/
│  └─ seasonality_analysis.py   # main script with the code
├─ README.md
└─ requirements.txt