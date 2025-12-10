# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All"
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
# Printing the full path for all folders and files inside '/kaggle/input'
# for dirname, _, filenames in os.walk('/kaggle/input'): # _ is for subfolders
#    for filename in filenames:
#        print(os.path.join(dirname, filename))

# Files are located in "/kaggle/input/<dataset-name>/name" #

#################################################################################
# ===============================================================================
# 1. Load and preprocess data

csv_file = "data/BrentOilPrices.csv"

Table = pd.read_csv(
    csv_file,
    parse_dates=["Date"],                               # column from a string into a real datetime object
    dayfirst=True                                       # YYYY-MM-DD
)

Table = Table[["Date", "Price"]].dropna()               # removes rows where either Date or Price is missing
Table = Table.set_index("Date").sort_index()

# If we want to limit to the last 20 years of data
end_date = Table.index.max()
start_date = end_date - pd.DateOffset(years=20)         # DateOffset counts in calendar-way dates
Table = Table.loc[start_date:end_date]

print("Data range after trimming:", Table.index.min(), "to", Table.index.max())

# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 2. Resample to evenly spaced daily

# FFT (Fast Fourier Transform) requires (approximately) regular spacing, so we go to daily frequency
# FFT tells you whether your time series contains periodic patterns, and how strong those patterns are
Table_daily = Table.resample("D").interpolate("time")

# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 3. Detrend the series (remove slow trend)

# Use a 365-day rolling mean as a "trend" approximation
# You can adjust the window size depending on the data
rolling_window = 365

# Trend is a smooth, slow-moving curve representing the long-term price evolution
# For each date, take the previous 365 days of data (or ±182 days if center=True) and compute some statistic (mean, sum, std, etc.)
trend = Table_daily["Price"].rolling(window=rolling_window, center=True, min_periods=rolling_window//2).mean()

# Detrended series = original - trend (This subtracts the slow trend from the raw data)
    # If price is above the trend → detrended > 0
    # If price is below the trend → detrended < 0
detrended = Table_daily["Price"] - trend

# Drop initial NaNs due to rolling
valid = detrended.dropna()
detrended = valid
# Align trend and original table to the detrended range
trend = trend.loc[detrended.index]
Table_daily = Table_daily.loc[detrended.index]

# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 4. Fourier Transform to detect seasonality

dt = 1.0                                                # days/daily
N = len(detrended)                                      # number of samples

# Apply FFT (real-valued)
fft_vals = np.fft.rfft(detrended.values)
fft_freqs = np.fft.rfftfreq(N, d=dt)                    # in cycles per day

# Convert frequency to cycles per year
days_per_year = 365.2425
freqs_per_year = fft_freqs * days_per_year

# Power spectrum (magnitude)
power = np.abs(fft_vals)

# --- Find amplitude near 1-year (1 cycle/year) and 0.5-year (2 cycles/year) periods ---
target_freqs = [1.0, 2.0]                               # 1 cycle/year and 2 cycles/year
tolerance = 0.1                                         # +/- 0.1 cycles/year window

for target in target_freqs:
    idx = np.argmin(np.abs(freqs_per_year - target))
    print(f"Target ~{target:.1f} cycles/year:")
    print(f"  Closest frequency: {freqs_per_year[idx]:.3f} cycles/year")
    print(f"  Corresponding period: {1/freqs_per_year[idx]:.3f} years")
    print(f"  Power (amplitude): {power[idx]:.3f}")
    print()
# ---------------------------------------------------------------------------------------

plt.figure(figsize=(10, 5))
plt.plot(freqs_per_year, power)
plt.xlabel("Frequency (cycles per year)")
plt.ylabel("Amplitude (|FFT|)")
plt.title("Fourier Spectrum of Detrended Price")
plt.xlim(0, 6)                                          # focus on up to 6 cycles/year (i.e. >= 2 month period)
plt.grid(True)
plt.tight_layout()
plt.show()

# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 5. Build a seasonal component (1-year pattern)

# For each day-of-year, average the detrended price across years
doy = detrended.index.dayofyear                         # ex. Mar 1 → day 60

# Handle leap years (day 366): simplest is just to merge 366 into 365
# so we don't get a separate category with very few data points.
doy = np.where(doy == 366, 365, doy)

detrended_Table = pd.DataFrame({
    "Price": Table_daily["Price"],
    "Detrended": detrended.values,
}, index=detrended.index)

detrended_Table["doy"] = doy

# Average detrended value by day-of-year
seasonal_pattern = detrended_Table.groupby("doy")["Detrended"].mean()

# Map the pattern back to each day
detrended_Table["Seasonal"] = detrended_Table["doy"].map(seasonal_pattern)

# Residuals = detrended - seasonal pattern (Residual = (detrended price) − (expected seasonal value))
        # Residual > 0 → price is higher than typical for this date
        # Residual < 0 → price is lower than typical for this date
detrended_Table["Residual"] = detrended_Table["Detrended"] - detrended_Table["Seasonal"]

# ===============================================================================
#################################################################################

#################################################################################
# ===============================================================================
# 6. Find "contradictions" to the seasonal trend

# A simple rule: anything beyond 2 standard deviations is an anomaly
residual_std = detrended_Table["Residual"].std()
threshold = 2 * residual_std

anomalies = detrended_Table[ np.abs(detrended_Table["Residual"]) > threshold ]

print(f"Number of anomalies (|residual| > 2σ): {len(anomalies)}")
print(anomalies[["Price", "Seasonal", "Residual"]].head())

# ------------------------ Pick a recent year for visualization ------------------------
# example_year = detrended_Table.index.max().year
example_year = 2010
mask_year = detrended_Table.index.year == example_year

plt.figure(figsize=(12, 6))
plt.plot(detrended_Table.index[mask_year], detrended_Table["Price"][mask_year], label="Actual price")
plt.plot(detrended_Table.index[mask_year],
         (trend[mask_year] + detrended_Table["Seasonal"][mask_year]),
         label="Trend + seasonal", linestyle="--")

# Mark anomalies in that year
anoms_year = anomalies[anomalies.index.year == example_year]
plt.scatter(anoms_year.index, anoms_year["Price"], marker="o", s=40, label="Anomalies")

plt.title(f"Price vs Seasonal Trend (example year {example_year})")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
# ---------------------------------------------------------------------------------------

# ===============================================================================
#################################################################################
