from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# 1. Load all 12 stations into one table
files = sorted(Path("data").glob("PRSA_Data_*.csv"))
df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])

print("Files:", len(files))
print("Rows:", len(df))
print("From", df["time"].min(), "to", df["time"].max())
print("Repeated station-hours:", df.duplicated(["station", "time"]).sum())

# 2. What is missing?
print("\nMissing share per column (%)")
print((df.isna().mean() * 100).round(1).to_string())

print("\nPM2.5 per station")
for station, group in df.sort_values("time").groupby("station"):
    pm = group["PM2.5"]
    longest = pm.isna().groupby(pm.notna().cumsum()).sum().max()
    print(f"{station:<16} missing {pm.isna().mean() * 100:.1f}%   longest gap {longest} hours")

# 3. How common are spikes?
known = df.dropna(subset=["PM2.5"]).copy()
known["spike"] = known["PM2.5"] > 150
print("\nHours above 150:", round(known["spike"].mean() * 100, 1), "%")

(known.groupby("month")["spike"].mean() * 100).plot(kind="bar", color="#c0502d")
plt.title("Share of hours with PM2.5 above 150, by month")
plt.ylabel("% of hours")
plt.tight_layout()
plt.savefig("spikes_by_month.png", dpi=150)
plt.close()
print("Saved spikes_by_month.png")