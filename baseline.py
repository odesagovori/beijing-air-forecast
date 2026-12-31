from pathlib import Path

import pandas as pd
from sklearn.metrics import precision_score, recall_score

df = pd.concat([pd.read_csv(f) for f in sorted(Path("data").glob("PRSA_Data_*.csv"))])
df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
df = df.sort_values(["station", "time"]).reset_index(drop=True)
pm = df.groupby("station")["PM2.5"]

# Target: is any hour in the NEXT 24 above 150?
ahead_max = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).max()[::-1].shift(-1))
ahead_seen = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).count()[::-1].shift(-1))
df["target"] = (ahead_max > 150).astype(int)
# A "no" only counts if at least 20 of those 24 hours were measured
df = df.assign(past_max=pm.transform(lambda s: s.rolling(24, min_periods=1).max()))
df = df[(ahead_max > 150) | (ahead_seen >= 20)]
df.to_pickle("data/prepared.pkl")

# Validation year. The test year (from March 2016) stays untouched.
valid = df[(df["time"] >= "2015-03-01") & (df["time"] < "2016-02-28")]

for name, rows in [("All hours", valid), ("Calm now (early warning)", valid[valid["PM2.5"] <= 150])]:
    guess = (rows["past_max"] > 150).astype(int)
    print(f"\n{name}: {len(rows)} hours, spike follows {rows['target'].mean():.1%}")
    print(f"  Spikes caught (recall):  {recall_score(rows['target'], guess):.1%}")
    print(f"  Alarms correct (precision): {precision_score(rows['target'], guess):.1%}")