from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

df = pd.concat([pd.read_csv(f) for f in sorted(Path("data").glob("PRSA_Data_*.csv"))])
df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
df = df.sort_values(["station", "time"]).reset_index(drop=True)
by_station = df.groupby("station")

# Clues from the past and present only
features = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
            "TEMP", "PRES", "DEWP", "RAIN", "WSPM", "hour", "month"]
for column in ["PM2.5", "PRES", "DEWP", "WSPM", "TEMP"]:
    for lag in [1, 3, 6, 24]:
        df[f"{column}_change{lag}"] = df[column] - by_station[column].shift(lag)
        features.append(f"{column}_change{lag}")
for column in ["PM2.5", "WSPM", "RAIN"]:
    for hours in [6, 24, 72]:
        rolling = by_station[column].rolling(hours, min_periods=1)
        df[f"{column}_mean{hours}"] = rolling.mean().reset_index(level=0, drop=True)
        df[f"{column}_max{hours}"] = rolling.max().reset_index(level=0, drop=True)
        features += [f"{column}_mean{hours}", f"{column}_max{hours}"]

# Wind direction as a point on a compass circle
compass = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()
angle = df["wd"].map({d: i * 2 * np.pi / 16 for i, d in enumerate(compass)})
df["wind_sin"], df["wind_cos"] = np.sin(angle), np.cos(angle)
df["station_code"] = df["station"].astype("category").cat.codes
features += ["wind_sin", "wind_cos", "station_code"]

# Same target and filtering as the baseline
pm = df.groupby("station")["PM2.5"]
ahead_max = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).max()[::-1].shift(-1))
ahead_seen = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).count()[::-1].shift(-1))
df["target"] = (ahead_max > 150).astype(int)
full = df.copy()  # every hour, for the app
df = df[(ahead_max > 150) | (ahead_seen >= 20)]

# Training stops a day early so its targets don't reach into validation
train = df[df["time"] < "2015-02-28"]
valid = df[(df["time"] >= "2015-03-01") & (df["time"] < "2016-02-28")]

model = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.02, num_leaves=31,
                           min_child_samples=500, verbose=-1)
model.fit(train[features], train["target"], eval_set=[(valid[features], valid["target"])],
          eval_metric="binary_logloss", callbacks=[lgb.early_stopping(100)])
probability = pd.Series(model.predict_proba(valid[features])[:, 1], index=valid.index)

# One alarm threshold, chosen on the validation year
precision, recall, thresholds = precision_recall_curve(valid["target"], probability)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
threshold = thresholds[f1[:-1].argmax()]
print(f"\nAlarm threshold: {threshold:.2f}")

calm = valid["PM2.5"] <= 150
for name, mask, base_precision in [("All hours", valid["target"] >= 0, 0.619),
                                   ("Calm now (early warning)", calm, 0.369)]:
    truth, p = valid.loc[mask, "target"], probability[mask]
    alarm = p >= threshold
    pr, rc, _ = precision_recall_curve(truth, p)
    print(f"\n{name}")
    print(f"  Spikes caught (recall):     {(alarm & (truth == 1)).sum() / truth.sum():.1%}")
    print(f"  Alarms correct (precision): {(alarm & (truth == 1)).sum() / alarm.sum():.1%}")
    print(f"  Caught at baseline's precision: {rc[pr >= base_precision].max():.1%}")
    print(f"  Average precision: {average_precision_score(truth, p):.3f}")

model.booster_.save_model("data/lgbm.txt")

# Final test: March 2016 onwards, never used before
test = df[df["time"] >= "2016-03-01"]
p = model.predict_proba(test[features])[:, 1]

raw = pd.concat([pd.read_csv(f) for f in sorted(Path("data").glob("PRSA_Data_*.csv"))])
raw["time"] = pd.to_datetime(raw[["year", "month", "day", "hour"]])
raw = raw.sort_values(["station", "time"])
past = raw.groupby("station")["PM2.5"].rolling(24, min_periods=1).max()
raw["past_max"] = past.reset_index(level=0, drop=True).to_numpy()
past_max = test[["station", "time"]].merge(
    raw[["station", "time", "past_max"]], how="left")["past_max"].to_numpy()

truth = test["target"].to_numpy() == 1
calm = (test["PM2.5"] <= 150).to_numpy()
print("\nFINAL TEST")
for group, mask in [("All hours", truth | ~truth), ("Calm now", calm)]:
    for name, alarm in [("Baseline", past_max > 150), ("LightGBM", p >= threshold)]:
        hits = (alarm & truth & mask).sum()
        print(f"{group:<10}{name:<10} caught {hits / (truth & mask).sum():.1%}"
              f"  correct {hits / (alarm & mask).sum():.1%}")
    print(f"{group:<10}LightGBM average precision "
          f"{average_precision_score(truth[mask], p[mask]):.3f}")

# How early are the correct calm-hour alarms?
leads = []
warned = test[(p >= threshold) & calm & truth]
for station, rows in warned.groupby("station"):
    spikes = raw.loc[(raw["station"] == station) & (raw["PM2.5"] > 150), "time"].to_numpy()
    times = rows["time"].to_numpy()
    leads.extend((spikes[np.searchsorted(spikes, times, side="right")] - times)
                 / np.timedelta64(1, "h"))
print(f"Median warning time: {np.median(leads):.0f} hours")

# Export the model and the test year for Node
import json
import os

import onnxruntime as ort
from onnxmltools import convert_lightgbm
from onnxmltools.convert.common.data_types import FloatTensorType

os.makedirs("server/model", exist_ok=True)
onnx_model = convert_lightgbm(
    model, zipmap=False,
    initial_types=[("input", FloatTensorType([None, len(features)]))])
with open("server/model/model.onnx", "wb") as f:
    f.write(onnx_model.SerializeToString())

replay = full[full["time"] >= "2016-03-01"]
table = replay[features].to_numpy(np.float32)  # sorted by station, then hour
table.tofile("server/model/replay.bin")

with open("server/model/meta.json", "w") as f:
    json.dump({
        "features": features,
        "stations": sorted(replay["station"].unique().tolist()),
        "hours": int(replay.groupby("station").size().iloc[0]),
        "start": "2016-03-01T00:00:00Z",  # local Beijing time, treated as UTC
        "threshold": float(threshold),
    }, f)

session = ort.InferenceSession("server/model/model.onnx")
sample = table[::100]
onnx_p = session.run(None, {"input": sample})[1][:, 1]
difference = np.abs(onnx_p - model.predict_proba(pd.DataFrame(sample, columns=features))[:, 1])
print("\nONNX CHECK: largest", difference.max(), " average", difference.mean())
print("Rows exported:", len(table))