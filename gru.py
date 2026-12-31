from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn

torch.manual_seed(1)
HOURS = 48

df = pd.concat([pd.read_csv(f) for f in sorted(Path("data").glob("PRSA_Data_*.csv"))])
df["time"] = pd.to_datetime(df[["year", "month", "day", "hour"]])
df = df.sort_values(["station", "time"]).reset_index(drop=True)

# Same target and filtering as before
pm = df.groupby("station")["PM2.5"]
ahead_max = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).max()[::-1].shift(-1))
ahead_seen = pm.transform(lambda s: s[::-1].rolling(24, min_periods=1).count()[::-1].shift(-1))
target = (ahead_max > 150).astype("float32").to_numpy()
usable = ((ahead_max > 150) | (ahead_seen >= 20)).to_numpy()

# Inputs for each hour
x = df[["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "RAIN", "WSPM",
        "TEMP", "PRES", "DEWP"]].copy()
for column in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "RAIN", "WSPM"]:
    x[column] = np.log1p(x[column])  # tame very large values
compass = "N NNE NE ENE E ESE SE SSE S SSW SW WSW W WNW NW NNW".split()
angle = df["wd"].map({d: i * 2 * np.pi / 16 for i, d in enumerate(compass)})
x["wind_sin"], x["wind_cos"] = np.sin(angle), np.cos(angle)
for name, value, period in [("hour", df["hour"], 24), ("month", df["month"], 12)]:
    x[f"{name}_sin"] = np.sin(2 * np.pi * value / period)
    x[f"{name}_cos"] = np.cos(2 * np.pi * value / period)

# Scale using training years only; missing values become 0 and are flagged
training = df["time"] < "2015-02-28"
x = (x - x[training].mean()) / x[training].std()
x["pm_missing"] = df["PM2.5"].isna().astype(float)
x = torch.tensor(x.fillna(0).to_numpy("float32"))
station = torch.tensor(df["station"].astype("category").cat.codes.to_numpy("int64"))
y = torch.tensor(target)

full_window = (df.groupby("station").cumcount() >= HOURS - 1).to_numpy()
train_ids = torch.tensor(np.where(training & usable & full_window)[0])
validation = (df["time"] >= "2015-03-01") & (df["time"] < "2016-02-28")
valid_ids = torch.tensor(np.where(validation & usable)[0])
offsets = torch.arange(-HOURS + 1, 1)


class Forecaster(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(x.shape[1], 32, batch_first=True)
        self.station = nn.Embedding(12, 4)
        self.head = nn.Sequential(nn.Linear(36, 16), nn.ReLU(), nn.Dropout(0.4), nn.Linear(16, 1))

    def forward(self, windows, stations):
        _, last = self.gru(windows)
        return self.head(torch.cat([last[-1], self.station(stations)], dim=1)).squeeze(1)


def predict(model, ids):
    model.eval()
    with torch.no_grad():
        return torch.cat([torch.sigmoid(model(x[b[:, None] + offsets], station[b]))
                          for b in ids.split(2048)]).numpy()


model = Forecaster()
optimizer = torch.optim.Adam(model.parameters(), lr=0.0003, weight_decay=1e-4)
loss_fn = nn.BCEWithLogitsLoss()
truth = target[valid_ids.numpy()]
best, waited = 0, 0

for epoch in range(1, 16):
    model.train()
    for batch in train_ids[torch.randperm(len(train_ids))].split(512):
        optimizer.zero_grad()
        loss = loss_fn(model(x[batch[:, None] + offsets], station[batch]), y[batch])
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    score = average_precision_score(truth, predict(model, valid_ids))
    print(f"Round {epoch}: average precision {score:.3f}")
    if score > best:
        best, waited = score, 0
        torch.save(model.state_dict(), "data/gru.pt")
    else:
        waited += 1
        if waited == 3:
            break

# Score the best round
model.load_state_dict(torch.load("data/gru.pt"))
probability = predict(model, valid_ids)
precision, recall, thresholds = precision_recall_curve(truth, probability)
f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
threshold = thresholds[f1[:-1].argmax()]
print(f"\nAlarm threshold: {threshold:.2f}")

calm = df["PM2.5"].to_numpy()[valid_ids.numpy()] <= 150
for name, mask, base_precision in [("All hours", truth >= 0, 0.619),
                                   ("Calm now (early warning)", calm, 0.369)]:
    t, p = truth[mask], probability[mask]
    alarm = p >= threshold
    pr, rc, _ = precision_recall_curve(t, p)
    hits = (alarm & (t == 1)).sum()
    print(f"\n{name}")
    print(f"  Spikes caught (recall):     {hits / t.sum():.1%}")
    print(f"  Alarms correct (precision): {hits / alarm.sum():.1%}")
    print(f"  Caught at baseline's precision: {rc[pr >= base_precision].max():.1%}")
    print(f"  Average precision: {average_precision_score(t, p):.3f}")