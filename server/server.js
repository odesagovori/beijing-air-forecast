const express = require("express");
const ort = require("onnxruntime-node");
const fs = require("fs");
const path = require("path");
const meta = require("./model/meta.json");

const file = fs.readFileSync(path.join(__dirname, "model", "replay.bin"));
const table = new Float32Array(new Uint8Array(file).buffer);
const width = meta.features.length;
const column = (name) => meta.features.indexOf(name);
const row = (s, h) => {
  const start = (s * meta.hours + h) * width;
  return table.subarray(start, start + width);
};

// Turn a station and time into positions in the table
function locate({ station, time }) {
  const s = meta.stations.indexOf(station);
  const h = (Date.parse(`${time}:00Z`) - Date.parse(meta.start)) / 3600000;
  return s >= 0 && Number.isInteger(h) && h >= 0 && h < meta.hours ? { s, h } : null;
}

async function start() {
  const session = await ort.InferenceSession.create(path.join(__dirname, "model", "model.onnx"));
  const app = express();
  app.use(express.static(path.join(__dirname, "..", "client", "dist")));

  app.get("/meta", (req, res) => res.json({ stations: meta.stations, hours: meta.hours }));

  // What the station knew at that hour, plus the forecast
  app.get("/reading", async (req, res) => {
    const at = locate(req.query);
    if (!at) return res.status(400).json({ error: "Unknown station or time" });

    const values = row(at.s, at.h);
    const tensor = new ort.Tensor("float32", values.slice(), [1, width]);
    const output = await session.run({ input: tensor });
    const probability = output[session.outputNames[1]].data[1];
    const degrees = Math.atan2(values[column("wind_sin")], values[column("wind_cos")]) * 180 / Math.PI;

    res.json({
      pm25: values[column("PM2.5")],
      temperature: values[column("TEMP")],
      pressure: values[column("PRES")],
      windSpeed: values[column("WSPM")],
      windDirection: (degrees + 360) % 360,
      probability,
      alarm: probability >= meta.threshold,
    });
  });

  // What happened in the following 24 hours
  app.get("/outcome", (req, res) => {
    const at = locate(req.query);
    if (!at) return res.status(400).json({ error: "Unknown station or time" });

    const next = [];
    for (let h = at.h + 1; h <= Math.min(at.h + 24, meta.hours - 1); h++) {
      next.push(row(at.s, h)[column("PM2.5")]);
    }
    const first = next.findIndex((v) => v > 150);
    const measured = next.filter(Number.isFinite).length;
    res.json({
      readings: next,
      spike: first >= 0 ? true : measured >= 20 ? false : null,
      hoursUntil: first >= 0 ? first + 1 : null,
    });
  });

  const PORT = process.env.PORT || 3001;
  app.listen(PORT, () => console.log(`API running on port ${PORT}`));
}

start();