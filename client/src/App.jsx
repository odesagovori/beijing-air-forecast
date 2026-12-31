import { useEffect, useState } from "react";
import Sky from "./Sky";

function Dial({ label, value, min, max, unit, sweep = 270, start = -135 }) {
  const angle = value == null ? start : start + ((value - min) / (max - min)) * sweep;
  return (
    <figure className="dial">
      <svg viewBox="0 0 120 120">
        <circle cx="60" cy="60" r="56" fill="#b8924a" />
        <circle cx="60" cy="60" r="47" fill="#f4ead2" />
        {Array.from({ length: 24 }, (_, i) => (
          <path key={i} d="M60 17v6" stroke="#4a3a1c" transform={`rotate(${i * 15} 60 60)`} />
        ))}
        {unit === "" && <text x="60" y="34" textAnchor="middle">N</text>}
        <path d="M57 62L60 22L63 62Z" fill="#a3361f" transform={`rotate(${angle} 60 60)`} />
        <circle cx="60" cy="60" r="6" fill="#6d5427" />
      </svg>
      <figcaption>
        {label}
        <strong>{value == null ? "No reading" : `${Math.round(value)}${unit === "" ? "°" : unit}`}</strong>
      </figcaption>
    </figure>
  );
}

export default function App() {
  const [stations, setStations] = useState([]);
  const [station, setStation] = useState("Dongsi");
  const [date, setDate] = useState("2016-12-01");
  const [hour, setHour] = useState(8);
  const [reading, setReading] = useState(null);
  const [outcome, setOutcome] = useState(null);
  const [error, setError] = useState("");

  const query = `station=${station}&time=${date}T${String(hour).padStart(2, "0")}:00`;

  useEffect(() => {
    fetch("/meta").then((r) => r.json()).then((m) => setStations(m.stations))
      .catch(() => setError("Can't reach the station. Is the API running?"));
  }, []);

  useEffect(() => {
    let current = true;
    setReading(null);
    setOutcome(null);
    fetch(`/reading?${query}`)
      .then((r) => (r.ok ? r.json() : Promise.reject()))
      .then((data) => current && (setReading(data), setError("")))
      .catch(() => current && setError("No reading. Pick a date from March 2016 to February 2017."));
    return () => { current = false; };
  }, [query]);

  async function reveal() {
    try {
      const res = await fetch(`/outcome?${query}`);
      if (!res.ok) throw new Error();
      setOutcome(await res.json());
    } catch {
      setError("Couldn't load what happened next.");
    }
  }

  function verdict() {
    if (outcome.spike === null) return "Too many readings are missing to say.";
    if (outcome.spike) {
      return `PM2.5 passed 150 after ${outcome.hoursUntil} h. ${reading.alarm ? "The alarm caught it." : "The alarm missed it."}`;
    }
    return `PM2.5 stayed at 150 or below. ${reading.alarm ? "False alarm." : "The station was right to stay quiet."}`;
  }

  const top = outcome && Math.max(200, ...outcome.readings.map((v) => v ?? 0));

  return (
    <>
      <Sky hour={hour} pm25={reading?.pm25} />
      <main>
        <header>
          <h1>Rooftop Weather Station</h1>
          <p>Beijing, replaying March 2016 to February 2017. Not a live forecast.</p>
        </header>

        <section className="controls">
          <label>Station
            <select value={station} onChange={(e) => setStation(e.target.value)}>
              {stations.map((s) => <option key={s}>{s}</option>)}
            </select>
          </label>
          <label>Date
            <input type="date" value={date} min="2016-03-01" max="2017-02-28"
              onChange={(e) => setDate(e.target.value)} />
          </label>
          <label>Hour: {String(hour).padStart(2, "0")}:00
            <input type="range" min="0" max="23" value={hour} onChange={(e) => setHour(Number(e.target.value))} />
          </label>
        </section>

        {error && <p className="panel" role="alert">{error}</p>}

        {reading && (
          <>
            <section className="dials">
              <Dial label={`Wind from, ${reading.windSpeed?.toFixed(1) ?? "?"} m/s`} value={reading.windDirection} min={0} max={360} unit="" sweep={360} start={0} />
              <Dial label="Temperature" value={reading.temperature} min={-20} max={40} unit="°C" />
              <Dial label="Pressure" value={reading.pressure} min={980} max={1045} unit=" hPa" />
            </section>

            <section className="panel" aria-live="polite">
              <div className={reading.alarm ? "lamp on" : "lamp"} />
              <h2>{reading.alarm ? "Spike alarm" : "No alarm"}</h2>
              <p>PM2.5 now: <strong>{reading.pm25 == null ? "no reading" : Math.round(reading.pm25)}</strong></p>
              <p>Model estimate for going above 150 in the next 24 h: <strong>{Math.round(reading.probability * 100)}%</strong></p>
              <button onClick={reveal}>What happened next?</button>

              {outcome && (
                <>
                  <p>{verdict()}</p>
                  <div className="bars">
                    <i style={{ bottom: `${(150 / top) * 100}%` }} />
                    {outcome.readings.map((v, i) => (
                      <span key={i} title={`+${i + 1} h: ${v ?? "missing"}`}
                        className={v > 150 ? "high" : ""} style={{ height: `${((v ?? 0) / top) * 100}%` }} />
                    ))}
                  </div>
                </>
              )}
            </section>
          </>
        )}
      </main>
    </>
  );
}