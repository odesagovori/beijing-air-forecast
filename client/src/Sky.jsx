const SKIES = {
  night: ["#0b1026", "#2a3158"],
  dawn: ["#4b5688", "#f2b59a"],
  day: ["#4f8fc7", "#d5e9ee"],
  dusk: ["#3a2a5c", "#ee8f5a"],
};
const phase = (h) => (h < 5 || h >= 20 ? "night" : h < 8 ? "dawn" : h < 17 ? "day" : "dusk");

const towers = (count, width, base, spread, seed) =>
  Array.from({ length: count }, (_, i) => {
    const height = base + ((i * seed) % spread);
    return <rect key={i} x={i * width} y={600 - height} width={width - 8} height={height} />;
  });

export default function Sky({ hour, pm25 }) {
  const [top, bottom] = SKIES[phase(hour)];
  const haze = Math.min((pm25 ?? 0) / 300, 0.85);
  const night = phase(hour) === "night";

  return (
    <div className="sky" style={{ background: `linear-gradient(${top}, ${bottom})` }}>
      <svg viewBox="0 0 1200 600" preserveAspectRatio="xMidYMax slice" aria-hidden="true">
        <circle cx={150 + hour * 38} cy={night ? 120 : 190} r={night ? 26 : 44}
          fill={night ? "#eef1ff" : "#ffe2a0"} />
        <g fill="#56627f" opacity="0.6">{towers(24, 52, 120, 170, 67)}</g>
        <rect width="1200" height="600" fill="#b39a72" style={{ opacity: haze, transition: "opacity .8s" }} />
        <g fill="#222a3d" opacity={1 - haze * 0.45}>{towers(15, 84, 70, 130, 53)}</g>
        <path fill="#161a26" d="M0 540H1200V600H0Z M0 528H1200V536H0Z" />
      </svg>
    </div>
  );
}