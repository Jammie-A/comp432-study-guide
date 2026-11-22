import { useMemo, useState } from "react";
import { Chart, Slider, Widget, fnPath } from "../components/chart";
import { M } from "../components/ui";

// The 58 distinct (petal length, petal width) pairs of iris setosa (−1) and versicolor (+1).
const SETOSA: [number, number][] = [
  [1.0, 0.2], [1.1, 0.1], [1.2, 0.2], [1.3, 0.2], [1.3, 0.3], [1.3, 0.4], [1.4, 0.1], [1.4, 0.2], [1.4, 0.3], [1.5, 0.1], [1.5, 0.2],
  [1.5, 0.3], [1.5, 0.4], [1.6, 0.2], [1.6, 0.4], [1.6, 0.6], [1.7, 0.2], [1.7, 0.3], [1.7, 0.4], [1.7, 0.5], [1.9, 0.2], [1.9, 0.4],
];
const VERSICOLOR: [number, number][] = [
  [3.0, 1.1], [3.3, 1.0], [3.5, 1.0], [3.6, 1.3], [3.7, 1.0], [3.8, 1.1], [3.9, 1.1], [3.9, 1.2], [3.9, 1.4], [4.0, 1.0], [4.0, 1.2],
  [4.0, 1.3], [4.1, 1.0], [4.1, 1.3], [4.2, 1.2], [4.2, 1.3], [4.2, 1.5], [4.3, 1.3], [4.4, 1.2], [4.4, 1.3], [4.4, 1.4], [4.5, 1.3],
  [4.5, 1.5], [4.5, 1.6], [4.6, 1.3], [4.6, 1.4], [4.6, 1.5], [4.7, 1.2], [4.7, 1.4], [4.7, 1.5], [4.7, 1.6], [4.8, 1.4], [4.8, 1.8],
  [4.9, 1.5], [5.0, 1.7], [5.1, 1.6],
];
const OUTLIER: [number, number] = [1.45, 0.25]; // inside the setosa cluster: no line separates it

/** Margin min_n y_n r_n of the line with unit normal at angle `deg` and offset b = −d. */
function marginOf(pts: [number, number, number][], deg: number, d: number) {
  const c = Math.cos((deg * Math.PI) / 180), s = Math.sin((deg * Math.PI) / 180);
  let best = Infinity, at = 0, errors = 0;
  pts.forEach(([x1, x2, y], i) => {
    const yr = y * (c * x1 + s * x2 - d);
    if (yr < 0) errors++;
    if (yr < best) { best = yr; at = i; }
  });
  return { margin: best, at, errors, c, s };
}

export function MarginWidget() {
  const [deg, setDeg] = useState(53.13); // w = (3, 4)/5: the slides' hand boundary
  const [d, setD] = useState(2);
  const [outlier, setOutlier] = useState(false);
  const pts = useMemo(() => {
    const p: [number, number, number][] = [...SETOSA.map(([a, b]) => [a, b, -1] as [number, number, number]), ...VERSICOLOR.map(([a, b]) => [a, b, 1] as [number, number, number])];
    if (outlier) p.push([OUTLIER[0], OUTLIER[1], 1]);
    return p;
  }, [outlier]);
  const m = marginOf(pts, deg, d);
  function best() {
    let top = { margin: -Infinity, deg: 0, d: 0 };
    for (let a = -45; a <= 90; a += 0.25)
      for (let dd = 0; dd <= 3.5; dd += 0.01) {
        const r = marginOf(pts, a, dd).margin;
        if (r > top.margin) top = { margin: r, deg: a, d: dd };
      }
    setDeg(+top.deg.toFixed(2));
    setD(+top.d.toFixed(2));
  }
  // Line: c x1 + s x2 − d = 0  →  x2 = (d − c x1)/s; margins at ±margin
  const line = (off: number) => (x: number) => (d + off - m.c * x) / m.s;
  return (
    <Widget
      title="Move the line: its margin is the smallest y·r over all flowers"
      caption={<>Real iris petal measurements: blue circles setosa (y = −1), orange squares versicolor (y = +1). The line is <M>{"\\mathbf w^\\top\\mathbf x + b = 0"}</M> with a unit-length <M>{"\\mathbf w"}</M>, so <M>{"r_n = \\mathbf w^\\top \\mathbf x_n + b"}</M> is the signed distance in cm. The ringed flower is the nearest one: it alone sets the margin.</>}
    >
      <div className="widget-row">
        <Chart xDomain={[0.5, 5.5]} yDomain={[-0.2, 2.2]} xLabel="petal length [cm]" yLabel="petal width [cm]">
          {(s) => (
            <>
              {Math.abs(m.s) > 1e-3 && (
                <>
                  <path d={fnPath(line(0), [0.5, 5.5], s)} stroke="var(--text)" strokeWidth={2} fill="none" />
                  {m.margin > 0 && [m.margin, -m.margin].map((o) => (
                    <path key={o} d={fnPath(line(o), [0.5, 5.5], s)} stroke="var(--muted)" strokeDasharray="5 4" fill="none" />
                  ))}
                </>
              )}
              {pts.map(([x1, x2, y], i) =>
                y < 0 ? (
                  <circle key={i} cx={s.x(x1)} cy={s.y(x2)} r={4} fill="var(--c1)" opacity={0.8} />
                ) : (
                  <rect key={i} x={s.x(x1) - 3.5} y={s.y(x2) - 3.5} width={7} height={7} fill="var(--c2)" opacity={0.8} />
                ),
              )}
              <circle cx={s.x(pts[m.at][0])} cy={s.y(pts[m.at][1])} r={10} fill="none" stroke="var(--text)" strokeWidth={1.5} />
            </>
          )}
        </Chart>
        <div>
          <Slider label="direction of w" value={deg} min={-45} max={90} step={0.25} onChange={setDeg} format={(v) => `${v.toFixed(1)}°`} />
          <Slider label="distance from origin (−b)" value={d} min={0} max={3.5} step={0.01} onChange={setD} format={(v) => v.toFixed(2)} />
          <label className="slider" style={{ gridTemplateColumns: "auto 1fr" }}>
            <input type="checkbox" checked={outlier} onChange={(e) => setOutlier(e.target.checked)} style={{ width: "auto" }} />
            <span>add a versicolor at (1.45, 0.25), in the middle of the setosas</span>
          </label>
          <div className="readout">
            w = ({m.c.toFixed(2)}, {m.s.toFixed(2)}), b = {(-d).toFixed(2)}<br />
            nearest flower: ({pts[m.at][0]}, {pts[m.at][1]}), y = {pts[m.at][2] > 0 ? "+1" : "−1"}<br />
            margin = min y·r = <b>{m.margin.toFixed(2)} cm</b><br />
            training errors: <b>{m.errors}</b>
          </div>
          <div className="toggle-row">
            <button onClick={best}>Find the largest margin</button>
            <button className="ghost" onClick={() => { setDeg(53.13); setD(2); }}>The slides' line w = (3, 4), b = −10</button>
          </div>
          <p className="muted">
            The slides' line (3x₁ + 4x₂ − 10 = 0, rescaled to unit w) has margin 0.54 cm; the best line reaches 0.65 cm with
            two support vectors, (1.9, 0.4) and (3.0, 1.1). With the extra flower no line has a positive margin: the hard-margin
            problem has no solution.
          </p>
        </div>
      </div>
    </Widget>
  );
}

const sig = (z: number) => 1 / (1 + Math.exp(-z));

export function LossCompareWidget() {
  const [yz, setYz] = useState(0.5);
  const hinge = Math.max(0, 1 - yz);
  const logistic = Math.log(1 + Math.exp(-yz));
  return (
    <Widget
      title="Three losses as a function of y·z(x)"
      caption={<>Every loss depends only on the product <M>{"y_n z(\\mathbf x_n)"}</M>: positive means the right side, larger means farther from the boundary. Slide the point.</>}
    >
      <div className="widget-row">
        <Chart xDomain={[-2, 3]} yDomain={[0, 3]} xLabel="y · z(x)" yLabel="loss">
          {(s) => (
            <>
              <path d={`M${s.x(-2)},${s.y(1)}L${s.x(0)},${s.y(1)}L${s.x(0)},${s.y(0)}L${s.x(3)},${s.y(0)}`} stroke="var(--muted)" strokeWidth={2} fill="none" strokeDasharray="5 4" />
              <path d={fnPath((v) => Math.max(0, 1 - v), [-2, 3], s)} stroke="var(--c2)" strokeWidth={2.5} fill="none" />
              <path d={fnPath((v) => Math.log(1 + Math.exp(-v)), [-2, 3], s)} stroke="var(--c1)" strokeWidth={2.5} fill="none" />
              <line x1={s.x(yz)} x2={s.x(yz)} y1={s.y(0)} y2={s.y(3)} stroke="var(--text)" strokeDasharray="2 3" />
              <circle cx={s.x(yz)} cy={s.y(Math.min(3, hinge))} r={5} fill="var(--c2)" />
              <circle cx={s.x(yz)} cy={s.y(Math.min(3, logistic))} r={5} fill="var(--c1)" />
            </>
          )}
        </Chart>
        <div>
          <Slider label={<M>{"y\\,z(\\mathbf x)"}</M>} value={yz} min={-2} max={3} step={0.05} onChange={setYz} format={(v) => v.toFixed(2)} />
          <div className="readout">
            <span style={{ color: "var(--c2)" }}>hinge</span> max(0, 1 − yz) = <b>{hinge.toFixed(3)}</b><br />
            <span style={{ color: "var(--c1)" }}>logistic</span> ln(1 + e^(−yz)) = <b>{logistic.toFixed(3)}</b><br />
            <span className="muted">0/1 error (dashed)</span> = <b>{yz <= 0 ? 1 : 0}</b><br />
            logistic regression's σ(yz) = {sig(yz).toFixed(3)}: the probability of the true class
          </div>
          <p className="muted">
            yz ≥ 1: beyond the margin, the hinge is exactly 0 (no reward for overshooting); the logistic loss is small but never 0.
            0 &lt; yz &lt; 1: correct side but inside the margin, so the hinge still charges. yz &lt; 0: misclassified; both grow
            about linearly.
          </p>
        </div>
      </div>
    </Widget>
  );
}
