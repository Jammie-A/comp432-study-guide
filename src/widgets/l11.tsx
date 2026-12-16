import { useState } from "react";
import { M } from "../components/ui";
import { Chart, fnPath, Slider, Widget } from "../components/chart";

const gauss = (x: number, m: number, h: number) => Math.exp(-((x - m) ** 2) / (2 * h * h)) / (h * Math.sqrt(2 * Math.PI));
const box = (x: number, m: number, h: number) => (Math.abs(x - m) <= h / 2 ? 1 / h : 0);

/** Kernel density estimate on the lecture's points 1, 2, 6, optionally with a fourth sample at 10. */
export function ParzenWidget() {
  const [h, setH] = useState(1);
  const [useBox, setUseBox] = useState(false);
  const [fourth, setFourth] = useState(false);
  const pts = fourth ? [1, 2, 6, 10] : [1, 2, 6];
  const k = useBox ? box : gauss;
  const kde = (at: number[], x: number) => at.reduce((a, m) => a + k(x, m, h), 0) / at.length;
  const p = (x: number) => kde(pts, x);
  const dom: [number, number] = [-3, 14];
  // Scaled to the three-point estimate in both cases, so the old bumps visibly shrink when the fourth sample joins.
  let peak = 0;
  for (let i = 0; i <= 1700; i++) peak = Math.max(peak, kde([1, 2, 6], dom[0] + i / 100));
  return (
    <Widget
      title="Parzen windows: one kernel per point, then average"
      caption={<>Thin curves: each point's kernel divided by N. Thick curve: their sum, <M>{"\\hat p(x)"}</M>. Its area is always 1, so adding a point lowers all the old bumps.</>}
    >
      <div className="widget-row">
        <Chart xDomain={dom} yDomain={[0, peak * 1.1]} xLabel="x" yLabel="density" xTicks={[0, 2, 4, 6, 8, 10, 12]}>
          {(s) => (
            <>
              {pts.map((m) => (
                <path key={m} d={fnPath((x) => k(x, m, h) / pts.length, dom, s, 1700)} stroke="var(--c1)" strokeWidth={1.2} fill="none" />
              ))}
              <path d={fnPath(p, dom, s, 1700)} stroke="var(--text)" strokeWidth={2.5} fill="none" />
              {pts.map((m) => (
                <circle key={m} cx={s.x(m)} cy={s.y(0)} r={5} fill="var(--c2)" />
              ))}
            </>
          )}
        </Chart>
        <div>
          <Slider label={<>width h</>} value={h} min={0.1} max={5} step={0.1} onChange={setH} format={(v) => v.toFixed(1)} />
          <p>
            <label><input type="checkbox" checked={useBox} onChange={(e) => setUseBox(e.target.checked)} /> box kernel instead of Gaussian</label>
          </p>
          <p>
            <label><input type="checkbox" checked={fourth} onChange={(e) => setFourth(e.target.checked)} /> add a fourth sample at x = 10</label>
          </p>
          <div className="readout">
            p̂(1.5) = <b>{p(1.5).toFixed(3)}</b><br />
            p̂(6) = <b>{p(6).toFixed(3)}</b><br />
            p̂(10) = <b>{p(10).toFixed(3)}</b>
          </div>
          <p className="muted">
            Small h: one spike per point (overfitting). Large h: everything blurs into one hill (underfitting). Box kernel with
            h = 3 gives the slide's p̂(1.5) = 2/9.
          </p>
        </div>
      </div>
    </Widget>
  );
}
