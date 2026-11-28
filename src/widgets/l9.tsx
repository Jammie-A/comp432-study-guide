import { useState } from "react";
import { Chart, Slider, Widget } from "../components/chart";

type Data = { name: string; xLabel: string; x: number[]; y: number[]; regression: boolean };

// The lecture's two worked examples: hiring by GPA (classification) and drug dosage (regression).
const DATA: Data[] = [
  { name: "Hiring by GPA (Gini)", xLabel: "GPA x₁", x: [2.5, 3.0, 3.5, 4.0, 4.0], y: [0, 0, 1, 0, 1], regression: false },
  { name: "Hiring by TOEFL (Gini)", xLabel: "TOEFL x₂", x: [70, 65, 80, 60, 70], y: [0, 0, 1, 0, 1], regression: false },
  { name: "Drug dosage (MSE)", xLabel: "dosage (mg)", x: [5, 10, 15, 20, 25, 30, 35, 40], y: [0, 0, 30, 100, 100, 50, 0, 0], regression: true },
];

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
function impurity(y: number[], regression: boolean) {
  if (!y.length) return 0;
  if (regression) {
    const m = mean(y);
    return mean(y.map((v) => (v - m) ** 2));
  }
  const p = y.filter((v) => v === 1).length / y.length;
  return 1 - p * p - (1 - p) * (1 - p);
}

/** Slide a threshold over one feature and watch the two children's impurities and the weighted score. */
export function SplitWidget() {
  const [di, setDi] = useState(0);
  const d = DATA[di];
  const cands = [...new Set(d.x)].sort((a, b) => a - b).slice(0, -1);
  const [ci, setCi] = useState(0);
  const c = Math.min(ci, cands.length - 1);
  const t = cands[c];
  const L = d.y.filter((_, i) => d.x[i] <= t), R = d.y.filter((_, i) => d.x[i] > t);
  const IL = impurity(L, d.regression), IR = impurity(R, d.regression);
  const I = (L.length * IL + R.length * IR) / d.y.length;
  const scores = cands.map((tt) => {
    const l = d.y.filter((_, i) => d.x[i] <= tt), r = d.y.filter((_, i) => d.x[i] > tt);
    return (l.length * impurity(l, d.regression) + r.length * impurity(r, d.regression)) / d.y.length;
  });
  const best = scores.indexOf(Math.min(...scores));
  const next = [...new Set(d.x)].sort((a, b) => a - b)[c + 1];
  const fmt = (v: number) => (d.regression ? v.toFixed(0) : v.toFixed(3));
  const lo = Math.min(...d.x), hi = Math.max(...d.x), pad = (hi - lo) * 0.1;
  const yMax = d.regression ? 110 : 1.3;
  return (
    <Widget
      title="Score a split: impurity of each child, weighted by its share"
      caption={<>Candidate thresholds are the distinct feature values except the largest (a larger threshold leaves the right child empty). The score is I = (N_L/N)·I_L + (N_R/N)·I_R; the tree keeps the lowest and then moves the threshold halfway to the next value.</>}
    >
      <div className="toggle-row">
        {DATA.map((dd, i) => (
          <button key={dd.name} className={i === di ? "" : "ghost"} onClick={() => { setDi(i); setCi(0); }}>{dd.name}</button>
        ))}
      </div>
      <div className="widget-row">
        <Chart xDomain={[lo - pad, hi + pad]} yDomain={[-0.1 * yMax, yMax]} xLabel={d.xLabel} yLabel={d.regression ? "effectiveness (%)" : "label (jittered)"}>
          {(s) => (
            <>
              <line x1={s.x(t)} x2={s.x(t)} y1={s.y(-0.1 * yMax)} y2={s.y(yMax)} stroke="var(--text)" strokeDasharray="5 4" />
              {d.regression && (
                <>
                  <line x1={s.x(lo - pad)} x2={s.x(t)} y1={s.y(mean(L))} y2={s.y(mean(L))} stroke="var(--c3)" strokeWidth={2} />
                  <line x1={s.x(t)} x2={s.x(hi + pad)} y1={s.y(mean(R))} y2={s.y(mean(R))} stroke="var(--c3)" strokeWidth={2} />
                </>
              )}
              {d.x.map((xv, i) => {
                const dup = d.x.slice(0, i).filter((v, j) => v === xv && d.y[j] === d.y[i]).length;
                const yv = d.regression ? d.y[i] : d.y[i] + 0.08 * dup;
                return <circle key={i} cx={s.x(xv)} cy={s.y(yv)} r={6} fill={d.regression ? "var(--c1)" : d.y[i] ? "var(--c2)" : "var(--c1)"} />;
              })}
            </>
          )}
        </Chart>
        <div>
          <Slider label="candidate threshold" value={c} min={0} max={cands.length - 1} step={1} onChange={setCi} format={() => `x ≤ ${t}`} />
          <div className="readout">
            left: {L.length} points [{L.join(", ")}], I_L = <b>{fmt(IL)}</b><br />
            right: {R.length} points [{R.join(", ")}], I_R = <b>{fmt(IR)}</b><br />
            I = {L.length}/{d.y.length}·{fmt(IL)} + {R.length}/{d.y.length}·{fmt(IR)} = <b>{fmt(I)}</b><br />
            best candidate: x ≤ {cands[best]} (I = {fmt(scores[best])}){c === best && <> → final threshold halfway: <b>{(t + next) / 2}</b></>}
          </div>
          <p className="muted">
            {d.regression
              ? "Regression: each child predicts its mean (green), and the impurity is the MSE around that mean. The slide's sweep: 1525, 1292, 1325, 1694, 1498, 1292, 1525; the first of the tie, 10, wins → 12.5."
              : "Gini = 1 − p₀² − p₁²: 0 for a pure child, 0.5 for a 50/50 child. The slides: I(2.5) = 0.40, I(3.0) ≈ 0.27, I(3.5) ≈ 0.47; TOEFL ≤ 65 ties with GPA ≤ 3.0, and the tree takes the first feature."}
          </p>
        </div>
      </div>
    </Widget>
  );
}
