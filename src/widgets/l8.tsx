import { useState } from "react";
import { Chart, Slider, Widget, fnPath } from "../components/chart";
import { M } from "../components/ui";

// A 1-D toy problem: class +1 on the outside, −1 in the middle. Multipliers chosen by hand to make the idea visible.
const PTS: [number, number][] = [[-3, 1], [-2.2, 1], [-1.2, -1], [-0.4, -1], [0.5, -1], [1.3, -1], [2.1, 1], [3, 1]];

/** z(x) = Σ a_n y_n k(x_n, x) + b with the Gaussian kernel: watch γ change the reach of every support vector. */
export function RBFWidget() {
  const [logG, setLogG] = useState(0);
  const [x0, setX0] = useState(1);
  const g = Math.pow(10, logG);
  const k = (a: number, b: number) => Math.exp(-g * (a - b) * (a - b));
  // Every point gets a_n = 1 and b = 0 (illustration only, not a trained SVM).
  const z = (x: number) => PTS.reduce((acc, [xn, yn]) => acc + yn * k(xn, x), 0);
  const correct = PTS.filter(([xn, yn]) => Math.sign(z(xn)) === yn).length;
  return (
    <Widget
      title="The Gaussian (RBF) kernel: γ sets how far each training point reaches"
      caption={<>Left: <M>{"k(x_0, x) = e^{-\\gamma (x - x_0)^2}"}</M>, the similarity to one point <M>{"x_0"}</M>. Right idea in one picture: the decision function <M>{"z(x) = \\sum_n a_n y_n k(x_n, x) + b"}</M> with every <M>{"a_n = 1"}</M>, <M>{"b = 0"}</M> (an illustration, not a trained SVM). Dots: class +1 at the top, −1 at the bottom.</>}
    >
      <div className="widget-row">
        <Chart xDomain={[-4, 4]} yDomain={[-2.2, 2.2]} xLabel="x" yLabel="k (dashed) and z(x) (solid)">
          {(s) => (
            <>
              <line x1={s.x(-4)} x2={s.x(4)} y1={s.y(0)} y2={s.y(0)} stroke="var(--muted)" />
              <path d={fnPath((x) => k(x0, x), [-4, 4], s, 400)} stroke="var(--c3)" strokeWidth={2} strokeDasharray="5 4" fill="none" />
              <path d={fnPath(z, [-4, 4], s, 400)} stroke="var(--text)" strokeWidth={2.5} fill="none" />
              {PTS.map(([xn, yn], i) => (
                <circle key={i} cx={s.x(xn)} cy={s.y(yn * 1.9)} r={5} fill={yn > 0 ? "var(--c2)" : "var(--c1)"} />
              ))}
              <circle cx={s.x(x0)} cy={s.y(1)} r={4} fill="var(--c3)" />
            </>
          )}
        </Chart>
        <div>
          <Slider label={<>γ (log scale)</>} value={logG} min={-2} max={2} step={0.1} onChange={setLogG} format={() => g.toPrecision(2)} />
          <Slider label={<M>{"x_0"}</M>} value={x0} min={-3} max={3} step={0.1} onChange={setX0} format={(v) => v.toFixed(1)} />
          <div className="readout">
            k at distance 1: e^(−γ) = <b>{Math.exp(-g).toFixed(3)}</b><br />
            k at distance 2: e^(−4γ) = <b>{Math.exp(-4 * g).toFixed(3)}</b><br />
            training points on the right side of z = 0: <b>{correct}/{PTS.length}</b>
          </div>
          <p className="muted">
            Small γ (0.01): every point reaches everywhere, z is almost flat and smooth: underfitting. Large γ (100): each point
            only reaches itself, z is a bump at every training point and ≈ 0 in between: it memorizes (overfitting). In between,
            the bumps of each class merge into regions.
          </p>
        </div>
      </div>
    </Widget>
  );
}
