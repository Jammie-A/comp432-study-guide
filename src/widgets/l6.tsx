import { useState } from "react";
import { Chart, Slider, Widget } from "../components/chart";
import { M } from "../components/ui";

const sig = (z: number) => 1 / (1 + Math.exp(-z));

/** How much gradient reaches step t from a loss on the last step, for a vanilla RNN and for an LSTM's memory path. */
export function BPTTWidget() {
  const [T, setT] = useState(30);
  const [w, setW] = useState(0.9);
  const [slope, setSlope] = useState(0.6);
  const [bf, setBf] = useState(0);
  const [cell, setCell] = useState<"rnn" | "lstm">("rnn");
  const factor = cell === "rnn" ? w * slope : sig(bf);
  const vals = Array.from({ length: T }, (_, i) => Math.pow(factor, T - 1 - i)); // step i+1
  const first = Math.pow(factor, T - 1);
  const show = (v: number) => (v < 1e-3 || v > 1e4 ? v.toExponential(1) : v.toPrecision(3));
  return (
    <Widget
      title="Backprop through time: what is left of the gradient after T steps back"
      caption={<>One step back multiplies the gradient by a factor. Vanilla RNN (scalar case): <M>{"w^{(hh)}\\cdot(1 - h_t^2)"}</M>, the weight times the tanh slope. LSTM memory path: the forget gate <M>{"f_t = \\sigma(b_f)"}</M> (here with the gate's input part set to 0). Bars: <M>{"|\\partial J/\\partial h_t|"}</M> relative to the last step, log scale.</>}
    >
      <div className="widget-row">
        <Chart xDomain={[0.5, T + 0.5]} yDomain={[-12, 1]} xLabel="time step t (T = last, where the loss is)" yLabel="log₁₀ |gradient|">
          {(s) => (
            <>
              <line x1={s.x(0.5)} x2={s.x(T + 0.5)} y1={s.y(0)} y2={s.y(0)} stroke="var(--muted)" strokeDasharray="4 3" />
              {vals.map((g, i) => {
                const v = Math.max(-12, Math.min(1, Math.log10(g)));
                return <rect key={i} x={s.x(i + 1 - 0.35)} width={Math.max(1, s.x(0.7) - s.x(0))} y={Math.min(s.y(v), s.y(0))} height={Math.abs(s.y(v) - s.y(0))} fill={cell === "rnn" ? "var(--c1)" : "var(--c3)"} />;
              })}
            </>
          )}
        </Chart>
        <div>
          <div className="toggle-row">
            <button className={cell === "rnn" ? "" : "ghost"} onClick={() => setCell("rnn")}>Vanilla RNN</button>
            <button className={cell === "lstm" ? "" : "ghost"} onClick={() => setCell("lstm")}>LSTM memory path</button>
          </div>
          <Slider label="sequence length T" value={T} min={2} max={100} step={1} onChange={setT} />
          {cell === "rnn" ? (
            <>
              <Slider label={<M>{"w^{(hh)}"}</M>} value={w} min={0.1} max={3} step={0.05} onChange={setW} format={(v) => v.toFixed(2)} />
              <Slider label={<>tanh slope <M>{"1-h^2"}</M></>} value={slope} min={0.05} max={1} step={0.05} onChange={setSlope} format={(v) => v.toFixed(2)} />
            </>
          ) : (
            <Slider label={<>forget-gate bias <M>{"b_f"}</M></>} value={bf} min={-3} max={6} step={0.1} onChange={setBf} format={(v) => v.toFixed(1)} />
          )}
          <div className="readout">
            factor per step = <b>{factor.toFixed(3)}</b>
            {cell === "lstm" && <> = σ({bf.toFixed(1)})</>}<br />
            gradient reaching step 1 = factor^(T−1) = <b>{show(first)}</b><br />
            → <b>{factor < 0.999 ? "vanishing" : factor > 1.001 ? "exploding" : "kept"}</b>
          </div>
          <p className="muted">
            The tanh slope is at most 1 and small when the state saturates, so a vanilla RNN needs w⁽ʰʰ⁾ &gt; 1 just to keep the
            gradient, and then it explodes whenever the slope is near 1. The LSTM's memory path has no weight and no tanh: with
            b_f = 0 the gate is ½ (0.5¹⁰⁰ ≈ 8·10⁻³¹), with b_f = 3 it is 0.95 (0.95¹⁰⁰ ≈ 0.006, as in the lab).
          </p>
        </div>
      </div>
    </Widget>
  );
}
