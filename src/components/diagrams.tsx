import { ReactNode } from "react";

/** A static teaching diagram: an SVG with a caption, themed by the CSS colour tokens. */
function Diagram({ viewBox, label, caption, children }: { viewBox: string; label: string; caption: ReactNode; children: ReactNode }) {
  return (
    <figure className="diagram">
      <div className="diagram-scroll">
      <svg viewBox={viewBox} role="img" aria-label={label}>
        <defs>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="var(--muted)" />
          </marker>
        </defs>
        {children}
      </svg>
      </div>
      <figcaption>{caption}</figcaption>
    </figure>
  );
}

/** "h" with a subscript, e.g. <Sub b="h" s="t−1" />. */
function Sub({ b, s }: { b: string; s: string }) {
  return (
    <>
      {b}
      <tspan fontSize="0.72em" dy="5">{s}</tspan>
    </>
  );
}

const line = { stroke: "var(--muted)", strokeWidth: 1.8, fill: "none", markerEnd: "url(#arrow)" } as const;
const box = { fill: "var(--accent-soft)", stroke: "var(--accent)", strokeWidth: 1.5 } as const;

/** The unrolled RNN: one copy of the same cell f per time step, the state passed along. */
export function UnrolledRNNDiagram() {
  const xs = [130, 250, 370, 540];
  const labels = ["1", "2", "3", "T"];
  return (
    <Diagram
      viewBox="0 0 640 230"
      label="An RNN unrolled over time: the same cell f is applied at every step, passing the state h from one step to the next."
      caption={
        <>
          Unrolled, an RNN is a deep network with one layer per time step, but every layer is the <strong>same</strong> cell f with
          the same parameters θ (dashed). Each step reads one input and the previous state, and passes the new state on.
        </>
      }
    >
      <text x={320} y={22} textAnchor="middle" fontSize={13} fill="var(--accent)">θ: the same weights in every copy</text>
      {xs.map((x) => (
        <line key={x} x1={320} y1={30} x2={x} y2={78} stroke="var(--accent)" strokeDasharray="4 4" strokeWidth={1.2} />
      ))}
      <text x={28} y={125} textAnchor="middle" fontSize={15}><Sub b="h" s="0" /></text>
      <line x1={42} y1={120} x2={103} y2={120} {...line} />
      {xs.map((x, i) => (
        <g key={x}>
          <rect x={x - 26} y={98} width={52} height={44} rx={8} {...box} />
          <text x={x} y={126} textAnchor="middle" fontSize={16} fontStyle="italic">f</text>
          <line x1={x} y1={200} x2={x} y2={145} {...line} />
          <text x={x} y={220} textAnchor="middle" fontSize={15}><Sub b="x" s={labels[i]} /></text>
        </g>
      ))}
      {[0, 1].map((i) => (
        <g key={i}>
          <line x1={xs[i] + 26} y1={120} x2={xs[i + 1] - 29} y2={120} {...line} />
          <text x={(xs[i] + xs[i + 1]) / 2} y={112} textAnchor="middle" fontSize={14}><Sub b="h" s={String(i + 1)} /></text>
        </g>
      ))}
      <line x1={xs[2] + 26} y1={120} x2={440} y2={120} {...line} />
      <text x={418} y={112} textAnchor="middle" fontSize={14}><Sub b="h" s="3" /></text>
      <text x={462} y={125} textAnchor="middle" fontSize={18}>…</text>
      <line x1={480} y1={120} x2={511} y2={120} {...line} />
      <line x1={566} y1={120} x2={612} y2={120} {...line} />
      <text x={624} y={125} textAnchor="middle" fontSize={15}><Sub b="h" s="T" /></text>
    </Diagram>
  );
}

/** One LSTM cell: the memory path along the top, the four affine maps of (h_{t−1}, x_t) below. */
export function LSTMDiagram() {
  const gate = (x: number, name: string, fn: string) => (
    <g>
      <rect x={x - 32} y={150} width={64} height={36} rx={7} {...box} />
      <text x={x} y={173} textAnchor="middle" fontSize={14}>{fn}</text>
      <text x={x + 6} y={212} fontSize={12} fill="var(--muted)">{name}</text>
      <line x1={x} y1={232} x2={x} y2={189} {...line} />
    </g>
  );
  const op = (x: number, y: number, sym: string) => (
    <g>
      <circle cx={x} cy={y} r={14} fill="var(--panel)" stroke="var(--text)" strokeWidth={1.5} />
      <text x={x} y={y + 5} textAnchor="middle" fontSize={16}>{sym}</text>
    </g>
  );
  return (
    <Diagram
      viewBox="0 0 640 300"
      label="An LSTM cell: the memory c flows along the top, multiplied by the forget gate and added to the gated candidate; the state h is the output gate times tanh of the memory."
      caption={
        <>
          The memory <strong>c</strong> runs along the top: it is only multiplied by the forget gate f and added to, with no weight
          matrix and no tanh on the way. That straight path is what lets the gradient travel back many steps. Below, the same input
          (<i>h</i><sub>t−1</sub>, <i>x</i><sub>t</sub>) feeds four separate affine maps: three gates (σ, values between 0 and 1) and the
          candidate (tanh).
        </>
      }
    >
      <text x={320} y={20} textAnchor="middle" fontSize={12} fill="var(--c3)">memory path: only × f and + (no weights, no tanh)</text>
      <text x={30} y={55} textAnchor="middle" fontSize={15}><Sub b="c" s="t−1" /></text>
      <line x1={52} y1={50} x2={184} y2={50} {...line} stroke="var(--c3)" strokeWidth={3} />
      {op(200, 50, "×")}
      <line x1={214} y1={50} x2={319} y2={50} {...line} stroke="var(--c3)" strokeWidth={3} />
      {op(335, 50, "+")}
      <line x1={349} y1={50} x2={598} y2={50} {...line} stroke="var(--c3)" strokeWidth={3} />
      <text x={620} y={55} textAnchor="middle" fontSize={15}><Sub b="c" s="t" /></text>

      {gate(200, "forget f", "σ")}
      <line x1={200} y1={150} x2={200} y2={67} {...line} />
      {gate(290, "input i", "σ")}
      {gate(380, "candidate c̃", "tanh")}
      {op(335, 110, "×")}
      <line x1={290} y1={150} x2={324} y2={121} {...line} />
      <line x1={380} y1={150} x2={346} y2={121} {...line} />
      <line x1={335} y1={96} x2={335} y2={67} {...line} />

      {gate(470, "output o", "σ")}
      <line x1={545} y1={50} x2={545} y2={86} {...line} />
      <ellipse cx={545} cy={106} rx={24} ry={15} {...box} />
      <text x={545} y={111} textAnchor="middle" fontSize={13}>tanh</text>
      {op(545, 168, "×")}
      <line x1={545} y1={121} x2={545} y2={151} {...line} />
      <line x1={502} y1={168} x2={528} y2={168} {...line} />
      <line x1={559} y1={168} x2={598} y2={168} {...line} />
      <text x={620} y={173} textAnchor="middle" fontSize={15}><Sub b="h" s="t" /></text>

      <line x1={56} y1={232} x2={470} y2={232} stroke="var(--muted)" strokeWidth={1.8} />
      <text x={30} y={237} textAnchor="middle" fontSize={15}><Sub b="h" s="t−1" /></text>
      <line x1={110} y1={288} x2={110} y2={236} {...line} />
      <text x={128} y={290} fontSize={15}><Sub b="x" s="t" /></text>
    </Diagram>
  );
}

/** The hard-margin SVM: the boundary z = 0, the margin lines z = ±1 and the support vectors on them. */
export function MarginDiagram() {
  const C = [320, 160];
  const r = Math.SQRT1_2;
  // (s, k): s runs along the boundary, k across it (k > 0 is the +1 side). 50 px = one margin.
  const at = (s: number, k: number) => [C[0] + r * (s + k), C[1] + r * (k - s)];
  const seg = (k: number) => {
    const [x1, y1] = at(-230, k);
    const [x2, y2] = at(175, k);
    return { x1, y1, x2, y2 };
  };
  const neg = [[-60, -50], [70, -50], [-20, -110], [-110, -95], [40, -140], [110, -105], [-150, -60]];
  const pos = [[10, 50], [-90, 85], [80, 95], [-30, 140], [130, 70], [160, 120]];
  const isSV = (k: number) => Math.abs(k) === 50;
  const [ma, mb] = [at(-150, 0), at(-150, 50)];
  const [wa, wb] = [at(115, 0), at(115, 42)];
  const lab = (s: number, k: number, text: string, color = "var(--muted)") => {
    const [x, y] = at(s, k);
    return <text x={x + 6} y={y - 4} fontSize={12} fill={color}>{text}</text>;
  };
  return (
    <Diagram
      viewBox="0 0 640 320"
      label="A hard-margin SVM: a solid boundary line between two classes, two dashed margin lines, and circled support vectors lying on the dashed lines."
      caption={
        <>
          The solid line is the boundary <i>z</i> = 0. The dashed lines are the margin lines <i>z</i> = −1 and <i>z</i> = +1. No
          training point lies between them. The circled points touch the dashed lines (<i>y·z</i> = 1): these are the support
          vectors, and they alone fix the boundary. The margin, the distance from the boundary to a dashed line, is 1/‖w‖, and w points
          across the boundary toward the +1 side.
        </>
      }
    >
      <line {...seg(0)} stroke="var(--text)" strokeWidth={2.2} />
      <line {...seg(-50)} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 5" />
      <line {...seg(50)} stroke="var(--muted)" strokeWidth={1.5} strokeDasharray="6 5" />
      {lab(150, 0, "z = 0", "var(--text)")}
      {lab(150, -50, "z = −1")}
      {lab(150, 50, "z = +1")}
      {neg.map(([s, k]) => {
        const [x, y] = at(s, k);
        return (
          <g key={`n${s}`}>
            {isSV(k) && <circle cx={x} cy={y} r={12} fill="none" stroke="var(--text)" strokeWidth={1.5} />}
            <circle cx={x} cy={y} r={6} fill="var(--c1)" />
          </g>
        );
      })}
      {pos.map(([s, k]) => {
        const [x, y] = at(s, k);
        return (
          <g key={`p${s}`}>
            {isSV(k) && <circle cx={x} cy={y} r={12} fill="none" stroke="var(--text)" strokeWidth={1.5} />}
            <rect x={x - 6} y={y - 6} width={12} height={12} fill="var(--c2)" />
          </g>
        );
      })}
      <line x1={ma[0]} y1={ma[1]} x2={mb[0]} y2={mb[1]} {...line} markerStart="url(#arrow)" />
      <text x={mb[0] + 8} y={mb[1] + 4} fontSize={12}>margin 1/‖w‖</text>
      <line x1={wa[0]} y1={wa[1]} x2={wb[0]} y2={wb[1]} {...line} stroke="var(--accent)" strokeWidth={2.2} />
      <text x={wb[0] + 4} y={wb[1] + 14} fontSize={14} fontWeight={700} fill="var(--accent)">w</text>
      <circle cx={22} cy={20} r={6} fill="var(--c1)" />
      <text x={36} y={25} fontSize={12}>class −1</text>
      <rect x={16} y={36} width={12} height={12} fill="var(--c2)" />
      <text x={36} y={47} fontSize={12}>class +1</text>
      <circle cx={22} cy={64} r={9} fill="none" stroke="var(--text)" strokeWidth={1.5} />
      <text x={36} y={69} fontSize={12}>support vector</text>
    </Diagram>
  );
}

/** K-means by hand (Lecture 10): points 0, 1, 2, 5, 7 with K = 2, one row per step. */
export function KMeansHandDiagram() {
  const X = (v: number) => 130 + v * 60;
  const pts = [0, 1, 2, 5, 7];
  const rows: { name: string; mu: [number, number]; r: number[]; J: string }[] = [
    { name: "1 assign", mu: [5, 7], r: [0, 0, 0, 0, 1], J: "J = 50" },
    { name: "2 update", mu: [2, 7], r: [0, 0, 0, 0, 1], J: "J = 14" },
    { name: "3 assign", mu: [2, 7], r: [0, 0, 0, 1, 1], J: "J = 9" },
    { name: "4 update", mu: [1, 6], r: [0, 0, 0, 1, 1], J: "J = 4" },
  ];
  const col = ["var(--c1)", "var(--c2)"];
  return (
    <Diagram
      viewBox="0 0 640 300"
      label="K-means by hand on the points 0, 1, 2, 5 and 7 with two clusters: four rows show the assignments and centroids after each step, with J falling from 50 to 4."
      caption={
        <>
          Each row is one step. Dots are the points, coloured by their cluster; triangles are the two centroids μ₁ and μ₂. An
          assignment step recolours points (in step 3 the point 5 switches to cluster 2, because it is closer to 7 than to 2); an
          update step moves each triangle to the mean of its colour. J falls at every step and stops changing after step 4.
        </>
      }
    >
      {[0, 1, 2, 3, 4, 5, 6, 7].map((v) => (
        <text key={v} x={X(v)} y={290} textAnchor="middle" fontSize={11} fill="var(--muted)">{v}</text>
      ))}
      {rows.map((row, i) => {
        const y = 40 + i * 64;
        return (
          <g key={row.name}>
            <text x={10} y={y + 5} fontSize={13}>{row.name}</text>
            <line x1={X(-0.3)} y1={y} x2={X(7.3)} y2={y} stroke="var(--border)" strokeWidth={1.5} />
            {pts.map((p, n) => (
              <circle key={p} cx={X(p)} cy={y} r={7} fill={col[row.r[n]]} />
            ))}
            {row.mu.map((m, k) => (
              <path key={k} d={`M${X(m)},${y - 10} l-8,-14 h16 z`} fill={col[k]} stroke="var(--text)" strokeWidth={1} />
            ))}
            <text x={630} y={y + 5} textAnchor="end" fontSize={13} fontWeight={600}>{row.J}</text>
          </g>
        );
      })}
    </Diagram>
  );
}
