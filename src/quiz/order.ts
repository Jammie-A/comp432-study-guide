/**
 * The order to show a question's options in, as indices into its `options`. The authored order favours A and B, so every
 * question gets its own fixed shuffle, seeded by its id. Answers are still stored as authored indices, so saved ones stay valid.
 */
export function optionOrder(id: string, n: number): number[] {
  let h = 2166136261;
  for (const c of id) h = Math.imul(h ^ c.charCodeAt(0), 16777619) >>> 0;
  const out = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i--) {
    // mulberry32
    h = (h + 0x6d2b79f5) >>> 0;
    let x = Math.imul(h ^ (h >>> 15), h | 1);
    x ^= x + Math.imul(x ^ (x >>> 7), x | 61);
    const j = ((x ^ (x >>> 14)) >>> 0) % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** Rewrites "(C)" or "(D is wrong)" in an explanation to the letter that option is shown under. Skips $math$ and {{code}}. */
export function relabel(text: string, order: number[]): string {
  return text
    .split(/(\$[^$]+\$|\{\{[\s\S]+?\}\})/g)
    .map((p, i) => (i % 2 ? p : p.replace(/\(([A-E])(?=\)| is wrong\))/g, (_, l) => "(" + "ABCDE"[order.indexOf("ABCDE".indexOf(l))])))
    .join("");
}
