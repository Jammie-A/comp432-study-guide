import { useMemo, useState } from "react";
import { lectures } from "../lessons";
import { lectureLabel, lectureShort } from "../lessons/types";
import { M } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { allQuestions, isClose, parseNumber, questionsFor, recordResult, resetResults, useResults } from "./store";
import { QuizItem, QuizKind, kindLabel } from "./types";
import { optionOrder } from "./order";

/** Renders text with $math$ and {{code}} segments. */
export function Rich({ text }: { text: string }) {
  const parts = text.split(/(\$[^$]+\$|\{\{[\s\S]+?\}\})/g);
  return (
    <>
      {parts.map((p, i) =>
        p.startsWith("$") && p.endsWith("$") && p.length > 1 ? (
          <M key={i}>{p.slice(1, -1)}</M>
        ) : p.startsWith("{{") ? (
          <code key={i}>{p.slice(2, -2)}</code>
        ) : (
          <span key={i}>{p}</span>
        ),
      )}
    </>
  );
}

/** An explanation: one paragraph per line; "> " lines are numbered steps, and a "Trap:" line says where wrong answers come from. */
export function Explain({ text }: { text: string }) {
  const blocks: { steps: boolean; lines: string[] }[] = [];
  for (const line of text.split("\n").map((l) => l.trim()).filter(Boolean)) {
    const steps = line.startsWith("> ");
    const last = blocks[blocks.length - 1];
    if (steps && last?.steps) last.lines.push(line.slice(2));
    else blocks.push({ steps, lines: [steps ? line.slice(2) : line] });
  }
  return (
    <div className="explain">
      {blocks.map((b, i) =>
        b.steps ? (
          <ol key={i}>{b.lines.map((l, j) => <li key={j}><Rich text={l} /></li>)}</ol>
        ) : b.lines[0].startsWith("Trap:") ? (
          <p key={i} className="trap"><b>Common mistake:</b><Rich text={b.lines[0].slice(5)} /></p>
        ) : (
          <p key={i}><Rich text={b.lines[0]} /></p>
        ),
      )}
    </div>
  );
}

function fmtAnswer(v: number) {
  return String(+v.toFixed(4));
}

export function QuestionCard({ q, n, showSource }: { q: QuizItem; n?: number; showSource?: boolean }) {
  const [picked, setPicked] = useState<number | null>(null);
  const [input, setInput] = useState("");
  const [result, setResult] = useState<boolean | null>(null);
  const [error, setError] = useState("");
  const submitted = result !== null;

  function submit() {
    let ok: boolean;
    if (q.type === "mc") {
      if (picked === null) return setError("Pick an option first.");
      ok = picked === q.answer;
    } else {
      const v = parseNumber(input);
      if (v === null) return setError("Enter a number (fractions like 1/3 are fine).");
      ok = isClose(v, q.answer, q.tol);
    }
    setError("");
    setResult(ok);
    recordResult(q.id, ok);
  }

  function retry() {
    setPicked(null);
    setInput("");
    setResult(null);
  }

  const lec = lectures.find((l) => l.id === q.lecture);
  const sec = lec?.sections.find((s) => s.id === q.section);

  return (
    <div className={"qcard" + (submitted ? (result ? " right" : " wrong") : "")}>
      <div className="qmeta">
        {n !== undefined && <span className="qnum">Q{n}</span>}
        <span className={`qkind ${q.kind}`}>{kindLabel[q.kind]}</span>
        {q.extra && <span className="qextra">Beyond the slides</span>}
        {showSource && sec && (
          <a className="qsrc" href={`#/${q.lecture}/${q.section}`}>
            {lectureShort(lec!)} · {sec.title}
          </a>
        )}
      </div>
      <div className="qprompt">
        <Rich text={q.prompt} />
      </div>
      {q.code && <pre className="qcode">{q.code}</pre>}
      {q.type === "mc" ? (
        <div className="qoptions">
          {optionOrder(q.id, q.options.length).map((i, pos) => {
            let cls = "qopt";
            if (picked === i) cls += " picked";
            if (submitted && i === q.answer) cls += " correct";
            if (submitted && picked === i && i !== q.answer) cls += " incorrect";
            return (
              <button key={i} className={cls} disabled={submitted} onClick={() => setPicked(i)}>
                <span className="qletter">{String.fromCharCode(65 + pos)}</span>
                <span>
                  <Rich text={q.options[i]} />
                </span>
              </button>
            );
          })}
        </div>
      ) : (
        <div className="qnumrow">
          <input
            type="text"
            inputMode="decimal"
            value={input}
            disabled={submitted}
            placeholder="your answer"
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && !submitted && submit()}
          />
          {submitted && <span className="muted">correct answer: {fmtAnswer(q.answer)}</span>}
        </div>
      )}
      {error && <div className="qerror">{error}</div>}
      <div className="qactions">
        {submitted ? (
          <>
            <span className="qverdict">{result ? "✓ Correct" : "✗ Not quite"}</span>
            <button className="ghost" onClick={retry}>Try again</button>
          </>
        ) : (
          <button onClick={submit}>Check answer</button>
        )}
      </div>
      {submitted && (
        <div className="qexplain">
          <Explain text={q.explain} />
          {q.code &&
            (/\btorch\b/.test(q.code) ? (
              <PyCell code={q.code} readOnly title="PyTorch can't run in the browser: this output was checked with real PyTorch" />
            ) : (
              <PyCell code={q.code} title="Run it to check" />
            ))}
        </div>
      )}
    </div>
  );
}

/** "Check yourself" block at the end of a lesson. */
export function SectionQuiz({ lecture, section }: { lecture: string; section: string }) {
  const qs = questionsFor(lecture, section);
  const results = useResults();
  if (!qs.length) return null;
  const right = qs.filter((q) => results[q.id]).length;
  const tried = qs.filter((q) => q.id in results).length;
  return (
    <section className="section-quiz">
      <h3 className="lesson-h">
        Check yourself
        <span className="qscore">
          {tried ? `${right}/${qs.length} correct` : `${qs.length} questions`}
        </span>
      </h3>
      <p className="muted">Answer before scrolling back up. Hand calculations accept fractions (e.g. 1/3) and are checked to about 2%.</p>
      {qs.map((q, i) => (
        <QuestionCard key={q.id} q={q} n={i + 1} />
      ))}
    </section>
  );
}

function shuffled<T>(a: T[], seed: number): T[] {
  const out = [...a];
  let s = seed;
  for (let i = out.length - 1; i > 0; i--) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    const j = s % (i + 1);
    [out[i], out[j]] = [out[j], out[i]];
  }
  return out;
}

/** The full quiz page with filters and scores. */
export function QuizPage({ start }: { start?: string }) {
  const results = useResults();
  const [lec, setLec] = useState<string>(lectures.some((l) => l.id === start) ? start! : "all");
  const [kind, setKind] = useState<QuizKind | "all">("all");
  const [todo, setTodo] = useState(true);
  const [seed, setSeed] = useState(() => 1 + Math.floor(Math.random() * 1e6));

  // Freeze the "todo" set when filters change, so answering doesn't make cards vanish.
  const list = useMemo(() => {
    let qs = allQuestions.filter((q) => (lec === "all" || q.lecture === lec) && (kind === "all" || q.kind === kind));
    if (todo) qs = qs.filter((q) => !results[q.id]);
    return shuffled(qs, seed).slice(0, 10);
  }, [lec, kind, todo, seed]); // results deliberately left out

  const inLec = allQuestions.filter((q) => lec === "all" || q.lecture === lec);
  const right = inLec.filter((q) => results[q.id]).length;
  const reshuffle = () => {
    setSeed(1 + Math.floor(Math.random() * 1e6));
    window.scrollTo(0, 0);
  };

  return (
    <article>
      <h1>Quiz</h1>
      <div className="quiz-filters">
        <select aria-label="Lecture" value={lec} onChange={(e) => setLec(e.target.value)}>
          <option value="all">All lectures</option>
          {lectures.map((l) => (
            <option key={l.id} value={l.id}>{lectureLabel(l)}: {l.title}</option>
          ))}
        </select>
        <select aria-label="Question type" value={kind} onChange={(e) => setKind(e.target.value as QuizKind | "all")}>
          <option value="all">All question types</option>
          {(["formula", "calc", "code", "reason"] as const).map((k) => (
            <option key={k} value={k}>{kindLabel[k]}</option>
          ))}
        </select>
        <label><input type="checkbox" checked={todo} onChange={(e) => setTodo(e.target.checked)} /> Skip the ones I got right</label>
      </div>
      <p className="muted">{right} of {inLec.length} answered correctly so far. Ten random questions at a time.</p>
      {list.length === 0 ? (
        <p className="muted">Nothing left here — everything in this filter is answered correctly. 🎉</p>
      ) : (
        list.map((q, i) => <QuestionCard key={`${seed}-${q.id}`} q={q} n={i + 1} showSource />)
      )}
      {list.length > 0 && <button onClick={reshuffle}>Next 10 questions</button>}
      {right > 0 && (
        <button className="ghost reset" onClick={() => { if (confirm("Clear all your quiz results?")) resetResults(); }}>Reset scores</button>
      )}
    </article>
  );
}
