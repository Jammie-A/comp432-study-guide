import { useEffect, useState } from "react";
import { lectures } from "./lessons";
import { lectureLabel } from "./lessons/types";
import { M } from "./components/ui";
import { QuizPage, SectionQuiz } from "./quiz/Quiz";
import { allQuestions, useResults } from "./quiz/store";
import { MockExam } from "./exam/MockExam";
import { GlossaryPage, PageTerms } from "./components/terms";
import { glossary } from "./glossary";

function readHash() {
  const [, lec, sec] = window.location.hash.replace(/^#/, "").split("/");
  return { lec, sec };
}

function loadDone(): Set<string> {
  try {
    return new Set(JSON.parse(localStorage.getItem("comp432-done") ?? "[]"));
  } catch {
    return new Set();
  }
}

function saveDone(s: Set<string>) {
  try {
    localStorage.setItem("comp432-done", JSON.stringify([...s]));
  } catch {
    /* progress just won't persist */
  }
}

const flat = lectures.flatMap((l) => l.sections.map((s) => ({ lec: l, sec: s })));

export default function App() {
  const [route, setRoute] = useState(readHash);
  const [done, setDone] = useState(loadDone);
  const [menuOpen, setMenuOpen] = useState(false);
  const results = useResults();
  const quizRight = allQuestions.filter((q) => results[q.id]).length;

  useEffect(() => {
    const f = () => {
      setRoute(readHash());
      setMenuOpen(false);
      window.scrollTo(0, 0);
    };
    window.addEventListener("hashchange", f);
    return () => window.removeEventListener("hashchange", f);
  }, []);

  const idx = flat.findIndex((f) => f.lec.id === route.lec && f.sec.id === route.sec);
  const cur = idx >= 0 ? flat[idx] : null;
  const key = cur ? `${cur.lec.id}/${cur.sec.id}` : "";

  function toggleDone() {
    const next = new Set(done);
    if (next.has(key)) next.delete(key);
    else next.add(key);
    setDone(next);
    saveDone(next);
  }

  return (
    <div className="app">
      <header className="topbar">
        <button className="menu-btn ghost" onClick={() => setMenuOpen(!menuOpen)} aria-label="Menu">
          ☰
        </button>
        <a href="#" className="brand">
          COMP 432 Study Guide
        </a>
        <span className="progress">
          {done.size}/{flat.length} sections understood · {quizRight}/{allQuestions.length} quiz correct
        </span>
      </header>
      <nav className={menuOpen ? "sidebar open" : "sidebar"}>
        <a href="#/quiz" className={"nav-quiz" + (route.lec === "quiz" ? " active" : "")}>
          <span className="check">✎</span>
          Quiz: practice all {allQuestions.length} questions
        </a>
        <a href="#/exam" className={"nav-quiz" + (route.lec === "exam" ? " active" : "")}>
          <span className="check">⏱</span>
          Mock exam (exam format)
        </a>
        <a href="#/glossary" className={"nav-quiz" + (route.lec === "glossary" ? " active" : "")}>
          <span className="check">Aa</span>
          Glossary: {glossary.length} terms in plain words
        </a>
        {lectures.map((l) => (
          <div key={l.id} className="nav-lecture">
            <div className="nav-lecture-title">
              {lectureLabel(l)}: {l.title}
            </div>
            {l.sections.map((s) => {
              const k = `${l.id}/${s.id}`;
              return (
                <a
                  key={s.id}
                  href={`#/${k}`}
                  className={(k === key ? "active " : "") + (done.has(k) ? "done" : "")}
                >
                  <span className="check">{done.has(k) ? "✓" : ""}</span>
                  {s.title}
                </a>
              );
            })}
          </div>
        ))}
      </nav>
      <main className="content">
        {cur ? (
          <article key={key}>
            <div className="eyebrow">
              {lectureLabel(cur.lec)} · {cur.lec.title}
            </div>
            <h1>{cur.sec.title}</h1>
            <p className="summary">{cur.sec.summary}</p>
            <PageTerms here={key} />
            {cur.sec.body()}
            <SectionQuiz lecture={cur.lec.id} section={cur.sec.id} />
            <div className="lesson-footer">
              <label className="understood">
                <input type="checkbox" checked={done.has(key)} onChange={toggleDone} /> I understand this section
              </label>
              <div className="pager">
                {idx > 0 && (
                  <a href={`#/${flat[idx - 1].lec.id}/${flat[idx - 1].sec.id}`}>← {flat[idx - 1].sec.title}</a>
                )}
                {idx < flat.length - 1 && (
                  <a className="next" href={`#/${flat[idx + 1].lec.id}/${flat[idx + 1].sec.id}`}>
                    {flat[idx + 1].sec.title} →
                  </a>
                )}
              </div>
            </div>
          </article>
        ) : route.lec === "quiz" ? (
          <QuizPage />
        ) : route.lec === "exam" ? (
          <MockExam />
        ) : route.lec === "glossary" ? (
          <GlossaryPage focus={route.sec} />
        ) : (
          <Home done={done} />
        )}
      </main>
    </div>
  );
}

function Home({ done }: { done: Set<string> }) {
  return (
    <article>
      <h1>COMP 432 — learn it step by step</h1>
      <p className="summary">
        Every section re-explains one idea from the slides in plain language, then works through it with real
        numbers, shows it visually, and connects each formula to the NumPy code that computes it.
      </p>
      <div className="callout exam">
        <div className="callout-label">After the midterm: preparing for the final</div>
        <ul className="tight">
          <li><strong>New:</strong> Lecture 6 (recurrent networks), Lecture 7 (support vector machines, Lagrange and KKT) and Lecture 8
            (kernels), Lecture 9 (decision trees, random forests, AdaBoost), Lecture 10 (K-means, density estimation, fitting a
            Gaussian, bias and variance of estimators), Lecture 11 (Gaussian mixtures and EM, Bayesian estimation, Parzen windows), plus Labs 6–8 (hyperparameter search, vanishing gradients,
            GPUs, RNN code, SVM code).</li>
          <li><strong>The final: Friday 18 December, 19:00–21:00</strong>, on all lectures, labs and assignments. Closed book, multiple
            choice, no calculator; the bonus questions are on Lectures 1–5. <a href="#/l11/final">What the last lecture says about it</a>.</li>
          <li>The mock exam follows the midterm's rules: <strong>five options, one correct</strong>, −¼ for a wrong answer.</li>
          <li>The instructor's advice after the midterm, where code (33%) and math by hand (30%) went worst: <strong>redo the slides'
            hand computations on paper</strong> and <strong>predict what code prints before you run it</strong>.</li>
        </ul>
        <div style={{ marginTop: 6 }}>
          Start with the <a href="#/practice/midterm-review">midterm review</a> (every question type that cost the most points, solved
          step by step), then practise in the <a href="#/exam">mock exam</a> ("Lectures 6–11 only" or the full exam) and the{" "}
          <a href="#/quiz">quiz</a>.
        </div>
      </div>
      <div className="callout intuition">
        <div className="callout-label">Practise deep understanding</div>
        The <a href="#/practice/how-to-reason">Practice</a> chapter trains the kind of question the midterm asked: what happens
        if you change something, what PyTorch code prints, why a result is what it is and how to fix it, and short math
        without a calculator. It also covers some topics from beyond the slides. Test yourself under time pressure with the
        mock exam's <a href="#/exam">deep-understanding mode</a>.
      </div>
      <div className="callout note">
        <div className="callout-label">New to the notation or the jargon?</div>
        Start with <a href="#/start/notation">How to read the notation</a> and{" "}
        <a href="#/start/vocabulary">The ML vocabulary in plain English</a>. Every section also lists the terms it uses at the
        top: click one for its definition. All of them are in the <a href="#/glossary">glossary</a>.
      </div>
      <h3 className="lesson-h">How to use each section</h3>
      <ol className="howto">
        <li><strong>Why it matters</strong>: the idea in plain words, no symbols.</li>
        <li><strong>The formula, decoded</strong>: every symbol named, with its shape (e.g. <M>{"\\mathbf{X}\\in\\mathbb{R}^{N\\times D}"}</M>).</li>
        <li><strong>Worked example</strong>: click "Next step" and try each step yourself before you reveal it.</li>
        <li><strong>Visual</strong>: drag the sliders and watch what changes.</li>
        <li><strong>Math → code</strong>: run and edit the Python (Ctrl/Cmd+Enter runs a cell). Change a number and predict the output first.</li>
        <li><strong>Common mistakes / exam tips</strong>, and the slide pages to go back to.</li>
        <li><strong>Check yourself</strong>: a few quiz questions at the end. The <a href="#/quiz">Quiz page</a> mixes all of them, and can show only the ones you haven't got right yet.</li>
      </ol>
      {lectures.map((l) => (
        <div key={l.id} className="home-lecture">
          <h3 className="lesson-h">
            {lectureLabel(l)}: {l.title}
          </h3>
          <ul>
            {l.sections.map((s) => (
              <li key={s.id}>
                <a href={`#/${l.id}/${s.id}`}>{s.title}</a> {done.has(`${l.id}/${s.id}`) && "✓"}
                <div className="muted">{s.summary}</div>
              </li>
            ))}
          </ul>
        </div>
      ))}
      <p className="muted">
        The "Labs" sections cover the code from the lab tutorials and assignments, since the exams include the labs. Each
        one lists every function its code uses, with an example, and walks through the code line by line ("Next line"), showing
        the values each line produces. If Python itself is the obstacle, start with "Python you need to read the lab code".
      </p>
    </article>
  );
}
