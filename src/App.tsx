import { useEffect, useState } from "react";
import { lectures } from "./lessons";
import { Lecture, lectureLabel } from "./lessons/types";
import { QuizPage, SectionQuiz } from "./quiz/Quiz";
import { MockExam } from "./exam/MockExam";
import { GlossaryPage, PageTerms } from "./components/terms";
import { courseLectures, Home, isCourseLecture, ReviewPage } from "./pages";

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
  // One lecture open in the sidebar at a time: the one being read, unless another was clicked.
  const here = route.lec === "review" ? route.sec : route.lec;
  const [openLec, setOpenLec] = useState<string | undefined>(here);
  useEffect(() => setOpenLec(here), [here]);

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

  function navLecture(l: Lecture) {
    const open = openLec === l.id;
    return (
      <div key={l.id} className="nav-lecture">
        <button className={"nav-lecture-title" + (here === l.id ? " here" : "")} aria-expanded={open} onClick={() => setOpenLec(open ? undefined : l.id)}>
          <span className="check">{open ? "▾" : "▸"}</span>
          {l.label ?? `${l.number}. ${l.title}`}
        </button>
        {open && (
          <div className="nav-sections">
            {isCourseLecture(l) && (
              <a href={`#/review/${l.id}`} className={route.lec === "review" ? "active" : ""}>
                <span className="check" />
                <b>Review sheet</b>
              </a>
            )}
            {l.sections.map((s) => {
              const k = `${l.id}/${s.id}`;
              return (
                <a key={s.id} href={`#/${k}`} className={k === key ? "active" : ""}>
                  <span className="check">{done.has(k) ? "✓" : ""}</span>
                  {s.title}
                </a>
              );
            })}
          </div>
        )}
      </div>
    );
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
      </header>
      <nav className={menuOpen ? "sidebar open" : "sidebar"}>
        {([["", "Start page"], ["exam", "Mock exam"], ["quiz", "Quiz"], ["glossary", "Glossary"]] as const).map(([id, name]) => (
          <a key={id} href={`#/${id}`} className={"nav-top" + ((route.lec ?? "") === id ? " active" : "")}>{name}</a>
        ))}
        <div className="nav-head">Lectures</div>
        {courseLectures.map(navLecture)}
        <div className="nav-head">Extra</div>
        {lectures.filter((l) => !isCourseLecture(l)).map(navLecture)}
      </nav>
      <main className="content">
        {cur ? (
          <article key={key}>
            <div className="eyebrow">
              {lectureLabel(cur.lec)} · {cur.lec.title}
              {isCourseLecture(cur.lec) && <> · <a href={`#/review/${cur.lec.id}`}>Review sheet</a></>}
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
          <QuizPage key={route.sec} start={route.sec} />
        ) : route.lec === "review" ? (
          <ReviewPage id={route.sec} />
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
