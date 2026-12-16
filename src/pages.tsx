import { Children, isValidElement, ReactElement, ReactNode } from "react";
import { lectures } from "./lessons";
import { Lecture } from "./lessons/types";
import { Callout, Formula, Remember } from "./components/ui";
import { allQuestions, useResults } from "./quiz/store";

/** Only the numbered lectures: "Start here", Labs and Practice are tracks of their own. */
export const isCourseLecture = (l: Lecture) => !l.label;
export const courseLectures = lectures.filter(isCourseLecture);

/** What a section boils down to: its formulas, exam tips, common mistakes and "What to remember" list. */
function essentials(body: ReactNode) {
  const top = isValidElement(body) ? (body as ReactElement<{ children?: ReactNode }>).props.children : null;
  return Children.toArray(top).filter(
    (c) =>
      isValidElement<{ kind?: string }>(c) &&
      (c.type === Formula || c.type === Remember || (c.type === Callout && (c.props.kind === "exam" || c.props.kind === "mistake"))),
  );
}

/** One short page per lecture, pulled from the lesson content itself so the two can't disagree. */
export function ReviewPage({ id }: { id?: string }) {
  const i = courseLectures.findIndex((l) => l.id === id);
  if (i < 0) return <p>No such lecture. <a href="#">Back to the start page</a></p>;
  const l = courseLectures[i];
  const [prev, next] = [courseLectures[i - 1], courseLectures[i + 1]];
  return (
    <article className="review">
      <div className="eyebrow">Lecture {l.number} · review sheet</div>
      <h1>{l.title}</h1>
      <p className="summary">The formulas and the facts to know. Open a lesson only where something here doesn't make sense.</p>
      {l.sections.map((s) => (
        <section key={s.id}>
          <h3 className="lesson-h">
            {s.title}
            <a className="full-lesson" href={`#/${l.id}/${s.id}`}>Full lesson →</a>
          </h3>
          <p>{s.summary}</p>
          {essentials(s.body())}
        </section>
      ))}
      <div className="lesson-footer">
        <p><a className="button" href={`#/quiz/${l.id}`}>Test yourself on Lecture {l.number}</a></p>
        <div className="pager">
          {prev && <a href={`#/review/${prev.id}`}>← Lecture {prev.number}: {prev.title}</a>}
          {next && <a className="next" href={`#/review/${next.id}`}>Lecture {next.number}: {next.title} →</a>}
        </div>
      </div>
    </article>
  );
}

export function Home({ done }: { done: Set<string> }) {
  const results = useResults();
  return (
    <article>
      <h1>COMP 432</h1>
      <p className="summary">
        Final exam: <strong>Friday 18 December, 19:00–21:00</strong>. All lectures, labs and assignments. No calculator.{" "}
        <a href="#/l11/final">Details</a>
      </p>
      <ol className="plan">
        <li>
          <a className="button" href="#/exam">Take a mock exam</a>
          <span>It shows which lectures cost you points.</span>
        </li>
        <li>
          <b>Read the review sheets for those lectures</b>
          <span>One short page each, in the table below.</span>
        </li>
        <li>
          <b>Open a full lesson only where you're stuck</b>
          <span>Then take that lecture's quiz.</span>
        </li>
      </ol>
      <div className="table-wrap">
        <table className="data lectures">
          <thead>
            <tr><th>Lecture</th><th>Review sheet</th><th>Full lessons read</th><th>Quiz correct</th></tr>
          </thead>
          <tbody>
            {courseLectures.map((l) => {
              const qs = allQuestions.filter((q) => q.lecture === l.id);
              return (
                <tr key={l.id}>
                  <td>{l.number}. {l.title}</td>
                  <td><a href={`#/review/${l.id}`}>Review</a></td>
                  <td><a href={`#/${l.id}/${l.sections[0].id}`}>{l.sections.filter((s) => done.has(`${l.id}/${s.id}`)).length} of {l.sections.length}</a></td>
                  <td><a href={`#/quiz/${l.id}`}>{qs.filter((q) => results[q.id]).length} of {qs.length}</a></td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <h3 className="lesson-h">Also here</h3>
      <ul>
        <li><a href="#/practice/midterm-review">Midterm review</a>: the question types that cost the most points, solved step by step</li>
        <li><a href="#/practice/how-to-reason">Practice</a>: "what happens if" and "why" questions</li>
        <li><a href="#/labs/python">Labs</a>: how to read the lab code</li>
        <li><a href="#/start/notation">Notation</a> and <a href="#/glossary">glossary</a>: when a symbol or a word is in the way</li>
      </ul>
    </article>
  );
}
