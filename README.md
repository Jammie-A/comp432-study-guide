# COMP 432 Study Guide

An interactive study guide for COMP 432, lectures 1–11 and labs 1–8. Each section has a plain-language explanation, every formula's symbols explained (plus the formula in plain words), step-by-step worked examples and derivations, interactive visuals, and runnable Python (NumPy and scikit-learn, via Pyodide in the browser).

It assumes no background in the jargon. A "Start here" chapter decodes the notation and the basic vocabulary; every section lists the terms it uses at the top (click one for its definition); and `#/glossary` has all of them, searchable.

The Labs track teaches the lab code itself. Each page has a table of every function its code uses (what it does, shapes, an example with its result), line-by-line walkthroughs that show the values each line produces, and predict-the-output drills. It starts with the Python you need to read the lab code.

For the exams:

- **Check yourself** questions at the end of every section (464 in total on the local build), mixed together on the Quiz page (`#/quiz`).
- **Practice: think it through** (`#/practice/...`): deep-understanding training: what happens if you change a knob, predicting PyTorch results, diagnosing why a result is what it is, short math without a calculator, and topics from beyond the slides (tagged "Beyond the slides"). All PyTorch answers were checked by running the code.
- **Midterm review** (`#/practice/midterm-review`): every midterm question type that cost the most points, solved step by step.
- **Mock exam** (`#/exam`) in the midterm's format: five options per question, −¼ for a wrong answer, 0 for a blank, a timer, two bonus questions, and a review with explanations. Modes: the full exam over lectures 1–11, lectures 6–11 only, a quick mix, the original mock midterm (lectures 1–5), the handouts' own example and exam-practice questions, and a deep-understanding mode that draws 20 questions from the practice chapter.
- Formula boxes are tagged **On the midterm's sheet** or **Not on the midterm's sheet**, following the Lecture 5 handout's description of the booklet. The final's sheet is announced for Moodle.

## Run

```bash
npm install
npm run dev
```

Then open the URL it prints (usually http://localhost:5173). The first time you run a Python cell, Python is downloaded from the jsDelivr CDN, so you need to be online. Cells that use scikit-learn take a little longer the first time. PyTorch can't run in the browser, so PyTorch code is shown read-only.

Your progress (the "I understand this section" checkboxes, quiz scores and mock-exam attempts) is stored in the browser for that exact address. Opening the app in a different browser or on a different port starts from zero.

## Shared version (GitHub Pages)

Every push to `main` builds the site and publishes it to https://jammie-a.github.io/comp432-study-guide/ (see `.github/workflows/deploy.yml`).

Material close to graded lab-assignment solutions lives in `src/private/`, which is git-ignored. Local builds include it automatically (via `src/private.tsx`); the shared site is built without it and shows a short note in its place. Never commit that folder.

## Layout

- `src/lessons/basics.tsx`: the "Start here" chapter (notation, vocabulary)
- `src/lessons/l1.tsx` … `l11.tsx`: lesson content, one file per lecture (`handout.pdf` is Lecture 4, `handout5.pdf` Lecture 5, `handout-2.pdf` Lecture 6, `handout-2diff.pdf` Lecture 7, `handout-2svm.pdf` (= `handout-3.pdf`) Lecture 8, `handout-2-o.pdf` Lecture 9, `handout-5.pdf` Lecture 10, `handout-9.pdf` Lecture 11)
- `src/glossary.ts`: the glossary terms; `src/components/terms.tsx` shows them (the per-page strip and the glossary page). Add a term there and every page that uses it lists it automatically.
- `src/lessons/labs.tsx`: the Labs track for labs 1–5 (Python basics, NumPy, finite differences, from-scratch models and scikit-learn, PyTorch tensors and autograd, training an MLP, convolutions in code, debugging); `src/lessons/labs-6to8.tsx` adds labs 6–8 (hyperparameter search, vanishing gradients measured, GPUs, RNN code, SVM code)
- `src/widgets/`: interactive visuals for each lecture
- `src/components/`: math rendering, step-by-step reveal, line-by-line code walkthroughs (`CodeWalk`), function tables (`FnRef`), Python cells, charts
- `src/lessons/practice.tsx`, `src/lessons/practice-2.tsx` and `src/quiz/practice.ts`: the practice chapter (including the midterm review) and its questions (five options each, so the mock exam can use them)
- `src/quiz/questions.ts` and `src/quiz/questions-6to8.ts`: section quiz questions (multiple choice or numeric; `$...$` is math, `{{...}}` is inline code)
- `src/exam/questions.ts` and `src/exam/questions-6to8.ts`: the mock-exam pool (five options each, with points); `src/exam/figures.tsx` draws its figures
- `content-outline.md`: what each slide and lab covers, with page numbers

To add a lecture:

1. Write `src/lessons/lN.tsx` following the same pattern and register it in `src/lessons/index.ts`.
2. Add its interactive visuals in `src/widgets/lN.tsx`, if any.
3. Add its questions to `src/quiz/questions.ts` (or `questions-6to8.ts`) under keys like `"lN/<section-id>"`, exam-style ones to `src/exam/questions-6to8.ts`, and its share of the full mock exam to `PLANS` in `src/exam/MockExam.tsx`.
4. Add its slide summary to `content-outline.md`.
