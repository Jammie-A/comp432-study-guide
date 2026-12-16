import { Callout, Remember, FromLab, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { LossCompareWidget, MarginWidget } from "../widgets/l7";
import { MarginDiagram } from "../components/diagrams";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture7: Lecture = {
  id: "l7",
  number: 7,
  title: "Support vector machines",
  sections: [
    {
      id: "max-margin",
      title: "Max-margin classifiers: the idea",
      summary: "Many lines separate two classes; the SVM picks the one that stays farthest from both, and only the nearest points (support vectors) decide it.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Deep learning shines on huge, unstructured data (images, speech, text). Many real problems are different: a few thousand
            rows of <strong>tabular data</strong> with meaningful, hand-made features (age, balance, country). There, classical methods
            often beat neural networks. The <strong>support vector machine</strong> (SVM, Vapnik & Chervonenkis, 1960s–70s) was the
            dominant method before deep learning and is still a strong baseline. Today it is back to the linear models of Lecture 3, seen
            geometrically.
          </p>
          <H>Which separating line is best?</H>
          <p>
            When two classes are <strong>linearly separable</strong>, infinitely many lines separate them perfectly, all with zero
            training error. A line very close to one class will misclassify a new flower of that class that lands a little off. The line
            "between" the classes is more likely to <strong>generalize</strong>.
          </p>
          <p>
            To make "between the classes" precise, measure the distance from the line to every training point and keep the smallest
            one. That smallest distance is the line's <strong>margin</strong>: the width of the empty strip on each side of the line
            before you hit a training point. On the slide's iris picture, a hand-drawn line has a margin of 0.54 cm, a line squeezed
            against the versicolors has only 0.17 cm, and the best line has 0.65 cm.
          </p>
          <p>
            The <strong>maximum-margin classifier</strong> is the separating line with the largest margin. Picture building the widest
            possible road between two villages without knocking down a house: the centre line of that road sits exactly halfway between
            the closest houses on each side. Those closest houses are the <strong>support vectors</strong>. They alone decide where the
            road goes. You could remove every other house and the widest road would stay the same, because nothing else touches it.
          </p>
          <H>Notation: two changes from Lecture 3</H>
          <Formula
            plain="The same linear score as logistic regression, but the class is just its sign. Labels are −1 and +1, and the bias stays separate from the weights."
            tex={t`z(\mathbf x) = \mathbf w^\top\mathbf x + b,\qquad \hat y = \begin{cases}+1 & z(\mathbf x)\ge 0\\ -1 & z(\mathbf x) < 0\end{cases}`}
            symbols={[
              [t`y_n\in\{-1,+1\}`, "labels are ±1, not {0, 1}: this makes the margin formula a single product y_n z(x_n)"],
              [t`\mathbf w\in\mathbb R^D,\ b`, "weights and bias kept apart (no x̃ with an appended 1), because b must not be penalized"],
              [t`z(\mathbf x)`, "the decision function: positive on one side of the boundary, negative on the other, 0 on it"],
            ]}
          />
          <Steps
            title="By hand: w = (3, 4), b = −10, flower x = (4.0, 1.3)"
            steps={[
              { title: "Score", body: <MB>{t`z(\mathbf x) = 3\cdot 4.0 + 4\cdot 1.3 - 10 = 12 + 5.2 - 10 = 7.2`}</MB> },
              { title: "Class", body: <p><M>{t`7.2 \ge 0`}</M>, so <M>{t`\hat y = +1`}</M>: versicolor ✓.</p> },
            ]}
          />
          <H>Spot the difference from logistic regression</H>
          <Table
            head={["", "Logistic regression", "SVM"]}
            rows={[
              ["score", <M>{t`z = \mathbf w^\top\mathbf x + b`}</M>, <M>{t`z = \mathbf w^\top\mathbf x + b`}</M>],
              ["output", <>a probability <M>{t`\sigma(z)`}</M>, class 1 if &gt; 0.5</>, <>only <M>{t`\operatorname{sign}(z)`}</M>: no sigmoid, no probability</>],
              ["labels", "{0, 1}", "{−1, +1}"],
              ["trained on", "binary cross-entropy (maximum likelihood), by gradient descent", "the margin, by constrained optimization"],
            ]}
          />
          <Think q="Logistic regression needs the sigmoid. Why doesn't the SVM?">
            Logistic regression minimizes the binary cross-entropy, which is defined on probabilities, so it must turn z into one. The
            SVM's training objective is built from distances to the boundary, which only need z itself.
          </Think>
          <Think q="You delete every training point except the support vectors and retrain the SVM. What changes?">
            Nothing: the boundary is determined by the support vectors alone. (Logistic regression, in contrast, depends on every training
            point.)
          </Think>
          <Remember
            items={[
              "Many lines separate separable classes; the SVM takes the one with the largest margin (distance to the nearest point).",
              "Only the nearest points, the support vectors, decide where the line goes.",
              "Same score as logistic regression, z = wᵀx + b, but labels are ±1, the output is sign(z), and there is no probability.",
            ]}
          />
          <Slides lecture={7} pages="7–19" />
        </>
      ),
    },
    {
      id: "geometry",
      title: "Geometry: the normal vector, the distance, the margin",
      summary: "w is perpendicular to the boundary, a point's signed distance is z(x)/‖w‖, and the margin is the smallest y_n·r_n.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            "Maximize the distance to the nearest point" is only an idea until we can compute a distance. This section builds the
            three pieces we need: which way the boundary faces (w), how far a point is from it (r), and how to turn all those distances
            into one number per boundary (the margin). Every formula in the rest of the lecture is built from these three.
          </p>
          <H>w is perpendicular to the boundary</H>
          <Steps
            title="Why: take two points on the boundary"
            steps={[
              { title: "Both have z = 0", body: <MB>{t`\mathbf w^\top\mathbf x_a + b = 0\quad\text{and}\quad\mathbf w^\top\mathbf x_b + b = 0`}</MB> },
              { title: "Subtract", body: <MB>{t`\mathbf w^\top(\mathbf x_a - \mathbf x_b) = 0`}</MB> },
              { title: "Read it", body: <p><M>{t`\mathbf x_a - \mathbf x_b`}</M> points along the boundary. A zero dot product means perpendicular. So <M>{t`\mathbf w`}</M> is the boundary's normal vector, and it points to the side where z &gt; 0.</p> },
              { title: "Check with numbers", body: <><p><M>{t`\mathbf w = (3,4)`}</M>, <M>{t`b = -10`}</M>, <M>{t`\mathbf x_a = (1.2, 1.6)`}</M>, <M>{t`\mathbf x_b = (2, 1)`}</M> (both give z = 0):</p><MB>{t`(3,4)\cdot(-0.8,\ 0.6) = -2.4 + 2.4 = 0\ \checkmark`}</MB></> },
            ]}
          />
          <H>Norms, quickly</H>
          <Table
            head={["Norm", "Definition", "w = (3, 4)"]}
            rows={[
              [<>L2 (length), written <M>{t`\|\mathbf w\|`}</M></>, <M>{t`\sqrt{\mathbf w^\top\mathbf w} = \sqrt{\textstyle\sum_d w_d^2}`}</M>, <M>{t`\sqrt{9+16} = 5`}</M>],
              ["L1", <M>{t`\sum_d |w_d|`}</M>, "3 + 4 = 7"],
              ["squared L2", <M>{t`\mathbf w^\top\mathbf w`}</M>, "25"],
            ]}
          />
          <H>The signed distance to the boundary</H>
          <Formula
            plain="Divide the score by the length of w: that is how far the point is from the boundary, in the units of x, with a plus sign on the side w points to."
            tex={t`r = \frac{\mathbf w^\top\mathbf x + b}{\|\mathbf w\|} = \frac{z(\mathbf x)}{\|\mathbf w\|}`}
            symbols={[
              [t`r`, "signed distance: positive on the side w points to (z > 0), negative on the other"],
              [t`\|\mathbf w\|`, "the L2 length of w"],
            ]}
          />
          <Steps
            title="Where r comes from"
            steps={[
              { title: "Decompose x", body: <><p>Walk from <M>{t`\mathbf x_\perp`}</M>, the point of the boundary closest to <M>{t`\mathbf x`}</M>, a distance r along the unit normal <M>{t`\mathbf w/\|\mathbf w\|`}</M>:</p><MB>{t`\mathbf x = \mathbf x_\perp + r\,\frac{\mathbf w}{\|\mathbf w\|}\quad\Rightarrow\quad\mathbf x_\perp = \mathbf x - r\,\frac{\mathbf w}{\|\mathbf w\|}`}</MB></> },
              { title: "x⊥ is on the boundary", body: <MB>{t`\mathbf w^\top\!\left(\mathbf x - r\frac{\mathbf w}{\|\mathbf w\|}\right) + b = 0`}</MB> },
              { title: "Expand", body: <MB>{t`\mathbf w^\top\mathbf x + b - r\,\frac{\mathbf w^\top\mathbf w}{\|\mathbf w\|} = 0`}</MB> },
              { title: "Use w⊤w = ‖w‖² and solve", body: <MB>{t`\mathbf w^\top\mathbf x + b - r\|\mathbf w\| = 0\quad\Rightarrow\quad r = \frac{\mathbf w^\top\mathbf x + b}{\|\mathbf w\|}`}</MB> },
              { title: "Numbers (‖w‖ = 5)", body: <MB>{t`\text{versicolor }(4.0, 1.3):\ r = \tfrac{7.2}{5} = 1.44\qquad\text{setosa }(1.4, 0.2):\ r = \tfrac{4.2 + 0.8 - 10}{5} = -1`}</MB> },
            ]}
          />
          <H>Measuring the margin: use the labels</H>
          <p>
            The margin should be "the distance to the nearest point". The slides take five flowers and try three ways of turning their
            signed distances into one number. Look at the last column first: multiplying the distance by the label makes it positive
            for every point on its correct side, whichever class it is.
          </p>
          <p className="muted">
            Each r comes from the formula above. For x₂ = (1.9, 0.4): <M>{t`r = (3\cdot1.9 + 4\cdot0.4 - 10)/5 = -2.7/5 = -0.54`}</M>.
          </p>
          <Table
            head={["flower", <M>{t`y_n`}</M>, <M>{t`r_n`}</M>, <M>{t`|r_n|`}</M>, <M>{t`y_nr_n`}</M>]}
            rows={[
              ["x₁ (setosa)", "−1", "−1.00", "1.00", "+1.00"],
              ["x₂ (setosa)", "−1", "−0.54", "0.54", "+0.54"],
              ["x₃ (versicolor)", "+1", "+0.68", "0.68", "+0.68"],
              ["x₄ (versicolor)", "+1", "+1.44", "1.44", "+1.44"],
              ["x₅ (versicolor, wrong side)", "+1", "−0.30", "0.30", "−0.30"],
            ]}
          />
          <p>
            <strong>Attempt 1, the smallest r.</strong> <M>{t`\min_n r_n = -1.00`}</M>, from x₁. But setosas live on the negative side,
            so the <em>farthest</em> setosa has the most negative r. This picks the wrong point entirely.
          </p>
          <p>
            <strong>Attempt 2, the smallest |r|.</strong> On x₁–x₄ this gives 0.54 (x₂, the nearest point), which is right. Add x₅, a
            versicolor on the setosa side: |r₅| = 0.30, and the "margin" is a positive 0.30 as if nothing were wrong. The absolute
            value throws away which side a point is on, so it can't see mistakes.
          </p>
          <p>
            <strong>Attempt 3, the smallest y·r.</strong> On x₁–x₄ it gives 0.54 again. With x₅ it gives −0.30: negative, because x₅ is
            on the wrong side. <M>{t`y_nr_n`}</M> is positive exactly when <M>{t`\mathbf x_n`}</M> is on its correct side, and then it
            equals the distance. So one misclassified point is enough to make the margin negative, which is what we want.
          </p>
          <Formula
            plain="The margin of a boundary is the smallest label-times-distance over the training set: positive only if every point is correctly classified, and then equal to the distance of the nearest one."
            tex={t`\text{margin}(\mathbf w, b) = \min_{n}\ y_n r_n = \min_n\ \frac{y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|}`}
            symbols={[
              [t`y_n r_n > 0`, "x_n on its correct side, at distance y_n r_n"],
              [t`y_n r_n < 0`, "x_n misclassified"],
            ]}
          />
          <MarginWidget />
          <Callout kind="exam">
            Label-times-score <M>{t`y_n z(\mathbf x_n)`}</M> appears everywhere in this lecture and the next: in the margin, in the
            constraints, in the slack, in the hinge loss. Read it as "how confidently correct is the model on this point".
          </Callout>
          <Think q="Doubling w and b: what happens to z(x), to r, and to the boundary?">
            z doubles, but ‖w‖ doubles too, so r is unchanged; the boundary 2(w⊤x + b) = 0 is the same line. This scale invariance is the
            key to the next section.
          </Think>
          <Remember
            items={[
              "w is perpendicular to the boundary and points to the z > 0 side.",
              "Signed distance of a point: r = z(x)/‖w‖.",
              "y_n·r_n is positive exactly when x_n is correctly classified; the margin is the smallest y_n·r_n.",
            ]}
          />
          <Slides lecture={7} pages="20–28" />
        </>
      ),
    },
    {
      id: "hard-margin",
      title: "The hard-margin problem",
      summary: "Maximize the margin; fix the scale so the nearest points have y·z = 1; then maximizing 1/‖w‖ is minimizing ½‖w‖² subject to y_n z(x_n) ≥ 1: a convex quadratic program.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            We now have a number for every line, its margin, and we want the line with the biggest one. This section turns that wish
            into a problem a computer can solve reliably. The end result, "minimize ½‖w‖² subject to y·z ≥ 1", is the formula people
            mean when they say "the SVM". It looks unrelated to the margin at first, so follow the three steps that lead to it.
          </p>
          <H>The objective, as stated</H>
          <MB>{t`\mathbf w^\star, b^\star = \arg\max_{\mathbf w, b}\ \underbrace{\min_n\ \frac{y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|}}_{\text{margin}}`}</MB>
          <p>
            Read it from the inside out. For a given line (w, b), the inner <M>{t`\min_n`}</M> finds the worst point, the one nearest
            the line (or the most wrong). The outer <M>{t`\arg\max_{\mathbf w, b}`}</M> then moves the line to make that worst point
            as good as possible. On iris, the slides' hand-drawn line scores 0.54 cm and the best line 0.65 cm.
          </p>
          <H>Why not gradient descent on −margin?</H>
          <p>
            Gradient descent was our default tool for every model so far. Here it runs into three problems at once:
          </p>
          <p>
            <strong>The problem isn't convex.</strong> Minimizing −margin over (w, b) is not a single bowl like the MSE of Lecture 3.
            Without that bowl shape there is no guarantee that gradient descent ends at the best line.
          </p>
          <p>
            <strong>The optimum sits on a kink.</strong> The inner min switches from one point to another as the line moves. Where two
            points are equally near, the margin has a sharp ridge, like the top of a roof, and there is no gradient on the ridge. The
            best line sits on such a ridge: it is exactly where the nearest setosa and the nearest versicolor are equally far away,
            since moving the line toward either one would shrink the margin.
          </p>
          <p>
            <strong>Gradient descent can't land on a ridge.</strong> With a fixed learning rate it steps over the top, then back, and
            keeps hopping from one side to the other forever. A learning rate that shrinks over time would help, but it adds more
            hyperparameters to tune.
          </p>
          <p>
            The way out is to rewrite the problem as a different one with the same answer: a convex problem with constraints. Three
            steps get us there.
          </p>
          <H>Step 1: the problem is scale-invariant</H>
          <MB>{t`\frac{y_n(\alpha\mathbf w^\top\mathbf x_n + \alpha b)}{\|\alpha\mathbf w\|} = \frac{\alpha}{\alpha}\cdot\frac{y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|} = y_nr_n\qquad(\alpha > 0)`}</MB>
          <p>
            Multiplying w and b by any positive α gives the same line and the same margin. Example: (3, 4, −10) and (0.3, 0.4, −1) are
            the same line, and the flower (4.0, 1.3) has r = 7.2/5 = 0.72/0.5 = 1.44 for both. So we may pick the scale that is most
            convenient.
          </p>
          <p>
            In plain words: a line has infinitely many descriptions (w, b), just as a length can be written in metres or in
            centimetres. The scale says nothing about where the line is, so we are free to fix it once, in whatever way makes the
            algebra easiest.
          </p>
          <H>Step 2: choose the scale so the nearest points have y·z = 1</H>
          <MB>{t`\min_n\ y_n(\mathbf w^\top\mathbf x_n + b) = 1\quad\Rightarrow\quad\text{margin} = \frac{\min_n y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|} = \frac{1}{\|\mathbf w\|}`}</MB>
          <p>
            The convenient choice: scale (w, b) so that the nearest point gets a score of exactly <M>{t`y_nz(\mathbf x_n) = 1`}</M>.
            Then the numerator of the margin is 1 and the margin is simply <M>{t`1/\|\mathbf w\|`}</M>. The hard "min over all points"
            has disappeared from the objective. It reappears as a simple rule that every point must obey,{" "}
            <M>{t`y_nz(\mathbf x_n)\ge 1`}</M>, because no point may be nearer than the nearest one.
          </p>
          <p>
            The points with exactly <M>{t`y_nz(\mathbf x_n) = 1`}</M> are the support vectors. They lie on the two{" "}
            <strong>margin lines</strong> <M>{t`z = +1`}</M> and <M>{t`z = -1`}</M>, the dashed lines in the figures, one on each side
            of the solid boundary <M>{t`z = 0`}</M>. Iris: <M>{t`\|\mathbf w\| = 1.53`}</M>, margin <M>{t`1/1.53\approx0.65`}</M> cm.
          </p>
          <MarginDiagram />
          <H>Step 3: max of 1/‖w‖ = min of ½‖w‖²</H>
          <p>
            Making <M>{t`1/\|\mathbf w\|`}</M> as large as possible is the same as making <M>{t`\|\mathbf w\|`}</M> as small as
            possible: <M>{t`\|\mathbf w\| = 2`}</M> gives a margin of 1/2, <M>{t`\|\mathbf w\| = 1`}</M> a margin of 1. Squaring
            doesn't change which w is smallest (lengths are never negative), and it removes the square root, so
            the objective becomes a simple quadratic. The ½ is there only so the derivative comes out as w instead of 2w. (It's the
            same kind of trick as "maximum likelihood = minimum negative log-likelihood" in Lecture 3.)
          </p>
          <Formula
            title="Hard-margin linear SVM"
            plain="Among all lines that put every training point on its correct side with y·z at least 1, take the one with the smallest ‖w‖, which is the one with the largest margin 1/‖w‖."
            tex={t`\mathbf w^\star, b^\star = \arg\min_{\mathbf w, b}\ \frac12\|\mathbf w\|^2\quad\text{s.t.}\quad y_n(\mathbf w^\top\mathbf x_n + b)\ge 1,\quad n = 1,\dots,N`}
            symbols={[
              [t`\tfrac12\|\mathbf w\|^2`, "simple model: small weights = wide margin. It's the L2 penalty of Lecture 4: L2 regularization widens the margin."],
              [t`y_n(\mathbf w^\top\mathbf x_n + b)\ge 1`, "explains the data: every point correctly classified, at least on its margin line. One constraint per training point."],
              [t`\text{s.t.}`, "\"subject to\": only parameters satisfying all constraints are allowed (feasible)"],
            ]}
          />
          <H>Worked example in 1-D</H>
          <Steps
            title="Two points: x = 2 with y = −1, x = 8 with y = +1, model z = wx + b"
            steps={[
              { title: "Constraints", body: <MB>{t`-(2w + b)\ge 1\quad\text{and}\quad 8w + b\ge 1`}</MB> },
              { title: "Objective", body: <p>Minimize <M>{t`\tfrac12 w^2`}</M>: the flattest line that still reaches −1 at x = 2 and +1 at x = 8.</p> },
              { title: "How small can w be?", body: <><p>Add the two constraints. b cancels:</p><MB>{t`(-2w - b) + (8w + b)\ge 1 + 1\ \Rightarrow\ 6w\ge2\ \Rightarrow\ w\ge\tfrac13`}</MB><p>The smallest allowed value is <M>{t`w^\star = \tfrac13`}</M>.</p></> },
              { title: "Find b", body: <><p>The sum can only be exactly 2 if each constraint is exactly 1. So both hold with equality, and both points are support vectors:</p><MB>{t`2w + b = -1\ \Rightarrow\ b^\star = -1 - \tfrac23 = -\tfrac53`}</MB></> },
              { title: "Boundary and margin", body: <><p>Set <M>{t`\tfrac13x - \tfrac53 = 0`}</M> and solve for x:</p><MB>{t`x = \frac{5/3}{1/3} = 5\ \text{(halfway)},\qquad\text{margin} = \frac{1}{|w|} = 3`}</MB></> },
              { title: "Check", body: <p>z(2) = 2/3 − 5/3 = −1 and z(8) = 8/3 − 5/3 = 1: both on their margin lines. A steeper w would also be feasible but has a larger <M>{t`\tfrac12w^2`}</M>. scikit-learn's <code>SVC(kernel="linear")</code> returns w = 0.333, b = −1.667.</p> },
            ]}
          />
          <H>It's a quadratic program</H>
          <p>
            The objective is quadratic in the unknowns and every constraint is linear in them: a <strong>convex quadratic program</strong>{" "}
            (QP) with a single global minimum, solved efficiently by QP packages such as CVXOPT. Standard form, with{" "}
            <M>{t`\mathbf u = (\mathbf w, b)`}</M>:
          </p>
          <MB>{t`\min_{\mathbf u}\ \tfrac12\mathbf u^\top\mathbf P\mathbf u + \mathbf q^\top\mathbf u\quad\text{s.t.}\quad\mathbf G\mathbf u\le\mathbf h`}</MB>
          <FromLab to="labs/svm-code" label="SVMs in code">
            The SVM tutorial builds P (the identity with its last diagonal entry 0, so b isn't penalized), q = 0, G (row n is{" "}
            <M>{t`-y_n\tilde{\mathbf x}_n^\top`}</M>) and h = −1, and hands them to CVXOPT.
          </FromLab>
          <Think q="Why does P have a 0 in the corner for b?">
            The objective is ½‖w‖², which doesn't contain b. Penalizing b would pull the boundary toward the origin for no reason.
          </Think>
          <Think q="One versicolor lies among the setosas. What does the hard-margin QP do?">
            No line satisfies every <M>{t`y_nz(\mathbf x_n)\ge 1`}</M>: the problem is <strong>infeasible</strong> and the solver reports
            failure (in the tutorial, CVXOPT stops without a solution and the code raises a ValueError). The soft margin fixes this.
          </Think>
          <Remember
            items={[
              "Scaling (w, b) changes nothing, so fix the scale with y·z = 1 for the nearest points; then the margin is 1/‖w‖.",
              "Hard-margin SVM: minimize ½‖w‖² subject to y_n(wᵀx_n + b) ≥ 1 for every n.",
              "It is a convex quadratic program; with overlapping classes it has no solution (infeasible).",
            ]}
          />
          <Slides lecture={7} pages="30–38" />
        </>
      ),
    },
    {
      id: "lagrange-kkt",
      title: "Lagrange multipliers and KKT, step by step",
      summary: "Turn a constrained problem into an unconstrained one with one multiplier per constraint; for inequalities, four KKT conditions, and complementary slackness says each constraint is either active or its multiplier is 0.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Constrained optimization is the math behind the SVM, and it was the hardest part of the lecture for most students. The exam
            practice includes a Lagrange problem worth 5 points. Treat it as a <strong>recipe</strong> and practise it on paper.
          </p>
          <H>Equality constraints: Lagrange's recipe</H>
          <Formula
            plain="Add the constraint times a new unknown a to the objective. At the constrained optimum, all partial derivatives of this new function are zero."
            tex={t`\min_{\boldsymbol\theta} f(\boldsymbol\theta)\ \text{s.t.}\ g(\boldsymbol\theta) = 0\quad\rightsquigarrow\quad L(\boldsymbol\theta, a) = f(\boldsymbol\theta) + a\,g(\boldsymbol\theta)`}
            symbols={[
              [t`a`, "the Lagrange multiplier, one new unknown per constraint (often written λ, but λ is our L2 strength)"],
              [t`L`, "the Lagrangian"],
            ]}
          />
          <p>
            Why this works, in pictures: walk along the constraint line g = 0 and watch the contour lines of f. At most places the
            path crosses contours, so a step along it still changes f. At the best point the path only <em>touches</em> a contour.
            There, the gradient of f and the gradient of g point along the same direction, so{" "}
            <M>{t`\nabla f = -a\,\nabla g`}</M> for some number a. That equation is exactly <M>{t`\nabla_{\boldsymbol\theta}L = \mathbf 0`}</M>.
            The multiplier a says how many times longer one gradient is than the other.
          </p>
          <p>The recipe:</p>
          <ol className="tight">
            <li>Write the constraint as <M>{t`g(\boldsymbol\theta) = 0`}</M> and form <M>{t`L = f + a\,g`}</M>.</li>
            <li>Solve <M>{t`\nabla_{\boldsymbol\theta}L = \mathbf 0`}</M> and <M>{t`\partial L/\partial a = 0`}</M> (the latter just gives back <M>{t`g = 0`}</M>).</li>
            <li>Evaluate f at the solutions and take the best one.</li>
          </ol>
          <Steps
            title="Slide example: maximize f = 1 − θ₁² − θ₂² subject to θ₁ + θ₂ = 1"
            steps={[
              { title: "Lagrangian", body: <MB>{t`L = 1 - \theta_1^2 - \theta_2^2 + a(\theta_1 + \theta_2 - 1)`}</MB> },
              { title: "Gradient in θ", body: <MB>{t`\frac{\partial L}{\partial\theta_1} = -2\theta_1 + a = 0,\quad\frac{\partial L}{\partial\theta_2} = -2\theta_2 + a = 0\ \Rightarrow\ \theta_1 = \theta_2 = \tfrac a2`}</MB> },
              { title: "The constraint", body: <MB>{t`\theta_1 + \theta_2 = a = 1\ \Rightarrow\ \theta = (\tfrac12, \tfrac12)`}</MB> },
              { title: "Value", body: <p><M>{t`f(\tfrac12,\tfrac12) = 1 - \tfrac14 - \tfrac14 = \tfrac12`}</M>. Geometrically: where the line θ₁ + θ₂ = 1 just touches a contour of f.</p> },
            ]}
          />
          <Steps
            problem
            title="Exam practice (from Lecture 8, 5 points): minimize f = (θ₁ − 2)² + 3θ₂² subject to θ₁ + θ₂ = 6"
            steps={[
              { title: "Constraint as g = 0, and L", body: <MB>{t`g = \theta_1 + \theta_2 - 6,\qquad L = (\theta_1-2)^2 + 3\theta_2^2 + a(\theta_1 + \theta_2 - 6)`}</MB> },
              { title: "Stationarity", body: <MB>{t`\frac{\partial L}{\partial\theta_1} = 2(\theta_1 - 2) + a = 0,\qquad\frac{\partial L}{\partial\theta_2} = 6\theta_2 + a = 0`}</MB> },
              { title: "Eliminate a", body: <MB>{t`a = -6\theta_2\ \Rightarrow\ 2(\theta_1 - 2) = 6\theta_2\ \Rightarrow\ \theta_1 = 2 + 3\theta_2`}</MB> },
              { title: "Insert into the constraint", body: <MB>{t`2 + 3\theta_2 + \theta_2 = 6\ \Rightarrow\ \theta_2 = 1,\ \theta_1 = 5`}</MB> },
              { title: "Multiplier", body: <p><M>{t`a = -6\theta_2 = -6`}</M>, so <M>{t`|a| = 6`}</M>. Answers: θ* = (5, 1), option (D); |a| = 6, option (C). Check: f = 9 + 3 = 12, and e.g. (4, 2) gives 4 + 12 = 16, worse.</p> },
            ]}
          />
          <H>Inequality constraints</H>
          <p>
            SVM constraints are inequalities <M>{t`g(\boldsymbol\theta)\ge 0`}</M>, not equalities. The trick is to write the problem
            as a game between two players:
          </p>
          <MB>{t`\min_{\boldsymbol\theta} f(\boldsymbol\theta)\ \text{s.t.}\ g(\boldsymbol\theta)\ge0\quad\iff\quad\min_{\boldsymbol\theta}\ \max_{a\ge0}\ \underbrace{f(\boldsymbol\theta) - a\,g(\boldsymbol\theta)}_{L(\boldsymbol\theta, a)}`}</MB>
          <p>
            We choose θ and want L small. After we choose, an opponent picks <M>{t`a\ge0`}</M> to make L as large as possible. Look at
            what the opponent can do in each situation:
          </p>
          <p>
            <strong>If our θ breaks the constraint</strong> (g &lt; 0), the term <M>{t`-a\,g`}</M> is positive and grows with a. The
            opponent sends a to infinity and L becomes +∞. So we will never choose a θ that breaks the constraint: the game enforces
            it for us.
          </p>
          <p>
            <strong>If our θ satisfies the constraint with room to spare</strong> (g &gt; 0), the term <M>{t`-a\,g`}</M> is negative
            for any a &gt; 0, which would lower L. The opponent's best move is a = 0, and L = f(θ).
          </p>
          <p>
            <strong>If our θ sits exactly on the constraint</strong> (g = 0), the term is 0 whatever a is, and again L = f(θ).
          </p>
          <p>
            So among the allowed θ, the game's value is just f(θ), and the best move for us is the constrained minimum. And in both
            allowed cases <M>{t`a\cdot g = 0`}</M>: either a = 0 or g = 0. That observation is the KKT condition called complementary
            slackness.
          </p>
          <Formula
            title="The KKT (Karush–Kuhn–Tucker) conditions"
            plain="At the solution: the Lagrangian's gradient in θ is zero; each constraint is either exactly tight or its multiplier is zero; the constraint holds; the multiplier is not negative."
            tex={t`\begin{aligned}
&\nabla_{\boldsymbol\theta}L(\boldsymbol\theta, a) = \mathbf 0 && \text{stationarity}\\
&a\,g(\boldsymbol\theta) = 0 && \text{complementary slackness}\\
&g(\boldsymbol\theta)\ge 0 && \text{feasibility}\\
&a\ge 0 && \text{the max runs over } a\ge0
\end{aligned}`}
            symbols={[
              [t`a\,g = 0`, <>either <M>{t`g = 0`}</M> (the constraint is <strong>active</strong>, the optimum sits on it) or <M>{t`a = 0`}</M> (<strong>inactive</strong>: the constraint could be dropped)</>],
              [t`L = f - a\,g`, "note the minus sign for g ≥ 0 constraints"],
            ]}
          />
          <Steps
            title="KKT worked example: minimize f = 1 + θ₁² + θ₂² subject to θ₁ + θ₂ ≥ c"
            steps={[
              { title: "Write g ≥ 0 and L", body: <MB>{t`g = \theta_1 + \theta_2 - c,\qquad L = 1 + \theta_1^2 + \theta_2^2 - a(\theta_1 + \theta_2 - c)`}</MB> },
              { title: "Stationarity", body: <MB>{t`2\theta_1 - a = 0,\ 2\theta_2 - a = 0\ \Rightarrow\ \theta_1 = \theta_2 = \tfrac a2`}</MB> },
              { title: "Complementary slackness: two cases", body: <p>Either <M>{t`a = 0`}</M> or <M>{t`g = 0`}</M>.</p> },
              { title: "Case a = 0 (inactive)", body: <p>Then <M>{t`\theta = (0, 0)`}</M>, feasible only if <M>{t`0\ge c`}</M>. For c = −2: feasible, f* = 1. The unconstrained minimum already satisfies the constraint.</p> },
              { title: "Case g = 0 (active)", body: <><MB>{t`\tfrac a2 + \tfrac a2 = c\ \Rightarrow\ a = c,\quad\theta = (\tfrac c2, \tfrac c2)`}</MB><p>Valid only if <M>{t`a = c\ge0`}</M>. For c = 2: a = 2, θ* = (1, 1), f* = 3. The constraint pushes the optimum away from the origin onto the line.</p></> },
            ]}
          />
          <Callout kind="exam">
            The recipe for any KKT problem: (1) write every constraint as g ≥ 0 and L = f − Σ a g; (2) solve stationarity for θ in terms
            of a; (3) split into cases with complementary slackness (each a = 0 or g = 0); (4) throw away cases that violate g ≥ 0 or
            a ≥ 0; (5) evaluate f.
          </Callout>
          <Think q="In the KKT example with c = 0, which case applies?">
            Both: a = 0 gives θ = (0, 0), which has g = 0 too. The constraint is exactly tight but not needed (the multiplier is 0).
          </Think>
          <Remember
            items={[
              "Equality constraint: L = f + a·g, set every derivative to zero, then use the constraint.",
              "Inequality g ≥ 0: L = f − a·g with a ≥ 0 (note the minus sign).",
              "KKT: stationarity, complementary slackness (a·g = 0), feasibility (g ≥ 0), a ≥ 0.",
              "Recipe: write L, solve stationarity, split into cases (a = 0 or g = 0), throw away infeasible cases, compare f.",
            ]}
          />
          <Slides lecture={7} pages="40–45" />
        </>
      ),
    },
    {
      id: "svm-kkt",
      title: "What KKT says about the SVM: support vectors",
      summary: "One multiplier a_n ≥ 0 per training point; stationarity gives w = Σ a_n y_n x_n, and complementary slackness makes a_n > 0 only on the margin.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            We said at the start that only the support vectors decide the boundary. Here is the proof, and it comes straight out of the
            KKT recipe. The same two results, "w is a weighted sum of training points" and "only points on the margin get a weight",
            are what make the kernel trick of Lecture 8 possible.
          </p>
          <H>The SVM Lagrangian</H>
          <p>
            The hard-margin SVM has N inequality constraints, one per training point, written as{" "}
            <M>{t`g_n = y_n(\mathbf w^\top\mathbf x_n + b) - 1\ge0`}</M>. So there is one multiplier <M>{t`a_n\ge0`}</M> per point
            (iris: 100 flowers, 100 multipliers):
          </p>
          <MB>{t`L(\mathbf w, b, \mathbf a) = \frac12\|\mathbf w\|^2 - \sum_{n=1}^N a_n\left[y_n(\mathbf w^\top\mathbf x_n + b) - 1\right]`}</MB>
          <H>The KKT conditions, one by one</H>
          <Steps
            title="Apply the recipe to the SVM"
            steps={[
              {
                title: "Stationarity in w: the weights are built from training points",
                body: (
                  <>
                    <MB>{t`\nabla_{\mathbf w}L = \mathbf w - \sum_n a_ny_n\mathbf x_n = \mathbf 0\quad\Rightarrow\quad\mathbf w = \sum_n a_ny_n\mathbf x_n`}</MB>
                    <p>
                      The derivative of ½‖w‖² is w; the derivative of <M>{t`a_ny_n\mathbf w^\top\mathbf x_n`}</M> is{" "}
                      <M>{t`a_ny_n\mathbf x_n`}</M>. So w is a mix of the training points: each one is added with weight{" "}
                      <M>{t`a_n`}</M>, with a plus sign for class +1 and a minus sign for class −1.
                    </p>
                  </>
                ),
              },
              {
                title: "Stationarity in b: a rule for the multipliers",
                body: (
                  <>
                    <MB>{t`\frac{\partial L}{\partial b} = -\sum_n a_ny_n = 0\quad\Rightarrow\quad\sum_n a_ny_n = 0`}</MB>
                    <p>
                      This doesn't contain b, so it doesn't tell us b. It says the multipliers of the two classes add up to the same
                      total: the +1 side and the −1 side pull equally hard.
                    </p>
                  </>
                ),
              },
              {
                title: "Complementary slackness: who gets a non-zero multiplier",
                body: (
                  <>
                    <MB>{t`a_n\left[y_n(\mathbf w^\top\mathbf x_n + b) - 1\right] = 0\quad\text{for every } n`}</MB>
                    <p>
                      A product is zero only if one factor is zero. So for each point, <strong>either</strong>{" "}
                      <M>{t`a_n = 0`}</M> (it doesn't appear in w at all), <strong>or</strong> it sits exactly on its margin line,{" "}
                      <M>{t`y_nz(\mathbf x_n) = 1`}</M>. A point beyond its margin line has a positive bracket, so its multiplier must
                      be 0. The points with <M>{t`a_n > 0`}</M> are the support vectors.
                    </p>
                  </>
                ),
              },
              {
                title: "b from any support vector",
                body: (
                  <>
                    <p>
                      For a support vector, <M>{t`y_n(\mathbf w^\top\mathbf x_n + b) = 1`}</M>. Multiply both sides by{" "}
                      <M>{t`y_n`}</M> and use <M>{t`y_n^2 = 1`}</M>:
                    </p>
                    <MB>{t`\mathbf w^\top\mathbf x_n + b = y_n\quad\Rightarrow\quad b = y_n - \mathbf w^\top\mathbf x_n`}</MB>
                  </>
                ),
              },
              {
                title: "Feasibility",
                body: <p>Every point still has <M>{t`y_nz(\mathbf x_n)\ge 1`}</M>, and every <M>{t`a_n\ge0`}</M>.</p>,
              },
            ]}
          />
          <p>
            Put together: a point beyond its margin line has <M>{t`a_n = 0`}</M>, so it contributes nothing to w and isn't used for b.
            You could move it a little, or delete it, and the SVM would not change. A point on its margin line usually has{" "}
            <M>{t`a_n > 0`}</M>: it appears in w and can be used to compute b. ("Usually", because in rare degenerate cases a point
            lies exactly on the margin line with <M>{t`a_n = 0`}</M>.)
          </p>
          <p>
            Of these conditions only complementary slackness is non-linear. Once you know which points are support vectors, the rest
            is a system of linear equations. On iris there are just two support vectors, so we can solve it by hand.
          </p>
          <Steps
            title="The iris SVM from its two support vectors: (3.0, 1.1) with y = +1 and (1.9, 0.4) with y = −1"
            steps={[
              { title: "The multipliers are equal", body: <p><M>{t`\sum_na_ny_n = 0`}</M> says <M>{t`a_1 - a_2 = 0`}</M>. Call both of them a.</p> },
              { title: "w in terms of a", body: <MB>{t`\mathbf w = a\,(3.0,\ 1.1) - a\,(1.9,\ 0.4) = a\,(1.1,\ 0.7)`}</MB> },
              { title: "Both points sit on their margin lines", body: <><p>The first has <M>{t`\mathbf w^\top\mathbf x + b = 1`}</M>, the second <M>{t`\mathbf w^\top\mathbf x + b = -1`}</M>. Subtract the second from the first, and b cancels:</p><MB>{t`\mathbf w^\top(1.1,\ 0.7) = 2`}</MB></> },
              { title: "Solve for a", body: <MB>{t`a\,(1.1^2 + 0.7^2) = 1.70\,a = 2\ \Rightarrow\ a = \frac{2}{1.70}\approx1.176`}</MB> },
              { title: "w and b", body: <MB>{t`\mathbf w = 1.176\,(1.1,\ 0.7)\approx(1.294,\ 0.824),\qquad b = 1 - (1.294\cdot3.0 + 0.824\cdot1.1)\approx-3.788`}</MB> },
            ]}
          />
          <Steps
            problem
            title="Exam practice (2 + 1 points): two support vectors, x₁ = (2, 1) with y₁ = +1, a₁ = 0.4; x₂ = (0, 2) with y₂ = −1, a₂ = 0.4"
            steps={[
              { title: "w from stationarity", body: <MB>{t`\mathbf w = a_1y_1\mathbf x_1 + a_2y_2\mathbf x_2 = 0.4\,(2, 1) - 0.4\,(0, 2) = (0.8,\ 0.4) - (0,\ 0.8) = (0.8,\ -0.4)`}</MB> },
              { title: "Answer to part 1", body: <p>(C) (0.8, −0.4). Check the side condition: <M>{t`\sum a_ny_n = 0.4 - 0.4 = 0`}</M> ✓.</p> },
              { title: "b from a support vector", body: <MB>{t`b = y_1 - \mathbf w^\top\mathbf x_1 = 1 - (0.8\cdot2 - 0.4\cdot1) = 1 - 1.2 = -0.2`}</MB> },
              { title: "Check with the other one", body: <MB>{t`b = y_2 - \mathbf w^\top\mathbf x_2 = -1 - (0 - 0.8) = -0.2\ \checkmark`}</MB> },
              { title: "Answer to part 2", body: <p>(B) −0.2. Typical traps: forgetting the label sign (giving (0.8, 1.2)), or computing b = w⊤x − y.</p> },
            ]}
          />
          <PyCell
            title="Check the iris numbers with scikit-learn"
            code={py`
import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC

iris = load_iris()
keep = iris.target < 2                        # setosa and versicolor
X = iris.data[keep][:, 2:]                    # petal length, petal width
y = np.where(iris.target[keep] == 0, -1, 1)

svm = SVC(kernel="linear", C=1e6).fit(X, y)   # a huge C acts like a hard margin
print("w =", svm.coef_.round(3), " b =", svm.intercept_.round(3))
print("support vectors:", svm.support_vectors_)
print("a_n * y_n:", svm.dual_coef_.round(3))
print("margin 1/||w|| =", round(1 / np.linalg.norm(svm.coef_), 3))
`}
          />
          <p className="muted">
            Expected: w ≈ (1.294, 0.824), b ≈ −3.788, support vectors (1.9, 0.4) and (3.0, 1.1), a·y ≈ (−1.176, 1.176), margin 0.652.
          </p>
          <Think q="A training point has a_n = 0. You move it a little (staying beyond its margin line). Does the SVM change?">
            No. Its term <M>{t`a_ny_n\mathbf x_n`}</M> is zero in w, and it doesn't fix b. Only support vectors matter.
          </Think>
          <Remember
            items={[
              "w = Σ a_n y_n x_n: the weights are a mix of training points.",
              "Σ a_n y_n = 0: a condition on the multipliers (it doesn't give b).",
              "Complementary slackness: a_n > 0 only for points on their margin line, the support vectors.",
              "b = y_n − wᵀx_n from any support vector.",
            ]}
          />
          <Slides lecture={7} pages="47–49" />
        </>
      ),
    },
    {
      id: "soft-margin",
      title: "Soft margin, slack and the hinge loss",
      summary: "When the classes overlap, let points miss their margin by a slack ξ_n at price C; the slack is the hinge loss, and swapping it for the logistic loss gives logistic regression.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Real classes overlap. Versicolor and virginica do: no line separates them, so no (w, b) satisfies every{" "}
            <M>{t`y_nz(\mathbf x_n)\ge1`}</M>, and the hard-margin problem has no solution at all. A single mislabelled flower is
            enough to break it. The soft margin fixes this by letting some points break the rule, at a price. It is the SVM people
            actually use (scikit-learn's <code>SVC</code> is always soft-margin), and it turns out to be logistic regression with a
            different loss.
          </p>
          <H>Slack variables</H>
          <p>
            Give every point an allowance <M>{t`\xi_n\ge0`}</M> ("xi"), its <strong>slack</strong>: the amount by which it is allowed to
            fall short of its margin line. The constraint becomes <M>{t`y_nz(\mathbf x_n)\ge1-\xi_n`}</M>. A point that already
            satisfies the old rule needs no slack. A point inside the margin needs a little. A point on the wrong side needs more than
            1, because it has to go below <M>{t`y_nz = 0`}</M>.
          </p>
          <Formula
            plain="Each point gets an allowance ξ_n: how far it falls short of its margin line, measured in units of z. Zero if it is on or beyond its margin line."
            tex={t`\xi_n = \begin{cases}0 & y_nz(\mathbf x_n)\ge1\\ |y_n - z(\mathbf x_n)| = 1 - y_nz(\mathbf x_n) & \text{otherwise}\end{cases}`}
            symbols={[
              [t`\xi_n = 0`, "beyond or on its margin line: no violation"],
              [t`0 < \xi_n\le1`, "inside the margin, but on the correct side (e.g. y z = 0.55 → ξ = 0.45)"],
              [t`\xi_n > 1`, "misclassified (e.g. y z = −0.76 → ξ = 1.76)"],
            ]}
          />
          <p className="muted">
            Why <M>{t`|y_n - z| = 1 - y_nz`}</M> for a point that misses its margin: the label is ±1, so multiplying by it doesn't change
            an absolute value, and <M>{t`y_n^2 = 1`}</M>. Hence <M>{t`|y_n - z| = |y_n^2 - y_nz| = |1 - y_nz|`}</M>, and here{" "}
            <M>{t`y_nz < 1`}</M>, so the inside is already positive.
          </p>
          <Formula
            title="Soft-margin linear SVM"
            plain="Make the margin wide (small ‖w‖) while paying C for every unit of slack; each point may miss its margin by its slack."
            tex={t`\min_{\mathbf w, b, \boldsymbol\xi}\ \frac12\|\mathbf w\|^2 + C\sum_{n=1}^N\xi_n\quad\text{s.t.}\quad y_n(\mathbf w^\top\mathbf x_n + b)\ge 1 - \xi_n,\quad\xi_n\ge0`}
            symbols={[
              [t`C`, "hyperparameter: the price of one unit of violation"],
              [t`\sum_n\xi_n`, <>an upper bound on the number of training errors, since every error has <M>{t`\xi_n > 1`}</M> (iris, C = 1: 5 errors, Σξ ≈ 13.6)</>],
            ]}
          />
          <H>The role of C</H>
          <p>
            The objective has two wishes that pull against each other: a wide margin (small ‖w‖) and few, small violations (small
            Σξ). C sets the exchange rate between them.
          </p>
          <p>
            <strong>Large C</strong> makes every unit of slack expensive. The SVM bends over backwards to put points on their correct
            side, even if that means a narrow margin squeezed between a few awkward points. As C → ∞ no slack is affordable and we
            are back to the hard margin. The risk is <strong>overfitting</strong>: the boundary follows individual noisy points.
          </p>
          <p>
            <strong>Small C</strong> makes slack cheap. The SVM prefers a wide margin and accepts that many points fall inside it or on
            the wrong side. The risk is <strong>underfitting</strong>, though a wide margin often generalizes better than its training
            error suggests.
          </p>
          <p>
            With a soft margin, the support vectors are the points <strong>on</strong> their margin line <strong>or with slack ξ &gt; 0</strong>{" "}
            (inside the margin or misclassified). A wider margin has more points inside it, so smaller C means more support vectors.
            Measured on iris, versicolor vs virginica:
          </p>
          <Table
            head={["C", "Margin", "Support vectors (of 100)", "Training errors"]}
            rows={[
              ["10", "narrow", "15", "5"],
              ["1", "medium", "24", "5"],
              ["0.01", "wide", "94", "8"],
            ]}
          />
          <H>The slack is a loss: the hinge loss</H>
          <p>
            Slack costs C per unit, so the optimizer never hands out more than a point needs. A point needs{" "}
            <M>{t`1 - y_nz(\mathbf x_n)`}</M> to satisfy its constraint, and slack can't be negative, so at the optimum{" "}
            <M>{t`\xi_n = \max(0,\ 1 - y_nz(\mathbf x_n))`}</M>. Now ξ is no longer a free unknown, just a function of w and b.
            Substituting it removes all the constraints:
          </p>
          <Formula
            plain="An unconstrained objective: C times the hinge loss summed over the points, plus half the squared length of w. Gradient descent can minimize it."
            tex={t`\min_{\mathbf w, b}\ \frac12\|\mathbf w\|^2 + C\sum_n\max\!\left(0,\ 1 - y_nz(\mathbf x_n)\right)`}
            symbols={[
              [t`\max(0, 1 - yz)`, "hinge loss: 0 beyond the margin (no reward for overshooting), growing linearly as the point slides to the wrong side"],
            ]}
          />
          <H>Logistic regression in SVM notation</H>
          <Steps
            title="Binary cross-entropy with ±1 labels"
            steps={[
              { title: "BCE with labels {0, 1}, as a sum", body: <MB>{t`-\sum_n\left[y_n\ln\sigma(z_n) + (1-y_n)\ln(1-\sigma(z_n))\right]`}</MB> },
              { title: "Each point keeps one term", body: <><MB>{t`-\ln\sigma(z_n)\ \ (y_n = 1)\qquad -\ln(1 - \sigma(z_n)) = -\ln\sigma(-z_n)\ \ (y_n = 0)`}</MB><p>This uses <M>{t`1 - \sigma(z) = \sigma(-z)`}</M>. To see it, multiply top and bottom by <M>{t`e^{z}`}</M>: <M>{t`1 - \frac{1}{1+e^{-z}} = \frac{e^{-z}}{1 + e^{-z}} = \frac{1}{e^{z} + 1} = \sigma(-z)`}</M>.</p></> },
              { title: "Relabel 0 as −1: one formula", body: <><p>With labels ±1, both cases read <M>{t`-\ln\sigma(y_nz_n)`}</M>. And <M>{t`-\ln\frac{1}{1+e^{-u}} = \ln(1+e^{-u})`}</M>, so:</p><MB>{t`\text{BCE} = -\sum_n\ln\sigma(y_nz_n) = \sum_n\ln\!\left(1 + e^{-y_nz_n}\right)`}</MB></> },
              { title: "Add L2 and multiply by C = 1/λ", body: <><p>Start from <M>{t`\text{BCE} + \tfrac\lambda2\|\mathbf w\|^2`}</M> and divide by λ:</p><MB>{t`C\sum_n\ln(1 + e^{-y_nz_n}) + \tfrac12\|\mathbf w\|^2`}</MB><p>Multiplying by a positive constant changes no minimizer. Now the two models differ <strong>only in the per-point loss</strong>.</p></> },
            ]}
          />
          <LossCompareWidget />
          <p>
            Compare the two curves as a function of <M>{t`y\,z`}</M>, "how confidently correct" a point is. Far on the wrong side (yz
            very negative) both grow like a straight line, so both punish confident mistakes about equally. The difference is on the
            right. The hinge loss is <strong>exactly 0</strong> once yz ≥ 1: a point safely beyond its margin line costs nothing and
            has no influence on the solution. The logistic loss gets small but <strong>never reaches 0</strong>, so every point,
            however safe, keeps pulling on the boundary a little. That one difference explains the rest of the table.
          </p>
          <Table
            head={["", "Soft-margin linear SVM", "Logistic regression"]}
            rows={[
              ["loss", "hinge", "binary cross-entropy (logistic loss)"],
              ["training", "quadratic programming (or GD)", "gradient descent"],
              ["boundary set by", "the support vectors", "all training points"],
              ["principle", "maximum margin", "maximum likelihood"],
              ["output", "no probabilities", "probabilities"],
              ["C → ∞", "hard margin", "no regularization"],
              ["scikit-learn", <code>SVC(kernel="linear", C=…)</code>, <code>LogisticRegression(C=…)</code>],
            ]}
          />
          <p>
            On iris (versicolor vs virginica, C = 1) the two boundaries almost coincide, both with 95% training accuracy: SVM w ≈
            (−2.18, −2.25), b ≈ 14.4; logistic regression w ≈ (−2.78, −2.39), b ≈ 17.6.
          </p>
          <Callout kind="exam">
            Figure questions: on the plot of a soft-margin SVM, a point has slack ξ &gt; 0 exactly when it is <strong>not</strong> beyond
            its own dashed margin line: inside the margin band (either side of the solid line) or on the wrong side altogether. Points
            beyond their margin line, and points exactly on it, have ξ = 0.
          </Callout>
          <Think q="What happens to the soft-margin SVM as C → 0?">
            Violations become free, so the objective is just ½‖w‖²: w → 0, the margin 1/‖w‖ becomes huge, every point is inside it, and
            nearly every point is a support vector. The model underfits.
          </Think>
          <Think q="Two points have yz = 2 and yz = 5. Which contributes more to the hinge loss? To the logistic loss?">
            Hinge: both 0, beyond the margin. Logistic: ln(1 + e⁻²) = 0.127 vs ln(1 + e⁻⁵) = 0.007; small but never exactly zero, so every
            point keeps pulling on logistic regression.
          </Think>
          <Remember
            items={[
              "Slack ξ_n ≥ 0 lets a point fall short of its margin line; minimize ½‖w‖² + C Σ ξ_n.",
              "Large C: narrow margin, few violations, risk of overfitting. Small C: wide margin, many support vectors, risk of underfitting.",
              "At the optimum ξ_n = max(0, 1 − y_n z_n), the hinge loss, so the soft margin is unconstrained hinge loss + L2.",
              "Logistic regression is the same with the logistic loss, which never reaches 0, so every point keeps pulling.",
            ]}
          />
          <Slides lecture={7} pages="52–63" />
        </>
      ),
    },
  ],
};
