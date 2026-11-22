import { Callout, FromLab, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { LossCompareWidget, MarginWidget } from "../widgets/l7";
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
          <Table
            head={["Word", "Meaning"]}
            rows={[
              [<strong>margin</strong>, "the distance from the boundary to its nearest training point"],
              [<strong>maximum-margin classifier</strong>, "the separating hyperplane with the largest margin; it sits halfway between the classes"],
              [<strong>support vectors</strong>, "the training points nearest to the boundary. They hold it in place: drop every other point and the line stays the same"],
            ]}
          />
          <H>Notation: two changes from Lecture 3</H>
          <Formula
            sheet="no"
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
            sheet="no"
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
            The margin should be "the distance to the nearest point". Two naive attempts fail; the fix multiplies by the label.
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
          <Table
            head={["Attempt", "Result", "Problem"]}
            rows={[
              [<M>{t`\min_n r_n`}</M>, "−1.00 (x₁)", "class −1 has negative distances, so this picks the FARTHEST setosa"],
              [<M>{t`\min_n |r_n|`}</M>, "0.54 on x₁–x₄; 0.30 with x₅", "blind to errors: x₅ is on the wrong side but still gives a positive margin"],
              [<strong><M>{t`\min_n y_nr_n`}</M></strong>, "0.54 on x₁–x₄; −0.30 with x₅", <>correct: <M>{t`y_nr_n > 0`}</M> exactly when <M>{t`\mathbf x_n`}</M> is on its correct side, so any error makes the margin negative</>],
            ]}
          />
          <Formula
            sheet="no"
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
          <H>The objective, as stated</H>
          <MB>{t`\mathbf w^\star, b^\star = \arg\max_{\mathbf w, b}\ \underbrace{\min_n\ \frac{y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|}}_{\text{margin}}`}</MB>
          <p>
            A max-min problem: the inner min finds the nearest point, the outer max pushes it as far away as possible. On iris, the
            slides' hand line scores 0.54 cm and the best line 0.65 cm.
          </p>
          <H>Why not gradient descent on −margin?</H>
          <Table
            head={["Problem", "Why"]}
            rows={[
              ["non-convex", "no guarantee GD finds the best line"],
              ["not differentiable at the optimum", "the min has kinks wherever the nearest point changes, and the best line sits on a kink (a ridge)"],
              ["GD hops over the ridge forever", "with a fixed learning rate; a decaying schedule adds hyperparameters"],
            ]}
          />
          <p>Fortunately an equivalent convex, constrained problem exists. Three steps get us there.</p>
          <H>Step 1: the problem is scale-invariant</H>
          <MB>{t`\frac{y_n(\alpha\mathbf w^\top\mathbf x_n + \alpha b)}{\|\alpha\mathbf w\|} = \frac{\alpha}{\alpha}\cdot\frac{y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|} = y_nr_n\qquad(\alpha > 0)`}</MB>
          <p>
            Multiplying w and b by any positive α gives the same line and the same margin. Example: (3, 4, −10) and (0.3, 0.4, −1) are
            the same line, and the flower (4.0, 1.3) has r = 7.2/5 = 0.72/0.5 = 1.44 for both. So we may pick the scale that is most
            convenient.
          </p>
          <H>Step 2: choose the scale so the nearest points have y·z = 1</H>
          <MB>{t`\min_n\ y_n(\mathbf w^\top\mathbf x_n + b) = 1\quad\Rightarrow\quad\text{margin} = \frac{\min_n y_n(\mathbf w^\top\mathbf x_n + b)}{\|\mathbf w\|} = \frac{1}{\|\mathbf w\|}`}</MB>
          <p>
            At this scale every training point satisfies <M>{t`y_nz(\mathbf x_n)\ge 1`}</M>. The support vectors have exactly{" "}
            <M>{t`y_nz(\mathbf x_n) = 1`}</M>: they lie on the <strong>margin lines</strong> <M>{t`z = \pm1`}</M>. Iris:{" "}
            <M>{t`\|\mathbf w\| = 1.53`}</M>, margin <M>{t`1/1.53\approx0.65`}</M> cm.
          </p>
          <H>Step 3: max of 1/‖w‖ = min of ½‖w‖²</H>
          <p>
            A strictly decreasing function turns an argmax into an argmin without moving it (1/f is decreasing for f &gt; 0), and a strictly
            increasing one keeps an argmin (squaring is increasing for f ≥ 0). The ½ only makes the derivative clean. (Same trick as
            "maximum likelihood = minimum negative log-likelihood".)
          </p>
          <Formula
            sheet="no"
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
              { title: "Both constraints active (both points are support vectors)", body: <MB>{t`2w + b = -1,\quad 8w + b = 1\ \Rightarrow\ 6w = 2\ \Rightarrow\ w^\star = \tfrac13,\quad b^\star = -1 - \tfrac23 = -\tfrac53`}</MB> },
              { title: "Boundary and margin", body: <MB>{t`z = 0 \iff x = \frac{5/3}{1/3} = 5\ \text{(halfway)},\qquad\text{margin} = \frac{1}{|w|} = 3`}</MB> },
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
            sheet="no"
            plain="Add the constraint times a new unknown a to the objective. At the constrained optimum, all partial derivatives of this new function are zero."
            tex={t`\min_{\boldsymbol\theta} f(\boldsymbol\theta)\ \text{s.t.}\ g(\boldsymbol\theta) = 0\quad\rightsquigarrow\quad L(\boldsymbol\theta, a) = f(\boldsymbol\theta) + a\,g(\boldsymbol\theta)`}
            symbols={[
              [t`a`, "the Lagrange multiplier, one new unknown per constraint (often written λ, but λ is our L2 strength)"],
              [t`L`, "the Lagrangian"],
            ]}
          />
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
            SVM constraints are inequalities <M>{t`g(\boldsymbol\theta)\ge 0`}</M>. The trick: a min-max game that makes infeasible
            points cost +∞.
          </p>
          <MB>{t`\min_{\boldsymbol\theta} f(\boldsymbol\theta)\ \text{s.t.}\ g(\boldsymbol\theta)\ge0\quad\iff\quad\min_{\boldsymbol\theta}\ \max_{a\ge0}\ \underbrace{f(\boldsymbol\theta) - a\,g(\boldsymbol\theta)}_{L(\boldsymbol\theta, a)}`}</MB>
          <Table
            head={["θ", "the opponent (max over a ≥ 0) picks", "value"]}
            rows={[
              [<>constraint violated, <M>{t`g < 0`}</M></>, <><M>{t`a\to\infty`}</M> (−a·g is then +∞)</>, "+∞: we never choose this θ"],
              [<>constraint active, <M>{t`g = 0`}</M></>, "any a ≥ 0 (the term is 0 anyway)", "f(θ)"],
              [<>constraint satisfied with room, <M>{t`g > 0`}</M></>, "a = 0 (anything bigger lowers L)", "f(θ)"],
            ]}
          />
          <Formula
            sheet="no"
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
          <H>The SVM Lagrangian</H>
          <p>
            N inequality constraints, one per training point, written as <M>{t`g_n = y_n(\mathbf w^\top\mathbf x_n + b) - 1\ge0`}</M>, so one
            multiplier <M>{t`a_n\ge0`}</M> per point (iris: 100 flowers, 100 multipliers):
          </p>
          <MB>{t`L(\mathbf w, b, \mathbf a) = \frac12\|\mathbf w\|^2 - \sum_{n=1}^N a_n\left[y_n(\mathbf w^\top\mathbf x_n + b) - 1\right]`}</MB>
          <H>The KKT conditions, one by one</H>
          <Table
            head={["Condition", "Gives"]}
            rows={[
              [<><M>{t`\nabla_{\mathbf w}L = \mathbf w - \sum_n a_ny_n\mathbf x_n = \mathbf 0`}</M></>, <><strong><M>{t`\mathbf w = \sum_n a_ny_n\mathbf x_n`}</M></strong>: the weights are a combination of training points</>],
              [<><M>{t`\partial L/\partial b = -\sum_n a_ny_n = 0`}</M></>, <><M>{t`\sum_n a_ny_n = 0`}</M>: a constraint on the a's (it doesn't give b)</>],
              [<><M>{t`a_n[y_n(\mathbf w^\top\mathbf x_n + b) - 1] = 0`}</M></>, <>for every point: either <M>{t`a_n = 0`}</M> or it lies exactly on its margin line. If <M>{t`a_n > 0`}</M>: <M>{t`b = y_n - \mathbf w^\top\mathbf x_n`}</M> (using <M>{t`1/y_n = y_n`}</M>)</>],
              [<><M>{t`y_n(\mathbf w^\top\mathbf x_n + b)\ge1`}</M>, <M>{t`a_n\ge0`}</M></>, "feasibility"],
            ]}
          />
          <Table
            head={["Point", "Multiplier", "Role"]}
            rows={[
              ["beyond its margin line, y_n z > 1", <><M>{t`a_n = 0`}</M></>, "drops out of w: moving it a little changes nothing"],
              ["on its margin line, y_n z = 1", <><M>{t`a_n > 0`}</M> (typically)</>, <><strong>support vector</strong>: it appears in w and fixes b</>],
            ]}
          />
          <p>
            Only complementary slackness is non-linear; once you know which constraints are active, a linear system remains. QP solvers
            exploit this. On iris the solution has just two non-zero multipliers, <M>{t`a\approx1.18`}</M> each:
          </p>
          <MB>{t`\mathbf w = 1.18\,(3.0,\ 1.1) - 1.18\,(1.9,\ 0.4) = 1.18\,(1.1,\ 0.7)\approx(1.3,\ 0.8),\qquad b = 1 - \mathbf w^\top(3.0,\ 1.1)\approx -3.8`}</MB>
          <Steps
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
          <H>Hard margins break easily</H>
          <p>
            Versicolor and virginica overlap: no line separates them, so no (w, b) satisfies every <M>{t`y_nz(\mathbf x_n)\ge1`}</M>. One
            flower on the wrong side is enough to make the hard-margin problem infeasible.
          </p>
          <H>Slack variables</H>
          <Formula
            sheet="no"
            plain="Each point gets an allowance ξ_n: how far it falls short of its margin line, measured in units of z. Zero if it is on or beyond its margin line."
            tex={t`\xi_n = \begin{cases}0 & y_nz(\mathbf x_n)\ge1\\ |y_n - z(\mathbf x_n)| = 1 - y_nz(\mathbf x_n) & \text{otherwise}\end{cases}`}
            symbols={[
              [t`\xi_n = 0`, "beyond or on its margin line: no violation"],
              [t`0 < \xi_n\le1`, "inside the margin, but on the correct side (e.g. y z = 0.55 → ξ = 0.45)"],
              [t`\xi_n > 1`, "misclassified (e.g. y z = −0.76 → ξ = 1.76)"],
            ]}
          />
          <Formula
            sheet="no"
            title="Soft-margin linear SVM"
            plain="Make the margin wide (small ‖w‖) while paying C for every unit of slack; each point may miss its margin by its slack."
            tex={t`\min_{\mathbf w, b, \boldsymbol\xi}\ \frac12\|\mathbf w\|^2 + C\sum_{n=1}^N\xi_n\quad\text{s.t.}\quad y_n(\mathbf w^\top\mathbf x_n + b)\ge 1 - \xi_n,\quad\xi_n\ge0`}
            symbols={[
              [t`C`, "hyperparameter: the price of one unit of violation"],
              [t`\sum_n\xi_n`, <>an upper bound on the number of training errors, since every error has <M>{t`\xi_n > 1`}</M> (iris, C = 1: 5 errors, Σξ ≈ 13.6)</>],
            ]}
          />
          <H>The role of C</H>
          <Table
            head={["C", "Violations", "Margin", "Support vectors (iris, versicolor vs virginica)", "Risk"]}
            rows={[
              ["large (10)", "expensive", "narrow", "few: 15", "overfitting (C → ∞ is the hard margin)"],
              ["1", "", "", "24", ""],
              ["small (0.01)", "cheap", "wide", "many: 94 of 100", "underfitting, but often generalizes better"],
            ]}
          />
          <p>
            With a soft margin, the support vectors are the points <strong>on</strong> their margin line <strong>or with slack ξ &gt; 0</strong>:
            a wider margin has more points inside it.
          </p>
          <H>The slack is a loss: the hinge loss</H>
          <p>
            At the optimum each <M>{t`\xi_n`}</M> is pushed as low as the constraints allow:{" "}
            <M>{t`\xi_n = \max(0,\ 1 - y_nz(\mathbf x_n))`}</M>. Substituting removes the constraints:
          </p>
          <Formula
            sheet="no"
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
              { title: "Each point keeps one term", body: <><MB>{t`-\ln\sigma(z_n)\ \ (y_n = 1)\qquad -\ln(1 - \sigma(z_n)) = -\ln\sigma(-z_n)\ \ (y_n = 0)`}</MB><p>using <M>{t`1 - \sigma(z) = \sigma(-z)`}</M>.</p></> },
              { title: "Relabel 0 as −1: one formula", body: <MB>{t`\text{BCE} = -\sum_n\ln\sigma(y_nz_n) = \sum_n\ln\!\left(1 + e^{-y_nz_n}\right)`}</MB> },
              { title: "Add L2 and multiply by C = 1/λ", body: <><MB>{t`C\sum_n\ln(1 + e^{-y_nz_n}) + \tfrac12\|\mathbf w\|^2`}</MB><p>Multiplying by a positive constant changes no minimizer. Now the two models differ <strong>only in the per-point loss</strong>.</p></> },
            ]}
          />
          <LossCompareWidget />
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
          <Slides lecture={7} pages="52–63" />
        </>
      ),
    },
  ],
};
