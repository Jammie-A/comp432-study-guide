import { Callout, Remember, FromLab, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { RBFWidget } from "../widgets/l8";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture8: Lecture = {
  id: "l8",
  number: 8,
  title: "Non-linear SVMs and kernels",
  sections: [
    {
      id: "lifting",
      title: "Lifting the features: linear there, curved here",
      summary: "When no line separates the classes, map x to more features φ(x); the classes become linearly separable there, but M features cost a QP with M unknowns.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Whatever its margin, a linear SVM draws a straight line. On the two ellipses of Lectures 3–4 (outer ring +1, inner −1) a
            soft-margin linear SVM with C = 1 misclassifies half of the outer points: no line comes close. We need a curved boundary,
            and there are two ways to get one.
          </p>
          <p>
            <strong>Option 1: learn the features.</strong> Put a neural network in front:{" "}
            <M>{t`z(\mathbf x) = \mathbf w^\top\boldsymbol\phi_{\boldsymbol\nu}(\mathbf x) + b`}</M>, where the features{" "}
            <M>{t`\boldsymbol\phi_{\boldsymbol\nu}`}</M> have their own parameters <M>{t`\boldsymbol\nu`}</M> that are trained too. Very
            flexible, but the training problem is non-convex (Lecture 4): no guarantee of the best solution.
          </p>
          <p>
            <strong>Option 2: fix many features in advance.</strong> Choose a transformation <M>{t`\boldsymbol\phi`}</M> once (squares,
            products, …) and train a max-margin classifier on the transformed points. That is the <strong>non-linear SVM</strong>. The
            problem stays convex, because it is the same SVM as last week, just run on different inputs. This lecture follows option
            2.
          </p>
          <H>Basis functions, again</H>
          <p>
            Lecture 4 transformed the input non-linearly, <M>{t`\boldsymbol\phi:\mathbb R^D\to\mathbb R^M`}</M>, and fitted a linear model on
            top. On the ellipses, <M>{t`\boldsymbol\phi(\mathbf x) = (x_1^2, x_2^2)`}</M> makes them separable: logistic regression gets 197 of
            200 right, and so does a soft-margin SVM on the same features.
          </p>
          <Callout kind="intuition">
            <strong>Cover's theorem</strong> (1965): a classification problem mapped non-linearly into a high-dimensional space is more
            likely to be linearly separable there than in a low-dimensional one. So: lift with M &gt; D, ideally M ≫ D.
          </Callout>
          <Steps
            title="Example 1: lifting a 1-D problem"
            steps={[
              { title: "The data", body: <p>Class +1 at the outside (|x| large), class −1 in the middle. No single threshold on x separates them.</p> },
              { title: "Lift", body: <MB>{t`\boldsymbol\phi(x) = (x,\ x^2)`}</MB> },
              { title: "Two points", body: <MB>{t`x = 1\mapsto(1, 1)\qquad x = 2\mapsto(2, 4)`}</MB> },
              { title: "Read it", body: <p>In the (x, x²) plane the outer points sit high, the middle points low: a horizontal line <M>{t`x^2 = c`}</M> separates them. Back on the x axis that line is two thresholds, <M>{t`x = \pm\sqrt c`}</M>: non-linear in the input space.</p> },
            ]}
          />
          <Steps
            title="Example 2: lifting the ellipses"
            steps={[
              { title: "Add the squared distance from the origin", body: <MB>{t`\boldsymbol\phi(\mathbf x) = (x_1,\ x_2,\ x_1^2 + x_2^2)`}</MB> },
              { title: "A plane in 3-D", body: <p>The plane <M>{t`\phi_3 = x_1^2 + x_2^2 = 1.2`}</M> gets 197 of 200 points right.</p> },
              { title: "Read it", body: <p>In the input space that plane is the circle of radius <M>{t`\sqrt{1.2}`}</M>: linear in φ-space, curved in x-space.</p> },
            ]}
          />
          <Table
            head={["Hard margin", "Linear SVM", "Non-linear SVM"]}
            rows={[
              ["features", <M>{t`\mathbf x_n\in\mathbb R^D`}</M>, <M>{t`\boldsymbol\phi(\mathbf x_n)\in\mathbb R^M`}</M>],
              ["weights", <M>{t`\mathbf w\in\mathbb R^D`}</M>, <M>{t`\mathbf w\in\mathbb R^M`}</M>],
              ["objective", <M>{t`\min\tfrac12\|\mathbf w\|^2`}</M>, <M>{t`\min\tfrac12\|\mathbf w\|^2`}</M>],
              ["constraints", <M>{t`y_n(\mathbf w^\top\mathbf x_n + b)\ge1`}</M>, <M>{t`y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n) + b)\ge1`}</M>],
            ]}
          />
          <H>The cost of going high-dimensional</H>
          <p>
            A quadratic program with M unknowns costs about <M>{t`O(M^3)`}</M> operations. Cover's theorem pushes M up to 10³, 10⁶ or more:
            at M = 10⁶ the lecture's timing extrapolates to about seven months. And computing and storing <M>{t`\boldsymbol\phi(\mathbf x)\in\mathbb R^M`}</M>{" "}
            for every point gets expensive too. The way out is to rewrite the problem in its <strong>dual form</strong>.
          </p>
          <Think q="You lift 2-D inputs with φ(x) = (x₁, x₂, x₁², x₂², x₁x₂). What does a straight-line boundary in φ-space look like in the input plane?">
            <M>{t`w_1x_1 + w_2x_2 + w_3x_1^2 + w_4x_2^2 + w_5x_1x_2 + b = 0`}</M>: a general conic section (ellipse, parabola, hyperbola),
            curved in the input plane.
          </Think>
          <Remember
            items={[
              "No line separates the classes? Map x to more features φ(x); a line there is a curve in the input space.",
              "Cover's theorem: in a higher dimension, classes are more likely to be linearly separable.",
              "The catch: a QP with M unknowns costs about O(M³), and M can be huge.",
            ]}
          />
          <Slides lecture={8} pages="6–14" />
        </>
      ),
    },
    {
      id: "dual",
      title: "The dual problem: one unknown per training point",
      summary: "Swap the min and the max (strong duality), minimize over w and b in closed form, and a QP in a alone remains, where the features appear only through dot products.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Lifting to M features makes the classes separable, but the SVM's unknown w now has M entries, and M may be a million.
            The <strong>dual</strong> is the same problem written with different unknowns: one number <M>{t`a_n`}</M> per training point
            instead of one per feature. Its cost depends on N, not M. Better still, in the dual the features only show up inside
            dot products <M>{t`\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_{n'})`}</M>, and the next section computes
            those without ever building φ. The derivation below is long, but each step is one line of algebra.
          </p>
          <H>Recap: KKT as a game</H>
          <p>
            Lecture 7 turned "minimize f(θ) subject to constraints <M>{t`g_n(\boldsymbol\theta)\ge0`}</M>" into a game. We choose θ
            and want <M>{t`L = f - \sum_na_ng_n`}</M> to be small; an opponent then chooses the multipliers <M>{t`\mathbf a\ge0`}</M> to
            make it large.
          </p>
          <p>
            The opponent's best answer depends on each constraint. If we break constraint n (<M>{t`g_n < 0`}</M>), the opponent sends{" "}
            <M>{t`a_n\to\infty`}</M> and L becomes infinite, so we never break a constraint. If we satisfy it with room to spare
            (<M>{t`g_n > 0`}</M>), the opponent's best choice is <M>{t`a_n = 0`}</M>. If we sit exactly on it (<M>{t`g_n = 0`}</M>), the
            value of <M>{t`a_n`}</M> doesn't change L and is pinned down by the stationarity condition instead.
          </p>
          <p>For the SVM on lifted features, the game's function is:</p>
          <MB>{t`L(\mathbf w, b, \mathbf a) = \frac12\|\mathbf w\|^2 - \sum_{n=1}^Na_n\left[y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n) + b) - 1\right],\qquad\mathbf w^\star, b^\star = \arg\min_{\mathbf w, b}\max_{\mathbf a\ge0}L`}</MB>
          <H>Strong duality: it doesn't matter who moves first</H>
          <MB>{t`\underbrace{\min_{\mathbf w, b}\max_{\mathbf a\ge0}L}_{\text{primal: we pick w, b first}} = \underbrace{\max_{\mathbf a\ge0}\min_{\mathbf w, b}L}_{\text{dual: the opponent picks a first}}`}</MB>
          <p>
            In the primal, we move first and the opponent answers. In the dual, the opponent commits to a first and we answer. In
            general the order of a min and a max matters (moving second is an advantage). For the SVM it doesn't, because the objective
            is convex and the constraints are linear; this is called <strong>strong duality</strong>. So we may work with the dual,
            which is easier: for a <em>fixed</em> a, minimizing over w and b has no constraints and can be done by setting the
            derivatives to zero. Then we plug the result back in, and only a is left.
          </p>
          <H>The inner minimum in closed form</H>
          <Steps
            title="For a fixed a, minimize L over w and b"
            steps={[
              { title: "Expand L", body: <><p>Multiply out each bracket, <M>{t`-a_n[y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n) + b) - 1]`}</M>. It gives three pieces: one with w, one with b, and <M>{t`+a_n`}</M>. Sum each piece over n:</p><MB>{t`L = \tfrac12\|\mathbf w\|^2 - \mathbf w^\top\textstyle\sum_na_ny_n\boldsymbol\phi(\mathbf x_n) - b\sum_na_ny_n + \sum_na_n`}</MB></> },
              { title: "Gradient in w is zero", body: <MB>{t`\nabla_{\mathbf w}L = \mathbf w - \sum_na_ny_n\boldsymbol\phi(\mathbf x_n) = \mathbf 0\ \Rightarrow\ \mathbf w^\star(\mathbf a) = \sum_na_ny_n\boldsymbol\phi(\mathbf x_n)`}</MB> },
              { title: "Derivative in b is zero", body: <><MB>{t`\frac{\partial L}{\partial b} = -\sum_na_ny_n = 0\ \Rightarrow\ \sum_na_ny_n = 0`}</MB><p>This has no b in it: it constrains a, it doesn't give b. (b comes later from a support vector: <M>{t`b = y_n - \mathbf w^\top\boldsymbol\phi(\mathbf x_n)`}</M>.)</p></> },
            ]}
          />
          <H>Substituting back</H>
          <Steps
            title="Insert w*(a) and Σ a_n y_n = 0 into L"
            steps={[
              { title: "The middle term is w⊤w, the b term vanishes", body: <MB>{t`L = \tfrac12\mathbf w^\top\mathbf w - \mathbf w^\top\underbrace{\textstyle\sum_na_ny_n\boldsymbol\phi(\mathbf x_n)}_{=\ \mathbf w} - b\underbrace{\textstyle\sum_na_ny_n}_{=\ 0} + \sum_na_n`}</MB> },
              { title: "Collect", body: <MB>{t`L = \tfrac12\mathbf w^\top\mathbf w - \mathbf w^\top\mathbf w + \textstyle\sum_na_n = \sum_na_n - \tfrac12\mathbf w^\top\mathbf w`}</MB> },
              { title: "Insert w", body: <><p>The two copies of the sum need two different counters, n and n′:</p><MB>{t`L = \sum_na_n - \tfrac12\Big(\sum_na_ny_n\boldsymbol\phi(\mathbf x_n)\Big)^{\!\top}\Big(\sum_{n'}a_{n'}y_{n'}\boldsymbol\phi(\mathbf x_{n'})\Big)`}</MB></> },
              { title: "Multiply out", body: <MB>{t`L = \sum_na_n - \tfrac12\sum_n\sum_{n'}a_na_{n'}y_ny_{n'}\,\underbrace{\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_{n'})}_{k(\mathbf x_n,\ \mathbf x_{n'})}`}</MB> },
              { title: "Read it", body: <p>The features only appear through <strong>dot products</strong> of pairs of training points. That dot product gets a name: the <strong>kernel function</strong> <M>{t`k(\mathbf x, \mathbf x') = \boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')`}</M>.</p> },
            ]}
          />
          <Formula
            title="The dual problem (hard margin)"
            plain="Find one non-negative number per training point that maximizes their sum minus half a double sum over all pairs, weighted by labels and kernel values, with the labelled multipliers summing to zero."
            tex={t`\max_{\mathbf a}\ \sum_{n=1}^Na_n - \frac12\sum_{n=1}^N\sum_{n'=1}^Na_na_{n'}y_ny_{n'}\,k(\mathbf x_n, \mathbf x_{n'})\quad\text{s.t.}\quad a_n\ge0,\ \ \sum_{n=1}^Na_ny_n = 0`}
            symbols={[
              [t`a_n\ge0`, "the max runs over a ≥ 0"],
              [t`\sum_na_ny_n = 0`, "from ∂L/∂b = 0"],
              [t`k(\mathbf x_n, \mathbf x_{n'})`, "the only place the data's features enter"],
            ]}
          />
          <p>
            How to read it. The first term, <M>{t`\sum_na_n`}</M>, rewards giving points large multipliers. The double sum takes some
            of that reward back for every pair of points with positive multipliers, in proportion to how similar they are,{" "}
            <M>{t`k(\mathbf x_n, \mathbf x_{n'})`}</M>. For two similar points of the <strong>same</strong> class (<M>{t`y_ny_{n'} = +1`}</M>)
            this is a penalty: they carry the same information, so there's no need for both to be support vectors. For two similar
            points of <strong>opposite</strong> classes (<M>{t`y_ny_{n'} = -1`}</M>) the sign flips: those are the pairs that sit close
            to the boundary and define it, and they end up with the positive multipliers.
          </p>
          <p>
            It is a quadratic program in a: the outcome is the dual variables <M>{t`\mathbf a = (a_1,\dots,a_N)`}</M> instead of w and b.
            Typically only a few <M>{t`a_n`}</M> are positive: those points are the support vectors, and w and b depend on them alone.
          </p>
          <H>The dual by hand</H>
          <p>Lecture 7's two points again, so we know what should come out: w = 1/3 and b = −5/3.</p>
          <Steps
            title="x₁ = 2 with y₁ = −1, x₂ = 8 with y₂ = +1, no lifting, so k(x, x′) = x·x′"
            steps={[
              { title: "The constraint", body: <p><M>{t`\sum_na_ny_n = -a_1 + a_2 = 0`}</M>, so both multipliers are equal. Call them a.</p> },
              { title: "The kernel values", body: <MB>{t`k(2,2) = 4,\qquad k(2,8) = k(8,2) = 16,\qquad k(8,8) = 64`}</MB> },
              { title: "The double sum has four terms", body: <><p>Same-class pairs get +, opposite-class pairs get −:</p><MB>{t`a^2\,(4 - 16 - 16 + 64) = 36a^2`}</MB></> },
              { title: "The dual objective", body: <MB>{t`(a + a) - \tfrac12\cdot36a^2 = 2a - 18a^2`}</MB> },
              { title: "Maximize", body: <MB>{t`2 - 36a = 0\ \Rightarrow\ a = \tfrac1{18}\ (\ge0\ \checkmark)`}</MB> },
              { title: "Recover w and b", body: <MB>{t`w = \sum_na_ny_nx_n = \tfrac1{18}(8 - 2) = \tfrac13,\qquad b = y_2 - wx_2 = 1 - \tfrac83 = -\tfrac53\ \checkmark`}</MB> },
            ]}
          />
          <H>Primal or dual?</H>
          <p>
            Both give the same SVM, so pick the one with fewer unknowns. The primal has one unknown per feature (M + 1 of them), the
            dual one per training point (N). A QP costs roughly the cube of its number of unknowns.
          </p>
          <Table
            head={["", "Primal", "Dual"]}
            rows={[
              ["unknowns", <><M>{t`\mathbf w\in\mathbb R^M`}</M> and b</>, <>one <M>{t`a_n`}</M> per training point</>],
              ["number of variables", "M + 1", "N"],
              ["cost of the QP", <M>{t`O(M^3)`}</M>, <M>{t`O(N^3)`}</M>],
              ["convenient when", "N ≫ M (many points, few features)", "M ≫ N (many features, e.g. after lifting)"],
            ]}
          />
          <Think q="10,000 training points, 20 raw features, no lifting. Primal or dual?">
            Primal: 21 unknowns versus 10,000. The dual's N × N kernel matrix alone would have 10⁸ entries.
          </Think>
          <Remember
            items={[
              "Strong duality lets us swap min and max: fix the multipliers a, minimize over w and b in closed form.",
              "w = Σ a_n y_n φ(x_n) and Σ a_n y_n = 0.",
              "The dual: maximize Σ a_n − ½ Σ Σ a_n a_n′ y_n y_n′ k(x_n, x_n′) subject to a_n ≥ 0 and Σ a_n y_n = 0.",
              "N unknowns instead of M + 1, and the features only appear in dot products k(x, x′) = φ(x)ᵀφ(x′).",
            ]}
          />
          <Slides lecture={8} pages="3, 15–22" />
        </>
      ),
    },
    {
      id: "kernel-trick",
      title: "The kernel trick",
      summary: "Compute φ(x)⊤φ(x′) without ever building φ: (x⊤x′ + 1)² hides six features in 2-D; the N × N Gram matrix is all the dual needs.",
      body: () => (
        <>
          <H>The idea</H>
          <p>
            The obvious way to get <M>{t`\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_{n'})`}</M>: compute both feature vectors
            (M numbers each), then their dot product. For very large M each step costs at least M operations. The{" "}
            <strong>kernel trick</strong>: evaluate a function <M>{t`k(\mathbf x, \mathbf x')`}</M> that returns the dot product directly,
            from the D-dimensional inputs, without ever forming <M>{t`\boldsymbol\phi`}</M>.
          </p>
          <Formula
            plain="A kernel is a function of two inputs that equals the dot product of their transformed features, for some transformation φ."
            tex={t`k(\mathbf x, \mathbf x') = \boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')`}
            symbols={[
              [t`\mathbf x, \mathbf x'\in\mathbb R^D`, "two inputs"],
              [t`\boldsymbol\phi(\cdot)\in\mathbb R^M`, "a feature map that is never computed (M can even be infinite)"],
              [t`k(\cdot,\cdot)\in\mathbb R`, "one number: their similarity"],
            ]}
          />
          <H>A concrete kernel</H>
          <Steps
            title="Claim: k(x, x′) = (x⊤x′ + 1)² in 2-D is a dot product of six features"
            steps={[
              { title: "Abbreviate", body: <MB>{t`u = \mathbf x^\top\mathbf x' = x_1x_1' + x_2x_2'`}</MB> },
              { title: "Expand the square", body: <MB>{t`(u + 1)^2 = 1 + 2u + u^2`}</MB> },
              { title: "Expand 2u and u²", body: <MB>{t`= 1 + 2x_1x_1' + 2x_2x_2' + (x_1x_1')^2 + (x_2x_2')^2 + 2x_1x_1'x_2x_2'`}</MB> },
              { title: "Match term by term", body: <><p>Each term is a product of one function of x and the same function of x′:</p><MB>{t`\boldsymbol\phi(\mathbf x) = \left(1,\ \sqrt2x_1,\ \sqrt2x_2,\ \sqrt2x_1x_2,\ x_1^2,\ x_2^2\right)\in\mathbb R^6`}</MB><p>The <M>{t`\sqrt2`}</M> makes the product of two of them equal 2·(…), as the expansion requires.</p></> },
            ]}
          />
          <Steps
            title="The same number two ways: x = (1, 2), x′ = (0, −1)"
            steps={[
              { title: "Without the trick: build both 6-D vectors", body: <MB>{t`\boldsymbol\phi(\mathbf x) = (1, \sqrt2, 2\sqrt2, 2\sqrt2, 1, 4),\qquad\boldsymbol\phi(\mathbf x') = (1, 0, -\sqrt2, 0, 0, 1)`}</MB> },
              { title: "Their dot product", body: <MB>{t`1 + 0 - 2\sqrt2\cdot\sqrt2 + 0 + 0 + 4 = 1 - 4 + 4 = 1`}</MB> },
              { title: "With the trick: one 2-D dot product", body: <MB>{t`k = (1\cdot0 + 2\cdot(-1) + 1)^2 = (-1)^2 = 1\ \checkmark`}</MB> },
            ]}
          />
          <H>How many features does a polynomial kernel hide?</H>
          <Formula
            plain="The polynomial kernel of degree d on D inputs equals a dot product of all monomials of degree at most d: there are D + d choose d of them."
            tex={t`k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + c)^d\quad\Rightarrow\quad M = \binom{D + d}{d}`}
            symbols={[
              [t`d`, "degree, usually 2, 3 or 4"],
              [t`c`, "coefficient, scales the low-order terms (c = 1 above)"],
              [t`\binom{D+d}{d}`, "number of monomials of degree ≤ d in D variables (including the constant 1)"],
            ]}
          />
          <p>
            <M>{t`\binom{n}{d}`}</M> ("n choose d") is the number of ways to pick d things out of n. For d = 2 it is n(n − 1)/2. A{" "}
            <strong>monomial</strong> is a product of inputs, such as x₁, x₁x₂ or x₁². You can always check the formula by listing: for
            d = 2 there is 1 constant, D single inputs, D squares and D(D − 1)/2 products of two different inputs.
          </p>
          <Steps
            problem
            title="Exam practice (3 points): (x⊤x′ + 1)² on x ∈ ℝ³. Smallest M?"
            steps={[
              { title: "Formula", body: <MB>{t`M = \binom{3 + 2}{2} = \binom52 = \frac{5\cdot4}{2} = 10`}</MB> },
              { title: "Check by listing", body: <p>1; x₁, x₂, x₃ (3); x₁², x₂², x₃² (3); x₁x₂, x₁x₃, x₂x₃ (3): 1 + 3 + 3 + 3 = 10. Answer (C).</p> },
              { title: "Sanity check with D = 2", body: <p><M>{t`\binom42 = 6`}</M>, the six features above ✓. Trap answers: 9 (forgets the 1), 16 (= (D+1)², counts x₁x₂ and x₂x₁ separately).</p> },
            ]}
          />
          <H>The Gram matrix</H>
          <p>
            Stack the transformed training points as the rows of <M>{t`\boldsymbol\Phi\in\mathbb R^{N\times M}`}</M>. Then all pairwise
            kernels form the <strong>Gram matrix</strong>:
          </p>
          <MB>{t`\mathbf K = \boldsymbol\Phi\boldsymbol\Phi^\top\in\mathbb R^{N\times N},\qquad K_{nn'} = k(\mathbf x_n, \mathbf x_{n'})`}</MB>
          <p>
            With the trick we fill K directly and never touch Φ. K is <strong>symmetric</strong> and <strong>positive semi-definite</strong>:
            for every vector <M>{t`\mathbf v`}</M>, <M>{t`\mathbf v^\top\mathbf K\mathbf v\ge0`}</M>. The reason:{" "}
            <M>{t`\mathbf v^\top\boldsymbol\Phi\boldsymbol\Phi^\top\mathbf v`}</M> is the vector <M>{t`\boldsymbol\Phi^\top\mathbf v`}</M>{" "}
            times itself, <M>{t`\|\boldsymbol\Phi^\top\mathbf v\|^2`}</M>, and a squared length is never negative.
            Its size is N × N whatever M is (ellipses: 200 × 200).
          </p>
          <PyCell
            title="The slide's Gram matrix code: same K, two ways"
            code={py`
import numpy as np

def phi(X):                                   # six features per row
    x1, x2, s = X[:, 0], X[:, 1], np.sqrt(2)
    return np.column_stack(
        [np.ones(len(X)), s * x1, s * x2, s * x1 * x2, x1**2, x2**2])

def kernel_naive(X1, X2):                     # via the six features
    return phi(X1) @ phi(X2).T                # (N1, 6) @ (6, N2)

def kernel(X1, X2):                           # k(x, x') for all rows x, x'
    return (X1 @ X2.T + 1) ** 2

X = np.array([[1.0, 2.0], [0.0, -1.0], [2.0, 0.5]])
K = kernel(X, X)
print(K)
print(np.allclose(K, kernel_naive(X, X)))     # True
print(np.linalg.eigvalsh(K) >= -1e-9)         # all eigenvalues >= 0: PSD
`}
          />
          <p className="muted">
            K[0, 1] is the 1 computed by hand above. Try it: change the exponent in <code>kernel</code> to 3; <code>allclose</code> becomes
            False, because <code>phi</code> only has the degree-2 features.
          </p>
          <H>The vectorized dual, as solvers want it</H>
          <MB>{t`\max_{\mathbf a}\ \mathbf 1^\top\mathbf a - \tfrac12\mathbf a^\top\mathbf H\mathbf a\quad\text{s.t.}\quad\mathbf a\ge\mathbf 0,\ \mathbf y^\top\mathbf a = 0,\qquad\mathbf H = (\mathbf y\mathbf y^\top)\odot\mathbf K`}</MB>
          <p>
            This is the same dual as before, written with matrices. <M>{t`\mathbf 1^\top\mathbf a`}</M> is the sum of the multipliers.
            Entry (n, n′) of H is <M>{t`y_ny_{n'}k(\mathbf x_n,\mathbf x_{n'})`}</M>, so <M>{t`\mathbf a^\top\mathbf H\mathbf a`}</M> is
            the double sum.
          </p>
          <p>
            In CVXOPT's standard form (a minimization): <code>P = np.outer(y, y) * K</code>, <code>q = -np.ones(N)</code>,{" "}
            <code>G = -np.identity(N)</code> and <code>h = np.zeros(N)</code> encode <M>{t`-\mathbf a\le\mathbf 0`}</M>, and{" "}
            <code>A = y.reshape(1, N)</code>, <code>b = np.zeros(1)</code> encode <M>{t`\mathbf y^\top\mathbf a = 0`}</M> (that b is not the
            bias).
          </p>
          <Callout kind="intuition">
            Memory: building φ(X) for the degree-2 kernel needs N × M numbers, with M = (D+1)(D+2)/2. For N = 200 points in high
            dimension the lecture measured 841 MB for the naive version and 1.6 MB for the kernel, which only reads the N × D inputs.
          </Callout>
          <Think q="Why is the linear kernel k(x, x′) = x⊤x′ a valid kernel, and what SVM does it give?">
            It is the dot product with <M>{t`\boldsymbol\phi(\mathbf x) = \mathbf x`}</M>: no transformation. The dual with it is last week's
            linear SVM.
          </Think>
          <Remember
            items={[
              "A kernel computes φ(x)ᵀφ(x′) directly from x and x′, without building φ.",
              "(xᵀx′ + 1)² in 2-D hides 6 features; the polynomial kernel of degree d hides C(D + d, d).",
              "The Gram matrix K (N × N, K_nn′ = k(x_n, x_n′)) is all the dual needs; it is symmetric and positive semi-definite.",
            ]}
          />
          <Slides lecture={8} pages="24–32" />
        </>
      ),
    },
    {
      id: "predict",
      title: "Predicting with kernels, and the soft-margin dual",
      summary: "z(x) = Σ a_n y_n k(x_n, x) + b over the support vectors only; with a soft margin the multipliers are boxed, 0 ≤ a_n ≤ C.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Solving the dual gives us the multipliers a, not the weights w. With a huge or infinite M we can't even write w down. This
            section shows that we never need to: a prediction only needs kernel values between the new point and the support vectors.
            It also adds the soft margin back in, which changes the dual by just one inequality.
          </p>
          <H>Making a prediction without w</H>
          <p>
            Start from the usual linear score in φ-space and replace w by what KKT told us it is:
          </p>
          <Steps
            title="z(x) from kernels"
            steps={[
              { title: "The model", body: <MB>{t`z(\mathbf x) = \mathbf w^\top\boldsymbol\phi(\mathbf x) + b`}</MB> },
              { title: "Replace w by its KKT form", body: <MB>{t`z(\mathbf x) = \Big(\sum_na_ny_n\boldsymbol\phi(\mathbf x_n)\Big)^{\!\top}\boldsymbol\phi(\mathbf x) + b`}</MB> },
              { title: "Rearrange", body: <MB>{t`z(\mathbf x) = \sum_na_ny_n\,\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x) + b`}</MB> },
              { title: "Kernel trick again", body: <MB>{t`z(\mathbf x) = \sum_na_ny_n\,k(\mathbf x_n, \mathbf x) + b,\qquad\hat y = \operatorname{sign}(z(\mathbf x))`}</MB> },
            ]}
          />
          <Formula
            plain="The score of a new point is a weighted sum of its similarities to the support vectors, plus the bias. Points that aren't support vectors have a_n = 0 and drop out."
            tex={t`z(\mathbf x) = \sum_{n\in S}a_ny_n\,k(\mathbf x_n, \mathbf x) + b,\qquad S = \{n: a_n > 0\}`}
            symbols={[
              [t`S`, "the support vectors: after training, only these are kept (the model is sparse)"],
              [t`k(\mathbf x_n, \mathbf x)`, "similarity of x to support vector n"],
              [t`a_ny_n`, "its signed weight: votes for +1 if y_n = +1"],
              [t`b = y_n - \sum_{n'\in S}a_{n'}y_{n'}k(\mathbf x_{n'}, \mathbf x_n)`, "from any support vector on its margin (y_n z(x_n) = 1); usually averaged over all of them for numerical stability"],
            ]}
          />
          <H>The soft margin: same dual, boxed multipliers</H>
          <Steps
            title="Where the box 0 ≤ a_n ≤ C comes from"
            steps={[
              { title: "Two multipliers per point", body: <><p>The soft-margin problem has margin constraints (multipliers <M>{t`a_n\ge0`}</M>) and slack constraints <M>{t`\xi_n\ge0`}</M> (multipliers <M>{t`\mu_n\ge0`}</M>):</p><MB>{t`L = \tfrac12\|\mathbf w\|^2 + C\sum_n\xi_n - \sum_na_n[y_nz(\mathbf x_n) - 1 + \xi_n] - \sum_n\mu_n\xi_n`}</MB></> },
              { title: "Stationarity in ξ_n", body: <MB>{t`\frac{\partial L}{\partial\xi_n} = C - a_n - \mu_n = 0\ \Rightarrow\ \mu_n = C - a_n`}</MB> },
              { title: "The slack drops out", body: <><MB>{t`L = \tfrac12\|\mathbf w\|^2 - \sum_na_n[y_nz(\mathbf x_n) - 1] + \sum_n\underbrace{(C - a_n - \mu_n)}_{=\ 0}\xi_n`}</MB><p>exactly the hard-margin Lagrangian.</p></> },
              { title: "But μ_n's constraint stays", body: <MB>{t`\mu_n = C - a_n\ge0\ \Rightarrow\ a_n\le C`}</MB> },
              { title: "Result", body: <p>The soft-margin dual is the hard-margin dual with <M>{t`0\le a_n\le C`}</M> (box constraints) instead of <M>{t`a_n\ge0`}</M>. Still a QP; G and h get N more rows for <M>{t`a_n\le C`}</M>.</p> },
            ]}
          />
          <p>
            Why the cap at C makes sense: in the primal, C is the price of one unit of slack. A multiplier measures how hard a
            constraint pushes on the solution, and no point can push harder than the price of simply violating its constraint.
          </p>
          <p>
            The value of <M>{t`a_n`}</M> now tells you where a point is. A point <strong>beyond its margin line</strong> has{" "}
            <M>{t`a_n = 0`}</M>: not a support vector, exactly as before. A point <strong>exactly on its margin line</strong> has{" "}
            <M>{t`0 < a_n < C`}</M>: a support vector with no slack. A point that <strong>misses its margin</strong> (inside the band,
            or on the wrong side) has <M>{t`a_n = C`}</M>, the cap: also a support vector, with slack ξ &gt; 0.
          </p>
          <p>
            Everything else stays as for the hard margin: <M>{t`\mathbf w = \sum a_ny_n\boldsymbol\phi(\mathbf x_n)`}</M> and the
            formula for z(x). One detail changes: b must be computed from a support vector with <M>{t`0 < a_n < C`}</M>, because only
            those sit exactly on their margin line, where <M>{t`b = y_n - \mathbf w^\top\boldsymbol\phi(\mathbf x_n)`}</M> holds. A
            point with <M>{t`a_n = C`}</M> has slack, so that equation is off by its ξ.
          </p>
          <H>A complete example you can compute by hand</H>
          <PyCell
            title="1-D, polynomial kernel (x x′ + 1)²: check z(x) against the formula"
            code={py`
import numpy as np
from sklearn.svm import SVC

X = np.array([[-3.], [-2], [-1], [0], [1], [2], [3]])
y = np.array([1, 1, -1, -1, -1, 1, 1])        # outside +1, middle -1

svm = SVC(kernel="poly", degree=2, coef0=1, gamma=1, C=1000).fit(X, y)
print("support vectors:", X[svm.support_].ravel())
print("a_n * y_n:", svm.dual_coef_.round(3))
print("b:", svm.intercept_.round(3))

k = lambda A, B: (A @ B.T + 1) ** 2           # the kernel, all pairs
x_new = np.array([[1.5], [2.5]])
z = k(x_new, X[svm.support_]) @ svm.dual_coef_.ravel() + svm.intercept_
print("z by hand:   ", z.round(3))
print("sklearn:     ", svm.decision_function(x_new).round(3))
print("linear SVM accuracy:", round(SVC(kernel="linear", C=1).fit(X, y).score(X, y), 3))
`}
          />
          <p className="muted">
            Expected: b ≈ −1.667, z(1.5) ≈ −0.167, z(2.5) ≈ 2.5 (by hand and from sklearn: the same numbers), and the linear SVM only
            reaches 0.571. The support vectors are among x = ±1, ±2; different scikit-learn versions list three or four of them with
            different multipliers, because here several sets of a's give the same w. z(x) and the boundary don't change.
          </p>
          <Steps
            title="The same answer without a computer"
            steps={[
              { title: "Use the symmetry", body: <p>The data is the same on the left and on the right, so z(x) has no x term: <M>{t`z(x) = \alpha x^2 + \beta`}</M>.</p> },
              { title: "The support vectors sit on the margin lines", body: <MB>{t`z(\pm1) = \alpha + \beta = -1,\qquad z(\pm2) = 4\alpha + \beta = +1`}</MB> },
              { title: "Subtract", body: <MB>{t`3\alpha = 2\ \Rightarrow\ \alpha = \tfrac23,\quad \beta = -1 - \tfrac23 = -\tfrac53`}</MB> },
              { title: "Boundary", body: <MB>{t`\tfrac23x^2 - \tfrac53 = 0\ \Rightarrow\ x^2 = 2.5\ \Rightarrow\ x\approx\pm1.58`}</MB> },
              { title: "Predict", body: <p><M>{t`z(1.5) = \tfrac23\cdot2.25 - \tfrac53 = 1.5 - 1.667 = -0.167`}</M>: class −1. The same number as in the code.</p> },
            ]}
          />
          <Think q="A trained kernel SVM has 30 support vectors out of 1,000 training points. How many kernel evaluations does one prediction need?">
            30: one per support vector. The other 970 have <M>{t`a_n = 0`}</M> and are not even stored by scikit-learn.
          </Think>
          <Remember
            items={[
              "Predict with z(x) = Σ a_n y_n k(x_n, x) + b over the support vectors only; ŷ = sign(z).",
              "Soft margin: the same dual with 0 ≤ a_n ≤ C.",
              "a_n = 0: beyond the margin. 0 < a_n < C: on the margin line (use these for b). a_n = C: inside the margin or misclassified.",
            ]}
          />
          <Slides lecture={8} pages="34–41" />
        </>
      ),
    },
    {
      id: "kernels",
      title: "Kernels in practice, and more than two classes",
      summary: "Valid kernels have PSD Gram matrices; linear, polynomial and Gaussian (RBF) kernels; γ trades underfitting against overfitting; one-vs-rest and one-vs-one for K classes.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            With the dual and the kernel trick, choosing an SVM comes down to choosing a kernel and tuning one or two numbers. This
            section covers the three kernels everyone uses, what their hyperparameters do to the boundary (a favourite figure
            question), and how to go beyond two classes.
          </p>
          <H>Which functions are valid kernels?</H>
          <p>
            Not every function of two inputs is a kernel: it must equal a dot product <M>{t`\boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')`}</M>{" "}
            for some φ, otherwise the dual's derivation doesn't hold. <strong>Mercer's theorem</strong> (1909) gives a test: k is a
            valid kernel if and only if its Gram matrix is positive semi-definite for any data set. In practice nobody checks this by
            hand. Instead, we build new kernels out of ones already known to be valid. If k₁ and k₂ are valid kernels, so are:
          </p>
          <ul>
            <li><M>{t`c\,k_1(\mathbf x, \mathbf x')`}</M> for any c &gt; 0 (rescaling a kernel);</li>
            <li><M>{t`f(\mathbf x)\,k_1(\mathbf x, \mathbf x')\,f(\mathbf x')`}</M> for any function f;</li>
            <li><M>{t`\exp(k_1(\mathbf x, \mathbf x'))`}</M> (one of the steps that shows the Gaussian kernel is valid);</li>
            <li><M>{t`k_1 + k_2`}</M> and <M>{t`k_1\cdot k_2`}</M> (combining two kernels);</li>
            <li><M>{t`\mathbf x^\top\mathbf A\mathbf x'`}</M>, if the matrix A is positive semi-definite.</li>
          </ul>
          <H>Three kernels</H>
          <p>
            <strong>The linear kernel</strong>, <M>{t`k(\mathbf x, \mathbf x') = \mathbf x^\top\mathbf x'`}</M>. No transformation,
            φ(x) = x, so this is last week's linear SVM written in dual form. It has no hyperparameters besides C. On the two ellipses
            it fails as expected: 51 training errors and 185 of 200 points as support vectors.
          </p>
          <p>
            <strong>The polynomial kernel</strong>, <M>{t`k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + c)^d`}</M>. It hides
            all monomials of the inputs up to degree d, <M>{t`\binom{D+d}{d}`}</M> features. Its hyperparameters are the degree d and
            the coefficient c. With d = 2 and c = 1 the boundary can be any conic (ellipse, parabola, hyperbola), which is exactly
            what the ellipses need: 2 training errors, 18 support vectors.
          </p>
          <p>
            <strong>The Gaussian (RBF) kernel</strong>, <M>{t`k(\mathbf x, \mathbf x') = \exp(-\gamma\|\mathbf x - \mathbf x'\|^2)`}</M>.
            Read it as a <strong>similarity</strong>: 1 when the two points coincide, falling toward 0 as they move apart. With γ = 1,
            distance 1 gives e⁻¹ = 0.368 and distance 2 gives e⁻⁴ = 0.018. Its hidden feature space is infinite-dimensional (shown
            below), something only the dual with a kernel can handle. The prediction{" "}
            <M>{t`z(\mathbf x) = \sum_n a_ny_n\,k(\mathbf x_n, \mathbf x) + b`}</M> becomes a sum of Gaussian bumps, one per support
            vector, positive for class +1 and negative for class −1. The boundary is where the bumps cancel.
          </p>
          <Steps
            title="Why the RBF kernel hides infinitely many features (one input, D = 1)"
            steps={[
              { title: "Multiply out the square", body: <MB>{t`(x - x')^2 = x^2 - 2xx' + x'^2`}</MB> },
              { title: "Split the exponential into three factors", body: <MB>{t`e^{-\gamma(x-x')^2} = e^{-\gamma x^2}\cdot e^{-\gamma x'^2}\cdot e^{2\gamma xx'}`}</MB> },
              { title: "Write the last factor as a sum of powers", body: <><p>For any number u, <M>{t`e^u = 1 + u + \frac{u^2}{2!} + \frac{u^3}{3!} + \dots`}</M>. With <M>{t`u = 2\gamma xx'`}</M>, term m contains <M>{t`x^m\cdot x'^m`}</M>.</p></> },
              { title: "Read it", body: <p>Every term is a function of x times the same function of x′: one feature per power <M>{t`x^m`}</M>. The sum never ends, so there are infinitely many features.</p> },
            ]}
          />
          <RBFWidget />
          <H>What γ does</H>
          <p>
            γ sets how far each support vector's bump reaches. <strong>Small γ</strong> (0.01) gives wide bumps: every support vector
            influences points far away, they all blur together, and the boundary is too smooth to follow the classes. That's
            underfitting: on the ellipses, 72.5% training and 68% validation accuracy.
          </p>
          <p>
            <strong>Large γ</strong> (300) gives narrow spikes: each training point only affects its immediate neighbourhood. The SVM
            can draw a little island around single points and get every training point right, but a new point between the islands
            is classified poorly. That's overfitting: 100% training, 88% validation.
          </p>
          <p>
            <strong>A medium γ</strong> (1) gives bumps about the size of the gaps between points: the boundary follows the classes
            smoothly. 98.5% training, 100% validation.
          </p>
          <Callout kind="exam">
            The pattern to remember: <strong>training</strong> accuracy rises with γ (and with C); <strong>validation</strong> accuracy
            peaks in between. So γ and C are tuned on a validation set, never by training accuracy.
          </Callout>
          <H>Non-linear SVMs in scikit-learn</H>
          <PyCell
            title="SVC keeps what the dual gives: support vectors, a_n y_n, b"
            code={py`
import numpy as np
from sklearn.svm import SVC
from sklearn.datasets import make_moons

X, y = make_moons(200, noise=0.3, random_state=0)
X_val, y_val = make_moons(200, noise=0.3, random_state=1)

for g in [0.01, 0.1, 1, 10, 100]:
    svm = SVC(kernel="rbf", gamma=g, C=1).fit(X, y)
    print(f"gamma={g:<6} train {svm.score(X, y):.3f}  val {svm.score(X_val, y_val):.3f}  "
          f"support vectors {len(svm.support_)}")

svm = SVC(kernel="rbf", gamma=1, C=1).fit(X, y)
print(svm.dual_coef_.shape, svm.intercept_)   # (1, #SV): a_n y_n; the bias b
print(svm.decision_function(X_val[:3]))       # z(x) from the kernels
print(svm.predict(X_val[:3]))                 # the class: sign(z), mapped to 0/1
`}
          />
          <p className="muted">
            Read the output: training accuracy keeps rising with γ, validation accuracy does not. This is the setting of the exam's code
            question: a loop that scores with <code>svm.score(X, y)</code> picks γ = 100 (overfitting); it must use{" "}
            <code>svm.score(X_val, y_val)</code>.
          </p>
          <H>More than two classes</H>
          <p>
            An SVM separates two classes, labelled −1 and +1. There is no softmax to extend, so K classes are handled by training
            several two-class SVMs and combining them. There are two standard ways.
          </p>
          <p>
            <strong>One-vs-rest</strong> trains K SVMs. SVM k separates class k (+1) from all other classes together (−1). A new
            point goes to the class whose SVM gives the largest score z. Two weaknesses: several SVMs may claim the point, and their z
            values were trained separately, so they are not on a common scale; and each SVM trains on unbalanced data (one class
            against K − 1 classes).
          </p>
          <p>
            <strong>One-vs-one</strong> trains one SVM for every pair of classes, <M>{t`\binom K2 = K(K-1)/2`}</M> of them (K = 10:
            45). Each one votes for one of its two classes, and the class with the most votes wins. Each SVM trains on a balanced,
            smaller problem, but the number of models grows quadratically with K and ties need a rule. (scikit-learn's{" "}
            <code>SVC</code> uses one-vs-one internally.)
          </p>
          <p>On iris (3 classes, petal length and width, polynomial kernel with d = 2, c = 1, C = 1) both get 6 of 150 flowers wrong.</p>
          <H>Neural network or SVM?</H>
          <p>
            The two approaches to non-linearity from the start of the lecture, side by side. The SVM's strengths are a convex problem
            and few hyperparameters. Its weak spots are large data sets (the N × N Gram matrix) and inputs that are not fixed-length
            vectors.
          </p>
          <Table
            head={["", "Neural networks (learn φ)", "Non-linear SVMs (fix φ)"]}
            rows={[
              ["training problem", "non-convex", "convex"],
              ["optimization", "gradient descent", "quadratic programming"],
              ["hyperparameters", "many", "few (C, kernel, γ or d)"],
              ["many training points", "minibatches", "the N × N Gram matrix grows quadratically"],
              ["hierarchical features", "yes", "no"],
              ["sequences", "any length (RNNs)", "fixed length D"],
            ]}
          />
          <Think q="Your RBF SVM has 100% training and 60% validation accuracy, and almost every training point is a support vector. Which knobs, which way?">
            Overfitting: decrease γ (wider Gaussians, smoother boundary) and/or decrease C (cheaper violations, wider margin). Tune both on
            the validation set.
          </Think>
          <Think q="Which γ is likely for each: (P) a nearly straight boundary, (Q) a boundary with small islands around single points, (R) a smooth curve that follows the classes?">
            P: small γ (0.1), Q: large γ (100), R: medium γ (1). (Same reasoning as the lecture's figure question.)
          </Think>
          <FromLab to="labs/svm-code" label="SVMs in code">
            Assignment 8 fits linear, polynomial and RBF SVCs on 1-D toy data and on breast cancer data, where the scale of the features
            matters (the RBF kernel uses distances, so a feature measured in thousands dominates one measured in fractions: standardize).
          </FromLab>
          <Remember
            items={[
              "Valid kernel ⇔ PSD Gram matrix for any data (Mercer); build new kernels from valid ones.",
              "Linear (the linear SVM), polynomial (d, c), Gaussian/RBF exp(−γ‖x − x′‖²).",
              "Large γ or C: training accuracy up, risk of overfitting. Small: smoother boundary, risk of underfitting. Tune on the validation set.",
              "K classes: one-vs-rest (K SVMs) or one-vs-one (K(K − 1)/2 SVMs that vote).",
            ]}
          />
          <Slides lecture={8} pages="43–53" />
        </>
      ),
    },
  ],
};
