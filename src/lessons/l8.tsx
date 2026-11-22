import { Callout, FromLab, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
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
            and two options exist.
          </p>
          <Table
            head={["", "Option 1: learn the transformation", "Option 2: many fixed features"]}
            rows={[
              ["model", <>a neural network: <M>{t`z(\mathbf x) = \mathbf w^\top\boldsymbol\phi_{\boldsymbol\nu}(\mathbf x) + b`}</M>, the features <M>{t`\boldsymbol\phi`}</M> have their own parameters</>, <>a fixed <M>{t`\boldsymbol\phi`}</M>, then a max-margin classifier: the <strong>non-linear SVM</strong></>],
              ["training problem", "non-convex (Lecture 4)", "still convex"],
            ]}
          />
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
          <H>Recap: KKT as a game</H>
          <p>
            To minimize <M>{t`f(\boldsymbol\theta)`}</M> subject to <M>{t`g_n(\boldsymbol\theta)\ge0`}</M>: we pick θ to minimize{" "}
            <M>{t`L = f - \sum_na_ng_n`}</M>; an opponent picks <M>{t`\mathbf a\ge0`}</M> to maximize it. A violated constraint (g &lt; 0) lets
            the opponent send <M>{t`a_n\to\infty`}</M>; a satisfied one with room gets <M>{t`a_n = 0`}</M>; an active one (g = 0) leaves{" "}
            <M>{t`a_n`}</M> to be set by stationarity. For the SVM with features:
          </p>
          <MB>{t`L(\mathbf w, b, \mathbf a) = \frac12\|\mathbf w\|^2 - \sum_{n=1}^Na_n\left[y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n) + b) - 1\right],\qquad\mathbf w^\star, b^\star = \arg\min_{\mathbf w, b}\max_{\mathbf a\ge0}L`}</MB>
          <H>Strong duality: it doesn't matter who moves first</H>
          <MB>{t`\underbrace{\min_{\mathbf w, b}\max_{\mathbf a\ge0}L}_{\text{primal: we pick w, b first}} = \underbrace{\max_{\mathbf a\ge0}\min_{\mathbf w, b}L}_{\text{dual: the opponent picks a first}}`}</MB>
          <p>
            In general min and max can't be swapped. Here they can, because the objective is convex and the constraints are linear. So we
            work with the dual: fix a, minimize over w and b, and plug the result back in.
          </p>
          <H>The inner minimum in closed form</H>
          <Steps
            title="For a fixed a, minimize L over w and b"
            steps={[
              { title: "Expand L", body: <MB>{t`L = \tfrac12\|\mathbf w\|^2 - \mathbf w^\top\textstyle\sum_na_ny_n\boldsymbol\phi(\mathbf x_n) - b\sum_na_ny_n + \sum_na_n`}</MB> },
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
              { title: "Insert w", body: <MB>{t`L = \sum_na_n - \tfrac12\Big(\sum_na_ny_n\boldsymbol\phi(\mathbf x_n)\Big)^{\!\top}\Big(\sum_{n'}a_{n'}y_{n'}\boldsymbol\phi(\mathbf x_{n'})\Big)`}</MB> },
              { title: "Multiply out", body: <MB>{t`L = \sum_na_n - \tfrac12\sum_n\sum_{n'}a_na_{n'}y_ny_{n'}\,\underbrace{\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_{n'})}_{k(\mathbf x_n,\ \mathbf x_{n'})}`}</MB> },
              { title: "Read it", body: <p>The features only appear through <strong>dot products</strong> of pairs of training points. That dot product gets a name: the <strong>kernel function</strong> <M>{t`k(\mathbf x, \mathbf x') = \boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')`}</M>.</p> },
            ]}
          />
          <Formula
            sheet="no"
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
            It is a quadratic program in a: the outcome is the dual variables <M>{t`\mathbf a = (a_1,\dots,a_N)`}</M> instead of w and b.
            Typically only a few <M>{t`a_n`}</M> are positive: those points are the support vectors, and w and b depend on them alone.
          </p>
          <H>Primal or dual?</H>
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
            sheet="no"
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
            sheet="no"
            plain="The polynomial kernel of degree d on D inputs equals a dot product of all monomials of degree at most d: there are D + d choose d of them."
            tex={t`k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + c)^d\quad\Rightarrow\quad M = \binom{D + d}{d}`}
            symbols={[
              [t`d`, "degree, usually 2, 3 or 4"],
              [t`c`, "coefficient, scales the low-order terms (c = 1 above)"],
              [t`\binom{D+d}{d}`, "number of monomials of degree ≤ d in D variables (including the constant 1)"],
            ]}
          />
          <Steps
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
            for every <M>{t`\mathbf v`}</M>, <M>{t`\mathbf v^\top\mathbf K\mathbf v = \mathbf v^\top\boldsymbol\Phi\boldsymbol\Phi^\top\mathbf v = \|\boldsymbol\Phi^\top\mathbf v\|^2\ge0`}</M>.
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
          <H>Making a prediction without w</H>
          <p>
            After training we hold a, not w, and for a huge or infinite M we can't compute w. But we never need it:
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
            sheet="no"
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
          <Table
            head={["Where the point is", <M>{t`a_n`}</M>, "Support vector?"]}
            rows={[
              ["beyond its margin line", "0", "no"],
              ["exactly on its margin line", <M>{t`0 < a_n < C`}</M>, "yes; these give b"],
              ["misses its margin (inside it, or misclassified)", <M>{t`a_n = C`}</M>, "yes"],
            ]}
          />
          <p>
            What's the same as for the hard margin: <M>{t`\mathbf w = \sum a_ny_n\boldsymbol\phi(\mathbf x_n)`}</M> and z(x). What changed:{" "}
            <M>{t`b = y_n - \mathbf w^\top\boldsymbol\phi(\mathbf x_n)`}</M> only for points with <M>{t`0 < a_n < C`}</M> (the ones exactly on
            their margin line).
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
            different multipliers, because here several sets of a's give the same w. z(x) and the boundary don't change: in φ-space
            z = (2/3)x² − 5/3, so the boundary is x² = 2.5, x = ±1.58.
          </p>
          <Think q="A trained kernel SVM has 30 support vectors out of 1,000 training points. How many kernel evaluations does one prediction need?">
            30: one per support vector. The other 970 have <M>{t`a_n = 0`}</M> and are not even stored by scikit-learn.
          </Think>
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
          <H>Which functions are valid kernels?</H>
          <p>
            Not every function of two inputs is a kernel: it must be a dot product <M>{t`\boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')`}</M>{" "}
            for some φ. <strong>Mercer's theorem</strong> (1909): k is a valid kernel iff its Gram matrix is positive semi-definite for any
            data. In practice we rarely check; we build new kernels from valid ones. If k₁ and k₂ are valid, so are:
          </p>
          <Table
            head={["Construction", "Example use"]}
            rows={[
              [<M>{t`c\,k_1(\mathbf x, \mathbf x'),\ c > 0`}</M>, "rescaling"],
              [<M>{t`f(\mathbf x)\,k_1(\mathbf x, \mathbf x')\,f(\mathbf x')`}</M>, "any f: reweighting points"],
              [<M>{t`\exp(k_1(\mathbf x, \mathbf x'))`}</M>, "part of the Gaussian kernel"],
              [<M>{t`k_1 + k_2,\quad k_1\cdot k_2`}</M>, "combining kernels"],
              [<M>{t`\mathbf x^\top\mathbf A\mathbf x',\ \mathbf A`}</M>, "A positive semi-definite"],
            ]}
          />
          <H>Three kernels</H>
          <Table
            head={["Kernel", "Formula", "Features", "Hyperparameters", "Ellipses, C = 1"]}
            rows={[
              ["linear", <M>{t`\mathbf x^\top\mathbf x'`}</M>, "φ(x) = x, the linear SVM", "—", "51 training errors, 185 support vectors"],
              ["polynomial", <M>{t`(\mathbf x^\top\mathbf x' + c)^d`}</M>, <>all monomials up to degree d: <M>{t`\binom{D+d}{d}`}</M></>, "degree d, coefficient c", "d = 2, c = 1: 2 errors, 18 support vectors"],
              ["Gaussian / RBF", <M>{t`\exp(-\gamma\|\mathbf x - \mathbf x'\|^2)`}</M>, "infinitely many (one per power xᵐ in 1-D)", "γ: the reach of each support vector", "depends on γ (below)"],
            ]}
          />
          <p>
            The Gaussian kernel is a <strong>similarity</strong>: ≈ 1 near a support vector, ≈ 0 far from it. With γ = 1: distance 1 gives
            e⁻¹ = 0.368, distance 2 gives e⁻⁴ = 0.018. Infinitely many implicit features is something only the dual with a kernel can do.
          </p>
          <RBFWidget />
          <Table
            head={["γ", "Each Gaussian", "Boundary", "Ellipses: training / validation accuracy"]}
            rows={[
              ["small (0.01)", "wide: every point reaches far", "too smooth: underfitting", "72.5% / 68%"],
              ["medium (1)", "", "follows the classes", "98.5% / 100%"],
              ["large (300)", "narrow bumps around single points", "islands around training points: overfitting", "100% / 88%"],
            ]}
          />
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
          <Table
            head={["", "One-vs-rest", "One-vs-one"]}
            rows={[
              ["how", "K SVMs, each separates one class from all others", "one SVM per pair of classes; each votes, the most votes win"],
              ["number of SVMs", "K", <><M>{t`\binom K2 = K(K-1)/2`}</M> (K = 10: 45)</>],
              ["issues", "several SVMs may claim x and their z values have different scales; each trains on unbalanced data (1 class vs K − 1)", "many models for large K; ties need a rule"],
              ["iris, poly kernel d = 2", "6 of 150 wrong", "6 of 150 wrong"],
            ]}
          />
          <H>Neural network or SVM?</H>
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
          <Slides lecture={8} pages="43–53" />
        </>
      ),
    },
  ],
};
