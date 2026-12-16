import { Callout, Remember, CodeWalk, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { ParzenWidget } from "../widgets/l11";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture11: Lecture = {
  id: "l11",
  number: 11,
  title: "Mixtures, Bayesian estimation, Parzen windows",
  sections: [
    {
      id: "gmm",
      title: "Gaussian mixture models: the model",
      summary: "When data has several bumps, add up K weighted Gaussians. The weights sum to 1. The log-likelihood now has a sum inside the log, so there is no closed-form fit.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Lecture 10 fitted one Gaussian by maximum likelihood. One Gaussian has one bump. If the data has two, the best single
            Gaussian puts its peak in the gap between them, exactly where there is little data. This lecture relaxes Lecture 10 in
            three ways: a richer family (mixtures), a distribution over the parameters instead of one estimate (Bayesian estimation),
            and no family at all (Parzen windows).
          </p>
          <H>The idea: add up several Gaussians</H>
          <p>
            A <strong>Gaussian mixture model</strong> (GMM) imagines that every sample was made in two steps. First, one of K{" "}
            <strong>components</strong> is picked at random: component k with probability <M>{t`\pi_k`}</M>. Then the sample is drawn
            from that component's own Gaussian. We see the sample, but not which component produced it.
          </p>
          <Formula
            title="Gaussian mixture model"
            plain="The density at x is a weighted sum of K bells, each with its own centre, shape and weight."
            tex={t`p(\mathbf x\mid\boldsymbol\theta) = \sum_{k=1}^{K}\pi_k\,\mathcal N(\mathbf x\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)`}
            symbols={[
              [t`\pi_k`, "mixing coefficient: the probability that a sample comes from component k (not the number 3.14…)"],
              [t`\boldsymbol\mu_k,\ \boldsymbol\Sigma_k`, "mean and covariance of component k"],
              [t`\boldsymbol\theta`, "all the π's, μ's and Σ's together"],
            ]}
          />
          <p>
            A density must be non-negative with total area 1, which puts two conditions on the weights:{" "}
            <M>{t`\pi_k\ge0`}</M> and <M>{t`\sum_k\pi_k = 1`}</M>. Each Gaussian has area 1, so the mixture's area is{" "}
            <M>{t`\sum_k\pi_k\cdot1 = 1`}</M>. In the lecture's two-bump data the fit gives weights of about 0.62 and 0.38: about 62% of
            the samples come from component 1.
          </p>
          <H>Counting parameters</H>
          <Table
            head={["Symbol", "Meaning", "Shape", "Free parameters"]}
            rows={[
              ["π", "mixing coefficients", "K", "K − 1 (they sum to 1)"],
              ["M", "all means", "K × D", "K·D"],
              ["{Σₖ}", "all covariances", "K × D × D", "K·D(D + 1)/2 (symmetric)"],
            ]}
          />
          <Steps
            title="Two counts by hand"
            steps={[
              { title: "D = 1, K = 2 (the lecture's data)", body: <MB>{t`(2-1) + 2\cdot1 + 2\cdot\tfrac{1\cdot2}{2} = 1 + 2 + 2 = 5`}</MB> },
              { title: "D = 2, K = 3", body: <MB>{t`(3-1) + 3\cdot2 + 3\cdot\tfrac{2\cdot3}{2} = 2 + 6 + 9 = 17`}</MB> },
            ]}
          />
          <p>The count does not depend on the number of samples N, so a GMM is still a <strong>parametric</strong> model.</p>
          <H>Why the fit has no closed form</H>
          <p>As in Lecture 10: i.i.d. samples give a product of densities, and the log turns the product into a sum.</p>
          <Formula
            title="Log-likelihood of a GMM"
            plain="For each sample, add up the K weighted bells, take the log, then add over the samples."
            tex={t`\text{LL}(\boldsymbol\theta) = \sum_{n=1}^{N}\ln\Big(\sum_{k=1}^{K}\pi_k\,\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)\Big)`}
            symbols={[
              [t`\text{LL} = -J`, "Lecture 10 minimized the negative, J (the NLL)"],
              [t`\ln(\textstyle\sum_k\dots)`, "the trouble: a sum inside the log"],
            ]}
          />
          <p>
            With one Gaussian, the log met the exponential directly and cancelled it, leaving a simple quadratic. Here a sum stands
            between them, and <M>{t`\ln(a+b)`}</M> does not simplify. Setting the derivatives to zero no longer gives a formula for the
            parameters.
          </p>
          <Table
            head={["", "K-means", "GMM"]}
            rows={[
              ["Convex?", "no", "no: several optima"],
              ["Closed-form solution?", "no", "no"],
              ["Differentiable?", "no: discrete assignments", "yes"],
            ]}
          />
          <p>
            So gradient descent on −LL is possible for a GMM, unlike for K-means. You would need a trick to keep the weights valid,
            such as <M>{t`\boldsymbol\pi = \text{softmax}(\mathbf z)`}</M>. The next section has a better way.
          </p>
          <H>Why it is not convex</H>
          <p>
            Take a good fit <M>{t`\theta_A`}</M> with one component on each bump. Swap the names of the two components to get{" "}
            <M>{t`\theta_B`}</M>: the same density, so the same loss J. Now average the two parameter settings. Both components land in
            the middle and become identical, so the mixture collapses to one Gaussian, a worse fit. In the lecture's example J is 722 at
            both ends and 1517 halfway. A convex function can never be higher at the midpoint than at both ends, so J is not convex.
            (Lecture 4 made the same argument by swapping two ReLU neurons.)
          </p>
          <Think q="A GMM with K = 3 has reached a good optimum. How many equally good optima are there at least, just from renaming components?">
            3! = 6: every ordering of the three components describes the same density.
          </Think>
          <Remember
            items={[
              "GMM: p(x | θ) = Σₖ πₖ N(x | μₖ, Σₖ), with πₖ ≥ 0 and Σₖ πₖ = 1.",
              "πₖ is the probability that a sample comes from component k.",
              "Free parameters: (K − 1) + KD + KD(D + 1)/2. They don't grow with N.",
              "The sum inside the log blocks a closed-form solution. The problem is differentiable but not convex.",
            ]}
          />
          <Slides lecture={11} pages="3–12" />
        </>
      ),
    },
    {
      id: "em",
      title: "Fitting a mixture with EM",
      summary: "EM is K-means with soft assignments. E step: how responsible is each component for each point? M step: refit each Gaussian with those responsibilities as weights. The likelihood never goes down.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Fitting a GMM is a chicken-and-egg problem. If we knew which component made each point, we would fit one Gaussian per
            group, with Lecture 10's formulas. If we knew the Gaussians, we could work out which component probably made each point.{" "}
            <strong>Expectation-maximization</strong> (EM) alternates between the two, just as K-means alternates between assigning and
            averaging. The one change: assignments are <strong>soft</strong>. A point can belong 62% to one component and 38% to
            another.
          </p>
          <H>E step: responsibilities</H>
          <p>
            The responsibility <M>{t`\gamma_{n,k}`}</M> is the probability that component k generated the sample{" "}
            <M>{t`\mathbf x_n`}</M>, given the current parameters. It is Lecture 10's Bayes' rule with components in place of classes:
            the prior is <M>{t`\pi_k`}</M>, the likelihood is component k's bell at <M>{t`\mathbf x_n`}</M>.
          </p>
          <Formula
            title="Responsibility (E step)"
            plain="Component k's share of the total density at the point: its own weighted bell height, divided by the sum of all weighted bell heights."
            tex={t`\gamma_{n,k} = \frac{\pi_k\,\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{\sum_{j=1}^{K}\pi_j\,\mathcal N(\mathbf x_n\mid\boldsymbol\mu_j,\boldsymbol\Sigma_j)}`}
            symbols={[
              [t`\gamma_{n,k}\in[0,1]`, "the soft version of K-means' r_{n,k} ∈ {0, 1}; for each n, they sum to 1 over k"],
              [t`\text{denominator}`, "the evidence p(xₙ | θ), the mixture's density at the point"],
            ]}
          />
          <Steps
            title="By hand: x₄ = 5 with μ₁ = 5, μ₂ = 7, both variances 4, both weights 1/2"
            steps={[
              { title: "The peak height of both bells", body: <MB>{t`\frac{1}{\sqrt{2\pi\cdot4}} = 0.1995`}</MB> },
              { title: "Weighted bell heights at 5", body: <MB>{t`\begin{aligned}
\pi_1\mathcal N(5\mid5,4) &= \tfrac12\cdot0.1995\cdot e^{0} = 0.0997\\
\pi_2\mathcal N(5\mid7,4) &= \tfrac12\cdot0.1995\cdot e^{-(5-7)^2/8} = \tfrac12\cdot0.1995\cdot0.6065 = 0.0605
\end{aligned}`}</MB> },
              { title: "Evidence", body: <MB>{t`p(x_4\mid\boldsymbol\theta) = 0.0997 + 0.0605 = 0.1602`}</MB> },
              { title: "Shares", body: <MB>{t`\gamma_{4,1} = \tfrac{0.0997}{0.1602}\approx0.62,\qquad \gamma_{4,2} = \tfrac{0.0605}{0.1602}\approx0.38`}</MB> },
              { title: "Shortcut without a calculator", body: <p>Equal weights and equal variances cancel, so only the exponents matter: <M>{t`e^{0} : e^{-(5-7)^2/8} = 1 : e^{-1/2}\approx 1 : 0.61`}</M>. The share of component 1 is 1/1.61 ≈ 0.62.</p> },
            ]}
          />
          <H>M step: weighted fits</H>
          <p>
            Now hold the responsibilities fixed and maximize LL over the parameters. Each update is Lecture 10's formula, with every
            sample counted by its responsibility. First, the size of each component, its <strong>soft count</strong>:
          </p>
          <MB>{t`N_k = \sum_{n=1}^{N}\gamma_{n,k}\qquad\Big(\text{and }\textstyle\sum_k N_k = N\Big)`}</MB>
          <Formula
            title="M-step updates"
            plain="Each component's mean and covariance are weighted averages over all the samples. Its weight is its share of the soft counts."
            tex={t`\boldsymbol\mu_k = \frac{1}{N_k}\sum_n\gamma_{n,k}\mathbf x_n,\qquad \boldsymbol\Sigma_k = \frac{1}{N_k}\sum_n\gamma_{n,k}(\mathbf x_n-\boldsymbol\mu_k)(\mathbf x_n-\boldsymbol\mu_k)^\top,\qquad \pi_k = \frac{N_k}{N}`}
            symbols={[
              [t`N_k`, "soft count: how many samples component k is responsible for, in total"],
              [t`\gamma_{n,k}`, "from the E step, held fixed"],
            ]}
          />
          <Steps
            title="Where the mean update comes from"
            steps={[
              { title: "Differentiate LL with respect to μₖ", body: <><p>The derivative of ln u is u′/u, and only the term j = k contains μₖ:</p><MB>{t`\nabla_{\boldsymbol\mu_k}\text{LL} = \sum_n\frac{\pi_k\nabla_{\boldsymbol\mu_k}\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{p(\mathbf x_n\mid\boldsymbol\theta)}`}</MB></> },
              { title: "Differentiate the Gaussian", body: <><p>The derivative of <M>{t`e^u`}</M> is <M>{t`e^u`}</M> times u′. So we get the same Gaussian back, times the derivative of its exponent, which is <M>{t`\boldsymbol\Sigma_k^{-1}(\mathbf x_n-\boldsymbol\mu_k)`}</M> (in 1-D: <M>{t`(x_n-\mu_k)/\sigma_k^2`}</M>):</p><MB>{t`= \sum_n\frac{\pi_k\,\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{p(\mathbf x_n\mid\boldsymbol\theta)}\,\boldsymbol\Sigma_k^{-1}(\mathbf x_n-\boldsymbol\mu_k)`}</MB></> },
              { title: "Recognize the responsibility", body: <><MB>{t`= \sum_n\gamma_{n,k}\,\boldsymbol\Sigma_k^{-1}(\mathbf x_n-\boldsymbol\mu_k)`}</MB><p>The fraction is exactly γ. Nobody put it there on purpose: it appears by itself.</p></> },
              { title: "Set to zero and solve, with γ held fixed", body: <MB>{t`\sum_n\gamma_{n,k}(\mathbf x_n-\boldsymbol\mu_k) = \mathbf 0\ \Rightarrow\ \boldsymbol\mu_k = \frac{\sum_n\gamma_{n,k}\mathbf x_n}{\sum_n\gamma_{n,k}}`}</MB> },
            ]}
          />
          <Steps
            title="Where π_k = N_k / N comes from"
            steps={[
              { title: "The weights have a constraint", body: <p>They must sum to 1, so use Lecture 7's Lagrange recipe with one multiplier a: maximize <M>{t`\text{LL} + a\,(\sum_k\pi_k - 1)`}</M>.</p> },
              { title: "Derivative with respect to π_k", body: <><p>The bell of component k, divided by the total density, is <M>{t`\gamma_{n,k}/\pi_k`}</M>:</p><MB>{t`\sum_n\frac{\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)}{p(\mathbf x_n\mid\boldsymbol\theta)} + a = \frac{N_k}{\pi_k} + a = 0\ \Rightarrow\ N_k = -a\,\pi_k`}</MB></> },
              { title: "Find a", body: <p>Add this over all k. The left side sums to N, the weights sum to 1, so <M>{t`N = -a`}</M>.</p> },
              { title: "Insert", body: <MB>{t`N_k = N\pi_k\ \Rightarrow\ \pi_k = \frac{N_k}{N}`}</MB> },
            ]}
          />
          <p>
            Holding γ fixed matters. The responsibilities themselves depend on the means, so without freezing them this would not be
            a solution, only an equation with μₖ on both sides. That is why EM has to iterate.
          </p>
          <H>The whole loop on Lecture 10's points</H>
          <Steps
            title="EM for a GMM"
            steps={[
              { title: "1. Initialize", body: <p>Choose starting values for the weights, means and covariances, at random or from a K-means run.</p> },
              { title: "2. E step", body: <p>Compute every responsibility with the current parameters.</p> },
              { title: "3. M step", body: <p>Compute the soft counts, then the new means, covariances and weights.</p> },
              { title: "4. Repeat 2 and 3", body: <p>Stop when LL barely changes. The result depends on the start.</p> },
            ]}
          />
          <p>
            On the points 0, 1, 2, 5, 7, starting from means 5 and 7, variances 4 and weights 1/2. K-means' first update moved its
            centroids to 2 and 7. EM's first update gives 2.25 and 5.28, because every point pulls on both means.
          </p>
          <Table
            head={["point x", "0", "1", "2", "5", "7", "sum"]}
            rows={[
              [<M>{t`\gamma_{n,1}`}</M>, "0.953", "0.924", "0.881", "0.622", "0.378", "3.758"],
              [<M>{t`\gamma_{n,1}\cdot x_n`}</M>, "0", "0.924", "1.762", "3.112", "2.643", "8.441"],
            ]}
          />
          <p>
            Each γ is computed like the one for x = 5 above. The first sum is the soft count N₁. The new mean is{" "}
            <M>{t`\mu_1 = 8.441/3.758 = 2.25`}</M> and the new weight <M>{t`\pi_1 = 3.758/5 = 0.75`}</M>. Component 2 gets the
            remaining shares. Repeating this gives:
          </p>
          <Table
            head={["After iteration", "means", "variances", "weights", "LL"]}
            rows={[
              ["start", "5, 7", "4, 4", "0.5, 0.5", "−16.57"],
              ["1", "2.25, 5.28", "5.20, 4.72", "0.75, 0.25", "−11.79"],
              ["3", "1.92, 5.88", "4.15, 2.49", "0.73, 0.27", "−11.44"],
              ["5", "1.41, 6.17", "2.14, 0.98", "0.67, 0.33", "−10.63"],
              ["8", "1.00, 6.00", "0.67, 1.00", "0.60, 0.40", "−9.85"],
            ]}
          />
          <p>
            It ends with the same two groups as K-means, {"{0, 1, 2}"} and {"{5, 7}"}, but it also reports each group's spread (2/3
            and 1) and share (3/5 and 2/5).
          </p>
          <PyCell
            title="EM from scratch, matching the table"
            code={py`
import numpy as np
x = np.array([0, 1, 2, 5, 7.0])
mu, var, pi = np.array([5, 7.0]), np.array([4, 4.0]), np.array([0.5, 0.5])

def weighted(x):   # pi_k N(x_n | mu_k, var_k), shape (N, K)
    return pi * np.exp(-(x[:, None] - mu)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)

for it in range(1, 9):
    w = weighted(x)
    g = w / w.sum(axis=1, keepdims=True)                     # E step
    Nk = g.sum(axis=0)                                       # M step
    mu = (g * x[:, None]).sum(axis=0) / Nk
    var = (g * (x[:, None] - mu)**2).sum(axis=0) / Nk
    pi = Nk / len(x)
    LL = np.log(weighted(x).sum(axis=1)).sum()
    print(it, mu.round(2), var.round(2), pi.round(2), "LL", LL.round(2))
`}
          />
          <H>Why EM rather than gradient descent</H>
          <p>
            Each step is a formula, so there is <strong>no learning rate</strong> to tune. No step ever{" "}
            <strong>decreases the likelihood</strong>. The constraints on the weights hold automatically: soft counts are
            non-negative and add up to N. And it often needs fewer iterations. It can still stop at a local optimum.
          </p>
          <Callout kind="exam">
            Exam practice (2 points): EM has converged. Every sample is copied, giving 2N samples, and one more iteration runs. What
            changes? Each copy has the same x, so it gets the same responsibilities. Every sum over n doubles: the numerators,{" "}
            <M>{t`N_k`}</M>, and N. The factors of 2 cancel in <M>{t`\boldsymbol\mu_k`}</M>, <M>{t`\boldsymbol\Sigma_k`}</M> and{" "}
            <M>{t`\pi_k = 2N_k/2N`}</M>. Answer (A): no parameter changes.
          </Callout>
          <Think q="In the E step, one point gets responsibilities (0.5, 0.5). Where does that point lie if both components have equal weights and equal covariances?">
            Halfway between the two means, more precisely at equal distance from both: both bells have the same height there.
          </Think>
          <Remember
            items={[
              "E step: γₙₖ = component k's weighted bell at xₙ, divided by the sum over all components. It is a posterior, by Bayes' rule.",
              "M step: Nₖ = Σₙ γₙₖ; the mean and covariance are γ-weighted averages divided by Nₖ; πₖ = Nₖ/N.",
              "No learning rate, the likelihood never decreases, the constraints hold by themselves; but the result depends on the start.",
              "The updates are closed-form only because γ is held fixed.",
            ]}
          />
          <Slides lecture={11} pages="13–24, 57" />
        </>
      ),
    },
    {
      id: "gmm-practice",
      title: "Using mixtures: K-means, classification, sampling, failure",
      summary: "K-means is EM with hard assignments. A fitted GMM can cluster, classify and generate data. Maximum likelihood can fail by shrinking a component onto a single point.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            K-means returns only groups. A GMM returns a full density, which can do much more. It also shows, for the first time in
            the course, maximum likelihood rewarding a clearly useless answer. That failure motivates the Bayesian view in the next
            section.
          </p>
          <H>K-means is a special case</H>
          <Table
            head={["", "K-means", "GMM with EM"]}
            rows={[
              ["E step", "r ∈ {0, 1}: nearest centroid", "γ ∈ [0, 1]: responsibility"],
              ["M step, mean", "mean of the assigned samples", "weighted mean of all samples"],
              ["also learns", "nothing else", "covariances Σₖ and weights πₖ"],
            ]}
          />
          <p>
            Fix every covariance to the same <M>{t`\sigma^2\mathbf I`}</M> and let <M>{t`\sigma^2`}</M> shrink to 0. The bells become so
            narrow that even a slightly nearer mean takes almost the whole share: the responsibilities turn into 0 and 1, and EM
            becomes K-means.
          </p>
          <p>
            The difference matters when groups are not round. On well-separated round groups both methods find them. On two elongated
            groups that cross, only the GMM recovers them, because it learns each group's shape while K-means knows only centroids.
          </p>
          <p>
            K-means converges much faster, so the usual recipe is to run K-means first and start EM from its result. That is
            scikit-learn's default. Both can stop at a local optimum, and both need K chosen for them.
          </p>
          <CodeWalk
            title="A GMM in scikit-learn"
            code={py`
from sklearn.mixture import GaussianMixture
X = [[0], [1], [2], [5], [7]]
gm = GaussianMixture(n_components=2, random_state=0).fit(X)
print(gm.means_.ravel().round(2))          # [1. 6.]
print(gm.covariances_.ravel().round(2))    # [0.67 1.  ]
print(gm.weights_.round(2))                # [0.6 0.4]
print(gm.predict_proba([[3.0]]).round(2))  # [[0.89 0.11]]
`}
            steps={[
              { line: 3, say: <><code>n_components</code> is K. <code>fit</code> runs EM, starting from K-means.</> },
              { line: [4, 6], say: <>The fitted means, variances and mixing coefficients: the same as our hand-written EM.</> },
              { line: 7, say: <><code>predict_proba</code> is the E step for a new point: the responsibilities of x = 3. K-means would put it wholly in the first cluster.</> },
            ]}
          />
          <PyCell
            title="Run it"
            code={py`
from sklearn.mixture import GaussianMixture
X = [[0], [1], [2], [5], [7]]
gm = GaussianMixture(n_components=2, random_state=0).fit(X)
print(gm.means_.ravel().round(2), gm.covariances_.ravel().round(2), gm.weights_.round(2))
print(gm.predict_proba([[3.0]]).round(2))
print(gm.score_samples([[3.0]]))   # ln p(x), not a probability
`}
          />
          <H>Classification: one GMM per class</H>
          <p>
            With labels, fit one density to each class and use Bayes' rule, as in Lecture 10:{" "}
            <M>{t`\hat y = \arg\max_k\,p(\mathbf x\mid y_k)\,P(y_k)`}</M>. Replacing each single Gaussian by a two-component GMM changes
            the numbers for the 5.0 cm petal, but not the decision:
          </p>
          <Table
            head={["", "setosa", "versicolor", "virginica"]}
            rows={[
              ["GMM: likelihood × prior", "0.000", "0.070", "0.236"],
              ["GMM: posterior", "0%", "23%", "77%"],
              ["one Gaussian: likelihood × prior", "0.000", "0.081", "0.146"],
              ["one Gaussian: posterior", "0%", "36%", "64%"],
            ]}
          />
          <Callout kind="exam">
            Exam practice (3 points): a classifier fits one GMM per class. <code>score_samples</code> returns{" "}
            <M>{t`\ln p(\mathbf x\mid y_k)`}</M>, stored in <code>ll</code>, and <code>prior</code> holds <M>{t`P(y_k)`}</M>. What goes
            inside the argmax? We want the largest <M>{t`p(\mathbf x\mid y_k)P(y_k)`}</M>. The log keeps the order and turns the product
            into a sum, so it is <code>ll + np.log(prior)</code>, answer (D). <code>ll + prior</code> mixes a log with a plain
            probability, and <code>ll * prior</code> multiplies a log.
          </Callout>
          <H>Generating data</H>
          <p>
            To sample from a GMM, replay its story: pick a component with probability <M>{t`\pi_k`}</M>, then draw from its Gaussian. A
            model of p(x) that we can sample from is called <strong>generative</strong>. With enough components, a GMM can
            approximate almost any continuous density.
          </p>
          <H>When maximum likelihood breaks</H>
          <p>
            Take the five points again, with a poor start: component 1 sits on the point 5 and component 2 covers everything. EM now
            shrinks component 1 onto that single point. Its standard deviation goes 0.7, 0.55, 0.26, 2.7 · 10⁻⁶, and LL{" "}
            <em>climbs past the good fit's</em>.
          </p>
          <p>
            Why is that rewarded? A Gaussian's peak height is <M>{t`1/(\sqrt{2\pi}\,\sigma_1)`}</M>, so the density at 5 grows without
            bound as <M>{t`\sigma_1\to0`}</M>. The other four points would normally punish such a narrow bell, but component 2 still
            gives them a reasonable density. So LL has no maximum at all: it is a <strong>singularity</strong>. In practice a small
            floor on the variance keeps LL finite (scikit-learn adds 10⁻⁶).
          </p>
          <Think q="Could a single Gaussian (K = 1) fall into the same trap on these five points?">
            No. With one component, shrinking onto 5 makes the density at the other four points collapse towards 0, and their log goes
            to −∞ far faster than the gain at 5. The trap needs another component to cover the rest.
          </Think>
          <Remember
            items={[
              "K-means = EM with hard assignments: the limit of a shared, fixed variance σ² → 0.",
              "A GMM learns shape (Σₖ) and share (πₖ), not only centres. K-means is faster and gives a good start.",
              "Classify with one density per class: argmax of ln p(x | yₖ) + ln P(yₖ).",
              "Sampling: pick k with probability πₖ, then draw from component k.",
              "Singularity: a component shrinking onto one point sends LL to infinity. Fix: a variance floor, or a prior.",
            ]}
          />
          <Slides lecture={11} pages="25–32, 59" />
        </>
      ),
    },
    {
      id: "bayesian",
      title: "Bayesian estimation: a distribution over parameters",
      summary: "Start with a prior belief over θ, update it with the data by Bayes' rule, and predict by averaging over all θ. The posterior's peak (MAP) is a regularized fit: weight decay is a Gaussian prior.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Maximum likelihood trusts the data alone. That has three weaknesses: it can break (the spike), it overfits small data sets
            (three other points would give a very different mean), and it returns one number with no hint of how sure we are.{" "}
            <strong>Bayesian estimation</strong> fixes all three by treating the unknown parameter itself as uncertain.
          </p>
          <H>Three ingredients</H>
          <p>
            The <strong>prior</strong> <M>{t`p(\boldsymbol\theta)`}</M> says which parameter values are plausible before seeing any
            data. A strong prior allows only a few values; a weak prior allows many. The <strong>likelihood</strong>{" "}
            <M>{t`p(\mathbf X\mid\boldsymbol\theta)`}</M> says how well each parameter value explains the data, as before. The{" "}
            <strong>posterior</strong> <M>{t`p(\boldsymbol\theta\mid\mathbf X)`}</M> combines them: what we believe after seeing the
            data.
          </p>
          <Formula
            title="Posterior over the parameters"
            plain="Belief after the data is proportional to how well the parameter explains the data, times how plausible it was beforehand."
            tex={t`p(\boldsymbol\theta\mid\mathbf X) = \frac{p(\mathbf X\mid\boldsymbol\theta)\,p(\boldsymbol\theta)}{p(\mathbf X)},\qquad p(\mathbf X) = \int p(\mathbf X\mid\boldsymbol\theta')\,p(\boldsymbol\theta')\,d\boldsymbol\theta'`}
            symbols={[
              [t`p(\mathbf X)`, "the evidence: the same for all θ, so it only rescales. You can ignore it when looking for the peak"],
              [t`p(\boldsymbol\theta\mid\mathbf X)`, "a whole distribution over θ, not one value"],
            ]}
          />
          <H>The lecture's example</H>
          <p>
            The points are 1, 2 and 6, drawn from a Gaussian whose variance σ² = 4 is known. Only the mean μ is unknown. Earlier work
            suggests that μ is near 0, so the prior is <M>{t`\mathcal N(\mu\mid\mu_0 = 0,\ \sigma_0^2 = 4)`}</M>.
          </p>
          <Steps
            title="The posterior by hand"
            steps={[
              { title: "Maximum likelihood, for comparison", body: <MB>{t`\hat\mu_{\text{MLE}} = \tfrac{1+2+6}{3} = 3`}</MB> },
              { title: "Likelihood times prior", body: <><p>Every factor is a Gaussian with variance 4, so its exponent is divided by 2 · 4 = 8. Multiplying exponentials adds the exponents:</p><MB>{t`p(\mu\mid\mathbf X)\propto\exp\!\Big(-\tfrac18\big[\underbrace{(\mu-0)^2}_{\text{prior}} + \underbrace{(1-\mu)^2 + (2-\mu)^2 + (6-\mu)^2}_{\text{data}}\big]\Big)`}</MB></> },
              { title: "See the prior as an extra data point", body: <p>The prior's term looks just like the others. Because its variance equals the data's (both 4), it acts exactly like <strong>one additional sample at 0</strong>.</p> },
              { title: "Multiply out the bracket", body: <><MB>{t`4\mu^2 - 18\mu + 41 = 4(\mu - 2.25)^2 + \text{const}`}</MB><p>Check: <M>{t`4(\mu-2.25)^2 = 4\mu^2 - 18\mu + 20.25`}</M>. The leftover constant doesn't depend on μ.</p></> },
              { title: "Read off the Gaussian", body: <><MB>{t`\exp\!\Big(-\frac{4(\mu-2.25)^2}{8}\Big) = \exp\!\Big(-\frac{(\mu-2.25)^2}{2\cdot1}\Big)`}</MB><p>A Gaussian with mean 2.25 and variance 1.</p></> },
              { title: "The shortcut", body: <MB>{t`\mu_N = \tfrac{0 + 1 + 2 + 6}{4} = 2.25,\qquad \sigma_N^2 = \tfrac{\sigma^2}{4} = 1`}</MB> },
              { title: "Read it", body: <p>The posterior is <M>{t`\mathcal N(\mu\mid2.25,\,1)`}</M>: pulled from the data's 3 towards the prior's 0, and narrower than the prior (variance 1 instead of 4).</p> },
            ]}
          />
          <Callout kind="note">
            If the two variances differ, the general rule (Bishop 2.3.6) adds up precisions, the inverse variances:{" "}
            <M>{t`\frac1{\sigma_N^2} = \frac1{\sigma_0^2} + \frac N{\sigma^2}`}</M> and{" "}
            <M>{t`\mu_N = \sigma_N^2\big(\frac{\mu_0}{\sigma_0^2} + \frac{\sum_n x_n}{\sigma^2}\big)`}</M>. Check:{" "}
            <M>{t`\frac14 + \frac34 = 1`}</M> and <M>{t`\mu_N = 1\cdot(0 + \frac94) = 2.25`}</M> ✓. The slides only show the equal-variance
            case.
          </Callout>
          <H>Predicting a new sample</H>
          <p>
            MLE plugs its one estimate into the model as if it were the truth: <M>{t`\mathcal N(x\mid3,\,4)`}</M>. The Bayesian
            prediction commits to no single value. It averages the predictions of <em>all</em> parameter values, weighted by how
            plausible each one is:
          </p>
          <Formula
            title="Bayesian prediction"
            plain="Ask every possible parameter setting for its prediction, and average the answers with the posterior as weights."
            tex={t`p(\mathbf x\mid\mathbf X) = \int p(\mathbf x\mid\boldsymbol\theta)\,p(\boldsymbol\theta\mid\mathbf X)\,d\boldsymbol\theta`}
            symbols={[
              [t`p(\mathbf x\mid\boldsymbol\theta)`, "the density of x if θ were the truth"],
              [t`p(\boldsymbol\theta\mid\mathbf X)`, "how plausible that θ is, given the data"],
            ]}
          />
          <p>
            Here the result is <M>{t`\mathcal N(x\mid2.25,\ 4+1)`}</M>. A new x is "some μ plus noise". The two are independent, so their
            variances add up: 1 from our uncertainty about μ, 4 from the randomness of the data. The prediction is wider than MLE's, which is honest after only three samples. A closed form like
            this is rare in general.
          </p>
          <H>One number after all: the MAP estimate</H>
          <p>
            The full posterior is expensive. If we need just one value, take its peak, the <strong>maximum a posteriori</strong> (MAP)
            estimate. Take the log and flip the sign, as for the NLL:
          </p>
          <MB>{t`-\ln\big[p(\mathbf X\mid\boldsymbol\theta)\,p(\boldsymbol\theta)\big] = \underbrace{-\ln p(\mathbf X\mid\boldsymbol\theta)}_{J(\boldsymbol\theta)} - \ln p(\boldsymbol\theta)`}</MB>
          <Formula
            title="MAP estimate"
            plain="The usual loss, plus a penalty for parameters that the prior finds implausible."
            tex={t`\hat{\boldsymbol\theta}_{\text{MAP}} = \arg\max_{\boldsymbol\theta}\,p(\mathbf X\mid\boldsymbol\theta)\,p(\boldsymbol\theta) = \arg\min_{\boldsymbol\theta}\big[J(\boldsymbol\theta) - \ln p(\boldsymbol\theta)\big]`}
            symbols={[
              [t`J(\boldsymbol\theta)`, "the negative log-likelihood"],
              [t`-\ln p(\boldsymbol\theta)`, "the penalty from the prior"],
            ]}
          />
          <Steps
            title="A Gaussian prior is weight decay"
            steps={[
              { title: "Take the prior N(θ | 0, σ₀² I)", body: <><p>It is a constant times <M>{t`e^{-\|\boldsymbol\theta\|^2/(2\sigma_0^2)}`}</M>. The log removes the exponential:</p><MB>{t`-\ln p(\boldsymbol\theta) = \frac{\|\boldsymbol\theta\|_2^2}{2\sigma_0^2} + \text{const}`}</MB></> },
              { title: "Compare with Lecture 4's L2 penalty", body: <MB>{t`\frac{\lambda}{2}\|\boldsymbol\theta\|_2^2\quad\Rightarrow\quad\lambda = \frac{1}{\sigma_0^2}`}</MB> },
              { title: "Read it", body: <p>A narrow prior (small σ₀²) means a large λ: strong regularization towards 0. A very wide prior means λ ≈ 0: plain maximum likelihood.</p> },
            ]}
          />
          <p>
            In the example, the MAP estimate is 2.25, because a Gaussian's peak is at its mean. As N grows, the posterior usually
            narrows to a spike at the MLE: the data outvotes the prior.
          </p>
          <PyCell
            title="Check the posterior on a grid"
            code={py`
import numpy as np
x = np.array([1, 2, 6.0]); s2 = 4.0
mu = np.linspace(-10, 15, 25001)
log_prior = -mu**2 / (2 * 4)
log_lik = -((x[:, None] - mu)**2).sum(axis=0) / (2 * s2)
for name, lp in [("likelihood only", log_lik), ("posterior", log_lik + log_prior)]:
    p = np.exp(lp - lp.max()); p /= p.sum()
    mean = (mu * p).sum()
    print(name, " peak", mu[p.argmax()].round(2), " mean", mean.round(2), " var", ((mu - mean)**2 * p).sum().round(2))
`}
          />
          <Callout kind="exam">
            Exam practice (4 points): samples 3, 5, 10 with known variance 4. The prior says μ is between 0 and 4, every value equally
            likely. Where is the posterior's peak? The likelihood peaks at the sample mean, 6, but the prior is 0 there, so the
            posterior is 0 there too. Inside [0, 4] the prior is constant, so the posterior follows the likelihood, which is still
            rising towards 6. Its highest point in the allowed range is the edge: <strong>μ = 4</strong>, answer (B).
          </Callout>
          <Think q="You have 10 samples and a prior centred far from the truth. Later you have 10 million samples. Does the bad prior still hurt?">
            Barely. The likelihood is a product over all samples and becomes extremely sharp, so it overwhelms the prior. The
            exception is a prior that is exactly 0 at the truth, as in the exam question: no amount of data can bring that value back.
          </Think>
          <Remember
            items={[
              "Posterior ∝ likelihood × prior, now over the parameters. It lies between the prior and the data.",
              "Example: data 1, 2, 6 with σ² = 4 and prior N(0, 4) → posterior N(2.25, 1), while the MLE is 3.",
              "Bayesian prediction averages over all θ, so it is wider: N(2.25, 4 + 1) against MLE's N(3, 4).",
              "MAP = argmin [J(θ) − ln p(θ)]. A Gaussian prior is the L2 penalty with λ = 1/σ₀².",
              "The prior matters for small N and fades as N grows, unless it is exactly 0 somewhere.",
            ]}
          />
          <Slides lecture={11} pages="33–41, 60" />
        </>
      ),
    },
    {
      id: "parzen",
      title: "Parzen windows: density without a family",
      summary: "Put a kernel on every data point and average. There is nothing to fit, but the width h must be tuned: too narrow overfits, too wide underfits. It needs all the data, and far more of it in high dimensions.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            A GMM is flexible, but it still assumes a family, and the family can be wrong. <strong>Kernel density estimation</strong>{" "}
            (KDE), also called Parzen windows, assumes none. It lets the data points themselves form the density.
          </p>
          <H>From a histogram to a sliding window</H>
          <p>
            A histogram counts points in bins whose positions are fixed in advance. Instead, centre a window of width h on the place x
            you are asking about, and count the points inside:
          </p>
          <MB>{t`\hat p(x) = \frac{\text{number of points in the window}}{N\,h}`}</MB>
          <Steps
            title="Points 1, 2, 6 with h = 3"
            steps={[
              { title: "p̂(1.5)", body: <p>The window runs from 0 to 3 and contains 1 and 2: <M>{t`\hat p(1.5) = \frac{2}{3\cdot3} = \frac29\approx0.22`}</M>.</p> },
              { title: "p̂(3)", body: <p>The window runs from 1.5 to 4.5 and contains only 2: <M>{t`\hat p(3) = \frac19\approx0.11`}</M>.</p> },
              { title: "p̂(4)", body: <p>The window runs from 2.5 to 5.5 and is empty: <M>{t`\hat p(4) = 0`}</M>.</p> },
            ]}
          />
          <H>The same thing, seen from the points</H>
          <p>
            The point <M>{t`x_n`}</M> is in the window around x exactly when x is in the window around <M>{t`x_n`}</M>. So we can just as
            well put a box on every data point and average the boxes. That view generalizes: replace the box with any small density, a{" "}
            <strong>kernel</strong>.
          </p>
          <Formula
            title="Parzen estimate (KDE)"
            plain="Put one small bump on every data point and average the bumps."
            tex={t`\hat p(x) = \frac1N\sum_{n=1}^{N}k(x, x_n),\qquad k\ge0,\quad\int k(x,x_n)\,dx = 1`}
            symbols={[
              [t`k(x,x_n) = 1/h\ \text{if}\ |x-x_n|\le h/2`, "the box kernel of width h (0 otherwise)"],
              [t`k(x,x_n) = \mathcal N(x\mid x_n, h^2)`, "the Gaussian kernel: smooth, with standard deviation h (in D dimensions, covariance h²I)"],
            ]}
          />
          <p>Every kernel has area 1, so their average has area 1 too: p̂ is automatically a valid density.</p>
          <Steps
            title="Gaussian kernel by hand: points 1, 2, 6 with h = 1, at x = 2"
            steps={[
              { title: "The peak height of every bump", body: <MB>{t`\frac{1}{\sqrt{2\pi}\,h} = 0.399`}</MB> },
              { title: "Each bump's height at x = 2", body: <MB>{t`\begin{aligned}
\text{from }1:&\quad 0.399\cdot e^{-(2-1)^2/2} = 0.242\\
\text{from }2:&\quad 0.399\cdot e^{0} = 0.399\\
\text{from }6:&\quad 0.399\cdot e^{-(2-6)^2/2} = 0.0001
\end{aligned}`}</MB> },
              { title: "Average", body: <MB>{t`\hat p(2) = \frac{0.242 + 0.399 + 0.0001}{3}\approx0.214`}</MB> },
            ]}
          />
          <Callout kind="mistake">
            This is not Lecture 8's kernel. An SVM kernel measures the similarity of two points. A Parzen kernel is a density and must
            have area 1.
          </Callout>
          <ParzenWidget />
          <Callout kind="exam">
            Exam practice (3 points): a Gaussian KDE with h = 1 on the samples 1, 2, 6 gets a fourth sample at 10. What does the new
            curve look like? There is a new bump at 10, and since N goes from 3 to 4, <strong>every old bump shrinks to 3/4 of its
            height</strong>. The bumps at 6 and 10 are equally high: one sample each, 0.399/4 ≈ 0.10. Answer (C). The trap (A) and (D) keep
            the old bumps at full height, so their area is more than 1. Tick the fourth sample in the widget to see it.
          </Callout>
          <H>Choosing the width h</H>
          <p>
            The width does what capacity did in Lecture 2. On the lecture's two-bump data, h = 1.6 is <strong>too wide</strong>: the two
            bumps blur into one, whichever data set you draw. That is underfitting, high bias. h = 0.06 is <strong>too narrow</strong>:
            one spike per data point, completely different for every data set. That is overfitting, high variance. h = 0.45 looks about
            right.
          </p>
          <p>
            You can't choose h by the training log-likelihood: it rises without limit as h shrinks, because each point sits at the top
            of its own spike (the same failure as the GMM's singularity). Use a <strong>held-out</strong> set, as for any
            hyperparameter: there, spikes miss the new points and are punished. In the lecture the held-out log-likelihood peaks at
            h ≈ 0.36. The same recipe picks K for a GMM. The kernel's shape (Gaussian, box, triangular, Epanechnikov) matters much less
            than its width.
          </p>
          <H>Parametric or non-parametric?</H>
          <Table
            head={["", "Parametric (e.g. GMM)", "Non-parametric (Parzen)"]}
            rows={[
              ["assumes a family", "yes", "no"],
              ["stores", "the parameters", "all N data points"],
              ["fitting", "optimization, e.g. EM", "just store the data"],
              ["evaluating p̂(x)", "fast", "slow for large N"],
              ["hyperparameters", "e.g. K", "kernel type, width h"],
              ["weak spot", "a wrong family", "high D: needs far more data"],
            ]}
          />
          <p>
            "Non-parametric" does not mean "no hyperparameters", since h must still be chosen. It means that the model's size is not fixed
            in advance: it grows with the data.
          </p>
          <PyCell
            title="Training likelihood rewards tiny h, held-out likelihood doesn't"
            code={py`
import numpy as np
rng = np.random.default_rng(0)
def draw(N):                                    # two bumps, at -2 and 2
    return np.where(rng.random(N) < 0.6, rng.normal(-2, 0.7, N), rng.normal(2, 0.7, N))
train, held = draw(60), draw(2000)

def mean_LL(x, h):                              # average ln p-hat(x)
    z = (x[:, None] - train) / h
    p = np.exp(-z**2 / 2).mean(axis=1) / (h * np.sqrt(2 * np.pi))
    return np.log(p + 1e-300).mean()

for h in (0.03, 0.1, 0.3, 0.5, 1.0, 2.0):
    print(f"h={h:<5} train {mean_LL(train, h):6.2f}   held-out {mean_LL(held, h):6.2f}")
`}
          />
          <Think q="Why is a Parzen estimate slow to evaluate, while a GMM is fast?">
            Each p̂(x) sums one kernel per training point, so N terms. A GMM sums K terms, and K is small and fixed.
          </Think>
          <Remember
            items={[
              "p̂(x) = (1/N) Σₙ k(x, xₙ): one kernel per point, averaged. With a box: points in the window / (N h).",
              "Adding a sample rescales every old bump by N/(N + 1), because the area stays 1.",
              "h too small: overfitting, high variance. h too large: underfitting, high bias.",
              "Choose h by the held-out log-likelihood. The training one always prefers h → 0.",
              "No family to get wrong, but it stores all the data, is slow for large N, and suffers in high D.",
            ]}
          />
          <Slides lecture={11} pages="42–49, 58" />
        </>
      ),
    },
    {
      id: "final",
      title: "No free lunch, and the final exam",
      summary: "No algorithm is best on every problem; pick the one whose assumptions fit your data. Then: what the last lecture says about the final, and how to use the remaining time.",
      body: () => (
        <>
          <H>Which algorithm is best?</H>
          <p>
            The <strong>no-free-lunch theorem</strong> (Wolpert, 1996): averaged over <em>all possible</em> data-generating processes,
            every classification algorithm has the same error rate on points it has not seen. So none is universally better. An
            algorithm wins on the problems that match its assumptions, its inductive bias (Lecture 6), and loses on others.
          </p>
          <p>
            This is not an excuse to pick at random. Real problems are not "all possible" problems: they have structure, and knowing the
            domain tells you which assumptions fit.
          </p>
          <Table
            head={["Method", "What it assumes"]}
            rows={[
              ["linear / logistic regression", "a straight line or plane is enough"],
              ["CNN", "nearby pixels belong together; a pattern means the same anywhere in the image"],
              ["RNN", "order matters; the same rule applies at every step"],
              ["linear SVM", "a wide margin between the classes generalizes"],
              ["decision tree", "a few yes/no tests on single features"],
              ["K-means", "round groups of similar size"],
              ["GMM", "each group is an ellipse-shaped Gaussian"],
              ["Parzen windows", "nearby points have similar density, and there is enough data to see it"],
            ]}
          />
          <H>The final, from the last lecture</H>
          <Callout kind="exam">
            <ul className="tight">
              <li><strong>Friday 18 December 2026, 19:00 to 21:00.</strong> The rooms are on page 56 of the handout.</li>
              <li>On <strong>all</strong> lectures, labs and assignments.</li>
              <li>Closed book, on paper, multiple choice, <strong>no calculator</strong>.</li>
              <li>The bonus questions (up to four points) are on <strong>Lectures 1 to 5</strong>.</li>
              <li>A cheat sheet will be shared on Moodle before the exam. Check what is on it, so you know which formulas you still have to memorize.</li>
            </ul>
          </Callout>
          <p>
            The instructor's advice: aim to understand, not to memorize. Redo the derivations, the examples by hand, and the exam
            practice slides of Lectures 7 to 11, and revisit the labs. The exam practice questions are all in the{" "}
            <a href="#/exam">mock exam</a> under "The handout examples".
          </p>
          <H>The course in one table</H>
          <Table
            head={["Lecture", "The one idea"]}
            rows={[
              ["1", "data, model, objective, training, testing"],
              ["2", "gradient descent, and choosing with a validation set"],
              ["3", "linear and logistic regression"],
              ["4", "neural networks and backpropagation"],
              ["5", "making deep nets work in practice; convolutions"],
              ["6", "recurrent networks and attention"],
              ["7", "SVMs: the maximum margin"],
              ["8", "kernels: non-linear SVMs"],
              ["9", "trees, forests, boosting"],
              ["10", "K-means, fitting one Gaussian"],
              ["11", "mixtures, Bayesian estimation, Parzen windows"],
            ]}
          />
          <Think q="A colleague says: 'Deep networks win every competition, so the no-free-lunch theorem must be wrong.' What is the flaw?">
            The theorem averages over all possible data-generating processes, most of them without any structure. Competitions use
            real-world data such as images and text, whose structure fits a deep network's assumptions. On tabular data, tree ensembles
            are often ahead (Lecture 9).
          </Think>
          <Remember
            items={[
              "No free lunch: averaged over all possible problems, all classifiers are equally good on unseen points.",
              "So choose by assumptions: which inductive bias fits the data?",
              "The final covers everything, without a calculator. The bonus questions are on Lectures 1–5.",
            ]}
          />
          <Slides lecture={11} pages="50–56" />
        </>
      ),
    },
  ],
};
