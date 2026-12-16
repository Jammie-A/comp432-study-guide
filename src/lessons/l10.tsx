import { Callout, Remember, CodeWalk, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { KMeansHandDiagram } from "../components/diagrams";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture10: Lecture = {
  id: "l10",
  number: 10,
  title: "Unsupervised learning: K-means and Gaussians",
  sections: [
    {
      id: "clustering",
      title: "Learning without labels: clustering and K-means",
      summary: "With no labels we can still find structure. K-means groups the points into K clusters by repeating two steps: assign each point to its nearest centroid, then move each centroid to the mean of its points.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Every lecture so far had labels: a data set of pairs <M>{t`(\mathbf x_n, y_n)`}</M>, and a model that learns to predict y
            from x. That is <strong>supervised</strong> learning, learning from examples. Labels are expensive, though: someone has to
            name every flower, mark every e-mail as spam, draw every tumour outline. Unlabelled data is cheap and everywhere. In{" "}
            <strong>unsupervised</strong> learning the data set is only <M>{t`\mathcal D = \{\mathbf x_1,\dots,\mathbf x_N\}`}</M>, and
            the goal is to learn its <strong>structure</strong>: which points form groups, where the data is dense, or a smaller
            representation of it.
          </p>
          <p>
            The lecture covers two of the three flavours. <strong>Clustering</strong> groups similar samples (this section and the next
            two). <strong>Density estimation</strong> models where the data comes from (the rest of the lecture, and Lecture 11).
            Feature transformation, such as dimensionality reduction, is not in the course.
          </p>
          <H>What clustering asks for</H>
          <p>
            Take the 150 iris flowers, but throw the species away: only petal length and petal width are left (D = 2). Plotted, the
            points still visibly form groups. Clustering tries to recover such groups. It cannot give them names like "setosa"; all it
            can use is that sample n is <em>similar</em> to sample n′, which needs a notion of <strong>distance</strong>.
          </p>
          <H>Which distance?</H>
          <p>
            Several distances are in use. For two points A and B that differ by 3 in one coordinate and by 4 in the other:
          </p>
          <Table
            head={["Distance", "Formula", "A to B"]}
            rows={[
              ["Euclidean (straight line)", <M>{t`\sqrt{\textstyle\sum_d (x_d - x'_d)^2}`}</M>, "√(9 + 16) = 5"],
              ["squared Euclidean (K-means)", <M>{t`\textstyle\sum_d (x_d - x'_d)^2`}</M>, "25"],
              ["Manhattan (along the grid)", <M>{t`\textstyle\sum_d |x_d - x'_d|`}</M>, "3 + 4 = 7"],
              ["Minkowski, p = 3", <M>{t`\big(\textstyle\sum_d |x_d - x'_d|^p\big)^{1/p}`}</M>, "(27 + 64)^(1/3) ≈ 4.50"],
            ]}
          />
          <p>
            Minkowski is the general family: p = 2 gives Euclidean and p = 1 gives Manhattan. K-means uses the{" "}
            <strong>squared</strong> Euclidean distance, which ranks points in the same order as the Euclidean one (squaring a
            non-negative number keeps the order) but is easier to differentiate.
          </p>
          <H>The K-means algorithm</H>
          <p>
            K-means describes each cluster by one point, its <strong>centroid</strong> (its centre). It needs one hyperparameter: the
            number of clusters K.
          </p>
          <Steps
            title="K-means, step by step"
            steps={[
              { title: "1. Choose K", body: <p>A hyperparameter: you decide it before running (iris: K = 3).</p> },
              { title: "2. Initialize", body: <p>Place the K centroids at K samples chosen at random.</p> },
              { title: "3. Assign", body: <p>Put every point in the cluster of its <strong>closest</strong> centroid.</p> },
              { title: "4. Update", body: <p>Move every centroid to the <strong>average</strong> of the points in its cluster.</p> },
              { title: "5. Repeat 3 and 4", body: <p>Stop when the assignments no longer change; then the centroids no longer move either.</p> },
            ]}
          />
          <p>
            To see progress, measure the loss <M>{t`J`}</M>: the sum, over all points, of the squared distance from each point to its
            own centroid. Small J means every point sits close to its centroid: compact clusters. In the lecture's iris run, J was
            about 354.5 after the first assignment, then 52.1, 31.5 and 31.4 after the next ones. The centroids stopped moving after 3
            updates, and <strong>144 of the 150 flowers</strong> ended up in the cluster of their own species, although K-means never
            saw a single label.
          </p>
          <Think q="The update step moves the centroids, so the points' distances change. Can the update step make J larger?">
            No. For a fixed assignment, the mean of a cluster is exactly the point with the smallest total squared distance to the
            cluster's points (the next section derives this). Moving each centroid to its mean can only lower J, or leave it equal.
          </Think>
          <Remember
            items={[
              "Unsupervised learning: data without labels, D = {x₁, …, x_N}; the goal is structure (groups, densities).",
              "K-means: choose K, put the centroids at random samples, then repeat: assign each point to the nearest centroid, move each centroid to its cluster's mean.",
              "It uses the squared Euclidean distance, and stops when the assignments stop changing.",
              "Loss J = the sum of each point's squared distance to its own centroid.",
            ]}
          />
          <Slides lecture={10} pages="5–13" />
        </>
      ),
    },
    {
      id: "kmeans-derivation",
      title: "Where K-means comes from: coordinate descent on J",
      summary: "K-means minimizes J over the centroids μ and the assignments r. Fixing one and optimizing the other gives exactly the two steps: nearest centroid, then cluster mean.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The two steps of K-means look like a sensible recipe, but are they the right ones? Writing the loss down and minimizing it
            shows that both steps fall out of the math. It also explains the name "K-means", why J never goes up, and why the result
            can still be a poor local minimum.
          </p>
          <H>Two sets of variables</H>
          <p>
            The <strong>centroids</strong> <M>{t`\boldsymbol\mu = [\boldsymbol\mu_1,\dots,\boldsymbol\mu_K]`}</M>, each a point in{" "}
            <M>{t`\mathbb R^D`}</M>. The <strong>assignments</strong> <M>{t`r_{n,k}\in\{0,1\}`}</M>: <M>{t`r_{n,k} = 1`}</M> if sample n
            is in cluster k, and 0 otherwise. Every sample is in exactly one cluster, so each row sums to 1:{" "}
            <M>{t`\sum_k r_{n,k} = 1`}</M>. This is one-hot encoding again, as for class labels in Lecture 3.
          </p>
          <p>
            The lecture's toy data: five points x = 0, 1, 2, 5, 7 on a line, K = 2, with centroids μ₁ = 5 and μ₂ = 7. The point x₅ = 7
            is in cluster 2, so r₅,₁ = 0 and r₅,₂ = 1.
          </p>
          <Formula
            title="The K-means objective"
            plain="Add up, over all samples, the squared distance from each sample to the centroid of its own cluster. The r's pick out the one centroid that counts for each sample."
            tex={t`\min_{r,\,\boldsymbol\mu}\ J = \sum_{n=1}^{N}\sum_{k=1}^{K} r_{n,k}\,\|\mathbf x_n - \boldsymbol\mu_k\|^2 \quad\text{s.t.}\quad r_{n,k}\in\{0,1\},\ \sum_{k} r_{n,k} = 1`}
            symbols={[
              [t`r_{n,k}`, "1 if sample n is in cluster k, else 0"],
              [t`\boldsymbol\mu_k`, "the centroid of cluster k"],
              [t`\|\mathbf x_n - \boldsymbol\mu_k\|^2`, "squared Euclidean distance"],
            ]}
          />
          <p>
            With all of 0, 1, 2 and 5 assigned to μ₁ = 5 and 7 to μ₂ = 7: J = 25 + 16 + 9 + 0 + 0 = 50.
          </p>
          <H>Why we can't just solve it</H>
          <p>
            For a <em>fixed</em> assignment r, J is a convex bowl in μ, so the best centroids are easy. So why not try every assignment
            and keep the best? Each of the N points picks one of K clusters, which gives <M>{t`K^N`}</M> assignments. For iris that is{" "}
            <M>{t`3^{150}\approx 3.7\cdot10^{71}`}</M>: hopeless.
          </p>
          <p>
            Our usual tools fail too. The <M>{t`r_{n,k}`}</M> are discrete (0 or 1), so J has no gradient with respect to them and
            gradient descent can't move them. And a discrete set is not convex, so there is no guarantee of finding the global
            minimum. We have to accept an approximate answer, possibly a local minimum.
          </p>
          <H>Coordinate descent: one group of variables at a time</H>
          <p>
            When two groups of variables are hard to optimize together but each is easy on its own, <strong>coordinate descent</strong>{" "}
            alternates: fix the first group and optimize the second, then fix the second at its new value and optimize the first, and
            repeat until nothing changes. Each step finds the best value for its own variables given the others, so{" "}
            <strong>no step can increase the objective</strong>. The result is not guaranteed to be the global optimum, though: it is
            wherever the zig-zag gets stuck.
          </p>
          <H>Problem 1: fix μ, find the best r</H>
          <p>
            With the centroids fixed, each sample's term is independent of every other sample's, so each sample can choose on its own.
            Its term is the squared distance to whichever centroid it picks, so the best choice is the <strong>nearest</strong>{" "}
            centroid. In the lecture's iris run, flower 117 is at squared distance 3.38, 1.37 and 0.26 from the three centroids; it
            joins cluster 3 and adds only 0.26 to J. This is exactly step 3 of the algorithm.
          </p>
          <H>Problem 2: fix r, find the best μ</H>
          <p>
            With the assignments fixed, J is a quadratic in each centroid, so we set the gradient to zero:
          </p>
          <Steps
            title="The best centroid"
            steps={[
              { title: "Derivative of one squared distance", body: <><p>In one coordinate, the chain rule gives <M>{t`\frac{d}{d\mu}(x - \mu)^2 = 2(x-\mu)\cdot(-1) = 2(\mu - x)`}</M>. All coordinates together:</p><MB>{t`\nabla_{\boldsymbol\mu_k}\|\mathbf x_n - \boldsymbol\mu_k\|^2 = 2(\boldsymbol\mu_k - \mathbf x_n)`}</MB></> },
              { title: "Add up the terms that contain μ_k", body: <MB>{t`\nabla_{\boldsymbol\mu_k}J = \sum_{n=1}^{N} 2\,r_{n,k}(\boldsymbol\mu_k - \mathbf x_n) = \mathbf 0`}</MB> },
              { title: "Divide by 2 and move the x terms to the right", body: <MB>{t`\boldsymbol\mu_k\sum_{n} r_{n,k} = \sum_{n} r_{n,k}\,\mathbf x_n`}</MB> },
              { title: "Divide by the count", body: <><MB>{t`\boldsymbol\mu_k^\star = \frac{\sum_n r_{n,k}\,\mathbf x_n}{\sum_n r_{n,k}}`}</MB><p>The numerator adds up the points in cluster k, the denominator counts them: the <strong>mean of cluster k</strong>. This is step 4 of the algorithm, and the reason for the name K-<em>means</em>.</p></> },
            ]}
          />
          <Callout kind="note">
            K-means is a special case of the <strong>expectation-maximization (EM)</strong> algorithm. The assignment step plays the
            role of the "E step" (here a <em>hard</em> assignment: each point fully in one cluster), the mean update the "M step".
            Lecture 11 covers the general version, where a point can belong to several clusters with some probability.
          </Callout>
          <H>K-means by hand</H>
          <p>Points 0, 1, 2, 5, 7, K = 2, starting centroids μ₁ = 5 and μ₂ = 7.</p>
          <Steps
            title="Four steps, J after each"
            steps={[
              { title: "1. Assign", body: <><p>0, 1, 2 and 5 are closer to 5; 7 is at 7.</p><MB>{t`J = 25 + 16 + 9 + 0 + 0 = 50`}</MB></> },
              { title: "2. Update", body: <><p>μ₁ = (0 + 1 + 2 + 5)/4 = 2, μ₂ = 7.</p><MB>{t`J = 4 + 1 + 0 + 9 + 0 = 14`}</MB></> },
              { title: "3. Assign", body: <><p>The point 5 switches: <M>{t`(5-2)^2 = 9 > (5-7)^2 = 4`}</M>.</p><MB>{t`J = 4 + 1 + 0 + 4 + 0 = 9`}</MB></> },
              { title: "4. Update", body: <><p>μ₁ = (0 + 1 + 2)/3 = 1, μ₂ = (5 + 7)/2 = 6.</p><MB>{t`J = 1 + 0 + 1 + 1 + 1 = 4`}</MB></> },
              { title: "5. Assign again", body: <p>Nothing changes (every point is already nearest its own centroid), so stop.</p> },
            ]}
          />
          <KMeansHandDiagram />
          <CodeWalk
            title="The same run in scikit-learn"
            code={py`
from sklearn.cluster import KMeans
X = [[0], [1], [2], [5], [7]]          # one feature per point
km = KMeans(n_clusters=2, init=[[5], [7]]).fit(X)
print(km.labels_)                      # [0 0 0 1 1]
print(km.cluster_centers_.ravel())     # [1. 6.]
print(km.inertia_)                     # 4.0
print(km.predict([[3]]))               # [0]
`}
            steps={[
              { line: 2, say: <>scikit-learn wants a 2-D array of shape (N, D), even with one feature: five rows of one column.</> },
              { line: 3, say: <><code>init</code> fixes the starting centroids to our 5 and 7, so the run matches the hand computation.</> },
              { line: 4, say: <>The assignments: the first three points in cluster 0, the last two in cluster 1.</> },
              { line: 5, say: <>The final centroids, 1 and 6.</> },
              { line: 6, say: <><code>inertia_</code> is scikit-learn's name for J: 4.</> },
              { line: 7, say: <>A new point is assigned to its nearest centroid: 3 is 2 away from 1 and 3 away from 6, so cluster 0.</> },
            ]}
          />
          <PyCell
            title="Run it"
            code={py`
from sklearn.cluster import KMeans
X = [[0], [1], [2], [5], [7]]
km = KMeans(n_clusters=2, init=[[5], [7]], n_init=1).fit(X)
print(km.labels_, km.cluster_centers_.ravel(), km.inertia_, km.predict([[3]]))
`}
          />
          <Think q="Coordinate descent never increases J. Does that mean K-means always finds the best clustering?">
            No. It means J goes down until it gets stuck, and the place where it gets stuck depends on the start. A different choice
            of starting centroids can end in a different, worse local minimum (next section).
          </Think>
          <Remember
            items={[
              "J = Σ_n Σ_k r_{n,k} ‖x_n − μ_k‖², with one-hot assignments r.",
              "Exact search is hopeless (K^N assignments) and r is discrete, so no gradient descent: use coordinate descent.",
              "Fix μ → the best r is the nearest centroid. Fix r → the best μ_k is the mean of cluster k.",
              "No step raises J, but the result can be a local minimum. K-means is a hard-assignment special case of EM.",
            ]}
          />
          <Slides lecture={10} pages="14–22" />
        </>
      ),
    },
    {
      id: "kmeans-practice",
      title: "K-means in practice: starts, choosing K, and failures",
      summary: "The starting centroids decide where K-means ends, so restart several times. Choose K at the elbow of J. K-means assumes round clusters of similar size and fails on other shapes.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The algorithm has two choices left open, where to start and how many clusters, and one built-in assumption about what a
            cluster looks like. Each can ruin a clustering without any error message, so you have to know them.
          </p>
          <H>Where to start</H>
          <p>
            Because K-means only finds a local minimum, the initial centroids largely decide where it ends up. On the lecture's data
            set of 700 points in 7 blobs, ten random starts with K = 7 ended between J ≈ 533 (the best run) and J ≈ 4853. Three remedies:
          </p>
          <ul className="tight">
            <li><strong>Random starts</strong>: random points, or random training samples (the lecture's run and the lab).</li>
            <li><strong>K-means++</strong>: picks starting centroids that are far apart with high probability. It is scikit-learn's default.</li>
            <li><strong>Restarts</strong>: run several times and keep the run with the lowest J (<code>n_init</code> in scikit-learn).</li>
          </ul>
          <H>Choosing K: the elbow method</H>
          <p>
            K is a hyperparameter, and J can't choose it for you directly: more centroids can only bring the points closer to one of
            them, so the best J keeps falling as K grows (with K = N, every point is its own centroid and J = 0). Instead, run K-means
            for several K and plot the final J against K. The curve falls steeply while each new cluster splits a real group, then
            flattens once the new clusters only split groups that belong together. Choose the K at the bend, the{" "}
            <strong>elbow</strong>. On the 7 blobs, J ≈ 26 391 at K = 2, 3414 at K = 5, then 1432, 533 and 500 at K = 6, 7 and 8: the
            drop from 7 to 8 is tiny, so choose K = 7. This is a heuristic, not a guarantee; sometimes the curve has no clear elbow.
          </p>
          <H>What K-means assumes</H>
          <Table
            head={["Advantages", "Disadvantages"]}
            rows={[
              ["simple algorithm, easy to implement", "K must be fixed in advance"],
              ["scales to large data sets", "depends on the starting centroids (local minima)"],
              ["", "assumes squared Euclidean distance is meaningful (so feature scales matter)"],
              ["", "assumes round (isotropic) clusters of similar size"],
            ]}
          />
          <p>
            The last assumption is the one that bites. Each point goes to its nearest centroid, so the border between two clusters is
            always the straight line halfway between their centroids. K-means cuts the data by distance, not by shape. The lecture's
            example has a small ellipse inside a ring-shaped outer ellipse: the two groups are obvious to the eye, but K-means with
            K = 2 can only draw one straight border, and its clusters agree with the two shapes on only 116 of 200 points.
          </p>
          <H>Beyond K-means</H>
          <ul className="tight">
            <li><strong>DBSCAN</strong> grows clusters out of dense regions, so it handles arbitrary shapes and outliers better (the lab 10 tutorial).</li>
            <li><strong>Hierarchical clustering</strong> returns a hierarchy of nested clusters instead of one flat split.</li>
            <li><strong>Fuzzy clustering</strong> lets each sample belong to every cluster with some probability, a preview of Lecture 11's Gaussian mixture models.</li>
          </ul>
          <Think q="You cluster customers by (age in years, income in dollars) with K-means. What goes wrong, and what is the fix?">
            Income differences are in the thousands, age differences in the tens, so the squared distance is almost entirely income
            and the clusters ignore age. Standardize the features first (the same reason as for the RBF kernel in Lecture 8).
          </Think>
          <Remember
            items={[
              "Different starts give different local minima: use K-means++ and several restarts (n_init), keep the lowest J.",
              "J always falls as K grows, so choose K at the elbow of the J-versus-K curve.",
              "K-means draws straight borders halfway between centroids: it assumes round clusters of similar size and fails on rings and long shapes.",
            ]}
          />
          <Slides lecture={10} pages="23–28" />
        </>
      ),
    },
    {
      id: "density",
      title: "Density estimation and maximum likelihood",
      summary: "A density p(x) describes where data comes from. From samples we estimate it; histograms fail in high dimensions, so we choose a family with a few parameters and pick the ones under which the data is most likely.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Clustering says which points belong together. Density estimation goes further: it asks how likely every possible point is.
            We assume the data was drawn from an unknown <strong>density</strong> p(x), the data-generating process, and we only see N
            samples from it. Density estimation computes an estimate <M>{t`\hat p(\mathbf x)`}</M> from those samples. With a density
            in hand you can classify (below), detect outliers (points of low density), or generate new data.
          </p>
          <H>Random variables, probabilities and densities</H>
          <p>
            A <strong>random variable</strong> takes different values by chance. A <strong>discrete</strong> one has outcomes you can
            list, such as a die roll or a class label; each outcome has a probability (1/6 for each face of a fair die).
          </p>
          <p>
            A <strong>continuous</strong> one, such as a person's height, can take any value in a range, and then any single exact
            value has probability 0. Instead it has a <strong>probability density function</strong> (PDF) p(x): a curve that is never
            negative and has total area 1. Probabilities are <em>areas</em> under it:
          </p>
          <MB>{t`p(x)\ge 0,\qquad \int_{-\infty}^{+\infty} p(x)\,dx = 1,\qquad P(A\le X\le B) = \int_A^B p(x)\,dx`}</MB>
          <p>
            For the lecture's heights, the area between 1.63 m and 1.81 m is about 0.68. A density is <strong>not</strong> a
            probability, and it can exceed 1: this one peaks at p(1.72) ≈ 4.4. That is fine, because the curve is narrow (most of it lies within 0.2 m of the
            peak), so its area is still 1.
          </p>
          <H>Expectation and variance</H>
          <p>
            The <strong>expectation</strong> (mean) is the average outcome, each outcome weighted by how likely it is:{" "}
            <M>{t`\mathbb E[X] = \sum_x x\,P(x)`}</M> for discrete X, <M>{t`\int x\,p(x)\,dx`}</M> for continuous X. The{" "}
            <strong>variance</strong> is the average squared distance from the mean, <M>{t`\operatorname{var}(X) = \mathbb E[(X - \mathbb E[X])^2]`}</M>,
            and the <strong>standard deviation</strong> is its square root.
          </p>
          <Steps
            title="One fair die"
            steps={[
              { title: "Mean", body: <MB>{t`\mathbb E[X] = \tfrac{1 + 2 + 3 + 4 + 5 + 6}{6} = 3.5`}</MB> },
              { title: "Variance", body: <MB>{t`\operatorname{var}(X) = \tfrac16\big[(2.5)^2 + (1.5)^2 + (0.5)^2 + (0.5)^2 + (1.5)^2 + (2.5)^2\big] = \tfrac{17.5}{6} = \tfrac{35}{12}\approx 2.92`}</MB> },
            ]}
          />
          <p>The heights have mean 1.72 m and standard deviation 0.09 m, so 1.63 to 1.81 is the mean ± one standard deviation.</p>
          <H>From a density to a classifier: Bayes' rule</H>
          <p>
            Suppose we estimate one density per class, <M>{t`p(\mathbf x\mid y_k)`}</M> ("the density of x given class k"), and we know
            how common each class is, <M>{t`P(y_k)`}</M>. A new observation x arrives. Bayes' rule turns these into the probability of
            each class given x:
          </p>
          <Formula
            title="Bayes' rule for classification"
            plain="How probable class k is after seeing x is proportional to how well class k explains x, times how common class k was before seeing x."
            tex={t`\underbrace{P(y_k\mid\mathbf x)}_{\text{posterior}}\ \propto\ \underbrace{p(\mathbf x\mid y_k)}_{\text{likelihood}}\ \underbrace{P(y_k)}_{\text{prior}}`}
            symbols={[
              [t`P(y_k)`, "prior: the belief before seeing x (from the training data, e.g. the class frequencies)"],
              [t`p(\mathbf x\mid y_k)`, "likelihood: how well class k explains x (one density per class)"],
              [t`P(y_k\mid\mathbf x)`, "posterior: the belief after seeing x; predict the class where it is largest"],
              [t`\propto`, "proportional to: divide the products by their sum to get probabilities"],
            ]}
          />
          <p>
            Where it comes from: the probability of "class k <em>and</em> x" can be written in two ways,{" "}
            <M>{t`P(y_k\mid\mathbf x)\,p(\mathbf x) = p(\mathbf x\mid y_k)\,P(y_k)`}</M>. Divide both sides by p(x). It is the same
            number for every class, so it never changes which class wins. To get real probabilities, divide by it:{" "}
            <M>{t`p(\mathbf x) = \sum_k p(\mathbf x\mid y_k)P(y_k)`}</M>, the sum of all the products.
          </p>
          <Steps
            title="A new iris flower with petal length 5.0 cm (one Gaussian per species)"
            steps={[
              { title: "Priors", body: <p>50 flowers of each species: 50/150 = 1/3 each.</p> },
              { title: "Likelihoods at 5.0 cm", body: <p>The height of each species' bell at 5.0 (formula in the next section). Versicolor has mean 4.26 and standard deviation 0.47: 0.242. Virginica has mean 5.55 and standard deviation 0.55: 0.438. Setosa petals are about 1.5 cm, so 5.0 cm is impossibly far: 0.000.</p> },
              { title: "Products", body: <p>0.000, 0.242/3 = 0.081, 0.438/3 = 0.146.</p> },
              { title: "Normalize", body: <p>Divide by their sum, 0.081 + 0.146 = 0.227: posteriors 0%, 0.081/0.227 = 36%, 0.146/0.227 = 64%. Predict <strong>virginica</strong>.</p> },
              { title: "What if virginica were rare?", body: <p>With priors 0.3, 0.6, 0.1: 0.242 · 0.6 = 0.145 &gt; 0.438 · 0.1 = 0.044, so predict <strong>versicolor</strong>. The prior can overturn the likelihood.</p> },
            ]}
          />
          <H>The curse of dimensionality</H>
          <p>
            The obvious first estimate of a density is a <strong>histogram</strong>: cut each feature into 10 bins and count the flowers
            in each cell. With one feature that is 10 cells, and only 1 is empty. With two features it is 10² = 100 cells, 70 of them
            empty. With three, 1000 cells and 934 empty. With all four iris features, 10⁴ cells for 150 flowers, and 9 891 are empty.
          </p>
          <p>
            The number of cells grows exponentially with D, while the number of samples does not. Most cells end up empty, so the
            histogram says "density zero" almost everywhere, even where new data will certainly appear. This is the{" "}
            <strong>curse of dimensionality</strong>: as D grows, the data becomes sparse. An MNIST image has D = 784 pixels, which would
            need 10⁷⁸⁴ cells.
          </p>
          <H>Parametric density estimation and maximum likelihood</H>
          <p>
            The way out is the same move as in Lecture 1: choose a <strong>model</strong>, a family of densities{" "}
            <M>{t`p(\mathbf x\mid\boldsymbol\theta)`}</M> described by only P parameters. A 1-D Gaussian needs just two, its mean and
            variance, where the histogram needed ten numbers. Then pick the parameters that make the observed data most likely:
          </p>
          <Formula
            title="Maximum likelihood estimation (MLE)"
            plain="Choose the parameters under which the data we actually observed has the highest probability (density)."
            tex={t`\hat{\boldsymbol\theta}_{\text{MLE}} = \arg\max_{\boldsymbol\theta}\ p(\mathbf X\mid\boldsymbol\theta)`}
            symbols={[
              [t`\mathbf X`, "the data set"],
              [t`p(\mathbf X\mid\boldsymbol\theta)`, "the likelihood: how well θ explains the data, as a function of θ"],
            ]}
          />
          <p>
            To compute the likelihood of a whole data set we assume the samples are <strong>i.i.d.</strong>: independent (no sample
            affects another) and identically distributed (all drawn from the same <M>{t`p(\mathbf x\mid\boldsymbol\theta)`}</M>).
            Independence turns the joint probability into a product:
          </p>
          <MB>{t`p(\mathbf X\mid\boldsymbol\theta) = \prod_{n=1}^{N} p(\mathbf x_n\mid\boldsymbol\theta)`}</MB>
          <p>For two dice rolls (6, 6): P = 1/6 · 1/6 = 1/36.</p>
          <Think q="Why is a density estimate useful for spotting fraud in credit-card transactions?">
            Fit p(x) to normal transactions. A new transaction where p̂(x) is very small is unlike anything seen before: flag it. No
            labelled fraud examples are needed.
          </Think>
          <Remember
            items={[
              "A density p(x) ≥ 0 has total area 1; probabilities are areas under it, and p(x) itself can exceed 1.",
              "Bayes: posterior ∝ likelihood × prior. Predict the class with the largest posterior; the prior can overturn the likelihood.",
              "Curse of dimensionality: histogram cells grow like 10^D, the data doesn't, so most cells are empty.",
              "MLE: pick θ maximizing p(X | θ); for i.i.d. data, that is the product Π_n p(x_n | θ).",
            ]}
          />
          <Slides lecture={10} pages="29–42" />
        </>
      ),
    },
    {
      id: "gaussian",
      title: "The Gaussian and its covariance",
      summary: "The Gaussian is described by a mean and a (co)variance. It appears whenever many small effects add up. In D dimensions the covariance matrix sets the size and tilt of its elliptical contours.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Maximum likelihood needs a family of densities to search in, and the Gaussian is the default choice. It is described
            completely by a mean and a variance (a vector and a matrix in D dimensions), it can be fitted in closed form, and Lecture
            11's Gaussian mixtures are built from it.
          </p>
          <H>The 1-D Gaussian</H>
          <Formula
            title="1-D Gaussian (normal) density"
            plain="A bell centred at μ whose width is set by σ². The fraction in front makes the total area 1."
            tex={t`\mathcal N(x\mid\mu,\sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\Big(-\frac{(x-\mu)^2}{2\sigma^2}\Big)`}
            symbols={[
              [t`\mu = \mathbb E[x]`, "the mean: shifting it slides the bell left or right"],
              [t`\sigma^2 = \operatorname{var}(x)`, "the variance: increasing it makes the bell wider and lower"],
              [t`\sigma`, "the standard deviation: about 68% of the area lies within μ ± σ"],
            ]}
          />
          <H>Why the Gaussian is everywhere</H>
          <p>
            The <strong>central limit theorem</strong> (Laplace, 1812): the sum of many i.i.d. random variables with finite variance is
            approximately Gaussian. One die gives a flat distribution, the sum of two dice a triangle, and the sum of ten dice already
            looks like a bell. Whenever a measurement is the sum of many small independent effects (height: many genes and
            environmental factors), a Gaussian is a good model.
          </p>
          <H>From one feature to D</H>
          <p>
            Take two independent sums of ten dice, x₁ (die A) and x₂ (die B). Their joint probability is the product{" "}
            <M>{t`P(x_1)P(x_2)`}</M>: a 2-D bell around the mean vector, whose lines of equal density are circles. In general the mean
            becomes a vector and the variance becomes a matrix:
          </p>
          <Formula
            title="Multivariate Gaussian"
            plain="The same bell in D dimensions: the squared distance (x − μ)² / σ² becomes (x − μ)ᵀ Σ⁻¹ (x − μ), which measures distance in units of the spread in each direction."
            tex={t`\mathcal N(\mathbf x\mid\boldsymbol\mu,\boldsymbol\Sigma) = \frac{1}{(2\pi)^{D/2}|\boldsymbol\Sigma|^{1/2}}\exp\!\Big(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\Big)`}
            symbols={[
              [t`\boldsymbol\mu = \mathbb E[\mathbf x]\in\mathbb R^D`, "the mean vector: where the Gaussian is centred"],
              [t`\boldsymbol\Sigma = \mathbb E[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]`, "the D × D covariance matrix: how large the Gaussian is in each direction, and how it is tilted"],
              [t`|\boldsymbol\Sigma|`, "the determinant of Σ"],
            ]}
          />
          <p>With D = 1 and Σ = σ², this is exactly the 1-D bell above.</p>
          <Steps
            title="The exponent by hand: μ = (0, 0), Σ = [[2, 0], [0, 1]], at x = (2, 1)"
            steps={[
              { title: "Invert Σ", body: <><p>A diagonal matrix is inverted entry by entry:</p><MB>{t`\boldsymbol\Sigma^{-1} = \begin{bmatrix}1/2&0\\0&1\end{bmatrix}`}</MB></> },
              { title: "Multiply out", body: <MB>{t`(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu) = \frac{2^2}{2} + \frac{1^2}{1} = 2 + 1 = 3`}</MB> },
              { title: "Read it", body: <p>Each squared distance is divided by the variance in its own direction. A step of 2 along the wide direction costs 2, not 4. The density is proportional to <M>{t`e^{-3/2}`}</M>.</p> },
            ]}
          />
          <H>The covariance matrix</H>
          <p>
            Entry (d, d′) of Σ is the <strong>covariance</strong> of features d and d′,{" "}
            <M>{t`\operatorname{cov}(x_d,x_{d'}) = \mathbb E[(x_d-\mu_d)(x_{d'}-\mu_{d'})]`}</M>. It is positive if, when x_d is above its
            mean, x_d′ tends to be above its mean too (height and weight); negative if one tends to go down when the other goes up; and
            0 if they are uncorrelated, for example independent. The diagonal entries are covariances of a feature with itself: its
            variance, as σ² in 1-D. Σ is symmetric and positive semidefinite (all eigenvalues ≥ 0); a Gaussian needs all eigenvalues
            &gt; 0, so that Σ⁻¹ exists.
          </p>
          <p>
            The covariance sets the shape of the curves of equal density, which are ellipses:
          </p>
          <ul className="tight">
            <li><M>{t`\boldsymbol\Sigma = \begin{bmatrix}1&0\\0&1\end{bmatrix}`}</M>: circles (equal spread, no correlation).</li>
            <li><M>{t`\boldsymbol\Sigma = \begin{bmatrix}2&0\\0&1\end{bmatrix}`}</M>: ellipses stretched along x₁, still aligned with the axes. Independent features always give a diagonal Σ and axis-aligned ellipses.</li>
            <li><M>{t`\boldsymbol\Sigma = \begin{bmatrix}1&0.8\\0.8&1\end{bmatrix}`}</M>: ellipses tilted along the diagonal, because the features are positively correlated.</li>
          </ul>
          <p>
            In general the ellipses' axes point along the <strong>eigenvectors</strong> of Σ, and their lengths are proportional to the
            square roots of the <strong>eigenvalues</strong>. An eigenvector is a direction that the matrix only stretches, without
            turning it; the eigenvalue is the stretch factor.
          </p>
          <Steps
            title="The axes of the tilted ellipse, Σ = [[1, 0.8], [0.8, 1]]"
            steps={[
              { title: "Try the direction (1, 1)", body: <MB>{t`\begin{bmatrix}1&0.8\\0.8&1\end{bmatrix}\begin{bmatrix}1\\1\end{bmatrix} = \begin{bmatrix}1.8\\1.8\end{bmatrix} = 1.8\begin{bmatrix}1\\1\end{bmatrix}`}</MB> },
              { title: "Try the direction (1, −1)", body: <MB>{t`\begin{bmatrix}1&0.8\\0.8&1\end{bmatrix}\begin{bmatrix}1\\-1\end{bmatrix} = \begin{bmatrix}0.2\\-0.2\end{bmatrix} = 0.2\begin{bmatrix}1\\-1\end{bmatrix}`}</MB> },
              { title: "Read it", body: <p>The eigenvalues are 1.8 and 0.2. The long axis runs along the diagonal (1, 1), the short one across it. The ratio of their lengths is <M>{t`\sqrt{1.8/0.2} = \sqrt9 = 3`}</M>.</p> },
            ]}
          />
          <Think q="Σ = [[1, −0.8], [−0.8, 1]]. Which way do the ellipses tilt?">
            Along the other diagonal, from top-left to bottom-right: a negative covariance means x₂ tends to fall when x₁ rises.
          </Think>
          <Remember
            items={[
              "1-D Gaussian: mean μ shifts the bell, variance σ² widens it; ≈ 68% of the area lies within μ ± σ.",
              "Central limit theorem: sums of many i.i.d. effects with finite variance are approximately Gaussian.",
              "In D dimensions: mean vector μ and covariance matrix Σ (symmetric, eigenvalues > 0 for a Gaussian).",
              "Σ's diagonal holds the variances; off-diagonal covariances tilt the ellipses (axes = eigenvectors, lengths ∝ √eigenvalues).",
            ]}
          />
          <Slides lecture={10} pages="43–49" />
        </>
      ),
    },
    {
      id: "gaussian-mle",
      title: "Fitting a Gaussian by maximum likelihood",
      summary: "Taking the log turns the product of densities into a sum (and avoids underflow). Setting the derivatives of the negative log-likelihood to zero gives the sample mean and the sample variance with 1/N.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            We now have the recipe (maximum likelihood) and the family (the Gaussian). Putting them together shows that the "obvious"
            estimates, the average and the average squared deviation, are exactly what maximum likelihood gives. The derivation is
            also a template for the exam: the same three moves (log, derivative, solve) work for other densities.
          </p>
          <p>
            The data: the petal lengths of the N = 50 setosa flowers. The goal: the bell under which these lengths are most likely.
          </p>
          <MB>{t`\hat{\boldsymbol\theta}_{\text{MLE}} = \arg\max_{\mu,\sigma}\ \prod_{n=1}^{N}\mathcal N(x_n\mid\mu,\sigma^2)`}</MB>
          <H>Step 1: take the log</H>
          <p>
            A product of many small densities <strong>underflows</strong>: <M>{t`10^{-200}\cdot10^{-200}`}</M> is already 0 in float64.
            The logarithm fixes this. It is monotone (increasing), so it does not move the maximum; and it turns the product into a
            sum.
          </p>
          <Steps
            title="From the product to the loss"
            steps={[
              { title: "Log of one Gaussian", body: <><p>The bell is a fraction times an exponential. The log of a product is a sum, and <M>{t`\ln e^u = u`}</M>:</p><MB>{t`\ln\mathcal N(x_n\mid\mu,\sigma^2) = \ln\frac{1}{\sqrt{2\pi\sigma^2}} - \frac{(x_n-\mu)^2}{2\sigma^2}`}</MB></> },
              { title: "Simplify the first term", body: <><p>Since <M>{t`\sqrt{2\pi\sigma^2} = \sqrt{2\pi}\cdot\sigma`}</M> and <M>{t`\ln\frac1a = -\ln a`}</M>:</p><MB>{t`\ln\frac{1}{\sqrt{2\pi\sigma^2}} = -\tfrac12\ln(2\pi) - \ln\sigma`}</MB></> },
              { title: "Drop the constant, flip the sign", body: <p><M>{t`-\tfrac12\ln(2\pi)`}</M> contains neither μ nor σ, so it doesn't affect where the best values are. Flipping the sign turns "maximize" into "minimize", as usual. Then add up over the N samples:</p> },
            ]}
          />
          <Formula
            title="Negative log-likelihood (NLL) of a 1-D Gaussian"
            plain="Maximizing the likelihood is the same as minimizing this sum: a penalty ln σ for a wide bell, plus each point's squared distance from μ in units of the variance."
            tex={t`J(\mu,\sigma) = \sum_{n=1}^{N}\Big[\ln\sigma + \frac{(x_n-\mu)^2}{2\sigma^2}\Big]`}
            symbols={[
              [t`\ln\sigma`, "from the normalizing factor 1/√(2πσ²): a wider bell is lower everywhere"],
              [t`\frac{(x_n-\mu)^2}{2\sigma^2}`, "from the exponent: points far from μ are unlikely"],
            ]}
          />
          <p>
            The two terms pull against each other: a small σ makes ln σ very negative (good) but blows up the squared-distance term
            (bad). The best σ balances them.
          </p>
          <H>Step 2: solve for the mean</H>
          <Steps
            steps={[
              { title: "Derivative", body: <><p><M>{t`\ln\sigma`}</M> has no μ in it. The derivative of <M>{t`(x_n-\mu)^2`}</M> with respect to μ is <M>{t`2(\mu - x_n)`}</M>, and the 2 cancels:</p><MB>{t`\frac{\partial J}{\partial\mu} = \sum_{n=1}^{N}\frac{2(\mu - x_n)}{2\sigma^2} = \sum_{n=1}^{N}\frac{\mu - x_n}{\sigma^2} = 0`}</MB></> },
              { title: "Solve", body: <><p>Multiply by σ². Summing μ over N samples gives Nμ:</p><MB>{t`N\mu - \sum_n x_n = 0\quad\Rightarrow\quad \hat\mu_{\text{MLE}} = \frac1N\sum_{n=1}^{N}x_n`}</MB></> },
              { title: "Setosa", body: <p>The <strong>sample mean</strong>: μ̂ ≈ 1.46 cm. In D dimensions the same formula holds with vectors.</p> },
            ]}
          />
          <H>Step 3: solve for the variance</H>
          <Steps
            steps={[
              { title: "Derivative", body: <><p><M>{t`\frac{d}{d\sigma}\ln\sigma = \frac1\sigma`}</M>, once per sample. And <M>{t`\frac{1}{2\sigma^2} = \frac12\sigma^{-2}`}</M> has derivative <M>{t`-\sigma^{-3}`}</M>:</p><MB>{t`\frac{\partial J}{\partial\sigma} = \frac{N}{\sigma} - \sum_{n=1}^{N}\frac{(x_n-\mu)^2}{\sigma^3} = 0`}</MB></> },
              { title: "Multiply by σ³", body: <MB>{t`N\sigma^2 - \sum_{n=1}^{N}(x_n-\mu)^2 = 0`}</MB> },
              { title: "Divide by N, plug in μ̂", body: <MB>{t`\hat\sigma^2_{\text{MLE}} = \frac1N\sum_{n=1}^{N}(x_n-\hat\mu_{\text{MLE}})^2`}</MB> },
              { title: "Setosa", body: <p>The <strong>sample variance, dividing by N</strong>: σ̂² ≈ 0.030 cm², σ̂ ≈ 0.17 cm.</p> },
              { title: "In D dimensions", body: <MB>{t`\hat{\boldsymbol\Sigma}_{\text{MLE}} = \frac1N\sum_{n=1}^{N}(\mathbf x_n-\hat{\boldsymbol\mu})(\mathbf x_n-\hat{\boldsymbol\mu})^\top`}</MB> },
            ]}
          />
          <H>A Gaussian fit by hand</H>
          <Steps
            title="Three points x = 1, 2, 6"
            steps={[
              { title: "Mean", body: <MB>{t`\hat\mu = \tfrac{1 + 2 + 6}{3} = 3`}</MB> },
              { title: "Variance", body: <MB>{t`\hat\sigma^2 = \tfrac{(1-3)^2 + (2-3)^2 + (6-3)^2}{3} = \tfrac{4 + 1 + 9}{3} = \tfrac{14}{3}\approx 4.67`}</MB> },
              { title: "Standard deviation", body: <MB>{t`\hat\sigma = \sqrt{14/3}\approx 2.16`}</MB> },
            ]}
          />
          <CodeWalk
            title="The same fit in NumPy and PyTorch"
            code={py`
import numpy as np; import torch
x = np.array([1.0, 2.0, 6.0])
print(np.mean(x))                         # 3.0
print(np.var(x))                          # 4.666666666666667
print(np.var(x, ddof=1))                  # 7.0
print(torch.var(torch.tensor(x)).item())  # 7.0
`}
            steps={[
              { line: 3, say: <>The maximum-likelihood mean, 3.</> },
              { line: 4, say: <><code>np.var</code> divides by N by default: the maximum-likelihood variance 14/3.</> },
              { line: 5, say: <><code>ddof=1</code> ("delta degrees of freedom") divides by N − 1 instead: 14/2 = 7.</> },
              { line: 6, say: <><strong>PyTorch's default is the other one</strong>: <code>torch.var</code> divides by N − 1. The same data, two different "variances". Why N − 1 exists is the next section.</> },
            ]}
          />
          <PyCell
            title="Run it (NumPy)"
            code={py`
import numpy as np
x = np.array([1.0, 2.0, 6.0])
print(np.mean(x), np.var(x), np.var(x, ddof=1))
p = np.full(1000, 0.01)
print(np.prod(p), np.sum(np.log(p)))   # the product underflows, the sum of logs doesn't
`}
          />
          <Steps
            problem
            title="Exam practice (4 points): waiting times 1, 2 and 6 minutes, i.i.d. with density p(x | λ) = λe^(−λx). The maximum-likelihood λ?"
            steps={[
              { title: "Log of one density", body: <MB>{t`\ln(\lambda e^{-\lambda x_n}) = \ln\lambda - \lambda x_n`}</MB> },
              { title: "Negative log-likelihood", body: <MB>{t`J(\lambda) = -\sum_n(\ln\lambda - \lambda x_n) = -N\ln\lambda + \lambda\sum_n x_n`}</MB> },
              { title: "Derivative", body: <MB>{t`-\frac N\lambda + \sum_n x_n = 0`}</MB> },
              { title: "Solve", body: <MB>{t`\hat\lambda = \frac{N}{\sum_n x_n} = \frac{3}{1+2+6} = \frac13`}</MB> },
              { title: "Answer", body: <p>(B) 1/3: one over the average waiting time, 3 minutes.</p> },
            ]}
          />
          <Callout kind="exam">
            Exam practice (2 points): 1000 samples, each with density 0.01. <code>np.prod(p)</code> prints 0.0 (underflow) and its log
            −inf, but <code>np.sum(np.log(p))</code> computes <M>{t`1000\cdot\ln 0.01 = 1000\cdot(-4.605) = -4605.2`}</M>. Answer (B).
          </Callout>
          <Think q="Maximum likelihood fits a Gaussian to 0, 3, 4, 6 and 12. What are μ̂ and σ̂?">
            μ̂ = 25/5 = 5. Squared deviations 25, 4, 1, 1, 49, sum 80; σ̂² = 80/5 = 16, so σ̂ = 4. The bell is centred at 5 (not at the
            median 4), and its 68% band runs from 1 to 9.
          </Think>
          <Remember
            items={[
              "Maximize the likelihood = minimize the negative log-likelihood. The log avoids underflow and turns the product into a sum.",
              "1-D Gaussian NLL: J = Σ_n [ln σ + (x_n − μ)²/(2σ²)].",
              "μ̂ = the sample mean; σ̂² = (1/N) Σ (x_n − μ̂)²; in D dimensions Σ̂ = (1/N) Σ (x_n − μ̂)(x_n − μ̂)ᵀ.",
              "np.var divides by N (maximum likelihood); torch.var divides by N − 1.",
            ]}
          />
          <Slides lecture={10} pages="50–56, 68–69" />
        </>
      ),
    },
    {
      id: "bias-variance",
      title: "Judging an estimator: bias and variance",
      summary: "An estimator's bias is its average error over all data sets; its variance is how much it changes from data set to data set. The sample mean is unbiased; the maximum-likelihood variance is too small by a factor (N − 1)/N.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            μ̂ and σ̂² are computed from one data set. Another data set from the same process would give slightly different numbers.
            How good is a recipe that turns data into estimates? Two questions: is it right <em>on average</em> (bias), and how much
            does it <em>jump around</em> (variance)? This also explains the N − 1 in <code>torch.var</code>.
          </p>
          <H>Bias</H>
          <p>
            An <strong>estimator</strong> turns a data set X into parameters <M>{t`\hat{\boldsymbol\theta}_{\mathbf X}`}</M>; the true
            parameters are θ. Imagine drawing every possible data set from the data-generating process (the lecture's figure uses
            100 000 data sets of N = 50), computing the estimate on each, and subtracting the truth. The <strong>bias</strong> is the
            average of these errors:
          </p>
          <Formula
            title="Bias of an estimator"
            plain="How wrong the estimate is on average, averaged over all the data sets we could have drawn."
            tex={t`\operatorname{bias}(\hat{\boldsymbol\theta}_{\mathbf X}) = \mathbb E_{\mathbf X}\big[\hat{\boldsymbol\theta}_{\mathbf X} - \boldsymbol\theta\big] = \mathbb E_{\mathbf X}\big[\hat{\boldsymbol\theta}_{\mathbf X}\big] - \boldsymbol\theta`}
            symbols={[
              [t`\mathbb E_{\mathbf X}`, "the average over data sets X drawn from the data-generating process"],
              [t`\hat{\boldsymbol\theta}_{\mathbf X}`, "the estimate computed from data set X"],
            ]}
          />
          <p>An estimator is <strong>unbiased</strong> if its bias is zero.</p>
          <H>The sample mean is unbiased</H>
          <Steps
            steps={[
              { title: "Write the bias", body: <MB>{t`\operatorname{bias}(\hat\mu) = \mathbb E_{\mathbf X}\Big[\tfrac1N\textstyle\sum_n x_n\Big] - \mu = \tfrac1N\textstyle\sum_n\mathbb E_{\mathbf X}[x_n] - \mu`}</MB> },
              { title: "Average of a sum = sum of the averages", body: <p>The expectation is linear, so it moves inside the sum.</p> },
              { title: "Each sample is right on average", body: <p>Because the samples are independent, <M>{t`\mathbb E_{\mathbf X}[x_n]`}</M> only involves <M>{t`p(x_n)`}</M> (the other factors integrate to 1). Because they are identically distributed, it equals μ for every n.</p> },
              { title: "Conclude", body: <MB>{t`\operatorname{bias}(\hat\mu) = \tfrac1N\cdot N\mu - \mu = 0`}</MB> },
            ]}
          />
          <H>The maximum-likelihood variance is biased</H>
          <MB>{t`\mathbb E_{\mathbf X}\big[\hat\sigma^2_{\text{MLE}}\big] = \frac{N-1}{N}\,\sigma^2 \ne \sigma^2`}</MB>
          <p>
            Why too small? The distances are measured to μ̂, and μ̂ is the point <em>closest to the data</em>: no other point, not even
            the true μ, has a smaller sum of squared distances to the samples. So{" "}
            <M>{t`\sum_n(x_n-\hat\mu)^2\le\sum_n(x_n-\mu)^2`}</M>, and on average the spread is underestimated. The extreme case is
            N = 1: μ̂ = x₁, so σ̂² = 0 whatever the true variance.
          </p>
          <Steps
            title="Where the factor (N − 1)/N comes from (the slides skip this proof)"
            steps={[
              { title: "Split each distance in two", body: <><p>From the sample to μ̂, and from μ̂ to μ:</p><MB>{t`x_n - \mu = (x_n - \hat\mu) + (\hat\mu - \mu)`}</MB></> },
              { title: "Square and add up", body: <><MB>{t`\sum_n(x_n-\mu)^2 = \sum_n(x_n-\hat\mu)^2 + N(\hat\mu-\mu)^2`}</MB><p>The mixed term is <M>{t`2(\hat\mu-\mu)\sum_n(x_n-\hat\mu)`}</M>. It is 0, because deviations from the sample mean always cancel out.</p></> },
              { title: "Average over all data sets", body: <><p>On the left, each of the N terms averages to σ². On the right, the first sum is <M>{t`N\hat\sigma^2_{\text{MLE}}`}</M>, and <M>{t`(\hat\mu-\mu)^2`}</M> averages to the variance of the sample mean, σ²/N (derived below):</p><MB>{t`N\sigma^2 = N\,\mathbb E\big[\hat\sigma^2_{\text{MLE}}\big] + N\cdot\frac{\sigma^2}{N}`}</MB></> },
              { title: "Solve", body: <MB>{t`\mathbb E\big[\hat\sigma^2_{\text{MLE}}\big] = \sigma^2 - \frac{\sigma^2}{N} = \frac{N-1}{N}\,\sigma^2`}</MB> },
            ]}
          />
          <p>
            The bias vanishes as N → ∞ (the factor (N − 1)/N → 1): the estimator is <strong>asymptotically unbiased</strong>. Dividing
            by N − 1 instead of N removes the bias exactly; this is <strong>Bessel's correction</strong>, and it is what{" "}
            <code>torch.var</code> and <code>np.var(x, ddof=1)</code> compute. The price: it is no longer the maximum-likelihood
            estimate.
          </p>
          <H>Variance of an estimator</H>
          <p>
            Zero bias alone is not enough: the estimates could be all over the place, with only their average landing on the truth.
            The <strong>variance</strong> of an estimator measures how much the estimate changes from data set to data set:
          </p>
          <MB>{t`\operatorname{var}(\hat{\boldsymbol\theta}_{\mathbf X}) = \mathbb E_{\mathbf X}\Big[\big(\hat{\boldsymbol\theta}_{\mathbf X} - \mathbb E_{\mathbf X}[\hat{\boldsymbol\theta}_{\mathbf X}]\big)^2\Big]`}</MB>
          <p>
            For the sample mean on data from <M>{t`\mathcal N(0,1)`}</M>: with N = 5, the estimates have variance ≈ 0.20; with N = 50,
            ≈ 0.02. In general it is <M>{t`\sigma^2/N`}</M>, so more data makes the mean steadier:
          </p>
          <Steps
            title="Why var(μ̂) = σ²/N"
            steps={[
              { title: "Two rules for variances", body: <p>For independent variables, the variance of a sum is the sum of the variances. Multiplying a variable by c multiplies its variance by c².</p> },
              { title: "The sum", body: <MB>{t`\operatorname{var}\Big(\sum_nx_n\Big) = N\sigma^2`}</MB> },
              { title: "Multiply by 1/N", body: <MB>{t`\operatorname{var}(\hat\mu) = \frac{1}{N^2}\cdot N\sigma^2 = \frac{\sigma^2}{N}`}</MB> },
              { title: "Check", body: <p>σ² = 1 and N = 5: 1/5 = 0.20 ✓. N = 50: 1/50 = 0.02 ✓.</p> },
            ]}
          />
          <p>The ideal estimator has zero bias and zero variance.</p>
          <H>Bias and variance together</H>
          <p>
            High bias, low variance: wrong on average, but consistently so. Low bias, high variance: right on average, but each
            single estimate is unreliable. Low bias, low variance: what we want. Lowering one often raises the other, which is the{" "}
            <strong>bias-variance trade-off</strong> (the same trade-off as underfitting versus overfitting in Lecture 2). The two
            combine into the mean squared error of the estimator:
          </p>
          <Formula
            title="Mean squared error of an estimator"
            plain="The average squared distance from the truth is the squared bias plus the variance."
            tex={t`\mathbb E_{\mathbf X}\big[(\hat\theta_{\mathbf X}-\theta)^2\big] = \operatorname{bias}(\hat\theta_{\mathbf X})^2 + \operatorname{var}(\hat\theta_{\mathbf X})`}
            symbols={[[t`\hat\theta_{\mathbf X}`, "the estimate from data set X; θ the truth"]]}
          />
          <p>
            Why: write m for the average estimate. The error splits into <M>{t`\hat\theta - \theta = (\hat\theta - m) + (m - \theta)`}</M>.
            Square it and average. The first part squared gives the variance, the second gives the bias squared. The mixed term
            averages to 0, because <M>{t`\hat\theta - m`}</M> is 0 on average.
          </p>
          <PyCell
            title="Check by simulation: bias of σ̂², variance of μ̂"
            code={py`
import numpy as np
rng = np.random.default_rng(0)
for N in (5, 50):
    X = rng.standard_normal((100000, N))       # 100 000 data sets from N(0, 1)
    print(N, "var of mean:", X.mean(1).var().round(3),
          " E[var MLE]:", X.var(1).mean().round(3), " (N-1)/N =", (N - 1) / N)
`}
          />
          <Callout kind="exam">
            Exam practice (2 points): N = 10 samples from a Gaussian with variance σ² = 4. A lazy estimator keeps only the first
            sample, μ̂ = x₁. It is <strong>unbiased</strong> (<M>{t`\mathbb E[x_1] = \mu`}</M>), but its variance is that of a single
            sample, <strong>4</strong>; the sample mean of all ten would have variance 4/10 = 0.4. Answer (E): unbiased, variance 4.
            Unbiased is not the same as good.
          </Callout>
          <Think q="You estimate the variance of 3 measurements. Should you divide by N or by N − 1?">
            By N − 1 if you want an unbiased estimate: with N = 3, dividing by N underestimates by a factor 2/3 on average. By N if you
            want the maximum-likelihood estimate. Either way, check which one your library computes.
          </Think>
          <Remember
            items={[
              "Bias = E_X[θ̂] − θ: wrong on average. Variance = how much θ̂ changes between data sets.",
              "The sample mean is unbiased, with variance σ²/N.",
              "σ̂²_MLE (divide by N) is biased low by a factor (N − 1)/N; dividing by N − 1 (Bessel) removes the bias.",
              "MSE of an estimator = bias² + variance; unbiased does not mean good.",
            ]}
          />
          <Slides lecture={10} pages="57–63, 66" />
        </>
      ),
    },
  ],
};
