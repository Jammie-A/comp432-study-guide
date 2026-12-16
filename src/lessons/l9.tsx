import { Callout, Remember, CodeWalk, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { SplitWidget } from "../widgets/l9";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture9: Lecture = {
  id: "l9",
  number: 9,
  title: "Decision trees, forests and boosting",
  sections: [
    {
      id: "trees",
      title: "What a decision tree is",
      summary: "One yes/no test on one feature per node, a class per leaf: a tree is a nested if-else program that cuts the input space into boxes.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            On tabular data (rows of meaningful features, like Lecture 7's bank customers), <strong>tree ensembles</strong> such as
            random forests and XGBoost are the models to beat, ahead of deep learning. They are built from today's single decision
            tree and the ideas of bagging and boosting. Trees are also non-linear without any kernel or hidden layer.
          </p>
          <Table
            head={["Family", "Linear boundary", "Non-linear boundary"]}
            rows={[
              ["networks (Lectures 3–4)", "logistic regression", "neural network"],
              ["SVMs (Lectures 7–8)", "linear SVM", "Gaussian-kernel SVM"],
              ["trees (today)", "a stump (depth 1: one cut)", "a deeper tree (stacked axis-parallel cuts)"],
            ]}
          />
          <H>A tree on a tiny data set</H>
          <p>Screening graduate applications by GPA x₁ and TOEFL score x₂ (the lecture's running example):</p>
          <Table
            head={["GPA x₁", "TOEFL x₂", "hire y"]}
            rows={[["2.5", "70", "0"], ["3.0", "65", "0"], ["3.5", "80", "1"], ["4.0", "60", "0"], ["4.0", "70", "1"]]}
          />
          <CodeWalk
            title="A tree is a program: nested if-else"
            code={py`
def hire(gpa, toefl):
    if gpa <= 3.25:
        return 0
    else:
        if toefl <= 65:
            return 0
        else:
            return 1
`}
            steps={[
              { line: 2, say: <>The <strong>root</strong> node asks one yes/no question about <strong>one</strong> feature: x₁ ≤ τ? (τ is a threshold).</> },
              { line: 3, say: <>"Yes" leads to a <strong>leaf</strong>: a prediction, here class 0.</> },
              { line: [4, 5], say: <>"No" leads to an <strong>internal node</strong> with its own question, about another feature.</> },
              { line: [6, 8], say: <>Two more leaves. Applicant (3.5, 80): not ≤ 3.25, not ≤ 65 → return 1.</>, vars: [["hire(3.5, 80)", "1"], ["hire(3.6, 75)", "1"], ["hire(4.0, 60)", "0"]] },
            ]}
          />
          <p>
            Predictions are cheap (one comparison per level) and fully <strong>interpretable</strong>: you can read off why a
            decision was made by following the path.
          </p>
          <H>Trees cut the space into boxes</H>
          <p>
            A numerical test <M>{t`x_d\le\tau`}</M> cuts along one axis. Stacking cuts partitions the input space into{" "}
            <strong>cuboids</strong> (rectangles in 2-D), each carrying its leaf's class. Iris with "petal length ≤ 2.45?" then "petal
            width ≤ 1.75?": 144 of 150 flowers correct.
          </p>
          <p>
            That shape decides when a tree is the right model. The lecture compares a linear model and a tree on two made-up data
            sets. When the true boundary is a <strong>slanted line</strong>, the linear model gets 98%: one line fits it exactly.
            The tree only gets 88%, because it can only cut horizontally or vertically and has to approximate the slant with a
            staircase of small cuts. When the true boundary is an <strong>axis-aligned box</strong>, the roles swap: four cuts fit
            the box exactly and the tree gets 99%, while a single line can't bend around a box and the linear model gets 88%.
          </p>
          <Callout kind="intuition">
            Neither wins in general: lines can't bend, trees can only cut along axes. Choose by the shape you expect the boundary to
            have, or let the validation set decide.
          </Callout>
          <H>Training answers three questions at every node</H>
          <ol className="tight">
            <li>Which feature should we test?</li>
            <li>With which threshold τ?</li>
            <li>When should we stop splitting and declare a leaf?</li>
          </ol>
          <Think q="How many comparisons does a tree of depth 10 need to classify one point?">
            At most 10, one per level along a single path, no matter how many training points there were. (A kernel SVM needs one
            kernel per support vector.)
          </Think>
          <Think q="Can a depth-1 tree (a stump) on 2 features draw the diagonal boundary x₁ = x₂?">
            No: one cut is a single vertical or horizontal line. A deeper tree can only approximate the diagonal with a staircase.
          </Think>
          <Remember
            items={[
              "A tree asks one yes/no question about one feature per node; each leaf predicts a class.",
              "Each split cuts along one axis, so a tree divides the input space into boxes.",
              "Trees fit axis-aligned boundaries well and slanted ones poorly (a staircase).",
              "Training answers three questions per node: which feature, which threshold, when to stop.",
            ]}
          />
          <Slides lecture={9} pages="5–12" />
        </>
      ),
    },
    {
      id: "gini",
      title: "Scoring a split: the Gini impurity",
      summary: "A node is pure when all its points share a class; the Gini impurity 1 − Σ p_k² measures how mixed it is, and a split is scored by its children's impurities weighted by size.",
      body: () => (
        <>
          <H>Pure and impure nodes</H>
          <p>
            If all training points that reach a node have the same class, the node is <strong>pure</strong>. An impure node may be
            split into strictly purer children. Training picks the split with the lowest <strong>impurity</strong>: a number that is
            0 for a pure node and largest when the classes are perfectly mixed.
          </p>
          <Formula
            title="Gini impurity of a node"
            plain="One minus the sum of the squared class fractions. Equivalently: draw two training points from the node at random (with replacement); the impurity is the probability that their classes differ."
            tex={t`I_{\text{Gini}} = 1 - \sum_k P(y = k)^2 = P(y\ne y')`}
            symbols={[
              [t`P(y = k)`, "the fraction of the node's training points that have class k"],
              [t`I_{\text{Gini}} = 0`, "pure node"],
              [t`I_{\text{Gini}} = 0.5`, "two classes, 50/50 (the maximum for K = 2; with K classes the maximum is 1 − 1/K)"],
            ]}
          />
          <p>
            Why the two descriptions agree: both draws give class k with probability <M>{t`P(y=k)\cdot P(y=k)`}</M>. Add this over the
            classes and you have the probability that the two classes are the <em>same</em>. One minus that is the probability that
            they <em>differ</em>.
          </p>
          <Steps
            title="A node with 3 points of class 0 and 1 of class 1"
            steps={[
              { title: "Fractions", body: <MB>{t`P(y = 0) = \tfrac34,\qquad P(y = 1) = \tfrac14`}</MB> },
              { title: "Gini", body: <MB>{t`I = 1 - \left(\tfrac34\right)^2 - \left(\tfrac14\right)^2 = 1 - \tfrac{9}{16} - \tfrac{1}{16} = \tfrac{6}{16} = 0.375`}</MB> },
              { title: "As a probability", body: <p>Two draws differ if (0 then 1) or (1 then 0): <M>{t`2\cdot\tfrac34\cdot\tfrac14 = \tfrac38 = 0.375`}</M> ✓. For two classes, <M>{t`I = 2p(1-p)`}</M>.</p> },
            ]}
          />
          <H>Scoring a whole split</H>
          <Formula
            plain="The impurity of a split is the average of its two children's impurities, each weighted by the fraction of the points it receives."
            tex={t`I = \frac{N_L}{N}I_L + \frac{N_R}{N}I_R`}
            symbols={[
              [t`N_L, N_R`, "number of the node's points going left / right"],
              [t`I_L, I_R`, "Gini impurity of the left / right child"],
            ]}
          />
          <Steps
            title="Twelve points (6 of each class), three candidate splits"
            steps={[
              { title: "x₂ ≤ 2: children 3/3 and 3/3", body: <MB>{t`I_L = I_R = 0.5\ \Rightarrow\ I = \tfrac{6}{12}\cdot0.5 + \tfrac{6}{12}\cdot0.5 = 0.5\quad\text{(useless)}`}</MB> },
              { title: "x₁ ≤ 3: children 6/0 and 0/6", body: <MB>{t`I_L = I_R = 0\ \Rightarrow\ I = 0\quad\text{(the perfect split)}`}</MB> },
              { title: "x₁ ≤ 4: children 6/2 and 0/4", body: <MB>{t`I_L = 1 - (\tfrac68)^2 - (\tfrac28)^2 = 0.375,\ I_R = 0\ \Rightarrow\ I = \tfrac{8}{12}\cdot0.375 = 0.25`}</MB> },
              { title: "Winner", body: <p>x₁ ≤ 3, with the lowest I.</p> },
            ]}
          />
          <Steps
            problem
            title="Exam practice (2 points): a node with 5 + 5 points. Split 1 → (1, 0) and (4, 5); Split 2 → (4, 1) and (1, 4)"
            steps={[
              { title: "Split 1", body: <><MB>{t`I_L = 0,\quad I_R = 1 - (\tfrac49)^2 - (\tfrac59)^2 = \tfrac{40}{81}\approx0.49`}</MB><MB>{t`I = \tfrac{1}{10}\cdot0 + \tfrac{9}{10}\cdot0.49\approx0.44`}</MB></> },
              { title: "Split 2", body: <MB>{t`I_L = I_R = 1 - 0.8^2 - 0.2^2 = 0.32\ \Rightarrow\ I = 0.32`}</MB> },
              { title: "Answer", body: <p>Split 2 has the lower weighted impurity: (D) Split 2, I = 0.32. The trap: Split 1 has a perfectly pure child, but that child holds only 1 of 10 points, so it barely counts.</p> },
            ]}
          />
          <SplitWidget />
          <Think q="Why weight the children by their sizes instead of just adding I_L + I_R?">
            Otherwise a split that peels off one point into a pure child would look great although the other 99% stay mixed. Weighting
            by N_L/N and N_R/N measures the impurity of the points, not of the boxes.
          </Think>
          <Remember
            items={[
              "Gini impurity: I = 1 − Σ_k p_k². 0 for a pure node, 0.5 for a 50/50 two-class node.",
              "It is the chance that two random points from the node have different classes; for two classes, 2p(1 − p).",
              "Score a split by I = (N_L/N)·I_L + (N_R/N)·I_R and keep the lowest.",
            ]}
          />
          <Slides lecture={9} pages="14–17" />
        </>
      ),
    },
    {
      id: "growing",
      title: "Growing a tree: thresholds, features, stopping",
      summary: "Try each distinct value as a threshold, keep the lowest impurity and move it halfway to the next value; pick the best feature; stop when pure, when nothing helps, or at a depth limit.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The Gini impurity scores one split. To grow a tree, the algorithm must also decide which splits to try, which feature to
            split on, and when to stop. This section is the whole training algorithm, and the worked example at the end builds the
            lecture's hiring tree from scratch. It's a typical exam computation: practise it on paper.
          </p>
          <H>Which thresholds to try</H>
          <p>
            τ is a real number, but only a few values make a difference. With GPAs {"{2.5, 3.0, 3.5, 4.0, 4.0}"}: x₁ ≤ 4.0 sends
            everything left (one child empty: no split), and x₁ ≤ 2.8 is the same split as x₁ ≤ 2.5. So only the distinct values,
            minus the largest, are candidates. Sorting once and sweeping costs <M>{t`O(N\log N)`}</M> per feature, <M>{t`O(DN\log N)`}</M>{" "}
            for all D features.
          </p>
          <Steps
            title="The threshold recipe on the GPA column"
            steps={[
              { title: "1. Sort, remove duplicates", body: <p>{"{2.5, 3.0, 3.5, 4.0}"}</p> },
              { title: "2. Drop the largest (empty right child)", body: <p>{"{2.5, 3.0, 3.5}"}</p> },
              { title: "3. Score each candidate", body: <><p>x₁ ≤ 2.5: left {"{0}"} pure, right {"{0, 1, 0, 1}"} 50/50: <M>{t`I = \tfrac15\cdot0 + \tfrac45\cdot0.5 = 0.40`}</M></p><p>x₁ ≤ 3.0: left {"{0, 0}"}, right {"{1, 0, 1}"} with <M>{t`I_R = 1 - (\tfrac13)^2 - (\tfrac23)^2 = \tfrac49`}</M>: <M>{t`I = \tfrac35\cdot\tfrac49 \approx 0.27`}</M></p><p>x₁ ≤ 3.5: left {"{0, 0, 1}"} (4/9), right {"{0, 1}"} (0.5): <M>{t`I = \tfrac35\cdot\tfrac49 + \tfrac25\cdot\tfrac12 \approx 0.47`}</M></p></> },
              { title: "4. Keep the minimum", body: <p>τ = 3.0.</p> },
              { title: "5. Move it halfway to the next value", body: <MB>{t`\tau^\star = \frac{3.0 + 3.5}{2} = 3.25`}</MB> },
            ]}
          />
          <Callout kind="note">
            Why halfway? Any τ in [3.0, 3.5) gives the same training split; the midpoint stays as far as possible from both training
            values, the same "keep your distance" idea as the SVM's margin.
          </Callout>
          <H>Which feature, and when to stop</H>
          <p>
            Running the threshold recipe on one feature gives that feature's best split and its impurity I(τ*). With D features there
            are three ways to choose which one to use at a node. <strong>Random:</strong> pick a feature at random and use its best
            threshold. Cheap, but often a poor split. <strong>Best:</strong> run the recipe on every feature and keep the one with the
            lowest I(τ*). Thorough, and what a single tree normally does, but expensive when D is large. <strong>Best of a random
            subset:</strong> run the recipe on a few randomly chosen features and keep the best of those. A compromise, and the key
            ingredient of random forests (two sections on).
          </p>
          <p>
            A node stops being split when (1) it is pure, since there is nothing left to separate, or (2) it is impure but no split
            lowers its impurity. If you only stop there, the tree keeps splitting until it has memorized the training data, noise
            included, and it <strong>overfits</strong>. On iris with only the two sepal features, the tree grown until it stops has
            depth 14, 94% training accuracy and 64% test accuracy. Stopping at depth 5 gives 87% training but 69% test: worse on the
            training data, better on new data.
          </p>
          <p>
            So we add <strong>regularization</strong> in the form of extra stopping rules: a maximum depth (<code>max_depth</code>)
            or a minimum number of points needed to split a node (<code>min_samples_split</code>). The leaves may then stay impure,
            and each one predicts its <strong>majority class</strong>. Both limits are hyperparameters, chosen on the validation set.
          </p>
          <H>The whole tree by hand</H>
          <Table
            head={["Candidate at the root", <M>{t`I_L`}</M>, <M>{t`I_R`}</M>, "I"]}
            rows={[
              ["x₁ ≤ 2.5", "0", "0.50", "0.40"],
              [<b>x₁ ≤ 3.0</b>, "0", "0.44", <b>0.27</b>],
              ["x₁ ≤ 3.5", "0.44", "0.50", "0.47"],
              ["x₂ ≤ 60", "0", "0.50", "0.40"],
              ["x₂ ≤ 65", "0", "0.44", "0.27"],
              ["x₂ ≤ 70", "0.375", "0", "0.30"],
            ]}
          />
          <p className="muted">
            The TOEFL rows work like the GPA rows. Example, x₂ ≤ 70: four applicants go left, with labels {"{0, 0, 0, 1}"}, so{" "}
            <M>{t`I_L = 1 - (\tfrac34)^2 - (\tfrac14)^2 = 0.375`}</M>. One goes right (pure). <M>{t`I = \tfrac45\cdot0.375 + \tfrac15\cdot0 = 0.30`}</M>.
          </p>
          <Steps
            title="Root, then the second level"
            steps={[
              { title: "Root", body: <p>Tie at 0.27 between GPA ≤ 3.0 and TOEFL ≤ 65: take the first feature, GPA. Threshold halfway: GPA ≤ 3.25.</p> },
              { title: "Left child: 2 points, both class 0", body: <p>Pure: a leaf "hire = 0".</p> },
              { title: "Right child: 3 points (3.5, 80, 1), (4.0, 60, 0), (4.0, 70, 1)", body: <p>Impure. Candidates: TOEFL ≤ 60 gives I = 0 (both children pure); TOEFL ≤ 70 and GPA ≤ 3.5 give ≈ 0.33. Winner TOEFL ≤ 60, moved halfway to 70: TOEFL ≤ 65.</p> },
              { title: "Done", body: <p>All leaves are pure, every applicant is classified correctly, and we have rebuilt the tree from the start of the lecture. New applicant (3.6, 75): hire = 1.</p> },
            ]}
          />
          <PyCell
            title="scikit-learn grows the same tree"
            code={py`
from sklearn.tree import DecisionTreeClassifier, export_text

X = [[2.5, 70], [3.0, 65], [3.5, 80], [4.0, 60], [4.0, 70]]
y = [0, 0, 1, 0, 1]
tree = DecisionTreeClassifier(random_state=2).fit(X, y)   # Gini by default; the seed breaks the tie
print(export_text(tree, feature_names=["GPA", "TOEFL"]))
print(tree.predict([[3.6, 75]]))                          # [1]: hire
`}
          />
          <p className="muted">Try it: add <code>max_depth=1</code>. The tree keeps only the root split (a stump), and the right leaf predicts its majority class, 1.</p>
          <Think q="A tree is grown until every leaf is pure on 1,000 noisy training points. Training accuracy? Test accuracy?">
            Training accuracy 100% (each noisy point can get its own leaf), test accuracy noticeably lower: overfitting. Limit
            max_depth or min_samples_split, chosen on the validation set.
          </Think>
          <Remember
            items={[
              "Candidate thresholds: the distinct values of the feature, minus the largest; move the winner halfway to the next value.",
              "A single tree tries every feature and keeps the lowest impurity; ties go to the first feature.",
              "Stop when a node is pure or no split helps; grown that far, trees overfit.",
              "Regularize with max_depth and min_samples_split; an impure leaf predicts its majority class.",
            ]}
          />
          <Slides lecture={9} pages="19–27" />
        </>
      ),
    },
    {
      id: "regression-trees",
      title: "Regression trees",
      summary: "Same recipe for numeric labels: the impurity becomes the MSE around the node's mean, and a leaf predicts its mean.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Trees aren't only classifiers. When the label is a number (a price, a dose, a temperature), the same algorithm works after
            two small changes. Regression trees are also what boosting libraries such as XGBoost are built from.
          </p>
          <H>Two swaps</H>
          <p>
            <strong>Swap 1, the impurity.</strong> "How mixed are the classes" becomes "how spread out are the numbers". A node
            predicts one constant for all its points, and the best constant under the MSE is their mean <M>{t`\bar y`}</M> (Lecture
            1). So a node's impurity is the MSE of that prediction, which is the variance of its labels:
          </p>
          <MB>{t`I_{\text{MSE}} = \frac1N\sum_{n}(\bar y - y_n)^2`}</MB>
          <p>
            It is 0 when all labels in the node are equal (a "pure" regression node) and large when they are spread out.
          </p>
          <p>
            <strong>Swap 2, the leaf prediction.</strong> A leaf predicts the average label of its training points,{" "}
            <M>{t`\hat y = \bar y`}</M>, instead of the majority class.
          </p>
          <p>
            Everything else is unchanged: the threshold recipe, the feature choice, the stopping rules and the size-weighted split
            score <M>{t`I = \frac{N_L}{N}I_L + \frac{N_R}{N}I_R`}</M>.
          </p>
          <H>Example: drug effectiveness vs dosage</H>
          <Table
            head={["dosage (mg)", "5", "10", "15", "20", "25", "30", "35", "40"]}
            rows={[["effectiveness (%)", "0", "0", "30", "100", "100", "50", "0", "0"]]}
          />
          <Steps
            title="Score the first candidate, dosage ≤ 5"
            steps={[
              { title: "Left child {0}", body: <p><M>{t`\bar y = 0`}</M>, <M>{t`I_L = 0`}</M>.</p> },
              { title: "Right child {0, 30, 100, 100, 50, 0, 0}", body: <><MB>{t`\bar y = \frac{280}{7} = 40,\qquad I_R = \frac{(0-40)^2 + (30-40)^2 + \dots + (0-40)^2}{7}`}</MB><MB>{t`= \frac{1600 + 100 + 3600 + 3600 + 100 + 1600 + 1600}{7} = \frac{12200}{7}\approx1743`}</MB></> },
              { title: "Weighted", body: <MB>{t`I = \tfrac18\cdot0 + \tfrac78\cdot1743\approx1525`}</MB> },
              { title: "Shortcut", body: <p>The 7 cancels: <M>{t`\tfrac78\cdot\tfrac{12200}{7} = \tfrac{12200}{8} = 1525`}</M>. So you can add up all the squared deviations, left and right, and divide once by N.</p> },
            ]}
          />
          <Table
            head={["dosage ≤", "5", "10", "15", "20", "25", "30", "35"]}
            rows={[["I ≈", "1525", <b>1292</b>, "1325", "1694", "1498", <b>1292</b>, "1525"]]}
          />
          <p>
            Tie between 10 and 30: take the first, τ = 10, halfway to 15: <strong>dosage ≤ 12.5</strong>. The left child {"{0, 0}"} is
            pure. Sweeping the right child (15–40) gives 1667, 1554, 822, <b>633</b>, 1287: the split dosage ≤ 30, moved halfway to
            35, <strong>dosage ≤ 32.5</strong>.
          </p>
          <p>
            With <code>max_depth=2</code> the tree stops here. Its prediction is three flat pieces: 0 for dosage ≤ 12.5, the mean of{" "}
            {"{30, 100, 100, 50}"} = 70 for 12.5 &lt; dosage ≤ 32.5, and 0 above 32.5. That's a rough but sensible summary: the drug
            works in the middle range. With <code>max_depth=4</code> the middle leaf is split again, at 17.5 and then at 27.5, and the
            tree reproduces all 8 training points exactly. On 8 noisy measurements that is more likely memorizing than learning.
          </p>
          <p>This recipe, for both kinds of trees, is called <strong>CART</strong> (Classification And Regression Trees).</p>
          <Steps
            problem
            title="Exam practice (3 points): six points (1, 2), (2, 6), (3, 4), (5, 18), (6, 22), (8, 14); a max_depth=1 regression tree. The label at x = 2 is raised from 6 to 8. Where does the prediction change?"
            steps={[
              { title: "Where does the split go?", body: <p>The obvious gap is between x = 3 and x = 5: left {"{2, 6, 4}"} (mean 4), right {"{18, 22, 14}"} (mean 18). Any other split mixes a low label with high ones and has a much larger MSE. Threshold halfway: x ≤ 4.</p> },
              { title: "After raising 6 to 8", body: <p>The left labels {"{2, 8, 4}"} are still far below the right ones, so the split stays at x ≤ 4. The left mean becomes 14/3 ≈ 4.67; the right mean is still 18.</p> },
              { title: "Answer", body: <p>(B) For all x ≤ 4: the whole left leaf moves, not only x = 2 (a leaf predicts one constant for its whole region); the right leaf is untouched. Checked with scikit-learn: 4.00 → 4.67 on the left, 18 on the right both times.</p> },
            ]}
          />
          <Think q="Can a regression tree predict a value larger than every training label?">
            No: each leaf predicts an average of training labels, which lies between their min and max. Trees can't extrapolate (unlike
            a linear model).
          </Think>
          <Remember
            items={[
              "Regression trees swap the impurity for the MSE around the node's mean, and a leaf predicts that mean.",
              "Everything else (thresholds, weighted score, stopping) is unchanged: CART.",
              "A leaf predicts one constant for its whole region, and a tree can't predict outside the range of its training labels.",
            ]}
          />
          <Slides lecture={9} pages="29–34" />
        </>
      ),
    },
    {
      id: "random-forests",
      title: "Random forests: bootstrap, random features, vote",
      summary: "A single tree is fragile; many trees grown on bootstrapped data with random feature subsets, then voted, average the arbitrariness away.",
      body: () => (
        <>
          <H>Trees are fragile</H>
          <p>
            Moving one training point can flip a split, and early splits cascade into completely different trees. In the hiring example
            the root had a tie: the GPA-first tree and the TOEFL-first tree fit the training data equally well but disagree on some new
            applicants. Idea: train <strong>many</strong> trees and average their predictions. This averaging has a strong
            regularizing effect.
          </p>
          <H>Making the trees different</H>
          <p>
            Averaging only helps if the trees are different: 100 copies of the same tree vote exactly like one tree. The tree
            algorithm is deterministic, so the same data always gives the same tree. A random forest injects randomness in two places.
          </p>
          <p>
            <strong>Randomize the data: bootstrapping.</strong> Each tree gets its own training set, made by drawing N rows{" "}
            <strong>with replacement</strong> from the N training rows. Some rows appear twice or more, others not at all, and the
            data set keeps its size N. Each tree sees a slightly different version of the data.
          </p>
          <p>
            <strong>Randomize the algorithm: random feature subsets.</strong> At every node, the tree only searches a random subset
            of the features (typically <M>{t`\sqrt D`}</M> of the D) for the best split. A feature that would dominate every tree's
            root is now unavailable at some nodes, so the trees are forced to try other splits.
          </p>
          <Callout kind="note">
            Why not just subsample fewer than N points? That shrinks each tree's training set. A bootstrap sample has N points but
            leaves out about 37% of the distinct rows. One draw misses a given row with probability 1 − 1/N. All N draws are
            independent, so together they miss it with probability <M>{t`(1 - 1/N)^N`}</M>, which approaches{" "}
            <M>{t`e^{-1}\approx0.37`}</M> as N grows.
          </Callout>
          <Formula
            title="Random forest"
            plain="Grow R full trees, each on its own bootstrap sample with random feature subsets at every node; predict by majority vote (classification) or by averaging (regression)."
            tex={t`\text{for } r = 1,\dots,R:\ \ \mathcal D_r = \text{bootstrap}(\mathcal D),\ \ \text{tree}_r = \text{grow}(\mathcal D_r);\qquad \hat y(\mathbf x) = \text{majority vote of } \text{tree}_r(\mathbf x)`}
            symbols={[
              [t`R`, "number of trees (n_estimators in scikit-learn)"],
              [t`\mathcal D_r`, "bootstrapped data set of tree r"],
              ["\\text{grow}", "a fully grown, unregularized tree; the forest itself regularizes"],
            ]}
          />
          <p>
            The R trees are independent, so training parallelizes perfectly. "Bootstrap, then aggregate" is called{" "}
            <strong>bagging</strong> and works for any model; random forest = bagging of trees + random feature subsets.
          </p>
          <CodeWalk
            title="A random forest in a few lines (slide code)"
            code={py`
N, R = len(y), 100
rng, trees = np.random.default_rng(0), []
for r in range(R):
    idx = rng.choice(N, size=N, replace=True)
    tree = DecisionTreeClassifier(max_features="sqrt", random_state=r)
    trees.append(tree.fit(X[idx], y[idx]))
votes = [t.predict([[3.1, 70]])[0] for t in trees]
np.bincount(votes)
`}
            steps={[
              { line: 1, say: <>5 applicants, 100 trees.</> },
              { line: 4, say: <><code>rng.choice(N, size=N, replace=True)</code>: N random row indices, repeats allowed: one bootstrap sample.</>, vars: [["idx (e.g.)", "[1, 3, 0, 0, 4]"]] },
              { line: 5, say: <><code>max_features="sqrt"</code>: at each node, consider only √D random features (here 1 of 2). No max_depth: fully grown.</> },
              { line: 6, say: <><code>X[idx]</code> gathers the bootstrapped rows (X is a NumPy array).</> },
              { line: 7, say: <>Every tree votes on the applicant (3.1, 70).</> },
              { line: 8, say: <><code>np.bincount</code> counts how often each class was voted.</>, vars: [["result", "array([65, 35]): 65 trees say 0, so do not hire"]] },
            ]}
          />
          <PyCell
            title="Run it (and compare with RandomForestClassifier)"
            code={py`
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

X = np.array([[2.5, 70], [3.0, 65], [3.5, 80], [4.0, 60], [4.0, 70]])
y = np.array([0, 0, 1, 0, 1])
N, R = len(y), 100
rng, trees = np.random.default_rng(0), []
for r in range(R):
    idx = rng.choice(N, size=N, replace=True)
    trees.append(DecisionTreeClassifier(max_features="sqrt", random_state=r).fit(X[idx], y[idx]))
votes = [t.predict([[3.1, 70]])[0] for t in trees]
print(np.bincount(votes))

forest = RandomForestClassifier(n_estimators=100, random_state=0).fit(X, y)
print(forest.predict([[3.1, 70]]), forest.predict_proba([[3.1, 70]]).round(2))
`}
          />
          <p className="muted">The vote count depends on the random draws (65/35 with this seed in the lecture); the conclusion, "do not hire", is the majority.</p>
          <H>Why random features help</H>
          <p>
            The lecture compares two ensembles on the 8 × 8 digits (64 features, 10 classes), both with bootstrapped trees. In the
            first, every split searches all 64 pixels; in the random forest, every split searches a random 8. Two trees of the first
            ensemble agree on 71% of test images, two forest trees on only 60%. Each forest tree is a bit worse on its own, but
            because the trees <strong>err differently</strong>, their mistakes cancel in the vote. From R = 6 trees on, the random
            forest has the lower test error, and at R = 300 it is 2.8% against 5.7%.
          </p>
          <Table
            head={["", "Decision tree", "Random forest"]}
            rows={[
              ["number of trees", "one", "many"],
              ["generalization", "worse", "better"],
              ["computational cost", "low", "higher"],
              ["interpretability", "good", "low"],
              ["feature scaling needed?", "no", "no"],
            ]}
          />
          <Callout kind="intuition">
            No normalization needed: a split thresholds one feature, so shifting or scaling that feature just moves the threshold. (The
            RBF SVM and neural networks, in contrast, depend on feature scales.)
          </Callout>
          <Steps
            problem
            title="Exam practice (2 points): trees = [tree_1, tree_1, tree_2], majority vote; tree_1 is right on 60% of the test set, tree_2 on 80%. Accuracy of the vote?"
            steps={[
              { title: "Look at the votes", body: <p>tree_1 votes twice. Two of three votes always agree with tree_1, so the majority is always tree_1's prediction.</p> },
              { title: "Answer", body: <p>(B) 60%. Voting copies of the same model adds nothing: an ensemble only helps when its members make <strong>different</strong> errors.</p> },
            ]}
          />
          <Remember
            items={[
              "A single tree is fragile: small data changes can change the whole tree (high variance).",
              "Random forest: R trees, each on a bootstrap sample (N rows drawn with replacement), each split searching a random subset of features; then vote.",
              "Averaging helps only if the trees err differently; more trees never overfit by themselves.",
              "No feature scaling needed: a threshold moves with the feature.",
            ]}
          />
          <Slides lecture={9} pages="36–44" />
        </>
      ),
    },
    {
      id: "adaboost",
      title: "Boosting and AdaBoost, by hand",
      summary: "Train weak learners one after another, each on sample weights that emphasize the previous mistakes; combine them by their amount of say α = ln((1 − ε)/ε).",
      body: () => (
        <>
          <H>From hoping to forcing uncorrelated errors</H>
          <p>
            Bagging helps more, the more differently its models err. Different data, bootstrap samples, random features or different
            hyperparameters all only <em>hope</em> for uncorrelated errors. <strong>Boosting</strong> trains the models{" "}
            <strong>sequentially</strong>, each one explicitly fixing the errors of the ones before.
          </p>
          <p>
            Think of studying for an exam with practice problems. After a first pass you don't re-read everything equally: you go back
            to the problems you got wrong and spend more time on them. Boosting does the same. Every training point carries a weight,
            the points the current model gets wrong have their weight increased, and the next model is trained on the reweighted data,
            so it concentrates on what the previous ones missed. At the end, all models vote, and the more accurate ones get a bigger
            say.
          </p>
          <p>
            Notice that the two ensembles start from opposite ends. A random forest averages <strong>strong</strong> models: fully
            grown trees that each fit the training data well but overfit in their own way, and the vote cancels out their
            individual quirks. Boosting adds up <strong>weak</strong> models, each only a little better than guessing, and every round
            adds a little more of what is still missing. Bagging fixes models that vary too much; boosting fixes models that are too
            simple. Side by side:
          </p>
          <Table
            head={["", "Bagging / random forest", "Boosting (AdaBoost)"]}
            rows={[
              ["training", "models independent, in parallel", "models one after another, each depends on the previous"],
              ["each model", "strong (fully grown tree)", <>a <strong>weak learner</strong>: only slightly better than chance (often a stump)</>],
              ["data", "bootstrap samples", "all data, with sample weights that grow on mistakes"],
              ["combination", "equal votes", <>votes weighted by each model's <strong>amount of say</strong> α_r</>],
            ]}
          />
          <H>Two design choices, before the formula</H>
          <p>
            AdaBoost has to answer two questions every round. Both answers use the current model's <strong>weighted error</strong> ε:
            the total weight of the points it gets wrong. (The weights always sum to 1, so ε = 0.25 means "wrong on a quarter of the
            weight".)
          </p>
          <p>
            <strong>1. How much should the mistakes' weights grow?</strong> Too little, and the next model can simply repeat the
            current one. Too much, and the next model ignores everything else. AdaBoost picks the factor that puts the current model
            at exactly <strong>chance level</strong> on the new weights: it multiplies every mistake's weight by{" "}
            <M>{t`\frac{1-\epsilon}{\epsilon}`}</M>. The mistakes' total weight ε becomes{" "}
            <M>{t`\epsilon\cdot\frac{1-\epsilon}{\epsilon} = 1-\epsilon`}</M>, the same as the correct points' total, so after
            renormalizing the current model is right on exactly half the weight. The next model therefore can't succeed by copying it;
            it has to get some of the current mistakes right. (Example: ε = 0.25 → mistakes × 3, from ¼ to ¾, the same as the correct
            ¾.)
          </p>
          <p>
            <strong>2. How much say should the model get in the final vote?</strong> More for a more accurate model. AdaBoost uses
            the logarithm of the same factor, <M>{t`\alpha = \ln\frac{1-\epsilon}{\epsilon}`}</M>: the log of the odds that the model
            is right. It behaves the way a vote should:
          </p>
          <ul>
            <li>ε = 0.5 (a coin flip): α = ln 1 = 0, no say at all;</li>
            <li>ε → 0 (nearly perfect): α grows without limit;</li>
            <li>ε &gt; 0.5 (worse than chance): α &lt; 0, its votes are flipped, which turns it into a better-than-chance model.</li>
          </ul>
          <p>
            Log-odds are the natural unit for adding up evidence (Lecture 3's logits are log-odds too), and that's what the final
            vote <M>{t`\sum_r\alpha_rh_r(\mathbf x)`}</M> does. The lecture states the formula without deriving it; it comes from
            viewing AdaBoost as minimizing an exponential loss.
          </p>
          <H>The algorithm (binary, labels ±1)</H>
          <Formula
            title="AdaBoost"
            plain="Start with equal weights. Each round: train a weak learner on the weighted data, measure its weighted error ε, give it a say α = ln((1 − ε)/ε), multiply the weights of its mistakes by e^α, renormalize. Predict with the sign of the say-weighted vote."
            tex={t`\begin{aligned}
&w_n = \tfrac1N;\quad\text{for } r = 1,\dots,R:\\
&\quad\epsilon_r = \sum_n w_n\,\mathbb 1[h_r(\mathbf x_n)\ne y_n],\qquad \alpha_r = \ln\frac{1-\epsilon_r}{\epsilon_r}\\
&\quad\hat w_n = w_n\,e^{\alpha_r\mathbb 1[h_r(\mathbf x_n)\ne y_n]},\qquad w_n\leftarrow\frac{\hat w_n}{\sum_{n'}\hat w_{n'}}\\
&\hat y(\mathbf x) = \operatorname{sign}\Big(\sum_r\alpha_r h_r(\mathbf x)\Big)
\end{aligned}`}
            symbols={[
              [t`w_n`, "sample weight of point n (they sum to 1)"],
              [t`\epsilon_r`, "weighted error rate: the total weight of the points h_r gets wrong"],
              [t`\alpha_r`, "amount of say: large for a good model, 0 for a random one (ε = 0.5), negative for a bad one (flip its votes)"],
              [t`e^{\alpha_r} = \tfrac{1-\epsilon_r}{\epsilon_r}`, "the factor applied to the weights of the mistakes (ε = 0.25 → 3×)"],
              [t`h_r(\mathbf x)\in\{-1,+1\}`, "weak learner r's vote"],
            ]}
          />
          <p className="muted">
            Some texts use <M>{t`\alpha_r = \tfrac12\ln\tfrac{1-\epsilon_r}{\epsilon_r}`}</M>: every α is halved, so the sign of the sum,
            and every prediction, stays the same.
          </p>
          <Think q="Optional: where does ln((1 − ε)/ε) come from?">
            Give the model a vote β. The exponential loss charges <M>{t`e^{-\beta}`}</M> for a correct point and <M>{t`e^{\beta}`}</M>{" "}
            for a mistake. The correct points weigh 1 − ε in total and the mistakes ε, so the loss is{" "}
            <M>{t`(1-\epsilon)e^{-\beta} + \epsilon e^{\beta}`}</M>. Set its derivative to zero:{" "}
            <M>{t`\epsilon e^{\beta} = (1-\epsilon)e^{-\beta}`}</M>. Multiply by <M>{t`e^{\beta}`}</M> and divide by ε:{" "}
            <M>{t`e^{2\beta} = \frac{1-\epsilon}{\epsilon}`}</M>, so <M>{t`\beta = \tfrac12\ln\frac{1-\epsilon}{\epsilon}`}</M>. The
            lecture drops the ½, which changes no prediction.
          </Think>
          <H>Training a weak learner on weighted data</H>
          <p>
            With sample weights, every count becomes a sum of weights: class fractions use <M>{t`\sum_{n: y_n = k}w_n/\sum_nw_n`}</M>,
            a split's score uses the children's total weights <M>{t`W_L I_L + W_R I_R`}</M> (with <M>{t`W_L + W_R = 1`}</M>), and a
            leaf predicts the class with the most weight.
          </p>
          <H>Worked example: four points, three stumps</H>
          <Table
            head={["point n", "1", "2", "3", "4"]}
            rows={[["x", "1", "2", "3", "4"], ["y", "−1", "+1", "−1", "+1"], ["w at start", "1/4", "1/4", "1/4", "1/4"]]}
          />
          <Steps
            title="Three rounds of AdaBoost with stumps (candidate splits x ≤ 1.5, 2.5, 3.5)"
            steps={[
              { title: "Round 1: score the splits", body: <><p>x ≤ 1.5: left {"{1}"} pure (W = ¼), right {"{2, 3, 4}"} with labels (+, −, +), shares ⅓/⅔: <M>{t`I_R = 1 - \tfrac19 - \tfrac49 = \tfrac49`}</M>, <M>{t`I = \tfrac34\cdot\tfrac49 = \tfrac13`}</M>.</p><p>x ≤ 2.5: 0.50; x ≤ 3.5: 0.33 (tie: take the first). h₁: x ≤ 1.5 → −1, else +1.</p></> },
              { title: "Round 1: error, say, weights", body: <><p>h₁ misses point 3: <M>{t`\epsilon_1 = \tfrac14`}</M>, <M>{t`\alpha_1 = \ln\tfrac{3/4}{1/4} = \ln3\approx1.10`}</M>.</p><MB>{t`\hat{\mathbf w} = (\tfrac14, \tfrac14, \tfrac34, \tfrac14),\ \text{sum } \tfrac32\ \Rightarrow\ \mathbf w = (\tfrac16, \tfrac16, \tfrac12, \tfrac16)`}</MB></> },
              { title: "Round 2", body: <><p>Score x ≤ 3.5 with the new weights. Left, {"{1, 2, 3}"}: class −1 weighs <M>{t`\tfrac16 + \tfrac12 = \tfrac46`}</M>, class +1 weighs <M>{t`\tfrac16`}</M>, total <M>{t`W_L = \tfrac56`}</M>. The shares are 4/5 and 1/5, so <M>{t`I_L = 1 - 0.64 - 0.04 = 0.32`}</M>. The right side, {"{4}"}, is pure. <M>{t`I = \tfrac56\cdot0.32\approx0.27`}</M>.</p><p>The same way: x ≤ 1.5 gives 0.40, x ≤ 2.5 gives 0.42. The lowest is <b>x ≤ 3.5</b>. h₂: x ≤ 3.5 → −1, else +1. It misses point 2: <M>{t`\epsilon_2 = \tfrac16`}</M>, <M>{t`\alpha_2 = \ln5\approx1.61`}</M>.</p><MB>{t`\hat{\mathbf w} = (\tfrac16, \tfrac56, \tfrac12, \tfrac16),\ \text{sum } \tfrac53\ \Rightarrow\ \mathbf w = (\tfrac1{10}, \tfrac12, \tfrac3{10}, \tfrac1{10})`}</MB></> },
              { title: "Round 3", body: <p>Scores for x ≤ 1.5, 2.5, 3.5: 0.40, <b>0.32</b>, 0.44. h₃: x ≤ 2.5 → <strong>+1</strong>, else −1 (the heavy point 2 decides the left leaf). It misses points 1 and 4: <M>{t`\epsilon_3 = \tfrac1{10} + \tfrac1{10} = \tfrac15`}</M>, <M>{t`\alpha_3 = \ln4\approx1.39`}</M>.</p> },
              { title: "Combine", body: <><MB>{t`\hat y(x) = \operatorname{sign}\big(\ln3\cdot h_1(x) + \ln5\cdot h_2(x) + \ln4\cdot h_3(x)\big)`}</MB><p>x = 1: <M>{t`-\ln3 - \ln5 + \ln4 = \ln\tfrac4{15} < 0`}</M> → −1 ✓. x = 2: <M>{t`\ln3 - \ln5 + \ln4 = \ln\tfrac{12}5 > 0`}</M> → +1 ✓. x = 3: <M>{t`\ln\tfrac3{20} < 0`}</M> → −1 ✓. x = 4: <M>{t`\ln\tfrac{15}4 > 0`}</M> → +1 ✓.</p></> },
              { title: "Read it", body: <p>No single stump gets all four points right; together they do. Each round latched onto a different part of the data.</p> },
            ]}
          />
          <PyCell
            title="Check the three rounds with exact fractions"
            code={py`
from fractions import Fraction as F
import math

x = [1, 2, 3, 4]
y = [-1, 1, -1, 1]
w = [F(1, 4)] * 4
stumps = [(1.5, -1, 1), (3.5, -1, 1), (2.5, 1, -1)]   # (threshold, left label, right label), as found above
total = [0.0] * 4
for t, left, right in stumps:
    h = [left if xi <= t else right for xi in x]
    eps = sum(wi for wi, hi, yi in zip(w, h, y) if hi != yi)
    alpha = math.log((1 - eps) / eps)
    print(f"stump x<={t}: eps = {eps}, alpha = {alpha:.3f}")
    total = [s + alpha * hi for s, hi in zip(total, h)]
    w_hat = [wi * ((1 - eps) / eps if hi != yi else 1) for wi, hi, yi in zip(w, h, y)]
    w = [wi / sum(w_hat) for wi in w_hat]
    print("   new weights:", [str(wi) for wi in w])
print("predictions:", [1 if s > 0 else -1 for s in total], " labels:", y)
`}
          />
          <H>Exam practice: the reset to chance, in general</H>
          <Steps
            problem
            title="Exam practice (4 points): model r has weighted error ε_r = 0.1. Its weighted error on the updated, normalized weights?"
            steps={[
              { title: "Before normalizing", body: <p>The mistakes' total weight ε is multiplied by <M>{t`\tfrac{1-\epsilon}{\epsilon}`}</M>: <M>{t`\epsilon\cdot\tfrac{1-\epsilon}{\epsilon} = 1 - \epsilon`}</M>. The correct points keep their total <M>{t`1 - \epsilon`}</M>.</p> },
              { title: "Normalize", body: <MB>{t`\text{new error} = \frac{1-\epsilon}{(1-\epsilon) + (1-\epsilon)} = \frac12`}</MB> },
              { title: "Answer", body: <p>(D) 0.50, whatever ε was. On the new weights the last model is no better than chance, so the next round must find something new.</p> },
            ]}
          />
          <H>Weak learners: stumps, and how weak is too weak</H>
          <p>
            AdaBoost works with any weak learner (even neural networks), but the usual one is a <strong>decision stump</strong>, a tree
            with <code>max_depth=1</code> (scikit-learn's default): <code>AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=R)</code>.
          </p>
          <p>
            How weak should the weak learner be? The lecture tries trees of different depths on the digits (10 classes, 300 rounds).
            A weak learner has to beat chance, which with 10 classes means more than 10% accuracy. <strong>Stumps</strong> pass, but
            only just: one cut can't tell 10 digits apart, and the ensemble reaches 15.1% test error. <strong>Trees of depth 6 to
            9</strong> are the sweet spot, at about 2% test error, better than the random forest's 2.8%. <strong>Fully grown
            trees</strong> are too strong: the first tree already classifies every training point correctly, so there are no mistakes
            left to reweight and the later rounds have nothing to fix. The ensemble is effectively one overfitted tree, at 17.4%.
          </p>
          <Think q="A weak learner has weighted error ε = 0.5. What is its say, and what happens to the weights?">
            α = ln(0.5/0.5) = 0: it gets no say, and the mistakes are multiplied by e⁰ = 1, so the weights don't change. A model as good
            as a coin flip contributes nothing.
          </Think>
          <Think q="ε = 0.8. What does AdaBoost do with this model?">
            α = ln(0.2/0.8) = −ln 4 &lt; 0: its votes count negatively, i.e. it's used flipped, which makes it a good model with 80%
            weighted accuracy.
          </Think>
          <Remember
            items={[
              "Boosting trains weak learners one after another, each on weights that emphasize the previous mistakes.",
              "Weighted error ε; mistakes × (1 − ε)/ε, which resets the last model to 50% error; then renormalize.",
              "Amount of say α = ln((1 − ε)/ε): 0 for a coin flip, negative for worse than chance.",
              "Predict with sign(Σ α_r h_r(x)). Stumps are the usual weak learner; fully grown trees leave nothing to fix.",
            ]}
          />
          <Slides lecture={9} pages="46–64, 68–71" />
        </>
      ),
    },
  ],
};
