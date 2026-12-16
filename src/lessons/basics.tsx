import { Callout, H, M, MB, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { glossary } from "../glossary";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const basics: Lecture = {
  id: "start",
  number: 0,
  title: "Read this first",
  label: "Start here",
  short: "Start",
  sections: [
    {
      id: "notation",
      title: "How to read the notation",
      summary: "Every symbol the slides use, what to say when you read it, what it means, and the NumPy line that computes it.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The slides pack a lot into a few symbols. Once you can read a formula out loud in plain words, most of them turn out
            to say something simple, like "average the squared errors". This page is the decoder: every symbol, what to say
            when you see it, and the NumPy code that does the same thing.
          </p>
          <H>The letters that are always the same</H>
          <Table
            head={["Letter", "Always means", "Example"]}
            rows={[
              [<M>N</M>, "number of examples (rows of the data)", "150 flowers in the iris data"],
              [<M>D</M>, "number of features per example (columns)", "4 measurements per flower"],
              [<M>K</M>, "number of classes (or outputs)", "3 iris species, 10 digits"],
              [<M>P</M>, "number of parameters", "D + 1 for linear regression"],
              [<M>B</M>, "minibatch size", "100 examples per gradient step"],
              [<M>H</M>, "number of hidden units in a layer", "32 neurons"],
              [<><M>n</M>, <M>d</M>, <M>k</M></>, "the index of one example, one feature, one class", <><M>{t`x_{n,d}`}</M> = feature d of example n</>],
              [<M>{t`\theta`}</M>, "all the parameters together (theta)", "(w, b)"],
              [<><M>w</M>, <M>b</M></>, "weights and bias", <M>{t`\hat y = wx + b`}</M>],
              [<M>{t`\eta`}</M>, "the learning rate (eta)", "0.1"],
              [<M>{t`\lambda`}</M>, "the regularization strength (lambda)", "0.01"],
            ]}
          />
          <H>The symbols, decoded</H>
          <div className="table-wrap">
            <Table
              head={["Symbol", "Say", "Means", "NumPy"]}
              rows={[
                [<M>{t`x_n`}</M>, "x sub n", "the n-th example (subscripts are indices)", <code>X[n]</code>],
                [<M>{t`\mathbf x`}</M>, "bold x", "a vector (bold lowercase)", <code>x</code>, ],
                [<M>{t`\mathbf X`}</M>, "bold capital X", "a matrix (bold capital)", <code>X</code>],
                [<M>{t`\mathbf X\in\mathbb R^{N\times D}`}</M>, "X is a real N by D matrix", <>X has N rows and D columns of real numbers; <M>\in</M> means "is in" or "has the type"</>, <code>X.shape == (N, D)</code>],
                [<M>{t`\hat y`}</M>, "y hat", "a prediction (the hat means 'estimated')", <code>y_hat</code>],
                [<M>{t`\tilde{\mathbf x}`}</M>, "x tilde", "x with a 1 appended (for the bias)", <code>np.append(x, 1)</code>],
                [<M>{t`\mathbf x^\top`}</M>, "x transpose", "column ↔ row; for a matrix, rows ↔ columns", <code>X.T</code>],
                [<M>{t`\mathbf a^\top\mathbf b`}</M>, "a transpose b", "dot product: multiply entry by entry, add up", <code>a @ b</code>],
                [<M>{t`\sum_{n=1}^N a_n`}</M>, "sum over n from 1 to N of a n", "add up a₁ + a₂ + … + a_N", <code>a.sum()</code>],
                [<M>{t`\frac1N\sum_{n=1}^N a_n`}</M>, "one over N times the sum", "the average (mean)", <code>a.mean()</code>],
                [<M>{t`\odot`}</M>, "element-wise product", "multiply entry by entry (same shapes)", <code>a * b</code>],
                [<M>{t`\|\theta\|_2^2`}</M>, "squared L2 norm of theta", "sum of the squared entries", <code>(theta ** 2).sum()</code>],
                [<M>{t`\frac{\partial J}{\partial\theta_m}`}</M>, "partial J by partial theta m", "slope of J when only θₘ moves", "—"],
                [<M>{t`\nabla_\theta J`}</M>, "gradient of J with respect to theta", "all the partial derivatives as a vector, same shape as θ", <code>grad</code>],
                [<M>{t`\arg\min_\theta J(\theta)`}</M>, "arg min over theta of J", "the θ that makes J smallest (not the smallest value itself)", "—"],
                [<M>{t`\theta_t,\ \theta_{t+1}`}</M>, "theta at step t, t plus 1", "the parameters before and after one update", <code>theta = theta - lr * grad</code>],
                [<M>{t`\ln x,\ e^x`}</M>, "natural log of x, e to the x", "the natural logarithm and the exponential (inverse of each other)", <code>np.log(x), np.exp(x)</code>],
                [<M>{t`\sigma(z)`}</M>, "sigma of z", "the sigmoid function", <code>1 / (1 + np.exp(-z))</code>],
                [<M>{t`\mathbb 1[\hat y_n = y_n]`}</M>, "indicator", "1 if the condition is true, else 0", <code>(y_hat == y)</code>],
                [<M>{t`\lfloor x\rfloor`}</M>, "floor of x", "round down to a whole number", <code>np.floor(x)</code>],
                [<M>{t`f:\mathbb R^D\to\mathbb R^K`}</M>, "f maps R D to R K", "f takes D numbers in and gives K numbers out", "—"],
                [<M>{t`\mathbf W^{(1)}`}</M>, "W superscript one", "the weights of layer 1 (a label, not a power)", <code>model[0].weight</code>],
              ]}
            />
          </div>
          <H>How to read any formula</H>
          <Steps
            title="Example: the mean squared error"
            steps={[
              { title: "Find what's being defined (left of the =)", body: <><MB>{t`J(\theta) = \frac1N\sum_{n=1}^N(\hat y_n - y_n)^2`}</MB><p>J of θ: the loss, as a function of the parameters.</p></> },
              { title: "Find the loop: which index runs, and from where to where?", body: <p><M>{t`\sum_{n=1}^N`}</M>: n runs over all N examples. Everything with a subscript n belongs to one example.</p> },
              { title: "Read the inside for one example", body: <p><M>{t`(\hat y_n - y_n)^2`}</M>: the prediction for example n minus its label, squared.</p> },
              { title: "Read the outside", body: <p><M>{t`\frac1N\sum`}</M> = add up and divide by N = average. So: "the average, over all examples, of the squared prediction error".</p> },
              { title: "Translate to code", body: <p><code>J = ((y_hat - y) ** 2).mean()</code>. The loop over n disappears because NumPy works on all entries at once.</p> },
              { title: "Check the shapes", body: <p><code>y_hat</code> and <code>y</code> are both (N,); the result is one number. If they had different shapes, broadcasting could silently give an (N, N) array.</p> },
            ]}
          />
          <PyCell
            code={py`
import numpy as np
y_hat = np.array([0.4, 1.0, 1.6])     # predictions for N = 3 examples
y = np.array([0.2, 1.1, 1.7])         # labels
N = len(y)

J_loop = 0.0
for n in range(N):                    # the sum, written as a loop
    J_loop += (y_hat[n] - y[n]) ** 2
J_loop = J_loop / N                   # ... divided by N

J_vec = ((y_hat - y) ** 2).mean()     # the same thing, vectorized
print(round(J_loop, 4), round(J_vec, 4))
`}
          />
          <Callout kind="intuition">
            Most formulas in this course are one of three shapes: an <strong>average over examples</strong> (losses), a
            <strong> weighted sum over features</strong> (a linear model: <M>{t`\theta^\top\tilde{\mathbf x}`}</M>), or an
            <strong> update rule</strong> (new θ = old θ minus something). Spot which one you're looking at first.
          </Callout>
          <H>Practise</H>
          <Think q={<>Read this out loud in plain words: <M>{t`\text{Acc} = \frac1N\sum_{n=1}^N\mathbb 1[\hat y_n = y_n]`}</M></>}>
            "The average over all examples of 1 if the prediction is right, 0 if it's wrong": the fraction of correct predictions.
            In code: <code>(y_hat == y).mean()</code>.
          </Think>
          <Think q={<>What does <M>{t`\theta_{t+1} = \theta_t - \eta\nabla_\theta J(\theta_t)`}</M> say?</>}>
            "The new parameters are the old ones minus the learning rate times the gradient of the loss at the old parameters": one
            gradient-descent step. In code: <code>theta = theta - lr * grad</code>.
          </Think>
          <Think q={<>If <M>{t`\mathbf X\in\mathbb R^{N\times D}`}</M> and <M>{t`\mathbf w\in\mathbb R^D`}</M>, what is the shape of <M>{t`\mathbf X\mathbf w`}</M>, and what does entry n hold?</>}>
            Shape (N,): one number per example. Entry n is the dot product of example n's features with the weights,
            <M>{t`\ \mathbf x_n^\top\mathbf w`}</M>.
          </Think>
          <p>
            If the <em>Python</em> in the code cells is what's unfamiliar, read{" "}
            <a href="#/labs/python">Python you need to read the lab code</a> next; then <a href="#/labs/numpy">NumPy from zero</a>.
          </p>
        </>
      ),
    },
    {
      id: "math",
      title: "The math you need",
      summary: "Powers and logs, slopes, the chain rule, and matrix products: the few rules every derivation in the course uses, each with numbers.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The lectures use a handful of rules without explaining them. They are all here, each with a small example. Come back
            to this page whenever a step in a derivation isn't clear.
          </p>
          <H>1. Powers of e, and the logarithm</H>
          <p>
            <M>e</M> is a fixed number, about 2.718. The natural logarithm <M>\ln</M> is the reverse of <M>{t`e^x`}</M>: it answers
            "e to what power gives this number?". So <M>{t`\ln(e^x) = x`}</M> and <M>{t`e^{\ln x} = x`}</M>.
          </p>
          <Table
            head={["Rule", "Example"]}
            rows={[
              [<M>{t`e^0 = 1,\qquad \ln 1 = 0`}</M>, "a score of 0 becomes 1 in the softmax"],
              [<M>{t`e^a\cdot e^b = e^{a+b}`}</M>, <M>{t`e^2\cdot e^3 = e^5`}</M>],
              [<M>{t`e^{-a} = \tfrac1{e^a}`}</M>, <><M>{t`e^{-1} = \tfrac1{2.718} \approx 0.37`}</M> (always positive)</>],
              [<M>{t`\ln(a\cdot b) = \ln a + \ln b`}</M>, "a product of probabilities becomes a sum"],
              [<M>{t`\ln\tfrac1a = -\ln a`}</M>, <M>{t`-\ln 0.5 = \ln 2 \approx 0.69`}</M>],
              [<M>{t`\ln(a^n) = n\ln a`}</M>, <M>{t`\ln 4 = \ln 2^2 = 2\ln 2 \approx 1.39`}</M>],
            ]}
          />
          <p>
            Worth knowing by heart: <M>{t`\ln 2 \approx 0.69`}</M> and <M>{t`\ln 10 \approx 2.30`}</M>. The log of a number between 0 and
            1 is negative, and it goes to <M>-\infty</M> as the number goes to 0.
          </p>
          <H>2. The derivative is a slope</H>
          <p>
            <M>{t`J'(\theta)`}</M>, also written <M>{t`\frac{dJ}{d\theta}`}</M>, says how much J changes if θ changes a little, per unit of
            change. A slope of 6 means: move θ by 0.01, and J goes up by about 0.06.
          </p>
          <Steps
            title="Why the derivative of θ² is 2θ"
            steps={[
              { title: "Move θ by a tiny ε and see how much θ² changes", body: <MB>{t`(\theta+\epsilon)^2 - \theta^2 = \theta^2 + 2\theta\epsilon + \epsilon^2 - \theta^2 = 2\theta\epsilon + \epsilon^2`}</MB> },
              { title: "Divide by ε to get the change per unit", body: <MB>{t`\frac{2\theta\epsilon + \epsilon^2}{\epsilon} = 2\theta + \epsilon`}</MB> },
              { title: "Let ε go to 0", body: <p>What is left is <M>{t`2\theta`}</M>. At θ = 3 the slope is 6.</p> },
            ]}
          />
          <Table
            head={["Function of θ", "Derivative", "In words"]}
            rows={[
              [<M>c</M>, <M>0</M>, "a constant doesn't change"],
              [<M>{t`c\,\theta`}</M>, <M>c</M>, "a straight line has the same slope everywhere"],
              [<M>{t`\theta^2`}</M>, <M>{t`2\theta`}</M>, <>in general <M>{t`\theta^n \to n\,\theta^{n-1}`}</M></>],
              [<M>{t`e^\theta`}</M>, <M>{t`e^\theta`}</M>, "its own derivative"],
              [<M>{t`\ln\theta`}</M>, <M>{t`1/\theta`}</M>, "steep near 0, flat far out"],
              [<M>{t`f + g`}</M>, <M>{t`f' + g'`}</M>, "a sum: differentiate each term"],
              [<M>{t`c\cdot f`}</M>, <M>{t`c\cdot f'`}</M>, "a constant factor stays in front"],
            ]}
          />
          <H>3. The chain rule</H>
          <p>
            Most losses are functions inside functions. The rule: <strong>the derivative of the outside, times the derivative of
            the inside</strong>.
          </p>
          <Steps
            title="Example: J = (3θ − 5)² at θ = 2"
            steps={[
              { title: "Name the inside", body: <MB>{t`u = 3\theta - 5,\qquad J = u^2`}</MB> },
              { title: "Derivative of the outside, with respect to u", body: <MB>{t`\frac{dJ}{du} = 2u`}</MB> },
              { title: "Derivative of the inside, with respect to θ", body: <MB>{t`\frac{du}{d\theta} = 3`}</MB> },
              { title: "Multiply", body: <MB>{t`\frac{dJ}{d\theta} = 2u\cdot3 = 6\,(3\theta - 5)`}</MB> },
              { title: "Put in θ = 2", body: <MB>{t`6\cdot(6 - 5) = 6`}</MB> },
              { title: "Why multiply?", body: <p>If θ moves by 0.01, then u moves 3 times as much, and J moves 2u times as much as u. The factors multiply, like gears.</p> },
            ]}
          />
          <p>
            If θ influences J through <strong>several paths</strong>, work out each path and <strong>add</strong> the results. This
            is used for networks (Lecture 4) and for RNNs (Lecture 6).
          </p>
          <H>4. Several parameters: partial derivatives</H>
          <p>
            <M>{t`\frac{\partial J}{\partial\theta_1}`}</M> means: only θ₁ moves, and everything else is treated as a constant number. For{" "}
            <M>{t`J = \theta_1^2 + 5\theta_1\theta_2`}</M>:
          </p>
          <MB>{t`\frac{\partial J}{\partial\theta_1} = 2\theta_1 + 5\theta_2,\qquad \frac{\partial J}{\partial\theta_2} = 5\theta_1`}</MB>
          <p>
            (For θ₂, the term <M>{t`\theta_1^2`}</M> is a constant, so it disappears.) The list of all partial derivatives is the{" "}
            <strong>gradient</strong>.
          </p>
          <H>5. Vectors and matrices</H>
          <Table
            head={["Operation", "How", "Example"]}
            rows={[
              ["dot product", "multiply entries at the same position, add up: one number", <M>{t`(1,2)\cdot(3,4) = 1\cdot3 + 2\cdot4 = 11`}</M>],
              ["length (norm)", "square, add up, take the root", <M>{t`\|(3,4)\| = \sqrt{9+16} = 5`}</M>],
              ["matrix × vector", "dot product of each row with the vector", <M>{t`\begin{pmatrix}1&2\\3&4\end{pmatrix}\begin{pmatrix}5\\6\end{pmatrix} = \begin{pmatrix}5+12\\15+24\end{pmatrix} = \begin{pmatrix}17\\39\end{pmatrix}`}</M>],
              ["transpose", "rows become columns", <M>{t`\begin{pmatrix}1&2\\3&4\end{pmatrix}^\top = \begin{pmatrix}1&3\\2&4\end{pmatrix}`}</M>],
              ["column × row (outer product)", "every entry times every entry: a matrix", <M>{t`\begin{pmatrix}1\\2\end{pmatrix}\begin{pmatrix}3&4\end{pmatrix} = \begin{pmatrix}3&4\\6&8\end{pmatrix}`}</M>],
              ["inverse of a 2×2 matrix", "swap the diagonal, negate the other two, divide by ad − bc", <M>{t`\begin{pmatrix}a&b\\c&d\end{pmatrix}^{-1} = \frac1{ad-bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix}`}</M>],
            ]}
          />
          <Callout kind="exam">
            <strong>Shape rule:</strong> (a × b) times (b × c) gives (a × c). The inner sizes must match, and they disappear. If you
            don't remember where a transpose goes, only one way makes the shapes fit.
          </Callout>
          <p>
            <M>{t`\mathbf A^{-1}`}</M> undoes <M>{t`\mathbf A`}</M>: if <M>{t`\mathbf A\theta = \mathbf b`}</M>, then{" "}
            <M>{t`\theta = \mathbf A^{-1}\mathbf b`}</M>. It is the matrix version of "divide both sides by a". If{" "}
            <M>{t`ad - bc = 0`}</M> there is no inverse.
          </p>
          <H>6. Mean, variance, probability</H>
          <ul>
            <li><strong>Mean</strong>: add up, divide by how many. For (2, 4, 9): 15 / 3 = 5.</li>
            <li><strong>Variance</strong>: the average squared distance to the mean. Here the distances are −3, −1, 4, so the variance is (9 + 1 + 16) / 3 ≈ 8.67.</li>
            <li><strong>Standard deviation</strong>: the square root of the variance, about 2.94: the typical distance to the mean.</li>
            <li><strong>Independent events</strong>: multiply their probabilities. Two fair coins both show heads with probability ½ · ½ = ¼.</li>
            <li><M>{t`p(x\mid y)`}</M>: the probability of x <em>if we already know</em> y. Read the bar as "given".</li>
          </ul>
          <H>Practise</H>
          <Think q={<>What is the derivative of <M>{t`J(\theta) = (4\theta - 1)^2 + 3\theta`}</M> at <M>{t`\theta = 1`}</M>?</>}>
            Sum: each term separately. First term with the chain rule: <M>{t`2(4\theta - 1)\cdot4`}</M>, which is 24 at θ = 1. Second
            term: 3. Together 27.
          </Think>
          <Think q={<>Simplify <M>{t`-\ln\frac{1}{8}`}</M> so that only <M>{t`\ln 2`}</M> is left.</>}>
            <M>{t`-\ln\frac18 = \ln 8 = \ln 2^3 = 3\ln 2 \approx 2.08`}</M>. This is the cross-entropy of a model that gives each of 8
            classes the same probability.
          </Think>
          <Think q="A is 3 × 2 and v has 3 entries. Which product works, A v or Aᵀ v, and what is its shape?">
            Aᵀ is 2 × 3, and (2 × 3) times 3 gives 2 entries. A v would be (3 × 2) times 3: the inner sizes 2 and 3 don't match.
          </Think>
        </>
      ),
    },
    {
      id: "vocabulary",
      title: "The ML vocabulary in plain English",
      summary: "The everyday words of machine learning, each with a concrete example, and the whole pipeline in one paragraph.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The lectures use these words from the first slide on, without stopping to define them. Each one is explained below
            with one everyday example: predicting house prices. Harder terms are listed in the{" "}
            <a href="#/glossary">glossary</a>, and every section has a "Look up a word on this page" link at the top that opens
            the definitions of the words it uses.
          </p>
          <H>The whole pipeline in one paragraph</H>
          <p>
            You collect <strong>examples</strong> (houses), each described by <strong>features</strong> (size, age) and a
            <strong> label</strong> (the price). You pick a <strong>model</strong>, a formula with adjustable
            <strong> parameters</strong> (price ≈ w · size + b). A <strong>loss</strong> measures how wrong its
            <strong> predictions</strong> are on the <strong>training set</strong>. <strong>Training</strong> adjusts the
            parameters to make the loss small, usually by gradient descent on <strong>minibatches</strong>, one
            <strong> epoch</strong> after another. Finally you measure the error on a <strong>test set</strong> the model never
            saw, to estimate how well it <strong>generalizes</strong>.
          </p>
          <H>The words</H>
          <div className="table-wrap">
            <Table
              head={["Word", "Meaning", "House-price example"]}
              rows={glossary
                .filter((g) => g.basic)
                .map((g) => [<strong>{g.term}</strong>, g.plain, g.example ?? ""])}
            />
          </div>
          <Callout kind="mistake">
            "Parameter" and "hyperparameter" are different things. <strong>Parameters</strong> (weights, biases) are learned by
            training. <strong>Hyperparameters</strong> (learning rate, number of epochs, number of hidden units) are chosen by
            you, using the validation set.
          </Callout>
          <H>Practise</H>
          <Think q="A data set has 500 emails, each described by 40 word counts, and each marked spam or not spam. What are N, D and K, and is this regression or classification?">
            N = 500 examples, D = 40 features, K = 2 classes. The label is a category, so it's classification (binary).
          </Think>
          <Think q="Training loss keeps going down, test loss goes down and then up again. What's happening?">
            Overfitting: after a point, the model fits noise in the training data that doesn't carry over to new data. Early
            stopping would keep the parameters from where the validation loss was lowest.
          </Think>
        </>
      ),
    },
  ],
};
