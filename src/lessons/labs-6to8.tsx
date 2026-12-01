import { Callout, CodeWalk, FnRef, H, M, MB, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { Section } from "./types";
import { Private } from "../private";

const t = String.raw;
const py = String.raw;

function LabRef({ children }: { children: string }) {
  return <p className="slides">Lab material: {children}</p>;
}

/** Labs 6–8: hyperparameter search, vanishing gradients, GPUs, RNN code, SVM code. */
export const labSections6to8: Section[] = [
  // ------------------------------------------------------------------ Lab 6
  {
    id: "hyperparameter-search",
    title: "Hyperparameter search: grid, random, cross-validation (Lab 6)",
    summary: "Train on the training set, choose on the validation set, report on the test set once: the search loops by hand in PyTorch and with scikit-learn's GridSearchCV.",
    body: () => (
      <>
        <H>What this lab is for</H>
        <p>
          Lecture 2 said: hyperparameters (learning rate, width, λ, …) are chosen by trial and error on the validation set. This lab
          writes that trial and error as code, twice: by hand for a PyTorch MNIST network, and with scikit-learn's search classes. Exam
          questions on this are about <strong>which data set each step may touch</strong> and <strong>what a search costs</strong>.
        </p>
        <Table
          head={["", "Parameters θ", "Hyperparameters"]}
          rows={[
            ["examples", "weights and biases", <>learning rate η, batch size, epochs, λ, hidden width H, number of layers, C and γ of an SVM</>],
            ["set by", "training (gradient descent) on the training set", "you, by what works best on the validation set"],
            ["during one training run", "change every step", "held fixed"],
          ]}
        />
        <Steps
          title="The search loop of Lecture 2"
          steps={[
            { title: "1. Select hyperparameters", body: <p>by hand, from a grid, or at random.</p> },
            { title: "2. Train θ on the training set", body: <p>a complete training run.</p> },
            { title: "3. Evaluate on the validation set", body: <p>one number per trial (here: the validation error).</p> },
            { title: "4. Not good enough? Back to 1", body: <p>every trip retrains, so a search costs (training time) × (number of trials).</p> },
            { title: "5. Evaluate the selected model on the test set, once", body: <p>If you went back to searching after looking at the test error, the test set would become a second validation set and you would have no honest number left.</p> },
          ]}
        />
        <H>Every function used, explained</H>
        <FnRef
          rows={[
            ["torch.randperm(N)", "a random order of 0…N−1: shuffles the training set, a new order every epoch", "int → (N,) int64", "torch.randperm(4)", "tensor([2, 0, 3, 1]) (random)"],
            ["perm[start:start + bs]", "the indices of one minibatch; X[idx] gathers those rows", "(N,) → (bs,)", "list(range(0, 10, 4))", "[0, 4, 8]: three batches, the last has 2"],
            ["np.logspace(a, b, n)", "n values equally spaced on a LOG scale from 10ᵃ to 10ᵇ", "→ (n,)", "np.logspace(-3, 0, 4)", "[0.001, 0.01, 0.1, 1]"],
            ["np.argmin(A)", "index of the smallest entry of the FLATTENED array", "array → int", "np.argmin([[5, 2], [1, 9]])", "2"],
            ["np.unravel_index(i, shape)", "turns a flat index back into (row, col)", "int, shape → tuple", "np.unravel_index(2, (2, 2))", "(1, 0)"],
            ["10 ** rng.uniform(-3, 0)", "log-uniform: the exponent is uniform, so each decade gets equal probability", "→ float in [0.001, 1)", "", ""],
            ["min(trials, key=lambda t: t[2])", "the trial whose 3rd entry (the error) is smallest", "list of tuples → tuple", "min([(1, 5), (2, 3)], key=lambda t: t[1])", "(2, 3)"],
            ["GridSearchCV(est, param_grid, cv=…)", "tries every combination in param_grid; fit() runs the search", "", "", ""],
            ["RandomizedSearchCV(est, dists, n_iter=…)", "draws n_iter combinations from distributions (lists are sampled uniformly)", "", "", ""],
            ["scipy.stats.loguniform(a, b)", "the log-uniform distribution, for random search over learning rates, C, γ", "", "", ""],
            ["PredefinedSplit(fold)", "reuse your own split: −1 = always training, 0 = the validation fold", "(N,) → splitter", "", ""],
            ["cross_val_score(est, X, y, cv=5)", "S-fold cross-validation of one configuration: S scores", "→ (S,)", "", ""],
            [".best_params_ / .best_score_", "the winning combination / its mean validation score (accuracy: higher is better)", "dict / float", "", ""],
            [".cv_results_", "a table (dict of arrays) of every trial; the validation score is called mean_test_score", "dict", "", ""],
            ["clone(est).set_params(**p)", "a fresh, untrained copy with the given hyperparameters", "", "", ""],
          ]}
        />
        <H>The training function, line by line</H>
        <CodeWalk
          title="train(lr, H): one complete training run (tutorial code)"
          code={py`
def train(lr, H, N_epochs=10, batch_size=100, momentum=0.9, seed=42):
    torch.manual_seed(seed)
    model = torch.nn.Sequential(torch.nn.Linear(D, H), torch.nn.ReLU(), torch.nn.Linear(H, K))
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)
    for epoch in range(N_epochs):
        perm = torch.randperm(N_train)
        for start in range(0, N_train, batch_size):
            idx = perm[start:start + batch_size]
            X = X_train_torch[idx]
            y = y_train_torch[idx]
            loss = loss_fn(model(X), y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model

def error_rate(model, X, y):
    with torch.no_grad():
        y_pred = torch.argmax(model(X), dim=1)
    return 100 * (y_pred != y).float().mean().item()
`}
          steps={[
            { line: 1, say: <>The two searched hyperparameters (lr, H) come first; the fixed ones have defaults.</> },
            { line: 2, say: <>A fixed seed: the same initial weights and the same shuffles for every trial, so two configurations differ only in their hyperparameters, and a repeated trial gives the same result.</> },
            { line: 3, say: <>A 784-H-10 network. H is a hyperparameter of the <strong>architecture</strong>: it changes the number of parameters, 784H + H + 10H + 10.</>, vars: [["H = 32", "25,450 parameters"]] },
            { line: [6, 7], say: <>A new random order every epoch (Lecture 2: shuffle, then cut into minibatches).</>, vars: [["perm", "(10000,) a permutation"]] },
            { line: [8, 11], say: <>Walk through the permutation in chunks of 100: 100 minibatches per epoch.</>, vars: [["idx", "(100,)"], ["X", "(100, 784)"], ["y", "(100,)"]] },
            { line: [12, 15], say: <>The usual step: forward and loss, reset the gradients, backprop, update.</> },
            { line: [18, 21], say: <>Evaluation: no graph needed (<code>no_grad</code>), predicted class = argmax of the logits, error = fraction of mismatches in percent. The model has no dropout or batch norm, so no <code>eval()</code> call is needed here.</> },
          ]}
        />
        <H>Grid search and random search</H>
        <CodeWalk
          title="A 4 × 4 grid (tutorial code)"
          code={py`
lr_grid = [0.001, 0.01, 0.1, 1.0]
H_grid = [8, 32, 128, 512]
grid_errors = np.zeros((len(lr_grid), len(H_grid)))
for i, lr in enumerate(lr_grid):
    for j, H in enumerate(H_grid):
        grid_errors[i, j] = train_and_validate(lr, H)
i, j = np.unravel_index(np.argmin(grid_errors), grid_errors.shape)
print(f"best of the grid: lr = {lr_grid[i]}, H = {H_grid[j]}")
`}
          steps={[
            { line: 1, say: <>One learning rate per decade: spaced by factors, because η matters by orders of magnitude (0.01 → 0.1 is as big a change as 0.1 → 1).</> },
            { line: 2, say: <>Widths a factor of 4 apart.</> },
            { line: 3, say: <>A table: row i = learning rate, column j = width.</>, vars: [["grid_errors.shape", "(4, 4)"]] },
            { line: [4, 6], say: <>Every combination: 4 · 4 = <strong>16 complete training runs</strong>. <code>enumerate</code> gives the index and the value.</> },
            { line: 7, say: <><code>argmin</code> returns a flat index (0…15); <code>unravel_index</code> turns it into (row, column).</>, vars: [["result in the tutorial", "lr = 0.1, H = 512: 3.5% validation error"]] },
          ]}
        />
        <Table
          head={["validation error (%)", "H = 8", "32", "128", "512"]}
          rows={[
            ["lr = 0.001", "22.4", "13.5", "13.9", "12.3"],
            ["lr = 0.01", "9.3", "8.4", "7.3", "6.9"],
            ["lr = 0.1", "10.9", "5.4", "3.8", <b>3.5</b>],
            ["lr = 1", "78.6", "88.8", "79.5", "71.2"],
          ]}
        />
        <p className="muted">
          Read it: the learning rate dominates (lr = 1 is near the 90% error of random guessing on 10 classes; lr = 0.001 is too slow for
          10 epochs). The best cell is at the edge of the grid, a hint to extend it. A third hyperparameter with 4 values would mean 64
          runs; 5 hyperparameters, 4⁵ = 1024.
        </p>
        <CodeWalk
          title="Random search with the same budget"
          code={py`
rng = np.random.default_rng(42)
random_trials = []
for trial in range(16):
    lr = 10 ** rng.uniform(-3, 0)          # log-uniform in [0.001, 1)
    H = round(2 ** rng.uniform(3, 9))      # log-uniform in [8, 512]
    random_trials.append((lr, H, train_and_validate(lr, H)))
lr_best, H_best, err_best = min(random_trials, key=lambda trial: trial[2])
`}
          steps={[
            { line: 4, say: <>Uniform in the <strong>exponent</strong>: as many draws between 0.001 and 0.01 as between 0.1 and 1. A plain uniform(0.001, 1) would put 90% of the draws above 0.1.</> },
            { line: 5, say: <>The same for the width, base 2, then rounded to an integer.</> },
            { line: 6, say: <>Each trial: hyperparameters in, validation error out, stored as a tuple.</> },
            { line: 7, say: <>The trial with the smallest error. In the tutorial: lr ≈ 0.17, H = 447, 3.2%, and a test error of 3.8% when evaluated once at the end.</> },
          ]}
        />
        <p>
          <strong>Grid search</strong> picks a few values per hyperparameter and tries every combination. Its cost is the product of
          the grid sizes, so it grows exponentially with the number of hyperparameters (4 values each: 16 runs for 2, 1024 for 5). It
          is easy to read as a heatmap, and works well for one or two hyperparameters.
        </p>
        <p>
          <strong>Random search</strong> draws every trial independently from a distribution per hyperparameter. You choose the
          budget, and you can stop or add trials at any time. With the same 16 trials it tries up to 16 different values of each
          hyperparameter, where the 4 × 4 grid tries only 4. That matters when some hyperparameters are much more important than
          others, which is the usual case.
        </p>
        <Callout kind="intuition">
          Why random search often wins: if only the learning rate really matters, a 4 × 4 grid tests just 4 learning rates, while 16
          random trials test 16. The grid wastes trials varying the unimportant hyperparameter.
        </Callout>
        <H>S-fold cross-validation</H>
        <Steps
          title="S = 5 folds on 100 examples"
          steps={[
            { title: "Cut", body: <p>Split the (training + validation) data into 5 folds of 20.</p> },
            { title: "Rotate", body: <p>Train on folds 2–5 (80 examples), score on fold 1; train on 1, 3, 4, 5, score on 2; … 5 training runs.</p> },
            { title: "Average", body: <p>The mean of the 5 scores is the estimate; their spread shows how much it depends on the split.</p> },
            { title: "Cost", body: <p>S training runs per configuration. A 4 × 4 grid with 5-fold CV = 80 runs, plus one refit of the winner on all the data (scikit-learn's default <code>refit=True</code>).</p> },
          ]}
        />
        <p>
          It's called K-fold elsewhere, but K is the number of classes in this course. For classifiers scikit-learn keeps the class
          proportions about equal in every fold. Use it when data are scarce: on a small dataset a single validation split can rank the
          trials unreliably.
        </p>
        <PyCell
          title="The scikit-learn tools on a small problem (runs in your browser)"
          code={py`
import numpy as np
from sklearn.datasets import make_moons
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score

X, y = make_moons(300, noise=0.3, random_state=0)

grid = GridSearchCV(SVC(kernel="rbf"), {"C": [0.1, 1, 10], "gamma": [0.1, 1, 10]}, cv=5)
grid.fit(X, y)                                  # 9 combinations x 5 folds = 45 fits, + 1 refit
print("best:", grid.best_params_, round(grid.best_score_, 3))

res = grid.cv_results_
for p, s in sorted(zip(res["params"], res["mean_test_score"]), key=lambda t: -t[1])[:3]:
    print(round(s, 3), p)

scores = cross_val_score(SVC(kernel="rbf", C=1, gamma=1), X, y, cv=5)
print("5 folds:", scores.round(3), "mean", scores.mean().round(3), "std", scores.std().round(3))
`}
        />
        <p className="muted">
          Expected: best C = 10, γ = 1 with 0.94; the five fold scores of C = 1, γ = 1 range from 0.883 to 0.967 (mean 0.927). Try it:
          add 100 to the γ list and predict whether it wins (it shouldn't: cross-validation scores held-out folds).
        </p>
        <H>Predict the output</H>
        <Think q="A grid search tries 3 learning rates × 4 widths × 2 batch sizes, each scored by 5-fold cross-validation. How many training runs, including the final refit?">
          3 · 4 · 2 = 24 configurations, × 5 folds = 120 runs, + 1 refit = 121.
        </Think>
        <Think q="After the search, the best validation error is 3.2% and the test error is 3.8%. Is something wrong?">
          No: the best of many noisy validation scores is optimistic (we picked the smallest), so the test error, measured once, is
          usually a little higher. The test number is the honest one.
        </Think>
        <Think q="Someone selects the learning rate by the lowest test error, then reports that test error. What's wrong?">
          The test set was used for selection, so it's no longer independent: the reported error is optimistic. Selection belongs on the
          validation set (or cross-validation); the test set is used once, at the end.
        </Think>
        <Think q="GridSearchCV's best_score_ is 0.965. What is the error rate?">
          scikit-learn scores classifiers by accuracy (higher is better): error = 1 − 0.965 = 3.5%.
        </Think>
        <LabRef>the hyperparameter search tutorial and assignment 6 (lab 6)</LabRef>
      </>
    ),
  },
  // ------------------------------------------------------------------ Lab 7: vanishing gradients
  {
    id: "vanishing-code",
    title: "Measuring vanishing gradients (Lab 7)",
    summary: "Products of random factors, a 10-layer MLP's gradient norms per layer with sigmoid, ReLU, batch norm and skips, and an RNN's gradient along time.",
    body: () => (
      <>
        <H>What this lab is for</H>
        <p>
          Lectures 5 and 6 argued that a gradient through L layers (or T time steps) is a product of L factors, so it shrinks or grows
          exponentially. This tutorial <strong>measures</strong> it, and switches on the fixes one at a time. The code is a good test of
          reading PyTorch: modules in lists, gradients of inputs, and editing weights by hand.
        </p>
        <H>Every function used, explained</H>
        <FnRef
          rows={[
            ["scale * torch.rand(r, s)", "uniform random numbers in [0, scale)", "→ (r, s)", "", ""],
            ["t.cumprod(dim=1)", "running product along a dimension", "same shape", "torch.tensor([2., 3., 4.]).cumprod(0)", "[2., 6., 24.]"],
            ["plt.semilogy(…)", "a plot with a logarithmic y axis: exponential decay becomes a straight line", "", "", ""],
            ["torch.linalg.norm(A)", "the L2 (Frobenius) norm: square root of the sum of all squared entries", "tensor → scalar tensor", "torch.linalg.norm(torch.tensor([3., 4.]))", "5."],
            ["torch.nn.ModuleList([...])", "a list of layers that PyTorch registers (so model.parameters() finds them). A plain Python list would hide them from the optimizer.", "", "", ""],
            ["torch.nn.Identity()", "a layer that returns its input unchanged: a placeholder when batch norm is switched off", "", "", ""],
            ["torch.nn.BatchNorm1d(H)", "batch norm over H features (Lecture 5)", "(N, H) → (N, H)", "", ""],
            ["F.cross_entropy(logits, y)", "the function form of CrossEntropyLoss", "(N, K), (N,) → scalar", "", ""],
            ["linear.weight.grad", "the gradient of that layer's weight, filled by backward()", "same shape as the weight", "", ""],
            ["torch.randn(1, T, D, requires_grad=True)", "an INPUT that tracks gradients, so X.grad tells how the loss depends on each input step", "", "", ""],
            ["X.grad[0].norm(dim=1)", "one norm per time step: the size of ∂J/∂x_t", "(T, D) → (T,)", "", ""],
            ["with torch.no_grad(): w[a:b] = 3.0", "edit parameters in place without recording it in the graph", "", "", ""],
          ]}
        />
        <H>1. Products of random numbers</H>
        <PyCell
          title="Running products of 100 factors (NumPy version of the tutorial's first cell)"
          code={py`
import numpy as np
rng = np.random.default_rng(0)
for scale in [1, 5]:
    factors = scale * rng.random((3, 100))       # 3 chains of 100 factors
    prods = np.abs(np.cumprod(factors, axis=1))
    print(f"uniform in [0, {scale}]: after 100 factors", prods[:, -1])

for scale in [0.5, 1.0, 2.0]:                    # random 20 x 20 matrices
    P = np.eye(20)
    for _ in range(100):
        P = (scale / np.sqrt(20)) * rng.normal(size=(20, 20)) @ P
    print(f"matrices, scale {scale}: norm of the product {np.linalg.norm(P):.1e}")
`}
        />
        <p className="muted">
          Factors in [0, 1] give products near 10⁻⁴⁰; in [0, 5], between 10²⁷ and 10³³ (the average of ln of a uniform[0, 5] number is
          ln 5 − 1 ≈ 0.6 &gt; 0). Matrices: scale 0.5 vanishes, 2 explodes, and even scale 1 drifts, because random matrices have singular
          values spread around 1, not exactly 1.
        </p>
        <H>2. A deep MLP on MNIST</H>
        <CodeWalk
          title="DeepMLP and gradient_norms (tutorial code)"
          code={py`
class DeepMLP(torch.nn.Module):
    def __init__(self, D, H, L, K, activation, batchnorm=False, skips=False):
        super().__init__()
        self.first = torch.nn.Linear(D, H)
        self.hidden = torch.nn.ModuleList([torch.nn.Linear(H, H) for _ in range(L)])
        self.norms = torch.nn.ModuleList([torch.nn.BatchNorm1d(H) if batchnorm else torch.nn.Identity() for _ in range(L)])
        self.last = torch.nn.Linear(H, K)
        self.activation = activation
        self.skips = skips

    def forward(self, X):
        h = self.activation(self.first(X))
        for linear, norm in zip(self.hidden, self.norms):
            z = self.activation(norm(linear(h)))
            h = h + z if self.skips else z
        return self.last(h)

def gradient_norms(model, X, y):
    model.zero_grad()
    loss = torch.nn.functional.cross_entropy(model(X), y)
    loss.backward()
    return np.array([torch.linalg.norm(linear.weight.grad).item() for linear in model.hidden])
`}
          steps={[
            { line: 4, say: <>Input layer 784 → H.</> },
            { line: 5, say: <>L hidden layers H → H, built with a list comprehension and wrapped in a <code>ModuleList</code> so their parameters are registered.</>, vars: [["L = 10, H = 100", "10 × (100·100 + 100) = 101,000 hidden parameters"]] },
            { line: 6, say: <>One normalization per hidden layer: batch norm, or <code>Identity</code> (do nothing). The conditional expression <code>A if cond else B</code> picks one.</> },
            { line: 8, say: <>The activation is passed in as a function (<code>torch.sigmoid</code>, <code>torch.relu</code>, …): functions are values in Python.</> },
            { line: [13, 15], say: <><code>zip</code> walks the two lists together. With skips, the layer's output is <strong>added</strong> to its input: <M>{t`\mathbf h_{l+1} = \mathbf h_l + g(\mathbf h_l)`}</M>, whose Jacobian is <M>{t`\mathbf I + \mathbf J_g`}</M>: a path that multiplies the gradient by 1.</> },
            { line: 19, say: <>Clear old gradients: <code>model.zero_grad()</code> works like the optimizer's.</> },
            { line: [20, 21], say: <>One forward and backward pass on 10,000 images: no training, just a measurement at initialization.</> },
            { line: 22, say: <>The size of each hidden layer's weight gradient, as a NumPy array of 10 numbers.</>, vars: [["shape", "(10,)"]] },
          ]}
        />
        <H>What the tutorial measured</H>
        <p>
          The network has 10 hidden layers of 100 units. The tutorial compares the gradient norm of the first hidden layer (nearest
          the input) with that of the last one (nearest the loss), switching on one fix at a time.
        </p>
        <p>
          <strong>Sigmoid:</strong> 8·10⁻¹⁰ in the first layer against 6·10⁻² in the last, about 10⁷ times smaller, which is almost a
          factor of 10 lost per layer. The reason: the sigmoid's slope is at most ¼, so each layer multiplies the gradient by at most
          ¼ times its weights. The first layers would barely learn.
        </p>
        <p>
          <strong>ReLU:</strong> the gradient still shrinks toward the input, but only by a factor of a few hundred. ReLU's slope is
          exactly 1 for every active unit, so the activation no longer shrinks the gradient; what's left comes from the weight
          matrices, whose singular values at initialization are partly below 1. Leaky ReLU is only marginally better.
        </p>
        <p>
          <strong>ReLU with batch norm:</strong> the norms are flat across all 10 layers, so every layer learns at the same pace.
          Batch norm rescales each layer's pre-activations, which keeps the size of the signal, and of the gradient, the same from
          layer to layer.
        </p>
        <p>
          <strong>ReLU with skip connections:</strong> the gradient no longer shrinks toward the input; the early layers even get
          slightly larger gradients. Each skip adds an identity path, so every layer's Jacobian becomes{" "}
          <M>{t`\mathbf I + \mathbf J_g`}</M> and the "1" carries the gradient through.
        </p>
        <H>3. The same along time in an RNN</H>
        <CodeWalk
          title="Gradient with respect to each input step"
          code={py`
def input_gradient_norms(rnn, T, D):
    X = torch.randn(1, T, D, requires_grad=True)
    states, _ = rnn(X)
    loss = states[0, -1].pow(2).sum()
    loss.backward()
    return X.grad[0].norm(dim=1).numpy()

lstm_open = torch.nn.LSTM(D, H, batch_first=True)
with torch.no_grad():
    lstm_open.bias_ih_l0[H : 2 * H] = 3.0
    lstm_open.bias_hh_l0[H : 2 * H] = 0.0
`}
          steps={[
            { line: 2, say: <>One random sequence that tracks gradients, like a parameter. After backward, <code>X.grad</code> has the same shape as X.</>, vars: [["X", "(1, T, D)"]] },
            { line: 4, say: <>A loss that depends on the <strong>last state only</strong>: <M>{t`\|\mathbf h_T\|^2`}</M>. Any influence of x₁ must travel back through all T steps.</> },
            { line: 6, say: <>One number per step: how strongly the loss reacts to <M>{t`\mathbf x_t`}</M>.</>, vars: [["result", "(T,)"]] },
            { line: [8, 11], say: <>The forget-gate trick. The biases are stacked (input, forget, cell, output), each H long, so <code>[H : 2*H]</code> is the forget block. Setting it to 3 makes <M>{t`f = \sigma(3)\approx0.95`}</M> at the start. <code>no_grad</code> because we edit parameters by hand.</> },
          ]}
        />
        <p>
          The tutorial runs this on sequences of T = 100 steps with H = 50. For the <strong>vanilla RNN</strong>, the gradient falls by
          a roughly constant factor per step back in time: at step 50 it is more than 10¹⁰ times smaller than at step 100, and before
          step 16 it underflows to exactly 0 in floating point. The first inputs have literally no effect on the gradient. The{" "}
          <strong>GRU and LSTM</strong>, with default initialization, let far more gradient through, thanks to their gated paths.
          The <strong>LSTM with forget bias 3</strong> keeps the gradient almost undiminished over all 100 steps, because its memory
          path multiplies by f ≈ σ(3) ≈ 0.95 per step, and 0.95¹⁰⁰ ≈ 0.006 is small but nowhere near 10⁻¹⁰.
        </p>
        <H>Predict the output</H>
        <Think q="Replace ModuleList by a plain Python list in DeepMLP. What breaks?">
          The hidden layers are no longer registered: <code>model.parameters()</code> skips them, so an optimizer would never update them
          and <code>model.zero_grad()</code> wouldn't clear them. (The forward pass still runs.)
        </Think>
        <Think q="gradient_norms is called twice in a row on the same model, without model.zero_grad(). What happens to the second result?">
          The gradients accumulate: the second call returns norms of twice the gradient (2× the first values).
        </Think>
        <Think q="In the sigmoid network the norms are 8·10⁻¹⁰, …, 6·10⁻² for layers 1…10. About what factor per layer?">
          (6·10⁻² / 8·10⁻¹⁰)^(1/9) ≈ (7.5·10⁷)^(1/9) ≈ 7.5: almost an order of magnitude per layer.
        </Think>
        <LabRef>the vanishing gradients tutorial (lab 7)</LabRef>
      </>
    ),
  },
  // ------------------------------------------------------------------ Lab 7: GPUs
  {
    id: "gpus",
    title: "When a GPU helps, and when it doesn't (Lab 7)",
    summary: "GPUs run thousands of multiply-adds at once; they win on big matrix products and lose on tiny ones, and timing them needs a warm-up and a synchronize.",
    body: () => (
      <>
        <H>What this lab is for</H>
        <p>
          Almost all the work in a neural network is matrix multiplication: a linear layer on a minibatch is <M>{t`\mathbf X\mathbf W^\top`}</M>,
          a convolution is one in disguise, an RNN does one per time step. A matrix product is many independent multiply-adds, and that is
          what a <strong>GPU</strong> is built for: a CPU has a few fast cores, a GPU has thousands of slower ones that execute the same
          instruction on different data at once.
        </p>
        <FnRef
          rows={[
            ['"cuda" if torch.cuda.is_available() else …', "pick the device: NVIDIA (cuda), Apple (mps), or cpu", "→ str", "", ""],
            ["x.to(device), model.to(device)", "move a tensor / all of a model's parameters to that device; every operation runs where its inputs are", "", "", ""],
            ["torch.nn.Linear(W, W, device=device)", "create the layer directly on the device", "", "", ""],
            ["torch.cuda.synchronize()", "wait until all queued GPU work has finished (torch.mps.synchronize() on Apple)", "", "", ""],
            ["timeit.timeit(f, number=r)", "total seconds for r calls of f", "→ float", "", ""],
            ["next(model.parameters()).device", "where the model lives, so the data can be sent to the same place", "", "", ""],
          ]}
        />
        <CodeWalk
          title="Timing a layer correctly (tutorial code)"
          code={py`
def time_linear(W, N, device, repeats=10):
    layer = torch.nn.Linear(W, W, device=device)
    X = torch.randn(N, W, device=device)
    layer(X)                    # warm-up
    synchronize(device)

    def call():
        layer(X)
        synchronize(device)

    return 1000 * timeit.timeit(call, number=repeats) / repeats
`}
          steps={[
            { line: [2, 3], say: <>A W × W layer and N inputs, created on the device (no copying later).</> },
            { line: 4, say: <><strong>Warm-up.</strong> The first call is slow: it loads the compute kernels and allocates memory. Timing it would measure setup, not work.</> },
            { line: [7, 9], say: <>GPU calls are <strong>asynchronous</strong>: <code>layer(X)</code> returns as soon as the work is queued. Without <code>synchronize</code> you'd time how fast Python can queue work, and get absurdly small numbers.</> },
            { line: 11, say: <>Average milliseconds per call. The tutorial: width 5000, N = 1000: CPU 73.5 ms, laptop GPU 24.6 ms.</> },
          ]}
        />
        <Steps
          title="How much work is a linear layer?"
          steps={[
            { title: "Count the multiply-adds", body: <MB>{t`\underbrace{N}_{\text{inputs}}\cdot\underbrace{W}_{\text{outputs}}\cdot\underbrace{W}_{\text{inputs per output}} = NW^2`}</MB> },
            { title: "Width 5000, N = 1000", body: <MB>{t`1000\cdot5000^2 = 2.5\cdot10^{10}`}</MB> },
            { title: "Double the width", body: <p>4× the work. Double N: 2× the work.</p> },
          ]}
        />
        <H>So when is the GPU faster?</H>
        <p>
          Every GPU call has a fixed cost, roughly 0.2 ms to launch the work, on top of the work itself. A GPU only pays off when
          the work is big enough to hide that overhead and to keep thousands of cores busy.
        </p>
        <p>
          <strong>Big work: the GPU wins.</strong> Wide layers, big minibatches and convolutions with many channels contain a huge
          number of independent multiply-adds, and the bigger the problem, the bigger the GPU's lead. The character-level language
          model of Assignment 7 (H = 256, minibatches of 128 sequences of 100 characters) trains about 4 times faster on a laptop GPU.
        </p>
        <p>
          <strong>Small work: the CPU wins.</strong> A tiny layer (width 10 to 500) on a single input finishes faster than the GPU
          needs just to start. The small RNNs of Assignment 7 are a double loss: tiny layers, and the T time steps must run one after
          the other, so there is never much work to do at once.
        </p>
        <Callout kind="mistake">
          Moving data between CPU and GPU memory is slow. Move the model and the data <strong>once</strong> (or each minibatch once), never
          a tensor at a time inside the forward pass. And keep the GPU busy: one operation on a big tensor beats a Python loop over small
          ones.
        </Callout>
        <Think q="The model is on the GPU, the data on the CPU. What happens at model(X)?">
          PyTorch raises an error that the tensors are on different devices: operations need all their inputs in the same place. Fix:{" "}
          <code>X = X.to(device)</code> (once).
        </Think>
        <Think q="Someone times a GPU matrix product without synchronize and gets 0.01 ms for a 5000 × 5000 product. Believable?">
          No: that measures only the time to queue the work. The real computation (2.5·10¹⁰ multiply-adds for N = 1000) takes
          milliseconds.
        </Think>
        <LabRef>the GPU tutorial (lab 7)</LabRef>
      </>
    ),
  },
  // ------------------------------------------------------------------ Lab 7: RNN code
  {
    id: "rnn-code",
    title: "RNNs in PyTorch: shapes, heads and teacher forcing (Lab 7)",
    summary: "Every RNN-related call with its input and output shapes, the many-to-one and next-step patterns, and how the state is carried between calls.",
    body: () => (
      <>
        <H>What this lab is for</H>
        <p>
          Assignment 7 trains RNNs on three toy tasks (does a bit sequence contain a 1; copy a sequence with an encoder–decoder; continue
          a sine wave) and optionally a character-level language model. Almost every bug in RNN code is a <strong>shape</strong> bug, so
          this section is mostly shapes.
        </p>
        <H>Every function used, explained</H>
        <FnRef
          rows={[
            ["torch.nn.RNN(D, H, batch_first=True)", "a vanilla RNN layer; GRU and LSTM take the same arguments", "X (N, T, D) → states (N, T, H), h_T (1, N, H)", "", ""],
            ["rnn(X, h0)", "start from the state h0 instead of zeros (decoders, continuing a sequence)", "h0: (layers, N, H)", "", ""],
            ["lstm(X)", "an LSTM returns states and a TUPLE (h_T, c_T)", "→ (N, T, H), ((1, N, H), (1, N, H))", "", ""],
            ["num_layers=2, dropout=p", "stacked layers; dropout between them", "h_T: (2, N, H)", "", ""],
            ["bidirectional=True", "a second RNN reading backwards", "states (N, T, 2H), h_T (2, N, H)", "", ""],
            ["torch.nn.Embedding(K, E)", "lookup table: integer id → learned vector", "(N, T) int64 → (N, T, E)", "", ""],
            ["states[:, -1]", "the last state of every sequence", "(N, T, H) → (N, H)", "", ""],
            ["X[:, :-1], X[:, 1:]", "all but the last step / all but the first: input and next-step target", "(N, T, D) → (N, T−1, D)", "", ""],
            ["logits.transpose(1, 2)", "swap axes 1 and 2, for CrossEntropyLoss's (N, K, T)", "(N, T, K) → (N, K, T)", "", ""],
            ["t.expand(-1, T, -1)", "repeat a size-1 dimension T times without copying (−1: keep)", "(N, 1, H) → (N, T, H)", "", ""],
            ["t.squeeze(-1)", "drop a last dimension of size 1", "(N, T, 1) → (N, T)", "", ""],
            ["t.unsqueeze(0)", "add a dimension of size 1 in front", "(T, 1) → (1, T, 1)", "", ""],
            ["z.chunk(4, dim=1)", "cut into 4 equal pieces along a dimension", "(N, 4H) → 4 × (N, H)", "", ""],
            ["torch.cat([a, b], dim=1)", "glue tensors along an existing dimension", "(N, 1) + (N, S−1) → (N, S)", "", ""],
            ["X.amax(dim=1)", "the largest entry along a dimension", "(N, T, 1) → (N, 1)", "", ""],
            ["torch.bernoulli(torch.full(shape, p))", "random 0/1 entries, each 1 with probability p", "", "", ""],
            ["torch.randperm(N).split(bs)", "a shuffle cut into minibatches of index tensors", "→ tuple of (bs,)", "", ""],
            ["pad_sequence(seqs, batch_first=True)", "list of (T_n, D) tensors → zero-padded (N, T_max, D)", "", "", ""],
          ]}
        />
        <H>A many-to-one classifier, line by line</H>
        <CodeWalk
          title="Classify a sequence from its last state (lecture pattern)"
          code={py`
class SequenceClassifier(torch.nn.Module):
    def __init__(self, D, H, K):
        super().__init__()
        self.rnn = torch.nn.GRU(D, H, batch_first=True)
        self.head = torch.nn.Linear(H, K)

    def forward(self, X):
        states, h_T = self.rnn(X)
        return self.head(h_T[0])

model = SequenceClassifier(D=1, H=16, K=2)
X = torch.randn(64, 20, 1)
print(model(X).shape)
print(sum(p.numel() for p in model.parameters()))
`}
          steps={[
            { line: [4, 5], say: <>A GRU and a linear head. Created in <code>__init__</code> so their parameters are registered.</> },
            { line: 8, say: <>Run the GRU over the whole sequence.</>, vars: [["states", "(64, 20, 16)"], ["h_T", "(1, 64, 16)"]] },
            { line: 9, say: <><code>h_T[0]</code> removes the layer dimension; equivalently <code>states[:, -1]</code>. The head gives K logits per sequence.</>, vars: [["h_T[0]", "(64, 16)"]] },
            { line: 13, say: <>One row of logits per sequence.</>, vars: [["printed", "torch.Size([64, 2])"]] },
            { line: 14, say: <>GRU: 3 × (16·1 + 16·16 + 2·16) = 3 × 304 = 912. Head: 16·2 + 2 = 34. Total 946.</>, vars: [["printed", "946"]] },
          ]}
        />
        <H>Predicting the next value: shift by one</H>
        <p>
          For "predict the next element" (sine waves, characters), input and target are the same sequence shifted by one step. Training
          feeds the true values (teacher forcing): <code>X_in = X[:, :-1]</code>, <code>Y = X[:, 1:]</code>, and the loss compares the
          prediction at every step with the next true value.
        </p>
        <Table
          head={["step t", "1", "2", "3", "…", "T − 1"]}
          rows={[
            ["input X[:, :-1]", "x₁", "x₂", "x₃", "…", "x_{T−1}"],
            ["target X[:, 1:]", "x₂", "x₃", "x₄", "…", "x_T"],
          ]}
        />
        <p>
          To <strong>generate</strong> after training, carry the state: run the model over a known prefix, take its last prediction, feed
          it back as the next input together with the returned state <code>h</code>, and repeat. Passing <code>h</code> back in is what
          lets the model continue instead of starting from zero each call.
        </p>
        <Private id="labs/rnn-code/a7" />
        <H>Predict the output</H>
        <Think q="lstm = nn.LSTM(4, 8, batch_first=True); out, h = lstm(torch.randn(3, 5, 4)). What is type(h), and h[0].shape?">
          h is a tuple (h_T, c_T); h[0] is h_T with shape (1, 3, 8).
        </Think>
        <Think q="rnn = nn.RNN(4, 8) (no batch_first) receives X of shape (32, 10, 4). What does PyTorch think N and T are?">
          It reads (T, N, D): 32 time steps of a batch of 10. No error is raised, the code silently processes the wrong axis as time.
        </Think>
        <Think q="A many-to-many model outputs logits (N, T, K) and calls F.cross_entropy(logits, Y) with Y of shape (N, T). What happens?">
          An error (or wrong behaviour when K = T): cross_entropy wants the classes in dimension 1. Use <code>logits.transpose(1, 2)</code>{" "}
          or flatten both to (N·T, K) and (N·T,).
        </Think>
        <LabRef>assignment 7 and the vanishing gradients tutorial (lab 7)</LabRef>
      </>
    ),
  },
  // ------------------------------------------------------------------ Lab 8: SVM code
  {
    id: "svm-code",
    title: "SVMs in code: CVXOPT, scikit-learn and the hinge loss (Lab 8)",
    summary: "The hard-margin QP built as P, q, G, h; scikit-learn's SVC and its fitted attributes; and a soft-margin SVM trained on the hinge loss with PyTorch.",
    body: () => (
      <>
        <H>What this lab is for</H>
        <p>
          Lecture 7 turned the SVM into a quadratic program. This tutorial writes that QP as matrices and hands it to the solver CVXOPT,
          compares it with logistic regression, shows how C changes a soft margin with scikit-learn, and finally trains the same soft
          margin by gradient descent on the hinge loss.
        </p>
        <H>Labels −1 and +1</H>
        <p>
          The tutorial loads two iris classes and maps them to ±1 with{" "}
          <code>np.where(target == negative, -1.0, 1.0)</code>: where the condition holds take −1, elsewhere +1. With labels 0/1 every
          formula with <M>{t`y_nz(\mathbf x_n)`}</M> would break (a 0 label multiplies the margin away).
        </p>
        <H>The QP as matrices</H>
        <p>
          CVXOPT solves <M>{t`\min_{\mathbf u}\tfrac12\mathbf u^\top\mathbf P\mathbf u + \mathbf q^\top\mathbf u`}</M> s.t.{" "}
          <M>{t`\mathbf G\mathbf u\le\mathbf h`}</M>. With <M>{t`\mathbf u = \boldsymbol\theta = (w_1,\dots,w_D, b)`}</M> and{" "}
          <M>{t`\tilde{\mathbf x}_n = (\mathbf x_n, 1)`}</M>:
        </p>
        <Table
          head={["Matrix", "Value", "Why"]}
          rows={[
            ["P, (D+1) × (D+1)", "identity, but P[D, D] = 0", <><M>{t`\tfrac12\boldsymbol\theta^\top\mathbf P\boldsymbol\theta = \tfrac12\|\mathbf w\|^2`}</M>: b isn't penalized</>],
            ["q, (D+1,)", "zeros", "no linear term"],
            ["G, N × (D+1)", <>row n is <M>{t`-y_n\tilde{\mathbf x}_n^\top`}</M></>, <>multiply <M>{t`y_n\boldsymbol\theta^\top\tilde{\mathbf x}_n\ge1`}</M> by −1 to get a ≤</>],
            ["h, (N,)", "all −1", "the right-hand side after multiplying by −1"],
          ]}
        />
        <CodeWalk
          title="SVM.fit (tutorial code)"
          code={py`
def fit(self, X, y):
    N, D = X.shape
    X_tilde = np.hstack([X, np.ones((N, 1))])
    P = np.identity(D + 1)
    P[D, D] = 0
    q = np.zeros(D + 1)
    G = -y[:, None] * X_tilde
    h = -np.ones(N)
    solution = solvers.qp(matrix(P), matrix(q), matrix(G), matrix(h))
    if solution["status"] != "optimal":
        raise ValueError("No hyperplane separates the two classes.")
    theta = np.array(solution["x"]).ravel()
    self.w, self.b = theta[:D], theta[D]
    self.support_ = np.flatnonzero(y * (X_tilde @ theta) < 1 + self.tol)
    return self
`}
          steps={[
            { line: 3, say: <>Append a column of ones: the bias-augmented data matrix of Lecture 3.</>, vars: [["X_tilde", "(N, D+1)"]] },
            { line: [4, 5], say: <>Identity, with the bias entry zeroed.</> },
            { line: 7, say: <><code>y[:, None]</code> makes y a column (N, 1), so broadcasting multiplies <strong>each row</strong> n by <M>{t`-y_n`}</M>.</>, vars: [["G", "(N, D+1)"]] },
            { line: 9, say: <>CVXOPT wants its own <code>matrix</code> type. It calls the unknown x; here it's θ.</> },
            { line: [10, 11], say: <>If the classes overlap, no θ satisfies the constraints: the solver doesn't reach "optimal" (versicolor vs virginica: it stops without a solution).</> },
            { line: [12, 13], say: <>Unpack θ into w (first D entries) and b (the last).</> },
            { line: 14, say: <>Support vectors: points with <M>{t`y_n\boldsymbol\theta^\top\tilde{\mathbf x}_n = 1`}</M>, up to a small tolerance (the solver is numerical, so never exactly 1). <code>flatnonzero</code> gives the indices where the condition is True.</> },
          ]}
        />
        <PyCell
          title="The 1-D example of Lecture 7 as P, G, h: check that θ = (1/3, −5/3) is feasible"
          code={py`
import numpy as np
X = np.array([[2.0], [8.0]])
y = np.array([-1.0, 1.0])
N, D = X.shape
X_tilde = np.hstack([X, np.ones((N, 1))])
P = np.identity(D + 1); P[D, D] = 0
G = -y[:, None] * X_tilde
h = -np.ones(N)
print(G)

theta = np.array([1 / 3, -5 / 3])          # the solution found by hand
print("G @ theta:", G @ theta, " <= h:", np.all(G @ theta <= h + 1e-12))
print("objective 1/2 theta^T P theta:", 0.5 * theta @ P @ theta)
print("y * z:", y * (X_tilde @ theta))     # both 1: both are support vectors
`}
        />
        <H>scikit-learn's SVC</H>
        <FnRef
          rows={[
            ['SVC(kernel="linear", C=1.0)', "a soft-margin SVM; kernel can be \"linear\", \"poly\", \"rbf\"", "", "", ""],
            ['SVC(kernel="poly", degree=d, coef0=c, gamma=1)', <>polynomial kernel <M>{t`(\gamma\,\mathbf x^\top\mathbf x' + c)^d`}</M></>, "", "", ""],
            ['SVC(kernel="rbf", gamma=g)', <>Gaussian kernel <M>{t`e^{-\gamma\|\mathbf x - \mathbf x'\|^2}`}</M></>, "", "", ""],
            [".fit(X, y)", "solves the dual with LIBSVM; returns the fitted model", "(N, D), (N,)", "", ""],
            [".support_", "indices of the support vectors", "(#SV,)", "", ""],
            [".support_vectors_", "the support vectors themselves", "(#SV, D)", "", ""],
            [".dual_coef_", <>their <M>{t`a_ny_n`}</M></>, "(1, #SV)", "", ""],
            [".intercept_", "the bias b", "(1,)", "", ""],
            [".coef_", "w (linear kernel only: with other kernels w lives in φ-space)", "(1, D)", "", ""],
            [".decision_function(X)", "z(x) for every row", "(N,)", "", ""],
            [".predict(X) / .score(X, y)", "sign(z) as class labels / accuracy", "(N,) / float", "", ""],
          ]}
        />
        <PyCell
          title="C on overlapping classes (versicolor vs virginica)"
          code={py`
import numpy as np
from sklearn.datasets import load_iris
from sklearn.svm import SVC

iris = load_iris()
keep = iris.target > 0
X = iris.data[keep][:, 2:]
y = np.where(iris.target[keep] == 2, -1.0, 1.0)   # virginica -1, versicolor +1

for C in [10.0, 1.0, 0.01]:
    svc = SVC(kernel="linear", C=C).fit(X, y)
    errors = int((svc.predict(X) != y).sum())
    print(f"C = {C:<5}: {len(svc.support_):3d} support vectors, {errors} training errors")

svc = SVC(kernel="linear", C=1.0).fit(X, y)
w, b = svc.coef_.ravel(), svc.intercept_.item()
z = X @ w + b
print("objective C*sum(hinge) + |w|^2/2 =", round(np.maximum(0, 1 - y * z).sum() + w @ w / 2, 2))
`}
        />
        <p className="muted">Expected: 15, 24 and 94 support vectors with 5, 5 and 8 errors; objective 18.49.</p>
        <H>The hinge loss in PyTorch</H>
        <CodeWalk
          title="LinearSVM.loss and the training loop (tutorial code)"
          code={py`
def forward(self, X):
    return self.linear(X).squeeze(1)

def loss(self, z, y):
    w = self.linear.weight.squeeze(0)
    return self.C * torch.clamp(1 - y * z, min=0).sum() + (w @ w) / 2

def fit(self, X, y):
    for _ in range(self.epochs):
        self.optimizer.zero_grad()
        loss = self.loss(self(X), y)
        loss.backward()
        self.optimizer.step()
    return self
`}
          steps={[
            { line: 2, say: <><code>Linear(D, 1)</code> gives (N, 1); <code>squeeze(1)</code> drops the 1 so z has shape (N,), like y.</> },
            { line: 5, say: <>The weight of <code>Linear(D, 1)</code> has shape (1, D); squeeze makes it (D,). The bias is <strong>not</strong> included: it isn't penalized.</> },
            { line: 6, say: <><code>torch.clamp(v, min=0)</code> is max(0, v) entry by entry: the hinge loss. Summed (not averaged) and times C, plus ½‖w‖².</> },
            { line: [9, 13], say: <>Full-batch Adam: every step uses all N points. The tutorial runs 1000 steps with lr 0.1.</> },
          ]}
        />
        <Table
          head={["", "w", "b", "objective"]}
          rows={[
            ["SVC (quadratic program)", "(−2.183, −2.254)", "14.415", "18.49 (the optimum)"],
            ["LinearSVM (Adam, 1000 steps)", "(−1.892, −2.329)", "13.098", "18.59"],
          ]}
        />
        <p>
          Gradient descent gets close but needs a learning rate and a number of epochs; the QP needs only C. That's why the QP (or
          LIBSVM) is preferred here.
        </p>
        <H>Predict the output</H>
        <Think q="The labels are 0/1 instead of ±1 and you build G = -y[:, None] * X_tilde. What happens to the rows of class 0?">
          They become all zeros, so their constraint reads 0 ≤ −1, which no θ satisfies: the problem is infeasible. The labels must be ±1.
        </Think>
        <Think q="Why does SVC with kernel=&quot;rbf&quot; have no coef_?">
          With a non-linear kernel, w lives in the (possibly infinite) φ-space and is never computed. The model keeps the support vectors
          and dual_coef_ instead, and computes z(x) from kernels.
        </Think>
        <Think q="Someone replaces .sum() by .mean() in the hinge term but keeps C = 1. Same minimizer?">
          No: averaging divides the data term by N, which is like using C/N. The regularization becomes relatively N times stronger: a
          wider margin, more violations.
        </Think>
        <LabRef>the linear SVM tutorial and assignment 8 (lab 8)</LabRef>
      </>
    ),
  },
];
