import { Callout, H, M, MB, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { Section } from "./types";

const t = String.raw;
const py = String.raw;

function See({ to, children }: { to: string; children: string }) {
  return (
    <p className="muted">
      Revisit: <a href={`#/${to}`}>{children}</a>
    </p>
  );
}

/** The midterm's hardest question types, each with a worked solution. */
export const midtermReview: Section = {
  id: "midterm-review",
  title: "Midterm review: the question types that cost the most points",
  summary: "Fourteen midterm question types that were often missed or left blank, each solved step by step with the shortcut to use next time.",
  body: () => (
    <>
      <H>How to use this section</H>
      <p>
        The midterm results showed figure questions went best (49% of the points earned) and <strong>code (33%) and math by hand
        (30%)</strong> worst; math questions were most often left blank. The instructor's advice for the final: redo the slides' hand
        computations on paper, and predict what code prints before you run it. Each block below is one midterm question type. Cover the
        steps, solve it on paper, then check.
      </p>
      <Callout kind="exam">
        A blank is worth 0, a blind guess 0 on average, but a guess after ruling out one option is worth +1/16 of the points. Many of the
        questions below can be narrowed down in seconds with a units or shape check.
      </Callout>

      <H>1. Count the parameters of a PyTorch MLP</H>
      <Steps
        title="Sequential(Linear(4, 8), Tanh(), Linear(8, 8), Tanh(), Linear(8, 3)): what does sum(p.numel()) print?"
        steps={[
          { title: "Rule", body: <p>Each <code>Linear(i, o)</code> has a weight (o × i) and a bias (o): <M>{t`io + o`}</M>. Activations have no parameters.</p> },
          { title: "Layer by layer", body: <MB>{t`4\cdot8 + 8 = 40,\qquad 8\cdot8 + 8 = 72,\qquad 8\cdot3 + 3 = 27`}</MB> },
          { title: "Total", body: <MB>{t`40 + 72 + 27 = 139`}</MB> },
          { title: "Trap answers", body: <p>120 forgets the biases; 162 or 19 count units, not weights. Count each Linear separately, then add.</p> },
        ]}
      />
      <See to="l4/mlp">Lecture 4: the MLP</See>

      <H>2. Steepest descent on a contour plot</H>
      <Steps
        title="J(θ) = ½(θ₁² + 4θ₂²), point θ′ = (2, 1). Which direction decreases J fastest?"
        steps={[
          { title: "Gradient", body: <MB>{t`\nabla J = (\theta_1,\ 4\theta_2) = (2,\ 4)`}</MB> },
          { title: "Steepest descent is −∇J", body: <MB>{t`-\nabla J = (-2,\ -4)\ \propto\ (-1,\ -2)`}</MB> },
          { title: "The trap", body: <p>The arrow pointing straight at the minimum would be (−2, −1). That's not the steepest direction: −∇J is <strong>perpendicular to the contour line</strong> through θ′, and on these stretched ellipses it points much more along θ₂ (the steep axis) than toward the origin.</p> },
          { title: "Check on the picture", body: <p>The right arrow crosses the contour at a right angle and goes mostly "down" in θ₂.</p> },
        ]}
      />
      <See to="l2/gradient">Lecture 2: the gradient</See>

      <H>3. The best constant prediction, and an outlier</H>
      <Steps
        title="Under the MSE, the best constant for y = (1, 2, 2, 3) is? Then a fifth point y = 12 is added."
        steps={[
          { title: "Best constant = the mean", body: <MB>{t`\frac{d}{dc}\frac1N\sum_n(c - y_n)^2 = \frac2N\sum_n(c - y_n) = 0\ \Rightarrow\ c = \bar y = \frac{1+2+2+3}{4} = 2`}</MB> },
          { title: "Add the outlier", body: <MB>{t`\bar y = \frac{8 + 12}{5} = 4`}</MB> },
          { title: "Read it", body: <p>One point moved the constant by (12 − 2)/5 = 2: the mean (and the MSE) is pulled hard by outliers, because the squared error weights large residuals heavily. (Under the absolute error the best constant is the median, which here only moves from 2 to 2.)</p> },
        ]}
      />
      <See to="l1/model-mse">Lecture 1: the model and the MSE</See>

      <H>4. Softmax regression: the gradient for one example</H>
      <Steps
        title="K = 3, x̃ = (1, 2, 1), prediction ŷ = (0.7, 0.2, 0.1), true class 2 (the second)"
        steps={[
          { title: "Formula (memorize)", body: <MB>{t`\nabla_{\mathbf W}J = (\hat{\mathbf y} - \mathbf y)\,\tilde{\mathbf x}^\top,\qquad\mathbf y = \text{one-hot} = (0, 1, 0)`}</MB> },
          { title: "Error vector", body: <MB>{t`\hat{\mathbf y} - \mathbf y = (0.7,\ -0.8,\ 0.1)`}</MB> },
          { title: "Outer product: row k = error_k × x̃", body: <MB>{t`\nabla_{\mathbf W}J = \begin{pmatrix}0.7 & 1.4 & 0.7\\ -0.8 & -1.6 & -0.8\\ 0.1 & 0.2 & 0.1\end{pmatrix}`}</MB> },
          { title: "Read it", body: <p>GD subtracts this: the true class's row moves <strong>toward</strong> x̃ (its error is negative), the others away, each in proportion to its predicted probability. Each column sums to 0 over the classes, because the errors do: 0.7 − 0.8 + 0.1 = 0.</p> },
        ]}
      />
      <See to="l3/multiclass">Lecture 3: multiclass logistic regression</See>

      <H>5. Backprop by hand: the gradient at the pre-activations</H>
      <Steps
        title="Hidden layer h = ReLU(z) with z = (2, −1); the backward pass has brought ∂J/∂h = (0.5, 0.3)"
        steps={[
          { title: "Rule", body: <MB>{t`\frac{\partial J}{\partial\mathbf z} = \frac{\partial J}{\partial\mathbf h}\odot\phi'(\mathbf z)\qquad\text{(entry by entry)}`}</MB> },
          { title: "ReLU slope", body: <MB>{t`\phi'(\mathbf z) = (1,\ 0)\quad\text{(1 where z > 0, else 0)}`}</MB> },
          { title: "Result", body: <MB>{t`\frac{\partial J}{\partial\mathbf z} = (0.5\cdot1,\ 0.3\cdot0) = (0.5,\ 0)`}</MB> },
          { title: "With a sigmoid instead", body: <p>If h = σ(z) with h = (0.8, 0.5): slopes <M>{t`h(1-h) = (0.16, 0.25)`}</M>, so <M>{t`\partial J/\partial\mathbf z = (0.08, 0.075)`}</M>. Then the weight gradient is <M>{t`\partial J/\partial W_{ij} = \delta_i\,x_j`}</M>.</p> },
        ]}
      />
      <See to="l4/backprop-vector">Lecture 4: backprop with vectors</See>

      <H>6. Validation and test: which checkpoint to keep</H>
      <Steps
        title="Checkpoints after epochs 10, 20, 30 have validation losses 0.40, 0.31, 0.35 and test losses 0.42, 0.33, 0.32. Which do you keep, and what do you report?"
        steps={[
          { title: "Choose with the validation set", body: <p>Keep epoch 20: lowest validation loss (early stopping).</p> },
          { title: "Report its test loss", body: <p>0.33. Not 0.32: picking epoch 30 because of its test loss would use the test set for selection, and its number would no longer be an honest estimate.</p> },
        ]}
      />
      <See to="l2/hyperparams">Lecture 2: hyperparameters and validation</See>

      <H>7. Momentum under a constant gradient</H>
      <Steps
        title="v ← ρv − ηg, θ ← θ + v, with ρ = 0.9, η = 0.1, constant g = 1, v₀ = 0"
        steps={[
          { title: "First steps", body: <MB>{t`v_1 = -0.1,\quad v_2 = 0.9(-0.1) - 0.1 = -0.19,\quad v_3 = 0.9(-0.19) - 0.1 = -0.271`}</MB> },
          { title: "Pattern", body: <MB>{t`v_k = -\eta g\,(1 + \rho + \dots + \rho^{k-1}) = -\eta g\,\frac{1-\rho^k}{1-\rho}`}</MB> },
          { title: "Limit", body: <MB>{t`v_\infty = -\frac{\eta g}{1-\rho} = -\frac{0.1}{0.1} = -1`}</MB> },
          { title: "Read it", body: <p>The step grows to 1/(1 − ρ) = 10 times the plain GD step. Watch the exam's exact update rule (some write v ← ρv + g, θ ← θ − ηv): the limit is the same, ηg/(1 − ρ).</p> },
        ]}
      />
      <See to="l2/momentum">Lecture 2: momentum</See>

      <H>8. Two-class softmax is logistic regression</H>
      <Steps
        title="Softmax with K = 2, scores z₁ = w₁⊤x + b₁ and z₂ = w₂⊤x + b₂"
        steps={[
          { title: "Probability of class 1", body: <MB>{t`p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)`}</MB> },
          { title: "So", body: <p>It's logistic regression with <M>{t`\mathbf w = \mathbf w_1 - \mathbf w_2`}</M> and <M>{t`b = b_1 - b_2`}</M>. Only the difference matters: adding the same vector to both rows changes nothing (the softmax is over-parameterized).</p> },
          { title: "Numbers", body: <p>z₁ = 2, z₂ = 0: p₁ = σ(2) = 0.881, the same as e²/(e² + 1) = 7.389/8.389.</p> },
        ]}
      />
      <See to="l3/multiclass">Lecture 3: softmax</See>

      <H>9. Universal approximation: a staircase from sigmoids</H>
      <Steps
        title="Build f(x) = 0 for x < 1, 2 for 1 ≤ x < 3, 5 for x ≥ 3 from sigmoid neurons"
        steps={[
          { title: "One step", body: <p>A neuron <M>{t`\sigma(k(x - c))`}</M> with a large weight k is ≈ 0 left of c and ≈ 1 right of it: a step at c. Its bias is <M>{t`-kc`}</M>.</p> },
          { title: "Heights are output weights", body: <MB>{t`f(x)\approx 2\,\sigma(k(x - 1)) + 3\,\sigma(k(x - 3))`}</MB> },
          { title: "Read it", body: <p>Each jump needs one hidden neuron: location c from the bias (b = −kc), sharpness from k, jump size (2, then 5 − 2 = 3) from the output weight. More neurons, finer staircase: any continuous function on an interval.</p> },
        ]}
      />
      <See to="l4/nonconvex-uat">Lecture 4: universal approximation</See>

      <H>10. A NumPy shape bug in a loss</H>
      <PyCell
        title="Predict the output first"
        code={py`
import numpy as np
y = np.array([1.0, 2.0, 3.0])                # shape (3,)
y_hat = np.array([[1.0], [2.0], [3.0]])      # shape (3, 1): a perfect prediction
print((y_hat - y).shape)
print(np.mean((y_hat - y) ** 2))             # should be 0
print(np.mean((y_hat.ravel() - y) ** 2))     # fixed
`}
      />
      <p>
        (3, 1) − (3,) broadcasts to (3, 3): every prediction minus every label. The "MSE" is 1.333 instead of 0. Typical source: a model
        output of shape (N, 1) against labels (N,). Fix with <code>.ravel()</code>, <code>.squeeze(1)</code> or <code>reshape(-1)</code>.
      </p>
      <See to="labs/numpy">Labs: NumPy shapes and broadcasting</See>

      <H>11. model.train() and model.eval()</H>
      <Steps
        title="A loop calls model.eval() before validating at the end of epoch 1, and never calls model.train()"
        steps={[
          { title: "What eval() does", body: <p>Dropout off; batch norm uses its running statistics instead of the minibatch's.</p> },
          { title: "The bug", body: <p>From epoch 2 on, training runs in eval mode: no dropout (more overfitting) and batch norm statistics stop updating.</p> },
          { title: "Fix", body: <p>Call <code>model.train()</code> at the start of every epoch, <code>model.eval()</code> (and <code>torch.no_grad()</code>) for evaluation. A model with neither dropout nor batch norm behaves the same in both modes.</p> },
        ]}
      />
      <See to="l5/regularization">Lecture 5: dropout</See>

      <H>12. L2 regularization with a huge λ</H>
      <Steps
        title="Order-9 polynomial, loss = MSE + (λ/2)‖w‖², bias not penalized, λ = 1000"
        steps={[
          { title: "Extreme", body: <p>λ → ∞ forces every penalized weight to ≈ 0.</p> },
          { title: "What's left", body: <p>ŷ ≈ b, a constant; the best constant under the MSE is the mean of the y's.</p> },
          { title: "Answer", body: <p>The panel with a (nearly) <strong>horizontal line at the mean of the data</strong>, not the line y = 0 (b isn't penalized) and not a wiggly curve.</p> },
        ]}
      />
      <See to="l4/regularization">Lecture 4: regularization</See>

      <H>13. Kernel size, stride and padding from a picture</H>
      <Steps
        title="A drawing shows a 5 × 5 input with a ring of zeros around it, 3 × 3 windows, and neighbouring windows 2 cells apart"
        steps={[
          { title: "Kernel size F", body: <p>the size of one window: 3.</p> },
          { title: "Stride s", body: <p>how far the window jumps between neighbouring outputs: 2.</p> },
          { title: "Padding P", body: <p>the number of zero rings added around the input: 1.</p> },
          { title: "Check with the formula", body: <MB>{t`\left\lfloor\frac{D + 2P - F}{s}\right\rfloor + 1 = \left\lfloor\frac{5 + 2 - 3}{2}\right\rfloor + 1 = 3`}</MB> },
        ]}
      />
      <See to="l5/convolution">Lecture 5: convolution</See>

      <H>14. Bonus: numerical stability of the softmax</H>
      <PyCell
        title="Why subtract the max?"
        code={py`
import numpy as np
z = np.array([1000.0, 1001.0, 1002.0])
naive = np.exp(z) / np.exp(z).sum()          # exp(1000) overflows to inf: inf/inf = nan
stable = np.exp(z - z.max()) / np.exp(z - z.max()).sum()
print(naive)
print(stable.round(4))                       # same as softmax([-2, -1, 0])
`}
      />
      <p>
        <M>{t`\operatorname{softmax}(\mathbf z) = \operatorname{softmax}(\mathbf z - c)`}</M> for any constant c (it cancels in the
        fraction). With <M>{t`c = \max_k z_k`}</M> every exponent is ≤ 0, so nothing overflows. Expected: <code>[nan nan nan]</code>{" "}
        (NumPy may also warn about the overflow) and <code>[0.09 0.2447 0.6652]</code>.
      </p>
    </>
  ),
};

/** What-if reasoning for Lectures 6–8. */
export const rnnSvmReasoning: Section = {
  id: "rnn-svm",
  title: "Reasoning about RNNs and SVMs",
  summary: "What each knob of an RNN or an SVM does, the shape checks that catch most RNN bugs, and how to read SVM pictures.",
  body: () => (
    <>
      <H>RNN knobs</H>
      <Table
        head={["Change", "Effect", "Why"]}
        rows={[
          ["longer sequences, vanilla RNN", "early inputs stop mattering; training on long-range tasks stalls", "the gradient to step 1 is a product of T − 1 factors W_hhᵀ·diag(1 − h²)"],
          ["vanilla RNN → LSTM / GRU", "long-range dependencies become learnable", "the gated memory path multiplies by f ≈ 1 instead of W_hh and tanh slopes"],
          ["forget-gate bias 0 → 3", "the LSTM remembers by default at the start of training", "σ(3) ≈ 0.95 per step instead of 0.5"],
          ["larger state size H", "more capacity; parameters grow like H² (RNN: HD + H² + 2H)", "W_hh is H × H"],
          ["gradient clipping", "removes the occasional huge step (loss spikes, NaN)", "exploding gradients along time"],
          ["bidirectional", "better tagging / translation; unusable for predicting the future", "the backward RNN reads the future"],
          ["teacher forcing", "faster, stabler training of decoders; mismatch at inference (exposure bias)", "training sees true previous words, inference its own"],
          ["attention", "long inputs translated much better", "each decoder step reads a weighted sum of all encoder states, not one bottleneck vector"],
        ]}
      />
      <H>SVM knobs</H>
      <Table
        head={["Change", "Margin", "Support vectors", "Fit"]}
        rows={[
          ["C ↑", "narrower", "fewer", "fewer training errors; overfitting risk (C → ∞: hard margin)"],
          ["C ↓", "wider", "more", "more violations allowed; underfitting risk"],
          ["γ ↑ (RBF)", "", "usually more", "bumpier boundary around single points: overfitting"],
          ["γ ↓ (RBF)", "", "", "smoother, nearly linear boundary: underfitting"],
          ["polynomial degree d ↑", "", "", "more (and more complex) features: M = C(D+d, d)"],
          ["delete a non-support vector", "unchanged", "unchanged", "unchanged"],
          ["move a support vector", "changes", "may change", "the boundary moves"],
          ["scale one feature by 1000", "", "", "that feature dominates distances (RBF) and the margin: standardize first"],
        ]}
      />
      <H>Shape checks for RNN code</H>
      <Table
        head={["Line", "Check"]}
        rows={[
          [<code>nn.RNN(D, H)</code>, "without batch_first=True, input is (T, N, D)"],
          [<code>states, h_T = rnn(X)</code>, "states (N, T, H); h_T (layers × directions, N, H)"],
          [<code>out, (h, c) = lstm(X)</code>, "the LSTM's second output is a tuple"],
          [<code>head(states)</code>, "(N, T, K): Linear acts on the last dimension"],
          [<code>CrossEntropyLoss()(logits, Y)</code>, "logits must be (N, K) or (N, K, T); Y integer (N,) or (N, T)"],
          [<code>X[:, :-1], X[:, 1:]</code>, "next-step input and target, both T − 1 long"],
        ]}
      />
      <H>Worked reasoning</H>
      <Steps
        title="A vanilla RNN must output the FIRST bit of a 50-bit sequence. Training accuracy stays at 50%. Why, and what fixes it?"
        steps={[
          { title: "What the loss depends on", body: <p>A many-to-one loss on h₅₀. The first bit's influence reaches the loss through 49 steps.</p> },
          { title: "Gradient", body: <p>∂J/∂x₁ is a product of 49 factors <M>{t`\mathbf W^{(\text{hh})\top}\operatorname{diag}(1 - \mathbf h_t^2)`}</M>; with factors around 0.5 that's 0.5⁴⁹ ≈ 2·10⁻¹⁵: nothing to learn from.</p> },
          { title: "Fixes", body: <p>An LSTM or GRU (with an open forget gate); or make the task shorter-range (e.g. reverse the sequence so the first bit is read last).</p> },
        ]}
      />
      <Steps
        title="An RBF SVM: training accuracy 100%, validation 70%, 190 of 200 points are support vectors. Diagnose."
        steps={[
          { title: "Symptom", body: <p>A big train/validation gap: overfitting.</p> },
          { title: "Mechanism", body: <p>With a large γ each Gaussian covers only its own point: every point becomes a support vector with its own little island.</p> },
          { title: "Fix", body: <p>Lower γ (and possibly C), chosen on the validation set or by cross-validation.</p> },
        ]}
      />
      <Think q="Two hard-margin SVMs are trained on the same data, one with every point, one with only the 3 support vectors of the first. Compare w and b.">
        Identical: w = Σ aₙyₙxₙ only involves the support vectors, and b comes from one of them. Removing points with aₙ = 0 changes
        nothing.
      </Think>
      <Think q="Logistic regression and a linear SVM, both with C = 1, are trained on linearly separable data. One extra point is added far from the boundary, on its correct side. Which model changes?">
        The SVM doesn't: the point is beyond its margin (hinge loss 0, aₙ = 0). Logistic regression changes a tiny bit: its loss
        ln(1 + e^(−yz)) is never exactly 0, so every point pulls a little.
      </Think>
      <Think q="An RNN's loss suddenly jumps to NaN after many stable epochs. Which RNN-specific fix comes first?">
        Gradient clipping: the gradient through time occasionally explodes (a product of factors above 1). Clipping keeps the step
        bounded without changing its direction.
      </Think>
    </>
  ),
};

/** What-if reasoning for Lecture 9. */
export const treesReasoning: Section = {
  id: "trees",
  title: "Reasoning about trees, forests and boosting",
  summary: "What each knob of a tree, a random forest or AdaBoost does, and the three facts behind most exam questions on them.",
  body: () => (
    <>
      <H>Knobs</H>
      <Table
        head={["Change", "Effect", "Why"]}
        rows={[
          ["max_depth ↑ (or no limit)", "training accuracy ↑, overfitting risk ↑", "leaves get purer, down to one point each"],
          ["min_samples_split ↑", "simpler tree, less overfitting", "small nodes aren't split"],
          ["more trees R in a forest", "test error falls, then flattens; never overfits by itself", "an average of more independent votes"],
          ["max_features smaller in a forest", "each tree worse, trees more different; the forest often better", "less correlated errors"],
          ["no bootstrap and all features", "the forest ≈ one tree", "every tree is (almost) the same"],
          ["AdaBoost: stumps → depth 6–9 trees", "test error ↓ (digits: 15.1% → ≈ 2%)", "stumps too weak for 10 classes"],
          ["AdaBoost: fully grown trees", "bad (digits: 17.4%)", "no training errors left to fix after round 1"],
          ["rescale a feature", "no change for trees and forests", "a threshold just moves"],
        ]}
      />
      <H>Three facts that answer most questions</H>
      <Steps
        title="Remember these"
        steps={[
          { title: "A split is scored by size-weighted impurity", body: <MB>{t`I = \tfrac{N_L}{N}I_L + \tfrac{N_R}{N}I_R`}</MB> },
          { title: "A leaf predicts one constant for its whole box", body: <p>Majority class (classification) or mean label (regression). Change one label in a leaf and the prediction changes everywhere in that leaf's region, nowhere else (if the split stays).</p> },
          { title: "AdaBoost resets the last model to chance", body: <p>After the update, the last model's weighted error is exactly 0.5, so the next model must find something new. Say α = ln((1 − ε)/ε); mistakes are multiplied by (1 − ε)/ε.</p> },
        ]}
      />
      <Think q="A random forest with 500 trees has a lower test error than one with 50. Will 5,000 trees overfit?">
        No: more trees only make the vote average more stable; each tree is trained independently. The test error flattens out (it
        just costs more time). Overfitting in forests comes from the individual trees and data, not from R.
      </Think>
      <Think q="Why is a single decision tree called 'high variance'?">
        Small changes in the training data (one moved point, a tie at the root) can change the splits and the whole tree. Averaging
        many such trees (bagging) reduces that variance.
      </Think>
    </>
  ),
};
