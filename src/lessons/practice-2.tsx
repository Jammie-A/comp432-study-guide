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
        computations on paper, and predict what code prints before you run it. Each block below is one midterm question type. Solve it
        on paper first, then open the solution.
      </p>
      <Callout kind="exam">
        A blank is worth 0, a blind guess 0 on average, but a guess after ruling out one option is worth +1/16 of the points. Many of the
        questions below can be narrowed down in seconds with a units or shape check.
      </Callout>

      <H>1. Count the parameters of a PyTorch MLP</H>
      <Steps
        problem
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
        problem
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
        problem
        title="Under the MSE, the best constant for y = (1, 2, 2, 3) is? Then a fifth point y = 12 is added."
        steps={[
          { title: "Best constant = the mean", body: <MB>{t`\frac{d}{dc}\frac1N\sum_n(c - y_n)^2 = \frac2N\sum_n(c - y_n) = 0\ \Rightarrow\ c = \bar y = \frac{1+2+2+3}{4} = 2`}</MB> },
          { title: "Add the outlier", body: <MB>{t`\bar y = \frac{8 + 12}{5} = 4`}</MB> },
          { title: "Read it", body: <p>One point moved the constant by (12 − 2)/5 = 2: the mean (and the MSE) is pulled hard by outliers, because the squared error weights large residuals heavily. (Under the absolute error the best constant is the median, which stays at 2 here.)</p> },
        ]}
      />
      <See to="l1/model-mse">Lecture 1: the model and the MSE</See>

      <H>4. Softmax regression: the gradient for one example</H>
      <Steps
        problem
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
        problem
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
        problem
        title="Checkpoints after epochs 10, 20, 30 have validation losses 0.40, 0.31, 0.35 and test losses 0.42, 0.33, 0.32. Which do you keep, and what do you report?"
        steps={[
          { title: "Choose with the validation set", body: <p>Keep epoch 20: lowest validation loss (early stopping).</p> },
          { title: "Report its test loss", body: <p>0.33. Not 0.32: picking epoch 30 because of its test loss would use the test set for selection, and its number would no longer be an honest estimate.</p> },
        ]}
      />
      <See to="l2/hyperparams">Lecture 2: hyperparameters and validation</See>

      <H>7. Momentum under a constant gradient</H>
      <Steps
        problem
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
        problem
        title="Softmax with K = 2, scores z₁ = w₁⊤x + b₁ and z₂ = w₂⊤x + b₂"
        steps={[
          { title: "Probability of class 1", body: <><p>Divide top and bottom by <M>{t`e^{z_1}`}</M>:</p><MB>{t`p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \frac{1}{1 + e^{-(z_1 - z_2)}} = \sigma(z_1 - z_2)`}</MB></> },
          { title: "So", body: <p>It's logistic regression with <M>{t`\mathbf w = \mathbf w_1 - \mathbf w_2`}</M> and <M>{t`b = b_1 - b_2`}</M>. Only the difference matters: adding the same vector to both rows changes nothing (the softmax is over-parameterized).</p> },
          { title: "Numbers", body: <p>z₁ = 2, z₂ = 0: p₁ = σ(2) = 0.881, the same as e²/(e² + 1) = 7.389/8.389.</p> },
        ]}
      />
      <See to="l3/multiclass">Lecture 3: softmax</See>

      <H>9. Universal approximation: a staircase from sigmoids</H>
      <Steps
        problem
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
        problem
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
        problem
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
        problem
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
  summary: "What each knob of an RNN or an SVM does and why, as predict-first questions, plus the shape checks that catch most RNN bugs.",
  body: () => (
    <>
      <H>How to use this section</H>
      <p>
        Exam questions on RNNs and SVMs rarely ask for a definition. They change one thing (a longer sequence, a larger C, a bigger
        γ) and ask what happens. Every answer below follows from one mechanism you already know, so for each question, say the
        mechanism first, then the effect. Try each one before opening it.
      </p>

      <H>RNNs: one mechanism behind most answers</H>
      <p>
        Going back one time step multiplies the gradient by <M>{t`\mathbf W^{(\text{hh})\top}\operatorname{diag}(1 - \mathbf h_t^2)`}</M>.
        Reaching step 1 from step T takes T − 1 such factors. If they are mostly smaller than 1 the gradient vanishes exponentially;
        if larger, it explodes. Gates (LSTM, GRU) add a second path whose factor is the forget gate, which the network can keep close
        to 1.
      </p>
      <Think q="A vanilla RNN works on sequences of length 20. You train it on length 200 for a task where the label depends on the first few elements. What happens?">
        Training stalls: the loss barely moves. The gradient from the loss at step 200 back to the first inputs is a product of 199
        factors <M>{t`\mathbf W^{(\text{hh})\top}\operatorname{diag}(1 - \mathbf h_t^2)`}</M>. If they are around 0.5, that's
        0.5¹⁹⁹ ≈ 10⁻⁶⁰: the early inputs get no learning signal, so the RNN can't discover that they matter.
      </Think>
      <Think q="You replace the vanilla RNN by an LSTM (or a GRU). Why can it now learn long-range dependencies?">
        The LSTM's memory is updated by <M>{t`\mathbf c_t = \mathbf f_t\odot\mathbf c_{t-1} + \mathbf i_t\odot\tilde{\mathbf c}_t`}</M>.
        Going back one step along that path multiplies the gradient by the forget gate f only: no weight matrix, no tanh slope. If
        the network learns f ≈ 1 for the information it needs, the gradient passes back almost unchanged over many steps.
      </Think>
      <Think q="An LSTM's forget-gate bias is set to 3 instead of 0 at initialization. What changes at the start of training?">
        The forget gate starts at <M>{t`\sigma(3)\approx0.95`}</M> instead of <M>{t`\sigma(0) = 0.5`}</M>. Over 100 steps the memory
        path then keeps 0.95¹⁰⁰ ≈ 0.006 of the gradient instead of 0.5¹⁰⁰ ≈ 10⁻³⁰. The cell remembers by default, and long-range
        learning can get started.
      </Think>
      <Think q="You double the state size H of an RNN. Roughly how does the parameter count change?">
        It roughly quadruples for large H. A vanilla RNN has HD + H² + 2H parameters, and the H² term (the recurrent matrix{" "}
        <M>{t`\mathbf W^{(\text{hh})}`}</M>, H × H) dominates. More capacity, but slower, and more prone to overfitting.
      </Think>
      <Think q="An RNN's loss suddenly jumps to NaN after many stable epochs. Which RNN-specific fix comes first?">
        Gradient clipping. Occasionally the product of factors through time is much larger than 1 and one gradient explodes; a
        single huge step sends the weights to infinity. Clipping caps the step's length without changing its direction.
      </Think>
      <Think q="Should a model that predicts tomorrow's stock price be bidirectional?">
        No. A bidirectional RNN also reads the sequence backwards, from the future. In training it would see tomorrow's price while
        predicting it (and learn to copy it); at prediction time the future doesn't exist. Bidirectional RNNs are for tasks where
        the whole input is known in advance: tagging a finished sentence, translation, speech recognition.
      </Think>
      <Think q="A decoder trained with teacher forcing translates well on the training data but makes a mess at inference after one early wrong word. Why?">
        In training it always saw the true previous word. At inference it sees its own predictions, and it never practised
        continuing after a mistake, so one wrong word puts it in situations it has never seen. This mismatch is called exposure
        bias.
      </Think>
      <Think q="Adding attention to an encoder–decoder improves long sentences far more than short ones. Why?">
        Without attention, the decoder sees the whole input only through the last encoder state, one vector of size H. A long
        sentence doesn't fit into it, and its beginning fades. With attention every decoder step reads a weighted average of all
        encoder states, so nothing has to survive the trip through the whole encoder.
      </Think>

      <H>Shape checks for RNN code</H>
      <p>Most RNN bugs are shape bugs. When reading RNN code, check these lines first.</p>
      <Table
        head={["Line", "Check"]}
        rows={[
          [<code>nn.RNN(D, H)</code>, "without batch_first=True, the input must be (T, N, D)"],
          [<code>states, h_T = rnn(X)</code>, "states (N, T, H); h_T (layers × directions, N, H)"],
          [<code>out, (h, c) = lstm(X)</code>, "the LSTM's second output is a tuple"],
          [<code>head(states)</code>, "(N, T, K): Linear acts on the last dimension"],
          [<code>CrossEntropyLoss()(logits, Y)</code>, "logits must be (N, K) or (N, K, T); Y integer (N,) or (N, T)"],
          [<code>X[:, :-1], X[:, 1:]</code>, "next-step input and target, both T − 1 long"],
        ]}
      />

      <H>SVMs: two dials and one rule</H>
      <p>
        The two dials: <strong>C</strong> is the price of a margin violation, and <strong>γ</strong> (RBF kernel) is how far each
        support vector reaches. The rule: <strong>only support vectors matter</strong>. Points beyond their margin line have{" "}
        <M>{t`a_n = 0`}</M> and don't appear in w or in z(x).
      </p>
      <Think q="You increase C from 1 to 100. What happens to the margin, the number of support vectors and the training error?">
        Violations become 100 times more expensive, so the SVM prefers a narrower margin with fewer points inside it. The margin
        shrinks, there are fewer support vectors, and training errors go down. The risk is overfitting: as C → ∞ we approach the hard
        margin, where a single outlier can tilt the whole boundary.
      </Think>
      <Think q="You decrease C to 0.01. What happens?">
        Violations are nearly free, so the objective is mostly ½‖w‖²: w shrinks and the margin 1/‖w‖ becomes wide. Many points fall
        inside it and become support vectors (94 of 100 on iris). Training errors go up: a risk of underfitting, although a wide
        margin often generalizes reasonably well.
      </Think>
      <Think q="You increase γ of an RBF SVM from 1 to 100. What does the boundary look like, and what happens to training and validation accuracy?">
        Each support vector's Gaussian becomes a narrow spike that only reaches its immediate neighbours. The SVM can draw a small
        island around individual points, so training accuracy goes up (toward 100%), nearly every point becomes a support vector,
        and validation accuracy drops: overfitting.
      </Think>
      <Think q="You decrease γ to 0.01. What does the boundary look like?">
        Each Gaussian becomes very wide, so every support vector influences the whole plane and their contributions blur together.
        The boundary becomes very smooth, almost a straight line, and can't follow curved classes: underfitting.
      </Think>
      <Think q="You raise the degree d of a polynomial kernel from 2 to 5. What changes?">
        The hidden feature space grows from <M>{t`\binom{D+2}{2}`}</M> to <M>{t`\binom{D+5}{5}`}</M> monomials, so the boundary can
        bend in more complicated ways. More flexibility means a higher risk of overfitting. Thanks to the kernel trick the cost of
        one kernel evaluation stays about the same.
      </Think>
      <Think q="You delete a training point that is not a support vector, and retrain. What changes?">
        Nothing. Its multiplier was <M>{t`a_n = 0`}</M>, so it contributed nothing to w, b or any prediction.
      </Think>
      <Think q="You move one support vector a little. What changes?">
        The boundary moves: the support vector appears in <M>{t`\mathbf w = \sum_n a_ny_n\mathbf x_n`}</M> and is used to compute b.
        The set of support vectors may change too.
      </Think>
      <Think q="One feature is measured in grams (values in the thousands), the other in kilograms. Why does an RBF SVM do badly, and what's the fix?">
        The RBF kernel depends on the distance ‖x − x′‖². Differences in the gram feature are a thousand times larger, so they decide
        every distance and the other feature is practically ignored. Fix: standardize every feature (mean 0, standard deviation 1)
        before training.
      </Think>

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
    </>
  ),
};

/** What-if reasoning for Lecture 9. */
export const treesReasoning: Section = {
  id: "trees",
  title: "Reasoning about trees, forests and boosting",
  summary: "What each knob of a tree, a random forest or AdaBoost does and why, as predict-first questions, and the three facts behind most exam questions.",
  body: () => (
    <>
      <H>How to use this section</H>
      <p>
        Same format as the RNN and SVM page: each question changes one thing. Answer from the mechanism, then open it. Three facts
        cover almost everything.
      </p>
      <H>Three facts that answer most questions</H>
      <Steps
        title="Remember these"
        steps={[
          { title: "A split is scored by size-weighted impurity", body: <><MB>{t`I = \tfrac{N_L}{N}I_L + \tfrac{N_R}{N}I_R`}</MB><p>A tiny pure child barely counts; what matters is how mixed the points are on average.</p></> },
          { title: "A leaf predicts one constant for its whole box", body: <p>Majority class (classification) or mean label (regression). Change one label in a leaf and the prediction changes everywhere in that leaf's region, nowhere else (if the split stays).</p> },
          { title: "AdaBoost resets the last model to chance", body: <p>After the update, the last model's weighted error is exactly 0.5, so the next model must find something new. Say α = ln((1 − ε)/ε); mistakes are multiplied by (1 − ε)/ε.</p> },
        ]}
      />
      <H>Single trees</H>
      <Think q="You remove the depth limit of a tree (max_depth=None). What happens to training and test accuracy?">
        The tree keeps splitting until every leaf is pure, so training accuracy goes up, often to 100% (a noisy point can get a leaf
        of its own). Test accuracy usually goes down: the extra splits describe noise, not the pattern. That's overfitting.
      </Think>
      <Think q="You raise min_samples_split from 2 to 20. What changes?">
        Nodes with fewer than 20 points are no longer split, so the tree is smaller and shallower. Its leaves may be impure and
        predict their majority class. Training accuracy drops a little, and overfitting is reduced.
      </Think>
      <Think q="You rescale one feature (e.g. centimetres to metres) before training a tree. What changes?">
        Nothing except the thresholds. A split only asks "is x_d ≤ τ?", and rescaling x_d rescales τ with it, so every split sends
        the same points to the same side. Trees and forests need no feature normalization (unlike RBF SVMs and neural networks).
      </Think>
      <Think q="Why is a single decision tree called 'high variance'?">
        Small changes in the training data (one moved point, a tie at the root) can change the first split, and every later split
        depends on it, so the whole tree can change. Averaging many such trees (bagging) reduces that variance.
      </Think>
      <H>Random forests</H>
      <Think q="A random forest with 500 trees has a lower test error than one with 50. Will 5,000 trees overfit?">
        No: more trees only make the vote average more stable; each tree is trained independently. The test error flattens out (it
        just costs more time). Overfitting in forests comes from the individual trees and data, not from R.
      </Think>
      <Think q="You lower max_features (the number of features searched at each node). What happens to each tree, and to the forest?">
        Each tree gets worse, because it often can't use the best feature. But the trees become more different from each other, so
        their errors are less correlated and cancel more in the vote. The forest usually gets better (digits: 2.8% with 8 random
        features vs 5.7% with all 64).
      </Think>
      <Think q="You switch off bootstrapping and let every tree search all features. What does the forest become?">
        Every tree is trained on the same data with the same algorithm, so they are (almost) identical. The vote of 100 identical
        trees is the vote of one tree: the forest loses its advantage.
      </Think>
      <H>AdaBoost</H>
      <Think q="You replace AdaBoost's stumps by trees of depth 6 on the 10-class digits. Why does the test error drop from 15.1% to about 2%?">
        A stump makes one cut, which can barely beat chance on 10 classes (it needs more than 10% accuracy). Each round then adds
        very little. A depth-6 tree is still weak but much more useful per round, and boosting combines them into a strong model.
      </Think>
      <Think q="And with fully grown trees as weak learners?">
        The first tree already classifies every training point correctly, so there are no mistakes to reweight and its error ε = 0
        (its say would be infinite). The later rounds have nothing to fix, and the ensemble behaves like one overfitted tree
        (17.4% on the digits).
      </Think>
    </>
  ),
};
