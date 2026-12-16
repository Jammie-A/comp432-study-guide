// Section quizzes for Lectures 6–11, Labs 6–8 and the two new practice sections.
// Practice questions have five options so the mock exam's deep-understanding mode can use them.
import { MCQuestion, NumQuestion, Question, QuizKind } from "./types";

const r = String.raw;

function mc(kind: QuizKind, prompt: string, options: string[], answer: number, explain: string, code?: string): MCQuestion {
  return { type: "mc", kind, prompt, options, answer, explain, code };
}
function num(kind: QuizKind, prompt: string, answer: number, explain: string, code?: string, tol?: number): NumQuestion {
  return { type: "num", kind, prompt, answer, explain, code, tol };
}

export const quiz6to8: Record<string, Question[]> = {
  // ---------------------------------------------------------------- Lecture 6
  "l6/sequences": [
    mc("formula", r`In $\mathbf h_t = f(\mathbf x_t, \mathbf h_{t-1}; \boldsymbol\theta)$, what is shared across time steps?`,
      ["the states h_t", "the inputs x_t", "the network f and its parameters θ", "nothing: each step has its own weights"], 2,
      r`The small $t$ shows what changes from step to step: the input $\mathbf x_t$ and the state $\mathbf h_t$. $f$ and $\boldsymbol\theta$ have no $t$, so they are the same at every step.
This is why an RNN can read a sequence of any length: a longer sequence means using the same weights more often, not having more weights.`),
    mc("formula", "Why is a CNN a poor fit for long-term dependencies in a sequence?",
      ["it can't process 1-D data", "each output only depends on its receptive field, a local window", "it has no parameters", "it needs fixed-size images"], 1,
      r`> Each output of a convolution sees only a small window of the input, for example 3 neighbouring steps. This window is its receptive field.
> To connect step 1 with step 100, the window must be huge, or many layers must be stacked.
> An RNN carries a state from step to step, so information from the start can reach the end.`),
    mc("formula", "What is an inductive bias?",
      ["a bug in the training data", "the assumption about the data that an architecture builds in", "the bias vector b", "the difference between training and test error"], 1,
      r`An inductive bias is what an architecture assumes about the data before it has seen any.
> A CNN assumes that nearby values belong together and that a pattern means the same wherever it appears.
> An RNN assumes that the data comes in an order and that a memory can summarize the past.
> A plain MLP assumes nothing about structure.
If the assumption fits the data, the model needs fewer examples. The word has nothing to do with the bias $b$.`),
  ],
  "l6/vanilla-rnn": [
    num("calc", r`Scalar RNN $h_t = \tanh(x_t + 0.5\,h_{t-1})$, $h_0 = 0$, inputs $(1, 0)$. What is $h_2$? ($\tanh 1 = 0.7616$, $\tanh 0.3808 = 0.3634$)`, 0.3634,
      r`Apply the formula twice. The second step uses the state from the first.
> Step 1, with $x_1 = 1$ and $h_0 = 0$: $h_1 = \tanh(1 + 0.5\cdot0) = \tanh(1) = 0.7616$.
> Step 2, with $x_2 = 0$: $h_2 = \tanh(0 + 0.5\cdot0.7616) = \tanh(0.3808) = 0.3634$.
The second input is 0, but the state isn't: it still remembers the first input.`),
    num("calc", "How many parameters does torch.nn.RNN(4, 16) have?", 352,
      r`The arguments are $D = 4$ inputs and $H = 16$ hidden units.
> Input weights: $H\cdot D = 16\cdot4 = 64$.
> Recurrent weights: $H\cdot H = 16\cdot16 = 256$.
> Biases: PyTorch keeps two vectors of length 16: $32$.
> Total: $64 + 256 + 32 = 352$.`),
    mc("code", "What is printed?", ["torch.Size([8, 12, 6]) torch.Size([1, 8, 6])", "torch.Size([8, 6]) torch.Size([8, 6])", "torch.Size([12, 8, 6]) torch.Size([1, 12, 6])", "torch.Size([8, 12, 3]) torch.Size([1, 8, 3])"], 0,
      r`With {{batch_first=True}} the input (8, 12, 3) means 8 sequences, 12 steps, 3 features.
> {{states}}: the hidden state at every step. The 3 features are replaced by the hidden size 6: (8, 12, 6).
> {{h_T}}: only the last state, for each layer and each sequence: 1 layer, 8 sequences, 6 values: (1, 8, 6).`,
      r`rnn = torch.nn.RNN(3, 6, batch_first=True)
states, h_T = rnn(torch.randn(8, 12, 3))
print(states.shape, h_T.shape)`),
    mc("formula", r`Shapes: $\mathbf x_t\in\mathbb R^D$, $\mathbf h_t\in\mathbb R^H$. What is the shape of $\mathbf W^{(\text{hh})}$?`,
      ["H × D", "D × H", "H × H", "D × D"], 2, r`$\mathbf W^{(hh)}$ turns the old state into a part of the new state. It takes $H$ numbers and gives $H$ numbers, so it is $H\times H$. (The input matrix $\mathbf W^{(in)}$ takes $D$ numbers and gives $H$, so that one is $H\times D$.)`),
    mc("code", "In the slide's loop, why is the product written X[:, t] @ W_in.T and not W_in @ X[:, t]?",
      ["it's faster", "rows of X[:, t] are examples, so the matrix–vector product Wx becomes x @ W.T for a whole batch", "W_in is symmetric", "PyTorch requires it"], 1,
      r`On paper, $\mathbf W\mathbf x$ handles one example, written as a column. In code a whole batch is handled at once, with one example per row.
> {{X[:, t]}} is (N, D), and {{W_in}} is (H, D).
> {{W_in @ X[:, t]}} would be (H, D) times (N, D). The inner sizes D and N don't match.
> {{X[:, t] @ W_in.T}} is (N, D) times (D, H), which gives (N, H): one new state per example.`),
  ],
  "l6/tasks": [
    mc("formula", "Predicting the next word at every position of a sentence is which problem type?",
      ["many-to-one", "many-to-many", "sequence-to-sequence", "one-to-one"], 1,
      r`Count the outputs.
> There is one prediction for every position in the sentence, so many inputs give many outputs: many-to-many.
> Sequence-to-sequence would mean that the output can have a different length than the input. Here both have the same length.`),
    mc("code", "For a many-to-one classifier, which tensor feeds the head?",
      ["states", "states[:, 0]", "states[:, -1] (equivalently h_T[0])", "X[:, -1]"], 2,
      r`One label for the whole sequence needs a state that has seen the whole sequence.
> {{states}} has shape (N, T, H). {{states[:, -1]}} takes the last time step, after everything has been read.
> {{states[:, 0]}} has seen only the first element.
For a one-layer RNN, {{h_T[0]}} is the same thing.`),
    mc("code", "Logits (N, T, K), targets (N, T). What must you pass to CrossEntropyLoss?",
      ["logits, Y", "logits.transpose(1, 2), Y", "logits.transpose(0, 2), Y", "logits[:, -1], Y"], 1,
      r`{{CrossEntropyLoss}} always expects the classes on axis 1.
> The targets are (N, T), so the scores must be (N, K, T).
> Ours are (N, T, K). {{transpose(1, 2)}} swaps the last two axes, and then they fit.`),
    mc("formula", "Translating a 7-word sentence into a 9-word sentence is…",
      ["many-to-one", "many-to-many with T = 9", "sequence-to-sequence (S ≠ T)", "not possible with RNNs"], 2,
      r`The output has another length than the input (9 and 7), so "one output per input step" doesn't work.
> An encoder RNN first reads the whole input sentence.
> A decoder RNN then writes the output word by word, for as long as it needs.
This is called sequence-to-sequence.`),
  ],
  "l6/bptt": [
    mc("formula", "Why is the gradient of the shared recurrent weight a SUM over time steps?",
      ["because the loss is a sum", "because the same weight is used at every step, and the chain rule adds the contribution of every use", "because of gradient clipping", "it isn't: only the last step counts"], 1,
      r`The same weight $w$ is used at step 1, at step 2, and so on. Changing it a little changes the result through every one of these uses.
> The chain rule says: if a variable acts through several paths, add up the effects of all paths.
> So the gradient is the sum of one term per time step.`),
    mc("formula", r`Going back one step in a vanilla RNN multiplies the gradient by…`,
      [r`$\mathbf W^{(\text{in})}$`, r`$(\mathbf W^{(\text{hh})})^\top\operatorname{diag}(1 - \mathbf h_t\odot\mathbf h_t)$`, r`$\sigma'(\mathbf h_t)$`, "1"], 1,
      r`One step is $\mathbf h_t = \tanh(\mathbf W^{(hh)}\mathbf h_{t-1} + \dots)$. Go back through it from the outside in.
> First through the tanh: multiply each entry by its slope. The slope of tanh is $1 - \tanh^2$, and $\tanh(\ldots) = h_t$, so it is $1 - h_t^2$. Written as a matrix, this is $\operatorname{diag}(1 - \mathbf h_t\odot\mathbf h_t)$.
> Then through the matrix: going back through $\mathbf W\mathbf h$ multiplies by the transpose, $(\mathbf W^{(hh)})^\top$.`),
    num("calc", "A scalar RNN multiplies the gradient by 0.5 per step back. A loss at step 11 reaches step 1 with what fraction of its gradient? (decimal)", 0.0009765625,
      r`> From step 11 back to step 1 there are $11 - 1 = 10$ steps.
> Each one halves the gradient: $0.5^{10} = \frac1{1024} \approx 0.001$.
Only a thousandth arrives, and this is after just 10 steps.`, undefined, 0.0001),
    mc("formula", "Which fix targets EXPLODING gradients in RNNs?",
      ["gated cells", "gradient clipping", "a smaller hidden size", "removing the tanh"], 1,
      r`> Exploding means that the gradient gets far too long. Clipping cuts it back to a maximum length, so one bad step can't destroy the weights.
> Gated cells (LSTM, GRU) are the remedy for the opposite problem, vanishing gradients. Clipping can't help there, because it only shortens.`),
  ],
  "l6/gates": [
    num("calc", "torch.nn.LSTM(4, 16): how many parameters?", 1408, r`An LSTM is four RNN-like layers: three gates and the candidate memory.
> One of them, with $D = 4$ and $H = 16$: $16\cdot4 + 16\cdot16 + 2\cdot16 = 64 + 256 + 32 = 352$.
> Four of them: $4\cdot352 = 1408$.`),
    num("calc", r`One LSTM step: $c_{t-1} = 1$, $f = 0.5$, $i = 0.5$, $\tilde c = 0.8$. What is $c_t$?`, 0.9,
      r`New memory = forget gate × old memory + input gate × candidate.
> Kept from the old memory: $0.5\cdot1 = 0.5$.
> Newly written: $0.5\cdot0.8 = 0.4$.
> Together: $0.9$.`),
    mc("formula", "Which statement about the GRU is true?",
      ["it has a separate memory cell like the LSTM", "it has no separate memory; its update gate z_t plays the forget gate and it writes 1 − z_t", "it has four gates", "it has no gates"], 1,
      r`> An LSTM has two things to carry along: the state $\mathbf h$ and a separate memory $\mathbf c$.
> A GRU has only $\mathbf h$. One gate $z_t$ says how much of the old state to keep, and the rest, $1 - z_t$, is filled with new content. If it keeps 80%, it writes 20%.
> It has two gates in total: update and reset.`),
    mc("formula", "Why does initializing the LSTM's forget-gate bias to a positive value (e.g. 3) help?",
      ["it speeds up the forward pass", "the gate starts near σ(3) ≈ 0.95, so the cell remembers and the gradient survives many steps", "it turns the LSTM into a GRU", "it prevents overfitting"], 1,
      r`The forget gate is a sigmoid. Before training its input is roughly equal to its bias.
> Bias 0: the gate is $\sigma(0) = 0.5$. The memory and the gradient are halved at every step. After 100 steps: $0.5^{100} \approx 8\cdot10^{-31}$.
> Bias 3: the gate is $\sigma(3) \approx 0.95$. After 100 steps: $0.95^{100} \approx 0.006$. Small, but still usable.
So the LSTM starts out remembering, and can learn when to forget.`),
    mc("code", "In PyTorch's LSTM, weight_ih_l0 has shape…",
      ["(H, D)", "(4H, D): input, forget, cell, output stacked", "(D, 4H)", "(4H, H)"], 1,
      r`The LSTM has four layers that all take the same input. PyTorch stores them in one tall matrix.
> One input matrix is (H, D).
> Four of them on top of each other: (4H, D), in the order input, forget, cell, output.
One multiplication then computes all four at once, and {{chunk(4, dim=1)}} cuts the result into its four parts.`),
  ],
  "l6/practicalities": [
    mc("code", "RNN(D, 16, bidirectional=True, batch_first=True) on X of shape (N, T, D): the shape of states?",
      ["(N, T, 16)", "(N, T, 32)", "(2, N, 16)", "(N, 32)"], 1, r`> A bidirectional RNN is two RNNs: one reads forwards, the other backwards. Each has a state of size 16 at every step.
> The two states are put next to each other: $16 + 16 = 32$.
> The result is (N, T, 32).`),
    mc("formula", "Zero-padding a minibatch without packing. What's wrong with h_T for the short sequences?",
      ["nothing", "it's the state after the padding zeros, not after their last real element", "it's always zero", "PyTorch raises an error"], 1,
      r`To put sequences of different lengths into one tensor, the short ones are filled up with zeros.
> The RNN doesn't know that these zeros aren't real. It keeps updating the state on them.
> So the last state has passed through many meaningless steps, and the real content has faded.
Packing tells the RNN each true length, so it stops after the last real element.`),
    mc("formula", "Sorting all sequences by length before cutting minibatches has which downside?",
      ["more padding", "every epoch sees the same minibatches: less randomness", "it's slower to run the RNN", "it changes the labels"], 1,
      r`> Sorting puts sequences of similar length together, so little padding is needed. That is the advantage.
> But the sorted order never changes, so each minibatch always holds the same examples. SGD works best when the minibatches are random.
A compromise is bucketing: make groups of similar length, and shuffle inside each group.`),
    num("calc", "torch.nn.LSTM(4, 16, num_layers=2): how many parameters? (layer 2's input size is 16)", 3584,
      r`Count each layer with $4\,(H\cdot D + H\cdot H + 2H)$. The second layer reads the states of the first, so its input size is 16, not 4.
> Layer 1: $4\,(16\cdot4 + 256 + 32) = 4\cdot352 = 1408$.
> Layer 2: $4\,(16\cdot16 + 256 + 32) = 4\cdot544 = 2176$.
> Total: $3584$.`),
  ],
  "l6/seq2seq": [
    mc("formula", "What is the role of the ⟨eos⟩ token?",
      ["it starts the decoder", "it lets the decoder signal the end, since the output length is unknown in advance", "it pads sequences", "it marks unknown words"], 1,
      r`The decoder writes one word after another, and something must tell it when to stop.
> ⟨eos⟩ ("end of sequence") is added to the end of every training target. So the model learns to predict it when the sentence is finished.
> When it generates, we stop as soon as ⟨eos⟩ appears, or at a maximum length.
The token that starts the decoder is the other one, ⟨bos⟩.`),
    mc("formula", "Why is the encoder's last state alone a bottleneck?",
      ["it has the wrong shape", "a single fixed-size vector must summarize the whole input, and recent inputs dominate it", "it's always zero", "it can't be backpropagated"], 1,
      r`> The last state is a vector of fixed size, for example 256 numbers. A 5-word sentence and a 50-word sentence must both fit in there.
> The state changes with every word, so the first words have mostly been overwritten by the end.
Attention solves this: the decoder may look at all encoder states, not only at the last one.`),
    num("calc", r`Attention scores $(\ln 3,\ 0)$ over two encoder states $h_1 = 2$, $h_2 = 6$ (scalars). What is the context $\sum a_ih_i$?`, 3,
      r`> Softmax of the scores: $e^{\ln3} = 3$ and $e^0 = 1$, with the sum $4$. Weights: $\frac34$ and $\frac14$.
> Weighted sum of the states: $\frac34\cdot2 + \frac14\cdot6 = 1.5 + 1.5 = 3$.`),
    mc("formula", "Why can't you concatenate all encoder states as the decoder's input?",
      ["concatenation is not differentiable", "its size T·H changes with the input length, but the decoder's weights have a fixed shape", "it loses information", "the decoder needs probabilities"], 1,
      r`> With $T$ encoder states of size $H$, putting them all in a row gives $T\cdot H$ numbers. For another sentence length, that is another size.
> The decoder's weight matrix has a fixed number of columns, so its input must always have the same size.
> A weighted sum of the states always has size $H$, whatever $T$ is.`),
  ],
  // ---------------------------------------------------------------- Lecture 7
  "l7/max-margin": [
    mc("formula", "Which training points determine a hard-margin SVM's boundary?",
      ["all of them, equally", "only the support vectors, the ones nearest to the boundary", "only misclassified points", "the points farthest from the boundary"], 1,
      r`The SVM makes the distance to the nearest points as large as possible. Only those nearest points limit it.
They are called support vectors. All the others could be moved around outside the margin, or deleted, and the boundary would stay the same.`),
    mc("formula", "What does the SVM output for a new point x?",
      ["σ(w⊤x + b)", "sign(w⊤x + b), a class in {−1, +1}", "a probability", "the margin"], 1,
      r`> The score $\mathbf w^\top\mathbf x + b$ is positive on one side of the boundary and negative on the other.
> "sign" keeps only that: $+1$ or $-1$, which are the two class labels.
The first option, with $\sigma$, is logistic regression. An SVM doesn't give a probability.`),
    mc("formula", "Why do SVMs keep the bias b separate from w?",
      ["it's faster", "the objective ½‖w‖² must not penalize b", "b is always 0", "for the kernel trick"], 1,
      r`The SVM minimizes $\frac12\|\mathbf w\|^2$, because a short $\mathbf w$ means a wide margin.
> $b$ only shifts the boundary. It has nothing to do with the width of the margin.
> If $b$ were part of $\mathbf w$, it would be made small too, and that would pull the boundary towards the origin for no good reason.`),
  ],
  "l7/geometry": [
    num("calc", r`$\mathbf w = (3, 4)$, $b = -10$. Signed distance of $\mathbf x = (4.0, 1.3)$ from the boundary?`, 1.44,
      r`Distance = score divided by the length of $\mathbf w$.
> Score: $3\cdot4 + 4\cdot1.3 - 10 = 12 + 5.2 - 10 = 7.2$.
> Length: $\sqrt{3^2 + 4^2} = 5$.
> Distance: $\frac{7.2}5 = 1.44$. It is positive, so the point is on the side $\mathbf w$ points to.`),
    num("calc", r`$\mathbf w = (6, 8)$, $b = -20$ (the same line, doubled). Signed distance of $\mathbf x = (4.0, 1.3)$?`, 1.44,
      r`> Score: $6\cdot4 + 8\cdot1.3 - 20 = 24 + 10.4 - 20 = 14.4$.
> Length: $\sqrt{36 + 64} = 10$.
> Distance: $\frac{14.4}{10} = 1.44$, the same as before.
Doubling $\mathbf w$ and $b$ doubles the score and the length, so the 2 cancels. The line itself hasn't moved.`),
    mc("formula", "Two points xₐ, x_b lie on the boundary w⊤x + b = 0. What is w⊤(xₐ − x_b)?",
      ["‖w‖", "0", "b", "1"], 1, r`> Both points satisfy the equation: $\mathbf w^\top\mathbf x_a + b = 0$ and $\mathbf w^\top\mathbf x_b + b = 0$.
> Subtract them: $b$ disappears, and $\mathbf w^\top(\mathbf x_a - \mathbf x_b) = 0$.
$\mathbf x_a - \mathbf x_b$ is a direction along the boundary. A dot product of 0 means a right angle, so $\mathbf w$ is perpendicular to the boundary.`),
    mc("formula", "A boundary misclassifies one training point. Its margin min_n y_n r_n is…",
      ["positive", "negative", "zero", "undefined"], 1, r`$y_nr_n$ is the distance with a sign: positive if the point is on its correct side, negative if not.
> The misclassified point has a negative value.
> The margin is the smallest value over all points, so it is negative too.
A negative margin tells you that the boundary makes at least one mistake.`),
  ],
  "l7/hard-margin": [
    mc("formula", "At the scale where min_n y_n z(x_n) = 1, the margin equals…",
      ["‖w‖", "1/‖w‖", "½‖w‖²", "b/‖w‖"], 1, r`> The margin is the distance of the nearest point: its value $y_nz(\mathbf x_n)$ divided by $\|\mathbf w\|$.
> At this scale, the nearest point has $y_nz(\mathbf x_n) = 1$.
> So the margin is $\dfrac1{\|\mathbf w\|}$.
Making this fraction large means making $\|\mathbf w\|$ small.`),
    num("calc", "Hard-margin SVM z = wx + b on x = 2 (y = −1) and x = 8 (y = +1). What is w?", 0.3333,
      r`Each class has one point, so both are support vectors, and for each of them the score equals the label.
> $x = 2$, label $-1$: $\ 2w + b = -1$.
> $x = 8$, label $+1$: $\ 8w + b = 1$.
> Subtract the first from the second: $6w = 2$, so $w = \frac13 \approx 0.333$.
Then $b = -1 - \frac23 = -\frac53$. The boundary is at $x = 5$, halfway between the points, and the margin is $\frac1w = 3$. ✓`),
    mc("formula", "Why isn't the max-margin problem solved by plain gradient descent on −margin?",
      ["it has no gradient anywhere", "it's non-convex and not differentiable at the optimum (a kink)", "it's too fast", "it needs labels 0/1"], 1,
      r`> The margin is the distance of the nearest point. While the boundary moves, another point can suddenly become the nearest one. At that moment the function has a kink, and no unique gradient.
> At the best boundary, points of both classes are equally near, so the optimum sits exactly on such a kink.
> The problem is also not convex in this form.
Rewritten as "minimize $\frac12\|\mathbf w\|^2$ while every point satisfies $y_nz(\mathbf x_n) \ge 1$", it is convex and has a single best solution.`),
    mc("formula", "The hard-margin QP has no solution when…",
      ["N is large", "the classes are not linearly separable", "D > 2", "C is small"], 1, r`"Hard margin" means: every single point must be on its correct side, beyond the margin line.
If no straight line separates the classes, no $(\mathbf w, b)$ can satisfy all these conditions. There is then nothing to choose from. The soft-margin SVM fixes this by allowing violations at a price.`),
  ],
  "l7/lagrange-kkt": [
    mc("formula", "In Lagrange's recipe for min f s.t. g = 0, what does ∂L/∂a = 0 give?",
      ["the optimum of f", "the constraint g = 0 again", "a = 0", "the gradient of f"], 1, r`> $L = f(\boldsymbol\theta) + a\cdot g(\boldsymbol\theta)$.
> As a function of $a$, the first part is constant, and the second is $a$ times a number. So $\dfrac{\partial L}{\partial a} = g(\boldsymbol\theta)$.
> Setting this to 0 gives $g(\boldsymbol\theta) = 0$, the constraint itself.
This is the trick of the method: "all derivatives are 0" automatically includes the constraint.`),
    num("calc", r`Minimize $\theta_1^2 + \theta_2^2$ s.t. $\theta_1 + \theta_2 = 2$. What is $\theta_1^\star$?`, 1,
      r`> $L = \theta_1^2 + \theta_2^2 + a(\theta_1 + \theta_2 - 2)$.
> Derivative with respect to $\theta_1$: $2\theta_1 + a = 0$. With respect to $\theta_2$: $2\theta_2 + a = 0$.
> Both say $\theta = -\frac a2$, so $\theta_1 = \theta_2$.
> The constraint $\theta_1 + \theta_2 = 2$ then gives $\theta_1 = \theta_2 = 1$.
It makes sense: $(1, 1)$ is the point on the line that is nearest to the origin.`),
    mc("formula", "Complementary slackness a·g(θ) = 0 means…",
      ["a and g are both 0", "either the constraint is active (g = 0) or its multiplier is 0", "the constraint is violated", "a = g"], 1,
      r`A product is 0 only if at least one factor is 0. So there are two cases.
> $g = 0$: the solution lies exactly on the constraint's border, and the constraint is holding it there.
> $g > 0$: there is room left. The constraint doesn't hold anything back, so its multiplier must be 0.`),
    num("calc", r`Minimize $1 + \theta_1^2 + \theta_2^2$ s.t. $\theta_1 + \theta_2 \ge 2$. What is the minimum value $f^\star$?`, 3,
      r`> First ignore the constraint: the lowest point is $(0, 0)$. There $\theta_1 + \theta_2 = 0$, which is not $\ge 2$. Not allowed, so the solution lies on the border $\theta_1 + \theta_2 = 2$.
> By symmetry, the point on this line nearest to the origin has $\theta_1 = \theta_2 = 1$.
> The value there: $1 + 1^2 + 1^2 = 3$.`),
  ],
  "l7/svm-kkt": [
    mc("formula", "Stationarity of the SVM Lagrangian in w gives…",
      [r`$\mathbf w = \sum_n a_n\mathbf x_n$`, r`$\mathbf w = \sum_n a_ny_n\mathbf x_n$`, r`$\mathbf w = \sum_n y_n\mathbf x_n$`, r`$\mathbf w = \mathbf 0$`], 1,
      r`The Lagrangian is $\frac12\|\mathbf w\|^2 - \sum_na_n\left[y_n(\mathbf w^\top\mathbf x_n + b) - 1\right]$.
> The derivative of $\frac12\|\mathbf w\|^2$ with respect to $\mathbf w$ is $\mathbf w$.
> The derivative of the sum is $\sum_na_ny_n\mathbf x_n$.
> Set the difference to 0: $\mathbf w = \sum_na_ny_n\mathbf x_n$.
In words: $\mathbf w$ is built from the training points. Each is multiplied by its label and its multiplier.`),
    num("calc", r`Support vectors $\mathbf x_1 = (1, 0)$, $y_1 = +1$, $a_1 = 0.5$ and $\mathbf x_2 = (-1, 0)$, $y_2 = -1$, $a_2 = 0.5$. What is $w_1$?`, 1,
      r`Use $\mathbf w = \sum_na_ny_n\mathbf x_n$.
> First point: $0.5\cdot(+1)\cdot(1, 0) = (0.5, 0)$.
> Second point: $0.5\cdot(-1)\cdot(-1, 0) = (0.5, 0)$. The two minus signs cancel.
> Sum: $(1, 0)$, so $w_1 = 1$.`),
    num("calc", r`Same SVM, $\mathbf w = (1, 0)$. What is $b = y_1 - \mathbf w^\top\mathbf x_1$?`, 0,
      r`> $\mathbf w^\top\mathbf x_1 = 1\cdot1 + 0\cdot0 = 1$.
> $b = y_1 - 1 = 1 - 1 = 0$.
The boundary is $x_1 = 0$, halfway between the points at $1$ and $-1$. ✓`),
    mc("formula", "What does ∂L/∂b = 0 give for the SVM?",
      ["b = 0", "Σ a_n y_n = 0, a condition on the multipliers", "b = y_n − w⊤x_n", "Σ a_n = 1"], 1,
      r`> In the Lagrangian, $b$ appears only in $-\sum_na_ny_n\,b$.
> The derivative with respect to $b$ is $-\sum_na_ny_n$, and setting it to 0 gives $\sum_na_ny_n = 0$.
$b$ itself has disappeared, so this equation can't tell us its value. $b$ is computed afterwards from a support vector. What we learn is that the multipliers of the two classes have the same total.`),
  ],
  "l7/soft-margin": [
    num("calc", r`Slack of a point with $y_nz(\mathbf x_n) = -0.76$?`, 1.76, r`Slack is what is missing to reach 1: $\xi = \max(0,\ 1 - y\,z)$.
> $1 - (-0.76) = 1 + 0.76 = 1.76$.
> It is larger than 0, so the max keeps it: $\xi = 1.76$.
A slack above 1 means $y\,z$ is negative: the point is on the wrong side.`),
    mc("formula", "In the soft-margin SVM, what does Σ ξ_n bound?",
      ["the margin", "the number of training errors (each error has ξ > 1)", "‖w‖", "C"], 1,
      r`> A misclassified point has $y\,z < 0$, so its slack $1 - y\,z$ is larger than 1.
> The slack of every other point is at least 0.
> So with 3 mistakes, the sum is already larger than 3.
The sum is therefore always at least as large as the number of training errors. Keeping it small keeps the errors few.`),
    mc("formula", "The soft-margin SVM objective equals…",
      ["BCE + L2", "C · Σ hinge loss + ½‖w‖²", "MSE + L1", "−margin"], 1, r`> For a fixed boundary, the smallest allowed slack of a point is $\max(0,\ 1 - y_nz)$. This is called the hinge loss.
> Put it in place of $\xi_n$ in "$C\sum_n\xi_n + \frac12\|\mathbf w\|^2$": $C\cdot\text{(sum of hinge losses)} + \frac12\|\mathbf w\|^2$.
So the soft-margin SVM is a loss plus an L2 penalty, the same recipe as regularized logistic regression.`),
    num("calc", r`Logistic loss $\ln(1 + e^{-yz})$ at $yz = 0$? (3 decimals)`, 0.693, r`> $e^{-0} = 1$, so the loss is $\ln(1 + 1) = \ln2 \approx 0.693$.
At the same place, exactly on the boundary, the hinge loss is $\max(0,\ 1 - 0) = 1$.`),
    mc("formula", "Which statement compares the two models correctly?",
      ["both output probabilities", "SVM: hinge loss, set by the support vectors; logistic regression: logistic loss, set by all points", "they always give the same boundary", "logistic regression needs ±1 labels"], 1,
      r`Both models add up a loss over all points and penalize large weights. What differs is the loss for points that are far on the correct side.
> SVM: the hinge loss is exactly 0 there, so these points have no influence. Only the support vectors count.
> Logistic regression: the loss is small but never 0, so every point has some influence.
Only logistic regression gives probabilities.`),
  ],
  // ---------------------------------------------------------------- Lecture 8
  "l8/lifting": [
    mc("formula", "What does Cover's theorem say?",
      ["every problem is linearly separable", "mapped non-linearly to a higher dimension, a problem is more likely to be linearly separable", "kernels must be PSD", "the dual is cheaper"], 1,
      r`Lifting means: compute new features from the old ones, such as squares and products.
> In more dimensions there is more room, so it is more likely that a flat boundary can separate the classes.
> The theorem says "more likely", not "always".`),
    mc("formula", "1-D data: +1 for |x| > 2, −1 otherwise. Which lift makes it linearly separable?",
      ["φ(x) = 2x", "φ(x) = (x, x²)", "φ(x) = x + 1", "φ(x) = −x"], 1, r`> On the number line, the $+1$ points are on both outer sides and the $-1$ points in the middle. One cut can't separate them.
> Add $x^2$ as a second coordinate: points with $|x| > 2$ have $x^2 > 4$, and the others have $x^2 < 4$.
> In the $(x, x^2)$ plane, the horizontal line at height 4 separates the classes.
The other lifts are straight lines in $x$. They only stretch or shift the points.`),
    mc("formula", "A QP with M unknowns costs about…", ["O(M)", "O(M²)", "O(M³)", "O(log M)"], 2, r`The cost of solving a quadratic program (QP) grows with the cube of the number of unknowns: twice as many unknowns cost $2^3 = 8$ times as much. With a million features this becomes impossible in practice. That is the reason for the dual problem.`),
  ],
  "l8/dual": [
    mc("formula", "How many unknowns does the SVM dual have?",
      ["M + 1", "N, one a_n per training point", "D", "N × N"], 1, r`Lagrange's method gives one multiplier to each constraint. The SVM has one constraint per training point, so there are $N$ unknowns $a_1, \dots, a_N$. The number of features doesn't matter.`),
    mc("formula", "After substituting w* back, where do the features φ(x) appear in the dual?",
      ["nowhere", "only through dot products φ(x_n)⊤φ(x_n′)", "in the constraints", "in b"], 1, r`> The formula $\mathbf w = \sum_na_ny_n\boldsymbol\phi(\mathbf x_n)$ is put back into $\frac12\|\mathbf w\|^2 = \frac12\mathbf w^\top\mathbf w$.
> Multiplying out gives terms with $\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_{n'})$, for every pair of points.
> The features never appear alone, only in such dot products.
That makes the kernel trick possible: if there is a shortcut for the dot product, the features themselves are never needed.`),
    mc("formula", "When is the primal preferable?",
      ["M ≫ N", "N ≫ M (many points, few features)", "always", "never"], 1, r`Compare the number of unknowns.
> Primal: one per feature plus the bias, $M + 1$.
> Dual: one per training point, $N$.
With many points and few features, for example $N = 100{,}000$ and $M = 20$, the primal is far smaller.`),
    mc("formula", "Strong duality lets us…",
      ["drop the constraints", "swap the min over (w, b) and the max over a", "ignore b", "use gradient descent"], 1,
      r`The Lagrangian problem is "min over $(\mathbf w, b)$ of the max over $\mathbf a$". The dual is "max over $\mathbf a$ of the min over $(\mathbf w, b)$".
> In general, swapping them can change the result.
> Strong duality says that here it doesn't: both have the same solution. The reason is that the problem is convex with linear constraints.
After the swap we can do the inner minimization by hand, and only $\mathbf a$ is left.`),
  ],
  "l8/kernel-trick": [
    num("calc", r`$k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + 1)^2$ with $\mathbf x = (1, 2)$, $\mathbf x' = (0, -1)$?`, 1,
      r`> Dot product: $1\cdot0 + 2\cdot(-1) = -2$.
> Add 1: $-1$.
> Square: $(-1)^2 = 1$.`),
    num("calc", r`How many features M does $(\mathbf x^\top\mathbf x' + 1)^2$ hide for $\mathbf x\in\mathbb R^{10}$?`, 66,
      r`Count all products of at most two of the 10 inputs.
> The constant 1: $1$.
> Single inputs $x_i$: $10$.
> Squares $x_i^2$: $10$.
> Products of two different inputs: $\frac{10\cdot9}2 = 45$.
> Total: $1 + 10 + 10 + 45 = 66$.
The short formula is $\binom{10+2}2 = \frac{12\cdot11}2 = 66$.`),
    mc("formula", "The Gram matrix K of a valid kernel is always…",
      ["diagonal", "symmetric and positive semi-definite", "invertible", "the identity"], 1, r`The Gram matrix holds the kernel value of every pair of points: $K_{nm} = k(\mathbf x_n, \mathbf x_m)$.
> Symmetric: the order of the two points doesn't matter.
> Positive semi-definite: for any vector $\mathbf v$, $\mathbf v^\top\mathbf K\mathbf v$ is the squared length of the vector $\sum_nv_n\boldsymbol\phi(\mathbf x_n)$. A squared length is never negative.`),
    mc("code", "What shape does kernel(X, X) have for X of shape (200, 2)?", ["(2, 2)", "(200, 200)", "(200, 6)", "(200,)"], 1,
      r`> {{X1 @ X2.T}} is (200, 2) times (2, 200), which gives (200, 200).
> Adding 1 and squaring work entry by entry, so the shape stays.
There is one number for every pair of points. The size of the hidden feature space doesn't appear anywhere.`,
      r`def kernel(X1, X2):
    return (X1 @ X2.T + 1) ** 2`),
  ],
  "l8/predict": [
    mc("formula", "How does a trained kernel SVM compute z(x)?",
      ["w⊤x + b", "Σ over support vectors of a_n y_n k(x_n, x), plus b", "Σ_n k(x_n, x)", "the distance to the nearest training point"], 1,
      r`> $\mathbf w = \sum_na_ny_n\boldsymbol\phi(\mathbf x_n)$, so $\mathbf w^\top\boldsymbol\phi(\mathbf x) = \sum_na_ny_n\,\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x)$.
> Each dot product is a kernel value: $\sum_na_ny_n\,k(\mathbf x_n, \mathbf x)$. Then add $b$.
> Points with $a_n = 0$ drop out, so only the support vectors are needed.`),
    mc("formula", "In the soft-margin dual, the multipliers satisfy…", ["a_n ≥ 0", "0 ≤ a_n ≤ C", "a_n = C", "a_n ≤ 0"], 1,
      r`$a_n$ is the force with which a point pushes the boundary away.
> It can't be negative: $a_n \ge 0$, as for every inequality constraint.
> In the soft-margin SVM a violation costs $C$ per unit. Pushing harder than $C$ isn't worth it, because paying is cheaper. So $a_n \le C$.`),
    mc("formula", "Which training points are used to compute b in a soft-margin SVM?",
      ["all points", "those with 0 < a_n < C, exactly on their margin line", "those with a_n = C", "those with a_n = 0"], 1,
      r`To solve $y_n(\ldots + b) = 1$ for $b$, we need a point for which this equation holds exactly.
> $a_n = 0$: the point is beyond its margin line, and the value is usually larger than 1.
> $a_n = C$: the point needs slack, and the value is usually smaller than 1.
> $0 < a_n < C$: the point is exactly on its margin line. These are the ones to use.`),
    num("calc", r`$z(\mathbf x) = \sum a_ny_nk + b$ with $(a_1y_1, k_1) = (0.5, 0.8)$, $(a_2y_2, k_2) = (-1, 0.3)$, $b = -0.1$?`, 0,
      r`> First term: $0.5\cdot0.8 = 0.4$.
> Second term: $-1\cdot0.3 = -0.3$.
> With the bias: $0.4 - 0.3 - 0.1 = 0$.
A score of 0 means that $\mathbf x$ lies exactly on the boundary.`),
  ],
  "l8/kernels": [
    mc("formula", "Increasing γ of an RBF kernel tends to…",
      ["smooth the boundary", "make the boundary bumpier, raising training accuracy and risking overfitting", "change nothing", "make the kernel linear"], 1,
      r`$k = e^{-\gamma\cdot\text{distance}^2}$, so a larger $\gamma$ makes the value fall off faster with distance.
> Each support vector then influences only its close surroundings.
> The boundary can bend around single points. The training accuracy goes up, but the bends follow noise: overfitting.`),
    num("calc", r`RBF kernel, $\gamma = 1$, two points at distance 1. $k = e^{-1}$ = ? (3 decimals)`, 0.368, r`> Put in the numbers: $e^{-1\cdot1^2} = e^{-1} = \frac1{2.718} \approx 0.368$.
For comparison, at distance 2 it is $e^{-4} \approx 0.018$. The similarity fades quickly, because the distance is squared.`),
    num("calc", "One-vs-one with K = 10 classes: how many SVMs?", 45, r`One SVM for every pair of classes.
> $10\cdot9 = 90$ ordered pairs, but each pair is counted twice.
> $\frac{90}2 = 45$.`),
    mc("code", "Which attribute of a fitted SVC holds a_n y_n of its support vectors?",
      ["coef_", "dual_coef_", "support_", "intercept_"], 1, r`> {{dual_coef_}} holds the products $a_ny_n$, one per support vector. "Dual" because the $a_n$ are the unknowns of the dual problem.
> {{support_}} holds the positions of the support vectors in the training set.
> {{intercept_}} holds the bias $b$.
> {{coef_}} holds $\mathbf w$, and exists only for the linear kernel.`),
  ],
  // ---------------------------------------------------------------- Lecture 9
  "l9/trees": [
    mc("code", "What does hire(3.0, 90) return for the lecture's tree (GPA ≤ 3.25 → 0; else TOEFL ≤ 65 → 0; else 1)?", ["0", "1", "an error", "0.5"], 0,
      r`Follow the questions from the top.
> GPA $\le 3.25$? The GPA is 3.0, so yes. This branch ends in a leaf with the answer 0.
The TOEFL score of 90 is never looked at. A tree only asks the questions on its path.`),
    mc("formula", "What shape are the regions of a decision tree with numerical tests x_d ≤ τ?",
      ["circles", "axis-aligned boxes (cuboids)", "arbitrary polygons", "half-planes with any slope"], 1,
      r`> A test like $x_1 \le 3$ cuts the space with a straight line at a right angle to the $x_1$ axis.
> Each further test makes another such cut, parallel to the axes.
> So what remains is always a box with sides parallel to the axes.`),
    mc("formula", "The true boundary is a slanted line x₁ = x₂. Which model fits it with less effort?",
      ["a decision tree", "a linear model", "both equally", "neither can"], 1,
      r`> A linear model can have a slanted boundary. One line does it.
> A tree can only cut parallel to the axes. To imitate a slanted line it needs many small steps, like a staircase. This costs many splits and never fits exactly.
In the lecture's example the linear model reaches 98% and the tree 88%.`),
  ],
  "l9/gini": [
    num("calc", "Gini impurity of a node with 3 points of class 0 and 1 of class 1?", 0.375, r`Gini impurity is $1$ minus the sum of the squared class shares.
> 4 points in total. Shares: $\frac34$ and $\frac14$.
> Squares: $\frac9{16}$ and $\frac1{16}$. Sum: $\frac{10}{16}$.
> $1 - \frac{10}{16} = \frac6{16} = 0.375$.`),
    num("calc", "Gini impurity of a node with 5 points of each of two classes?", 0.5, r`> Shares: $\frac5{10} = 0.5$ each.
> $1 - (0.5^2 + 0.5^2) = 1 - 0.5 = 0.5$.
An even mix is the worst case for two classes, so 0.5 is the maximum.`),
    num("calc", "A split sends 8 of 12 points left (I_L = 0.375) and 4 right (I_R = 0). Its weighted impurity?", 0.25, r`Average the impurities of the two children, weighted by how many points each has.
> Left: $\frac8{12}\cdot0.375 = 0.25$.
> Right: $\frac4{12}\cdot0 = 0$.
> Sum: $0.25$.`),
    num("calc", "Gini of a node with three classes in equal shares?", 0.6667, r`> Each share is $\frac13$, and its square is $\frac19$.
> Sum of the squares: $\frac39 = \frac13$.
> $1 - \frac13 = \frac23 \approx 0.667$.`),
  ],
  "l9/growing": [
    num("calc", "Distinct GPA values 2.5, 3.0, 3.5, 4.0; the best candidate is x₁ ≤ 3.0. What is the final threshold?", 3.25, r`The candidate $x_1 \le 3.0$ decides which points go left. The stored threshold is the middle between the last value on the left and the first one on the right.
> Last on the left: 3.0. First on the right: 3.5.
> $\dfrac{3.0 + 3.5}2 = 3.25$.`),
    num("calc", "A feature has values 1, 1, 2, 5, 5, 7. How many candidate thresholds must be tried?", 3, r`> The distinct values are 1, 2, 5, 7. Repeated values give the same split, so they count once.
> $x \le 1$, $x \le 2$ and $x \le 5$ are useful.
> $x \le 7$ would send every point left, so it isn't a split.
> That leaves 3.`),
    mc("formula", "Which setting regularizes a decision tree?", ["a larger max_depth", "max_depth or min_samples_split limits", "growing until every leaf is pure", "more features per split"], 1,
      r`Regularizing means keeping the model simple enough not to memorize.
> A fully grown tree keeps splitting until every leaf is pure. It then fits every training point, including the noise.
> A small {{max_depth}} allows only a few questions in a row. {{min_samples_split}} forbids splitting small groups.
Both stop the tree early, so its leaves describe groups and not single points.`),
    mc("formula", "A leaf is impure (3 points of class 0, 1 of class 1) because the depth limit was reached. What does it predict?", ["0", "1", "0.25", "nothing"], 0, r`A classification leaf predicts the class that most of its training points have. Here that is 3 against 1, so it predicts class 0. ($0.25$ is the share of class 1, not a class.)`),
  ],
  "l9/regression-trees": [
    num("calc", "A regression leaf holds labels 30, 100, 100, 50. What does it predict?", 70, r`A regression leaf predicts the mean of its labels.
> $30 + 100 + 100 + 50 = 280$.
> $\frac{280}4 = 70$.`),
    num("calc", "MSE impurity of a node with labels 0 and 10?", 25, r`> Mean: $\frac{0 + 10}2 = 5$.
> Squared distances: $(0 - 5)^2 = 25$ and $(10 - 5)^2 = 25$.
> Average: $25$.`),
    mc("formula", "In a regression tree, the impurity of a node is…", ["its Gini impurity", "the MSE of its labels around their mean", "its number of points", "its largest label"], 1,
      r`Impurity should say how badly one prediction fits all points in the node.
> A regression leaf predicts the mean of its labels.
> So we measure the average squared distance between the labels and this mean, the MSE.
Gini impurity counts classes, and there are none here.`),
    mc("formula", "max_depth=1 regression tree; one label in the left leaf is raised, the split stays. Where do predictions change?",
      ["only at that point", "everywhere in the left leaf's region", "everywhere", "nowhere"], 1, r`> A tree with one split has two leaves, and each one predicts a single number for its whole region: the mean.
> Raising one label on the left raises the left mean.
> Every input in the left region gets that mean, so all of these predictions change. The right leaf isn't affected.`),
  ],
  "l9/random-forests": [
    mc("formula", "What is a bootstrap sample of N training rows?", ["N rows drawn without replacement", "N rows drawn with replacement: some repeat, some are left out", "N/2 random rows", "the N rows sorted"], 1,
      r`"With replacement" means: after drawing a row, it goes back and can be drawn again.
> We draw $N$ times, so the sample is as large as the original data.
> Some rows are drawn twice or more, so others are not drawn at all (about 37% of them).`),
    mc("formula", "What does a random forest change compared with bagging plain trees?",
      ["it uses stumps", "each split searches only a random subset of the features", "it trains trees sequentially", "it weights the samples"], 1,
      r`> Bagging trains each tree on its own bootstrap sample. But if one feature is very strong, every tree uses it for the first split, and the trees look alike.
> A random forest also lets each split look at only a few randomly chosen features. Sometimes the strong one isn't among them.
> The trees become more different, so their mistakes are more different too, and the vote can correct them.`),
    mc("formula", "Do random forests need feature normalization?", ["yes, always", "no: a split thresholds one feature, and scaling it just moves the threshold", "only for classification", "only with bootstrap"], 1,
      r`> A split asks "is this feature below a threshold?". Measured in grams instead of kilograms, the threshold is 1000 times as large, and the same points go left.
> Features are never added up or compared with each other.
Models that use distances or weighted sums (RBF SVMs, neural networks) do need normalization.`),
    mc("formula", "Three copies of the same tree vote by majority. Compared with one tree, the accuracy is…", ["higher", "the same", "lower", "random"], 1,
      r`Three identical trees always give three identical votes. The majority is then just the answer of that one tree, so the accuracy is the same. Voting only helps when the members make different mistakes.`),
  ],
  "l9/adaboost": [
    num("calc", "A weak learner has weighted error ε = 0.25. Its say α = ln((1−ε)/ε)? (3 decimals)", 1.099, r`> $\dfrac{1 - \epsilon}\epsilon = \dfrac{0.75}{0.25} = 3$.
> $\alpha = \ln3 \approx 1.099$.
The smaller the error, the larger the say.`),
    num("calc", "ε = 0.25: by what factor are the mistakes' weights multiplied (before normalizing)?", 3, r`> The mistakes are multiplied by $e^\alpha$, with $\alpha = \ln\dfrac{1 - \epsilon}\epsilon$.
> $e$ and $\ln$ undo each other, so the factor is $\dfrac{1 - \epsilon}\epsilon = \dfrac{0.75}{0.25} = 3$.
So each misclassified point counts three times as much for the next model.`),
    num("calc", "Weights (1/4, 1/4, 3/4, 1/4) before normalizing. The third weight after normalizing?", 0.5, r`Normalizing means dividing by the sum, so that all weights add up to 1 again.
> Sum: $\frac14 + \frac14 + \frac34 + \frac14 = \frac64 = \frac32$.
> Third weight: $\frac34 : \frac32 = \frac34\cdot\frac23 = \frac12$.`),
    mc("formula", "ε = 0.5 for a weak learner. Its say α is…", ["1", "0", "∞", "−1"], 1, r`> $\alpha = \ln\dfrac{0.5}{0.5} = \ln1 = 0$.
A model that is wrong half of the time is a coin flip. It gets no say in the final vote.`),
    mc("formula", "How does AdaBoost predict?", ["majority vote with equal weights", "the sign of the α-weighted sum of the weak learners' ±1 votes", "the last learner's prediction", "the average of probabilities"], 1,
      r`> Every weak learner votes $+1$ or $-1$.
> Each vote is multiplied by the say $\alpha$ of that learner, so better learners count more.
> Add everything up. If the sum is positive, the answer is $+1$, otherwise $-1$.`),
  ],
  // ---------------------------------------------------------------- Lecture 10
  "l10/clustering": [
    num("calc", "Manhattan distance between (0, 0) and (3, 4)?", 7, r`Manhattan distance: add up how far apart the points are in each coordinate, like walking along city blocks.
> $|3 - 0| + |4 - 0| = 3 + 4 = 7$.
The straight-line (Euclidean) distance would be $\sqrt{9 + 16} = 5$.`),
    num("calc", "Squared Euclidean distance between (1, 2) and (4, 6)?", 25, r`> Differences: $4 - 1 = 3$ and $6 - 2 = 4$.
> Squares, added: $9 + 16 = 25$.
"Squared" means that we don't take the square root at the end. (With it, the distance is 5.)`),
    mc("formula", "What does one K-means iteration do?", ["moves each point toward the nearest centroid", "assigns each point to its nearest centroid, then moves each centroid to the mean of its points", "splits the largest cluster in two", "adds one centroid"], 1,
      r`> Step 1, assign: each point joins the nearest centroid.
> Step 2, update: each centroid moves to the mean of the points that joined it.
The data points never move. Only the centroids do.`),
    mc("reason", "Can K-means' update step (moving each centroid to its cluster's mean) increase J?", ["yes, often", "no: for fixed assignments the mean minimizes the cluster's sum of squared distances", "only on the first iteration", "only if K > N"], 1,
      r`$J$ adds up the squared distances of all points to their centroid.
> With the assignments fixed, each cluster can be treated on its own.
> The point with the smallest sum of squared distances to a group of points is their mean.
> So moving the centroid there makes $J$ smaller, or leaves it the same if the centroid was already at the mean.`),
  ],
  "l10/kmeans-derivation": [
    num("calc", "Points 0, 2, 4, 10 with K = 2, start centroids 0 and 10. After the first assignment and the first update, what is J?", 8,
      r`> Assign: 0 and 2 are nearer to 0. The point 4 is 4 away from 0 and 6 away from 10, so it also joins 0. The point 10 joins 10.
> Update: $\mu_1 = \frac{0 + 2 + 4}3 = 2$ and $\mu_2 = 10$.
> $J$: the squared distances to the new centroids are $(0-2)^2 = 4$, $(2-2)^2 = 0$, $(4-2)^2 = 4$, $(10-10)^2 = 0$. Sum: $8$.
Before the update $J$ was $0 + 4 + 16 + 0 = 20$, so it went down.`),
    num("calc", "How many possible assignments r are there for N = 10 points and K = 2 clusters?", 1024, r`> Each point has 2 choices, and the points choose independently, so the choices multiply.
> $2\cdot2\cdots2$ (ten times) $= 2^{10} = 1024$.
With 100 points it would already be about $10^{30}$. That is why K-means doesn't try them all.`),
    mc("formula", "With the assignments r fixed, which centroid μ_k minimizes J?", ["the point of cluster k closest to the origin", "the median of cluster k", "the mean of the points in cluster k", "the point of cluster k farthest from the others"], 2,
      r`Set the derivative of $J$ with respect to the centroid $\mu$ of one cluster to 0.
> The part of $J$ for this cluster is $\sum(x_n - \mu)^2$, over its points.
> Derivative: $-2\sum(x_n - \mu) = 0$, so $\sum x_n = (\text{number of points})\cdot\mu$.
> Solve for $\mu$: the sum divided by the number of points, which is the mean.`),
    mc("reason", "Why can't K-means minimize J by gradient descent over r and μ together?", ["J has no minimum", "the r_{n,k} are discrete (0 or 1), so J has no gradient with respect to them", "μ is discrete", "gradient descent needs labels"], 1,
      r`> A gradient says what happens if you change a variable a tiny bit.
> $r_{n,k}$ is either 0 or 1: point $n$ belongs to cluster $k$ or it doesn't. There is no "tiny bit more".
So K-means takes turns instead. It chooses the best $r$ directly (the nearest centroid), and then the best $\mu$ with a formula (the mean).`),
  ],
  "l10/kmeans-practice": [
    mc("formula", "What does scikit-learn's n_init control in KMeans?", ["the number of clusters", "how many times K-means is run from different starts, keeping the lowest J", "the number of iterations per run", "the learning rate"], 1,
      r`> K-means can get stuck in a solution that isn't the best one. Which one it reaches depends on the starting centroids.
> {{n_init=10}} runs it 10 times with different starts and returns the run with the lowest $J$.
The number of iterations inside one run is a different setting, {{max_iter}}.`),
    mc("calc", "Final J for K = 1…5: 1000, 300, 120, 110, 105. Which K does the elbow method suggest?", ["1", "2", "3", "4", "5"], 2,
      r`Look at how much $J$ falls with each additional cluster.
> 1 → 2: down by 700. 2 → 3: down by 180.
> 3 → 4: down by only 10. 4 → 5: down by 5.
> After $K = 3$ another cluster hardly helps. That is the "elbow" of the curve.
The lowest $J$ itself is no guide, because it always falls as $K$ grows.`),
    mc("reason", "The data is a small blob inside a ring. What does K-means with K = 2 do?", ["finds the blob and the ring", "cuts the data with one straight border, mixing ring and blob", "fails to converge", "puts all points in one cluster"], 1,
      r`> Every point joins the nearer of two centroids. The border between "nearer to A" and "nearer to B" is a straight line, halfway between them.
> A ring around a blob can't be separated by a straight line.
So K-means cuts through both. It can only find groups that are round and separated.`),
  ],
  "l10/density": [
    mc("reason", "A density p(x) takes the value 3 at some x. Is that possible?", ["no, probabilities are at most 1", "yes, if the density is narrow enough that its total area is still 1", "only for discrete variables", "only if x is negative"], 1,
      r`A density is not a probability. The probability of an interval is the area under the curve.
> Example: a density that is 3 everywhere between 0 and $\frac13$, and 0 elsewhere.
> Its area is $3\cdot\frac13 = 1$, so it is a valid density, although its height is 3.
Only the total area is limited to 1, not the height.`),
    num("calc", "Two classes. p(x | A) = 0.2, p(x | B) = 0.6, priors P(A) = 0.75, P(B) = 0.25. What is the posterior P(A | x)?", 0.5,
      r`Bayes' rule: (density × prior) of class A, divided by the same for all classes together.
> Class A: $0.2\cdot0.75 = 0.15$.
> Class B: $0.6\cdot0.25 = 0.15$.
> $\dfrac{0.15}{0.15 + 0.15} = 0.5$.
The measurement fits B three times better, but A is three times as common. The two effects cancel.`),
    num("calc", "A histogram with 10 bins per feature and D = 5 features has how many cells?", 100000, r`> Every feature can fall into one of 10 bins, and the choices multiply: $10\cdot10\cdot10\cdot10\cdot10 = 10^5 = 100{,}000$.
With a few thousand samples, almost all cells stay empty. Each extra feature makes this ten times worse.`),
    num("calc", "Three i.i.d. samples have densities 0.5, 0.2 and 0.4 under θ. Their likelihood p(X | θ)?", 0.04, r`"i.i.d." means that the samples are independent and come from the same distribution. For independent events, the probabilities (here densities) multiply.
> $0.5\cdot0.2\cdot0.4 = 0.04$.`, undefined, 0.0005),
  ],
  "l10/gaussian": [
    num("calc", "About what fraction of a Gaussian's probability lies within μ ± σ? (2 decimals)", 0.68, r`This is a number worth remembering: about 68% of the values lie within one standard deviation of the mean, and about 95% within two. It is the same for every Gaussian, whatever its $\mu$ and $\sigma$.`, undefined, 0.01),
    mc("formula", "A 2-D Gaussian has a diagonal covariance matrix. Its contours are…", ["circles always", "ellipses aligned with the axes", "tilted ellipses", "straight lines"], 1,
      r`> "Diagonal" means that the entries off the diagonal are 0: the two features have no covariance, so they don't rise and fall together.
> Then the ellipse has no reason to tilt. Its axes are parallel to the coordinate axes.
> Its width in each direction depends on the variance of that feature. Only if the two are equal is it a circle.`),
    mc("formula", "Σ = [[1, 0.8], [0.8, 1]]. The density's ellipses are tilted…", ["along x₁ only", "from bottom-left to top-right", "from top-left to bottom-right", "not at all"], 1,
      r`The entry off the diagonal is $+0.8$, a positive covariance.
> This means: when $x_1$ is above its mean, $x_2$ tends to be above its mean too.
> So most points lie towards the top-right or the bottom-left, and the ellipse points in that direction.
A negative value would tilt it the other way.`),
    mc("reason", "Why is the Gaussian a good model for a sum of many small independent effects?", ["it is the only density with a closed form", "the central limit theorem: such sums are approximately Gaussian", "it has bounded support", "it has no parameters"], 1,
      r`Many measurements are the sum of a lot of small random influences. The central limit theorem says that such a sum is approximately Gaussian, whatever the single influences look like. That is why measurement errors, for example, often follow a bell curve.`),
  ],
  "l10/gaussian-mle": [
    num("calc", "Maximum likelihood fits a Gaussian to 2, 4 and 9. What is σ̂²? (3 decimals)", 8.667, r`> Mean: $\frac{2 + 4 + 9}3 = \frac{15}3 = 5$.
> Squared distances to the mean: $(-3)^2 = 9$, $(-1)^2 = 1$, $4^2 = 16$. Sum: $26$.
> Maximum likelihood divides by $N = 3$: $\frac{26}3 \approx 8.667$.`),
    num("calc", "What does torch.var(torch.tensor([1.0, 3.0])).item() print?", 2, r`> Mean: $2$. Squared distances: $1$ and $1$, with the sum $2$.
> {{torch.var}} divides by $N - 1 = 1$: $\frac21 = 2$.
{{np.var}} divides by $N = 2$ and would give 1. It is worth remembering that the two libraries differ.`),
    mc("reason", "Why do we minimize the negative log-likelihood instead of maximizing the likelihood directly?", ["the log changes the maximizer", "the product of many small densities underflows to 0, while the sum of logs is stable; the log keeps the same maximizer", "the likelihood is not differentiable", "the log makes J convex for every model"], 1,
      r`> The likelihood is a product of many small numbers. With 1000 samples it becomes so small that the computer rounds it to 0.
> The log turns the product into a sum, $\ln(a\cdot b) = \ln a + \ln b$, and a sum of ordinary numbers causes no trouble.
> The log always increases. So the parameters with the largest likelihood also have the largest log-likelihood.
The minus sign only turns "maximize" into "minimize", as for every other loss.`),
    num("calc", "100 i.i.d. samples each have density 0.1. Their log-likelihood? (1 decimal)", -230.3, r`> The log-likelihood is the sum of the logs: 100 times $\ln0.1$.
> $\ln0.1 = -\ln10 \approx -2.3026$.
> $100\cdot(-2.3026) = -230.3$ (rounded).`, undefined, 0.05),
  ],
  "l10/bias-variance": [
    num("calc", "N = 4 samples from a Gaussian with σ² = 8. On average, what is the maximum-likelihood variance estimate?", 6, r`On average, the maximum-likelihood variance comes out too small, by the factor $\dfrac{N - 1}N$.
> $\frac{4 - 1}4 = \frac34$.
> $\frac34\cdot8 = 6$.
The reason: distances are measured to the sample mean, which always lies in the middle of those same samples.`),
    num("calc", "The sample mean of N = 36 samples with variance σ² = 9. The variance of this estimator?", 0.25, r`The mean of $N$ independent samples varies less than one sample: its variance is $\dfrac{\sigma^2}N$.
> $\frac9{36} = 0.25$.
So the standard deviation is $0.5$, compared with $3$ for a single sample.`),
    num("calc", "An estimator has bias 1 and variance 3. Its mean squared error?", 4, r`The mean squared error of an estimator splits into two parts: bias² + variance.
> $1^2 + 3 = 4$.
Don't forget to square the bias. Here it makes no difference, because $1^2 = 1$.`),
    mc("reason", "With N = 1 sample, the maximum-likelihood variance estimate is…", ["the true variance", "always 0", "infinite", "undefined"], 1,
      r`> With one sample the mean is that sample: $\hat\mu = x_1$.
> The distance from the sample to the mean is then 0, so the variance is 0, whatever the true variance is.
It also fits the formula: the factor $\frac{N - 1}N$ is $0$ for $N = 1$.`),
  ],
  // ---------------------------------------------------------------- Lecture 11
  "l11/gmm": [
    num("calc", "A GMM has K = 3 components with π₁ = 0.5 and π₂ = 0.2. What is π₃?", 0.3, r`The weights say which share of the data each component makes, so together they are 1.
> $1 - 0.5 - 0.2 = 0.3$.`, undefined, 0.0005),
    num("calc", "How many free parameters does a GMM with K = 2 components in D = 3 dimensions have?", 19, r`> Weights: 2 numbers that sum to 1, so only $1$ is free.
> Means: 3 coordinates for each of 2 components: $6$.
> Covariances: a symmetric $3\times3$ matrix has 3 entries on the diagonal and 3 different ones above it, so 6. Two components: $12$.
> Total: $1 + 6 + 12 = 19$.`),
    num("calc", "π = (0.25, 0.75). At some x the two Gaussians have densities 0.4 and 0.2. What is p(x)?", 0.25, r`The density of a mixture is the weighted sum of the densities of its components.
> $0.25\cdot0.4 = 0.1$.
> $0.75\cdot0.2 = 0.15$.
> Sum: $0.25$.`, undefined, 0.0005),
    mc("reason", "Why does maximum likelihood for a GMM have no closed-form solution?", ["the covariances are not invertible", "the log-likelihood has a sum inside the log, so the log no longer cancels the exponentials", "the assignments are discrete", "the samples are not i.i.d."], 1,
      r`> For a single Gaussian, the log-likelihood contains $\ln(e^{\ldots})$. The log and the exponential cancel, and simple squares are left. Those can be solved with a formula.
> For a mixture it contains $\ln(\pi_1e^{\ldots} + \pi_2e^{\ldots})$. The log of a sum can't be split up, so nothing cancels.
> The resulting equations have every unknown on both sides. So we improve step by step instead, with EM.`),
  ],
  "l11/em": [
    num("calc", "π = (0.25, 0.75). At xₙ the Gaussians have densities 0.6 and 0.2. What is the responsibility of component 1?", 0.5, r`The responsibility is the share of component 1 in the total density at this point.
> Component 1: $0.25\cdot0.6 = 0.15$.
> Component 2: $0.75\cdot0.2 = 0.15$.
> Share: $\dfrac{0.15}{0.15 + 0.15} = 0.5$.`, undefined, 0.0005),
    num("calc", "Component 1's responsibilities for the points 0, 2, 4, 10 are 1, 0.5, 0.5, 0. What is its new mean after the M step?", 1.5, r`The new mean is a weighted average of the points, with the responsibilities as weights.
> Sum of the weights: $N_1 = 1 + 0.5 + 0.5 + 0 = 2$.
> Weighted sum of the points: $1\cdot0 + 0.5\cdot2 + 0.5\cdot4 + 0\cdot10 = 3$.
> Mean: $\frac32 = 1.5$.
Divide by the sum of the weights (2), not by the number of points (4).`),
    num("calc", "Same responsibilities (1, 0.5, 0.5, 0) over N = 4 points. What is the new mixing coefficient π₁?", 0.5, r`> $N_1 = 1 + 0.5 + 0.5 + 0 = 2$: this component is responsible for "2 points' worth" of the data.
> As a share of all 4 points: $\frac24 = 0.5$.`),
    mc("formula", "What does the E step compute?", ["new means and covariances", "for each point, the posterior probability of each component", "the gradient of the log-likelihood", "the nearest centroid of each point"], 1,
      r`The E step answers, for each point: how likely is it that each component produced it?
> It uses the current means, covariances and weights, and Bayes' rule: weight × density, divided by the sum over all components.
> The results are the responsibilities.
The new means and covariances come after that, in the M step. Choosing only the nearest centroid is what K-means does.`),
    mc("reason", "Which is true of EM for a GMM?", ["it needs a small learning rate", "it always finds the global optimum", "no iteration decreases the likelihood, but the result depends on the start", "the mixing coefficients must be renormalized by hand"], 2,
      r`> Both steps are formulas, so there is no learning rate.
> Every iteration raises the likelihood or leaves it the same.
> But it only climbs the hill it starts on. Another start can end on a higher one, so we run EM several times.
The weights sum to 1 on their own, because $\pi_k = \frac{N_k}N$ and the $N_k$ add up to $N$.`),
  ],
  "l11/gmm-practice": [
    mc("formula", "When does EM for a GMM turn into K-means?", ["when K = 1", "when all covariances are fixed to σ²I and σ² → 0", "when all weights are equal", "when the covariances are full matrices"], 1,
      r`Let all components be round and equally wide, and make them very narrow ($\sigma^2 \to 0$).
> The density then falls off so fast that the nearest mean is infinitely more likely than any other.
> Its responsibility becomes 1, and the others become 0: every point belongs to its nearest mean.
> The M step then computes plain means of these points. This is K-means.`),
    mc("reason", "Two long, thin groups cross like an X. Which method can recover them?", ["K-means with K = 2", "a GMM with K = 2", "both", "neither"], 1,
      r`> A GMM learns a covariance matrix for each component, so a component can be long, thin and tilted. Two such components fit the two arms of the X.
> K-means only uses the distance to a centroid. Both arms have their centre in the same place, the middle of the X, so the centroids can't tell them apart. It cuts the X in two with a straight line.`),
    mc("code", "score_samples returns ln p(x | y_k). Which quantity do you maximize over the classes?", ["ll", "ll + prior", "ll * prior", "ll + np.log(prior)"], 3, r`> We want the class with the largest $p(\mathbf x\mid y_k)\cdot P(y_k)$.
> The log keeps the order, and turns the product into a sum: $\ln p(\mathbf x\mid y_k) + \ln P(y_k)$.
> The first part is {{ll}}, so the second one must also be a log: {{np.log(prior)}}.`),
    mc("reason", "During EM one component's variance shrinks towards 0 on a single data point, and the log-likelihood keeps rising. What is this?", ["a better fit", "a singularity: the likelihood is unbounded, and the fit is useless", "underfitting", "a sign that K is too small"], 1,
      r`> The peak of a Gaussian has a height proportional to $\frac1\sigma$. If $\sigma$ goes to 0, the height goes to infinity.
> A component sitting on one single point can use this. That point gets an enormous density, while the other component covers the rest.
> So the likelihood grows without limit, but the model has learned nothing.
The remedy is a minimum size for the variance, or a prior.`),
  ],
  "l11/bayesian": [
    num("calc", "Data 4 and 8 from a Gaussian with known variance σ²; the prior on the mean is N(0, σ²), the same variance. What is the posterior mean?", 4, r`The prior has the same variance as one data point. So it counts exactly like one extra data point, at its mean 0.
> Average of the prior's "point" and the data: $\dfrac{0 + 4 + 8}3 = 4$.
Without the prior, the estimate would be $\frac{4 + 8}2 = 6$. The prior pulls it towards 0.`),
    num("calc", "A Gaussian prior N(θ | 0, σ₀² I) with σ₀² = 0.5 acts like an L2 penalty (λ/2)‖θ‖² with which λ?", 2, r`Compare the two expressions in front of $\|\theta\|^2$.
> The negative log of the prior contains $\dfrac1{2\sigma_0^2}\|\theta\|^2$.
> The penalty is $\dfrac\lambda2\|\theta\|^2$.
> They are equal for $\lambda = \dfrac1{\sigma_0^2} = \dfrac1{0.5} = 2$.`),
    num("calc", "The data has known variance 9, and the posterior of the mean has variance 1. What is the variance of the Bayesian prediction for a new x?", 10, r`Two things are uncertain, and they are independent, so their variances add.
> The noise of a new sample around the mean: $9$.
> Our uncertainty about where the mean is: $1$.
> Together: $10$.
Using only the estimated mean would give 9, which is too confident.`),
    mc("reason", "What happens to the posterior as N grows?", ["it moves back to the prior", "it usually narrows around the maximum-likelihood estimate", "it becomes uniform", "it stays the same"], 1, r`The posterior combines the prior with the likelihood.
> The prior stays the same, while every new sample adds another factor to the likelihood.
> With many samples the likelihood dominates. The posterior moves to the maximum-likelihood estimate, and gets narrower because we are more certain.
In short: with enough data, it hardly matters what you believed before.`),
    mc("formula", "What does the MAP estimate minimize?", ["J(θ)", "J(θ) − ln p(θ)", "J(θ) + p(θ)", "−ln p(X)"], 1, r`MAP looks for the $\theta$ with the largest posterior, which is proportional to likelihood × prior.
> Take the negative log of the product: $-\ln(\text{likelihood}) - \ln(\text{prior})$.
> The first part is the usual loss $J(\theta)$. The second is $-\ln p(\theta)$.
So MAP is the usual training plus a penalty for parameters that the prior considers unlikely.`),
  ],
  "l11/parzen": [
    num("calc", "Box-window estimate with N = 4 points 0, 1, 5, 6 and h = 2. What is p̂(0.5)?", 0.25, r`> The window has width 2 and is centred at 0.5, so it reaches from $-0.5$ to $1.5$.
> Samples inside: 0 and 1. That is 2 of the 4.
> Density = fraction inside ÷ width: $\dfrac{2/4}2 = 0.25$.`, undefined, 0.0005),
    num("calc", "A KDE on 4 samples gets a fifth sample far away from the others. By what factor do the old bumps shrink?", 0.8, r`Each sample contributes one bump with weight $\frac1N$.
> Before: $\frac14$. After: $\frac15$.
> Factor: $\frac15 : \frac14 = \frac45 = 0.8$.
They must shrink, because the total area has to stay 1 and the new bump needs its share.`, undefined, 0.0005),
    mc("reason", "You choose h by maximizing the TRAINING log-likelihood. What do you get?", ["the best h", "h as small as possible: one spike per training point", "h as large as possible", "always h = 1"], 1,
      r`> Each training point sits exactly on top of its own bump.
> Making $h$ smaller makes the bumps narrower and higher, so every training point gets a higher density. This never stops.
> So the training score always prefers the smallest $h$, although the estimate is then useless between the points.
Use held-out data: there, a very small $h$ scores badly.`),
    mc("reason", "Which is a disadvantage of Parzen windows compared with a GMM?", ["they assume a family of densities", "evaluating p̂(x) needs all N training points", "they need EM", "they can only model one bump"], 1,
      r`> A Parzen estimate has one bump per training point. To compute the density at one new $x$, all $N$ bumps must be added up, so all the data has to be stored.
> A GMM is finished after training. It keeps only a few means, covariances and weights.
Parzen windows have an advantage too: they don't assume a shape in advance.`),
  ],
  "l11/final": [
    mc("reason", "What does the no-free-lunch theorem say?", ["every algorithm works equally well on your data set", "averaged over all possible data-generating processes, all classifiers have the same error rate on unseen points", "deep networks are always best", "more data never helps"], 1,
      r`> Average over all imaginable problems, and every classifier is equally good on points it hasn't seen. For each problem where one wins, there is another where it loses.
> Real problems have structure, so on a given problem one method can be much better than another: the one whose assumptions fit.
So there is no best algorithm for everything. You have to try and compare.`),
  ],
  "practice/trees": [
    mc("reason", "A decision tree has 100% training and 70% test accuracy. Which change most likely helps?",
      ["increase max_depth", "decrease max_depth or raise min_samples_split", "normalize the features", "use more features per split", "remove the test set"], 1,
      r`> 100% on the training data but only 70% on new data: overfitting. The tree has memorized single points.
> To fix it, let it grow less: a smaller {{max_depth}}, or a larger {{min_samples_split}} so that small groups aren't split further.
Normalizing has no effect on trees, and a deeper tree would memorize even more.`),
    mc("reason", "Every feature of the training and test data is multiplied by 1000. What happens to a decision tree's test accuracy?",
      ["it drops", "it rises", "it stays the same: thresholds scale with the features", "the tree can't be trained", "it becomes 50%"], 2,
      r`> A split like $x \le 3$ becomes $1000x \le 3000$. Exactly the same points go left.
> This holds for every split, so the tree makes the same decisions and has the same accuracy.`),
    mc("calc", "AdaBoost: a model has ε = 0.2. After the weight update and normalization, its weighted error on the new weights is…",
      ["0.04", "0.2", "0.5", "0.8", "0.25"], 2,
      r`> Before: the mistakes have weight 0.2 and the correct points 0.8.
> The mistakes are multiplied by $\dfrac{1 - \epsilon}\epsilon = \dfrac{0.8}{0.2} = 4$: $0.2\cdot4 = 0.8$.
> Now both groups have 0.8, and the total is 1.6.
> The share of the mistakes: $\frac{0.8}{1.6} = 0.5$.
It is always 0.5, whatever $\epsilon$ was. The next model can't just repeat the old one.`),
    mc("reason", "AdaBoost with fully grown trees as weak learners performs poorly. Why?",
      ["the trees are too weak", "the first tree has no training errors, so there is nothing left to fix: the ensemble is one tree", "AdaBoost needs stumps by definition", "the learning rate is too high", "trees can't use sample weights"], 1,
      r`Boosting works by correcting mistakes: each new model concentrates on what the previous ones got wrong.
> A fully grown tree makes no mistakes on the training data, so $\epsilon = 0$.
> Nothing is left to concentrate on, and its say $\ln\frac{1 - 0}0$ is infinite. The first tree decides everything.
In the lecture this had 17.4% error, compared with about 2% for trees of depth 6 to 9.`),
    mc("reason", "A random forest's trees are trained with max_features equal to ALL features and no bootstrap. What is the forest?",
      ["a better forest", "R copies of (almost) the same tree: no gain over one tree", "a boosted model", "a linear model", "an SVM"], 1,
      r`A forest works because its trees make different mistakes. Two things make them different: bootstrap samples and random features at each split.
> Without bootstrap, every tree sees the same data.
> With all features available, every split finds the same best choice.
> So all the trees are (almost) equal, and their vote is the answer of one tree.`),
    mc("calc", "Split 1 sends (1 of class 0, 0 of class 1) left and (4, 5) right; Split 2 sends (4, 1) and (1, 4). Which has the lower weighted Gini?",
      ["Split 1, 0", "Split 1, 0.05", "Split 1, 0.44", "Split 2, 0.32", "Split 2, 0.64"], 3,
      r`Weigh the Gini impurity of each child by its share of the 10 points.
> Split 1, left: 1 point, pure, impurity 0.
> Split 1, right: 9 points with shares $\frac49$ and $\frac59$: $1 - \frac{16}{81} - \frac{25}{81} = \frac{40}{81} \approx 0.49$.
> Split 1, total: $0.1\cdot0 + 0.9\cdot0.49 \approx 0.44$.
> Split 2: both children have shares 0.8 and 0.2: $1 - 0.64 - 0.04 = 0.32$. Total: $0.5\cdot0.32 + 0.5\cdot0.32 = 0.32$.
> Split 2 is lower, so it is better.`),
  ],
  // ---------------------------------------------------------------- Labs 6–8
  "labs/hyperparameter-search": [
    num("calc", "A 4 × 4 grid, each trial scored on one validation set. How many training runs?", 16, r`> A 4 × 4 grid has $4\cdot4 = 16$ combinations.
> Each combination is trained once and scored on the validation set: 16 runs.`),
    num("calc", "The same 4 × 4 grid with 5-fold cross-validation and the final refit. How many runs?", 81, r`> 16 combinations, each trained 5 times (once per fold): $16\cdot5 = 80$.
> At the end, the best combination is trained once more on all the data: $80 + 1 = 81$.`),
    mc("code", "What does this print?", ["[0.001 0.01 0.1 1.]", "[0. 0.333 0.667 1.]", "[1. 10. 100. 1000.]", "[-3. -2. -1. 0.]"], 0,
      r`{{np.logspace(a, b, n)}} spaces the exponents evenly, and then computes 10 to the power of each.
> 4 evenly spaced exponents from −3 to 0: $-3, -2, -1, 0$.
> $10^{-3}, 10^{-2}, 10^{-1}, 10^0 = 0.001,\ 0.01,\ 0.1,\ 1$.`,
      r`import numpy as np
print(np.logspace(-3, 0, 4))`),
    mc("code", "What does this print?", ["(1, 0)", "(0, 1)", "2", "(2, 0)"], 0,
      r`> {{np.argmin(A)}} reads the array row by row as one long list: $5, 2, 1, 9$. The smallest value, 1, is at position 2.
> {{np.unravel_index}} turns that position back into row and column. Each row has 2 entries, so position 2 is the start of row 1: (1, 0).
Check: {{A[1, 0]}} is 1. ✓`,
      r`import numpy as np
A = np.array([[5, 2], [1, 9]])
print(np.unravel_index(np.argmin(A), A.shape))`),
    mc("formula", "Why draw learning rates as 10 ** uniform(−3, 0) instead of uniform(0.001, 1)?",
      ["it's faster", "each decade gets the same share of trials; uniform would put 90% above 0.1", "uniform can't produce small numbers", "scikit-learn requires it"], 1,
      r`For a learning rate, what matters is the factor: going from 0.001 to 0.01 changes as much as going from 0.1 to 1.
> Drawn uniformly between 0.001 and 1, about 90% of the values are above 0.1. The small learning rates are hardly ever tried.
> Drawing the exponent uniformly between −3 and 0 gives each range (0.001–0.01, 0.01–0.1, 0.1–1) a third of the trials.`),
  ],
  "labs/vanishing-code": [
    mc("code", "What does this print?", ["tensor([2., 6., 24.])", "tensor([2., 3., 4.])", "tensor(24.)", "tensor([24., 12., 4.])"], 0,
      r`{{cumprod}} is a running product: each entry is the product of everything up to there.
> $2$
> $2\cdot3 = 6$
> $2\cdot3\cdot4 = 24$`, r`print(torch.tensor([2., 3., 4.]).cumprod(0))`),
    mc("formula", "Why does the tutorial's DeepMLP store its hidden layers in a ModuleList and not a Python list?",
      ["ModuleList is faster", "so PyTorch registers them: model.parameters() finds them and the optimizer updates them", "lists can't hold layers", "for batch norm"], 1,
      r`> {{model.parameters()}} collects the weights of all layers that PyTorch knows about. It only finds layers stored directly in the model or in a container like {{ModuleList}}.
> Layers in a plain Python list are not found.
> The optimizer would then never update them. They would stay at their random starting values, with no error message.`),
    mc("formula", "In the 10-layer sigmoid MLP, the first layer's gradient norm is about 10⁷ times smaller than the last's. Which change flattens the norms across layers?",
      ["more epochs", "batch normalization (or skip connections) with ReLU", "a larger learning rate", "more hidden units"], 1,
      r`The gradient loses a factor at each of the 10 layers, so we must bring that factor closer to 1.
> ReLU has slope 1 for active units; the sigmoid has at most 0.25.
> Batch norm keeps the inputs of each activation in a sensible range.
> Skip connections add 1 to the factor.
Trap: a larger learning rate multiplies all gradients by the same number. The first layer would still be far behind the last.`),
    mc("code", "What does lstm.bias_ih_l0[H : 2 * H] select?", ["the input gate biases", "the forget gate biases", "the output gate biases", "the candidate biases"], 1,
      r`PyTorch stacks the biases of the LSTM's four parts into one long vector, H entries for each.
> 0 to H: input gate. H to 2H: forget gate. 2H to 3H: cell candidate. 3H to 4H: output gate.
> {{[H : 2 * H]}} is the second block, the forget gate.`),
  ],
  "labs/gpus": [
    num("calc", "A linear layer of width W = 1000 on N = 100 inputs: how many multiply-adds (in millions)?", 100, r`A linear layer from $W$ inputs to $W$ outputs does one multiply-add for every weight and every example.
> Weights: $1000\cdot1000 = 10^6$.
> For 100 examples: $100\cdot10^6 = 10^8$, which is 100 million.`),
    mc("formula", "A 10-unit layer on a single input runs faster on the CPU than on the GPU. Why?",
      ["the GPU is broken", "a GPU call has a fixed launch overhead larger than this tiny amount of work", "CPUs have more cores", "the GPU can't do small matrices"], 1,
      r`> Every call to the GPU costs a fixed time to get started, however small the job is.
> Ten units need so little work that the CPU is finished before the GPU has begun.
> With large matrices the starting time no longer matters, and the GPU's thousands of small cores win.`),
    mc("formula", "Why does the timing code call the layer once before timing it?",
      ["to check for errors", "warm-up: the first call loads kernels and allocates memory", "to fill the cache with the answer", "to synchronize"], 1,
      r`> The very first call has extra work to do: loading the GPU code and reserving memory.
> Timing it would measure this one-time setup together with the layer.
> So the layer is run once without a clock, and only later calls are timed.`),
  ],
  "labs/rnn-code": [
    mc("code", "lstm = nn.LSTM(4, 8, batch_first=True); out, h = lstm(torch.randn(3, 5, 4)). What is h?",
      ["a tensor (1, 3, 8)", "a tuple (h_T, c_T), each (1, 3, 8)", "a tensor (3, 5, 8)", "a list of 5 states"], 1,
      r`An LSTM carries two things from step to step: the state $\mathbf h$ and the memory $\mathbf c$. So its second output is a pair.
> The input is (3, 5, 4): 3 sequences, 5 steps, 4 features. The hidden size is 8.
> Each part of the pair is (layers, sequences, hidden size) = (1, 3, 8).
Usually one writes {{out, (h, c) = lstm(X)}} to unpack them.`),
    mc("code", "X has shape (N, T, 1). Which pair gives next-step inputs and targets?",
      ["X, X", "X[:, :-1], X[:, 1:]", "X[:, 1:], X[:, :-1]", "X[:, 0], X[:, -1]"], 1, r`At each step the input is the current value and the target is the next one.
> Inputs: everything except the last value, because it has no next value: {{X[:, :-1]}}.
> Targets: everything except the first value, because nothing comes before it: {{X[:, 1:]}}.
Example: the sequence 1, 2, 3, 4 gives the inputs 1, 2, 3 and the targets 2, 3, 4.`),
    num("calc", "SequenceClassifier with GRU(1, 16) and Linear(16, 2): total parameters?", 946,
      r`> A GRU is three RNN-like layers. One, with $D = 1$ and $H = 16$: $16\cdot1 + 16\cdot16 + 2\cdot16 = 16 + 256 + 32 = 304$.
> Three of them: $912$.
> The head {{Linear(16, 2)}}: $16\cdot2 + 2 = 34$.
> Total: $946$.`),
    mc("code", "What does t.expand(-1, 5, -1) do to a tensor t of shape (2, 1, 3)?",
      ["error", "(2, 5, 3): repeats the size-1 dimension 5 times without copying", "(2, 1, 15)", "(10, 1, 3)"], 1,
      r`> $-1$ means "leave this axis as it is": the 2 and the 3 stay.
> The middle axis has size 1 and is repeated 5 times: (2, 5, 3).
> No data is copied; the same values are just read 5 times.
Only axes of size 1 can be expanded.`),
  ],
  "labs/svm-code": [
    mc("code", "What does this print?", ["[[ 2.  1.] [-8. -1.]]", "[[-2. -1.] [ 8.  1.]]", "[[ 2.  1.] [ 8.  1.]]", "[[-2.  1.] [-8.  1.]]"], 0,
      r`> {{y[:, None]}} turns the labels into a column: [[−1], [1]]. So each row of {{X_tilde}} is multiplied by its own label.
> Row 0: $-(-1) = +1$, times $(2, 1)$ gives $(2, 1)$.
> Row 1: $-(+1) = -1$, times $(8, 1)$ gives $(-8, -1)$.`,
      r`import numpy as np
X_tilde = np.array([[2.0, 1.0], [8.0, 1.0]])
y = np.array([-1.0, 1.0])
print(-y[:, None] * X_tilde)`),
    mc("formula", "Why is P[D, D] set to 0 in the hard-margin QP?",
      ["to make P invertible", "so the bias b doesn't enter the objective ½θ⊤Pθ = ½‖w‖²", "for numerical stability", "because D is the number of points"], 1, r`The solver minimizes $\frac12\boldsymbol\theta^\top\mathbf P\boldsymbol\theta$, and $\boldsymbol\theta = (\mathbf w, b)$.
> With the identity matrix this would be $\frac12(\|\mathbf w\|^2 + b^2)$.
> The SVM must only minimize $\frac12\|\mathbf w\|^2$, so the entry for $b$, at the last position, is set to 0.`),
    mc("code", "In LinearSVM.loss, what does torch.clamp(1 - y * z, min=0) compute?",
      ["the slack-free margin", "the hinge loss max(0, 1 − y z) of every point", "the logistic loss", "the 0/1 error"], 1, r`> {{1 - y * z}} is how much each point is missing to reach 1.
> {{clamp(..., min=0)}} replaces negative numbers by 0. That is $\max(0, \cdot)$ for every entry.
> So the result is $\max(0,\ 1 - yz)$, the hinge loss of each point.`),
    mc("formula", "On versicolor vs virginica, decreasing C from 10 to 0.01 changes the number of support vectors from 15 to…",
      ["5", "15", "94", "0"], 2, r`$C$ is the price of a violation. A small $C$ makes violations cheap.
> The SVM then prefers a wide margin, and accepts that many points lie inside it.
> Every point inside the margin is a support vector, so their number rises: from 15 to 94 of the 100 points.`),
  ],
  // ---------------------------------------------------------------- Practice (five options: also in the deep exam mode)
  "practice/midterm-review": [
    mc("calc", "How many parameters does Sequential(Linear(4, 8), Tanh(), Linear(8, 8), Tanh(), Linear(8, 3)) have?",
      ["6", "19", "120", "139", "162"], 3,
      r`A {{Linear(a, b)}} layer has $a\cdot b$ weights and $b$ biases. {{Tanh}} has none.
> {{Linear(4, 8)}}: $32 + 8 = 40$.
> {{Linear(8, 8)}}: $64 + 8 = 72$.
> {{Linear(8, 3)}}: $24 + 3 = 27$.
> Total: $40 + 72 + 27 = 139$.
Trap: 120 counts only the weights.`),
    mc("reason", r`$J = \tfrac12(\theta_1^2 + 4\theta_2^2)$ at $\theta' = (2, 1)$. In which direction does J decrease fastest?`,
      [r`$(-2, -1)$, straight at the minimum`, r`$(-1, -2)$`, r`$(2, 4)$`, r`$(-1, 0)$`, r`$(0, 1)$`], 1,
      r`The loss falls fastest in the direction of $-\nabla J$.
> Derivative with respect to $\theta_1$: $\frac12\cdot2\theta_1 = \theta_1 = 2$.
> Derivative with respect to $\theta_2$: $\frac12\cdot8\theta_2 = 4\theta_2 = 4$.
> $-\nabla J = (-2, -4)$. Only the direction matters, so divide by 2: $(-1, -2)$.
Trap: $(-2, -1)$ points straight at the minimum $(0, 0)$. The steepest way down is usually not the straight way to the minimum, unless the bowl is round.`),
    mc("calc", "The best constant prediction under the MSE for y = (1, 2, 2, 3) is 2. A point y = 12 is added. The new best constant?",
      ["2", "2.5", "4", "12", "7"], 2, r`Under the MSE, the best constant prediction is the mean of the labels.
> Before: $\frac{1 + 2 + 2 + 3}4 = \frac84 = 2$. ✓
> After: $\frac{8 + 12}5 = \frac{20}5 = 4$.
One extreme point moves the mean a lot, because squared errors make large distances very expensive. The median would stay at 2.`),
    mc("reason", "An order-9 polynomial is fitted with an L2 penalty λ = 1000 that does not penalize the bias. The fit is…",
      ["the interpolating wiggly curve", "the horizontal line y = 0", "a nearly horizontal line at the mean of the y's", "a straight line through the first and last points", "undefined"], 2,
      r`> $\lambda = 1000$ makes weights extremely expensive, so they all go to about 0.
> The bias costs nothing, so it is still free. The model becomes $\hat y \approx b$, a horizontal line.
> The best constant under the MSE is the mean of the $y$ values.
Trap: the line would be at $y = 0$ only if the bias were penalized too.`),
    mc("reason", "Training uses dropout. The loop calls model.eval() before the first validation and never model.train(). From epoch 2 on…",
      ["nothing changes", "training runs without dropout (and batch norm stops updating its statistics)", "the gradients are zero", "an error is raised", "the learning rate drops"], 1,
      r`{{model.eval()}} is a switch, not a one-time action. It stays on until someone calls {{model.train()}}.
> Epoch 1 trains in training mode. Then comes the first validation, with {{eval()}}.
> From epoch 2 on the model is still in evaluation mode while it trains. Dropout is off, and batch norm uses its stored averages instead of updating them.
> There is no error message; the gradients are still computed.
So call {{model.train()}} at the start of every epoch.`),
    mc("calc", r`Momentum $v \leftarrow 0.9v - 0.1g$, constant $g = 1$, $v_0 = 0$. What is $v_2$?`,
      ["−0.1", "−0.19", "−0.2", "−0.271", "−1"], 1, r`> $v_1 = 0.9\cdot0 - 0.1\cdot1 = -0.1$.
> $v_2 = 0.9\cdot(-0.1) - 0.1\cdot1 = -0.09 - 0.1 = -0.19$.
If the gradient stays the same, the velocity keeps growing towards a limit. There $v = 0.9v - 0.1$, so $0.1v = -0.1$ and $v = -1$. That is ten times the first step.`),
    mc("code", "What does this print?", ["(3,)", "(3, 1)", "(1, 3)", "(3, 3)", "an error"], 3,
      r`NumPy lines up the shapes from the right and adds missing axes of size 1 on the left.
> {{y}} is (3,), so it is read as (1, 3).
> {{y_hat}} is (3, 1). Axes of size 1 are stretched: both become (3, 3).
> So every prediction has every label subtracted from it: 9 differences, not 3.
No error is shown, and a loss computed from this is wrong. Fix: {{y_hat.squeeze() - y}}.`,
      r`import numpy as np
y = np.array([1.0, 2.0, 3.0])
y_hat = np.array([[1.0], [2.0], [3.0]])
print((y_hat - y).shape)`),
    mc("formula", "Two-class softmax with weight vectors w₁, w₂ is the same as logistic regression with weight vector…",
      ["w₁ + w₂", "w₁ − w₂", "w₁ · w₂", "(w₁ + w₂)/2", "w₁"], 1, r`Write the softmax for class 1 and divide top and bottom by $e^{z_1}$.
> $\dfrac{e^{z_1}}{e^{z_1} + e^{z_2}} = \dfrac1{1 + e^{z_2 - z_1}} = \dfrac1{1 + e^{-(z_1 - z_2)}}$.
> That is the sigmoid of $z_1 - z_2$.
> With $z_1 = \mathbf w_1^\top\mathbf x$ and $z_2 = \mathbf w_2^\top\mathbf x$, the difference is $(\mathbf w_1 - \mathbf w_2)^\top\mathbf x$.
So it is logistic regression with the weight vector $\mathbf w_1 - \mathbf w_2$.`),
  ],
  "practice/rnn-svm": [
    mc("reason", "A vanilla RNN fails to learn a task where the label depends on the first of 200 inputs. What is the most effective change?",
      ["a larger learning rate", "replace it by an LSTM (ideally with a positive forget-gate bias)", "more hidden units in the vanilla RNN", "remove the tanh", "train for fewer epochs"], 1,
      r`> From step 200 back to step 1 the gradient passes 199 steps. In a vanilla RNN each one multiplies it by a factor that is usually below 1. Almost nothing arrives.
> An LSTM's memory is multiplied by the forget gate instead, which can stay close to 1.
> A positive starting bias for the forget gate makes it start close to 1.
Trap: more hidden units don't change the factor per step.`),
    mc("reason", "An RBF SVM reaches 100% training accuracy and 65% validation accuracy, with nearly every point a support vector. What should you try?",
      ["increase γ", "decrease γ and/or C", "increase C", "use the training accuracy to tune γ", "add more features"], 1,
      r`100% on the training data and 65% on new data is overfitting. The boundary bends around single points.
> A smaller $\gamma$ makes every point reach further, so the boundary becomes smoother.
> A smaller $C$ makes violations cheaper, so the SVM no longer bends to get every training point right.
Trap: don't choose $\gamma$ by the training accuracy. It always prefers the bumpiest boundary.`),
    mc("reason", "You add a training point far beyond the margin, on its correct side, and retrain a hard-margin SVM. What changes?",
      ["the boundary moves toward the point", "nothing: it gets a_n = 0", "the margin doubles", "the point becomes a support vector", "b changes sign"], 1,
      r`The boundary is fixed by the support vectors, the points nearest to it.
> The new point is further away than they are, and on the correct side. So it already satisfies its constraint with room to spare.
> Its multiplier is therefore 0, and it adds nothing to $\mathbf w$.`),
    mc("reason", "A bidirectional LSTM language model gets an extremely low training loss on next-character prediction. Why is this suspicious?",
      ["bidirectional models can't overfit", "the backward direction reads the next character, i.e. the answer", "the loss should be negative", "LSTMs can't predict characters", "the vocabulary is too small"], 1,
      r`The task is to predict the next character from the ones before it.
> The backward direction reads the text from the end. At each position it has already seen the next character.
> So the model can simply copy the answer, and the loss becomes extremely low.
> When it has to generate text, the next character doesn't exist yet, and the trick fails.`),
    mc("reason", "Doubling every feature value (x → 2x) before training an RBF SVM with the same γ acts like…",
      ["halving γ", "multiplying γ by 4", "doubling C", "nothing", "halving C"], 1,
      r`Put the doubled points into the kernel.
> $\|2\mathbf x - 2\mathbf x'\|^2 = \|2(\mathbf x - \mathbf x')\|^2 = 4\,\|\mathbf x - \mathbf x'\|^2$. The 2 comes out squared.
> So $e^{-\gamma\cdot4\|\mathbf x - \mathbf x'\|^2}$ is the same as using $4\gamma$ on the original data.
The scale of the features changes the effective $\gamma$. That is why features are standardized first.`),
    mc("calc", "nn.GRU(8, 32): how many parameters?", ["1344", "3360", "4032", "4480", "1056"], 2,
      r`A GRU is three RNN-like layers: two gates and the candidate state. Here $D = 8$ and $H = 32$.
> One layer: $32\cdot8 + 32\cdot32 + 2\cdot32 = 256 + 1024 + 64 = 1344$.
> Three layers: $3\cdot1344 = 4032$.
Trap: 1344 is a plain RNN. An LSTM would have $4\cdot1344 = 5376$.`),
  ],
};
