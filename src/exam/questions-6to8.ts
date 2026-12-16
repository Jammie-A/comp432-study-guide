// Mock-exam questions for Lectures 6–11 and Labs 6–8, in the midterm's format: five options,
// exactly one correct, no calculator needed. `sample` marks the handouts' own "Exam practice" questions.
import type { ExamQuestion } from "./questions";

const r = String.raw;

export const examPool6to8: ExamQuestion[] = [
  // ---------------------------------------------------------------- Lecture 6
  {
    id: "l6-params-rnn", lecture: 6, section: "l6/vanilla-rnn", points: 2,
    prompt: r`What does this print? (PyTorch's RNN keeps two bias vectors.)`,
    code: r`rnn = torch.nn.RNN(input_size=3, hidden_size=5)
print(sum(p.numel() for p in rnn.parameters()))`,
    options: ["40", "45", "50", "30", "55"],
    answer: 2,
    explain: r`An RNN step computes $\mathbf h_t = \tanh(\mathbf W_{in}\mathbf x_t + \mathbf W_{hh}\mathbf h_{t-1} + \text{biases})$. Count each piece with $D = 3$ inputs and $H = 5$ hidden units.
> Input weights, from 3 inputs to 5 units: $5\cdot3 = 15$.
> Recurrent weights, from the 5 old state values to 5 units: $5\cdot5 = 25$.
> Biases: PyTorch keeps two vectors of length 5, so $2\cdot5 = 10$.
> Total: $15 + 25 + 10 = 50$.
Trap: 45 counts one bias vector, as in the formula on the slides. 40 forgets the biases, and 30 is missing the recurrent weights.`,
  },
  {
    id: "l6-params-lstm", lecture: 6, section: "l6/gates", points: 2,
    prompt: r`How many parameters does {{torch.nn.LSTM(2, 3)}} have?`,
    options: ["21", "63", "72", "84", "96"],
    answer: 3,
    explain: r`An LSTM is four RNN-like layers side by side: input gate, forget gate, output gate and the candidate memory. Count one and multiply by 4.
> Here $D = 2$ inputs and $H = 3$ hidden units.
> Input weights: $3\cdot2 = 6$. Recurrent weights: $3\cdot3 = 9$. Two bias vectors: $2\cdot3 = 6$. Together $21$.
> Four of them: $4\cdot21 = 84$.
Trap: 63 is $3\cdot21$, the count for a GRU, which has only three such layers.`,
  },
  {
    id: "l6-shapes", lecture: 6, section: "l6/practicalities", points: 3,
    prompt: r`What is printed?`,
    code: r`lstm = torch.nn.LSTM(10, 32, num_layers=2, batch_first=True)
X = torch.randn(16, 50, 10)
out, (h, c) = lstm(X)
print(out.shape, h.shape)`,
    options: [
      "torch.Size([16, 50, 32]) torch.Size([2, 16, 32])",
      "torch.Size([16, 50, 64]) torch.Size([1, 16, 32])",
      "torch.Size([50, 16, 32]) torch.Size([2, 16, 32])",
      "torch.Size([16, 50, 32]) torch.Size([1, 16, 32])",
      "torch.Size([16, 32]) torch.Size([2, 16, 32])",
    ],
    answer: 0,
    explain: r`The LSTM returns two kinds of states. {{out}} is the top layer at every time step. {{h}} is the last time step of every layer.
> The input has shape (16, 50, 10): with {{batch_first=True}} that is 16 sequences, 50 steps, 10 features.
> {{out}} keeps the sequences and the steps, and replaces the 10 features by the hidden size: (16, 50, 32).
> {{h}} has one state per layer and per sequence: 2 layers, 16 sequences, 32 values: (2, 16, 32).
Trap: 64 features would need {{bidirectional=True}}. And {{batch_first}} doesn't affect {{h}}: its first axis is always the layers.`,
  },
  {
    id: "l6-relu-rnn", lecture: 6, section: "l6/vanilla-rnn", points: 2,
    prompt: r`A scalar RNN computes $h_t = \mathrm{ReLU}(w_{in}x_t + w_{hh}h_{t-1})$ with $w_{in} = 1$, $w_{hh} = 2$, $h_0 = 0$. The input is $x = (1, -1, 1)$. What is $h_3$?`,
    options: ["1", "2", "3", "5", "0"],
    answer: 2,
    explain: r`Apply the formula three times. Each step uses the state of the step before. ReLU keeps positive numbers and turns negative ones into 0.
> $h_1 = \mathrm{ReLU}(1\cdot1 + 2\cdot0) = \mathrm{ReLU}(1) = 1$.
> $h_2 = \mathrm{ReLU}(1\cdot(-1) + 2\cdot1) = \mathrm{ReLU}(1) = 1$.
> $h_3 = \mathrm{ReLU}(1\cdot1 + 2\cdot1) = \mathrm{ReLU}(3) = 3$.
Trap: without the memory term, $h_2$ would be $\mathrm{ReLU}(-1) = 0$. The old state is what keeps it positive.`,
  },
  {
    id: "l6-long-range", lecture: 6, section: "l6/bptt", points: 3,
    prompt: r`A vanilla tanh RNN must predict, after 100 steps, the value of the FIRST input. Its training loss stays at chance level while an LSTM learns the task. Which statement explains this best?`,
    options: [
      r`The gradient from the loss to $\mathbf x_1$ is a product of 99 factors $\mathbf W^{(hh)\top}\operatorname{diag}(1 - \mathbf h_t^2)$, which vanishes`,
      "The vanilla RNN has too few parameters to store one number",
      "tanh cannot output negative numbers",
      "The vanilla RNN uses different weights at every step, so it overfits",
      "Backpropagation through time is not defined for vanilla RNNs",
    ],
    answer: 0,
    explain: r`To learn that the first input matters, the gradient has to travel from step 100 back to step 1.
> Each step back multiplies the gradient by one factor: the recurrent weights times the slope of tanh. That slope is $1 - h^2$, which is at most 1 and usually smaller.
> From step 100 to step 1 there are 99 such factors. If each shrinks the gradient even a little, the product is practically 0: $0.9^{99} \approx 0.00003$.
> With almost no gradient, the network can't find out that the first input matters.
> An LSTM has a memory line where the factor is the forget gate. It can learn to keep that close to 1, so the signal survives.
The other statements are false: one number is easy to store, tanh does give negative values, and an RNN uses the same weights at every step.`,
  },
  {
    id: "l6-gates", lecture: 6, section: "l6/gates", points: 2,
    prompt: r`In an LSTM, $\mathbf c_t = \mathbf f_t\odot\mathbf c_{t-1} + \mathbf i_t\odot\tilde{\mathbf c}_t$. For one unit, the forget gate is ≈ 1 and the input gate ≈ 0 for many steps. What happens to that unit's memory?`,
    options: [
      "It is erased at every step",
      "It is replaced by the candidate at every step",
      "It stays unchanged, and the gradient passes back through it almost unchanged",
      "It doubles at every step",
      "It becomes the output gate",
    ],
    answer: 2,
    explain: r`Put the gate values into the formula. $\odot$ means: multiply entry by entry.
> Forget gate $\approx 1$: the old memory $c_{t-1}$ is kept completely.
> Input gate $\approx 0$: the new candidate is multiplied by 0, so nothing is written.
> Together: $c_t \approx 1\cdot c_{t-1} + 0 = c_{t-1}$. The memory doesn't change.
> For the gradient: the derivative of $c_t$ with respect to $c_{t-1}$ is the forget gate, about 1. Multiplying by 1 many times changes nothing, so the gradient survives too.
The name is misleading: a forget gate of 1 means "keep everything".`,
  },
  {
    id: "l6-teacher", lecture: 6, section: "l6/seq2seq", points: 2,
    prompt: r`What is teacher forcing in an encoder–decoder?`,
    options: [
      "During training, the decoder receives the true previous output words as inputs instead of its own predictions",
      "The encoder's weights are frozen and only the decoder is trained",
      "A second network (the teacher) labels the training data",
      "The decoder is forced to stop after T steps",
      "During inference, the decoder receives the true previous words",
    ],
    answer: 0,
    explain: r`The decoder writes the output one word at a time, and each step needs the previous word as its input. The question is where that word comes from.
> In training we know the correct sentence. Teacher forcing feeds the correct previous word, even if the decoder would have predicted another one. One early mistake then doesn't spoil the rest of the sentence.
> At inference the correct sentence is unknown, so the decoder must feed in its own last prediction.
The inputs in training are the start token ⟨bos⟩ followed by the target sentence, shifted by one position.`,
  },
  {
    id: "l6-ce-shape", lecture: 6, section: "l6/tasks", points: 3,
    prompt: r`A many-to-many model produces {{logits}} of shape (N, T, K) and the targets {{Y}} have shape (N, T) with class indices. Which line computes the average cross-entropy correctly?`,
    options: [
      r`{{loss = torch.nn.CrossEntropyLoss()(logits, Y)}}`,
      r`{{loss = torch.nn.CrossEntropyLoss()(logits.transpose(1, 2), Y)}}`,
      r`{{loss = torch.nn.CrossEntropyLoss()(logits[:, -1], Y)}}`,
      r`{{loss = torch.nn.CrossEntropyLoss()(logits.transpose(0, 1), Y)}}`,
      r`{{loss = torch.nn.CrossEntropyLoss()(logits.sum(dim=1), Y)}}`,
    ],
    answer: 1,
    explain: r`{{CrossEntropyLoss}} has a fixed rule: the classes must be on axis 1.
> The targets are (N, T): one class number per sequence and time step.
> The loss then expects scores of shape (N, K, T), with the K classes in the middle.
> Our logits are (N, T, K), so axes 1 and 2 must be swapped: {{logits.transpose(1, 2)}}.
Trap: {{logits[:, -1]}} keeps only the last time step. That is right when there is one label per sequence, not one per step.`,
  },
  {
    id: "l6-attention", lecture: 6, section: "l6/seq2seq", points: 3,
    prompt: r`At one decoder step, the attention weights over three encoder states are the softmax of the scores $(0,\ 0,\ \ln 2)$. The (scalar) encoder states are $h_1 = 4$, $h_2 = 0$, $h_3 = 2$. What is the context $\sum_i a_i h_i$?`,
    options: ["2", "3", "6", "1.5", r`$\tfrac43$`],
    answer: 0,
    explain: r`Attention works in two steps: turn the scores into weights with a softmax, then take the weighted sum of the states.
> $e^0 = 1$, $\ e^0 = 1$, $\ e^{\ln2} = 2$. The sum is $4$.
> Weights: $\tfrac14,\ \tfrac14,\ \tfrac24$, that is $0.25,\ 0.25,\ 0.5$.
> Weighted sum: $0.25\cdot4 + 0.25\cdot0 + 0.5\cdot2 = 1 + 0 + 1 = 2$.
Trap: $6$ is the plain sum of the states, without weights.`,
  },
  {
    id: "l6-bidir", lecture: 6, section: "l6/practicalities", points: 2,
    prompt: r`For which task is a bidirectional RNN NOT appropriate?`,
    options: [
      "Tagging each word of a finished sentence with its part of speech",
      "Speech recognition of a complete recording",
      "Generating text one character at a time (language modeling)",
      "Sentiment classification of a complete review",
      "Encoding the source sentence in machine translation",
    ],
    answer: 2,
    explain: r`A bidirectional RNN reads the sequence forwards and backwards. So at every position it also knows what comes later. Ask: is the future available, and is it allowed?
> Tagging a finished sentence, a finished recording, a complete review, a complete source sentence: everything is there already, so looking ahead is fine.
> Generating text: the next character is exactly what we want to predict. Reading backwards would show the model the answer during training.
> When it generates, the future doesn't exist yet, so there is nothing to read backwards.`,
  },
  // ---------------------------------------------------------------- Lecture 7
  {
    id: "l7-sample-w", lecture: 7, section: "l7/svm-kkt", points: 2, sample: true,
    prompt: r`A hard-margin linear SVM has exactly two support vectors: $\mathbf x_1 = (2, 1)^\top$ with $y_1 = +1$, $a_1 = 0.4$, and $\mathbf x_2 = (0, 2)^\top$ with $y_2 = -1$, $a_2 = 0.4$. All other training points have $a_n = 0$. What is $\mathbf w$?`,
    options: [r`$(0.8,\ 1.2)^\top$`, r`$(2,\ -1)^\top$`, r`$(0.8,\ -0.4)^\top$`, r`$(-0.8,\ 0.4)^\top$`, r`$(0.4,\ -0.2)^\top$`],
    answer: 2,
    explain: r`The weight vector of an SVM is built from its support vectors: $\mathbf w = \sum_n a_n\,y_n\,\mathbf x_n$. Points with $a_n = 0$ add nothing.
> First support vector: $0.4\cdot(+1)\cdot(2, 1) = (0.8,\ 0.4)$.
> Second support vector: $0.4\cdot(-1)\cdot(0, 2) = (0,\ -0.8)$.
> Add them entry by entry: $(0.8 + 0,\ 0.4 - 0.8) = (0.8,\ -0.4)$.
Trap: $(0.8, 1.2)$ forgets the label $-1$ of the second point.`,
  },
  {
    id: "l7-sample-b", lecture: 7, section: "l7/svm-kkt", points: 1, sample: true,
    prompt: r`Same SVM: $\mathbf w = (0.8, -0.4)^\top$, support vector $\mathbf x_1 = (2, 1)^\top$ with $y_1 = +1$. What is $b$?`,
    options: ["−1.2", "−0.2", "0.2", "0.8", "1.2"],
    answer: 1,
    explain: r`A support vector lies exactly on its margin line. There $\mathbf w^\top\mathbf x + b$ equals its label.
> For $\mathbf x_1$ with label $+1$: $\mathbf w^\top\mathbf x_1 + b = 1$.
> The dot product: $0.8\cdot2 + (-0.4)\cdot1 = 1.6 - 0.4 = 1.2$.
> Solve $1.2 + b = 1$: $b = -0.2$.
Check with $\mathbf x_2 = (0, 2)$ and label $-1$: $0.8\cdot0 - 0.4\cdot2 - 0.2 = -1$. ✓`,
  },
  {
    id: "l7-distance", lecture: 7, section: "l7/geometry", points: 2,
    prompt: r`A linear classifier has $\mathbf w = (3, 4)^\top$ and $b = -10$. What is the signed distance of $\mathbf x = (2, 2)^\top$ from the decision boundary?`,
    options: ["4", "0.8", "−0.8", "0.4", "1.6"],
    answer: 1,
    explain: r`The score $\mathbf w^\top\mathbf x + b$ is not a distance yet. Dividing it by the length of $\mathbf w$ makes it one.
> Score: $3\cdot2 + 4\cdot2 - 10 = 6 + 8 - 10 = 4$.
> Length: $\|\mathbf w\| = \sqrt{3^2 + 4^2} = \sqrt{25} = 5$.
> Distance: $4/5 = 0.8$.
The sign says which side the point is on: positive is the side $\mathbf w$ points to.
Trap: $4$ is the score, without dividing by the length.`,
  },
  {
    id: "l7-1d", lecture: 7, section: "l7/hard-margin", points: 3,
    prompt: r`A hard-margin SVM $z = wx + b$ is trained on two points: $x = 1$ with $y = -1$ and $x = 5$ with $y = +1$. What are $w$, $b$ and the margin?`,
    options: [
      r`$w = 0.5$, $b = -1.5$, margin 2`,
      r`$w = 1$, $b = -3$, margin 1`,
      r`$w = 0.5$, $b = -1.5$, margin 0.5`,
      r`$w = 2$, $b = -6$, margin 0.5`,
      r`$w = 0.25$, $b = -0.75$, margin 4`,
    ],
    answer: 0,
    explain: r`There is one point per class, so both are support vectors, and each lies on its margin line: the score equals the label.
> Point $x = 1$, label $-1$: $\ w + b = -1$.
> Point $x = 5$, label $+1$: $\ 5w + b = 1$.
> Subtract the first equation from the second, and $b$ disappears: $4w = 2$, so $w = 0.5$.
> Put it back into the first: $0.5 + b = -1$, so $b = -1.5$.
> Margin: $\dfrac1{|w|} = \dfrac1{0.5} = 2$.
Check: the boundary is where $0.5x - 1.5 = 0$, that is $x = 3$, halfway between 1 and 5. Each point is 2 away from it. ✓`,
  },
  {
    id: "l7-margin-norm", lecture: 7, section: "l7/hard-margin", points: 2,
    prompt: r`At the scale where the support vectors satisfy $y_n(\mathbf w^\top\mathbf x_n + b) = 1$, a hard-margin SVM has $\mathbf w = (0, 2)^\top$. What is the margin?`,
    options: ["2", "1", "0.5", "4", "0.25"],
    answer: 2,
    explain: r`The margin is the distance from the boundary to the nearest points, the support vectors.
> The distance of a point is its score divided by $\|\mathbf w\|$. For support vectors the score (times the label) is 1, so the margin is $\dfrac1{\|\mathbf w\|}$.
> Length: $\|\mathbf w\| = \sqrt{0^2 + 2^2} = 2$.
> Margin: $\tfrac12 = 0.5$.
This is why an SVM makes $\|\mathbf w\|$ small: a shorter $\mathbf w$ means a wider margin.`,
  },
  {
    id: "l7-slack", lecture: 7, section: "l7/soft-margin", points: 2,
    prompt: r`In a soft-margin SVM, a training point has $y_nz(\mathbf x_n) = 0.3$. What is its slack $\xi_n$, and where does it lie?`,
    options: [
      r`$\xi_n = 0.7$: inside the margin, on the correct side`,
      r`$\xi_n = 0.3$: inside the margin, on the correct side`,
      r`$\xi_n = 1.3$: misclassified`,
      r`$\xi_n = 0$: beyond its margin line`,
      r`$\xi_n = 0.7$: misclassified`,
    ],
    answer: 0,
    explain: r`The SVM wants $y\,z \ge 1$ for every point. The slack $\xi$ (xi) measures how much is missing: $\xi = \max(0,\ 1 - y\,z)$.
> $1 - 0.3 = 0.7$, so $\xi = 0.7$.
> Where is the point? $y\,z = 0.3$ is positive, so the score has the same sign as the label: the point is on the correct side.
> But $0.3 < 1$, so it hasn't reached its margin line: it lies inside the margin.
Rule: $\xi = 0$ means fine, $0 < \xi < 1$ means inside the margin but correct, and $\xi > 1$ means misclassified.`,
  },
  {
    id: "l7-C", lecture: 7, section: "l7/soft-margin", points: 2,
    prompt: r`A soft-margin linear SVM is retrained with C increased from 1 to 100. What typically happens?`,
    options: [
      "The margin widens and there are more support vectors",
      "The margin narrows and there are fewer support vectors",
      "The boundary does not change",
      "w becomes 0",
      "The problem becomes non-convex",
    ],
    answer: 1,
    explain: r`$C$ is the price for each violation. The SVM minimizes $\tfrac12\|\mathbf w\|^2 + C\cdot(\text{sum of all slacks})$.
> A larger $C$ makes slack expensive, so the SVM allows fewer and smaller violations.
> To get points out of the margin, it makes the margin narrower.
> Support vectors are the points on or inside the margin (or misclassified). A narrower margin contains fewer points, so there are fewer support vectors.
In the iris example, $C = 10$ gives 15 support vectors and $C = 0.01$ gives 94.`,
  },
  {
    id: "l7-slackness", lecture: 7, section: "l7/lagrange-kkt", points: 2,
    prompt: r`For a hard-margin SVM, complementary slackness says $a_n[y_n(\mathbf w^\top\mathbf x_n + b) - 1] = 0$. What follows for a training point with $y_n(\mathbf w^\top\mathbf x_n + b) = 3$?`,
    options: [
      r`$a_n = 0$: it is not a support vector and does not affect $\mathbf w$`,
      r`$a_n = 3$`,
      r`$a_n = 1/3$`,
      r`$a_n > 0$: it is a support vector`,
      r`$a_n$ can be any non-negative number`,
    ],
    answer: 0,
    explain: r`The equation says that a product is 0. So at least one of its two factors must be 0.
> The bracket: $3 - 1 = 2$. That is not 0.
> So the other factor must be 0: $a_n = 0$.
> $\mathbf w = \sum_n a_ny_n\mathbf x_n$, so a point with $a_n = 0$ contributes nothing. You could delete it, and the boundary wouldn't move.
In words: this point is three times as far out as a support vector, so it doesn't hold the boundary in place.`,
  },
  {
    id: "l7-hinge-vs-log", lecture: 7, section: "l7/soft-margin", points: 2,
    prompt: r`A training point lies far beyond its margin, $y_nz(\mathbf x_n) = 5$. Which statement is true?`,
    options: [
      "Its hinge loss is 0 and its logistic loss is small but positive",
      "Both losses are exactly 0",
      "Its hinge loss is 4",
      "Its logistic loss is 0 and its hinge loss is positive",
      "Both losses are negative: it is rewarded",
    ],
    answer: 0,
    explain: r`Put $y\,z = 5$ into both loss formulas.
> Hinge loss (SVM): $\max(0,\ 1 - 5) = \max(0, -4) = 0$.
> Logistic loss: $\ln(1 + e^{-5})$. Since $e^{-5} \approx 0.0067$, this is $\ln(1.0067) \approx 0.0067$: small, but not 0.
> The exponential never reaches 0, so the logistic loss never does either.
This is why an SVM ignores points that are far on the correct side, while logistic regression always listens to every point a little.`,
  },
  {
    id: "l7-labels", lecture: 7, section: "l7/max-margin", points: 2,
    prompt: r`Why is the margin of a boundary defined as $\min_n y_nr_n$ and not as $\min_n |r_n|$?`,
    options: [
      r`With $|r_n|$, a misclassified point still gives a positive margin; $y_nr_n$ is negative exactly for misclassified points`,
      r`$|r_n|$ is not differentiable, $y_nr_n$ is`,
      r`$y_nr_n$ is always larger than $|r_n|$`,
      r`The labels are 0 and 1, so $y_nr_n$ ignores class 0`,
      r`$\min_n |r_n|$ picks the farthest point`,
    ],
    answer: 0,
    explain: r`$r_n$ is the signed distance: its sign says which side of the boundary the point is on. The label $y_n$ is $+1$ or $-1$.
> Correct side: $y_n$ and $r_n$ have the same sign, so $y_nr_n$ is positive.
> Wrong side: the signs differ, so $y_nr_n$ is negative.
> $|r_n|$ throws the sign away. A point 2 units away on the wrong side looks as good as one 2 units away on the correct side.
So only $y_nr_n$ makes a boundary with mistakes look bad: its margin becomes negative.`,
  },
  {
    id: "l7-sample-lagrange", lecture: 7, section: "l7/lagrange-kkt", points: 4, sample: true,
    prompt: r`By following Lagrange's recipe, minimize $f(\boldsymbol\theta) = (\theta_1 - 2)^2 + 3\theta_2^2$ subject to $\theta_1 + \theta_2 = 6$. What is $\boldsymbol\theta^\star$?`,
    options: [r`$(2, 0)^\top$`, r`$(3, 3)^\top$`, r`$(4, 2)^\top$`, r`$(5, 1)^\top$`, r`$(6, 0)^\top$`],
    answer: 3,
    explain: r`Lagrange's recipe: add the constraint, multiplied by an unknown number $a$, to the function. Then set every derivative to 0.
> Write the constraint as "something $= 0$": $\theta_1 + \theta_2 - 6 = 0$.
> $L = (\theta_1 - 2)^2 + 3\theta_2^2 + a(\theta_1 + \theta_2 - 6)$.
> Derivative with respect to $\theta_1$: $2(\theta_1 - 2) + a = 0$, so $a = -2(\theta_1 - 2)$.
> Derivative with respect to $\theta_2$: $6\theta_2 + a = 0$, so $a = -6\theta_2$.
> Both equal $a$, so $2(\theta_1 - 2) = 6\theta_2$, which gives $\theta_1 = 2 + 3\theta_2$.
> Put that into the constraint: $2 + 3\theta_2 + \theta_2 = 6$, so $4\theta_2 = 4$ and $\theta_2 = 1$. Then $\theta_1 = 5$.
Trap: $(2, 0)$ is the lowest point without the constraint. It has $\theta_1 + \theta_2 = 2$, not 6.`,
  },
  {
    id: "l7-sample-multiplier", lecture: 7, section: "l7/lagrange-kkt", points: 1, sample: true,
    prompt: r`Same problem, $\boldsymbol\theta^\star = (5, 1)^\top$. What is the Lagrange multiplier's magnitude $|a|$?`,
    options: ["1", "3", "6", "10", "14"],
    answer: 2,
    explain: r`Use either of the two derivative equations from the recipe, with $\theta_1 = 5$ and $\theta_2 = 1$.
> From $6\theta_2 + a = 0$: $a = -6\cdot1 = -6$.
> Check with $2(\theta_1 - 2) + a = 0$: $a = -2\cdot(5 - 2) = -6$. ✓
> The question asks for the magnitude, the number without its sign: $6$.
The sign depends on how you write the constraint, which is why only the magnitude is asked for.`,
  },
  {
    id: "lab8-G", lecture: 7, section: "labs/svm-code", points: 3,
    prompt: r`The lab builds the hard-margin QP for CVXOPT ($\mathbf G\mathbf u \le \mathbf h$). For one training point $\tilde{\mathbf x}_n = (x_{n1}, x_{n2}, 1)$ with label $y_n = -1$, what is its row of {{G}}, and its entry of {{h}}?`,
    options: [
      r`$(x_{n1}, x_{n2}, 1)$ and $-1$`,
      r`$(-x_{n1}, -x_{n2}, -1)$ and $-1$`,
      r`$(x_{n1}, x_{n2}, 1)$ and $1$`,
      r`$(-x_{n1}, -x_{n2}, 0)$ and $-1$`,
      r`$(x_{n1}, x_{n2}, 0)$ and $0$`,
    ],
    answer: 0,
    explain: r`The solver only accepts constraints of the form $\mathbf G\mathbf u \le \mathbf h$, so we have to rewrite ours.
> The SVM constraint for point $n$: $\ y_n(\mathbf w^\top\mathbf x_n + b) \ge 1$.
> Multiply both sides by $-1$. This turns $\ge$ into $\le$: $\ -y_n(\mathbf w^\top\mathbf x_n + b) \le -1$.
> The unknowns are $(w_1, w_2, b)$. The numbers in front of them are $-y_n\cdot(x_{n1},\ x_{n2},\ 1)$. That is the row of $\mathbf G$, and the right side $-1$ is the entry of $\mathbf h$.
> Here $y_n = -1$, so $-y_n = +1$, and the row is $(x_{n1},\ x_{n2},\ 1)$.`,
  },
  // ---------------------------------------------------------------- Lecture 8
  {
    id: "l8-sample-M", lecture: 8, section: "l8/kernel-trick", points: 3, sample: true,
    prompt: r`The polynomial kernel $k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + 1)^2$ on inputs $\mathbf x\in\mathbb R^3$ is a dot product of features: $k(\mathbf x, \mathbf x') = \boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')$ with $\boldsymbol\phi(\mathbf x)\in\mathbb R^M$. What is the smallest $M$ for which such a feature map exists?`,
    options: ["6", "9", "10", "13", "16"],
    answer: 2,
    explain: r`Expand the kernel: $(\mathbf x^\top\mathbf x' + 1)^2$ contains every product of at most two of the inputs. Each different product is one feature. Count them for three inputs.
> No input at all: the constant $1$. That is 1 feature.
> One input: $x_1,\ x_2,\ x_3$. That is 3.
> Squares: $x_1^2,\ x_2^2,\ x_3^2$. That is 3.
> Two different inputs: $x_1x_2,\ x_1x_3,\ x_2x_3$. That is 3.
> Total: $1 + 3 + 3 + 3 = 10$.
Trap: 6 is the count for two inputs. 9 forgets the constant. 16 counts $x_1x_2$ and $x_2x_1$ as two features, but they are the same.`,
  },
  {
    id: "l8-sample-code", lecture: 8, section: "l8/kernels", points: 3, sample: true,
    prompt: r`This code should tune γ of an SVM, but it picks γ = 100, which overfits. Which line must replace {{scores.append(...)}} so that γ is tuned properly?`,
    code: r`X, y = make_moons(200, noise=0.3, random_state=0)
X_val, y_val = make_moons(200, noise=0.3, random_state=1)
gammas, scores = [0.01, 0.1, 1, 10, 100], []
for g in gammas:
    svm = SVC(kernel="rbf", gamma=g, C=1).fit(X, y)
    scores.append(svm.score(X, y))
print(gammas[scores.index(max(scores))])`,
    options: [
      r`{{scores.append(svm.score(X_val, y_val))}}`,
      r`{{scores.append(svm.score(X_val, svm.predict(X_val)))}}`,
      r`{{scores.append(1 - svm.score(X, y))}}`,
      r`{{scores.append(len(svm.support_))}}`,
      r`{{scores.append(svm.score(X, y_val))}}`,
    ],
    answer: 0,
    explain: r`The code should choose the $\gamma$ that works best on new data, but it scores each model on its own training data.
> With a large $\gamma$ the SVM can memorize the training points, so the training score always prefers the largest $\gamma$.
> The score must come from points the model hasn't seen: {{svm.score(X_val, y_val)}}, with validation inputs and validation labels.
> Here that score is highest at $\gamma = 1$.
Trap: (B) compares the model's predictions with the same predictions, which always gives 1.0. (C) picks the model with the worst training fit. (E) mixes training inputs with validation labels.`,
  },
  {
    id: "l8-sample-gamma", lecture: 8, section: "l8/kernels", points: 2, sample: true,
    prompt: r`Three Gaussian-kernel SVMs ($C = 1$) were trained on the same data with γ = 0.1, 1 and 100. Panel P shows an almost straight boundary, panel Q small islands around single training points, panel R a smooth curve that follows the two classes. Which γ belongs to P, Q, R (in this order)?`,
    options: ["0.1, 1, 100", "1, 0.1, 100", "1, 100, 0.1", "0.1, 100, 1", "100, 1, 0.1"],
    answer: 3,
    explain: r`$\gamma$ sets how far the influence of one training point reaches: $k = e^{-\gamma\cdot\text{distance}^2}$. A large $\gamma$ makes it fall off quickly.
> Small $\gamma = 0.1$: every point reaches far, and all influences blur together. The boundary is almost straight: panel P.
> Large $\gamma = 100$: each point only reaches its closest surroundings. You get small islands around single points: panel Q.
> Medium $\gamma = 1$: smooth but flexible: panel R.
So in the order P, Q, R: $0.1,\ 100,\ 1$.`,
  },
  {
    id: "l8-kernel-value", lecture: 8, section: "l8/kernel-trick", points: 2,
    prompt: r`What is $k(\mathbf x, \mathbf x') = (\mathbf x^\top\mathbf x' + 1)^2$ for $\mathbf x = (1, 1)^\top$ and $\mathbf x' = (2, -1)^\top$?`,
    options: ["1", "2", "4", "9", "0"],
    answer: 2,
    explain: r`Work from the inside out: dot product, add 1, square.
> Dot product: $1\cdot2 + 1\cdot(-1) = 2 - 1 = 1$.
> Add 1: $1 + 1 = 2$.
> Square: $2^2 = 4$.
This is the same number you would get from the dot product of the six lifted features. The kernel just saves you from computing them.`,
  },
  {
    id: "l8-rbf-value", lecture: 8, section: "l8/kernels", points: 2,
    prompt: r`The Gaussian kernel $k(\mathbf x, \mathbf x') = \exp(-\gamma\|\mathbf x - \mathbf x'\|^2)$ with $\gamma = \ln 2$. What is $k$ for two points at distance 2?`,
    options: ["1/2", "1/4", "1/16", "1/8", "2"],
    answer: 2,
    explain: r`Put the numbers into the formula. The distance is squared.
> Squared distance: $2^2 = 4$.
> $k = e^{-\ln2\cdot4}$.
> Use $e^{\ln2} = 2$: $e^{-4\ln2} = \left(e^{\ln2}\right)^{-4} = 2^{-4} = \dfrac1{16}$.
Trap: $\tfrac14$ forgets to square the distance and uses $2^{-2}$.`,
  },
  {
    id: "l8-predict", lecture: 8, section: "l8/predict", points: 3,
    prompt: r`A kernel SVM has two support vectors: $a_1 = 1$, $y_1 = +1$, $k(\mathbf x_1, \mathbf x) = 0.5$, and $a_2 = 2$, $y_2 = -1$, $k(\mathbf x_2, \mathbf x) = 0.25$. The bias is $b = 0.2$. What are $z(\mathbf x)$ and the predicted class?`,
    options: ["0.2, class +1", "1.2, class +1", "−0.2, class −1", "0.7, class +1", "−0.3, class −1"],
    answer: 0,
    explain: r`The score of a kernel SVM is a weighted vote of the support vectors: $z = \sum_n a_n\,y_n\,k(\mathbf x_n, \mathbf x) + b$.
> First support vector: $1\cdot(+1)\cdot0.5 = 0.5$.
> Second support vector: $2\cdot(-1)\cdot0.25 = -0.5$.
> Add them and the bias: $0.5 - 0.5 + 0.2 = 0.2$.
> The score is positive, so the class is $+1$.
Trap: 1.2 forgets the label $-1$ of the second support vector.`,
  },
  {
    id: "l8-box", lecture: 8, section: "l8/predict", points: 2,
    prompt: r`In the dual of a soft-margin SVM, $0 \le a_n \le C$. A training point has $a_n = C$. Where is it?`,
    options: [
      "It misses its margin: inside the margin or misclassified",
      "Beyond its margin line; it is not a support vector",
      "Exactly on its margin line, and it is used to compute b",
      "It was removed from the training set",
      "It is the point farthest from the boundary",
    ],
    answer: 0,
    explain: r`$a_n$ tells you where a training point lies. There are three cases.
> $a_n = 0$: the point is beyond its margin line. It has no influence.
> $0 < a_n < C$: the point is exactly on its margin line. These points are used to compute $b$.
> $a_n = C$: the point pulls with the maximum force allowed, and that still isn't enough to get it onto its margin line. It needs slack: it is inside the margin or on the wrong side.`,
  },
  {
    id: "l8-primal-dual", lecture: 8, section: "l8/dual", points: 2,
    prompt: r`You have N = 500 training points and lift them to M = 10⁶ features. Why solve the dual rather than the primal QP?`,
    options: [
      r`The dual has N = 500 unknowns ($O(N^3)$), the primal $M + 1$ ($O(M^3)$), and with a kernel the features are never computed`,
      "The dual has a different solution that generalizes better",
      "The primal is not convex",
      "The dual needs no labels",
      "The dual does not need the bias b",
    ],
    answer: 0,
    explain: r`Both problems have the same solution. What differs is the number of unknowns, and the cost grows with the cube of that number.
> Primal: one weight per feature plus the bias, $10^6 + 1$ unknowns. The cube of that is about $10^{18}$.
> Dual: one multiplier per training point, $500$ unknowns. The cube is about $10^8$.
> The dual also needs the features only inside dot products. A kernel gives those directly, so the million features are never computed.`,
  },
  {
    id: "l8-ovo", lecture: 8, section: "l8/kernels", points: 2,
    prompt: r`A one-vs-one SVM classifier is trained on K = 5 classes. How many binary SVMs does it train?`,
    options: ["5", "10", "20", "25", "4"],
    answer: 1,
    explain: r`One-vs-one trains one SVM for every pair of classes.
> Choose the first class: 5 ways. Choose a different second class: 4 ways. That makes $5\cdot4 = 20$.
> This counts every pair twice ("1 against 2" and "2 against 1" are the same), so divide by 2: $10$.
Trap: 5 is the count for one-vs-rest, which trains one SVM per class.`,
  },
  {
    id: "l8-valid", lecture: 8, section: "l8/kernels", points: 3,
    prompt: r`$k_1$ and $k_2$ are valid kernels. Which of these is NOT guaranteed to be a valid kernel?`,
    options: [
      r`$k_1(\mathbf x, \mathbf x') + k_2(\mathbf x, \mathbf x')$`,
      r`$k_1(\mathbf x, \mathbf x')\,k_2(\mathbf x, \mathbf x')$`,
      r`$\exp(k_1(\mathbf x, \mathbf x'))$`,
      r`$k_1(\mathbf x, \mathbf x') - k_2(\mathbf x, \mathbf x')$`,
      r`$3\,k_1(\mathbf x, \mathbf x')$`,
    ],
    answer: 3,
    explain: r`A valid kernel is a hidden dot product. The test: for its matrix $\mathbf K$, the number $\mathbf v^\top\mathbf K\mathbf v$ must never be negative, for any vector $\mathbf v$.
> For a sum: $\mathbf v^\top\mathbf K_1\mathbf v + \mathbf v^\top\mathbf K_2\mathbf v$ adds two numbers that are not negative. Fine.
> Multiplying by 3 keeps the sign. Products and $\exp$ are also known to keep the property.
> For a difference we subtract, and the result can be negative. Example: with $k_2 = 2k_1$ the difference is $-k_1$, and then $-\mathbf v^\top\mathbf K_1\mathbf v \le 0$.`,
  },
  {
    id: "l8-dual-count", lecture: 8, section: "l8/dual", points: 2,
    prompt: r`In the SVM dual, what are the unknowns?`,
    options: [
      r`One multiplier $a_n \ge 0$ per training point`,
      r`The weights $\mathbf w\in\mathbb R^M$ and $b$`,
      r`One multiplier per feature`,
      r`The kernel's hyperparameters`,
      r`The support vectors' coordinates`,
    ],
    answer: 0,
    explain: r`In Lagrange's method every constraint gets its own multiplier.
> The SVM has one constraint per training point: $y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n) + b) \ge 1$.
> So there is one multiplier $a_n$ per training point, $N$ in total.
> $\mathbf w$ and $b$ are eliminated on the way to the dual. Only the $a_n$ are left to solve for.
Afterwards $b$ is computed from a support vector, and predictions use the $a_n$ directly.`,
  },
  // ---------------------------------------------------------------- Lecture 9
  {
    id: "l9-sample-gini", lecture: 9, section: "l9/gini", points: 2, sample: true,
    prompt: r`A node holds 5 points of class 0 and 5 of class 1. Split 1 sends (1, 0) left and (4, 5) right, with $I_L = 0$, $I_R \approx 0.49$. Split 2 sends (4, 1) and (1, 4), with $I_L = I_R = 0.32$. Which split does the tree choose, and what is its split impurity $I$?`,
    options: ["Split 1, I = 0", "Split 1, I ≈ 0.05", "Split 1, I ≈ 0.44", "Split 2, I = 0.32", "Split 2, I = 0.64"],
    answer: 3,
    explain: r`The quality of a split is the average impurity of its two children, weighted by how many points each child gets.
> Split 1, left: 1 point (1 of class 0, 0 of class 1), impurity 0. Right: 9 points, impurity 0.49.
> Split 1, average: $\tfrac1{10}\cdot0 + \tfrac9{10}\cdot0.49 \approx 0.44$.
> Split 2: both children have 5 points and impurity 0.32. Average: $\tfrac5{10}\cdot0.32 + \tfrac5{10}\cdot0.32 = 0.32$.
> Lower is better, so the tree takes Split 2.
Trap: Split 1 has a perfectly pure child, but that child holds only one point. And $0.64$ adds the two impurities instead of averaging them.`,
  },
  {
    id: "l9-sample-regression", lecture: 9, section: "l9/regression-trees", points: 3, sample: true,
    prompt: r`A regression tree with {{max_depth=1}} (one split) is trained on six points $(x, y)$: (1, 2), (2, 6), (3, 4), (5, 18), (6, 22), (8, 14). Then the label of the point at $x = 2$ is raised from 6 to 8, and the tree is retrained. For which inputs does its prediction change?`,
    options: [r`only at $x = 2$`, r`for all $x \le 4$`, r`for all $x > 4$`, "for every x", "for no x"],
    answer: 1,
    explain: r`A tree with one split has two leaves. Each leaf predicts one number for its whole region: the mean of its training labels.
> The labels jump between $x = 3$ and $x = 5$ (from about 4 to about 18), so the best split is in the middle, at $x \le 4$. Changing 6 to 8 doesn't move it.
> Left leaf before: $\dfrac{2 + 6 + 4}3 = 4$. After: $\dfrac{2 + 8 + 4}3 \approx 4.67$.
> Right leaf: $\dfrac{18 + 22 + 14}3 = 18$, unchanged.
So the prediction changes for every input in the left region, $x \le 4$, and not only at $x = 2$.`,
  },
  {
    id: "l9-sample-vote", lecture: 9, section: "l9/random-forests", points: 2, sample: true,
    prompt: r`On the test set, {{tree_1}} is right on 60% of the inputs and {{tree_2}} on 80%. What is the accuracy of this majority-vote ensemble?`,
    code: r`trees = [tree_1, tree_1, tree_2]                    # tree_1 is used twice
votes = np.array([t.predict(X_test) for t in trees])
y_hat = (votes.sum(axis=0) >= 2).astype(int)        # two or more of three agree`,
    options: ["40%", "60%", "70%", "74%", "80%"],
    answer: 1,
    explain: r`Look at who can win a vote of three when two voters are identical.
> {{tree_1}} votes twice, and both votes are always the same.
> Two equal votes out of three are already a majority. {{tree_2}} can never change the result.
> So the ensemble always answers what {{tree_1}} answers, and it is right in 60% of the cases.
An ensemble only helps when its members make different mistakes.`,
  },
  {
    id: "l9-sample-adaboost", lecture: 9, section: "l9/adaboost", points: 4, sample: true,
    prompt: r`In some round of AdaBoost, model $r$ has the weighted error $\epsilon_r = 0.1$. After the weight update and the normalization, what is the weighted error of the same model $r$ on the new weights?`,
    options: ["0.01", "0.10", "0.20", "0.50", "0.90"],
    answer: 3,
    explain: r`Follow the total weight of the mistakes and of the correct points through the update.
> Before: the mistakes have total weight $0.1$ and the correct points $0.9$.
> AdaBoost multiplies the weight of each mistake by $\dfrac{1 - \epsilon}{\epsilon} = \dfrac{0.9}{0.1} = 9$. Correct points keep theirs.
> After: mistakes $0.1\cdot9 = 0.9$, correct points $0.9$. The total is $1.8$.
> Normalize (divide by the total): the mistakes have $\dfrac{0.9}{1.8} = 0.5$.
This works for every $\epsilon$. After the update, the old model is no better than a coin flip on the new weights, so the next model must learn something new.`,
  },
  {
    id: "l9-gini-node", lecture: 9, section: "l9/gini", points: 2,
    prompt: r`What is the Gini impurity of a node with 6 points of class 0 and 2 of class 1?`,
    options: ["0.25", "0.375", "0.5", "0.75", "0.125"],
    answer: 1,
    explain: r`Gini impurity: 1 minus the sum of the squared class shares.
> There are $6 + 2 = 8$ points. Shares: $\tfrac68 = 0.75$ and $\tfrac28 = 0.25$.
> Squares: $0.75^2 = 0.5625$ and $0.25^2 = 0.0625$. Together $0.625$.
> $1 - 0.625 = 0.375$.
For scale: a pure node has 0, and a 50/50 node with two classes has 0.5, the maximum.`,
  },
  {
    id: "l9-threshold", lecture: 9, section: "l9/growing", points: 2,
    prompt: r`A feature takes the values 1, 2, 2, 4, 7 at a node. The best candidate split is $x \le 2$. Which threshold does the CART recipe store?`,
    options: ["2", "3", "2.5", "4", "1.5"],
    answer: 1,
    explain: r`The candidate tells us which points go left. The stored threshold is then put into the middle of the gap.
> Distinct values in order: $1, 2, 4, 7$.
> The candidate $x \le 2$ sends 1, 2, 2 to the left. The next value on the right is 4.
> The threshold is halfway between them: $\dfrac{2 + 4}2 = 3$.
The training points are split the same way for any threshold from 2 up to just below 4. The middle is the safest choice for new points.`,
  },
  {
    id: "l9-leaf-mean", lecture: 9, section: "l9/regression-trees", points: 2,
    prompt: r`A regression tree's leaf contains the training labels 10, 20, 20, 50. What does it predict, and what is its MSE impurity?`,
    options: ["25 and 225", "20 and 225", "25 and 150", "20 and 0", "50 and 25"],
    answer: 0,
    explain: r`A regression leaf predicts the mean of its labels. Its impurity is the average squared distance to that mean.
> Mean: $\dfrac{10 + 20 + 20 + 50}4 = \dfrac{100}4 = 25$.
> Distances to 25: $-15,\ -5,\ -5,\ 25$.
> Squares: $225,\ 25,\ 25,\ 625$. Sum: $900$.
> Average: $\dfrac{900}4 = 225$.`,
  },
  {
    id: "l9-bootstrap", lecture: 9, section: "l9/random-forests", points: 2,
    prompt: r`Which statement about a bootstrap sample of a data set with N rows is true?`,
    options: [
      "It has N rows, drawn with replacement: some rows repeat and others are missing",
      "It has N/2 rows drawn without replacement",
      "It contains every row exactly once, shuffled",
      "It contains only the misclassified rows",
      "It has N rows with sample weights 1/N",
    ],
    answer: 0,
    explain: r`Bootstrap means: draw $N$ rows, and put each row back before drawing the next one.
> Because rows are put back, the same row can be drawn several times.
> There are still only $N$ draws in total, so if some rows come twice, others don't come at all.
> How many are missing? One row is missed in one draw with probability $1 - \tfrac1N$, and in all $N$ draws with probability $\left(1 - \tfrac1N\right)^N \approx e^{-1} \approx 37\%$.
So each tree sees different data, which is what makes the trees different.`,
  },
  {
    id: "l9-scaling", lecture: 9, section: "l9/random-forests", points: 2,
    prompt: r`A random forest and an RBF-kernel SVM are trained on data where one feature is measured in grams instead of kilograms (×1000). Which model is affected?`,
    options: ["only the random forest", "only the SVM", "both", "neither", "only if the forest uses bootstrap"],
    answer: 1,
    explain: r`Ask how each model uses the numbers.
> A tree asks "is this feature at most some threshold?". If all values are multiplied by 1000, the threshold is too, and the same points go left and right. Nothing changes.
> The RBF kernel uses distances between points, and a distance adds up the squared differences of all features. A feature that is 1000 times as large contributes $1000^2$ times as much, so it drowns out all the others.
So only the SVM is affected. That is why features are standardized for SVMs and neural networks, but not for trees.`,
  },
  {
    id: "l9-say", lecture: 9, section: "l9/adaboost", points: 2,
    prompt: r`Which weak learner gets the LARGEST amount of say $\alpha = \ln\tfrac{1-\epsilon}{\epsilon}$ in AdaBoost?`,
    options: [r`$\epsilon = 0.45$`, r`$\epsilon = 0.5$`, r`$\epsilon = 0.3$`, r`$\epsilon = 0.1$`, r`$\epsilon = 0.9$ (its α is negative)`],
    answer: 3,
    explain: r`Put each error rate into $\alpha = \ln\dfrac{1 - \epsilon}{\epsilon}$.
> $\epsilon = 0.1$: $\ln\dfrac{0.9}{0.1} = \ln9 \approx 2.2$.
> $\epsilon = 0.3$: $\ln\dfrac{0.7}{0.3} \approx 0.85$.
> $\epsilon = 0.45$: $\approx 0.20$. And $\epsilon = 0.5$: $\ln1 = 0$, no say at all.
> $\epsilon = 0.9$: $\ln\dfrac{0.1}{0.9} = -\ln9 \approx -2.2$, the smallest of all.
A negative say means: this model is wrong most of the time, so believe the opposite.`,
  },
  {
    id: "l9-stump", lecture: 9, section: "l9/adaboost", points: 3,
    prompt: r`AdaBoost with three stumps: $\alpha_1 = \ln 3$, $\alpha_2 = \ln 5$, $\alpha_3 = \ln 4$. For a point $x$ the stumps vote $h_1 = +1$, $h_2 = -1$, $h_3 = +1$. What is $\hat y(x)$?`,
    options: ["+1", "−1", "0", "it depends on the sample weights", "it depends on ε₃ only"],
    answer: 0,
    explain: r`AdaBoost adds up the votes, each multiplied by the say $\alpha$ of its stump. The sign of the sum is the prediction.
> $\ln3\cdot(+1) + \ln5\cdot(-1) + \ln4\cdot(+1)$.
> Logs combine: adding means multiplying inside, subtracting means dividing. $\ln3 + \ln4 - \ln5 = \ln\dfrac{3\cdot4}{5} = \ln2.4$.
> $2.4 > 1$, so the log is positive: prediction $+1$.
The strongest single stump ($\ln5$) voted $-1$, but the other two together have more say.`,
  },
  // ---------------------------------------------------------------- Lecture 10
  {
    id: "l10-sample-lazy", lecture: 10, section: "l10/bias-variance", points: 2, sample: true,
    prompt: r`A dataset holds $N = 10$ samples, drawn i.i.d. from a Gaussian with mean $\mu$ and variance $\sigma^2 = 4$. A lazy estimator of $\mu$ keeps only the first sample, $\hat\mu = x_1$, and ignores the other nine. Is $\hat\mu$ biased, and what is its variance?`,
    options: ["biased, variance 0.4", "biased, variance 4", "unbiased, variance 0", "unbiased, variance 0.4", "unbiased, variance 4"],
    answer: 4,
    explain: r`Two separate questions: is the estimate right on average, and how much does it jump around?
> Bias: $x_1$ is drawn from the Gaussian, so on average it equals $\mu$. The estimator is unbiased.
> Variance: the estimator is just one sample, so it varies as much as one sample does: $\sigma^2 = 4$.
Trap: $0.4$ is $\sigma^2/N = 4/10$, the variance of the mean of all ten samples. That one is also unbiased, but its variance is ten times smaller. This is why we average.`,
  },
  {
    id: "l10-sample-fit", lecture: 10, section: "l10/gaussian-mle", points: 3, sample: true,
    prompt: r`Maximum likelihood fits a 1-D Gaussian to the samples 0, 3, 4, 6 and 12. Which mean and standard deviation does the fit have? (On the slide this was a figure question: pick the panel whose dashed mean and shaded 68% band match.)`,
    options: [r`$\hat\mu = 4,\ \hat\sigma = 4$`, r`$\hat\mu = 5,\ \hat\sigma = 4$`, r`$\hat\mu = 5,\ \hat\sigma = 16$`, r`$\hat\mu = 5,\ \hat\sigma = 2$`, r`$\hat\mu = 6,\ \hat\sigma = 4$`],
    answer: 1,
    explain: r`Maximum likelihood for a Gaussian uses the mean of the data, and the average squared distance to that mean.
> Mean: $\dfrac{0 + 3 + 4 + 6 + 12}5 = \dfrac{25}5 = 5$.
> Distances to the mean: $-5,\ -2,\ -1,\ 1,\ 7$. Squares: $25,\ 4,\ 1,\ 1,\ 49$.
> Variance: $\dfrac{25 + 4 + 1 + 1 + 49}5 = \dfrac{80}5 = 16$.
> Standard deviation: $\sqrt{16} = 4$.
On the slide, the 68% band is then $5 \pm 4$, from 1 to 9.
Trap: 4 is the median (the middle value), not the mean. And 16 is the variance, not the standard deviation.`,
  },
  {
    id: "l10-sample-log", lecture: 10, section: "l10/gaussian-mle", points: 2, sample: true,
    prompt: r`A model gives each of 1000 i.i.d. samples the density $p(x_n\mid\theta) = 0.01$. Which number is closest to what the last line prints? ($\ln 0.01 \approx -4.605$, $\ln 10 \approx 2.303$.)`,
    code: r`import numpy as np
p = np.full(1000, 0.01)        # p(x_n | theta) for every n
print(np.prod(p))              # the likelihood: prints 0.0
print(np.log(np.prod(p)))      # its log: prints -inf
print(np.sum(np.log(p)))       # log-likelihood, computed directly`,
    options: [r`$-\infty$`, "−4605.2", "−4.6", "2.3", "4605.2"],
    answer: 1,
    explain: r`Both ways compute the same thing in mathematics, but not on a computer.
> {{np.prod(p)}} multiplies 0.01 a thousand times. The result, $10^{-2000}$, is smaller than any number a float can hold, so it becomes 0. The log of 0 is $-\infty$.
> The last line takes the logs first and then adds: $\ln(a\cdot b) = \ln a + \ln b$, so no tiny product ever appears.
> $1000\cdot\ln0.01 = 1000\cdot(-4.605) = -4605$, so the closest option is $-4605.2$.`,
  },
  {
    id: "l10-sample-exp", lecture: 10, section: "l10/gaussian-mle", points: 4, sample: true,
    prompt: r`Waiting times 1, 2 and 6 minutes are assumed i.i.d. with the exponential density $p(x\mid\lambda) = \lambda e^{-\lambda x}$ for $x \ge 0$, $\lambda > 0$. Which $\lambda$ does maximum likelihood give?`,
    options: ["1/9", "1/3", "1/2", "5/9", "3"],
    answer: 1,
    explain: r`Maximum likelihood: write the negative log-likelihood $J$, set its derivative to 0, and solve.
> Log of one density: $\ln\left(\lambda e^{-\lambda x}\right) = \ln\lambda - \lambda x$.
> Negative sum over the $N$ samples: $J(\lambda) = -N\ln\lambda + \lambda\sum_nx_n$.
> Derivative: $-\dfrac N\lambda + \sum_nx_n$. Set it to 0 and solve: $\hat\lambda = \dfrac N{\sum_nx_n}$.
> Numbers: $N = 3$ and $\sum_nx_n = 1 + 2 + 6 = 9$, so $\hat\lambda = \dfrac39 = \dfrac13$.
It makes sense: the mean waiting time is 3 minutes, so events come at a rate of one third per minute.`,
  },
  {
    id: "l10-kmeans-hand", lecture: 10, section: "l10/kmeans-derivation", points: 3,
    prompt: r`K-means with $K = 2$ on the points 0, 2, 3, 9, 11, starting from the centroids $\mu_1 = 0$ and $\mu_2 = 2$. Where are the centroids when it stops?`,
    options: [r`$\mu_1 = 0,\ \mu_2 = 6.25$`, r`$\mu_1 = 1,\ \mu_2 = 10$`, r`$\mu_1 = 5/3,\ \mu_2 = 10$`, r`$\mu_1 = 2.5,\ \mu_2 = 10$`, r`$\mu_1 = 1.25,\ \mu_2 = 8.5$`],
    answer: 2,
    explain: r`Repeat two steps until nothing changes: assign each point to the nearest centroid, then move each centroid to the mean of its points.
> Round 1, assign: 0 goes to $\mu_1 = 0$. The points 2, 3, 9, 11 are nearer to $\mu_2 = 2$.
> Round 1, update: $\mu_1 = 0$ and $\mu_2 = \dfrac{2 + 3 + 9 + 11}4 = 6.25$.
> Round 2, assign: 2 is 2 away from 0 and 4.25 away from 6.25, so it switches to $\mu_1$. 3 is 3 away and 3.25 away, so it switches too.
> Round 2, update: $\mu_1 = \dfrac{0 + 2 + 3}3 = \dfrac53$ and $\mu_2 = \dfrac{9 + 11}2 = 10$.
> Round 3, assign: every point stays where it is. Stop.
Trap: $(0,\ 6.25)$ stops after the first round.`,
  },
  {
    id: "l10-bayes", lecture: 10, section: "l10/density", points: 2,
    prompt: r`For a new $x$: $p(x\mid A) = 0.3$, $p(x\mid B) = 0.1$, with priors $P(A) = 0.2$, $P(B) = 0.8$. Which class has the larger posterior, and what is it?`,
    options: ["A, 75%", "A, 43%", "B, 57%", "B, 80%", "B, 25%"],
    answer: 2,
    explain: r`Bayes' rule: the posterior is (likelihood × prior), divided by the sum of that over all classes.
> Class A: $0.3\cdot0.2 = 0.06$.
> Class B: $0.1\cdot0.8 = 0.08$. This is larger, so B wins.
> Divide by the sum $0.06 + 0.08 = 0.14$: $\dfrac{0.08}{0.14} \approx 0.57 = 57\%$.
The measurement alone speaks for A (0.3 against 0.1). But B is four times as common to begin with, and that outweighs it.`,
  },
  {
    id: "l10-var-code", lecture: 10, section: "l10/gaussian-mle", points: 2,
    prompt: r`What does this print?`,
    code: r`import numpy as np; import torch
x = np.array([2.0, 4.0, 6.0, 8.0])
print(np.var(x), torch.var(torch.tensor(x)).item())`,
    options: ["5.0 5.0", "5.0 6.666…", "6.666… 5.0", "20.0 20.0", "2.236… 2.581…"],
    answer: 1,
    explain: r`The two libraries divide by different numbers.
> Mean: $\dfrac{2 + 4 + 6 + 8}4 = 5$. Distances: $-3, -1, 1, 3$. Squares: $9, 1, 1, 9$. Sum: $20$.
> {{np.var}} divides by $N = 4$: $\dfrac{20}4 = 5.0$. This is the maximum-likelihood estimate.
> {{torch.var}} divides by $N - 1 = 3$: $\dfrac{20}3 \approx 6.67$. This is the unbiased estimate.`,
  },
  {
    id: "l10-curse", lecture: 10, section: "l10/density", points: 2,
    prompt: r`A histogram density estimate uses 10 bins per feature on $D = 6$ features, with 1000 training samples. At least what fraction of the cells is empty?`,
    options: ["0%", "10%", "90%", "99.9%", "it depends on the data only"],
    answer: 3,
    explain: r`Count the cells, then ask how many of them can contain a sample.
> 10 bins for each of 6 features: $10^6 = 1{,}000{,}000$ cells.
> 1000 samples can fill at most 1000 cells, and that only if no two land in the same one.
> Filled: at most $\dfrac{1000}{1{,}000{,}000} = 0.1\%$. So at least $99.9\%$ are empty.
This is the curse of dimensionality: the number of cells grows exponentially with the number of features, and the data can't keep up.`,
  },
  {
    id: "l10-cov", lecture: 10, section: "l10/gaussian", points: 2,
    prompt: r`A 2-D Gaussian has $\boldsymbol\Sigma = \begin{bmatrix}4 & 0\\ 0 & 1\end{bmatrix}$. What do its curves of equal density look like?`,
    options: ["circles", "ellipses twice as long along x₁ as along x₂, axis-aligned", "ellipses four times as long along x₁, axis-aligned", "ellipses tilted at 45°", "ellipses twice as long along x₂"],
    answer: 1,
    explain: r`For a diagonal covariance matrix, the diagonal holds the variance of each feature. The width of the ellipse goes with the standard deviation, which is the square root.
> Along $x_1$: variance 4, standard deviation $\sqrt4 = 2$.
> Along $x_2$: variance 1, standard deviation $\sqrt1 = 1$.
> So the ellipses are twice as long along $x_1$.
> The entries off the diagonal are 0: the features don't vary together, so the ellipses are not tilted.
Trap: "four times" uses the variance and forgets the square root.`,
  },
  {
    id: "l10-bias-var", lecture: 10, section: "l10/bias-variance", points: 2,
    prompt: r`Data sets of $N = 3$ samples are drawn from a Gaussian with variance $\sigma^2 = 9$. On average over the data sets, what is the maximum-likelihood variance $\frac1N\sum_n(x_n - \hat\mu)^2$?`,
    options: ["3", "4.5", "6", "9", "13.5"],
    answer: 2,
    explain: r`The maximum-likelihood variance is too small on average. It measures distances to the sample mean, and the sample mean is by construction as close as possible to those same samples.
> How much too small: its average is $\dfrac{N - 1}N\sigma^2$.
> Numbers: $\dfrac{3 - 1}3\cdot9 = \dfrac23\cdot9 = 6$.
Dividing by $N - 1 = 2$ instead of $N = 3$ repairs this exactly: the average is then 9. That is called Bessel's correction.`,
  },
  {
    id: "l10-coord", lecture: 10, section: "l10/kmeans-derivation", points: 2,
    prompt: r`Which statement about K-means is true?`,
    options: [
      "Each iteration can increase J, but it decreases on average",
      "No step increases J, but the result may be a local minimum that depends on the start",
      "It always finds the global minimum of J",
      "It minimizes J by gradient descent on the assignments",
      "The best K is the one with the lowest final J",
    ],
    answer: 1,
    explain: r`Look at what each of the two steps does to $J$, the sum of squared distances to the assigned centroids.
> Assign: every point goes to its nearest centroid. No distance gets larger, so $J$ falls or stays the same.
> Update: the mean is the point with the smallest sum of squared distances to the cluster. So again $J$ falls or stays the same.
> $J$ therefore never rises, but the algorithm can stop in a solution that isn't the best one. Which one depends on the start, so we run it several times and keep the lowest $J$.
Trap: the lowest $J$ doesn't tell you the best $K$. More centroids always bring $J$ down, to 0 when every point has its own.`,
  },
  // ---------------------------------------------------------------- Lecture 11
  {
    id: "l11-sample-copy", lecture: 11, section: "l11/em", points: 2, sample: true,
    prompt: r`EM fits a GMM to $N$ samples until it converges: one more iteration would change no parameter. We now copy every sample, so the dataset holds each sample twice ($2N$ samples), and run one more EM iteration from the converged parameters. Which statement is true?`,
    options: ["No parameter changes", "Each copy gets half of its original's responsibility", r`Every covariance matrix $\boldsymbol\Sigma_k$ halves`, r`Every mixing coefficient $\pi_k$ halves`, r`Every mixing coefficient $\pi_k$ doubles`],
    answer: 0,
    explain: r`Check what doubling the data does to each M-step formula. All of them are weighted averages.
> A copy has the same position, so it gets the same responsibilities as its original.
> $N_k$ is the sum of responsibilities for component $k$. Every term appears twice, so $N_k$ doubles.
> Mean: $\dfrac1{N_k}\sum_n\gamma_{n,k}\,\mathbf x_n$. The sum doubles and $N_k$ doubles, so the 2 cancels. The covariance works the same way.
> Mixing coefficient: $\pi_k = \dfrac{N_k}N$. Both double, so the 2 cancels again.
So nothing changes. An average doesn't change when you count everything twice.`,
  },
  {
    id: "l11-sample-kde", lecture: 11, section: "l11/parzen", points: 3, sample: true,
    prompt: r`Parzen windows with a Gaussian kernel of standard deviation $h = 1$ estimate a density from the samples 1, 2 and 6: a bump of height ≈ 0.23 near 1.5 and one of ≈ 0.13 at 6. A fourth sample, $x = 10$, joins them. What does the new estimate look like? (On the slide this was a figure question with five panels.)`,
    options: [
      "Old bumps unchanged; a new bump at 10, as high as the old one at 6",
      "One wide hill over all four samples",
      "Old bumps shrink to 3/4 of their height; a new bump at 10, as high as the one at 6",
      "Old bumps unchanged; a new bump at 10, lower than the one at 6",
      "Old bumps shrink; a new bump at 10, the highest of all",
    ],
    answer: 2,
    explain: r`The estimate is the average of one bump per sample, so each of the $N$ samples gets the weight $\tfrac1N$.
> The peak of one Gaussian kernel with $h = 1$ is $\dfrac1{\sqrt{2\pi}} \approx 0.40$.
> With 3 samples, a bump made by a single sample has height $\tfrac13\cdot0.40 \approx 0.13$. ✓ This matches the bump at 6.
> With 4 samples the weight becomes $\tfrac14$. Every old bump shrinks to $\dfrac{1/4}{1/3} = \tfrac34$ of its height.
> The bumps at 6 and at 10 each belong to one sample, so both have height $\tfrac14\cdot0.40 \approx 0.10$.
Why the old bumps must shrink: the total area under a density is always 1, and the new bump needs its share.`,
  },
  {
    id: "l11-sample-classify", lecture: 11, section: "l11/gmm-practice", points: 3, sample: true,
    prompt: r`Which expression, put in place of {{...}}, makes {{classify}} return the class with the largest $p(\mathbf x\mid y_k)P(y_k)$ for every test input?`,
    code: r`import numpy as np
from sklearn.mixture import GaussianMixture as GMM

def classify(X, y, X_new):                 # labels y in {0, 1}
    gmms = [GMM(3).fit(X[y == k]) for k in (0, 1)]
    prior = np.bincount(y) / len(y)        # P(y_k)
    # ll[n, k] = ln p(x_n | y_k) for test input n
    ll = np.stack([g.score_samples(X_new) for g in gmms], axis=1)
    return np.argmax(..., axis=1)`,
    options: ["ll", "ll + prior", "ll * prior", "ll + np.log(prior)", "np.exp(ll) + prior"],
    answer: 3,
    explain: r`We want the class with the largest $p(\mathbf x\mid y_k)\,P(y_k)$, but {{ll}} holds the logarithm of the first factor.
> Taking the log doesn't change which class is largest, because the log always increases.
> $\ln\left(p\cdot P\right) = \ln p + \ln P$: the log of a product is the sum of the logs.
> $\ln p$ is {{ll}}, and $\ln P$ is {{np.log(prior)}}. So the line needs {{ll + np.log(prior)}}.
Trap: {{ll + prior}} adds a log to a plain probability, which means nothing. {{ll}} alone ignores that one class may be more common.`,
  },
  {
    id: "l11-sample-uniform", lecture: 11, section: "l11/bayesian", points: 4, sample: true,
    prompt: r`The samples 3, 5 and 10 come i.i.d. from a 1-D Gaussian with unknown mean $\mu$ and known variance $\sigma^2 = 4$. Prior knowledge: $\mu$ lies between 0 and 4, every value equally likely ($p(\mu) = 1/4$ on $[0, 4]$, 0 otherwise). Where does the posterior $p(\mu\mid\mathbf X)$ have its peak?`,
    options: [r`$\mu = 2$`, r`$\mu = 4$`, r`$\mu = 5$`, r`$\mu = 6$`, r`every $\mu\in[0, 4]$`],
    answer: 1,
    explain: r`The posterior is proportional to likelihood × prior. Look at each factor on its own.
> Likelihood: for a Gaussian it is highest at the sample mean, $\dfrac{3 + 5 + 10}3 = 6$, and it falls off on both sides.
> Prior: $\tfrac14$ between 0 and 4, and 0 everywhere else.
> Outside $[0, 4]$ the product is 0, so $\mu = 6$ is impossible.
> Inside $[0, 4]$ the prior is constant, so only the likelihood matters. It rises all the way towards 6, so it is highest at the right end: $\mu = 4$.
Trap: 5 would be halfway between the prior's edge and the data. A flat prior doesn't pull; it only cuts off.`,
  },
  {
    id: "l11-resp", lecture: 11, section: "l11/em", points: 3,
    prompt: r`A 1-D mixture has $\pi_1 = \pi_2 = \tfrac12$, $\mu_1 = 0$, $\mu_2 = 4$ and $\sigma_1^2 = \sigma_2^2 = 2$. What is the responsibility of component 1 for $x = 1$? ($e^2\approx7.4$)`,
    options: ["0.12", "0.50", "0.75", "0.88", "1.00"],
    answer: 3,
    explain: r`The responsibility is this component's share of the total density at $x$. A Gaussian's height at $x$ goes with $e^{-(x - \mu)^2/(2\sigma^2)}$.
> Both components have the same weight and the same variance, so everything in front of the exponentials is equal and cancels.
> Component 1: $-\dfrac{(1 - 0)^2}{2\cdot2} = -\dfrac14$.
> Component 2: $-\dfrac{(1 - 4)^2}{2\cdot2} = -\dfrac94$.
> Component 1 is larger by the factor $\dfrac{e^{-1/4}}{e^{-9/4}} = e^{-\frac14 + \frac94} = e^2 \approx 7.4$.
> Share: $\dfrac{7.4}{7.4 + 1} \approx 0.88$.
Trap: 0.75 splits by distance (3 against 1). The Gaussian uses the exponential of the squared distance.`,
  },
  {
    id: "l11-mstep", lecture: 11, section: "l11/em", points: 3,
    prompt: r`After an E step, component 1 has the responsibilities 1, 1/2, 1/2, 0 for the points 0, 2, 4, 10. What are its new mean and mixing coefficient?`,
    options: [r`$\mu_1 = 0.75,\ \pi_1 = 0.5$`, r`$\mu_1 = 1.5,\ \pi_1 = 0.5$`, r`$\mu_1 = 2,\ \pi_1 = 0.75$`, r`$\mu_1 = 1.5,\ \pi_1 = 0.25$`, r`$\mu_1 = 4,\ \pi_1 = 0.5$`],
    answer: 1,
    explain: r`The M step computes weighted averages. The weights are the responsibilities $\gamma_n$.
> Effective number of points: $N_1 = 1 + \tfrac12 + \tfrac12 + 0 = 2$.
> Weighted sum of the points: $1\cdot0 + \tfrac12\cdot2 + \tfrac12\cdot4 + 0\cdot10 = 0 + 1 + 2 + 0 = 3$.
> Mean: $\mu_1 = \dfrac3{N_1} = \dfrac32 = 1.5$.
> Mixing coefficient: $\pi_1 = \dfrac{N_1}N = \dfrac24 = 0.5$.
Trap: dividing the sum by $N = 4$ gives 0.75. The mean must be divided by the weights that were actually used, $N_1$.`,
  },
  {
    id: "l11-params", lecture: 11, section: "l11/gmm", points: 2,
    prompt: r`How many free parameters does a GMM with $K = 4$ components and full covariance matrices have in $D = 2$ dimensions?`,
    options: ["20", "23", "24", "27", "28"],
    answer: 1,
    explain: r`Count what has to be learned for each kind of parameter, with $K = 4$ components in $D = 2$ dimensions.
> Weights: 4 numbers, but they must sum to 1. Once 3 are known, the last one is fixed: $3$.
> Means: 2 coordinates for each component: $4\cdot2 = 8$.
> Covariances: a $2\times2$ matrix has 4 entries, but the two off the diagonal are equal. That leaves 3 per component: $4\cdot3 = 12$.
> Total: $3 + 8 + 12 = 23$.
Trap: 24 forgets that the weights sum to 1. 27 counts 4 numbers per covariance matrix.`,
  },
  {
    id: "l11-estep-code", lecture: 11, section: "l11/em", points: 2,
    prompt: r`{{w}} has shape (N, K), with {{w[n, k]}} $= \pi_k\,\mathcal N(x_n\mid\mu_k,\sigma_k^2)$. Which line computes the responsibilities?`,
    options: ["g = w / w.sum()", "g = w / w.sum(axis=0, keepdims=True)", "g = w / w.sum(axis=1, keepdims=True)", "g = w / w.sum(axis=1)", "g = (w == w.max(axis=1, keepdims=True))"],
    answer: 2,
    explain: r`The responsibilities of one point say how it is shared between the components, so they must sum to 1 for each point.
> Each row of {{w}} is one point, and each column is one component.
> To make a row sum to 1, divide it by its own sum. Summing along a row is {{axis=1}}.
> {{keepdims=True}} keeps the sums as a column of shape (N, 1). NumPy then divides every row by its own sum.
> Without it the sums have shape (N,). NumPy would line that up with the K columns, which is wrong or raises an error.
Trap: (E) gives 1 to the largest component and 0 to the others. That is the hard assignment of K-means.`,
  },
  {
    id: "l11-map", lecture: 11, section: "l11/bayesian", points: 3,
    prompt: r`The samples 2 and 4 come from $\mathcal N(\mu, 1)$. The prior is $p(\mu) = \mathcal N(\mu\mid0, 1)$. What are the maximum-likelihood and the MAP estimates of $\mu$?`,
    options: ["MLE 3, MAP 3", "MLE 3, MAP 1.5", "MLE 2, MAP 3", "MLE 3, MAP 2", "MLE 3, MAP 0"],
    answer: 3,
    explain: r`The MLE uses only the data. MAP also uses the prior.
> MLE of a Gaussian mean: the average, $\dfrac{2 + 4}2 = 3$.
> MAP: minimize (data term) + (prior term) $= \tfrac12(2 - \mu)^2 + \tfrac12(4 - \mu)^2 + \tfrac12(0 - \mu)^2$.
> The prior term looks exactly like one more data point at 0, because its variance is the same as the data's.
> So the best $\mu$ is the average of three points: $\dfrac{0 + 2 + 4}3 = 2$.
The prior says "probably near 0", and it pulls the estimate from 3 to 2.`,
  },
  {
    id: "l11-prior-width", lecture: 11, section: "l11/bayesian", points: 2,
    prompt: r`MAP estimation uses the prior $\mathcal N(\boldsymbol\theta\mid\mathbf 0, \sigma_0^2\mathbf I)$. What happens when $\sigma_0^2$ is made much smaller?`,
    options: ["Weaker regularization; the estimate approaches the MLE", "Stronger regularization; the parameters are pulled towards 0", "Nothing; the prior only affects the evidence", "The parameters grow", "The likelihood changes"],
    answer: 1,
    explain: r`MAP adds $-\ln p(\boldsymbol\theta)$ to the loss. Work out what that is for this prior.
> For a Gaussian around 0 with variance $\sigma_0^2$: $-\ln p(\boldsymbol\theta) = \dfrac1{2\sigma_0^2}\|\boldsymbol\theta\|^2 + \text{constant}$.
> Compare it with the L2 penalty $\dfrac\lambda2\|\boldsymbol\theta\|^2$: they are equal for $\lambda = \dfrac1{\sigma_0^2}$.
> A smaller $\sigma_0^2$ gives a larger $\lambda$: a stronger pull towards 0.
In words: a narrow prior says "I am sure the parameters are near 0", so the data has to work harder to move them.`,
  },
  {
    id: "l11-box", lecture: 11, section: "l11/parzen", points: 2,
    prompt: r`Parzen windows with a box kernel of width $h = 4$ on the samples 1, 2, 3, 8, 9. What is $\hat p(2)$?`,
    options: ["0.15", "0.20", "0.60", "0.75", "3"],
    answer: 0,
    explain: r`Box kernel: count the samples inside a window of width $h$ around $x$, then turn the count into a density.
> The window around 2 with width 4 reaches from $2 - 2 = 0$ to $2 + 2 = 4$.
> Samples inside: 1, 2 and 3. That is 3 of the 5.
> Fraction inside: $\tfrac35 = 0.6$. This is a probability.
> Density is probability per unit of length, so divide by the width: $\dfrac{0.6}4 = 0.15$.
Trap: 0.60 stops before dividing by the width.`,
  },
  {
    id: "l11-width", lecture: 11, section: "l11/parzen", points: 2,
    prompt: r`As the kernel width $h$ of a Parzen estimate shrinks towards 0, what happens to the log-likelihood?`,
    options: [
      "Training and held-out both rise",
      "Training and held-out both fall",
      "Training rises without limit; held-out falls",
      "Training falls; held-out rises",
      "Neither changes, because the area stays 1",
    ],
    answer: 2,
    explain: r`Imagine the bumps getting narrower. The area of each stays the same, so they also get higher.
> Training points: each one sits exactly on top of its own bump. The bump's height grows like $\tfrac1h$, so their density grows without limit, and so does the log-likelihood.
> Held-out points: they lie between the bumps. As the bumps get narrower, the density there goes to 0, and its logarithm falls.
This is overfitting: the estimate says "only exactly the points I have seen are possible". So choose $h$ by the score on held-out data.`,
  },
  {
    id: "l11-spike", lecture: 11, section: "l11/gmm-practice", points: 2,
    prompt: r`EM on a two-component GMM is run from two starts. Run A ends with log-likelihood −9.9 and two broad components. Run B ends with −0.6, and one component has standard deviation $10^{-6}$ on a single point. Which do you keep?`,
    options: ["B: a higher likelihood is always better", "A: B is a singularity, rewarded only because a density can grow without bound", "B: its variance is smaller, so it is more certain", "Average the parameters of both", "Neither: EM must have decreased the likelihood"],
    answer: 1,
    explain: r`A higher likelihood is usually better, but here it is an accident.
> A Gaussian's peak has height $\dfrac1{\sigma\sqrt{2\pi}}$. For $\sigma = 10^{-6}$ that is about 400,000.
> A component with such a tiny $\sigma$ on one training point makes that single point extremely "likely".
> The other component covers the remaining points, so nothing punishes the trick. With $\sigma \to 0$ the likelihood would even go to infinity.
> But the spike says nothing about new data. So keep run A.
This is called a singularity. A minimum variance or a prior prevents it.`,
  },
  // ---------------------------------------------------------------- Labs 6–8
  {
    id: "lab6-runs", lecture: 2, section: "labs/hyperparameter-search", points: 2,
    prompt: r`{{GridSearchCV(model, {"lr": [0.01, 0.1, 1], "H": [16, 64]}, cv=5).fit(X, y)}} with the default {{refit=True}}. How many times is the model trained?`,
    options: ["6", "11", "30", "31", "15"],
    answer: 3,
    explain: r`Count the combinations, then the training runs for each.
> Grid: 3 values of {{lr}} times 2 values of {{H}} gives $3\cdot2 = 6$ combinations.
> {{cv=5}} means 5-fold cross-validation: each combination is trained 5 times, each time with a different fifth held out. $6\cdot5 = 30$ runs.
> {{refit=True}}: at the end the best combination is trained once more, on all the data. $30 + 1 = 31$.`,
  },
  {
    id: "lab6-test", lecture: 2, section: "labs/hyperparameter-search", points: 2,
    prompt: r`After a random search over 32 trials, the best validation error is 3.2% and the test error of that model, measured once, is 3.8%. What is the most likely explanation?`,
    options: [
      "The best of many noisy validation scores is optimistic; the test error is the honest estimate",
      "The model is underfitting",
      "There is a bug: the two must be equal",
      "The test set is too large",
      "The search should have used the test set to select",
    ],
    answer: 0,
    explain: r`Every validation error is the true error plus some luck, good or bad.
> With 32 trials, some models are lucky and score better than they really are.
> Picking the lowest error prefers the lucky ones. So the winning number is, on average, too good.
> The test set played no part in the choice, so its error has no such bonus. 3.8% is the honest number.
Trap: choosing with the test set would only move the problem there. Then the test error would be too good as well.`,
  },
  {
    id: "lab7-gpu", lecture: 6, section: "labs/gpus", points: 2,
    prompt: r`A student times a GPU layer with {{timeit}} without calling {{torch.cuda.synchronize()}} and gets an implausibly small time. Why?`,
    options: [
      "GPU calls are asynchronous: the call returns once the work is queued, not when it is done",
      "The GPU caches the result of the first call",
      "timeit measures CPU time only",
      "synchronize makes the GPU faster",
      "The layer was not moved to the GPU",
    ],
    answer: 0,
    explain: r`Python and the GPU work side by side.
> When you call a GPU layer, Python only puts the job into a queue and continues at once. The GPU works on it in the background.
> If you stop the clock right after the call, you have measured how long queueing took, not the computation.
> {{torch.cuda.synchronize()}} waits until the GPU has finished. Call it before stopping the clock.
The first call is also slower, because it loads code and reserves memory. So run the layer once before you time it.`,
  },
];
