// Mock-midterm question pool, in the real exam's format: five options, exactly
// one correct, no calculator needed. Text supports $math$ and {{code}}.

export type FigureId = "early-stopping" | "learning-rate" | "arrows" | "zigzag";

export type ExamQuestion = {
  id: string;
  lecture: number;
  /** Section to revisit, "lectureId/sectionId". */
  section: string;
  points: number;
  /** Bonus questions (extra lectures): add points, never count toward the 90. */
  bonus?: boolean;
  /** One of the three example questions from the Lecture 5 handout. */
  sample?: boolean;
  prompt: string;
  code?: string;
  figure?: FigureId;
  options: [string, string, string, string, string];
  answer: number;
  explain: string;
};

const r = String.raw;

export const examPool: ExamQuestion[] = [
  // ---------------- The three examples from the handout ----------------
  {
    id: "sample-1", lecture: 3, section: "l3/logistic-train", points: 2, sample: true,
    prompt: r`Logistic regression $\hat y = \sigma(w_1x_1 + w_2x_2 + b)$ predicts $\hat y = 0.2$ for a training example $\mathbf x = (2, -1)^\top$ with label $y = 1$. One gradient descent step on this example's binary cross-entropy, with a small positive learning rate, changes $w_1$, $w_2$ and $b$. In which directions?`,
    options: [
      r`$w_1$ decreases, $w_2$ increases and $b$ decreases`,
      r`$w_1$, $w_2$ and $b$ all increase`,
      r`$w_1$ increases, $w_2$ decreases and $b$ increases`,
      r`$w_1$ increases, $w_2$ decreases and $b$ does not change`,
      r`$w_1$, $w_2$ and $b$ all decrease`,
    ],
    answer: 2,
    explain: r`Gradient descent moves every parameter against its gradient, so we only need the sign of each gradient.
> For logistic regression with cross-entropy, the gradient of one example is (prediction − label) × input: $(\hat y - y)\,\tilde{\mathbf x}$. Here $\tilde{\mathbf x} = (2, -1, 1)$: the two features, then a 1 for the bias.
> The error is $\hat y - y = 0.2 - 1 = -0.8$. It is negative because the prediction is too low.
> Multiply it by each input: $-0.8\cdot2 = -1.6$ for $w_1$, $-0.8\cdot(-1) = +0.8$ for $w_2$, $-0.8\cdot1 = -0.8$ for $b$.
> The update is $\theta \leftarrow \theta - \eta\cdot\text{gradient}$. Subtracting a negative number increases a parameter, so $w_1$ and $b$ go up. Subtracting a positive number lowers it, so $w_2$ goes down.
Check: we want a higher prediction. Raising $w_1$ helps because $x_1 = 2$ is positive; lowering $w_2$ helps because $x_2 = -1$ is negative.`,
  },
  {
    id: "sample-2", lecture: 5, section: "l5/regularization", points: 2, sample: true, figure: "arrows",
    prompt: "A classifier must sort 9 × 9 images of arrows into four classes (shown). Which random augmentation keeps every label correct?",
    options: ["A horizontal flip", "A shift by one pixel in a random direction", "A vertical flip", "A rotation by 90 degrees", "A rotation by 180 degrees"],
    answer: 1,
    explain: r`An augmentation is safe only if the correct label is still correct afterwards. Here the label is the direction the arrow points in.
> A horizontal flip swaps left and right: a "left" arrow becomes a "right" arrow, but keeps the label "left".
> A vertical flip does the same to up and down.
> Rotating by 90° or 180° changes the direction of every arrow.
> A shift moves the arrow to another place, but it still points the same way. The arrows also leave a one-pixel border, so a one-pixel shift cuts nothing off.
So only the shift keeps every label correct.`,
  },
  {
    id: "sample-3", lecture: 3, section: "l3/multiclass", points: 2, sample: true,
    prompt: r`A 10-class classifier starts with weights close to 0. Before any training step, on a batch of 100 examples, this prints 230.26 where about $\ln 10 \approx 2.30$ was expected. What explains the printed value?`,
    code: r`Y_hat = torch.softmax(logits, dim=1)       # logits (100, 10)
loss = -torch.sum(Y * torch.log(Y_hat))     # Y one-hot (100, 10)
print(loss.item())                           # 230.26`,
    options: [
      "{{torch.log}} is natural, base 10 is needed",
      "Near-zero weights give one-hot outputs",
      "The learning rate is too large",
      r`The sum runs over the 100 examples too: no $1/N$`,
      "{{Y}} should be {{1 - Y}}",
    ],
    answer: 3,
    explain: r`Work out what one example's loss should be, then compare it with the printed number.
> Weights close to 0 give logits close to 0. Softmax turns equal logits into equal probabilities: $\hat y_k = \dfrac{e^0}{10\,e^0} = \dfrac1{10}$.
> The cross-entropy of one example is $-\ln$ of the probability of the correct class: $-\ln\dfrac1{10} = \ln 10 \approx 2.3026$.
> {{torch.sum}} adds up everything, so it also adds the 100 examples: $100\cdot2.3026 = 230.26$, exactly what was printed.
> The loss should be the average over the examples, so it needs a division by $N = 100$.
Trap: the learning rate can't be the cause, because no training step has happened yet.`,
  },

  // ---------------- Lecture 1 ----------------
  {
    id: "l1-1", lecture: 1, section: "l1/pipeline", points: 2,
    prompt: "A model reaches 99% accuracy, measured on the same examples it was trained on. What can you conclude about its performance on new data?",
    options: [
      "It will also be about 99%",
      "It will be exactly 1% lower",
      "Nothing reliable: performance on seen examples overestimates generalization",
      "It must be overfitting",
      "It must be underfitting",
    ],
    answer: 2,
    explain: r`The question is what a score on training examples tells you about new examples.
> A model that learned the real pattern scores high on the training examples.
> A model that only memorized the training examples also scores high on them.
> Both give 99%, so this number can't tell them apart. You need examples the model has never seen: a test set.
Trap: "it must be overfitting" also claims too much. It may or may not be; we can't tell from this number.`,
  },
  {
    id: "l1-2", lecture: 1, section: "l1/model-mse", points: 2,
    prompt: r`Predictions $\hat{\mathbf y} = (1, 2, 3)$, labels $\mathbf y = (1, 2, 5)$. What is the MSE?`,
    options: [r`$4/3$`, r`$2/3$`, r`$2$`, r`$4$`, r`$1/3$`],
    answer: 0,
    explain: r`MSE means mean squared error: take the errors, square them, average them.
> Errors (label − prediction): $1-1 = 0$, $\ 2-2 = 0$, $\ 5-3 = 2$.
> Squares: $0,\ 0,\ 4$.
> Average over the $N = 3$ examples: $\dfrac{0+0+4}{3} = \dfrac43$.
Trap: $\tfrac23$ forgets to square the error, and $4$ forgets to divide by $N$.`,
  },
  {
    id: "l1-3", lecture: 1, section: "l1/classification-metrics", points: 2,
    prompt: "What does this print?",
    code: r`import numpy as np
P = np.array([[0.1, 0.9],
              [0.8, 0.2],
              [0.6, 0.4]])
y = np.array([1, 1, 0])
print((P.argmax(axis=1) == y).mean())`,
    options: ["0.333…", "0.5", "0.666…", "1.0", "0.0"],
    answer: 2,
    explain: r`Read the expression from the inside out.
> {{P.argmax(axis=1)}} looks along each row and returns the position of the largest value. Row 0: 0.9 is at position 1. Row 1: 0.8 is at position 0. Row 2: 0.6 is at position 0. Result: $(1, 0, 0)$.
> {{== y}} compares this with $y = (1, 1, 0)$ entry by entry: True, False, True.
> {{.mean()}} counts True as 1 and False as 0: $\dfrac{1+0+1}{3} = 0.666\ldots$
This is the accuracy: the fraction of correct predictions.`,
  },
  {
    id: "l1-4", lecture: 1, section: "l1/classification-metrics", points: 3,
    prompt: r`A classifier puts probability $1$, $\tfrac12$ and $\tfrac14$ on the correct class of three examples. What is the categorical cross-entropy (mean over examples)?`,
    options: [r`$\ln 2$`, r`$\ln 4$`, r`$\tfrac13\ln 2$`, r`$3\ln 2$`, r`$0$`],
    answer: 0,
    explain: r`Cross-entropy takes $-\ln$ of the probability given to the correct class, then averages over the examples.
> Example 1: $-\ln 1 = 0$.
> Example 2: $-\ln\tfrac12 = \ln 2$, because $-\ln\tfrac1a = \ln a$.
> Example 3: $-\ln\tfrac14 = \ln 4 = \ln 2^2 = 2\ln 2$.
> Average: $\dfrac{0 + \ln2 + 2\ln2}{3} = \dfrac{3\ln 2}{3} = \ln 2$.
No calculator needed: write every probability as a power of 2, and the logs combine.`,
  },
  {
    id: "l1-5", lecture: 1, section: "l1/pipeline", points: 2,
    prompt: "Which task is unsupervised learning?",
    options: [
      "Predicting house prices from labelled sales",
      "Classifying emails as spam using labelled emails",
      "Grouping news articles into topics without any labels",
      "Learning to play a game from rewards",
      "Predicting tomorrow's temperature from past labelled data",
    ],
    answer: 2,
    explain: r`Ask one question: do the training examples come with the right answers (labels)?
> Labelled sales, labelled emails and labelled temperatures: yes. That is supervised learning.
> Learning a game from rewards: there are no labels, but there is feedback from playing. That is reinforcement learning.
> Grouping articles without labels: nothing tells the model what the right group is. That is unsupervised learning; this kind is called clustering.`,
  },
  {
    id: "l1-6", lecture: 1, section: "l1/naive-training", points: 2,
    prompt: r`Lecture 1's probe-and-step loop tries $+\delta$, $0$ or $-\delta$ for each parameter and evaluates every combination except "no change". How many loss evaluations per step for $P = 4$ parameters?`,
    options: ["80", "81", "8", "16", "12"],
    answer: 0,
    explain: r`Count the combinations.
> Each parameter has 3 choices: $+\delta$, $0$ or $-\delta$.
> The choices are independent, so they multiply: $3\cdot3\cdot3\cdot3 = 3^4 = 81$ combinations for 4 parameters.
> One combination changes nothing (all zeros), and we skip it: $81 - 1 = 80$.
In general there are $3^P - 1$. This grows so fast with $P$ that we use the gradient instead.`,
  },

  // ---------------- Lecture 2 ----------------
  {
    id: "l2-1", lecture: 2, section: "l2/hyperparams", points: 3, figure: "early-stopping",
    prompt: "The figure shows the training and validation loss of a network. With early stopping, which parameters do you keep?",
    options: [
      "Those after epoch 100, where the training loss is lowest",
      "Those around epoch 40, where the validation loss is lowest",
      "Those after epoch 1",
      "Those where training and validation loss are furthest apart",
      "Those around epoch 40, where the training loss is lowest",
    ],
    answer: 1,
    explain: r`We want the parameters that work best on new data. The validation loss estimates that; the training loss doesn't.
> Up to about epoch 40 both losses fall: the network is still learning something that carries over to new data.
> After epoch 40 the training loss keeps falling, but the validation loss rises. The network now fits details of the training set only: overfitting.
> So the best point is the minimum of the validation loss, around epoch 40. Early stopping keeps the parameters from there.
Trap: one option has the right epoch with the wrong reason. The training loss is not lowest at epoch 40; it is lowest at the end.`,
  },
  {
    id: "l2-2", lecture: 2, section: "l2/gd", points: 3,
    prompt: r`Gradient descent on $J(\theta) = \theta^2$ with $\theta_0 = 1$ and learning rate $\eta = 1$. What happens?`,
    options: [
      "It converges to 0 in one step",
      "It oscillates between 1 and −1 forever",
      "It diverges to infinity",
      "It converges slowly to 0",
      "It stays at 1",
    ],
    answer: 1,
    explain: r`Write out the update and look at what it does to $\theta$.
> The derivative of $\theta^2$ is $2\theta$.
> The update is $\theta \leftarrow \theta - \eta\cdot2\theta$. With $\eta = 1$: $\theta - 2\theta = -\theta$.
> So every step just flips the sign: $1 \to -1 \to 1 \to -1 \to \dots$ The size stays 1 forever.
In general each step multiplies $\theta$ by $1 - 2\eta$. With $\eta = 0.5$ that is 0 (done in one step); with $\eta > 1$ its size is above 1, so $\theta$ grows and the method diverges.`,
  },
  {
    id: "l2-3", lecture: 2, section: "l2/gd", points: 2, figure: "learning-rate",
    prompt: "The same model is trained three times with different learning rates (curves P, Q, R). Which ordering of the learning rates is most plausible?",
    options: [
      r`$\eta_P > \eta_Q > \eta_R$`,
      r`$\eta_R > \eta_Q > \eta_P$`,
      r`$\eta_Q > \eta_R > \eta_P$`,
      r`$\eta_P > \eta_R > \eta_Q$`,
      "All three are equal; only the initialization differs",
    ],
    answer: 1,
    explain: r`Match each curve to what a learning rate does.
> P goes down, but very slowly. The steps are in the right direction and tiny: the learning rate is too small.
> Q drops quickly and then settles: a good learning rate.
> R goes up and swings. The steps are so long that they jump over the minimum and land higher on the other side: the learning rate is too large.
So from largest to smallest: $\eta_R > \eta_Q > \eta_P$.`,
  },
  {
    id: "l2-4", lecture: 2, section: "l2/sgd", points: 2,
    prompt: "Minibatch SGD with N = 600 training examples, batch size B = 20, for 5 epochs. How many parameter updates?",
    options: ["150", "30", "3000", "120", "600"],
    answer: 0,
    explain: r`One minibatch gives one parameter update. One epoch is one pass over all the examples.
> Minibatches per epoch: $N/B = 600/20 = 30$, so 30 updates per epoch.
> Five epochs: $5\cdot30 = 150$ updates.
Trap: 30 is only one epoch. 3000 is $5\cdot600$, the number of examples looked at, not the number of updates.`,
  },
  {
    id: "l2-5", lecture: 2, section: "l2/momentum", points: 3,
    prompt: r`Momentum $\mathbf v_{t+1} = \rho\mathbf v_t - \eta\nabla J(\theta_t)$, $\theta_{t+1} = \theta_t + \mathbf v_{t+1}$ with $\rho = 0.5$, $\eta = 1$, $v_0 = 0$, $\theta_0 = 10$. The gradient is $2$ at both steps. What is $\theta_2$?`,
    options: ["5", "6", "7", "8", "4"],
    answer: 0,
    explain: r`Momentum keeps a velocity $v$. Each step computes the new velocity first, then moves by it.
> Step 1, velocity: $v_1 = 0.5\cdot0 - 1\cdot2 = -2$.
> Step 1, move: $\theta_1 = 10 + (-2) = 8$.
> Step 2, velocity: half of the old velocity is kept, $v_2 = 0.5\cdot(-2) - 1\cdot2 = -1 - 2 = -3$.
> Step 2, move: $\theta_2 = 8 + (-3) = 5$.
Trap: plain gradient descent moves by $-2$ twice and ends at 6. The extra $-1$ is the part of the first step that momentum remembers.`,
  },
  {
    id: "l2-6", lecture: 2, section: "l2/adam", points: 3,
    prompt: r`Which statement about Adam (as on the slides, without bias correction, $\epsilon \approx 0$) is true?`,
    options: [
      "Adam needs full-batch gradients",
      "Two parameters whose gradients differ by a constant factor get steps of the same size",
      r`$\beta_2$ controls the update direction`,
      "Adam has no learning rate",
      "Adam uses second derivatives (the Hessian)",
    ],
    answer: 1,
    explain: r`Look at Adam's step for one parameter: $\eta\,\dfrac{v}{\sqrt s}$. Here $v$ is a running average of the gradient $g$, and $s$ is a running average of $g^2$.
> Suppose one parameter's gradients are always $c$ times as large as another's (with $c > 0$).
> Then its $v$ is $c$ times as large, because $v$ averages $g$.
> Its $s$ is $c^2$ times as large, because $s$ averages $g^2$. So $\sqrt s$ is $c$ times as large.
> In $\dfrac{v}{\sqrt s}$ the factor $c$ is on top and at the bottom, and it cancels. Both parameters get steps of the same size.
The other statements are wrong: the direction comes from $v$ (decay rate $\beta_1$), not from $\beta_2$. Adam does have a learning rate, works with minibatches, and uses only first derivatives.`,
  },
  {
    id: "l2-7", lecture: 2, section: "l2/hyperparams", points: 2,
    prompt: "A student tries 20 learning rates, picks the one with the best test accuracy, and reports that test accuracy. What is wrong?",
    options: [
      "Nothing; that is the standard procedure",
      "The reported accuracy is likely too optimistic: the test set was used for model selection",
      "20 learning rates are too few",
      "The training loss should have been used instead",
      "The learning rate is not a hyperparameter",
    ],
    answer: 1,
    explain: r`The test set is there to give an honest estimate for new data. That only works if it played no part in any choice.
> Each of the 20 models has a test accuracy that is partly luck.
> Picking the highest one also picks the luckiest one, so the reported number is too high on average.
> The fix: use a separate validation set to pick the learning rate, then measure the test accuracy once, at the very end.`,
  },
  {
    id: "l2-8", lecture: 2, section: "l2/sgd", points: 2,
    prompt: "What does this print?",
    code: r`import numpy as np
rng = np.random.default_rng(0)
steps = 0
for epoch in range(3):
    perm = rng.permutation(100)
    for i in range(0, 100, 25):
        idx = perm[i:i + 25]
        # ... compute the minibatch gradient on idx, update ...
        steps += 1
print(steps)`,
    options: ["3", "4", "12", "25", "300"],
    answer: 2,
    explain: r`Count how often {{steps += 1}} runs.
> {{range(0, 100, 25)}} gives the start positions 0, 25, 50, 75. That is 4 minibatches per epoch.
> The outer loop runs 3 epochs.
> $3\cdot4 = 12$.
The shuffling changes which examples are in a minibatch, not how many minibatches there are.`,
  },
  {
    id: "l2-9", lecture: 2, section: "l2/gradient", points: 2,
    prompt: r`$J(\theta_1, \theta_2) = \theta_1^2 + 4\theta_2^2$. At $\theta = (1, 1)$, in which direction does $J$ decrease fastest?`,
    options: [r`$(-1, -4)$`, r`$(1, 4)$`, r`$(-1, -1)$`, r`$(4, -1)$`, r`$(-2, -2)$`],
    answer: 0,
    explain: r`The gradient points in the direction of steepest increase, so the loss falls fastest in the opposite direction, $-\nabla J$.
> Derivative with respect to $\theta_1$ (treat $\theta_2$ as a constant): $2\theta_1$.
> Derivative with respect to $\theta_2$: $8\theta_2$.
> At $(1, 1)$: $\nabla J = (2, 8)$, so $-\nabla J = (-2, -8)$.
> Only the direction matters, not the length. Divide by 2: $(-1, -4)$.
Trap: $(-1, -1)$ points straight at the minimum $(0, 0)$, but that is not the steepest way down. $J$ is four times as sensitive to $\theta_2$.`,
  },
  {
    id: "l2-10", lecture: 2, section: "l2/capacity", points: 2,
    prompt: "Training loss 0.02, test loss 0.95. Which change is most likely to lower the test loss?",
    options: [
      "Train for more epochs",
      "Use a model with more parameters",
      "Collect more training data",
      "Evaluate on the training set instead",
      "Increase the learning rate",
    ],
    answer: 2,
    explain: r`First name the problem, then choose the fix.
> Training loss 0.02 is very low, test loss 0.95 is high. The model fits the training data but not new data: overfitting.
> More training data helps, because memorizing many examples is harder than memorizing a few. The model is pushed towards the real pattern.
> More epochs or more parameters make memorizing easier, so they usually make the gap worse.
Trap: evaluating on the training set gives a nicer number, but the model is just as bad on new data.`,
  },

  // ---------------- Lecture 3 ----------------
  {
    id: "l3-1", lecture: 3, section: "l3/closed-form", points: 2,
    prompt: r`For linear regression, $\tilde{\mathbf X}^\top\tilde{\mathbf X} = \begin{pmatrix}2&0\\0&2\end{pmatrix}$ and $\tilde{\mathbf X}^\top\mathbf y = \begin{pmatrix}4\\2\end{pmatrix}$. What is $\theta^\star = (w, b)$?`,
    options: [r`$(2, 1)$`, r`$(8, 4)$`, r`$(4, 2)$`, r`$(1, 2)$`, r`$(0.5, 1)$`],
    answer: 0,
    explain: r`The best parameters of linear regression are $\theta^\star = (\tilde{\mathbf X}^\top\tilde{\mathbf X})^{-1}\,\tilde{\mathbf X}^\top\mathbf y$. We are given both pieces.
> The inverse of a diagonal matrix: take one over each diagonal entry. $\begin{pmatrix}2&0\\0&2\end{pmatrix}^{-1} = \begin{pmatrix}\tfrac12&0\\0&\tfrac12\end{pmatrix}$.
> Multiply it by $(4, 2)$: first entry $\tfrac12\cdot4 = 2$, second entry $\tfrac12\cdot2 = 1$.
> So $w = 2$ and $b = 1$.
Trap: $(8, 4)$ multiplies by the matrix itself and forgets to invert it.`,
  },
  {
    id: "l3-2", lecture: 3, section: "l3/logistic", points: 2,
    prompt: r`Logistic regression with $\theta = (w_1, w_2, b) = (2, -1, 0)$. For $\mathbf x = (1, 3)$, what does it predict?`,
    options: [
      r`$\hat y > 0.5$, class 1`,
      r`$\hat y < 0.5$, class 0`,
      r`$\hat y = 0.5$ exactly`,
      r`$\hat y = -1$`,
      r`$\hat y = 2$`,
    ],
    answer: 1,
    explain: r`Compute the score $z$ first; then only its sign matters.
> $z = w_1x_1 + w_2x_2 + b = 2\cdot1 + (-1)\cdot3 + 0 = -1$.
> The sigmoid gives exactly 0.5 at $z = 0$, more than 0.5 for positive $z$, and less than 0.5 for negative $z$.
> $z = -1$ is negative, so $\hat y < 0.5$: class 0.
You never need the value of $\sigma(-1)$. And a prediction of $-1$ or $2$ is impossible, because the sigmoid always lies between 0 and 1.`,
  },
  {
    id: "l3-3", lecture: 3, section: "l3/multiclass", points: 3,
    prompt: r`A 3-class model outputs logits $\mathbf z = (0,\ \ln 2,\ \ln 5)$. What are the softmax probabilities?`,
    options: [
      r`$(\tfrac18, \tfrac14, \tfrac58)$`,
      r`$(0, \tfrac27, \tfrac57)$`,
      r`$(\tfrac13, \tfrac13, \tfrac13)$`,
      r`$(0, \ln 2, \ln 5)/\ln 10$`,
      r`$(\tfrac16, \tfrac26, \tfrac36)$`,
    ],
    answer: 0,
    explain: r`Softmax: raise $e$ to each logit, then divide by the sum.
> $e^0 = 1$, $\ e^{\ln2} = 2$, $\ e^{\ln5} = 5$ (because $e$ and $\ln$ undo each other).
> Sum: $1 + 2 + 5 = 8$.
> Divide: $\left(\tfrac18,\ \tfrac28,\ \tfrac58\right) = \left(\tfrac18,\ \tfrac14,\ \tfrac58\right)$.
Trap: a logit of 0 does not mean probability 0. It gives $e^0 = 1$, so it still gets a share.`,
  },
  {
    id: "l3-4", lecture: 3, section: "l3/one-step", points: 2,
    prompt: r`{{X}} has shape {{(50, 4)}} (bias column included), {{theta}} shape {{(4,)}}, {{y}} shape {{(50,)}}. What is the shape of {{grad}}?`,
    code: r`grad = 2 / N * X.T @ (X @ theta - y)`,
    options: ["(4,)", "(50,)", "(50, 4)", "(4, 4)", "a scalar"],
    answer: 0,
    explain: r`Follow the shapes from the inside out. In a matrix product, the two inner numbers must match, and they disappear.
> {{X @ theta}}: (50, 4) times (4,) gives (50,), one prediction per example.
> {{- y}}: (50,) minus (50,) stays (50,), one error per example.
> {{X.T}} swaps the axes: (4, 50).
> {{X.T @ (...)}}: (4, 50) times (50,) gives (4,).
Check: a gradient has one number per parameter, so it must have the same shape as {{theta}}, which is (4,).`,
  },
  {
    id: "l3-5", lecture: 3, section: "l3/one-step", points: 3,
    prompt: r`{{X}} has shape {{(100, 3)}}, {{y_hat}} and {{y}} have shape {{(100,)}}. What happens when this line runs?`,
    code: r`grad = X @ (y_hat - y) / N`,
    options: [
      "It computes the correct gradient",
      "It computes the gradient times N",
      "NumPy raises an error: the shapes (100, 3) and (100,) don't align",
      "It returns a (100,) vector of per-example gradients",
      "It returns a scalar",
    ],
    answer: 2,
    explain: r`A matrix product only works if the two inner numbers match.
> {{y_hat - y}} has shape (100,).
> {{X @ (y_hat - y)}} is (100, 3) times (100,). The inner numbers are 3 and 100. They differ, so NumPy raises an error.
> The gradient needs the transpose: {{X.T}} is (3, 100), and (3, 100) times (100,) gives (3,), one number per parameter.
The correct line is {{X.T @ (y_hat - y) / N}}.`,
  },
  {
    id: "l3-6", lecture: 3, section: "l3/logistic-train", points: 2,
    prompt: "Which statement about logistic regression with BCE is true?",
    options: [
      "Its loss is non-convex, so gradient descent may get stuck in local minima",
      "Its loss is convex and it has a closed-form solution",
      "Its loss is convex, but there is no closed-form solution",
      "Its gradient is the same as linear regression's, including the factor 2",
      "Its Hessian does not depend on θ",
    ],
    answer: 2,
    explain: r`There are two separate questions: does the loss have a single valley (convex), and can we solve for the minimum with a formula (closed form)?
> Convex: yes. Its second-derivative matrix never curves downwards, so gradient descent can't get stuck in a worse valley.
> Closed form: no. At the minimum the gradient is 0, but $\theta$ sits inside the sigmoid in that equation, and it can't be rearranged into "$\theta = \ldots$".
> So we use gradient descent, and because the loss is convex, it finds the best solution.
Trap: the factor 2 belongs to the MSE gradient (it comes from differentiating a square). The cross-entropy gradient has no 2. And the curvature does depend on $\theta$; only linear regression has a constant one.`,
  },
  {
    id: "l3-7", lecture: 3, section: "l3/multiclass", points: 3,
    prompt: r`Multiclass logistic regression. For one example with $\tilde{\mathbf x} = (1, 2, 1)$ (all entries positive), the model predicts $\hat{\mathbf y} = (0.7, 0.2, 0.1)$, but the label is class 3. After one GD step on this example, how do the rows of $\tilde{\mathbf W}$ change?`,
    options: [
      "All rows increase",
      "Rows 1 and 2 decrease, row 3 increases",
      "Row 1 decreases, rows 2 and 3 increase",
      "Only row 3 changes",
      "Row 1 increases, rows 2 and 3 decrease",
    ],
    answer: 1,
    explain: r`For one example, the gradient of row $k$ is (prediction for class $k$ − label for class $k$) × input.
> The label "class 3" as a one-hot vector is $(0, 0, 1)$.
> Errors: $(0.7, 0.2, 0.1) - (0, 0, 1) = (0.7,\ 0.2,\ -0.9)$.
> Each row's gradient is its error times $(1, 2, 1)$. All inputs are positive, so each gradient has the sign of its error: rows 1 and 2 positive, row 3 negative.
> Gradient descent subtracts the gradient. Rows 1 and 2 go down, row 3 goes up.
In words: the correct class gets a higher score next time, and the wrong classes get lower ones. Every row changes, not only the correct one.`,
  },
  {
    id: "l3-8", lecture: 3, section: "l3/multiclass", points: 2,
    prompt: "Multiclass logistic regression with D = 20 features and K = 5 classes. How many parameters?",
    options: ["105", "100", "125", "25", "21"],
    answer: 0,
    explain: r`Each class has its own linear score, with its own weights and its own bias.
> One class: 20 weights (one per feature) + 1 bias = 21 parameters.
> Five classes: $5\cdot21 = 105$.
As a formula: $K(D+1)$.
Trap: 100 is $5\cdot20$, which forgets the five biases.`,
  },
  {
    id: "l3-9", lecture: 3, section: "l3/logistic", points: 2,
    prompt: r`For an example with label $y = 1$, logistic regression computes $z = \theta^\top\tilde{\mathbf x} = 0$. What is this example's BCE?`,
    options: [r`$\ln 2$`, r`$0$`, r`$0.5$`, r`$1$`, r`$\infty$`],
    answer: 0,
    explain: r`Go from the score to the probability to the loss.
> Probability: $\hat y = \sigma(0) = \dfrac1{1 + e^0} = \dfrac12$.
> Binary cross-entropy for a label $y = 1$ is $-\ln\hat y$ (the other term is multiplied by $1 - y = 0$).
> $-\ln\tfrac12 = \ln2 \approx 0.69$.
Remember this number: $\ln2$ is the loss of a model that says "50/50".`,
  },

  // ---------------- Lecture 4 ----------------
  {
    id: "l4-1", lecture: 4, section: "l4/mlp", points: 2,
    prompt: "A two-layer MLP has D = 3 inputs, H = 4 hidden units and K = 2 outputs (with biases). How many parameters?",
    options: ["26", "24", "20", "30", "18"],
    answer: 0,
    explain: r`Count weights and biases layer by layer. A layer from $a$ inputs to $b$ outputs has $a\cdot b$ weights and $b$ biases.
> Input to hidden: $3\cdot4 = 12$ weights $+\ 4$ biases $= 16$.
> Hidden to output: $4\cdot2 = 8$ weights $+\ 2$ biases $= 10$.
> Total: $16 + 10 = 26$.
Trap: 20 is the weights alone, without the 6 biases.`,
  },
  {
    id: "l4-2", lecture: 4, section: "l4/mlp", points: 2,
    prompt: "A 5-layer network uses the identity f(z) = z as every activation. Which functions can it represent?",
    options: [
      "Any continuous function, given enough units",
      "Exactly the affine functions a single linear layer can represent",
      "Only constant functions",
      "Only polynomials of degree 5",
      "Only functions through the origin",
    ],
    answer: 1,
    explain: r`See what two layers do when the activation changes nothing.
> Layer 1 gives $\mathbf W_1\mathbf x + \mathbf b_1$.
> Layer 2 gives $\mathbf W_2(\mathbf W_1\mathbf x + \mathbf b_1) + \mathbf b_2 = (\mathbf W_2\mathbf W_1)\,\mathbf x + (\mathbf W_2\mathbf b_1 + \mathbf b_2)$.
> $\mathbf W_2\mathbf W_1$ is just another matrix, and the bracket after it is just another vector. So two layers equal one layer of the form $\mathbf W\mathbf x + \mathbf b$.
> The same holds for 5 layers: merge them one after the other.
A function of the form $\mathbf W\mathbf x + \mathbf b$ is called affine. Without a non-linear activation, extra layers add parameters but no new functions.`,
  },
  {
    id: "l4-3", lecture: 4, section: "l4/backprop-scalar", points: 3,
    prompt: r`$h_1 = w_1x$, $h_2 = \mathrm{ReLU}(h_1)$, $\hat y = w_2h_2$, $J = (\hat y - y)^2$, with $x = 2$, $w_1 = -1$, $w_2 = 3$, $y = 1$. What is $\partial J/\partial w_1$?`,
    options: ["0", "−2", "6", "−12", "4"],
    answer: 0,
    explain: r`Run the network forwards, then multiply the derivatives backwards.
> Forward: $h_1 = w_1x = -1\cdot2 = -2$.
> Forward: $h_2 = \mathrm{ReLU}(-2) = 0$, because ReLU turns negative numbers into 0.
> Backward: the only path from the loss to $w_1$ goes through this ReLU. Its slope for a negative input is 0.
> So the product of derivatives contains a factor 0, and $\partial J/\partial w_1 = 0$.
This is called a "dead" ReLU: for this example, $w_1$ gets no signal and doesn't change.`,
  },
  {
    id: "l4-4", lecture: 4, section: "l4/backprop-scalar", points: 3,
    prompt: r`$h_1 = w_1x$, $h_2 = w_2h_1$, $J = (h_2 - y)^2$ with $x = 1$, $y = 1$, $w_1 = 1$, $w_2 = 2$. What is $\partial J/\partial w_1$?`,
    options: ["4", "2", "8", "1", "0"],
    answer: 0,
    explain: r`Run the network forwards and keep every value. Then go backwards, one link at a time.
> Forward: $h_1 = 1\cdot1 = 1$, then $h_2 = 2\cdot1 = 2$.
> Loss to $h_2$: the derivative of $(h_2 - y)^2$ is $2(h_2 - y) = 2(2 - 1) = 2$.
> $h_2$ to $h_1$: $h_2 = w_2h_1$, so multiply by $w_2 = 2$. That gives $2\cdot2 = 4$.
> $h_1$ to $w_1$: $h_1 = w_1x$, so multiply by $x = 1$. That gives $4\cdot1 = 4$.`,
  },
  {
    id: "l4-5", lecture: 4, section: "l4/regularization", points: 2,
    prompt: r`A degree-9 polynomial fit to 10 points with L2 regularization. You increase $\lambda$ from $10^{-5}$ to $10$. What do you expect?`,
    options: [
      "The weights grow and the model overfits more",
      "The weights shrink towards 0 and the model underfits",
      "Nothing changes: λ only affects the bias",
      "The loss becomes non-convex",
      "The training loss decreases",
    ],
    answer: 1,
    explain: r`L2 regularization adds $\tfrac\lambda2\|\theta\|^2$ to the loss: large weights cost extra, and $\lambda$ sets the price.
> At $\lambda = 10^{-5}$ the price is almost zero. The degree-9 polynomial is free to bend through every point.
> At $\lambda = 10$ large weights are very expensive. The cheapest solution has weights close to 0.
> A polynomial with weights near 0 is almost flat, too simple even for the training points: underfitting.
Trap: the training loss goes up, not down, because the model is no longer allowed to follow the points.`,
  },
  {
    id: "l4-6", lecture: 4, section: "l4/basis", points: 2,
    prompt: r`Linear regression on polynomial features $\tilde\phi(x) = (x, x^2, x^3, 1)$. Why is the MSE loss still convex?`,
    options: [
      "Because polynomials are convex functions of x",
      "Because the model is still linear in the parameters θ",
      "Because the data is linearly separable",
      "Because cubic features cancel out",
      "It is not convex",
    ],
    answer: 1,
    explain: r`What matters is how the loss depends on the parameters $\theta$, because they are what we optimize. The inputs are fixed.
> For a given example, $x$, $x^2$ and $x^3$ are just numbers. With $x = 2$ the features are $(2, 4, 8, 1)$.
> The prediction is $\theta_1\cdot2 + \theta_2\cdot4 + \theta_3\cdot8 + \theta_4$. Each $\theta$ is only multiplied by a number and added, so the prediction is linear in $\theta$.
> The squared error of something linear in $\theta$ is a bowl, exactly as in ordinary linear regression: convex.`,
  },
  {
    id: "l4-7", lecture: 4, section: "l4/nonconvex-uat", points: 2,
    prompt: "Which statement matches the universal approximation theorem?",
    options: [
      "Gradient descent always finds the global minimum of an MLP",
      "A one-hidden-layer MLP with enough units can approximate any continuous function on a compact domain, but training is not guaranteed to find those weights",
      "Deep networks are needed to represent non-linear functions",
      "Any activation function works, including the identity",
      "Two hidden units suffice for any function",
    ],
    answer: 1,
    explain: r`The theorem says that good weights exist. It doesn't say how to find them.
> What it promises: with enough hidden units, one hidden layer can get as close as you like to any continuous function on a bounded region.
> What it leaves open: the loss is not convex, so gradient descent may end somewhere else.
> What it requires: an activation that is not a polynomial. The identity fails, because the network would stay linear.
It also doesn't say how many units you need, and that can be a very large number.`,
  },
  {
    id: "l4-8", lecture: 4, section: "l4/backprop-vector", points: 3,
    prompt: r`For a layer $\mathbf z = \mathbf W\mathbf x + \mathbf b$ with $\mathbf W \in \mathbb R^{H\times D}$, backprop has $\nabla_{\mathbf z}J \in \mathbb R^H$. Which expression is $\nabla_{\mathbf x}J$?`,
    options: [
      r`$\mathbf W^\top\nabla_{\mathbf z}J$`,
      r`$\mathbf W\nabla_{\mathbf z}J$`,
      r`$(\nabla_{\mathbf z}J)\,\mathbf x^\top$`,
      r`$\nabla_{\mathbf z}J$`,
      r`$\mathbf x^\top\nabla_{\mathbf z}J$`,
    ],
    answer: 0,
    explain: r`Use the shapes. A gradient always has the same shape as the thing it belongs to, so $\nabla_{\mathbf x}J$ must have $D$ entries, like $\mathbf x$.
> We have $\mathbf W$ with shape $H\times D$ and $\nabla_{\mathbf z}J$ with $H$ entries.
> $\mathbf W^\top$ has shape $D\times H$. Multiplied by $H$ entries, it gives $D$ entries. ✓
> It also makes sense: $x_d$ affects every $z_h$ through the weight $W_{hd}$, so its gradient adds up $W_{hd}\cdot\partial J/\partial z_h$ over all $h$. That is row $d$ of $\mathbf W^\top$ times $\nabla_{\mathbf z}J$.
Trap: $(\nabla_{\mathbf z}J)\,\mathbf x^\top$ has shape $H\times D$. That is the gradient of $\mathbf W$. And $\nabla_{\mathbf z}J$ itself is the gradient of $\mathbf b$.`,
  },
  {
    id: "l4-9", lecture: 4, section: "l4/nonconvex-uat", points: 3,
    prompt: "Swapping two hidden units of an MLP (together with their incoming and outgoing weights) gives exactly the same function. What follows for the training loss?",
    options: [
      "It has a unique global minimum",
      "It is convex",
      "Every minimum comes with other equally good minima elsewhere, so the loss can have several separate minima and is in general not convex",
      "Its gradient is always zero",
      "The two units must have identical weights at the optimum",
    ],
    answer: 2,
    explain: r`The order in which we number the hidden units is arbitrary.
> Take the best weights $\theta$. Swap hidden units 1 and 2, with all their connections. The network computes the same thing, so the loss is the same.
> These swapped weights $\theta'$ are another point in parameter space, and an equally good minimum.
> Convex would mean: everywhere on the straight line between two minima the loss is just as low. The lecture's example shows a point halfway between two such solutions with a higher loss.
So the loss can have several separate valleys, and it is not convex in general.`,
  },
  {
    id: "l4-10", lecture: 4, section: "l4/mlp", points: 2,
    prompt: "What does this print?",
    code: r`import numpy as np
W1, b1 = np.ones((4, 3)), np.zeros(4)
W2, b2 = np.ones((2, 4)), np.zeros(2)
x = np.array([1., -2., 0.5])
h = np.maximum(0, W1 @ x + b1)
y_hat = W2 @ h + b2
print(y_hat.shape, y_hat)`,
    options: ["(2,) [0. 0.]", "(4,) [0. 0. 0. 0.]", "(2,) [-2. -2.]", "(3,) [1. -2. 0.5]", "(2,) [2. 2.]"],
    answer: 0,
    explain: r`Go through the network one line at a time.
> {{W1}} is all ones, so every hidden unit computes $1\cdot1 + 1\cdot(-2) + 1\cdot0.5 = -0.5$. There are 4 units, so the result is $(-0.5, -0.5, -0.5, -0.5)$.
> {{np.maximum(0, ...)}} is the ReLU. It replaces negative numbers by 0, so $h = (0, 0, 0, 0)$.
> {{W2 @ h}} multiplies zeros, so the output is 0 for both outputs.
> Shape: {{W2}} is (2, 4) and {{h}} is (4,), which gives (2,).`,
  },

  // ---------------- Lecture 5 ----------------
  {
    id: "l5-1", lecture: 5, section: "l5/vanishing", points: 2,
    prompt: "In a deep sigmoid network, the first layers barely change during training while the last layers learn normally. What is the most likely cause?",
    options: [
      "Exploding gradients",
      "Vanishing gradients: each sigmoid contributes a factor of at most ¼ to the backward product",
      "The learning rate is too large",
      "Overfitting",
      "Too few training examples",
    ],
    answer: 1,
    explain: r`Think about what backpropagation does on its way to the first layer: it multiplies one factor per layer.
> With sigmoids each factor contains the slope $\sigma'(z)$, which is never larger than $\tfrac14$.
> After 10 layers these slopes alone give at most $\left(\tfrac14\right)^{10} \approx 0.000001$.
> The last layers have few factors, so their gradient is normal. The first layers have many, so theirs is almost 0 and they barely change.
This is the vanishing gradient problem. Exploding gradients would look different: huge, unstable steps.`,
  },
  {
    id: "l5-2", lecture: 5, section: "l5/vanishing", points: 2,
    prompt: r`Gradient clipping with threshold $C = 5$ is applied to $\mathbf g = (6, 8)$. What is the result?`,
    options: [r`$(3, 4)$`, r`$(5, 5)$`, r`$(6, 8)$`, r`$(0.6, 0.8)$`, r`$(5, 8)$`],
    answer: 0,
    explain: r`Clipping by norm shortens a gradient that is too long and keeps its direction.
> Length: $\|\mathbf g\| = \sqrt{6^2 + 8^2} = \sqrt{36 + 64} = \sqrt{100} = 10$.
> The limit is $C = 5$. Since $10 > 5$, we must shorten it.
> Scale factor: $\dfrac{C}{\|\mathbf g\|} = \dfrac5{10} = 0.5$.
> Result: $0.5\cdot(6, 8) = (3, 4)$. Its length is $\sqrt{9 + 16} = 5$. ✓
Trap: $(5, 5)$ cuts each entry at 5 on its own. That changes the direction of the step.`,
  },
  {
    id: "l5-3", lecture: 5, section: "l5/convolution", points: 2,
    prompt: "A 1-D convolution with kernel size F = 5, no padding, stride 1, on an input of length 32. Output length?",
    options: ["28", "32", "27", "30", "14"],
    answer: 0,
    explain: r`Output length of a convolution: $\left\lfloor\dfrac{D + 2P - F}{s}\right\rfloor + 1$, with input length $D$, padding $P$ on each side, kernel size $F$ and stride $s$. The brackets $\lfloor\ \rfloor$ mean "round down".
> Put in the numbers: $D = 32$, $P = 0$, $F = 5$, $s = 1$.
> $\dfrac{32 + 0 - 5}{1} = 27$, then $+1$ gives $28$.
Why $+1$: the kernel can start at positions 0 to 27, and that is 28 positions.`,
  },
  {
    id: "l5-4", lecture: 5, section: "l5/convolution", points: 3,
    prompt: "A 1-D convolution with F = 3, padding P = 1, stride 2, on an input of length 9. Output length?",
    options: ["5", "4", "9", "3", "6"],
    answer: 0,
    explain: r`Output length of a convolution: $\left\lfloor\dfrac{D + 2P - F}{s}\right\rfloor + 1$ (the brackets mean "round down").
> Put in the numbers: $D = 9$, $P = 1$, $F = 3$, $s = 2$.
> Padding adds 1 on each side: $9 + 2 = 11$ positions.
> $\dfrac{11 - 3}{2} = 4$, then $+1$ gives $5$.
Check by listing the start positions in the padded input: 0, 2, 4, 6, 8. That is 5.`,
  },
  {
    id: "l5-5", lecture: 5, section: "l5/cnn", points: 3,
    prompt: "How many parameters does {{Conv2d(3, 16, kernel_size=3)}} have (with biases)?",
    options: ["448", "432", "144", "160", "464"],
    answer: 0,
    explain: r`Every output channel has its own filter, and a filter covers all input channels.
> One filter: $3\cdot3$ pixels $\cdot\ 3$ input channels $= 27$ weights.
> Plus 1 bias: $28$ parameters per filter.
> 16 output channels: $16\cdot28 = 448$.
Trap: 432 is $16\cdot27$, without the biases. The image size doesn't matter, because the same filter is used everywhere.`,
  },
  {
    id: "l5-6", lecture: 5, section: "l5/normalization", points: 2,
    prompt: r`A student wants batch normalization for pre-activations {{Z}} of shape (batch, units) but writes the code below. What does it compute?`,
    code: r`mu = Z.mean(axis=1, keepdims=True)
sigma = Z.std(axis=1, keepdims=True)
Z_hat = (Z - mu) / sigma`,
    options: [
      "Batch normalization, correctly",
      "Layer normalization: one mean and standard deviation per sample",
      "Input standardization with the training-set statistics",
      "Dropout",
      "An error, because of keepdims",
    ],
    answer: 1,
    explain: r`The axis decides what gets averaged. {{Z}} has one row per sample and one column per unit.
> {{axis=1}} averages along a row, that is over the units of one sample. Every sample gets its own mean and standard deviation.
> That is layer normalization.
> Batch normalization averages down a column, over the samples of the batch: {{axis=0}}. Every unit gets its own mean.
{{keepdims=True}} is correct here: it keeps the shape (batch, 1), so the subtraction works row by row.`,
  },
  {
    id: "l5-7", lecture: 5, section: "l5/regularization", points: 2,
    prompt: "A trained network with dropout gives slightly different validation accuracy every time you evaluate it, with the same weights and data. What is the most likely cause?",
    options: [
      "The learning rate is too large",
      "The model is still in training mode: call model.eval() so dropout is switched off",
      "Batch norm needs more epochs",
      "The validation set is too small",
      "Label smoothing is on",
    ],
    answer: 1,
    explain: r`The weights and the data are the same, so something random must be happening during evaluation.
> Dropout switches off randomly chosen units, and it draws new ones every time the network runs.
> That is meant for training only. In evaluation it must be off.
> {{model.eval()}} switches dropout off, so the result is the same every time. It also makes batch norm use its stored averages.
Trap: a small validation set makes the score less reliable, but the same model on the same set would still give the same number.`,
  },
  {
    id: "l5-8", lecture: 5, section: "l5/normalization", points: 2, figure: "zigzag",
    prompt: "Feature x₁ lies in [0, 1] and feature x₂ in [0, 1000]. Gradient descent on a linear model zig-zags as shown and converges slowly. What is the best fix?",
    options: [
      "Increase the learning rate",
      "Standardize both features with the training-set mean and standard deviation",
      "Add more hidden layers",
      "Use label smoothing",
      "Remove the bias",
    ],
    answer: 1,
    explain: r`The zig-zag comes from two features with very different sizes.
> The gradient of each weight is the error times its feature. For $x_2$ (up to 1000) it is about 1000 times as large as for $x_1$ (up to 1).
> So the loss is a long, narrow valley: very steep in one direction, almost flat in the other.
> One learning rate can't suit both. Small enough for the steep direction, it crawls along the flat one; larger, it bounces from side to side.
> Standardizing (subtract the mean, divide by the standard deviation) gives both features about the same size. The valley becomes a round bowl, and gradient descent goes almost straight down.
Trap: a larger learning rate makes the bouncing worse.`,
  },
  {
    id: "l5-9", lecture: 5, section: "l5/regularization", points: 2,
    prompt: r`Label smoothing with $K = 5$ classes and $\epsilon = 0.1$. What is the smoothed target?`,
    options: [
      "0.92 for the correct class, 0.02 for each other class",
      "0.9 for the correct class, 0.1 for each other class",
      "0.9 for the correct class, 0.025 for each other class",
      "1 for the correct class, 0.1 for each other class",
      "0.2 for every class",
    ],
    answer: 0,
    explain: r`Label smoothing replaces the one-hot target $y$ by $(1 - \epsilon)\,y + \dfrac\epsilon K$. A small part $\epsilon$ is spread evenly over all $K$ classes.
> The share for each class: $\dfrac\epsilon K = \dfrac{0.1}5 = 0.02$.
> Correct class ($y = 1$): $0.9\cdot1 + 0.02 = 0.92$.
> Each other class ($y = 0$): $0.9\cdot0 + 0.02 = 0.02$.
Check: $0.92 + 4\cdot0.02 = 1$. ✓
Trap: $0.9$ and $0.025$ would spread $\epsilon$ over the 4 wrong classes only. Here the correct class gets a share too.`,
  },
  {
    id: "l5-10", lecture: 5, section: "l5/transfer", points: 4,
    prompt: "What happens when this transfer-learning code trains?",
    code: r`model = torchvision.models.resnet18(weights=weights)
model.fc = torch.nn.Linear(512, 37)        # new head for 37 classes
for p in model.parameters():
    p.requires_grad = False
opt = torch.optim.SGD(model.fc.parameters(), lr=0.01)`,
    options: [
      "Only the new head is trained: feature extraction",
      "All layers are fine-tuned",
      "Nothing can be trained: the freezing loop also froze the new head, so no parameter requires a gradient",
      "Only the first convolution is trained",
      "The head is trained, and batch norm is disabled",
    ],
    answer: 2,
    explain: r`The order of the lines decides. {{requires_grad = False}} means "don't train this parameter".
> First the last layer is replaced: {{model.fc}} is the new head, and it is trainable.
> Then the loop goes over all parameters of the model. The new head is now part of the model, so it gets frozen too.
> Nothing is left that can be trained. PyTorch even raises an error at {{loss.backward()}}, because no parameter needs a gradient.
The fix: freeze first, then create the new head. New layers are trainable by default.`,
  },
  {
    id: "l5-11", lecture: 5, section: "l5/remedies", points: 2,
    prompt: "Why can residual networks be trained with hundreds of layers?",
    options: [
      "They use no activation functions",
      "The shortcut h ↦ h + f(h) lets the gradient pass through the identity path, adding 1 to each layer's factor",
      "They have fewer parameters per layer",
      "They are convex",
      "They don't use backpropagation",
    ],
    answer: 1,
    explain: r`Compare the factor that each layer puts into the backward product.
> Plain layer $h' = f(h)$: the factor is $f'(h)$. If it is small, the product over many layers goes to 0.
> Residual layer $h' = h + f(h)$: the derivative is $1 + f'(h)$. The 1 comes from the shortcut.
> Even if $f'(h)$ is almost 0, the factor stays close to 1. So the gradient reaches the first layers.`,
  },

  // ---------------- Labs (mapped to the lecture they belong to) ----------------
  {
    id: "lab-1", lecture: 1, section: "labs/numpy", points: 2,
    prompt: "What does this print?",
    code: r`import numpy as np
x = np.arange(6.).reshape(2, 3)
y = x[:, :2]
y[0, 0] = 100
print(x[0, 0])`,
    options: ["100.0", "0.0", "an IndexError", "1.0", "6.0"],
    answer: 0,
    explain: r`The question is whether {{y}} has its own memory or only looks into the memory of {{x}}.
> {{x}} is [[0, 1, 2], [3, 4, 5]].
> A slice such as {{x[:, :2]}} is a view: it shares the memory of {{x}}. Nothing is copied.
> {{y[0, 0] = 100}} writes into that shared memory, so {{x[0, 0]}} is 100 too. It prints 100.0 because the numbers are floats.
To get an independent array, write {{x[:, :2].copy()}}.`,
  },
  {
    id: "lab-2", lecture: 1, section: "labs/numpy", points: 2,
    prompt: "A student shuffles a dataset like this before training. What is the consequence?",
    code: r`X = X[rng.permutation(N)]
Y = Y[rng.permutation(N)]`,
    options: [
      "Nothing: both arrays are shuffled",
      "Inputs and labels no longer match, so the model learns from mostly wrong labels",
      "Only the first example is shuffled",
      "NumPy raises an error",
      "The data is shuffled twice, which is slower but correct",
    ],
    answer: 1,
    explain: r`Input number $n$ and label number $n$ must belong together.
> {{rng.permutation(N)}} draws a new random order every time it is called.
> Here it is called twice, so {{X}} and {{Y}} are put in two different orders.
> Now row 0 of {{X}} stands next to some other example's label. The model learns from mostly wrong pairs, and no error is shown.
The fix is one order for both: {{perm = rng.permutation(N); X, Y = X[perm], Y[perm]}}.`,
  },
  {
    id: "lab-3", lecture: 2, section: "labs/finite-differences", points: 2,
    prompt: r`Central differences $\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ approximate $f'(2) = 12$ for $f(x) = x^3$. Which $\epsilon$ gives the most accurate estimate in double precision?`,
    options: [r`$\epsilon = 1$`, r`$\epsilon = 10^{-5}$`, r`$\epsilon = 10^{-15}$`, r`$\epsilon = 10^{-300}$`, "All are equally accurate"],
    answer: 1,
    explain: r`Two errors pull in opposite directions as $\epsilon$ gets smaller.
> If $\epsilon$ is too large, the two points are far apart and the slope between them differs from the slope at $x$. With $\epsilon = 1$: $\dfrac{3^3 - 1^3}{2} = \dfrac{26}2 = 13$ instead of 12.
> If $\epsilon$ is too small, $f(x+\epsilon)$ and $f(x-\epsilon)$ agree in almost all of their digits. The computer stores only about 16 digits, so their difference is mostly rounding error.
> For $\epsilon = 10^{-15}$ the result is about 11.99. For $10^{-300}$ the two values are identical, and the result is 0.
> $\epsilon = 10^{-5}$ is in between and gives 12.0000000002.`,
  },
  {
    id: "lab-4", lecture: 3, section: "labs/from-scratch", points: 2,
    prompt: "Our own gradient descent on the plain BCE and scikit-learn's {{LogisticRegression()}} (default settings) return clearly different weights on the same data. What's the most likely reason?",
    options: [
      "scikit-learn uses MSE",
      "scikit-learn adds an L2 penalty by default (C = 1); C = np.inf gives the plain BCE",
      "Our gradient is missing a factor 2",
      "scikit-learn cannot handle two features",
      "The data was not shuffled",
    ],
    answer: 1,
    explain: r`Both are logistic regression, so the difference must be in what they minimize.
> scikit-learn's default adds an L2 penalty on the weights, with strength set by {{C=1}}. The penalty pulls the weights towards 0.
> Our own gradient descent minimizes the cross-entropy alone, so it finds larger weights.
> Note that C works backwards: it is the inverse of the penalty strength. A large C means a weak penalty, and {{C=np.inf}} means none. With that setting the two agree.`,
  },
  {
    id: "lab-5", lecture: 4, section: "labs/pytorch", points: 3,
    prompt: "This model trains poorly. What is wrong?",
    code: r`model = torch.nn.Sequential(
    torch.nn.Linear(784, 128), torch.nn.ReLU(),
    torch.nn.Linear(128, 10), torch.nn.Softmax(dim=1),
)
loss_fn = torch.nn.CrossEntropyLoss()`,
    options: [
      "ReLU should be Tanh",
      "CrossEntropyLoss expects logits and applies the softmax itself; the extra Softmax layer applies it twice",
      "Softmax must use dim=0",
      "The second Linear needs 784 inputs",
      "CrossEntropyLoss needs one-hot targets",
    ],
    answer: 1,
    explain: r`Check what the loss function expects as input.
> {{CrossEntropyLoss}} wants the raw scores (logits). It applies the softmax itself and then takes $-\ln$ of the correct class.
> This model already ends with a Softmax layer, so the softmax is applied twice.
> After the first softmax all numbers lie between 0 and 1. The second one turns such close numbers into almost equal probabilities, so the model can't become confident and the gradients are small.
The fix: delete the Softmax layer. Targets stay plain class numbers; one-hot vectors aren't needed.`,
  },
  {
    id: "lab-6", lecture: 4, section: "labs/pytorch", points: 3,
    prompt: "What does this print (rounded)?",
    code: r`x = torch.arange(3, dtype=torch.float32, requires_grad=True)   # [0, 1, 2]
y = ((x + 2) ** 2 + 3).mean()
y.backward()
print(x.grad)`,
    options: [
      r`$(4/3,\ 2,\ 8/3)$`,
      r`$(4,\ 6,\ 8)$`,
      r`$(2,\ 3,\ 4)$`,
      r`$(0,\ 1,\ 2)$`,
      r`$(1/3,\ 1/3,\ 1/3)$`,
    ],
    answer: 0,
    explain: r`Write $y$ as a formula and differentiate it for one entry $x_i$.
> {{.mean()}} over 3 entries: $y = \tfrac13\sum_i\left[(x_i + 2)^2 + 3\right]$.
> The derivative with respect to $x_i$: the $3$ disappears, and the square gives $2(x_i + 2)$. So $\dfrac{\partial y}{\partial x_i} = \tfrac13\cdot2(x_i + 2) = \tfrac23(x_i + 2)$.
> Put in $x = (0, 1, 2)$: $\tfrac23\cdot2 = \tfrac43$, $\ \tfrac23\cdot3 = 2$, $\ \tfrac23\cdot4 = \tfrac83$.
Trap: $(4, 6, 8)$ forgets the $\tfrac13$ from the mean.`,
  },
  {
    id: "lab-7", lecture: 4, section: "labs/pytorch", points: 2,
    prompt: "In Lab 4, which scikit-learn model is exactly multiclass logistic regression?",
    options: [
      "{{MLPClassifier(hidden_layer_sizes=(32,))}}",
      "{{MLPClassifier(hidden_layer_sizes=())}}",
      "{{MLPClassifier(hidden_layer_sizes=(10, 10))}}",
      "{{LinearRegression()}}",
      "{{MinMaxScaler()}}",
    ],
    answer: 1,
    explain: r`Multiclass logistic regression is one linear layer followed by a softmax, with nothing in between.
> {{MLPClassifier}} builds a network, and {{hidden_layer_sizes}} lists its hidden layers.
> The empty tuple {{()}} means no hidden layers: the inputs go straight to the softmax outputs. That is exactly logistic regression.
> {{(32,)}} adds one hidden layer and {{(10, 10)}} adds two, so those are real neural networks.
Python detail: {{(32,)}} with the comma is a tuple; {{(32)}} is just the number 32.`,
  },
  {
    id: "lab-8", lecture: 5, section: "labs/debugging", points: 3,
    prompt: "An MLP with batch normalization is trained on 60,000 images with batch size 131. The per-step loss spikes at the end of every epoch. What is the cause?",
    options: [
      "The learning rate is too large",
      "The last minibatch has only 2 examples, and batch norm on 2 samples maps every feature to ±1",
      "The data is not shuffled",
      "Adam's second moment explodes",
      "The test set leaks into training",
    ],
    answer: 1,
    explain: r`The spike comes at the end of every epoch, so look at the last minibatch.
> $458\cdot131 = 59{,}998$, and $60{,}000 - 59{,}998 = 2$. The last minibatch has only 2 examples.
> Batch norm subtracts the batch mean and divides by the batch standard deviation. For two values $a < b$, the mean is halfway between them and the standard deviation is half their distance.
> So the results are always $-1$ and $+1$, whatever $a$ and $b$ were. All information is lost in that step, and the loss jumps.
The fix: {{drop_last=True}} in the training loader. Never use it for the test loader, because every test example must count.`,
  },
  {
    id: "lab-9", lecture: 5, section: "labs/debugging", points: 2,
    prompt: "This evaluation function runs out of memory on a large test set. Why?",
    code: r`model.eval()
losses = []
for images, labels in test_loader:
    losses.append(loss_fn(model(images), labels))`,
    options: [
      "model.eval() uses more memory than model.train()",
      "Without torch.no_grad(), every forward pass builds a computation graph, and the stored loss tensors keep all of them alive",
      "The test loader is not shuffled",
      "Batch norm stores running averages",
      "losses should be a NumPy array",
    ],
    answer: 1,
    explain: r`Something must be growing with every minibatch. Look at what the list keeps.
> PyTorch records every computation so that it can run {{backward()}} later. This record is called the computation graph, and it holds all the intermediate results.
> Each loss tensor keeps its whole graph alive.
> The list keeps every loss tensor, so all graphs stay in memory until it is full.
The fix: put the loop inside {{with torch.no_grad():}} so nothing is recorded, and append {{loss.item()}}, a plain number.
Trap: {{model.eval()}} only changes dropout and batch norm. It doesn't stop the recording.`,
  },
  {
    id: "lab-11", lecture: 5, section: "labs/debugging", points: 2,
    prompt: "An MLP built from {{Linear(784, 500)}} raises {{RuntimeError: shapes cannot be multiplied (28x28 and 784x500)}} on minibatches of MNIST images of shape (131, 1, 28, 28). Fix?",
    options: [
      "Transpose the weight matrix",
      "Flatten each image: {{torch.flatten(images, start_dim=1)}} → (131, 784)",
      "Use a batch size of 28",
      "Call {{model.eval()}}",
      "Move the model to the GPU",
    ],
    answer: 1,
    explain: r`Read the two shapes in the error: 28x28 and 784x500.
> {{Linear(784, 500)}} wants 784 numbers per example in the last axis.
> The images have shape (131, 1, 28, 28). The last axis has only 28 entries, one row of pixels. 28 is not 784, so it fails.
> $1\cdot28\cdot28 = 784$: the numbers are there, just spread over three axes.
> {{torch.flatten(images, start_dim=1)}} joins all axes from axis 1 on and leaves axis 0 (the batch) alone. The result is (131, 784).`,
  },

  // ---------------- Bonus: extra lectures ----------------
  {
    id: "bonus-1", lecture: 3, section: "l3/summary", points: 2, bonus: true,
    prompt: "(Bonus, extra lecture) Minimizing the MSE of linear regression is equivalent to maximum likelihood under which noise model?",
    options: ["Gaussian", "Bernoulli", "Categorical", "Uniform", "Poisson"],
    answer: 0,
    explain: r`Maximum likelihood picks the parameters that make the observed data most probable. The noise model decides which loss this turns into.
> Assume each label is the prediction plus Gaussian noise: $p(y\mid x) \propto e^{-(y - \hat y)^2/(2\sigma^2)}$.
> Take the negative log, because minimizing it is the same as maximizing the probability: $\dfrac{(y - \hat y)^2}{2\sigma^2} + \text{constant}$.
> Added up over the examples, that is the squared error times a constant, so the MSE has the same minimum.
The other pairs: Bernoulli noise gives binary cross-entropy, and categorical gives categorical cross-entropy.`,
  },
  {
    id: "bonus-2", lecture: 3, section: "l3/summary", points: 2, bonus: true,
    prompt: "(Bonus, extra lecture) Binary cross-entropy is the negative log-likelihood of which distribution?",
    options: ["Gaussian", "Bernoulli", "Categorical with K = 10", "Laplace", "Exponential"],
    answer: 1,
    explain: r`Look for the distribution whose negative log is the binary cross-entropy.
> A Bernoulli variable is 1 with probability $\hat y$ and 0 with probability $1 - \hat y$.
> In one formula: $p(y) = \hat y^{\,y}(1 - \hat y)^{1 - y}$. Put in $y = 1$ and $y = 0$ to check it.
> Take the negative log: $-\left[y\ln\hat y + (1 - y)\ln(1 - \hat y)\right]$. This is the binary cross-entropy.`,
  },
  {
    id: "bonus-3", lecture: 4, section: "l4/regularization", points: 2, bonus: true,
    prompt: "(Bonus, extra lecture) L2 regularization corresponds to maximum a posteriori (MAP) estimation with which prior on θ?",
    options: ["A Gaussian prior", "A uniform prior", "A Bernoulli prior", "No prior", "A prior that favours large weights"],
    answer: 0,
    explain: r`MAP adds a prior to maximum likelihood: an assumption about $\theta$ before seeing the data. In the loss it appears as $-\ln p(\theta)$.
> We look for the prior with $-\ln p(\theta) = \tfrac\lambda2\|\theta\|^2 + \text{constant}$.
> That means $p(\theta) \propto e^{-\frac\lambda2\|\theta\|^2}$.
> $e$ to the minus something squared is the shape of a Gaussian, here centred at 0.
In words: assuming beforehand that weights are probably near 0 is the same as penalizing large weights.`,
  },
];
