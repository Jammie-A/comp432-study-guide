import { MCQuestion, NumQuestion, Question, QuizKind } from "./types";
import { practiceQuiz } from "./practice";
import { quiz6to8 } from "./questions-6to8";

const r = String.raw;

function mc(kind: QuizKind, prompt: string, options: string[], answer: number, explain: string, code?: string): MCQuestion {
  return { type: "mc", kind, prompt, options, answer, explain, code };
}
function num(kind: QuizKind, prompt: string, answer: number, explain: string, code?: string, tol?: number): NumQuestion {
  return { type: "num", kind, prompt, answer, explain, code, tol };
}

/** Questions per section, keyed "lectureId/sectionId". */
export const quiz: Record<string, Question[]> = {
  ...practiceQuiz,
  ...quiz6to8,
  // ---------------- Start here ----------------
  "start/notation": [
    mc("formula", r`What does $\frac1N\sum_{n=1}^N a_n$ compute?`,
      ["the sum of the $a_n$", "the average of the $a_n$", "the largest $a_n$", "the $N$-th entry"], 1,
      r`Read it from right to left.
> $\sum_{n=1}^N a_n$ means $a_1 + a_2 + \dots + a_N$: add up all $N$ values.
> $\frac1N$ in front divides that sum by how many there are.
Adding up and dividing by the count is the average. Example: for $(2, 4, 9)$ it is $\frac{2+4+9}3 = 5$. In NumPy: {{a.mean()}}.`),
    mc("formula", r`$\mathbf X\in\mathbb R^{N\times D}$ and $\theta\in\mathbb R^{D}$. What is the shape of $\mathbf X\theta$?`,
      ["(N,)", "(D,)", "(N, D)", "(D, N)"], 0,
      r`In a matrix product the two inner sizes must match, and they disappear.
> $\mathbf X$ has shape $(N, D)$ and $\theta$ has shape $(D,)$. The inner sizes are both $D$. ✓
> What is left is $(N,)$.
In words: each of the $N$ rows is multiplied with $\theta$ entry by entry and added up. One row gives one number, so $N$ rows give $N$ predictions.`),
    mc("formula", r`What does $\arg\min_\theta J(\theta)$ denote?`,
      ["the smallest value of J", "the θ at which J is smallest", "the gradient of J", "the derivative of θ"], 1,
      r`"min" and "arg min" answer two different questions.
> $\min_\theta J(\theta)$: how low does $J$ get? That is a value of $J$.
> $\arg\min_\theta J(\theta)$: where is it lowest? That is a value of $\theta$.
Example: $J(\theta) = (\theta - 3)^2 + 5$. The minimum value is 5, and the arg min is 3. Training looks for the arg min, the best parameters.`),
    mc("formula", r`In $\hat y_n$, what do the hat and the subscript mean?`,
      ["the label of feature n", "the model's prediction for example n", "the n-th parameter", "the average label"], 1,
      r`> The hat means "estimated": $\hat y$ is what the model says, and $y$ without a hat is the true label.
> The small $n$ is a counter for the examples: $\hat y_3$ is the prediction for example 3.`),
  ],
  "start/vocabulary": [
    mc("formula", "Which of these is a hyperparameter, not a parameter?",
      ["a weight of the first layer", "the bias of the output neuron", "the learning rate", "an entry of θ"], 2,
      r`Ask who sets the value.
> Weights, biases and everything in $\theta$ are changed by the training algorithm. These are parameters.
> The learning rate is chosen by you before training starts, and training doesn't change it. That makes it a hyperparameter.`),
    mc("formula", "A model has low training loss and much higher test loss. This is called…",
      ["underfitting", "overfitting", "convergence", "regularization"], 1,
      r`Low training loss means the model does well on the examples it has seen. High test loss means it does badly on new ones.
So it learned details of the training examples, including their noise, that don't hold in general. That is overfitting. With underfitting, both losses would be high.`),
    num("calc", "1,200 training examples, minibatches of 100. How many gradient steps are in one epoch?", 12,
      r`> One epoch means: go through all 1200 examples once.
> Each minibatch takes 100 of them, so one epoch has $1200/100 = 12$ minibatches.
> Every minibatch gives one gradient step: 12 steps.`),
  ],
  // ---------------- Lecture 1 ----------------
  "l1/notation": [
    mc("formula", r`The feature matrix is $\mathbf X\in\mathbb R^{N\times D}$. What does row $n$ contain?`,
      ["All $N$ values of feature $n$", "All $D$ features of example $n$", "The label of example $n$", "The $n$-th parameter"], 1,
      r`$\mathbf X\in\mathbb R^{N\times D}$ has $N$ rows and $D$ columns (rows always come first).
> There is one row per example, so row $n$ belongs to example $n$.
> There is one column per feature, so a row has $D$ entries: all the features of that example.
Think of a spreadsheet with one flower per line and one measurement per column.`),
    mc("formula", "Predicting a house's price (in dollars) from its number of floors, bedrooms and age is…",
      ["classification", "regression", "clustering", "reinforcement learning"], 1,
      r`The type of the output decides.
> A price is a number on a continuous scale: 200,000 or 200,001 are both possible. Predicting such a number is regression.
> If the answer were one of a few categories ("cheap" or "expensive"), it would be classification.
The inputs don't matter for this question.`),
    num("calc", r`The iris feature matrix is $\mathbf X\in\mathbb R^{150\times 4}$. How many numbers does it hold?`, 600,
      r`A matrix in $\mathbb R^{150\times4}$ has 150 rows with 4 numbers each, so it holds $150\cdot4 = 600$ numbers.`),
  ],
  "l1/pipeline": [
    mc("formula", "Why must the test set contain different examples from the training set?",
      ["Otherwise training is slower", "Otherwise the model's performance on new data is overestimated", "Because the test set has no labels", "It doesn't have to"], 1,
      r`We want to know how the model does on new data.
> On an example it trained on, a model can be right just because it remembers the answer.
> So a score on training examples is too good. The real performance on new data is lower.
Only examples the model has never seen give an honest estimate.`),
    mc("formula", "You group customers by purchase behaviour, with no labels. This is…",
      ["supervised learning", "unsupervised learning", "reinforcement learning", "regression"], 1,
      r`Nobody tells the algorithm what the right group is for any customer: there are no labels. Learning without labels is unsupervised. Finding groups of similar points is called clustering.`),
    num("code", "What does this print?", 1.8,
      r`> {{X[:, 3]}} means: all rows, column number 3. Python counts from 0, so this is the fourth column: 0.2, 0.2 and 1.4.
> {{.sum()}} adds them: $0.2 + 0.2 + 1.4 = 1.8$.`,
      r`import numpy as np
X = np.array([[5.1, 3.5, 1.4, 0.2],
              [4.9, 3.0, 1.4, 0.2],
              [7.0, 3.2, 4.7, 1.4]])
print(round(X[:, 3].sum(), 2))`),
  ],
  "l1/model-mse": [
    num("calc", r`Data $x=(1,2,3)$, $y=(2,4,7)$, model $\hat y = 2x$. What is the MSE?`, 1 / 3,
      r`> Predictions $\hat y = 2x$: $2\cdot1 = 2$, $\ 2\cdot2 = 4$, $\ 2\cdot3 = 6$.
> Errors $y - \hat y$: $2-2 = 0$, $\ 4-4 = 0$, $\ 7-6 = 1$.
> Squares: $0, 0, 1$.
> Average over the 3 examples: $\frac{0+0+1}3 = \frac13 \approx 0.333$.`),
    mc("formula", "Why does MSE square the errors?",
      ["To make the number smaller", "So positive and negative errors don't cancel, and big errors count more", "Because the derivative of a square is zero", "To make it a probability"], 1,
      r`Try it with two errors, $+3$ and $-3$.
> Without squaring, their average is $\frac{3 + (-3)}2 = 0$. That looks perfect, although both predictions are wrong.
> With squaring it is $\frac{9+9}2 = 9$. The errors can't cancel.
Squaring also makes big errors count more: an error of 10 costs 100, and an error of 1 costs only 1.`),
    num("code", "What does this print?", 1.0,
      r`> {{w * x + b}}: $2\cdot(0, 1, 2) + 0 = (0, 2, 4)$.
> {{y - ...}}: $(1, 3, 5) - (0, 2, 4) = (1, 1, 1)$.
> {{** 2}} squares each entry: $(1, 1, 1)$. {{.mean()}} averages them: $1.0$.`,
      r`import numpy as np
x = np.array([0., 1., 2.])
y = np.array([1., 3., 5.])
w, b = 2, 0
print(((y - (w * x + b)) ** 2).mean())`),
  ],
  "l1/classification-metrics": [
    num("calc", r`The model predicts $\mathbf p = (0.1, 0.7, 0.2)$ for (cat, dog, bird); the label is dog. What is this example's cross-entropy?`, -Math.log(0.7),
      r`Cross-entropy only looks at the probability given to the correct class.
> The correct class is dog, and the model gave it $0.7$.
> The loss is $-\ln0.7 \approx 0.357$.
The one-hot label $(0, 1, 0)$ does this selection in the formula: it multiplies the other two terms by 0.`),
    num("code", "What does this print? (Round to 3 decimals.)", 2 / 3,
      r`> {{argmax(axis=1)}} gives the position of the largest value in each row. Row 0: 0.8 is at position 1. Row 1: 0.6 is at position 0. Row 2: 0.7 is at position 1. Result: $(1, 0, 1)$.
> Compare with $y = (1, 1, 1)$: True, False, True.
> {{.mean()}} counts True as 1: $\frac23 \approx 0.667$. This is the accuracy.`,
      r`import numpy as np
P = np.array([[0.2, 0.8],
              [0.6, 0.4],
              [0.3, 0.7]])
y = np.array([1, 1, 1])
print((P.argmax(axis=1) == y).mean())`),
    mc("formula", "Two models have the same accuracy. Which score can still tell which one is better?",
      ["Accuracy", "Cross-entropy", "Neither", "The number of parameters"], 1,
      r`> Accuracy only checks which class has the highest probability. A model that says "dog, 51%" and one that says "dog, 99%" get the same score.
> Cross-entropy uses the probability itself: $-\ln0.51 \approx 0.67$ against $-\ln0.99 \approx 0.01$.
So cross-entropy can still see which of the two models is better.`),
    mc("formula", r`What is the CCE of an example where the model gives probability 1 to the correct class?`,
      ["0", "1", r`$\infty$`, "−1"], 0, r`The loss is $-\ln$ of the probability of the correct class. That probability is 1, and $\ln1 = 0$, so the loss is 0: a perfect prediction costs nothing. It gets larger as the probability falls, and goes to infinity as the probability goes to 0.`),
  ],
  "l1/naive-training": [
    num("calc", "Probe-and-step with P = 3 parameters, trying +δ, 0, −δ for each. How many neighbours are evaluated per step?", 26,
      r`> Each parameter has 3 options: up by δ, unchanged, down by δ.
> For 3 parameters that gives $3\cdot3\cdot3 = 27$ combinations.
> One of them changes nothing, and we skip it: $27 - 1 = 26$.`),
    mc("formula", "Why doesn't probe-and-step scale to real models?",
      ["It needs labels", "The number of probes grows exponentially with the number of parameters", "It can't decrease the loss", "It only works for classification"], 1,
      r`The number of neighbours is $3^P - 1$, so every extra parameter triples the work.
> $P = 2$: 8 evaluations. $P = 10$: about 59,000. $P = 20$: about 3.5 billion, for a single step.
Real models have millions of parameters. The gradient gives the best direction directly, without trying neighbours.`),
  ],

  // ---------------- Lecture 2 ----------------
  "l2/capacity": [
    mc("formula", "Training loss 0.01, test loss 0.90. Diagnosis?", ["underfitting", "good fit", "overfitting", "can't tell"], 2,
      r`> The training loss is very low: the model fits the examples it has seen.
> The test loss is much higher: it fails on new ones.
> A large gap between the two is the sign of overfitting. The model memorized instead of learning the pattern.`),
    mc("formula", "Training loss 0.50, test loss 0.52 (and a much better model is possible). Diagnosis?", ["underfitting", "good fit", "overfitting", "can't tell"], 0,
      r`> The two losses are close, so the model isn't memorizing: no overfitting.
> Both are high although a much better model is possible. It can't even fit the training data.
> That is underfitting: the model is too simple, or it was not trained long enough.`),
    mc("formula", "A high-capacity model overfits. Which change is most likely to help?",
      ["Train for more epochs", "Collect more training data", "Use a more complex model", "Evaluate on the training set"], 1,
      r`Overfitting means the model has enough freedom to memorize the training set.
> More data: there is more to memorize, so learning the real pattern becomes the easier way to a low loss. This helps.
> More epochs or a more complex model: even more chance to memorize. This makes it worse.
> Evaluating on the training set only hides the problem.`),
  ],
  "l2/gradient": [
    num("calc", r`$J(\theta) = 3\theta_1^2 + \theta_1\theta_2$. What is $\partial J/\partial\theta_1$ at $\theta = (1, 2)$?`, 8,
      r`A partial derivative with respect to $\theta_1$ treats $\theta_2$ as an ordinary constant.
> $3\theta_1^2$ becomes $3\cdot2\theta_1 = 6\theta_1$.
> $\theta_1\theta_2$ becomes $\theta_2$, just as $\theta_1\cdot5$ would become $5$.
> Together: $6\theta_1 + \theta_2$. At $(1, 2)$: $6\cdot1 + 2 = 8$.`),
    mc("formula", "In which direction does the loss decrease fastest (for a small step)?",
      [r`$\nabla_\theta J$`, r`$-\nabla_\theta J$`, r`perpendicular to $\nabla_\theta J$`, "any direction"], 1,
      r`For a small step of length $\epsilon$, the loss changes by about $\epsilon\cdot\|\nabla J\|\cdot\cos\alpha$. Here $\alpha$ is the angle between the step and the gradient.
> $\cos\alpha$ lies between $-1$ and $1$.
> The loss falls most when $\cos\alpha = -1$, and that is at $\alpha = 180°$: exactly against the gradient.
> At $90°$ the cosine is 0, so moving sideways changes the loss (almost) not at all.`),
    mc("formula", r`A model has $P$ parameters. What is the shape of $\nabla_\theta J$?`,
      ["a scalar", r`$\mathbb R^P$`, r`$\mathbb R^{P\times P}$`, r`$\mathbb R^N$`], 1,
      r`The gradient is the list of all partial derivatives, one per parameter. With $P$ parameters it has $P$ entries, the same shape as $\theta$. It must have that shape, because gradient descent subtracts it from $\theta$.`),
  ],
  "l2/gd": [
    num("calc", r`$J(\theta)=\theta^2$, $\theta_0 = 3$, $\eta = 0.1$. What is $\theta_1$ after one GD step?`, 2.4,
      r`> Derivative: $J'(\theta) = 2\theta$, so at $\theta_0 = 3$ it is $6$.
> Update rule: new = old − learning rate · derivative.
> $\theta_1 = 3 - 0.1\cdot6 = 3 - 0.6 = 2.4$.
The minimum is at 0, so the step went in the right direction.`),
    num("calc", r`For $J(\theta) = 2\theta^2$, above which learning rate does GD diverge?`, 0.5,
      r`> Derivative: $J'(\theta) = 4\theta$.
> Update: $\theta - \eta\cdot4\theta = (1 - 4\eta)\,\theta$. So each step multiplies $\theta$ by the number $1 - 4\eta$.
> The size of $\theta$ grows if this number is above $1$ or below $-1$. Since $\eta > 0$, it can only fall below $-1$.
> $1 - 4\eta < -1$ means $4\eta > 2$, so $\eta > 0.5$.`),
    num("code", "What does this print?", 0.25,
      r`{{theta -= ...}} subtracts learning rate × derivative. The code is gradient descent on $\theta^2$, whose derivative is $2\theta$, with learning rate 0.25.
> First pass: $1 - 0.25\cdot2\cdot1 = 0.5$.
> Second pass: $0.5 - 0.25\cdot2\cdot0.5 = 0.5 - 0.25 = 0.25$.`,
      r`theta = 1.0
for _ in range(2):
    theta -= 0.25 * 2 * theta
print(theta)`),
  ],
  "l2/least-squares": [
    num("calc", r`Data $x=(1,2)$, $y=(1,1)$, model $\hat y = wx+b$ with $w=1$, $b=0$, MSE loss. What is $\partial J/\partial w$?`, 2,
      r`The derivative of the MSE with respect to $w$ is $\frac2N\sum_n r_n\,x_n$. Here $r_n = \hat y_n - y_n$ is the residual (prediction − label).
> Predictions: $1\cdot(1, 2) + 0 = (1, 2)$. Residuals: $(1, 2) - (1, 1) = (0, 1)$.
> Residual × input, added up: $0\cdot1 + 1\cdot2 = 2$.
> Times $\frac2N = \frac22 = 1$: the derivative is $2$.
It is positive, so gradient descent makes $w$ smaller. That is right, because the line is too steep.`),
    num("calc", r`Same setup ($x=(1,2)$, $y=(1,1)$, $w=1$, $b=0$). What is $\partial J/\partial b$?`, 1,
      r`For $b$ the formula is the same without the input: $\frac2N\sum_n r_n$. A change in $b$ moves every prediction by the same amount.
> The residuals are again $(0, 1)$, and their sum is $1$.
> $\frac22\cdot1 = 1$.`),
    num("code", "What does this print?", 0,
      r`> {{residual}}: $1\cdot(1, 2) + 0 - (1, 1) = (0, 1)$.
> {{residual * x}} multiplies entry by entry: $(0\cdot1,\ 1\cdot2) = (0, 2)$. The mean is $1$.
> Times 2 gives the gradient: $2$.
> {{w - lr * 2}}: $1 - 0.5\cdot2 = 0$. It prints 0.0.`,
      r`import numpy as np
x = np.array([1., 2.])
y = np.array([1., 1.])
w, b, lr = 1., 0., 0.5
residual = w * x + b - y
w = w - lr * 2 * (residual * x).mean()
print(w)`),
    mc("formula", "Why does this course's MSE gradient contain a factor 2?",
      ["Because there are two parameters", "Because the objective has no ½ in front, so the 2 from the square stays", "Because of the learning rate", "It's a typo in the slides"], 1,
      r`The 2 comes from differentiating a square: the derivative of $u^2$ is $2u$.
> This course defines the MSE as $\frac1N\sum(\ldots)^2$, with no extra factor, so the 2 stays in the gradient.
> Some books put $\frac12$ in front of the MSE. Then $\frac12\cdot2 = 1$, and the factor disappears.
Both have the same minimum. Only the length of the gradient differs. PyTorch's {{MSELoss}} also has no $\frac12$.`),
  ],
  "l2/autodiff": [
    mc("formula", "In a PyTorch training loop, which line computes the gradients?",
      ["{{opt.zero_grad()}}", "{{loss = loss_fn(model(X), Y)}}", "{{loss.backward()}}", "{{opt.step()}}"], 2,
      r`Match each line to its job.
> {{opt.zero_grad()}} deletes the old gradients.
> {{loss = loss_fn(model(X), Y)}} runs the model and computes the loss.
> {{loss.backward()}} works out the derivative of the loss for every parameter and stores it in {{.grad}}. This is the line we want.
> {{opt.step()}} uses those gradients to change the parameters.`),
    mc("formula", "What goes wrong if you remove {{opt.zero_grad()}}?",
      ["Nothing", "Gradients from previous iterations add up, so the updates are wrong", "The loss is not computed", "The model is reset each epoch"], 1,
      r`{{backward()}} doesn't replace the stored gradient; it adds the new one to it.
> Without resetting, step 2 uses $g_1 + g_2$, step 3 uses $g_1 + g_2 + g_3$, and so on.
> Old gradients belong to old parameter values, so the updates point in the wrong direction and become too large.
No error is shown, which makes this bug hard to notice.`),
    mc("formula", "Which line performs $\\theta \\leftarrow \\theta - \\eta\\nabla_\\theta J$?",
      ["{{opt.step()}}", "{{loss.backward()}}", "{{nn.MSELoss()}}", "{{opt.zero_grad()}}"], 0,
      r`$\theta \leftarrow \theta - \eta\nabla J$ changes the parameters, and that is the optimizer's job: {{opt.step()}}. {{loss.backward()}} only computes $\nabla J$ and changes nothing.`),
  ],
  "l2/momentum": [
    num("calc", r`Momentum with $\rho = 0.9$, $\eta = 0.1$, $\mathbf v_0 = 0$, and the gradient is $1$ at both steps. What is $v_2$?`, -0.19,
      r`Use the velocity rule $v_{new} = \rho\cdot v_{old} - \eta\cdot g$ twice.
> Step 1: $0.9\cdot0 - 0.1\cdot1 = -0.1$.
> Step 2: $0.9\cdot(-0.1) - 0.1\cdot1 = -0.09 - 0.1 = -0.19$.
The second step is almost twice as long as the first, because both gradients point the same way.`),
    mc("formula", r`What does momentum reduce to when $\rho = 0$?`, ["Adam", "plain gradient descent", "SGD with B = 1", "it stops moving"], 1,
      r`$\rho$ says how much of the old velocity is kept. Put in $\rho = 0$:
> $v_{new} = 0\cdot v_{old} - \eta\nabla J = -\eta\nabla J$. The past is forgotten.
> $\theta_{new} = \theta + v_{new} = \theta - \eta\nabla J$.
That is the update of plain gradient descent.`),
    num("code", "What does this print?", -0.05,
      r`The loop runs twice, first with gradient $1$, then with $-1$.
> Pass 1: $v = 0.5\cdot0 - 0.1\cdot1 = -0.1$, then $\theta = 0 + (-0.1) = -0.1$.
> Pass 2: $v = 0.5\cdot(-0.1) - 0.1\cdot(-1) = -0.05 + 0.1 = 0.05$, then $\theta = -0.1 + 0.05 = -0.05$.
Plain gradient descent would move back by the full 0.1. Momentum still remembers half of the first step, so it moves back less.`,
      r`v, theta = 0.0, 0.0
for g in [1, -1]:
    v = 0.5 * v - 0.1 * g
    theta += v
print(round(theta, 3))`),
  ],
  "l2/sgd": [
    num("calc", "N = 1000 examples, batch size B = 50, 3 epochs. How many parameter updates?", 60,
      r`> Updates per epoch: $N/B = 1000/50 = 20$. Each minibatch gives one update.
> Three epochs: $3\cdot20 = 60$.`),
    mc("formula", "SGD with batch size B = N is…", ["online SGD", "gradient descent", "Adam", "momentum"], 1,
      r`$B$ is the number of examples used for one gradient. With $B = N$ every step uses the whole data set, so nothing is random any more and the gradient is exact. That is plain gradient descent.`),
    mc("formula", "SGD's loss stops improving at a 'noise floor'. What's the standard fix?",
      ["Increase the learning rate", "Decrease the learning rate over training (a schedule)", "Use batch size 1", "Stop shuffling"], 1,
      r`A minibatch gradient is the true gradient plus some random noise.
> Near the minimum the true gradient is almost 0, so the noise is what moves the parameters. They jump around the minimum instead of settling.
> The size of the jumps is proportional to the learning rate.
> So lowering the learning rate over time makes the jumps smaller, and the loss gets closer to its minimum.`),
    num("calc", r`Exponential schedule $\eta_t = \eta_0\gamma^t$ with $\eta_0 = 0.1$, $\gamma = 0.5$. What is $\eta_3$?`, 0.0125,
      r`> $\gamma^3 = 0.5\cdot0.5\cdot0.5 = 0.125$.
> $\eta_3 = 0.1\cdot0.125 = 0.0125$.
In words: the learning rate is halved at every step, three times.`),
  ],
  "l2/adam": [
    mc("formula", r`In Adam, what does $\mathbf s$ (with decay rate $\beta_2$) track?`,
      ["the average gradient (direction)", "the average squared gradient (scale) per parameter", "the learning rate schedule", "the loss"], 1,
      r`Adam keeps two running averages for every parameter.
> $\mathbf v$ averages the gradient itself. It says in which direction to go.
> $\mathbf s$ averages the squared gradient. Squares lose the sign, so $\mathbf s$ only says how large the gradients usually are.
> The step is $\eta\,\mathbf v/\sqrt{\mathbf s}$. Dividing by $\sqrt{\mathbf s}$ gives parameters with large gradients a smaller multiplier.`),
    num("calc", r`First Adam step, $\mathbf s_0 = 0$, $\beta_2 = 0.999$, gradient $g = 2$. What is $s_1$?`, 0.004,
      r`The rule is $s_{new} = \beta_2\,s_{old} + (1 - \beta_2)\,g^2$.
> First part: $0.999\cdot0 = 0$.
> Second part: $(1 - 0.999)\cdot2^2 = 0.001\cdot4 = 0.004$.
> Together: $0.004$.
Only 0.1% of the new value goes in at each step, so $s$ changes slowly.`),
    mc("code", "What does this print?",
      ["[0.0316 0.0316]", "[0.001 0.01]", "[0.0316 0.316]", "[0.1 1.]"], 0,
      r`Compute it for both entries of $g = (1, 10)$.
> {{v}} $= 0.1\cdot g = (0.1,\ 1)$.
> {{s}} $= 0.001\cdot g^2 = (0.001,\ 0.1)$. Square roots: $(0.0316,\ 0.316)$.
> $0.01\cdot\frac{0.1}{0.0316} \approx 0.0316$ and $0.01\cdot\frac1{0.316} \approx 0.0316$.
The second gradient is ten times as large, but the steps are equal. Dividing by $\sqrt s$ removes the size of the gradient.`,
      r`import numpy as np
g = np.array([1., 10.])
v = (1 - 0.9) * g
s = (1 - 0.999) * g * g
print((0.01 / np.sqrt(s) * v).round(4))`),
    mc("formula", r`What does $\odot$ mean in $\mathbf g\odot\mathbf g$?`,
      ["dot product (a scalar)", "element-wise product (a vector)", "outer product (a matrix)", "matrix inverse"], 1,
      r`$\odot$ multiplies entries at the same position, and the result has the same shape.
> Example: $(2, 3)\odot(2, 3) = (4, 9)$.
> A dot product would also add them up: $4 + 9 = 13$, a single number.
In NumPy, {{g * g}} is the element-wise product and {{g @ g}} is the dot product.`),
  ],
  "l2/hyperparams": [
    mc("formula", "Why shouldn't you choose hyperparameters by their test-set performance?",
      ["The test set is too small", "Test information leaks into your choices, so the final estimate of generalization is too optimistic", "It would make training slower", "The test set has no labels"], 1,
      r`Trying several settings and keeping the one with the best test score also keeps the one that was luckiest on this test set.
> The reported score is then higher than what you would get on fresh data.
> The test set no longer plays the role of unseen data, because it was used to make a decision.
The fix is a third part of the data, the validation set, for choosing. The test set is used once, at the end.`),
    mc("formula", "Early stopping decides when to stop based on…", ["the training loss", "the validation loss", "the test loss", "the learning rate"], 1,
      r`> The training loss usually keeps falling, so it never says "stop".
> The validation loss shows how the model does on data it isn't trained on. When it starts to rise, the model has begun to overfit.
> The test loss must not be used for any decision, and stopping is a decision.`),
    mc("formula", "Which of these is NOT a hyperparameter?", ["learning rate η", "batch size B", "the weight w of a linear model", "number of epochs"], 2,
      r`A hyperparameter is set by you before training. Learning rate, batch size and number of epochs are. The weight $w$ is changed by training in every step, so it is a parameter.`),
  ],

  // ---------------- Lecture 3 ----------------
  "l3/vector-form": [
    num("calc", r`$\mathbf x = (2, 1)$, $\mathbf w = (3, -1)$, $b = 0.5$. What is $\hat y = \theta^\top\tilde{\mathbf x}$?`, 5.5,
      r`The tilde means: a 1 has been added at the end of $\mathbf x$, so that the bias becomes an ordinary weight.
> $\tilde{\mathbf x} = (2, 1, 1)$ and $\theta = (3, -1, 0.5)$: weights first, bias last.
> Multiply entries at the same position: $3\cdot2 = 6$, $\ -1\cdot1 = -1$, $\ 0.5\cdot1 = 0.5$.
> Add them: $6 - 1 + 0.5 = 5.5$.`),
    num("calc", r`What is $\mathbf a^\top\mathbf b$ for $\mathbf a = (2,-1)$, $\mathbf b = (1,2)$?`, 0,
      r`$\mathbf a^\top\mathbf b$ is the dot product: multiply entries at the same position, then add.
> $2\cdot1 = 2$ and $-1\cdot2 = -2$.
> $2 + (-2) = 0$.
A dot product of 0 means the two vectors are at a right angle to each other.`),
    mc("formula", r`A linear regression model with $D$ features has how many parameters?`, [r`$D$`, r`$D+1$`, r`$2D$`, r`$N$`], 1,
      r`The model is $\hat y = w_1x_1 + w_2x_2 + \dots + w_Dx_D + b$. That is one weight for each of the $D$ features, plus one bias: $D + 1$ numbers to learn. The number of examples $N$ plays no role.`),
    mc("code", "What does this print?", ["(2,)", "(2, 2)", "(1, 2)", "(4,)"], 1,
      r`> {{np.column_stack}} puts the arrays next to each other as columns.
> First column: the feature values $(1, 2)$. Second column: ones, for the bias.
> Result: [[1, 1], [2, 1]]. Two rows (examples) and two columns: (2, 2).`,
      r`import numpy as np
X = np.column_stack([np.array([1., 2.]), np.ones(2)])
print(X.shape)`),
  ],
  "l3/one-step": [
    num("calc", r`$\tilde{\mathbf X}$ rows $(1,1)$ and $(2,1)$, $\mathbf y = (1,3)$, $\theta = (1, 0)$. What is the MSE?`, 0.5,
      r`> Predictions $\tilde{\mathbf X}\theta$: row 1 gives $1\cdot1 + 1\cdot0 = 1$, row 2 gives $2\cdot1 + 1\cdot0 = 2$.
> Residuals (prediction − label): $1 - 1 = 0$ and $2 - 3 = -1$.
> Squares: $0$ and $1$. Average: $\frac{0 + 1}2 = 0.5$.`),
    num("calc", r`Same setup. What is the first entry of $\nabla_\theta J = \tfrac2N\tilde{\mathbf X}^\top\mathbf r$ (the derivative w.r.t. $w$)?`, -2,
      r`$\tilde{\mathbf X}^\top\mathbf r$ multiplies each column of $\tilde{\mathbf X}$ with the residuals.
> Residuals from before: $\mathbf r = (0, -1)$.
> The first column (the feature) is $(1, 2)$: $1\cdot0 + 2\cdot(-1) = -2$.
> Times $\frac2N = \frac22 = 1$: the derivative with respect to $w$ is $-2$.
It is negative, so gradient descent increases $w$. That is right, because the second prediction was too low.`),
    mc("formula", r`$\tilde{\mathbf X}\in\mathbb R^{N\times(D+1)}$, $\mathbf r\in\mathbb R^N$. What is the shape of {{X.T @ r}}?`,
      [r`$(N,)$`, r`$(D+1,)$`, r`$(N, D+1)$`, "it's an error"], 1, r`> $\tilde{\mathbf X}$ is $(N, D+1)$, so its transpose is $(D+1, N)$.
> $(D+1, N)$ times $(N,)$: the inner $N$s match and disappear, which leaves $(D+1,)$.
That is the shape of $\theta$ ($D$ weights and a bias), as it must be for a gradient.`),
    mc("code", "What does this print?", ["[1.2 0.1]", "[0.8 -0.1]", "[1. 0.]", "[3. 1.]"], 0,
      r`This is one step of gradient descent: new = old − learning rate × gradient.
> {{r}}: predictions $(1, 2)$ minus labels $(1, 3)$ gives $(0, -1)$.
> {{X.T @ r}}: first entry $1\cdot0 + 2\cdot(-1) = -2$, second entry $1\cdot0 + 1\cdot(-1) = -1$.
> {{0.1 * 2 / 2}} is $0.1$.
> $\theta = (1, 0) - 0.1\cdot(-2, -1) = (1 + 0.2,\ 0 + 0.1) = (1.2,\ 0.1)$.`,
      r`import numpy as np
X = np.array([[1., 1.], [2., 1.]])
y = np.array([1., 3.])
theta = np.array([1., 0.])
r = X @ theta - y
theta = theta - 0.1 * 2 / 2 * X.T @ r
print(theta)`),
  ],
  "l3/closed-form": [
    num("calc", r`$\tilde{\mathbf X}^\top\tilde{\mathbf X} = \begin{pmatrix}2&1\\1&1\end{pmatrix}$ and $\tilde{\mathbf X}^\top\mathbf y = (3, 2)$. What is $w$ in $\theta^\star = (w, b)$?`, 1,
      r`We need $\theta^\star = (\tilde{\mathbf X}^\top\tilde{\mathbf X})^{-1}\,\tilde{\mathbf X}^\top\mathbf y$, so first the inverse of a 2×2 matrix.
> Rule: the inverse of $\begin{pmatrix}a&b\\c&d\end{pmatrix}$ is $\dfrac1{ad - bc}\begin{pmatrix}d&-b\\-c&a\end{pmatrix}$.
> Here $ad - bc = 2\cdot1 - 1\cdot1 = 1$, so the inverse is $\begin{pmatrix}1&-1\\-1&2\end{pmatrix}$.
> First entry of inverse times $(3, 2)$: $1\cdot3 + (-1)\cdot2 = 1$. That is $w$.
> Second entry: $-1\cdot3 + 2\cdot2 = 1$. That is $b$.`),
    mc("formula", "A twice-differentiable loss is convex exactly when…",
      ["its gradient is zero", "its Hessian is positive semi-definite everywhere", "it has a closed-form minimum", "it is a polynomial"], 1,
      r`In one dimension, a function is convex if its second derivative is never negative: it only bends upwards. The Hessian is the second derivative for several parameters.
> "Positive semi-definite" means $\mathbf v^\top\mathbf H\mathbf v \ge 0$ for every direction $\mathbf v$.
> $\mathbf v^\top\mathbf H\mathbf v$ is the curvature in direction $\mathbf v$. So the loss never bends downwards, in any direction, at any point.`),
    mc("formula", r`The Hessian has condition number $\kappa = \lambda_{\max}/\lambda_{\min} = 10\,000$. What does this mean for GD?`,
      ["It converges in one step", "The loss bowl is very elongated, so GD converges slowly", "The loss is not convex", "The learning rate doesn't matter"], 1,
      r`$\lambda_{\max}$ is the curvature in the steepest direction, and $\lambda_{\min}$ the one in the flattest direction.
> $\kappa = 10{,}000$ means one direction is 10,000 times as curved as the other. The loss is a long, narrow valley.
> The learning rate must be small enough for the steep direction, or the steps overshoot.
> With such a small learning rate, progress along the flat direction is tiny. So training is slow.`),
    mc("formula", "Does the linear-regression Hessian $\\tfrac2N\\tilde{\\mathbf X}^\\top\\tilde{\\mathbf X}$ depend on θ?",
      ["Yes", "No — the loss bowl has one fixed shape"], 1, r`Look at the formula: it contains the inputs $\tilde{\mathbf X}$ and $N$, but no $\theta$. So the curvature is the same everywhere. It is like $J = 3\theta^2$: the second derivative is 6 at every point.`),
  ],
  "l3/logistic": [
    num("calc", r`What is $\sigma(0)$?`, 0.5, r`> $\sigma(z) = \dfrac1{1 + e^{-z}}$. At $z = 0$ we need $e^0 = 1$.
> $\sigma(0) = \dfrac1{1 + 1} = \dfrac12$.
A score of 0 means "undecided": probability one half.`),
    num("calc", r`BCE of one example with $y = 1$ and $\hat y = 0.8$?`, -Math.log(0.8),
      r`Binary cross-entropy: $-\left[y\ln\hat y + (1 - y)\ln(1 - \hat y)\right]$.
> With $y = 1$ the second part is multiplied by $1 - 1 = 0$, so it disappears.
> What is left: $-\ln0.8 \approx 0.223$.`),
    num("calc", r`What is the sigmoid's derivative $\sigma'(z)$ at $z = 0$?`, 0.25, r`The sigmoid has a handy derivative: $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$.
> $\sigma(0) = 0.5$.
> $\sigma'(0) = 0.5\cdot(1 - 0.5) = 0.25$.
This is the largest slope the sigmoid ever has. Everywhere else it is flatter.`),
    mc("formula", r`$\theta = (w_1, w_2, b) = (1, 1, -5)$. Where is the decision boundary?`,
      [r`$x_1 + x_2 = 5$`, r`$x_1 + x_2 = -5$`, r`$x_1 = x_2$`, r`$\sigma(x_1+x_2) = 5$`], 0,
      r`The boundary is where the model is undecided: $\hat y = 0.5$, which happens exactly when the score is 0.
> Score: $1\cdot x_1 + 1\cdot x_2 - 5$.
> Set it to 0: $x_1 + x_2 - 5 = 0$, so $x_1 + x_2 = 5$.
That is a straight line. Points with a larger sum get class 1.`),
  ],
  "l3/logistic-train": [
    num("calc", r`One example, $\hat y = 0.9$, $y = 0$, $\tilde{\mathbf x} = (2, 1)$. What is the first entry of $\nabla_\theta J_n = (\hat y - y)\tilde{\mathbf x}$?`, 1.8,
      r`The gradient for one example is (prediction − label) × input.
> Error: $0.9 - 0 = 0.9$.
> First entry: $0.9\cdot2 = 1.8$. (The second entry, for the bias, is $0.9\cdot1 = 0.9$.)
It is positive, so gradient descent lowers $w$. That lowers the prediction, which was too high.`),
    mc("formula", "Why does logistic regression have no closed-form solution?",
      ["Its loss is not convex", "θ sits inside the non-linear sigmoid, so ∇J = 0 can't be solved for θ", "It has too many parameters", "BCE has no gradient"], 1,
      r`A closed form means solving "gradient = 0" for $\theta$.
> Linear regression: the gradient contains $\tilde{\mathbf X}\theta$, which is linear in $\theta$. Solving a linear equation is easy.
> Logistic regression: the gradient contains $\sigma(\tilde{\mathbf X}\theta)$. $\theta$ is stuck inside the sigmoid, inside a sum over all examples, and can't be brought to one side.
The loss is still convex, so gradient descent reliably finds the minimum.`),
    mc("formula", "Which gradient contains a factor 2?",
      ["linear regression with MSE", "logistic regression with BCE", "both", "neither"], 0,
      r`Both gradients are the average of (prediction − label) × input. The difference is one factor.
> MSE differentiates a square, and that brings down a 2: $\frac2N\tilde{\mathbf X}^\top(\hat{\mathbf y} - \mathbf y)$.
> Cross-entropy has a log and a sigmoid instead. Their derivatives cancel neatly and leave no extra factor: $\frac1N\tilde{\mathbf X}^\top(\hat{\mathbf y} - \mathbf y)$.`),
    mc("code", "What does this print?", ["[-0.5  0. ]", "[0.5 0.5]", "[-1.  0.]", "[ 1. -0.5]"], 0,
      r`> {{np.exp(-np.zeros(2))}} is $(1, 1)$, so {{y_hat}} $= \frac1{1+1} = 0.5$ for both examples.
> Errors {{y_hat - y}}: $(0.5 - 0,\ 0.5 - 1) = (0.5,\ -0.5)$.
> {{X.T @ error}}, first column $(1, 3)$: $1\cdot0.5 + 3\cdot(-0.5) = -1$.
> Second column $(1, 1)$: $0.5 - 0.5 = 0$.
> Divide by $N = 2$: $(-0.5,\ 0)$.`,
      r`import numpy as np
X = np.array([[1., 1.], [3., 1.]])
y = np.array([0., 1.])
y_hat = 1 / (1 + np.exp(-np.zeros(2)))
print(X.T @ (y_hat - y) / 2)`),
  ],
  "l3/multiclass": [
    num("calc", r`What is the first softmax probability for logits $\mathbf z = (0, 0, 0)$?`, 1 / 3, r`Softmax: $e$ to each logit, divided by the sum of all of them.
> $e^0 = 1$ for all three, and the sum is 3.
> Each probability is $\frac13$.
Equal scores always give equal probabilities.`),
    num("calc", r`Logits $\mathbf z = (\ln 3,\ 0)$. What is $\hat y_1 = \mathrm{softmax}(\mathbf z)_1$?`, 0.75,
      r`> $e^{\ln3} = 3$, because $e$ and $\ln$ undo each other. And $e^0 = 1$.
> Sum: $3 + 1 = 4$.
> First probability: $\frac34 = 0.75$.`),
    num("calc", "Multiclass logistic regression on MNIST: D = 784 pixels, K = 10 classes. How many parameters?", 7850,
      r`Each class has its own weights and its own bias.
> One class: 784 weights (one per pixel) + 1 bias = 785.
> Ten classes: $10\cdot785 = 7850$.`),
    mc("code", "What does this print?", ["(2,)", "(2, 1)", "(1, 2)", "(2, 2)"], 1,
      r`> {{E}} has shape (2, 2): 2 examples and 2 classes.
> {{sum(axis=1)}} adds along each row, which gives one sum per example. Without {{keepdims}} the shape would be (2,).
> {{keepdims=True}} keeps the summed axis with size 1: (2, 1).
This is needed so that {{E / sum}} divides each row by its own sum.`,
      r`import numpy as np
Z = np.array([[1., 1.], [0., 2.]])
E = np.exp(Z)
print(E.sum(axis=1, keepdims=True).shape)`),
    mc("formula", "You add the same constant c to all K logits. What happens to the softmax probabilities?",
      ["They all increase", "They don't change", "They become uniform", "They no longer sum to 1"], 1,
      r`> Adding $c$ to a logit multiplies its exponential: $e^{z + c} = e^c\cdot e^z$.
> So the top of the fraction gets the factor $e^c$, and so does every term at the bottom.
> $\dfrac{e^c\,e^{z_k}}{e^c\sum_je^{z_j}}$: the factor cancels.
Only the differences between the logits matter.`),
  ],
  "l3/summary": [
    mc("formula", "Which of the three linear models has a closed-form solution?",
      ["linear regression", "logistic regression", "multiclass logistic regression", "all three"], 0,
      r`A closed form needs an equation that can be solved for $\theta$.
> Linear regression with MSE: the loss is a quadratic function of $\theta$, so its gradient is linear. "Gradient = 0" is a linear system, which can be solved.
> The other two have $\theta$ inside a sigmoid or a softmax, and there is no way to isolate it. They need gradient descent.`),
    mc("formula", "Logistic regression is trained with which objective?", ["MSE", "BCE", "CCE", "accuracy"], 1, r`The model outputs one probability for a yes/no question, and the matching loss is binary cross-entropy (BCE). MSE belongs to linear regression. CCE is for more than two classes. Accuracy can't be used for training, because it only changes in jumps and has no useful slope.`),
    mc("formula", "What structure do all three models' gradients share?",
      ["(prediction − label) × input", "label × weight", "loss × learning rate", "they have nothing in common"], 0,
      r`All three have the same form: (prediction − label) × input, averaged over the examples.
> Linear: $\frac2N\tilde{\mathbf X}^\top(\hat{\mathbf y} - \mathbf y)$. The 2 comes from the square in the MSE.
> Logistic: $\frac1N\tilde{\mathbf X}^\top(\hat{\mathbf y} - \mathbf y)$.
> Multiclass: $\frac1N(\hat{\mathbf Y} - \mathbf Y)^\top\tilde{\mathbf X}$. This is the same thing for every class at once, so the result is a matrix.`),
  ],

  // ---------------- Lecture 4 ----------------
  "l4/basis": [
    mc("formula", r`Why is linear regression on transformed features $\tilde\phi(\mathbf x)$ still convex?`,
      ["Because φ is linear", "Because the model is still linear in the parameters θ", "Because the data is separable", "It isn't convex"], 1,
      r`Convexity is about how the loss depends on $\theta$, not on $x$.
> $\phi$ is applied to the inputs before training. For each example the features are then fixed numbers.
> The prediction is $\theta_1\phi_1 + \theta_2\phi_2 + \dots$: still linear in $\theta$.
> So the loss is the same kind of bowl as in ordinary linear regression.`),
    mc("formula", "One class lies inside a circle around the origin, the other outside. Which transform makes them linearly separable?",
      [r`$\phi(\mathbf x) = (x_1^2, x_2^2)$`, r`$\phi(\mathbf x) = (x_1, x_2)$`, r`$\phi(\mathbf x) = (x_1 + x_2)$`, r`$\phi(\mathbf x) = (2x_1, 2x_2)$`], 0,
      r`A circle around the origin is all points with $x_1^2 + x_2^2 = r^2$.
> Use the new features $\phi_1 = x_1^2$ and $\phi_2 = x_2^2$.
> The circle becomes $\phi_1 + \phi_2 = r^2$, which is the equation of a straight line.
> Points inside the circle have a smaller sum and lie on one side. Points outside lie on the other.
The other choices only stretch or add the old features, and a circle doesn't become a line that way.`),
    num("calc", r`Polynomial features of order $M=3$: $\tilde\phi(x) = (x, x^2, x^3, 1)$. With $\theta = (1, 0, 0.5, -1)$, what is $\hat y$ at $x = 2$?`, 5,
      r`> Features at $x = 2$: $(2,\ 2^2,\ 2^3,\ 1) = (2, 4, 8, 1)$.
> Multiply by $\theta = (1, 0, 0.5, -1)$ position by position: $2,\ 0,\ 4,\ -1$.
> Add: $2 + 0 + 4 - 1 = 5$.`),
  ],
  "l4/polyfit": [
    num("calc", r`N = 10 points, polynomial order M = 9. How many columns does the design matrix $\tilde{\boldsymbol\Phi}$ have?`, 10,
      r`The design matrix has one row per point and one column per feature.
> The features are $x, x^2, \dots, x^9$: 9 columns.
> The bias needs one more column of ones: $9 + 1 = 10$.
The 10 points are the rows. That both numbers are 10 is a coincidence of this example.`),
    mc("formula", "With M = 9 and N = 10 training points, what is the training MSE of the closed-form fit (typically)?",
      ["about 0", "about 1", "very large", "undefined"], 0,
      r`> A degree-9 polynomial has 10 parameters (9 weights and a bias).
> 10 points give 10 equations. With 10 unknowns they can all be satisfied exactly, so the curve goes through every point.
> Every error is 0, so the training MSE is 0.
That is not a success. The points contain noise, and the curve follows the noise too: overfitting.`),
    mc("code", "What does this print?", ["[2. 4. 8. 1.]", "[1. 2. 4. 8.]", "[1. 1. 1. 1.]", "[2. 4. 6. 1.]"], 0,
      r`> {{x**m for m in range(1, M + 1)}} gives the columns $x^1, x^2, x^3$. {{range(1, 4)}} stops before 4.
> {{np.ones_like(x)}} adds the column of ones at the end.
> {{Phi[1]}} is row 1, the second point, $x = 2$: $(2, 4, 8, 1)$.`,
      r`import numpy as np
x = np.array([1., 2.])
M = 3
Phi = np.column_stack([x**m for m in range(1, M + 1)] + [np.ones_like(x)])
print(Phi[1])`),
  ],
  "l4/regularization": [
    num("calc", r`$\nabla_\theta J = (1, -2)$, $\lambda = 0.5$, $\theta = (2, 2)$. What is the first entry of $\nabla_\theta\tilde J = \nabla J + \lambda\theta$?`, 2,
      r`The penalty $\frac\lambda2\|\theta\|^2$ has the gradient $\lambda\theta$, which is added to the gradient of the loss.
> $\lambda\theta = 0.5\cdot(2, 2) = (1, 1)$.
> Sum: $(1, -2) + (1, 1) = (2, -1)$. The first entry is $2$.`),
    num("calc", r`Weight decay: $\theta \leftarrow (1-\eta\lambda)\theta - \eta\nabla J$. With $\eta = 0.1$, $\lambda = 0.5$, by what factor is θ shrunk each step?`, 0.95,
      r`The factor in front of $\theta$ is $1 - \eta\lambda$.
> $\eta\lambda = 0.1\cdot0.5 = 0.05$.
> $1 - 0.05 = 0.95$.
So each step first shrinks every weight by 5% and then follows the data. That is why it is called weight decay.`),
    mc("formula", "What happens when λ is much too large?",
      ["overfitting", "underfitting: the weights are pushed too close to 0", "nothing", "GD diverges"], 1,
      r`Training now minimizes (loss on the data) + (price of large weights).
> If $\lambda$ is huge, the price dominates. The cheapest solution is to make all weights almost 0.
> With weights near 0 the model gives almost the same output for every input. It can't even fit the training data: underfitting.`),
    num("calc", r`In $\theta^\star = (\tilde{\boldsymbol\Phi}^\top\tilde{\boldsymbol\Phi} + \tfrac{N\lambda}{2}\mathbf I)^{-1}\tilde{\boldsymbol\Phi}^\top\mathbf y$ with $N = 4$, $\lambda = 0.5$: what is added to each diagonal entry?`, 1,
      r`> The added term is $\frac{N\lambda}2\mathbf I$. $\mathbf I$ has ones on the diagonal and zeros elsewhere, so each diagonal entry grows by $\frac{N\lambda}2$.
> $\dfrac{4\cdot0.5}2 = 1$.`),
  ],
  "l4/mlp": [
    num("calc", "A two-layer MLP with D = 4 inputs, H = 5 hidden neurons, K = 3 outputs. How many parameters?", 43,
      r`Count each layer: (inputs + 1) × outputs. The $+1$ is the bias of each neuron.
> Input to hidden: $(4 + 1)\cdot5 = 25$.
> Hidden to output: $(5 + 1)\cdot3 = 18$.
> Total: $25 + 18 = 43$.`),
    mc("formula", r`What is the shape of $\mathbf W^{(1)}$ (inputs $D$ → $H$ hidden neurons)?`, [r`$D\times H$`, r`$H\times D$`, r`$H\times H$`, r`$(D+1)\times H$`], 1,
      r`The layer computes $\mathbf z = \mathbf W\mathbf x + \mathbf b$. It takes $D$ numbers and must give $H$ numbers.
> $(H\times D)$ times $D$ gives $H$. ✓
> In words: each of the $H$ neurons has its own row, with one weight for each of the $D$ inputs.`),
    mc("formula", "What if every activation is the identity f(z) = z?",
      ["The network becomes more expressive", "The whole MLP collapses to a single linear (affine) model", "Training becomes impossible", "Nothing changes"], 1,
      r`Write out two layers without an activation.
> Layer 1: $\mathbf h = \mathbf W_1\mathbf x + \mathbf b_1$.
> Layer 2: $\mathbf W_2\mathbf h + \mathbf b_2 = \mathbf W_2\mathbf W_1\,\mathbf x + (\mathbf W_2\mathbf b_1 + \mathbf b_2)$.
> $\mathbf W_2\mathbf W_1$ is one matrix and the bracket is one vector. So this is a single linear layer.`),
    mc("code", "What does this print?", ["[0. 0.]", "[0. 2.]", "[0. -1.]", "[1. 1.]"], 0,
      r`> {{W1 @ x}}: row 1 gives $1\cdot1 + (-1)\cdot1 = 0$, row 2 gives $2\cdot1 + 0\cdot1 = 2$.
> {{+ b1}}: $(0 + 0,\ 2 - 3) = (0, -1)$.
> {{np.maximum(0, ...)}} is the ReLU, which turns $-1$ into 0: $(0, 0)$.`,
      r`import numpy as np
W1 = np.array([[1., -1.], [2., 0.]])
b1 = np.array([0., -3.])
x = np.array([1., 1.])
print(np.maximum(0, W1 @ x + b1))`),
  ],
  "l4/activations": [
    num("calc", r`What is $\mathrm{ReLU}'(-2)$?`, 0, r`ReLU is $\max(0, z)$. For negative $z$ it is constantly 0, and a constant has slope 0. Since $-2 < 0$, the answer is 0. (For positive $z$ the slope is 1.)`),
    num("calc", r`What is $\tanh'(0)$?`, 1, r`The derivative of tanh is $1 - \tanh^2(z)$.
> $\tanh(0) = 0$.
> $1 - 0^2 = 1$.
This is its largest slope: tanh is steepest in the middle.`),
    mc("formula", "Why can sigmoid/tanh activations slow down learning in deep networks?",
      ["They are expensive to compute", "They saturate: for large |z| the derivative is ≈ 0, so gradients vanish", "Their output is not a probability", "They are linear"], 1,
      r`> For large positive or negative $z$, both curves are almost flat, so their slope is close to 0. This is called saturation.
> Backpropagation multiplies the gradient by this slope at every layer.
> Multiplying by numbers near 0 again and again leaves almost nothing for the early layers. They stop learning.`),
  ],
  "l4/nonconvex-uat": [
    mc("formula", "What does the universal approximation theorem NOT guarantee?",
      ["that a one-hidden-layer MLP can represent any continuous function closely", "that gradient descent will find those parameters", "that more neurons can help", "that the activation must be non-polynomial"], 1,
      r`The theorem is about what a network can represent.
> It says: weights exist that make the network as accurate as you like.
> It doesn't say how to find them. Training can end in a worse solution, because the loss is not convex.`),
    num("calc", "Approximating a function with sigmoid pulses on 15 intervals. How many hidden neurons?", 30, r`> One pulse is "switch on, then switch off". Each switch is one sigmoid neuron, so a pulse needs 2 neurons.
> The function is built from one pulse per interval: $15\cdot2 = 30$.`),
    num("calc", r`Tiny net $\hat y = w_1\mathrm{ReLU}(\nu_1) + w_2\mathrm{ReLU}(\nu_2)$, data $(x,y) = (1,1)$, $J = (\hat y - y)^2$. What is $J$ at $\theta = (\tfrac12,\tfrac12,\tfrac12,\tfrac12)$?`, 0.25,
      r`All four parameters are $\frac12$, and $x = 1$.
> $\mathrm{ReLU}\left(\tfrac12\right) = \tfrac12$.
> $\hat y = \tfrac12\cdot\tfrac12 + \tfrac12\cdot\tfrac12 = \tfrac14 + \tfrac14 = \tfrac12$.
> $J = \left(\tfrac12 - 1\right)^2 = \tfrac14$.
This point is halfway between two perfect solutions, $(1, 0, 1, 0)$ and $(0, 1, 0, 1)$, which both have $J = 0$. For a convex loss, the point halfway between them could not be worse than both. So this loss is not convex.`),
  ],
  "l4/backprop-scalar": [
    num("calc", r`$h_1 = w_1x$, $h_2 = w_2h_1$, $J = (h_2 - y)^2$ with $x = 1$, $y = 0$, $w_1 = 2$, $w_2 = 3$. What is $\partial J/\partial w_2$?`, 24,
      r`First forwards to get the values, then backwards.
> $h_1 = w_1x = 2\cdot1 = 2$, and $h_2 = w_2h_1 = 3\cdot2 = 6$.
> Derivative of the loss: $\dfrac{dJ}{dh_2} = 2(h_2 - y) = 2(6 - 0) = 12$.
> $h_2 = w_2h_1$, so its derivative with respect to $w_2$ is $h_1 = 2$.
> Multiply: $12\cdot2 = 24$.`),
    num("calc", r`Same setup. What is $\partial J/\partial w_1$?`, 36,
      r`Start from the value we already have, $\dfrac{dJ}{dh_2} = 12$, and go further back.
> Through $h_2 = w_2h_1$: the derivative with respect to $h_1$ is $w_2 = 3$. So $\dfrac{dJ}{dh_1} = 12\cdot3 = 36$.
> Through $h_1 = w_1x$: the derivative with respect to $w_1$ is $x = 1$. So $\dfrac{\partial J}{\partial w_1} = 36\cdot1 = 36$.`),
    mc("formula", "What makes backpropagation efficient?",
      ["It uses finite differences", "Each intermediate derivative dJ/dh is computed once and reused for everything before it", "It skips the forward pass", "It only computes the largest gradients"], 1,
      r`Every weight in an early layer needs the same derivatives of the later layers.
> Computing each weight's derivative separately would repeat that work again and again.
> Backpropagation goes from the loss to the input once. At each layer it uses the result of the layer after it.
So all gradients together cost about as much as a few forward passes, however many weights there are.`),
  ],
  "l4/backprop-vector": [
    mc("formula", r`For $\mathbf z = \mathbf W\mathbf x + \mathbf b$, what is $\nabla_{\mathbf x}J$?`,
      [r`$\mathbf W\nabla_{\mathbf z}J$`, r`$\mathbf W^\top\nabla_{\mathbf z}J$`, r`$(\nabla_{\mathbf z}J)\mathbf x^\top$`, r`$\nabla_{\mathbf z}J$`], 1,
      r`$\nabla_{\mathbf x}J$ must have as many entries as $\mathbf x$, say $D$. $\mathbf W$ is $H\times D$ and $\nabla_{\mathbf z}J$ has $H$ entries.
> $\mathbf W^\top$ is $D\times H$. Times $H$ entries gives $D$ entries. ✓
> Why it is right: $x_d$ influences all the outputs $z_1, \dots, z_H$, through the weights in column $d$ of $\mathbf W$. Adding up these influences is what $\mathbf W^\top$ does.
Trap: $(\nabla_{\mathbf z}J)\,\mathbf x^\top$ is an $H\times D$ matrix: the gradient for $\mathbf W$.`),
    num("calc", r`$\nabla_{\mathbf z}J = (1, -2)$ and $\mathbf x = (3, 1)$. What is entry $[2,1]$ (row 2, column 1) of $\nabla_{\mathbf W}J = (\nabla_{\mathbf z}J)\mathbf x^\top$?`, -6,
      r`A column times a row gives a matrix. Entry [row $i$, column $j$] is $(\nabla_{\mathbf z}J)_i\cdot x_j$.
> Row 2 uses the second entry of $\nabla_{\mathbf z}J$: $-2$.
> Column 1 uses the first entry of $\mathbf x$: $3$.
> $-2\cdot3 = -6$.
The full matrix is $\begin{pmatrix}3&1\\-6&-2\end{pmatrix}$.`),
    mc("code", "What does this print?", ["[1. 0. 1.]", "[2. -1. 0.5]", "[1. 1. 1.]", "[0. 1. 0.]"], 0,
      r`> {{z > 0}} gives [True, False, True], because only $-1$ is not positive.
> Multiplying turns True into 1 and False into 0: $(1, 0, 1)\cdot(1, 1, 1) = (1, 0, 1)$.
This is how a gradient goes back through a ReLU: it passes where the input was positive, and is blocked elsewhere.`,
      r`import numpy as np
z = np.array([2., -1., 0.5])
dh = np.array([1., 1., 1.])
print((z > 0) * dh)`),
    num("calc", r`Sigmoid output with BCE: $dJ/dz = \hat y - y$. What is it for $\hat y = 0.3$, $y = 1$?`, -0.7, r`For a sigmoid output with binary cross-entropy, all the derivatives simplify to prediction − label.
> $0.3 - 1 = -0.7$.
It is negative, so gradient descent raises the score $z$. That is right, because the label is 1 and the prediction is too low.`),
  ],

  // ---------------- Lecture 5 ----------------
  "l5/vanishing": [
    num("calc", r`A scalar chain where every layer multiplies the gradient by $\tfrac14$. With $L = 3$ layers, what is $\frac{\partial J/\partial w_1}{\partial J/\partial w_L}$?`, 1 / 16,
      r`Going from layer $L$ back to layer 1 passes $L - 1$ layers, not $L$.
> With $L = 3$ that is 2 steps back.
> Each one multiplies by $\frac14$: $\frac14\cdot\frac14 = \frac1{16} = 0.0625$.`),
    mc("formula", r`Why does the sigmoid chain on the slides lose a factor of 4 per layer when $w = 1$?`,
      [r`Because $\sigma(0) = \tfrac14$`, r`Because $\sigma'(z) \le \tfrac14$, and here $\sigma'(0) = \tfrac14$ exactly`, "Because the loss is squared", "Because the bias is −w/2", "Because of the learning rate"], 1,
      r`Going back through one layer $h' = \sigma(wh + b)$ multiplies the gradient by $w\cdot\sigma'(z)$.
> $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ is largest at $z = 0$, where it is $\frac12\cdot\frac12 = \frac14$.
> The slide chooses the biases so that $z = 0$ in every layer: the best case.
> With $w = 1$ the factor is $1\cdot\frac14$. So even in the best case three quarters of the gradient is lost per layer.`),
    num("calc", r`Gradient clipping with $C = 1$ and $\mathbf g = (6, 8)$. What is the first entry of the clipped gradient?`, 0.6,
      r`> Length of the gradient: $\sqrt{6^2 + 8^2} = \sqrt{100} = 10$. That is longer than $C = 1$.
> Scale by $\frac C{\|\mathbf g\|} = \frac1{10}$: $(0.6,\ 0.8)$. The first entry is $0.6$.
Check: the new length is $\sqrt{0.36 + 0.64} = 1$. ✓`),
    mc("code", "What does this print?", ["[3. 4.]", "[0.6 0.8]", "[1.5 2. ]", "[0.3 0.4]"], 0,
      r`> {{np.linalg.norm(g)}} is the length: $\sqrt{3^2 + 4^2} = 5$.
> {{C / 5}} $= 2$, and {{min(1.0, 2)}} is $1$.
> $g\cdot1$ leaves the gradient as it is: [3. 4.].
Clipping only shortens gradients that are too long. It never makes one longer.`,
      r`import numpy as np
g = np.array([3., 4.])
C = 10.0
print(g * min(1.0, C / np.linalg.norm(g)))`),
  ],
  "l5/remedies": [
    mc("formula", "Why does ReLU help against vanishing gradients compared to sigmoid?",
      ["It is cheaper to compute", "Its derivative is exactly 1 for active units, so it doesn't shrink the gradient", "It outputs probabilities", "Its derivative is never 0", "It makes the loss convex"], 1,
      r`Going back through an activation multiplies the gradient by its slope.
> Sigmoid: at most $\frac14$. Ten layers give at most $\left(\frac14\right)^{10}$, about one millionth.
> ReLU: exactly 1 for $z > 0$. Multiplying by 1 any number of times loses nothing.
Trap: "never 0" is wrong. For $z < 0$ the slope is 0, and such a unit passes nothing back.`),
    num("calc", r`In a one-unit chain with shortcuts, each layer's factor becomes $1 + w\sigma'(z)$. What is it for $w = 0.4$, $\sigma'(z) = 0.25$?`, 1.1,
      r`> Without the shortcut the factor is $w\,\sigma'(z) = 0.4\cdot0.25 = 0.1$.
> The shortcut adds the input to the output. The derivative of "input" with respect to itself is 1, so the factor becomes $1 + 0.1 = 1.1$.
A factor near 1 keeps the gradient alive. A factor of 0.1 would shrink it ten times per layer.`),
    mc("formula", r`A residual block computes $\mathbf h' = \mathbf h + f(\mathbf h)$. What does it compute if $f$ outputs 0?`,
      ["nothing: the gradient is zero", "the identity: h′ = h", "a random function", "the negative of h", "a constant"], 1,
      r`Put in $f(\mathbf h) = 0$: $\mathbf h' = \mathbf h + 0 = \mathbf h$. The block passes its input through unchanged, and this is called the identity.
That is why extra residual blocks don't make a network weaker: a block that isn't useful can learn to output 0.`),
  ],
  "l5/normalization": [
    num("calc", r`Standardize the feature values $(1, 3, 5)$ (variance divides by N). What is $\hat x$ for the value 5? (2 decimals)`, 2 / Math.sqrt(8 / 3),
      r`Standardizing means: subtract the mean, divide by the standard deviation.
> Mean: $\frac{1 + 3 + 5}3 = 3$.
> Squared distances to the mean: $4,\ 0,\ 4$. The variance is their average: $\frac83 \approx 2.667$.
> Standard deviation: $\sqrt{2.667} \approx 1.633$.
> For the value 5: $\dfrac{5 - 3}{1.633} \approx 1.22$.
In words: 5 lies 1.22 standard deviations above the mean.`),
    mc("formula", "Batch norm computes one mean per…",
      ["sample, over its units", "unit (feature), over the samples in the minibatch", "layer, over everything", "parameter", "epoch"], 1,
      r`Picture a table with one row per sample and one column per unit.
> Batch norm works down a column. For one unit it averages over all samples of the batch, so there is one mean per unit.
> Layer norm works along a row. For one sample it averages over all its units, so there is one mean per sample.
The name says what you average over: batch norm averages over the batch.`),
    mc("formula", "At inference, where does batch norm get μ and σ from?",
      ["from the test batch", "running averages collected during training", "it recomputes them from the training set", "they are learned parameters γ and β", "it skips normalization"], 1,
      r`> At inference there may be just one image, and a mean over one example is useless.
> The prediction for an image also shouldn't depend on which other images are in the batch.
> So during training batch norm keeps a running average of the means and standard deviations it sees, and uses those stored values at inference.
$\gamma$ and $\beta$ are something else: learned numbers that scale and shift the result afterwards.`),
    mc("code", "What does this print?", ["(3,)", "(2,)", "(2, 3)", "(1, 3)"], 0,
      r`> {{Z}} has 2 rows (samples) and 3 columns (units).
> {{axis=0}} averages down the rows, so that axis disappears. 3 columns are left: shape (3,).
> The values are $\frac{1+3}2 = 2$, $\frac{2+4}2 = 3$ and $\frac{3+5}2 = 4$.`,
      r`import numpy as np
Z = np.array([[1., 2., 3.],
              [3., 4., 5.]])     # (B=2 samples, 3 units)
print(Z.mean(axis=0).shape)`),
  ],
  "l5/regularization": [
    num("calc", r`Label smoothing with $K = 4$ classes and $\epsilon = 0.2$. What is the smoothed target for the correct class?`, 0.85,
      r`The smoothed target is $(1 - \epsilon)\,y + \dfrac\epsilon K$.
> Share for every class: $\frac{0.2}4 = 0.05$.
> Correct class ($y = 1$): $0.8\cdot1 + 0.05 = 0.85$.
Check: $0.85 + 3\cdot0.05 = 1$. ✓`),
    mc("code", "What does this print?", ["[0.  0.8 0.  0.4]", "[0.  0.4 0.  0.2]", "[0.6 0.4 0.2 0.2]", "[0.  0.2 0.  0.1]"], 0,
      r`> {{m * h}}: the mask keeps the units with a 1 and sets the others to 0: $(0,\ 0.4,\ 0,\ 0.2)$.
> {{/ (1 - p)}} divides by 0.5, which doubles what is left: $(0,\ 0.8,\ 0,\ 0.4)$.
Why divide? Half of the units are missing, so the total signal would be half as strong. Doubling the rest keeps it equal on average.`,
      r`import numpy as np
h = np.array([0.6, 0.4, 0.3, 0.2])
m = np.array([0, 1, 0, 1])
p = 0.5
print(m * h / (1 - p))`),
    mc("formula", "Which of these is still active at inference / validation time?",
      ["dropout masks", "random data augmentation", "standardization with the training-set μ, σ", "minibatch statistics in batch norm", "the L2 penalty"], 2,
      r`Ask for each one whether it is a training trick or part of computing the prediction.
> Dropout, random augmentation and the L2 penalty only exist to make training harder or better. They are off afterwards.
> Batch norm switches from minibatch statistics to stored averages.
> Standardization prepares the input. The network learned from standardized inputs, so new inputs must be treated the same way, with the same training-set mean and standard deviation.`),
  ],
  "l5/convolution": [
    num("calc", r`Output length of a 1-D convolution with $D = 10$, kernel $F = 3$, padding $P = 0$, stride $s = 1$?`, 8,
      r`The formula is $\left\lfloor\dfrac{D + 2P - F}s\right\rfloor + 1$; the brackets mean "round down".
> $\dfrac{10 + 0 - 3}1 = 7$, then $+1$ gives $8$.
Check: the kernel covers 3 positions and can start at positions 0 to 7. That is 8 places.`),
    num("calc", r`Same input, $D = 10$, $F = 3$, but $P = 1$, stride $s = 2$. Output length?`, 5,
      r`> $2P = 2$, because one zero is added on each side: $10 + 2 = 12$.
> $\dfrac{12 - 3}2 = 4.5$, rounded down to $4$. The last half step doesn't fit.
> $4 + 1 = 5$.
Check: the start positions are 0, 2, 4, 6, 8. That is 5.`),
    num("calc", r`Kernel $(1, 0, -1)$ applied to the window $(4, 7, 1)$. What is the output?`, 3,
      r`One output of a convolution: multiply the kernel and the window position by position, then add.
> $1\cdot4 = 4$, $\ 0\cdot7 = 0$, $\ -1\cdot1 = -1$.
> $4 + 0 - 1 = 3$.
This kernel computes "left minus right", so it responds to edges.`),
    mc("code", "What does this print?", ["[3. 2.]", "[2. 4.]", "[3. 4.]", "[1. 2.]"], 0,
      r`> {{reshape(-1, 2)}} cuts the array into rows of 2: [1, 3] and [2, 0]. The $-1$ means "work out this size yourself".
> {{max(axis=1)}} takes the largest value in each row: 3 and 2.
This is max pooling with window size 2.`,
      r`import numpy as np
x = np.array([1., 3., 2., 0.])
print(x.reshape(-1, 2).max(axis=1))`),
  ],
  "l5/cnn": [
    num("calc", "Parameters of a 1-D convolution with F = 3, C_in = 2, C_out = 4 (with biases)?", 28,
      r`Each output channel has its own filter, and each filter covers all input channels.
> One filter: $3$ positions $\cdot\ 2$ input channels $= 6$ weights, plus 1 bias $= 7$.
> 4 output channels: $4\cdot7 = 28$.`),
    num("calc", "Parameters of a 2-D convolution with a 3×3 kernel, C_in = 1, C_out = 8?", 80,
      r`> One filter: $3\cdot3$ pixels $\cdot\ 1$ input channel $= 9$ weights, plus 1 bias $= 10$.
> 8 output channels: $8\cdot10 = 80$.`),
    mc("formula", "How does a convolutional layer's parameter count depend on the input length D?",
      ["it grows linearly with D", "it does not depend on D at all", "it grows with D²", "it shrinks as D grows", "only through the padding"], 1,
      r`The parameters are the numbers in the filters. The same filter slides over the whole input, whether that is short or long. A longer input means more positions, so more computation, but no new numbers to learn. This is called weight sharing.`),
  ],
  // ---------------- Labs ----------------
  "labs/python": [
    mc("code", "What does this print?", ["[2]", "[1, 2]", "an IndexError", "[2, None]"], 0,
      r`> {{range(0, 5, 2)}} gives the starts 0, 2, 4.
> The slices are {{perm[0:2]}} = [3, 0], {{perm[2:4]}} = [4, 1] and {{perm[4:6]}} = [2].
> The last slice asks for two elements but only one is left. Python doesn't complain; it returns what there is.
> {{batches[-1]}} is the last one: [2].`,
      r`perm = [3, 0, 4, 1, 2]
batches = [perm[s:s + 2] for s in range(0, 5, 2)]
print(batches[-1])`),
    num("code", "What does this print?", 7,
      r`{{f}} doubles its input and adds 1. {{g}} applies {{f}} twice. Start with the inner call.
> {{f(1)}} $= 2\cdot1 + 1 = 3$.
> {{f(3)}} $= 2\cdot3 + 1 = 7$.`,
      r`f = lambda x: 2 * x + 1
g = lambda x: f(f(x))
print(g(1))`),
    mc("code", "What does this print?", ["10", "5", "an error: Double has no __call__", "None"], 0,
      r`> {{Double()}} creates an object. The second pair of brackets, {{(5)}}, calls that object, and Python then runs its {{__call__}} method.
> {{Double}} doesn't define {{__call__}}, but it inherits the one from {{Module}}.
> That method runs {{self.forward(5)}}, which is {{Double}}'s own {{forward}}: $2\cdot5 = 10$.
PyTorch works the same way: {{model(x)}} ends up in your {{forward}}.`,
      r`class Module:
    def __call__(self, x):
        return self.forward(x)

class Double(Module):
    def forward(self, x):
        return 2 * x

print(Double()(5))`),
    mc("code", "What does this print?", ["0.67", "0.66", "0.6667", "2/3"], 0,
      r`> $2/3 = 0.6666\ldots$
> {{:.2f}} means: show 2 digits after the point, rounded. The third digit is 6, so it rounds up: 0.67.`,
      r`print(f"{2/3:.2f}")`),
    num("code", "What does this print?", 32,
      r`> {{zip}} pairs the lists position by position: (1, 4), (2, 5), (3, 6).
> {{a * b}} for each pair: $4,\ 10,\ 18$.
> {{sum}}: $4 + 10 + 18 = 32$.
This is the dot product of the two lists.`,
      r`print(sum(a * b for a, b in zip([1, 2, 3], [4, 5, 6])))`),
  ],
  "labs/numpy": [
    mc("code", "What does this print?", ["100.0", "0.0", "1.0", "an error"], 0,
      r`> {{x}} is [[0, 1, 2], [3, 4, 5]].
> A slice like {{x[:, :2]}} is a view. It shows part of {{x}} but has no memory of its own.
> Writing 100 into {{y[0, 0]}} therefore also changes {{x[0, 0]}}.
Use {{.copy()}} if you want an independent array.`,
      r`import numpy as np
x = np.arange(6.).reshape(2, 3)
y = x[:, :2]
y[0, 0] = 100
print(x[0, 0])`),
    mc("code", "What does this print?", ["(3,)", "(4,)", "(4, 3)", "(1, 3)"], 0,
      r`> {{X}} has shape (4, 3). Axis 0 is the first number: the 4 rows.
> Averaging over axis 0 makes it disappear: (3,).
That is one mean per column. Rule: the axis you name is the one that goes away.`,
      r`import numpy as np
X = np.ones((4, 3))
print(X.mean(axis=0).shape)`),
    mc("formula", "To shuffle a dataset, which code keeps every input with its label?",
      ["{{perm = rng.permutation(N); X, Y = X[perm], Y[perm]}}", "{{X, Y = X[rng.permutation(N)], Y[rng.permutation(N)]}}", "{{rng.shuffle(X); rng.shuffle(Y)}}", "{{X, Y = X.T, Y.T}}"], 0,
      r`Input $n$ and label $n$ must end up at the same position.
> One permutation used for both arrays moves them in the same way, so the pairs stay together.
> Two separate shuffles use two different orders, and the pairs are broken. No error is shown.`),
    mc("code", "What does this print?", ["(4, 4)", "(4, 1)", "(4,)", "an error"], 0,
      r`NumPy compares the shapes from the right and fills in missing axes with 1.
> (4,) becomes (1, 4).
> Now compare (4, 1) with (1, 4). Wherever one of them is 1, it is stretched to match the other. The result is (4, 4).
So you get every combination, not four differences. This is a common silent bug when predictions have shape (N, 1) and labels (N,).`,
      r`import numpy as np
print((np.ones((4, 1)) - np.ones(4)).shape)`),
    mc("code", "What does this print?", ["[3 5 7]", "[ 3 12]", "15", "[0 3]"], 0,
      r`> {{X}} is [[0, 1, 2], [3, 4, 5]].
> {{axis=0}} adds over the rows, so it goes down each column: $0+3 = 3$, $\ 1+4 = 5$, $\ 2+5 = 7$.
Trap: [3, 12] is {{axis=1}}, the sum along each row.`,
      r`import numpy as np
X = np.arange(6).reshape(2, 3)
print(X.sum(axis=0))`),
    num("code", "What does this print?", 0.75,
      r`> {{y_hat > 0.5}}: [False, True, True, False]. As floats: $(0, 1, 1, 0)$.
> Compare with {{y}} $= (0, 1, 0, 0)$: True, True, False, True.
> The mean counts True as 1: $\frac34 = 0.75$. This is the accuracy.`,
      r`import numpy as np
y_hat = np.array([0.2, 0.7, 0.9, 0.4])
y = np.array([0, 1, 0, 0])
print(((y_hat > 0.5).astype(float) == y).mean())`),
    mc("code", "What does this print?", ["[0 3 2]", "3", "[-1  3  2]", "0"], 0,
      r`> {{np.maximum(a, 0)}} compares every entry with 0 and keeps the larger one: $-1$ becomes 0, while 3 and 2 stay. This is the ReLU.
Trap: {{np.max(a)}} is a different function. It returns the single largest entry, 3.`,
      r`import numpy as np
print(np.maximum(np.array([-1, 3, 2]), 0))`),
  ],
  "labs/finite-differences": [
    num("calc", r`Central difference for $f(x) = x^2$ at $x = 1$ with $\epsilon = 0.5$: $\frac{f(1.5) - f(0.5)}{2\cdot0.5}$?`, 2,
      r`> $f(1.5) = 1.5^2 = 2.25$ and $f(0.5) = 0.5^2 = 0.25$.
> $\dfrac{2.25 - 0.25}{2\cdot0.5} = \dfrac21 = 2$.
The true derivative is $2x = 2$, so the result is exact, even with a large $\epsilon$. That is special to quadratic functions, because the errors on the two sides cancel completely.`),
    mc("formula", r`Why is the central-difference estimate with $\epsilon = 10^{-15}$ inaccurate?`,
      ["ε is too large, so the curve's shape matters", "f(x+ε) and f(x−ε) are almost equal, and floating-point rounding wipes out most digits of their difference", "Central differences only work for linear functions", "Python can't represent 10⁻¹⁵", "It isn't inaccurate"], 1,
      r`A computer stores about 16 digits of every number.
> With $\epsilon = 10^{-15}$, $f(x+\epsilon)$ and $f(x-\epsilon)$ agree in almost all of these digits.
> Their difference consists of the last one or two digits, and those are mostly rounding errors.
> Dividing by the tiny number $2\epsilon$ makes this error huge.
So a smaller $\epsilon$ is not always better. Around $10^{-5}$ works well.`),
    num("calc", r`For $f(x) = x^3$ the central difference equals $3x^2 + \epsilon^2$ exactly. What does it give at $x = 1$ with $\epsilon = 0.1$?`, 3.01,
      r`> $3x^2 = 3\cdot1^2 = 3$. This is the true derivative.
> $\epsilon^2 = 0.1^2 = 0.01$. This is the error.
> Together: $3.01$.
Ten times smaller $\epsilon$ makes the error a hundred times smaller, because $\epsilon$ is squared.`),
    mc("formula", "Why is the central difference usually more accurate than the forward difference (f(x+ε) − f(x))/ε for the same ε?",
      ["It uses more function evaluations per step", "Its error shrinks like ε², the forward difference's only like ε", "It avoids floating-point rounding", "It is exact for every polynomial", "It isn't more accurate"], 1,
      r`Compare them on $f(x) = x^3$ at $x = 1$ with $\epsilon = 0.1$. The true value is 3.
> Forward: $\dfrac{1.1^3 - 1}{0.1} = \dfrac{0.331}{0.1} = 3.31$. The error is $0.31$.
> Central: $\dfrac{1.1^3 - 0.9^3}{0.2} = \dfrac{1.331 - 0.729}{0.2} = 3.01$. The error is $0.01$.
Looking in both directions cancels the part of the error that is proportional to $\epsilon$. Only a part proportional to $\epsilon^2$ is left.`),
  ],
  "labs/from-scratch": [
    mc("formula", "scikit-learn's {{LogisticRegression()}} with default settings, fit on the same data as our plain gradient descent on BCE, gives different weights. Why?",
      ["It uses MSE", "By default it adds an L2 penalty (C = 1); C = np.inf switches it off", "It doesn't use a bias", "Our gradient lacks a factor 2", "It trains on the test set"], 1,
      r`The two programs don't minimize the same thing.
> Ours minimizes the binary cross-entropy alone.
> scikit-learn's default also adds an L2 penalty that pulls the weights towards 0.
> {{C}} is the inverse of the penalty strength. With {{C=np.inf}} the penalty is gone, and both give the same weights.`),
    mc("formula", "In scikit-learn, what happens when you decrease C from 1 to 0.01?",
      ["Regularization gets 100 times weaker", "Regularization gets 100 times stronger, so the weights shrink", "The learning rate decreases", "The number of iterations decreases", "Nothing"], 1,
      r`scikit-learn puts $C$ in front of the data loss, not in front of the penalty.
> A smaller $C$ means the data counts less, so the penalty counts more in comparison.
> From 1 to 0.01 is a factor 100, so the regularization is 100 times stronger and the weights shrink.
Compare $\lambda = \frac1{CN}$: $C$ is at the bottom, so it works in the opposite direction to $\lambda$.`),
    mc("code", "What does this print?", ["[-0.25  0.  ]", "[0.25 0.  ]", "[-0.5  0. ]", "[0. 0.]"], 0,
      r`> {{theta}} is zero, so every score is 0 and every prediction is $\sigma(0) = 0.5$.
> Errors {{y_hat - y}}: $(0.5 - 0,\ 0.5 - 1) = (0.5,\ -0.5)$.
> First column $(1, 2)$ times the errors: $1\cdot0.5 + 2\cdot(-0.5) = -0.5$.
> Second column $(1, 1)$: $0.5 - 0.5 = 0$.
> Divide by $N = 2$: $(-0.25,\ 0)$.`,
      r`import numpy as np
X_tilde = np.array([[1.0, 1], [2.0, 1]])
y = np.array([0.0, 1.0])
theta = np.zeros(2)
y_hat = 1 / (1 + np.exp(-(X_tilde @ theta)))
print(X_tilde.T @ (y_hat - y) / y.size)`),
    mc("formula", "Multiclass logistic regression with N = 100, D = 2 and K = 4. What is the shape of {{(Y_hat - Y).T @ X_tilde / len(Y)}}?",
      ["(4, 3)", "(3, 4)", "(100, 4)", "(4, 2)", "(4,)"], 0,
      r`> {{Y_hat - Y}} is (100, 4): one row per example, one column per class. Transposed: (4, 100).
> {{X_tilde}} is (100, 3): 2 features and the column of ones.
> (4, 100) times (100, 3): the inner 100s match and disappear. Result: (4, 3).
Check: the gradient has the shape of $\tilde{\mathbf W}$, with one row per class and 2 weights + 1 bias in each.`),
    num("code", "What does this print?", 0.5,
      r`> The largest value in the row is 1000. Subtracting it gives $(0, 0)$.
> $e^0 = 1$ for both, and the sum is 2. So each probability is $0.5$.
Without the subtraction, $e^{1000}$ is too large for a float and becomes inf, and inf/inf is nan. Subtracting the same number from all logits doesn't change the softmax, so this trick is free.`,
      r`import numpy as np
def softmax(Z):
    e_Z = np.exp(Z - Z.max(axis=1, keepdims=True))
    return e_Z / e_Z.sum(axis=1, keepdims=True)
print(softmax(np.array([[1000.0, 1000.0]]))[0, 0])`),
    mc("formula", "What does {{LinearRegression().fit(X, y).score(X, y)}} return?",
      ["the MSE", "the R² coefficient of determination", "the accuracy", "the number of iterations", "the closed-form θ"], 1,
      r`{{score}} means something different for each kind of model.
> For classifiers it is the accuracy.
> For regression models it is $R^2 = 1 - \dfrac{\text{squared error of the model}}{\text{squared error of always predicting the mean}}$.
A value of 1 is perfect, and 0 means no better than always predicting the mean.`),
  ],
  "labs/pytorch-basics": [
    mc("code", "What does this print?", ["tensor(8.)", "tensor(15.)", "tensor(6.)", "None"], 0,
      r`> {{backward()}} computes $\dfrac{dy}{dx}$ for $y = x^2 + 2x$. That is $2x + 2$.
> At $x = 3$: $2\cdot3 + 2 = 8$.
Trap: 15 is the value of $y$ itself, $9 + 6$.`,
      r`x = torch.tensor(3.0, requires_grad=True)
y = x ** 2 + 2 * x
y.backward()
print(x.grad)`),
    mc("code", "What does this print?", ["tensor(8.)", "tensor(4.)", "tensor(16.)", "an error"], 0,
      r`> The derivative of $x^2$ is $2x$, which is $4$ at $x = 2$.
> The first {{backward()}} stores 4 in {{x.grad}}.
> The second one adds another 4 instead of replacing it: 8.
This is why a training loop calls {{zero_grad()}} before every {{backward()}}.`,
      r`x = torch.tensor(2.0, requires_grad=True)
(x ** 2).backward()
(x ** 2).backward()
print(x.grad)`),
    mc("code", "What does this print?", ["torch.float64", "torch.float32", "torch.int64", "numpy.float64"], 0,
      r`> NumPy creates 64-bit floats by default.
> {{from_numpy}} takes the array as it is and keeps its type: {{torch.float64}}.
PyTorch's own layers use 32-bit floats, and mixing the two raises an error. That is why the labs add {{.float()}}.`,
      r`import numpy as np
print(torch.from_numpy(np.array([1.0, 2.0])).dtype)`),
    num("calc", "How many parameters does {{nn.Sequential(nn.Linear(2, 4), nn.Tanh(), nn.Linear(4, 1))}} have?", 17,
      r`A {{Linear(a, b)}} layer has $a\cdot b$ weights and $b$ biases.
> {{Linear(2, 4)}}: $2\cdot4 + 4 = 12$.
> {{Tanh}} has nothing to learn: 0.
> {{Linear(4, 1)}}: $4\cdot1 + 1 = 5$.
> Total: $17$.`),
    mc("code", "What does this print?", ["torch.Size([1, 1, 10, 12])", "torch.Size([1, 10, 12, 1])", "torch.Size([10, 12, 1, 1])", "torch.Size([1, 12, 10, 1])"], 0,
      r`> {{zeros(10, 12, 1)}} is an image with height 10, width 12 and 1 channel.
> {{permute(2, 0, 1)}} lists the old axes in their new order: old axis 2 first (size 1), then axis 0 (10), then axis 1 (12). Result: (1, 10, 12).
> {{unsqueeze(0)}} adds a new axis of size 1 at the front: (1, 1, 10, 12).
That is the order PyTorch's convolutions expect: batch, channels, height, width.`,
      r`print(torch.zeros(10, 12, 1).permute(2, 0, 1).unsqueeze(0).shape)`),
  ],
  "labs/pytorch": [
    mc("formula", "{{torch.nn.Linear(784, 10)}}: what is the shape of its {{weight}}?",
      ["(10, 784)", "(784, 10)", "(785, 10)", "(10, 785)"], 0,
      r`PyTorch stores one row per output unit.
> 10 outputs and 784 inputs: (10, 784).
> This matches the formula $\mathbf z = \mathbf W\mathbf x$, where $(10, 784)$ times $784$ gives $10$.
Trap: the order in {{Linear(784, 10)}} is (in, out), but the weight is (out, in). The bias is stored separately, with shape (10,).`),
    mc("formula", "A model ends with {{torch.nn.Softmax(dim=1)}} and is trained with {{torch.nn.CrossEntropyLoss()}}. What's the problem?",
      ["None", "CrossEntropyLoss applies softmax itself, so softmax is applied twice and training is hampered", "CrossEntropyLoss needs one-hot float targets", "Softmax should use dim=0", "The model has no bias"], 1,
      r`> {{CrossEntropyLoss}} expects raw scores (logits) and applies the softmax itself.
> If the model already ends with a softmax, it is applied twice. The second one squeezes the probabilities close together, so the model can never look confident, and it learns slowly.
The fix: remove the Softmax layer. When you want to see probabilities, apply {{torch.softmax}} to the output yourself.`),
    num("calc", "How many parameters does a 784-32-10 MLP have (with biases)?", 25450,
      r`784-32-10 means: 784 inputs, 32 hidden units, 10 outputs.
> First layer: $784\cdot32$ weights $+\ 32$ biases $= 25{,}088 + 32 = 25{,}120$.
> Second layer: $32\cdot10$ weights $+\ 10$ biases $= 330$.
> Total: $25{,}450$.`),
    mc("formula", "Which scikit-learn model is the same as multiclass logistic regression?",
      ["{{MLPClassifier(hidden_layer_sizes=(10,))}}", "{{MLPClassifier(hidden_layer_sizes=())}}", "{{MLPClassifier(hidden_layer_sizes=(784,))}}", "{{LinearRegression()}}"], 1,
      r`Multiclass logistic regression goes straight from the inputs to the softmax, with no hidden layer. {{hidden_layer_sizes=()}} is an empty list of hidden layers, so that is the one. {{(10,)}} would add a hidden layer with 10 units.`),
    mc("formula", "A training loop calls {{loss.backward()}} but never {{optimizer.step()}}. What happens?",
      ["Training works but is slower", "The gradients are computed but the parameters never change", "An error is raised", "The loss becomes NaN", "Only the biases are updated"], 1,
      r`> {{backward()}} computes the gradients and stores them in {{.grad}}. It doesn't change any parameter.
> {{optimizer.step()}} is the line that does the update: parameter − learning rate × gradient.
Without it the model stays exactly as it was. There is no error message; the loss just never improves.`),
    num("calc", "1,000 training examples, batch_size = 64, 10 epochs, and every minibatch (including the smaller last one) gets a step. How many times is {{optimizer.step()}} called?", 160,
      r`> $1000/64 = 15.6$, so there are 15 full minibatches and a smaller last one with $1000 - 15\cdot64 = 40$ examples.
> That makes 16 steps per epoch.
> 10 epochs: $160$ steps.`),
    mc("formula", "In the MLP tutorial's NumPy backward pass with H = 32 hidden units and D = 2 inputs, what is the shape of {{W1_grad = Z1_grad.T @ X}}?",
      ["(32, 2)", "(2, 32)", "(N, 32)", "(32,)", "(N, 2)"], 0,
      r`> {{Z1_grad}} has one row per example and one column per hidden unit: (N, 32). Transposed: (32, N).
> {{X}} is (N, 2).
> (32, N) times (N, 2) gives (32, 2).
Check: {{W1}} maps 2 inputs to 32 units, so it has shape (32, 2), and its gradient must have the same.`),
    mc("formula", "The model ends with {{nn.Sigmoid()}} and is trained with {{nn.BCEWithLogitsLoss()}}. What's wrong?",
      ["Nothing", "The sigmoid is applied twice", "BCEWithLogitsLoss needs integer labels", "The labels must be one-hot", "Sigmoid can't be the last layer"], 1,
      r`"WithLogits" means that this loss expects raw scores and applies the sigmoid itself. The model already ends with a sigmoid, so it is applied twice. Either remove the Sigmoid layer, or keep it and use {{nn.BCELoss()}}, which expects probabilities.`),
  ],
  "labs/conv-code": [
    mc("formula", "What is the shape of {{torch.nn.Conv2d(3, 8, 5).weight}}?",
      ["(8, 3, 5, 5)", "(3, 8, 5, 5)", "(5, 5, 3, 8)", "(8, 5, 5)"], 0,
      r`The weight holds one small kernel for every pair of output channel and input channel.
> The arguments are (in, out, kernel size) = (3, 8, 5).
> The weight is stored as (out, in, height, width) = (8, 3, 5, 5).
As with {{Linear}}, the output comes first in the stored shape.`),
    num("calc", "Without padding, stride 1, a 3 × 3 kernel on a 10 × 12 image gives an output of size 8 × ?", 10,
      r`Without padding and with stride 1, each side becomes (size − kernel + 1).
> Height: $10 - 3 + 1 = 8$.
> Width: $12 - 3 + 1 = 10$.`),
    num("calc", "Conv2d(1, 4, 3) without padding on (N, 1, 28, 28), then MaxPool2d(2), then Flatten. What is in_features of the next Linear layer?", 676,
      r`Follow the shape through the layers.
> Convolution without padding: $28 - 3 + 1 = 26$, with 4 channels: (N, 4, 26, 26).
> {{MaxPool2d(2)}} halves height and width: (N, 4, 13, 13).
> {{Flatten}} puts everything except the batch into one row: $4\cdot13\cdot13 = 676$.`),
    num("calc", "How many parameters does {{Conv2d(3, 16, 3)}} have (with biases)?", 448,
      r`> One filter: $3\cdot3$ pixels $\cdot\ 3$ input channels $= 27$ weights, plus 1 bias $= 28$.
> 16 filters: $16\cdot28 = 448$.
The size of the image doesn't matter.`),
    num("calc", "Conv2d(3, 8, 3, stride=2) without padding on a 32 × 32 image: the output is 8 × H' × H'. What is H'?", 15,
      r`The output size is $\left\lfloor\dfrac{\text{size} - F}{s}\right\rfloor + 1$ without padding.
> $\dfrac{32 - 3}2 = 14.5$, rounded down to $14$.
> $14 + 1 = 15$.`),
    mc("formula", "What does {{torch.nn.MaxPool2d(2)}} do to a tensor of shape (1, 3, 7, 9)?",
      ["(1, 3, 3, 4)", "(1, 3, 4, 5)", "(1, 1, 7, 9)", "(1, 3, 3.5, 4.5)", "(1, 6, 7, 9)"], 0,
      r`Pooling works on height and width only. The batch and the channels stay as they are.
> Height: $7/2 = 3.5$, rounded down to 3.
> Width: $9/2 = 4.5$, rounded down to 4.
> Result: (1, 3, 3, 4).
The last row and column don't fill a complete 2×2 window, so they are dropped.`),
  ],
  "labs/debugging": [
    mc("formula", "You train on just 8 examples for 500 epochs with a large learning rate, and the training loss stays high. What does this suggest?",
      ["The model generalizes well", "Probably a bug: a correct model should be able to memorize 8 examples", "You need more data", "The test set is too small", "Batch norm is working"], 1,
      r`Eight examples are so few that any reasonable network can simply memorize them.
> If it can't even do that, the problem isn't the amount of data. Something is broken: wrong labels, a missing update step, the wrong loss, and so on. A learning rate that is far too large can also cause it.
This test is quick, so do it before you start long training runs. Memorizing is not the goal here; it only shows that the parts work together.`),
    mc("formula", "The loss spikes at the last step of every epoch. 60,000 examples, batch size 131, the model has batch norm. Fix?",
      ["A smaller learning rate", "{{drop_last=True}} on the training DataLoader", "{{shuffle=False}}", "Remove {{model.eval()}}", "Gradient clipping on the test set"], 1,
      r`"At the last step of every epoch" points to the last minibatch.
> $458\cdot131 = 59{,}998$, so the last minibatch holds only 2 of the 60,000 examples.
> Batch norm standardizes each feature within the minibatch. With 2 examples the results are always $-1$ and $+1$, whatever the values were.
> {{drop_last=True}} skips this incomplete minibatch.`),
    mc("formula", "Memory grows with every evaluation minibatch until the program crashes. Which pair of fixes belongs together?",
      ["Bigger batches and a GPU", "Wrap evaluation in {{torch.no_grad()}} and store {{loss.item()}} instead of the loss tensor", "Call {{loss.backward()}} during evaluation", "Use {{model.train()}}", "Lower the learning rate"], 1,
      r`> PyTorch records every forward pass, in case you want to call {{backward()}} later. That record takes memory.
> A stored loss tensor keeps its record alive, so a list of losses keeps all of them.
> {{torch.no_grad()}} switches the recording off. {{loss.item()}} turns the tensor into a plain number, with no record attached.`),
    mc("formula", "Someone calls {{optimizer.zero_grad()}} after {{loss.backward()}} and before {{optimizer.step()}}, with plain SGD. What happens?",
      ["Training works normally", "The parameters never change: the gradients are erased before they're used", "Gradients accumulate", "An error is raised", "The learning rate doubles"], 1,
      r`Follow the content of {{.grad}}.
> {{backward()}} writes the gradients.
> {{zero_grad()}} deletes them again.
> {{step()}} now computes parameter − learning rate · 0: nothing changes.
The correct order is: zero_grad, backward, step.`),
    mc("formula", "Why should the *test* DataLoader not use {{drop_last=True}}?",
      ["It makes evaluation slower", "It silently skips test examples, so the reported error is computed on fewer examples", "Batch norm needs the last batch", "It reshuffles the test set", "It has no effect on test loaders"], 1,
      r`> {{drop_last=True}} throws away the last, incomplete minibatch.
> In training that is harmless, because the data is reshuffled in every epoch and other examples are left out each time.
> On the test set it means that some examples are never evaluated, so the reported error isn't the error on the whole test set.
It also isn't needed there. In {{eval()}} mode batch norm uses stored averages, so a small batch is no problem.`),
    mc("formula", "A model with Dropout is evaluated without {{model.eval()}}. What do you observe?",
      ["Nothing changes", "The test error is worse than it should be and changes from run to run", "An error is raised", "Training gets faster", "Memory grows"], 1,
      r`> Without {{model.eval()}} the network stays in training mode, and dropout keeps switching off random units.
> With part of the network missing, the predictions are worse.
> Different units are missing every time, so the result changes from run to run.`),
  ],

  "l5/transfer": [
    mc("formula", "In transfer learning by feature extraction, which parameters are trained?",
      ["all of them, with a large learning rate", "only the new head", "only the first layer", "none", "only batch norm's γ and β"], 1,
      r`Feature extraction uses the pretrained network as it is.
> All pretrained layers are frozen: their weights don't change.
> The last layer, the head, is replaced, because the new task has other classes. Only this one is trained.
If you also let the pretrained layers change, with a small learning rate, it is called fine-tuning.`),
    mc("formula", "Why do pretrained CNN layers transfer to a new image task?",
      ["They memorized the new task's images", "Early layers learn generic features (edges, textures) that are useful for many tasks", "Convolutions have no parameters", "ImageNet contains every class", "Because of label smoothing"], 1,
      r`A CNN learns from simple to specific.
> Early layers detect edges and textures. These appear in every kind of photo.
> Later layers combine them into parts and objects, which fit the original task more closely.
So the early layers are useful for a new task too, and only the end needs to be learned again.`),
    mc("formula", "In multitask learning, what is 'negative transfer'?",
      ["sharing layers between unrelated tasks hurts their performance", "the gradient changes sign", "the head is frozen", "the learning rate is negative", "the model forgets the pretraining task"], 0,
      r`In multitask learning several tasks share layers and shape them together.
> If the tasks are related, each helps the others.
> If they are not, they pull the shared layers in different directions, and each task can end up worse than if it had been trained alone. That is negative transfer.`),
  ],
};
