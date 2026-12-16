// Deep-understanding practice: "what happens if", predict the PyTorch result, diagnose a result,
// short math, and questions from beyond the slides. Every multiple-choice question has five options,
// so the mock exam's "Deep understanding" mode can draw from them.
import { MCQuestion, NumQuestion, Question, QuizKind } from "./types";

const r = String.raw;

type Five = [string, string, string, string, string];

function mc(kind: QuizKind, prompt: string, options: Five, answer: number, explain: string, code?: string): MCQuestion {
  return { type: "mc", kind, prompt, options, answer, explain, code };
}
function num(kind: QuizKind, prompt: string, answer: number, explain: string, code?: string): NumQuestion {
  return { type: "num", kind, prompt, answer, explain, code };
}
/** Marks a question as going beyond what the slides cover. */
const extra = <Q extends Question>(q: Q): Q => ({ ...q, extra: true });

export const practiceQuiz: Record<string, Question[]> = {
  // ------------------------------------------------------------ How to reason
  "practice/how-to-reason": [
    mc("reason", r`Gradient descent on $J(\theta) = 2\theta^2$ converges with $\eta = 0.4$. What happens if you double the learning rate to $\eta = 0.8$?`,
      ["It converges twice as fast", "It converges, but oscillates around the minimum", "It diverges: θ grows in size every step", "It stops at θ = 0 after one step", "Nothing changes: the minimum is the same"], 2,
      r`Write down what one step does to $\theta$.
> Derivative: $J'(\theta) = 4\theta$.
> Update: $\theta - \eta\cdot4\theta = (1 - 4\eta)\,\theta$. So each step multiplies $\theta$ by $1 - 4\eta$.
> With $\eta = 0.4$: $1 - 1.6 = -0.6$. The sign flips, but the size shrinks to 60%. It converges.
> With $\eta = 0.8$: $1 - 3.2 = -2.2$. The size grows by a factor of 2.2 at every step. It diverges.
The limit is where the factor is $-1$: $1 - 4\eta = -1$, so $\eta = 0.5$.`),
    mc("reason", "To reason about a knob (learning rate, λ, dropout p, batch size…), the most reliable first move is to…",
      ["memorize the default value", "push it to its extremes (0 and very large) and see what the model does there", "always assume a larger value is better", "look only at the training loss", "change two knobs at once"], 1,
      r`At the extremes it is usually obvious what happens. Two examples:
> L2 penalty with $\lambda = 0$: no regularization at all. With a huge $\lambda$: all weights are pushed to 0, and the model predicts a constant.
> Dropout with $p = 0$: nothing is dropped. With $p$ near 1: almost the whole network is switched off.
Values in between usually behave like something in between, so you know the direction without memorizing it.`),
    mc("reason", "A model reaches 99% training accuracy and 70% validation accuracy. Which change is most likely to raise the validation accuracy?",
      ["More hidden units", "A smaller L2 penalty λ", "Training for more epochs", "More training data or data augmentation", "Removing dropout"], 3,
      r`First name the problem, then look for the option that treats it.
> 99% on training data and 70% on new data is a large gap: overfitting.
> More data, or changed copies of it (augmentation), makes memorizing harder. This helps.
> More units, less penalty, more epochs and no dropout all make memorizing easier. They widen the gap.`),
    mc("reason", "A model has 60% training accuracy and 59% validation accuracy on a task where people reach 98%. What is the best next step?",
      ["Add more regularization", "Collect more data with the same model", "Increase the model's capacity (more units/layers or features) or train longer", "Use a smaller learning rate and stop earlier", "Use dropout with p = 0.9"], 2,
      r`> Training and validation accuracy are almost the same, so the model isn't memorizing.
> Both are far below the 98% that is possible. It can't even fit the data it has seen: underfitting.
> The cure is a stronger model or longer training.
More regularization or dropout holds the model back even more. More data doesn't help a model that can't fit the data it already has.`),
    mc("reason", "Which statement must be true of any correct answer to 'what is the softmax output for these logits?'",
      ["Every entry is above 0.5", "The entries are positive and sum to 1", "The largest entry is exactly 1", "Entries can be negative for negative logits", "The entries are the logits divided by their sum"], 1,
      r`Softmax is $e^{z_k}$ divided by the sum of all $e^{z_j}$. Two facts follow directly.
> $e$ to any power is positive, even for negative logits. So every output is positive.
> All outputs are divided by their own total, so they add up to 1.
Facts like these let you cross out wrong options without computing. Others: a cross-entropy or squared-error loss is never negative, and a gradient has the same shape as its parameter.`),
    mc("reason", r`For the MSE of linear regression, what changes when you multiply every label $y_n$ by 10?`,
      ["Nothing: the optimal parameters are the same", "The optimal weights and bias are all multiplied by 10", "Only the bias changes", "The weights are divided by 10", "The loss becomes non-convex"], 1,
      r`The best parameters are $\theta^\star = (\tilde{\mathbf X}^\top\tilde{\mathbf X})^{-1}\tilde{\mathbf X}^\top\mathbf y$.
> $\mathbf y$ appears once, as a plain factor. Replacing it by $10\mathbf y$ multiplies the whole result by 10.
> $\theta^\star$ contains the weights and the bias, so both are multiplied by 10.
It makes sense: to predict numbers ten times as large, the line must be ten times as steep and start ten times as high.`),
  ],
  // ------------------------------------------------------------ Optimization what-ifs
  "practice/optimization": [
    mc("reason", "The training loss goes up and down wildly from step to step and ends higher than it started. The most likely cause is…",
      ["the learning rate is too small", "the learning rate is too large", "too few epochs", "too much L2 regularization", "the model has too few parameters"], 1,
      r`> A step that is too long jumps over the valley and lands on the other side, possibly higher than before.
> The gradient is larger up there, so the next step is even longer. The loss climbs.
A learning rate that is too small looks different: the loss falls smoothly, only very slowly.`),
    mc("reason", "On a convex loss, what does a learning rate that is far too small (but positive) do?",
      ["The loss diverges", "GD converges to a worse local minimum", "The loss decreases steadily but very slowly", "The loss oscillates", "The gradient becomes zero immediately"], 2,
      r`> Each step still goes downhill, so the loss falls every time.
> The steps are tiny, so it takes very many of them.
A convex loss is a single bowl. There is no worse local minimum to get stuck in.`),
    mc("reason", "You keep the learning rate fixed and change the minibatch size from 32 to the full training set (N = 3,200). What happens per epoch?",
      ["100× more parameter updates, each noisier", "1 update instead of 100, each with an exact (noise-free) gradient", "The same number of updates, but larger", "The loss can no longer decrease", "Each update uses a random subset of the data"], 1,
      r`The number of updates per epoch is $N/B$.
> $B = 32$: $3200/32 = 100$ updates. Each gradient comes from 32 random examples, so it is a little noisy.
> $B = 3200$: $1$ update. Its gradient uses all examples, so there is no noise.`),
    mc("reason", "Training data are sorted by class (all class 0 first, then class 1), and the minibatches are taken in that order without shuffling. What do you expect?",
      ["Exactly the same training as with shuffling", "Each minibatch pulls the model towards one class, so the loss oscillates and training is poor", "Training is faster because batches are clean", "The test accuracy is guaranteed to be 50%", "A runtime error"], 1,
      r`> Without shuffling, the first minibatches contain only class 0. Their gradients say: "always predict 0".
> The later minibatches contain only class 1 and say the opposite.
> The model is pulled back and forth, and the loss goes up and down with it.
Shuffling puts both classes into each minibatch, so that each one resembles the whole data set.`),
    mc("reason", r`GD zig-zags across a long, narrow valley. What does momentum with $\rho = 0.9$ do?`,
      ["It makes the zig-zag worse", "Opposite steps across the valley cancel in the velocity, while steps along the valley add up (up to about 10× faster)", "It sets the learning rate to 0.9", "It removes the need for gradients", "It only changes the first step"], 1,
      r`The velocity is a sum of past steps, and older steps count less and less.
> Across the valley the gradient changes its sign at every step, so plus and minus cancel.
> Along the valley it always points the same way, so the steps add up: $1 + 0.9 + 0.9^2 + \dots = \dfrac1{1 - 0.9} = 10$ times a single step.`),
    mc("reason", "One feature is a house's area (values around 1,000) and another its number of bathrooms (values 1–4). Plain GD on linear regression is very slow. Why, and what fixes it?",
      ["The loss is non-convex; use a neural network", "The loss is a very elongated bowl (badly conditioned); standardize the features", "The learning rate is too small for both; increase it 100×", "Too few examples; collect more data", "The bias is missing; add a column of ones"], 1,
      r`The derivative for a weight contains its feature, and the curvature contains the square of the feature.
> Area: values around 1000, so a curvature of the order of $1000^2 = 1{,}000{,}000$.
> Bathrooms: values around 2, so a curvature of the order of $4$.
> The learning rate must be tiny, or the area weight overshoots. With such a tiny rate, the bathroom weight hardly moves.
Standardizing gives both features mean 0 and standard deviation 1. The two directions are then equally curved, and one learning rate fits both.`),
    mc("reason", "Every layer of a 20-layer MLP uses the sigmoid. The first layers barely change during training. What is the best fix?",
      ["Use sigmoid only in the first layer", "Replace the sigmoids by ReLUs (and/or add skip connections)", "Lower the learning rate", "Add more sigmoid layers", "Use MSE instead of cross-entropy"], 1,
      r`Follow the gradient from layer 20 back to layer 1.
> It passes 19 sigmoids, and each multiplies it by the slope of the sigmoid, which is at most $0.25$.
> $0.25^{19} \approx 4\cdot10^{-12}$. Practically nothing arrives (unless the weights are very large).
> ReLU has slope 1 for active units, so it doesn't shrink the gradient. A skip connection lets the gradient go around a layer.`),
    mc("reason", "You multiply the loss by 2 (e.g. sum over 2 copies of the data). How does training change with plain SGD and with Adam (same η)?",
      ["Both unchanged", "SGD: like doubling the learning rate. Adam: almost unchanged", "SGD unchanged, Adam's steps double", "Both take steps twice as large", "Both take steps half as large"], 1,
      r`If the loss is doubled, every gradient is doubled too.
> SGD's step is $\eta\cdot g$. Twice the gradient gives twice the step, the same as doubling $\eta$.
> Adam's step is $\eta\cdot\dfrac{\text{average of } g}{\sqrt{\text{average of } g^2}}$. The top doubles. At the bottom, $g^2$ becomes 4 times as large, and its root doubles.
> The two 2s cancel, so Adam's step stays (almost) the same.`),
    mc("reason", "A loss uses the sum over a minibatch of 100 examples instead of the mean, and the learning rate was tuned for the mean. What happens?",
      ["Nothing", "The gradients are 100× larger, as if the learning rate were 100× larger: training likely diverges", "The gradients are 100× smaller", "Only the reported loss changes", "The model can only predict one class"], 1,
      r`> The sum over 100 examples is 100 times the mean.
> So its gradient is also 100 times as large, and so is every step.
> The learning rate was chosen for the smaller gradients. Steps 100 times as long will most likely overshoot and diverge.
Fix: divide the learning rate by 100, or go back to the mean.`),
    mc("reason", r`Gradient clipping with threshold $C = 5$ receives the gradient $\mathbf g = (6, 8)$. What is applied?`,
      ["(5, 5)", "(3, 4)", "(6, 8)", "(0.6, 0.8)", "(5, 8)"], 1,
      r`Clipping limits the length of the gradient and keeps its direction.
> Length: $\sqrt{6^2 + 8^2} = \sqrt{100} = 10$. That is longer than $C = 5$.
> Multiply by $\dfrac C{\|\mathbf g\|} = \dfrac5{10} = 0.5$: $(3, 4)$.
> Check: the new length is $\sqrt{9 + 16} = 5$. ✓
Trap: $(5, 5)$ limits each entry separately, and that changes the direction.`),
    mc("reason", "You train for many more epochs on a small data set, with no early stopping or regularization. What do the curves typically show?",
      ["Training and validation loss both keep decreasing", "Training loss keeps decreasing; validation loss reaches a minimum and then rises", "Training loss rises; validation loss falls", "Both stay constant after epoch 1", "Validation loss always ends below training loss"], 1,
      r`> The training loss keeps falling, because the model fits the training examples better and better.
> At first it learns the general pattern, and the validation loss falls too.
> Later it learns details and noise of the training examples. These don't hold for new data, so the validation loss rises again.
Early stopping keeps the parameters from the lowest point of the validation loss.`),
    mc("reason", r`What happens with momentum $\rho = 1$ (no decay of the velocity)?`,
      ["The same as plain GD", "The velocity never forgets past gradients, so the parameters overshoot and never settle", "Training stops after one step", "It equals Adam", "The learning rate becomes 0"], 1,
      r`The rule is $\mathbf v_{new} = \rho\,\mathbf v_{old} - \eta\,\mathbf g$.
> With $\rho = 1$ the old velocity is kept completely. Nothing ever fades.
> When $\theta$ reaches the minimum the gradient is 0, but the velocity isn't. $\theta$ rolls on past it.
> On the other side it is pulled back, and swings past the minimum again. It is like a pendulum without friction.
A value below 1, such as 0.9, is the friction that lets it come to rest.`),
    mc("reason", r`For which learning rates does GD converge on $J(\theta) = \frac{h}{2}\theta^2$ (with $h > 0$)?`,
      [r`$\eta < h$`, r`$0 < \eta < 2/h$`, r`$\eta > 2/h$`, r`$0 < \eta < h/2$`, "Any η > 0"], 1,
      r`> Derivative: $J'(\theta) = h\,\theta$.
> Update: $\theta - \eta h\,\theta = (1 - \eta h)\,\theta$.
> $\theta$ shrinks if the factor lies between $-1$ and $1$.
> $1 - \eta h < 1$ holds for every $\eta > 0$. And $1 - \eta h > -1$ means $\eta h < 2$, so $\eta < \dfrac2h$.
$h$ is the curvature: the steeper the bowl, the smaller the steps must be.`),
  ],
  // ------------------------------------------------------------ Generalization what-ifs
  "practice/generalization": [
    mc("reason", "You add much more training data and keep the same flexible model. What typically happens?",
      ["Training loss falls, validation loss rises", "Training loss rises a little (it's harder to memorize), validation loss falls: the gap shrinks", "Both rise", "Nothing changes", "The model underfits more"], 1,
      r`> A flexible model can memorize a few points exactly, but not very many. So the training loss goes up a little.
> To fit many points it has to find what they have in common. That also holds for new data, so the validation loss falls.
The two losses move towards each other, and the gap shrinks.`),
    mc("reason", "On 20 noisy training points, you raise the polynomial degree from 3 to 15. Which pair of changes do you expect?",
      ["Training error ↑, validation error ↓", "Training error ↓, validation error ↑", "Both ↓", "Both ↑", "No change in either"], 1,
      r`> A degree-15 polynomial can do everything a degree-3 polynomial can, and more. So it fits the training points at least as well: the training error falls.
> With only 20 noisy points, the extra freedom is used to follow the noise. Between the points the curve swings wildly: the validation error rises.`),
    mc("reason", r`You increase the L2 penalty $\lambda$ to a huge value (the bias is not penalized). What does the model predict?`,
      ["Exactly the training labels", "Roughly the same value for every input (about the mean label): it underfits", "Random values", "Very large values", "The same as with λ = 0"], 1,
      r`Training minimizes (loss on the data) + $\frac\lambda2\cdot$(sum of the squared weights).
> With a huge $\lambda$ the second part decides everything, and it is smallest when all weights are about 0.
> The prediction is then weights · inputs + bias $\approx$ bias: the same number for every input.
> The bias is not penalized, so it can still take its best value. Under the MSE that is the mean label.`),
    mc("reason", "Dropout with p = 0.9 (90% of the units dropped) on a medium-sized MLP. What do you expect compared with p = 0.2?",
      ["Less underfitting", "Higher training loss and likely worse validation accuracy: too strong regularization", "Faster convergence to a lower training loss", "No effect, because dropout is off at test time", "Dropout can't be above 0.5"], 1,
      r`> With $p = 0.9$, only about one unit in ten is active at each training step.
> Such a small part of the network can hardly fit the training data, so the training loss is higher.
> The whole network then also predicts worse on new data.
Some regularization helps against overfitting. Too much causes underfitting.`),
    mc("reason", "A model with dropout is evaluated without calling model.eval(). What happens to the reported test accuracy?",
      ["Unchanged", "Lower and different from run to run, because units are still dropped at random", "Higher, because of the scaling by 1/(1−p)", "It is exactly 0", "A runtime error"], 1,
      r`{{model.eval()}} is the switch that turns dropout off.
> Without it, random units are still set to 0 while testing.
> Every prediction comes from a network with missing parts, so it is worse on average.
> The missing parts are chosen again each time, so the accuracy changes from run to run.`),
    mc("reason", "You pick the learning rate and the number of epochs that give the best test accuracy, and report that test accuracy. What's wrong?",
      ["Nothing", "The test set was used for choices, so the reported accuracy is too optimistic; use a validation set for the choices", "The test set should be larger than the training set", "Hyperparameters must not be tuned at all", "The training accuracy should be reported instead"], 1,
      r`> Among many settings, some do well on this particular test set by luck.
> If you keep the best one, you also keep its luck. The reported number is too high.
> The validation set exists for such choices. The test set is used once, at the very end, for the report.`),
    mc("reason", "A spam filter reaches 95% accuracy, and 95% of the emails are not spam. What should you check first?",
      ["Nothing: 95% is excellent", "Whether it simply predicts 'not spam' for everything (check the confusion matrix, or the recall on spam)", "Whether the learning rate is too small", "Whether the test set is too large", "Whether the model uses a bias"], 1,
      r`> 95% of the emails are not spam. A filter that always says "not spam" is right in 95% of the cases, and never finds any spam.
> The accuracy alone can't tell this useless filter from a good one.
> Look at how much of the real spam is found (this is called recall), or at a table of predictions against true labels (the confusion matrix).`),
    mc("reason", "Linear regression with D = 500 features and only N = 100 training examples, using the closed form. What goes wrong, and what helps?",
      ["Nothing", r`$\tilde{\mathbf X}^\top\tilde{\mathbf X}$ is not invertible (infinitely many perfect fits); L2 regularization makes it invertible`, "The loss becomes non-convex; use GD", "The bias can't be learned", "The gradient is always zero"], 1,
      r`The closed form needs the inverse of $\tilde{\mathbf X}^\top\tilde{\mathbf X}$.
> There are 501 unknowns (500 weights and a bias), but only 100 equations, one per example.
> With more unknowns than equations, infinitely many solutions fit perfectly. The formula can't choose one: the matrix has no inverse.
> L2 regularization adds a positive number to each entry on the diagonal. This makes the matrix invertible, and the result is a solution with small weights.`),
    mc("reason", "For a classifier of photos of digits, which augmentation is a mistake?",
      ["Shift by 1–2 pixels", "Slight change of brightness", "Rotation by 180°", "Small random crop and resize", "Adding a little noise"], 2,
      r`Augmentation changes the picture but keeps the label. So the label must still be true afterwards.
> Moving it by two pixels, changing the brightness a little, a small crop, a bit of noise: a 6 is still a 6.
> Turning it by 180°: a 6 looks like a 9, but the label still says 6. The model would learn something false.`),
    mc("reason", "A training set has 30% wrong labels. A very large network reaches 100% training accuracy. What does this tell you?",
      ["The labels must have been fixed during training", "The network memorized the wrong labels too; its test accuracy will be well below 100%", "The network generalizes perfectly", "The learning rate was too small", "Nothing about generalization"], 1,
      r`> 30% of the labels are wrong, so no real pattern can explain all of them.
> A training accuracy of 100% means the network also gives the wrong answers it was shown. It memorized them one by one.
> What is memorized this way doesn't help with new data, so the test accuracy will be clearly lower.`),
    mc("reason", "In batch normalization, why does the minibatch size matter at training time?",
      ["It doesn't", "The mean and variance are estimated from the minibatch: tiny batches give noisy (with B = 2: ±1 only) normalized values", "Large batches make it non-differentiable", "It only matters at test time", "BN ignores the batch"], 1,
      r`Batch norm computes the mean and the standard deviation from the current minibatch.
> With few examples, these two numbers depend strongly on which examples happen to be in the minibatch.
> The extreme case is $B = 2$. The mean is exactly in the middle, and each value is exactly one standard deviation away from it. The results are always $-1$ and $+1$, and all other information is lost.`),
    mc("reason", "You have only 500 labelled images for a new task. Which plan uses them best?",
      ["Train a large CNN from scratch", "Take a CNN pretrained on a large data set, replace its head, and train the head (optionally fine-tune with a small learning rate)", "Train only the first layer", "Use a linear model on raw pixels", "Augment by flipping labels"], 1,
      r`> 500 images are far too few to train a large CNN from scratch. It would memorize them.
> A pretrained CNN already recognizes edges, textures and parts, and these are useful for most photos.
> Only the head (the last layer) has to be learned, and that needs few examples.`),
  ],
  // ------------------------------------------------------------ PyTorch results
  "practice/pytorch": [
    mc("code", "What does this print?", ["0.0", "1.0", "2.3026", "23.026", "0.1"], 2,
      r`> All logits are 0, so $e^0 = 1$ for each of the 10 classes. The softmax gives each class $\frac1{10}$.
> The loss of one example is $-\ln\frac1{10} = \ln10 \approx 2.3026$. It is the same for every label, because all classes have the same probability.
> The mean over the 4 examples is therefore also $2.3026$.
Remember this number: an untrained classifier with 10 classes starts near it.`,
      r`import torch
logits = torch.zeros(4, 10)                 # 4 examples, 10 classes, all logits 0
labels = torch.tensor([3, 0, 9, 1])
loss = torch.nn.CrossEntropyLoss()(logits, labels)
print(round(loss.item(), 4))`),
    num("code", "What does this print?", 0.6931,
      r`This loss applies the sigmoid itself, and then the binary cross-entropy.
> $\sigma(0) = 0.5$ for all three examples.
> Label 1: $-\ln0.5$. Label 0: $-\ln(1 - 0.5) = -\ln0.5$. Both are $\ln2 \approx 0.6931$.
> The mean of three equal numbers is the same number: $0.6931$.`,
      r`import torch
logits = torch.zeros(3)
y = torch.tensor([1.0, 0.0, 1.0])
print(round(torch.nn.BCEWithLogitsLoss()(logits, y).item(), 4))`),
    mc("code", "What does this print?", ["tensor([1., 2., 3.])", "tensor([2., 4., 6.])", "tensor([1., 4., 9.])", "tensor(14.)", "None"], 1,
      r`> $y = x_1^2 + x_2^2 + x_3^2$.
> The derivative with respect to $x_1$ is $2x_1$, because the other terms don't contain $x_1$. The same holds for $x_2$ and $x_3$.
> At $(1, 2, 3)$: $(2, 4, 6)$.
Trap: $(1, 4, 9)$ are the squares themselves, not the derivatives.`,
      r`import torch
x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad)`),
    mc("code", "What does this print?", ["tensor([2., 2.])", "tensor([6., 6.])", "tensor([10., -2.])", "tensor([30., -6.])", "an error: backward called twice"], 1,
      r`> {{(2 * x).sum()}} is $2x_1 + 2x_2$. Its derivative is 2 for each entry, whatever $x$ is.
> {{backward()}} adds the gradient to {{.grad}}; it doesn't replace it.
> Three times: $2 + 2 + 2 = 6$ for each entry.
There is no error, because each pass through the loop computes a new sum.`,
      r`import torch
x = torch.tensor([5.0, -1.0], requires_grad=True)
for _ in range(3):
    (2 * x).sum().backward()
print(x.grad)`),
    mc("code", "What does this print?", ["True True", "False False", "False True", "True False", "an error"], 2,
      r`> Inside {{torch.no_grad()}} PyTorch doesn't record what it computes. {{y}} has no history, so it gives False.
> {{z}} is computed outside, from {{x}}, which needs gradients. This is recorded, so it gives True.`,
      r`import torch
x = torch.tensor([1.0, 2.0], requires_grad=True)
with torch.no_grad():
    y = x * 2
z = x * 2
print(y.requires_grad, z.requires_grad)`),
    mc("code", "What does this print?", ["tensor([1., 1., 1., 1.])", "tensor([0.5000, 0.5000, 0.5000, 0.5000])", "tensor([2., 2., 2., 2.])", "a random mix of 0. and 2.", "tensor([0., 0., 0., 0.])"], 0,
      r`Dropout only works in training mode. {{drop.eval()}} switches to evaluation mode, and then the input passes through unchanged: four ones.
In training mode each entry would be either 0 or $\frac1{1 - 0.5} = 2$.`,
      r`import torch
drop = torch.nn.Dropout(p=0.5)
drop.eval()
print(drop(torch.ones(4)))`),
    mc("code", "Which values appear in the output (it prints the sorted distinct values)?", ["[0.0, 1.0]", "[0.5, 1.0]", "[0.0, 2.0]", "[1.0]", "[0.0, 0.5]"], 2,
      r`> Dropped entries become 0.
> Kept entries are divided by $1 - p = 0.5$: $\frac1{0.5} = 2$.
Why divide? Half of the entries are missing. Doubling the others keeps the average at about $0.5\cdot2 = 1$, the same as the input.`,
      r`import torch
torch.manual_seed(0)
drop = torch.nn.Dropout(p=0.5)        # a new module is in training mode
out = drop(torch.ones(1000))
print(sorted(set(out.tolist())))`),
    mc("code", "What does this print?", ["torch.Size([8, 16, 32, 32])", "torch.Size([8, 16, 16, 16])", "torch.Size([8, 3, 16, 16])", "torch.Size([8, 16, 15, 15])", "torch.Size([16, 8, 16, 16])"], 1,
      r`Follow the shape through the two layers.
> Convolution: the channels go from 3 to 16. Each side becomes $32 + 2\cdot1 - 3 + 1 = 32$, so it stays the same: (8, 16, 32, 32).
> {{MaxPool2d(2)}} halves height and width: (8, 16, 16, 16).`,
      r`import torch
x = torch.zeros(8, 3, 32, 32)
conv = torch.nn.Conv2d(3, 16, 3, padding=1)
pool = torch.nn.MaxPool2d(2)
print(pool(conv(x)).shape)`),
    mc("code", "What does this print?", ["tensor([1, 2])", "tensor([0, 0, 1])", "tensor([2, 1])", "tensor([1, 0, 1])", "tensor(5)"], 1,
      r`{{dim=0}} means: go along axis 0, the rows. So it compares the two examples, separately for each column.
> Column 0: 1 and 0. The larger is in row 0.
> Column 1: 3 and −1. Row 0.
> Column 2: 2 and 5. Row 1.
> Result: [0, 0, 1].
To get the predicted class of each example, use {{dim=1}}, which gives [1, 2].`,
      r`import torch
scores = torch.tensor([[1.0, 3.0, 2.0],
                       [0.0, -1.0, 5.0]])   # 2 examples, 3 classes
print(torch.argmax(scores, dim=0))`),
    num("code", "The predictions equal the labels, so you'd expect 0. What does it print?", 0.5,
      r`The shapes are different, (2, 1) and (2,), so PyTorch stretches both to (2, 2).
> Each prediction is compared with each label: $\begin{pmatrix}1-1&1-2\\2-1&2-2\end{pmatrix} = \begin{pmatrix}0&-1\\1&0\end{pmatrix}$.
> Squares: $0, 1, 1, 0$. Mean: $\frac24 = 0.5$.
PyTorch only prints a warning. Fix: {{y_hat.squeeze(1)}}, which makes the shapes equal.`,
      r`import torch
y_hat = torch.tensor([[1.0], [2.0]])   # model output, shape (2, 1)
y = torch.tensor([1.0, 2.0])           # labels, shape (2,)
print(torch.nn.MSELoss()(y_hat, y).item())`),
    num("code", "What does this print?", 67,
      r`A {{Linear(a, b)}} layer has $a\cdot b$ weights and $b$ biases.
> {{Linear(4, 8)}}: $32 + 8 = 40$.
> {{ReLU}}: nothing to learn, 0.
> {{Linear(8, 3)}}: $24 + 3 = 27$.
> Total: $67$.`,
      r`import torch
model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
print(sum(p.numel() for p in model.parameters()))`),
    num("code", "What does this print?", 1.4,
      r`> The derivative of $(w - 3)^2$ is $2(w - 3)$. At $w = 1$ it is $-4$.
> SGD step: $1 - 0.1\cdot(-4) = 1 + 0.4 = 1.4$.
It moved towards 3, where the loss is 0. ✓`,
      r`import torch
w = torch.tensor(1.0, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1)
loss = (w - 3) ** 2
loss.backward()
opt.step()
print(round(w.item(), 4))`),
    num("code", "What does this print?", 0.42,
      r`PyTorch writes momentum a little differently from the slides: {{buf = 0.9 * buf + grad}}, then {{w = w - lr * buf}}. With a constant learning rate, the result is the same.
> Step 1: buf $= 0.9\cdot0 + 2 = 2$, and $w = 1 - 0.1\cdot2 = 0.8$.
> Step 2: buf $= 0.9\cdot2 + 2 = 3.8$, and $w = 0.8 - 0.1\cdot3.8 = 0.42$.
The second step is almost twice as long as the first, because momentum is building up.`,
      r`import torch
w = torch.tensor(1.0, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1, momentum=0.9)
for _ in range(2):
    opt.zero_grad()
    (2 * w).backward()        # the gradient is always 2
    opt.step()
print(round(w.item(), 4))`),
    mc("code", "What does this print?", ["[2.5, -1.5]", "[3.5, -0.5]", "[2.0, -2.0]", "[4.5, 2.5]", "[1.5, -2.5]"], 0,
      r`The layer computes weights · inputs + bias, for each row.
> Row 1: $1\cdot3 + (-1)\cdot1 + 0.5 = 2.5$.
> Row 2: $1\cdot0 + (-1)\cdot2 + 0.5 = -1.5$.`,
      r`import torch
lin = torch.nn.Linear(2, 1)
with torch.no_grad():
    lin.weight[:] = torch.tensor([[1.0, -1.0]])
    lin.bias[:] = 0.5
    print(lin(torch.tensor([[3.0, 1.0], [0.0, 2.0]])).squeeze(1).tolist())`),
    mc("code", "What does this print?", ["tensor([[0.3333, 0.3333, 0.3333]])", "tensor([[0.2500, 0.2500, 0.5000]])", "tensor([[0.2000, 0.2000, 0.6000]])", "tensor([[1.0000, 1.0000, 1.6931]])", "tensor([[0.0000, 0.0000, 1.0000]])"], 1,
      r`Softmax only depends on the differences between the logits, so you can subtract 1 from all of them: $(0, 0, \ln2)$.
> $e^0 = 1$, $\ e^0 = 1$, $\ e^{\ln2} = 2$. Sum: $4$.
> Divide by the sum: $\frac14,\ \frac14,\ \frac24$.`,
      r`import math, torch
z = torch.tensor([[1.0, 1.0, 1.0 + math.log(2)]])
print(torch.softmax(z, dim=1))`),
    num("code", "zero_grad() is missing. What does this print? (With zero_grad it would print 0.36.)", 0.56,
      r`The gradient of $(w - 1)^2$ is $2(w - 1)$. Without {{zero_grad}}, each new gradient is added to the old one.
> Step 1: gradient $2(0 - 1) = -2$. Stored: $-2$. $w = 0 + 0.2 = 0.2$.
> Step 2: new gradient $2(0.2 - 1) = -1.6$. Stored: $-2 - 1.6 = -3.6$. $w = 0.2 + 0.36 = 0.56$.
With {{zero_grad}}, step 2 would only use $-1.6$ and give $0.36$.`,
      r`import torch
w = torch.tensor(0.0, requires_grad=True)
opt = torch.optim.SGD([w], lr=0.1)
for _ in range(2):
    loss = (w - 1) ** 2
    loss.backward()           # no zero_grad: gradients add up
    opt.step()
print(round(w.item(), 4))`),
    mc("code", "What does this print?", ["tensor(12.)", "tensor(4.)", "tensor(8.)", "tensor(2.)", "None"], 1,
      r`{{detach()}} cuts the connection: for the gradient, {{y.detach()}} is just the number $2^2 = 4$.
> So $z = 4\cdot x$, and its derivative is $4$.
Trap: without {{detach}}, $z = x^2\cdot x = x^3$, with the derivative $3x^2 = 12$.`,
      r`import torch
x = torch.tensor(2.0, requires_grad=True)
y = x ** 2
z = y.detach() * x
z.backward()
print(x.grad)`),
    mc("code", "What does this print?", ["2.3 2.3", "2.3 230.26", "230.26 2.3", "0.0 0.0", "2.3 23.03"], 1,
      r`> All logits are 0, so each of the 10 classes gets $\frac1{10}$. The loss of one example is $\ln10 \approx 2.3026$.
> By default the loss is the mean over the 100 examples: $2.30$.
> {{reduction="sum"}} adds them up: $100\cdot2.3026 = 230.26$.`,
      r`import torch
logits = torch.zeros(100, 10)
labels = torch.zeros(100, dtype=torch.long)
mean_loss = torch.nn.CrossEntropyLoss()(logits, labels)
sum_loss = torch.nn.CrossEntropyLoss(reduction="sum")(logits, labels)
print(round(mean_loss.item(), 2), round(sum_loss.item(), 2))`),
    mc("code", "What does this print (so what must in_features of the next Linear layer be)?", ["torch.Size([2, 576])", "torch.Size([2, 784])", "torch.Size([2, 676])", "torch.Size([2, 4, 12, 12])", "torch.Size([2, 2304])"], 0,
      r`> Convolution without padding: $28 - 5 + 1 = 24$, with 4 channels: (2, 4, 24, 24).
> {{MaxPool2d(2)}} halves height and width: (2, 4, 12, 12).
> {{Flatten}} keeps the batch axis and puts the rest into one row: $4\cdot12\cdot12 = 576$. Result: (2, 576).`,
      r`import torch
model = torch.nn.Sequential(
    torch.nn.Conv2d(1, 4, 5),      # no padding
    torch.nn.ReLU(),
    torch.nn.MaxPool2d(2),
    torch.nn.Flatten(),
)
print(model(torch.zeros(2, 1, 28, 28)).shape)`),
    mc("code", "What does this print?", ["tensor([1., 3.])", "tensor([-1.,  1.])", "tensor([0., 0.])", "tensor([-0.5,  0.5])", "tensor([0.25, 0.75])"], 1,
      r`In training mode, batch norm standardizes each feature over the minibatch.
> Mean: $\frac{1 + 3}2 = 2$.
> Variance: $\frac{(1-2)^2 + (3-2)^2}2 = 1$, so the standard deviation is $1$.
> $\frac{1 - 2}1 = -1$ and $\frac{3 - 2}1 = 1$.
Afterwards the layer multiplies by $\gamma$ and adds $\beta$. They start at 1 and 0, so they change nothing yet.`,
      r`import torch
bn = torch.nn.BatchNorm1d(1)
x = torch.tensor([[1.0], [3.0]])       # a minibatch of 2 examples, 1 feature
print(bn(x).squeeze(1).detach().round(decimals=3))`),
    mc("code", "What does this print?", ["tensor([0, 1, 1])", "tensor([0.5000, 1.0000, 1.5000])", "tensor([0, 1, 2])", "an error: int tensors can't be divided", "tensor([1, 2, 3])"], 1,
      r`{{/}} always gives decimal numbers, as in Python 3, even when the input is whole numbers: $0.5,\ 1.0,\ 1.5$. Use {{//}} if you want whole numbers: $0, 1, 1$.`,
      r`import torch
print(torch.tensor([1, 2, 3]) / 2)`),
    mc("code", "What does this print?", ["tensor([0., 0.5, 3.])", "tensor([0., 1., 1.])", "tensor([1., 1., 1.])", "tensor([-2., 0.5, 3.])", "tensor([0., 0., 1.])"], 1,
      r`The derivative of ReLU is 0 for negative inputs and 1 for positive ones.
> $-2$ is negative: 0.
> $0.5$ and $3$ are positive: 1 each. How large they are doesn't matter.
Trap: $(0, 0.5, 3)$ is the output of the ReLU, not its derivative.`,
      r`import torch
z = torch.tensor([-2.0, 0.5, 3.0], requires_grad=True)
torch.relu(z).sum().backward()
print(z.grad)`),
  ],
  // ------------------------------------------------------------ Diagnose
  "practice/diagnose": [
    mc("reason", "A 10-class classifier with small random weights starts at a training loss of about 2.30. Is that a problem?",
      ["Yes: it should start near 0", "No: ln 10 ≈ 2.30 is exactly the loss of a uniform guess, as expected before training", "Yes: it should start near 1", "Yes: it means the labels are wrong", "Only if the learning rate is small"], 1,
      r`> Small random weights give logits near 0, so the softmax gives each of the 10 classes about $\frac1{10}$.
> The loss is then $-\ln\frac1{10} = \ln10 \approx 2.30$.
So this is the expected starting point for 10 classes. A start at 20, for example, would be suspicious: the logits are far too large, or the loss is added up and not averaged.`),
    mc("reason", "The training loss stays at exactly 2.3026 for 20 epochs (10 classes). What is the most likely cause?",
      ["The model is overfitting", "The parameters aren't being updated at all (e.g. optimizer.step() missing, learning rate 0, or the optimizer got the wrong parameters)", "The data set is too large", "Too much data augmentation", "The test set is too small"], 1,
      r`> $2.3026$ is $\ln10$, the loss of a model that gives every class $\frac1{10}$.
> Even a badly trained model would change a little in 20 epochs. Exactly the same value means that the parameters don't change at all.
> So check whether {{optimizer.step()}} is called, whether the learning rate is 0, and whether the optimizer was given the parameters of this model.`),
    mc("reason", "The loss becomes nan after a few hundred steps. Which pair of fixes is most sensible to try first?",
      ["More epochs and more layers", "A smaller learning rate (or gradient clipping), and a numerically safe loss such as BCEWithLogitsLoss instead of log(sigmoid(…))", "Remove the bias", "Use accuracy as the loss", "Switch off shuffling"], 1,
      r`nan means "not a number". Usually one of two things has happened.
> The parameters exploded: the steps were too long, the numbers became infinite, and inf − inf is nan. Smaller steps or clipping help.
> The log of 0 was taken: when the sigmoid is rounded to exactly 0, its log is −inf. {{BCEWithLogitsLoss}} computes the same loss from the logits without this problem.`),
    mc("reason", "Validation loss is lower than training loss during the whole training run. The model uses dropout. What's the most likely reason?",
      ["The validation set leaked into training", "Dropout is active when the training loss is measured (during the epoch) but not on validation, so the training numbers are measured on a weakened network", "The model underfits badly", "The learning rate is too high", "Batch norm is broken"], 1,
      r`The two losses are not measured under the same conditions.
> During training, dropout switches off part of the network, so the training loss comes from a weaker network.
> For validation, dropout is off and the whole network is used.
> In addition, the training loss is an average over the whole epoch, while the validation loss is measured at its end, after the model has improved.`),
    mc("reason", "Training accuracy climbs to 95%, but validation accuracy stays at chance level (10% for 10 classes) from the start. What do you suspect?",
      ["Normal overfitting", "A bug in the validation pipeline: e.g. labels misaligned with inputs, or a different preprocessing (normalization) for validation data", "The learning rate is too small", "Too much regularization", "The model is too small"], 1,
      r`> With normal overfitting, the validation accuracy is still clearly better than guessing.
> Here it is at 10%, exactly what guessing gives for 10 classes. So the predictions have nothing to do with the validation labels.
> This points to a bug: labels in a different order than the images, or validation images that were prepared differently from the training images.`),
    mc("reason", "A model predicts the same class for every input. 90% of the training examples belong to that class. What's going on, and what helps?",
      ["The model is perfect", "Predicting the majority class is a cheap way to get a low loss; weight the rare classes more in the loss, or resample, and judge it with per-class metrics", "The learning rate is too large", "Use MSE instead of cross-entropy", "Remove the bias"], 1,
      r`> 90% of the examples have the same class. Always predicting it gives 90% accuracy without learning anything.
> For the model, this is an easy way to a fairly low loss.
> Giving the rare classes a larger weight in the loss makes ignoring them expensive. Showing them more often has a similar effect.
Also look at the accuracy of each class separately, because the overall number hides the problem.`),
    mc("reason", "A degree-9 polynomial fit on 10 points has huge weights with alternating signs. Which explanation and fix fit best?",
      ["Underfitting; raise the degree", "Overfitting: the curve passes through every noisy point by large cancelling terms; add L2 regularization or lower the degree", "The learning rate is too small", "The data must be shuffled", "The bias is too large"], 1,
      r`> 10 points and 10 parameters (9 weights and a bias): the curve can go through every point, noise included.
> To do that it needs extreme bends. These come from huge terms with opposite signs that almost cancel each other.
> L2 regularization makes large weights expensive. A lower degree removes them altogether.`),
    mc("reason", "Gradient descent's loss decreases, but very slowly, and the parameters zig-zag. Which change is least likely to help?",
      ["Standardizing the features", "Adding momentum", "Using Adam", "Multiplying the learning rate by 100", "Rescaling the badly scaled feature"], 3,
      r`The question asks for the option that does NOT help.
> Zig-zag means that the steps already jump across the valley in the steep direction. The learning rate is almost too large there.
> 100 times larger steps would make it diverge.
> Standardizing, rescaling and Adam even out the difference between steep and flat directions. Momentum lets the zig-zag cancel.`),
    mc("reason", "In a deep sigmoid network, the gradients of the first layer are around 10⁻⁸ while the last layer's are around 10⁻². What explains the result?",
      ["A bug in autograd", "Vanishing gradients: each sigmoid layer multiplies the backpropagated gradient by at most 0.25", "Exploding gradients", "Overfitting", "The data isn't shuffled"], 1,
      r`> Going back through a sigmoid layer multiplies the gradient by the slope of the sigmoid, at most 0.25.
> The first layer's gradient is $\dfrac{10^{-8}}{10^{-2}} = 10^{-6}$ times that of the last one, a million times smaller.
> Since $0.25^{10} \approx 10^{-6}$, about ten sigmoid layers are enough to cause this.
Remedies: ReLU, skip connections, normalization.`),
    mc("reason", "Logistic regression on linearly separable data: the training loss keeps shrinking and the weights keep growing, epoch after epoch. Why?",
      ["A bug: the loss should stop at a positive value", "There's no minimum: scaling the weights up makes every probability more confident and correct, lowering the BCE forever", "The learning rate is too small", "The model underfits", "Gradient descent always diverges for logistic regression"], 1,
      r`Separable means that some line gets every example right. Start from such a line.
> Multiply all weights by 2. The line stays where it is, but every score doubles.
> Larger scores push the probabilities closer to 0 and 1, on the correct side. So the loss falls.
> This works again and again: 2 times, 4 times, 8 times. There is no best value, so the weights grow forever.
With an L2 penalty, large weights cost something, and a minimum exists.`),
    mc("reason", "The training loss spikes at the same point of every epoch. 10,002 training examples, batch size 100, a model with batch norm. The cause?",
      ["A bad example in the data", "The last minibatch has only 2 examples, so batch norm maps every feature to ±1 on that step; use drop_last=True for training", "Momentum", "The learning rate is too small", "Dropout"], 1,
      r`"The same point of every epoch" suggests the last minibatch.
> $10{,}002 = 100\cdot100 + 2$: the last minibatch has only 2 examples.
> With 2 examples, batch norm turns each feature into $-1$ and $+1$, whatever the inputs were. The network gets nonsense, and the loss jumps.
> {{drop_last=True}} leaves out this minibatch.`),
    extra(mc("reason", "A model scores 99% on the test set, but performs badly once deployed. Which is the most likely explanation?",
      ["Too much regularization", "The test set didn't represent real use (distribution shift), or it leaked into training (duplicates, preprocessing fitted on all data)", "The learning rate was too small", "The model has too few parameters", "Dropout was used"], 1,
      r`The test score is only a promise for data that looks like the test set.
> Maybe the real data is different: other cameras, other users, another season.
> Or the test set wasn't really unseen: the same examples appear in the training set, or the mean for standardizing was computed from all the data.`)),
  ],
  // ------------------------------------------------------------ Short math
  "practice/short-math": [
    num("calc", "The model gives the correct class probability 0.5. What is this example's cross-entropy (to 2 decimals)?", 0.693,
      r`Cross-entropy is $-\ln$ of the probability given to the correct class.
> $-\ln0.5 = \ln2 \approx 0.69$.
The minus sign turns the fraction around: $-\ln\frac12 = \ln2$.`),
    num("calc", "A 4-class model outputs (0.25, 0.25, 0.25, 0.25). What is its cross-entropy?", 1.386,
      r`All classes have the same probability, so it doesn't matter which one is correct.
> $-\ln0.25 = \ln4$.
> $4 = 2\cdot2$, so $\ln4 = 2\ln2 \approx 2\cdot0.693 = 1.386$.`),
    num("calc", "Binary cross-entropy for $\\hat y = 0.9$ when the label is $y = 0$?", 2.303,
      r`Binary cross-entropy: $-\left[y\ln\hat y + (1 - y)\ln(1 - \hat y)\right]$.
> With $y = 0$ the first part disappears: $-\ln(1 - \hat y)$.
> $-\ln(1 - 0.9) = -\ln0.1 = \ln10 \approx 2.30$.
The model was 90% sure and wrong, so the loss is large.`),
    num("calc", r`GD on $J(\theta) = 3\theta^2$ from $\theta_0 = 2$ with $\eta = 0.1$. What is $\theta_1$?`, 0.8,
      r`> Derivative: $J'(\theta) = 6\theta$. At $\theta_0 = 2$ it is $12$.
> $\theta_1 = 2 - 0.1\cdot12 = 2 - 1.2 = 0.8$.`),
    num("calc", r`GD on $J(\theta) = 5\theta^2$: what is the largest learning rate (the boundary value) for which it still converges?`, 0.2,
      r`> Derivative: $J'(\theta) = 10\theta$.
> Update: $\theta - \eta\cdot10\theta = (1 - 10\eta)\,\theta$.
> It converges while the factor stays above $-1$. The limit is $1 - 10\eta = -1$, so $10\eta = 2$ and $\eta = 0.2$.`),
    num("calc", r`With momentum $\rho = 0.9$ and a gradient that stays constant, the step size eventually becomes how many times $\eta g$?`, 10,
      r`In the end the velocity no longer changes. Call its size $v$, and write down what "no longer changes" means.
> New = old: $v = 0.9\,v + \eta g$.
> Subtract $0.9\,v$ on both sides: $0.1\,v = \eta g$.
> Divide by $0.1$: $v = 10\,\eta g$.`),
    num("calc", "Predictions (1, 2, 3), labels (1, 1, 1). What is the MSE?", 5 / 3,
      r`> Errors: $1 - 1 = 0$, $\ 2 - 1 = 1$, $\ 3 - 1 = 2$.
> Squares: $0, 1, 4$.
> Average: $\frac{0 + 1 + 4}3 = \frac53 \approx 1.67$.`),
    num("calc", "How many parameters does a 3-4-2 MLP (with biases) have?", 26,
      r`Count (inputs + 1) × outputs for each layer. The $+1$ is the bias.
> 3 to 4: $(3 + 1)\cdot4 = 16$.
> 4 to 2: $(4 + 1)\cdot2 = 10$.
> Total: $26$.`),
    num("calc", "A 1-D convolution: input length D = 20, kernel F = 5, padding P = 2, stride s = 3. Output length?", 7,
      r`The output length is $\left\lfloor\dfrac{D + 2P - F}s\right\rfloor + 1$; the brackets mean "round down".
> $20 + 2\cdot2 - 5 = 19$.
> $\frac{19}3 = 6.33$, rounded down to $6$.
> $6 + 1 = 7$.`),
    num("calc", "Inverted dropout with p = 0.2 during training. A unit's value is 4 and it is kept. What value is passed on?", 5,
      r`Kept units are divided by the probability of being kept.
> That probability is $1 - 0.2 = 0.8$.
> $\frac4{0.8} = 5$.
On average the next layer gets $0.8\cdot5 + 0.2\cdot0 = 4$, the same as without dropout.`),
    num("calc", r`Weight decay: $\theta = 2$, $\eta = 0.1$, $\lambda = 0.5$, and the data gradient is 0 at this step. What is the new θ?`, 1.9,
      r`The full gradient is the gradient of the data loss plus $\lambda\theta$ from the penalty.
> $0 + 0.5\cdot2 = 1$.
> $\theta_{new} = 2 - 0.1\cdot1 = 1.9$.
The weight shrinks by 5%, although the data didn't ask for any change.`),
    num("calc", r`Logistic regression, one example $\tilde{\mathbf x} = (2, 1)$ (feature, then the 1), $\hat y = 0.7$, $y = 1$. What is $\partial J/\partial w$?`, -0.6,
      r`The gradient is (prediction − label) × input.
> $0.7 - 1 = -0.3$.
> $-0.3\cdot2 = -0.6$.
It is negative, so gradient descent increases $w$. The prediction moves up towards 1. ✓`),
    num("calc", r`Fit $\hat y = \theta x$ (no bias) by least squares to $x = (1, 2)$, $y = (2, 3)$. What is $\theta^\star$?`, 1.6,
      r`> Loss: $(\theta\cdot1 - 2)^2 + (\theta\cdot2 - 3)^2$.
> Derivative: $2(\theta - 2)\cdot1 + 2(2\theta - 3)\cdot2 = 2\theta - 4 + 8\theta - 12 = 10\theta - 16$.
> Set it to 0: $\theta = \frac{16}{10} = 1.6$.
The general formula is $\dfrac{\sum_nx_ny_n}{\sum_nx_n^2} = \dfrac{2 + 6}{1 + 4} = 1.6$.`),
    num("calc", r`$J(\theta) = \theta_1^2 + 3\theta_2^2$. What is the condition number of its Hessian?`, 3,
      r`The Hessian holds the second derivatives.
> For $\theta_1$: $\theta_1^2 \to 2\theta_1 \to 2$. For $\theta_2$: $3\theta_2^2 \to 6\theta_2 \to 6$.
> There is no term with both, so the other entries are 0, and the eigenvalues are simply $2$ and $6$.
> Condition number = largest ÷ smallest: $\frac62 = 3$.`),
    num("calc", r`One neuron: $\hat y = \sigma(wx)$, loss $(\hat y - t)^2$, with $x = 1$, $w = 0$, $t = 1$. What is $dL/dw$?`, -0.25,
      r`First forwards, then the chain rule backwards.
> Forwards: $z = wx = 0$, and $\hat y = \sigma(0) = 0.5$.
> Derivative of the loss: $2(\hat y - t) = 2(0.5 - 1) = -1$.
> Slope of the sigmoid: $\hat y(1 - \hat y) = 0.5\cdot0.5 = 0.25$.
> Derivative of $z = wx$ with respect to $w$: $x = 1$.
> Multiply: $-1\cdot0.25\cdot1 = -0.25$.`),
    num("calc", r`Softmax of the logits $(\ln 3,\ 0)$: the probability of class 1?`, 0.75,
      r`> $e^{\ln3} = 3$ and $e^0 = 1$.
> Sum: $4$.
> First class: $\frac34 = 0.75$.`),
    num("calc", "Accuracy when 3 of 8 test examples are misclassified?", 0.625,
      r`Accuracy is the share of correct predictions: $8 - 3 = 5$ are correct, so $\frac58 = 0.625$.`),
    num("calc", r`Two GD steps on $J(\theta) = \theta^2$ from $\theta_0 = 1$ with $\eta = 0.25$. What is $\theta_2$?`, 0.25,
      r`The derivative is $2\theta$.
> $\theta_1 = 1 - 0.25\cdot2\cdot1 = 0.5$.
> $\theta_2 = 0.5 - 0.25\cdot2\cdot0.5 = 0.5 - 0.25 = 0.25$.`),
  ],
  // ------------------------------------------------------------ Beyond the slides
  "practice/beyond": [
    extra(mc("reason", "In the bias–variance picture, what does a very flexible model (e.g. a degree-15 polynomial on 20 points) suffer from most?",
      ["High bias", "High variance: its fit changes a lot from one training sample to another", "Neither", "Both high bias and high variance, equally", "Low variance and high bias"], 1,
      r`Two ways in which a model can be wrong:
> Bias: the model is too simple to follow the pattern, whatever data it gets. That is underfitting.
> Variance: the result depends strongly on which training points it happened to get. That is overfitting.
A degree-15 curve on 20 points bends to fit each point. With 20 other points it would look completely different: high variance.`)),
    extra(num("calc", "A classifier on a test set: 30 true positives, 10 false positives, 20 false negatives. What is its precision?", 0.75,
      r`Precision asks: of everything the model called positive, how much really is positive?
> Called positive: $30$ correctly (true positives) $+\ 10$ wrongly (false positives) $= 40$.
> $\frac{30}{40} = 0.75$.`)),
    extra(num("calc", "Same classifier (TP = 30, FP = 10, FN = 20). What is its recall?", 0.6,
      r`Recall asks: of everything that really is positive, how much did the model find?
> Really positive: $30$ found (true positives) $+\ 20$ missed (false negatives) $= 50$.
> $\frac{30}{50} = 0.6$.`)),
    extra(num("calc", "Same classifier: precision 0.75, recall 0.6. What is the F1 score?", 2 / 3,
      r`F1 combines precision $P$ and recall $R$ in one number: $\dfrac{2PR}{P + R}$.
> Top: $2\cdot0.75\cdot0.6 = 0.9$.
> Bottom: $0.75 + 0.6 = 1.35$.
> $\frac{0.9}{1.35} = \frac23 \approx 0.667$.
It is always closer to the smaller of the two, so a model can't hide a bad recall behind a good precision.`)),
    extra(num("calc", "5-fold cross-validation on 1,000 examples: how many examples is each of the 5 models trained on?", 800,
      r`> Five folds of $\frac{1000}5 = 200$ examples each.
> Each model is validated on one fold and trained on the other four: $4\cdot200 = 800$.`)),
    extra(mc("reason", "L1 regularization (λ‖θ‖₁) versus L2 (λ‖θ‖²/2): which statement is true?",
      ["They always give the same solution", "L1 tends to set many weights exactly to 0 (sparse models); L2 shrinks all weights but rarely to exactly 0", "L2 gives sparse models, L1 doesn't", "L1 has no effect on large weights", "Only L2 can be used with gradient descent"], 1,
      r`Compare how hard each penalty pushes a weight towards 0.
> L2: the gradient is $\lambda\theta$. The smaller the weight, the weaker the push, so it gets small but rarely exactly 0.
> L1: the gradient is $\lambda$ or $-\lambda$, the same strength however small the weight is. So small weights are pushed all the way to 0.
A model in which many weights are exactly 0 is called sparse.`)),
    extra(mc("reason", "Every weight of an MLP starts at the same value, 0.5, and every bias at 0 (tanh hidden units). What happens during training?",
      ["It trains normally", "All hidden units in a layer stay identical forever (symmetry), so the layer acts like a single unit", "The loss is nan", "Only the biases learn", "The network becomes linear"], 1,
      r`Compare two hidden units of the same layer.
> Their weights are equal, so they compute the same output.
> Their connections to the next layer are equal too, so they get the same gradient.
> After the step their weights are still equal, and this repeats forever.
A layer with 100 such units is no better than a layer with one. Random starting values break this symmetry.
If every weight and bias starts at exactly 0 it is even worse: all gradients of the weights are 0, and only the bias of the last layer learns.`)),
    extra(mc("reason", "Why are weights initialized with a variance that depends on the number of inputs (e.g. 2/fan_in for ReLU, 'He initialization')?",
      ["To make the network sparse", "So that activations and gradients keep roughly the same size from layer to layer instead of shrinking or exploding", "To speed up the forward pass", "Because biases must be 0", "It is required by autograd"], 1,
      r`A unit adds up one term per input. "fan_in" is the number of inputs.
> The variance of a sum of $n$ independent terms is $n$ times the variance of one term.
> If each weight has a variance proportional to $\frac1n$, the $n$ cancels, and the output is about as large as the input.
> Without this, the numbers grow or shrink at every layer. After many layers they explode or vanish, and so do the gradients.
The 2 for ReLU makes up for the half of the values that ReLU sets to 0.`)),
    extra(mc("reason", "A learning-rate schedule lowers η during training (e.g. divide it by 10 after some epochs). What's the purpose?",
      ["To overfit faster", "Large steps early make fast progress; smaller steps later let SGD settle into a minimum instead of bouncing around it because of the gradient noise", "To make the loss convex", "To avoid computing gradients", "To change the model's capacity"], 1,
      r`> At the start the parameters are far from the minimum. Large steps get there quickly.
> Near the minimum the true gradient is tiny, and what is left is the noise of the minibatches. It makes the parameters jump around.
> The jumps are proportional to $\eta$, so a smaller $\eta$ lets them settle closer to the minimum.`)),
    extra(mc("reason", "You standardize the features using the mean and standard deviation of the whole data set, then split into train and test. What's the problem?",
      ["None", "Data leakage: information from the test set influenced the preprocessing, so the test score is slightly optimistic", "The model can't be trained", "Standardization must happen after training", "The test set becomes larger"], 1,
      r`> The mean and the standard deviation are computed from numbers, and here those numbers include the test examples.
> So the training data has been prepared with knowledge about the test set. This is called data leakage.
> The test score is then a little too good, because the test set isn't completely unseen.
Correct order: split first, compute the mean and standard deviation on the training set only, and use them for both parts.`)),
    extra(num("calc", "Two stacked 3×3 convolutions (stride 1, no pooling). How large, in pixels per side, is the region of the input one output unit sees (its receptive field)?", 5,
      r`Work backwards from one output unit.
> It sees a 3×3 window in the output of the first layer.
> Each of those units sees a 3×3 window in the input, so the region grows by one pixel on each side: $3 + 2 = 5$.
A third layer would give $5 + 2 = 7$.`)),
    extra(num("calc", "How many parameters does a 1×1 convolution with 64 input channels and 32 output channels have (with biases)?", 2080,
      r`> One filter covers $1\cdot1$ pixel and all 64 input channels: 64 weights, plus 1 bias $= 65$.
> 32 filters: $32\cdot65 = 2080$.
Such a layer mixes the channels at each pixel, and is often used to reduce their number.`)),
    extra(mc("reason", "Dividing all logits by a temperature T > 1 before the softmax does what to the probabilities?",
      ["Makes them more peaked", "Makes them flatter (closer to uniform), without changing which class is largest", "Changes the predicted class", "Makes them sum to T", "Nothing"], 1,
      r`Try the logits $(2, 0)$ with $T = 2$, which gives $(1, 0)$.
> Before: $\dfrac{e^2}{e^2 + 1} \approx 0.88$.
> After: $\dfrac{e^1}{e^1 + 1} \approx 0.73$. Closer to 50/50, so flatter.
> The larger logit is still the larger one, so the predicted class doesn't change.`)),
    extra(mc("reason", "A rare disease affects 1% of patients. Which loss modification addresses the imbalance directly?",
      ["Lower the learning rate", "A class-weighted cross-entropy that multiplies the rare class's loss terms by a larger weight", "Use MSE", "Remove the bias", "Train for fewer epochs"], 1,
      r`> With 1% sick patients, a model that always says "healthy" is right 99% of the time, and its average loss can be low.
> A class weight, for example 99 for the rare class, makes each missed patient count 99 times as much.
> Then ignoring the rare class no longer pays off.`)),
    extra(mc("reason", "Max pooling makes a CNN's output change little when the input image is shifted by one pixel. This property is called…",
      ["(approximate) translation invariance", "rotation invariance", "overfitting", "weight decay", "batch normalization"], 0,
      r`Max pooling keeps only the largest value in each small window.
> If a pattern moves by one pixel, its maximum often stays inside the same window, and the output doesn't change.
> "Translation" means shifting, and "invariance" means not changing.
It is only approximate: if the maximum moves into the next window, the output does change.`)),
  ],
};
