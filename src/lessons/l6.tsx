import { Callout, Remember, CodeWalk, FromLab, Formula, H, M, MB, Slides, Steps, Table, Think } from "../components/ui";
import { PyCell } from "../components/PyCell";
import { BPTTWidget } from "../widgets/l6";
import { LSTMDiagram, UnrolledRNNDiagram } from "../components/diagrams";
import { Lecture } from "./types";

const t = String.raw;
const py = String.raw;

export const lecture6: Lecture = {
  id: "l6",
  number: 6,
  title: "Recurrent neural networks",
  sections: [
    {
      id: "sequences",
      title: "Sequences, and why a network needs a memory",
      summary: "Data that arrive one element at a time: reuse one network at every step and give it a state that summarizes the past.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            A lot of real data is a <strong>sequence</strong> <M>{t`\mathbf x_1, \mathbf x_2, \dots, \mathbf x_T`}</M>: audio
            samples, stock prices, video frames, the words of a sentence, the letters of DNA. Each element{" "}
            <M>{t`\mathbf x_t\in\mathbb R^D`}</M> is a vector (one audio sample, one frame, four EEG channels). Two things make
            sequences special: their <strong>length T changes</strong> from example to example, and the <strong>order matters</strong>{" "}
            ("dog bites man" is not "man bites dog").
          </p>
          <H>Three lectures, three data shapes</H>
          <p>
            Each architecture builds in what we know about the data. That built-in assumption is called the{" "}
            <strong>inductive bias</strong>.
          </p>
          <Table
            head={["Lecture", "Model", "Input", "What it assumes"]}
            rows={[
              ["4", "MLP", <>a vector of fixed size <M>{t`\mathbf x\in\mathbb R^D`}</M></>, "every input feeds every unit; nothing about order"],
              ["5", "CNN", "a grid (image) of any size", "nearby pixels belong together; the same pattern can appear anywhere (shared filter)"],
              ["6", "RNN", "a sequence of any length", "elements arrive one at a time; what matters from the past fits in a memory"],
            ]}
          />
          <H>Why not just use a CNN?</H>
          <p>
            A 1-D CNN can slide over a sequence, but each output only sees its <strong>receptive field</strong>: a window of a few
            steps. That is fine for local patterns, but some signals need <strong>long-term dependencies</strong> (the subject at the
            start of a long sentence decides the verb at the end). Wiring all past inputs into each output would need new weights
            for every length T. The fix: <strong>reuse one network at every step and give it a memory</strong>.
          </p>
          <H>The recurrence</H>
          <Formula
            plain="The new state is a learned function of the current input and the previous state. The state starts at zero."
            tex={t`\mathbf h_t = f(\mathbf x_t, \mathbf h_{t-1};\ \boldsymbol\theta),\qquad \mathbf h_0 = \mathbf 0`}
            symbols={[
              [t`\mathbf x_t\in\mathbb R^D`, "the current observation (element t of the sequence)"],
              [t`\mathbf h_{t-1}\in\mathbb R^H`, "the previous state: a summary of everything seen so far (the memory)"],
              [t`\mathbf h_t\in\mathbb R^H`, "the updated state (also called the hidden state)"],
              [t`f,\ \boldsymbol\theta`, "one small network and its parameters, the SAME at every step"],
              [t`H`, "the state size, a hyperparameter you choose"],
            ]}
          />
          <p>
            <strong>Unfolding</strong> the recurrence means drawing one copy of <M>f</M> per time step:
          </p>
          <UnrolledRNNDiagram />
          <p>
            Unfolded, an RNN looks like a T-layer network, one layer per step, except that <strong>every layer has the same weights</strong>.
            This is <strong>weight sharing</strong> again: a CNN shares a small filter over positions; an RNN shares a whole network over
            time. It lets the model spot a pattern wherever it occurs ("in 2009" at the start or at the end of a sentence) and makes the
            parameter count independent of T.
          </p>
          <Callout kind="intuition">
            Think of reading a sentence word by word with a notepad. At every word you update your notes using only the new word and
            your old notes. You never re-read the sentence. <M>{t`\mathbf h_t`}</M> is the notepad, <M>f</M> is your note-taking rule,
            and you use the same rule for every word.
          </Callout>
          <Think q="An RNN processes a sequence of length T = 10 and then one of length T = 1000. How many parameters does it use in each case?">
            The same number. <M>{t`\boldsymbol\theta`}</M> is shared across steps; a longer sequence only means more applications of{" "}
            <M>f</M>, not more weights. (An MLP on the whole sequence would need an input layer of size T·D, a different network per
            length.)
          </Think>
          <Think q="Why can't the output at step t depend on x_{t+1} in a (one-directional) RNN?">
            <M>{t`\mathbf h_t`}</M> is computed from <M>{t`\mathbf x_1,\dots,\mathbf x_t`}</M> only; <M>{t`\mathbf x_{t+1}`}</M> has not
            been read yet. That is exactly right for prediction tasks (stock prices, auto-complete), where the future is unknown. When the
            whole input is known in advance, a bidirectional RNN can also look ahead (see "Bidirectional, stacked, variable lengths").
          </Think>
          <Remember
            items={[
              "A sequence has a varying length T and its order matters.",
              "An RNN applies the same network f at every step: h_t = f(x_t, h_{t−1}), starting from h_0 = 0.",
              "The state h_t is the memory: a fixed-size summary of x_1, …, x_t.",
              "Weight sharing over time: the parameter count does not depend on T.",
            ]}
          />
          <Slides lecture={6} pages="10–14" />
        </>
      ),
    },
    {
      id: "vanilla-rnn",
      title: "The vanilla RNN: equation, shapes, by hand",
      summary: "h_t = tanh(W_in x_t + W_hh h_{t−1} + b): three numbers by hand, the shapes, and how PyTorch counts its parameters.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The previous section said "some network f updates the state". This is the simplest choice of f, and every later idea in the
            lecture is a fix to it: BPTT explains how it is trained, the vanishing gradient explains where it fails, and the LSTM and
            GRU change it so it doesn't. If you can run three steps of this equation by hand and say the shape of every tensor, the
            rest of the lecture follows.
          </p>
          <H>The equation, decoded</H>
          <Formula
            title="Vanilla (Elman) RNN"
            plain="Transform the current input linearly, transform the previous state linearly, add them and a bias, and squash the sum with tanh."
            tex={t`\mathbf h_t = \tanh\!\left(\mathbf W^{(\text{in})}\mathbf x_t + \mathbf W^{(\text{hh})}\mathbf h_{t-1} + \mathbf b\right)`}
            symbols={[
              [t`\mathbf W^{(\text{in})}\in\mathbb R^{H\times D}`, "input-to-hidden weights: turns the D input numbers into H numbers"],
              [t`\mathbf W^{(\text{hh})}\in\mathbb R^{H\times H}`, "hidden-to-hidden weights: how the old state feeds the new one (the recurrent weights)"],
              [t`\mathbf b\in\mathbb R^{H}`, "bias"],
              [t`\tanh`, "the non-linearity, applied entry by entry; keeps every state entry in (−1, 1). ReLU is also possible."],
            ]}
          />
          <p>
            It is one hidden layer of an MLP (Lecture 4) whose input is the pair <M>{t`(\mathbf x_t, \mathbf h_{t-1})`}</M>. The only new
            thing is that its output is fed back in at the next step.
          </p>
          <H>Worked example: three steps by hand</H>
          <Steps
            title="Scalar RNN (D = H = 1): w_in = 1, w_hh = 0.5, b = 0, input x = (1, 0, −1)"
            steps={[
              { title: "Start", body: <p><M>{t`h_0 = 0`}</M>. The rule: <M>{t`h_t = \tanh(1\cdot x_t + 0.5\cdot h_{t-1})`}</M>.</p> },
              { title: "Step 1, x₁ = 1", body: <MB>{t`h_1 = \tanh(1 + 0.5\cdot 0) = \tanh(1) = 0.7616`}</MB> },
              { title: "Step 2, x₂ = 0: the input is silent, the memory speaks", body: <><MB>{t`h_2 = \tanh(0 + 0.5\cdot 0.7616) = \tanh(0.3808) = 0.3634`}</MB><p>Nothing came in, yet <M>{t`h_2 \neq 0`}</M>: the state remembers step 1, weakened by <M>{t`w_{hh} = 0.5`}</M> and the tanh.</p></> },
              { title: "Step 3, x₃ = −1", body: <MB>{t`h_3 = \tanh(-1 + 0.5\cdot 0.3634) = \tanh(-0.8183) = -0.6741`}</MB> },
              { title: "Read it", body: <p>Without the memory term, <M>{t`h_3`}</M> would be <M>{t`\tanh(-1) = -0.7616`}</M>. The past (the earlier +1) pulled it up to −0.6741. Each step back, its influence is multiplied by about <M>{t`w_{hh}\cdot\tanh'`}</M>: that is why old inputs fade.</p> },
            ]}
          />
          <PyCell
            title="The same three steps, and a vector RNN, in NumPy"
            code={py`
import numpy as np

# scalar: the worked example
h = 0.0
for x in [1, 0, -1]:
    h = np.tanh(1 * x + 0.5 * h)
    print(round(h, 4))

# vector version: N sequences at once, as in PyTorch
rng = np.random.default_rng(0)
N, T, D, H = 2, 5, 3, 4
X = rng.normal(size=(N, T, D))
W_in = rng.normal(size=(H, D)) * 0.5
W_hh = rng.normal(size=(H, H)) * 0.5
b = np.zeros(H)
h = np.zeros((N, H))                      # h_0 = 0, one row per sequence
for t in range(T):
    h = np.tanh(X[:, t] @ W_in.T + h @ W_hh.T + b)   # (N, D)@(D, H) + (N, H)@(H, H)
print(h.shape)                            # the last state of each sequence
`}
          />
          <p className="muted">Try it: set <code>0.5 * h</code> to <code>0 * h</code>. The RNN forgets everything and each output only depends on its own input.</p>
          <H>Shapes in a minibatch</H>
          <Table
            head={["Tensor", "Shape", "Meaning"]}
            rows={[
              [<code>X</code>, "(N, T, D)", "N sequences, T steps, D features per step (batch_first=True)"],
              [<code>X[:, t]</code>, "(N, D)", "the t-th element of every sequence"],
              [<code>h</code>, "(N, H)", "one state per sequence"],
              [<code>X[:, t] @ W_in.T</code>, "(N, D)·(D, H) = (N, H)", <>rows are examples, so the math's <M>{t`\mathbf W\mathbf x`}</M> becomes <code>x @ W.T</code></>],
              [<code>states</code>, "(N, T, H)", "all states h₁…h_T, returned by rnn(X)"],
              [<code>h_T</code>, "(1, N, H)", "only the last state; the leading 1 is the number of layers × directions"],
            ]}
          />
          <H>The slide's PyTorch code, line by line</H>
          <CodeWalk
            title="Writing out what torch.nn.RNN computes"
            code={py`
N, T = 32, 10                          # sequences, length
D, H = 4, 16                           # input, state size
X = torch.randn(N, T, D)               # N fake sequences
rnn = torch.nn.RNN(D, H, batch_first=True)
W_in = rnn.weight_ih_l0                # (H, D)
W_hh = rnn.weight_hh_l0                # (H, H)
b = rnn.bias_ih_l0 + rnn.bias_hh_l0    # PyTorch splits b in two
h = torch.zeros(N, H)                  # h_0 = 0, one row per sequence
for t in range(T):
    h = torch.tanh(X[:, t] @ W_in.T + h @ W_hh.T + b)
states, h_T = rnn(X)                   # (N, T, H) and (1, N, H)
torch.allclose(h, h_T[0])              # True: the same loop, in one call
`}
            steps={[
              { line: [1, 3], say: <>A fake minibatch: 32 sequences of 10 steps, 4 numbers per step.</>, vars: [["X.shape", "(32, 10, 4)"]] },
              { line: 4, say: <>Creates the RNN layer with random weights. <code>batch_first=True</code> says the batch dimension N comes first in X; without it PyTorch expects (T, N, D).</> },
              { line: [5, 6], say: <>The two weight matrices, with the shapes of the formula. <code>_l0</code> means "layer 0" (the first layer of a possibly stacked RNN).</>, vars: [["W_in.shape", "(16, 4)"], ["W_hh.shape", "(16, 16)"]] },
              { line: 7, say: <>PyTorch keeps <strong>two</strong> bias vectors, one per matrix. Only their sum matters, so they act like one <M>{t`\mathbf b`}</M>, but both count as parameters.</>, vars: [["b.shape", "(16,)"]] },
              { line: 8, say: <>The initial state <M>{t`\mathbf h_0 = \mathbf 0`}</M>, one row per sequence.</>, vars: [["h.shape", "(32, 16)"]] },
              { line: [9, 10], say: <>The recurrence, one step per loop iteration. The same <code>W_in</code>, <code>W_hh</code>, <code>b</code> every time: weight sharing. The steps must run in order, because step t needs <code>h</code> from step t − 1.</>, vars: [["h.shape after the loop", "(32, 16): h_10"]] },
              { line: 11, say: <>The built-in layer does the whole loop. It returns <strong>all</strong> states (for many-to-many tasks) and the <strong>last</strong> one (for many-to-one).</>, vars: [["states.shape", "(32, 10, 16)"], ["h_T.shape", "(1, 32, 16)"]] },
              { line: 12, say: <>Our loop and the built-in agree. <code>h_T[0]</code> drops the leading "layers" dimension. Note also <code>states[:, -1]</code> equals <code>h_T[0]</code>.</>, vars: [["result", "True"]] },
            ]}
          />
          <H>Counting parameters</H>
          <Formula
            plain="Two weight matrices plus PyTorch's two bias vectors. The count does not depend on the sequence length T or on N."
            tex={t`P_{\text{RNN}} = \underbrace{HD}_{\mathbf W^{(\text{in})}} + \underbrace{H^2}_{\mathbf W^{(\text{hh})}} + \underbrace{2H}_{\text{two biases in PyTorch}}`}
            symbols={[
              [t`D`, "input size per step"],
              [t`H`, "state size"],
            ]}
          />
          <Steps
            title="torch.nn.RNN(4, 16): how many parameters?"
            steps={[
              { title: "Input weights", body: <MB>{t`H\cdot D = 16\cdot 4 = 64`}</MB> },
              { title: "Recurrent weights", body: <MB>{t`H\cdot H = 16\cdot 16 = 256`}</MB> },
              { title: "Biases (PyTorch keeps two)", body: <MB>{t`2H = 32`}</MB> },
              { title: "Total", body: <><MB>{t`64 + 256 + 32 = 352`}</MB><p>Checked with <code>sum(p.numel() for p in torch.nn.RNN(4, 16).parameters())</code>. The math's single <M>{t`\mathbf b`}</M> would give 336; exam questions about PyTorch code count what PyTorch stores.</p></> },
            ]}
          />
          <Callout kind="mistake">
            Forgetting the <M>{t`H^2`}</M> term. The recurrent matrix is usually the biggest part: for <code>RNN(1, 32)</code> it is 1024
            of the 1120 parameters.
          </Callout>
          <Think q="What happens to h_t if W_hh = 0?">
            <M>{t`\mathbf h_t = \tanh(\mathbf W^{(\text{in})}\mathbf x_t + \mathbf b)`}</M>: the state depends only on the current input.
            The RNN becomes an MLP applied to every step separately, with no memory at all.
          </Think>
          <Think q="Why tanh rather than no activation at all?">
            Without it, <M>{t`\mathbf h_T`}</M> would be a linear function of the inputs (a sum of <M>{t`(\mathbf W^{(\text{hh})})^k\mathbf W^{(\text{in})}\mathbf x_t`}</M>),
            and repeated multiplication by <M>{t`\mathbf W^{(\text{hh})}`}</M> could grow without bound. tanh adds the non-linearity
            (Lecture 4) and keeps every entry in (−1, 1).
          </Think>
          <Remember
            items={[
              "h_t = tanh(W_in x_t + W_hh h_{t−1} + b): one MLP layer whose input is the pair (x_t, h_{t−1}).",
              "Shapes with batch_first=True: X (N, T, D), states (N, T, H), h_T (1, N, H). In code, W x becomes x @ W.T.",
              "Parameters of torch.nn.RNN(D, H): HD + H² + 2H (PyTorch keeps two bias vectors).",
              "The steps must run in order: step t needs h_{t−1}.",
            ]}
          />
          <Slides lecture={6} pages="14–15" />
        </>
      ),
    },
    {
      id: "tasks",
      title: "Many-to-one, many-to-many, sequence-to-sequence",
      summary: "Which states feed the output: only the last (classification), every one (a prediction per step), or a second RNN (another length).",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            The RNN produces a state at every step. What the task needs decides which states you use and where the loss goes. Exam
            questions often show a task and ask for the right shape or the right line of code.
          </p>
          <Table
            head={["Problem type", "Output", "Loss", "Examples"]}
            rows={[
              [<strong>Many-to-one</strong>, <>one prediction <M>{t`\hat y = f_{\text{out}}(\mathbf h_T)`}</M> from the last state</>, "one loss (CCE, MSE)", "sentiment of a review, speaker identification, genre of a song, language of a text"],
              [<strong>Many-to-many</strong>, <>a prediction <M>{t`\hat y_t = f_{\text{out}}(\mathbf h_t)`}</M> at every step</>, <><M>{t`J = \frac1T\sum_t J_t`}</M>, the average of the per-step losses</>, "next-word prediction (language modeling), stock tomorrow, tagging each word"],
              [<strong>Sequence-to-sequence</strong>, "an output sequence of a different length S ≠ T", "a loss per output step", "translation, speech recognition"],
            ]}
          />
          <p>
            <M>{t`f_{\text{out}}`}</M> is a small output model on top of a state, typically one <code>Linear(H, K)</code> layer giving K
            logits. The <strong>same</strong> <M>{t`f_{\text{out}}`}</M> is used at every step in the many-to-many case.
          </p>
          <Callout kind="intuition">
            Language modeling, "predict the next word from the history", is a many-to-many task. It is the training objective behind
            today's large language models: the target sequence is the input sequence shifted by one step.
          </Callout>
          <H>The two cases in PyTorch</H>
          <CodeWalk
            title="One head, two ways to use it"
            code={py`
states, h_T = rnn(X)                       # (N, T, H) and (1, N, H)
head = torch.nn.Linear(H, K)               # f_out: (.., H) -> (.., K)
loss_fn = torch.nn.CrossEntropyLoss()
# many-to-one, y has shape (N,)
logits = head(states[:, -1])               # (N, K): from the last state
loss = loss_fn(logits, y)
# many-to-many, Y has shape (N, T)
logits = head(states)                      # (N, T, K): one prediction per step
loss = loss_fn(logits.transpose(1, 2), Y)  # wants (N, K, T)
`}
            steps={[
              { line: 1, say: <>All states and the last one.</>, vars: [["states", "(N, T, H)"], ["h_T", "(1, N, H)"]] },
              { line: 2, say: <>A <code>Linear</code> layer acts on the <strong>last</strong> dimension only, whatever comes before it. So the same head works on (N, H) and on (N, T, H).</> },
              { line: 5, say: <><code>states[:, -1]</code> picks step T for every sequence: the last state, the same numbers as <code>h_T[0]</code>.</>, vars: [["states[:, -1]", "(N, H)"], ["logits", "(N, K)"]] },
              { line: 6, say: <>Ordinary classification: logits (N, K) and integer labels (N,).</> },
              { line: 8, say: <>The head on every state at once: K scores per step.</>, vars: [["logits", "(N, T, K)"]] },
              { line: 9, say: <><code>CrossEntropyLoss</code> expects the <strong>class dimension second</strong>: (N, K, T) against targets (N, T). <code>transpose(1, 2)</code> swaps axes 1 and 2. It then averages over all N·T predictions.</>, vars: [["logits.transpose(1, 2)", "(N, K, T)"]] },
            ]}
          />
          <Callout kind="mistake">
            Passing (N, T, K) logits straight to <code>CrossEntropyLoss</code> with (N, T) targets raises a shape error, because it reads
            dimension 1 (here T) as the classes. Either transpose to (N, K, T) or flatten: <code>loss_fn(logits.reshape(-1, K), Y.reshape(-1))</code>.
          </Callout>
          <H>Sequence-to-sequence, in one picture</H>
          <p>
            Two RNNs: an <strong>encoder</strong> reads all T inputs; its last state (the <strong>context</strong>) starts a{" "}
            <strong>decoder</strong>, which generates S outputs one by one. The details (when to stop, what the decoder reads, attention)
            are in "Encoder–decoder and attention".
          </p>
          <Think q="Sentiment analysis of movie reviews (positive / neutral / negative). Which problem type, and what is the shape of the logits for a minibatch of 64 reviews?">
            Many-to-one: one label per review, from the last state. Logits (64, 3).
          </Think>
          <Think q="A model predicts tomorrow's price after every day of a 250-day series, for 8 stocks at once. Shape of the predictions and of the loss?">
            Many-to-many regression: predictions (8, 250, 1) from <code>Linear(H, 1)</code> on all states; MSE against the next-day
            prices (8, 250, 1) gives one scalar, the average over all 2000 predictions.
          </Think>
          <Remember
            items={[
              "Many-to-one: one prediction from the last state (classify a whole sequence).",
              "Many-to-many: a prediction from every state, loss averaged over the steps (next-word or next-value prediction).",
              "Sequence-to-sequence: an output of a different length, from an encoder–decoder (translation).",
              "CrossEntropyLoss wants the classes in dimension 1: transpose (N, T, K) logits to (N, K, T).",
            ]}
          />
          <Slides lecture={6} pages="16–23" />
        </>
      ),
    },
    {
      id: "bptt",
      title: "Backprop through time, and why the gradient vanishes",
      summary: "BPTT is ordinary backprop on the unfolded graph: the shared weights collect one gradient term per step, and each step back multiplies by W_hh and the tanh slopes.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            An unfolded RNN is a deep network whose depth is the time axis. So the two problems of Lecture 5 come back: gradients that{" "}
            <strong>vanish</strong> (the RNN can't learn long-term dependencies, the reason it exists) or <strong>explode</strong>.
          </p>
          <H>BPTT is not a new algorithm</H>
          <p>
            <strong>Backpropagation through time</strong> (BPTT) is the backprop of Lecture 4 run on the unfolded compute graph. The only
            new thing: <M>{t`\boldsymbol\theta`}</M> is used at every step, so its gradient is a <strong>sum of one contribution per step</strong>{" "}
            (the multivariable chain rule adds the paths).
          </p>
          <p>
            Why a sum? Change a shared weight a tiny bit, and it changes in <em>every</em> copy of the cell at once. Each copy moves
            the loss a little on its own, and the total change is all those little changes added up.
          </p>
          <Formula
            plain="The gradient for the shared parameters is the sum, over all steps, of what that step's copy of the cell contributes."
            tex={t`\nabla_{\boldsymbol\theta}J = \sum_{t=1}^{T}\left(\mathbf J_{\boldsymbol\theta}\mathbf h_t\right)^{\!\top}\nabla_{\mathbf h_t}J`}
            symbols={[
              [t`\nabla_{\mathbf h_t}J`, "how the loss changes with state t (it collects the paths from every later step)"],
              [t`\mathbf J_{\boldsymbol\theta}\mathbf h_t`, "the Jacobian of step t's cell alone: how h_t changes with θ, holding h_{t−1} fixed"],
            ]}
          />
          <H>One step back</H>
          <Formula
            plain="Going back one step multiplies the gradient by the tanh slopes and by the transposed recurrent weights."
            tex={t`\nabla_{\mathbf h_{t-1}}J = \left(\mathbf W^{(\text{hh})}\right)^{\!\top}\operatorname{diag}\!\left(1 - \mathbf h_t\odot\mathbf h_t\right)\nabla_{\mathbf h_t}J`}
            symbols={[
              [t`1 - \mathbf h_t\odot\mathbf h_t`, <>tanh′ at step t, since <M>{t`\tanh'(a) = 1 - \tanh^2(a)`}</M>; each entry is in (0, 1] and near 0 when the unit saturates</>],
              [t`\operatorname{diag}(\cdot)`, "a diagonal matrix: multiplies entry by entry"],
              [t`(\mathbf W^{(\text{hh})})^\top`, "backprop through the linear map h_{t−1} ↦ W_hh h_{t−1} (Lecture 4: transpose)"],
            ]}
          />
          <Steps
            title="Where this formula comes from"
            steps={[
              { title: "Split one RNN step in two", body: <><p>First a linear part, then the tanh:</p><MB>{t`\mathbf a_t = \mathbf W^{(\text{in})}\mathbf x_t + \mathbf W^{(\text{hh})}\mathbf h_{t-1} + \mathbf b,\qquad \mathbf h_t = \tanh(\mathbf a_t)`}</MB></> },
              { title: "Backward through the tanh", body: <><p>Each entry of <M>{t`\mathbf h_t`}</M> depends only on the same entry of <M>{t`\mathbf a_t`}</M>, with slope <M>{t`\tanh'(a) = 1 - \tanh^2(a) = 1 - h^2`}</M>. So multiply entry by entry:</p><MB>{t`\nabla_{\mathbf a_t}J = (1 - \mathbf h_t\odot\mathbf h_t)\odot\nabla_{\mathbf h_t}J`}</MB></> },
              { title: "Backward through the linear part", body: <><p>Entry j of <M>{t`\mathbf h_{t-1}`}</M> feeds every entry i of <M>{t`\mathbf a_t`}</M>, with weight <M>{t`W^{(\text{hh})}_{ij}`}</M>. Add up all those paths:</p><MB>{t`\frac{\partial J}{\partial h_{t-1,j}} = \sum_i W^{(\text{hh})}_{ij}\,\frac{\partial J}{\partial a_{t,i}}`}</MB><p>The sum runs down column j of <M>{t`\mathbf W^{(\text{hh})}`}</M>, which is row j of its transpose. That is where the transpose comes from.</p></> },
              { title: "Put both together", body: <p>Slopes first, then the transposed weights: the formula above. Multiplying by a diagonal matrix is the same as multiplying entry by entry.</p> },
            ]}
          />
          <p>
            Reaching step 1 from step T takes <strong>T − 1 such factors</strong>. With a single hidden unit (H = 1), the gradient is
            multiplied by <M>{t`w_{hh}(1 - h_t^2)`}</M> per step. What 99 such factors do (T = 100):
          </p>
          <Table
            head={["factor per step", "after 99 steps", ""]}
            rows={[
              ["0.5", <M>{t`0.5^{99}\approx 1.6\cdot10^{-30}`}</M>, "vanished"],
              ["0.9", <M>{t`0.9^{99}\approx 0.00003`}</M>, "vanished, even though 0.9 is close to 1"],
              ["1.1", <M>{t`1.1^{99}\approx 12\,500`}</M>, "exploded"],
            ]}
          />
          <p>
            The slope <M>{t`1 - h_t^2`}</M> is never above 1. So with <M>{t`|w_{hh}| \le 1`}</M> the factor is below 1 and the gradient
            vanishes. It can only explode if <M>{t`w_{hh}`}</M> is large.
          </p>
          <H>Worked example: BPTT on the three-step RNN</H>
          <Steps
            title="Same RNN as before (w_in = 1, w_hh = 0.5, x = (1, 0, −1)), loss J = h₃"
            steps={[
              { title: "Forward values", body: <MB>{t`h_1 = 0.7616,\quad h_2 = 0.3634,\quad h_3 = -0.6741`}</MB> },
              { title: "tanh slopes", body: <MB>{t`1-h_1^2 = 0.4200,\quad 1-h_2^2 = 0.8679,\quad 1-h_3^2 = 0.5455`}</MB> },
              { title: "Gradient at each state, from the back", body: <MB>{t`\frac{\partial J}{\partial h_3} = 1,\quad \frac{\partial J}{\partial h_2} = 0.5\cdot0.5455\cdot1 = 0.2728,\quad \frac{\partial J}{\partial h_1} = 0.5\cdot0.8679\cdot0.2728 = 0.1184`}</MB> },
              { title: "One contribution per step to ∂J/∂w_hh", body: <><p>Step t contributes slope · h_{"{t−1}"} · ∂J/∂h_t (the local derivative of <M>{t`\tanh(w_{in}x_t + w_{hh}h_{t-1})`}</M> with respect to <M>{t`w_{hh}`}</M>):</p><MB>{t`\underbrace{0.42\cdot 0\cdot 0.1184}_{t=1} + \underbrace{0.8679\cdot0.7616\cdot0.2728}_{t=2} + \underbrace{0.5455\cdot0.3634\cdot1}_{t=3} = 0 + 0.1803 + 0.1982 = 0.3785`}</MB></> },
              { title: "Read it", body: <p>The sum is the "+" in the BPTT picture: the shared weight collects a term from every copy of the cell. The early steps get the smallest share: 1 → 0.27 → 0.12, a factor of about 0.3–0.4 per step. After 20 such steps it would be about 10⁻⁹. (Checked with PyTorch autograd: 0.3785.)</p> },
            ]}
          />
          <BPTTWidget />
          <H>Fixes</H>
          <p>
            <strong>Exploding gradients: clip them.</strong> If the gradient's length ‖g‖ is above a threshold C, rescale it to length
            C before the update: <M>{t`\mathbf g\leftarrow C\,\mathbf g/\|\mathbf g\|`}</M>. The direction is kept, only the step is
            capped, so one unlucky minibatch can't throw the weights far away. You met this in Lecture 5; for RNNs it is standard.
          </p>
          <p>
            <strong>Vanishing gradients, first try: a shortcut through time.</strong> Copy the ResNet idea and add the old state back
            in, <M>{t`\mathbf h_t = \mathbf h_{t-1} + \tanh(\dots)`}</M>. Now each step back multiplies the gradient by{" "}
            <M>{t`\mathbf I + (\dots)`}</M> instead of a small factor, so it no longer shrinks exponentially. The flaw: the shortcut is
            always fully open. The state keeps everything it ever saw with weight 1, and the network has no way to forget old
            information that no longer matters.
          </p>
          <p>
            <strong>Vanishing gradients, the real fix: gated cells.</strong> Put a learned dial on the shortcut, so the network itself
            decides, per step and per entry, how much of the old state to keep and how much new information to write. That is the LSTM
            and the GRU, next section.
          </p>
          <Callout kind="exam">
            "Why can't a vanilla RNN learn that the label depends on the first element of a 100-step sequence?" Because the gradient from
            the loss at step 100 to step 1 is a product of 99 factors <M>{t`\mathbf W^{(\text{hh})\top}\operatorname{diag}(1-\mathbf h_t^2)`}</M>,
            which vanishes: the early inputs get (almost) no gradient. In the lab, the vanilla RNN's gradient at step 50 was more than 10¹⁰
            times smaller than at step 100.
          </Callout>
          <Think q="Is the gradient that reaches W_hh from step 1 zero in the worked example? Why?">
            Yes: its contribution has the factor <M>{t`h_0 = 0`}</M>. The recurrent weight only acts on the previous state, and before step 1
            there is none. The input weight still gets a gradient from step 1 (its factor is <M>{t`x_1 = 1`}</M>).
          </Think>
          <Think q="Every state of an RNN is saturated (all |h_t| ≈ 1). What happens to training?">
            All slopes <M>{t`1-h_t^2 \approx 0`}</M>, so every factor is ≈ 0 and almost no gradient flows back through time, whatever
            <M>{t`\mathbf W^{(\text{hh})}`}</M> is. Same mechanism as saturated sigmoids in deep MLPs.
          </Think>
          <FromLab to="labs/vanishing-code" label="Vanishing gradients, measured">
            The vanishing-gradients tutorial measures this: a vanilla RNN's input gradients fall by a constant factor per step and
            underflow to 0 before step 16 of 100, while an LSTM with an open forget gate keeps them.
          </FromLab>
          <Remember
            items={[
              "BPTT is ordinary backprop on the unrolled graph; the shared weights add up one gradient contribution per step.",
              "Each step back multiplies the gradient by W_hhᵀ diag(1 − h_t²). Over many steps that product vanishes (or explodes).",
              "Vanishing means early inputs get no learning signal: the RNN can't learn long-range dependencies.",
              "Exploding gradients: clip them. Vanishing gradients: use gated cells.",
            ]}
          />
          <Slides lecture={6} pages="25–28" />
        </>
      ),
    },
    {
      id: "gates",
      title: "Gated cells: LSTM and GRU",
      summary: "Learned coefficients (gates) decide how much old memory to keep and how much new input to write; the LSTM's memory path has no weights and no tanh.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            A fixed shortcut <M>{t`\mathbf h_t = \mathbf h_{t-1} + \tanh(\dots)`}</M> fixes the gradient but always keeps the old state with
            weight 1, whatever the input. We want the network to <strong>choose</strong> what to forget and what to write. That is a gated
            cell: LSTMs were the state of the art for sequences until transformers (2017).
          </p>
          <H>The idea: put a learned coefficient on each term</H>
          <Formula
            plain="New memory = forget gate times old memory, plus input gate times a candidate. Each gate is a sigmoid, a number between 0 and 1 per entry, computed from the input and the previous state."
            tex={t`\underbrace{\mathbf h_t}_{\text{new memory}} = \underbrace{\mathbf f_t}_{\text{forget}}\odot\underbrace{\mathbf h_{t-1}}_{\text{old memory}} + \underbrace{\mathbf i_t}_{\text{incorporate}}\odot\underbrace{\tanh(\text{affine}(\mathbf h_{t-1}, \mathbf x_t))}_{\text{candidate}}`}
            symbols={[
              [t`\mathbf f_t = \sigma(\text{affine}_f(\mathbf h_{t-1}, \mathbf x_t))`, "forget gate, each entry in (0, 1); its own weights"],
              [t`\mathbf i_t = \sigma(\text{affine}_i(\mathbf h_{t-1}, \mathbf x_t))`, "input (incorporate) gate, its own weights"],
              [t`\odot`, "entry-by-entry product: each memory entry has its own gate value"],
              [t`\text{affine}(\mathbf h, \mathbf x)`, <><M>{t`\mathbf W^{(\text{in})}\mathbf x + \mathbf W^{(\text{hh})}\mathbf h + \mathbf b`}</M>, a separate set of weights for each use</>],
            ]}
          />
          <p>
            Try the extreme gate values to see what the cell can do. With <M>{t`\mathbf f_t\approx 1`}</M> and{" "}
            <M>{t`\mathbf i_t\approx 0`}</M>, the new memory equals the old one: the cell <strong>holds</strong> what it has, for as
            many steps as needed, and the gradient flows back through it multiplied by 1. With <M>{t`\mathbf f_t\approx 0`}</M> and{" "}
            <M>{t`\mathbf i_t\approx 1`}</M>, the old memory is dropped and replaced by the candidate: the cell <strong>overwrites</strong>,
            which is what a vanilla RNN does every step. With both ≈ 1 the cell <strong>accumulates</strong>, keeping the old memory and
            adding the new; with both ≈ 0 it <strong>erases</strong> its memory and writes nothing.
          </p>
          <p>
            The point is that the gate values are not fixed: they are computed from the current input and state, so the network can
            hold at one step and overwrite at the next, separately for every entry of the memory.
          </p>
          <H>The LSTM</H>
          <p>
            The <strong>Long Short-Term Memory</strong> (Hochreiter & Schmidhuber, 1997) keeps two vectors per step: a{" "}
            <strong>memory cell</strong> <M>{t`\mathbf c_t`}</M>, which lasts long, and the <strong>state</strong> <M>{t`\mathbf h_t`}</M>,
            which is rewritten every step. A third gate, the <strong>output gate</strong>, decides which part of the memory to show as{" "}
            <M>{t`\mathbf h_t`}</M>.
          </p>
          <LSTMDiagram />
          <Formula
            title="LSTM, one step"
            plain="Four affine maps of (x_t, h_{t−1}): three go through a sigmoid (the gates), one through tanh (the candidate). The memory is updated with the forget and input gates; the state is the output gate times tanh of the memory."
            tex={t`\begin{aligned}
\mathbf f_t &= \sigma(\mathbf W^{(\text{in})}_f\mathbf x_t + \mathbf W^{(\text{hh})}_f\mathbf h_{t-1} + \mathbf b_f) && \text{forget}\\
\mathbf i_t &= \sigma(\mathbf W^{(\text{in})}_i\mathbf x_t + \mathbf W^{(\text{hh})}_i\mathbf h_{t-1} + \mathbf b_i) && \text{input}\\
\tilde{\mathbf c}_t &= \tanh(\mathbf W^{(\text{in})}_c\mathbf x_t + \mathbf W^{(\text{hh})}_c\mathbf h_{t-1} + \mathbf b_c) && \text{candidate}\\
\mathbf o_t &= \sigma(\mathbf W^{(\text{in})}_o\mathbf x_t + \mathbf W^{(\text{hh})}_o\mathbf h_{t-1} + \mathbf b_o) && \text{output}\\
\mathbf c_t &= \mathbf f_t\odot\mathbf c_{t-1} + \mathbf i_t\odot\tilde{\mathbf c}_t && \text{memory}\\
\mathbf h_t &= \mathbf o_t\odot\tanh(\mathbf c_t) && \text{state}
\end{aligned}`}
            symbols={[
              [t`\mathbf c_t\in\mathbb R^H`, "memory cell: updated only by gating and adding, no weight matrix, no tanh on its path"],
              [t`\mathbf h_t\in\mathbb R^H`, "state, what the next step and the output head see"],
              [t`\sigma`, "sigmoid: gate values in (0, 1)"],
            ]}
          />
          <Steps
            title="One LSTM step by hand (H = 1): c_{t−1} = 1, pre-activations z_f = 2, z_i = 0, z_c = 1, z_o = 0"
            steps={[
              { title: "Gates", body: <><p>Put each pre-activation through the sigmoid <M>{t`\sigma(z) = 1/(1+e^{-z})`}</M>:</p><MB>{t`f = \sigma(2) = \frac{1}{1 + e^{-2}} = \frac{1}{1.1353} = 0.8808,\quad i = \sigma(0) = \frac{1}{1+1} = 0.5,\quad o = \sigma(0) = 0.5`}</MB></> },
              { title: "Candidate", body: <MB>{t`\tilde c = \tanh(1) = 0.7616`}</MB> },
              { title: "Memory", body: <MB>{t`c_t = 0.8808\cdot 1 + 0.5\cdot 0.7616 = 0.8808 + 0.3808 = 1.2616`}</MB> },
              { title: "State", body: <MB>{t`h_t = 0.5\cdot\tanh(1.2616) = 0.5\cdot 0.8515 = 0.4258`}</MB> },
              { title: "Read it", body: <p>The memory can exceed 1 (it is a sum, not squashed), while <M>{t`h_t`}</M> stays in (−1, 1). Backprop from <M>{t`c_t`}</M> to <M>{t`c_{t-1}`}</M> multiplies only by <M>{t`f = 0.88`}</M>: no weight, no tanh slope on that path.</p> },
            ]}
          />
          <H>Why the memory path keeps the gradient</H>
          <Steps
            title="The gradient along the memory"
            steps={[
              { title: "Write the memory update for one entry", body: <MB>{t`c_t = f_t\,c_{t-1} + i_t\,\tilde c_t`}</MB> },
              { title: "Differentiate with respect to the old memory", body: <><p>On the direct path, <M>{t`f_t`}</M>, <M>{t`i_t`}</M> and <M>{t`\tilde c_t`}</M> count as constants. The second term then has no <M>{t`c_{t-1}`}</M> in it, so its derivative is 0:</p><MB>{t`\frac{\partial c_t}{\partial c_{t-1}} = f_t`}</MB></> },
              { title: "Many steps", body: <><p>Each step back multiplies by one more forget gate:</p><MB>{t`\frac{\partial c_T}{\partial c_1} = f_2\cdot f_3\cdots f_T`}</MB></> },
              { title: "Compare", body: <p>If the network learns <M>{t`f\approx 1`}</M>, this product stays near 1 and the gradient survives. In the vanilla RNN every factor is <M>{t`w_{hh}(1 - h_t^2)`}</M>, with a tanh slope that the network can't hold at 1.</p> },
            ]}
          />
          <p className="muted">
            There are also indirect paths: the old memory shapes <M>{t`\mathbf h_{t-1}`}</M>, which feeds the gates. They add more
            terms, but the direct path is the one that keeps the gradient alive. With vectors, the same result reads{" "}
            <M>{t`\partial\mathbf c_t/\partial\mathbf c_{t-1} = \operatorname{diag}(\mathbf f_t)`}</M>: one factor per entry.
          </p>
          <Callout kind="note">
            Initialization matters. With PyTorch's default, the forget-gate pre-activation starts near 0, so <M>{t`f = \sigma(0) = 0.5`}</M>{" "}
            and the gradient halves every step (0.5¹⁰⁰ ≈ 8·10⁻³¹). A common trick: set the forget bias to a positive value, e.g. 3, so{" "}
            <M>{t`f = \sigma(3) \approx 0.95`}</M> and the cell remembers by default (0.95¹⁰⁰ ≈ 0.006).
          </Callout>
          <H>The GRU</H>
          <p>
            The <strong>Gated Recurrent Unit</strong> (Cho et al., 2014) has the same idea with less machinery: no separate memory, only{" "}
            <M>{t`\mathbf h_t`}</M>, and two gates. Its main simplification is to tie forgetting and writing together with one{" "}
            <strong>update gate</strong> <M>{t`\mathbf z_t`}</M>: keep a fraction z of the old state and fill the rest, 1 − z, with the
            candidate. Whatever room you free up by forgetting is exactly the room you write into.
          </p>
          <Formula
            title="GRU, one step"
            plain="Two sigmoid gates from (x_t, h_{t−1}). The reset gate decides how much of the old state the candidate may look at. The update gate mixes old state and candidate: z of the old, 1 − z of the new."
            tex={t`\begin{aligned}
\mathbf z_t &= \sigma(\text{affine}_z(\mathbf h_{t-1}, \mathbf x_t)) && \text{update}\\
\mathbf r_t &= \sigma(\text{affine}_r(\mathbf h_{t-1}, \mathbf x_t)) && \text{reset}\\
\tilde{\mathbf h}_t &= \tanh(\text{affine}_h(\mathbf r_t\odot\mathbf h_{t-1}, \mathbf x_t)) && \text{candidate}\\
\mathbf h_t &= \mathbf z_t\odot\mathbf h_{t-1} + (1 - \mathbf z_t)\odot\tilde{\mathbf h}_t && \text{state}
\end{aligned}`}
            symbols={[
              [t`\mathbf z_t`, "update gate: plays the LSTM's forget gate, and 1 − z plays its input gate"],
              [t`\mathbf r_t`, "reset gate: r ≈ 0 lets the candidate ignore the past and start fresh"],
            ]}
          />
          <Steps
            title="One GRU step by hand (H = 1): h_{t−1} = 1, update pre-activation 2, candidate pre-activation −1"
            steps={[
              { title: "Update gate", body: <MB>{t`z = \sigma(2) = 0.8808`}</MB> },
              { title: "Candidate", body: <MB>{t`\tilde h = \tanh(-1) = -0.7616`}</MB> },
              { title: "Mix", body: <MB>{t`h_t = 0.8808\cdot1 + (1 - 0.8808)\cdot(-0.7616) = 0.8808 - 0.0908 = 0.7900`}</MB> },
              { title: "Read it", body: <p>With z close to 1, the state barely moves even though the candidate is strongly negative: the GRU chose to remember. Backprop from <M>{t`h_t`}</M> to <M>{t`h_{t-1}`}</M> along the direct path multiplies by z = 0.88, just like the LSTM's forget gate.</p> },
            ]}
          />
          <p className="muted">
            PyTorch's <code>torch.nn.GRU</code> applies the reset gate slightly differently (after multiplying the old state by its
            weight matrix), but the idea and the parameter count, 3 × (HD + H² + 2H), are the same.
          </p>
          <Table
            head={["", "LSTM", "GRU"]}
            rows={[
              ["vectors per step", <><M>{t`\mathbf c_t`}</M> (memory) and <M>{t`\mathbf h_t`}</M> (state)</>, <>only <M>{t`\mathbf h_t`}</M></>],
              ["gates", "forget, input, output (3) + candidate", <>update <M>{t`\mathbf z_t`}</M> (plays forget), reset <M>{t`\mathbf r_t`}</M> (how much past the candidate sees) + candidate</>],
              ["forget vs write", "independent: f and i", <>tied: write <M>{t`1 - \mathbf z_t`}</M>, so forget as much as you write</>],
              ["update", <><M>{t`\mathbf c_t = \mathbf f\odot\mathbf c_{t-1} + \mathbf i\odot\tilde{\mathbf c}`}</M></>, <><M>{t`\mathbf h_t = \mathbf z_t\odot\mathbf h_{t-1} + (1-\mathbf z_t)\odot\tilde{\mathbf h}_t`}</M></>],
              ["affine maps", "4", "3"],
              ["PyTorch", <code>torch.nn.LSTM</code>, <code>torch.nn.GRU</code>],
              ["cost / accuracy", "more parameters", "cheaper, similar accuracy"],
            ]}
          />
          <H>The LSTM in PyTorch</H>
          <CodeWalk
            title="The slide's LSTM loop"
            code={py`
lstm = torch.nn.LSTM(D, H, batch_first=True)
W_in = lstm.weight_ih_l0                  # (4H, D): i, f, c, o stacked
W_hh = lstm.weight_hh_l0                  # (4H, H): i, f, c, o stacked
b = lstm.bias_ih_l0 + lstm.bias_hh_l0
h, c = torch.zeros(N, H), torch.zeros(N, H)
for t in range(T):
    z = X[:, t] @ W_in.T + h @ W_hh.T + b   # (N, 4H)
    z_i, z_f, z_c, z_o = z.chunk(4, dim=1)
    c = z_f.sigmoid() * c + z_i.sigmoid() * z_c.tanh()
    h = z_o.sigmoid() * torch.tanh(c)
states, (h_T, c_T) = lstm(X)              # (N, T, H), (1, N, H), (1, N, H)
torch.allclose(h, h_T[0]) and torch.allclose(c, c_T[0])   # True
`}
            steps={[
              { line: [1, 3], say: <>PyTorch stores the four affine maps as <strong>one</strong> tall matrix, the four blocks stacked in the order input, forget, cell (candidate), output.</>, vars: [["W_in", "(4H, D)"], ["W_hh", "(4H, H)"]] },
              { line: 4, say: <>Again two bias vectors, each of length 4H.</>, vars: [["b", "(4H,)"]] },
              { line: 5, say: <>Two initial vectors: state and memory, both zero.</> },
              { line: 7, say: <>All four pre-activations in one matrix product (fast).</>, vars: [["z", "(N, 4H)"]] },
              { line: 8, say: <><code>chunk(4, dim=1)</code> cuts the 4H columns into four (N, H) pieces, in the stacking order.</>, vars: [["z_i, z_f, z_c, z_o", "each (N, H)"]] },
              { line: 9, say: <>The memory update <M>{t`\mathbf c_t = \mathbf f\odot\mathbf c_{t-1} + \mathbf i\odot\tilde{\mathbf c}`}</M>. <code>*</code> is the entry-by-entry product ⊙.</> },
              { line: 10, say: <>The state <M>{t`\mathbf h_t = \mathbf o\odot\tanh(\mathbf c_t)`}</M>.</> },
              { line: 11, say: <>An LSTM returns the states and a <strong>tuple</strong> (h_T, c_T). Forgetting the parentheses, <code>states, h_T = lstm(X)</code>, gives you the tuple in <code>h_T</code>.</>, vars: [["states", "(N, T, H)"], ["h_T, c_T", "(1, N, H) each"]] },
            ]}
          />
          <p>
            To count parameters, count the affine maps. Each one needs the same numbers as a whole vanilla RNN: an H × D matrix, an
            H × H matrix and PyTorch's two biases of length H. The LSTM has four maps (three gates and the candidate), the GRU three
            (two gates and the candidate).
          </p>
          <Steps
            title="Parameter counts, D = 4, H = 16"
            steps={[
              { title: "Vanilla RNN", body: <MB>{t`HD + H^2 + 2H = 64 + 256 + 32 = 352`}</MB> },
              { title: "LSTM: four of everything", body: <MB>{t`4(HD + H^2 + 2H) = 4\cdot352 = 1408`}</MB> },
              { title: "GRU: three of everything", body: <MB>{t`3\cdot 352 = 1056`}</MB> },
            ]}
          />
          <Think q="An LSTM's forget gate is stuck at f_t = 0 for every entry and step. What does the cell become?">
            <M>{t`\mathbf c_t = \mathbf i_t\odot\tilde{\mathbf c}_t`}</M>: the memory is rewritten from scratch every step and the old
            memory path is cut, so the gradient can't flow along it. It behaves much like a vanilla RNN (the state still feeds the gates
            and candidate through <M>{t`\mathbf h_{t-1}`}</M>).
          </Think>
          <Think q="Why is the forget gate a sigmoid and not a tanh?">
            It is a coefficient for "how much to keep", which should be between 0 (drop) and 1 (keep). tanh would allow negative
            values, flipping the sign of the memory.
          </Think>
          <Remember
            items={[
              "A gate is a sigmoid between 0 and 1 that scales a term entry by entry: how much to keep, how much to write.",
              "LSTM: c_t = f ⊙ c_{t−1} + i ⊙ c̃_t and h_t = o ⊙ tanh(c_t). Along the memory path the gradient is only multiplied by f.",
              "GRU: one state, two gates; h_t = z ⊙ h_{t−1} + (1 − z) ⊙ h̃_t. Cheaper, similar accuracy.",
              "Parameters: LSTM 4 × (HD + H² + 2H), GRU 3 ×. A forget-gate bias of about 3 makes the LSTM remember by default.",
            ]}
          />
          <Slides lecture={6} pages="27–35" />
        </>
      ),
    },
    {
      id: "practicalities",
      title: "Bidirectional, stacked, variable lengths",
      summary: "Read in both directions when the whole input is known, stack layers for depth, and pad or pack sequences of different lengths.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            These are the three switches you meet in every real RNN: whether it reads in one direction or both, how many layers it
            has, and how it handles sequences of different lengths. Students found bidirectional and stacked RNNs among the hardest
            parts of the lecture. Exam questions usually ask for the output shapes, or whether a setting is allowed for a task.
          </p>
          <H>Bidirectional RNNs</H>
          <p>
            Some predictions need the future too: "I scream" or "ice cream"? The later sounds decide. When the whole input is known in
            advance (translation, speech, tagging a finished sentence), run <strong>two RNNs in opposite directions</strong> and combine
            their states per step, usually by concatenation:
          </p>
          <MB>{t`\mathbf h_t = [\overrightarrow{\mathbf h}_t;\ \overleftarrow{\mathbf h}_t] \in\mathbb R^{2H}\qquad\text{summary of the past; summary of the future}`}</MB>
          <Callout kind="mistake">
            A bidirectional model can't be used to <strong>predict the next element</strong> (stock prices, language modeling, generating
            text). During training the backward RNN would already have read the answer, and at generation time there is no future to
            read.
          </Callout>
          <H>Stacking layers</H>
          <p>
            Just as an MLP gets more expressive with more layers, so does an RNN. In a <strong>stacked</strong> (deep) RNN, layer 1
            reads the inputs <M>{t`\mathbf x_1,\dots,\mathbf x_T`}</M> and produces states <M>{t`\mathbf h^{(1)}_1,\dots,\mathbf h^{(1)}_T`}</M>;
            layer 2 reads <em>those states</em> as its input sequence and produces its own states; and so on. Each layer has its own
            weights. The top layer's states are what the output head sees.
          </p>
          <p>
            What PyTorch returns follows from this. <code>states</code> holds the <strong>top layer's</strong> state at every step
            (that's what you feed to a head), and <code>h_T</code> holds the <strong>last state of every layer</strong> (that's what
            you would need to continue the sequence later). A bidirectional RNN is similar: <code>states</code> glues the two
            directions together at each step, and <code>h_T</code> has one entry per direction.
          </p>
          <Table
            head={["Call", "states", "h_T"]}
            rows={[
              [<code>RNN(D, H, batch_first=True)</code>, "(N, T, H)", "(1, N, H)"],
              [<code>LSTM(D, H, num_layers=3, batch_first=True)</code>, "(N, T, H), top layer only", "(3, N, H), one per layer (c_T has the same shape)"],
              [<code>RNN(D, H, bidirectional=True, batch_first=True)</code>, "(N, T, 2H), both directions concatenated", "(2, N, H), one per direction"],
            ]}
          />
          <p className="muted">
            Parameter counts: a second stacked layer has input size H, not D. <code>LSTM(4, 16, num_layers=2)</code>: 1408 + 4(16·16 +
            256 + 32) = 1408 + 2176 = 3584. A bidirectional RNN doubles the count: <code>RNN(4, 16, bidirectional=True)</code> has 704.
          </p>
          <H>Sequences of different lengths</H>
          <p>
            A minibatch is one rectangular tensor (N, T, D), but real sequences have different lengths: reviews of 12 and of 300 words.
            The lecture gives three tools, each fixing a problem of the one before.
          </p>
          <p>
            <strong>Zero-padding.</strong> Append zeros to every sequence until it is as long as the longest one in the minibatch,
            with <code>pad_sequence(seqs, batch_first=True)</code>. Now X has shape (N, T_max, D). Two costs: the RNN also runs over all
            those zeros (wasted work), and the <code>h_T</code> it returns for a short sequence is the state <em>after</em> the padding,
            not after its last real element.
          </p>
          <p>
            <strong>Sorting or bucketing.</strong> Padding is wasteful when a 10-step sequence shares a minibatch with a 300-step one.
            Sorting the data by length puts similar lengths together, so little padding is needed. But then every epoch sees the same
            minibatches in the same order, which hurts SGD. <strong>Bucketing</strong> is the compromise: group sequences into buckets
            of similar length and shuffle within each bucket.
          </p>
          <p>
            <strong>Packing.</strong> <code>pack_padded_sequence(X, lengths, batch_first=True, enforce_sorted=False)</code> tells the
            RNN each sequence's true length. The RNN then does no work on the padding, and <code>h_T</code> is each sequence's own last
            real state, which fixes both costs of padding.
          </p>
          <Think q="You zero-pad a minibatch and use h_T of a many-to-one classifier, without packing. What goes wrong for the short sequences?">
            Their h_T is the state after several zero inputs: the RNN kept running on the padding, so the memory of the real input has
            been transformed (and possibly faded) by the extra steps. Pack the sequences, or pick the state at each sequence's true last
            step.
          </Think>
          <Remember
            items={[
              "Bidirectional: two RNNs, states concatenated (2H). Only when the whole input is known; never for predicting the future.",
              "Stacked: each layer reads the states of the layer below. states = the top layer at every step; h_T = the last state of every layer.",
              "Different lengths: pad to a rectangle, sort or bucket to pad less, pack so the RNN skips the padding and h_T is each sequence's real last state.",
            ]}
          />
          <Slides lecture={6} pages="37–41" />
        </>
      ),
    },
    {
      id: "seq2seq",
      title: "Encoder–decoder and attention",
      summary: "Translate one sequence into another of a different length: stop with <eos>, feed predictions back (teacher forcing in training), and attend to all encoder states instead of only the last.",
      body: () => (
        <>
          <H>Why it matters</H>
          <p>
            Many-to-one and many-to-many models produce outputs on the input's own clock: one output at the end, or one per input step.
            Translation doesn't fit either. "I love cats" has 3 words, "J'aime les chats" has 4 tokens, and the order of words can
            change. The encoder–decoder handles inputs and outputs of different lengths, and its last fix, attention, is the idea
            behind today's transformers and large language models.
          </p>
          <H>The setup</H>
          <p>
            Running example: translate "I love cats" (T = 3 words) into "J'aime les chats". An <strong>encoder</strong> RNN reads the
            embedded input words. Its last state <M>{t`\mathbf h_3`}</M>, the <strong>context</strong>, starts a <strong>decoder</strong>{" "}
            RNN, and at each decoder step <M>{t`f_{\text{out}}`}</M> (linear layer + softmax) predicts a word. This first version has
            three weak spots, and the lecture fixes them one by one.
          </p>
          <p>
            <strong>Weak spot 1: the decoder doesn't know when to stop.</strong> The output length isn't known in advance. Fix: add a
            special <strong>end-of-sequence token</strong> ⟨eos⟩ at the end of every training target, so the model learns to predict
            it. At inference, keep generating until ⟨eos⟩ comes out (or a maximum length is reached, in case it never does).
          </p>
          <p>
            <strong>Weak spot 2: the decoder doesn't see its own previous word.</strong> Each word would be predicted without knowing
            which word came just before, so "les" could be followed by "les" again. Fix: feed the previous output word back in as the
            decoder's next input, starting with a <strong>begin-of-sequence token</strong> ⟨bos⟩ at step 1. During training we feed
            the <em>true</em> previous word instead of the model's guess. That is called <strong>teacher forcing</strong> (below).
          </p>
          <p>
            <strong>Weak spot 3: the whole sentence is squeezed into one vector.</strong> The decoder only ever sees{" "}
            <M>{t`\mathbf h_T`}</M>, a single vector of size H, however long the input was. For long sentences the beginning fades
            out of it. Fix: <strong>attention</strong>, which lets every decoder step look back at <em>all</em> the encoder states
            (end of this section).
          </p>
          <H>Teacher forcing</H>
          <p>
            At inference the decoder must feed back its own (possibly wrong) predictions. During training that would make early mistakes
            snowball and slow learning down, so we feed the true previous word instead. The decoder's input is the target sequence
            shifted right by one, with ⟨bos⟩ in front:
          </p>
          <Table
            head={["decoder step", "1", "2", "3", "4", "5"]}
            rows={[
              ["input (teacher forcing)", "⟨bos⟩", "J'", "aime", "les", "chats"],
              ["target", "J'", "aime", "les", "chats", "⟨eos⟩"],
            ]}
          />
          <CodeWalk
            title="Training an encoder–decoder (slide code)"
            code={py`
embed = torch.nn.Embedding(K, D)                   # K words
encoder = torch.nn.RNN(D, H, batch_first=True)
decoder = torch.nn.RNN(D, H, batch_first=True)
head = torch.nn.Linear(H, K)                       # a score per word
_, h_T = encoder(embed(X))                         # X: (N, T) word ids
bos = torch.full((N, 1), bos_id)
Y_in = torch.cat([bos, Y[:, :-1]], dim=1)          # shifted true words
states, _ = decoder(embed(Y_in), h_T)              # h_T: first state
logits = head(states)                              # (N, S, K)
loss = loss_fn(logits.transpose(1, 2), Y)          # Y: (N, S)
loss.backward()
optimizer.step()
`}
            steps={[
              { line: 1, say: <>An <strong>embedding</strong> is a lookup table: word id k → row k, a learned vector of size D. It turns integer ids (N, T) into vectors (N, T, D).</>, vars: [["embed.weight", "(K, D)"]] },
              { line: [2, 4], say: <>Two separate RNNs (different weights) and one output head with K scores, one per word of the vocabulary.</> },
              { line: 5, say: <>Encode the input sentences; keep only the last state, the context.</>, vars: [["embed(X)", "(N, T, D)"], ["h_T", "(1, N, H)"]] },
              { line: [6, 7], say: <>Build the teacher-forcing input: ⟨bos⟩ followed by the targets without their last word. <code>Y[:, :-1]</code> drops the last column; <code>torch.cat(…, dim=1)</code> glues along time.</>, vars: [["Y_in", "(N, S)"]] },
              { line: 8, say: <>The second argument of an RNN call is the <strong>initial state</strong>: the decoder starts from the encoder's context instead of zeros.</>, vars: [["states", "(N, S, H)"]] },
              { line: [9, 10], say: <>K scores per decoder step, then cross-entropy over all N·S predictions, with the class dimension moved to position 1.</>, vars: [["logits", "(N, S, K)"]] },
              { line: [11, 12], say: <>One backward pass gives the gradients of all four modules (embedding, encoder, decoder, head); the error at the output reaches the encoder through h_T.</> },
            ]}
          />
          <CodeWalk
            title="Greedy decoding: generating a translation"
            code={py`
y, h = bos, h_T                         # <bos> and the context, one sentence
for s in range(S_max):                  # weak spot 1: at most S_max words
    state, h = decoder(embed(y), h)     # weak spot 2: y fed back
    y = head(state).argmax(dim=-1)      # greedy: most likely word
    if y == eos_id:                     # weak spot 1: stop at <eos>
        break
`}
            steps={[
              { line: 1, say: <>Start with the ⟨bos⟩ token and the encoder's context as the state.</> },
              { line: 2, say: <>A maximum length, in case ⟨eos⟩ never comes.</> },
              { line: 3, say: <>One decoder step on the previous word; the state <code>h</code> is carried from step to step.</> },
              { line: 4, say: <><strong>Greedy</strong>: take the single most likely word (argmax over the K scores) and feed it back next step. No teacher here: at inference we don't know the true words.</> },
              { line: [5, 6], say: <>Stop as soon as the model predicts ⟨eos⟩.</> },
            ]}
          />
          <H>Attention: a weighted sum per step</H>
          <p>
            We want every decoder step to have access to all encoder states <M>{t`\mathbf h_1,\dots,\mathbf h_T`}</M>, one per input
            word, instead of only the last one. The lecture tries three ways.
          </p>
          <p>
            <strong>Attempt 1: glue them together,</strong> <M>{t`[\mathbf h_1;\dots;\mathbf h_T]\in\mathbb R^{TH}`}</M>. This keeps
            everything, but the vector's length depends on T. The decoder's input weight matrix has a fixed shape, so it can't accept a
            3-word sentence one day and a 30-word sentence the next.
          </p>
          <p>
            <strong>Attempt 2: add them up,</strong> <M>{t`\mathbf h_1 + \dots + \mathbf h_T\in\mathbb R^H`}</M>. Now the size is H
            whatever T is: progress. But every word counts equally, at every decoder step, so the information is diluted. When writing
            "chats", the decoder mostly needs "cats", not "I".
          </p>
          <p>
            <strong>Attempt 3: a weighted sum, with new weights at every decoder step j,</strong>{" "}
            <M>{t`\sum_i a_{j,i}\mathbf h_i`}</M> with <M>{t`a_{j,i}\ge0`}</M> and <M>{t`\sum_i a_{j,i} = 1`}</M>. The size is still H,
            and each decoder step can put most of its weight on the input words it needs right now. That is{" "}
            <strong>attention</strong>.
          </p>
          <p>
            The <strong>attention weights</strong> <M>{t`a_{j,i}`}</M> ("how much does output step j look at input word i") come from
            a small network that gives a score to each pair, followed by a softmax so the weights are positive and sum to 1. They are
            learned with everything else and end up as a <strong>soft alignment</strong> between the two sentences: in the slide's
            example, "J'" puts 0.88 of its attention on "I", "aime" 0.85 on "love", and both "les" and "chats" look mostly at "cats".
          </p>
          <Steps
            title="One attention step by hand: scores (2, 1, 0) for three encoder states"
            steps={[
              { title: "Softmax of the scores", body: <MB>{t`a = \frac{(e^2, e^1, e^0)}{e^2+e^1+e^0} = \frac{(7.389,\ 2.718,\ 1)}{11.107} = (0.665,\ 0.245,\ 0.090)`}</MB> },
              { title: "Weighted sum of the states", body: <><p>With <M>{t`\mathbf h_1 = (1,0),\ \mathbf h_2 = (0,1),\ \mathbf h_3 = (1,1)`}</M>:</p><MB>{t`0.665\,(1,0) + 0.245\,(0,1) + 0.090\,(1,1) = (0.755,\ 0.335)`}</MB></> },
              { title: "Read it", body: <p>The context for this step is mostly <M>{t`\mathbf h_1`}</M>. Its size is H whatever T is, and the weights change at every decoder step.</p> },
            ]}
          />
          <Callout kind="intuition">
            Attention = <strong>dynamic, learned shortcuts</strong>. Each decoder step wires its own connections to the encoder states,
            with strengths set by the data. Bonus: every encoder state now has a short gradient path to the loss. Transformers are built
            entirely on this idea.
          </Callout>
          <Think q="During training with teacher forcing the model translates well, but at inference one early wrong word ruins the rest. Why the difference?">
            In training the decoder always saw the true previous word. At inference it sees its own predictions, and it never practised
            recovering from its own mistakes, so an early error puts it in situations it never saw (exposure bias).
          </Think>
          <Think q="Why is an <eos> token needed, but not for many-to-many tasks like stock prediction?">
            In many-to-many, there is one output per input step, so the length is known. In seq2seq the output length S is unknown in
            advance, so the model itself must signal the end.
          </Think>
          <FromLab to="labs/rnn-code" label="RNNs in PyTorch, from the labs">
            Assignment 7 trains an encoder–decoder on a copy task and a GRU with teacher forcing on sine waves, then lets it continue a
            wave by feeding its own predictions back.
          </FromLab>
          <Remember
            items={[
              "The encoder reads the input; its last state (the context) starts the decoder, which generates the output word by word.",
              "⟨eos⟩ tells the decoder when to stop; ⟨bos⟩ starts it; each step is fed the previous word.",
              "Teacher forcing: in training feed the true previous word. At inference the model must use its own (exposure bias).",
              "Attention: each decoder step reads its own weighted average of all encoder states (softmax weights that sum to 1).",
            ]}
          />
          <Slides lecture={6} pages="44–56" />
        </>
      ),
    },
  ],
};
