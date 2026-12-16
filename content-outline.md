# COMP 432 content outline (extracted from the slides)

Source: `/Users/jammie/Documents/comp432/docs/`. Page numbers are PDF pages.
Note: `handout.pdf` is **Lecture 4: From Linear Models to Neural Networks**.
Midterm (L3 p2): Mon 2 Nov, 17:45, H-435, lectures 1–5 + labs, closed book, 2 h —
"read, understand, and reason about code", "reason about concepts (with and without math)".

Notation (L1 p3): x scalar, **x** vector, **X** matrix, N examples, D features, K outputs, P parameters, θ parameters, y label, ŷ prediction.

## Lecture 1 — Introduction
- AI ⊃ ML ⊃ DL; traditional programming vs ML (p4–6)
- Inputs x ∈ R^D; regression (real outputs) vs classification (category) (p7, p13)
- Ice cream: (10,0),(20,20),(30,40); ŷ = wx+b, θ=(b,w); (10,1) fits one point, (−20,2) fits all (p8)
- Training / testing / inference (p9–12)
- Four components: dataset, model, objective, optimizer (p15)
- Dataset D, feature matrix X ∈ R^{N×D}; iris X ∈ R^{150×4} (p17–18)
- Train/test split (p19); supervised (X, Y ∈ R^{N×K}), unsupervised, RL (p20–22)
- Parameter space (p24–25)
- MSE table: ŷ=x+10 → 166.7, ŷ=2x−20 → 0 (p27); MSE = 1/N Σ (y_n − ŷ_n)^2 (p28)
- Objective = loss = cost = criterion; smaller is better (p29)
- Accuracy = 1/N Σ 1[ŷ_n = y_n]; worked 3-example table, Acc = 2/3 (p30–31)
- Accuracy is hard; Model 1 vs Model 2 (p32)
- CCE = −1/N Σ_n Σ_k y_{n,k} ln p_{n,k}; Model 1 ≈ 0.71, Model 2 ≈ 0.34 (p33–34)
- θ* = argmin J; brute force / guessing / iterative (p36–37)
- Naive probe-and-step loop: w=1,b=0 MSE 77.33 → probe ±0.05 → 3^P−1 evaluations (p38–41)

## Lecture 2 — Optimization
- CCE term by term: y=(0,1,0), p=(0.3,0.5,0.2), −ln p=(1.20,0.69,1.61), contribution 0.69 (p4)
- Capacity, P as proxy; linear/quadratic/degree-11 fits; under/overfitting; epochs; dataset size; Occam's razor (p8–13)
- θ* = argmin J; local minima, saddles, plateaus (p15)
- Derivative limit, critical points (p16); partial derivatives, gradient ∈ R^P (p17)
- Analytical vs numerical (p18)
- Taylor: J(θ+εd) ≈ J(θ) + ε‖∇J‖cos α; steepest ascent/descent (p20)
- GD: θ_{t+1} = θ_t − η∇J(θ_t); algorithm; init sensitivity; learning rate too small/right/large (p21–23)
- Linear least squares: ∂J/∂w = 2/N Σ (ŷ−y)x, ∂J/∂b = 2/N Σ (ŷ−y); training code w,b=0.5,1.0, lr 0.025 (p25–27)
- Autodiff, PyTorch nn.Linear / MSELoss / SGD loop (p28–29)
- Quadratic model J = ½ θᵀ diag(h1,h2) θ; narrow valleys zigzag (p31–32)
- Momentum v_{t+1} = ρ v_t − η∇J, θ_{t+1} = θ_t + v_{t+1}; ball physics (p33–36)
- Cost per step; per-sample losses J_D = 1/N Σ J_n (p37–38)
- SGD with minibatch B: g_B = 1/B Σ_{n∈B} ∇J_n (unbiased); epochs & shuffling; batch size trade-off (p39–41)
- Noise floor; LR scheduling η_t = η_0 γ^t (p42–43)
- Adaptive: s_{t+1} = β2 s_t + (1−β2) g⊙g; θ −= η/(ε+√s) ⊙ g (p46)
- Adam: v, s moving averages, update with v; defaults η=1e−3, β1=.9, β2=.999, ε=1e−8; no bias correction here (p47)
- Hyperparameters (η, B, epochs, θ0, ρ, γ, β1, β2, ε); validation set 60–70/10–20/20; early stopping; search strategies (p50–54)

## Lecture 3 — Linear models
- Iris running example; mini dataset x=(1,3,5), y=(0.2,1.1,1.7); X with sepal length (p7–10)
- ŷ = θᵀx̃, x̃ = (x,1), θ = (w,b); affine vs linear; linear in θ (p11–12)
- Dot product = ‖a‖‖b‖cos; examples 5, 0, −5 (p13); hyperplanes (p14)
- One step: θ=(0.3,0.1) → ŷ=(0.4,1.0,1.6), r=(0.2,−0.1,−0.1), J=0.02; ∇J = 2/N X̃ᵀr = (−0.4, 0); η=0.05 → θ1=(0.32,0.1), J≈0.017 (p16–18)
- Loss is quadratic; closed form θ* = (X̃ᵀX̃)⁻¹X̃ᵀy = (0.375, −0.125), J=0.005 (p19–20)
- Hessian H = 2/N X̃ᵀX̃; convexity (chord/tangent); PSD; condition number κ (p21–24)
- Logistic regression: σ(z) = 1/(1+e^{−z}), σ' = σ(1−σ); BCE; worked x̃=(4,1.3,1), θ=(1,1,−5), z=0.3, ŷ≈0.57, J≈0.85 (p27–29)
- Decision boundary θᵀx̃ = 0 (p30)
- ∂J_n/∂ŷ = (ŷ−y)/(ŷ(1−ŷ)) ≈ 2.35; ∇J_n = (ŷ−y)x̃ ≈ (2.30,0.75,0.57); ∇J = 1/N X̃ᵀ(ŷ−y) (p32–33)
- Error × input structure (p34); no closed form, Hessian 1/N X̃ᵀSX̃ PSD (p35); NumPy code (p36)
- Multiclass: W̃ = [[1,0,−3],[0,1,−1],[−1,0,2]], z=(1,0.3,−2), softmax ≈ (0.65,0.32,0.03), J ≈ 1.14 (p39–43)
- Decision boundaries argmax (p44); Ŷ = softmax(X̃W̃ᵀ), ∇_W̃ J = 1/N (Ŷ−Y)ᵀX̃; code (p46–47); MNIST (p49); summary table (p52–53)

## Lecture 4 (handout.pdf) — From linear models to neural networks
- Taylor with Hessian recap (p3)
- Feature transforms φ(x) = (x1², x2²), sin(2πx); polynomials (Taylor) and Fourier (p9–12)
- Linear basis function models table; still convex (p13)
- Polynomial features φ̃(x) = (x,…,x^M,1); design matrix Φ̃; θ* = (Φ̃ᵀΦ̃)⁻¹Φ̃ᵀy (p15–16)
- M = 1/3/9, overfitting, huge weights (p17–18)
- L2: J̃ = J + λ/2‖θ‖²; ∇J̃ = ∇J + λθ; θ* = (Φ̃ᵀΦ̃ + Nλ/2 I)⁻¹Φ̃ᵀy; λ effect (p19–20)
- NN: ŷ = wᵀφ_ν(x) + b; neuron; layer z = Wx + b, W ∈ R^{H×D}; MLP ŷ = W2 f(W1x+b1)+b2 (p23–27)
- Computational graph (p28); identity activation collapses (p29); sigmoid/tanh/ReLU + derivatives (p30)
- Non-convex counterexample θ=(1,0,1,0), θ'=(0,1,0,1), midpoint J=1/4 (p33–34)
- Universal approximation; sigmoid switches & pulses, h1=σ(500x), h2=σ(500x−100), ŷ=0.55h1−0.55h2 (p36–41)
- Deep nets, compositionality (p43–44)
- Scalar chain rule; backprop example (x,y,w1,w2)=(2,4,1,3): h1=2,h2=6,J=4; 4, 8, 12, 24 (p47–48)
- Vector chain rule, Jacobians, VJPs: ⊙f'(z), Wᵀ, (∇zJ)xᵀ, bias (p49–50)
- Try at home MLP: W1=[[1,1],[1,−1]], b1=(1,0), W2=(1,2), b2=−4, y=1, x=(1,2) (p51)
- Param count (D+1)H + (H+1)K; summary table (p55)

## Lecture 5 (handout5.pdf) — Deep networks in practice, and CNNs
- Deep scalar chain: each layer multiplies the gradient by w_k σ'(z_k); slide setup x = ½, biases −w/2 → σ' = ¼ (p8–9)
- Vanishing (factor ¼): ratios 0.25, 0.004, 4e−6, 4e−12 for L = 2, 5, 10, 20; exploding (factor 2): 2, 16, 512, 5e5 (p10)
- Real 20-layer net: sigmoid gradient shrinks per layer, ReLU level (p11–12); cliffs and plateaus (p13)
- Gradient clipping g ← g·min(1, C/‖g‖); C = 2.5, g = (3, 4) → (1.5, 2) (p14)
- Saturating vs non-saturating activations, leaky ReLU α ≈ 0.01–0.1 (p16–17)
- Shortcuts: sum node copies gradient; factor 1 + wσ'; ResNet, skip-to-output, DenseNet (p18–19)
- Feature scales and GD; standardization with training-set μ, σ (p22–24)
- Batch norm per unit over the batch, γ, β, running averages (PyTorch momentum = 1 − ρ); worked Z matrix (p25–29)
- Layer norm per sample; same at train and test; transformers/RNNs vs CNNs (p30)
- Regularization: augmentation, label smoothing (ε = 0.15 → 0.05/0.90/0.05), ensembles, dropout m⊙h/(1−p), train vs inference table (p32–38)
- CNNs: MLP on images too many weights (75M); local connections, weight sharing (p40–41)
- 1-D conv example x = (3,5,2,−1,0,4,−2,−3), kernel (−1,0,1), P = 1 → (5,−1,−6,−2,5,−2,−7,2); stride 2 → (5,−6,5,−7); D_out = ⌊(D+2P−F)/s⌋+1 (p42–45)
- Max pooling (3,5,0,4,0); channels; Conv1d shapes (p44, 46)
- Blocks Conv→BN→ReLU→MaxPool; residual block h' = ReLU(h + f(h)); ResNet-18 = 18 weight layers (p47–48)
- Head: Flatten → Linear → softmax; parameter counts F·C_in·C_out + C_out, 2-D F1·F2·C_in·C_out + C_out (p49–51)
- Hierarchical features; transfer learning (feature extraction vs fine-tuning, PyTorch code); multitask learning, negative transfer (p53–56)
- Summary table (p57)

## Lecture 6 (handout-2.pdf) — Recurrent neural networks
- p7–15: sequences; inductive bias (MLP/CNN/RNN); why not a CNN (receptive field); recurrence h_t = f(x_t, h_{t−1}; θ), unfolding, weight sharing; vanilla RNN tanh(W_in x + W_hh h + b), shapes; PyTorch loop = nn.RNN (two biases)
- p16–23: many-to-one (head on h_T), many-to-many (J = mean of J_t, language modeling), seq2seq (encoder/decoder); CrossEntropyLoss wants (N, K, T)
- p25–28: BPTT (sum over steps), ∇h_{t−1} = W_hhᵀ diag(1 − h²) ∇h_t, vanishing; shortcuts; learned shortcuts → gates
- p30–35: gated update f ⊙ h + i ⊙ candidate; LSTM equations (c_t, h_t, 4 maps stacked i, f, c, o; chunk); GRU (update/reset, i = 1 − z)
- p37–41: bidirectional, stacked (h_T: layers × N × H), padding, sorting/bucketing, packing
- p44–55: encoder–decoder weak spots: ⟨eos⟩, feeding predictions back (⟨bos⟩, teacher forcing), bottleneck → attention (concat / sum / weighted sum), soft alignment table; training and greedy decoding code
- Midterm questions shown on p3–6: parameter count (139), steepest-descent arrow, zero gradients from dead ReLUs, λ = 1000 polynomial fit

## Lecture 7 (handout-2diff.pdf) — Support vector machines
- p2–3: midterm statistics (median 26.4/90; figure 49%, code 33%, math 30% of points earned); advice: redo hand computations, predict code output, go to labs
- p5: BPTT is ordinary backprop
- p7–19: tabular data; maximum margin; support vectors; ±1 labels, separate b; z = w⊤x + b; no sigmoid
- p20–28: w ⟂ boundary; norms; signed distance r = z/‖w‖ (derivation); margin = min y_n r_n (two failed attempts)
- p30–38: max-min objective; why not GD; scale invariance; scale min y z = 1 → margin 1/‖w‖; monotone transforms; min ½‖w‖² s.t. y_n z ≥ 1; 1-D example (w = 1/3, b = −5/3); QP standard form
- p40–45: Lagrange recipe and example; inequality constraints as min-max; KKT four conditions; KKT example (c = ±2)
- p47–49: SVM Lagrangian; w = Σ a_n y_n x_n; Σ a_n y_n = 0; b = y_n − w⊤x_n; iris a ≈ 1.18
- p52–63: soft margin, slack, C (15/24/94 support vectors), hinge loss; logistic loss with ±1 labels; comparison table
- p67–68: exam practice: w = (0.8, −0.4), b = −0.2; slack figure question

## Lecture 8 (handout-2svm.pdf) — Non-linear SVMs and kernels
- p3: KKT as a game
- p6–14: ellipses not separable; basis functions; learn φ (NN, non-convex) vs fix φ (SVM, convex); Cover's theorem; 1-D and ellipse lifting; QP cost O(M³)
- p16–22: strong duality; inner minimum (w*(a), Σ a y = 0); substitution → dual; support vectors; primal vs dual table
- p24–32: kernel trick; (x⊤x′ + 1)² = six features (proof, numeric check = 1); Gram matrix (PSD); NumPy code; memory; vectorized dual and CVXOPT P, q, G, h, A, b
- p34–41: z(x) = Σ a_n y_n k(x_n, x) + b over support vectors; b; soft-margin dual 0 ≤ a_n ≤ C; three kinds of points
- p43–53: Mercer; constructing kernels; linear, polynomial (M = C(D+d, d)), Gaussian (γ: 72.5/98.5/100% train, 68/100/88% val); SVC attributes; one-vs-rest, one-vs-one; NN vs SVM
- p57–60: exam practice: γ panels, M = 10, tune γ on validation, Lagrange θ* = (5, 1), |a| = 6

## Lecture 9 (handout-2-o.pdf) — Decision trees, random forests, boosting
- p3: kernel trick recap (1-D, (xx′ + 1)² = 49 both ways)
- p5–12: three families linear/non-linear; trees win on tabular data; a tree as nested if-else (hiring by GPA/TOEFL); axis-aligned cuboid regions (iris 144/150); tree vs linear model (slanted line vs box); three training questions
- p14–17: pure/impure; Gini 1 − Σ p_k² = P(y ≠ y′) (3/4, 1/4 → 0.375); weighted split score (twelve points: 0.5, 0, 0.25)
- p19–27: threshold recipe (sort, drop the max, score 0.40/0.27/0.47, halfway 3.25); feature choice; stopping; regularization (depth 14: 94/64%, depth 5: 87/69%); the full hiring tree by hand; scikit-learn export_text
- p29–34: regression trees (MSE impurity, mean leaf); drug dosage sweep (1525, 1292, …), 12.5 then 32.5; depth 2 vs 4; CART
- p36–44: fragile trees; random forest (bootstrap, √D random features, vote); bagging; forest code (votes [65, 35]); digits: agreement 60% vs 71%, 2.8% vs 5.7%; tree vs forest; no normalization
- p46–64: bagging vs boosting; AdaBoost (ε, α = ln((1−ε)/ε), weight update, sign of say-weighted vote); stumps; digits by depth (15.1%, ≈2%, 17.4%); worked example on four points (ln 3, ln 5, ln 4)
- p68–71: exam practice: Split 2, I = 0.32; regression tree changes for all x ≤ 4; vote of [tree_1, tree_1, tree_2] = 60%; AdaBoost new error 0.5

## Lecture 10 (handout-5.pdf) — Unsupervised learning: K-means, density estimation, Gaussians
- p5–13: supervised vs unsupervised; three flavours; distances (5, 25, 7, ≈4.50); K-means steps; iris run J 354.5 → 52.1 → 31.5 → 31.4, 144/150
- p14–22: variables r (one-hot) and μ; objective J (toy J = 50); K^N (3^150 ≈ 3.7·10^71), discrete r; coordinate descent; nearest centroid (flower 117: 3.38/1.37/0.26); cluster mean; EM; by hand 50, 14, 9, 4; KMeans in scikit-learn
- p23–28: initialization (random, K-means++, n_init; J 533 vs 4853); elbow (26391, 3414, 1432, 533, 500); pros/cons; ring fails (116/200); DBSCAN, hierarchical, fuzzy
- p29–42: density p(x); random variables; PDF (0.68, peak 4.4); expectation/variance (die 3.5, 35/12); Bayes rule (iris 0/36/64%, priors 0.3/0.6/0.1 → versicolor); curse of dimensionality (1, 70, 934, 9891 empty); MLE; i.i.d. product
- p43–49: 1-D Gaussian; central limit theorem (dice); 2-D dice; multivariate Gaussian; covariance; Σ shapes (eigenvectors, √eigenvalues)
- p50–56: NLL; μ̂ = sample mean (setosa 1.46); σ̂² with 1/N (0.030, 0.17); by hand 1, 2, 6 → 3, 14/3; np.var vs torch.var (4.67 vs 7.0)
- p57–63: bias; sample mean unbiased; E[σ̂²_MLE] = (N−1)/N σ²; Bessel; estimator variance (0.20 vs 0.02); MSE = bias² + variance
- p66–69: exam practice: lazy estimator (E: unbiased, 4); Gaussian fit to 0, 3, 4, 6, 12 (μ 5, σ 4); log-likelihood −4605.2; exponential λ = 1/3

## Lecture 11 (handout-9.pdf) — Mixtures, Bayesian estimation, Parzen windows
- p3–12: one Gaussian isn't enough; GMM density, π_k constraints (0.62/0.38); parameter count (5 for D = 1, K = 2); LL with a sum inside the log; not convex (722, 1517, 722)
- p13–24: soft assignments; three coordinate problems; responsibilities (0.0997/0.0605 → 0.62/0.38); mean gradient; soft counts; covariance and π updates; EM (−826, −606, −602, −566)
- p25–32: K-means as the σ² → 0 limit; crossing groups; scikit-learn (means 1, 6; 0.67, 1; 0.6, 0.4; x = 3 → 0.89/0.11); classification (0/23/77%); sampling; singularity
- p33–41: prior, posterior (N(2.25, 1)), prediction N(2.25, 5) vs N(3, 4); MAP = J − ln p(θ); λ = 1/σ₀²
- p42–49: window estimate 2/9; kernels; h = 1.6/0.45/0.06; held-out peak h ≈ 0.36; parametric vs non-parametric
- p50–56: summary; no free lunch; the final (18 Dec, 19:00–21:00)
- p57–60: exam practice: copied data (A), KDE fourth sample (C), ll + np.log(prior) (D), uniform prior → μ = 4 (B)

## Labs 6–8 tutorials (comp432/Labs)
- Hyperparameter search: train/validate/test loop; manual sweep (U-shaped, log scale); 4 × 4 grid (best lr 0.1, H 512, 3.5%); random search (log-uniform, 16 trials, 3.2%, test 3.8%); parallel coordinates; GridSearchCV / RandomizedSearchCV / PredefinedSplit; 5-fold cross_val_score
- Vanishing gradients: running products of random factors and matrices; DeepMLP gradient norms (sigmoid ~10⁷ gap, ReLU, batch norm flat, skips); RNN input-gradient norms, GRU/LSTM, forget bias 3
- GPUs: device selection, warm-up, synchronize, N·W² work, when the CPU wins
- Linear SVMs: CVXOPT P, q, G, h; hard margin infeasible on overlapping classes; SVC with C = 10/1/0.01; LinearSVM on the hinge loss with Adam (18.59 vs 18.49)

## Midterm format (handout5.pdf p61–68)
- Mon 2 Nov, H-435, 17:45–19:45; HB pencil, eraser, photo ID; no smart devices
- 31 questions, 90 points + 2 bonus (4 points) on extra lectures; lectures 1–5 and labs 1–5
- Five options, exactly one correct; text, figure or code; no proofs, no code writing
- Closed book, no calculator; formula sheet: Lecture 3's summary table, GD, SGD, momentum
- Wrong answer −¼ of the points, blank 0; only the scantron is graded
- Three example questions (logistic GD directions; arrow augmentation; CCE summed over 100 examples = 230.26)

## Labs and assignments (comp432/Labs, comp432/assignment1–5)
- A1: Python references, filter/list comprehension, pickle, lambda closure for central differences; NumPy views vs copies (strides), vectorization, linear-system residual check, paired shuffle
- A2: matplotlib; sigmoid and leaky ReLU; finite-difference accuracy for ε = 1, 1e−5, 1e−15; normal pdf
- A3: meshgrid evaluation, Rosenbrock gradient and GD; linear regression by GD (with gradient tolerance) and direct solve; logistic gradient X̃ᵀ(ŷ − y)/N; scikit-learn LinearRegression(fit_intercept=False), LogisticRegression(C=np.inf)
- Tutorials (lab 3): linear/logistic/multiclass regression in NumPy, BCE/CCE, polar-coordinate feature transform, stable softmax (subtract row max), shift invariance, sklearn C = 1/(λN)
- A4: MNIST; MinMaxScaler fit on train; LogisticRegression(C=0.01) weights as digit templates; MLPClassifier hidden_layer_sizes=(), (32,), (128, 64) with tanh; coefs_ transposed; PyTorch Sequential, CrossEntropyLoss on logits, SGD momentum, test error via argmax
- Tutorials (lab 4): PyTorch tensors, autograd example x.grad = (4/3, 2, 8/3), nn.Module, DataLoader, BCEWithLogitsLoss, train/eval, no_grad, state_dict; MLP backprop in NumPy for batches; polynomial fitting (orders, more data, ridge, GD as implicit early stopping)
- A5: 1-D CNN pattern detector (Conv1d, MaxPool1d over full width, BCEWithLogitsLoss, weight_decay); 5 kernels get stuck, 7 work; MNIST CNN with 31,530 parameters
- Tutorials (lab 5): conv2d as loops, (N, C, H, W), Conv2d weight (C_out, C_in, F, F), edge kernels, max pooling; debugging strategy and five bugs (device, flatten, zero_grad, no_grad memory, drop_last with batch norm)
