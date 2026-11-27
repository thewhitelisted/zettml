## 1. Deep learning foundations

**Optimization**

- Backpropagation, reverse-mode autodiff: [Colah: Calculus on Computational Graphs](https://colah.github.io/posts/2015-08-Backprop/) [read]; [CS231n: Backpropagation, Intuitions](https://cs231n.github.io/optimization-2/) [read]
- SGD, momentum, Adam: [Ruder: An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/) [read]
- Weight decay vs. L2 regularization, AdamW: [Loshchilov & Hutter, Decoupled Weight Decay Regularization](https://arxiv.org/abs/1711.05101) [paper]
- Exploding gradients, gradient norm clipping: [Pascanu, Mikolov & Bengio, On the difficulty of training Recurrent Neural Networks](https://arxiv.org/abs/1211.5063) [paper]
- Learning-rate annealing: [CS231n: Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/) [read]
- Cosine schedules: [Loshchilov & Hutter, SGDR](https://arxiv.org/abs/1608.03983) [paper]

**Probability and information theory**

- Logits, softmax, cross-entropy loss: [CS231n: Linear Classification](https://cs231n.github.io/linear-classify/) [read]
- Entropy, cross-entropy, KL divergence: [Colah: Visual Information Theory](https://colah.github.io/posts/2015-09-Visual-Information/) [read]
- Temperature: $\text{softmax}(z/T)$; $T>1$ flattens, $T<1$ sharpens, $T\to 0$ approaches argmax.

**Building blocks**

- Neurons, layers, ReLU and other activations: [CS231n: Neural Networks Part 1](https://cs231n.github.io/neural-networks-1/) [read]
- GELU: [Hendrycks & Gimpel, Gaussian Error Linear Units](https://arxiv.org/abs/1606.08415) [paper]
- Residual connections: [He et al., Deep Residual Learning](https://arxiv.org/abs/1512.03385) [paper]
- Layer normalization vs. batch normalization: [Ba, Kiros & Hinton, Layer Normalization](https://arxiv.org/abs/1607.06450) [paper]
- Input normalization, weight initialization: [CS231n: Neural Networks Part 2](https://cs231n.github.io/neural-networks-2/) [read]
- Orthogonal initialization: [Saxe, McClelland & Ganguli, Exact solutions to the nonlinear dynamics of learning in deep linear networks](https://arxiv.org/abs/1312.6120) [paper]

## 2. Graph neural networks

- Graphs as data, message passing, permutation invariance, pooling, global context, node-level prediction: [Distill: A Gentle Introduction to Graph Neural Networks](https://distill.pub/2021/gnn-intro/) [read]
- Graph convolutions: [Distill: Understanding Convolutions on Graphs](https://distill.pub/2021/understanding-gnns/) [read]
- Message Passing Neural Networks: [Gilmer et al., Neural Message Passing for Quantum Chemistry](https://proceedings.mlr.press/v70/gilmer17a.html) [paper]
- Multiple node and edge types (relational / heterogeneous GNNs): [Schlichtkrull et al., Modeling Relational Data with Graph Convolutional Networks](https://arxiv.org/abs/1703.06103) [paper]
- Over-smoothing: [Rusch, Bronstein & Mishra, A Survey on Oversmoothing in GNNs](https://arxiv.org/abs/2303.10993) [paper]
- Feature-wise conditioning (FiLM): [Distill: Feature-wise Transformations](https://distill.pub/2018/feature-wise-transformations/) [read]
- Invalid action masking: [Huang & Ontañón, A Closer Look at Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/abs/2006.14171) [paper]
- Auxiliary prediction targets: [Wu, Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565) [paper]
- Graph attention: [Veličković et al., Graph Attention Networks](https://arxiv.org/abs/1710.10903) [paper]
- Self-attention and transformers: [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) [read]
- Recurrent networks, LSTM, GRU: [Colah: Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/) [read]
- Hybrid GNN and tabular fusion: a pooled graph embedding concatenated with hand-crafted features before a shared MLP.

## 3. Reinforcement learning core

- MDPs, return, discounting, $V$, $Q$, advantage, Bellman equations: [Spinning Up Part 1: Key Concepts in RL](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html) [read]
- POMDPs and belief states: [POMDPs for Dummies: Background on POMDPs](https://www.pomdp.org/tutorial/pomdp-background.html) [read]
- Monte Carlo vs. temporal-difference learning: [Lil'Log: A (Long) Peek into Reinforcement Learning](https://lilianweng.github.io/posts/2018-02-19-rl-overview/) [read]
- n-step returns, $\lambda$-return, TD($\lambda$): [Edinburgh RL: Eligibility Traces](https://www.inf.ed.ac.uk/teaching/courses/rl/slides18/RL_L11_EligibilityTraces.pdf) [slides]
- Generalized advantage estimation, bias–variance in advantage estimates: [Schulman et al., GAE](https://arxiv.org/abs/1506.02438) [paper]
- Policy gradient theorem, REINFORCE, log-derivative trick, baselines: [Spinning Up Part 3: Intro to Policy Optimization](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html) [read]
- Actor-critic family: [Lil'Log: Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/) [read]
- Asymmetric (privileged) critic: [Pinto et al., Asymmetric Actor Critic](https://arxiv.org/abs/1710.06542) [paper]
- Credit assignment: the problem of attributing a delayed, sparse reward to the earlier decisions that caused it.

## 4. Proximal Policy Optimization

- Importance ratio, trust-region intuition, clipping, KL early stopping: [Spinning Up: Proximal Policy Optimization](https://spinningup.openai.com/en/latest/algorithms/ppo.html) [read]
- Clipped surrogate objective, value loss, entropy bonus: [Hugging Face Deep RL Course, Unit 8](https://huggingface.co/learn/deep-rl-course/unit8/introduction) [read]
- Original algorithm: [Schulman et al., Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) [paper]
- Which design choices matter (advantage normalization, value clipping, entropy, etc.): [Andrychowicz et al., What Matters in On-Policy RL](https://arxiv.org/abs/2006.05990) [paper]
- Explained variance: $1 - \mathrm{Var}(R - V)/\mathrm{Var}(R)$; the share of return variance the critic accounts for.
- Approximate KL: the average divergence between the old and new policy over a batch; a measure of update size.
- Clip fraction: the share of samples whose ratio fell outside $[1-\varepsilon, 1+\varepsilon]$.
- Behavior cloning, distribution shift, DAgger: [Berkeley CS285: Supervised Learning of Behaviors](https://rail.eecs.berkeley.edu/deeprlcourse/static/slides/lec-2.pdf) [slides]
- Expert Iteration: [Anthony, Tian & Barber, Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439) [paper]
- Curriculum learning: [Lil'Log: Curriculum for Reinforcement Learning](https://lilianweng.github.io/posts/2020-01-29-curriculum-rl/) [read]
- Off-policy correction, IMPALA, V-trace: [Espeholt et al., IMPALA](https://arxiv.org/abs/1802.01561) [paper]
- Non-stationarity: in self-play the opponent is a moving copy of the learner, so the data distribution shifts as training proceeds.
- Catastrophic forgetting: losing competence against strategies no longer seen in training data.

## 5. Multi-agent RL, imperfect information, game theory

- Best response, Nash equilibrium, general-sum games: [UW–Madison CS639: General-Sum Games](https://pages.cs.wisc.edu/~kandasamy/courses/26spring-cs639/lectures/1_general_sum_games.pdf) [slides]
- Non-transitivity, cyclic metagames, why populations are needed: [Czarnecki et al., Real World Games Look Like Spinning Tops](https://arxiv.org/abs/2004.09468) [paper]
- League training, exploiter agents: [DeepMind: AlphaStar](https://deepmind.google/discover/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning/) [read]
- Fictitious play and fictitious self-play: [Heinrich, Lanctot & Silver, Fictitious Self-Play in Extensive-Form Games](https://proceedings.mlr.press/v37/heinrich15.html) [paper]
- Prioritized fictitious self-play: opponents are sampled with probability $\propto f(P(\text{lose to } j))$, e.g. $f(x)=x^2$, so training focuses on opponents that still win.
- Determinization, strategy fusion, non-locality, information sets: [Cowling, Powley & Whitehouse, Information Set MCTS](https://eprints.whiterose.ac.uk/75048/1/CowlingPowleyWhitehouse2012.pdf) [paper], Section III-B
- Bayesian belief update: $b'(s') \propto P(o \mid s') \sum_s P(s' \mid s, a), b(s)$; belief uncertainty $H(b) = -\sum_s b(s)\log b(s)$.
- Kingmaking: a player who cannot win decides which other player does.
- Leader-bashing: trailing players act against the current leader.
- Value-delta evaluation of trades: a trade is judged by the change in win probability it causes, $V_{\text{after}} - V_{\text{before}}$, for each seat.

## 6. Game-tree search

- Minimax, expectimax, expectiminimax, chance nodes: [CMU 15-281: Adversarial Search notes](https://www.cs.cmu.edu/~07280/notes/07280_S26_Notes_Adversarial_Search.pdf) [read]
- MaxN for multi-player games: [Sturtevant: Multi-Player Games](https://www.cs.du.edu/~sturtevant/w13-games/Lecture8.pdf) [slides]
- Best-first and beam search: [UMBC: Informed Search](https://courses.cs.umbc.edu/471/spring21/02/notes/05_search2/05a.pdf) [slides]
- Exploration vs. exploitation, UCB1: [Lil'Log: The Multi-Armed Bandit Problem and Its Solutions](https://lilianweng.github.io/posts/2018-01-23-multi-armed-bandit/) [read]
- PUCT, AlphaZero-style MCTS: [Silver et al., AlphaZero](https://arxiv.org/abs/1712.01815) [paper]
- Simple regret, Sequential Halving: [Karnin, Koren & Somekh, Almost Optimal Exploration in Multi-Armed Bandits](https://proceedings.mlr.press/v28/karnin13.html) [paper]
- Common random numbers: [TU/e: Variance Reduction](https://iadan.win.tue.nl/2S540/lecture7.pdf) [slides], slides 3–8
- Gumbel-based policy improvement: [ICLR 2022 poster page](https://iclr.cc/virtual/2022/poster/6418); [authors' slides](https://www.iclr.cc/media/iclr-2022/Slides/6418.pdf) [slides]
- Tree search with chance outcomes and afterstates: [Antonoglou et al., Stochastic MuZero](https://iclr.cc/virtual/2022/poster/6832) [paper]
- Playout-cap randomization: [Wu, Accelerating Self-Play Learning in Go](https://arxiv.org/abs/1902.10565) [paper]

## 7. Evaluation, calibration, statistics

- Proper scoring rules, Brier score, log score: [Lindgren: Proper scoring rules for prediction assessment](https://webhomes.maths.ed.ac.uk/~flindgre/scores/PredictionScores.pdf) [read]
- Reliability diagrams, expected calibration error, temperature scaling: [Guo et al., On Calibration of Modern Neural Networks](https://proceedings.mlr.press/v70/guo17a.html) [paper]
- Bradley–Terry: $P(i \succ j) = \sigma(\theta_i - \theta_j)$; Elo is the same model with $\theta = r \ln 10 / 400$.
- Plackett–Luce: $P(\pi) = \prod_{k=1}^{n} \gamma_{\pi(k)} / \sum_{m=k}^{n} \gamma_{\pi(m)}$, with $\gamma_i = e^{\theta_i}$.
- Clustered data, cluster-robust standard errors: [Cameron & Miller, A Practitioner's Guide to Cluster-Robust Inference](https://escholarship.org/content/qt1jq5d0pq/qt1jq5d0pq.pdf) [paper], Sections I–II
- Design effect: $\text{DEFF} = 1 + (m-1)\rho$; effective sample size $n / \text{DEFF}$.
- Sequential probability ratio test: [Encyclopedia of Mathematics: Sequential probability ratio test](https://encyclopediaofmath.org/wiki/Sequential_probability_ratio_test) [read]
- Optional stopping and inflated Type I error: [Evan Miller: How Not To Run an A/B Test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html) [read]
- Pre-registration: [Center for Open Science: Preregistration](https://www.cos.io/initiatives/prereg) [read]

## 8. Systems concepts

- Floating-point representation and rounding error: [Goldberg, What Every Computer Scientist Should Know About Floating-Point Arithmetic](https://docs.oracle.com/cd/E19957-01/816-2464/ncg_goldberg.html) [paper]
- Floating-point determinism across compilers, SIMD and hardware: [Gaffer on Games: Floating Point Determinism](https://gafferongames.com/post/floating_point_determinism/) [read]
- Fixed-order reductions: summing in one fixed order every time, so non-associativity cannot change the result between runs.
- Splittable pseudo-random number generators: [JAX PRNG Design](https://docs.jax.dev/en/latest/jep/263-prng.html) [read]
- Unified memory: [NVIDIA: Unified Memory for CUDA Beginners](https://developer.nvidia.com/blog/unified-memory-cuda-beginners/) [read]
- Kernel launch overhead: [NVIDIA: Getting Started with CUDA Graphs](https://developer.nvidia.com/blog/cuda-graphs/) [read]
- Global interpreter lock: [Python glossary: global interpreter lock](https://docs.python.org/3/glossary.html#term-global-interpreter-lock) [docs]
- Work stealing, divide-and-conquer parallelism: [Matsakis: Rayon, data parallelism in Rust](https://smallcultfollowing.com/babysteps/blog/2015/12/18/rayon-data-parallelism-in-rust/) [read]
- Zero-copy data sharing: two runtimes reading the same memory buffer instead of duplicating it.