# Cognitive Weave — Improved Mathematical Specification & Apple Silicon Co-Design

> Companion specification to [vision.md](vision.md) and [ENGINE.md](ENGINE.md).  
> Focus: **Project B** (rapidly learning, abstracting, self-improving intelligence) + rigorous **Lie-group semantic torsor geometry** (`SE(3)`), engineered for **Apple Silicon (M1 → M6)** on a tight compute budget.

---

## 0. What Was Upgraded vs. `vision.md`

| Subsystem | Original in `vision.md` | Upgraded Formulation | Why It Matters |
|---|---|---|---|
| **Cognitive State** | $\mathcal{C}_t = (G_t, M_t, B_t, P_t, W_t, \Theta_t)$ (untyped tuple) | Factorized state with explicit **Lie-group semantic manifold** $\mathcal{S}_t$ and **provenance DAG** $\mathcal{D}_t$ | Eliminates duplicate belief counting and unifies symbolic graphs with continuous geometry |
| **Associative Retrieval** | Unbounded clipping recurrence $A_{j}(t+1) = \mathrm{clip}(\lambda A_j + \sum w_{ij} A_i, 0, 1)$ | **Damped Personalized PageRank (PPR)** with restart $\rho$ and degree-normalized CSR propagation + **submodular diversity cutoff** | Guaranteed contraction & unique fixed point; prevents hub explosion without ad-hoc heuristics |
| **Beliefs** | Naive independent log-odds sum | **Provenance-weighted log-odds** with **source-correlation discount** $\gamma_i$ and **temporal decay separated from truth** | Ten copies of one source no longer produce $10\times$ certainty |
| **Semantic Torsors** | Informal $\mathcal{S} \in \mathbb{R}^{n \times d}$ matrix | Exact **Special Euclidean Group** $SE(3)^F = (SO(3) \ltimes \mathbb{R}^3)^F$ per semantic space $s \in \{1,\dots,S\}$, closed under composition and inversion | Gives exact **associative parallel scan**, exact **analogy transport** $B A^{-1} C$, and direct 3D interpretability |
| **Prediction-Error Learning** | Unstable Hebbian rule $w \leftarrow w + \eta \epsilon x_i x_j$ | **Trust-region / normalized delta update** with **Fisher/importance stiffness** and separate **correlation vs. intervention** channels | Prevents runaway weights and stops confusing correlation with causation |
| **Abstraction (MDL)** | Unbounded search $\arg\min_M [L(M) + L(D\mid M)]$ | **Two-part prequential / BIC-style MDL** with **bounded beam/e-graph compression** and **exact variance-ratio residual trigger** | Makes space growth and abstraction tractable on a single Mac |
| **Analogical Mapping** | Intractable global graph isomorphism $\max_\phi$ | **Entropy-regularized Gromov-Wasserstein (GW)** optimal transport + **Weisfeiler-Leman (WL) node signatures** | Polynomial-time soft structural alignment that degrades gracefully under noise |
| **Meta-Learning (LSC)** | Generic $\arg\max_a \mathbb{E}[\Delta Q\mid a]/C(a)$ | **Cost-aware Expected Information Gain (EIG)** over posterior uncertainty using **Thompson / UCB bandit scheduling** | Optimal exploration–exploitation per millisecond/byte |
| **Compute & Memory** | Generic "use Metal when graph is big" | **Roofline crossover math**, **128-byte aligned SoA/CSR**, **32-lane SIMD-group parallel scan**, and **FP32 Lie accumulation / FP16 storage** | Maximizes actual M1–M6 throughput and keeps memory flat |

---

## 1. Unified Cognitive State

At experience step $t \in \mathbb{N}$:

$$\mathcal{C}_t = \bigl(G_t,\; \mathcal{S}_t,\; \mathcal{D}_t,\; B_t,\; P_t,\; W_t,\; \Theta_t\bigr)$$

- $G_t = (V_t, E_t, \tau_V, \tau_E)$: **Typed directed hypergraph** (concepts, events, relations, rules).
- $\mathcal{S}_t = \bigoplus_{s=1}^{S_t} SE(3)^{F_s}$: **Evolving direct sum of semantic torsor spaces** ($S_t$ active spaces, $F_s$ frames per space; currently $S_0=8, F_s=16$ in `cw`).
- $\mathcal{D}_t = (U_t, A_t)$: **Provenance DAG** tracking causal ancestry of every claim, episode, and inference (prevents circular confirmation).
- $B_t$: **Calibrated belief & uncertainty state** attached to every hyperedge $e \in E_t$.
- $P_t = \{\pi_k(a \mid s, g)\}$: **Procedural skill library** (parameterized options / verified macros / reasoning traces).
- $W_t$: **Bounded working memory** (active subgraph + current torsor state + open hypotheses).
- $\Theta_t$: **Learnable parameters** (routing weights, construction ranker, meta-learning policy, growth thresholds).

---

## 2. Typed Hypergraph & Provenance-Aware Belief Math

### 2.1 Hyperedge Representation
Each event or multi-entity relation is a typed directed hyperedge:

$$e = \bigl(\mathbf{r}_e,\; \{(v_i, \rho_i)\}_{i=1}^{m_e},\; \mu_e,\; t_e\bigr)$$

where $\mathbf{r}_e \in \mathcal{T}_E$ is the relation type, $\rho_i$ is the semantic role (`agent`, `patient`, `cause`, `condition`, `instrument`, ...), $\mu_e$ is modality (`FACT`, `HYPOTHESIS`, `INTERVENTION`, `BELIEF`, `COUNTERFACTUAL`), and $t_e$ is a temporal interval $[t_{\text{start}}, t_{\text{end}}]$.

### 2.2 Provenance-Discounted Bayesian Log-Odds
Let $L_0(e) = \log \frac{P_0(e)}{1 - P_0(e)}$ be the prior log-odds of hyperedge $e$, and let $\{z_1, \dots, z_n\}$ be observed evidence nodes linked to $e$ in the provenance DAG $\mathcal{D}_t$.

Instead of assuming independence, define the **effective independence weight** $\gamma_i \in (0, 1]$ from shared ancestor overlap in $\mathcal{D}_t$:

$$\gamma_i = \left(1 + \sum_{j < i} \kappa(\mathrm{anc}(z_i), \mathrm{anc}(z_j))\right)^{-1}, \qquad \kappa(A, B) = \frac{|A \cap B|}{|A \cup B|} \in [0,1]$$

- Identical source repeated $k$ times ($\kappa = 1$): $\sum_{i=1}^{k} \gamma_i = H_k$ (or with hard deduplication, capped at $1$).
- Truly independent sources ($\kappa = 0$): $\gamma_i = 1$.

The posterior log-odds update is then:

$$L_t(e) = L_0(e) + \sum_{i=1}^{n} \gamma_i \, c_i \, \log \frac{P(z_i \mid e)}{P(z_i \mid \neg e)}$$

where $c_i \in [0,1]$ is source reliability (for example, $c_i = 1.0$ for a deterministic unit test / formal verifier, $c_i \in [0.2, 0.7]$ for unverified text).

To separate **epistemic confidence** from **temporal relevance**:

$$P_{\text{truth}}(e) = \sigma\bigl(L_t(e)\bigr), \qquad r_{\text{recency}}(e, t) = \exp\!\bigl(-\lambda_{\tau_e} (t - t_e)\bigr)$$

with $\lambda_{\tau_e} = 0$ for invariant laws/math facts and $\lambda_{\tau_e} > 0$ for episodic/transient observations.

### 2.3 Contradiction Score
For two hyperedges $e_1, e_2$ sharing compatible roles and overlapping temporal intervals $[t_1, t_2] \cap [t_1', t_2'] \neq \emptyset$:

$$K(e_1, e_2) = \mathbf{1}[\mathrm{incompatible}(e_1, e_2)] \cdot \sigma(L_t(e_1)) \cdot \sigma(L_t(e_2)) \cdot \mathrm{overlap}(I_1, I_2)$$

Contradictory facts are **never silently overwritten**; they create a **tension hyperedge** that enters working memory for resolution.

---

## 3. Sparse Associative Activation (Guaranteed Convergence)

Replace the clipped additive recurrence from `vision.md` with **Query-Conditioned Personalized PageRank (PPR)** over the sparse adjacency matrix $W \in \mathbb{R}_{\ge 0}^{N \times N}$:

$$P_{ij} = \frac{w_{ij} \, r_{\text{recency}}(e_{ij}, t)}{\sum_{k \in \mathcal{N}^+(i)} w_{ik} \, r_{\text{recency}}(e_{ik}, t) + \varepsilon}$$

Iteration:

$$\mathbf{a}^{(k+1)} = (1 - \rho)\, P^\top \mathbf{a}^{(k)} + \rho \, \mathbf{q}, \qquad \mathbf{q} \ge 0,\; \|\mathbf{q}\|_1 = 1,\; \rho \in (0,1)$$

### Mathematical Guarantees
1. **Contraction & unique fixed point:** Because $\| (1-\rho) P^\top \|_1 \le 1 - \rho < 1$, Banach's fixed-point theorem guarantees a unique stationary vector $\mathbf{a}^* = \rho (I - (1-\rho) P^\top)^{-1} \mathbf{q}$.
2. **Geometric convergence:**
   $$\|\mathbf{a}^{(k)} - \mathbf{a}^*\|_1 \le (1 - \rho)^k \|\mathbf{a}^{(0)} - \mathbf{a}^*\|_1$$
   For $\rho = 0.25$, $k = 8$ iterations already reduce residual error below $10\%$.
3. **Budgeted local complexity (Push-PPR / Forward Push):**  
   Maintain a residual vector $\mathbf{r}$ initialized to $\mathbf{q}$. Only push nodes $u$ with $r_u / \deg(u) > \tau$:
   - Work is **$O\!\left(\frac{1}{\rho \tau}\right)$**, independent of total graph size $N$.
   - Automatically prevents dense hub explosions.
4. **Hard inhibition for irrelevant/contradicted nodes:**  
   Apply a multiplicative gate $\mathbf{a} \leftarrow \mathbf{a} \odot \exp(-\beta_K \mathbf{k})$ using contradiction/context penalty vector $\mathbf{k}$.

---

## 4. Exact Lie-Group Semantic Torsor Geometry (`SE(3)`)

This formalizes and upgrades both the `vision.md` *torseur sémantique* and the actual `cw` engine.

### 4.1 State Space
Each semantic space $s \in \{1, \dots, S\}$ holds $F$ rigid coordinate frames (e.g., $F = 16$). Each frame is an element of the **Special Euclidean Group** $SE(3)$:

$$g = (R, \mathbf{v}) \in SE(3), \qquad R \in SO(3),\; \mathbf{v} \in \mathbb{R}^3$$

with homogeneous representation:

$$g = \begin{pmatrix} R & \mathbf{v} \\ \mathbf{0}^\top & 1 \end{pmatrix}$$

Represent rotation $R$ internally as a **unit quaternion** $q = (w, x, y, z) \in \mathbb{H}_1$ ($4$ scalars instead of $9$, cheaper to normalize, no gimbal lock, optimal for Metal SIMD).

### 4.2 Screw Motion (Torsor) Parameterization
Each token or operation generates a **twist / torsor** $\xi = (\boldsymbol{\omega}, \mathbf{u}) \in \mathfrak{se}(3) \cong \mathbb{R}^6$ per active frame, mapped to a rigid motion via the **exact Rodrigues exponential map**:

$$\theta = \|\boldsymbol{\omega}\|_2, \qquad \hat{\boldsymbol{\omega}} = \frac{\boldsymbol{\omega}}{\theta}$$

$$q(\boldsymbol{\omega}) = \left(\cos\frac{\theta}{2},\; \sin\frac{\theta}{2}\,\hat{\boldsymbol{\omega}}\right)$$

$$\mathbf{v}(\boldsymbol{\omega}, \mathbf{u}) = J(\boldsymbol{\omega})\,\mathbf{u}, \qquad J(\boldsymbol{\omega}) = I + \frac{1 - \cos\theta}{\theta^2}[\boldsymbol{\omega}]_\times + \frac{\theta - \sin\theta}{\theta^3}[\boldsymbol{\omega}]_\times^2$$

Small-angle stability ($\theta < 10^{-4}$): use Taylor series to avoid $0/0$ NaNs in FP16/FP32:

$$\frac{\sin(\theta/2)}{\theta} \approx \frac{1}{2} - \frac{\theta^2}{48}, \qquad \frac{1 - \cos\theta}{\theta^2} \approx \frac{1}{2} - \frac{\theta^2}{24}, \qquad \frac{\theta - \sin\theta}{\theta^3} \approx \frac{1}{6} - \frac{\theta^2}{120}$$

### 4.3 Composition, Inversion & Parallel Associativity
The group law on $SE(3)$ is strictly **associative** and **non-commutative**:

$$(q_2, \mathbf{v}_2) \circ (q_1, \mathbf{v}_1) = \bigl(q_2 \otimes q_1,\; q_2 \odot \mathbf{v}_1 + \mathbf{v}_2\bigr)$$

$$(q, \mathbf{v})^{-1} = \bigl(q^*,\; -(q^* \odot \mathbf{v})\bigr)$$

where $q \odot \mathbf{v}$ rotates $\mathbf{v}$ by $q$ using only 15 multiplications and 15 additions (no $3\times 3$ matrix construction needed):

$$\mathbf{t} = 2 (\mathbf{q}_{xyz} \times \mathbf{v}), \qquad q \odot \mathbf{v} = \mathbf{v} + q_w \mathbf{t} + (\mathbf{q}_{xyz} \times \mathbf{t})$$

**Key algorithmic win for sequences:** Because $\circ$ is associative, composing $L$ token torsors $g_1, g_2, \dots, g_L$ can be computed with a **Blelloch parallel prefix scan** in:
- **Sequential depth:** $O(\log L)$ (vs. $O(L)$ sequential recurrence!)
- **Total work:** $O(L \cdot k \cdot F)$ where $k \ll S$ is the number of active spaces per token.

### 4.4 Sparse Top-$k$ Space Routing
Each token $x$ computes routing logits $\mathbf{h}(x) = W_r \mathbf{e}(x) \in \mathbb{R}^S$ and selects only the top-$k$ spaces $\mathcal{I}_k(x)$ (e.g., $k=3$ out of $S=8$).

For inactive spaces $s \notin \mathcal{I}_k(x)$, the operator is the **exact identity** $e = ((1,0,0,0), \mathbf{0})$:

$$g_s(x) = \begin{cases} \exp_{\mathfrak{se}(3)}\!\bigl(\alpha_s(x) \cdot \xi_s(x)\bigr) & s \in \mathcal{I}_k(x) \\ e & s \notin \mathcal{I}_k(x) \end{cases}$$

where $\alpha_s(x) = \frac{\exp(h_s(x))}{\sum_{j \in \mathcal{I}_k(x)} \exp(h_j(x))}$ is the sparse softmax gate.

**Exact conservation property:** Unselected spaces incur **zero rotation/translation drift** and preserve historical information indefinitely across arbitrarily long contexts.

### 4.5 Exact Analogy & Transformation Algebra
For states $g_A, g_B, g_C \in SE(3)$ in a single layer:

$$\Delta_{A \to B} = g_B \circ g_A^{-1}, \qquad g_D = \Delta_{A \to B} \circ g_C = g_B \circ g_A^{-1} \circ g_C$$

This satisfies exact group consistency: when $C = A$, $g_D = g_B$.

**Cross-layer analogy error bound:** For deep compositions of $M$ layers with Lipschitz constant $L_m$, layer-by-layer error accumulates at most by $\prod_m L_m$. Keeping twist norms bounded ($\|\xi\| \le \tau_{\max}$) ensures $L_m \approx 1$, stabilizing multi-layer transfer.

**Geodesic distance** between two frames (used for semantic similarity, clustering, and residual detection):

$$d_{SE(3)}(g_1, g_2) = \sqrt{\bigl\|2 \arccos\bigl(|q_1 \cdot q_2|\bigr)\bigr\|^2 + \lambda_v \|\mathbf{v}_1 - \mathbf{v}_2\|_2^2}$$

---

## 5. Prediction-Error Learning & Stability/Plasticity

### 5.1 Normalized Delta Update (Graph & Association Weights)
Given prediction $\hat{y}_t$ and observation $y_t$, error $\epsilon_t = y_t - \hat{y}_t$, and evidence reliability $c_t \in [0,1]$:

$$w_{ij}^{(t+1)} = \operatorname{clip}_{[0, w_{\max}]}\!\left( w_{ij}^{(t)} + \frac{\eta \, c_t \, \epsilon_t \, x_i x_j}{\gamma_s + \alpha_F F_{ij}^{(t)} + \|\mathbf{x}\|_2^2} \right)$$

where $F_{ij}^{(t)}$ is an exponential moving diagonal **importance / Fisher stiffness** estimate:

$$F_{ij}^{(t+1)} = (1 - \beta_F) F_{ij}^{(t)} + \beta_F \bigl(g_{ij}^{(t)}\bigr)^2$$

This gives:
- **Zero-blowup guarantee** from normalized input energy $\|\mathbf{x}\|_2^2$.
- **Minimal-modification corrections** on high-importance established edges ($F_{ij}$ large).
- **Fast plasticity** on newly created provisional edges ($F_{ij} \approx 0$).

### 5.2 Causal vs. Associative Separation
To prevent mistaking correlation for causation, maintain two separate matrices per relation class:
- $W^{\text{assoc}}$: updated by observational prediction errors.
- $W^{\text{causal}}$: updated **only** from interventional/counterfactual tuples $(\mathrm{do}(X = x), Y)$ or verified structural laws:
  $$\Delta w^{\text{causal}}_{X \to Y} \propto \mathbb{E}[Y \mid \mathrm{do}(X=x_1)] - \mathbb{E}[Y \mid \mathrm{do}(X=x_0)]$$

---

## 6. MDL Abstraction & Residual-Driven Space Growth

### 6.1 Exact Two-Part MDL Criterion
For any candidate structural abstraction or new semantic space $Z$ evaluated over a window of $N$ observations $D$:

$$\mathcal{J}_{\text{MDL}}(Z) = L(D \mid Z) + \beta \, L(Z)$$

- **Data code length (in bits):**
  $$L(D \mid Z) = \frac{1}{\ln 2} \sum_{i=1}^{N} \ell_{\text{NLL}}(y_i \mid Z)$$
- **Model code length (in bits, prequential / parameter cost):**
  $$L(Z) = k_Z \cdot b_{\text{eff}} + \frac{k_Z}{2} \log_2 \left(\frac{N}{2\pi}\right)$$
  where $k_Z$ is the number of free parameters introduced by $Z$ and $b_{\text{eff}}$ is the effective coding precision (in bits per parameter, e.g., $b_{\text{eff}} \approx 8\text{–}16$).

**Accept rule:** Keep $Z$ if and only if:

$$\Delta \text{Bits}(Z) = \bigl[L(D \mid \text{old}) - L(D \mid \text{old} \cup Z)\bigr] - \beta \, L(Z) > \tau_{\text{grow}}$$

### 6.2 Residual-Driven Trigger (When to Try a New Space)
Let $\mathbf{e}_t = \mathbf{y}_t - \hat{\mathbf{y}}_t \in \mathbb{R}^d$ be the prediction residual over a sliding window of $W$ steps. Maintain a low-rank covariance sketch (top-$r$ eigenvalues $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_r$ via Oja's rule or randomized SVD):

$$R_{\text{spec}} = \frac{\lambda_1}{\frac{1}{d}\sum_{j=1}^{d} \lambda_j}$$

- **Pure noise:** $\lambda_1 \approx \bar{\lambda} \implies R_{\text{spec}} \approx 1$ (Marchenko–Pastur baseline $(1 + \sqrt{d/W})^2$).
- **Structured missing dimension:** $R_{\text{spec}} > \bigl(1 + \sqrt{d/W}\bigr)^2 + \delta$.

Only when $R_{\text{spec}}$ exceeds this statistical threshold does the engine spawn a candidate semantic space $s_{\text{new}}$ initialized along the dominant residual subspace $\mathbf{u}_1$. It trains for `trial_steps` and is committed **only** if $\Delta \text{Bits}(s_{\text{new}}) > 0$.

### 6.3 Tractable Graph Abstraction (Rule/Motif Compression)
For symbolic hypergraphs, replace exhaustive MDL search with a **frequent connected motif → rewrite rule** loop:
1. Extract canonical WL-hashed subgraphs of size $\le 4$ hyperedges.
2. Score top-$M$ motifs by exact bit savings:
   $$\Delta L(m) = \bigl(\text{freq}(m) - 1\bigr) \cdot |E(m)| \cdot \log_2 |\mathcal{T}_E| - \beta \cdot L(m)$$
3. Replace occurrences with a typed macro-node + parameter bindings (reversible, lossless compression).

---

## 7. Tractable Analogical Mapping (Optimal Transport + WL)

Replace the NP-hard quadratic graph isomorphism objective in `vision.md` with **Entropy-Regularized Gromov-Wasserstein (GW) Distance** over two local subgraphs $G_1 = (V_1, C_1, \mathbf{p})$ and $G_2 = (V_2, C_2, \mathbf{q})$, where $C_1, C_2$ are intra-graph relational/geodesic distance matrices:

$$\mathrm{GW}_\varepsilon(C_1, C_2) = \min_{T \in \Pi(\mathbf{p}, \mathbf{q})} \sum_{i,j,k,l} \bigl|C_1(i,k) - C_2(j,l)\bigr|^2 T_{ij} T_{kl} - \varepsilon H(T)$$

Solved via **Sinkhorn-projected mirror descent** (5–15 iterations on small local neighborhoods $|V_1|, |V_2| \le 64$):
- **Complexity:** $O(n^3)$ for naive dense GW, reduced to $O(n^2 r)$ via low-rank factorization of $C_1, C_2$ or $k$-hop sparsification.
- **Node compatibility prior:** Add linear term $\langle M, T \rangle$ where $M_{ij}$ compares Weisfeiler-Leman structural color histograms and relation-type signatures.
- **Extract discrete analogy:** $j^*(i) = \arg\max_j T_{ij}$ with confidence $T_{i, j^*(i)} / p_i$.

---

## 8. Procedural Skills & Meta-Learning Controller

### 8.1 Hierarchical Skills (Options)
Each learned skill $\pi_k$ is a typed tuple:

$$\pi_k = \bigl(\mathrm{Pre}_k(s),\; \mathrm{Policy}_k(a \mid s, g),\; \mathrm{Post}_k(s),\; \hat{c}_k,\; \hat{r}_k\bigr)$$

where $\hat{c}_k$ is empirical execution cost (latency/ops) and $\hat{r}_k \in [0,1]$ is verified success probability (tracked as a Beta posterior $\mathrm{Beta}(\alpha_k, \beta_k)$).

### 8.2 Cost-Aware Expected Information Gain (Learning Strategy Controller)
For each candidate learning action $a \in \mathcal{A}$ (read, test hypothesis, solve exercise, query verifier, compress motif):

$$\mathrm{Score}(a) = \frac{\mathbb{E}\bigl[H(\mathcal{B}_t) - H(\mathcal{B}_{t+1} \mid a)\bigr] + \lambda_V \mathbb{E}[\Delta V \mid a]}{\hat{C}(a) + C_0}$$

where $H(\mathcal{B}_t)$ is total epistemic entropy over unresolved hypotheses/beliefs in working memory, $\Delta V$ is expected improvement on the domain verifier, and $\hat{C}(a)$ is measured wall-clock cost on the current hardware.

Use **Thompson Sampling** over the Beta/Normal posteriors of action-class utility per cost to balance trying new learning strategies vs. exploiting proven ones.

### 8.3 Hypothesis Priority Score
Unify novelty $N(H)$, coherence $C(H)$, and **verifier-backed** predictive power $P(H)$ with explicit verification cost $K(H)$:

$$J(H) = \alpha N(H) + \beta C(H) + \gamma P(H) - \delta K(H)$$

Define **novelty** concretely via local manifold/graph density (not subjective surprise):

$$N(H) = 1 - \rho(H), \qquad \rho(H) = \frac{\sum_{e \in \mathcal{N}_r(H)} \sigma(L_t(e))}{|\mathcal{N}_r(H)| + \varepsilon}$$

### 8.4 Adaptive Reasoning Depth (Early Exit)
Compute Shannon entropy of the current hypothesis/action distribution $p^{(l)}$ at reasoning depth / layer $l$:

$$H(p^{(l)}) = -\sum_{i} p_i^{(l)} \log p_i^{(l)}$$

Stop early at depth $l$ when normalized confidence exceeds the budget threshold $\tau_B$:

$$1 - \frac{H(p^{(l)})}{\log |\mathcal{Y}|} \ge \tau_B \quad \text{AND} \quad \text{no unresolved tension edge } K > K_{\max}$$

---

## 9. Cognitive Atlas (Semantic Observatory) Math

Represent a reasoning trace as an ordered immutable log:

$$\Gamma = \Bigl\{\bigl(\mathcal{S}_t,\; \mathbf{r}_t,\; \text{op}_t,\; \Delta \text{Bits}_t,\; \mathcal{D}_t\bigr)\Bigr\}_{t=0}^{L}$$

- **Exact 3D view (no DR distortion):** For every semantic space $s$ and frame $f \in \{1,\dots,F\}$, render the anchor point transformed by its exact $SE(3)$ state:
  $$\mathbf{p}_{s,f}(t) = q_{s,f}(t) \odot \mathbf{a}_{s,f} + \mathbf{v}_{s,f}(t) \in \mathbb{R}^3$$
- **Cross-sentence map:** Flatten normalized state vectors into $\mathbf{z}_i \in \mathbb{R}^{S \cdot F \cdot 7}$, project with incremental PCA / UMAP strictly for navigation while **always computing distances and analogies in the true $SE(3)^F$ metric** (never in projected 3D coordinates).
- **Local knowledge density heatmap:** Use $\rho(x)$ defined in §8.3 to color consolidated vs. uncertain vs. unexplored regions.

---

## 10. Apple Silicon Hardware Co-Design (M1 → M6)

Apple Silicon shares a single **Unified Memory Architecture (UMA)** with wide memory bandwidth, 128-byte cache lines, 32-lane Metal SIMD-groups, P-cores (high single-thread IPC + NEON/AMX), and E-cores (low-power background work).

### 10.1 Roofline & Arithmetic Intensity Analysis
Let $\mathrm{AI} = \frac{\text{FLOPs}}{\text{Bytes moved}}$ be arithmetic intensity, and let ridge point $I^* = \frac{\text{Peak FLOP/s}}{\text{Peak BW (B/s)}}$ (typically $\sim 30\text{–}60\text{ FLOP/B}$ for FP32 on Apple GPUs).

| Kernel | Approx. FLOPs / element | Bytes / element | AI (FLOP/B) | Regime on M1–M6 |
|---|---|---|---|---|
| **CSR Push-PPR** | $2$ | $8\text{–}12$ (idx + val + random gather) | $0.2\text{–}0.3$ | **Strongly memory-bound** (CPU best for small/irregular graphs) |
| **`SE(3)` quat+vec composition** | $\sim 45$ | $28$ (7×FP32 in) | $1.6$ | Memory-bound if unfused; **>6× higher AI when fused** into multi-step SIMD scan |
| **Batched `SE(3)` exp + scan + readout** | $\sim 180$ | $32$ | $\sim 5.6$ | **GPU-favorable** at large batch × length |
| **Sinkhorn GW (local $n \le 64$)** | $O(n^2)$ dense matmul | $O(n^2)$ | $\sim 10\text{–}25$ | **CPU AMX/Accelerate or Metal threadgroup** (fits in 32 KB shared memory!) |

### 10.2 Concrete CPU vs. GPU Dispatch Threshold
Dispatch a kernel to Metal **only when**:

$$T_{\text{CPU}}(N) > T_{\text{dispatch}} + T_{\text{GPU}}(N)$$

Approximate rule with measured constants:
- $T_{\text{dispatch}} \approx 15\text{–}40\,\mu\text{s}$ per Metal command buffer submission (amortize by fusing kernels!).
- **Small sparse graph / Push-PPR** ($|E_{\text{active}}| < 5\times 10^4$): run on **P-cores** (cache-local, zero launch overhead).
- **Large batched `SE(3)` scan** ($B \cdot L \cdot k \cdot F \ge 4096$): run fused **Metal SIMD-group kernel**.
- **MDL motif mining, provenance DAG maintenance, index compaction:** run asynchronously on **E-cores** (`QoS::Background` / low-priority thread pool).

### 10.3 Precision Strategy (Zero Lie-Drift + Half Bandwidth)
| Data | Storage Precision | Compute / Accumulator Precision | Reason |
|---|---|---|---|
| Quaternion $q$ & translation $\mathbf{v}$ (persistent state) | `f16` (or `f32` for high-accuracy readout) | **`f32`** | `f16` halves UMA bandwidth; `f32` avoids norm collapse in $q \otimes q$ |
| Twist parameters $\xi = (\boldsymbol{\omega}, \mathbf{u})$ | `f16` / `bf16` | **`f32`** for Rodrigues $\sin/\cos$ | Small-angle division stability |
| Graph weights $w_{ij}$ & PPR activations $a_i$ | `f16` / `bf16` | **`f32`** sum | Prevents underflow in long random walks |
| Node/edge IDs & CSR offsets | `u32` (up to 4B nodes) | `u32` | Halves index bandwidth vs. `u64` |

**Renormalization rule:** After every $K_{\text{norm}} = 8$ quaternion compositions in `f32`, apply a single fast inverse square root:

$$q \leftarrow q \cdot \mathrm{rsqrt}(q \cdot q)$$

### 10.4 Memory Layout (SoA, 128-Byte Aligned)
Store frames in **Structure-of-Arrays (SoA)** layout padded to **128-byte boundaries** (matching Apple Silicon cache lines and Metal buffer alignment):

```rust
// Aligned SoA layout for 1 space of F=16 frames:
// Each component array has length F (contiguous for coalesced 32-lane SIMD loads)
#[repr(C, align(128))]
struct SpaceFramesSoA {
    qw: [f32; 16], qx: [f32; 16], qy: [f32; 16], qz: [f32; 16],
    vx: [f32; 16], vy: [f32; 16], vz: [f32; 16],
    // Total: 7 * 64 = 448 bytes -> pad to 512 bytes (4 cache lines)
    _pad: [f32; 16],
}
```

Memory footprint comparison for $S=16, F=16$:
- Unaligned AoS + 3×3 matrix: $16 \times 16 \times 12 \times 4 = 12.3\text{ KB}$
- Aligned quaternion SoA (`f32`): $16 \times 512 = 8.0\text{ KB}$ (fits comfortably inside L1 data cache / Metal threadgroup memory!)
- Packed `f16` for batch streaming: $3.5\text{ KB}$ per full multi-space state.

### 10.5 Metal 32-Lane SIMD-Group Parallel Prefix Scan (`SE(3)`)
Map one sequence chunk of length $L = 32$ per SIMD-group (1 thread per token position $i \in [0, 31]$). Using `simd_shuffle_up` (Hillis–Steele inclusive scan in registers — **zero global/threadgroup barrier needed**):

```metal
// Associative SE(3) composition in registers across 32 lanes:
for (uint offset = 1; offset < 32; offset <<= 1) {
    Torsor prev = simd_shuffle_up(cur, offset);
    if (lane >= offset) {
        cur = se3_compose(cur, prev); // cur_new = cur ∘ prev
    }
}
```

- **Complexity per 32-token tile:** $\log_2(32) = 5$ register-only shuffle steps!
- For `ctx = 256` (8 tiles): perform 1 tile scan + 1 cross-tile scan over 8 summary torsors + 1 tile broadcast.
- **Zero-copy UMA sharing:** Allocate persistent graph & state buffers with `MTLResourceStorageModeShared` so CPU (Rust) and GPU (`candle`/Metal) read/write the exact same physical pages with no PCIe/memcpy tax. Use `MTLHeap` / arena pools to eliminate per-step allocation jitter.

### 10.6 Portable Runtime Hardware Discovery (M1 → M6)
Never hardcode chip names. Query at startup:
1. Total unified memory & recommended working-set size (`recommendedMaxWorkingSetSize`) → set `CAP_GB` ceiling.
2. Performance vs. efficiency core counts (`hw.perflevel0.physicalcpu`, `hw.perflevel1.physicalcpu`).
3. Measure micro-benchmark crossover once at startup (`N_crossover` for CSR PPR and `SE(3)` scan) and cache it locally.
4. Select mode automatically: `CPU_ONLY` (debugging / small graphs), `CPU_GPU` (forced Metal), or `AUTO` (measured crossover).

---

## 11. Implementation Roadmap Mapped to the Existing Repo

1. **Immediate (no retraining needed):** Keep `cw`'s current `SE(3)` torsor engine; add the **Rerun/Atlas trace** using exact `q ⊙ a + v` readout and measure residual spectral ratio $R_{\text{spec}}$ alongside MDL growth logs.
2. **Next (compute speedup on Apple Silicon):** Replace sequential token-by-token composition in `src/model.rs` with the **32-lane SIMD-group parallel prefix scan** (`O(log L)` depth) + `f32` accumulation with periodic `rsqrt` renormalization.
3. **Project B core (minimal SI-oriented prototype):** Stand up a clean module with **Provenance DAG + Discounted Log-Odds (§2)**, **Push-PPR (§3)**, **Motif MDL (§6.3)**, **GW Analogy (§7)**, and **Cost-Aware EIG Controller (§8.2)** tested inside a **single verifiable formal domain** (arithmetic/algebra/code/logic) where $c_i = 1.0$ comes from a deterministic verifier.
