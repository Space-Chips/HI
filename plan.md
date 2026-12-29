# Cognitive Weave — Execution Plan (`plan.md`)

> Companion documents: [vision.md](vision.md) · [ENGINE.md](ENGINE.md) · [MATH_SPEC.md](MATH_SPEC.md)  
> Target codebase: Rust + `candle-core`/`candle-nn` (Metal) in `src/` (`model.rs`, `train.rs`, `cognitive.rs`, `knowledge.rs`, `laws.rs`, `agent.rs`, `tools.rs`, `data.rs`, `main.rs`).  
> Hardware budget: **3 Apple Silicon Macs at home** (tight budget; no cloud cluster assumed).

---

## 0. Mandatory Directive for the Next Model (Read First)

**Do NOT start training or editing code blindly.** Before executing Phase 1 or Phase 2, perform a deep, adversarial audit of the repository and [MATH_SPEC.md](MATH_SPEC.md) and deliver a written report covering:

1. **Obstacles to Continuous Learning (Audit Every File in `src/`):**
   - Inspect `src/model.rs`, `src/train.rs`, `src/cognitive.rs`, `src/knowledge.rs`, `src/laws.rs`, `src/agent.rs`, and `src/tools.rs`.
   - Identify everything that currently blocks true continual learning (e.g., catastrophic forgetting, overwriting facts without provenance, fixed/static representations, unnormalized updates, missing optimizer-state checkpoints, brittle heuristic extraction, lack of real verifiers, or inability to acquire reusable skills/abstractions).
2. **Deeper Math & Apple Silicon / 3-Mac Optimization:**
   - Critique and sharpen every equation in [MATH_SPEC.md](MATH_SPEC.md) — fix any hidden numerical instability, approximation error, unjustified assumption, or asymptotic bottleneck.
   - Push Apple Silicon optimization further: verify actual Metal kernel fusion, memory alignment (`128 B`), mixed precision (`f16`/`bf16` storage + `f32` accumulation), `SE(3)` parallel prefix scan (`simd_shuffle_up`), P-core vs. E-core scheduling, zero-copy `MTLResourceStorageModeShared` buffers, and measured CPU↔GPU crossover thresholds on the *actual* 3 Macs.
   - Design the exact low-latency, fault-tolerant coordination protocol for the **3-Mac home cluster** (no naive tightly-coupled gradient sync over LAN).
3. **Biggest Risks Toward SI — And Explicit Negations:**
   - Enumerate the highest-probability failure modes that would prevent this system from becoming a compounding, general-purpose learner (e.g., routing collapse, MDL search explosion, unverified hallucination loops, representation ceiling / human-chosen `SE(3)` inductive bias, Goodharting the verifier, fake analogy transfer, forgetting under domain shift, inability to meta-learn Domain 2 faster than Domain 1).
   - For **every** risk: specify a measurable early-warning metric, a hard stop/abort condition, and a concrete architectural negation *before* burning GPU hours.

Only after completing this audit and getting sign-off (or validating it with unit tests/micro-benchmarks) proceed to Phase 1.

---

## 1. Phase 1 — Math & Code Debugging / Hardening

**Goal:** Eliminate silent bugs, verify that the `SE(3)` torsor + continual-learning mechanisms actually work mathematically, and speed up single-node iteration *before* launching any long training run.

### 1.1 Numerical & Geometric Audit (`src/model.rs`, `src/laws.rs`)
- [ ] **Lie-group stability:** Verify Rodrigues `exp_se3` small-angle Taylor branches ($\theta < 10^{-4}$), unit-quaternion norm preservation (`rsqrt` renormalization every $K$ steps), and zero `NaN`/`Inf` under `f16`/`bf16` storage with `f32` accumulation.
- [ ] **Twist-norm / Lipschitz control:** Bound twist magnitudes ($\|\xi\| \le \tau_{\max}$) so deep multi-layer compositions do not blow up or collapse; confirm `analogy` consistency ($g_A \circ g_A^{-1} \circ g_C = g_C$) and measure cross-layer error growth.
- [ ] **Exact identity routing:** Confirm unselected spaces truly apply the identity operator (bitwise/epsilon-exact zero drift) so inactive knowledge is preserved across long sequences.
- [ ] **Routing collapse check:** Add logging and (if needed) load-balancing / entropy regularization so all active spaces specialize rather than routing every token to the same $k$ spaces.

### 1.2 Optimization & Checkpointing (`src/train.rs`, `src/data.rs`)
- [ ] **Save & restore full optimizer state** (moments, step counter, LR schedule, RNG seed, growth state) on every checkpoint so resumes do not reset momentum.
- [ ] **Deterministic seeding & reproducibility** across CPU/Metal runs.
- [ ] **Data pipeline audit:** Deduplicate training corpora, verify license boundaries (`open-phi`, OpenStax, CAMEL, NuminaMath), and split out a strict **held-out compositional / OOD evaluation set** (never seen in training or hyperparameter tuning).
- [ ] **Memory guardrails:** Replace reactive batch halving on OOM with proactive startup sizing via Apple Silicon `recommendedMaxWorkingSetSize` and runtime `CAP_GB` monitoring.

### 1.3 Continuous Learning & Reasoning Core (`src/cognitive.rs`, `src/knowledge.rs`, `src/agent.rs`, `src/tools.rs`)
- [ ] **Provenance-aware beliefs:** Ensure every claim/hyperedge carries provenance DAG ancestry, source reliability $c_i$, modality (`FACT`, `HYPOTHESIS`, `INTERVENTION`, `BELIEF`, `COUNTERFACTUAL`), and temporal validity—no silent overwrites on contradiction.
- [ ] **Guaranteed-convergence retrieval:** Verify `Push-PPR` / damped PageRank replaces any unnormalized or runaway spreading activation.
- [ ] **Verifier integration:** Upgrade `tools.rs` / `agent.rs` beyond plain arithmetic checking into real deterministic evaluators for the bootstrap domain(s) (symbolic algebra/math checks, unit/dimensional analysis, executable code + tests, logic solver).
- [ ] **Residual-triggered MDL growth:** Replace any ad-hoc growth trigger with the Marchenko–Pastur spectral ratio $R_{\text{spec}}$ and exact two-part MDL bit-savings check $\Delta\text{Bits}(Z) > \tau_{\text{grow}}$.

### 1.4 Apple Silicon Performance Pass
- [ ] **Profile before optimizing:** Measure exact kernel timings, dispatch overhead, and peak memory bandwidth on each Mac (`CPU_ONLY` vs. `Metal`).
- [ ] **Parallel `SE(3)` prefix scan:** Replace sequential token-by-token composition with a **32-lane Metal SIMD-group inclusive scan** (`simd_shuffle_up`) giving $O(\log L)$ depth per tile.
- [ ] **128-byte aligned SoA layout:** Pack frame quaternions/vectors contiguously for coalesced SIMD loads.
- [ ] **Zero-copy UMA & E-core offload:** Keep graph/state buffers shared (`MTLResourceStorageModeShared`) and push background motif mining, provenance compaction, and indexing onto E-cores.

### 1.5 Mandatory Pre-Training Sanity Gates (Must Pass at ~15M Before Scaling)
| Gate | Test | Pass Condition |
|---|---|---|
| **G1 — Specialization** | Inspect routing map vs. untrained baseline | Measurably higher mutual information between semantic roles and chosen spaces than random/untrained |
| **G2 — MDL Growth** | Growing model vs. fixed-size model at **equal final params & FLOPs** | Growing model strictly beats fixed-size on held-out compositional loss |
| **G3 — Analogy / Transfer** | `analogy(A, B, C)` on unseen pairs | Beats random and nearest-neighbor baselines; error bounded across layers |
| **G4 — No Forgetting** | Train Domain A → learn Domain B → re-test Domain A | $\ge 95\%$ retention on Domain A verified facts/skills |
| **G5 — Verifier Grounding** | Self-correction loop on failed problems | Measurably improves accuracy after verifier feedback without retraining from scratch |

**Exit criterion for Phase 1:** All 5 gates pass at ~15M params, optimizer-state resume is lossless, and a matched tiny Transformer baseline at equal FLOPs/tokens is logged for honest comparison.

---

## 2. Phase 2 — Training & Continuous-Learning Phase (3 Home Macs)

**Core rule:** Do **NOT** use tightly-coupled distributed training (no per-step gradient all-reduce over LAN/Thunderbolt). At 15M–150M params on Apple Silicon, inter-Mac communication overhead destroys speedups. Use **asynchronous role specialization + verified knowledge merging**.

### 2.1 Cluster Topology & Roles

> Run a 60-second discovery script on all 3 Macs first (chip, RAM, P/E core count, GPU cores, measured bandwidth) and assign the strongest GPU/RAM machine to **Mac 1**.

| Node | Primary Role | Workloads | Sync Mechanism |
|---|---|---|---|
| **Mac 1 (Coordinator / Strongest GPU + RAM)** | **Main Base Trainer & Integrator** | Trains the ~60–150M sparse `SE(3)` core ($S=16 \to 32$, $k=3\text{–}4$, `ctx=512–1024`), owns canonical checkpoint releases, merges verified knowledge snapshots from Mac 2 & 3 | Writes versioned immutable snapshots to shared store (LAN/rsync/git-LFS) |
| **Mac 2 (Domain Learner & Verifier Worker)** | **Active Verifier & Domain A/B Self-Play** | Runs independent continual-learning instances in formal verifiable domains (math/algebra/symbolic physics/code); executes compilers, test suites, and symbolic checkers; outputs verified hyperedges, skills, and hard-negative examples | Appends signed, provenance-tagged delta logs (JSONL/Parquet) to merge queue |
| **Mac 3 (Consolidation, Ablations & Atlas Host)** | **Background Science, MDL & Monitoring** | Runs parallel ~15M ablation sweeps (testing routing/MDL/LR improvements), E-core/CPU-heavy **MDL motif mining**, **Gromov-Wasserstein analogy discovery**, contradiction resolution, OOD evaluation benchmarks, and the **Cognitive Atlas** viewer | Publishes compressed motif/abstraction patches + live metrics dashboard |

### 2.2 Staged Training Schedule
1. **Stage A — Base Learner Calibration (Mac 1 primary, Mac 3 ablations):**
   - Train the sparse `SE(3)` core (~60–150M total, low active $k$) on curated, deduplicated, high-density scientific/math/code/reasoning corpora.
   - Mac 3 simultaneously probes better routing, twist-norm bounds, and $\beta$ MDL thresholds at 15M and promotes winners to Mac 1 only if they pass G1–G3.
   - Monitor every 500 steps: held-out compositional NLL, routing entropy, twist norm max/mean, $R_{\text{spec}}$, bits saved per grown space.
2. **Stage B — Verifier-Grounded Continual Learning (All 3 Macs active):**
   - Freeze the stable core base snapshot (`v0.x`).
   - Launch bounded verifiable curricula:
     - *Track 1 (Mac 2):* Symbolic algebra, calculus, dimensional analysis, physics equations.
     - *Track 2 (Mac 2 / Mac 3):* Small algorithmic code synthesis + automated unit-test feedback.
   - Use **Cost-Aware Expected Information Gain (EIG)** controller to choose the next exercise/experiment where epistemic uncertainty × utility / wall-clock cost is highest.
   - Periodically consolidate episodes into **verified skills** (`Pre → Policy → Post`) and **MDL motifs**.
3. **Stage C — Cross-Domain Merging & Meta-Learning Test (The SI-Seed Test):**
   - Merge verified hypergraph deltas, motifs, and skills into Mac 1 using provenance-discounted log-odds (preventing duplicate reinforcement across Macs!).
   - Run the **decisive learning-curve experiment**:
     - Measure Domain 1 unseen problem-solving at $T_0$, 1h, 1d, 3d.
     - Drop the experienced system into an **unrelated Domain 2** and compare its learning curve against a fresh baseline.
     - **Success signal:** Domain 2 climbs **measurably faster** than Domain 1 with $\ge 95\%$ Domain 1 retention.
   - Only if Stage C succeeds should you invest in scaling model size or expanding to fuzzier domains.

### 2.3 Fault Tolerance & Sync Discipline
- Every Mac writes **append-only, content-addressed** logs (`sha256` IDs, provenance tags, timestamps).
- **Never** let two Macs write the same mutable checkpoint or DB file concurrently.
- Merging is strictly **commutative / idempotent** (CRDT-style append + provenance-deduplicated belief recomputation on Mac 1).
- Automatic abort rules: stop any run immediately on `NaN`, sustained routing entropy collapse, $R_{\text{spec}}$ plateau with negative $\Delta\text{Bits}$, or retention dropping below 90%.

---

## 3. Databases & Storage Architecture

**Do NOT put everything into one monolithic database.** Each memory type in Cognitive Weave has a completely different access pattern (sequential streaming, random graph traversal, immutable provenance, binary tensors, and transactional job state).

### 3.1 Recommended Stack (Zero Heavy Ops, Local-First, Rust-Native)

| Data Type | Recommended Store / Format | Why It Fits Rust + Apple Silicon + 3 Macs |
|---|---|---|
| **Training corpora & token shards** | **Memory-mapped flat binary (`data/*.bin`) + Apache Parquet (Zstd)** | Zero-copy `mmap` (`memmap2`, already in `Cargo.toml`); Parquet gives compact, columnar, deduplicatable raw shards with metadata/licenses |
| **Typed Hypergraph & Semantic Memory** | **Custom compact CSR/SoA binary snapshot (`mmap`) + append-only WAL (JSONL/bincode)** | Sub-microsecond P-core traversal for `Push-PPR`; `u32` IDs; trivially portable across Macs; zero server overhead. (Optional **SQLite** index for fast SQL inspection/filtering by type, modality, date) |
| **Provenance DAG & Belief Ledger** | **SQLite (WAL mode) or append-only Parquet event log** | ACID integrity for evidence/source ancestry, trivial contradiction queries, exact deduplication across the 3 Macs via content hashes |
| **Episodic Memory & Reasoning Traces** | **Append-only Parquet (Zstd) + Rerun `.rrd` exports** | Columnar compression for millions of traces; feeds directly into offline MDL mining, meta-learning analysis, and Cognitive Atlas visualization |
| **Procedural Skill Library (`Pre → Policy → Post`)** | **Git-versioned structured store (JSON/TOML + binary weights)** | Diffable, auditable, rollback-safe; easy for all 3 Macs to share verified skills without silent corruption |
| **Model Checkpoints & Optimizer State** | **Safetensors + `meta.json` (content-addressed)** | Safe zero-copy `mmap` loading in `candle`, atomic write-then-rename so crashes never corrupt checkpoints |
| **Experiment Metrics & Cluster Queue** | **SQLite (`experiments.db`) on Mac 1 + append-only `log.jsonl` per run** | Simple SQL queries comparing ablations, Gates G1–G5, FLOPs-normalized curves, and per-Mac job heartbeats |

*(Optional future upgrade only when >10M+ hyperedges are active: evaluate **redb** or **RocksDB/sled** embedded KV for mutable on-disk hypergraph indices, and **Lance/Qdrant** only if approximate vector search becomes a bottleneck over exact `SE(3)` geodesic distance.)*

### 3.2 Directory Layout (Canonical on Each Mac)

```text
HI/
├── plan.md                   # This execution plan
├── MATH_SPEC.md              # Upgraded equations & Apple Silicon co-design
├── ENGINE.md                 # Runtime/CLI guide
├── src/                      # Rust engine (add modules: provenance, ppr, verifier, mdl_motif, cluster)
├── data/
│   ├── raw_parquet/          # Immutable source shards + license manifests
│   ├── tokens/               # Deduplicated mmap *.bin shards + strict ood_eval.bin
│   └── verifier_suites/      # Deterministic math/physics/code test harnesses
├── memory/
│   ├── canonical/            # Mac 1 read-only snapshots (hypergraph.csr, beliefs.sqlite, skills/)
│   ├── deltas/               # Per-node append-only logs: mac1/, mac2/, mac3/ (never edit cross-node!)
│   └── atlas_traces/         # Immutable reasoning trajectories (.parquet / .rrd)
├── runs/
│   ├── experiments.db        # SQLite index of all runs, gates, ablations, heartbeats
│   ├── ablations/            # Mac 3 ~15M sweep outputs
│   └── <run_id>/             # checkpoint.safetensors, optim.safetensors, config.json, log.jsonl
└── scripts/
    ├── probe_cluster.sh      # Hardware discovery (RAM, P/E cores, Metal BW, crossover)
    └── sync_deltas.sh        # Idempotent rsync of memory/deltas/ and runs/ summaries
```

### 3.3 Data Hygiene & Merge Rules
1. **Strict immutability on `raw_parquet/`, `ood_eval.bin`, and `memory/deltas/mac*/`.**
2. **Every hyperedge/belief entry includes:** `id (sha256)`, `source_node`, `provenance_ancestors[]`, `modality`, `reliability (c_i)`, `t_start`, `t_end`, `verifier_hash` (if verified).
3. **Contradiction preservation:** Merging two incompatible entries never deletes either; it emits a `TENSION` hyperedge referencing both IDs for targeted resolution by Mac 2/3.
4. **No leaked evaluation data:** Hash-deduplicate every training shard and delta log against `ood_eval.bin` and held-out benchmark suites before ingestion.

---

## 4. Definition of Done for This Plan

The project earns a larger compute investment **only** when the 3-Mac cluster demonstrates, with logged reproducible evidence:
1. Full Phase 1 audit + risk-negation report completed and all **Gates G1–G5** green.
2. Parallel `SE(3)` Metal scan + optimizer checkpointing verified faster and lossless on Apple Silicon.
3. All 3 Macs running asynchronously with clean delta merging and zero duplicate-evidence inflation.
4. **Stage C meta-learning result:** an experienced instance learns an **unrelated Domain 2 measurably faster** than a fresh baseline while retaining **$\ge 95\%$** of Domain 1.
