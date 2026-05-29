# Methods

This document describes the methods underlying the **Explainable Graph Neural
Network for Protein–Protein Interaction (PPI) pathway extraction** (`gnn-ppi`).
It records both the components that have been implemented and the components
that are planned. Notation follows the project convention throughout:
`h_v` (node embedding), `W_k`/`B_k` (layer weight matrices), `A_spatial`
(spatially-bounded adjacency), `P_bio` (biological interaction probability),
`c_uv` (edge cost), and `f_n`, `g_n`, `h_n` (A\* evaluation, path, and heuristic
costs).

---

## 1. Problem formulation

Given an undirected PPI network `G = (V, E)` in which each edge `(u, v)` carries
a biological interaction confidence `P_bio(u, v) ∈ (0, 1]`, we seek the most
probable signalling pathway between a source protein `s` and a target protein
`t`. Treating edge confidences as independent, the probability of a path
`P : s → t` is the product of its edge confidences `Π P_bio(u, v)`. Maximising
this product is equivalent to minimising the sum of negative log-confidences,
which converts the problem into a shortest-path search under a non-negative,
additive edge cost.

The method has three stages: (i) construct and spatially constrain the graph,
(ii) learn per-edge biological probabilities with a message-passing GNN, and
(iii) extract the optimal pathway with A\* search and report it in an
interpretable form.

### 1.1 Mathematical contract

The following statements are fixed axioms of the system and are enforced both in
code and in the runtime test suite.

- **Axiom 1 (biological edge cost).**
  `c(u, v) = -ln(P_bio(u, v))`, with `P_bio` floored at `1e-9` before the
  logarithm so the cost remains finite and non-negative.

- **Axiom 2 (A\* evaluation).**
  `f(n) = g(n) + h(n)`, where `g(n)` is the accumulated path cost and `h(n)` is
  a *consistent* heuristic satisfying `h(u) ≤ c(u, v) + h(v)` for every edge and
  `h(t) = 0`.

- **Spatial constraint.**
  `A_spatial = A ∘ M`, the Hadamard (element-wise) product of the adjacency
  matrix `A` and a binary spatial mask `M`.

- **Corollary 6.1 (optimality / duality).**
  With a consistent heuristic, A\* on the spatially-constrained graph `G'`
  returns
  `P* = argmin_{P : s→t} Σ c(u, v) = argmax_{P : s→t} Π P_bio(u, v)`.
  Equivalently, `exp(-Σ c(u, v)) = Π P_bio(u, v)`, a relation asserted at
  runtime in every pipeline run and in the test suite.

---

## 2. Data ingestion and preprocessing (implemented)

### 2.1 IID parsing (`data/iid_parser.py`)

The Integrated Interactions Database (IID) is distributed in heterogeneous
delimited formats with inconsistent column naming. The `IIDParser`:

1. **Detects the delimiter** by inspecting the first line of the file,
   returning a tab separator when a tab is present and a comma otherwise
   (`detect_separator`). This removes the need to specify CSV vs TSV manually.

2. **Resolves columns** through a configurable mapping (`_resolve_columns`).
   A primary `column_map` maps the canonical keys `protein1`, `protein2`,
   `score` to the actual column names in the file; an ordered list of
   `column_map_fallbacks` provides alternative conventions (e.g. `Symbol1` /
   `Symbol2` / `IIDScore`, then `UniprotID1` / `UniprotID2` / `IIDScore`, then
   the identity mapping). The first mapping whose columns are all present is
   selected. If none matches, a `ValueError` is raised that lists the columns
   present versus those expected. The mapping is loaded automatically from the
   project-root `config.yaml` when not passed explicitly.

3. **Normalises** the resolved columns to the internal names `source`,
   `target`, `p_bio`, then drops rows whose score is null or zero and **clips
   `p_bio` to `(1e-9, 1.0]`**. This is one of exactly two places in the system
   where the `(1e-9, 1.0]` clip is applied (the other being the model's edge
   scorer); the floor guard inside the cost function is deliberately separate.

### 2.2 Graph construction (`data/graph_builder.py`)

`GraphBuilder` consumes the normalised edge table and produces three coupled
representations from a single node ordering:

- a `networkx.Graph` with a `p_bio` attribute on each edge, used by the search
  stage;
- a sparse adjacency matrix `A` (`scipy.sparse.csr_matrix`) whose stored values
  are the `p_bio` weights, used by the spatial-mask stage; and
- a PyTorch Geometric `Data` object (`to_pyg`) with `edge_index` (both
  directions), `edge_attr` (raw `p_bio` per directed edge), and `x` (one-hot
  node-identity features as an initial embedding), used by the GNN stage.

A single `node_index` map guarantees that matrix rows, tensor indices, and
graph node IDs are mutually consistent across all three representations.

### 2.3 Deterministic spatial masking (`data/spatial_mask.py`)

`SpatialMask` builds a binary mask `M` and applies the spatial constraint
`A_spatial = A ∘ M` via sparse element-wise multiplication (`apply`). To respect
the requirement that adjacency and mask operations scale to graphs of
`10^6`+ nodes, `M` is constructed and stored sparsely over the existing edge
support rather than as a dense `N × N` array.

The deterministic `build_mask` provides the baseline / fallback mask: with no
tissue specified it returns an all-ones mask (so `A_spatial = A`); with a tissue
specified it logs a warning that tissue-specific filtering is not yet
implemented and still returns the all-ones mask. The **learned** mask that
replaces this stub as the primary spatial constraint is described in §3.4. The
`apply` method is shared by both: the learned gates are thresholded into a
sparse binary `M` (`utils.graph_utils.learned_mask_to_sparse`) and passed to the
same `A_spatial = A ∘ M` Hadamard product. Tissue-aware masks remain future work
(§10).

---

## 3. Graph neural network (implemented)

### 3.1 Biological message passing (`model/message_passing.py`)

A single layer (`BiologicalMessagePassing`, extending PyG `MessagePassing` with
mean aggregation) implements the node update

```
h_v^(k) = σ( W_k · AGGREGATE({ h_u^(k-1) : u ∈ N(v) }) + B_k · h_v^(k-1) )
```

where `W_k` transforms the aggregated neighbour message, `B_k` transforms the
node's own previous embedding, and `σ` is the ReLU activation. When edge weights
are supplied, neighbour messages are scaled by the edge weight during message
construction, allowing confidence-weighted propagation.

### 3.2 Edge scorer (`model/edge_scorer.py`)

`EdgeScorer` maps a pair of final node embeddings `(h_u, h_v)` to an interaction
probability. The concatenated pair passes through a two-layer MLP (hidden width
64), a sigmoid produces a value in `(0, 1)`, and the output is **clamped to
`(1e-9, 1.0]`** — the second and final location of the `P_bio` clip.

### 3.3 Network assembly (`model/gnn.py`)

`PNNGNN` stacks an arbitrary number of message-passing layers (default
`num_layers = 3`, `hidden_dim = 128`; the count is never hardcoded). Its forward
pass returns the tuple `(H, P_bio)`: the node embedding matrix `H ∈ R^{N×d}` and
the per-edge probabilities obtained by applying the edge scorer to every edge in
`edge_index`. `H` subsequently feeds the search heuristic; `P_bio` subsequently
re-weights the search graph. When a learned spatial mask (§3.4) is attached, the
edge weights consumed by every message-passing layer are first multiplied by the
mask gates, so the network operates on `A_spatial = A ∘ M`.

### 3.4 Learned spatial mask (`model/spatial_mask.py`)

`LearnedSpatialMask` is a differentiable `nn.Module` that replaces the
deterministic stub of §2.3 as the primary spatial constraint. For an edge
`(u, v)` it produces a gate

```
m_uv = σ( MLP([ h_u + h_v, h_u ⊙ h_v ]) / temperature )
```

The endpoint summary uses only the symmetric functions `h_u + h_v` and
`h_u ⊙ h_v`, which makes the gate invariant to endpoint order and therefore
guarantees a **symmetric** mask `m_uv = m_vu`, consistent with the undirected
adjacency. The constraint `A_spatial = A ∘ M` is realised at the message-passing
level by scaling each edge weight by its gate, so the GNN's receptive field is
learned rather than fixed. A straight-through `hard` option returns a binary mask
in the forward pass while preserving gradients, and `sparsity_loss` returns the
L1 penalty `mean(M)` used to encourage pruning of spurious interactions.

The mask is trained **jointly** with the GNN: gradients reach the gating MLP both
through the shaped embeddings (the classification objective of §4) and through
the sparsity penalty. At inference the trained gates are thresholded into a
sparse binary `M` and combined with `A` through the same Hadamard `apply`,
yielding the spatially-constrained subgraph `G'` on which A\* runs (§8). Because
the gates are symmetric, the resulting sparse mask and `G'` are symmetric.

---

## 4. Training (implemented)

### 4.1 Objective (`training/trainer.py`)

The edge scorer is trained as a binary edge classifier. **Positive** examples
are edges whose raw IID confidence (stored in `edge_attr`) meets a threshold
`pos_threshold` (default `0.7`); **negative** examples are randomly sampled node
pairs that are not edges, drawn at `neg_ratio` negatives per positive (default
`3`). Labels and the combined training edge index are assembled by
`_build_labels`.

Negative sampling (`_sample_negatives`) draws distinct non-edge pairs with a
bounded number of attempts; when a small graph cannot supply the requested
count, the trainer logs a warning and proceeds with the available non-edges,
which prevents non-termination on toy or dense graphs.

### 4.2 Loss

Binary cross-entropy is implemented directly rather than via `nn.BCELoss` so the
numerical clamping is explicit and auditable, and the learned-mask L1 sparsity
penalty (§3.4) is added when a mask is present:

```
L = -mean( y · log(p) + (1 - y) · log(1 - p) ) + λ · mean(M),
                              p ∈ clamp(P_bio, 1e-7, 1 - 1e-7)
```

where `λ` is `mask_l1` (config `spatial_mask.l1_lambda`) and the penalty term is
zero when no learned mask is attached. The gating MLP therefore receives
gradients from both the classification term (through the shaped embeddings) and
the sparsity term.

### 4.3 Optimisation and checkpoints

Parameters are optimised with **Adam** at learning rate `lr`. Each epoch runs a
forward pass, scores the training edges with the current embeddings, computes
the combined loss, and back-propagates. The trainer logs the epoch, total loss,
BCE term, mean predicted `P_bio` for positive and negative edges separately, and
the mean mask gate, so both class separation and mask sparsity are observable. A
checkpoint (model `state_dict` plus epoch and loss) is written every 10 epochs
(`_save_checkpoint`), and `load_checkpoint` restores weights and logs the
recovered metadata.

On the bundled synthetic data the loss decreases from ≈ `-ln 0.5 ≈ 0.69` to
≈ `2 × 10^-4`, with mean positive `P_bio → 0.9995` and mean negative
`P_bio → 0.0001`, confirming the loop fits and separates the two classes.

---

## 5. Cost and path scoring (implemented)

`search/cost.py` provides the additive cost machinery:

- `biological_cost(p_bio) = -ln(max(p_bio, 1e-9))` — Axiom 1, with the finite
  floor guard;
- `path_cost(path, G) = Σ c(u, v)` over consecutive node pairs; and
- `path_probability(path, G) = Π P_bio(u, v)` over consecutive node pairs.

These two aggregates are the additive and multiplicative sides of Corollary 6.1.

---

## 6. Search (implemented)

### 6.1 Consistent heuristic (`search/heuristic.py`)

`EmbeddingHeuristic` estimates the remaining cost from a node to the target
using the GNN embeddings:

```
h(n) = || phi[n] - phi[t] || / kappa,    h(t) = 0 (exactly)
```

The target value is pinned to exactly `0.0` by an explicit identity check before
any norm is computed, satisfying the `h(t) = 0` requirement of Axiom 2. The
Lipschitz constant `kappa` scales embedding distance into the cost units; a
sufficiently large `kappa` guarantees admissibility and consistency. An unknown
node raises `KeyError`.

### 6.2 A\* search (`search/astar.py`)

`AStarSearch` performs A\* over `G'` with a binary min-heap open list
(`heapq`) keyed by `f_n = g_n + h_n`. Edge costs come from `biological_cost`.
A Python **`set`** serves as the closed list for `O(1)` membership testing, and a
`best_g` map records the best known cost to each node so a node is re-pushed only
when a strictly cheaper path is found. The closed check is performed **on pop**,
so stale heap entries for an already-expanded node are discarded rather than
re-expanded — the canonical correctness condition for heap-based A\*. The number
of expanded nodes is logged; missing endpoints or the absence of any `s → t`
path raise `ValueError`. With a consistent heuristic this yields `P*` per
Corollary 6.1.

---

## 7. Explainability (implemented)

`explainability/pathway_extractor.py` consumes the search output only — it never
re-runs the model. `PathwayExtractor.extract` returns a structured record with
the ordered `nodes`, the per-edge `(u, v, p_bio, cost)` tuples, the `total_cost`
(`Σ c`), the `joint_probability` (`Π P_bio`), and the `length`.
`to_readable` renders the cascade as a human-legible string of the form
`AKT1 (p=0.92) → MTOR (p=0.87) → TP53`. The pipeline additionally logs the
Corollary 6.1 duality (`total_cost`, `joint_probability`, `exp(-total_cost)`)
in every run so the optimality relation is visible in the output.

---

## 8. End-to-end pipeline (implemented)

`main.py` is driven by `config.yaml` and executes: parse IID → build graph and
`A` → build a baseline `A_spatial = A ∘ M` and `G'` → run the GNN forward pass →
(optionally) train and re-run the forward pass → **if the learned mask is
enabled, threshold the trained gates into a sparse `M`, recompute
`A_spatial = A ∘ M`, and rebuild `G'` from it** → write the learned `P_bio` onto
`G'` edges → build the embedding heuristic from `H` → run A\* from `s` to `t` →
extract and report the pathway, including the duality check.

Because a learned mask can in principle prune the only `s → t` route, the
pipeline checks connectivity (`networkx.has_path`) on the masked `G'` and falls
back to the unmasked baseline `G'` with a warning when the endpoints would be
disconnected, so a pathway is always produced. Architecture boundaries are
enforced by module: `data/` performs I/O and preprocessing only, `model/`
contains GNN logic (including the learned mask) only, `search/` contains search
and cost logic only, and `explainability/` consumes search output only.

---

## 9. Software engineering and reproducibility (implemented)

- **Coding standard** (`.cursorrules`): docstrings only (no inline hashtag
  comments), full type annotations, fixed mathematical notation, logging via
  `logging.getLogger(__name__)` rather than printing, and an 88-character line
  limit.
- **Configuration**: a single `config.yaml` parameterises data paths, column
  mapping, model size, search endpoints, the heuristic `kappa`, and training.
- **Dependencies** are pinned in `requirements.txt` (PyTorch, PyTorch Geometric,
  NetworkX, NumPy, SciPy, pandas, PyYAML, scikit-learn, tqdm, pytest).
- **Tests** (`tests/test_invariants.py`): inline, fixture-free tests assert
  the mathematical contract at runtime — cost zero at `P_bio = 1`, positivity,
  the floor guard, finiteness, and the cost/probability duality (Axiom 1 and
  Corollary 6.1); `h(t) = 0`, non-negativity, the `KeyError` contract, and the
  consistency triangle inequality (Axiom 2); identity-mask preservation and
  Hadamard exclusion of masked edges (the spatial constraint); A\* optimality
  against exhaustive enumeration and against NetworkX, non-re-expansion bounded
  by `|V|`, the disconnected-graph `ValueError`, and the closed-on-pop guard;
  the extractor's field contract and duality; and the learned spatial mask —
  gates in `[0, 1]`, symmetry `m_uv = m_vu`, binary straight-through output,
  the `mean(M)` sparsity penalty, differentiability, temperature validation,
  the `A_spatial = A ∘ M` Hadamard relation under all-pass and pruning
  thresholds, and masked-GNN output shapes.

---

## 10. Planned work (to be done)

The following extensions are designed but not yet implemented. They preserve the
mathematical contract of §1.1.

### 10.1 Spatial mask `M`
- **Learned spatial mask — implemented (§3.4).** `M` is parameterised by a
  differentiable, symmetric gating MLP over endpoint features, learned jointly
  with the GNN under an L1 sparsity penalty, with straight-through binarisation
  available. Remaining refinements: a relaxed-Bernoulli / Gumbel-sigmoid sampler
  for stochastic gates, and annealing of the temperature and sparsity weight.
- **Tissue-specific masking — to be done.** Initialise or constrain `M` from
  tissue expression annotations, zeroing edges between proteins not co-expressed
  in the selected tissue, optionally as a prior on the learned gates. The result
  remains `A_spatial = A ∘ M` and stays sparse.

### 10.2 Node features and scale
- Replace one-hot identity features with biologically meaningful inputs
  (sequence embeddings, functional annotations, expression vectors) so the model
  generalises beyond the training graph and the feature matrix no longer grows
  as `N × N`.
- Add neighbour-sampling / mini-batch training (PyG `NeighborLoader`) and GPU
  execution to handle the full `10^6`-edge IID graph.

### 10.3 Heuristic calibration
- Estimate or bound the Lipschitz constant `kappa` from data so admissibility is
  guaranteed rather than assumed, and study the embedding geometry needed for
  consistency. Optionally derive landmark-based or learned heuristics that remain
  provably consistent.

### 10.4 Evaluation and validation
- Define held-out edge splits and report ranking metrics (AUROC / AUPRC) for the
  edge classifier, and validate extracted pathways against curated signalling
  databases (e.g. Reactome, KEGG).
- Benchmark A\* expansion counts and runtime against Dijkstra-equivalent
  baselines to quantify the heuristic's pruning benefit.

### 10.5 Robustness and tooling
- Top-`k` pathway enumeration and confidence intervals on `joint_probability`.
- Caching of intermediate artifacts (parsed graph, trained weights) and a CLI
  with subcommands for parse / train / search.
- Continuous integration running the invariant suite on every change.

---

## 11. Reproducing the pipeline

```bash
pip install -r requirements.txt
python main.py        # parse → (train) → A* → explain, using config.yaml
pytest tests/         # runtime verification of the mathematical contract
```

A small synthetic dataset (`data/iid_sample.csv`) ships with the project so the
full pipeline and the test suite run without external data.
