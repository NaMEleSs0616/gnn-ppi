# GNN-PPI: Explainable GNN for Protein–Protein Interaction Pathways

An explainable Graph Neural Network (GNN) pipeline for protein–protein
interaction (PPI) network analysis. The system ingests the Integrated
Interactions Database (IID), constructs a spatially-constrained subgraph via a
learned mask, runs message-passing GNN layers to produce biological probability
weights on edges, and extracts optimal signalling pathways using A\* search with
a consistent heuristic.

## Mathematical foundation

**Edge cost function**

```
c(u, v) = -ln(P_bio(u, v)),   P_bio ∈ (0, 1]
```

**GNN node embedding update (message passing)**

```
h_v^(k) = σ( W^(k) · AGGREGATE({ h_u^(k-1) : u ∈ N(v) }) + B^(k) · h_v^(k-1) )
```

**Spatially-bounded adjacency matrix**

```
A_spatial = A ∘ M    (Hadamard product of adjacency A and binary spatial mask M)
```

**A\* evaluation function**

```
f(n) = g(n) + h(n),   h consistent: h(u) ≤ c(u, v) + h(v),  h(t) = 0
```

**Optimality guarantee**

A\* on `G'` with a consistent heuristic finds:

```
P* = argmin_{P: s→t} Σ c(u, v) = argmax_{P: s→t} Π P_bio(u, v)
```

## Project structure

```
gnn-ppi/
├── .cursorrules
├── requirements.txt
├── README.md
├── config.yaml
├── data/
│   ├── __init__.py
│   ├── iid_parser.py        # IID CSV/TSV parsing → edge table
│   ├── graph_builder.py     # NetworkX graph + sparse A + PyG Data
│   └── spatial_mask.py      # Binary spatial mask M and A_spatial
├── model/
│   ├── __init__.py
│   ├── message_passing.py   # BiologicalMessagePassing layer
│   ├── gnn.py               # PNNGNN (stacked layers + edge scoring)
│   └── edge_scorer.py       # MLP producing P_bio per edge
├── search/
│   ├── __init__.py
│   ├── cost.py              # c(u, v), path cost, path probability
│   ├── heuristic.py         # EmbeddingHeuristic (consistent h)
│   └── astar.py             # AStarSearch over G'
├── explainability/
│   ├── __init__.py
│   └── pathway_extractor.py # Structured + readable pathway summaries
├── training/
│   ├── __init__.py
│   └── trainer.py           # BCE edge-classification training loop
├── utils/
│   ├── __init__.py
│   └── graph_utils.py       # Tensor ↔ graph bridging helpers
├── tests/
│   ├── __init__.py
│   └── test_invariants.py   # Runtime tests of the math contract
└── main.py                  # End-to-end pipeline entry point
```

## Installation

```bash
pip install -r requirements.txt
```

PyTorch Geometric may require platform-specific wheels. See the
[official installation guide](https://pytorch-geometric.readthedocs.io/).

## Usage

Edit `config.yaml` to point at your IID file and choose a source/target pair,
then run:

```bash
python main.py
```

A small synthetic dataset (`data/iid_sample.csv`) is included so the pipeline
runs end-to-end out of the box.

### Column mapping for real IID files

Real IID exports use varied column names. Configure the resolver in
`config.yaml` under `column_map` (primary) and `column_map_fallbacks` (ordered
alternatives). The parser auto-detects CSV vs TSV and tries each mapping in turn,
renaming the matched columns to the internal `source`, `target`, `p_bio`.

### Training

Enable supervised training in `config.yaml` under the `training` section. The
`Trainer` fits the edge scorer with binary cross-entropy: high-confidence IID
edges (`p_bio_raw >= pos_threshold`) are positives and randomly sampled
non-edges are negatives. Checkpoints are written every 10 epochs to
`checkpoint_dir`.

### Tests

Run the runtime invariant suite (covering Axiom 1, Axiom 2 and Corollary 6.1)
from the project root:

```bash
pytest tests/
```

## Architecture boundaries

- `data/` — I/O and preprocessing only.
- `model/` — GNN layers only.
- `search/` — A\* and cost functions only.
- `explainability/` — consumes search output only.
