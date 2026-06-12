# CMTIP — Cross-Model Tensor Interoperability Protocol

**LLM-Native Language: models communicate directly in embedding space, bypassing text tokens.**

[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://python.org)
[![Tests](https://img.shields.io/badge/tests-passing-brightgreen)]()
[![License](https://img.shields.io/badge/license-MIT-green)]()

## What It Is

Current AI-to-AI communication goes through text:
```
Model A (thinking in ℝ^384) → text tokens → Model B (translates back to ℝ^768)
```

This roundtrip loses precision, confidence, and nuance — continuous thought compressed through discrete human language tokens.

CMTIP replaces text with **direct tensor exchange**:
```
Model A → embedding vector v ∈ ℝ^384 → W_{A→B} projection → v' ∈ ℝ^768 → Model B
```

Models speak their native language: continuous vectors with geometric operations.

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      CMTIP Bus (gRPC :50051)                  │
│                                                               │
│  ┌──────────┐   W_{A→B} (OLS/CCA/MLP)   ┌──────────┐       │
│  │ Model A  │──────────────────────────>│ Model B  │       │
│  │ d = 384  │<──────────────────────────│ d = 768  │       │
│  └──────────┘   W_{B→A}                 └──────────┘       │
│       │                                         │            │
│       │    ┌───────────────────┐                │            │
│       └───>│ Concept Vocabulary│<───────────────┘            │
│            │ (182 auto-learned │                              │
│            │  concepts + 8 ops)│                              │
│            └───────────────────┘                              │
│                                                               │
│  Penalty Loop: A → B → entropy > 0.7 → B sends mask back → A │
│                                                               │
│  ▸ WebSocket :8765 — live model-to-model streaming            │
│  ▸ Semantic Memory — compress conversation context            │
│  ▸ Self-Improving Bus — learns from every exchange            │
└──────────────────────────────────────────────────────────────┘
```

## Quick Start

```bash
git clone https://github.com/lesterppo/cmtip
cd cmtip
python3 -m venv .venv && source .venv/bin/activate
pip install sentence-transformers grpcio grpcio-tools websockets numpy

# Verify
python3 cmtip.py

# Start the bus
python3 cmtip_server.py --port 50051 &

# Use the tools
python3 cmtip_tools.py --host localhost:50051 status
python3 cmtip_tools.py --host localhost:50051 send analyst-model "deployment failing" \
    --concepts '{"urgent":0.9,"technical":0.7}'
```

## Core Concepts

### Tensor Packet
The atomic unit of communication — replaces a chat "message":
```python
packet = TensorPacket(
    source_id="MiniLM", target_id="MPNet",
    tensor=np.array([...]), shape=(768,),
    concept_tags=["urgent", "technical"],
    confidence=0.95
)
```

### Cross-Model Adapter
Learned projection between two embedding spaces:
```python
adapter = CrossModelAdapter(source_dim=384, target_dim=768)
adapter.fit(source_vectors, target_vectors)  # OLS training
projected = adapter.project(source_vector)    # ℝ^384 → ℝ^768
```

### Concept Vocabulary
182 auto-learned concepts with 8 compositional grammar operators:
```python
vocab.AND("urgent", "technical")          # semantic conjunction
vocab.NOT("urgent")                        # negation
vocab.blend("hot", "cold", alpha=0.3)      # continuous interpolation
vocab.analogy("hot", "cold", "warm")       # "hot is to cold as warm is to ?"
```

### Penalty Feedback
Bidirectional error correction — when B can't understand A's tensor:
```python
B_input = A_output ⊙ exp(-λ · H_B)  # Hadamard product mask
```

### Semantic Memory
Store facts as tensors, recall by similarity — saves context window space:
```python
memory.remember("User is on PostgreSQL 16, AWS RDS")
memory.recall("what database version")
# → "User is on PostgreSQL 16, AWS RDS" (sim=0.89, saves ~50 tokens)
```

## API — 16 LLM-Callable Tools

All available via `cmtip_tools.py`:

| Tool | Description |
|------|-------------|
| `cmtip_status()` | Bus health — models, adapters, messages |
| `cmtip_send(target, text, concepts)` | Send tensor thought |
| `cmtip_decode(tensor, shape)` | Decode tensor → concepts + interpretation |
| `cmtip_blend(a, b, alpha)` | Spherical interpolation between concepts |
| `cmtip_list_concepts()` | List all 182 concepts with types |
| `cmtip_emit_hidden_state(text)` | Emit LLM hidden state as tensor (proxy) |
| `cmtip_auto_label_concepts()` | Auto-label clusters by nearest PCA axis |
| `cmtip_clarify(target, text, concepts)` | Iterative send→penalty→adjust→resend |
| `cmtip_apply_penalty_mask(tensor, entropy)` | Hadamard mask suppression |
| `cmtip_store(key, tensor)` | Store tensor in working memory |
| `cmtip_recall(key)` | Recall stored tensor |
| `cmtip_forget(key)` | Remove from memory |
| `cmtip_memory_status()` | Show working memory state |
| `cmtip_remember(text, importance)` | Store fact in semantic memory |
| `cmtip_recall_fact(query, k)` | Recall by similarity |
| `cmtip_memory_summary()` | Semantic memory bank status |

## Benchmarks

### Cross-Model Alignment (MiniLM → MPNet, novel held-out pairs)

| Method | cos_sim | Notes |
|--------|---------|-------|
| Text direct (upper bound) | 0.99 | Same text in both spaces, no adapter |
| Linear OLS (500 pairs) | 0.50 | **Plateaus here** — more data doesn't help |
| CCA rank=64 | 0.68 | Better generalization but lower ceiling |
| MLP-256 Adam | 0.51 | +0.01 over OLS |
| Same-family (MiniLM→MiniLM) | **0.87** | Viable for production |

### Service Throughput
- **585 msg/s** through gRPC
- **1.2 ms** median latency
- **3,124× faster** than re-embedding text (27µs vs 85ms)

### Self-Improvement
- Hebbian online updates: < +0.01 improvement over 285 exchanges
- Concept reinforcement: tracks which concepts succeed/fail
- Routing optimization: learns best target per concept domain

## Project Structure

```
cmtip/
├── cmtip.py                  Core protocol + adapters + V2 wire + router
├── cmtip_server.py           gRPC bus server
├── cmtip_client.py           gRPC client + CLI
├── cmtip_websocket.py        WebSocket streaming server
├── cmtip_tools.py            16 LLM-callable tools (P0-P3 + memory)
├── cmtip_memory.py           Semantic memory + context compression
├── cmtip_learn.py            Self-improving bus (online learning)
├── cmtip_service.proto       gRPC service definition (8 RPCs)
│
├── real_backends.py          Sentence-transformer + OpenAI backends
├── dual_model_bridge.py      Real 2-model tensor conversation
├── auto_vocab_v2.py          182 concepts + 8 compositional operators
├── benchmark.py              Text vs tensor comparison
├── explore_ceiling.py        Data scale + nonlinear ceiling exploration
├── generate_sft.py           SFT dataset generator (200 samples)
│
├── train_cca.py              Low-rank CCA alignment
├── train_large.py            Large-scale adapter training
├── efficiency_analysis.py    Token efficiency analysis
│
├── data/
│   └── training_pairs.json   3,999 aligned sentence pairs
│
└── SPEC.md                   Protocol specification
```

## Requirements

- Python 3.10+
- `sentence-transformers` (for real embedding backends)
- `grpcio`, `grpcio-tools` (for gRPC service)
- `websockets` (for streaming)
- `numpy`

```bash
pip install sentence-transformers grpcio grpcio-tools websockets numpy
```

## Related

- **[hmtl-kernel](https://github.com/lesterppo/hmtl-kernel)** — Hardware-Mapped Tensor Language: Rust kernel with real Linux telemetry, FP8, CXL memory, zero-branch dispatch

## License

MIT
