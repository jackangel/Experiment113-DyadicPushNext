# DyadicShelf LM (DyadicPush Next)

A PyTorch hybrid language model architecture designed to train on consumer GPUs (e.g. 12 GB VRAM) with 2K–8K active sequence windows while scaling long-range context through chunked shelf retrieval and an external Host RAM / GPU-mirrored memory bank.

---

## Architecture Overview

Each `DyadicShelfBlock` combines a hybrid local/shelf attention layer, optional working/external memory modules, a Coherence Write-Gate, and a SwiGLU MLP:

```
x ─▶ RMSNorm ─▶ DyadicShelfAttention (Local Dyadic + Window + Coarse-to-Fine Shelf) ─▶ CoherenceWriteGate ─▶ +
                                                                                                              │
  ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────┘
  ▼
  ├─▶ [Optional] LatentThoughtWorkspace (Causal Read-Before-Write Blackboard, upper layers)
  ├─▶ [Optional] ExternalShelfRetriever (Sparse layers e.g. 3,7 ─▶ ExternalShelfBank)
  ▼
  RMSNorm ─▶ SwiGLU MLP ─▶ CoherenceWriteGate ─▶ + ─▶ out
```

### 1. Local DyadicPush + Sliding-Window Attention (`model.py`)
- **Dyadic Octaves**: Causal depthwise 1D convolution (`kernel_size=4`) combined with exponentially spaced causal shifts ($\Delta_k = 2^k$, optionally capped at `max_local_stride`, e.g. `128`).
- **Dense Local Window**: Optional causal blockwise sliding-window attention (`local_window=256`) using `F.scaled_dot_product_attention` with RoPE (`use_rope=True`) so positional encoding has no fixed sequence-length table limit.

### 2. Two-Stage Internal Shelf Retrieval (`model.py`)
Context beyond the local window within the active sequence is partitioned into chunks of `chunk_size=64` tokens:
- **Stage 1 (Coarse Routing)**: Each chunk is summarized via salience-weighted + max pooling into a `map_dim=32` landmark vector. Sub-blocks (`G = C // 2`) causally select `top_k=4` past chunks using `hybrid_anchor_shelf` routing (previous chunk + anchor chunk `0` + best content match + dispersed exploration).
- **Stage 2 (Fine Attention)**: Selected chunks' uncompressed RoPE-rotated keys and values are gathered for exact dot-product attention, fused with the local branch via a learned per-head sigmoid gate.

### 3. Coherence Kernel (`CoherenceWriteGate` in `model.py`)
A low-rank (`rank=16`) state-conditioned write gate applied to attention and MLP residual updates:
- Computes $f = \sigma(W_{\mathrm{dn}}(W_{\mathrm{up},\Delta}\Delta + W_{\mathrm{up},x}\mathrm{RMSNorm}(x)) + b_{\mathrm{init}})$ and writes $x + f \odot \Delta$.
- Initialized near-open (`bias=+4.0`, $\sigma(4) \approx 0.982$) and regularized during training with an $L_1$ write penalty (`coherence_laziness_lambda=1e-4`) so channels prune selectively without hurting early gradient flow.

### 4. Dual Memory System (`hierarchical_memory.py`, `external_shelf_store.py`)
- **Working Memory (`LatentThoughtWorkspace`)**: `16` latent thought slots (`dim=64`) on upper layers using **causal read-before-write** over `512`-token blocks (tokens in block $b$ only read thoughts accumulated from blocks $< b$, preventing future-token leakage during parallel training).
- **External Persistent Memory (`ExternalShelfBank` + `ExternalShelfRetriever`)**: Stores up to `1M` 64-token chunks (`64M` tokens) in Host RAM (with an incremental GPU key/token cache for fast CUDA search).
  - During training, high-perplexity chunks (`loss > 4.5` nats) can be written online (`consolidate_surprisal_chunks`).
  - During inference, `min_sim` gating (`0.68`) attenuates low-similarity retrievals so unrelated stored chunks do not pollute local generation.

---

## Honest Scope & Limitations

- **Long-Context Scaling via Retrieval, Not Raw 1M-Token Attention**: The active forward window is bounded by `max_seq_len` (e.g. `2048`) because internal coarse routing is $O(N_C^2)$ in chunk count. Context beyond `max_seq_len` is handled by **temporarily spilling overflow tokens into `ExternalShelfBank`** (or loading a `--context_file`), with `reserved` top-k slots (`3` spilled/session + `1` persistent) prioritized over background shelves and automatically cleared when generation ends.
- **Autoregressive Generation**: `generate()` / `predict.py` does not currently implement a recurrent/KV state cache, so each generated token runs a forward pass over the active window (`<= max_seq_len`).
- **Pretraining Scale**: Quality depends heavily on training tokens, dataset mix, and learning-rate schedule; architectural features alone do not replace sufficient pretraining.

---

## Files Included

| File | Purpose |
| :--- | :--- |
| `model.py` | `DyadicShelfConfig`, `DyadicShelfLM`, `DyadicShelfAttention`, `CoherenceWriteGate`, `chunked_cross_entropy` |
| `hierarchical_memory.py` | `SurprisalMemoryGate`, `LatentThoughtWorkspace`, `ModernHopfieldMemoryBank`, `HolographicEpisodicMemory` |
| `external_shelf_store.py` | `ExternalShelfBank`, `ExternalShelfRetriever`, ephemeral `temporary_shelves()`, `consolidate_surprisal_chunks` |
| `dataset_mixer.py` | Streaming multi-dataset Parquet mixer with resume-safe consumption ledger |
| `val_eval.py` | Deterministic hash-split held-out validation evaluator |
| `tokenizer.py` | BPE (`tokenizers`) and character-level tokenizer wrappers |
| `train.py` | Training CLI (legacy text mode & mixed Parquet streaming, `bfloat16` AMP, activation checkpointing) |
| `predict.py` | Interactive chat & CLI text generation (with `--shelf_bank` and ephemeral `--context_file`) |
| `requirements.txt` | Python dependencies (`torch`, `numpy`, `tokenizers`, `pyarrow`) |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train

**Quick single-file training (`input.txt`):**
```bash
python train.py --data input.txt --vocab_size 8000 --dim 384 --hidden_dim 1024 --num_layers 6 --num_heads 6 --seq_len 1024 --max_steps 5000 --checkpoint_dir checkpoints
```

**Production multi-dataset Parquet training (12 GB GPU, ~120M params):**
```bash
python train.py \
  --datasets "FineWeb=/path/to/FineWeb:0.55" "ThePile=/path/to/ThePile:0.25" "Wikipedia=/path/to/wiki:0.05" "GitHubCode=/path/to/code:0.10" "OpenWebMath=/path/to/math:0.02" "Gutenberg=/path/to/gutenberg:0.03" \
  --text_column "wiki=text,code=content" \
  --vocab_size 32000 \
  --dim 768 --hidden_dim 2048 --num_layers 9 --num_heads 12 \
  --seq_len 2048 --chunk_size 64 --top_k 4 --map_dim 32 \
  --routing_mode hybrid_anchor_shelf --max_local_stride 128 \
  --use_rope --rope_theta 10000 --local_window 256 --use_salience_landmarks \
  --use_coherence_kernel --coherence_gate_rank 16 --coherence_laziness_lambda 0.0001 \
  --use_thought_blackboard --thought_slots 16 --thought_dim 64 --thought_delib_steps 1 --memory_abstract_layers 2 --memory_gate_bias -2.0 \
  --use_external_shelf_bank --external_bank_size 1000000 --external_bank_top_k 4 --external_bank_layers "3,7" --external_bank_min_sim 0.68 \
  --batch_size 2 --grad_accum 4 --grad_checkpoint_layers 3 \
  --lr 3e-4 --min_lr 3e-5 --warmup_steps 500 --max_steps 300000 \
  --val_fraction 0.02 --val_interval 500 --checkpoint_dir checkpoints
```

### 3. Chat / Generate (`predict.py`)

**Interactive chat:**
```bash
python predict.py --checkpoint checkpoints/checkpoint_model.pt
```

**Single prompt with temporary long-document context (not saved to disk):**
```bash
python predict.py \
  --checkpoint checkpoints/checkpoint_model.pt \
  --context_file my_long_document.txt \
  --prompt "Summarize the main findings:" \
  --max_tokens 200 \
  --repetition_penalty 1.1
```
