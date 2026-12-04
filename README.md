# DyadicPush Next (DyadicShelf LM): Hybrid Multi-Million Token Architecture

[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Context](https://img.shields.io/badge/Inference-Multi--Million%20Tokens-brightgreen.svg)]()
[![Training](https://img.shields.io/badge/Training-8K%20Single--GPU-blueviolet.svg)]()

**DyadicPush Next (DyadicShelf LM)** is a hybrid language model architecture engineered to **train efficiently on 8K context on a single GPU** while enabling **multi-million token context retrieval during inference** with bounded memory.

It unifies two architectural breakthroughs:
1. **Local DyadicPush Engine ($O(T \log_2 T)$)**: Multi-scale forward geometric packet routing over exponential octave strides ($2^k$), coupled with causal 1D depthwise convolution and dense causal sliding-window attention for smooth local syntax.
2. **Two-Stage Uncompressed Shelf Memory**: Historical tokens are partitioned into discrete shelves ($C = 64$). A low-dimensional holographic landmark projection (`map_dim = 32`) coarsely routes queries to the top-$K$ most relevant shelves, retrieving their **uncompressed raw keys and values** for exact fine attention with differentiable coarse score boosting.

---

## 🎯 The Scaling Dilemma & The DyadicShelf Solution

| Metric / Feature | Standard Causal Transformer | DyadicPush V2 (DyadicShelf) |
| :--- | :--- | :--- |
| **Attention Compute** | $O(T^2)$ quadratic explosion | **$O(T \log_2 T)$ local + $O(K \cdot C)$ global** |
| **KV-Cache at 4M Tokens** | $> 120\text{ GB}$ (Instant GPU OOM) | **Landmark index in VRAM; uncompressed raw shelves pulled on demand** |
| **Single-GPU 8K Training** | Memory-intensive, slow quadratic steps | **Fast, sub-quadratic steps with chunked cross-entropy** |
| **Inference Step Latency** | Slows down continuously ($O(T)$) | **Sub-millisecond retrieval ($O(\log_2 W + K \cdot C)$)** |
| **Long-Range Recall** | Diluted across thousands of soft weights | **Exact uncompressed attention over selected historical shelves** |
| **Positional Encoding** | Hard-capped context windows (learned tables) | **Relative RoPE on attention sites (unbounded context extension)** |

---

## 🧠 Architectural Overview

```
                          Input Sequence Tokens
                                    │
        ┌───────────────────────────┴───────────────────────────┐
        ▼                                                       ▼
 ┌─────────────────────────────────────────┐   ┌─────────────────────────────────────────┐
 │         Local DyadicPush Engine         │   │        Two-Stage Shelf Memory           │
 │  • Causal 1D Depthwise Conv (kernel=4)  │   │  • Discrete shelves of C=64 tokens      │
 │  • Exponential Octave Strides (2^k)     │   │  • Dual-pooled landmarks (mean + max)   │
 │    capped at max_local_stride (e.g. 128)│   │  • Coarse cosine routing (map_dim = 32) │
 │  • Dense Sliding Window (W=256 tokens)  │   │  • Top-K uncompressed raw K/V gather    │
 │  • Mailbox routing: O(T log2 T)         │   │  • Differentiable coarse boost (0.2)    │
 └────────────────────┬────────────────────┘   └────────────────────┬────────────────────┘
                      │                                             │
                      │        ┌────────────────────────────┐       │
                      └───────►│   Adaptive Gated Fusion    │◄──────┘
                               │   g = sigmoid(W_gate(x))   │
                               └─────────────┬──────────────┘
                                             ▼
                                     Linear Projection
                                             │
                                  ┌──────────┴──────────┐
                                  ▼                     ▼
                       Optional Unitary Drift   Optional Coherence Gate
                       (Cyclic dim permutation) (Low-rank state filter)
                                  │                     │
                                  └──────────┬──────────┘
                                             ▼
                                     Residual + SwiGLU
```

### 1. Local DyadicPush Engine
Within the active context window, tokens broadcast forward along dyadic geometric strides:
$$\Delta_k = 2^k \quad \text{for } k \in \{0, 1, 2, \dots\}, \quad \text{where } 2^k \le S_{\max}$$

- **Exponential Octaves**: Every token pushes its state into future tokens' mailboxes at strides of $[1, 2, 4, 8, 16, 32, 64, 128]$.
- **Local Reach Cap (`--max_local_stride 128`)**: Capping the local dyadic reach ensures that context beyond 128 tokens is reachable *only* through shelf retrieval. Without this cap, the local path sees the whole training window, causing the retrieval gate to collapse (~0.24) and fail needle recall.
- **Dense Sliding-Window Attention (`--local_window 256`)**: Adds a dense causal sliding-window attention ("stride-0 dense octave") over the last $W$ tokens using blockwise/banded chunking ($O(T \cdot 2W)$), providing smooth local soft-aggregation alongside the sparse dyadic mailbox.
- **Causal 1D Depthwise Conv ($k=4$)**: Provides local inductive bias for immediate adjacent n-grams.

### 2. Two-Stage Uncompressed Shelf Memory
For long-distance associative recall across millions of tokens:
- **Shelf Partitioning**: Past keys and values are grouped into discrete shelves of chunk size $C = 64$.
- **Stage 1 (Coarse Routing)**: Each shelf is summarized via dual-pooling ($\text{mean} + \text{max}$) preserving both ambient semantic theme and sharp focal keyword spikes:
  $$\mathbf{k}_{\mathrm{summary}} = [\mathrm{salience\_mean}(\mathbf{k}_c), \;\max(\mathbf{k}_c)] \in \mathbb{R}^{2 \cdot d_h}$$
  When salience pooling is enabled (`--use_salience_landmarks`, optimal default), attention-pooled centroids ($Q_{\text{sal}}, K_{\text{sal}}$) weight high-information tokens in shelf landmarks rather than uniform averaging.
  Learned holographic lenses project summaries into a compact landmark space (`map_dim = 32`):
  $$\mathbf{k}_{\mathrm{lm}} = \mathrm{normalize}(\mathbf{W}_k \mathbf{k}_{\mathrm{summary}}), \quad \mathbf{q}_{\mathrm{lm}} = \mathrm{normalize}(\mathbf{W}_q \mathbf{q}_{\mathrm{summary}})$$
  Causal dot-product with cosine temperature identifies the top-$K$ relevant past shelves ($K=4$).
- **Stage 2 (Fine Attention)**: Rather than attending to blurry, lossy summary vectors, the model gathers the **uncompressed, raw keys and values** of the selected $K$ shelves ($K \times C = 256$ tokens) and computes exact full-precision dot-product attention:
  $$\mathbf{A}_{\mathrm{fine}} = \frac{\mathbf{q}_c \mathbf{k}_{\mathrm{sel}}^T}{\sqrt{d_h}} + 0.2 \cdot \mathbf{s}_{\mathrm{coarse}}$$
  The differentiable coarse boost allows gradients to flow directly from language modeling loss into the coarse routing lenses.
- **Remainder Token Handling**: During autoregressive generation when sequence length $T$ is not an exact multiple of $C$, the trailing remainder tokens query existing chunk landmarks to retrieve top-$K$ shelves without padding artifacts.

### 3. Rotary Position Embeddings (RoPE)
Instead of learned absolute position tables (which impose a hard context-length ceiling), relative **RoPE** is applied on the dot-product attention sites:
- Local sliding-window attention.
- Shelf fine attention (retrieved keys carry their true positions calculated via `shelf_id * C + offset`).
- Unbounded relative distance scaling via `--rope_theta` (extensible via NTK/YaRN scaling during inference).

### 4. Adaptive Gated Fusion
A per-head learnable sigmoid gate dynamically balances local syntactic dependencies with long-range episodic shelf recall:
$$\mathbf{g} = \sigma(\mathbf{W}_{\mathrm{gate}} \mathbf{x})$$
$$\mathbf{y} = (1 - \mathbf{g}) \odot \mathbf{y}_{\mathrm{local}} + \mathbf{g} \odot \mathbf{y}_{\mathrm{shelf}}$$

### 5. Coherence Kernel (Write-Gating & Laziness Regularization)
To prevent residual state drift and enforce selective, coherent memory updates:
- **Low-Rank State Filtering**: Each residual sub-block (attention or MLP) produces a candidate update $\Delta$. Before writing into the residual stream, a bottleneck low-rank gate computes token- and channel-wise write admission:
  $$f = \sigma\left(\mathbf{W}_{\mathrm{dn}} \left(\mathbf{W}_{\mathrm{up},\delta} \Delta + \mathbf{W}_{\mathrm{up},x} \mathrm{RMSNorm}(\mathbf{x})\right) + b_{\mathrm{init}}\right)$$
  $$\mathbf{x}_{\mathrm{out}} = \mathbf{x}_{\mathrm{in}} + f \odot \Delta$$
- **Gentle Open Initialization**: With $b_{\mathrm{init}} = +4.0$ and $\mathbf{W}_{\mathrm{dn}} = 0$, the gate begins $\approx 98.2\%$ open, preserving baseline gradient flow from step 0.
- **RMSNorm Residual State Conditioning**: Empirically validated to achieve dynamic, token-dependent write admission (closing $\approx 9.4\%$ of inactive residual channels) while lowering perplexity compared to delta-only gating.
- **$L_1$ Laziness Regularization (Training Only)**: Penalizes noisy or superfluous residual modifications:
  $$\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{task}} + \lambda \cdot \mathbb{E}\left[|f \odot \Delta|\right]$$
  During validation and inference, pure cross-entropy is evaluated. Optimal weight is $\lambda = 10^{-4}$.
- **Configurable Targets**: Write-gating can be applied to attention only (`--coherence_gate_targets attn`), MLP only (`mlp`), or both (`both`).

### 6. Unitary Coordinate Drift (Subspace Symmetry Breaking)
To prevent hidden representations from collapsing into degenerate coordinate subspaces across deep layer stacks:
- **Zero-Parameter Cyclic Rolling**: Systematically rolls feature dimension coordinates before each sublayer and inverts the rotation upon exit using `torch.roll`:
  $$\mathbf{x}_{\text{sublayer}} = \mathrm{roll}(\mathbf{x}, +s_l), \quad \Delta = \mathrm{Sublayer}(\mathrm{RMSNorm}(\mathbf{x}_{\text{sublayer}})), \quad \Delta = \mathrm{roll}(\Delta, -s_l)$$
- **Shift Modes (`--unitary_drift_mode`)**:
  - `head`: Shifts by $l \cdot d_{\text{head}} \pmod d$, aligning coordinate rotation with multi-head boundaries.
  - `half_head`: Shifts by $l \cdot (d_{\text{head}} // 2) \pmod d$ for finer-grained inter-head mixing.
  - `sublayer`: Staggers attention and MLP sublayers independently with distinct cyclic offsets ($2l \cdot \text{half\_dim}$ vs $(2l+1) \cdot \text{half\_dim}$).
- **Zero Compute/Parameter Overhead**: Adds 0 learnable parameters and introduces negligible memory roll latency. Enabled via `--use_unitary_drift`.

---

## 📊 Why 8K Training Enables Multi-Million Token Inference

Training directly on 4 million tokens in a single batch is impossible on consumer GPUs due to activation memory requirements. DyadicPush V2 decouples training length from inference capacity:

1. **Training (2,048 to 8,192 Context)**:
   - The model learns both local dyadic octave routing and the semantic landmark projection matrices on 2K–8K sequences.
   - Sliced `chunked_cross_entropy` (chunk size 2048) prevents logit VRAM spikes on large vocabularies (e.g. 32,000 tokens).
   - Short-window curriculum (`--short_window_prob 0.15`, candidate lengths `256, 1024`) teaches the gate to output low $g$ when few/no shelves exist, stabilizing short-prompt inference.
2. **Inference (1M to 4M Context)**:
   - At $T = 4{,}000{,}000$ tokens with chunk size $C = 64$, there are $62,500$ shelves.
   - Each shelf is indexed by a compact 32-dimensional landmark vector.
   - Coarse dot-product across 62,500 landmarks takes $<0.1\text{ ms}$ on modern GPUs.
   - Top-$K$ raw shelves are retrieved on demand from host RAM/NVMe into GPU memory for exact uncompressed attention.

---

## 📁 Repository Structure

```
dyadic_pushv2/
├── model.py           # Complete DyadicShelfLM, DyadicShelfAttention, SwiGLU & RMSNorm
├── tokenizer.py       # Subword BPE tokenizer with automatic ByteLevel decoding
├── dataset_mixer.py   # Multi-dataset Parquet streaming, lookahead buffer & completed ledger
├── val_eval.py        # Held-out validation from hash-partitioned Parquet files
├── train.py           # Training pipeline (single-file or multi-dataset Parquet streaming)
├── predict.py         # Text generation CLI with streaming and repetition penalty
├── howtotrain.txt     # Recommended training commands, recipes, and clean-run rules
├── input.txt          # Default training corpus for quick single-file training
├── requirements.txt   # Dependencies (torch, numpy, tokenizers, pyarrow)
└── README.md          # Complete architectural specification & documentation
```

---

## 🚀 Training

### 1. Production Multi-Dataset Parquet Streaming
Stream large Parquet datasets without loading entire corpora into RAM. This is the recommended recipe from [howtotrain.txt](howtotrain.txt):

```bash
python train.py ^
  --datasets "FineWeb=I:\Datasets\FineWeb\2024:0.4493" ^
             "ThePile=I:\Datasets\ThePile:0.2457" ^
             "Wikipedia=I:\Datasets\wikipedia_20231101.en:0.0104" ^
             "GitHubCode=I:\Datasets\github-code_data:0.2584" ^
             "OpenWebMath=I:\Datasets\OpenWebMath:0.0248" ^
             "Gutenberg=I:\Datasets\Gutenberg-BookCorpus-Cleaned-Data-English_data:0.0114" ^
  --text_column "wiki=text,code=content" ^
  --vocab_size 32000 ^
  --dim 768 --hidden_dim 2048 --num_layers 9 --num_heads 12 ^
  --seq_len 2048 --chunk_size 64 --top_k 4 --map_dim 32 ^
  --max_local_stride 128 ^
  --use_rope --rope_theta 10000 --local_window 256 ^
  --use_salience_landmarks ^
  --use_coherence_kernel ^
  --coherence_gate_rank 16 ^
  --coherence_laziness_lambda 0.0001 ^
  --coherence_gate_targets both ^
  --coherence_gate_bias 4.0 ^
  --coherence_state_conditioned ^
  --coherence_state_norm ^
  --no-use_unitary_drift ^
  --short_window_prob 0.15 --short_window_lens 256,1024 ^
  --batch_size 2 --grad_accum 8 --gsci --gsci_shards 4 ^
  --lr 3e-4 --min_lr 3e-5 --warmup_steps 500 ^
  --max_steps 1000000 ^
  --save_interval 10000 ^
  --stats_interval 500 ^
  --val_fraction 0.02 --val_interval 500 --val_batches 4 ^
  --checkpoint_dir checkpoints_32k
```

#### Key Production Options:
- **`--max_local_stride 128`**: Caps dyadic local reach to 128 tokens; forces gradient pressure onto the coarse shelf-retrieval pathway.
- **`--local_window 256`**: Enables dense causal sliding-window attention over the last 256 tokens.
- **`--use_rope --rope_theta 10000`**: Relative position embeddings on sliding-window and fine shelf attention; prevents repetition loops without imposing a context ceiling.
- **`--gsci --gsci_shards 4`**: Gradient Sign Chaos Injection ($g = \text{mean} - \lambda \cdot \text{var} \cdot \text{sign}(\text{mean})$) across micro-batch groups to regularize training.
- **`--val_fraction 0.02`**: Deterministic MD5 hash file partitioning in [val_eval.py](val_eval.py); guarantees validation files are never trained on.
- **`--completed_log` & Ledger**: Tracks completed Parquet files to prevent token recycling and memorization across restarts.

### 2. Quick Single-File Training (e.g. `input.txt`)
Train a lightweight model on a single text file:
```bash
python train.py --data input.txt --seq_len 2048 --batch_size 2 --max_steps 3000 --checkpoint_dir checkpoints
```

---

## ⚡ Inference & Text Generation

Run text generation using [predict.py](predict.py):

#### Single Prompt:
```bash
python predict.py --checkpoint checkpoints_32k/checkpoint_model.pt --prompt "The fundamental theorem of calculus states that" --max_tokens 150 --repetition_penalty 1.15
```

#### Interactive Terminal Session:
```bash
python predict.py --checkpoint checkpoints_32k/checkpoint_model.pt
```

#### Generation Parameters:
- `--temperature <float>`: Softmax temperature (default: `0.8`).
- `--top_k <int>`: Top-k vocabulary truncation (default: `50`).
- `--top_p <float>`: Nucleus sampling threshold (default: `0.9`).
- `--repetition_penalty <float>`: Multiplicative penalty on tokens already in context (e.g. `1.1` to `1.2` to eliminate loops).

---

## 📜 License
This project is licensed under the MIT License.
