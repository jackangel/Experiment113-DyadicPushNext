"""
model.py - DyadicPush V2: DyadicPush + Two-Stage Shelf Retrieval LM
===================================================================
A hybrid language model architecture engineered to train efficiently on 8K context
and scale inference to multi-million token contexts with bounded memory.

Core Principles:
1. Local DyadicPush Engine (O(T log2 T)):
   - Multi-scale forward dyadic octave strides: Delta_k = 2^k for k in {0, ..., log2(T)-1}.
   - Causal 1D depthwise convolution for fine-grained local n-gram syntax.
   - Bounded rolling state during autoregressive decoding.

2. Two-Stage Uncompressed Shelf/Chunk Retrieval (Multi-Million Context Scalability):
   - Tokens grouped into shelves of chunk size C = 64.
   - Stage 1 (Coarse Routing): Dual-pooled landmarks (mean + max) projected into
     holographic semantic space (map_dim = 32). Causal dot-product selects top-K shelves.
   - Stage 2 (Fine Attention): Uncompressed raw keys and values of selected shelves
     are gathered for exact dot-product attention with differentiable coarse boosting.

3. Adaptive Gated Fusion:
   - Per-head learnable sigmoid gating balances local dyadic synthesis with long-range
     uncompressed shelf recall.

4. Memory-Efficient Chunked Cross-Entropy:
   - Sliced cross-entropy prevents VRAM spikes during 8K+ training on large vocabularies.
"""

import math
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from hierarchical_memory import HierarchicalMemorySublayer, SurprisalMemoryGate


@dataclass
class DyadicShelfConfig:
    vocab_size: int = 32000
    dim: int = 384
    hidden_dim: int = 1024
    num_layers: int = 8
    num_heads: int = 6
    max_seq_len: int = 8192
    chunk_size: int = 64      # Size of each memory shelf (C)
    top_k: int = 4            # Number of past shelves to retrieve
    map_dim: int = 32         # Dimension of coarse holographic landmark embeddings
    conv_kernel_size: int = 4 # Causal depthwise convolution kernel
    dropout: float = 0.0
    bias: bool = False
    max_local_stride: int = 0 # Cap on dyadic local reach (tokens). 0 = uncapped.
    # Rationale: with the uncapped local engine, strides reach 1024 at seq 2048, so
    # the local path alone sees the entire training window and the shelf-retrieval
    # branch receives no gradient pressure (measured gate ~0.24, needle recall 0/8).
    # Capping local reach (e.g. 128) makes context beyond the cap reachable ONLY via
    # shelf retrieval, forcing the coarse-routing pathway to be trained.
    use_pos_emb: bool = False # DEPRECATED/unused: kept only for old config dicts.
    # Absolute position embeddings would hard-cap context length, breaking the
    # multi-million-token design. Positional information is provided by RoPE
    # (relative, computed on the fly, unbounded) applied to the two dot-product
    # attention sites: the local sliding-window attention and the shelf fine
    # attention. See use_rope/rope_theta.
    use_rope: bool = False # Rotary position embeddings on dot-product attention sites.
    # Breaks the translation-invariance of the mailbox/conv stack (measured:
    # greedy repetition loops as stable fixed points) without capping context:
    # RoPE is relative and extends to arbitrary positions; for inference beyond
    # the training length, scale rope_theta (NTK/YaRN-style) as usual.
    rope_theta: float = 10000.0
    local_window: int = 0 # Dense causal sliding-window attention inside the local
    # engine (0 = off). Adds smooth soft-aggregation over the last `local_window`
    # tokens (blockwise/banded, O(T*2W)) alongside the sparse dyadic mailbox —
    # "stride-0 dense octave" — without touching the dyadic routing or the shelf
    # retrieval design. Recommended 256 (2x the local stride cap).
    routing_mode: str = "hybrid_anchor_shelf" # "hybrid_anchor_shelf" (default: Expert 4 Anchor + Content-Matched + Dispersed Shelves + Inter-Chunk Distance Bias), "coarse", "qr_soft", "random_fixed", "aux_contrastive", "hybrid_explore", "head_diversified"
    routing_temp: float = 1.0 # Temperature for soft-routing probability distribution
    aux_loss_weight: float = 0.1 # Weight of auxiliary contrastive landmark routing loss
    use_salience_landmarks: bool = True # Learned salience attention pooling for shelf landmarks (optimal default)
    # Coherence Kernel (write-gating & laziness)
    use_coherence_kernel: bool = False # Learned low-rank write-gate on residual updates
    coherence_gate_rank: int = 16      # Rank for low-rank bottleneck W_dn(W_up(delta))
    coherence_laziness_lambda: float = 1e-4 # L1 penalty on written residual updates (1e-4 optimal default)
    coherence_gate_targets: str = "both"   # Sublayer targets: "attn", "mlp", or "both"
    coherence_gate_bias: float = 4.0   # Initial bias for gate down-projection (+4.0 starts ~98% open)
    coherence_state_conditioned: bool = True # State-conditioned gating: f(x, delta) conditioning on current residual state x (optimal default)
    coherence_state_norm: bool = True  # Apply RMSNorm to x before projecting in state-conditioned write gate (optimal default)
    # Unitary Drift (Zero-parameter cyclic coordinate rolling to break subspace symmetry)
    use_unitary_drift: bool = False    # Zero-parameter cyclic dimension permutation to break subspace symmetry
    unitary_drift_mode: str = "head"   # "head" (shift by layer_idx * head_dim), "half_head" (layer_idx * (head_dim//2)), "sublayer" (staggered attn/mlp shifts)
    # Cognitive Memory System (Abstract Thought Blackboard default; multi-tier modes supported)
    use_hierarchical_memory: bool = False # Cognitive memory across layer depths
    memory_mode: str = "thought"          # "thought" (Latent Thought Blackboard across all layers), "hierarchical", "hopfield", "holographic"
    memory_detailed_layers: int = 0       # Number of lower layers allocated to Tier 1 (Holographic Episodic)
    memory_abstract_layers: int = 6       # Number of upper layers allocated to Tier 3 (Latent Thought Blackboard)
                                          # Remaining middle layers are allocated to Tier 2 (Modern Hopfield)
    holo_n_plates: int = 256              # Tier 1: Holographic frequency plates count
    holo_plate_dim: int = 64              # Tier 1: Dimension of holographic plates
    hopfield_slots: int = 128             # Tier 2: Number of semantic attractor memory slots
    hopfield_dim: int = 64                # Tier 2: Attractor key/value dimension
    hopfield_beta: float = 12.0           # Tier 2: Inverse temperature for attractor retrieval
    hopfield_div_weight: float = 0.01     # Tier 2: Slot diversity loss weight to prevent attractor collapse
    thought_slots: int = 16               # Tier 3: Latent abstract thought vectors (blackboard)
    thought_dim: int = 64                 # Tier 3: Thought representation dimension
    thought_delib_steps: int = 2          # Tier 3: Deliberative thought refinement iterations per layer
    thought_div_weight: float = 0.01      # Tier 3: Thought diversity loss weight
    memory_gate_bias: float = 1.0         # Initial bias for surprisal gate (+1.0 starts ~73% open)
    memory_loss_weight: float = 0.01      # Total scaling weight for auxiliary memory regularizers

    # Non-Parametric External Persistent Shelf Bank (Host RAM / NVMe SSD storage)
    use_external_shelf_bank: bool = False # Query millions of factual chunks stored outside GPU VRAM
    external_bank_top_k: int = 4          # Number of external chunks retrieved per query
    external_bank_key_dim: int = 64       # Dimension of external chunk landmark keys
    external_bank_chunk_size: int = 64    # Tokens per external chunk
    external_bank_stride: Optional[int] = None # Window query stride (default None = chunk_size)
    external_bank_layers: str = "3,7"     # Comma-separated layer indices for external retrieval ("3,7" or "all")
    external_bank_min_sim: float = 0.68   # Minimum max-similarity threshold before external readout is attenuated to 0


# -----------------------------------------------------------------------------
# Primitive Modules
# -----------------------------------------------------------------------------

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        var = torch.mean(x ** 2, dim=-1, keepdim=True)
        return x * torch.rsqrt(var + self.eps) * self.weight


class CoherenceWriteGate(nn.Module):
    """
    Low-rank write-gate adapted from the Coherence Kernel.
    Controls which residual updates enter the token state.
    
    If state_conditioned=False (delta-only):
        f = sigmoid(W_dn @ W_up_delta @ delta + bias)
    If state_conditioned=True:
        f = sigmoid(W_dn @ (W_up_delta @ delta + W_up_x @ norm(x)) + bias)
        
    w = f * delta
    Initialized ~98% open (bias=+4.0) so initial training behaves identically
    to standard unconstrained residual updates.
    """
    def __init__(
        self,
        dim: int,
        rank: int = 16,
        init_bias: float = 4.0,
        state_conditioned: bool = False,
        state_norm: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.rank = rank
        self.init_bias = init_bias
        self.state_conditioned = state_conditioned
        self.state_norm = state_norm

        self.gate_up_delta = nn.Linear(dim, rank, bias=False)
        if self.state_conditioned:
            self.gate_up_x = nn.Linear(dim, rank, bias=False)
            self.x_norm = RMSNorm(dim) if state_norm else nn.Identity()
        else:
            self.gate_up_x = None
            self.x_norm = None

        self.gate_dn = nn.Linear(rank, dim, bias=True)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.normal_(self.gate_up_delta.weight, std=0.02)
        if self.gate_up_x is not None:
            nn.init.normal_(self.gate_up_x.weight, std=0.02)
        nn.init.zeros_(self.gate_dn.weight)
        nn.init.constant_(self.gate_dn.bias, self.init_bias)

    def forward(
        self, delta: torch.Tensor, x: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.gate_up_delta(delta)
        if self.state_conditioned and x is not None:
            x_in = self.x_norm(x) if self.x_norm is not None else x
            h = h + self.gate_up_x(x_in)
        f = torch.sigmoid(self.gate_dn(h))
        return f * delta, f


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (Shazeer, 2020)."""
    def __init__(self, dim: int, hidden_dim: int, bias: bool = False):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_val = nn.Linear(dim, hidden_dim, bias=bias)
        self.w_out = nn.Linear(hidden_dim, dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


def chunked_cross_entropy(
    hidden_states: torch.Tensor,
    lm_head_weight: torch.Tensor,
    targets: torch.Tensor,
    chunk_size: int = 2048,
    return_per_token_loss: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """
    Computes cross-entropy loss in sequential token slices to prevent VRAM explosion
    when projecting large sequence lengths (e.g. 8K) against large vocabularies.
    """
    total_tokens = hidden_states.size(0)
    total_loss = torch.tensor(0.0, device=hidden_states.device, dtype=torch.float32)
    per_token_losses = [] if return_per_token_loss else None

    for i in range(0, total_tokens, chunk_size):
        end_idx = min(i + chunk_size, total_tokens)
        h_chunk = hidden_states[i:end_idx]
        t_chunk = targets[i:end_idx]

        logits_chunk = F.linear(h_chunk, lm_head_weight)
        if return_per_token_loss:
            loss_unreduced = F.cross_entropy(logits_chunk.float(), t_chunk, reduction="none")
            total_loss = total_loss + loss_unreduced.sum()
            per_token_losses.append(loss_unreduced.detach())
        else:
            loss_chunk = F.cross_entropy(logits_chunk.float(), t_chunk, reduction="sum")
            total_loss = total_loss + loss_chunk

    mean_loss = total_loss / max(total_tokens, 1)
    if return_per_token_loss:
        return mean_loss, torch.cat(per_token_losses)
    return mean_loss


# -----------------------------------------------------------------------------
# Rotary Position Embeddings (relative; no table; unbounded positions)
# -----------------------------------------------------------------------------

_ROPE_CACHE: Dict[Tuple[int, int, float, str, torch.dtype], Tuple[torch.Tensor, torch.Tensor]] = {}
_MASK_CACHE: Dict[Tuple, torch.Tensor] = {}


def _rope_cos_sin(positions: torch.Tensor, head_dim: int, theta: float, dtype: torch.dtype):
    """positions: integer tensor of any shape -> (cos, sin) shaped [..., head_dim//2]."""
    half = head_dim // 2
    inv = 1.0 / (theta ** (torch.arange(0, half, device=positions.device, dtype=torch.float32) / half))
    ang = positions.to(torch.float32)[..., None] * inv
    return ang.cos().to(dtype), ang.sin().to(dtype)


def _get_rope_cos_sin_1d(
    length: int, head_dim: int, theta: float, device: torch.device, dtype: torch.dtype
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Cached 1D RoPE cos/sin for positions [0..length-1] to avoid 18x recomputation per step."""
    key = (length, head_dim, float(theta), str(device), dtype)
    cached = _ROPE_CACHE.get(key)
    if cached is None:
        if len(_ROPE_CACHE) > 64:
            _ROPE_CACHE.clear()
        pos = torch.arange(length, device=device)
        cached = _rope_cos_sin(pos, head_dim, theta, dtype)
        _ROPE_CACHE[key] = cached
    return cached


def _get_window_mask(NB: int, W: int, device: torch.device) -> torch.Tensor:
    key = ("win", NB, W, str(device))
    mask = _MASK_CACHE.get(key)
    if mask is None:
        if len(_MASK_CACHE) > 64:
            _MASK_CACHE.clear()
        j = torch.arange(NB, device=device).view(NB, 1, 1)
        qi = torch.arange(W, device=device).view(1, W, 1)
        ki = torch.arange(2 * W, device=device).view(1, 1, 2 * W)
        prev_vis = (ki < W) & (j > 0)
        own_vis = ((ki - W) >= 0) & ((ki - W) <= qi)
        mask = (prev_vis | own_vis).view(1, NB, W, 2 * W)
        _MASK_CACHE[key] = mask
    return mask


def _get_shelf_masks(NC: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    key = ("shelf", NC, str(device))
    cached = _MASK_CACHE.get(key)
    if cached is None:
        if len(_MASK_CACHE) > 64:
            _MASK_CACHE.clear()
        i_idx = torch.arange(NC, device=device)
        causal_chunk_mask = torch.tril(torch.ones(NC, NC, device=device, dtype=torch.bool), diagonal=-1)
        i_grid = i_idx.view(NC, 1)
        j_grid = i_idx.view(1, NC)
        cand_mask = (j_grid < i_grid) & ~((i_grid >= 3) & ((j_grid == 0) | (j_grid == i_grid - 1)))
        cached = (i_idx, causal_chunk_mask, cand_mask)
        _MASK_CACHE[key] = cached
    return cached


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [..., N, head_dim]; cos/sin: [..., N, head_dim//2]. Interleaved pairs."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# -----------------------------------------------------------------------------
# DyadicShelf Attention
# -----------------------------------------------------------------------------

class DyadicShelfAttention(nn.Module):
    """
    Hybrid Attention Layer combining:
      1. Local DyadicPush geometric packet routing (O(T log2 T))
      2. Two-Stage Coarse/Fine Uncompressed Shelf Retrieval for multi-million context
    """
    def __init__(self, config: DyadicShelfConfig):
        super().__init__()
        self.dim = config.dim
        self.num_heads = config.num_heads
        assert self.dim % self.num_heads == 0, "dim must be divisible by num_heads"
        self.head_dim = self.dim // self.num_heads

        self.max_seq_len = config.max_seq_len
        self.chunk_size = config.chunk_size
        self.top_k = config.top_k
        self.map_dim = config.map_dim

        # --- Local DyadicPush Components ---
        self.num_octaves = math.ceil(math.log2(config.max_seq_len))
        self.strides = [1 << k for k in range(self.num_octaves)]

        # Dense local window ("stride-0 dense octave"): causal sliding-window
        # attention over the last W tokens, blockwise (banded) for efficiency.
        self.local_window = int(getattr(config, "local_window", 0) or 0)
        self.w_k_win = nn.Linear(self.dim, self.dim, bias=config.bias) if self.local_window > 0 else None
        self.use_rope = bool(getattr(config, "use_rope", False))
        self.rope_theta = float(getattr(config, "rope_theta", 10000.0))

        # Local-reach cap: drop octaves beyond max_local_stride so context farther
        # than the cap is reachable ONLY through shelf retrieval. This forces the
        # coarse-routing pathway to receive gradient pressure (0 disables the cap;
        # backward compatible with old checkpoints, which default to uncapped).
        self.max_local_stride = int(getattr(config, "max_local_stride", 0) or 0)
        if self.max_local_stride > 0:
            kept = [s for s in self.strides if s <= self.max_local_stride] or [1]
            if len(kept) < len(self.strides):
                print(f"[*] DyadicShelf: local reach capped at {self.max_local_stride} tokens "
                      f"({len(self.strides)} -> {len(kept)} octaves: {kept}); "
                      f"context beyond the cap is reachable only via shelf retrieval.")
            self.strides = kept
            self.num_octaves = len(self.strides)

        self.w_v_local = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_g_local = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_q_local = nn.Linear(self.dim, self.dim, bias=config.bias)

        self.octave_keys = nn.Parameter(
            torch.randn(self.num_octaves, self.num_heads, self.head_dim) * 0.02
        )
        prior = torch.tensor([1.0 / (1.0 + 0.1 * k) for k in range(self.num_octaves)], dtype=torch.float32)
        self.octave_bias = nn.Parameter(prior)

        k_sz = config.conv_kernel_size
        self.local_conv = nn.Conv1d(
            self.dim,
            self.dim,
            kernel_size=k_sz,
            padding=k_sz - 1,
            groups=self.dim,
            bias=config.bias,
        )

        # --- Global Shelf Retrieval Components ---
        self.w_k_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_v_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.w_q_shelf = nn.Linear(self.dim, self.dim, bias=config.bias)

        # Semantic lenses mapping dual-pooled summaries (mean + max = 2*head_dim) into map_dim
        self.lens_q = nn.Linear(2 * self.head_dim, self.map_dim, bias=False)
        self.lens_k = nn.Linear(2 * self.head_dim, self.map_dim, bias=False)
        nn.init.normal_(self.lens_q.weight, std=0.02)
        nn.init.normal_(self.lens_k.weight, std=0.02)

        # Recommendation A: Salience-weighted landmark projection
        self.use_salience_landmarks = getattr(config, "use_salience_landmarks", False)
        if self.use_salience_landmarks:
            self.salience_weight_k = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
            self.salience_weight_q = nn.Parameter(torch.randn(self.num_heads, self.head_dim) * 0.02)
        else:
            self.salience_weight_k = None
            self.salience_weight_q = None

        self.routing_mode = getattr(config, "routing_mode", "hybrid_anchor_shelf")
        self.routing_temp = float(getattr(config, "routing_temp", 1.0))

        # --- Output & Adaptive Fusion ---
        self.w_out = nn.Linear(self.dim, self.dim, bias=config.bias)
        self.gate = nn.Linear(self.dim, self.num_heads, bias=True)
        nn.init.constant_(self.gate.bias, 0.0)

        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else nn.Identity()
        self.last_aux_loss: Optional[torch.Tensor] = None

    def _forward_local_dyadic(self, x: torch.Tensor) -> torch.Tensor:
        """Computes O(T log2 T) local multi-scale dyadic octave routing."""
        B, T, D = x.shape
        val = F.silu(self.w_v_local(x)) * torch.sigmoid(self.w_g_local(x))
        conv_val = self.local_conv(val.transpose(1, 2))[:, :, :T].transpose(1, 2)
        combined_val = val + conv_val

        # Zero-allocation causal dyadic shift via a single left-padded buffer
        max_stride = self.strides[-1] if len(self.strides) > 0 else 0
        padded_val = F.pad(combined_val, (0, 0, max_stride, 0))
        mailbox_slots = [
            padded_val[:, max_stride - stride : max_stride - stride + T, :]
            for stride in self.strides
        ]

        mailbox = torch.stack(mailbox_slots, dim=2).view(
            B, T, self.num_octaves, self.num_heads, self.head_dim
        )
        q = self.w_q_local(x).view(B, T, self.num_heads, self.head_dim)

        scores = torch.einsum("bthd,khd->bthk", q, self.octave_keys) * (1.0 / math.sqrt(self.head_dim))
        scores = scores + self.octave_bias.view(1, 1, 1, self.num_octaves)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        readout = torch.einsum("bthk,btkhd->bthd", attn, mailbox)

        if self.local_window > 0:
            # "Stride-0 dense octave": smooth causal soft-aggregation over the
            # last W tokens (blockwise/banded), RoPE'd if enabled.
            readout = readout.view(B, T, self.num_heads, self.head_dim) \
                + self._window_attention(q, combined_val, min(self.local_window, T))
        return readout.contiguous().view(B, T, D)

    def _window_attention(self, q: torch.Tensor, kv: torch.Tensor, W: int) -> torch.Tensor:
        """
        Causal blockwise sliding-window attention (Longformer-style chunking).
        q: [B, T, H, hd] | kv: [B, T, D] -> [B, T, H, hd]
        Query block j attends keys in blocks j-1 and j (2W window), strictly causal.
        """
        B, T, H, hd = q.shape
        W = min(W, T)
        NB = (T + W - 1) // W
        pad = NB * W - T
        kv = F.pad(kv, (0, 0, 0, pad))

        # pad queries to block multiple, project keys (both [B, H, NB*W, hd])
        q4 = F.pad(q, (0, 0, 0, 0, 0, pad)).view(B, NB * W, H, hd).transpose(1, 2)
        k4 = self.w_k_win(kv).view(B, NB * W, H, hd).transpose(1, 2)

        # rotate q/k by absolute positions (RoPE): only relative offsets remain
        if self.use_rope:
            cos, sin = _get_rope_cos_sin_1d(NB * W, hd, self.rope_theta, q.device, q.dtype)
            q4 = _apply_rope(q4, cos, sin)
            k4 = _apply_rope(k4, cos, sin)

        # front-pad keys/values by W so block j attends blocks j-1, j (2W window)
        k_shift = F.pad(k4, (0, 0, W, 0))                    # [B,H,NB*W+W,hd]
        v_shift = F.pad(kv.view(B, NB * W, H, hd).transpose(1, 2), (0, 0, W, 0))
        q_blk = q4.view(B, H, NB, W, hd)                     # [B,H,NB,W,hd]
        k_blk = k_shift.unfold(2, 2 * W, W).transpose(-1, -2)   # [B,H,NB,2W,hd] (overlap windows)
        v_blk = v_shift.unfold(2, 2 * W, W).transpose(-1, -2)

        # mask [NB, W, 2W]: prev-block cols visible only for blocks j>0 (no padded
        # zeros in block 0's softmax); own-block cols visible when t <= qi
        mask = _get_window_mask(NB, W, q.device)
        out = F.scaled_dot_product_attention(q_blk, k_blk, v_blk, attn_mask=mask.unsqueeze(0))  # [B,H,NB,W,hd]
        out = out.permute(0, 2, 3, 1, 4).reshape(B, NB * W, H, hd)  # [B,NB,W,H,hd] -> [B,NB*W,H,hd] (position-major)
        return out[:, :T]

    def _project_lens(self, lens: nn.Linear, summary: torch.Tensor) -> torch.Tensor:
        if self.routing_mode in ("qr_soft", "aux_contrastive"):
            w = lens.weight  # [map_dim, 2*hd]
            q, r = torch.linalg.qr(w.t(), mode="reduced")  # [2*hd, map_dim]
            diag = torch.diag(r)
            signs = torch.sign(diag)
            signs = torch.where(signs == 0, torch.ones_like(signs), signs)
            q_ortho = (q * signs.unsqueeze(0)).t()  # [map_dim, 2*hd]
            return F.linear(summary, q_ortho)
        return lens(summary)

    def _causal_window_summary(self, u: torch.Tensor, W_q: int, stride: int = 1) -> torch.Tensor:
        """
        Strictly causal sliding-window dual summary (mean + max) over the last W_q tokens [max(0, t-W_q+1)..t],
        sampled at sub-block start positions t_start = m * stride.
        Eliminates intra-chunk future leakage, query haystack dilution, and train/inference remainder mismatch.
        u: [B, H, T, hd] -> [B, H, T // stride, 2*hd]
        """
        B, H, T, hd = u.shape
        W_q = max(1, min(W_q, T))
        T_eff = T - (stride - 1)
        flat = u[:, :, :T_eff, :].permute(0, 1, 3, 2).reshape(B * H, hd, T_eff)  # [B*H, hd, T_eff]

        pad_zero = F.pad(flat, (W_q - 1, 0), value=0.0)
        win_sum = F.avg_pool1d(pad_zero, kernel_size=W_q, stride=stride) * W_q
        t_starts = torch.arange(0, T, stride, device=u.device, dtype=u.dtype)
        counts = (t_starts + 1.0).clamp(max=W_q).view(1, 1, -1)
        win_mean = (win_sum / counts).view(B, H, hd, -1).transpose(2, 3)  # [B, H, T//stride, hd]

        pad_neg = F.pad(flat, (W_q - 1, 0), value=float("-inf"))
        win_max = F.max_pool1d(pad_neg, kernel_size=W_q, stride=stride).view(B, H, hd, -1).transpose(2, 3)
        return torch.cat([win_mean, win_max], dim=-1)

    def _causal_window_salience_summary(self, u: torch.Tensor, W_q: int, stride: int = 1) -> torch.Tensor:
        """
        Strictly causal sliding-window summary using learned query salience weighting + max pooling.
        u: [B, H, T, hd] -> [B, H, T // stride, 2*hd]
        """
        B, H, T, hd = u.shape
        W_q = max(1, min(W_q, T))
        num_sub = (T + stride - 1) // stride

        # Salience logits per token
        scores = torch.einsum("bhtd,hd->bht", u, self.salience_weight_q) * (1.0 / math.sqrt(hd))  # [B, H, T]
        flat_u = u.permute(0, 1, 3, 2).reshape(B * H, hd, T)
        pad_neg = F.pad(flat_u, (W_q - 1, 0), value=float("-inf"))
        win_max = F.max_pool1d(pad_neg, kernel_size=W_q, stride=stride).view(B, H, hd, -1).transpose(2, 3)

        # Fully vectorized causal sliding window attention pooling via tensor unfold
        # Eliminates explicit Python loops and thousands of autograd slicing nodes
        pad_u = F.pad(u, (0, 0, W_q - 1, 0))                       # [B, H, T + W_q - 1, hd]
        pad_s = F.pad(scores, (W_q - 1, 0), value=float("-inf"))    # [B, H, T + W_q - 1]
        unfold_s = pad_s.unfold(2, W_q, stride)                    # [B, H, num_sub, W_q]
        sub_w = F.softmax(unfold_s, dim=-1)                        # [B, H, num_sub, W_q]
        unfold_u = pad_u.unfold(2, W_q, stride).permute(0, 1, 2, 4, 3)  # [B, H, num_sub, W_q, hd]
        win_sal = (unfold_u * sub_w.unsqueeze(-1)).sum(dim=3)      # [B, H, num_sub, hd]

        return torch.cat([win_sal, win_max], dim=-1)

    def _forward_shelf_retrieval(self, x: torch.Tensor) -> torch.Tensor:
        """Computes Two-Stage Uncompressed Shelf Retrieval across chunks of size C."""
        B, T, D = x.shape
        H, hd = self.num_heads, self.head_dim
        C = self.chunk_size

        if T <= C:
            # No completed past chunks exist yet for any token in Chunk 0
            self.last_aux_loss = None
            return torch.zeros(B, T, D, device=x.device, dtype=x.dtype)

        # Pad sequence to next chunk multiple NC * C if needed.
        # Because shelf retrieval is strictly causal (chunk i only retrieves chunks j < i <= NC - 2),
        # every retrievable shelf j < i consists 100% of real tokens (< T), and causal query pooling
        # guarantees padded tail positions (>= T) never affect real tokens (< T).
        NC = (T + C - 1) // C
        T_pad = NC * C
        pad_t = T_pad - T
        x_in = F.pad(x, (0, 0, 0, pad_t)) if pad_t > 0 else x

        # Project unrotated representations
        k_raw = self.w_k_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()  # [B, H, T_pad, hd]
        v_raw = self.w_v_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()  # [B, H, T_pad, hd]
        q_raw = self.w_q_shelf(x_in).view(B, T_pad, H, hd).transpose(1, 2).contiguous()  # [B, H, T_pad, hd]

        # Sub-block causal shelf selection: partition each chunk of size C into NS sub-blocks of size G.
        # Each sub-block s in [0..NS-1] selects discrete shelves using the causal query landmark at offset g = 0
        # (the start of sub-block s, t_start <= t), guaranteeing zero intra-chunk future leakage while preserving
        # large GEMM tile dimensions (G = C // 2) for fast CPU/GPU execution.
        G = (C // 2) if (C >= 2 and C % 2 == 0) else 1
        NS = C // G

        # Stage 1: Coarse Routing via Unrotated Landmarks
        # Key shelves are summarized per complete chunk; queries use a strictly causal local window W_q
        k_c_pre = k_raw.view(B, H, NC, C, hd)
        if self.use_salience_landmarks:
            k_sal_scores = torch.einsum("bhncd,hd->bhnc", k_c_pre, self.salience_weight_k) * (1.0 / math.sqrt(hd))
            k_sal_weights = F.softmax(k_sal_scores, dim=-1).unsqueeze(-1)
            k_sal_rep = (k_c_pre * k_sal_weights).sum(dim=3)
            k_summary = torch.cat([k_sal_rep, k_c_pre.max(dim=3)[0]], dim=-1)  # [B, H, NC, 2*hd]
        else:
            k_summary = torch.cat([k_c_pre.mean(dim=3), k_c_pre.max(dim=3)[0]], dim=-1)  # [B, H, NC, 2*hd]
        k_lm = F.normalize(self._project_lens(self.lens_k, k_summary), p=2, dim=-1)  # [B, H, NC, map_dim]

        W_q = min(16, C)
        if self.use_salience_landmarks:
            q_summary_sub = self._causal_window_salience_summary(q_raw, W_q=W_q, stride=G)
        else:
            q_summary_sub = self._causal_window_summary(q_raw, W_q=W_q, stride=G)  # [B, H, NC * NS, 2*hd]
        q_lm_sub = F.normalize(self._project_lens(self.lens_q, q_summary_sub), p=2, dim=-1).view(B, H, NC, NS, -1)

        # Apply RoPE ONCE to all queries and keys before partitioning into shelves (O(T) instead of O(T * top_k))
        if self.use_rope:
            cos_all, sin_all = _get_rope_cos_sin_1d(T_pad, hd, self.rope_theta, x.device, q_raw.dtype)
            q_raw = _apply_rope(q_raw, cos_all, sin_all)
            k_raw = _apply_rope(k_raw, cos_all, sin_all)

        q_c = q_raw.view(B, H, NC, NS, G, hd)
        k_flat = k_raw.view(B * H, NC, C * hd)
        v_flat = v_raw.view(B * H, NC, C * hd)

        # Strictly causal sub-block coarse similarity scores: [B, H, NC, NS, NC]
        coarse_logits_sub = torch.matmul(q_lm_sub, k_lm.unsqueeze(2).transpose(-1, -2)) * 10.0

        # Strict causal chunk mask: chunk i can only retrieve completed past chunks j < i
        i_idx, causal_chunk_mask, cand_mask = _get_shelf_masks(NC, x.device)
        neg_inf = -1e4 if coarse_logits_sub.dtype == torch.float16 else -1e9
        coarse_logits_sub = coarse_logits_sub.masked_fill(~causal_chunk_mask.view(1, 1, NC, 1, NC), neg_inf)

        n_sel = min(self.top_k, NC)

        if self.routing_mode == "hybrid_anchor_shelf":
            # Expert 4 Optimized: Hybrid Anchor + Content-Matched + Non-Duplicate Dispersed Shelves
            i_mid = (i_idx - 2).clamp(min=1)
            coarse_cand_sub = coarse_logits_sub.masked_fill(~cand_mask.view(1, 1, NC, 1, NC), neg_inf)
            _, top_chunks_s2 = coarse_cand_sub.topk(1, dim=-1)  # [B, H, NC, NS, 1]

            s0 = (i_idx - 1).clamp(min=0).view(1, 1, NC, 1, 1).expand(B, H, NC, NS, 1)
            slot_sub_list = [s0]

            if n_sel > 1:
                s1 = torch.zeros(1, 1, NC, 1, 1, dtype=torch.long, device=x.device).expand(B, H, NC, NS, 1)
                slot_sub_list.append(s1)

            if n_sel > 2:
                slot_sub_list.append(top_chunks_s2)

            for k in range(3, n_sel):
                h_idx = torch.arange(H, device=x.device).view(1, H, 1, 1, 1)
                stride = (k * 7) + h_idx * 3
                i_v = i_idx.view(1, 1, NC, 1, 1)
                i_mid_v = i_mid.view(1, 1, NC, 1, 1)
                # For i >= 3, sample strictly from intermediate shelves {1, ..., i - 2}
                # so exploratory Slots 3..K never duplicate Slot 0 (i - 1) or Slot 1 (0).
                s_k = torch.where(
                    i_v >= 3,
                    1 + ((i_v - 3 - (stride % i_mid_v)) % i_mid_v),
                    (i_v - 1).clamp(min=0),
                ).expand(B, H, NC, NS, 1)
                slot_sub_list.append(s_k)

            top_chunks_sub = torch.cat(slot_sub_list[:n_sel], dim=-1)  # [B, H, NC, NS, n_sel]
        elif self.routing_mode == "random_fixed":
            top_chunks_list = []
            for i in range(NC):
                if i == 0:
                    top_chunks_list.append(torch.zeros(n_sel, dtype=torch.long, device=x.device))
                else:
                    past = [(i - 1 - (k * 7) % i) % i for k in range(n_sel)]
                    top_chunks_list.append(torch.tensor(past, dtype=torch.long, device=x.device))
            top_chunks_sub = torch.stack(top_chunks_list, dim=0).view(1, 1, NC, 1, n_sel).expand(B, H, NC, NS, n_sel)
        elif self.routing_mode == "head_diversified":
            top_chunks_heads = []
            for h_idx in range(H):
                top_chunks_list = []
                for i in range(NC):
                    if i == 0:
                        top_chunks_list.append(torch.zeros(n_sel, dtype=torch.long, device=x.device))
                    else:
                        past = [(i - 1 - (k * 7 + h_idx * 3) % i) % i for k in range(n_sel)]
                        top_chunks_list.append(torch.tensor(past, dtype=torch.long, device=x.device))
                top_chunks_heads.append(torch.stack(top_chunks_list, dim=0))
            top_chunks_sub = torch.stack(top_chunks_heads, dim=0).view(1, H, NC, 1, n_sel).expand(B, H, NC, NS, n_sel)
        elif self.routing_mode == "hybrid_explore":
            k_greedy = max(n_sel - 1, 1) if n_sel > 1 else n_sel
            _, top_chunks_greedy = coarse_logits_sub.topk(k_greedy, dim=-1)
            if n_sel > 1:
                rand_chunks_list = []
                for i in range(NC):
                    if i == 0:
                        rand_chunks_list.append(torch.tensor(0, dtype=torch.long, device=x.device))
                    else:
                        rand_chunks_list.append(torch.tensor((i - 1 - (i * 13) % i) % i, dtype=torch.long, device=x.device))
                rand_chunks = torch.stack(rand_chunks_list, dim=0).view(1, 1, NC, 1, 1).expand(B, H, NC, NS, 1)
                top_chunks_sub = torch.cat([top_chunks_greedy, rand_chunks], dim=-1)
            else:
                top_chunks_sub = top_chunks_greedy
        else:
            _, top_chunks_sub = coarse_logits_sub.topk(n_sel, dim=-1)  # [B, H, NC, NS, n_sel]

        idx_sub = top_chunks_sub.reshape(B * H, NC * NS * n_sel, 1).expand(-1, -1, C * hd)
        k_sel = torch.gather(k_flat, 1, idx_sub).view(B, H, NC, NS, n_sel * C, hd)
        v_sel = torch.gather(v_flat, 1, idx_sub).view(B, H, NC, NS, n_sel * C, hd)
        fine_logits_sub = torch.matmul(q_c, k_sel.transpose(-1, -2)).view(B, H, NC, NS, G, n_sel, C) * (1.0 / math.sqrt(hd))

        # Fused Sub-Block Bias + All-Slot Differentiable Bridge + Validity Mask (evaluated at [B, H, NC, NS, n_sel] before single 7D broadcast)
        top_scores_sub = torch.gather(coarse_logits_sub, -1, top_chunks_sub)  # [B, H, NC, NS, n_sel]
        valid_threshold = -5000.0 if coarse_logits_sub.dtype == torch.float16 else -1e5
        slot_valid = top_scores_sub > valid_threshold  # [B, H, NC, NS, n_sel]

        if self.routing_mode in ("random_fixed", "head_diversified"):
            slot_bridge = torch.zeros_like(top_scores_sub) + 0.0 * (q_lm_sub.sum() + k_lm.sum())
        elif self.routing_mode in ("qr_soft", "aux_contrastive"):
            safe_scores = torch.where(slot_valid, top_scores_sub, torch.full_like(top_scores_sub, -1e4))
            log_routing = F.log_softmax(safe_scores / max(self.routing_temp, 0.1), dim=-1)
            slot_bridge = torch.where(slot_valid, log_routing, torch.zeros_like(log_routing))
        else:
            valid_count = slot_valid.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
            valid_sum = torch.where(slot_valid, top_scores_sub, torch.zeros_like(top_scores_sub)).sum(dim=-1, keepdim=True)
            valid_mean = valid_sum / valid_count
            centered_scores = torch.where(slot_valid, top_scores_sub - valid_mean, torch.zeros_like(top_scores_sub))
            slot_bridge = 0.2 * centered_scores

        if self.routing_mode == "hybrid_anchor_shelf":
            i_chunk = torch.arange(NC, device=x.device).view(1, 1, NC, 1, 1)
            delta_chunk = (i_chunk - top_chunks_sub).clamp(min=0).float()
            dist_bias = torch.where(slot_valid, -0.05 * torch.log1p(delta_chunk), torch.zeros_like(delta_chunk))
            slot_bridge = slot_bridge + dist_bias

        fine_logits_sub = fine_logits_sub + slot_bridge.view(B, H, NC, NS, 1, n_sel, 1)
        fine_logits_sub = fine_logits_sub.masked_fill(~slot_valid.view(B, H, NC, NS, 1, n_sel, 1), float("-inf"))
        fine_logits = fine_logits_sub.view(B, H, NC, NS, G, n_sel * C)

        fine_attn = F.softmax(fine_logits, dim=-1)
        fine_attn = torch.nan_to_num(fine_attn, 0.0)

        # Auxiliary Contrastive Key-Value Shelf Supervision (Cycle 2 Mechanism)
        aux_loss = None
        if self.routing_mode == "aux_contrastive" and self.training and NC > 1:
            chunk_attn_mass = fine_attn.view(B, H, NC, C, n_sel, C).sum(dim=(3, 5))  # [B, H, NC, n_sel]
            best_sel_idx = chunk_attn_mass.argmax(dim=-1)  # [B, H, NC]
            top_chunks_first = top_chunks_sub[:, :, :, 0, :]  # [B, H, NC, n_sel]
            target_chunk = torch.gather(top_chunks_first, -1, best_sel_idx.unsqueeze(-1)).squeeze(-1)  # [B, H, NC]
            flat_logits = coarse_logits_sub[:, :, 1:, 0, :].reshape(-1, NC)
            flat_targets = target_chunk[:, :, 1:].reshape(-1)
            aux_loss = F.cross_entropy(flat_logits, flat_targets)

        self.last_aux_loss = aux_loss

        out_shelf_c = torch.matmul(fine_attn, v_sel).view(B, H, T_pad, hd)
        out_shelf = out_shelf_c.transpose(1, 2).contiguous().view(B, T_pad, D)
        return out_shelf[:, :T, :] if pad_t > 0 else out_shelf

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T, D = x.shape
        out_local = self._forward_local_dyadic(x)
        out_shelf = self._forward_shelf_retrieval(x)

        # Adaptive Gated Fusion
        # g is (B, T, H) -> broadcast over head dimension
        # Mask g = 0 on Chunk 0 (t < chunk_size) where no past shelves exist so local attention is never attenuated
        g = torch.sigmoid(self.gate(x)).unsqueeze(-1)  # [B, T, H, 1]
        if T <= self.chunk_size:
            g = torch.zeros_like(g)
        else:
            chunk0_mask = (torch.arange(T, device=x.device) >= self.chunk_size).view(1, T, 1, 1).to(g.dtype)
            g = g * chunk0_mask

        out_local_h = out_local.view(B, T, self.num_heads, self.head_dim)
        out_shelf_h = out_shelf.view(B, T, self.num_heads, self.head_dim)

        fused_h = (1.0 - g) * out_local_h + g * out_shelf_h
        fused = fused_h.view(B, T, D)

        return self.w_out(fused)


# -----------------------------------------------------------------------------
# Transformer Block & DyadicShelfLM
# -----------------------------------------------------------------------------

class DyadicShelfBlock(nn.Module):
    """Transformer block integrating DyadicShelfAttention, SwiGLU MLP, optional Unitary Drift, and optional Coherence Write Gates."""
    def __init__(self, config: DyadicShelfConfig, layer_idx: int = 0):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.norm1 = RMSNorm(config.dim)
        self.attn = DyadicShelfAttention(config)
        self.norm2 = RMSNorm(config.dim)
        self.mlp = SwiGLU(config.dim, config.hidden_dim, bias=config.bias)

        self.use_kernel = getattr(config, "use_coherence_kernel", False)
        self.gate_targets = getattr(config, "coherence_gate_targets", "both")
        gate_rank = getattr(config, "coherence_gate_rank", 16)
        gate_bias = getattr(config, "coherence_gate_bias", 4.0)
        self.state_conditioned = getattr(config, "coherence_state_conditioned", False)
        self.state_norm = getattr(config, "coherence_state_norm", True)

        # Unitary Coordinate Drift setup
        self.use_unitary_drift = getattr(config, "use_unitary_drift", False)
        self.drift_mode = getattr(config, "unitary_drift_mode", "head")
        head_dim = config.dim // config.num_heads

        if self.use_unitary_drift:
            if self.drift_mode == "head":
                self.shift_attn = (self.layer_idx * head_dim) % config.dim
                self.shift_mlp = (self.layer_idx * head_dim) % config.dim
            elif self.drift_mode == "half_head":
                half_dim = max(1, head_dim // 2)
                self.shift_attn = (self.layer_idx * half_dim) % config.dim
                self.shift_mlp = (self.layer_idx * half_dim) % config.dim
            elif self.drift_mode == "sublayer":
                half_dim = max(1, head_dim // 2)
                self.shift_attn = (2 * self.layer_idx * half_dim) % config.dim
                self.shift_mlp = ((2 * self.layer_idx + 1) * half_dim) % config.dim
            else:
                self.shift_attn = (self.layer_idx * head_dim) % config.dim
                self.shift_mlp = (self.layer_idx * head_dim) % config.dim
        else:
            self.shift_attn = 0
            self.shift_mlp = 0

        if self.use_kernel and self.gate_targets in ("attn", "both"):
            self.gate_attn = CoherenceWriteGate(
                config.dim, rank=gate_rank, init_bias=gate_bias, state_conditioned=self.state_conditioned, state_norm=self.state_norm
            )
        else:
            self.gate_attn = None

        if self.use_kernel and self.gate_targets in ("mlp", "both"):
            self.gate_mlp = CoherenceWriteGate(
                config.dim, rank=gate_rank, init_bias=gate_bias, state_conditioned=self.state_conditioned, state_norm=self.state_norm
            )
        else:
            self.gate_mlp = None

        # Hierarchical Cognitive Memory Sublayer (Abstract Thought Blackboard default)
        self.use_memory = getattr(config, "use_hierarchical_memory", False)
        if self.use_memory:
            mem_sub = HierarchicalMemorySublayer(
                dim=config.dim,
                layer_idx=self.layer_idx,
                total_layers=config.num_layers,
                memory_mode=getattr(config, "memory_mode", "thought"),
                detailed_layers=getattr(config, "memory_detailed_layers", 0),
                abstract_layers=getattr(config, "memory_abstract_layers", 6),
                n_plates=getattr(config, "holo_n_plates", 256),
                plate_dim=getattr(config, "holo_plate_dim", 64),
                hopfield_slots=getattr(config, "hopfield_slots", 128),
                hopfield_dim=getattr(config, "hopfield_dim", 64),
                hopfield_beta=getattr(config, "hopfield_beta", 12.0),
                thought_slots=getattr(config, "thought_slots", 16),
                thought_dim=getattr(config, "thought_dim", 64),
                thought_delib_steps=getattr(config, "thought_delib_steps", 2),
                init_gate_bias=getattr(config, "memory_gate_bias", 1.0),
            )
            if mem_sub.tier == "none" or mem_sub.memory is None:
                self.norm_mem = None
                self.memory_layer = None
            else:
                self.norm_mem = RMSNorm(config.dim)
                self.memory_layer = mem_sub
        else:
            self.norm_mem = None
            self.memory_layer = None

        # External Persistent Shelf Bank Retriever (Host RAM / NVMe SSD)
        self.use_external_bank = getattr(config, "use_external_shelf_bank", False)
        ext_layers = getattr(config, "external_bank_layers", None)
        layer_active = True
        if ext_layers is not None and ext_layers != "all":
            if isinstance(ext_layers, str):
                ext_indices = [int(x.strip()) for x in ext_layers.split(",") if x.strip()]
            elif isinstance(ext_layers, (list, tuple, set)):
                ext_indices = list(ext_layers)
            else:
                ext_indices = None
            if ext_indices is not None and self.layer_idx not in ext_indices:
                layer_active = False

        if self.use_external_bank and layer_active:
            from external_shelf_store import ExternalShelfRetriever
            self.external_retriever = ExternalShelfRetriever(
                dim=config.dim,
                d_key=getattr(config, "external_bank_key_dim", 64),
                chunk_size=getattr(config, "external_bank_chunk_size", 64),
                top_k=getattr(config, "external_bank_top_k", 4),
                init_gate_bias=getattr(config, "memory_gate_bias", -2.0),
                vocab_size=getattr(config, "vocab_size", 32000),
                stride=getattr(config, "external_bank_stride", None),
                min_sim=getattr(config, "external_bank_min_sim", 0.68),
            )
            self.norm_ext = RMSNorm(config.dim)
        else:
            self.external_retriever = None
            self.norm_ext = None

        self.last_write_loss: Optional[torch.Tensor] = None
        self.last_mem_loss: Optional[torch.Tensor] = None
        self.last_stats: dict = {}

    def forward(
        self,
        x: torch.Tensor,
        token_ids: Optional[torch.Tensor] = None,
        thought_state: Optional[torch.Tensor] = None,
        shelf_bank: Optional[object] = None,
        token_embedding: Optional[nn.Embedding] = None,
        return_thought: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        write_losses = []

        # 1. Attention sublayer
        if self.shift_attn != 0:
            x_in1 = torch.roll(x, shifts=self.shift_attn, dims=-1)
        else:
            x_in1 = x

        norm_x1 = self.norm1(x_in1)
        delta_attn = self.attn(norm_x1)

        if self.shift_attn != 0:
            delta_attn = torch.roll(delta_attn, shifts=-self.shift_attn, dims=-1)

        if self.gate_attn is not None:
            x_state1 = norm_x1 if (self.state_conditioned and self.shift_attn == 0) else (self.norm1(x) if self.state_conditioned else None)
            w_attn, f_attn = self.gate_attn(delta_attn, x_state1)
            x = x + w_attn
            if self.training:
                write_losses.append(w_attn.abs().mean())
                self.last_stats["gate_attn_mean"] = f_attn.detach().mean()
                self.last_stats["gate_attn_closed"] = (f_attn.detach() < 0.5).float().mean()
            else:
                self.last_stats["gate_attn_mean"] = f_attn.detach().mean().item()
                self.last_stats["gate_attn_closed"] = (f_attn.detach() < 0.5).float().mean().item()
        else:
            x = x + delta_attn

        # 2. Hierarchical Cognitive Memory Sublayer (Abstract Thought Blackboard)
        if self.memory_layer is not None:
            norm_xm = self.norm_mem(x)
            fused_m, mem_aux, thought_state = self.memory_layer(
                norm_xm, token_ids=token_ids, thought_state=thought_state
            )
            # Surprisal gate yields fused_m = norm_xm + gate * mem_vec
            x = x + (fused_m - norm_xm)
            self.last_mem_loss = mem_aux
            self.last_stats["mem_tier"] = self.memory_layer.tier
            self.last_stats["mem_gate_mean"] = self.memory_layer.last_gate_mean

        # 2b. External Persistent Shelf Bank Retrieval (Host RAM / NVMe SSD)
        if self.external_retriever is not None and shelf_bank is not None and token_embedding is not None:
            norm_xe = self.norm_ext(x)
            fused_e, gate_e, ext_stats = self.external_retriever(
                norm_xe, shelf_bank=shelf_bank, token_embedding=token_embedding, token_ids=token_ids
            )
            x = x + (fused_e - norm_xe)
            self.last_stats["ext_gate_mean"] = ext_stats.get("gate_openness", 0.0)
            self.last_stats["ext_sim"] = ext_stats.get("mean_retrieval_sim", 0.0)

        # 3. MLP sublayer
        if self.shift_mlp != 0:
            x_in2 = torch.roll(x, shifts=self.shift_mlp, dims=-1)
        else:
            x_in2 = x

        norm_x2 = self.norm2(x_in2)
        delta_mlp = self.mlp(norm_x2)

        if self.shift_mlp != 0:
            delta_mlp = torch.roll(delta_mlp, shifts=-self.shift_mlp, dims=-1)

        if self.gate_mlp is not None:
            x_state2 = norm_x2 if (self.state_conditioned and self.shift_mlp == 0) else (self.norm2(x) if self.state_conditioned else None)
            w_mlp, f_mlp = self.gate_mlp(delta_mlp, x_state2)
            x = x + w_mlp
            if self.training:
                write_losses.append(w_mlp.abs().mean())
                self.last_stats["gate_mlp_mean"] = f_mlp.detach().mean()
                self.last_stats["gate_mlp_closed"] = (f_mlp.detach() < 0.5).float().mean()
            else:
                self.last_stats["gate_mlp_mean"] = f_mlp.detach().mean().item()
                self.last_stats["gate_mlp_closed"] = (f_mlp.detach() < 0.5).float().mean().item()
        else:
            x = x + delta_mlp

        if write_losses:
            self.last_write_loss = torch.stack(write_losses).mean()
        else:
            self.last_write_loss = None

        if return_thought:
            return x, thought_state
        return x


class DyadicShelfLM(nn.Module):
    """
    DyadicShelfLM: Hybrid Language Model combining local DyadicPush routing
    with Two-Stage Uncompressed Shelf Retrieval for multi-million token context.
    """
    def __init__(self, config: DyadicShelfConfig):
        super().__init__()
        self.config = config

        self.token_emb = nn.Embedding(config.vocab_size, config.dim)
        self.blocks = nn.ModuleList([DyadicShelfBlock(config, layer_idx=i) for i in range(config.num_layers)])
        self.final_norm = RMSNorm(config.dim)
        self.lm_head = nn.Linear(config.dim, config.vocab_size, bias=False)

        # Weight tying
        self.lm_head.weight = self.token_emb.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (CoherenceWriteGate, SurprisalMemoryGate)):
                continue
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

        for m in self.modules():
            if isinstance(m, CoherenceWriteGate):
                m.reset_parameters()
            elif isinstance(m, SurprisalMemoryGate):
                m.reset_parameters(getattr(self.config, "memory_gate_bias", 1.0))

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        shelf_bank: Optional[object] = None,
        chunk_size_ce: int = 2048,
        grad_checkpoint_layers: int = 0,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
        """
        Forward pass.
        If targets is provided: computes memory-efficient chunked cross-entropy.
        If targets is None: returns full logits.
        """
        B, T = idx.shape
        x = self.token_emb(idx)
        thought_state = None
        for i, block in enumerate(self.blocks):
            if self.training and grad_checkpoint_layers > 0 and i < grad_checkpoint_layers:
                def _ckpt_fn(x_in, ts_in, blk=block):
                    return blk(
                        x_in,
                        token_ids=idx,
                        thought_state=ts_in,
                        shelf_bank=shelf_bank,
                        token_embedding=self.token_emb,
                        return_thought=True,
                    )
                x, thought_state = torch.utils.checkpoint.checkpoint(
                    _ckpt_fn, x, thought_state, use_reentrant=False
                )
            else:
                x, thought_state = block(
                    x,
                    token_ids=idx,
                    thought_state=thought_state,
                    shelf_bank=shelf_bank,
                    token_embedding=self.token_emb,
                    return_thought=True,
                )
        x = self.final_norm(x)

        if targets is not None:
            # Memory-efficient chunked cross entropy over 8K context
            flat_x = x.contiguous().view(-1, self.config.dim)
            flat_targets = targets.contiguous().view(-1)
            chunk_sz = getattr(self.config, "external_bank_chunk_size", 64)
            num_chunks = T // chunk_sz

            if getattr(self.config, "use_external_shelf_bank", False) and num_chunks > 0:
                loss, per_tok = chunked_cross_entropy(
                    flat_x, self.lm_head.weight, flat_targets, chunk_size=chunk_size_ce, return_per_token_loss=True
                )
                self.last_chunk_losses = per_tok[: B * num_chunks * chunk_sz].view(B, num_chunks, chunk_sz).mean(dim=-1)
            else:
                loss = chunked_cross_entropy(flat_x, self.lm_head.weight, flat_targets, chunk_size=chunk_size_ce)
                self.last_chunk_losses = None

            # Accumulate auxiliary contrastive routing losses across layers if present
            if self.config.routing_mode == "aux_contrastive" and self.training:
                aux_losses = [block.attn.last_aux_loss for block in self.blocks if block.attn.last_aux_loss is not None]
                if aux_losses:
                    mean_aux = torch.stack(aux_losses).mean()
                    loss = loss + self.config.aux_loss_weight * mean_aux

            # Coherence Kernel write-cost (laziness) penalty:
            if self.config.use_coherence_kernel and self.training and self.config.coherence_laziness_lambda > 0:
                write_penalties = [
                    block.last_write_loss for block in self.blocks
                    if hasattr(block, "last_write_loss") and block.last_write_loss is not None
                ]
                if write_penalties:
                    mean_write = torch.stack(write_penalties).mean()
                    loss = loss + self.config.coherence_laziness_lambda * mean_write

            # Hierarchical Cognitive Memory regularizers (attractor diversity & thought coherence)
            if self.config.use_hierarchical_memory and self.training:
                mem_losses = [
                    block.last_mem_loss for block in self.blocks
                    if hasattr(block, "last_mem_loss") and block.last_mem_loss is not None
                ]
                if mem_losses:
                    mean_mem = torch.stack(mem_losses).mean()
                    loss = loss + getattr(self.config, "memory_loss_weight", 0.01) * mean_mem

            return None, loss
        else:
            logits = self.lm_head(x)
            return logits, None

    def get_memory_stats(self) -> dict:
        """Returns aggregate statistics for all memory tiers across layers."""
        stats = {}
        for i, b in enumerate(self.blocks):
            if hasattr(b, "memory_layer") and b.memory_layer is not None:
                stats[f"layer_{i}_tier"] = b.memory_layer.tier
                gm = b.memory_layer.last_gate_mean
                stats[f"layer_{i}_gate_mean"] = gm.item() if isinstance(gm, torch.Tensor) else gm
                if b.memory_layer.tier == "semantic" and hasattr(b.memory_layer.memory, "last_entropy"):
                    stats[f"layer_{i}_hopfield_entropy"] = b.memory_layer.memory.last_entropy
            if hasattr(b, "external_retriever") and b.external_retriever is not None:
                if "ext_gate_mean" in b.last_stats:
                    eg = b.last_stats["ext_gate_mean"]
                    stats[f"layer_{i}_ext_gate"] = eg.item() if isinstance(eg, torch.Tensor) else eg
                if "ext_sim" in b.last_stats:
                    es = b.last_stats["ext_sim"]
                    stats[f"layer_{i}_ext_sim"] = es.item() if isinstance(es, torch.Tensor) else es
        return stats

    def get_coherence_stats(self) -> dict:
        """Returns aggregate statistics for all coherence gates across layers."""
        stats = {
            "gate_attn_mean": [],
            "gate_attn_closed": [],
            "gate_mlp_mean": [],
            "gate_mlp_closed": [],
            "write_l1": [],
        }
        for block in self.blocks:
            if hasattr(block, "last_stats"):
                for k in ("gate_attn_mean", "gate_attn_closed", "gate_mlp_mean", "gate_mlp_closed"):
                    if k in block.last_stats:
                        v = block.last_stats[k]
                        stats[k].append(v.item() if isinstance(v, torch.Tensor) else v)
            if hasattr(block, "last_write_loss") and block.last_write_loss is not None:
                stats["write_l1"].append(block.last_write_loss.detach().item())

        out = {}
        for k, v in stats.items():
            out[k] = float(sum(v) / len(v)) if v else 0.0
        return out

    def get_num_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        shelf_bank: Optional[object] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation.
        During generation over long context, past tokens can scale to arbitrarily long sequences.
        repetition_penalty > 1.0 discourages re-using tokens already in the context
        (CTRL-style: positives are divided, negatives multiplied by the penalty).
        """
        self.eval()
        idx = prompt_tokens.clone()
        max_len = self.config.max_seq_len
        spilled_until = 0
        chunk_sz = getattr(shelf_bank, "chunk_size", self.config.chunk_size) if shelf_bank is not None else self.config.chunk_size
        ctx_mgr = (
            shelf_bank.temporary_shelves()
            if (shelf_bank is not None and hasattr(shelf_bank, "temporary_shelves"))
            else nullcontext()
        )

        with ctx_mgr:
            for _ in range(max_new_tokens):
                if idx.size(1) > max_len:
                    overflow = idx.size(1) - max_len
                    if shelf_bank is not None and hasattr(shelf_bank, "ingest_tokens"):
                        if spilled_until == 0:
                            for b_i in range(idx.size(0)):
                                shelf_bank.ingest_tokens(idx[b_i, :overflow])
                            spilled_until = overflow
                        elif overflow - spilled_until >= chunk_sz:
                            n_full = ((overflow - spilled_until) // chunk_sz) * chunk_sz
                            end_sp = spilled_until + n_full
                            for b_i in range(idx.size(0)):
                                shelf_bank.ingest_tokens(idx[b_i, spilled_until:end_sp])
                            spilled_until = end_sp
                    idx_cond = idx[:, -max_len:]
                else:
                    idx_cond = idx

                logits, _ = self(idx_cond, shelf_bank=shelf_bank)
                next_logits = logits[:, -1, :] / max(temperature, 1e-5)

                if repetition_penalty and repetition_penalty != 1.0:
                    token_ids = torch.unique(idx_cond)
                    pen = torch.ones_like(next_logits)
                    pen[:, token_ids] = repetition_penalty
                    next_logits = torch.where(next_logits < 0, next_logits * pen, next_logits / pen)

                if top_k > 0:
                    v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                    next_logits[next_logits < v[:, [-1]]] = -float("Inf")

                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)

                    sorted_indices_to_remove = cumulative_probs > top_p
                    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                    sorted_indices_to_remove[..., 0] = 0

                    indices_to_remove = sorted_indices[sorted_indices_to_remove]
                    next_logits[:, indices_to_remove] = -float("Inf")

                probs = F.softmax(next_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
                idx = torch.cat((idx, next_token), dim=1)

        return idx
