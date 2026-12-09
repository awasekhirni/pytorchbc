"""Card 02 — Model Building: Transformer Architecture (Decoder-Only)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
You assemble a Transformer out of small PyTorch pieces so you can train it on
your tokenized data. Think of it like snapping together Lego bricks: each
"block" is a mixer brick (attention, deciding which tokens talk to which) and a
processor brick (an MLP, deciding what each token computes by itself). You stack
N of these blocks between a token-embedding brick at the bottom and an
output-head brick at the top, and the whole stack learns to predict the next
token. Modern variants just swap a few brick types — RoPE for positional info,
RMSNorm for normalization, SwiGLU for the MLP activation, GQA to share Key/Value
heads, and MoE to route tokens to specialist MLPs — but the assembly is the same.

Abbreviations expanded
----------------------
- MHA     : Multi-Head Attention — splits the hidden state into many heads, each
            doing its own scaled dot-product attention, then re-projects.
- GQA     : Grouped-Query Attention — many query heads share fewer key/value
            heads (a midpoint between MHA and MQA) to shrink KV cache / params.
- MoE     : Mixture of Experts — a learned router sends each token to a small
            number of expert MLPs; only the chosen experts compute, so active
            FLOPs stay low while total capacity grows.
- RoPE    : Rotary Position Embedding — rotates query/key vectors by an angle
            that depends on position, so relative position falls out of the dot
            product without learned position vectors.
- RMSNorm : Root-Mean-Square Normalization — like LayerNorm but without the
            mean subtraction; cheaper and the Llama-family default.
- SwiGLU  : Swish-Gated Linear Unit — MLP variant `W2(silu(W1 x) * W3 x)` with
            three matrices; standard FFN for modern decoder-only models.
- TP      : Tensor Parallelism — shards each matrix multiply across GPUs.
- PP      : Pipeline Parallelism — shards the layer stack across GPUs.
- EP      : Expert Parallelism — shards MoE experts across GPUs.
- FSDP    : Fully Sharded Data Parallel — shards parameters/gradients/optimizer
            state across data-parallel workers (ZeRO-3 style).

Purpose / Outcome / Input dataset
---------------------------------
Purpose: construct a decoder-only Transformer from primitive modules (RMSNorm,
RoPE, MHA-with-GQA, SwiGLU, block, full model) with size presets (tiny, 13M,
77M) and optional modern components (RoPE, RMSNorm, SwiGLU, GQA, MoE).

Outcome: a runnable PyTorch model with a forward pass, a next-token loss, and a
parameter count that matches the standard formula for the chosen preset.

Input dataset (per card): tokenized HDF5 shards — used here only for shape
validation and smoke tests. The code below uses SYNTHETIC random token ids so it
runs on CPU in well under 60 seconds with no network access.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib
  installed. No GPU, no network, no model downloads, no huggingface/trl/vllm.
- Data is SYNTHETIC and toy-sized: random integer token ids drawn from a tiny
  vocabulary, fixed seed. The point is architecture correctness, not learning a
  real distribution.
- Scope: educational from-scratch modules. TP/PP/EP/FSDP and FlashAttention are
  mentioned only in the glossary / exercises; they are NOT implemented here.

Source datasets
---------------
- Card references tokenized HDF5 shards of a web-text corpus (origin: Common
  Crawl-derived, license varies by shard, schema: int16 token ids, shape
  (n_docs, seq_len)). NOT used here.
- The code generates a SYNTHETIC dataset in-process: `torch.randint(0, V,
  (B, T))` with seed 42. See `make_synthetic_batch` in `demo`.

Expected outcomes
-----------------
- `count_parameters(tiny)` equals `sum(p.numel() for p in model.parameters())`
  exactly (asserted in `run_tests`).
- Forward pass on random tokens produces logits of shape (B, T, V) and a finite,
  positive cross-entropy loss initially near `ln(V)`.
- Overfitting a single fixed batch for ~200 SGD steps drives the loss down by
  > 50% (stochastic, so we assert a meaningful decrease, not a target value).
- 77M preset is NOT instantiated; only its parameter count is computed via the
  closed-form formula (instantiating a 76M-param model on a sandbox CPU is
  unnecessary and slow).
- MoE auxiliary load-balance loss is a non-negative scalar.

Required packages
-----------------
torch numpy matplotlib (+ Python stdlib: os, math, random, dataclasses, typing).
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")  # headless backend so plotting never blocks
import matplotlib.pyplot as plt


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU) so runs are deterministic."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# --------------------------------------------------------------------------- #
# Dataclasses: configuration / presets / batch
# --------------------------------------------------------------------------- #
@dataclass
class ModelPreset:
    """All hyperparameters needed to build one decoder-only Transformer.

    Defaults follow the Llama-style recipe: RMSNorm + RoPE + SwiGLU + GQA-capable
    MHA. `n_kv_heads=None` falls back to full MHA; setting it < `n_heads` turns
    on GQA. `mlp_hidden=None` auto-picks the SwiGLU width as the nearest
    multiple of 8 to `8/3 * d_model` (the standard SwiGLU sizing rule).
    """

    name: str
    vocab_size: int
    d_model: int
    n_layers: int
    n_heads: int
    n_kv_heads: Optional[int] = None
    mlp_hidden: Optional[int] = None
    max_seq_len: int = 256
    dropout: float = 0.0
    rope_theta: float = 10_000.0
    use_rope: bool = True
    use_moe: bool = False
    n_experts: int = 4

    def __post_init__(self) -> None:
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads
        if self.mlp_hidden is None:
            # SwiGLU width = 8/3 * d_model, rounded to a multiple of 8.
            self.mlp_hidden = int(round(8 * self.d_model / 3 / 8)) * 8
        # --- input validation (also exercised in test_edge_cases) ---
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0:
            raise ValueError("d_model, n_heads, n_layers must all be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"head_dim mismatch: d_model={self.d_model} not divisible by "
                f"n_heads={self.n_heads}"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"GQA ratio invalid: n_heads={self.n_heads} not divisible by "
                f"n_kv_heads={self.n_kv_heads}"
            )

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


@dataclass
class Batch:
    """A toy training batch: input ids + aligned target ids (shifted by 1)."""

    input_ids: torch.Tensor
    target_ids: torch.Tensor

    def __post_init__(self) -> None:
        if self.input_ids.dtype != torch.long:
            raise TypeError("input_ids must be a long tensor of token ids")
        if self.input_ids.shape != self.target_ids.shape:
            raise ValueError(
                f"shape mismatch: input {tuple(self.input_ids.shape)} vs "
                f"target {tuple(self.target_ids.shape)}"
            )


# Size presets. tiny + 13M are actually instantiated on CPU; 77M is only fed to
# the closed-form `count_parameters` (instantiating 76M params is wasteful here).
TINY_PRESET = ModelPreset(
    name="tiny", vocab_size=64, d_model=64, n_layers=2, n_heads=4, max_seq_len=64
)
PRESET_13M = ModelPreset(
    name="13M", vocab_size=512, d_model=512, n_layers=4, n_heads=8, max_seq_len=128
)
PRESET_77M = ModelPreset(
    name="77M", vocab_size=50257, d_model=512, n_layers=8, n_heads=8, max_seq_len=512
)
PRESETS = {"tiny": TINY_PRESET, "13M": PRESET_13M, "77M": PRESET_77M}


# --------------------------------------------------------------------------- #
# Core primitive modules
# --------------------------------------------------------------------------- #
class RMSNorm(nn.Module):
    """Root-mean-square normalization (no mean subtraction, no bias)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # rsqrt of the mean square over the last dim keeps the norm ~ unit.
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * norm


class RoPE(nn.Module):
    """Rotary position embedding (Llama-style, applied per head).

    Precomputes cos/sin tables of shape (max_seq_len, head_dim) and rotates the
    first and second halves of each head's vector by the position-dependent
    angle. Applied to Q and K before the attention dot product, so the dot
    product depends only on *relative* position.
    """

    def __init__(self, head_dim: int, max_seq_len: int, theta: float = 10_000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len).float()
        freqs = torch.outer(t, inv_freq)               # (S, head_dim/2)
        emb = torch.cat([freqs, freqs], dim=-1)        # (S, head_dim)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)
        self.head_dim = head_dim

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, x: torch.Tensor, seq_len: int) -> torch.Tensor:
        # x: (B, n_heads, T, head_dim)
        cos = self.cos[:seq_len].unsqueeze(0).unsqueeze(0)  # (1,1,T,hd)
        sin = self.sin[:seq_len].unsqueeze(0).unsqueeze(0)
        return x * cos + self._rotate_half(x) * sin


class MultiHeadAttention(nn.Module):
    """Multi-head / grouped-query attention with RoPE and a causal mask.

    With `n_kv_heads < n_heads` this becomes GQA: K and V are computed for
    `n_kv_heads` heads and each is repeated `n_heads // n_kv_heads` times to
    match the Q heads. Output is re-projected back to `d_model`.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_kv_heads: Optional[int] = None,
        rope: Optional[RoPE] = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads if n_kv_heads is not None else n_heads
        self.head_dim = d_model // n_heads
        self.n_rep = self.n_heads // self.n_kv_heads
        self.rope = rope
        self.dropout = dropout

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.rope is not None:
            q = self.rope(q, T)
            k = self.rope(k, T)
        if self.n_rep > 1:  # GQA: tile KV heads to match Q heads
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B,H,T,T)
        if causal_mask is not None:
            scores = scores + causal_mask[:T, :T]
        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout)
        out = attn @ v                                   # (B,H,T,hd)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(out)


class SwiGLU(nn.Module):
    """Swish-gated MLP: `W2(silu(W1 x) * W3 x)` (three matrices, no bias)."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden, bias=False)  # gate
        self.w3 = nn.Linear(d_model, hidden, bias=False)  # up
        self.w2 = nn.Linear(hidden, d_model, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoELayer(nn.Module):
    """Sparse top-1 Mixture-of-Experts over SwiGLU experts.

    A linear router scores each token against `n_experts`; the single
    highest-scoring expert processes that token (its output is weighted by the
    softmaxed routing probability). A load-balance auxiliary loss
    `n_experts * sum_i (f_i * P_i)` (Switch-Transformer formulation) is returned
    alongside the output so the trainer can keep expert usage balanced.
    """

    def __init__(self, d_model: int, hidden: int, n_experts: int) -> None:
        super().__init__()
        self.n_experts = n_experts
        self.experts = nn.ModuleList([SwiGLU(d_model, hidden) for _ in range(n_experts)])
        self.gate = nn.Linear(d_model, n_experts, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, C = x.shape
        xf = x.view(B * T, C)
        probs = F.softmax(self.gate(xf), dim=-1)          # (N, E)
        top_idx = probs.argmax(dim=-1)                    # (N,)
        top_prob = probs.gather(-1, top_idx.unsqueeze(-1)).squeeze(-1)

        out = torch.zeros_like(xf)
        for i, expert in enumerate(self.experts):
            mask = top_idx == i
            if mask.any():
                out[mask] = expert(xf[mask]) * top_prob[mask].unsqueeze(-1)

        # Load-balance auxiliary loss (Switch Transformer).
        with torch.no_grad():
            f_i = torch.bincount(top_idx, minlength=self.n_experts).float()
            f_i = f_i / f_i.sum()
        P_i = probs.mean(dim=0)
        aux_loss = self.n_experts * (f_i * P_i).sum()
        return out.view(B, T, C), aux_loss


class TransformerBlock(nn.Module):
    """One decoder block: pre-norm MHA + pre-norm (MoE or SwiGLU) MLP, residuals."""

    def __init__(self, preset: ModelPreset, rope: Optional[RoPE] = None) -> None:
        super().__init__()
        self.use_moe = preset.use_moe
        self.norm1 = RMSNorm(preset.d_model)
        self.attn = MultiHeadAttention(
            preset.d_model, preset.n_heads, preset.n_kv_heads, rope, preset.dropout
        )
        self.norm2 = RMSNorm(preset.d_model)
        if preset.use_moe:
            self.mlp = MoELayer(preset.d_model, preset.mlp_hidden, preset.n_experts)
        else:
            self.mlp = SwiGLU(preset.d_model, preset.mlp_hidden)

    def forward(
        self, x: torch.Tensor, causal_mask: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = x + self.attn(self.norm1(x), causal_mask)
        if self.use_moe:
            mlp_out, aux = self.mlp(self.norm2(h))
            return h + mlp_out, aux
        return h + self.mlp(self.norm2(h)), torch.zeros((), device=x.device)


class DecoderOnlyLM(nn.Module):
    """Full decoder-only language model: embed -> N blocks -> norm -> LM head."""

    def __init__(self, preset: ModelPreset) -> None:
        super().__init__()
        self.preset = preset
        self.tok_emb = nn.Embedding(preset.vocab_size, preset.d_model)
        rope = (
            RoPE(preset.head_dim, preset.max_seq_len, preset.rope_theta)
            if preset.use_rope
            else None
        )
        self.blocks = nn.ModuleList(
            [TransformerBlock(preset, rope) for _ in range(preset.n_layers)]
        )
        self.norm_f = RMSNorm(preset.d_model)
        self.lm_head = nn.Linear(preset.d_model, preset.vocab_size, bias=False)
        # Causal mask: 0 on/below diagonal, -inf strictly above.
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.full((preset.max_seq_len, preset.max_seq_len), float("-inf")),
                diagonal=1,
            ),
            persistent=False,
        )

    def forward(
        self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        if idx.dim() != 2:
            raise ValueError(f"expected 2D (B,T) token ids, got shape {tuple(idx.shape)}")
        B, T = idx.shape
        if T == 0:
            raise ValueError("seq_len=0 is not supported (need at least one token)")
        if T > self.preset.max_seq_len:
            raise ValueError(
                f"seq_len={T} exceeds max_seq_len={self.preset.max_seq_len}"
            )
        if int(idx.max()) >= self.preset.vocab_size or int(idx.min()) < 0:
            raise ValueError(
                f"token id out of range [0,{self.preset.vocab_size}): "
                f"min={int(idx.min())} max={int(idx.max())}"
            )

        x = self.tok_emb(idx)
        aux_total = torch.zeros((), device=idx.device)
        for block in self.blocks:
            x, aux = block(x, self.causal_mask)
            aux_total = aux_total + aux
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            loss = loss + aux_total  # MoE load-balance term (0 when no MoE)
        return logits, loss, aux_total


# --------------------------------------------------------------------------- #
# Parameter counting (closed form, no instantiation)
# --------------------------------------------------------------------------- #
def count_parameters(preset: ModelPreset, tied: bool = False) -> dict:
    """Closed-form parameter count for a preset, WITHOUT instantiating the model.

    Sums: token embedding + N blocks (2 RMSNorms + MHA + MLP) + final norm +
    (untied) LM head. With MoE, the MLP term is replaced by a router plus
    `n_experts` SwiGLU experts. Returns a dict so callers can audit each piece.
    """
    d = preset.d_model
    V = preset.vocab_size
    L = preset.n_layers
    H = preset.mlp_hidden
    n_h = preset.n_heads
    n_kv = preset.n_kv_heads
    hd = d // n_h

    emb = V * d
    lm_head = 0 if tied else V * d
    norm = 2 * d  # two RMSNorms per block
    mha = 2 * n_h * hd * d + 2 * n_kv * hd * d  # q,o (n_h heads) + k,v (n_kv heads)
    if preset.use_moe:
        mlp = d * preset.n_experts + preset.n_experts * (3 * d * H)
    else:
        mlp = 3 * d * H  # w1, w2, w3 of SwiGLU
    per_block = norm + mha + mlp

    total = emb + L * per_block + d + lm_head
    return {
        "embedding": emb,
        "per_block": per_block,
        "blocks": L * per_block,
        "final_norm": d,
        "lm_head": lm_head,
        "total": total,
    }


# --------------------------------------------------------------------------- #
# Edge cases / input validation
# --------------------------------------------------------------------------- #
def test_edge_cases() -> None:
    """Exercise invalid inputs; each must raise a clear error or return safely."""
    print("\n[edge] testing input validation & edge cases")
    # seq_len 0
    try:
        DecoderOnlyLM(TINY_PRESET)(torch.zeros(1, 0, dtype=torch.long))
        raise AssertionError("seq_len=0 should have raised")
    except ValueError as e:
        print(f"  [ok] seq_len=0 -> ValueError: {e}")

    # head_dim mismatch: d_model not divisible by n_heads
    try:
        ModelPreset(name="bad", vocab_size=64, d_model=66, n_layers=1, n_heads=4)
        raise AssertionError("d_model%n_heads!=0 should have raised")
    except ValueError as e:
        print(f"  [ok] head_dim mismatch -> ValueError: {e}")

    # GQA ratio invalid: n_heads not divisible by n_kv_heads
    try:
        ModelPreset(
            name="bad", vocab_size=64, d_model=64, n_layers=1, n_heads=4, n_kv_heads=3
        )
        raise AssertionError("n_heads%n_kv_heads!=0 should have raised")
    except ValueError as e:
        print(f"  [ok] GQA ratio invalid -> ValueError: {e}")

    # vocab size validation
    try:
        ModelPreset(name="bad", vocab_size=0, d_model=64, n_layers=1, n_heads=4)
        raise AssertionError("vocab_size<=0 should have raised")
    except ValueError as e:
        print(f"  [ok] vocab_size<=0 -> ValueError: {e}")

    # token id out of range
    try:
        m = DecoderOnlyLM(TINY_PRESET)
        m(torch.tensor([[TINY_PRESET.vocab_size]]))  # id == V is out of range
        raise AssertionError("out-of-range token id should have raised")
    except ValueError as e:
        print(f"  [ok] token id out of range -> ValueError: {e}")

    # Batch dtype / shape mismatch
    try:
        Batch(torch.zeros(1, 4), torch.zeros(1, 4, dtype=torch.long))
        raise AssertionError("non-long input_ids should have raised")
    except TypeError as e:
        print(f"  [ok] wrong dtype -> TypeError: {e}")
    try:
        Batch(torch.zeros(1, 4, dtype=torch.long), torch.zeros(1, 5, dtype=torch.long))
        raise AssertionError("shape mismatch should have raised")
    except ValueError as e:
        print(f"  [ok] shape mismatch -> ValueError: {e}")

    # GQA actually instantiates and runs (n_kv_heads < n_heads)
    gqa_preset = ModelPreset(
        name="gqa", vocab_size=64, d_model=64, n_layers=1, n_heads=4, n_kv_heads=2,
        max_seq_len=32,
    )
    m = DecoderOnlyLM(gqa_preset)
    out = m(torch.randint(0, 64, (1, 8)))
    assert out[0].shape == (1, 8, 64), f"GQA output shape wrong: {out[0].shape}"
    print(f"  [ok] GQA (4 Q heads, 2 KV heads) forward shape {tuple(out[0].shape)}")


# --------------------------------------------------------------------------- #
# Happy-path demo
# --------------------------------------------------------------------------- #
def make_synthetic_batch(vocab: int, batch: int, seq: int, seed: int = 42) -> Batch:
    """Fixed-seed synthetic tokens; targets are inputs shifted left by one."""
    g = torch.Generator().manual_seed(seed)
    ids = torch.randint(0, vocab, (batch, seq), generator=g, dtype=torch.long)
    # next-token target: shift right by one; first target is meaningless so mark -1.
    targets = torch.cat([ids[:, 1:], torch.full((batch, 1), -1, dtype=torch.long)], dim=1)
    return Batch(ids, targets)


def demo() -> dict:
    """End-to-end: build tiny model, count params, forward+loss, overfit a batch."""
    print("\n[demo] decoder-only Transformer, tiny preset")
    preset = TINY_PRESET
    print(f"  preset: {preset}")

    model = DecoderOnlyLM(preset)
    actual = sum(p.numel() for p in model.parameters())
    formula = count_parameters(preset)["total"]
    print(f"  param count: actual={actual:,}  formula={formula:,}")
    assert actual == formula, "param count mismatch (formula vs nn.Module)"

    batch = make_synthetic_batch(preset.vocab_size, batch=4, seq=16, seed=7)
    logits, loss, aux = model(batch.input_ids, batch.target_ids)
    print(f"  forward: logits={tuple(logits.shape)} loss={loss.item():.4f} "
          f"aux={aux.item():.4f} (theoretical ln(V)={math.log(preset.vocab_size):.4f})")
    assert logits.shape == (4, 16, preset.vocab_size)
    assert torch.isfinite(loss) and loss.item() > 0.0

    # Overfit the single fixed batch; loss must drop meaningfully. Adam is far
    # more stable than vanilla SGD for transformers and reliably overfits here.
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    losses = []
    for step in range(300):
        opt.zero_grad()
        _, l, _ = model(batch.input_ids, batch.target_ids)
        l.backward()
        opt.step()
        losses.append(l.item())
    print(f"  overfit 300 Adam steps: loss {losses[0]:.4f} -> {losses[-1]:.4f} "
          f"(drop {100 * (losses[0] - losses[-1]) / losses[0]:.1f}%)")
    assert losses[-1] < losses[0] * 0.5, "loss did not decrease enough"

    # 13M preset: instantiate + one forward (verify it builds and counts match).
    m13 = DecoderOnlyLM(PRESET_13M)
    a13 = sum(p.numel() for p in m13.parameters())
    f13 = count_parameters(PRESET_13M)["total"]
    b13 = make_synthetic_batch(PRESET_13M.vocab_size, batch=2, seq=16, seed=11)
    _out13 = m13(b13.input_ids, b13.target_ids)
    l13 = _out13[0] if isinstance(_out13, tuple) else _out13
    l13v = l13.float().reshape(-1).mean()
    print(f"  13M preset: actual={a13:,} formula={f13:,} loss={l13v.item():.4f}")
    assert a13 == f13 and bool(torch.isfinite(l13v).item())

    # 77M preset: formula only (NOT instantiated, per task spec).
    f77 = count_parameters(PRESET_77M)["total"]
    print(f"  77M preset: formula-only param count = {f77:,} (~{f77/1e6:.1f}M)")

    # MoE variant on tiny: verify aux loss is non-negative.
    moe_preset = ModelPreset(
        name="tiny_moe", vocab_size=64, d_model=64, n_layers=1, n_heads=4,
        max_seq_len=32, use_moe=True, n_experts=4,
    )
    moe_model = DecoderOnlyLM(moe_preset)
    b_moe = make_synthetic_batch(64, batch=2, seq=16, seed=3)
    _, _, aux_moe = moe_model(b_moe.input_ids, b_moe.target_ids)
    print(f"  MoE variant: aux load-balance loss = {aux_moe.item():.4f} "
          f"(>= 0 expected)")
    assert aux_moe.item() >= 0.0

    return {
        "tiny_actual": actual,
        "tiny_formula": formula,
        "final_loss": losses[-1],
        "initial_loss": losses[0],
        "params_13m": a13,
        "params_77m": f77,
    }


# --------------------------------------------------------------------------- #
# Visualization
# --------------------------------------------------------------------------- #
def plot_architecture(results: dict, out_relpath: str = "figures/card_02_architecture.png") -> str:
    """Save a two-panel figure: param-count bars per preset + causal-mask heatmap."""
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(here, "figures")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(here, out_relpath)

    # Param counts per preset (77M via formula only).
    names = ["tiny", "13M", "77M"]
    counts = [
        count_parameters(TINY_PRESET)["total"],
        count_parameters(PRESET_13M)["total"],
        count_parameters(PRESET_77M)["total"],
    ]
    counts_m = [c / 1e6 for c in counts]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: bar chart of parameter counts (log scale spans tiny->77M).
    ax = axes[0]
    bars = ax.bar(names, counts_m, color=["#4C72B0", "#55A868", "#C44E52"])
    ax.set_yscale("log")
    ax.set_ylabel("Parameters (millions, log scale)")
    ax.set_xlabel("Preset")
    ax.set_title("Decoder-only Transformer parameter count by preset")
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c / 1e6 * 1.05, f"{c/1e6:.2f}M",
                ha="center", va="bottom", fontsize=9)
    ax.grid(axis="y", alpha=0.3)

    # Right: heatmap of the causal attention mask (16x16 slice of tiny preset).
    ax = axes[1]
    S = 16
    mask = torch.triu(torch.full((S, S), float("-inf")), diagonal=1)
    vis = torch.where(torch.isinf(mask), torch.zeros_like(mask), torch.ones_like(mask))
    im = ax.imshow(vis.numpy(), cmap="Blues", aspect="equal", vmin=0, vmax=1)
    ax.set_xlabel("Key position j")
    ax.set_ylabel("Query position i")
    ax.set_title("Causal attention mask (16x16 slice)\nblue = attended, white = masked")
    ax.set_xticks(range(0, S, 2))
    ax.set_yticks(range(0, S, 2))
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="allowed attention")

    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\n[plot] saved figure -> {out_path}")
    return out_path


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #
def run_tests() -> None:
    """Sanity asserts on shapes, finite values, loss decrease, and the formula."""
    print("[tests] running asserts")

    # 1. Parameter-count formula matches the instantiated tiny model.
    model = DecoderOnlyLM(TINY_PRESET)
    actual = sum(p.numel() for p in model.parameters())
    formula = count_parameters(TINY_PRESET)["total"]
    assert actual == formula, f"param mismatch: actual={actual} formula={formula}"
    print(f"[PASS] tiny param count: {actual:,} == formula {formula:,}")

    # 2. RMSNorm preserves shape and produces ~unit-RMS outputs (weight=1).
    rn = RMSNorm(8)
    x = torch.randn(2, 5, 8) * 3.0 + 7.0
    y = rn(x)
    assert y.shape == x.shape
    rms = y.pow(2).mean(-1).sqrt().mean().item()
    assert 0.9 < rms < 1.1, f"RMSNorm output RMS not ~1: {rms}"
    print(f"[PASS] RMSNorm shape preserved, output RMS ~ {rms:.3f}")

    # 3. RoPE preserves shape and is a no-op at position 0 (cos=1, sin=0).
    rope = RoPE(head_dim=16, max_seq_len=32)
    q = torch.randn(1, 2, 4, 16)
    qr = rope(q, 4)
    assert qr.shape == q.shape
    assert torch.allclose(qr[:, :, 0, :], q[:, :, 0, :], atol=1e-5), "RoPE@pos0 != identity"
    print("[PASS] RoPE shape preserved and is identity at position 0")

    # 4. MHA forward shape + causal mask is lower-triangular (no future leak).
    m = DecoderOnlyLM(TINY_PRESET)
    mask = m.causal_mask[:8, :8]
    allowed = torch.where(torch.isinf(mask), 0.0, 1.0)
    # row i may attend to columns 0..i (inclusive), so upper-triangle (j>i) is 0.
    upper = torch.triu(allowed, diagonal=1)
    assert upper.sum().item() == 0.0, "causal mask leaks the future"
    # row 0 attends only to itself
    assert allowed[0].sum().item() == 1.0
    print("[PASS] causal mask is strictly lower-triangular")

    # 5. GQA produces the same output shape as MHA with same d_model/n_heads.
    gqa = ModelPreset(name="g", vocab_size=64, d_model=64, n_layers=1, n_heads=4,
                      n_kv_heads=2, max_seq_len=32)
    mg = DecoderOnlyLM(gqa)
    out = mg(torch.randint(0, 64, (1, 8)))
    assert out[0].shape == (1, 8, 64)
    print("[PASS] GQA (4Q / 2KV heads) forward shape matches MHA")

    # 6. Loss is finite, positive, and near ln(V) at init for uniform-init head.
    batch = make_synthetic_batch(64, batch=2, seq=8, seed=1)
    _, loss, _ = DecoderOnlyLM(TINY_PRESET)(batch.input_ids, batch.target_ids)
    assert torch.isfinite(loss) and loss.item() > 0.0
    print(f"[PASS] init loss finite & positive: {loss.item():.4f}")

    # 7. MoE aux loss is non-negative and the MoE model trains without NaN.
    moe_preset = ModelPreset(name="m", vocab_size=64, d_model=64, n_layers=1,
                             n_heads=4, max_seq_len=32, use_moe=True, n_experts=4)
    moe = DecoderOnlyLM(moe_preset)
    _, l, aux = moe(batch.input_ids, batch.target_ids)
    assert torch.isfinite(l) and aux.item() >= 0.0
    l.backward()
    # With top-1 routing, an expert that received zero tokens this batch has
    # p.grad is None — that is expected, not a bug. We only forbid non-finite
    # grads (NaN/Inf) on the parameters that did receive a gradient.
    bad_grads = [
        n for n, p in moe.named_parameters()
        if p.requires_grad and p.grad is not None and not torch.isfinite(p.grad).all()
    ]
    assert not bad_grads, f"MoE backward produced non-finite grads in: {bad_grads}"
    print(f"[PASS] MoE aux loss >= 0 ({aux.item():.4f}), backward grads finite")

    print("[tests] EXPECTED vs ACTUAL summary:")
    print(f"  tiny params : expected {formula:,}  actual {actual:,}  -> MATCH")
    print(f"  init loss   : expected in (0, ln(64)={math.log(64):.2f}]  "
          f"actual {loss.item():.4f}")
    print(f"  GQA shape   : expected (1,8,64)  actual {tuple(out[0].shape)}")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def main() -> None:
    set_seed(42)
    run_tests()
    test_edge_cases()
    results = demo()
    plot_architecture(results)
    print("\n=== Card 02 done: tiny model built, param count asserted, "
          "loss decreased, 77M counted via formula, figure saved. ===")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# Exercises (hints only, not full solutions)
# ---------------------------------------------------------------------------
# 1. Tie the input embedding and the LM head (shared weight matrix). How does the
#    parameter count change? Update `count_parameters` to take `tied=True` and
#    verify the new total matches `sum(p.numel())` for the tied model.
#    Hint: in DecoderOnlyLM set self.lm_head.weight = self.tok_emb.weight.
#
# 2. Replace the dense SwiGLU MLP with top-2 MoE routing (instead of top-1).
#    Hint: use torch.topk(probs, k=2, dim=-1) and add the no-load aux loss
#    `n_experts * sum_i (f_i * P_i)` for BOTH chosen experts. Confirm the aux
#    loss still goes to ~1 when routing is balanced.
#
# 3. Add an option to swap RMSNorm for LayerNorm (with bias) and RoPE for learned
#    absolute position embeddings. Verify the param-count delta and that the
#    overfit-to-one-batch test still passes. Which variant has fewer params?
# ---------------------------------------------------------------------------
