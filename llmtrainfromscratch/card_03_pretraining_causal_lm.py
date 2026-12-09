"""Card 03 — Pretraining (Causal Language Modeling)

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
Pretraining is like teaching a student to read by having them predict the next
word in millions of books. No one labels the data; the text labels itself: the
model reads a chunk of text, guesses the next byte, and updates itself based on
whether it was right. Repeat this millions of times and the random network
turns into a base language model that can then be fine-tuned for any downstream
task. We do a tiny CPU version of exactly this: build a small decoder, feed it
a stream of synthetic structured bytes, and watch the loss fall as it learns the
byte-level regularities of the stream.

Abbreviations expanded
----------------------
- DDP  : Distributed Data Parallel — PyTorch's replica-parallel training; each
         rank holds a full model copy, gradients are all-reduced after backward.
- FSDP : Fully Sharded Data Parallel — shards params/grads/optimizer state
         across ranks (ZeRO-3 style); materializes full layers only when needed.
- ZeRO : Zero Redundancy Optimizer — DeepSpeed's three-stage sharding of
         optimizer state (stage 1), +grads (stage 2), +params (stage 3 = FSDP).
- TP   : Tensor Parallelism — splits each weight matrix across GPUs (Megatron
         column/row parallel) so a single matmul uses multiple devices.
- PP   : Pipeline Parallelism — splits the layer stack across GPUs and pipelines
         micro-batches to keep all devices busy.
- MFU  : Model FLOPs Utilization — achieved FLOPs / peak hardware FLOPs; the
         standard throughput metric for pretraining (good = 45-55% on H100).
- bf16 : Brain Float 16 — 8-bit exponent / 7-bit mantissa; same range as fp32,
         ~7 bits of precision; the default mixed-precision dtype for training.
- FP8  : 8-bit floating point (E4M3 / E5M2); used on H100 with Transformer
         Engine to roughly double throughput and halve activation memory vs bf16.
- LR   : Learning Rate — step size applied by the optimizer to gradients.
- WSD  : Warmup-Stable-Decay — LR schedule: linear warmup, long constant stable
         phase, then short cosine decay; alternative to plain warmup+cosine.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: train a randomly-initialized Transformer on next-token prediction over
a packed token stream, producing a base checkpoint.

Outcome: a base checkpoint (here a tiny `decoder_lm.pt`) whose training loss has
decreased by a meaningful margin from the random-init value (~ln(vocab)); this
checkpoint seeds every downstream post-training stage.

Input dataset (per card): tokenized HDF5 shards of The Pile / TinyStories,
sequence-packed. The code below uses a SYNTHETIC byte-level corpus generated
in-process from a tiny context-free grammar with a fixed seed, so it runs on
CPU in well under 60 seconds with no network access.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/datasets/vllm.
- dtype is float32 because bf16 matmul kernels are unavailable on this CPU.
  Production pretraining wraps the forward/backward in
  `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` and on H100s also
  uses FP8 via Transformer Engine; memory and throughput roughly double.
- Single-process: DDP/FSDP/TP/PP are NOT exercised — in a multi-GPU setting
  they are drop-in wrappers around the model/optimizer and do not change the
  loss-curve behavior we demonstrate here.
- Data is SYNTHETIC and toy-sized (~13 KB) so the whole script runs on CPU in
  < 60 s. The corpus is generated from a fixed-seed CFG, not loaded from disk.

Source datasets
---------------
- The Pile: 825 GB diverse text corpus (EleutherAI, MIT/AI2 mixed license, 22
  subsets), commonly pre-tokenized into HDF5/parquet shards of int16 token ids.
- TinyStories: ~500 MB synthetic children's stories (CC-BY-4.0), used for small
  educational pretrains (e.g. the 13M preset referenced by the card).
- Neither is downloaded here. The code generates a SYNTHETIC corpus in-process
  via `generate_corpus`: sentences look like "aXbaYbaZb. " where X/Y/Z are drawn
  from a 6-symbol alphabet, so the next byte is highly position-structured and
  the tiny model can actually learn structure in a few hundred steps. See
  `generate_corpus` and `pack_sequences` for the generation/packing logic.

Expected outcomes
-----------------
- Random-init cross-entropy loss ≈ ln(vocab_size) = ln(256) ≈ 5.545 nats
  (tolerance ±2.0; weight tying is NOT used so init logits stay near-uniform).
- After ~100 optimizer steps with effective batch 16 the loss drops below ~3.0
  and the final loss is at least 1.0 nat below the initial loss (asserted).
- The training-loss curve (log y-axis) is monotone-ish decreasing with the
  expected noise from random micro-batch ordering.
- Checkpoint round-trips: state-dict saved with torch.save reloads into a fresh
  model and reproduces the loss to within 1e-3.
- LR schedule is non-increasing after warmup and ends at min_lr_ratio * max_lr.

Required packages
-----------------
torch, numpy, matplotlib (and the Python standard library).
"""
from __future__ import annotations

import os
import math
import random
import tempfile
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch (CPU) so runs are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


# ---------------------------------------------------------------------------
# Dataclasses for every stateful concept
# ---------------------------------------------------------------------------
@dataclass
class ModelConfig:
    """Architecture hyper-parameters for the tiny decoder-only LM."""
    vocab_size: int = 256          # byte-level vocabulary
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4               # head_dim = 64/4 = 16
    mlp_hidden: int = 176          # ~2.75x d_model, multiple of 8
    max_seq_len: int = 128
    rope_base: float = 10000.0
    norm_eps: float = 1e-6


@dataclass
class TrainConfig:
    """Pretraining-loop hyper-parameters.

    effective (global) batch = micro_batch * grad_accum. Grad accumulation
    simulates a larger batch than fits in memory; in production it pairs with
    DDP so global_batch = micro_batch * grad_accum * world_size.
    """
    seq_len: int = 48
    micro_batch: int = 8
    grad_accum: int = 2            # effective batch = 16 sequences
    n_steps: int = 100
    warmup_steps: int = 10
    max_lr: float = 3e-3
    min_lr_ratio: float = 0.1      # cosine decays to 10% of max_lr
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ckpt_every: int = 50
    seed: int = 42
    # NOTE: bf16 autocast is unavailable on CPU. Production wraps the forward
    # in `torch.autocast(device_type="cuda", dtype=torch.bfloat16)` and on H100
    # additionally uses FP8 (torch.float8_e4m3fn) via Transformer Engine.


@dataclass
class CorpusSpec:
    """CFG that generates the synthetic byte-level training corpus."""
    n_sentences: int = 1200
    pattern_chars: tuple[str, ...] = ("c", "d", "e", "f", "g", "h")
    seed: int = 42


# ---------------------------------------------------------------------------
# Core building blocks (RoPE + RMSNorm + SwiGLU, all from scratch)
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    """Root-mean-square layer norm (no mean subtraction, no bias)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * norm * self.weight


def apply_rope(x: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """Apply rotary positional embeddings to a (b, h, s, head_dim) tensor.

    Uses the GPT-NeoX interleaved-half formulation: split the head dim into two
    halves and rotate them by angles that grow with position so that the QK dot
    product depends on relative position only.
    """
    b, h, s, d = x.shape
    assert d % 2 == 0, "head_dim must be even for RoPE"
    half = d // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(s, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]              # (s, half)
    cos = angles.cos()[None, None, :, :]                   # (1,1,s,half)
    sin = angles.sin()[None, None, :, :]
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with RoPE applied to Q and K."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope_base = cfg.rope_base

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q = q.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, self.rope_base)
        k = apply_rope(k, self.rope_base)
        scale = self.head_dim ** -0.5
        att = (q @ k.transpose(-2, -1)) * scale            # (b,h,s,s)
        causal = torch.triu(torch.ones(s, s, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(causal, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = (att @ v).transpose(1, 2).reshape(b, s, d)
        return self.out(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block: W_down(silu(W_gate x) * W_up x)."""

    def __init__(self, d_model: int, hidden: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, hidden, bias=False)
        self.w_up = nn.Linear(d_model, hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class Block(nn.Module):
    """Pre-norm transformer decoder block: attention residual, then SwiGLU residual."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class DecoderLM(nn.Module):
    """Tiny from-scratch decoder-only Transformer (RoPE + RMSNorm + SwiGLU).

    Output head is NOT tied to the embedding table so that random-init logits
    stay near-uniform and the initial loss is ≈ ln(vocab_size), matching the
    debugging heuristic in the card. Production models often tie the head to
    the embedding (saves params); we skip it here for a cleaner init-loss check.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        x = self.embed(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, self.cfg.vocab_size),
                targets.view(-1),
                ignore_index=-1,
            )
        return logits, loss


# ---------------------------------------------------------------------------
# Synthetic corpus + sequence packing
# ---------------------------------------------------------------------------
def generate_corpus(spec: CorpusSpec) -> str:
    """Generate a tiny CFG corpus.

    Each sentence is the pattern "a<p>b" repeated three times then ". ":
        "aXbaYbaZb. "
    where X/Y/Z are drawn uniformly from `pattern_chars`. The next byte is
    therefore highly position-structured and learnable in a few hundred steps:
    after 'a' predict X (loss -> ln(6) ~ 1.79), after X predict 'b' (loss -> 0),
    after 'b' predict 'a' (loss -> 0), after '.' predict ' ' (loss -> 0).
    Theoretical optimal loss ~ 0.5 nat/byte.
    """
    rng = random.Random(spec.seed)
    sents = []
    for _ in range(spec.n_sentences):
        parts = [f"a{rng.choice(spec.pattern_chars)}b" for _ in range(3)]
        sents.append("".join(parts) + ". ")
    return "".join(sents)


def pack_sequences(text: str, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Byte-level sequence packing: concat the corpus, chunk to seq_len, shift.

    Returns (inputs, targets) each of shape (n_examples, seq_len). targets[i,t]
    is inputs[i,t+1], so the model learns next-byte prediction. Concatenation
    across sentence boundaries is intentional — this is "sequence packing" as
    used in production pretraining to avoid padding waste.
    """
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    data = list(text.encode("utf-8"))
    if len(data) < seq_len + 1:
        raise ValueError(
            f"corpus too small: {len(data)} bytes < seq_len+1={seq_len + 1}"
        )
    n = len(data) // (seq_len + 1)
    data = data[: n * (seq_len + 1)]
    arr = torch.tensor(data, dtype=torch.long).view(n, seq_len + 1)
    return arr[:, :-1].clone(), arr[:, 1:].clone()


# ---------------------------------------------------------------------------
# LR schedule: linear warmup + cosine decay (WSD would add a stable phase)
# ---------------------------------------------------------------------------
def lr_at_step(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to max_lr, then cosine decay to min_lr_ratio * max_lr.

    A WSD (Warmup-Stable-Decay) schedule is a strict generalization: insert a
    constant `stable` phase between warmup and decay. We keep the canonical
    warmup+cosine here for clarity; see the exercises.
    """
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    # -1 so progress reaches exactly 1.0 at the final step (n_steps-1), i.e. the
    # cosine bottoms out at min_lr on the last optimizer step.
    decay_steps = max(1, cfg.n_steps - cfg.warmup_steps - 1)
    progress = min(1.0, (step - cfg.warmup_steps) / decay_steps)
    min_lr = cfg.max_lr * cfg.min_lr_ratio
    return min_lr + 0.5 * (cfg.max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# Pretraining loop
# ---------------------------------------------------------------------------
def build_optimizer(model: nn.Module, cfg: TrainConfig) -> torch.optim.AdamW:
    """Decoupled AdamW: weight decay on weight matrices, none on norms/biases."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim == 1 else decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.max_lr,
        betas=(0.9, 0.95),
    )


def pretrain(
    model: DecoderLM,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    cfg: TrainConfig,
    ckpt_path: str,
) -> tuple[list[float], list[float]]:
    """Run the causal-LM pretraining loop.

    Implements: gradient accumulation (effective batch = micro_batch * grad_accum),
    per-step LR from `lr_at_step`, grad-norm clipping, and periodic checkpoints
    written to `ckpt_path` (a /tmp path so we never leave large files in
    download/). Returns (per-step mean loss, per-step lr).

    Production deltas (not exercised on CPU):
      - wrap model in DDP/FSDP; this loop body is unchanged.
      - forward under `torch.autocast(device_type="cuda", dtype=torch.bfloat16)`.
      - enable grad checkpointing on each Block to trade compute for memory.
      - sharded checkpoints (one file per rank) + async checkpointing.
    """
    n_examples = inputs.shape[0]
    if n_examples < cfg.micro_batch:
        raise ValueError(
            f"need >= {cfg.micro_batch} packed examples, got {n_examples}"
        )
    optim = build_optimizer(model, cfg)
    losses: list[float] = []
    lrs: list[float] = []
    cursor = 0

    for step in range(cfg.n_steps):
        lr = lr_at_step(step, cfg)
        for g in optim.param_groups:
            g["lr"] = lr
        lrs.append(lr)

        optim.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for _ in range(cfg.grad_accum):
            # Contiguous slices with wraparound — sequence packing means we
            # never pad; we just keep cycling through the packed stream.
            idxs = (cursor + torch.arange(cfg.micro_batch)) % n_examples
            cursor = (cursor + cfg.micro_batch) % n_examples
            _, loss = model(inputs[idxs], targets[idxs])
            # Scale by 1/grad_accum so the accumulated gradient averages the
            # micro-batches instead of summing them.
            (loss / cfg.grad_accum).backward()
            accum_loss += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()
        losses.append(accum_loss / cfg.grad_accum)

        if (step + 1) % cfg.ckpt_every == 0 or step == cfg.n_steps - 1:
            torch.save(
                {"step": step + 1, "model": model.state_dict(), "cfg": cfg},
                ckpt_path,
            )

    return losses, lrs


# ---------------------------------------------------------------------------
# Input validation & edge cases
# ---------------------------------------------------------------------------
def test_edge_cases() -> None:
    """Exercise input validation; each path must raise ValueError/AssertionError."""
    try:
        pack_sequences("abc", -1)
    except ValueError:
        print("[PASS] pack_sequences rejects non-positive seq_len")
    else:
        raise AssertionError("pack_sequences should reject seq_len<=0")

    try:
        pack_sequences("abc", 64)
    except ValueError:
        print("[PASS] pack_sequences rejects too-small corpus")
    else:
        raise AssertionError("pack_sequences should reject tiny corpus")

    bad = ModelConfig(d_model=66, n_heads=4)        # 66 % 4 != 0
    try:
        CausalSelfAttention(bad)
    except AssertionError:
        print("[PASS] attention rejects d_model not divisible by n_heads")
    else:
        raise AssertionError("attention should reject bad head divisibility")

    # lr_at_step must be non-increasing after warmup (cosine decay property).
    cfg = TrainConfig()
    post = [lr_at_step(s, cfg) for s in range(cfg.warmup_steps, cfg.n_steps)]
    assert all(post[i] >= post[i + 1] - 1e-9 for i in range(len(post) - 1)), \
        "LR must be non-increasing after warmup"
    print("[PASS] LR schedule is non-increasing after warmup")

    # Warmup must climb from ~0 to max_lr.
    assert abs(lr_at_step(0, cfg) - cfg.max_lr / cfg.warmup_steps) < 1e-9
    assert abs(lr_at_step(cfg.warmup_steps - 1, cfg) - cfg.max_lr) < 1e-9
    print("[PASS] LR warmup spans (0, max_lr]")

    # Final LR must equal min_lr_ratio * max_lr (cosine ends at pi).
    assert abs(lr_at_step(cfg.n_steps - 1, cfg) - cfg.max_lr * cfg.min_lr_ratio) < 1e-6
    print("[PASS] LR ends at min_lr_ratio * max_lr")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_training_loss(
    losses: list[float],
    lrs: list[float],
    out_path: str,
) -> None:
    """Save the training loss curve (log y-axis) plus the LR schedule."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
    steps = list(range(1, len(losses) + 1))
    ax1.semilogy(steps, losses, color="#1f77b4", label="train loss")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("cross-entropy loss (log scale)")
    ax1.set_title("Card 03 — Causal LM pretraining loss")
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="best")
    ax2.plot(steps, lrs, color="#d62728", label="learning rate")
    ax2.set_xlabel("optimizer step")
    ax2.set_ylabel("learning rate")
    ax2.set_title("Warmup + cosine decay schedule")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------
def demo() -> dict:
    """End-to-end pretraining on the synthetic CFG corpus; returns key metrics."""
    mcfg = ModelConfig()
    tcfg = TrainConfig()
    cs = CorpusSpec()

    print("\n[1/5] Generating synthetic CFG corpus...")
    text = generate_corpus(cs)
    print(f"      corpus size: {len(text)} bytes, sample: {text[:48]!r}")
    inputs, targets = pack_sequences(text, tcfg.seq_len)
    print(f"      packed: {inputs.shape[0]} sequences of length {inputs.shape[1]}")

    print("[2/5] Instantiating decoder-only Transformer...")
    set_seed(tcfg.seed)
    model = DecoderLM(mcfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"      {mcfg.n_layers}L d={mcfg.d_model} h={mcfg.n_heads} "
          f"vocab={mcfg.vocab_size}, params={n_params:,}")

    ckpt_dir = os.path.join(tempfile.gettempdir(), "card03_ckpt")
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt_path = os.path.join(ckpt_dir, "decoder_lm.pt")

    print("[3/5] Measuring random-init loss...")
    with torch.no_grad():
        _, init_loss = model(inputs[:tcfg.micro_batch], targets[:tcfg.micro_batch])
    init_loss = init_loss.item()
    expected_init = math.log(mcfg.vocab_size)
    print(f"      init loss = {init_loss:.4f}  (ln(vocab)={expected_init:.4f})")

    print("[4/5] Pretraining (float32 on CPU; production uses bf16/FP8)...")
    losses, lrs = pretrain(model, inputs, targets, tcfg, ckpt_path)
    final_loss = losses[-1]
    last10 = sum(losses[-10:]) / min(10, len(losses))
    print(f"      final loss = {final_loss:.4f}  (mean of last 10: {last10:.4f})")

    print("[5/5] Asserting meaningful loss decrease...")
    margin = init_loss - final_loss
    print(f"      decrease = {margin:.4f} nats")
    assert final_loss < init_loss - 1.0, \
        f"final {final_loss:.3f} not < init {init_loss:.3f} - 1.0"
    print(f"      checkpoint saved to: {ckpt_path}")

    return {
        "init_loss": init_loss,
        "final_loss": final_loss,
        "losses": losses,
        "lrs": lrs,
        "n_params": n_params,
        "ckpt_path": ckpt_path,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Sanity tests: shapes, finiteness, init-loss heuristic, overfit, ckpt."""
    mcfg = ModelConfig()
    set_seed(0)
    model = DecoderLM(mcfg)
    x = torch.randint(0, mcfg.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, mcfg.vocab_size), f"bad logits shape {logits.shape}"
    assert torch.isfinite(loss), "loss must be finite"
    print(f"[PASS] forward shapes: logits={tuple(logits.shape)}, loss={loss.item():.4f}")

    # Initial loss should be near ln(vocab) (we don't tie the head for this reason).
    set_seed(1)
    m2 = DecoderLM(mcfg)
    xb = torch.randint(0, mcfg.vocab_size, (4, 32))
    _, l0 = m2(xb, xb)
    ln_vocab = math.log(mcfg.vocab_size)
    assert abs(l0.item() - ln_vocab) < 2.0, \
        f"init loss {l0.item():.3f} too far from ln(vocab)={ln_vocab:.3f}"
    print(f"[PASS] init loss ≈ ln(vocab): {l0.item():.3f} vs {ln_vocab:.3f}")

    # Single-sequence overfit: AdamW must drive the loss down on one fixed batch.
    set_seed(2)
    m3 = DecoderLM(mcfg)
    opt = torch.optim.AdamW(m3.parameters(), lr=1e-2)
    xb = torch.randint(0, mcfg.vocab_size, (1, 32))
    yb = torch.cat([xb[:, 1:], xb[:, :1]], dim=1)        # shift by one
    first = None
    for _ in range(40):
        opt.zero_grad()
        _, l = m3(xb, yb)
        l.backward()
        opt.step()
        if first is None:
            first = l.item()
    last = l.item()
    assert last < first - 0.5, f"overfit failed: {first:.3f} -> {last:.3f}"
    print(f"[PASS] single-seq overfit: {first:.3f} -> {last:.3f}")

    # Checkpoint round-trip: reload state_dict into a fresh model.
    ckpt = os.path.join(tempfile.gettempdir(), "card03_test.pt")
    torch.save({"model": m3.state_dict()}, ckpt)
    m4 = DecoderLM(mcfg)
    m4.load_state_dict(torch.load(ckpt, weights_only=True)["model"])
    _, l4 = m4(xb, yb)
    assert abs(l4.item() - last) < 1e-3, \
        f"checkpoint round-trip mismatch: {l4.item():.6f} vs {last:.6f}"
    print(f"[PASS] checkpoint round-trip: loss={l4.item():.4f}")
    os.remove(ckpt)

    test_edge_cases()

    print("\nEXPECTED-vs-ACTUAL summary:")
    print(f"  forward logits shape : expected (2,16,256)  actual {tuple(logits.shape)}")
    print(f"  init loss            : expected ~{ln_vocab:.3f}  actual {l0.item():.3f}")
    print(f"  overfit decrease     : expected > 0.5 nat   actual {first - last:.3f}")


# ---------------------------------------------------------------------------
# Exercises (hints only — not solutions)
# ---------------------------------------------------------------------------
# EX 1: Replace the cosine-decay branch in `lr_at_step` with a WSD schedule
#        (warmup -> constant stable phase for the middle 60% of steps -> cosine
#        decay over the last 20%). Re-run and compare final loss and stability.
# EX 2: Add gradient checkpointing by wrapping each Block's forward in
#        `torch.utils.checkpoint.checkpoint`; measure the wall-clock / memory
#        tradeoff vs the current eager path on a longer seq_len.
# EX 3: Launch this script under `torchrun --nproc-per-node=2`, wrap `model`
#        in `torch.nn.parallel.DistributedDataParallel`, split the packed
#        stream across ranks, and verify the loss curve matches the
#        single-process run within float tolerance.


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed(42)
    run_tests()
    result = demo()
    here = os.path.dirname(os.path.abspath(__file__))
    fig_path = os.path.join(here, "figures", "card_03_pretraining_loss.png")
    plot_training_loss(result["losses"], result["lrs"], fig_path)
    print(
        f"\nSUMMARY  init={result['init_loss']:.3f} -> "
        f"final={result['final_loss']:.3f}  "
        f"params={result['n_params']:,}  figure={fig_path}"
    )


if __name__ == "__main__":
    main()
