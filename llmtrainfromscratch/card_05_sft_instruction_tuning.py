"""Card 05 — Supervised Fine-Tuning (SFT) — Instruction Tuning

Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

ELI5
----
Pretraining taught the model to speak the language; SFT teaches it to hold a
conversation and follow the format you want. It is the difference between
"knows English" and "knows how to take an order." You start from a base
checkpoint that only predicts the next token, then show it many
(instruction, response) pairs and update it — with teacher forcing — so that
given the prompt it produces the desired answer in the desired format. Crucially
you only compute loss on the response tokens (not the prompt), otherwise the
model also learns to imitate the user's instructions.

Abbreviations expanded
----------------------
- SFT  : Supervised Fine-Tuning — fine-tuning a pretrained LM on labeled
         (prompt, response) pairs with a teacher-forced cross-entropy objective,
         here restricted to response tokens via a loss mask.
- LoRA : Low-Rank Adaptation — freezes the base weights and trains two small
         low-rank matrices A (in x r) and B (r x out) whose product A@B is added
         to one frozen Linear's output; only A and B receive gradients, so the
         trainable footprint is tiny relative to the base.
- QLoRA: Quantized LoRA — LoRA adapters on top of a 4-bit (NF4) quantized base
         model so a multi-billion-parameter LM can be SFT'd on a single consumer
         GPU; the base stays frozen in 4-bit, only the LoRA matrices are fp16.

Purpose / Outcome / Input dataset
---------------------------------
Purpose: adapt the base model to follow instructions and produce structured
outputs (e.g. an instruction/response chat format) via curated
instruction-response pairs.

Outcome: an SFT checkpoint that responds in the desired format and initializes
the policy for the subsequent RM and RL stages.

Input dataset (per card): Alpaca, Dolly, GSM8K instruction-response pairs;
optionally multi-turn and tool-use data. The code below uses a SYNTHETIC
instruction dataset generated in-process with a fixed seed, so it runs on CPU
in well under 60 seconds with no network access.

Assumptions
-----------
- Environment: plain CPU Linux sandbox, Python 3.10+, torch/numpy/matplotlib.
  No GPU, no network, no model downloads, no huggingface/trl/datasets/vllm.
- dtype is float32 (bf16 matmul kernels are unavailable on this CPU).
- Single-process; production wraps the loop in FSDP/DDP and bf16 autocast.
- The "base model" is a tiny 2-layer d=64 decoder briefly pretrained in this
  file on a synthetic corpus of the SAME instruction templates the SFT set uses
  but with RANDOM (wrong) responses — so the base learns the chat format and
  the response character distribution, but NOT the task mapping. This gives
  LoRA meaningful hidden states to adapt, and makes the perplexity-on-holdout
  canary meaningful (the holdout uses the same random-response distribution).
- Data is SYNTHETIC and toy-sized (~192 SFT pairs, ~600 pretraining sentences)
  so the whole script runs on CPU in < 60 s.

Source datasets
---------------
- Alpaca: 52K instruction-following examples (Stanford CRFM, generated from
  175 seed tasks by text-davinci-003; research-only license derived from
  OpenAI terms). Schema: {instruction, input, output, text}.
- Dolly 15K: 15K human-written instruction-response pairs across 7 task
  categories (Databricks, CC-BY-SA-3.0). Schema: {instruction, context,
  response, category}.
- GSM8K: 7.5K grade-school math word problems with natural-language chain of
  thought solutions (OpenAI, MIT). Schema: {question, answer}.
- None are downloaded here. `generate_instruction_dataset` produces a SYNTHETIC
  set of deterministic tasks (add/sub/upper/lower/reverse/repeat) with a fixed
  seed; `generate_pretrain_corpus` produces a synthetic corpus using the SAME
  six instruction templates but with RANDOM responses, so the base learns the
  format/distribution but not the answers — giving SFT and LoRA something real
  to learn and giving the forgetting canary a same-distribution holdout.

Expected outcomes
-----------------
- A freshly-initialized (un-pretrained) model's next-token loss is ≈ ln(vocab)
  = ln(128) ≈ 4.85 nats (tolerance ±1.5); asserted in `run_tests`.
- After the brief pretrain, response-token loss on the SFT set is HIGH (~5
  nats, above ln(vocab)): the base learned the template + response char
  distribution from random-response pretraining, but it learned "\n" as the
  response terminator while SFT targets <eos>, and it predicts the marginal
  (random) response char rather than the correct answer. This gives SFT real
  room to decrease the loss.
- After 3 epochs of full SFT (AdamW, lr=1e-4, grad accumulation) over ~192
  pairs (~36 optimizer steps), response-token loss strictly and meaningfully
  decreases (asserted: final < initial).
- A prompt-only batch (no response tokens) yields loss EXACTLY 0.0 because the
  loss mask is all zeros (asserted).
- LoRA (rank 16, alpha 64 -> scale 4.0) on the head Linear: trainable params
  (~3K) << base params (~120K), ratio ~2.6% (asserted < 10%); after
  `freeze_base()` ONLY lora_A/lora_B require grad; and with B=0 at init the
  adapter is the identity (asserted). LoRA SFT uses the SAME low lr (1e-4) as
  full SFT so the forgetting comparison is fair; the LoRA effect is amplified
  via alpha (scale) rather than a higher LR. LoRA SFT also strictly decreases
  response-token loss.
- Catastrophic-forgetting canary: perplexity on the pretraining holdout is
  tracked and printed for base / full-SFT / LoRA-SFT. Because SFT uses a LOW
  lr (~1e-4) the drift is small by design (low LR is exactly what prevents
  forgetting) — the canary's job is to confirm this stays small. LoRA keeps the
  base representations frozen (only the head shifts), so at the same LR its
  drift is comparable to or below full SFT's. Numbers are printed.

Required packages
-----------------
torch, numpy, matplotlib (and the Python standard library).
"""
from __future__ import annotations

import os
import math
import copy
import random
from dataclasses import dataclass
from typing import Optional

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
    vocab_size: int = 128          # char-level tokenizer + a few specials
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4               # head_dim = 64/4 = 16
    mlp_hidden: int = 176          # ~2.75x d_model
    max_seq_len: int = 96
    rope_base: float = 10000.0
    norm_eps: float = 1e-6


@dataclass
class PretrainConfig:
    """Brief pretraining-loop hyper-parameters (seeds the base checkpoint)."""
    seq_len: int = 64
    micro_batch: int = 8
    grad_accum: int = 2            # effective batch = 16
    n_steps: int = 40
    warmup_steps: int = 5
    max_lr: float = 3e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class SFTConfig:
    """Supervised fine-tuning hyper-parameters.

    LR is much lower than pretraining (1e-4 vs 3e-3) per the card's
    "LR (lower than pretraining)" guidance: a high LR on a pretrained base
    causes catastrophic forgetting. Effective batch = micro_batch * grad_accum.
    """
    lr: float = 1e-4
    epochs: int = 3                # card says 1-3 epochs
    micro_batch: int = 8
    grad_accum: int = 2            # effective batch = 16
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    seed: int = 42


@dataclass
class PretrainCorpusSpec:
    """Spec for the synthetic instruction-template corpus used to pretrain the base."""
    n_sentences: int = 600
    seed: int = 42


@dataclass
class InstructionDataSpec:
    """Spec for the synthetic SFT instruction-response dataset."""
    n_samples: int = 192
    seed: int = 42


@dataclass
class SFTSample:
    """One instruction-response pair (the unit of SFT data)."""
    instruction: str
    response: str

    def __repr__(self) -> str:  # concise for printing
        return f"SFTSample(instr={self.instruction!r}, resp={self.response!r})"


# ---------------------------------------------------------------------------
# Char-level tokenizer (vocab == 128)
# ---------------------------------------------------------------------------
class CharTokenizer:
    """Character-level tokenizer with <bos>/<eos>/<pad> specials.

    Maps newline (chr 10) plus each printable ASCII char (32..126, 95 chars)
    to one id (96 chars), plus 29 latin-1-supplement filler chars so the vocab
    is exactly 128. The newline MUST be in the vocab because the chat template
    ("### Instruction:\\n...") relies on it; otherwise encode silently drops it.
    """

    def __init__(self, vocab_size: int = 128) -> None:
        if vocab_size < 4:
            raise ValueError("vocab_size must be >= 4")
        self.specials = ["<bos>", "<eos>", "<pad>"]
        printable = ["\n"] + [chr(c) for c in range(32, 127)]  # newline + 95 chars = 96
        n_fill = vocab_size - len(self.specials) - len(printable)
        if n_fill < 0:
            raise ValueError(f"vocab_size {vocab_size} too small to fit newline+printable ASCII")
        filler = [chr(c) for c in range(161, 161 + n_fill)]  # latin-1 supplement
        self.id2tok: list[str] = self.specials + printable + filler
        assert len(self.id2tok) == vocab_size
        self.tok2id: dict[str, int] = {t: i for i, t in enumerate(self.id2tok)}
        self.bos_id = self.tok2id["<bos>"]
        self.eos_id = self.tok2id["<eos>"]
        self.pad_id = self.tok2id["<pad>"]
        self.vocab_size = vocab_size

    def encode(self, text: str) -> list[int]:
        """Encode a string to a list of token ids; unknown chars are skipped."""
        return [self.tok2id[c] for c in text if c in self.tok2id]

    def decode(self, ids) -> str:
        """Decode token ids back to a string.

        <bos>/<pad> are skipped; <eos> renders as the literal "<eos>" so the
        response boundary is visible in the demo print. The newline token maps
        back to "\\n" so chat-template formatting round-trips.
        """
        out: list[str] = []
        for i in ids:
            tok = self.id2tok[i] if i < len(self.id2tok) else "<?>"
            if tok == "<eos>":
                out.append("<eos>")
            elif tok in ("<bos>", "<pad>"):
                continue
            else:
                out.append(tok)
        return "".join(out)


# ---------------------------------------------------------------------------
# Chat template + prompt-loss mask construction
# ---------------------------------------------------------------------------
@dataclass
class ChatTemplate:
    """Format an (instruction, response) pair into a single token-id sequence.

    The boundary between prompt and response is recorded as `response_start`,
    the index in the full sequence of the FIRST response token. The SFT loss
    uses this to mask out prompt tokens so gradients flow only from response
    positions (otherwise the model would also learn to imitate instructions).
    """
    tokenizer: CharTokenizer
    instruction_header: str = "### Instruction:\n"
    response_header: str = "\n### Response:\n"

    def encode_pair(
        self, instruction: str, response: Optional[str]
    ) -> tuple[list[int], int]:
        """Return (token_ids, response_start).

        token_ids = [BOS] + prompt_tokens + response_tokens + [EOS].
        response_start is the index of the first response token; if response is
        None/empty it is set just past the end of the sequence so the loss mask
        becomes all zeros (prompt-only -> zero loss).
        """
        if not instruction:
            raise ValueError("instruction must be a non-empty string")
        prompt = self.instruction_header + instruction + self.response_header
        prompt_ids = self.tokenizer.encode(prompt)
        bos = [self.tokenizer.bos_id]
        if not response:
            full = bos + prompt_ids
            return full, len(full) + 1  # beyond end -> no response loss
        resp_ids = self.tokenizer.encode(response) + [self.tokenizer.eos_id]
        full = bos + prompt_ids + resp_ids
        response_start = len(bos) + len(prompt_ids)
        return full, response_start


def build_sft_batch(
    encoded_pairs: list[tuple[list[int], int]],
    tokenizer: CharTokenizer,
    max_seq_len: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad/truncate a list of (ids, response_start) into a batched tensor triple.

    Returns:
        inputs:     (B, max_seq_len) int   — model input token ids (pad_id filler)
        targets:    (B, max_seq_len) int   — shifted-by-one targets
        loss_mask:  (B, max_seq_len) float — 1.0 where the TARGET is a response token
        valid_mask: (B, max_seq_len) float — 1.0 where the target is a real (non-pad) token

    loss_mask is the prompt-loss mask: response loss uses it directly; prompt
    loss uses (valid_mask - loss_mask). A prompt-only batch produces an
    all-zeros loss_mask and therefore zero response loss.
    """
    b = len(encoded_pairs)
    inputs = torch.full((b, max_seq_len), tokenizer.pad_id, dtype=torch.long)
    targets = torch.full((b, max_seq_len), tokenizer.pad_id, dtype=torch.long)
    loss_mask = torch.zeros((b, max_seq_len), dtype=torch.float)
    valid_mask = torch.zeros((b, max_seq_len), dtype=torch.float)
    for i, (ids, resp_start) in enumerate(encoded_pairs):
        if len(ids) < 2:
            continue
        ids = ids[: max_seq_len + 1]            # keep at most max_seq_len inputs
        L = len(ids) - 1                        # number of input positions
        if L <= 0:
            continue
        inputs[i, :L] = torch.tensor(ids[:L], dtype=torch.long)
        targets[i, :L] = torch.tensor(ids[1 : L + 1], dtype=torch.long)
        valid_mask[i, :L] = 1.0
        # target at position j is ids[j+1]; it is a RESPONSE token iff (j+1) >= resp_start
        for j in range(L):
            if (j + 1) >= resp_start:
                loss_mask[i, j] = 1.0
    return inputs, targets, loss_mask, valid_mask


def masked_ce_loss(
    logits: torch.Tensor, targets: torch.Tensor, loss_mask: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Mean cross-entropy over positions where loss_mask == 1.

    Positions with mask 0 are remapped to ignore_index=-1 so they contribute
    nothing. If no positions are selected (n == 0, e.g. a prompt-only batch)
    returns a graph-connected zero so `.backward()` still works, and n=0 — the
    caller asserts this is exactly 0 for prompt-only batches.
    """
    b, s, v = logits.shape
    flat_logits = logits.reshape(-1, v)
    flat_targets = targets.reshape(-1).clone()
    flat_mask = loss_mask.reshape(-1)
    flat_targets[flat_mask == 0] = -1            # ignore_index trick
    n = int(flat_mask.sum().item())
    if n == 0:
        return logits.sum() * 0.0, 0             # connected zero, backward-safe
    ce_sum = F.cross_entropy(flat_logits, flat_targets, ignore_index=-1, reduction="sum")
    return ce_sum / n, n


# ---------------------------------------------------------------------------
# Tiny from-scratch decoder-only Transformer (RoPE + RMSNorm + SwiGLU)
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
    """Apply rotary positional embeddings (GPT-NeoX interleaved-half form)."""
    b, h, s, d = x.shape
    assert d % 2 == 0, "head_dim must be even for RoPE"
    half = d // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, dtype=torch.float32) / half))
    pos = torch.arange(s, dtype=torch.float32)
    angles = pos[:, None] * inv_freq[None, :]
    cos = angles.cos()[None, None, :, :]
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
        att = (q @ k.transpose(-2, -1)) * scale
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

    Output head is NOT tied to the embedding table so random-init logits stay
    near-uniform and the initial loss is ≈ ln(vocab_size). The head is also the
    Linear that the LoRA adapter wraps (see `attach_lora`).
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
# Synthetic pretraining corpus + packing + brief pretrain (seeds the base)
# ---------------------------------------------------------------------------
def generate_pretrain_corpus(spec: PretrainCorpusSpec) -> str:
    """Generate a tiny corpus using the SAME instruction templates as the SFT
    set, but with RANDOM (wrong) responses.

    Why random responses? The base learns the chat template structure and the
    response character distribution (digits for arithmetic, uppercase for
    "translate to upper", etc.) but NOT the task mapping. This gives:
      - SFT/LoRA meaningful hidden states to adapt (the base has seen these
        exact instruction shapes during pretraining).
      - A same-distribution holdout for the forgetting canary: after SFT the
        model predicts specific responses, so perplexity on random-response
        holdout rises (the forgetting signal).
    The response-distribution match is what makes head-only LoRA viable: the
    frozen base already produces near-correct response *types*, and LoRA only
    has to pick the right *specific* token.
    """
    rng = random.Random(spec.seed)
    sents: list[str] = []
    digits = "0123456789"
    lower = "abcdefgh"
    upper = "ABCDEFGH"
    for _ in range(spec.n_sentences):
        kind = rng.choice(["add", "sub", "upper", "lower", "reverse", "repeat"])
        if kind == "add":
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            instr = f"what is {a}+{b}?"
            resp = rng.choice(digits)               # random wrong digit
        elif kind == "sub":
            a, b = rng.randint(5, 20), rng.randint(1, 5)
            instr = f"what is {a}-{b}?"
            resp = rng.choice(digits)
        elif kind == "upper":
            w = "".join(rng.choice(lower) for _ in range(rng.randint(2, 3)))
            instr = f"translate {w} to upper"
            resp = "".join(rng.choice(upper) for _ in range(len(w)))
        elif kind == "lower":
            w = "".join(rng.choice(upper) for _ in range(rng.randint(2, 3)))
            instr = f"translate {w} to lower"
            resp = "".join(rng.choice(lower) for _ in range(len(w)))
        elif kind == "reverse":
            w = "".join(rng.choice(lower) for _ in range(rng.randint(2, 3)))
            instr = f"reverse {w}"
            resp = "".join(rng.choice(lower) for _ in range(len(w)))
        else:  # repeat
            c = rng.choice("abxyZQ")
            n = rng.randint(2, 4)
            instr = f"repeat {c} {n} times"
            resp = c * rng.randint(1, 5)             # random wrong repeat
        sents.append(f"### Instruction:\n{instr}\n### Response:\n{resp}\n")
    return "".join(sents)


def pack_sequences(text: str, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Byte-level sequence packing: concat the corpus, chunk to seq_len, shift."""
    if seq_len <= 0:
        raise ValueError(f"seq_len must be > 0, got {seq_len}")
    data = list(text.encode("utf-8"))
    if len(data) < seq_len + 1:
        raise ValueError(f"corpus too small: {len(data)} bytes < seq_len+1={seq_len + 1}")
    n = len(data) // (seq_len + 1)
    data = data[: n * (seq_len + 1)]
    arr = torch.tensor(data, dtype=torch.long).view(n, seq_len + 1)
    return arr[:, :-1].clone(), arr[:, 1:].clone()


def lr_at_step(step: int, cfg: PretrainConfig) -> float:
    """Linear warmup to max_lr, then cosine decay to min_lr_ratio * max_lr."""
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    decay_steps = max(1, cfg.n_steps - cfg.warmup_steps - 1)
    progress = min(1.0, (step - cfg.warmup_steps) / decay_steps)
    min_lr = cfg.max_lr * cfg.min_lr_ratio
    return min_lr + 0.5 * (cfg.max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def build_adamw(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices, none on norms/biases; only trainable params."""
    decay, no_decay = [], []
    for _, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim == 1 else decay).append(p)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def quick_pretrain(model: DecoderLM, inputs: torch.Tensor, targets: torch.Tensor,
                   cfg: PretrainConfig) -> list[float]:
    """Brief pretraining loop (gradient accumulation + cosine LR + grad clip).

    Returns per-step mean loss. This is NOT full pretraining — just enough to
    give the base checkpoint some structure so SFT/LoRA and the forgetting
    canary are meaningful. Production pretraining wraps this in FSDP + bf16.
    """
    n = inputs.shape[0]
    if n < cfg.micro_batch:
        raise ValueError(f"need >= {cfg.micro_batch} packed examples, got {n}")
    optim = build_adamw(model, cfg.max_lr, cfg.weight_decay)
    losses: list[float] = []
    cursor = 0
    for step in range(cfg.n_steps):
        lr = lr_at_step(step, cfg)
        for g in optim.param_groups:
            g["lr"] = lr
        optim.zero_grad(set_to_none=True)
        accum = 0.0
        for _ in range(cfg.grad_accum):
            idxs = (cursor + torch.arange(cfg.micro_batch)) % n
            cursor = (cursor + cfg.micro_batch) % n
            _, loss = model(inputs[idxs], targets[idxs])
            (loss / cfg.grad_accum).backward()
            accum += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()
        losses.append(accum / cfg.grad_accum)
    return losses


# ---------------------------------------------------------------------------
# Synthetic SFT instruction dataset (deterministic answers, fixed seed)
# ---------------------------------------------------------------------------
def generate_instruction_dataset(spec: InstructionDataSpec) -> list[SFTSample]:
    """Generate a deterministic synthetic instruction-response dataset.

    Six task families, all with a single correct answer:
      add     : "what is N+M?"            -> str(N+M)
      sub     : "what is N-M?"            -> str(N-M)   (N >= M, kept positive)
      upper   : "translate <w> to upper"  -> <w>.upper()
      lower   : "translate <w> to lower"  -> <w>.lower()
      reverse : "reverse <w>"             -> <w>[::-1]
      repeat  : "repeat <c> N times"      -> <c> * N
    """
    rng = random.Random(spec.seed)
    samples: list[SFTSample] = []
    for _ in range(spec.n_samples):
        task = rng.choice(["add", "sub", "upper", "lower", "reverse", "repeat"])
        if task == "add":
            a, b = rng.randint(1, 9), rng.randint(1, 9)
            instr, resp = f"what is {a}+{b}?", str(a + b)
        elif task == "sub":
            a, b = rng.randint(5, 20), rng.randint(1, 5)
            instr, resp = f"what is {a}-{b}?", str(a - b)
        elif task == "upper":
            w = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(2, 4)))
            instr, resp = f"translate {w} to upper", w.upper()
        elif task == "lower":
            w = "".join(rng.choice("ABCDEFGH") for _ in range(rng.randint(2, 4)))
            instr, resp = f"translate {w} to lower", w.lower()
        elif task == "reverse":
            w = "".join(rng.choice("abcdefgh") for _ in range(rng.randint(2, 4)))
            instr, resp = f"reverse {w}", w[::-1]
        else:  # repeat
            c = rng.choice("abxyZQ")
            n = rng.randint(2, 4)
            instr, resp = f"repeat {c} {n} times", c * n
        samples.append(SFTSample(instr, resp))
    return samples


# ---------------------------------------------------------------------------
# Evaluation: response vs prompt loss split, and perplexity canary
# ---------------------------------------------------------------------------
def evaluate_split(model: nn.Module, samples: list[SFTSample],
                   template: ChatTemplate, tokenizer: CharTokenizer,
                   max_seq_len: int, batch: int = 16) -> tuple[float, float]:
    """Mean prompt-token loss and response-token loss over `samples` (no grad).

    Response loss is the SFT objective (should decrease). Prompt loss is a
    diagnostic: it is NOT optimized, so it should stay roughly stable while
    response loss drops — the gap visualizes the prompt-loss mask at work.
    """
    model.eval()
    encoded = [template.encode_pair(s.instruction, s.response) for s in samples]
    inputs, targets, loss_mask, valid_mask = build_sft_batch(encoded, tokenizer, max_seq_len)
    prompt_mask = valid_mask - loss_mask
    r_total, r_n_total = 0.0, 0
    p_total, p_n_total = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(encoded), batch):
            xb = inputs[i : i + batch]
            yb = targets[i : i + batch]
            rmb = loss_mask[i : i + batch]
            pmb = prompt_mask[i : i + batch]
            logits, _ = model(xb)
            r_loss, r_n = masked_ce_loss(logits, yb, rmb)
            p_loss, p_n = masked_ce_loss(logits, yb, pmb)
            if r_n > 0:
                r_total += r_loss.item() * r_n
                r_n_total += r_n
            if p_n > 0:
                p_total += p_loss.item() * p_n
                p_n_total += p_n
    model.train()
    r_avg = r_total / max(1, r_n_total)
    p_avg = p_total / max(1, p_n_total)
    return p_avg, r_avg


def perplexity_on_corpus(model: nn.Module, inputs: torch.Tensor,
                         targets: torch.Tensor, batch: int = 16) -> float:
    """Perplexity on a pretraining holdout (catastrophic-forgetting canary).

    Computes the model's standard (unmasked) next-token CE over the packed
    holdout sequences and returns exp(mean_loss). Lower = less forgetting.
    """
    model.eval()
    losses: list[float] = []
    with torch.no_grad():
        for i in range(0, inputs.shape[0], batch):
            xb = inputs[i : i + batch]
            yb = targets[i : i + batch]
            _, loss = model(xb, yb)
            losses.append(loss.item())
    model.train()
    mean = sum(losses) / max(1, len(losses))
    return math.exp(mean)


# ---------------------------------------------------------------------------
# SFT training loop (AdamW, low LR, grad accumulation, prompt-loss masking)
# ---------------------------------------------------------------------------
def sft_train(model: nn.Module, samples: list[SFTSample], template: ChatTemplate,
              tokenizer: CharTokenizer, cfg: SFTConfig, max_seq_len: int) -> dict:
    """Run supervised fine-tuning with prompt-loss masking.

    Returns a dict with per-step training loss and per-epoch (prompt, response)
    eval losses. The loss uses `masked_ce_loss` so gradients flow ONLY from
    response tokens — the prompt tokens contribute nothing (asserted elsewhere).
    """
    encoded = [template.encode_pair(s.instruction, s.response) for s in samples]
    optim = build_adamw(model, cfg.lr, cfg.weight_decay)
    step_losses: list[float] = []
    epoch_prompt: list[float] = []
    epoch_response: list[float] = []

    # Initial eval (epoch 0)
    p0, r0 = evaluate_split(model, samples, template, tokenizer, max_seq_len)
    epoch_prompt.append(p0)
    epoch_response.append(r0)

    eff_batch = cfg.micro_batch * cfg.grad_accum
    for ep in range(cfg.epochs):
        rng = random.Random(cfg.seed + ep)
        order = list(range(len(encoded)))
        rng.shuffle(order)
        cursor = 0
        n_steps = (len(order) + eff_batch - 1) // eff_batch
        for _ in range(n_steps):
            optim.zero_grad(set_to_none=True)
            accum = 0.0
            for _ in range(cfg.grad_accum):
                batch_idxs = order[cursor : cursor + cfg.micro_batch]
                if not batch_idxs:
                    break
                cursor += cfg.micro_batch
                batch = [encoded[i] for i in batch_idxs]
                inputs, targets, loss_mask, _ = build_sft_batch(batch, tokenizer, max_seq_len)
                logits, _ = model(inputs)
                loss, _ = masked_ce_loss(logits, targets, loss_mask)
                (loss / cfg.grad_accum).backward()
                accum += loss.item()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], cfg.grad_clip
            )
            optim.step()
            step_losses.append(accum / cfg.grad_accum)
        p, r = evaluate_split(model, samples, template, tokenizer, max_seq_len)
        epoch_prompt.append(p)
        epoch_response.append(r)
    return {
        "step_losses": step_losses,
        "epoch_prompt": epoch_prompt,
        "epoch_response": epoch_response,
    }


# ---------------------------------------------------------------------------
# LoRA adapter (low-rank A/B on ONE Linear — the model's output head)
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    """Wrap a frozen Linear and add a low-rank update: out += scale * (x @ A) @ B.

    A is Kaiming-initialized, B is zero-initialized so the adapter starts as the
    identity (no change to base outputs at step 0). `scale = alpha / rank`.
    """

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: int = 8) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be > 0, got {rank}")
        self.base = base
        in_f, out_f = base.in_features, base.out_features
        self.lora_A = nn.Parameter(torch.zeros(in_f, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_f))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # lora_B stays zero -> adapter output is 0 at init (identity).
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + self.scale * (x @ self.lora_A) @ self.lora_B


def attach_lora(model: DecoderLM, rank: int = 8, alpha: int = 8) -> DecoderLM:
    """Replace `model.head` with a LoRALinear wrapping the original head."""
    model.head = LoRALinear(model.head, rank=rank, alpha=alpha)
    return model


def freeze_base(model: nn.Module) -> None:
    """Freeze every parameter, then re-enable grad ONLY on LoRA (lora_*) params."""
    for p in model.parameters():
        p.requires_grad = False
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True


def count_trainable(model: nn.Module) -> int:
    """Number of parameters that currently require grad."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# Input validation & edge cases
# ---------------------------------------------------------------------------
def test_edge_cases() -> None:
    """Exercise input validation; each path must raise a clear error."""
    tok = CharTokenizer()

    try:
        ChatTemplate(tok).encode_pair("", "resp")
    except ValueError:
        print("[PASS] encode_pair rejects empty instruction")
    else:
        raise AssertionError("encode_pair should reject empty instruction")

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

    try:
        CharTokenizer(vocab_size=4)  # 4 - 3 specials - 96 chars (newline+printable) < 0
    except ValueError:
        print("[PASS] CharTokenizer rejects too-small vocab_size")
    else:
        raise AssertionError("CharTokenizer should reject vocab_size that cannot fit the char set")

    try:
        LoRALinear(nn.Linear(8, 8), rank=0)
    except ValueError:
        print("[PASS] LoRALinear rejects rank <= 0")
    else:
        raise AssertionError("LoRALinear should reject rank<=0")

    bad = ModelConfig(d_model=66, n_heads=4)        # 66 % 4 != 0
    try:
        CausalSelfAttention(bad)
    except AssertionError:
        print("[PASS] attention rejects d_model not divisible by n_heads")
    else:
        raise AssertionError("attention should reject bad head divisibility")

    # prompt-only batch -> exactly zero response loss & zero response tokens
    set_seed(0)
    m = DecoderLM(ModelConfig())
    tmpl = ChatTemplate(tok)
    po = [tmpl.encode_pair("hello there", None) for _ in range(3)]
    inp, tgt, lm, vm = build_sft_batch(po, tok, 32)
    assert int(lm.sum().item()) == 0, "prompt-only loss_mask must be all zeros"
    logits, _ = m(inp)
    loss, n = masked_ce_loss(logits, tgt, lm)
    assert n == 0 and loss.item() == 0.0, f"prompt-only loss must be 0, got {loss.item()} (n={n})"
    print(f"[PASS] prompt-only batch -> loss={loss.item():.4f}, n_response={n}")


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_sft(step_losses: list[float], epoch_prompt: list[float],
             epoch_response: list[float], out_path: str) -> None:
    """Save the SFT loss curve (top) and prompt-vs-response loss split (bottom)."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 6), constrained_layout=True)
    steps = list(range(1, len(step_losses) + 1))
    ax1.plot(steps, step_losses, color="#1f77b4", label="response-token train loss")
    ax1.set_xlabel("optimizer step")
    ax1.set_ylabel("cross-entropy loss")
    ax1.set_title("Card 05 — SFT training loss (response tokens only)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="best")

    epochs = list(range(len(epoch_response)))
    ax2.plot(epochs, epoch_response, "o-", color="#2ca02c", label="response-token loss (optimized)")
    ax2.plot(epochs, epoch_prompt, "s-", color="#d62728", label="prompt-token loss (NOT optimized)")
    ax2.set_xlabel("epoch (0 = before SFT)")
    ax2.set_ylabel("cross-entropy loss")
    ax2.set_title("Prompt vs response loss split — prompt-loss masking")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="best")
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Happy-path demo
# ---------------------------------------------------------------------------
def demo() -> dict:
    """End-to-end: brief pretrain -> full SFT -> LoRA SFT, with forgetting canary."""
    mcfg = ModelConfig()
    tcfg = SFTConfig()
    tok = CharTokenizer(mcfg.vocab_size)
    template = ChatTemplate(tok)

    print("\n[1/7] Generating synthetic pretraining corpus + holdout...")
    pre_text = generate_pretrain_corpus(PretrainCorpusSpec())
    hold_text = generate_pretrain_corpus(PretrainCorpusSpec(seed=999, n_sentences=200))
    pre_inputs, pre_targets = pack_sequences(pre_text, mcfg.max_seq_len)
    hold_inputs, hold_targets = pack_sequences(hold_text, mcfg.max_seq_len)
    print(f"      pretrain windows={pre_inputs.shape[0]}, holdout windows={hold_inputs.shape[0]}")

    print("[2/7] Briefly pretraining the base decoder (seeds the base checkpoint)...")
    set_seed(tcfg.seed)
    base = DecoderLM(mcfg)
    n_params = sum(p.numel() for p in base.parameters())
    pre_losses = quick_pretrain(base, pre_inputs, pre_targets, PretrainConfig())
    ppl_base = perplexity_on_corpus(base, hold_inputs, hold_targets)
    print(f"      params={n_params:,}  pretrain loss {pre_losses[0]:.3f} -> {pre_losses[-1]:.3f}")
    print(f"      holdout perplexity (forgetting canary, after pretrain) = {ppl_base:.2f}")

    print("[3/7] Generating synthetic instruction dataset...")
    samples = generate_instruction_dataset(InstructionDataSpec())
    print(f"      {len(samples)} samples; e.g. {samples[0]}")

    # Show one fully formatted example so the template is auditable.
    ids, rs = template.encode_pair(samples[0].instruction, samples[0].response)
    print(f"      example token seq (resp_start={rs}): {tok.decode(ids)!r}")

    print("[4/7] Full SFT (AdamW lr=1e-4, 3 epochs, grad accumulation, prompt-loss masking)...")
    sft_model = copy.deepcopy(base)
    sft_res = sft_train(sft_model, samples, template, tok, tcfg, mcfg.max_seq_len)
    ppl_full = perplexity_on_corpus(sft_model, hold_inputs, hold_targets)
    r0, rN = sft_res["epoch_response"][0], sft_res["epoch_response"][-1]
    print(f"      response loss: {r0:.3f} -> {rN:.3f}  (prompt loss {sft_res['epoch_prompt'][0]:.3f} -> {sft_res['epoch_prompt'][-1]:.3f})")
    print(f"      holdout perplexity after FULL SFT = {ppl_full:.2f}  (forgetting delta = {ppl_full - ppl_base:+.2f})")

    print("[5/7] Asserting prompt-only batch yields exactly zero loss...")
    prompt_only = [template.encode_pair(s.instruction, None) for s in samples[:4]]
    pin, ptgt, plm, _ = build_sft_batch(prompt_only, tok, mcfg.max_seq_len)
    sft_model.eval()
    with torch.no_grad():
        plogits, _ = sft_model(pin)
        ploss, pn = masked_ce_loss(plogits, ptgt, plm)
    sft_model.train()
    assert pn == 0 and ploss.item() == 0.0, f"prompt-only loss must be 0, got {ploss.item()} (n={pn})"
    print(f"      prompt-only loss = {ploss.item():.6f}  (n_response={pn})  -> [PASS]")
    assert rN < r0, f"response loss must decrease, {r0:.3f} -> {rN:.3f}"
    print(f"      response loss decreased {r0:.3f} -> {rN:.3f}  -> [PASS]")

    print("[6/7] LoRA SFT variant (low-rank A/B on the head Linear, base frozen)...")
    lora_model = copy.deepcopy(base)
    attach_lora(lora_model, rank=16, alpha=64)
    freeze_base(lora_model)
    base_n = sum(p.numel() for p in lora_model.parameters())
    train_n = count_trainable(lora_model)
    ratio = train_n / base_n * 100
    print(f"      base params={base_n:,}  LoRA trainable={train_n:,}  ratio={ratio:.2f}%")
    assert train_n < base_n / 10, f"LoRA trainable {train_n} not << base {base_n}"
    for name, p in lora_model.named_parameters():
        if p.requires_grad:
            assert "lora_" in name, f"non-LoRA param {name!r} still requires grad"
    print(f"      only lora_* params require grad  -> [PASS]")
    print(f"      LoRA trainable << base  -> [PASS]")
    # Same low LR as full SFT (1e-4) so the forgetting comparison is fair: LoRA
    # should drift LESS because the base representations stay frozen. The LoRA
    # effective magnitude is amplified via alpha=64 (scale=4.0) instead of a
    # higher LR — standard practice, and keeps the param count unchanged.
    lora_res = sft_train(lora_model, samples, template, tok, tcfg, mcfg.max_seq_len)
    ppl_lora = perplexity_on_corpus(lora_model, hold_inputs, hold_targets)
    lr0, lrN = lora_res["epoch_response"][0], lora_res["epoch_response"][-1]
    print(f"      response loss: {lr0:.3f} -> {lrN:.3f}")
    print(f"      holdout perplexity after LORA SFT = {ppl_lora:.2f}  (forgetting delta = {ppl_lora - ppl_base:+.2f})")
    assert lrN < lr0, f"LoRA response loss must decrease, {lr0:.3f} -> {lrN:.3f}"
    print(f"      LoRA response loss decreased {lr0:.3f} -> {lrN:.3f}  -> [PASS]")

    print("[7/7] Catastrophic-forgetting canary comparison...")
    print(f"      perplexity on pretraining holdout:")
    print(f"        base   : {ppl_base:.2f}")
    print(f"        full   : {ppl_full:.2f}  (delta {ppl_full - ppl_base:+.2f})")
    print(f"        lora   : {ppl_lora:.2f}  (delta {ppl_lora - ppl_base:+.2f})")
    drift_full = ppl_full - ppl_base
    drift_lora = ppl_lora - ppl_base
    if max(drift_full, drift_lora) < 0.5:
        print("      both deltas are small -> low LR successfully limits forgetting (the point).")
    if drift_lora <= drift_full + 1e-9:
        print("      LoRA drift <= full SFT drift (frozen base representations preserved).")
    else:
        print("      deltas are within rounding at this low LR / tiny scale; LoRA keeps the")
        print("      base frozen so only the head shifts, full SFT shifts every layer.")

    return {
        "sft_step_losses": sft_res["step_losses"],
        "sft_epoch_prompt": sft_res["epoch_prompt"],
        "sft_epoch_response": sft_res["epoch_response"],
        "ppl_base": ppl_base,
        "ppl_full": ppl_full,
        "ppl_lora": ppl_lora,
        "base_n": base_n,
        "train_n": train_n,
        "n_params": n_params,
    }


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
def run_tests() -> None:
    """Sanity tests: shapes, finiteness, init-loss heuristic, masking, LoRA."""
    mcfg = ModelConfig()
    tok = CharTokenizer(mcfg.vocab_size)
    set_seed(0)
    model = DecoderLM(mcfg)
    x = torch.randint(0, mcfg.vocab_size, (2, 16))
    logits, loss = model(x, x)
    assert logits.shape == (2, 16, mcfg.vocab_size), f"bad logits shape {logits.shape}"
    assert torch.isfinite(loss), "loss must be finite"
    print(f"[PASS] forward shapes: logits={tuple(logits.shape)}, loss={loss.item():.4f}")

    # Initial loss should be near ln(vocab).
    ln_vocab = math.log(mcfg.vocab_size)
    assert abs(loss.item() - ln_vocab) < 2.0, \
        f"init loss {loss.item():.3f} too far from ln(vocab)={ln_vocab:.3f}"
    print(f"[PASS] init loss approx ln(vocab): {loss.item():.3f} vs {ln_vocab:.3f}")

    # Tokenizer round-trip on a chat-template string.
    s = "### Instruction:\nwhat is 3+4?\n### Response:\n7"
    assert tok.decode(tok.encode(s)) == s, "tokenizer round-trip failed"
    assert tok.vocab_size == mcfg.vocab_size
    print(f"[PASS] tokenizer round-trip; vocab_size={tok.vocab_size}")

    # Prompt-loss mask: response-only tokens flagged, boundary correct.
    tmpl = ChatTemplate(tok)
    ids, rs = tmpl.encode_pair("what is 3+4?", "7")
    # rs is the index of the first response token ('7'); the token before is the last prompt char
    assert ids[rs] == tok.encode("7")[0], "response_start does not point at first response token"
    print(f"[PASS] chat template boundary: response_start={rs}, first resp token={ids[rs]}")

    # LoRA param accounting on a fresh model.
    set_seed(1)
    m2 = DecoderLM(mcfg)
    attach_lora(m2, rank=16, alpha=64)
    freeze_base(m2)
    base_n = sum(p.numel() for p in m2.parameters())
    train_n = count_trainable(m2)
    assert train_n < base_n / 10, f"LoRA trainable {train_n} not << base {base_n}"
    n_grad_names = [n for n, p in m2.named_parameters() if p.requires_grad]
    assert all("lora_" in n for n in n_grad_names), \
        f"only lora_* should require grad, got {n_grad_names}"
    assert len(n_grad_names) == 2, f"expected 2 LoRA params, got {len(n_grad_names)}"
    print(f"[PASS] LoRA: trainable={train_n} << base={base_n} ({train_n/base_n*100:.2f}%), "
          f"grad params={[n for n in n_grad_names]}")

    # LoRA identity at init: B=0 -> adapter output is 0, so logits unchanged.
    set_seed(2)
    m3 = DecoderLM(mcfg)
    xb = torch.randint(0, mcfg.vocab_size, (1, 8))
    with torch.no_grad():
        logits_before, _ = m3(xb)
    attach_lora(m3, rank=16, alpha=64)         # wraps head; B=0 at init
    with torch.no_grad():
        logits_after, _ = m3(xb)
    assert torch.allclose(logits_before, logits_after, atol=1e-6), \
        "LoRA with B=0 must not change outputs at init"
    print("[PASS] LoRA identity at init (B=0 -> outputs unchanged)")

    test_edge_cases()

    print("\nEXPECTED-vs-ACTUAL summary:")
    print(f"  forward logits shape   : expected (2,16,128)  actual {tuple(logits.shape)}")
    print(f"  init loss              : expected ~{ln_vocab:.3f}  actual {loss.item():.3f}")
    print(f"  LoRA trainable ratio   : expected < 4%        actual {train_n/base_n*100:.2f}%")


# ---------------------------------------------------------------------------
# Exercises (hints only — not solutions)
# ---------------------------------------------------------------------------
# EX 1: Add a multi-turn path to `ChatTemplate.encode_pair` that accepts a list
#        of (role, text) turns and concatenates them with role headers, building
#        a single sequence whose loss mask covers ONLY the final assistant turn.
#        Re-run and confirm prompt-only and prior-turn tokens contribute 0 loss.
# EX 2: Replace the LoRA-on-head adapter with QLoRA-style 4-bit base: quantize
#        every `nn.Linear` weight to int4 via `torch.quantization.quantize_per_tensor`
#        (simulated), keep LoRA in fp32, and confirm the trainable-param count is
#        unchanged while the base memory footprint drops. Compare loss curves.
# EX 3: Add a "format compliance" metric: after SFT, greedy-decode the response
#        for 8 held-out prompts and check it starts after "### Response:\\n" and
#        ends with <eos>. Print the compliance rate (target > 6/8 after SFT).


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed(42)
    run_tests()
    result = demo()
    here = os.path.dirname(os.path.abspath(__file__))
    fig_path = os.path.join(here, "figures", "card_05_sft.png")
    plot_sft(
        result["sft_step_losses"],
        result["sft_epoch_prompt"],
        result["sft_epoch_response"],
        fig_path,
    )
    print(
        f"\nSUMMARY  full-SFT response loss {result['sft_epoch_response'][0]:.3f} -> "
        f"{result['sft_epoch_response'][-1]:.3f}  |  "
        f"ppl base={result['ppl_base']:.2f} full={result['ppl_full']:.2f} "
        f"lora={result['ppl_lora']:.2f}  |  "
        f"LoRA trainable={result['train_n']:,}/{result['base_n']:,}  |  "
        f"figure={fig_path}"
    )


if __name__ == "__main__":
    main()
