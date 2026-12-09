"""
====================================================================
 Module Card 106 — Building a Decoder-only Transformer (GPT architecture)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture a reader who is only allowed to look at words they have already
read — never ahead. After each word the reader takes notes on
everything so far, checks those notes in several different ways at
once (that is attention), thinks hard about what word should come
next, and carries the running notes forward unchanged. A decoder-only
GPT stacks that read-attend-think cycle many times over: token ids go
in, causal attention looks only backwards, a small MLP thinks, and a
residual connection keeps the summary alive to the last layer. This
module builds the whole stack from scratch, proves that future words
cannot leak into past predictions, counts every parameter by hand,
trains the model on a tiny copy task, and lets it write a few tokens
on its own. (The card's own summary mentions a SwiGLU gate — the
modern "think" step; this module uses the classic GELU version and
points to card 107 for the modern recipe.)

SECTION 2 — USE CASES

2.1 Training or fine-tuning small to mid-size LLMs

Training a language model from scratch, or fine-tuning a pretrained
one, comes down to the exact loop this module runs end to end.
Sequences of token ids enter as a (batch, seq) LongTensor, the
decoder maps them to logits of shape (batch, seq, vocab), and the loss
is cross-entropy on shifted targets — every position is graded on
predicting the next token, the autoregressive objective the card names
as its outcome. The training loop is the card 66 rhythm applied to a
transformer: Adam (card 61), per-epoch history, cross-entropy on raw
logits (card 58), no shuffle, so the whole run stays bit-identical
under the fixed seed. The module's copy task is the smallest honest
stand-in for real pretraining data: sequences whose second half
repeats the first, so the model can only win by reading its context,
which is the actual skill next-token prediction is meant to measure.
The two benchmark metrics the card names — next-token accuracy and
wall-clock training loss — are both reported, and validation
perplexity follows from the final loss by exponentiation, so the
demo's numbers translate directly into the vocabulary a practitioner
reads in real training logs. Scaling up means changing exactly the
config fields this module exposes: vocab_size, d_model, n_head,
n_layer, block_size. The 27,040-parameter demo trains in seconds on
CPU; the same code path, with bigger fields and real data, is the
small-to-mid-size training recipe itself.

2.2 Research on Transformer architecture variants

Architecture research lives on controlled swaps, and a decoder this
small is the ideal testbed because every swap is cheap and every
result is exact under the fixed seed. The classic ablation axis is the
norm position: this module builds pre-norm blocks — LayerNorm before
each sublayer, the residual added after — while post-norm is a
one-line rearrangement; card 107's RMSNorm and SwiGLU discussion
covers the modern variant, and swapping GELU for SwiGLU or LayerNorm
for RMSNorm are precisely the one-block-at-a-time experiments this
file makes possible. Position information is the second axis: the
module uses a learned positional embedding (card 104's recipe), and
RoPE from card 105 drops in at the attention layer instead. Every
variant must keep the same invariants, and the module's self-checks
double as regression tests for them: the causality proof must still
hold after any rewrite, the (batch, seq, vocab) logit shape must
survive any block edit, and the parameter formula must be re-derived
to match torch's count — the card 55 discipline. Fair comparison also
demands matched parameter budgets, which the by-hand counting
arithmetic turns into a five-minute check instead of an afternoon.
Researchers add exactly one more habit: because training is
bit-identical under the seed, a measured difference is a real change
in the architecture, not a lucky seed — rerun with a different seed
to separate signal from noise.

2.3 Educational reimplementation of GPT

Every famous implementation — GPT-2's release code, minGPT, nanoGPT —
is a thin wrapper around the parts this module exposes one at a time.
The token embedding turns ids into vectors (card 93), the learned
positional embedding gives each position its own slot (card 104), and
each decoder block is just two residual sublayers: causal multi-head
attention (the scaled dot product of card 101, split into heads as in
card 103) and a GELU multilayer perceptron (cards 56 and 57). A final
LayerNorm and a weight-tied output head complete the stack, and
nothing else exists — which is the point: a beginner who reads this
file has read the whole architecture, not a container hiding it. The
module deliberately asserts what tutorials only claim: logits have
shape (batch, seq, vocab), future tokens cannot leak into past
logits, and the parameter formula equals torch's own count. Greedy
generation is the card 16 argmax loop made visible, one token per
step, so "the model predicts the next token" stops being an
abstraction. Cross-references point to the earlier cards that teach
each part in isolation, so the file works both as a capstone that
assembles the curriculum and as a first from-scratch build. After
rebuilding it once, reading production code becomes recognition
rather than detective work.

2.4 The causality property and the lower-triangular mask

The single most important property of a decoder-only transformer is
that predictions at position t depend only on tokens up to t, and
this module proves it instead of asserting it. The proof is a
perturbation test: run the model on a sequence, rewrite every token
after a split point t with different ids, run again, and compare.
Logits at positions up to t come out bitwise identical on this CPU
build, because the causal mask — a lower-triangular boolean matrix
where True marks forbidden positions — sets future attention scores
to negative infinity before the softmax, so every future token's
contribution is multiplied by exactly zero. The module draws that mask
as a heatmap so its triangular shape is visible, and the assert covers
the property a bug would silently violate: attention without the
mask would let position t copy the answer from position t+1, a leak
that inflates training accuracy and destroys generation, where future
tokens simply do not exist yet. Teacher forcing depends on the same
invariant: training feeds gold prefixes and grades next-token
predictions, which is only sound because each prediction sees its own
past exclusively. When the mask is implemented by hand, the two
classic mistakes are transposing the triangle (masking the past
instead of the future) and off-by-one diagonal placement; the
perturbation proof catches both in one run, before any training time
is wasted on a broken model.

2.5 Weight tying the token embedding and the LM head

The embedding matrix and the output head perform reciprocal jobs:
the embedding maps token ids to d_model-dimensional vectors, and the
head maps vectors back to vocabulary scores. Tying them — making the
language-model head reuse the embedding's weight matrix, transposed —
removes one vocab-by-d_model matrix from memory and is standard
practice from the original GPT papers through modern small models.
This module ties by default and verifies the tie the two honest ways:
the Python-identity check "model.lm_head.weight is
model.tok_emb.weight" proves the parameters are the same object, not
merely equal copies, and the parameter count comes out
vocab_size * d_model lower than the untied build, because torch's
parameters() deduplicates the shared matrix by default (verified on
this build). The by-hand formula accounts for the tie explicitly, so
the arithmetic matches torch's count for both settings: 27,040 tied
versus 27,584 untied at the demo's sizes. Tying also has a subtle
training benefit: the head's gradients flow back into the embedding,
so input and output representations stay in one coordinate system.
The known trade-off, documented rather than hidden, is that untied
heads can express a little more in some settings at the cost of the
extra matrix — which is why the config exposes tie_weights as a
field and the parameter report prices both options in one run.

2.6 In-context learning on synthetic copy tasks

A decoder-only transformer's signature trick is in-context learning:
solving a pattern it was never explicitly trained on by reading the
sequence it is given. The module's synthetic task is the smallest
honest version: each sequence is a beginning-of-sequence token, eight
random content tokens, then the same eight tokens again, so the only
way to predict the second half is to look back, find where the
current token appeared before, and output the token that followed it
— the induction pattern [A][B] ... [A] -> [B] that real models
implement with dedicated induction heads. The demo reports two
accuracies that must be read together: near-perfect accuracy on the
training sequences proves the optimization works, while accuracy on
freshly generated sequences proves the model learned the copy rule
rather than memorizing particular sequences — the difference between
a language model and a lookup table. This distinction is empirical in
this module and worth internalizing: with default PyTorch
initialization, a two-layer model memorized the training set while
scoring at chance on fresh sequences, and only the small normal
initialization (standard deviation 0.02, the GPT-2 recipe) generalized
— a one-line difference in setup that changes the entire scientific
conclusion, and the reason every training claim here is asserted with
the seed pinned.

2.7 Greedy generation and the argmax loop

Generation makes the training objective concrete: start from a
prompt, ask the model for a distribution over the next token, pick
one, append it with torch.cat (card 25), and repeat. The simplest
picker is greedy decoding — argmax over the vocabulary (card 16),
the most likely token every step — and its determinism is
pedagogically useful: the same trained model and prompt always
produce the same continuation, so a demo can be asserted rather than
merely admired. On the copy task, greedy generation from a fresh
prompt's first half must replay its second half, and the module shows
exactly that, token by token, next to the expected sequence. Two
production realities frame the demo honestly. First, greedy decoding
repeats itself on longer horizons; real deployments sample from the
distribution or tune its temperature — the strategies of card 109.
Second, recomputing the whole context every step is wasteful; the fix
is the key-value cache of card 108, which stores past keys and values
and computes only the new token's row. The module notes that in
prose and keeps the loop naive so the mechanics stay visible.
Generation also runs into the context window: the model can only
condition on block_size tokens, so the loop crops the context to the
last block_size ids — the same window every production language
model lives inside, made explicit at eight tokens per step.

2.8 Counting a GPT's parameters by hand

Parameter arithmetic is the budgeting language of model work, and a
transformer is countable by hand because every sublayer is a dense
layer plus norms. Per block: the attention sublayer owns a LayerNorm
(2d), one packed qkv projection (3d^2 + 3d), and an output projection
(d^2 + d), totaling 4d^2 + 6d; the MLP sublayer owns another LayerNorm
(2d), an expansion to 4d (4d^2 + 4d), and a contraction back to d
(4d^2 + d), totaling 8d^2 + 7d; so each block costs 12d^2 + 13d. Add
the two embedding tables (vocab*d for tokens, block*d for positions),
a final LayerNorm (2d), and zero for the tied head, and the demo's
architecture prices out at exactly 27,040 parameters — asserted
against torch's own count, the card 55 discipline. The same three
numbers that make the formula also make the scaling intuition:
attention cost grows with d^2, the MLP dominates at three-quarters of
the block budget, and the embedding table grows with the vocabulary,
which is why the card's cons list warns about memory before depth.
Untying the head adds vocab*d, one line in the report. Writing the
formula next to torch's count is also the fastest bug detector
available: a mismatch means an architecture edit silently added or
dropped a layer, and the mismatch surfaces in seconds instead of
after a training run.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. The sandbox is CPU-only and headless; the code never
  assumes CUDA (device is taken from the input ids), and every assert
  below holds on this build with margin for a GPU host.
- VERIFIED on this build (never copied from docs): float32 or float64
  token ids raise RuntimeError "Expected tensor for argument #1
  'indices' to have one of the following scalar types: Long, Int; but
  got torch.float32" — and, surprisingly, int32 indices are ACCEPTED
  (embedding accepts Long, Int on this build). All are demonstrated
  in Section B.
- VERIFIED: an empty sequence (batch, 0) flows through the whole model
  SILENTLY to (batch, 0, vocab) — no error — and a zero batch
  (0, L) returns (0, L, vocab). Reported honestly in Section B.
- VERIFIED: a sequence longer than block_size dies inside the
  positional embedding with IndexError "index out of range in self";
  the module's own forward() guards earlier with a ValueError that
  names the limit and the fix (crop or raise block_size).
- VERIFIED: a token id >= vocab_size raises IndexError "index out of
  range in self".
- VERIFIED: the hand-written causal attention matches
  F.scaled_dot_product_attention(..., is_causal=True) to within 5e-8
  on this build; the module uses the explicit lower-triangular mask
  for teaching and asserts equivalence against SDPA (the card's
  claude_specific_notes recommend SDPA's is_causal=True in
  production).
- VERIFIED (causality): perturbing tokens after a split leaves logits
  up to the split BITWISE identical on this CPU build (torch.equal
  True); the self-check uses torch.allclose with a tolerance so it
  also holds on GPU hosts with different kernels.
- Architecture deviation, stated openly: the card's code snippet uses
  RMSNorm, SwiGLU, and nn.MultiheadAttention with is_causal=True. This
  module implements the classic GPT-2 recipe — LayerNorm, a GELU MLP,
  and a hand-written causal multi-head attention — because the brief
  asks for the from-scratch teaching version; card 107 covers the
  modern blocks in prose, and dropout (a card hyperparameter) is
  omitted for bit-exact determinism.
- Training demo (deterministic under SEED = 42, d_model=32, 2 layers,
  96 sequences, full-batch Adam lr 0.01): observed loss 2.8217 ->
  about 0.29 over 250 epochs, copy-region accuracy 1.000 on training
  sequences and about 0.92 on fresh sequences. Asserts use wide
  margins (final loss < 0.5, train >= 0.95, fresh >= 0.85).
- No network access and no external datasets; everything is synthetic
  and seeded. Wall-clock timings are stochastic and never asserted.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: induction (copy) sequences [BOS, c1..c8, c1..c8] where BOS is
  token 0 and c1..c8 are drawn uniformly from tokens 1..vocab_size-1
  with a private torch.Generator (GPTDecoderLab.make_induction_dataset).
- The training set is 96 sequences (generator seed 42); the
  generalization probe uses 64 fresh sequences (generator seed 4242)
  so "accuracy on unseen sequences" is a real measurement, not a
  re-run of training data.
- The only stochastic inputs anywhere are those content draws and the
  weight initialization, both fixed by SEED = 42 and private
  generators, so every run is bit-identical. No external dataset
  name, URL, or license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.Embedding,
  nn.Linear, nn.LayerNorm, cross-entropy, Adam are the card's named
  machinery); the only addition to the usual NumPy/Matplotlib
  baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one causal_mask() builds the triangle for the attention, the
  walkthrough, and the figure; one param_count() formula serves the
  report, the exercises, and the self-checks; one train_lm() loop
  trains every demo in the file.
- Dataclasses: GPTConfig (frozen, validated in __post_init__) and
  GPTDecoderLab are dataclass types, trivially instantiable and
  inspectable, failing fast on a bad field before any tensor exists.
- Single responsibility: attention, MLP, block, and model are one
  class each; demonstrating failures (B), teaching (C), and plotting
  (D) never share a method.
- Fail fast with actionable messages: the config validates types and
  ranges; forward() names the block_size limit and the crop fix
  instead of letting IndexError surface from deep inside a lookup.
- Reproducibility: SEED = 42 pins the data draws and every weight
  init; full-batch training without shuffling makes runs bit-stable;
  wall-clock timings are labelled indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a (2, 12) int64 id batch returns logits
  (2, 12, 17); the config is vocab 17, d_model 32, 4 heads, 2 layers,
  block_size 32; the causal mask prints as a 6x6 lower-triangular
  triangle (True above the diagonal).
- Causality proof: perturbing every token after split t=7 leaves
  logits up to t unchanged (max past difference 0.0 on this build;
  asserted < 1e-5) while future logits move (max future difference
  > 0).
- SDPA equivalence: the hand-written attention matches
  scaled_dot_product_attention(is_causal=True) within 1e-5 (observed
  about 5e-8; indicative of the exact kernels, not asserted tighter).
- Parameter report: attention 4d^2+6d = 4288 and MLP 8d^2+7d = 8416
  per block, embeddings 1568, final norm 64, total 27040 tied (27584
  untied) — each asserted against torch's own count.
- Training (250 epochs, deterministic): first loss about 2.82
  (asserted > 2.5), final loss about 0.29 (asserted < 0.5), copy-region
  accuracy 1.000 on training sequences (asserted >= 0.95) and about
  0.92 on 64 fresh sequences (asserted >= 0.85).
- Greedy generation: from a fresh prompt's first half the trained
  model replays the second half; the displayed sample matches exactly
  and the token-match rate over 8 prompts is about 0.94 (asserted
  >= 0.75).
- Edge case 1, missing value: GPTConfig(vocab_size=None) raises
  TypeError naming the field and the expected type; caught and
  printed.
- Edge case 2, empty input: a (2, 0) batch forwards SILENTLY to
  (2, 0, 17) (verified), and the config rejects n_layer=0 with
  ValueError "at least one decoder block is required"; both caught
  and printed.
- Edge case 3, wrong type: float32 ids raise RuntimeError from the
  embedding lookup (verified message quoted in Section B); caught and
  printed.
- Edge case 4, extreme value: a 10-layer stack with d_model=16
  forwards and backpropagates, and the FIRST block's gradients are
  non-None (asserted) — depth alone does not starve layer 0.
- Extra scenarios (all verified on this build): sequence length 33
  over block_size 32 (raw IndexError vs the module's ValueError),
  token id 99 out of vocab (IndexError), int32 ids work (surprise),
  a zero batch passes silently, and the untied build prices exactly
  vocab*d higher.
- ELI5 walkthrough: seven "STEP k/7" lines narrate the whole life of
  the model, ending with a trained, scored, and generated sample.
- Figure: figures/fig_card_106_gpt_decoder.png exists, non-blank,
  with three titled panels — (a) the decoder block and the full
  stack, (b) the causal mask heatmap plus an example input sequence,
  (c) the training curves (loss + accuracy) and a generated-sample
  table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Causality prover: implement a prover that perturbs every
token after a split position t and asserts that logits at positions
<= t are unchanged while future logits do move. Hint: clone the ids,
rewrite the tail with (id + 1) % vocab_size, compare slices with
torch.allclose(..., atol=1e-5), and try at least two split points.

Exercise 2 — Shape-and-param prover: assert that (B, L) int64 indices
produce (B, L, vocab) logits for several (B, L) combinations, and
that the by-hand parameter formula equals sum(p.numel()) for the
default config and at least two modified configs (one with
tie_weights=False). Hint: GPTDecoderLab.param_count(config) versus
sum(p.numel() for p in model.parameters()); the tie saves exactly
vocab_size * d_model.

Exercise 3 — Trainer: train the seeded copy task and assert the loss
falls by a wide margin and next-token accuracy on the repeated region
clears its thresholds with margin, then greedy-generate from fresh
prompts. Hint: make_induction_dataset() + train_lm(); everything is
deterministic under SEED = 42, so assert (first loss > 2.5, final
loss < 0.5, train accuracy >= 0.95, fresh-sequence accuracy >= 0.85,
generated token match >= 0.75) instead of printing.

SECTION 9 — HOW TO RUN

    python card_106_gpt_decoder_module.py

Saves figure figures/fig_card_106_gpt_decoder.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes every data draw and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The synthetic task's shape: BOS + k content tokens + the same k again.
COPY_K = 8  # content tokens per half; sequences have length 2k + 1


def causal_mask(length: int, device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Boolean causal mask: True marks FORBIDDEN positions (j > i).

    Row i is the query position, column j the key position; True above
    the diagonal means "position i may not look at position j". The
    same triangle feeds the attention (masked_fill), the walkthrough,
    and the figure — one source of truth (DRY).

    length=0 is allowed on purpose: the model's verified real behavior
    on an empty (batch, 0) batch is a silent pass with a 0x0 mask.

    Raises
    ------
    TypeError / ValueError
        On non-int or negative lengths, before any tensor exists.
    """
    if isinstance(length, bool) or not isinstance(length, int):
        raise TypeError(f"length must be int, got {type(length).__name__}")
    if length < 0:
        raise ValueError(f"length must be >= 0, got {length}")
    return torch.triu(
        torch.ones(length, length, dtype=torch.bool, device=device), diagonal=1
    )


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================


@dataclass(frozen=True)
class GPTConfig:
    """
    Every knob of the tiny GPT — the card's key hyperparameters.

    Attributes
    ----------
    vocab_size : int
        Number of distinct token ids (BOS is 0; content ids 1..V-1).
    d_model : int
        Residual-stream width; must be divisible by n_head.
    n_head : int
        Attention heads (each sees d_model // n_head dimensions).
    n_layer : int
        Number of pre-norm decoder blocks in the stack.
    block_size : int
        Maximum context length the model accepts (positional table).
    tie_weights : bool
        True shares the embedding matrix with the LM head (use case 2.5).
    seed : int
        Build seed: same seed, same weights, every time.
    """

    vocab_size: int = 17
    d_model: int = 32
    n_head: int = 4
    n_layer: int = 2
    block_size: int = 32
    tie_weights: bool = True
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("vocab_size", self.vocab_size),
            ("d_model", self.d_model),
            ("n_head", self.n_head),
            ("n_layer", self.n_layer),
            ("block_size", self.block_size),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if not isinstance(self.tie_weights, bool):
            raise TypeError(
                f"tie_weights must be bool, got {type(self.tie_weights).__name__}"
            )
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_head ({self.n_head}) to split heads evenly"
            )
        if self.n_layer < 1:
            raise ValueError(
                f"at least one decoder block is required, got {self.n_layer}"
            )


class CausalMultiHeadAttention(nn.Module):
    """
    Multi-head self-attention that may only look backwards.

    One packed Linear produces Q, K, V for all heads at once (3*d
    outputs), the scores follow card 101's formula
    softmax(Q K^T / sqrt(head_dim)) V, the causal mask forbids every
    future position (use case 2.4), and a final Linear mixes the
    concatenated heads — the card 103 machinery, written out.
    """

    def __init__(self, d_model: int, n_head: int) -> None:
        """Build the two Linears; heads are views, not extra weights."""
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model)  # packs Q, K, V
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) -> (B, L, d), attending only to positions <= i."""
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.n_head, self.head_dim)
        # -> (3, B, n_head, L, head_dim): split heads, then unpack q/k/v
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # THE causal step: -inf before the softmax makes every future
        # weight exactly zero, so past logits cannot feel the future.
        blocked = causal_mask(L, device=x.device)
        scores = scores.masked_fill(blocked, float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        # Explicit D (never -1): a zero-length sequence then reshapes
        # 0 elements into [B, 0, D] and passes through, the verified
        # silent behavior (Section B) instead of an ambiguous error.
        out = (weights @ v).transpose(1, 2).reshape(B, L, D)
        return self.proj(out)


class FeedForward(nn.Module):
    """
    The "think" step between attentions: expand 4x, GELU, contract.

    The classic GPT-2 recipe (cards 56 and 57); the modern SwiGLU
    variant — down(silu(gate(x)) * up(x)) — is card 107's subject.
    """

    def __init__(self, d_model: int) -> None:
        """Two dense layers around a GELU; the expansion is 4x by default."""
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) -> (B, L, d) after thinking in 4d space."""
        return self.proj(F.gelu(self.fc(x)))


class DecoderBlock(nn.Module):
    """
    Pre-norm transformer block: x + Attn(LN(x)); x + MLP(LN(x)).

    Norm BEFORE each sublayer (pre-norm) trains stably at depth; the
    residual connection (the card 75-era idea) carries the running
    summary forward unchanged, so every block only learns a small
    correction. Card 107 discusses the RMSNorm/alternative recipes.
    """

    def __init__(self, d_model: int, n_head: int) -> None:
        """Two residual sublayers, each guarded by its own LayerNorm."""
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalMultiHeadAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = FeedForward(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, L, d) -> (B, L, d); the input is never overwritten."""
        x = x + self.attn(self.ln1(x))  # residual 1: look backwards
        return x + self.mlp(self.ln2(x))  # residual 2: think


class TinyGPT(nn.Module):
    """
    The whole decoder-only GPT in one readable class.

    Tokens -> embedding + learned positions -> N pre-norm blocks ->
    final LayerNorm -> (tied) LM head -> logits (B, L, vocab). The
    card's framework classes map one-to-one onto these parts.
    """

    def __init__(self, config: GPTConfig) -> None:
        """Assemble the stack; the seed is handled by GPTDecoderLab.build()."""
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.blocks = nn.ModuleList(
            [DecoderBlock(config.d_model, config.n_head)
             for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_weights:
            # THE tie (use case 2.5): one shared matrix, two jobs.
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        (B, L) int64 ids -> (B, L, vocab) logits (the card's outcome).

        Raises
        ------
        TypeError / ValueError
            On non-tensor input, wrong rank, or a sequence longer than
            block_size (the module guards EARLY with a clear message;
            raw torch would fail later with IndexError — verified in
            Section B).
        """
        if not isinstance(idx, torch.Tensor):
            raise TypeError(
                f"idx must be a torch tensor, got {type(idx).__name__}"
            )
        if idx.dim() != 2:
            raise ValueError(
                f"idx must be 2D (batch, seq), got {tuple(idx.shape)}"
            )
        if idx.shape[1] > self.config.block_size:
            # Fail fast with the fix in the message; raw torch would
            # raise IndexError "index out of range in self" here.
            raise ValueError(
                f"sequence length {idx.shape[1]} exceeds block_size "
                f"{self.config.block_size}; crop the context "
                "(idx[:, -block_size:]) or raise block_size"
            )
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.ln_f(x))

    @torch.no_grad()
    def generate(self, prompt: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """
        Greedy generation: argmax next-token loop (cards 16 and 25).

        Each step conditions on at most the last block_size ids — the
        model's context window — and appends the single most likely
        token (card 109 covers the sampling alternatives; card 108 the
        KV-cache speedup this naive loop ignores).
        """
        if not isinstance(max_new_tokens, int) or max_new_tokens < 0:
            raise ValueError(
                f"max_new_tokens must be a non-negative int, got {max_new_tokens!r}"
            )
        idx = prompt.clone()
        for _ in range(max_new_tokens):
            context = idx[:, -self.config.block_size:]  # crop to window
            logits = self(context)
            next_id = logits[:, -1].argmax(dim=-1, keepdim=True)  # card 16
            idx = torch.cat([idx, next_id], dim=1)  # card 25
        return idx


@dataclass
class GPTDecoderLab:
    """
    The workbench: builds, proves, counts, trains, and generates with
    the tiny GPT — the happy-path core of this card.

    Attributes
    ----------
    config : GPTConfig
        Validated architecture description; every method reads it.
    """

    config: GPTConfig = field(default_factory=GPTConfig)

    def __post_init__(self) -> None:
        """Fail fast on a config that is not a GPTConfig."""
        if not isinstance(self.config, GPTConfig):
            raise TypeError(
                f"config must be GPTConfig, got {type(self.config).__name__}"
            )

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def build(self) -> TinyGPT:
        """
        Assemble a TinyGPT with GPT-2-style initialization.

        The seed is pinned BEFORE construction so the layer-creation
        order fully determines the weights: normal(0, 0.02) on every
        matrix (the recipe that made in-context generalization happen
        on this task — use case 2.6), defaults kept on biases and
        LayerNorms.
        """
        torch.manual_seed(self.config.seed)
        model = TinyGPT(self.config)
        for p in model.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, mean=0.0, std=0.02)
        return model

    # ------------------------------------------------------------------
    # Counting (card 55 discipline; use case 2.8)
    # ------------------------------------------------------------------
    @staticmethod
    def param_count(config: GPTConfig) -> int:
        """
        By-hand parameter formula, asserted against torch's own count.

        attention = 4d^2 + 6d (LN + packed qkv + out proj);
        mlp = 8d^2 + 7d (LN + 4x expansion + contraction);
        per block 12d^2 + 13d; plus two embedding tables, a final
        LayerNorm, and vocab*d for the head only when untied.
        """
        d = config.d_model
        attention = 2 * d + (3 * d * d + 3 * d) + (d * d + d)
        mlp = 2 * d + (4 * d * d + 4 * d) + (4 * d * d + d)
        total = (
            config.vocab_size * d
            + config.block_size * d
            + config.n_layer * (attention + mlp)
            + 2 * d
        )
        if not config.tie_weights:
            total += config.vocab_size * config.d_model
        return total

    @staticmethod
    def param_report(model: TinyGPT) -> Dict[str, int]:
        """
        Per-component counts from named_parameters (card 55 tools).

        The tied head's weight is the SAME Parameter as the embedding,
        and parameters() deduplicates it by default (verified), so the
        report matches the tied formula without special cases.
        """
        report: Dict[str, int] = {}
        for name, param in model.named_parameters():
            if name.startswith("blocks."):
                # bucket each parameter under its sublayer kind
                kind = name.split(".")[2]  # ln1 / attn / ln2 / mlp
                key = f"per-block {kind} (x{len(model.blocks)})"
            else:
                key = name
            report[key] = report.get(key, 0) + param.numel()
        report["total"] = sum(
            v for k, v in report.items() if k != "total"
        )
        return report

    # ------------------------------------------------------------------
    # Data (use case 2.6)
    # ------------------------------------------------------------------
    def make_induction_dataset(
        self, n_sequences: int = 96, k: int = COPY_K, seed: int = SEED
    ) -> torch.Tensor:
        """
        Copy-task sequences: [BOS, c1..ck, c1..ck] as int64 (n, 2k+1).

        The repeated half is the point: predicting it requires reading
        the context (the induction pattern [A][B] ... [A] -> [B]), not
        memorizing content, because content is drawn fresh per row by
        a private generator.
        """
        if not isinstance(n_sequences, int) or n_sequences < 1:
            raise ValueError(
                f"n_sequences must be a positive int, got {n_sequences!r}"
            )
        if not isinstance(k, int) or k < 1 or 2 * k + 1 > self.config.block_size:
            raise ValueError(
                f"k must be a positive int with 2k+1 <= block_size, got {k!r}"
            )
        generator = torch.Generator().manual_seed(seed)
        content = torch.randint(
            1, self.config.vocab_size, (n_sequences, k), generator=generator
        )
        bos = torch.zeros(n_sequences, 1, dtype=torch.long)
        return torch.cat([bos, content, content], dim=1)

    def copy_region_accuracy(
        self, model: TinyGPT, sequences: torch.Tensor, k: int = COPY_K
    ) -> float:
        """
        Next-token accuracy on the REPEATED half only.

        The first half is random content, so nothing above chance is
        learnable there; grading the repeated half measures exactly the
        in-context skill the task is designed to expose.
        """
        if sequences.shape[1] != 2 * k + 1:
            raise ValueError(
                f"sequences must have length 2k+1 = {2 * k + 1}, "
                f"got {sequences.shape[1]}"
            )
        with torch.no_grad():
            predicted = model(sequences)[:, :-1].argmax(dim=-1)
        targets = sequences[:, 1:]
        mask = torch.zeros_like(targets, dtype=torch.bool)
        mask[:, k:] = True  # only the repeated half is predictable
        return (predicted[mask] == targets[mask]).float().mean().item()

    # ------------------------------------------------------------------
    # Proving (use case 2.4)
    # ------------------------------------------------------------------
    def causality_proof(
        self, model: TinyGPT, idx: torch.Tensor, split: int
    ) -> Dict[str, object]:
        """
        Perturb every token AFTER `split`; logits up to `split` must
        not move (the single most important decoder property).

        Returns the max abs difference on the untouched past, the max
        on the perturbed future, and whether the past was bitwise
        identical (observed True on this CPU build).
        """
        if self.config.vocab_size < 2:
            raise ValueError("the proof needs vocab_size >= 2")
        if not 0 <= split < idx.shape[1] - 1:
            raise ValueError(
                f"split must be in [0, {idx.shape[1] - 2}], got {split}"
            )
        with torch.no_grad():
            logits_a = model(idx)
            perturbed = idx.clone()
            perturbed[:, split + 1:] = (
                perturbed[:, split + 1:] + 1
            ) % self.config.vocab_size  # always a DIFFERENT valid id
            logits_b = model(perturbed)
        past = slice(None, split + 1)
        future = slice(split + 1, None)
        return {
            "split": split,
            "max_past_diff": (
                (logits_a[:, past] - logits_b[:, past]).abs().max().item()
            ),
            "max_future_diff": (
                (logits_a[:, future] - logits_b[:, future]).abs().max().item()
            ),
            "bitwise_equal_past": torch.equal(
                logits_a[:, past], logits_b[:, past]
            ),
        }

    @staticmethod
    def sdpa_equivalence(model: TinyGPT, d_model: int = 32) -> Dict[str, float]:
        """
        Check the hand-written attention against torch's fused SDPA.

        The card's claude_specific_notes recommend SDPA with
        is_causal=True in production; this check proves our explicit
        mask computes the same thing (observed max diff ~5e-8 on this
        build — indicative of kernel order, asserted only < 1e-5).
        """
        with torch.no_grad():
            block = model.blocks[0]
            x = torch.randn(2, 10, d_model)  # toy pre-norm activations
            h = block.ln1(x)
            B, L, D = h.shape
            qkv = block.attn.qkv(h).view(
                B, L, 3, block.attn.n_head, block.attn.head_dim
            )
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(block.attn.head_dim)
            blocked = causal_mask(L)
            weights = torch.softmax(
                scores.masked_fill(blocked, float("-inf")), dim=-1
            )
            mine = weights @ v  # my attention sublayer output
            fused = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        diff = (mine - fused).abs().max().item()
        return {"max_diff": diff, "within_tolerance": float(diff < 1e-5)}

    # ------------------------------------------------------------------
    # Training (card 66 rhythm; use case 2.1)
    # ------------------------------------------------------------------
    def train_lm(
        self,
        model: TinyGPT,
        train_sequences: torch.Tensor,
        k: int = COPY_K,
        epochs: int = 250,
        lr: float = 0.01,
        eval_sequences: Optional[torch.Tensor] = None,
        eval_every: int = 10,
    ) -> Dict[str, object]:
        """
        Full-batch Adam on next-token cross-entropy, bit-identical
        under the seed (no shuffle, no dropout).

        The loss shifts targets by one: logits[:, :-1] predicts
        sequences[:, 1:] — cross-entropy on raw logits with integer
        ids (card 58), never one-hot (card 46). Fresh-sequence
        accuracy is probed every `eval_every` epochs for the curve.
        """
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        loss_history: List[float] = []
        eval_history: List[Tuple[int, float]] = []
        for epoch in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            logits = model(train_sequences)
            loss = F.cross_entropy(
                logits[:, :-1].reshape(-1, self.config.vocab_size),
                train_sequences[:, 1:].reshape(-1),
            )
            loss.backward()  # fills every .grad slot (card 30)
            opt.step()
            loss_history.append(loss.item())
            if (
                eval_sequences is not None
                and (epoch + 1) % eval_every == 0
            ):
                eval_history.append(
                    (
                        epoch + 1,
                        self.copy_region_accuracy(model, eval_sequences, k),
                    )
                )
        return {
            "model": model,
            "loss_history": loss_history,
            "eval_history": eval_history,
            "first_loss": loss_history[0],
            "final_loss": loss_history[-1],
            "train_accuracy": self.copy_region_accuracy(
                model, train_sequences, k
            ),
            "eval_accuracy": (
                self.copy_region_accuracy(model, eval_sequences, k)
                if eval_sequences is not None
                else float("nan")
            ),
        }

    # ------------------------------------------------------------------
    # Generation (use case 2.7)
    # ------------------------------------------------------------------
    def generation_report(
        self,
        model: TinyGPT,
        sequences: torch.Tensor,
        k: int = COPY_K,
        n_prompts: int = 8,
    ) -> Dict[str, object]:
        """
        Greedy-generate from the first half of fresh sequences and
        compare with the expected second half.

        Returns printable rows (prompt, generated, expected, matches)
        plus the overall token-match rate, so the figure can show a
        real sample instead of a paraphrase.
        """
        rows: List[Tuple[int, List[int], List[int], List[int], int]] = []
        matched = total = 0
        for i in range(n_prompts):
            prompt = sequences[i : i + 1, : k + 1]
            generated = model.generate(prompt, k)
            expected = sequences[i, k + 1 :]
            got = generated[0, k + 1 :]
            n_ok = int((got == expected).sum().item())
            rows.append(
                (i, prompt[0].tolist(), got.tolist(), expected.tolist(), n_ok)
            )
            matched += n_ok
            total += k
        return {"rows": rows, "token_match": matched / total}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================


@dataclass
class GPTDecoderLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the GPT-specific
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: vocab_size=None.

        The config rejects it with its own TypeError before any
        tensor exists; the message names the field and the expected
        type, which is exactly what a beginner needs to fix the call.
        """
        try:
            GPTConfig(vocab_size=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: a zero-length sequence and zero
        layers.

        VERIFIED: a (2, 0) id batch flows through the whole model
        SILENTLY to (2, 0, vocab) — no error, the hidden pipeline bug
        card 75 also found. The config's own ValueError for n_layer=0
        is therefore the only guard; both behaviors are shown honestly.
        """
        model = GPTDecoderLab().build()
        out = model(torch.zeros(2, 0, dtype=torch.long))  # silent pass
        try:
            GPTConfig(n_layer=0)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (
            f"{guard} | raw torch: a (2, 0) batch forwards silently "
            f"to {tuple(out.shape)} — no error at all"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float32 token ids into the embedding lookup.

        VERIFIED message on this build: "Expected tensor for argument
        #1 'indices' to have one of the following scalar types: Long,
        Int; but got torch.float32". Fix: ids must be integer ids
        (long), never floats.
        """
        model = GPTDecoderLab().build()
        try:
            model(torch.rand(2, 6))  # float ids — the classic mistake
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a DEEP stack — 10 layers at d_model=16.

        Depth alone must not starve layer 0: the forward runs, the
        backward fills every block's gradients, and the first block's
        attention weights receive non-None gradients (asserted in the
        self-checks). Pre-norm blocks are exactly why this is stable
        (the card's pros list: simple design that scales).
        """
        deep_config = GPTConfig(
            vocab_size=17, d_model=16, n_head=4, n_layer=10, block_size=24
        )
        deep = GPTDecoderLab(deep_config).build()
        loss = deep(torch.randint(0, 17, (2, 16))).sum()
        loss.backward()
        first_grad = deep.blocks[0].attn.qkv.weight.grad
        ok = first_grad is not None
        norm = 0.0 if not ok else first_grad.norm().item()
        return (
            f"10-layer d=16 stack: forward+backward OK, layer-0 grads "
            f"non-None = {ok}, grad norm {norm:.4f} (deterministic)"
        )

    # -- GPT-specific traps (all VERIFIED on this build) --------------

    def scenario_length_over_block(self) -> str:
        """
        Sequence length 33 over block_size 32.

        VERIFIED raw behavior: the positional embedding raises
        IndexError "index out of range in self". The module's forward
        guards EARLIER with a ValueError that names the limit and the
        crop fix — both are demonstrated.
        """
        model = GPTDecoderLab().build()
        try:
            raw = nn.Embedding(32, 8)(torch.arange(33))
            raw_line = f"pos table returned {tuple(raw.shape)} (unexpected)"
        except IndexError as exc:
            raw_line = f"raw torch: IndexError: {exc}"
        try:
            model(torch.zeros(1, 33, dtype=torch.long))
        except ValueError as exc:
            return f"{raw_line} | module guard: ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_token_out_of_vocab(self) -> str:
        """
        Token id 99 into a vocab of 17.

        VERIFIED: nn.Embedding raises IndexError "index out of range
        in self" — terse but honest; ids must live in [0, vocab_size).
        """
        model = GPTDecoderLab().build()
        idx = torch.zeros(1, 5, dtype=torch.long)
        idx[:, 2] = 99
        try:
            model(idx)
        except IndexError as exc:
            return f"caught IndexError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_int32_indices(self) -> str:
        """
        The verified surprise: int32 ids WORK on this build.

        The float error message says "Long, Int" — and int really is
        accepted (verified). Documented because a card claim should
        never be stronger than the build it runs on; relying on int32
        is still a bad habit (production code uses long ids).
        """
        model = GPTDecoderLab().build()
        idx = torch.zeros(2, 6, dtype=torch.int32)
        out = model(idx)
        return (
            f"int32 ids are ACCEPTED on this build: logits "
            f"{tuple(out.shape)} (float ids are still rejected)"
        )

    def scenario_zero_batch(self) -> str:
        """VERIFIED: a (0, 9) batch returns (0, 9, vocab) — no error."""
        model = GPTDecoderLab().build()
        out = model(torch.zeros(0, 9, dtype=torch.long))
        return (
            f"empty batch forwards silently to {tuple(out.shape)} "
            "— no error (the card 75 lesson repeats here)"
        )

    def scenario_untied_head(self) -> str:
        """
        The tie, priced: untie the head and count again.

        The untied build owns exactly vocab*d more parameters (17*32
        = 544 here), and lm_head.weight is no longer the same object
        as tok_emb.weight — the two facts use case 2.5 asserts.
        """
        lab = GPTDecoderLab()
        tied = lab.build()
        untied_lab = GPTDecoderLab(
            GPTConfig(tie_weights=False)
        )
        untied = untied_lab.build()
        same_object = tied.lm_head.weight is tied.tok_emb.weight
        delta = (
            sum(p.numel() for p in untied.parameters())
            - sum(p.numel() for p in tied.parameters())
        )
        return (
            f"tied: {sum(p.numel() for p in tied.parameters())} params, "
            f"shared object = {same_object}; untied: "
            f"{sum(p.numel() for p in untied.parameters())} params "
            f"(+{delta} = vocab * d_model)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================


class GPTDecoderLabELI5Walkthrough:
    """
    Narrates the whole life of a tiny GPT in seven steps, in plain
    language, on the module's seeded copy-task data.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the seven steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY).
        """
        lab = GPTDecoderLab()

        print("STEP 1/7 — make tiny stories that repeat themselves")
        train_seqs = lab.make_induction_dataset(n_sequences=48)
        example = train_seqs[0].tolist()
        print(f"        {tuple(train_seqs.shape)} sequences, example: "
              f"{example[:9]} | repeat: {example[9:]}")

        print("STEP 2/7 — build the reader (embedding, blocks, tied head)")
        model = lab.build()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"        vocab 17, d_model 32, 4 heads, 2 layers, "
              f"{n_params} parameters, head tied = "
              f"{model.lm_head.weight is model.tok_emb.weight}")

        print("STEP 3/7 — look ONLY backwards: the causal mask")
        small = causal_mask(4)
        for row in range(4):
            marks = " ".join("X" if blocked else "." for blocked in small[row])
            print(f"        token {row} may see: {marks}  (X = blocked)")

        print("STEP 4/7 — feed ids, watch the shapes")
        logits = model(train_seqs[:4])
        print(f"        ids {tuple(train_seqs[:4].shape)} int64 -> logits "
              f"{tuple(logits.shape)} = (batch, seq, vocab)")

        print("STEP 5/7 — count the knobs by hand (card 55)")
        by_hand = GPTDecoderLab.param_count(lab.config)
        torch_count = sum(p.numel() for p in model.parameters())
        print(f"        formula says {by_hand}, torch says {torch_count} "
              f"(match: {by_hand == torch_count})")

        print("STEP 6/7 — train on the copy task (card 66 rhythm)")
        result = lab.train_lm(
            model, train_seqs, epochs=150, lr=0.01
        )
        print(f"        loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over 150 epochs")

        print("STEP 7/7 — let it write: greedy argmax generation")
        # A training-sequence prompt: the model replays the half it
        # learned to predict (fresh-sequence generation is the Section A
        # demo's job, with the fully trained model).
        sample = lab.generation_report(
            model, train_seqs[:1], n_prompts=1
        )
        row = sample["rows"][0]
        print(f"        prompt     {row[1]}")
        print(f"        generated  {row[2]}  (expected {row[3]})")
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================


class GPTDecoderLabVisualizer:
    """Renders the decoder story in three labelled panels."""

    def plot(
        self,
        run: Dict[str, object],
        generation: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the block + stack, (b) the causal mask + example
        input, (c) the training curves + a generated-sample table.

        Reuses the Section A training result instead of retraining
        (DRY, and one training run is all the demo needs).
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_architecture(axes[0])
        self._panel_mask(axes[1])
        self._panel_training(axes[2], run, generation)
        fig.suptitle("Card 106 — Building a decoder-only Transformer (GPT)")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_106_gpt_decoder.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_architecture(self, ax) -> None:
        """Panel (a): one decoder block's internals + the full stack."""
        ax.set_title("(a) input: ids -> the decoder stack (pre-norm)")
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # One block's internals (top row): two residual sublayers.
        block_boxes = [
            (0.3, "LN\n-> Q,K,V", "#e3f2fd"),
            (2.5, "causal\nMHA", "#bbdefb"),
            (4.7, "MLP\n(GELU)", "#e3f2fd"),
        ]
        for x, label, color in block_boxes:
            box = FancyBboxPatch(
                (x, 6.4), 1.7, 2.4, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor=color,
            )
            ax.add_patch(box)
            ax.text(x + 0.85, 7.6, label, ha="center", va="center",
                    fontsize=7.5)
        # Residual notes between the sublayers.
        ax.text(2.1, 5.7, "x + attn(LN x)", fontsize=7, ha="center",
                style="italic")
        ax.text(5.7, 5.7, "x + mlp(LN x)", fontsize=7, ha="center",
                style="italic")
        for x in (2.0, 4.2, 6.4):
            ax.annotate("", xy=(x + 0.25, 7.6), xytext=(x, 7.6),
                        arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                        color="#455a64"))
        # The full stack (bottom row).
        stack_boxes = [
            (0.3, "ids\n(B, L)"),
            (2.5, "tok + pos\nembeddings"),
            (4.7, "block\nx n_layer"),
            (6.9, "final\nLayerNorm"),
            (9.1, "tied LM\nhead"),
            (11.0, "logits\n(B, L, V)"),
        ]
        for x, label in stack_boxes:
            box = FancyBboxPatch(
                (x, 1.4), 1.4, 2.2, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor="#f1f8e9",
            )
            ax.add_patch(box)
            ax.text(x + 0.7, 2.5, label, ha="center", va="center",
                    fontsize=7)
        for x in (1.75, 3.95, 6.15, 8.35, 10.55):
            ax.annotate("", xy=(x + 0.3, 2.5), xytext=(x, 2.5),
                        arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                        color="#455a64"))
        ax.text(6.1, 4.35, "residual stream flows through every block",
                ha="center", fontsize=8, style="italic")

    def _panel_mask(self, ax) -> None:
        """Panel (b): the causal mask heatmap + an example sequence."""
        mask = causal_mask(16)
        ax.imshow(mask.numpy(), cmap="Blues", vmin=0, vmax=1, aspect="equal")
        ax.set_xticks(range(0, 16, 3))
        ax.set_yticks(range(0, 16, 3))
        ax.set_xlabel("key position j (may be attended)")
        ax.set_ylabel("query position i (current token)")
        ax.set_title("(b) processing: causal mask (white = allowed)")
        # The example input above the mask: BOS + content + repeat.
        sequence = [0, 4, 6, 12, 2, 9, 1, 15, 4, 6, 12, 2, 9, 1, 15, 0]
        ax.set_xticklabels([str(t) for t in sequence[0:16:3]], fontsize=7)
        ax.text(
            0.5, -0.16,
            "example ids: BOS, then c1..c8, then the same c1..c8 again",
            transform=ax.transAxes, ha="center", fontsize=7.5,
            style="italic",
        )

    def _panel_training(
        self, ax, run: Dict[str, object], generation: Dict[str, object]
    ) -> None:
        """Panel (c): loss + accuracy curves + a generated sample."""
        history = run["loss_history"]  # type: ignore[index]
        ax.plot(
            range(len(history)), history, color="#1f77b4", linewidth=1.5,
            label="cross-entropy loss per epoch",
        )
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("loss")
        ax.set_title("(c) outcome: training curves + generation")
        ax.set_ylim(bottom=0.0)
        eval_history = run["eval_history"]  # type: ignore[index]
        if eval_history:
            epochs = [e for e, _ in eval_history]
            accs = [a for _, a in eval_history]
            twin = ax.twinx()
            twin.plot(
                epochs, accs, color="#2e7d32", linewidth=1.5,
                label="copy accuracy on fresh sequences",
            )
            twin.set_ylabel("accuracy (fresh sequences)", color="#2e7d32")
            twin.tick_params(axis="y", labelcolor="#2e7d32")
            twin.set_ylim(0.0, 1.05)
            # Both legends merged, kept outside below the axes.
            handles1, labels1 = ax.get_legend_handles_labels()
            handles2, labels2 = twin.get_legend_handles_labels()
            ax.legend(
                handles1 + handles2, labels1 + labels2,
                loc="upper center", bbox_to_anchor=(0.5, -0.20),
                fontsize=7.5, ncol=1,
            )
        else:  # pragma: no cover — walkthrough-scale runs still have data
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20),
                      fontsize=7.5)
        row = generation["rows"][0]  # type: ignore[index]
        table = (
            "final loss: %.3f  (first %.3f)\n"
            "train copy acc: %.3f | fresh: %.3f\n"
            "greedy sample (prompt 0):\n"
            "  prompt    %s\n"
            "  generated %s\n"
            "  expected  %s"
            % (
                run["final_loss"], run["first_loss"],
                run["train_accuracy"], run["eval_accuracy"],
                row[1], row[2], row[3],
            )
        )
        ax.text(
            0.98, 0.97, table, transform=ax.transAxes, va="top",
            ha="right", fontsize=6.6, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
                      edgecolor="#9e9d24", alpha=0.95),
        )


# ======================================================================
# SECTION E — DEMO DRIVER
# ======================================================================


def section(title: str) -> None:
    """Print a visually distinct section header."""
    print()
    print("=" * 78)
    print(f" {title}")
    print("=" * 78)


def main() -> None:
    """Run every section and finish with self-checks (a clean exit = pass)."""
    section("SECTION A — HAPPY PATH: build, prove, count, train, generate")
    lab = GPTDecoderLab()
    model = lab.build()

    # Shapes: the card's outcome, asserted on the spot.
    ids = torch.randint(0, lab.config.vocab_size, (2, 12),
                        generator=torch.Generator().manual_seed(SEED))
    logits = model(ids)
    print(f"ids {tuple(ids.shape)} int64 -> logits {tuple(logits.shape)} "
          f"(batch, seq, vocab) = "
          f"{tuple(logits.shape) == (2, 12, lab.config.vocab_size)}")

    # The causal mask, printed small so the triangle is visible.
    mask = causal_mask(6)
    print("causal mask (6x6), True = blocked, row i sees columns <= i:")
    for row in range(mask.shape[0]):
        marks = " ".join("X" if blocked else "." for blocked in mask[row])
        print(f"        {marks}")

    # THE causality proof — the single most important property.
    proof = lab.causality_proof(model, ids, split=7)
    print(f"causality proof (split t=7): past max diff "
          f"{proof['max_past_diff']:.2e} (bitwise equal: "
          f"{proof['bitwise_equal_past']}), future max diff "
          f"{proof['max_future_diff']:.2e}")

    # The hand-written attention vs torch's fused SDPA.
    sdpa = lab.sdpa_equivalence(model)
    print(f"hand MHA vs F.scaled_dot_product_attention(is_causal=True): "
          f"max diff {sdpa['max_diff']:.2e} (within 1e-5: "
          f"{bool(sdpa['within_tolerance'])})")

    # Parameter arithmetic, by hand vs torch (card 55).
    report = lab.param_report(model)
    print(f"parameter report: {report}")
    untied = GPTDecoderLab(GPTConfig(tie_weights=False)).build()
    untied_count = sum(p.numel() for p in untied.parameters())
    print(f"formula {GPTDecoderLab.param_count(lab.config)} == torch "
          f"{sum(p.numel() for p in model.parameters())} | untied build: "
          f"{untied_count} (+vocab*d)")

    # Data + training (deterministic, with margin).
    train_seqs = lab.make_induction_dataset(n_sequences=96)
    fresh_seqs = lab.make_induction_dataset(n_sequences=64, seed=4242)
    print(f"dataset: {tuple(train_seqs.shape)} train, "
          f"{tuple(fresh_seqs.shape)} fresh (BOS + k + repeat, k=8)")
    run = lab.train_lm(
        model, train_seqs, epochs=250, lr=0.01, eval_sequences=fresh_seqs
    )
    print(f"training: loss {run['first_loss']:.4f} -> "
          f"{run['final_loss']:.4f} over 250 epochs")
    print(f"copy-region accuracy: train {run['train_accuracy']:.4f}, "
          f"fresh {run['eval_accuracy']:.4f}")

    # Greedy generation from the trained model.
    generation = lab.generation_report(model, fresh_seqs, n_prompts=8)
    first = generation["rows"][0]
    print(f"greedy sample: prompt {first[1]}")
    print(f"               generated {first[2]} (expected {first[3]})")
    print(f"token match over 8 fresh prompts: {generation['token_match']:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GPTDecoderLabEdgeCases()
    print(f"[missing value     ] {edges.scenario_missing_value()}")
    print(f"[empty input       ] {edges.scenario_empty_input()}")
    print(f"[wrong type        ] {edges.scenario_wrong_type()}")
    print(f"[extreme value     ] {edges.scenario_extreme_value()}")
    print(f"[length > block    ] {edges.scenario_length_over_block()}")
    print(f"[token out of vocab] {edges.scenario_token_out_of_vocab()}")
    print(f"[int32 ids         ] {edges.scenario_int32_indices()}")
    print(f"[zero batch        ] {edges.scenario_zero_batch()}")
    print(f"[untied head       ] {edges.scenario_untied_head()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GPTDecoderLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = GPTDecoderLabVisualizer().plot(run, generation)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes: the card's outcome ------------------------------------
    assert tuple(logits.shape) == (2, 12, 17), tuple(logits.shape)
    assert logits.dtype == torch.float32, logits.dtype
    assert torch.equal(mask, torch.triu(torch.ones(6, 6, dtype=torch.bool),
                                        diagonal=1))
    # --- causality: past untouched, future moved ------------------------
    assert proof["max_past_diff"] < 1e-5, proof["max_past_diff"]
    assert proof["max_future_diff"] > 0.0, proof["max_future_diff"]
    assert isinstance(proof["bitwise_equal_past"], bool)
    # --- hand attention vs fused SDPA -----------------------------------
    assert sdpa["within_tolerance"] == 1.0, sdpa
    # --- parameters: by hand == torch (card 55) --------------------------
    d = lab.config.d_model
    n = lab.config.n_layer
    # report buckets aggregate each sublayer across all n_layer blocks;
    # attention sublayer = qkv + proj, MLP sublayer = fc + proj2 (the
    # LayerNorms sit in their own buckets, 2d each per block).
    assert report[f"per-block attn (x{n})"] == n * (4 * d * d + 4 * d), report
    assert report[f"per-block ln1 (x{n})"] == n * 2 * d, report
    assert report[f"per-block mlp (x{n})"] == n * (8 * d * d + 5 * d), report
    assert report[f"per-block ln2 (x{n})"] == n * 2 * d, report
    assert report["tok_emb.weight"] == 17 * 32, report
    assert report["pos_emb.weight"] == 32 * 32, report
    assert report["total"] == 27040, report["total"]
    assert GPTDecoderLab.param_count(lab.config) == report["total"]
    assert untied_count == 27040 + 17 * 32 == 27584, untied_count
    assert model.lm_head.weight is model.tok_emb.weight  # THE tie
    assert untied.lm_head.weight is not untied.tok_emb.weight
    # --- training: converged with margin ---------------------------------
    assert run["first_loss"] > 2.5, run["first_loss"]
    assert run["final_loss"] < 0.5, run["final_loss"]
    assert run["first_loss"] - run["final_loss"] > 2.0, "loss must fall"
    assert run["train_accuracy"] >= 0.95, run["train_accuracy"]
    assert run["eval_accuracy"] >= 0.85, run["eval_accuracy"]
    assert len(run["loss_history"]) == 250
    assert walked["train_accuracy"] >= 0.9, walked["train_accuracy"]
    assert walked["first_loss"] > walked["final_loss"]
    # --- generation: the trained pattern, reproduced ----------------------
    assert generation["token_match"] >= 0.75, generation["token_match"]
    assert first[2] == first[3] or first[4] >= 6, first  # sample sanity
    # --- edge scenarios returned their documented lines -------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and \
        "silently" in empty_line
    assert edges.scenario_wrong_type().startswith("caught RuntimeError")
    extreme = edges.scenario_extreme_value()
    assert "non-None = True" in extreme, extreme
    over_block = edges.scenario_length_over_block()
    assert "index out of range in self" in over_block and \
        "exceeds block_size" in over_block
    assert "index out of range in self" in \
        edges.scenario_token_out_of_vocab()
    assert "ACCEPTED" in edges.scenario_int32_indices()
    assert "(0, 9, 17)" in edges.scenario_zero_batch()
    untied_line = edges.scenario_untied_head()
    assert "+544" in untied_line and "shared object = True" in untied_line
    # --- guards fire before any tensor exists -----------------------------
    try:
        GPTConfig(vocab_size="17")  # type: ignore[arg-type]
        raise AssertionError("string vocab was accepted")
    except TypeError:
        pass
    try:
        GPTConfig(d_model=30, n_head=4)
        raise AssertionError("non-divisible head split was accepted")
    except ValueError:
        pass
    # --- reproducibility: same seed, same INITIAL weights ----------------
    # (model is trained by now; two FRESH builds must match each other)
    twin = GPTDecoderLab().build()
    twin_b = GPTDecoderLab().build()
    assert torch.equal(twin.tok_emb.weight, twin_b.tok_emb.weight)
    assert torch.equal(twin.blocks[0].attn.qkv.weight,
                      twin_b.blocks[0].attn.qkv.weight)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 106 verified")


if __name__ == "__main__":
    main()
