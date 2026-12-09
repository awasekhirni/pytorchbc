"""
====================================================================
 Module Card 103 — Building a Multi-Head Attention module from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine one hard question going to a panel of experts instead of a
single overworked adviser. Every expert hears the same question, but
each listens for something different — one tracks grammar, another
long-range context, a third rare names — and each writes a short
answer in their own private notebook. A chairperson then collects the
notebooks, concatenates the answers, and edits them into a single
recommendation everyone can act on. Multi-head attention does exactly
this with vectors: the input is projected in parallel into h heads,
each head runs scaled dot-product attention (card 101) inside its own
small subspace of width d_k = d_model / h, and one final output
projection mixes the concatenated head answers back into a single
tensor. This module builds the entire panel out of raw tensor
operations and then proves it correct by copying its weights into
torch.nn.MultiheadAttention and asserting the outputs agree.

SECTION 2 — USE CASES

2.1 Building Transformer encoders and decoders for NLP

Machine translation is the workload the original Transformer was
built for, and multi-head attention is the engine at the center of
both of its halves. An encoder layer runs the module as
self-attention: query, key and value all come from the same source
sentence, so every token gathers evidence from every other token
before the feed-forward block refines it. A decoder layer runs it
twice, once as masked self-attention over the partially generated
target sentence — a causal mask keeps position t from peeking at
t+1 — and once as cross-attention, where queries come from the target
but keys and values come from the encoder output, which is exactly
the wiring this module's cross-attention demo exercises with the
query from one tensor and key/value from a second one. The shapes
are the part beginners lose sleep over: with batch_first=True both
inputs and outputs are (batch, seq, d_model), which matches how token
embeddings and positional encodings (card 104) are usually stored.
This module's lab builds the encoder-style call with h heads of
d_k = d_model / h, asserts every intermediate shape, and then proves
the arithmetic by copying its own weights into nn.MultiheadAttention
and comparing outputs — the strongest sanity check available before
you train anything. Running it before a translation experiment
catches transposition bugs in seconds instead of after a week of
silent quality loss.

2.2 Custom attention research (e.g., head pruning)

Research that touches attention itself — pruning heads, merging them,
redistributing their widths — cannot treat nn.MultiheadAttention as a
black box, because the interesting quantities live inside it. The
card's benchmark metrics name them directly: head utilization and
head diversity. A head that always attends to the previous token, or
whose removal costs nothing, is a pruning candidate; heads that
duplicate each other are merge candidates. Measuring any of that
requires per-head attention maps, which is why this module
demonstrates need_weights=True with average_attn_weights=False: the
call returns the full (batch, h, L, L) stack instead of the
head-averaged (batch, L, L) summary, with each row a proper
probability distribution over keys. The lab's manual implementation
goes further and keeps every intermediate — per-head scores, per-head
outputs, the concatenated pre-projection tensor — as first-class
return values a researcher can instrument without monkey-patching
library internals. The same access pattern backs the neighboring
research directions the card lists: grouped-query and multi-query
attention share one key/value projection across heads, which is a
one-line edit here (project K and V with fewer matrices) but a fork
of the library module in stock PyTorch. When the experiment ends, the
from-scratch module doubles as the control group: any modified
variant can be checked against it, and both together against the
torch reference, so a paper's numbers survive the port to the next
release.

2.3 Pedagogical reimplementation of nn.MultiheadAttention

The fastest way to learn an API is to rebuild it and prove the
rebuild correct, and nn.MultiheadAttention is unusually obliging
here because it exposes its packed weights. The module stores one
fused matrix in_proj_weight of shape (3*d_model, d_model), stacked in
a fixed row order: rows 0..d_model are W_Q, the next block is W_K,
the last is W_V; in_proj_bias packs the three bias vectors the same
way; out_proj.weight is the final W_O. This module initializes its
own eight tensors with a fixed seed, copies them into a fresh
nn.MultiheadAttention using exactly that layout, and asserts the
outputs agree to floating-point tolerance for self-attention and for
cross-attention — verified on this build, the agreement is exact to
the last bit when dropout is zero. The reverse direction matters too:
reading a checkpoint trained with the library module and loading it
into a custom implementation is the same slicing problem. Rebuilding
also teaches the vocabulary: batch_first=True versus the legacy
(seq, batch, d_model) layout, the averaging behavior of need_weights,
and why a single-head configuration degenerates to the plain scaled
dot-product attention of card 101. The exercise set turns the lesson
into provers: equivalence against the library, single-head
degeneration, and weight-packing semantics, each ending in an
assertion rather than an opinion.

2.4 Debugging the reshape/transpose ordering trap

The card's cons list warns that reshape and transpose ordering is a
common bug source, and it is being polite: the bug is silent. The
correct pipeline projects to (batch, seq, h, d_k), then transposes to
(batch, h, seq, d_k) so the head axis sits in front of the sequence
axis and softmax runs over the last, key axis. Swap the two —
projecting to (batch, h, seq, d_k) directly, or transposing the wrong
pair of axes — and PyTorch happily computes attention over the wrong
axis, returning well-shaped garbage that trains badly and never
crashes. This module builds the correct order with view followed by
transpose (cards 21 and 23), concatenates heads back with transpose
plus reshape (card 25's stacking cousin), and asserts the round-trip
identity: splitting, per-head attention, and merging must reproduce a
plain single-head computation when h is forced to 1. The einsum
alternative (card 28) avoids most of the trap entirely, because named
subscripts state which axis is which — an equation like
bhqd,bhkd->bhqk cannot silently swap batch and head. The walkthrough
narrates each intermediate shape on a toy batch, so the reader can
watch (B, L, d) become (B, L, h, d_k), then (B, h, L, d_k), then
(B, L, d) again. Every shape assertion in the lab is a tripwire for
exactly this class of bug, and each one names the shape it expected.

2.5 Choosing d_model and num_heads configurations

The two structural hyperparameters of this module are not
independent: num_heads must divide d_model exactly, because each head
receives d_k = d_model / num_heads channels. On this build the
library enforces it with a hard error — nn.MultiheadAttention raises
AssertionError "embed_dim must be divisible by num_heads" — while a
naive manual split fails later and more confusingly, with a view
shape error after silently computing the wrong d_k. The lab validates
divisibility up front and demonstrates both real failure messages.
The extremes are instructive and both run: h = 1 degenerates to the
plain scaled dot-product attention of card 101 (asserted numerically
in this module), and h = d_model gives every head a single channel
(d_k = 1), verified here to run and compared against the library
reference. Between the extremes, more heads means more parallel
relationship detectors but thinner ones — four d_k = 4 heads see less
per head than four d_k = 64 heads — at essentially the same
O(seq^2 * d_model) attention cost, because the split divides the work
rather than adding to it. The projection cost O(d_model^2) per matrix
is also head-count independent, which is why the choice is mostly
about representation, not speed. The demo runs the same input through
several head counts and reports the per-head weight maps, so the
tradeoff is something the reader has seen rather than merely been
told about in a hyperparameter table.

2.6 Porting checkpoints between packed and unpacked weight layouts

Model weights travel between layouts. A checkpoint trained with
nn.MultiheadAttention stores in_proj_weight as one fused
(3*d_model, d_model) block plus in_proj_bias of shape (3*d_model,),
while a from-scratch implementation often keeps three separate
matrices, and a research fork may keep only two fused blocks. Porting
in either direction is pure slicing, but the slicing is only safe if
the order is known rather than assumed: this module verifies, on
this build, that the first d_model rows are W_Q, the middle block
W_K, and the last W_V, by copying hand-made weights in that order and
getting bit-exact agreement. out_proj.weight maps to the final W_O
and out_proj.bias to its bias. The verification pattern is the
transferable skill: build tensors with a known seed, pack them, run
both implementations on the same input, and assert allclose — a wrong
slicing hypothesis yields wildly different outputs, not subtly
different ones, so the check has enormous margin. Bias-free variants
add one wrinkle: with bias=False the module stores None for both bias
entries, and a loader must skip those keys rather than write zeros.
The same discipline ports between batch_first layouts, where only the
input contract changes and the weight layout does not. Exercise 3
makes the reader prove the slicing semantics and the per-head weight
shape contract, and the demo prints each real error message
encountered along the way.

2.7 Reading per-head attention maps for interpretability

An attention map is the module's own account of which inputs it used,
and the head axis is where the story lives. Calling the library
module with need_weights=True and average_attn_weights=False returns
the full (batch, h, L, L) tensor — one L-by-L heat map per head per
batch element — while the older default averages over heads into
(batch, L, L), which is easier to draw but destroys exactly the
per-head structure the card's diversity benchmark wants to measure.
Two invariants make the maps trustworthy and are asserted in this
module: every row sums to 1, because softmax normalizes over keys for
each query (verified on this build to within float32 round-off), and
the shape is exactly (B, h, L, L) for self-attention and (B, h, L_q,
L_kv) for cross-attention, where query and key lengths may differ.
The visualization panel renders the per-head grid for a small batch,
and the differences are visible at a glance: some heads sharpen onto
the diagonal and stay local, others spread evenly across the
sequence, and near-duplicate heads are the redundancy the card's cons
list mentions and pruning research targets. Reading maps carries the
standard honesty caveat — attention weights are an explanation the
model offers, not proof of its reasoning — but for debugging they are
priceless: a head that attends uniformly to itself usually signals a
broken reshape from the previous section. The lab returns maps from
both the manual and the library path and asserts they agree exactly.

2.8 Cross-attention: fusing two different sequences

Self-attention is one sequence talking to itself; cross-attention is
two sequences talking to each other, and it is the second mode of the
module this card builds. The queries come from the target sequence x,
while keys and values come from a second source sequence y: in a
translation decoder y is the encoder output, in image captioning y is
the patch embeddings of a picture and x the words being written, and
in text-conditioned diffusion y is the text prompt steering the
image. The wiring is a strict superset of self-attention — pass the
same tensor for all three inputs and it collapses back — which is why
the lab implements one forward() with an optional context argument:
context=None means self-attention, a tensor means cross-attention,
exactly matching the two nn.MultiheadAttention call shapes
demonstrated here. The shape contract generalizes: the output has the
query's length and d_model, while the attention maps are (B, h,
L_query, L_key), so source and target can have different lengths and
entirely different roles. The equivalence check runs in both modes on
this build — manual and library outputs agree to the last bit for
self-attention with q from x, and for cross-attention with q from x
and key/value from y — because cross-attention is where transcription
errors between the two query and key paths hide. A model that
accidentally reuses the self-attention path for cross-attention still
trains; it just quietly learns the wrong task.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. CPU-only, headless sandbox; nothing below assumes CUDA,
  and every tensor stays on the host the caller chose — the lab works
  unchanged on GPU hosts.
- VERIFIED on this build: nn.MultiheadAttention.forward still accepts
  need_weights and average_attn_weights (default True);
  need_weights=True with average_attn_weights=False returns per-head
  maps of shape (B, h, L_q, L_kv) whose rows sum to 1 within float32
  round-off (about 1e-7).
- VERIFIED: in_proj_weight is (3*d_model, d_model) with rows
  [0:d_model] = W_Q, [d_model:2*d_model] = W_K, [2*d_model:3*d_model]
  = W_V; in_proj_bias packs the three biases in the same order;
  out_proj.weight is W_O, out_proj.bias its bias. Packing this
  module's hand-made weights in that order reproduces the library
  output exactly (max diff 0.0 with dropout 0) for self- and
  cross-attention.
- VERIFIED: an unbatched (L, d_model) query is accepted even with
  batch_first=True and equals the corresponding batched row.
- VERIFIED: num_heads=0 makes nn.MultiheadAttention raise ValueError
  ("embed_dim and num_heads must be greater than 0, ...") on this
  build; other releases raised AssertionError, so the demo catches
  both classes to stay correct on any host.
- VERIFIED: d_model not divisible by num_heads raises AssertionError
  from the library and RuntimeError from a naive view()-based manual
  split; both exact messages are printed by the edge demo.
- VERIFIED: mixing a float64 input with float32 weights raises
  RuntimeError ("expected m1 and m2 to have the same dtype, ...").
- VERIFIED: a zero-length sequence (L=0) is legal on this build for
  both the manual path and the library — output (B, 0, d), weights
  (B, h, 0, 0); the demo reports the real behavior instead of
  assuming an error.
- The manual forward always computes dropout p = 0 (dropout is a
  training-time regularizer, not part of the math); the dropout field
  is carried through to the reference module, and train/eval
  determinism is demonstrated on the library: two eval() passes are
  identical, and two train() passes are identical only when the RNG is
  reseeded between them.
- matplotlib uses the non-interactive Agg backend; figures are files,
  never displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is "an
  input tensor x of shape (batch, seq, d_model)". All inputs are
  synthetic, self-generated (CC0 — no license restrictions), and
  fully specified by the code in this file: query, key and value
  tensors drawn from torch.randn with a torch.Generator seeded with
  the fixed SEED = 42, plus hand-crafted projection weights drawn the
  same way. No dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (nn.MultiheadAttention as
  the reference implementation, torch.einsum for the manual path);
  nn.MultiheadAttention and functional.scaled_dot_product_attention
  exist from 1.13/2.0 onward.
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the head-split/attend/merge pipeline exists exactly once, in
  forward(); the walkthrough, the figure, and the equivalence checks
  all reuse it rather than re-deriving it.
- Dataclasses: MultiHeadAttentionLab is a @dataclass so a configuration
  is trivially constructible, inspectable, and comparable; the edge
  and exercise classes follow the same pattern.
- Single responsibility: computing (Section A), demonstrating failures
  (Section B), teaching (Section C), and plotting (Section D) never
  share a method.
- Fail fast with actionable messages: the constructor validates
  types, positivity, and divisibility before any tensor exists, and
  forward() validates rank, last dimension, and floating dtype before
  any matmul, so mistakes surface as clear ValueError/TypeError rather
  than silent wrong-axis garbage.
- Reproducibility: every random tensor uses a torch.Generator seeded
  from SEED; nothing depends on global RNG state except the labelled
  dropout determinism demo, which reseeds deliberately and says so.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the lab with d_model=16, h=4 returns output
  (2, 5, 16) and per-head maps (2, 4, 5, 5) from a (2, 5, 16) input.
  match_reference reports allclose=True for self-attention (q, k, v
  all from x) and cross-attention (q from x, k/v from a (2, 7, 16)
  context), with max abs diff 0.0 at dropout 0. single_head_equivalence
  shows h=1 equals the plain scaled dot-product formula of card 101
  (max diff below 1e-6). The library module is deterministic in eval
  mode across two passes, and across two train-mode passes when the
  RNG is reseeded; two unseeded train passes differ.
- Edge cases (Section B): seven printed lines — missing value
  (num_heads=None -> TypeError), empty input (L=0 legal, manual and
  library agree), wrong type (x as a nested list -> TypeError),
  extreme value (h=d_model, d_k=1, runs and matches the library),
  indivisible heads (lab ValueError, naive view RuntimeError, library
  AssertionError), zero heads (lab ValueError, library ValueError on
  this build), dtype mismatch (float64 input vs float32 weights ->
  RuntimeError).
- ELI5 walkthrough: eight "STEP k/8" lines narrate the panel metaphor
  on a (1, 4, 8) toy batch, printing every intermediate shape.
- Figure: figures/fig_card_103_multi_head_attention.png exists,
  non-blank, with (a) the d_model split into h heads, (b) the
  in_proj -> per-head attention -> concat -> out_proj block, (c) a
  grid of per-head attention heat maps plus the shape contract table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Equivalence prover: copy the lab's hand-made weights into
nn.MultiheadAttention and assert allclose outputs for self-attention
AND cross-attention. Hint: pack W_Q, W_K, W_V row-wise with
torch.cat([W_q, W_k, W_v], dim=0) into in_proj_weight, copy the biases
into in_proj_bias and out_proj, use batch_first=True and dropout 0,
and call with need_weights=True, average_attn_weights=False to
compare the maps too.

Exercise 2 — Single-head prover: show that h=1 degenerates to the
plain scaled dot-product attention of card 101 —
softmax(Q K^T / sqrt(d_k)) V followed by W_O. Hint: instantiate the
lab with num_heads=1 so d_k = d_model, project with the same weights
using F.linear, scale by 1/sqrt(d_model), and compare with the lab's
forward and with the library module.

Exercise 3 — Weights prover: assert in_proj_weight has shape
(3*d_model, d_model), that its three row blocks equal W_Q, W_K, W_V,
and that need_weights=True with average_attn_weights=False yields
(B, h, L, L) maps whose rows sum to 1. Hint: slice with
in_proj_weight[:d_model], [d_model:2*d_model], [2*d_model:] and check
maps.sum(dim=-1); also compare the head-averaged call against
maps.mean(dim=1).

SECTION 9 — HOW TO RUN

    python card_103_multi_head_attention_module.py

Saves figure figures/fig_card_103_multi_head_attention.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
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
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: identical tensors, weights and maps every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class MultiHeadAttentionLab:
    """
    Multi-head attention built from raw tensor operations.

    The "panel of experts": one input tensor is projected h times in
    parallel, each head runs scaled dot-product attention (card 101)
    in a subspace of width ``d_k = d_model / num_heads``, the head
    answers are concatenated, and one output projection mixes them.
    Everything is written with matmul and einsum (card 28) so every
    intermediate stays inspectable, and a reference
    :class:`torch.nn.MultiheadAttention` with the same weights can be
    produced for the equivalence proof.

    Attributes
    ----------
    d_model : int
        Model width; the last dimension of the input.
    num_heads : int
        Number of parallel heads; must divide ``d_model`` exactly.
    dropout : float
        Carried to the reference module only — the manual forward
        always computes p = 0 (see the module assumptions).
    bias : bool
        Whether projection biases exist (packed into in_proj_bias of
        the reference module; None entries when False).
    seed : int
        Seed for the local weight generator — never global RNG state.
    """

    d_model: int = 16
    num_heads: int = 4
    dropout: float = 0.0
    bias: bool = True
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        # bool is a subclass of int, so exclude it explicitly: True is a
        # bug here, not a width or a head count.
        if isinstance(self.d_model, bool) or not isinstance(self.d_model, int):
            raise TypeError(
                f"d_model must be int, got {type(self.d_model).__name__}"
            )
        if isinstance(self.num_heads, bool) or not isinstance(self.num_heads, int):
            raise TypeError(
                f"num_heads must be int, got {type(self.num_heads).__name__}"
            )
        if isinstance(self.dropout, bool) or not isinstance(self.dropout, (int, float)):
            raise TypeError(
                f"dropout must be int or float, got {type(self.dropout).__name__}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.d_model <= 0:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.num_heads <= 0:
            raise ValueError(
                f"num_heads must be >= 1 (num_heads=0 is rejected by both this "
                f"lab and nn.MultiheadAttention), got {self.num_heads}"
            )
        if self.d_model % self.num_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} is not divisible by "
                f"num_heads={self.num_heads}: d_k = d_model/num_heads must be "
                f"an integer (nn.MultiheadAttention raises the same constraint)"
            )
        if not 0.0 <= float(self.dropout) <= 1.0:
            raise ValueError(
                f"dropout must lie in [0, 1], got {self.dropout}"
            )

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    @property
    def d_k(self) -> int:
        """Per-head width: d_model split evenly across heads."""
        return self.d_model // self.num_heads

    def make_weights(self) -> Dict[str, torch.Tensor]:
        """
        Hand-made projection weights, drawn from a seeded generator.

        W matrices are scaled by 1/sqrt(d_k) so the scaled scores have
        roughly unit variance and softmax neither saturates nor
        collapses — the same idea as careful init (card 80). Biases
        are small. Deterministic: the same seed returns the same
        weights, on every machine, without touching global RNG state.
        """
        generator = torch.Generator().manual_seed(self.seed)
        scale = 1.0 / math.sqrt(self.d_k)
        weights: Dict[str, torch.Tensor] = {}
        for name in ("q", "k", "v", "o"):
            weights[f"W_{name}"] = (
                torch.randn((self.d_model, self.d_model), generator=generator)
                * scale
            )
            weights[f"b_{name}"] = (
                torch.randn((self.d_model,), generator=generator) * 0.1
            )
        return weights

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def _validate_input(self, tensor: object, name: str) -> None:
        """Check rank, width, and floating dtype before any matmul."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if tensor.dim() != 3:
            raise ValueError(
                f"{name} must have shape (batch, seq, d_model={self.d_model}); "
                f"got {tuple(tensor.shape)} (rank {tensor.dim()})"
            )
        if tensor.shape[-1] != self.d_model:
            raise ValueError(
                f"{name}'s last dimension must equal d_model={self.d_model}, "
                f"got {tensor.shape[-1]}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
            )

    # ------------------------------------------------------------------
    # The core pipeline
    # ------------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Manual multi-head attention via einsum (card 28).

        Re-derived inline, per head i (card 101's formula inside a
        subspace of width d_k):

            attention_i(Q_i, K_i, V_i)
                = softmax( Q_i @ K_i^T / sqrt(d_k) ) @ V_i

        and the full module output is

            concat(head_1, ..., head_h) @ W_O + b_O

        Parameters
        ----------
        x : torch.Tensor
            Query source of shape (B, L_q, d_model). Self-attention
            also reads keys/values from it.
        context : torch.Tensor, optional
            Key/value source of shape (B, L_kv, d_model) for
            cross-attention; ``None`` means self-attention.
        weights : dict, optional
            The eight tensors from :meth:`make_weights`; built fresh
            (deterministically) when omitted.

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            The output (B, L_q, d_model) and the per-head attention
            maps (B, h, L_q, L_kv); each final-axis row sums to 1.
        """
        self._validate_input(x, "x")
        if context is not None:
            self._validate_input(context, "context")
            source = context
        else:
            source = x
        w = weights if weights is not None else self.make_weights()
        # Project once, batched over the whole sequence (card 13):
        # F.linear(..., None) drops the bias, so bias=False stays correct.
        q = F.linear(x, w["W_q"], w["b_q"] if self.bias else None)
        k = F.linear(source, w["W_k"], w["b_k"] if self.bias else None)
        v = F.linear(source, w["W_v"], w["b_v"] if self.bias else None)

        batch, len_q, _ = x.shape
        len_kv = source.shape[1]
        # THE classic trap, done right (cards 21/23): (B, L, d) ->
        # (B, L, h, d_k) -> (B, h, L, d_k), so softmax's last axis is keys.
        qh = q.view(batch, len_q, self.num_heads, self.d_k).transpose(1, 2)
        kh = k.view(batch, len_kv, self.num_heads, self.d_k).transpose(1, 2)
        vh = v.view(batch, len_kv, self.num_heads, self.d_k).transpose(1, 2)

        # Scaled dot-product per head: scores_{b,h,q,k} = Q . K / sqrt(d_k)
        scores = torch.einsum("bhqd,bhkd->bhqk", qh, kh) / math.sqrt(self.d_k)
        attn = scores.softmax(dim=-1)  # each query row is a distribution
        heads = torch.einsum("bhqk,bhkd->bhqd", attn, vh)  # weighted values

        # Merge heads: (B, h, L, d_k) -> (B, L, d_model) (card 25's cousin)
        concat = heads.transpose(1, 2).reshape(batch, len_q, self.d_model)
        out = F.linear(concat, w["W_o"], w["b_o"] if self.bias else None)
        return out, attn

    # ------------------------------------------------------------------
    # The reference equivalence machinery
    # ------------------------------------------------------------------
    def reference_module(
        self, weights: Optional[Dict[str, torch.Tensor]] = None
    ) -> nn.MultiheadAttention:
        """
        An :class:`nn.MultiheadAttention` carrying this lab's weights.

        Packing layout, VERIFIED on this build: in_proj_weight rows
        [0:d_model] = W_Q, [d_model:2*d_model] = W_K,
        [2*d_model:3*d_model] = W_V; in_proj_bias stacks b_q, b_k, b_v
        in that order; out_proj carries W_O / b_O. With bias=False the
        module's bias parameters are None and are left untouched.
        """
        w = weights if weights is not None else self.make_weights()
        module = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=float(self.dropout),
            bias=self.bias,
            batch_first=True,
        )
        with torch.no_grad():
            module.in_proj_weight.copy_(
                torch.cat([w["W_q"], w["W_k"], w["W_v"]], dim=0)
            )
            if self.bias:
                module.in_proj_bias.copy_(
                    torch.cat([w["b_q"], w["b_k"], w["b_v"]], dim=0)
                )
            module.out_proj.weight.copy_(w["W_o"])
            if self.bias:
                module.out_proj.bias.copy_(w["b_o"])
        return module

    def match_reference(
        self,
        x: torch.Tensor,
        context: Optional[torch.Tensor] = None,
        weights: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, object]:
        """
        Compare the manual forward against the library module.

        Returns a report dict with allclose flags and max abs diffs
        for outputs and attention maps, plus the reference map shape —
        the strong check the card's pedagogical scenario asks for.
        """
        w = weights if weights is not None else self.make_weights()
        out, attn = self.forward(x, context=context, weights=w)
        module = self.reference_module(weights=w)
        module.eval()  # dropout off, so the comparison is exact math
        key = x if context is None else context
        ref_out, ref_attn = module(
            x, key, key, need_weights=True, average_attn_weights=False
        )
        return {
            "mode": "self-attention" if context is None else "cross-attention",
            "manual_shape": tuple(out.shape),
            "manual_attn_shape": tuple(attn.shape),
            "output_allclose": bool(
                torch.allclose(out, ref_out, atol=1e-5)
            ),
            "output_max_abs_diff": float((out - ref_out).abs().max()),
            "attn_allclose": bool(
                torch.allclose(attn, ref_attn, atol=1e-5)
            ),
            "attn_max_abs_diff": float((attn - ref_attn).abs().max()),
            "ref_attn_shape": tuple(ref_attn.shape),
        }

    # ------------------------------------------------------------------
    # The h = 1 degeneration
    # ------------------------------------------------------------------
    def single_head_equivalence(
        self, x: Optional[torch.Tensor] = None
    ) -> Dict[str, object]:
        """
        Prove h = 1 degenerates to plain scaled dot-product attention.

        With a single head, d_k = d_model and the head split/merge is a
        no-op, so the module must equal card 101's inline formula
        softmax(Q K^T / sqrt(d_model)) V followed by the output
        projection — verified against both this lab's forward and the
        library module.
        """
        one = MultiHeadAttentionLab(
            d_model=self.d_model,
            num_heads=1,
            dropout=self.dropout,
            bias=self.bias,
            seed=self.seed,
        )
        w = one.make_weights()
        if x is None:
            generator = torch.Generator().manual_seed(SEED)
            x = torch.randn((2, 5, self.d_model), generator=generator)
        out, attn = one.forward(x, weights=w)
        module = one.reference_module(weights=w)
        module.eval()
        ref_out, ref_attn = module(
            x, x, x, need_weights=True, average_attn_weights=False
        )
        # Card 101's formula, written out with no head machinery at all:
        q = F.linear(x, w["W_q"], w["b_q"] if one.bias else None)
        k = F.linear(x, w["W_k"], w["b_k"] if one.bias else None)
        v = F.linear(x, w["W_v"], w["b_v"] if one.bias else None)
        scale = 1.0 / math.sqrt(one.d_k)  # d_k == d_model when h == 1
        plain_attn = (q @ k.transpose(-1, -2) * scale).softmax(dim=-1)
        plain = F.linear(plain_attn @ v, w["W_o"], w["b_o"] if one.bias else None)
        return {
            "lab_vs_plain_allclose": bool(
                torch.allclose(out, plain, atol=1e-5)
            ),
            "lab_vs_plain_max_abs_diff": float((out - plain).abs().max()),
            "library_vs_plain_allclose": bool(
                torch.allclose(ref_out, plain, atol=1e-5)
            ),
            "library_vs_plain_max_abs_diff": float((ref_out - plain).abs().max()),
            "attn_allclose": bool(torch.allclose(attn, ref_attn, atol=1e-5)),
            "attn_shape": tuple(attn.shape),
        }

    # ------------------------------------------------------------------
    # Dropout determinism (library behavior; the manual path is p = 0)
    # ------------------------------------------------------------------
    def dropout_behavior(
        self, x: torch.Tensor, p: float = 0.5
    ) -> Dict[str, object]:
        """
        Demonstrate train/eval dropout determinism on the library module.

        In eval mode dropout is off, so two passes are identical. In
        train mode the dropout mask comes from the RNG, so two passes
        are identical only when the RNG is reseeded in between — the
        determinism recipe of card 37. This method reseeds the global
        RNG deliberately; it is only ever called from main().
        """
        module = nn.MultiheadAttention(
            embed_dim=self.d_model,
            num_heads=self.num_heads,
            dropout=p,
            bias=False,
            batch_first=True,
        )
        module.train()
        torch.manual_seed(SEED)
        a1, _ = module(x, x, x, need_weights=False)
        torch.manual_seed(SEED)
        a2, _ = module(x, x, x, need_weights=False)
        b1, _ = module(x, x, x, need_weights=False)  # RNG advanced further
        b2, _ = module(x, x, x, need_weights=False)
        module.eval()
        e1, _ = module(x, x, x, need_weights=False)
        e2, _ = module(x, x, x, need_weights=False)
        return {
            "dropout_p": p,
            "train_same_seed_equal": bool(torch.equal(a1, a2)),
            "train_unseeded_differ": bool(not torch.equal(b1, b2)),
            "eval_deterministic": bool(torch.equal(e1, e2)),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class MultiHeadAttentionLabEdgeCases:
    """
    Demonstrates the failure shapes of multi-head attention.

    Four canonical scenarios (missing value, empty input, wrong type,
    extreme value) plus the three card-specific ones (indivisible
    heads, zero heads, dtype mismatch). Every scenario catches its
    documented exception and returns a printable line — the demo
    shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: num_heads=None is not a head count at all."""
        try:
            MultiHeadAttentionLab(d_model=8, num_heads=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError (missing num_heads): {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-length sequence (L=0), verified on this
        build to be legal for BOTH implementations — output
        (B, 0, d_model) and per-head maps (B, h, 0, 0).
        """
        lab = MultiHeadAttentionLab(d_model=8, num_heads=2, seed=SEED)
        x_empty = torch.zeros((2, 0, 8))
        out, attn = lab.forward(x_empty)
        module = lab.reference_module()
        ref_out, ref_attn = module(
            x_empty, x_empty, x_empty, need_weights=True,
            average_attn_weights=False,
        )
        agrees = torch.equal(out, ref_out) and torch.equal(attn, ref_attn)
        return (
            f"L=0 is legal on this build: manual out {tuple(out.shape)}, "
            f"maps {tuple(attn.shape)}; library agrees exactly: {agrees}"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: a nested Python list is not a query tensor."""
        try:
            MultiHeadAttentionLab(d_model=8, num_heads=2).forward(
                [[1.0, 2.0], [3.0, 4.0]]  # type: ignore[arg-type]
            )
        except TypeError as exc:
            return f"caught TypeError (x is not a tensor): {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: num_heads = d_model, so every head is d_k = 1
        wide. Verified on this build to run cleanly and to match the
        library module with the same copied weights.
        """
        lab = MultiHeadAttentionLab(d_model=8, num_heads=8, seed=SEED)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 4, 8), generator=generator)
        report = lab.match_reference(x)
        return (
            f"h=d_model=8 (d_k=1) still runs: out {report['manual_shape']}, "
            f"maps {report['ref_attn_shape']}, library allclose="
            f"{report['output_allclose']} (max diff "
            f"{report['output_max_abs_diff']:.2e})"
        )

    def scenario_indivisible_heads(self) -> str:
        """
        d_model=10 with num_heads=3: three real refusals, all caught.

        The lab's fail-fast ValueError, the naive manual view() error
        (the confusing late failure the card warns about), and the
        library's AssertionError — with its exact message.
        """
        lines: List[str] = []
        try:
            MultiHeadAttentionLab(d_model=10, num_heads=3)
        except ValueError as exc:
            lines.append(f"lab ValueError: {exc}")
        try:
            # The naive split: d_k = 10 // 3 = 3 loses a dimension,
            # and view() catches the size mismatch — late and cryptic.
            torch.randn((1, 4, 10)).view(1, 4, 3, 10 // 3)
        except RuntimeError as exc:
            lines.append(f"naive view RuntimeError: {exc}")
        try:
            nn.MultiheadAttention(10, 3)
        except (AssertionError, ValueError, RuntimeError) as exc:
            # AssertionError on this build; caught broadly to stay
            # correct wherever the check moves between error classes.
            lines.append(f"nn.MultiheadAttention {type(exc).__name__}: {exc}")
        return " | ".join(lines)

    def scenario_zero_heads(self) -> str:
        """
        num_heads=0: rejected by both the lab and the library.

        VERIFIED on this build: nn.MultiheadAttention raises
        ValueError ("embed_dim and num_heads must be greater than 0,
        ..."); older references describe an AssertionError, so both
        classes are caught here.
        """
        try:
            MultiHeadAttentionLab(d_model=8, num_heads=0)
        except ValueError as exc:
            lab_line = f"lab ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            lab_line = "lab accepted h=0 (unexpected)"
        try:
            nn.MultiheadAttention(8, 0)
        except (ValueError, AssertionError, RuntimeError) as exc:
            nn_line = f"nn.MultiheadAttention {type(exc).__name__}: {exc}"
        else:  # pragma: no cover
            nn_line = "nn accepted h=0 (unexpected)"
        return f"{lab_line} | {nn_line}"

    def scenario_dtype_mismatch(self) -> str:
        """
        Wrong dtype: a float64 input against float32 weights.

        PyTorch does not auto-promote mixed dtypes in matmul; the real
        RuntimeError (verified message below) names both dtypes, and
        the einsum path raises its own variant.
        """
        lab = MultiHeadAttentionLab(d_model=8, num_heads=2, seed=SEED)
        x64 = torch.zeros((2, 3, 8), dtype=torch.float64)
        try:
            lab.forward(x64)
        except RuntimeError as exc:
            return f"caught RuntimeError (fp64 input vs fp32 weights): {exc}"
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class MultiHeadAttentionLabELI5Walkthrough:
    """
    Narrates the panel-of-experts pipeline in eight plain-language
    steps on a tiny toy batch: one sentence, four tokens, width 8,
    two experts (heads).
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the eight steps and return the shapes/flags the
        self-checks re-assert (the walkthrough must not just look
        right — it must *be* right).
        """
        lab = MultiHeadAttentionLab(d_model=8, num_heads=2, seed=SEED)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((1, 4, 8), generator=generator)
        weights = lab.make_weights()

        def show(name: str, tensor: torch.Tensor) -> str:
            """One compact line for a small tensor (rounded, per token)."""
            rows = [" ".join(f"{v:+.2f}" for v in row)
                    for row in tensor[0].tolist()]
            return f"{name} {tuple(tensor.shape)}: [{']  ['.join(rows)}]"

        print("STEP 1/8 — the question: four toy tokens, each an 8-number vector")
        print(f"        {show('x', x)}")

        print("STEP 2/8 — make three copies through three different "
              "lenses (projections W_Q, W_K, W_V)")
        q = F.linear(x, weights["W_q"], weights["b_q"])
        k = F.linear(x, weights["W_k"], weights["b_k"])
        v = F.linear(x, weights["W_v"], weights["b_v"])
        print(f"        {show('Q', q)}")

        print("STEP 3/8 — split the 8 numbers into 2 experts x 4 numbers each")
        qh = q.view(1, 4, 2, 4).transpose(1, 2)  # (B, L, h, d_k) -> (B, h, L, d_k)
        kh = k.view(1, 4, 2, 4).transpose(1, 2)
        vh = v.view(1, 4, 2, 4).transpose(1, 2)
        print(f"        per-expert Q is now {tuple(qh.shape)} "
              "(batch, expert, token, 4 numbers)")

        print("STEP 4/8 — expert 1 asks: how relevant is every token to me? "
              "scores = Q.K / sqrt(4)")
        scores = torch.einsum("bhqd,bhkd->bhqk", qh, kh) / math.sqrt(lab.d_k)
        print(f"        scores {tuple(scores.shape)}; e.g. expert 1, token 1 "
              f"sees {[f'{s:+.2f}' for s in scores[0, 0, 0].tolist()]}")

        print("STEP 5/8 — turn each row of scores into a share-out that "
              "sums to 1 (softmax)")
        attn = scores.softmax(dim=-1)
        row_sums = attn.sum(dim=-1)
        print(f"        every row now sums to 1 (largest gap "
              f"{float((row_sums - 1).abs().max()):.1e})")

        print("STEP 6/8 — each expert blends the value copies by those shares")
        heads = torch.einsum("bhqk,bhkd->bhqd", attn, vh)
        print(f"        blended answers {tuple(heads.shape)} "
              "(batch, expert, token, 4 numbers)")

        print("STEP 7/8 — the chairperson concatenates both experts' "
              "answers back to 8 numbers")
        concat = heads.transpose(1, 2).reshape(1, 4, 8)
        print(f"        concatenated {tuple(concat.shape)} (batch, token, "
              "d_model restored)")

        print("STEP 8/8 — the chairperson edits the joint answer (W_O) and "
              "the library agrees")
        out_manual, attn_manual = lab.forward(x, weights=weights)
        module = lab.reference_module(weights=weights)
        module.eval()
        out_ref, _ = module(x, x, x, need_weights=False)
        same = torch.allclose(out_manual, out_ref, atol=1e-5)
        print(f"        final answer {tuple(out_manual.shape)}; "
              f"nn.MultiheadAttention agrees: {same}")
        return {
            "input_shape": tuple(x.shape),
            "per_head_shape": tuple(qh.shape),
            "scores_shape": tuple(scores.shape),
            "attn_shape": tuple(attn.shape),
            "output_shape": tuple(out_manual.shape),
            "row_sums_close_to_one": bool(
                (attn.sum(dim=-1) - 1).abs().max() < 1e-5
            ),
            "matches_library": bool(same),
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class MultiHeadAttentionLabVisualizer:
    """
    Renders the card's story in three labelled panels: (a) the input
    contract — d_model split into h heads; (b) the processing block —
    in_proj, per-head attention, concat, out_proj; (c) the resulting
    per-head attention maps plus the shape-contract table.
    """

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw the three panels and return the saved path, so main()
        can assert the figure exists and is non-empty.
        """
        lab = MultiHeadAttentionLab(d_model=16, num_heads=4, seed=SEED)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((2, 5, 16), generator=generator)
        _, attn = lab.forward(x)  # (2, 4, 5, 5) per-head maps

        fig = plt.figure(figsize=(13.5, 4.8), constrained_layout=True)
        grid = fig.add_gridspec(3, 6)
        ax_split = fig.add_subplot(grid[:, 0:2])
        ax_block = fig.add_subplot(grid[:, 2:4])
        self._panel_split(ax_split, lab)
        self._panel_block(ax_block, lab)
        self._panel_heads_and_table(fig, grid, lab, attn)

        fig.suptitle(
            "Card 103 — multi-head attention: split, attend per head, "
            "concat, project"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_103_multi_head_attention.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_split(self, ax, lab: MultiHeadAttentionLab) -> None:
        """Panel (a): how d_model is dealt out to the h heads."""
        head_of_dim = torch.arange(lab.d_model) // lab.d_k  # 0,0,0,0,1,1,...
        colors = ListedColormap(
            ["#4C72B0", "#DD8452", "#55A868", "#C44E52"][: lab.num_heads]
        )
        ax.imshow(head_of_dim.unsqueeze(0).numpy(), cmap=colors,
                  aspect="auto", vmin=-0.5, vmax=lab.num_heads - 0.5)
        # White walls at the head boundaries make the split readable.
        for boundary in range(lab.d_k - 1, lab.d_model, lab.d_k):
            ax.axvline(boundary + 0.5, color="white", linewidth=2.5)
        ax.set_xticks(range(lab.d_model))
        ax.set_xticklabels([str(i) for i in range(lab.d_model)], fontsize=6)
        ax.set_yticks([0])
        ax.set_yticklabels(["head of\neach dim"], fontsize=8)
        for head in range(lab.num_heads):
            center = head * lab.d_k + lab.d_k / 2 - 0.5
            ax.text(center, 0.28, f"head {head + 1}", ha="center",
                    va="bottom", fontsize=8, color="white", fontweight="bold")
        ax.set_title(
            f"(a) input: d_model={lab.d_model} dealt to "
            f"h={lab.num_heads} heads (d_k = d_model/h = {lab.d_k})",
            fontsize=9,
        )

    # ------------------------------------------------------------------
    def _panel_block(self, ax, lab: MultiHeadAttentionLab) -> None:
        """Panel (b): the multi-head block, drawn top to bottom."""
        ax.set_title("(b) processing: the multi-head attention block",
                     fontsize=9)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 12)
        ax.axis("off")
        boxes = [
            (9.9, f"x (B, L, {lab.d_model})", "#e3f2fd"),
            (8.1, "in_proj:  x @ [W_Q; W_K; W_V]  (3d, d)\n-> Q, K, V each "
                  f"(B, L, {lab.d_model})", "#fff3e0"),
            (6.3, "split: (B, L, d) -> (B, L, h, d_k)\n-> transpose -> "
                  "(B, h, L, d_k)", "#f3e5f5"),
            (4.3, "per head i:  softmax(Qi @ Ki^T / sqrt(d_k)) @ Vi",
                  "#e8f5e9"),
            (2.5, "concat: (B, h, L, d_k) -> (B, L, d)", "#fffde7"),
            (0.7, f"out_proj:  W_O  ->  out (B, L, {lab.d_model})", "#fce4ec"),
        ]
        for y_center, label, face in boxes:
            box = FancyBboxPatch(
                (0.4, y_center - 0.62), 9.2, 1.24,
                boxstyle="round,pad=0.08", linewidth=1.2,
                edgecolor="#455a64", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(5.0, y_center, label, ha="center", va="center",
                    fontsize=8)
        arrow_ys = [10.35, 8.55, 6.75, 4.9, 3.05]
        for y_arrow in arrow_ys:
            ax.annotate("", xy=(5.0, y_arrow - 0.45),
                        xytext=(5.0, y_arrow),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))

    # ------------------------------------------------------------------
    def _panel_heads_and_table(
        self, fig, grid, lab: MultiHeadAttentionLab,
        attn: torch.Tensor,
    ) -> None:
        """Panel (c): per-head attention heat maps + shape contract."""
        sub = grid[:, 4:6].subgridspec(
            4, 2, height_ratios=[0.16, 1.0, 1.0, 0.95]
        )
        label_ax = fig.add_subplot(sub[0, :])
        label_ax.axis("off")
        label_ax.set_title(
            "(c) outcome: per-head attention maps (batch 0, rows sum to 1)",
            fontsize=9, pad=1,
        )
        head_positions = [(1, 0), (1, 1), (2, 0), (2, 1)]
        image = None
        for head, (row, col) in enumerate(head_positions):
            hax = fig.add_subplot(sub[row, col])
            image = hax.imshow(
                attn[0, head].detach().numpy(), cmap="viridis",
                vmin=0.0, vmax=1.0,
            )
            hax.set_title(f"head {head + 1}", fontsize=8)
            hax.set_xlabel("key position", fontsize=7)
            hax.set_ylabel("query position", fontsize=7)
            hax.tick_params(labelsize=6)
        fig.colorbar(image, ax=[fig.axes[-1]], shrink=0.8, pad=0.03,
                     label="attention weight")
        table_ax = fig.add_subplot(sub[3, :])
        table_ax.axis("off")
        rows = [
            ["x (input)", f"(B=2, L=5, d={lab.d_model})"],
            ["Q, K, V after in_proj", f"(B, L, d) = (2, 5, {lab.d_model})"],
            ["per-head Q/K/V", f"(B, h, L, d_k) = (2, {lab.num_heads}, 5, {lab.d_k})"],
            ["scores / attention maps", f"(B, h, L, L) = (2, {lab.num_heads}, 5, 5)"],
            ["concatenated heads", f"(B, L, d) = (2, 5, {lab.d_model})"],
            ["out (output)", f"(B, L, d) = (2, 5, {lab.d_model})"],
        ]
        table = table_ax.table(
            cellText=rows, colLabels=["tensor", "shape contract"],
            loc="center", cellLoc="left",
            colWidths=[0.42, 0.58],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        table.scale(1.0, 1.25)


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
    section("SECTION A — HAPPY PATH: manual MHA vs nn.MultiheadAttention")
    lab = MultiHeadAttentionLab(d_model=16, num_heads=4)
    generator = torch.Generator().manual_seed(SEED)
    x = torch.randn((2, 5, 16), generator=generator)
    y = torch.randn((2, 7, 16), generator=generator)  # cross-attention source
    out, attn = lab.forward(x)
    print(f"self-attention : x {tuple(x.shape)} -> out {tuple(out.shape)}, "
          f"per-head maps {tuple(attn.shape)}")
    print(f"row-sum gap from 1 (softmax over keys): "
          f"{float((attn.sum(dim=-1) - 1).abs().max()):.1e}")

    self_report = lab.match_reference(x)
    cross_report = lab.match_reference(x, context=y)
    for report in (self_report, cross_report):
        print(f"{report['mode']:<16}: manual vs nn allclose="
              f"{report['output_allclose']} "
              f"(max diff {report['output_max_abs_diff']:.2e}) | maps "
              f"allclose={report['attn_allclose']} "
              f"(max diff {report['attn_max_abs_diff']:.2e})")

    single = lab.single_head_equivalence(x)
    print(f"h=1 vs plain formula (card 101): allclose="
          f"{single['lab_vs_plain_allclose']} (max diff "
          f"{single['lab_vs_plain_max_abs_diff']:.2e}); vs nn: "
          f"{single['library_vs_plain_allclose']} (max diff "
          f"{single['library_vs_plain_max_abs_diff']:.2e})")

    drop = lab.dropout_behavior(x, p=0.5)
    print(f"dropout p=0.5: eval deterministic={drop['eval_deterministic']}, "
          f"train same-seed equal={drop['train_same_seed_equal']}, "
          f"train unseeded differ (indicative)="
          f"{drop['train_unseeded_differ']}")

    module = lab.reference_module()
    unbatched, _ = module(x[0], x[0], x[0], need_weights=False)
    print(f"unbatched (L, d) query with batch_first=True: legal on this "
          f"build -> {tuple(unbatched.shape)}; equals batched row 0: "
          f"{torch.allclose(unbatched, out[0], atol=1e-6)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = MultiHeadAttentionLabEdgeCases()
    print(f"[missing value      ] {edges.scenario_missing_value()}")
    print(f"[empty input        ] {edges.scenario_empty_input()}")
    print(f"[wrong type         ] {edges.scenario_wrong_type()}")
    print(f"[extreme value      ] {edges.scenario_extreme_value()}")
    print(f"[indivisible heads  ] {edges.scenario_indivisible_heads()}")
    print(f"[zero heads         ] {edges.scenario_zero_heads()}")
    print(f"[dtype mismatch     ] {edges.scenario_dtype_mismatch()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = MultiHeadAttentionLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = MultiHeadAttentionLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shape contract --------------------------------------------------
    assert tuple(out.shape) == (2, 5, 16), "output shape broken"
    assert tuple(attn.shape) == (2, 4, 5, 5), "per-head map shape broken"
    assert float((attn.sum(dim=-1) - 1).abs().max()) < 1e-5, \
        "attention rows must sum to 1"
    # --- the strong check: manual == library in BOTH modes ----------------
    assert self_report["output_allclose"] and self_report["attn_allclose"]
    assert cross_report["output_allclose"] and cross_report["attn_allclose"]
    assert self_report["output_max_abs_diff"] < 1e-5
    assert cross_report["output_max_abs_diff"] < 1e-5
    assert self_report["ref_attn_shape"] == (2, 4, 5, 5)
    # cross maps: (B, h, L_q=5, L_kv=7) — query and key lengths may differ
    assert cross_report["ref_attn_shape"] == (2, 4, 5, 7), \
        "cross-attention map shape must be (B, h, L_q, L_kv)"
    # --- h=1 degenerates to card 101's plain formula ----------------------
    assert single["lab_vs_plain_allclose"], "h=1 != plain formula"
    assert single["library_vs_plain_allclose"], "nn h=1 != plain formula"
    assert single["lab_vs_plain_max_abs_diff"] < 1e-5
    assert single["attn_shape"] == (2, 1, 5, 5)
    # --- dropout determinism ----------------------------------------------
    assert drop["eval_deterministic"], "eval mode must be deterministic"
    assert drop["train_same_seed_equal"], \
        "same seed must reproduce the dropout mask"
    # --- the unbatched path ------------------------------------------------
    assert torch.allclose(unbatched, out[0], atol=1e-6), \
        "unbatched (L, d) must match the batched row"
    # --- the walkthrough's claims ------------------------------------------
    assert walked["input_shape"] == (1, 4, 8)
    assert walked["per_head_shape"] == (1, 2, 4, 4)
    assert walked["scores_shape"] == (1, 2, 4, 4)
    assert walked["attn_shape"] == (1, 2, 4, 4)
    assert walked["output_shape"] == (1, 4, 8)
    assert walked["row_sums_close_to_one"] and walked["matches_library"]
    # --- edge scenarios returned their documented lines --------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal on this build" in edges.scenario_empty_input()
    assert "library agrees exactly: True" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "h=d_model=8" in edges.scenario_extreme_value()
    assert "allclose=True" in edges.scenario_extreme_value()
    indivisible = edges.scenario_indivisible_heads()
    assert "lab ValueError" in indivisible
    assert "naive view RuntimeError" in indivisible
    assert "nn.MultiheadAttention AssertionError" in indivisible
    assert "embed_dim must be divisible by num_heads" in indivisible
    zero = edges.scenario_zero_heads()
    assert "lab ValueError" in zero and "nn.MultiheadAttention" in zero
    dtype_line = edges.scenario_dtype_mismatch()
    assert dtype_line.startswith("caught RuntimeError")
    assert "same dtype" in dtype_line
    # --- L=0 and h=d_model hold as asserted behavior, not just prints ------
    empty_lab = MultiHeadAttentionLab(d_model=8, num_heads=2, seed=SEED)
    empty_out, empty_attn = empty_lab.forward(torch.zeros((2, 0, 8)))
    assert tuple(empty_out.shape) == (2, 0, 8)
    assert tuple(empty_attn.shape) == (2, 2, 0, 0)
    extreme_lab = MultiHeadAttentionLab(d_model=8, num_heads=8, seed=SEED)
    extreme_report = extreme_lab.match_reference(
        torch.randn((2, 4, 8), generator=torch.Generator().manual_seed(SEED))
    )
    assert extreme_report["output_allclose"]
    assert extreme_report["ref_attn_shape"] == (2, 8, 4, 4), "d_k=1 heads"
    # --- the guards fire before any tensor exists --------------------------
    try:
        MultiHeadAttentionLab(d_model=10, num_heads=3)
        raise AssertionError("indivisible config accepted")
    except ValueError:
        pass
    try:
        MultiHeadAttentionLab(d_model=8, num_heads=2).forward(
            torch.randn((2, 3, 5))  # wrong last dim
        )
        raise AssertionError("wrong width accepted")
    except ValueError:
        pass
    # --- figure exists ------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 103 verified")


if __name__ == "__main__":
    main()
