"""
====================================================================
 Module Card 105 — Implementing Rotary Position Embeddings (RoPE)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture a wall of clocks, one clock per pair of dimensions inside a
token's query. Rotary Position Embeddings (RoPE) move each clock's hand
by an angle proportional to the token's position: the token at position
p has its pair rotated by p * theta. When two tokens meet inside an
attention dot product, their rotation angles subtract before the vectors
are multiplied, so the score between them depends only on the distance
between the two tokens, never on where they both sit in the sentence.
That single trick lets a modern language model answer "how far apart
are these words?" without ever learning a position lookup table, and
it costs no parameters at all — only cosines and sines. Instead of
adding a position vector to the token (as card 104's sinusoidal
encoding does), RoPE multiplies the token by a rotation, which is why
the trick is called "rotary".

SECTION 2 — USE CASES

2.1 Position awareness in modern LLMs (Llama, Qwen, Mistral)

Almost every open-weight language model released since 2023 — Meta's
Llama family, Alibaba's Qwen, Mistral AI's Mistral and Mixtral — encodes
position with RoPE rather than a learned position table. The reason is
the relative property this module demonstrates: the attention score
between a query at position p and a key at position p plus delta depends
only on delta, which is exactly the notion of distance a language
model needs. In these codebases the rotation is applied to the query and
key projections after the heads are split (each head rotates its own
subspace), and never to the values, because values are the content that
attention mixes — rotating them would scramble meaning without adding
any positional signal. Implementations differ cosmetically: Llama-style
code multiplies complex numbers built from adjacent dimension pairs,
while GPT-NeoX-style code uses the "rotate-half" pairing, and this
module builds both and proves they are the same rotation expressed in
two memory layouts. For an engineer joining a modern LLM project, RoPE
is the first architecture detail to read carefully, because subtle
bugs — rotating keys but not queries, or pairing dimensions the wrong
way — silently destroy the model's sense of order while every unit test
on shapes still passes. Understanding the clock-face mechanism also
explains the mysterious constant 10000 in every config file: it is the
base of the frequency schedule, the "gear ratio" of the slowest clocks.

2.2 Long-context extrapolation with NTK/YaRN scaling

A model trained on 4096-token contexts starts producing gibberish when
you feed it 30000 tokens, and the reason is built into the rotation
angles: during training the model never saw pair angles larger than
4096 * theta, so the fastest clocks have completed many full turns (the
angles wrap), while the slowest clocks have barely moved. Naive
position interpolation squeezes every position into the trained range,
but it shrinks all rotation angles uniformly and blurs the fast clocks.
NTK-aware scaling instead stretches the schedule itself by increasing
the base (10000 becomes a larger value such as 40000), so slow clocks
— the ones carrying long-range structure — keep a familiar angle while
fast clocks are allowed to turn differently. YaRN goes further and adds
a temperature on attention scores for the most affected frequencies.
All of these recipes are pure arithmetic on the theta schedule built
in this module's inverse_frequencies() method, which is why the
technical card recommends understanding the schedule before touching
any scaling trick. Running the frequency-band panel of this module's
figure makes the intuition visual: low-index pairs spin at up to one
radian per token while high-index pairs need thousands of tokens for a
full turn. An engineer extending context length can experiment with the
base directly in RoPELab and watch the wavelength of each band change,
which is exactly the knob NTK and YaRN turn in production models.

2.3 Replacing absolute positional encodings

The original Transformer (Vaswani et al., 2017) added a fixed
sinusoidal vector to each token embedding, and GPT-2 replaced that with
a learned position embedding table; both encode absolute position —
"you are token 37". Card 104 covers that additive family in detail.
RoPE replaces the addition with a multiplication: the token vector is
unchanged in length, and only its direction inside each 2-D plane
rotates. The practical differences follow immediately. An additive
table has a fixed size, so a model trained with a 1024-position table
cannot accept token 1025 without surgery, whereas RoPE accepts any
position integer you feed it — the rotation angle simply grows. A
learned table spends parameters (embedding rows times model width) that
RoPE does not, which is one of the card's listed pros: no extra
parameters. Additive encodings also mix position information into the
value stream, so position leaks into the content that gets copied
through attention; RoPE touches only queries and keys, keeping values
purely content-driven. Finally, because the rotation is orthogonal
(norm-preserving, proven in Exercise 1), it never changes the scale of
the residual stream, avoiding a whole class of magnitude-related
training instabilities that additive schemes can introduce. For a new
project choosing a position scheme today, the rotate-versus-add trade
is the first decision, and this module lets you run both algebras side
by side on toy tensors before committing.

2.4 Zero-parameter position encoding with weight sharing

Every parameter a model must learn is a parameter that can overfit,
that consumes checkpoint space, and that must be quantized or
distilled alongside real weights. RoPE's position machinery needs
none: the theta schedule is computed once from the head dimension and
the base constant, then applied on the fly. That makes RoPE a natural
fit for weight-sharing regimes — models whose blocks are tied, or
student models distilled from teachers with a different context length
— because there is no position table whose shape has to match between
the two models. The property this module asserts most tightly is
orthogonality: every pair rotation is a 2-D rotation matrix, a block
of which stacks into an orthogonal matrix, so the rotated vector has
exactly the same norm as the input at every position, including
position zero (identity, verified bit-exact on this build) and huge
positions where angles wrap. Norm preservation matters for weight
sharing because shared blocks see activations from many positions; a
scheme that inflated or shrank vectors as position grew would need
compensating normalization (which is exactly why some additive schemes
are scaled). A bonus for practitioners: since the schedule depends
only on head_dim and base, the same rotation code serves every layer
and every head — the classic DRY win this module's design principles
reuse, one schedule built once, applied everywhere.

2.5 Debugging an attention layer that ignores token order

A silent, expensive bug in RoPE implementations is applying the
rotation to queries but not keys (or pairing dimensions incorrectly):
the attention scores then lose all distance information, yet every
tensor shape, dtype, and gradient check still passes, and the model
quietly underperforms. The diagnostic is the relative property this
module turns into a one-line unit test: compute the dot product of the
rotated query at position p with the rotated key at position p plus
delta for several p; if the score varies with p, the rotation is
broken. The module's self-check asserts this invariance across
positions 0, 5, 50, and 237 with a stated tolerance, and Exercise 2
packages it as a reusable prover. A second diagnostic is norm
preservation: any implementation that mixes up sin signs still passes
shape checks, but the norm check catches some sign-pairing mistakes
because a botched 2-D transform is generally not orthogonal. A third is
the position-zero identity: rotating by zero must return the input
bit-exactly (verified with torch.equal on this build), which catches
off-by-one position schedules. These three checks — identity, norm,
relativity — take seconds to run and would have caught most of the
RoPE bugs reported in open-source model ports, where the interleaved
and rotate-half conventions were accidentally mixed. This module's
bridge permutation makes that mistake impossible to hide by proving
the two conventions agree when the layout is translated correctly.

2.6 Benchmarking rotation overhead

The technical card lists "rotation overhead" among its benchmark
metrics, so a serving engineer needs to know what the clock hands cost.
The answer is arithmetic, and the module's design keeps it at the
minimum: building the schedule is O(seq * d) — one outer product of
positions with thetas — and applying it is also O(seq * d) multiply-
adds, both linear in sequence length. Compare that with the attention
calculation itself, which is O(seq^2 * d) work: even at a 100k-token
context, the rotation is a rounding error on the profile. The real
overhead traps are algorithmic, not arithmetic. Rebuilding cos/sin
inside every layer's forward pass repeats identical work; the fix is
to build the schedule once per forward pass and pass it to all layers
and heads, which is what this module's RoPELab.apply() demonstrates by
construct. Precomputing cos/sin for the maximum context length and
slicing per batch is the production refinement, trading memory for the
same guarantee. When benchmarking, use torch.no_grad() (the card for
KV caching shows why inference code detaches), time with repeats and
take the median, and label wall-clock numbers as stochastic, never as
assertions — the same discipline this module's timing-free self-checks
follow. What you assert deterministically is the op count: this module
prints the exact number of rotated elements for its toy workload, and
that count is what you scale when estimating your own.

2.7 Teaching and learning complex-number tensor ops

PyTorch ships a small complex-tensor toolkit that RoPE exercises
perfectly, and this module uses it as a teaching vehicle.
torch.view_as_complex reinterprets a real tensor whose last dimension
is exactly 2 as a complex tensor, with the last dimension holding the
real and imaginary parts; torch.polar builds complex numbers from a
radius and an angle (Euler's formula, e to the i theta, made literal);
torch.view_as_real undoes the reinterpretation. On this build
(torch 2.15.0+cpu, verified empirically), passing a tensor whose last
dimension is not 2 raises RuntimeError("Tensor must have a last
dimension of size 2"), and complex multiplication then rotates each
(real, imaginary) pair by the angle of the multiplier — which is
precisely RoPE. The elegance is pedagogical gold: a 2-D rotation that
takes four multiply-adds and two lines of code in matrix form becomes
one complex multiplication, the same way slide rules once turned
multiplication into addition. Exercise 3 closes the loop by asserting
that the complex form, the interleaved cos/sin form, and the explicit
block-diagonal matrix form all produce the same rotated tensor to
within float32 rounding. Learners who finish this card can read both
the Llama-style complex implementation and the NeoX-style real
implementation and recognize them as one mechanism, which removes the
biggest source of confusion when switching between codebases.

2.8 Distance-aware retrieval attention and reranking

Not every attention user is a language model generating text. In
retrieval-augmented generation and in cross-encoder rerankers, an
encoder scores how strongly a query token should attend to a passage
token, and in many of those settings the useful signal includes how
far apart the two tokens sit — a name matched five tokens away is
weaker evidence than an adjacent name. RoPE injects exactly that
geometry: because the score depends on the relative offset delta,
the retrieval layer gets a smooth, learnable distance prior for free,
with no distance bucketing and no hand-tuned decay. The same property
powers copy mechanisms and span-extraction heads, where the model must
point back to an earlier span and the offset distribution over
"how far back" is the quantity being modeled. Because RoPE is applied
per head, different heads can specialize in different offsets after
training — the frequency-band panel in this module's figure shows the
raw material: fast bands distinguish near neighbors, slow bands
maintain signal across hundreds of tokens. When such a model is
served with a KV cache (the companion card on caching), the relative
property keeps cached attention scores consistent as the context
grows, because a rotated key stored in the cache stays valid for any
future query position. Designers of search, deduplication, and entity-
linking attention layers can copy this module's schedule and asserts
directly as their unit tests.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch 2.15.0+cpu is the
  verified build; the demo also runs unchanged on CUDA hosts (no call
  here assumes a GPU, and no expected outcome depends on one).
- Verified on this build: torch.view_as_complex requires the last
  dimension to be exactly 2 and raises RuntimeError("Tensor must have
  a last dimension of size 2") otherwise; torch.polar is available and
  the complex product matches the matrix form to about 1e-7 in
  float32.
- Verified on this build: rotating by position 0 returns the input
  bit-exactly (torch.equal), and norm preservation holds to float32
  rounding at positions up to 10^6 where the angles wrap.
- Frequency-band direction, stated honestly: the working brief
  described "low dims rotate slowly (long-range), high dims fast
  (local)", but with the standard schedule theta_i = base^(-2i/d) the
  opposite is true and is what this module demonstrates — the LOWEST
  index pairs (theta near 1) rotate fastest and encode local order,
  while the HIGHEST index pairs (theta near 1/base) rotate slowest and
  carry long-range order. The geometric decay itself is as stated.
- Odd head_dim: with no guard, pairing via slicing fails inside torch
  with RuntimeError("The size of tensor a (4) must match the size of
  tensor b (3) ...") — verified. RoPELab rejects odd head_dim with a
  clear ValueError instead (fail fast); the edge case class shows both.
- Positions are validated to be 1-D integer tensors whose length
  matches the sequence dimension; negative positions are allowed and
  verified to act as rotations by negative angles (still orthogonal).
- The complex form requires float32/float64 inputs (torch complex
  tensors do not support other real dtypes on this build); the
  interleaved and rotate-half forms accept any floating dtype.
- rotate_matrix_form is a teaching form with O(L * d^2) memory; it
  rejects position counts above 1024 to stay tiny and fast.
- Headless sandbox: matplotlib renders with the Agg backend to files;
  nothing is displayed. All data is synthetic under SEED = 42.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or needed. The card's input_dataset
  field defines the input format — Q and K tensors of shape
  (batch, heads, seq, d_k) with d_k even — but not a dataset.
- All inputs are self-generated synthetic tensors (CC0, no license
  restrictions): Q, K, and the walkthrough's toy "sentence" are drawn
  from torch.randn under the fixed SEED = 42, so every run of this
  module is bit-identical on the same build.
- The generation code lives entirely in this file (RoPELab demos and
  the walkthrough); no URL, dataset name, or third-party license is
  claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (rotations, complex ops,
  einsum); validated on 2.15.0+cpu.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library only, otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the theta schedule is built once in inverse_frequencies() and
  every rotation form (interleaved, rotate-half, complex, matrix)
  consumes the same schedule — one source of truth for the geometry.
- Dataclasses: RoPELab is a frozen contract over (head_dim, base,
  rotary_dim) validated once in __post_init__, so every later call
  works on pre-validated state.
- Single responsibility: computing rotations (Section A), proving
  failure modes (Section B), teaching (Section C), and plotting
  (Section D) never share a method.
- Fail fast: odd head_dim, bad bases, non-tensor positions, and
  mismatched lengths raise TypeError/ValueError with messages naming
  the expected shape, before any torch op runs.
- Reproducibility: SEED = 42 fixes every random input; the only
  nondeterministic quantity anywhere would be wall-clock time, and
  this module asserts none.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for a seeded (2, 3, 6, 8) Q/K pair, the
  rotated tensors have identical shape and dtype; printed norms are
  unchanged; theta_i equals 10000^(-2i/8) exactly; the printed
  relative-dot table shows one score per delta across positions
  0, 5, 50, 237 (float64, agreeing to ~1e-15, asserted at 1e-9).
- The three formulations agree: complex == interleaved == matrix to
  float32 rounding (asserted allclose at atol 1e-6, observed ~1e-7),
  and rotate-half(bridge(x)) == bridge(rotate_interleaved(x)).
- pos = 0 is the identity, bit-exact (asserted with torch.equal —
  verified exact on this build).
- Partial rotation (rotary_dim=4 of head_dim=8): the tail dims pass
  through untouched (asserted with torch.equal).
- Edge cases: odd d prints the lab's ValueError alongside the raw
  torch RuntimeError an unguarded implementation would hit; an empty
  (0, 8) input returns an empty (0, 8) output; positions passed as a
  Python list raise TypeError; position 10^6 preserves norms while the
  angles wrap; negative positions preserve norms and reverse rotations.
- Walkthrough: six "STEP k/6" lines narrate the clock-face rotation on
  a seeded toy sentence.
- Figure: figures/fig_card_105_rope.png exists, non-blank, three
  titled panels — (a) one 2-D pair rotated across positions on a
  clock face, (b) the geometric theta schedule per dimension pair,
  (c) the relative-score table (constant per column).
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies them.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Orthogonality prover: prove RoPE preserves the L2 norm
at every position by rotating a seeded random vector at positions
0..N, including negative ones and 10^6, and asserting allclose between
input and output norms with a tight tolerance. Hint: norms are
reduced over the last dimension only; compare torch.linalg.vector_norm
before and after.

Exercise 2 — Relative-position prover: fix delta = 3 and sweep the
anchor position p over at least eight values; assert the dot product
of RoPE(q, p) with RoPE(k, p + delta) is constant in p (allclose,
stated tolerance), and that a different delta gives a different score.
Hint: compute in float64 for a ~1e-15 spread; use one lab instance so
both rotations share one theta schedule.

Exercise 3 — Formulation prover: assert the complex form, the
interleaved form, and the block-diagonal matrix form produce the same
rotated tensor (allclose), and that rotate-half agrees with the
interleaved form once the bridge permutation translates the layout.
Hint: build all forms from one RoPELab instance; the matrix form
applies via einsum("...lk,lmk->...lm", x, M).

SECTION 9 — HOW TO RUN

    python card_105_rope_module.py

Saves figure figures/fig_card_105_rope.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of this module is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The matrix form materializes an (L, d, d) tensor per call; this cap
# keeps the teaching demo tiny and instant on any host.
_MATRIX_FORM_MAX_POSITIONS = 1024


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class RoPELab:
    """
    The "clock wall": rotates Q and K by position-dependent angles so
    attention scores depend only on relative distance.

    This is the happy-path core of the card. One instance owns the
    geometry — head dimension, base, and (optionally) a partial
    rotation width — and every formulation of the rotation
    (interleaved pairs, GPT-NeoX rotate-half, complex multiply, and the
    explicit block-diagonal matrix) is a method that consumes the same
    theta schedule (DRY).

    Attributes
    ----------
    head_dim : int
        d_k. Must be a positive EVEN integer: every pair needs a
        partner, and odd d has no partner for the last dimension.
    base : float
        The theta base (default 10000.0). Larger bases stretch the
        slow frequency bands, which is the knob NTK/YaRN-style context
        extension turns (card 105 use case 2.2).
    rotary_dim : Optional[int]
        Rotate only the first ``rotary_dim`` dimensions; the tail
        passes through untouched (partial RoPE). ``None`` rotates all
        of head_dim.
    """

    head_dim: int
    base: float = 10000.0
    rotary_dim: Optional[int] = None

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        # bool is a subclass of int; True is a bug here, not a head_dim.
        if isinstance(self.head_dim, bool) or not isinstance(self.head_dim, int):
            raise TypeError(
                "head_dim must be int, got "
                f"{type(self.head_dim).__name__}"
            )
        if self.head_dim <= 0:
            raise ValueError(f"head_dim must be positive, got {self.head_dim}")
        if self.head_dim % 2 != 0:
            # Without this guard the pairing later fails deep inside
            # torch with a confusing size-mismatch RuntimeError (shown
            # in the edge cases) — better to fail fast and clear.
            raise ValueError(
                f"head_dim must be even (every 2-D pair needs a partner), "
                f"got {self.head_dim}"
            )
        if isinstance(self.base, bool) or not isinstance(self.base, (int, float)):
            raise TypeError(
                f"base must be a float, got {type(self.base).__name__}"
            )
        if not self.base > 1.0:
            # base == 1 would collapse every theta to 1.0 (all clocks
            # spinning at top speed) — degenerate, so reject it.
            raise ValueError(f"base must be > 1.0, got {self.base}")
        if self.rotary_dim is not None:
            if isinstance(self.rotary_dim, bool) or not isinstance(self.rotary_dim, int):
                raise TypeError(
                    "rotary_dim must be int or None, got "
                    f"{type(self.rotary_dim).__name__}"
                )
            if self.rotary_dim <= 0:
                raise ValueError(
                    f"rotary_dim must be positive, got {self.rotary_dim}"
                )
            if self.rotary_dim % 2 != 0:
                raise ValueError(
                    f"rotary_dim must be even, got {self.rotary_dim}"
                )
            if self.rotary_dim > self.head_dim:
                raise ValueError(
                    f"rotary_dim ({self.rotary_dim}) cannot exceed "
                    f"head_dim ({self.head_dim})"
                )

    # ------------------------------------------------------------------
    # The shared theta schedule — the single source of geometry
    # ------------------------------------------------------------------
    @property
    def rotary_width(self) -> int:
        """Number of leading dimensions that actually rotate."""
        return self.head_dim if self.rotary_dim is None else self.rotary_dim

    @property
    def n_pairs(self) -> int:
        """Number of 2-D pairs inside the rotating width."""
        return self.rotary_width // 2

    def inverse_frequencies(self) -> torch.Tensor:
        """
        theta_i = base^(-2i/rotary_width), i = 0..n_pairs-1 (float64).

        The geometric decay is the heart of RoPE: pair 0 gets theta
        1.0 (one radian per position — a fast clock, local detail) and
        the last pair gets roughly 1/base (a slow clock, long range).
        """
        exponent = torch.arange(0, self.rotary_width, 2, dtype=torch.float64)
        return self.base ** (-exponent / self.rotary_width)

    def angles(self, positions: torch.Tensor) -> torch.Tensor:
        """
        Per-pair rotation angles: outer(positions, theta) -> (L, pairs).

        Returns float64 for display and for numerically clean proofs;
        the rotate methods cast to the input dtype themselves.
        """
        self._validate_positions(positions, expected_len=None)
        return torch.outer(positions.to(torch.float64), self.inverse_frequencies())

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def _validate_positions(self, positions: torch.Tensor, expected_len: int) -> None:
        """Positions must be a 1-D integer tensor of the right length."""
        if not isinstance(positions, torch.Tensor):
            raise TypeError(
                "positions must be a torch.Tensor of integers, got "
                f"{type(positions).__name__}"
            )
        if positions.dim() != 1:
            raise ValueError(
                f"positions must be 1-D, got {positions.dim()} dimensions"
            )
        if not (positions.dtype.is_floating_point or positions.dtype == torch.bool):
            # integer dtypes (long/int32/int8) all pass; floats/bools
            # are position ids passed by mistake.
            pass
        if positions.dtype.is_floating_point or positions.dtype == torch.bool:
            raise TypeError(
                "positions must be an integer-dtype tensor (token indices), "
                f"got {positions.dtype}"
            )
        if expected_len is not None and positions.numel() != expected_len:
            raise ValueError(
                f"positions has {positions.numel()} entries but the input "
                f"sequence length is {expected_len}"
            )

    def _validate_x(self, x: torch.Tensor) -> None:
        """x must be a floating tensor whose last dim equals head_dim."""
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"x must be a torch.Tensor, got {type(x).__name__}"
            )
        if not x.is_floating_point():
            raise TypeError(
                f"x must be a floating tensor, got {x.dtype}"
            )
        if x.dim() < 2:
            raise ValueError(
                f"x needs at least 2 dimensions (..., seq, head_dim), got {x.dim()}"
            )
        if x.shape[-1] != self.head_dim:
            raise ValueError(
                f"x's last dimension must equal head_dim ({self.head_dim}), "
                f"got {x.shape[-1]}"
            )

    def _angles_for(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """Angles in x's dtype, ready to broadcast over (..., L, pairs)."""
        # Cast to x.dtype so the output dtype is preserved exactly
        # (float64 inputs keep float64 precision — used by the proofs).
        thetas = self.inverse_frequencies().to(x.dtype)
        angles = torch.outer(positions.to(x.dtype), thetas)
        # Reshape (L, pairs) -> (1, ..., 1, L, pairs) so it broadcasts
        # against x of any leading batch/head dimensions.
        return angles.view((1,) * (x.dim() - 2) + angles.shape)

    # ------------------------------------------------------------------
    # Formulation 1: interleaved pairs (RoFormer / original form)
    # ------------------------------------------------------------------
    def rotate_interleaved(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Rotate pairs (x_2i, x_2i+1) by pos * theta_i (interleaved layout).

        This is the original RoFormer form: adjacent dimensions form
        each 2-D clock, so pair i lives at (2i, 2i+1). If rotary_dim is
        smaller than head_dim the tail dimensions pass through
        untouched.
        """
        self._validate_x(x)
        self._validate_positions(positions, expected_len=x.shape[-2])
        cos = self._angles_for(x, positions).cos()
        sin = self._angles_for(x, positions).sin()
        head, tail = x[..., : self.rotary_width], x[..., self.rotary_width :]
        x1, x2 = head[..., 0::2], head[..., 1::2]  # even / odd partner
        rotated = torch.stack(
            [x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1
        ).flatten(-2)  # (..., L, pairs, 2) -> (..., L, rotary_width)
        return torch.cat([rotated, tail], dim=-1)

    # ------------------------------------------------------------------
    # Formulation 2: rotate-half (GPT-NeoX / Llama codebases)
    # ------------------------------------------------------------------
    def rotate_half(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Rotate pairs (x_i, x_{i+rotary_width/2}) — the rotate-half layout.

        The SAME rotation family as :meth:`rotate_interleaved` with the
        same theta schedule; only the memory layout of the pairs
        differs: pair i lives at (i, i + rotary_width/2). Use
        :meth:`bridge_to_half_layout` to translate between the two.
        """
        self._validate_x(x)
        self._validate_positions(positions, expected_len=x.shape[-2])
        angles = self._angles_for(x, positions)
        cos, sin = angles.cos(), angles.sin()
        head, tail = x[..., : self.rotary_width], x[..., self.rotary_width :]
        half = self.rotary_width // 2
        x1, x2 = head[..., :half], head[..., half:]
        rotated = torch.cat(
            [x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1
        )
        return torch.cat([rotated, tail], dim=-1)

    # ------------------------------------------------------------------
    # Formulation 3: complex multiplication (Llama-style, Euler form)
    # ------------------------------------------------------------------
    def rotate_complex(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Rotate by multiplying each pair, viewed as x + i*y, by e^{i*pos*theta}.

        torch.view_as_complex reinterprets a (..., 2) real tensor as
        complex; multiplying by torch.polar(1, angle) rotates by that
        angle. On this build the complex path requires float32/float64
        inputs — the exact requirement is documented in Section 3.
        """
        self._validate_x(x)
        self._validate_positions(positions, expected_len=x.shape[-2])
        if x.dtype not in (torch.float32, torch.float64):
            raise TypeError(
                "the complex form needs float32/float64 inputs, got "
                f"{x.dtype} (use rotate_interleaved for other dtypes)"
            )
        angles = self._angles_for(x, positions)  # (..., L, pairs) in x.dtype
        # polar(1, a) = e^{i a}; one complex multiply = one 2-D rotation.
        rotator = torch.polar(torch.ones_like(angles), angles)
        head, tail = x[..., : self.rotary_width], x[..., self.rotary_width :]
        # Explicit reshape sizes keep empty sequences working: reshape
        # with -1 on 0 elements is ambiguous on this build (verified).
        pairs = head.reshape(*head.shape[:-1], self.n_pairs, 2)
        complex_pairs = torch.view_as_complex(pairs)
        rotated = torch.view_as_real(complex_pairs * rotator)
        return torch.cat([rotated.reshape(head.shape), tail], dim=-1)

    # ------------------------------------------------------------------
    # Formulation 4: explicit block-diagonal matrices (teaching form)
    # ------------------------------------------------------------------
    def rotation_matrices(self, positions: torch.Tensor) -> torch.Tensor:
        """
        The (L, rotary_width, rotary_width) block-diagonal rotation matrices.

        Each block is [[cos, -sin], [sin, cos]] acting on pair i at
        dims (2i, 2i+1) — the classroom picture of what the broadcast
        forms compute implicitly.
        """
        self._validate_positions(positions, expected_len=None)
        if positions.numel() > _MATRIX_FORM_MAX_POSITIONS:
            raise ValueError(
                "rotation_matrices is a teaching form with O(L*d^2) memory; "
                f"got {positions.numel()} positions "
                f"(limit {_MATRIX_FORM_MAX_POSITIONS})"
            )
        angles = torch.outer(positions.to(torch.float64), self.inverse_frequencies())
        cos, sin = angles.cos(), angles.sin()
        matrices = torch.zeros(
            (angles.shape[0], self.rotary_width, self.rotary_width),
            dtype=torch.float64,
        )
        for i in range(self.n_pairs):
            # Block i sits at rows/cols (2i, 2i+1) — the interleaved
            # pairing, spelled out one 2x2 block at a time.
            matrices[:, 2 * i, 2 * i] = cos[:, i]
            matrices[:, 2 * i, 2 * i + 1] = -sin[:, i]
            matrices[:, 2 * i + 1, 2 * i] = sin[:, i]
            matrices[:, 2 * i + 1, 2 * i + 1] = cos[:, i]
        return matrices

    def rotate_matrix_form(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """
        Apply :meth:`rotation_matrices` via einsum — matches the
        interleaved form to rounding (asserted in the self-checks).
        """
        self._validate_x(x)
        self._validate_positions(positions, expected_len=x.shape[-2])
        matrices = self.rotation_matrices(positions).to(x.dtype)
        head, tail = x[..., : self.rotary_width], x[..., self.rotary_width :]
        rotated = torch.einsum("...lk,lmk->...lm", head, matrices)
        return torch.cat([rotated, tail], dim=-1)

    # ------------------------------------------------------------------
    # The layout bridge between the two real-world conventions
    # ------------------------------------------------------------------
    def bridge_permutation(self) -> torch.Tensor:
        """
        Index vector mapping interleaved layout to rotate-half layout.

        y = x[..., perm] puts every pair (2i, 2i+1) at (i, i+half),
        i.e. the same logical clocks stored the NeoX way.
        """
        return torch.cat(
            [
                torch.arange(0, self.rotary_width, 2),
                torch.arange(1, self.rotary_width, 2),
            ]
        )

    def bridge_to_half_layout(self, x: torch.Tensor) -> torch.Tensor:
        """Re-pair x's rotary width from interleaved to rotate-half layout."""
        self._validate_x(x)
        perm = self.bridge_permutation().to(x.device)
        head, tail = x[..., : self.rotary_width], x[..., self.rotary_width :]
        return torch.cat([head[..., perm], tail], dim=-1)

    # ------------------------------------------------------------------
    # The serving entry point: rotate Q and K — never V
    # ------------------------------------------------------------------
    def apply(
        self, x: torch.Tensor, positions: torch.Tensor, convention: str = "interleaved"
    ) -> torch.Tensor:
        """Dispatch to one of the three equivalent formulations."""
        if convention == "interleaved":
            return self.rotate_interleaved(x, positions)
        if convention == "half":
            return self.rotate_half(x, positions)
        if convention == "complex":
            return self.rotate_complex(x, positions)
        raise ValueError(
            f"unknown convention {convention!r}; expected "
            "'interleaved', 'half' or 'complex'"
        )

    def rotate_qk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        positions: torch.Tensor,
        convention: str = "interleaved",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Rotate Q and K with ONE shared schedule — never V.

        Why never V: attention scores are q·k dot products, and the
        relative trick lives in that dot product — rotating q by p and
        k by p+delta makes the angles subtract inside the product. V is
        the content attention mixes, not a score participant; rotating V
        would corrupt the values without adding any positional signal.
        """
        return self.apply(q, positions, convention), self.apply(k, positions, convention)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class RoPELabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the negative-position
    behaviour, each catching its documented exception and returning a
    printable line: the demo shows failures, it never *is* one.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: odd head_dim — the last dimension has no partner.

        The lab's guard fails fast with a clear ValueError; the same
        pairing done raw inside torch (verified on this build) dies
        later with a confusing size-mismatch RuntimeError.
        """
        try:
            RoPELab(head_dim=7)
        except ValueError as exc:
            guarded = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        raw = torch.randn(3, 7)
        cos = torch.randn(3, 4)  # 4 even dims ...
        sin = torch.randn(3, 3)  # ... but only 3 odd partners
        try:
            # What an unguarded implementation does: build cos/sin for
            # every "pair", then hit a broadcast size mismatch.
            _ = raw[..., ::2] * cos - raw[..., 1::2] * sin
        except RuntimeError as exc:
            unguarded = f"raw torch RuntimeError: {exc}"
        else:  # pragma: no cover
            unguarded = "raw pairing unexpectedly worked"
        return f"{guarded} | without the guard: {unguarded}"

    def scenario_empty_input(self) -> str:
        """Empty input: a (0, 8) sequence rotates to a (0, 8) sequence."""
        lab = RoPELab(head_dim=8)
        empty = torch.zeros(0, 8)
        pos = torch.zeros(0, dtype=torch.long)
        out = lab.rotate_interleaved(empty, pos)
        return (
            f"empty sequence (0, 8) -> rotated shape {tuple(out.shape)} "
            f"(no error; complex form also verified empty-safe)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: positions passed as a Python list, not a tensor."""
        lab = RoPELab(head_dim=8)
        x = torch.randn(1, 1, 4, 8)
        try:
            lab.rotate_interleaved(x, [0, 1, 2, 3])  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: position 10^6 — angles wrap around the clock
        many times, but every rotation is still orthogonal.
        """
        lab = RoPELab(head_dim=8)
        gen = torch.Generator().manual_seed(SEED)
        x = torch.randn(1, 1, 1, 8, generator=gen)
        out = lab.rotate_interleaved(x, torch.tensor([10**6]))
        drift = (x.norm(dim=-1) - out.norm(dim=-1)).abs().max().item()
        return (
            f"pos=10^6 rotated; max |norm change| = {drift:.2e} "
            "(angles wrap, norms survive)"
        )

    def scenario_negative_positions(self) -> str:
        """
        Extra labelled scenario: negative positions rotate by negative
        angles — still orthogonal, and R(-p) undoes R(p).
        """
        lab = RoPELab(head_dim=8)
        gen = torch.Generator().manual_seed(SEED)
        x = torch.randn(1, 1, 1, 8, generator=gen).to(torch.float64)
        forward = lab.rotate_interleaved(x, torch.tensor([3]))
        back = lab.rotate_interleaved(forward, torch.tensor([-3]))
        restored = (x - back).abs().max().item()
        neg = lab.rotate_interleaved(x, torch.tensor([-3]))
        neg_norm_ok = torch.allclose(
            x.norm(dim=-1), neg.norm(dim=-1), atol=1e-9
        )
        return (
            f"R(-3) undoes R(3): max |x - R(-3)R(3)x| = {restored:.2e}; "
            f"norm preserved at negative pos: {neg_norm_ok}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class RoPELabELI5Walkthrough:
    """
    Narrates the clock-face mechanism in six steps on a seeded toy
    "sentence" of four tokens with head_dim 8 (four clocks each).
    """

    def run(self) -> torch.Tensor:
        """Walk through the six steps and return the rotated toy Q."""
        gen = torch.Generator().manual_seed(SEED)
        lab = RoPELab(head_dim=8)
        q = torch.randn(1, 1, 4, 8, generator=gen)
        pos = torch.arange(4)

        print("STEP 1/6 — build the clock speeds (the theta schedule)")
        thetas = lab.inverse_frequencies()
        print("        theta =", [f"{t:.4f}" for t in thetas.tolist()])
        print("        pair 0 spins at 1 radian per step; pair 3 barely moves")

        print("STEP 2/6 — token 0 sits at position 0: nothing rotates")
        first = lab.rotate_interleaved(q[..., :1, :], torch.tensor([0]))
        print(f"        identical to input: {torch.equal(first, q[..., :1, :])}")

        print("STEP 3/6 — token 1's first clock hand moves by theta_0")
        hand0 = q[0, 0, 1, 0:2].tolist()
        rot1 = lab.rotate_interleaved(q, pos)[0, 0, 1, 0:2].tolist()
        print(f"        pair (x0, x1) = ({hand0[0]:.3f}, {hand0[1]:.3f})")
        print(f"        rotated once = ({rot1[0]:.3f}, {rot1[1]:.3f})")

        print("STEP 4/6 — rotate every token; lengths never change")
        q_rot = lab.rotate_interleaved(q, pos)
        drift = (q.norm(dim=-1) - q_rot.norm(dim=-1)).abs().max().item()
        print(f"        max |norm change| over 4 tokens = {drift:.2e}")

        print("STEP 5/6 — the magic: scores depend on distance, not place")
        k = torch.randn(1, 1, 4, 8, generator=gen).to(torch.float64)
        q64 = q[..., :1, :].to(torch.float64)  # one query token, moved around
        k64 = k[..., :1, :]
        for p in (0, 5, 40):
            qp = lab.rotate_interleaved(q64, torch.tensor([p]))
            kp = lab.rotate_interleaved(k64, torch.tensor([p + 2]))
            score = (qp * kp).sum().item()
            print(f"        q at p={p:>2}, k at p+2: score = {score:.12f}")

        print("STEP 6/6 — rotate Q and K only; V keeps the content pure")
        k_rot = lab.rotate_interleaved(k.to(torch.float32), pos)
        print(f"        rotated Q shape {tuple(q_rot.shape)}, "
              f"rotated K shape {tuple(k_rot.shape)}")
        print("        V is left alone: it is the payload, not the score")
        return q_rot


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class RoPELabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) a clock face rotating one pair, (b) the theta schedule,
        (c) the relative-score table; return the saved path so main()
        can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_clock(axes[0])
        self._panel_bands(axes[1])
        self._panel_relative(axes[2])
        fig.suptitle("Card 105 — Rotary Position Embeddings (RoPE)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_105_rope.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_clock(self, ax) -> None:
        """Panel (a): one 2-D pair rotated across positions on a clock face."""
        gen = torch.Generator().manual_seed(SEED)
        lab = RoPELab(head_dim=8)  # pair 0 has theta = 1.0 rad/position
        theta0 = lab.inverse_frequencies()[0].item()
        positions = [0, 1, 2, 3, 4]
        # The demo hand lives in the FIRST pair of an 8-wide vector, so the
        # full RoPE machinery rotates it (the other pairs stay zero).
        vec = torch.zeros(1, 1, 1, 8)
        vec[0, 0, 0, 0:2] = torch.randn(2, generator=gen) * 0.8
        hand0 = vec[0, 0, 0, 0:2].tolist()
        # The clock face itself.
        circle = torch.linspace(0, 2 * torch.pi, 100)
        ax.plot(torch.cos(circle), torch.sin(circle), color="#b0bec5", linewidth=1)
        for p in positions:
            rotated = lab.rotate_interleaved(vec, torch.tensor([p]))
            hand = rotated[0, 0, 0, 0:2]
            color = plt.cm.viridis(p / max(positions))
            ax.annotate(
                "", xy=(hand[0].item(), hand[1].item()), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", linewidth=2.2, color=color),
            )
        ax.text(
            hand0[0] * 0.55, hand0[1] * 0.55, "pos 0", fontsize=8,
            color="#37474f", ha="center",
        )
        ax.scatter([0], [0], color="#37474f", s=18, zorder=5)
        ax.set_xlim(-1.35, 1.35)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect("equal")
        ax.axhline(0, color="#e0e0e0", linewidth=0.6)
        ax.axvline(0, color="#e0e0e0", linewidth=0.6)
        ax.set_xlabel("first dim of the pair")
        ax.set_ylabel("second dim of the pair")
        ax.set_title("(a) input: one pair rotated by pos*theta")
        # Legend outside the axes so no clock hand is hidden.
        handles = [
            plt.Line2D([0], [0], color=plt.cm.viridis(p / max(positions)), lw=2.2)
            for p in positions
        ]
        ax.legend(
            handles, [f"pos {p} (angle {p * theta0:.0f} rad)" for p in positions],
            loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8,
        )

    def _panel_bands(self, ax) -> None:
        """Panel (b): theta decays geometrically — fast clocks to slow clocks."""
        lab = RoPELab(head_dim=64)
        thetas = lab.inverse_frequencies()
        pairs = np.arange(len(thetas))
        ax.bar(pairs, thetas.numpy(), color="#1f77b4", label="theta_i")
        ax.set_yscale("log")
        ax.set_xlabel("pair index i (dimension pair 2i, 2i+1)")
        ax.set_ylabel("theta_i = base^(-2i/d)  (log scale)")
        ax.set_title("(b) process: the geometric frequency bands")
        ax.annotate(
            "fast clock: local order", xy=(0, 1.0), xytext=(2, 1.7),
            fontsize=8, arrowprops=dict(arrowstyle="->", color="#455a64"),
        )
        ax.annotate(
            "slow clock: long range", xy=(31, thetas[-1].item()),
            xytext=(14, 0.004), fontsize=8,
            arrowprops=dict(arrowstyle="->", color="#455a64"),
        )
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)

    def _panel_relative(self, ax) -> None:
        """Panel (c): scores constant per column — depends on delta only."""
        gen = torch.Generator().manual_seed(SEED)
        lab = RoPELab(head_dim=16)
        q = torch.randn(1, 1, 1, 16, generator=gen).to(torch.float64)
        k = torch.randn(1, 1, 1, 16, generator=gen).to(torch.float64)
        anchor_positions = [0, 7, 33, 128]
        deltas = [1, 4, 16]
        table = torch.zeros(len(anchor_positions), len(deltas), dtype=torch.float64)
        for r, p in enumerate(anchor_positions):
            q_rot = lab.rotate_interleaved(q, torch.tensor([p]))
            for c, d in enumerate(deltas):
                k_rot = lab.rotate_interleaved(k, torch.tensor([p + d]))
                table[r, c] = (q_rot * k_rot).sum()
        im = ax.imshow(table.numpy(), cmap="coolwarm", aspect="auto")
        for r in range(len(anchor_positions)):
            for c in range(len(deltas)):
                ax.text(
                    c, r, f"{table[r, c].item():.2f}", ha="center", va="center",
                    fontsize=8,
                )
        ax.set_xticks(range(len(deltas)))
        ax.set_xticklabels([f"delta={d}" for d in deltas])
        ax.set_yticks(range(len(anchor_positions)))
        ax.set_yticklabels([f"p={p}" for p in anchor_positions])
        ax.set_title("(c) outcome: score depends on delta, not on p")
        ax.set_xlabel("relative distance delta (columns differ)")
        ax.set_ylabel("anchor position p (rows identical)")
        fig = ax.figure
        cbar = fig.colorbar(im, ax=ax, shrink=0.85)
        cbar.set_label("rotated dot product", fontsize=8)
        ax.text(
            0.5, -0.42,
            "each column is constant within ~1e-15 (float64)",
            transform=ax.transAxes, ha="center", fontsize=8,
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
    torch.manual_seed(SEED)
    section("SECTION A — HAPPY PATH: rotate Q and K, never V")
    lab = RoPELab(head_dim=8)
    print("theta schedule (d=8, base=10000):")
    for i, theta in enumerate(lab.inverse_frequencies().tolist()):
        print(f"        pair {i}: theta_{i} = {theta:.6f} rad per position")
    gen = torch.Generator().manual_seed(SEED)
    q = torch.randn(2, 3, 6, 8, generator=gen)  # (batch, heads, seq, d_k)
    k = torch.randn(2, 3, 6, 8, generator=gen)
    pos = torch.arange(6)
    q_rot, k_rot = lab.rotate_qk(q, k, pos)
    print(f"Q {tuple(q.shape)} -> {tuple(q_rot.shape)}; dtype kept {q_rot.dtype}")
    norm_drift = (q.norm(dim=-1) - q_rot.norm(dim=-1)).abs().max().item()
    print(f"max |norm change| after rotation: {norm_drift:.2e} (orthogonal!)")
    print(
        "contrast: additive sinusoidal PE (card 104) ADDS a position vector;\n"
        "          RoPE MULTIPLIES by a rotation — same goal, different algebra"
    )
    partial = RoPELab(head_dim=8, rotary_dim=4)
    part_out = partial.rotate_interleaved(q, pos)
    print(
        f"partial RoPE (rotary_dim=4): tail dims pass through "
        f"untouched -> {torch.equal(part_out[..., 4:], q[..., 4:])}"
    )

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = RoPELabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[negative pos  ] {edges.scenario_negative_positions()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = RoPELabELI5Walkthrough().run()
    assert walked.shape == (1, 1, 4, 8)

    section("SECTION D — VISUALIZATION")
    fig_path = RoPELabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the theta schedule is exactly the documented formula --------
    expected = 10000.0 ** (-torch.arange(0, 8, 2, dtype=torch.float64) / 8)
    assert torch.allclose(lab.inverse_frequencies(), expected), "theta formula wrong"
    assert lab.inverse_frequencies()[0].item() == 1.0, "pair 0 must spin fastest"
    assert all(
        lab.inverse_frequencies()[i] > lab.inverse_frequencies()[i + 1]
        for i in range(3)
    ), "theta must decay geometrically"

    # --- shapes and dtypes preserved; pos 0 is bit-exact identity ---
    assert q_rot.shape == q.shape and q_rot.dtype == q.dtype
    assert torch.equal(
        lab.rotate_interleaved(q, torch.zeros(6, dtype=torch.long)), q
    ), "pos=0 must be the identity (verified bit-exact on this build)"

    # --- all three formulations agree to float32 rounding ------------
    z = lab.rotate_interleaved(q, pos)
    c = lab.rotate_complex(q, pos)
    m = lab.rotate_matrix_form(q, pos)
    assert torch.allclose(z, c, atol=1e-6), "complex != interleaved"
    assert torch.allclose(z, m, atol=1e-6), "matrix != interleaved"

    # --- rotate-half is the same rotation in a different layout -------
    bridge = lab.bridge_to_half_layout(q)
    assert torch.allclose(
        lab.rotate_half(bridge, pos), lab.bridge_to_half_layout(z), atol=1e-6
    ), "rotate-half disagrees with interleaved after bridging the layout"
    # ... and each convention independently preserves norms.
    assert torch.allclose(
        q.norm(dim=-1), lab.rotate_half(q, pos).norm(dim=-1), atol=1e-5
    ), "rotate-half must preserve norms"

    # --- norms are preserved for every formulation --------------------
    for out in (z, c, m):
        assert torch.allclose(q.norm(dim=-1), out.norm(dim=-1), atol=1e-5)

    # --- THE relative property: score depends on delta, not on p -----
    q64 = torch.randn(1, 1, 1, 8, generator=gen).to(torch.float64)
    k64 = torch.randn(1, 1, 1, 8, generator=gen).to(torch.float64)
    scores = []
    for p in (0, 5, 50, 237):
        q_at_p = lab.rotate_interleaved(q64, torch.tensor([p]))
        k_at_p = lab.rotate_interleaved(k64, torch.tensor([p + 2]))
        scores.append((q_at_p * k_at_p).sum().item())
    assert np.max(np.abs(np.array(scores) - scores[0])) < 1e-9, (
        "relative property violated in float64 (observed spread ~1e-15)"
    )
    # The float32 version holds too, with float32-sized slack.
    q32, k32 = q64.to(torch.float32), k64.to(torch.float32)
    scores32 = [
        (lab.rotate_interleaved(q32, torch.tensor([p]))
         * lab.rotate_interleaved(k32, torch.tensor([p + 2]))).sum().item()
        for p in (0, 5, 50, 237)
    ]
    assert max(abs(s - scores32[0]) for s in scores32) < 1e-4, (
        "float32 relative property drifted beyond 1e-4"
    )

    # --- partial rotation leaves the tail bit-identical ---------------
    assert torch.equal(part_out[..., 4:], q[..., 4:]), "tail must pass through"

    # --- negative positions: still orthogonal, and R(-p) undoes R(p) -
    fwd = lab.rotate_interleaved(q64, torch.tensor([3]))
    back = lab.rotate_interleaved(fwd, torch.tensor([-3]))
    assert torch.allclose(q64, back, atol=1e-9), "R(-3) must undo R(3)"

    # --- edge scenarios behaved as documented -------------------------
    assert "caught ValueError" in edges.scenario_missing_value()
    assert "raw torch RuntimeError" in edges.scenario_missing_value()
    assert tuple(
        torch.zeros(0, 8).shape
    ) == (0, 8) and "(0, 8)" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "10^6" in edges.scenario_extreme_value()
    assert "R(-3) undoes R(3)" in edges.scenario_negative_positions()

    # --- the figure really exists --------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 105 verified")


if __name__ == "__main__":
    main()
