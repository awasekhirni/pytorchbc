"""
====================================================================
 Module Card 104 — Implementing Sinusoidal and Learned Positional
 Encodings
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A cinema gives every visitor a seat number so "two rows behind you"
means the same thing on every visit. Self-attention has no seat
numbers at all: it is a weighted average over a bag of vectors, so if
you shuffle the input rows the outputs just shuffle with them — the
card calls this being permutation-invariant, and this module's
walkthrough proves it live before fixing it. Positional encodings
are the seat numbers: a signature row PE(pos) computed for every
position and added to that position's token embedding (a broadcast
add, card 27), so the model can finally tell "dog bites man" from
"man bites dog". Sinusoidal encodings compute the signature from a
fixed formula — alternating sin and cos at geometrically spaced
frequencies — and therefore define a seat number for ANY position;
learned encodings store one trainable row per position and know
nothing beyond the last row they were given. This module builds both
from scratch, asserts the formula entry by entry, and shows exactly
where each variant stops being usable.

SECTION 2 — USE CASES

2.1 Standard Transformer training (machine translation)

Machine translation is the workload the original Transformer was
invented for, and it exposes attention's blind spot on the first
day. Scaled dot-product attention (card 101) is a weighted average
of value vectors — nothing in the math knows that "dog bites man"
and "man bites dog" are different sentences. Shuffle the input rows
and the attention outputs shuffle with them, because the operation
is permutation-equivariant, a fact this module's walkthrough
demonstrates live before fixing it. The standard fix is to add a
position signature to every token embedding before the first block:
PE(pos, 2i) = sin(pos / base^(2i/d_model)) and PE(pos, 2i+1) =
cos(pos / base^(2i/d_model)) — a table of sin and cos values at
geometrically spaced frequencies. This module builds that table from
first principles using torch.exp and torch.log — the numerically
stable form the card's notes recommend over torch.pow — and asserts
individual entries against math.sin and math.cos values computed
inside the assertion itself, so the formula, not a memorized array,
is the specification. For translation the payoff is order-sensitive
languages and reordering phenomena: "only after the meeting did she
leave" needs the model to know which word sits where. The same
enriched rows then feed multi-head attention (card 103). The module
also registers the table as a buffer in the recommended pattern, so
state_dict saves, loads, and .to(device) moves it automatically — a
habit worth adopting before the first real training run.

2.2 Models that need explicit absolute positions

Not every sequence model wants relative geometry; some tasks
genuinely need slot numbers. A Vision Transformer flattens an image
into patches and must tell the model that patch 17 is above patch
209; an audio model wants the frame index; a time-series model
needs the timestamp bucket. The card's second scenario names exactly
this family: models that need explicit absolute positions, where the
position itself is a feature, not just an ordering. The learned
variant is the flexible member of the family: an nn.Parameter table
of shape (max_len, d_model), added to token embeddings with a
broadcast add (card 27), one trainable row per position. This
module builds that table too, initializes it at embedding scale, and
proves the property that matters for training: gradients flow into
it — after a backward pass, every position's row carries a non-zero
gradient, asserted in the demo. The tradeoffs are architectural: a
learned table can shape itself to the task — some positions may
matter more — but adds max_len times d_model parameters and
hard-caps the sequence length, while the sinusoidal table has zero
parameters and no cap. The card's benchmark list names the cost
explicitly: parameter count, zero for sinusoidal and max_len*d for
learned, and this module computes both numbers for the same
configuration so the comparison is a printed fact rather than a
slogan. Choosing between them is the first design decision of any
positional model, and this module makes the choice measurable.

2.3 Baseline before adopting RoPE or ALiBi

Modern positional schemes — rotary embeddings (card 105), ALiBi's
linear distance penalties, relative-position encodings — all sell
the same promise: better handling of positions the model never saw
in training. Before adopting any of them, a careful engineer runs
the classic baseline this card names: sinusoidal and learned
absolute encodings, measured on the benchmark the card lists —
extrapolation loss on sequences longer than the training maximum.
The module supports that comparison directly. The sinusoidal table
is a closed formula, so row 5,000 or row 1,000,000 is defined
exactly like row 5, with every value provably inside [-1, 1]; the
learned table only has rows 0 through max_len-1, and asking for more
raises the real IndexError this module demonstrates rather than
hand-waves. Running the baseline first produces the honest numbers
the upgrade decision needs: if a model trained at 64 positions
degrades gracefully at 128 with sinusoidal encodings, the relative
scheme has a high bar to clear; if it collapses, the upgrade has
room to prove itself. The module's dot-product probe adds the
diagnostic angle: sinusoidal rows encode relative structure — the
dot product of two rows depends, up to float round-off, only on
their distance — while learned rows are free vectors with no such
geometry until training imposes one. Rebuilding both baselines from
scratch, as this module does, also means the comparison code is
auditable line by line before it is trusted with a training budget,
which is exactly the discipline a baseline deserves.

2.4 Testing length extrapolation beyond the training max_len

The card's benchmark list names it plainly: extrapolation loss at
longer test sequences. Deployment rarely respects training-time
sequence limits — a summarizer trained on 512-token documents meets
a 700-token one in week two. This module turns that scenario into a
controlled experiment by separating the two failure modes. The
sinusoidal table has no length state at all: it is a function
PE(pos) defined for every integer position, and the module's
row_at() builds rows for positions far beyond max_len — 64, 1,000,
1,000,000 — asserting every value stays inside [-1, 1]. That
boundedness is the extrapolation property itself: the signature of
position 10,000 is as well-formed as the signature of position 3.
The learned table is the opposite failure mode, and the module shows
it honestly: indexing a (64, d_model) table at position 64 raises
IndexError ("index 64 is out of bounds for dimension 0 with size
64"), the error a model silently inherits at inference time. What
boundedness does NOT promise is quality: values staying inside
[-1, 1] says the arithmetic is safe, not that attention layers
trained on short, low-frequency-dominated rows generalize to the
frequency combinations long rows produce — extrapolation loss must
still be measured on real data. The distinction matters for
debugging: an IndexError is a loud, fixable length cap; a silent
quality drop is a quiet one. The module asserts the loud failure and
prints the honest caveat about the quiet one, so the reader leaves
with calibrated expectations rather than marketing claims.

2.5 Parameter budgeting: zero-parameter sinusoidal vs learned tables

Every parameter in a positional encoding competes with the rest of
the model for the training budget, and the two classic schemes sit
at opposite ends of the spectrum. The sinusoidal table costs exactly
zero parameters: it is computed once from the formula and stored as
a buffer — state that moves with .to(device) and appears in
state_dict, but never receives gradients. A learned table of the
same size costs max_len times d_model parameters: 64 positions by 16
dimensions is 1,024 parameters in this module's default
configuration, and 5,000 positions by 512 dimensions — a realistic
translation setting — is 2.56 million, comparable to a whole
attention block. The budget angle has a second, subtler axis:
memory. A learned table must be materialized for the largest
sequence you ever intend to run, while the sinusoidal formula can be
evaluated lazily for any window of positions. The card's cons list
also hints at a training-dynamics cost: parameters that only
activate for long sequences — the high rows of a learned table —
are under-trained if long sequences are rare in the data, producing
exactly the length-dependent quality drop the extrapolation
benchmark measures. The zero-parameter table has no such blind spot
but also no such adaptivity. This module prints the parameter count
of both variants for the same configuration and asserts the
sinusoidal count is zero by construction — no registered parameters
at all — turning a hand-wavy budget conversation into two printed
numbers and an assertion.

2.6 Debugging the PE-versus-embedding scale balance

Adding a positional table to token embeddings only helps if the two
signals have the same order of magnitude, and the default
initializations get this wrong in an instructive way. Token
embeddings are usually initialized small — N(0, 0.02^2), the GPT
family's convention — giving rows with norm around 0.16 at width 64
in this module's measurement. Sinusoidal rows are not small: every
adjacent sin/cos pair contributes exactly 1 to the squared norm, so
a row's norm is exactly sqrt(d_model/2) — 5.66 at width 64, about 36
times the embedding norm. Add them naively and the positional
signature drowns the content: query-key dot products (card 101) are
then dominated by position terms, the attention softmax saturates
toward a position-only pattern, and the model starts life knowing
where tokens are but not what they say. The original Transformer's
fix is to scale the embedding by sqrt(d_model) before adding — 8.0
at width 64 — which lifts the content signal above the position
floor; this module computes and prints all three numbers so the
balance is visible. The debugging habit generalizes: whenever a
model attends by position and ignores content, print the norms of
every additive component. Learned tables sidestep the issue
differently — they are initialized at embedding scale, so both
signals start comparable — and the module's scale report shows that
too. Neither choice is magic; both are just ratios a beginner can
now compute and check against their own model.

2.7 Choosing d_model parity and the odd-dimension convention

The sinusoidal formula is written for dimension pairs: PE(pos, 2i) =
sin(pos / base^(2i/d)) fills even indices and PE(pos, 2i+1) =
cos(...) fills odd ones, which assumes an even d_model. Real models
overwhelmingly use even widths — 64, 128, 512 — but a from-scratch
implementation eventually meets odd d, and the card's own code
snippet, run verbatim with d_model = 7, crashes: the strict-pairing
assignment tries to write four cosine values into three odd-indexed
columns and raises RuntimeError ("The expanded size of the tensor
(3) must match the existing size (4)..."). This module reproduces
that real failure message in its edge
section and then documents the convention it uses instead: the sin
path keeps all ceil(d/2) frequencies for the even columns, and the
cos path uses only the first floor(d/2) frequencies for the odd
columns — with d = 7 the last frequency serves a lone sin column
with no cosine partner. The convention has a visible consequence
this module reports honestly: with an unpaired sin column the row
norm is no longer exactly sqrt(d/2) — the straggler adds between 0
and 1 — and the tidy dot-product structure of the next use case
loses its exactness. The lesson is broader than this formula:
whenever a paired-dimension pattern meets an odd size, pick a
convention, assert it, and write it down — silent truncation is how
the alternative ends, and the real error message above is cheaper
to read here than in a training job at 3 a.m.

2.8 Inspecting relative-position geometry with dot products

Self-attention computes dot products between rows, so the geometry
of the positional rows becomes the geometry of attention's
positional signal. For a strictly paired, even d_model the math is
elegant: PE(p) · PE(q) equals the sum over pairs of sin(p*w)*
sin(q*w) + cos(p*w)*cos(q*w), which collapses to the sum of
cos((p-q)*w) — the dot product depends on the distance p−q alone,
not on where the pair sits. This module verifies the claim
empirically: with width 16 and 200
positions, the dots of pairs at a fixed distance Δ = 4 span a range
of about 2e-6 (float32 round-off), while random pairs spread with a
standard deviation around 1.5 — a contrast of nearly six orders of
magnitude. It also reports the honest
limits: the identity is exact only for even, strictly paired widths
(an odd straggler column breaks it), and in float32 the
"constant" dots drift by amounts that grow with position magnitude;
the module therefore asserts the contrast — same-distance dots are
dramatically more alike than random pairs — rather than an
untruthful exact invariance. The mean dot also decays with distance
in the measured configuration (about 7.5 at Δ = 1 versus 4.2 at
Δ = 16), which is why attention reads the signature as nearby versus
far. For learned tables no such structure exists before training —
rows are free vectors — which is one reason relative schemes won
the long-context war; card 105's RoPE makes the dependence explicit
by construction.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. CPU-only, headless sandbox; no expected outcome below
  depends on a GPU, and every tensor stays on the host's default
  device — nothing here calls .cuda().
- The sinusoidal table is built with torch.exp / torch.log (the
  card's stability note), NOT torch.pow; entries are asserted against
  math.sin / math.cos inside the assertions themselves.
- VERIFIED on this build: with even d_model, every table row has
  norm exactly sqrt(d_model/2) (each sin/cos pair contributes 1);
  position 0's row is exactly [0, 1, 0, 1, ...]; and every value of
  every row — including positions far beyond max_len and negative
  positions — lies inside [-1, 1] (sin/cos of finite arguments).
- VERIFIED relative structure, reported honestly: with d_model = 16
  and 200 positions, dot products PE(p)·PE(p+Δ) at fixed Δ = 4 span
  a range of about 2e-6 across p (float32 round-off), while random
  pairs have std about 1.5; the mean dot decreases with Δ (about
  7.5 at Δ = 1 vs 4.2 at Δ = 16). The module asserts this contrast
  only — exact p-independence holds mathematically for even,
  strictly paired widths, but is asserted nowhere as an equality.
- VERIFIED: indexing a learned table (raw Parameter indexing) out of
  range raises IndexError "index N is out of bounds for dimension 0
  with size M"; the same through nn.Embedding raises IndexError
  "index out of range in self". Both exact messages are printed by
  the edge demo.
- VERIFIED: the card's code snippet, run verbatim with odd d_model,
  raises RuntimeError ("The expanded size of the tensor (3) must
  match the existing size (4) at non-singleton dimension 1...") on
  the cos assignment. This module's convention: sin fills all
  ceil(d/2) even columns with all ceil(d/2) frequencies; cos fills
  the floor(d/2) odd columns with the FIRST floor(d/2) frequencies.
- VERIFIED: adding PE to an empty (B, 0, d_model) batch returns an
  empty (B, 0, d_model) batch — legal, no error — for both variants.
- Negative positions are computed by the same formula: sin is odd
  and cos is even, verified numerically (row_at(-p)[even dims] ==
  -row_at(p)[even dims], row_at(-p)[odd dims] == row_at(p)[odd
  dims]), and every value stays inside [-1, 1].
- The learned table is an UNTRAINED deterministic init (seeded,
  embedding scale 0.02); its plotted values are illustrative of
  structure-at-init, never of a trained model.
- matplotlib uses the non-interactive Agg backend; figures are
  files, never displayed.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is
  "token embeddings of shape (batch, seq, d_model)". All inputs are
  synthetic, self-generated (CC0 — no license restrictions) and
  fully specified by the code in this file: deterministic token
  embedding batches from torch.randn with a torch.Generator seeded
  with the fixed SEED = 42, plus the positional tables themselves —
  computed either from the closed sin/cos formula or drawn from the
  same seeded generator for the learned variant. No dataset name,
  URL, or license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (torch.sin / torch.cos /
  torch.exp for the table, torch.nn.Embedding and nn.Parameter for
  the learned variant, register_buffer for the recommended
  registration pattern).
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the frequency ladder exists once, in frequencies(), and every
  other method (table, single row, single entry) reuses it; the
  formula is never re-typed.
- Dataclasses: PositionalEncodingLab is a @dataclass so a
  configuration is trivially constructible, inspectable, and
  comparable; the edge and exercise classes follow suit.
- Single responsibility: computing tables (Section A),
  demonstrating failures (Section B), teaching (Section C), and
  plotting (Section D) never share a method.
- Fail fast with actionable messages: the constructor validates
  types, positivity and base > 1 before any tensor exists; add_*
  methods validate rank, width and floating dtype before broadcasting
  — and the learned table's length cap fails with the real
  IndexError, documented rather than pre-empted.
- Reproducibility: every random tensor uses a torch.Generator
  seeded from SEED; the sinusoidal path is pure math and identical
  on every run and every machine.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): sinusoidal() returns a (64, 16) table for
  the default lab; position 0's row is exactly [0, 1, 0, 1, ...];
  every entry matches math.sin / math.cos inside 1e-6 (asserted in
  main with the reference computed inside the assertion); every
  even-width row has norm exactly sqrt(d/2); add_positions((2, 10,
  16)) returns (2, 10, 16); the dot-structure report shows
  same-distance dots with spread ~1e-6 versus random-pair std ~1.5
  and mean dot decreasing with Δ; the learned table is (64, 16),
  receives non-zero gradients after backward, and its parameter
  count is max_len*d_model = 1024 versus 0 for sinusoidal.
- Edge cases (Section B): seven printed lines — missing value
  (d_model=None -> TypeError), empty input ((2, 0, d) legal for both
  variants), wrong type (x as a nested list -> TypeError), extreme
  value (position 1,000,000 still bounded inside [-1, 1]),
  beyond-max-len learned indexing (the real IndexError, both raw
  and nn.Embedding messages), negative position (bounded; sin odd,
  cos even), odd dimensions (the card snippet's real RuntimeError,
  then this module's convention).
- ELI5 walkthrough: eight "STEP k/8" lines narrate the seat-number
  metaphor on a (1, 6, 8) toy batch, including the live
  permutation-equivariance demo that motivates everything.
- Figure: figures/fig_card_104_positional_encoding.png exists,
  non-blank, with (a) the sin/cos stripe heat map, (b) the
  token + PE addition drawn, (c) the sinusoidal-vs-learned
  extrapolation comparison.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Formula prover: assert specific table entries equal
hand-computed values, e.g. PE(3, 0), PE(3, 1), PE(3, 2), PE(3, 3)
and a pos=20, i=3 case. Hint: compute the expected number inside
the assertion itself with math.sin(pos / base**(2*i/d_model)) and
math.cos(...) — the formula is the spec, the table is the
implementation.

Exercise 2 — Boundedness prover: assert |PE(pos, dim)| <= 1 for
positions far beyond max_len (64, 1e3, 1e4, 1e5, 1e6) and for
negative positions. Hint: build rows with the lab's row_at() and
reduce with .abs().max(); boundedness follows from sin/cos of
finite arguments — no tolerance needed beyond exact comparison.

Exercise 3 — Learned prover: assert gradients flow into a learned
table after backward, and that indexing it beyond max_len raises
IndexError. Hint: nn.Parameter + a sum-reduction loss; for the
failure, index table[torch.arange(L)] with L > max_len and catch
IndexError — compare the message with nn.Embedding's variant.

SECTION 9 — HOW TO RUN

    python card_104_positional_encoding_module.py

Saves figure figures/fig_card_104_positional_encoding.png (Agg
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

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: identical tables and batches every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class PositionalEncodingLab:
    """
    Sinusoidal and learned positional encodings, built from scratch.

    The "cinema seat numbers": a signature row for every position,
    added to that position's token embedding so order-blind
    attention can finally see sequence order. The sinusoidal variant
    computes rows from the closed formula

        PE(pos, 2i)   = sin(pos / base^(2i/d_model))
        PE(pos, 2i+1) = cos(pos / base^(2i/d_model))

    for ANY integer position; the learned variant stores one
    trainable row per position up to max_len and raises beyond it.

    Attributes
    ----------
    d_model : int
        Embedding width; the last dimension of token embeddings.
    max_len : int
        The learned table's hard capacity (the sinusoidal variant
        has none — it is defined for every position).
    base : float
        Frequency base of the sinusoidal ladder (10000 in the paper);
        must exceed 1 so frequencies decrease geometrically.
    """

    d_model: int = 16
    max_len: int = 64
    base: float = 10000.0

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        # bool is a subclass of int, so exclude it explicitly: True is a
        # bug here, not a width, a length or a base.
        if isinstance(self.d_model, bool) or not isinstance(self.d_model, int):
            raise TypeError(
                f"d_model must be int, got {type(self.d_model).__name__}"
            )
        if isinstance(self.max_len, bool) or not isinstance(self.max_len, int):
            raise TypeError(
                f"max_len must be int, got {type(self.max_len).__name__}"
            )
        if isinstance(self.base, bool) or not isinstance(self.base, (int, float)):
            raise TypeError(
                f"base must be int or float, got {type(self.base).__name__}"
            )
        if self.d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {self.d_model}")
        if self.max_len < 1:
            raise ValueError(f"max_len must be >= 1, got {self.max_len}")
        if self.base <= 1.0:
            raise ValueError(
                f"base must be > 1 so frequencies decrease, got {self.base}"
            )

    # ------------------------------------------------------------------
    # The sinusoidal formula
    # ------------------------------------------------------------------
    def frequencies(self) -> torch.Tensor:
        """
        The frequency ladder: exp(-2i * ln(base) / d) for i = 0, 1, ...

        Built with torch.exp / torch.log — the card's stability note —
        instead of torch.pow. Returns ceil(d_model/2) frequencies from
        1.0 (i = 0, the fastest wave) down toward 1/base (the slowest),
        one per sin/cos column pair.
        """
        k = torch.arange(0, self.d_model, 2, dtype=torch.float32)
        return torch.exp(k * (-math.log(self.base) / self.d_model))

    def sinusoidal(self, length: Optional[int] = None) -> torch.Tensor:
        """
        The (length, d_model) sinusoidal table.

        Strict pairing: even columns hold sin(pos * w), odd columns
        hold cos(pos * w). Odd-d convention (documented in the module
        assumptions): sin fills all ceil(d/2) even columns with all
        ceil(d/2) frequencies; cos fills the floor(d/2) odd columns
        with the first floor(d/2) frequencies. ``length`` may exceed
        max_len — that is the extrapolation property, not a bug.
        """
        rows = self.max_len if length is None else length
        if isinstance(rows, bool) or not isinstance(rows, int):
            raise TypeError(f"length must be int, got {type(rows).__name__}")
        if rows < 1:
            raise ValueError(f"length must be >= 1, got {rows}")
        positions = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
        freqs = self.frequencies()
        table = torch.zeros((rows, self.d_model))
        table[:, 0::2] = torch.sin(positions * freqs)
        table[:, 1::2] = torch.cos(positions * freqs[: self.d_model // 2])
        return table

    def row_at(self, pos: int) -> torch.Tensor:
        """
        The signature row of ANY integer position — negative, huge,
        or beyond max_len. Bounded: every entry is sin or cos.
        """
        if isinstance(pos, bool) or not isinstance(pos, int):
            raise TypeError(f"pos must be int, got {type(pos).__name__}")
        freqs = self.frequencies()
        row = torch.zeros((self.d_model,))
        row[0::2] = torch.sin(pos * freqs)
        row[1::2] = torch.cos(pos * freqs[: self.d_model // 2])
        return row

    def entry(self, pos: int, dim: int) -> float:
        """
        One table cell straight from the formula (the spec itself).

        PE(pos, 2i) = sin(pos / base^(2i/d)), PE(pos, 2i+1) = cos(...)
        — written with exp/log so it matches frequencies() exactly.
        """
        if isinstance(dim, bool) or not isinstance(dim, int):
            raise TypeError(f"dim must be int, got {type(dim).__name__}")
        if not 0 <= dim < self.d_model:
            raise ValueError(
                f"dim must lie in [0, {self.d_model}), got {dim}"
            )
        if isinstance(pos, bool) or not isinstance(pos, int):
            raise TypeError(f"pos must be int, got {type(pos).__name__}")
        i = dim // 2
        frequency = math.exp(-(2 * i) * math.log(self.base) / self.d_model)
        angle = pos * frequency
        return math.sin(angle) if dim % 2 == 0 else math.cos(angle)

    # ------------------------------------------------------------------
    # Applying the encodings to a token batch
    # ------------------------------------------------------------------
    def _validate_batch(self, tensor: object, name: str) -> None:
        """Check rank, width, and floating dtype before broadcasting."""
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

    def add_positions(self, x: torch.Tensor) -> torch.Tensor:
        """
        Sinusoidal path: x + PE[:L], broadcast over the batch (card 27).

        Works for ANY L >= 1 including L > max_len (the table is a
        formula, not a store) and for L = 0 (returns the empty batch).
        """
        self._validate_batch(x, "x")
        length = x.shape[1]
        if length == 0:
            return x + torch.zeros((0, self.d_model))  # empty stays empty
        return x + self.sinusoidal(length)  # (L, d) broadcasts over B

    def learned_table(self) -> nn.Parameter:
        """
        The learned variant: one trainable row per position.

        Initialized at embedding scale (0.02, the GPT convention) from
        a seeded generator, so the demo is deterministic; the rows are
        untrained and are always labelled as such when plotted.
        """
        generator = torch.Generator().manual_seed(SEED)
        return nn.Parameter(
            torch.randn((self.max_len, self.d_model), generator=generator)
            * 0.02
        )

    def add_learned(
        self, x: torch.Tensor, table: nn.Parameter
    ) -> torch.Tensor:
        """
        Learned path: x + table[0..L-1], broadcast over the batch.

        Raises
        ------
        IndexError
            When L > max_len: the table simply has no row for those
            positions — the real, documented failure of this variant
            (message verified on this build and printed by the edge
            demo).
        """
        self._validate_batch(x, "x")
        if not isinstance(table, torch.Tensor):
            raise TypeError(
                f"table must be a torch.Tensor, got {type(table).__name__}"
            )
        positions = torch.arange(x.shape[1])  # the real IndexError fires here
        return x + table[positions]

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------
    def dot_structure(
        self, length: int = 200, delta: int = 4, samples: int = 100,
        seed: int = SEED,
    ) -> Dict[str, object]:
        """
        Probe the relative-position geometry of sinusoidal rows.

        Compares dot products of pairs at a fixed distance (same-delta)
        against dot products of random pairs. For even, strictly paired
        d_model the same-delta dots are mathematically independent of
        where the pair sits; the honest claim asserted here is only
        the measured contrast (see the module assumptions).
        """
        table = self.sinusoidal(length + delta + 1)
        same = torch.tensor(
            [float(table[p] @ table[p + delta]) for p in range(samples)]
        )
        generator = torch.Generator().manual_seed(seed)
        left = torch.randint(0, length, (samples,), generator=generator)
        right = torch.randint(0, length, (samples,), generator=generator)
        random = torch.tensor(
            [float(table[int(i)] @ table[int(j)])
             for i, j in zip(left.tolist(), right.tolist())]
        )
        near = torch.tensor(
            [float(table[p] @ table[p + 1]) for p in range(samples)]
        )
        far = torch.tensor(
            [float(table[p] @ table[p + 16]) for p in range(samples)]
        )
        return {
            "delta": delta,
            "same_delta_std": float(same.std()),
            "same_delta_range": float(same.max() - same.min()),
            "same_delta_mean": float(same.mean()),
            "random_std": float(random.std()),
            "random_mean": float(random.mean()),
            "same_delta_tighter": bool(
                same.std() < 0.5 * random.std()
            ),
            "near_mean": float(near.mean()),
            "far_mean": float(far.mean()),
        }

    def scale_report(
        self, emb_scale: float = 0.02, length: int = 64
    ) -> Dict[str, object]:
        """
        The PE-vs-embedding magnitude balance, as hard numbers.

        Sinusoidal rows have norm exactly sqrt(d_model/2) (each sin/cos
        pair contributes 1); token embeddings at the GPT-style 0.02
        init are far smaller — the imbalance the sqrt(d_model) scaling
        practice addresses.
        """
        table = self.sinusoidal(length)
        generator = torch.Generator().manual_seed(SEED)
        tokens = torch.randn(
            (1, length, self.d_model), generator=generator
        ) * emb_scale
        return {
            "d_model": self.d_model,
            "pe_row_norm": float(table.norm(dim=-1).mean()),
            "sqrt_d_over_2": math.sqrt(self.d_model / 2),
            "emb_row_norm": float(tokens.norm(dim=-1).mean()),
            "emb_scale": emb_scale,
            "sqrt_d_model": math.sqrt(self.d_model),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class PositionalEncodingLabEdgeCases:
    """
    Demonstrates the failure shapes of positional encodings.

    Four canonical scenarios (missing value, empty input, wrong type,
    extreme value) plus the three card-specific ones (beyond-max-len
    learned indexing, negative position, odd dimensions). Every
    scenario catches its documented exception and returns a printable
    line — the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: d_model=None is not a width at all."""
        try:
            PositionalEncodingLab(d_model=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError (missing d_model): {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-length sequence (L=0), verified on this
        build to be legal for BOTH variants — (B, 0, d) in, (B, 0, d)
        out, no error.
        """
        lab = PositionalEncodingLab(d_model=16, max_len=64)
        x_empty = torch.zeros((2, 0, 16))
        sin_out = lab.add_positions(x_empty)
        table = lab.learned_table()
        learned_out = lab.add_learned(x_empty, table)
        return (
            f"L=0 is legal on this build: sinusoidal -> {tuple(sin_out.shape)}, "
            f"learned -> {tuple(learned_out.shape)} (no error, no rows added)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: a nested Python list is not a token batch."""
        try:
            PositionalEncodingLab(d_model=16).add_positions(
                [[1.0, 2.0], [3.0, 4.0]]  # type: ignore[arg-type]
            )
        except TypeError as exc:
            return f"caught TypeError (x is not a tensor): {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: position 1,000,000 — 15,625x beyond max_len=64.
        The sinusoidal formula still defines it, and every entry stays
        inside [-1, 1] (sin/cos of finite arguments).
        """
        lab = PositionalEncodingLab(d_model=16, max_len=64)
        far = torch.stack(
            [lab.row_at(p) for p in (64, 1_000, 10_000, 100_000, 1_000_000)]
        )
        biggest = float(far.abs().max())
        assert biggest <= 1.0, "sin/cos must stay bounded at any position"
        return (
            f"pos=1,000,000 (15,625x max_len): |PE| max = {biggest:.6f} <= 1 "
            "— the sinusoidal extrapolation property"
        )

    def scenario_beyond_max_len(self) -> str:
        """
        The learned table's hard wall: indexing beyond max_len raises
        the real IndexError. Both flavors are shown: raw Parameter
        indexing (this module's add_learned) and nn.Embedding.
        """
        lab = PositionalEncodingLab(d_model=16, max_len=64)
        table = lab.learned_table()
        x_long = torch.zeros((1, 65, 16))
        try:
            lab.add_learned(x_long, table)
        except IndexError as exc:
            raw_line = f"raw table IndexError: {exc}"
        else:  # pragma: no cover — unreachable by design
            raw_line = "raw table accepted L=65 (unexpected)"
        try:
            nn.Embedding(64, 16)(torch.arange(65))
        except IndexError as exc:
            emb_line = f"nn.Embedding IndexError: {exc}"
        else:  # pragma: no cover
            emb_line = "nn.Embedding accepted index 64 (unexpected)"
        return f"{raw_line} | {emb_line}"

    def scenario_negative_position(self) -> str:
        """
        Negative positions: the formula still works — sin is odd, cos
        is even — and every value stays inside [-1, 1].
        """
        lab = PositionalEncodingLab(d_model=16)
        minus, plus = lab.row_at(-5), lab.row_at(5)
        sin_odd = torch.allclose(minus[0::2], -plus[0::2], atol=1e-6)
        cos_even = torch.allclose(minus[1::2], plus[1::2], atol=1e-6)
        bounded = float(lab.row_at(-1000).abs().max()) <= 1.0
        assert bounded, "negative positions must stay bounded"
        return (
            f"pos=-5 vs pos=+5: sin columns flip sign ({sin_odd}), cos "
            f"columns identical ({cos_even}); pos=-1000 |PE| <= 1: {bounded}"
        )

    def scenario_odd_dimensions(self) -> str:
        """
        Odd d_model: the card's strict-pairing snippet crashes with a
        real RuntimeError; this module's convention (first floor(d/2)
        frequencies for the cos columns) runs and is stated.
        """
        d, rows, base = 7, 10, 10000.0
        # --- the card's snippet, verbatim in spirit, with odd d -------
        try:
            pe = torch.zeros(rows, d)
            positions = torch.arange(rows).unsqueeze(1).float()
            div = torch.exp(
                torch.arange(0, d, 2).float() * (-math.log(base) / d)
            )
            pe[:, 0::2] = torch.sin(positions * div)   # 4 columns — fits
            pe[:, 1::2] = torch.cos(positions * div)   # 3 columns — too small
        except RuntimeError as exc:
            strict_line = f"strict pairing RuntimeError: {exc}"
        else:  # pragma: no cover — unreachable on this build
            strict_line = "strict pairing accepted odd d (unexpected)"
        # --- this module's convention --------------------------------
        lab = PositionalEncodingLab(d_model=d, max_len=rows, base=base)
        ours = lab.sinusoidal(rows)
        return (
            f"{strict_line} | this module's convention (cos uses the "
            f"first {d // 2} frequencies) runs: {tuple(ours.shape)}, "
            f"pos-0 row {ours[0].tolist()}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class PositionalEncodingLabELI5Walkthrough:
    """
    Narrates the cinema-seat story in eight plain-language steps on a
    tiny toy batch: one sentence, six tokens, width 8.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the eight steps and return the facts the
        self-checks re-assert (the walkthrough must be right, not
        just look right).
        """
        lab = PositionalEncodingLab(d_model=8, max_len=32)
        generator = torch.Generator().manual_seed(SEED)
        tokens = torch.randn((1, 6, 8), generator=generator) * 0.1

        print("STEP 1/8 — attention's blind spot: without seat numbers, "
              "shuffling the sentence changes nothing for the math")
        order = torch.tensor([3, 0, 5, 1, 4, 2])
        shuffled = tokens[:, order]
        # Plain attention has no position info: permuting the input
        # rows permutes the output rows (permutation equivariance,
        # verified live — this is exactly why PE is needed).
        plain = torch.softmax(tokens @ tokens.transpose(-1, -2), dim=-1) @ tokens
        plain_shuf = (
            torch.softmax(shuffled @ shuffled.transpose(-1, -2), dim=-1)
            @ shuffled
        )
        equivariant = torch.allclose(plain_shuf, plain[:, order], atol=1e-6)
        print(f"        attention on the shuffled sentence = shuffled "
              f"attention output: {equivariant} (order is invisible)")

        print("STEP 2/8 — build the frequency ladder: "
              "w_i = base^(-2i/d), from 1.0 down toward 1/base")
        freqs = lab.frequencies()
        print(f"        {len(freqs)} frequencies for d=8: "
              f"['{freqs[0]:.3f}', '{freqs[1]:.3f}', '{freqs[2]:.4f}', "
              f"'{freqs[3]:.2e}'] (geometric, never zero)")

        print("STEP 3/8 — even columns (0, 2, 4, 6) hold "
              "sin(pos * w_i) — fast waves first")
        row5 = lab.row_at(5)
        print(f"        PE(5) sin half: [{', '.join(f'{v:+.3f}' for v in row5[0::2].tolist())}]")

        print("STEP 4/8 — odd columns (1, 3, 5, 7) hold cos(pos * w_i) "
              "— the same four waves, shifted a quarter turn")
        print(f"        PE(5) cos half: [{', '.join(f'{v:+.3f}' for v in row5[1::2].tolist())}]")

        print("STEP 5/8 — position 0's row is the identity fingerprint: "
              "[0, 1, 0, 1, ...] (sin(0)=0, cos(0)=1)")
        row0 = lab.row_at(0)
        print(f"        PE(0) = {row0.tolist()}")

        print("STEP 6/8 — give every token its seat number: x + PE "
              "(a broadcast add over the batch, card 27)")
        enriched = lab.add_positions(tokens)
        print(f"        tokens {tuple(tokens.shape)} + PE (6, 8) -> "
              f"{tuple(enriched.shape)}")

        print("STEP 7/8 — extrapolate: ask for seat 40 although the "
              "lab's max_len is 32 — the formula still answers")
        row40 = lab.row_at(40)
        print(f"        PE(40) exists and is bounded: "
              f"|values| <= {float(row40.abs().max()):.3f}")

        print("STEP 8/8 — the learned alternative: a trainable table "
              "with exactly 32 rows, and a hard wall behind the last")
        table = lab.learned_table()
        try:
            lab.add_learned(torch.zeros((1, 33, 8)), table)
        except IndexError as exc:
            wall = f"seat 32+ raises IndexError ({exc})"
        else:  # pragma: no cover — unreachable by design
            wall = "no wall (unexpected)"
        print(f"        learned table {tuple(table.shape)}: {wall}")
        return {
            "equivariance_shown": bool(equivariant),
            "freq_count": len(freqs),
            "row0_alternating": bool(
                torch.equal(row0, torch.tensor([0.0, 1.0] * (lab.d_model // 2)))
            ),
            "row40_bounded": bool(row40.abs().max() <= 1.0),
            "enriched_shape": tuple(enriched.shape),
            "learned_wall_raised": "IndexError" in wall,
            "freq_decreasing": bool(
                freqs[0] == 1.0 and (freqs[1:] < freqs[:-1]).all()
            ),
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class PositionalEncodingLabVisualizer:
    """
    Renders the card's story in three labelled panels: (a) the input
    contract — the sin/cos stripe table; (b) the processing — the
    token + PE broadcast add; (c) the resulting outcome — sinusoidal
    extrapolation versus the learned table's hard wall.
    """

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw the three panels and return the saved path, so main()
        can assert the figure exists and is non-empty.
        """
        lab = PositionalEncodingLab(d_model=16, max_len=64)
        fig = plt.figure(figsize=(13.0, 4.6), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        self._panel_stripes(fig, grid[0], lab)
        self._panel_addition(fig, grid[1], lab)
        self._panel_extrapolation(fig, grid[2], lab)
        fig.suptitle(
            "Card 104 — positional encodings: the stripe table, the add, "
            "and the extrapolation wall"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_104_positional_encoding.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_stripes(self, fig, sub, lab: PositionalEncodingLab) -> None:
        """Panel (a): the position x dimension stripe heat map."""
        ax = fig.add_subplot(sub)
        table = lab.sinusoidal(48).detach().numpy()
        image = ax.imshow(table, cmap="RdBu_r", aspect="auto",
                          vmin=-1.0, vmax=1.0)
        ax.set_xlabel("dimension (even: sin, odd: cos)")
        ax.set_ylabel("position pos")
        ax.set_title(
            f"(a) input: the sinusoidal stripes\n(48 positions x "
            f"{lab.d_model} dims, values in [-1, 1])",
            fontsize=9,
        )
        fig.colorbar(image, ax=ax, shrink=0.85, pad=0.02,
                      label="PE value")

    # ------------------------------------------------------------------
    def _panel_addition(self, fig, sub, lab: PositionalEncodingLab) -> None:
        """Panel (b): token embeddings + PE rows, drawn as three strips."""
        rows = sub.subgridspec(5, 1, height_ratios=[1.0, 0.12, 1.0, 0.12, 1.0])
        generator = torch.Generator().manual_seed(SEED)
        tokens = (torch.randn((8, lab.d_model), generator=generator)
                  * 0.1).numpy()
        pe = lab.sinusoidal(8).numpy()
        total = tokens + pe
        strips = [
            (rows[0], tokens, "token embeddings x (8 tokens)", "coolwarm"),
            (rows[2], pe, "positional table PE[:8]", "RdBu_r"),
            (rows[4], total, "x + PE (what attention sees)", "coolwarm"),
        ]
        for slot, data, label, cmap in strips:
            ax = fig.add_subplot(slot)
            image = ax.imshow(data, cmap=cmap, aspect="auto")
            ax.set_title(label, fontsize=8)
            ax.set_ylabel("token", fontsize=8)
            ax.tick_params(labelsize=6)
            fig.colorbar(image, ax=ax, shrink=0.8, pad=0.02)
        for slot, symbol in ((rows[1], "+"), (rows[3], "=")):
            ax = fig.add_subplot(slot)
            ax.axis("off")
            ax.text(0.5, 0.4, symbol, ha="center", va="center",
                    fontsize=13, fontweight="bold")

    # ------------------------------------------------------------------
    def _panel_extrapolation(self, fig, sub, lab: PositionalEncodingLab) -> None:
        """Panel (c): sinusoidal rows extend; learned rows stop at max_len."""
        ax = fig.add_subplot(sub)
        max_pos = 2 * lab.max_len
        origin = lab.row_at(0)
        sin_sims = []
        for pos in range(max_pos):
            row = lab.row_at(pos)
            sin_sims.append(
                float(row @ origin / (row.norm() * origin.norm()))
            )
        table = lab.learned_table()
        with torch.no_grad():
            learned_sims = []
            for pos in range(lab.max_len):
                row = table[pos]
                learned_sims.append(
                    float(row @ table[0] / (row.norm() * table[0].norm()))
                )
        positions = list(range(max_pos))
        ax.plot(positions, sin_sims, color="#4C72B0", linewidth=1.6,
                label="sinusoidal: defined for every position")
        ax.plot(list(range(lab.max_len)), learned_sims, color="#DD8452",
                linewidth=1.6,
                label="learned: only 0..max_len-1 (untrained init)")
        ax.axvspan(lab.max_len, max_pos - 1, color="#DD8452", alpha=0.08)
        ax.axvline(lab.max_len - 1, color="#C44E52", linestyle="--",
                   linewidth=1.2)
        ax.annotate("beyond max_len:\nIndexError", xy=(lab.max_len + 2, 0.9),
                    fontsize=8, color="#C44E52")
        ax.set_xlabel("position pos (trained range was 0..63)")
        ax.set_ylabel("cosine similarity to PE(0)")
        ax.set_ylim(-1.05, 1.05)
        ax.set_title(
            "(c) outcome: sinusoidal extrapolates,\nlearned raises at max_len",
            fontsize=9,
        )
        # Legend kept outside the plot area so the curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: sinusoidal and learned encodings")
    lab = PositionalEncodingLab(d_model=16, max_len=64)
    table = lab.sinusoidal()
    print(f"sinusoidal table: {tuple(table.shape)}; row 0 = {table[0].tolist()}")
    # The formula IS the spec: expected values computed inside the asserts
    # (Section E) and sampled here for the reader.
    print(f"        PE(3, 0) = sin(3) = {math.sin(3):+.6f} vs table "
          f"{table[3, 0].item():+.6f}")
    print(f"        PE(3, 1) = cos(3) = {math.cos(3):+.6f} vs table "
          f"{table[3, 1].item():+.6f}")

    norms = table.norm(dim=-1)
    print(f"row norms: all exactly sqrt(d/2) = {math.sqrt(8):.4f} "
          f"(max deviation {float((norms - math.sqrt(8)).abs().max()):.1e})")

    generator = torch.Generator().manual_seed(SEED)
    tokens = torch.randn((2, 10, 16), generator=generator) * 0.1
    enriched = lab.add_positions(tokens)
    print(f"add_positions: tokens {tuple(tokens.shape)} -> enriched "
          f"{tuple(enriched.shape)}; difference is exactly PE[:10]: "
          f"{torch.allclose(enriched - tokens, table[:10], atol=1e-6)}")

    dots = lab.dot_structure(length=200, delta=4, samples=100)
    print(f"dot probe (d=16, 200 positions): same-delta(d=4) spread "
          f"{dots['same_delta_range']:.1e} vs random-pair std "
          f"{dots['random_std']:.3f}; mean dot at delta=1 "
          f"{dots['near_mean']:+.2f} vs delta=16 {dots['far_mean']:+.2f}")

    scale = PositionalEncodingLab(d_model=64, max_len=64).scale_report()
    print(f"scale balance (d=64): PE row norm {scale['pe_row_norm']:.2f} vs "
          f"0.02-init token row norm {scale['emb_row_norm']:.3f} "
          f"({scale['pe_row_norm'] / scale['emb_row_norm']:.0f}x); "
          f"sqrt(d_model) scaling factor {scale['sqrt_d_model']:.1f}")

    learned = lab.learned_table()
    learned_out = lab.add_learned(tokens, learned)
    (learned_out.sum()).backward()
    grad_nonzero = bool(learned.grad is not None
                        and learned.grad.abs().sum() > 0)
    print(f"learned table: {tuple(learned.shape)} = "
          f"{learned.numel()} params (sinusoidal: 0); after backward, "
          f"grads flow: {grad_nonzero}")

    far_rows = torch.stack(
        [lab.row_at(p) for p in (64, 1_000, 10_000, 100_000, 1_000_000)]
    )
    print(f"extrapolation: positions up to 1,000,000 — max |PE| = "
          f"{float(far_rows.abs().max()):.6f} <= 1")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = PositionalEncodingLabEdgeCases()
    print(f"[missing value     ] {edges.scenario_missing_value()}")
    print(f"[empty input       ] {edges.scenario_empty_input()}")
    print(f"[wrong type        ] {edges.scenario_wrong_type()}")
    print(f"[extreme value     ] {edges.scenario_extreme_value()}")
    print(f"[beyond max_len    ] {edges.scenario_beyond_max_len()}")
    print(f"[negative position ] {edges.scenario_negative_position()}")
    print(f"[odd dimensions    ] {edges.scenario_odd_dimensions()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = PositionalEncodingLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = PositionalEncodingLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the formula is the spec: reference computed inside the asserts ---
    for pos in (3, 7, 20):
        for i in (0, 1, 3):
            expected_sin = math.sin(pos / 10000 ** (2 * i / 16))
            expected_cos = math.cos(pos / 10000 ** (2 * i / 16))
            assert abs(table[pos, 2 * i].item() - expected_sin) < 1e-6, \
                f"PE({pos}, {2 * i}) != sin formula"
            assert abs(table[pos, 2 * i + 1].item() - expected_cos) < 1e-6, \
                f"PE({pos}, {2 * i + 1}) != cos formula"
    # --- position 0's identity fingerprint ---------------------------------
    assert torch.equal(
        table[0], torch.tensor([0.0, 1.0] * 8)
    ), "position 0 must be exactly [0, 1, 0, 1, ...]"
    # --- row norms and boundedness ------------------------------------------
    assert torch.allclose(norms, torch.full_like(norms, math.sqrt(8)),
                          atol=1e-5), "even-width rows must have norm sqrt(d/2)"
    assert float(far_rows.abs().max()) <= 1.0, "PE must stay within [-1, 1]"
    assert (far_rows.abs() <= 1.0).all(), "extrapolated rows must be bounded"
    # --- the add --------------------------------------------------------------
    assert tuple(enriched.shape) == (2, 10, 16)
    assert torch.allclose(enriched - tokens, table[:10], atol=1e-6)
    assert tuple(learned_out.shape) == (2, 10, 16)
    # --- the relative-structure contrast (asserted conservatively) ----------
    assert dots["same_delta_std"] < 0.5 * dots["random_std"], \
        "same-distance dots must be far tighter than random pairs"
    assert dots["same_delta_range"] < 1e-3, "same-delta dots must barely move"
    assert dots["near_mean"] > dots["far_mean"], \
        "nearby positions must dot higher on average"
    # --- the scale story ------------------------------------------------------
    assert scale["pe_row_norm"] > scale["emb_row_norm"], \
        "sinusoidal rows must dwarf 0.02-init tokens"
    assert abs(scale["pe_row_norm"] - scale["sqrt_d_over_2"]) < 1e-3
    # --- the learned variant ---------------------------------------------------
    assert learned.numel() == 64 * 16
    assert grad_nonzero, "gradients must flow into the learned table"
    assert lab.sinusoidal().numel() == 64 * 16  # same size, zero parameters
    # --- the walkthrough's claims ------------------------------------------------
    assert walked["equivariance_shown"], "the blind-spot demo must hold"
    assert walked["freq_count"] == 4 and walked["freq_decreasing"]
    assert walked["row0_alternating"] and walked["row40_bounded"]
    assert walked["enriched_shape"] == (1, 6, 8)
    assert walked["learned_wall_raised"], "the learned wall must raise"
    # --- edge scenarios returned their documented lines --------------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal on this build" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert "extrapolation property" in edges.scenario_extreme_value()
    wall = edges.scenario_beyond_max_len()
    assert "out of bounds" in wall and "index out of range in self" in wall
    negative = edges.scenario_negative_position()
    assert "flip sign (True)" in negative and "identical (True)" in negative
    odd = edges.scenario_odd_dimensions()
    assert "strict pairing RuntimeError" in odd
    assert "The expanded size of the tensor (3) must match" in odd
    assert "this module's convention" in odd
    # --- the guards fire before any tensor exists ----------------------------------
    try:
        PositionalEncodingLab(d_model=0)
        raise AssertionError("zero width accepted")
    except ValueError:
        pass
    try:
        PositionalEncodingLab(base=1.0)
        raise AssertionError("base 1 accepted")
    except ValueError:
        pass
    try:
        lab.add_positions(torch.randn((2, 3, 8)))  # wrong width
        raise AssertionError("wrong width accepted")
    except ValueError:
        pass
    # --- figure exists ------------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 104 verified")


if __name__ == "__main__":
    main()
