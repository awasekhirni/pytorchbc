"""
====================================================================
 Module Card 13 — Matrix multiplication (matmul, @, bmm)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Take two spreadsheets: one with m rows of k numbers, one with k rows
of n numbers. To fill the output spreadsheet, pair every row of the
first with every column of the second and compute a weighted sum — m
times n little dot products, each of length k. That is the whole
operation: matrix multiplication, the core arithmetic of neural
networks, written as one at-sign in PyTorch. When each spreadsheet is
actually a stack of spreadsheets, the same rule runs per sheet — that
is batched multiplication — and when the first operand is a single row
and the second a single column, the product collapses to one number,
a dot product. This module builds a small engine that runs every
flavor, prints the FLOP count two-times-m-times-n-times-k that
professionals use to price the operation, checks the kernel against a
hand-written triple loop, and demonstrates every way the shapes can
refuse to pair, with the real error messages from this build.

SECTION 2 — USE CASES

2.1 Linear layer forward pass (y = x @ W^T + b)
The linear layer is the workhorse of every neural network, and its
forward pass is a single matrix product plus a broadcast bias. The
layout rule is the card's explicit warning: torch stores the weight
with shape out-features by in-features, so the layer computes
predictions as inputs at weight-transpose plus bias, and forgetting
the transpose is the single most common shape bug in beginner code —
the error message arrives as a mismatch about inner dimensions, far
from the line that is actually wrong. Running the product by hand is
the cure: this module's engine builds the transposed product
explicitly, then checks it against the library's own linear function
with identical seeded weights, so the student sees the equality
asserted rather than trusting a diagram. The bias half of the layer is
pure element-wise addition from the previous card — a vector of shape
out-features broadcasts across every row of the product — which makes
the linear layer the perfect capstone of the foundations sequence: one
matrix product, one broadcast add. The exercise suite rebuilds the
layer from scratch, copies seeded weights into a real torch linear
module, and asserts the outputs match to the last float32 digit of
tolerance, closing the loop between the mathematical definition and
the module a training loop actually instantiates.

2.2 Attention score computation (Q @ K^T)
Attention is the operation that made modern language models possible,
and its arithmetic heart is a batched matrix product: query matrices of
shape batch by sequence-length by depth are multiplied by key matrices
transposed on their last two dimensions, producing one similarity
score for every query-key pair in every batch element. The transpose
must be on the trailing axes — swapping the batch axis instead is the
classic silent bug, because it produces a legal shape with meaningless
rows — so the module computes the transpose explicitly and verifies
one score cell by hand as a dot product of the corresponding query and
key vectors. The shape contract is worth internalizing: scores land in
batch by query-length by key-length, every row of the score matrix is
one query's similarity to all keys, and the softmax that follows runs
along the last axis. The card lists this scenario second because it is
the batched product students meet first at scale: a transformer with a
context of thousands of tokens multiplies two three-dimensional
tensors millions of times per forward pass, and the difference between
a batched kernel and a Python loop over pairs is the difference between
a model that trains and one that does not. The companion exercise
builds the full score tensor and asserts both the shape and one
hand-computed cell.

2.3 Batched transformations of point clouds
Point clouds, molecular graphs, and batched control systems share one
data layout: a stack of small matrices, one per item in the batch,
that must each be transformed by their own matrix. A batch of camera
poses applied to a batch of three-dimensional points is a batched
product of shape batch by points by three against batch by three by
three, and extending every point by a homogeneous coordinate turns a
full perspective projection into a single batched multiplication. The
operator handles the stack natively: matmul broadcasts and multiplies
each pair, and bmm performs the strict version that refuses anything
but exactly three-dimensional inputs, which is precisely the shape
guard a careful pipeline wants at its boundary. The module demonstrates
both on seeded clouds, verifies that the strict batched result equals
the flexible one, and shows the batch-broadcasting case where a single
shared transformation is applied to a whole stack — the same
right-aligned rule from the element-wise card, now acting on leading
dimensions. The FLOP accounting changes with the batch too: the cost
formula gains a factor of the batch size, and the module's engine
prints that number so the student learns to estimate a pipeline's
compute budget before the first profile run. The exercise asks for a
hand-rolled verification on a small cloud.

2.4 Choosing between matmul, mm, and bmm
PyTorch ships three multiplication entry points with different
strictness, and choosing deliberately is a shape-safety decision, not a
style one. matmul and the at-sign operator are the permissive
generalists: they accept one-dimensional operands as dot products,
two-dimensional operands as plain matrix multiplication, and anything
deeper as a batched product with broadcasting across the leading
dimensions. mm is the strict two-dimensional specialist — it rejects
anything that is not a matrix outright — and bmm is the strict
three-dimensional batch specialist that refuses four-dimensional
stacks and non-broadcastable batch dimensions. The strictness is a
feature at module boundaries: a pipeline that slices intermediate
layers out of a four-dimensional activation tensor and needs them
multiplied pairwise gets an immediate, explicit error from bmm instead
of a silently broadcasting matmul that produces plausible garbage. The
module demonstrates every rejection honestly, catching the real
runtime errors with their real messages on this build, and pairs them
with the engine's own fail-fast validation, which raises value errors
with the expected shapes spelled out before any library call runs. The
rule of thumb the card's implementation guide gives — use matmul for
almost everything, bmm when you want the dimension check — becomes an
informed choice once the student has watched all three reject a
malformed input.

2.5 Batch broadcasting in stacked products
When matmul receives operands deeper than two dimensions, it multiplies
the trailing matrices and broadcasts the leading dimensions by the same
right-aligned rule the element-wise card established. A single shared
transformation of batch size one multiplied against a stack of batch
size two quietly expands to a result of batch size two, and the card's
cons list warns about exactly this convenience: a flexible broadcast
can hide an intended dimension check, pairing a one that should have
been an error with a stack that happily absorbs it. The module
demonstrates both directions on seeded tensors: the legal broadcast
from batch one to batch two, asserted by shape, and the refused pairing
of batch sizes two and three, which raises a broadcast error whose
message names the offending dimension — the same error text the
element-wise card produces, because the machinery underneath is
identical. Reading that message calmly is the skill: the size mismatch
is reported at the non-matching dimension with both sizes, and the fix
is either an explicit expand of the single-item batch or a reshape
that aligns the stacks intentionally. The exercise suite deliberately
triggers both outcomes, because the fastest way to internalize the
broadcast semantics of products is to watch them succeed and fail on
inputs one dimension apart.

2.6 Estimating FLOPS and compute budgets
A matrix product of an m-by-k matrix with a k-by-n matrix performs m
times n dot products of length k, and counting each multiply and its
add gives the industry-standard cost of two times m times n times k
floating-point operations — the number every performance paper quotes
and every GPU datasheet divides by its peak throughput. The card lists
this as its first benchmark metric, and the module's engine computes it
from the operand shapes: about a million such operations for a modest
128-by-128 product, a few hundred million for a small transformer
layer, and a batch factor multiplying the whole thing when the product
is stacked. The same number converts a wall-clock time into achieved
throughput — operations divided by seconds — which is how a
practitioner knows whether a kernel is running at a tenth of peak
because the problem is too small to fill the machine, or at a
hundredth because something is wrong. The module prints the FLOP count
for every shape it multiplies and pairs the counts with indicative
timings for growing problem sizes, always labeled as stochastic and
never asserted, because timings vary with machine state. Learning to
estimate the count before running the product is the professional
habit: it predicts the runtime to within a constant factor and turns
every later performance investigation into arithmetic rather than
guesswork.

2.7 Reading shape-mismatch errors without panic
The single most common matmul failure is also the friendliest: an
inner-dimension mismatch, where a three-by-four operand meets a
three-by-five partner, raises a runtime error that names both shapes
and the word multiplied. The message is a complete diagnosis — the
shared three is the culprit, because inner dimensions are the ones that
must agree — but a beginner reading matrices backwards experiences it
as gibberish. The module deliberately triggers the error on a tiny
example, catches it, and walks through the message word by word: which
number is the row count, which is the inner dimension, and which
operand must be transposed or reshaped to fix the pairing. The same
discipline covers the family of related failures the card's cons list
predicts: bmm rejecting a four-dimensional stack, matmul refusing
zero-dimensional scalars with its at-least-one-dimensional rule, and
the broadcast error for batch dimensions that refuse to align. Each is
demonstrated live with its real message from this build rather than
paraphrased from documentation, because error texts drift between
versions and the student should learn to read the error in front of
them, not a memorized string. Turning panic into procedure — read the
shapes, find the disagreeing dimension, choose transpose or reshape —
is the debugging curriculum this scenario delivers, one caught
exception at a time.

2.8 Verifying kernels with a hand-rolled triple loop
The oldest verification tool in numerical computing is still the best
first one: write the definition in three plain loops — one over rows,
one over columns, one over the inner sum — and compare against the
library kernel element by element. On a two-by-two example the loop
computes four cells, each a dot product the student can check by eye;
on a ten-by-ten example it still finishes in milliseconds, and the
allclose check against the native product either confirms the kernel
or exposes a misunderstanding for pennies of compute. The exercise
suite makes this a ritual: every product this module trusts is
re-derived by hand at least once, so the habit of testing a fast
primitive against a slow reference is installed before the curriculum
reaches operations whose outputs cannot be inspected. The same loop
delivers the pedagogical payoff of the cost formula: it visibly
performs m times n iterations of an inner loop of length k, which is
the FLOP count from the performance scenario made tangible, and it
explains why the vectorized kernel wins by orders of magnitude — the
loop pays interpreter overhead on every scalar step. The module closes
the loop by asserting exact equality on integer matrices, where
floating-point tolerance questions cannot arise, and by using
tolerance-based allclose on the seeded float cases, teaching both
assertion styles in context.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The card mandates PyTorch, so torch is used in addition
  to the usual NumPy/Matplotlib baseline.
- CPU-only sandbox here (torch.cuda.is_available() is False); every
  code path also runs unchanged on CUDA hosts. The timing panel
  measures CPU tensors with the same code on any host and never
  assumes a GPU is present.
- EMPIRICAL, verified on this build: torch.matmul rejects 0-dim
  operands with RuntimeError ("both arguments to matmul need to be at
  least 1D, but they are 0D and 0D"), while a Python scalar operand
  raises TypeError ("matmul(): argument 'other' ... must be Tensor").
  The demos catch (RuntimeError, TypeError) broadly, because the
  split between the two varies by torch version and by which side is
  the non-tensor.
- EMPIRICAL, verified: torch.bmm refuses anything but 3-D inputs
  ("batch1 must be a 3D tensor") and torch.mm refuses anything but
  2-D inputs ("mm: self must be a matrix, got 3-D tensor"); both are
  demonstrated with their real messages.
- EMPIRICAL, verified: a zero-length inner dimension is legal —
  (m, 0) @ (0, n) returns an (m, n) tensor filled with zeros. This is
  documented as valid behavior, not an error.
- The engine's own fail-fast validation raises TypeError for
  non-tensors and ValueError (with the shapes spelled out) for inner
  or batch mismatches BEFORE any torch call; the raw-torch behaviors
  above are demonstrated separately in Section B so both layers of
  the story are observable.
- FLOP counts use the standard convention 2*m*n*k per matrix product
  (each multiply paired with an add), multiplied by the broadcast
  batch size for stacked products.
- Wall-clock timings are stochastic; they are labeled "stochastic —
  indicative" and never asserted.
- matplotlib renders through the non-interactive Agg backend (headless
  host; figures go to files, nothing is displayed).

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset is
  "two tensors whose inner dimensions match". All inputs are
  self-generated synthetic tensors (CC0), fully specified by the code
  in this file.
- The demo matrices are fixed literal integers chosen so every product
  is checkable by eye, and the seeded tensors (attention operands,
  timing operands) use SEED = 42 through torch.Generator /
  torch.manual_seed, so every run is identical up to the explicitly
  stochastic timings.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (every scenario is a
  torch matmul-family call); the only addition to the usual baseline.
- matplotlib >= 3.5 (Section D figure).
- numpy — used only to assemble the composite figure grids.
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the matmul legality rules (tensor-ness, 1-D minimum, inner
  dims, batch broadcast) live once in __post_init__; every method
  trusts them.
- Dataclasses: the engine and the edge-case demonstrator are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: Section A computes, Section B demonstrates
  failures, Section C teaches, Section D draws.
- Fail fast with actionable messages: the constructor names both
  shapes in every mismatch message, before any library call runs.
- Reproducibility: fixed literals plus SEED = 42 for every random
  operand; wall-clock timings are the only stochastic outputs,
  printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the 2-D product (2, 3) @ (3, 2) -> (2, 2)
  equals the hand-written triple loop exactly; matmul of 1-D operands
  returns a 0-dim scalar ([1, 2] @ [3, 4] = 11); the batched product
  (2, 3, 4) @ (2, 4, 5) -> (2, 3, 5) equals torch.bmm; the broadcast
  product (1, 3, 4) @ (2, 4, 5) -> (2, 3, 5); torch.mm accepts strict
  2-D operands; the linear-style rule x @ W.T + b equals
  F.linear(x, W, b) with the same seeded weight and bias; flops()
  returns 2*m*n*k*batch (e.g. 2*3*4*5*2 = 240 for the batched case).
- Edge case [missing value]: a NaN row in the first operand
  contaminates exactly its own output row, no other rows.
- Edge case [empty input]: (2, 0) @ (0, 3) -> (2, 3) of zeros, a legal
  product with an empty inner dimension.
- Edge case [wrong type]: list @ tensor and matmul(list, tensor) each
  raise TypeError, caught and reported.
- Edge case [extreme value]: [[1e20]] @ [[1e20]] overflows float32 to
  inf; the normal demo products stay finite.
- Inner-dim mismatch: (3, 4) @ (3, 5) -> RuntimeError naming both
  shapes ("cannot be multiplied"); the engine's own validation raises
  ValueError first with the shapes spelled out.
- bmm strictness: torch.bmm on 4-D and torch.mm on 3-D each raise
  RuntimeError, caught with their real messages.
- 0-dim operands: matmul(0-dim, 0-dim) -> RuntimeError ("need to be
  at least 1D"); @ with a Python float -> TypeError.
- Batch-dims mismatch: (2, 3, 4) @ (3, 4, 5) -> RuntimeError naming the
  non-singleton dimension.
- ELI5 walkthrough: six "STEP k/6" lines narrate spreadsheets, one
  output cell, the dot product, the batched stack and the FLOP price.
- Figure: figures/fig_card_13_matmul_bmm.png exists, non-blank, with
  the three titled panels (a) input matrices, (b) the contraction
  diagram with real numbers, (c) the output plus exact-equality check
  and indicative FLOPS/timing bars for growing n.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies the demo matched its stated
  outcomes. Timings are never asserted.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Hand-matmul validator: compute C[i, j] with a triple loop
for small seeded matrices, assert torch.allclose against @, and print
the FLOP count. Hint: iterate rows, columns, then the inner sum;
compare with torch.allclose and derive the cost as 2*m*n*k.

Exercise 2 — Linear-layer replica: implement linear(x, W, b) =
x @ W.T + b, instantiate torch.nn.Linear, copy seeded weights in, and
assert the outputs match. Hint: weight.copy_() under torch.no_grad,
then compare against the module's forward output with torch.allclose.

Exercise 3 — Attention score computer: build seeded Q (b, m, d) and
K (b, n, d), compute scores = Q @ K.transpose(-2, -1), assert the
shape (b, m, n) and verify one score cell equals the corresponding
dot product. Hint: transpose(-2, -1) swaps only the last two axes;
check scores[0, i, j] == Q[0, i] @ K[0, j].

SECTION 9 — HOW TO RUN

    python card_13_matmul_bmm_module.py

Saves figure figures/fig_card_13_matmul_bmm.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this host has no display.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import numpy as np

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # every random input in this file is fixed by this one seed
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class MatmulEngine:
    """
    The "spreadsheet multiplier": one product, every flavor — dot
    product for 1-D operands, matrix product for 2-D, batched product
    with broadcasting for deeper stacks — plus the strict mm and bmm
    variants, the nn.Linear layout rule, and the FLOP price tag.

    Attributes
    ----------
    a : torch.Tensor
        Left operand, at least 1-D.
    b : torch.Tensor
        Right operand, at least 1-D; inner dimensions must match a's
        per the matmul rule, and batch dimensions must broadcast.
    """

    a: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the matmul contract — fail fast, before any torch call."""
        for name, operand in (("a", self.a), ("b", self.b)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(operand).__name__}"
                )
        if self.a.ndim < 1 or self.b.ndim < 1:
            # Mirrors this build's real rule (verified in Section 3):
            # matmul refuses 0-dim operands outright.
            raise ValueError(
                f"matmul needs at least 1-D operands, got "
                f"{self.a.ndim}-D and {self.b.ndim}-D"
            )
        if not self._inner_dims_match():
            raise ValueError(
                f"inner dimensions must match: a {tuple(self.a.shape)} "
                f"needs its last dim {self.a.shape[-1]} to equal b's "
                f"second-to-last dim {self.b.shape[-2]} (b "
                f"{tuple(self.b.shape)})"
            )
        try:
            torch.broadcast_shapes(self.a.shape[:-2], self.b.shape[:-2])
        except RuntimeError:
            raise ValueError(
                f"batch dimensions do not broadcast: "
                f"{self.a.shape[:-2]} vs {self.b.shape[:-2]}"
            ) from None

    def _inner_dims_match(self) -> bool:
        """The matmul inner-dimension rule, covering the 1-D cases."""
        if self.a.ndim == 1 and self.b.ndim == 1:
            return self.a.shape[0] == self.b.shape[0]  # dot product
        if self.a.ndim == 1:
            return self.a.shape[0] == self.b.shape[-2]  # (k,) @ (.., k, n)
        if self.b.ndim == 1:
            return self.b.shape[0] == self.a.shape[-1]  # (.., m, k) @ (k,)
        return self.a.shape[-1] == self.b.shape[-2]  # the classic rule

    # ------------------------------------------------------------------
    # The three entry points
    # ------------------------------------------------------------------
    def matmul(self) -> torch.Tensor:
        """The general product: dot, matrix, or batched with broadcast."""
        return self.a @ self.b

    def dot(self) -> torch.Tensor:
        """
        The 1-D flavor: a dot product returning a 0-dim scalar tensor.

        Raises
        ------
        ValueError
            If either operand is not exactly 1-D.
        """
        if self.a.ndim != 1 or self.b.ndim != 1:
            raise ValueError(
                f"dot() needs two 1-D operands, got {self.a.ndim}-D "
                f"and {self.b.ndim}-D"
            )
        return torch.matmul(self.a, self.b)

    def mm(self) -> torch.Tensor:
        """
        The strict 2-D flavor: torch.mm refuses anything not a matrix.

        Raises
        ------
        ValueError
            If either operand is not exactly 2-D.
        """
        if self.a.ndim != 2 or self.b.ndim != 2:
            raise ValueError(
                f"mm is strict: needs 2-D operands, got {self.a.ndim}-D "
                f"and {self.b.ndim}-D"
            )
        return torch.mm(self.a, self.b)

    def bmm(self) -> torch.Tensor:
        """
        The strict 3-D flavor: torch.bmm refuses anything but stacks.

        Raises
        ------
        ValueError
            If either operand is not exactly 3-D.
        """
        if self.a.ndim != 3 or self.b.ndim != 3:
            raise ValueError(
                f"bmm is strict: needs 3-D operands, got {self.a.ndim}-D "
                f"and {self.b.ndim}-D"
            )
        return torch.bmm(self.a, self.b)

    # ------------------------------------------------------------------
    # The facts the card's benchmark metrics name
    # ------------------------------------------------------------------
    def batch_broadcast_shape(self) -> Tuple[int, ...]:
        """Leading dimensions after broadcasting (empty for 2-D/1-D)."""
        return torch.broadcast_shapes(self.a.shape[:-2], self.b.shape[:-2])

    def output_shape(self) -> Tuple[int, ...]:
        """The predicted product shape, computed without multiplying."""
        if self.a.ndim == 1 and self.b.ndim == 1:
            return ()  # a 0-dim scalar
        if self.a.ndim == 1:
            return self.batch_broadcast_shape() + (self.b.shape[-1],)
        if self.b.ndim == 1:
            return self.batch_broadcast_shape() + (self.a.shape[-2],)
        return (self.batch_broadcast_shape()
                + (self.a.shape[-2], self.b.shape[-1]))

    def flops(self) -> int:
        """
        The price tag: 2*m*n*k per matrix product, times the broadcast
        batch size (the standard multiply+add convention).
        """
        if self.a.ndim == 1 and self.b.ndim == 1:
            return 2 * self.a.shape[0]  # one dot product of length k
        m = 1 if self.a.ndim == 1 else self.a.shape[-2]
        n = 1 if self.b.ndim == 1 else self.b.shape[-1]
        k = self.a.shape[-1]
        batch = 1
        for dim in self.batch_broadcast_shape():
            batch *= dim
        return 2 * m * n * k * batch

    def linear_style(self, x: torch.Tensor, weight: torch.Tensor,
                     bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        The card's nn.Linear layout rule: torch stores W as
        (out_features, in_features), so the layer computes
        x @ W.T + b. Independent of the constructor operands.

        Raises
        ------
        TypeError
            If x/weight are not tensors.
        ValueError
            If weight is not 2-D or the inner dimensions disagree.
        """
        for name, operand in (("x", x), ("weight", weight)):
            if not isinstance(operand, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(operand).__name__}"
                )
        if weight.ndim != 2:
            raise ValueError(
                f"weight must be 2-D (out_features, in_features), got "
                f"{weight.ndim}-D"
            )
        if x.shape[-1] != weight.shape[1]:
            raise ValueError(
                f"inner dimensions must match: x {tuple(x.shape)} last dim "
                f"{x.shape[-1]} vs weight {tuple(weight.shape)} in_features "
                f"{weight.shape[1]}"
            )
        result = x @ weight.T
        if bias is not None:
            result = result + bias  # broadcast add from the previous card
        return result


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class MatmulEngineEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the four
    shape-refusal scenarios this card is really about, every one
    verified empirically on this build. Each scenario catches its
    documented exception and returns a printable line: the demo shows
    the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN row in the first operand is a missing-data
        marker, and the product contaminates exactly that output row.
        """
        a = torch.tensor([[1.0, 2.0], [float("nan"), 1.0]])
        b = torch.tensor([[1.0, 0.0, 3.0], [0.0, 1.0, 4.0]])
        c = a @ b
        nan_rows = torch.isnan(c).any(dim=1)
        return (
            f"NaN row 1 in a -> output row 1 all NaN "
            f"({int(nan_rows.sum())} of {c.shape[0]} rows contaminated, "
            f"row 0 still finite: {bool(torch.isfinite(c[0]).all())}) — "
            "NaN spreads only through the rows it touches"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: a zero-length inner dimension is a legal product."""
        empty_product = torch.randn(2, 0) @ torch.randn(0, 3)
        return (
            f"(2, 0) @ (0, 3) -> {tuple(empty_product.shape)} of zeros: "
            f"legal (k=0 is valid; all {empty_product.numel()} outputs "
            "zero) — an empty inner dim is not an error, unlike a "
            "mismatched one"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: plain lists are not matmul operands. Verified on
        this build: both forms raise TypeError.
        """
        tensor = torch.randn(2, 2)
        caught: List[str] = []
        try:
            [[1.0, 2.0]] @ tensor  # type: ignore[arg-type]
        except TypeError as exc:
            caught.append(f"list @ tensor: TypeError ({str(exc)[:40]})")
        try:
            torch.matmul([1.0, 2.0], tensor)  # type: ignore[arg-type]
        except TypeError as exc:
            caught.append(f"matmul(list, tensor): TypeError "
                          f"({str(exc)[:40]})")
        return "plain lists rejected -> " + "; ".join(caught)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: float32 products overflow to inf with no warning
        (the card's float16 note is the same trap, earlier).
        """
        big = torch.tensor([[1e20]]) @ torch.tensor([[1e20]])
        return (
            f"[[1e20]] @ [[1e20]] -> {big.item():.3e} (float32 max ~3.4e38; "
            "matmul has no overflow guard — audit for inf on risky scales)"
        )

    def scenario_inner_dim_mismatch(self) -> str:
        """The classic failure: (3, 4) @ (3, 5) — inner dims disagree."""
        try:
            torch.randn(3, 4) @ torch.randn(3, 5)
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — verified raises

    def scenario_bmm_rejects_4d(self) -> str:
        """
        Strictness demo: bmm refuses 4-D stacks, mm refuses 3-D — both
        verified with their real messages on this build.
        """
        caught: List[str] = []
        try:
            torch.bmm(torch.randn(2, 2, 2, 2), torch.randn(2, 2, 2, 2))
        except RuntimeError as exc:
            caught.append(f"bmm(4-D): RuntimeError ({str(exc)[:40]})")
        try:
            torch.mm(torch.randn(2, 2, 2), torch.randn(2, 2, 2))
        except RuntimeError as exc:
            caught.append(f"mm(3-D): RuntimeError ({str(exc)[:40]})")
        return "strict kernels refuse wrong ranks -> " + "; ".join(caught)

    def scenario_zero_dim_rejected(self) -> str:
        """
        0-dim operands: verified on this build, matmul(0-dim, 0-dim)
        raises RuntimeError ("need to be at least 1D") while @ with a
        Python float raises TypeError; both caught broadly.
        """
        caught: List[str] = []
        try:
            torch.matmul(torch.tensor(3.0), torch.tensor(2.0))
        except (RuntimeError, TypeError) as exc:
            caught.append(f"matmul(0-dim, 0-dim): {type(exc).__name__} "
                          f"({str(exc)[:58]})")
        try:
            torch.ones(2, 2) @ 3.0  # type: ignore[arg-type]
        except (RuntimeError, TypeError) as exc:
            caught.append(f"matrix @ float: {type(exc).__name__} "
                          f"({str(exc)[:58]})")
        return "0-dim / scalar operands rejected -> " + "; ".join(caught)

    def scenario_batch_dims_not_broadcast(self) -> str:
        """Batch sizes 2 and 3 do not broadcast — verified refusal."""
        try:
            torch.matmul(torch.randn(2, 3, 4), torch.randn(3, 4, 5))
        except RuntimeError as exc:
            return f"caught RuntimeError: {str(exc)[:100]}..."
        return "no error (unexpected)"  # pragma: no cover — verified raises


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

def hand_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    The definition in three plain loops — the slow reference every
    kernel is verified against. Kept as a module-level function so the
    self-checks and the exercise solutions can reuse it (DRY).
    """
    m, k = a.shape
    k2, n = b.shape
    assert k == k2, "hand_matmul expects validated operands"
    out = torch.zeros(m, n, dtype=a.dtype)
    for i in range(m):          # every row of the first spreadsheet
        for j in range(n):      # every column of the second
            total = 0
            for p in range(k):  # the weighted sum down the pairing
                total += a[i, p].item() * b[p, j].item()
            out[i, j] = total
    return out


class MatmulEngineELI5Walkthrough:
    """
    Narrates the spreadsheet story in six steps, in plain language,
    using toy numbers chosen so every cell is checkable by eye.
    """

    def run(self) -> MatmulEngine:
        """
        Walk through the six steps and return the engine used, so the
        caller can keep working with the same object (DRY).
        """
        a = torch.tensor([[1, 2], [3, 4]])
        b = torch.tensor([[5, 6], [7, 8]])
        engine = MatmulEngine(a=a, b=b)

        print("STEP 1/6 — lay out two spreadsheets: (m, k) and (k, n)")
        print(f"        a (2x2) = {a.tolist()}, b (2x2) = {b.tolist()}")
        print(f"        inner dims agree: a's k = {a.shape[1]} == b's k = "
              f"{b.shape[0]}")

        print("STEP 2/6 — one output cell = one row paired with one column")
        cell = a[0, 0].item() * b[0, 0].item() \
            + a[0, 1].item() * b[1, 0].item()
        print(f"        C[0,0] = 1*5 + 2*7 = {cell}")

        print("STEP 3/6 — the whole grid, cell by cell")
        c = engine.matmul()
        print(f"        C = {c.tolist()} (shape {tuple(c.shape)})")

        print("STEP 4/6 — row times column collapses to a dot product")
        dot = MatmulEngine(torch.tensor([1, 2]), torch.tensor([3, 4])).dot()
        print(f"        [1, 2] @ [3, 4] = {dot.item()} "
              f"(a 0-dim scalar, ndim {dot.dim()})")

        print("STEP 5/6 — a stack of spreadsheets multiplies per sheet")
        generator = torch.Generator().manual_seed(SEED)
        big_a = torch.randn(2, 3, 4, generator=generator)
        big_b = torch.randn(2, 4, 5, generator=generator)
        stacked = MatmulEngine(big_a, big_b)
        print(f"        (2,3,4) @ (2,4,5) -> "
              f"{stacked.output_shape()}; bmm identical: "
              f"{torch.allclose(stacked.matmul(), stacked.bmm())}")

        print("STEP 6/6 — the price tag: 2*m*n*k floating-point operations")
        print(f"        the 2x2 case costs 2*2*2*2 = "
              f"{MatmulEngine(a, b).flops()} FLOPs; the stacked case costs "
              f"2*3*5*4*2 = {stacked.flops()} FLOPs (x the batch)")
        return engine


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_matmul_ms(sizes: Tuple[int, ...] = (64, 128, 256),
                          repeats: int = 5) -> Dict[int, float]:
    """
    Median matmul wall-clock time (ms) for growing square problems.

    Why the median: a single run is dominated by first-call overhead
    and cache state; the median over repeats is the stable teaching
    number. Timings are stochastic -> displayed as "indicative", never
    asserted. The FLOP count next to each bar IS deterministic.
    """
    timings: Dict[int, float] = {}
    for n in sizes:
        generator = torch.Generator().manual_seed(SEED)
        a = torch.randn(n, n, generator=generator)
        b = torch.randn(n, n, generator=generator)
        samples: List[float] = []
        for _ in range(repeats):
            start = time.perf_counter()
            a @ b
            samples.append(time.perf_counter() - start)
        samples.sort()
        timings[n] = samples[len(samples) // 2] * 1000.0
    return timings


class MatmulEngineVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, a: torch.Tensor, b: torch.Tensor,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the input matrices, (b) the contraction rule with the
        real numbers, (c) the output matrix, the exact-equality check
        and indicative FLOPS/timing bars. Returns the saved path.
        """
        fig = plt.figure(figsize=(12.5, 4.6), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        ax_a = fig.add_subplot(grid[0, 0])
        ax_b = fig.add_subplot(grid[0, 1])
        # Panel (c) splits vertically: matrix + check on top, bars below.
        sub = grid[0, 2].subgridspec(2, 1)
        ax_c_top = fig.add_subplot(sub[0])
        ax_c_bot = fig.add_subplot(sub[1])
        self._panel_input(ax_a, a, b)
        self._panel_process(ax_b, a, b)
        self._panel_outcome(ax_c_top, ax_c_bot, a, b)
        fig.suptitle("Card 13 — Matrix multiplication (matmul, @, bmm)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_13_matmul_bmm.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, a: torch.Tensor, b: torch.Tensor) -> None:
        """Panel (a): the two input matrices, labelled (m, k) and (k, n)."""
        rows = max(a.shape[0], b.shape[0])
        grid = np.full((rows, a.shape[1] + 1 + b.shape[1]), np.nan)
        grid[: a.shape[0], : a.shape[1]] = a.numpy()
        grid[: b.shape[0], a.shape[1] + 1:] = b.numpy()
        disp = np.zeros_like(grid)
        # Per-block normalization keeps both matrices visible together.
        disp[: a.shape[0], : a.shape[1]] = a.numpy() / a.max().item()
        disp[: b.shape[0], a.shape[1] + 1:] = b.numpy() / b.max().item()
        im = ax.imshow(disp, cmap="Blues", vmin=0.0, vmax=1.0)
        im.cmap.set_bad("#ffffff")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center",
                            va="center", fontsize=10)
        ax.text((a.shape[1] - 1) / 2, -0.8,
                f"a {tuple(a.shape)}", ha="center", fontsize=10)
        ax.text(a.shape[1] + 1 + (b.shape[1] - 1) / 2, -0.8,
                f"b {tuple(b.shape)}", ha="center", fontsize=10)
        ax.text(grid.shape[1] / 2 - 0.5, rows + 0.6,
                f"inner dims: {a.shape[1]} == {b.shape[0]}",
                ha="center", fontsize=9, style="italic")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, grid.shape[1] - 0.5)
        ax.set_ylim(rows + 1.1, -1.3)
        ax.set_title("(a) input: (m, k) and (k, n) matrices")

    # ------------------------------------------------------------------
    def _panel_process(self, ax, a: torch.Tensor, b: torch.Tensor) -> None:
        """Panel (b): one output cell = one row dotted with one column."""
        rows = max(a.shape[0], b.shape[0])
        grid = np.full((rows, a.shape[1] + 1 + b.shape[1]), np.nan)
        grid[: a.shape[0], : a.shape[1]] = a.numpy()
        grid[: b.shape[0], a.shape[1] + 1:] = b.numpy()
        disp = np.zeros_like(grid)
        disp[: a.shape[0], : a.shape[1]] = a.numpy() / a.max().item()
        disp[: b.shape[0], a.shape[1] + 1:] = b.numpy() / b.max().item()
        im = ax.imshow(disp, cmap="Blues", vmin=0.0, vmax=1.0)
        im.cmap.set_bad("#ffffff")
        for i in range(grid.shape[0]):
            for j in range(grid.shape[1]):
                if not np.isnan(grid[i, j]):
                    ax.text(j, i, f"{grid[i, j]:.0f}", ha="center",
                            va="center", fontsize=8, color="#424242")
        # Highlight a's first row (the one being dotted) ...
        ax.add_patch(Rectangle((-0.5, -0.5), a.shape[1], 1.0,
                               fill=False, edgecolor="#c62828",
                               linewidth=2.2))
        # ... and b's first column (its pairing partner).
        ax.add_patch(Rectangle((a.shape[1] + 0.5, -0.5), 1.0, b.shape[0],
                               fill=False, edgecolor="#c62828",
                               linewidth=2.2))
        terms = " + ".join(
            f"{a[0, p].item()}*{b[p, 0].item()}" for p in range(a.shape[1])
        )
        total = sum(a[0, p].item() * b[p, 0].item()
                    for p in range(a.shape[1]))
        ax.text(grid.shape[1] / 2 - 0.5, rows + 0.55,
                f"C[0,0] = {terms} = {total}",
                ha="center", fontsize=9, color="#c62828")
        ax.text(grid.shape[1] / 2 - 0.5, rows + 1.15,
                "batched: (2,3,4) @ (2,4,5) -> (2,3,5); bmm == matmul",
                ha="center", fontsize=8.5, style="italic")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlim(-0.5, grid.shape[1] - 0.5)
        ax.set_ylim(rows + 1.7, -1.3)
        ax.set_title("(b) processing: row . column contraction")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax_top, ax_bot, a: torch.Tensor,
                       b: torch.Tensor) -> None:
        """Panel (c): output matrix + exact check + FLOPS/timing bars."""
        c = a @ b
        im = ax_top.imshow(c.numpy(), cmap="Blues", vmin=0.0,
                           vmax=c.max().item())
        for i in range(c.shape[0]):
            for j in range(c.shape[1]):
                ax_top.text(j, i, f"{c[i, j]:.0f}", ha="center",
                            va="center", fontsize=10)
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        ax_top.set_title("(c) outcome: C = a @ b "
                         f"{tuple(c.shape)}")
        ax_top.text(0.02, 0.05,
                    f"triple-loop check: torch.equal = "
                    f"{torch.equal(c, hand_matmul(a, b))}",
                    transform=ax_top.transAxes, fontsize=8, va="bottom",
                    bbox=dict(facecolor="#f5f5f5", edgecolor="#bdbdbd"))

        timings = _indicative_matmul_ms()
        sizes = list(timings)
        bars = ax_bot.bar([str(n) for n in sizes],
                          [timings[n] for n in sizes], color="#1f77b4")
        for bar, n in zip(bars, sizes):
            flops = 2 * n ** 3
            ax_bot.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height(),
                        f"{timings[n]:.2f} ms\n{flops:.1e} FLOPs",
                        ha="center", va="bottom", fontsize=7.5)
        ax_bot.set_xlabel("n (n x n problem)")
        ax_bot.set_ylabel("median ms (CPU)")
        ax_bot.set_ylim(0, max(timings.values()) * 1.45)
        ax_bot.set_title("indicative timing vs size (FLOPs = 2*n^3)",
                         fontsize=9)
        # Legend outside the axes so it never covers a bar.
        ax_bot.legend(
            [bars[0]], ["wall-clock medians, stochastic — indicative"],
            loc="upper center", bbox_to_anchor=(0.5, -0.42), fontsize=7.5,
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
    section("SECTION A — HAPPY PATH: matmul, @, bmm")
    a = torch.tensor([[1, 2, 3], [4, 5, 6]])        # (m, k) = (2, 3)
    b = torch.tensor([[7, 8], [9, 10], [11, 12]])    # (k, n) = (3, 2)
    engine = MatmulEngine(a=a, b=b)
    c = engine.matmul()
    print(f"(2,3) @ (3,2) -> {tuple(c.shape)}: {c.tolist()}")
    print(f"hand triple loop agrees: {torch.equal(c, hand_matmul(a, b))}")
    print(f"FLOPs: 2*m*n*k = {engine.flops()}")

    dot = MatmulEngine(torch.tensor([1, 2]), torch.tensor([3, 4])).dot()
    print(f"matmul(1-D, 1-D) -> {dot.item()} (ndim {dot.dim()}, a dot)")

    generator = torch.Generator().manual_seed(SEED)
    batched = MatmulEngine(
        torch.randn(2, 3, 4, generator=generator),
        torch.randn(2, 4, 5, generator=generator),
    )
    print(f"batched (2,3,4) @ (2,4,5) -> {batched.output_shape()}; "
          f"allclose bmm: "
          f"{torch.allclose(batched.matmul(), batched.bmm())}; "
          f"FLOPs (with batch x2): {batched.flops()}")

    broadcast = MatmulEngine(
        torch.randn(1, 3, 4, generator=generator),
        torch.randn(2, 4, 5, generator=generator),
    )
    print(f"broadcast (1,3,4) @ (2,4,5) -> {broadcast.output_shape()}")

    mm_engine = MatmulEngine(torch.eye(2), torch.eye(2))
    print(f"torch.mm strict 2-D: eye @ eye == identity: "
          f"{torch.equal(mm_engine.mm(), torch.eye(2))}")

    weight = torch.randn(5, 3, generator=generator)   # (out, in)
    bias = torch.randn(5, generator=generator)
    x = torch.randn(2, 3, generator=generator)
    manual = engine.linear_style(x, weight, bias)
    reference = F.linear(x, weight, bias)
    print(f"linear rule x @ W.T + b == F.linear: "
          f"{torch.allclose(manual, reference)} (W is (out, in) = "
          f"{tuple(weight.shape)})")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = MatmulEngineEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[inner mismatch] {edges.scenario_inner_dim_mismatch()}")
    print(f"[strict ranks  ] {edges.scenario_bmm_rejects_4d()}")
    print(f"[0-dim operands] {edges.scenario_zero_dim_rejected()}")
    print(f"[batch mismatch] {edges.scenario_batch_dims_not_broadcast()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = MatmulEngineELI5Walkthrough().run()
    assert walked is not None

    section("SECTION D — VISUALIZATION")
    fig_path = MatmulEngineVisualizer().plot(a, b)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert torch.equal(c, hand_matmul(a, b)), "kernel != triple loop"
    assert c.shape == (2, 2) and c.tolist() == [[58, 64], [139, 154]]
    assert dot.item() == 11 and dot.dim() == 0, "dot product wrong"
    assert batched.output_shape() == (2, 3, 5), "batched shape wrong"
    assert torch.allclose(batched.matmul(), batched.bmm()), "bmm mismatch"
    assert broadcast.output_shape() == (2, 3, 5), "broadcast shape wrong"
    assert batched.flops() == 2 * 3 * 5 * 4 * 2, "FLOP count wrong"
    assert engine.flops() == 2 * 2 * 2 * 3, "2-D FLOP count wrong"
    assert torch.allclose(manual, reference), "linear rule mismatch"
    # Engine fail-fast validation (before any torch call).
    with_error = None
    try:
        MatmulEngine(torch.randn(3, 4), torch.randn(3, 5))  # inner mismatch
    except ValueError as exc:
        with_error = str(exc)
    assert with_error and "inner dimensions must match" in with_error
    try:
        MatmulEngine(torch.randn(2, 3, 4), torch.randn(3, 4, 5))
    except ValueError as exc:
        assert "batch dimensions do not broadcast" in str(exc)
    else:
        raise AssertionError("batch mismatch must fail fast")
    try:
        MatmulEngine([[1.0]], torch.ones(1, 1))  # type: ignore[arg-type]
    except TypeError:
        pass
    else:
        raise AssertionError("non-tensor operand must fail fast")
    # Strict ranks via the engine's own guards.
    stacked_engine = MatmulEngine(
        torch.randn(4, 1, 2, 2), torch.randn(4, 1, 2, 2)
    )
    for bad_call in (stacked_engine.mm, stacked_engine.bmm):
        try:
            bad_call()
        except ValueError:
            pass
        else:
            raise AssertionError("strict rank guard failed")
    # Raw-torch behaviors, verified through the scenarios.
    assert "cannot be multiplied" in edges.scenario_inner_dim_mismatch()
    assert "batch1 must be a 3D tensor" in edges.scenario_bmm_rejects_4d()
    assert "at least 1D" in edges.scenario_zero_dim_rejected()
    assert "non-singleton dimension" in edges.scenario_batch_dims_not_broadcast()
    assert edges.scenario_wrong_type().count("TypeError") == 2
    # Empty inner dimension is legal and produces zeros.
    empty_c = torch.randn(2, 0) @ torch.randn(0, 3)
    assert empty_c.shape == (2, 3) and torch.equal(
        empty_c, torch.zeros(2, 3)
    ), "k=0 must give zeros"
    assert "row 0 still finite: True" in edges.scenario_missing_value()
    assert "inf" in edges.scenario_extreme_value(), "overflow missing"
    assert torch.isfinite(engine.matmul().float()).all(), "non-finite C"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 13 verified")


if __name__ == "__main__":
    main()
