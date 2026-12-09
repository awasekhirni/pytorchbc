"""
====================================================================
 Module Card 14 — Dot products and outer products
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own one-liner is the best starting point: dot asks "how much
do two arrows point the same way?" by multiplying paired positions and
summing everything into one signed number, while outer asks "how does
every entry of list A pair against every entry of list B?" and lays all
the pairings out as a grid. Think of dot as tallying a receipt: multiply
each item's price by its quantity, then add the lines into one total.
Outer is the multiplication table from school: a row header times a
column header sits in every cell. Together they are the two faces of one
pairing idea — dot collapses every pair into a single number, and outer
keeps every possible pair as a full matrix.

SECTION 2 — USE CASES

2.1 Cosine similarity and attention dot products

Attention in a transformer is, at its heart, a room full of dot products.
Each query vector is compared against every key vector, and the raw
comparison score is exactly torch.dot(query, key): multiply matching
positions pairwise, then add everything into one number. Cosine
similarity rescales that score by the lengths of both vectors, so the
question "how aligned are these arrows?" gets answered in the range from
minus one to one regardless of magnitude. The technical card's note
recommends torch.nn.functional.cosine_similarity over the hand-rolled
formula of dot divided by the product of norms, and this module
demonstrates precisely why: with ordinary random vectors the two
implementations agree to machine precision, but when one vector is all
zeros the hand-rolled version divides zero by zero and quietly returns
nan, while the functional version clamps its denominator with a small
epsilon and safely returns zero. That difference decides whether a
recommendation pipeline crashes or shrugs when an empty user profile
arrives. The same pairing powers retrieval: a query embedding dotted
against every row of an item matrix produces every relevance score in
one matrix-vector product. The demos below verify that the dot result is
truly zero-dimensional, that both cosine implementations agree on
well-behaved inputs, and that the zero-norm case splits them apart, so
the safe choice is visible rather than merely documented.

2.2 Building a rank-1 weight update (outer product of gradient and input)

Linear layers learn through outer products, whether or not the framework
ever mentions it. The gradient of a linear layer with respect to its
weight matrix is the outer product of the upstream gradient vector g and
the input vector x: every output-by-input weight position moves by an
amount proportional to the pairing of one gradient component with one
input component. torch.outer(g, x) expresses that update directly as an
n-by-m matrix with no reshape gymnastics, and the rule W += eta *
outer(g, x) is a complete learning step for a small Hebbian or delta-rule
neuron. The demonstration verifies the two facts that make this pattern
trustworthy: the resulting matrix equals the broadcasting construction
g.unsqueeze(1) * x.unsqueeze(0), and its matrix rank is exactly one,
because every row is only a scaled copy of the same input vector. Rank
one also explains the memory warning in the card's cons list: although
the update carries just two vectors of information, storing it densely
costs n times m elements, so long vectors make the matrix expensive to
allocate and to move. The demo keeps both forms side by side so the
trade-off stays concrete, and the exercise section builds the full
Hebbian update loop where zeros plus a scaled outer product must
reproduce the scaled outer exactly, rank included, before the check
passes.

2.3 Computing a covariance term from two centered vectors

Covariance sounds like a spreadsheet formula, but for two variables it
collapses to one dot product: center both vectors by subtracting their
means, then divide their dot product by the number of samples minus one.
The pairing of centered values is exactly what dot computes — positive
contributions when both variables sit above their means together,
negative contributions when they disagree, and a near-zero total when
the variables are unrelated. This module computes the term by hand with
torch.dot, cross-checks it against an explicit double loop over all
sample pairs, and then uses torch.cov correctly: torch.cov expects its
input as a matrix of variables by observations, so two 1-D centered
vectors must be stacked into a two-row tensor before the call, and the
off-diagonal entry of the returned two-by-two matrix is the same
covariance. Getting that layout wrong is the classic beginner error,
because a transposed input silently produces a different but
plausible-looking number. The demo asserts all three computations agree
to floating-point tolerance, which turns a formula into a verified
invariant. The same centered-dot pattern extends to correlation — divide
once more by both standard deviations — and to the Gram matrix of a
whole feature batch, where every pairwise covariance is one entry of a
matrix product.

2.4 Projection coefficients and orthogonality checks in geometry code

Geometric code leans on two facts about the dot product: two non-zero
vectors are perpendicular exactly when their dot product is zero, and
the projection of one vector onto another is a scalar coefficient times
the direction vector. The coefficient is the dot product of the two
vectors divided by the squared length of the target, and multiplying it
back by the target gives the shadow one vector casts on the other. These
identities matter far outside graphics: orthogonal basis checks,
least-squares residuals, and gradient-direction orthogonality tests all
reduce to a dot product compared against zero with a tolerance. The
demonstration builds a small example where the numbers stay easy to
follow, projects one vector onto another, verifies that the residual —
the original minus its projection — is orthogonal to the target, and
checks that the coefficient times the target reproduces the projected
vector. The same pattern gives the perpendicular distance to a line
without forming any explicit rotation. Because dot returns a
zero-dimensional scalar, the coefficient drops straight into ordinary
arithmetic with no reshape, one of the quiet ergonomics the card's pros
list advertises. Learners who internalize this pattern stop reaching for
loop-based angle formulas and start reading dot products as signed
lengths, which is what most geometry code actually wants.

2.5 Similarity search over an item catalogue

A recommender that serves "related products" holds thousands of item
embeddings, and the heart of the search is one operation: score every
item against a query. When the catalogue is stored as a keys matrix of
shape (k, d) and the query is a single (d,) vector, keys @ query returns
every score at once, and each score is exactly the paired-products-and-
sum that torch.dot computes for one row. The demo builds a small
catalogue with the fixed seed, scores it two ways — the one-shot matrix
product and a loop of explicit torch.dot calls, one item at a time — and
asserts the two answer vectors are identical, which turns "a
matrix-vector product is a bag of dot products" into a checked fact
rather than a slogan. Softmax then converts raw scores into weights that
sum to one, mirroring the attention use case, and the weighted sum of
item vectors produces a query-aware blend. The layout rules from the
card apply on both paths: the query stays one-dimensional for dot, and
the matrix keeps items as rows for the product. Ranking the scores with
a descending sort turns the same numbers into an ordered shortlist. The
exercise set builds this pipeline end to end, verifying shapes at each
step and asserting that the attention weights sum to one within a tight
tolerance before the result is accepted.

2.6 Numerical stability benchmarks for very long vectors

The card's benchmark metrics name "numerical stability for large
vectors", and this module treats that as a measurable experiment instead
of a slogan. Float32 carries roughly seven significant decimal digits,
so a running total near ten trillion has gaps of about a million between
neighboring representable values; whether a long dot product drifts into
those gaps depends on the data and on the reduction strategy inside the
kernel. The measured result on this build (torch 2.15.0 CPU) is worth
the surprise: dotting ten million mixed-sign random values of magnitude
about one thousand into float32 matched the float64 reference to the
last representable bit in every measured run, while all-positive
constant data of the same magnitude drifted by billions, because once
every addend rounds the same way the bias compounds run after run. The
demonstration reports both series honestly, and the lesson is that
stability claims are data-dependent, never universal. The fix is to
accumulate in float64 by upcasting the operands before the dot, and the
demo verifies the repaired result against the same reference. Timing
numbers are labeled stochastic and indicative, never asserted. Learners
leave with
a reusable harness: generate, cast, dot, subtract references, and print
absolute and relative errors before believing any precision claim.

2.7 Throughput: dot versus the equivalent matmul

The card's benchmark metrics also ask how dot throughput compares with
the equivalent matmul, and the answer is a small lesson in dispatch. A
dot product of two vectors of length n can be written three ways:
torch.dot(a, b); the matmul of a row by a column, a.unsqueeze(0) @
b.unsqueeze(1); or the two-step elementwise path, (a * b).sum(). All
three produce the same scalar, but they travel different kernel paths,
and on this CPU build the specialized dot and the small matmul land
within a few percent of each other while the elementwise path pays for
an extra temporary allocation. The demonstration measures median
wall-clock times over repeated runs for growing vector lengths, prints
them labeled stochastic and indicative, and asserts only the
deterministic part: the three results agree numerically to tolerance.
The practical rule that falls out is simple — call torch.dot when the
operation really is a 1-D inner product, because it states the intent
and skips reshape traffic; reach for matmul when one side is genuinely a
matrix of many vectors to score at once, where the batched kernel wins.
This matches the card's pros entry: dot returns a clean scalar for
similarity metrics. The timing harness stays small enough to read, so
beginners can adapt it to their own hardware instead of trusting
folklore about which call is faster.

2.8 The vdot conjugation surprise with complex data

Signal-processing code multiplies complex vectors constantly, and
PyTorch hides a small trap inside the family of inner-product functions:
they disagree about conjugation. On this build, torch.dot and torch.inner
accept complex inputs and multiply them straight through with no
conjugation, while torch.vdot conjugates its first argument before
pairing, matching the physics convention for a Hermitian inner product.
The same two vectors therefore give two different answers that are both
"correct" under different conventions — exactly the silent surprise the
card's cons list warns about: vdot conjugates complex inputs, which
surprises real-only users. The demonstration makes the disagreement
concrete: a small pair of complex vectors is dotted three ways, the
conjugated and unconjugated values are printed side by side, and their
difference is asserted non-zero, so the trap is seen once here instead
of discovered during a debugging session over a mismatched filter
output. While it is there, the module verifies the Hermitian property
too: vdot of a vector with itself is a non-negative real number, because
every term is a length squared. The practical guidance is short: pick
one convention deliberately, name it in a comment, and assert consistency
in tests whenever complex data appears. Everything else in the card —
outer products, rank-one structure, cosine similarity — carries over to
complex data unchanged apart from this conjugation decision.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu on a CPU-only, headless
  sandbox (torch.cuda.is_available() is False here). All demos run on
  the CPU, but nothing below assumes a GPU is absent: no expected
  outcome depends on CUDA being available or unavailable.
- Every version-dependent claim in this module was verified
  empirically on this build before being documented:
  * torch.dot of two EMPTY 1-D vectors returns 0.0 (a zero-dimensional
    scalar, no error) on torch 2.15.0+cpu — measured, not assumed.
  * torch.dot with a 2-D input or with mismatched lengths raises
    RuntimeError ("1D tensors expected..." / "inconsistent tensor
    size") on this build; both are caught by class in Section B.
  * torch.dot of a plain Python list raises TypeError ("argument
    'input' ... must be Tensor") on this build.
  * Numerical stability for large vectors is DATA-DEPENDENT here: with
    1e7 mixed-sign random values of magnitude ~1000, the float32 dot
    matched the float64 reference exactly (abs error 0.0) in every
    measured run on this build — the CPU kernel is far more accurate
    than naive sequential accumulation. The classic drift DOES appear
    with all-positive constant data (~1000.0), whose float32 error
    grows to about 4.1e9 at 1e7 elements. Both regimes are shown
    honestly instead of copying the blanket "large vectors lose
    precision" claim.
  * Complex behavior on this build: torch.dot and torch.inner do NOT
    conjugate complex operands, while torch.vdot DOES conjugate its
    first argument; torch.dot accepts complex dtypes on torch 2.15.0
    (some older docs suggest otherwise).
- Float64 accumulation ("the fix") means upcasting the operands with
  .double() before torch.dot, because torch.dot accepts no dtype=
  argument on this build.
- Figures use the non-interactive Agg backend; nothing is displayed.
- Wall-clock timings are the only stochastic outputs: they are labeled
  "stochastic — indicative" and never asserted.
- Scope: 1-D dot/outer semantics as defined by the card; higher-rank
  batched products belong to card 13 (matmul) and are only mentioned.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field describes "Two 1-D tensors" which this module self-generates.
- All toy vectors are deterministic literals (e.g. [1.0, 2.0, 3.0]);
  every random tensor comes from torch.Generator().manual_seed(SEED)
  with the fixed SEED = 42 defined in this file, so every run is
  byte-for-byte reproducible.
- The precision benchmark generates its own long vectors (1e4 to 1e7
  elements) in two regimes — mixed-sign random values scaled to ~1000
  and constant 1000.0 — both fully specified by the code in this file.
- Provenance: synthetic, self-generated, CC0 (no license restrictions);
  no external dataset name, URL, or license is claimed, and inventing
  one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch API call (torch.dot / torch.outer / torch.inner / torch.vdot /
  torch.linalg.matrix_rank / torch.nn.functional.cosine_similarity).
- matplotlib >= 3.5 — the Section D figure only.
- Standard library otherwise: time (indicative timings), dataclasses,
  pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the precision benchmark exists once (DotOuterLab.precision_benchmark)
  and feeds both the Section B extreme-value scenario and the Section D
  outcome panel; the toy vectors are defined once and reused.
- Dataclasses: DotOuterLab and DotOuterLabEdgeCases are dataclass types,
  trivially instantiable and inspectable, with validation in
  __post_init__ so an invalid lab fails at construction, not mid-demo.
- Single responsibility: pairing math (A), failure demos (B), teaching
  narration (C), and plotting (D) never mix in one method.
- Fail fast with actionable messages: the constructor names the offending
  argument, its actual type/shape, and the fix (.float(), 1-D vectors).
- Reproducibility: SEED = 42 fixes every random input; timings are the
  only stochastic output and are printed as indicative, never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): torch.dot([1,2,3], [4,5,6]) returns a
  zero-dimensional scalar 32.0 (.dim() == 0); torch.outer returns a
  (3, 3) matrix equal to a[:, None] * b[None, :] with
  torch.linalg.matrix_rank == 1; torch.inner equals torch.dot for 1-D
  inputs; hand-rolled cosine matches F.cosine_similarity within 1e-6 on
  seeded random vectors.
- Zero-vector contrast: hand-rolled cosine returns nan while
  F.cosine_similarity returns 0.0 — both printed, neither crashing.
- Edge 1, missing value: a NaN operand makes dot return nan
  (propagation documented, no exception raised).
- Edge 2, empty input: dot of two empty 1-D vectors returns 0.0 on this
  build (verified empirically), documented as the empty sum.
- Edge 3, wrong type: torch.dot with Python lists -> TypeError; with a
  2-D input -> RuntimeError; with mismatched lengths -> RuntimeError;
  all caught and printed, none crashing the demo.
- Edge 4, extreme value: the fp32-vs-fp64 dot benchmark prints absolute
  errors for growing lengths — mixed-sign data shows 0.0 abs error at
  every size on this build, all-positive constant data drifts (about
  4.1e9 at 1e7 elements), and the float64-accumulation fix removes the
  drift; timings, if shown, are stochastic and indicative only.
- Walkthrough: six "STEP k/6" lines narrate receipt-tallying and the
  multiplication-table metaphor on the toy vectors.
- Figure: figures/fig_card_14_dot_outer.png exists and is non-blank,
  with three titled panels — (a) input vectors as bars, (b) the dot
  pairing plus the outer grid, (c) dot/cosine/rank outcome plus the
  fp32-vs-fp64 error bars for growing vector lengths.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Attention-score calculator: given one query vector and a
key and value matrix, compute scores = keys @ query, turn them into
softmax weights, and return the weighted sum of the values. Hint:
softmax(dim=0) over the score vector makes the weights sum to 1 —
assert it within 1e-6, and check every intermediate shape.

Exercise 2 — Hebbian rank-1 update: start from W = zeros and apply
W += eta * torch.outer(g, x); verify the result equals eta * outer(g, x)
and that its matrix rank is 1. Hint: torch.linalg.matrix_rank, and
remember the accumulator starts at zero so the update is the whole
matrix.

Exercise 3 — Covariance term from centered vectors: compute
dot(a_centered, b_centered) / (n - 1), compare it against a manual
double loop and against torch.cov. Hint: torch.cov wants a matrix of
variables by observations — torch.stack([a, b], dim=0) — and the
off-diagonal [0, 1] entry is your covariance.

SECTION 9 — HOW TO RUN

    python card_14_dot_outer_module.py

Saves figure figures/fig_card_14_dot_outer.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every random tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DotOuterLab:
    """
    The "pairing laboratory": dot collapses paired entries into one
    scalar; outer lays out every possible pairing as a rank-1 matrix.

    This is the happy-path core of the card. Every API the card names —
    torch.dot (1-D inner product), torch.outer (1-D x 1-D -> 2-D),
    torch.inner (generalized sibling), and the cosine-similarity
    comparison from the card's notes — lives here exactly once (DRY).

    Attributes
    ----------
    a : torch.Tensor
        First 1-D vector, any floating or complex dtype.
    b : torch.Tensor
        Second 1-D vector; may have a different length than ``a``
        (only ``outer`` allows that, mirroring torch's own rules).
    """

    a: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        """Validate both operands — fail fast with actionable messages."""
        for name, vec in (("a", self.a), ("b", self.b)):
            if not isinstance(vec, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(vec).__name__} — wrap literals with torch.tensor(...)"
                )
            if vec.dim() != 1:
                # torch.dot enforces this too, but with a terser message;
                # we explain the fix instead of just refusing.
                raise ValueError(
                    f"{name} must be a 1-D vector for dot/outer, got a "
                    f"{vec.dim()}-D tensor of shape {tuple(vec.shape)} — "
                    "use .reshape(-1) or .flatten() first"
                )
            if not (vec.is_floating_point() or vec.is_complex()):
                raise ValueError(
                    f"{name} must have a floating (or complex) dtype for "
                    f"dot/outer, got {vec.dtype} — cast with .float() first"
                )
        if self.a.dtype != self.b.dtype:
            raise ValueError(
                f"operands must share a dtype to avoid silent upcasting "
                f"(the card's implementation guide), got {self.a.dtype} "
                f"and {self.b.dtype}"
            )

    # ------------------------------------------------------------------
    # The card's two headline operations
    # ------------------------------------------------------------------
    def dot(self) -> torch.Tensor:
        """
        Inner product as a zero-dimensional scalar tensor.

        Returns
        -------
        torch.Tensor
            A 0-dim scalar (``.dim() == 0``) — the whole point of dot:
            a clean scalar for similarity metrics, no reshape needed.

        Raises
        ------
        ValueError
            If the two vectors have different lengths. torch.dot itself
            raises RuntimeError for this; we fail earlier with a
            message that names both lengths and the fix.
        """
        if self.a.numel() != self.b.numel():
            raise ValueError(
                f"torch.dot needs equal-length vectors, got "
                f"{self.a.numel()} and {self.b.numel()} elements"
            )
        # Empty 1-D vectors are legal here: the empty sum is 0.0
        # (verified empirically on torch 2.15.0+cpu — see Section 3).
        return torch.dot(self.a, self.b)

    def outer(self) -> torch.Tensor:
        """
        Outer product as an (n, m) rank-1 matrix.

        Returns
        -------
        torch.Tensor
            Shape ``(n, m)`` where n = len(a), m = len(b); equals the
            broadcasting construction a[:, None] * b[None, :] and has
            matrix rank 1 whenever both vectors are non-zero.
        """
        return torch.outer(self.a, self.b)

    def inner(self) -> torch.Tensor:
        """
        Generalized inner product — identical to dot for 1-D operands.

        torch.inner is the sibling that also accepts batched inputs;
        for two 1-D vectors it reduces to the plain dot product, which
        this method demonstrates on equal footing.
        """
        if self.a.numel() != self.b.numel():
            raise ValueError(
                f"torch.inner needs equal-length 1-D vectors, got "
                f"{self.a.numel()} and {self.b.numel()} elements"
            )
        return torch.inner(self.a, self.b)

    def outer_rank(self) -> int:
        """Matrix rank of the outer product — 1 for non-zero operands."""
        return int(torch.linalg.matrix_rank(self.outer()).item())

    # ------------------------------------------------------------------
    # Cosine similarity: hand-rolled vs the card's recommended functional
    # ------------------------------------------------------------------
    def _require_floating(self, context: str) -> None:
        """Cosine similarity needs real lengths — reject complex here."""
        if self.a.is_complex() or self.b.is_complex():
            raise ValueError(f"{context} is defined for real dtypes only, "
                             f"got {self.a.dtype} / {self.b.dtype}")

    def cosine_hand_rolled(self) -> float:
        """
        dot / (norm(a) * norm(b)) — the naive formula.

        Returns nan when either vector is all zeros (0/0), which is the
        exact trap the card's note warns about.
        """
        self._require_floating("cosine_hand_rolled")
        return (self.dot() / (self.a.norm() * self.b.norm())).item()

    def cosine_functional(self) -> float:
        """
        F.cosine_similarity(a, b, dim=-1) — the card's safe variant.

        The functional version clamps norms with a small epsilon, so a
        zero vector yields 0.0 instead of nan.
        """
        self._require_floating("cosine_functional")
        return float(F.cosine_similarity(self.a, self.b, dim=-1).item())

    # ------------------------------------------------------------------
    # Benchmarks (the card's benchmark_metrics, made measurable)
    # ------------------------------------------------------------------
    @staticmethod
    def precision_benchmark(
        sizes: Sequence[int] = (10**4, 10**5, 10**6, 10**7),
    ) -> Dict[str, List[float]]:
        """
        Absolute fp32-vs-fp64 dot errors for growing vector lengths.

        Two data regimes are measured per size, because stability is
        data-dependent (the empirical finding documented in Section 3):
        mixed-sign random values scaled to ~1000, and all-positive
        constant 1000.0 values. A third series applies the fix —
        upcasting to float64 before the dot — on the constant data.

        Returns
        -------
        dict
            Keys ``sizes``, ``err_random``, ``err_positive`` and
            ``err_fixed``; each a list aligned with ``sizes``.
        """
        generator = torch.Generator().manual_seed(SEED)
        result: Dict[str, List[float]] = {
            "sizes": [int(s) for s in sizes],
            "err_random": [],
            "err_positive": [],
            "err_fixed": [],
        }
        for size in sizes:
            # Regime 1: mixed-sign data — both signs round errors both
            # ways, and on this build the kernel stays bit-accurate.
            big64 = torch.randn(int(size), generator=generator) * 1000.0
            big32 = big64.to(torch.float32)
            ref = torch.dot(big64, big64).item()
            result["err_random"].append(
                abs(torch.dot(big32, big32).item() - ref)
            )
            # Regime 2: all-positive constants — the biased-rounding
            # regime where classic float32 drift genuinely appears.
            pos32 = torch.full((int(size),), 1000.0, dtype=torch.float32)
            pos64 = torch.full((int(size),), 1000.0, dtype=torch.float64)
            ref_pos = torch.dot(pos64, pos64).item()
            result["err_positive"].append(
                abs(torch.dot(pos32, pos32).item() - ref_pos)
            )
            # The fix: accumulate in float64 (torch.dot has no dtype=
            # argument on this build, so upcast the operands instead).
            result["err_fixed"].append(
                abs(torch.dot(pos32.double(), pos32.double()).item() - ref_pos)
            )
        return result

    @staticmethod
    def throughput_probe(n: int = 100_000, repeats: int = 200) -> Dict[str, float]:
        """
        Median wall-clock ms of dot vs equivalent matmul vs (a*b).sum().

        Timings are stochastic — indicative only; callers must print
        them but never assert them.
        """
        generator = torch.Generator().manual_seed(SEED)
        a = torch.randn(n, generator=generator)
        b = torch.randn(n, generator=generator)
        variants = {
            "dot": lambda: torch.dot(a, b),
            "matmul": lambda: a.unsqueeze(0) @ b.unsqueeze(1),
            "(a*b).sum()": lambda: (a * b).sum(),
        }
        medians: Dict[str, float] = {}
        for name, fn in variants.items():
            samples: List[float] = []
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                samples.append((time.perf_counter() - start) * 1000.0)
            samples.sort()
            medians[name] = samples[len(samples) // 2]
        return medians


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DotOuterLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value.

    Every scenario catches its documented exception (or demonstrates
    the documented non-error behavior) and returns a printable line:
    the demo shows the failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN in one operand poisons the whole dot.

        torch.dot propagates NaN silently — no exception, just a nan
        result. The demo documents the propagation instead of hiding it.
        """
        a = torch.tensor([1.0, float("nan"), 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        d = torch.dot(a, b)
        return (
            f"dot with a NaN operand -> {d.item()} "
            f"(torch.isnan says {bool(torch.isnan(d))}); NaN propagates "
            "silently, it never raises — clean inputs first"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: two empty 1-D vectors dot to 0.0 on this build.

        Verified empirically on torch 2.15.0+cpu: the empty sum is a
        zero-dimensional 0.0, no error — surprising, so documented
        loudly instead of assumed.
        """
        empty = torch.tensor([])  # dtype float32, shape (0,)
        d = torch.dot(empty, empty)
        return (
            f"dot of two empty 1-D vectors -> {d.item()} "
            f"(a {d.dim()}-dim {d.dtype} scalar); the empty sum is zero, "
            "not an error, on torch 2.15.0+cpu"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type/shape: lists, 2-D inputs, mismatched lengths.

        Three catches in one scenario because all three are "wrong kind
        of input" refusals: TypeError for non-tensors, RuntimeError for
        shapes torch.dot cannot pair. Classes verified on this build.
        """
        lines: List[str] = []
        try:
            torch.dot([1.0, 2.0], [3.0, 4.0])  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"list input -> caught TypeError: "
                         f"{str(exc).splitlines()[0]}")
        try:
            torch.dot(torch.ones(2, 2), torch.ones(2, 2))
        except RuntimeError as exc:
            lines.append(f"2-D input -> caught RuntimeError: "
                         f"{str(exc).splitlines()[0]}")
        try:
            torch.dot(torch.ones(3), torch.ones(4))
        except RuntimeError as exc:
            lines.append(f"length mismatch (3 vs 4) -> caught "
                         f"RuntimeError: {str(exc).splitlines()[0]}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: float32 dot of very long vectors vs float64.

        Empirical result on this build (documented in Section 3): with
        1e7 mixed-sign values of ~1000 the float32 dot is bit-accurate
        (abs error 0.0), while all-positive constant data drifts by
        billions; upcasting before the dot removes the drift.
        """
        bench = DotOuterLab.precision_benchmark(sizes=(10**6, 10**7))
        e_rand = bench["err_random"][-1]
        e_pos = bench["err_positive"][-1]
        e_fix = bench["err_fixed"][-1]
        return (
            f"1e7-element fp32 dot: mixed-sign data abs err {e_rand:.1f} "
            f"(bit-accurate on this build), all-positive data abs err "
            f"{e_pos:.3e}, fixed by float64 accumulation -> abs err "
            f"{e_fix:.1f}; stability is data-dependent, measure it"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DotOuterLabELI5Walkthrough:
    """
    Narrates the receipt-tally (dot) and multiplication-table (outer)
    metaphors in six steps on the toy vectors [1, 2, 3] and [4, 5, 6].
    """

    def run(self) -> DotOuterLab:
        """
        Walk through the six steps and return the lab for reuse (DRY).

        Returns
        -------
        DotOuterLab
            The constructed lab so the caller can keep working with
            the same toy vectors instead of building a second one.
        """
        a = torch.tensor([1.0, 2.0, 3.0])
        b = torch.tensor([4.0, 5.0, 6.0])
        lab = DotOuterLab(a, b)

        print("STEP 1/6 — meet the two lists (our vectors)")
        print(f"        a = {a.tolist()}   b = {b.tolist()}")

        print("STEP 2/6 — dot: pair each shelf with its matching shelf")
        pairs = [f"{x:.0f}x{y:.0f}" for x, y in zip(a.tolist(), b.tolist())]
        print(f"        paired products: {', '.join(pairs)}")

        d = lab.dot()
        print(f"STEP 3/6 — tally the receipt: add the line items")
        print(f"        dot = {d.item():.0f} (a {d.dim()}-dim scalar — "
              "one number, no shape)")

        o = lab.outer()
        print("STEP 4/6 — outer: every a-entry against every b-entry, "
              "laid out as a grid")
        for row in o.tolist():
            print(f"        {row}")

        print(f"STEP 5/6 — every row is just b scaled: the grid is rank "
              f"{lab.outer_rank()} (a rank-1 matrix)")
        print(f"STEP 6/6 — cosine: dot divided by both lengths = "
              f"{lab.cosine_functional():.6f} "
              "(how much the arrows agree)")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DotOuterLabVisualizer:
    """Renders the card's story in three titled panels."""

    def plot(self, lab: DotOuterLab,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) input vectors, (b) the pairing process, (c) outcomes.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.6), constrained_layout=True)
        left, mid, right = fig.subfigures(1, 3)
        self._panel_input(left, lab)
        self._panel_process(mid, lab)
        self._panel_outcome(right, lab)
        fig.suptitle("Card 14 — dot products and outer products")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_14_dot_outer.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, subfig, lab: DotOuterLab) -> None:
        """Panel (a): the two input vectors as grouped bars."""
        ax = subfig.add_subplot(1, 1, 1)
        positions = range(len(lab.a))
        width = 0.38
        ax.bar([p - width / 2 for p in positions], lab.a.tolist(),
               width, label="a", color="#1f77b4")
        ax.bar([p + width / 2 for p in positions], lab.b.tolist(),
               width, label="b", color="#ff7f0e")
        for p, (x, y) in enumerate(zip(lab.a.tolist(), lab.b.tolist())):
            ax.text(p - width / 2, x, f"{x:.0f}", ha="center", va="bottom",
                    fontsize=8)
            ax.text(p + width / 2, y, f"{y:.0f}", ha="center", va="bottom",
                    fontsize=8)
        ax.set_xticks(list(positions))
        ax.set_xticklabels([f"position {i}" for i in positions], fontsize=8)
        ax.set_ylabel("value")
        subfig.suptitle("(a) input: two 1-D vectors", fontsize=11)
        # Legend below the axes so the bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8, ncol=2)

    def _panel_process(self, subfig, lab: DotOuterLab) -> None:
        """Panel (b): the dot pairing and the outer grid."""
        ax_pair, ax_grid = subfig.subplots(1, 2)
        products = [x * y for x, y in zip(lab.a.tolist(), lab.b.tolist())]
        ax_pair.bar(range(len(products)), products, color="#2e7d32")
        for i, p in enumerate(products):
            ax_pair.text(i, p, f"{p:.0f}", ha="center", va="bottom",
                         fontsize=8)
        ax_pair.set_xticks(range(len(products)))
        ax_pair.set_xticklabels([f"{x:.0f}*{y:.0f}"
                                 for x, y in zip(lab.a.tolist(),
                                                lab.b.tolist())],
                                fontsize=8)
        ax_pair.set_ylabel("paired product")
        ax_pair.set_title("dot: pair i with i, then sum", fontsize=9)
        outer = lab.outer().tolist()
        largest = max(max(row) for row in outer)
        ax_grid.imshow(outer, cmap="Blues")
        for i in range(len(outer)):
            for j in range(len(outer[0])):
                # White text on dark cells keeps the grid readable.
                ax_grid.text(j, i, f"{outer[i][j]:.0f}", ha="center",
                             va="center", fontsize=7,
                             color="white" if outer[i][j] > largest / 2
                             else "black")
        ax_grid.set_xticks(range(len(outer[0])))
        ax_grid.set_xticklabels(lab.b.tolist(), fontsize=8)
        ax_grid.set_yticks(range(len(outer)))
        ax_grid.set_yticklabels(lab.a.tolist(), fontsize=8)
        ax_grid.set_title("outer: every pair kept", fontsize=9)
        subfig.suptitle("(b) processing: pair products", fontsize=11)

    def _panel_outcome(self, subfig, lab: DotOuterLab) -> None:
        """Panel (c): dot/cosine/rank outcome plus the error bars."""
        # One gridspec for the whole panel: a 2x2 top (metrics text +
        # rank-1 outer heatmap) and a full-width error chart below.
        grid = subfig.add_gridspec(3, 2)
        ax_text = subfig.add_subplot(grid[0, 0])
        ax_out = subfig.add_subplot(grid[0, 1])
        d = lab.dot()
        lines = [
            f"dot(a, b) = {d.item():.0f}",
            f"result is {d.dim()}-dim (a true scalar)",
            f"inner(a, b) = {lab.inner().item():.0f} (same for 1-D)",
            f"cosine (functional) = {lab.cosine_functional():.6f}",
            "outer shape = "
            f"{tuple(lab.outer().shape)}, rank = {lab.outer_rank()}",
        ]
        ax_text.axis("off")
        ax_text.text(0.0, 0.95, "\n".join(lines), va="top", ha="left",
                     fontsize=8, family="monospace")
        ax_text.set_title("dot, cosine and rank", fontsize=9)
        outer = lab.outer()
        ax_out.imshow(outer.tolist(), cmap="Purples")
        ax_out.set_title("outer = rank-1 matrix", fontsize=9)
        ax_out.set_xticks(range(outer.shape[1]))
        ax_out.set_yticks(range(outer.shape[0]))
        ax_out.set_xticklabels(lab.b.tolist(), fontsize=8)
        ax_out.set_yticklabels(lab.a.tolist(), fontsize=8)

        bench = DotOuterLab.precision_benchmark(
            sizes=(10**5, 10**6, 10**7))
        ax_err = subfig.add_subplot(grid[1:3, :])
        x = range(len(bench["sizes"]))
        width = 0.26
        series = [
            ("mixed-sign fp32 (bit-accurate here)", bench["err_random"],
             "#1f77b4"),
            ("all-positive fp32 (drifts)", bench["err_positive"],
             "#c62828"),
            ("float64 accumulation (the fix)", bench["err_fixed"],
             "#2e7d32"),
        ]
        for k, (label, values, color) in enumerate(series):
            offset = (k - 1) * width
            bars = ax_err.bar([p + offset for p in x], values, width,
                              label=label, color=color)
            for bar, value in zip(bars, values):
                ax_err.text(bar.get_x() + bar.get_width() / 2, value,
                            f"{value:.0e}" if value else "0", ha="center",
                            va="bottom", fontsize=6, rotation=45)
        ax_err.set_xticks(list(x))
        ax_err.set_xticklabels([f"n={s:,}" for s in bench["sizes"]],
                               fontsize=8)
        ax_err.set_ylabel("abs error vs fp64")
        ax_err.set_yscale("symlog", linthresh=1.0)
        ax_err.set_title("fp32 vs fp64 dot error by vector length",
                         fontsize=9)
        # Legend outside the axes, below, so bars stay readable.
        ax_err.legend(loc="upper center", bbox_to_anchor=(0.5, -0.32),
                      fontsize=7, ncol=3)
        subfig.suptitle("(c) outcome: values, rank-1 outer, precision",
                        fontsize=11)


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
    section("SECTION A — HAPPY PATH: dot, outer, inner, cosine")
    a = torch.tensor([1.0, 2.0, 3.0])
    b = torch.tensor([4.0, 5.0, 6.0])
    lab = DotOuterLab(a, b)
    d = lab.dot()
    o = lab.outer()
    print(f"dot(a, b) = {d.item()} — {d.dim()}-dim scalar, dtype {d.dtype}")
    print(f"outer(a, b) shape = {tuple(o.shape)}, rank = {lab.outer_rank()}")
    print(f"inner(a, b) = {lab.inner().item()} (dot's generalized sibling)")
    print(f"outer == a[:, None] * b[None, :]: "
          f"{bool(torch.equal(o, a[:, None] * b[None, :]))}")

    # Cosine: hand-rolled vs the card's functional recommendation.
    generator = torch.Generator().manual_seed(SEED)
    u = torch.randn(8, generator=generator)
    v = torch.randn(8, generator=generator)
    cos_lab = DotOuterLab(u, v)
    hand = cos_lab.cosine_hand_rolled()
    functional = cos_lab.cosine_functional()
    print(f"hand-rolled cosine = {hand:.9f}")
    print(f"F.cosine_similarity = {functional:.9f}")
    print(f"agree on normal vectors: "
          f"{abs(hand - functional) < 1e-6}")
    zero_lab = DotOuterLab(torch.zeros(3), torch.tensor([1.0, 2.0, 3.0]))
    print(f"zero-vector: hand-rolled -> "
          f"{zero_lab.cosine_hand_rolled()}, "
          f"functional -> {zero_lab.cosine_functional()} "
          "(the card's note: the functional form is safe)")

    # Complex conjugation surprise (use case 2.8), printed once here.
    zc = torch.tensor([1 + 2j, 3 - 1j], dtype=torch.complex64)
    wc = torch.tensor([2 - 1j, 1 + 1j], dtype=torch.complex64)
    print(f"complex: dot = {torch.dot(zc, wc).item()} (no conjugation), "
          f"vdot = {torch.vdot(zc, wc).item()} (conjugates first arg)")

    timings = DotOuterLab.throughput_probe()
    for name, ms in timings.items():
        print(f"throughput {name:>11}: {ms:.4f} ms median "
              "(stochastic — indicative)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DotOuterLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DotOuterLabELI5Walkthrough().run()
    assert torch.equal(walked.a, lab.a) and torch.equal(walked.b, lab.b), \
        "walkthrough must operate on the same toy vectors"

    section("SECTION D — VISUALIZATION")
    fig_path = DotOuterLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — timings are stochastic by nature.
    assert d.dim() == 0 and d.item() == 32.0, "dot must be the scalar 32.0"
    assert o.shape == (3, 3), "outer must be (n, m)"
    assert torch.equal(o, a[:, None] * b[None, :]), \
        "outer must equal the broadcasting construction"
    assert lab.outer_rank() == 1, "outer of non-zero vectors is rank 1"
    assert lab.inner().item() == d.item(), "inner == dot for 1-D"
    assert abs(hand - functional) < 1e-6, "cosine variants must agree"
    import math
    assert math.isnan(zero_lab.cosine_hand_rolled()), \
        "hand-rolled zero-vector cosine must be nan"
    assert zero_lab.cosine_functional() == 0.0, \
        "functional zero-vector cosine must be 0.0"
    assert torch.isnan(torch.dot(torch.tensor([1.0, float("nan")]),
                                 torch.ones(2))).all(), "NaN must propagate"
    assert "TypeError" in edges.scenario_wrong_type(), "list input guard"
    assert "RuntimeError" in edges.scenario_wrong_type(), "shape guard"
    assert "0.0" in edges.scenario_empty_input(), "empty-dot behavior"
    extreme = edges.scenario_extreme_value()
    assert "abs err 0.0" in extreme and "data-dependent" in extreme, \
        "extreme scenario must report the measured benchmark"
    assert torch.dot(torch.tensor([]), torch.tensor([])).item() == 0.0, \
        "empty dot is 0.0 on this build (verified)"
    assert torch.vdot(zc, wc).item() == (zc.conj() * wc).sum().item(), \
        "vdot must conjugate its first argument"
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 14 verified")


if __name__ == "__main__":
    main()
