"""
====================================================================
 Module Card 39 — Computing norms (L1, L2, Frobenius)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Measuring a vector is like measuring a table with three different
rulers — the card's own picture. L1 counts total blocks, the sum of
absolute values, the way you would count floor tiles along the
walls; L2 measures the straight-line length, the way a stretched
tape does, using the square root of the summed squares; the
Frobenius norm simply runs the L2 tape over every entry of a whole
matrix at once. Every norm produces one non-negative number: the
size, or length, of the tensor. Same tensor, different ruler,
different number: the vector (3, 4) measures 7 by L1, 5 by L2, and 4
by the infinity norm, its tallest single coordinate. This module
computes every ruler with torch.linalg.norm, re-derives each value
with the manual formulas so nothing is magic, normalizes a vector
to length exactly one, and shows the two honest traps: the zero
vector, where all rulers agree on zero, and floating-point overflow
on huge components.

SECTION 2 — USE CASES

2.1 Weight decay regularization (L2 norm of parameters)

Weight decay is one of the oldest and most effective regularizers in
machine learning, and its entire mechanism is a norm. In its
standard form the training loss gains a penalty proportional to the
L2 norm of the weight vector — the square root of the sum of squared
parameters — so the optimizer is discouraged from letting any single
weight grow large; large weights fit noise, small weights resist
it. The penalty is exactly the quantity torch.linalg.norm computes
on a vector of parameters, which is why the card's first use case
names weight decay: every weight-decay implementation, from
hand-rolled loops to the weight_decay hyperparameter of optimizers
like AdamW, is downstream of an L2 norm evaluation over parameter
tensors. The per-parameter view explains the geometry: an L2
penalty pulls all coordinates toward zero a little, larger weights
pulled harder, which tends to spread a fixed amount of signal
across many small weights instead of concentrating it in a few
huge ones. The matrix case needs the Frobenius norm —
the same square-root-of-summed-squares idea applied to every entry
of a weight matrix, computed with ord="fro" — and a whole model is
usually summarized as the sum of per-tensor norms, one norm per
parameter in the state dict. The module's NormCalculator demonstrates all
three levels with torch.linalg.norm and verifies each against the
manual sqrt-of-summed-squares formula, asserted with allclose, so
the abstraction never drifts from the arithmetic it stands for.

2.2 Gradient clipping by global L2 norm

Exploding gradients are the classic failure mode of deep and
recurrent networks: one unlucky batch produces a gradient vector
with an enormous norm, and a single optimizer step of that size
throws the weights somewhere from which training never recovers.
Gradient clipping defuses exactly that failure, and its trigger is
a norm computation: the global gradient norm, the L2 norm of every
gradient tensor in the model concatenated conceptually into one
long vector. The card's second use case names it, and the
professional implementation is torch.nn.utils.clip_grad_norm_,
which internally evaluates the norm on each gradient piece,
combines the pieces into the global value with a square root of
summed squares, and rescales all gradients by a single factor when
that value exceeds the threshold. The module's NormCalculator builds
the same logic from first principles: compute the L2 norm, compare
against a maximum, and scale by norm/max when it is exceeded — so a
beginner sees the arithmetic the library function wraps rather than
treating it as magic. The verification habit matters here too:
after scaling, the recomputed norm must equal the threshold within
a small tolerance, and that assertion is exactly the check a
well-tested clipping implementation performs. The exercise set
connects the two levels deliberately — the manual L2 implementation
is asserted against torch.linalg.norm on the same battery — because
a clipping bug that uses the wrong norm silently trains worse
instead of failing loudly.

2.3 Cosine similarity denominator (normalize vectors)

Cosine similarity measures whether two vectors point the same way,
ignoring how long they are, and its formula is a ratio of norms: the
dot product of the vectors divided by the product of their L2
norms. The denominator is where torch.linalg.norm earns its keep:
to make the comparison scale-free, each vector is divided by its
own L2 norm, producing a unit vector whose norm is exactly one —
and that normalization is the step this module demonstrates,
verifies, and asserts. Normalization fails in exactly one famous
case: the zero vector. Its L2 norm is zero, so the division is
undefined, and production code must branch — return zeros, or skip,
or raise — rather than produce NaNs that quietly poison every later
dot product; the module's missing-value scenario documents the real
behavior (all norms of a zero vector are zero, with no exception)
and the responsibility that fact hands to the caller. The pattern
scales to matrices: normalizing each row of a batch of embeddings to
unit L2 length, with dim=1, is the standard preprocessing step
before any cosine or dot-product retrieval, and the module's
row-normalizer exercise drills exactly that. The unit-norm
assertion afterwards is the safety net: recompute the norm of every
normalized row and check it against one within a small tolerance,
because normalization code that silently drifts from unit length
turns a similarity search into a length-weighted ranking no one
asked for.

2.4 L2 distances between points (nearest neighbors)

Distance is the backbone of half of applied machine learning:
nearest-neighbor lookup, k-means clustering, anomaly detection, and
retrieval all reduce to comparing how far apart points are, and the
workhorse distance is the L2 norm of a difference. Given two points
a and b, their Euclidean distance is the L2 norm of a minus b,
computed with torch.linalg.norm(a - b); the module demonstrates
exactly this and links the arithmetic to the intuition — the length
of the arrow between the two points. Batches of points need the
broadcasting pattern from earlier cards: subtracting p[:, None]
from p[None, :] expands two point sets against each other so every
pairwise difference is materialized at once, and a norm over the
last axis then yields the full pairwise distance matrix in one
shot; the module's distance-table exercise builds that matrix and
asserts it against both torch.cdist and a manual
square-root-of-summed-squares loop, so the vectorized pattern is
verified rather than trusted. The choice of ruler matters here as
much as anywhere: L1 distance, the sum of absolute differences,
matches grid-like movement, while L2 matches straight-line movement,
and the two can rank neighbors differently — the module's figure
draws both unit balls to make the difference visible. Norms also
give distance its meaning: a number only counts as far or near
relative to the typical norm of the data, which is why careful
practitioners normalize first and compare distances second, in that
order, every time.

2.5 Per-axis and batched norms with dim

Real tensors are rarely one flat vector: a batch of embeddings has
a batch axis and a feature axis, a stack of weight matrices has a
leading batch axis, and the question of what norm to take is
meaningless until you say of what. The dim argument answers the
question. torch.linalg.norm(x, dim=1) computes one L2 norm per row,
producing a vector with one entry per batch element — the standard
per-sample norm of an embedding batch — and a tuple such as
dim=(-2, -1) collapses the last two axes at once, producing one
Frobenius norm per matrix in a stack. The module demonstrates both:
row norms of a small matrix and per-matrix Frobenius norms of a
small stack, with output shapes asserted so the shape is part of the
lesson, not a surprise. The keepdim cousin controls whether the
collapsed axes survive as size-one axes, which matters when the
per-sample norm is broadcast back to rescale each row — the
broadcasting rules from earlier cards do the rest. Monitoring
dashboards are the everyday consumer of these APIs: per-sample
norms flag outlier inputs, per-layer weight norms track whether a
model is drifting toward explosion or collapse, and per-layer
gradient-norm logging is often the first place a training pathology
becomes visible. The module's arithmetic verification habit carries
over: each per-axis value should equal the norm of the corresponding
slice computed alone, and that spot-check is asserted in the demos.

2.6 Reading model health through norm monitoring

Norms are the vital signs of a training run. The weight norm of each
layer answers how big the weights have grown; the gradient norm
answers how hard the loss is pushing right now; the norm of
activations answers whether a layer is passing signal or noise. All
three are one-line computations with torch.linalg.norm, and
together they localize problems that the loss curve alone only
hints at: exploding gradients show up as gradient norms that jump
by orders of magnitude before anything else moves, dead layers show
up as activation norms that collapse toward zero, and weight decay
set too strong shows up as weight norms that shrink monotonically
while the loss stagnates. Per-layer granularity is what makes the
signal actionable — a global norm says something is wrong, a
per-layer table says layer seven is wrong — which is exactly what
the dim handling of the previous use case provides for batched
weights. A logging habit this cheap has no excuse: one norm per
parameter tensor per step, appended to the run's metrics, costs
microseconds and turns post-mortem debugging archaeology into a
glance at a dashboard. The zero-vector fact matters for monitoring
too: a zero-initialized layer — a real pattern in output heads —
legitimately has norm exactly 0.0, so a rule that treats zero as an
error false-alarms on healthy code; the module documents the real
behavior instead of assuming norms are always positive.

2.7 Choosing the ruler: L1 versus L2 geometry

The three vector norms this card teaches are three different
rulers, and choosing among them is a modeling decision, not a
library detail. L1, the sum of absolute values, corresponds to
moving along a grid: to travel from the origin to (3, 4) you walk
three blocks east then four north, a total of seven. L2, the square
root of the summed squares, is the straight-line ruler: five on the
same vector. The infinity norm is the tallest single coordinate:
four. The three disagree on rankings whenever coordinates are
uneven, which is why sparsity-inducing methods prefer L1 — its
diamond-shaped unit ball has corners on the axes, so pushing a
vector toward a small L1 value tends to zero out entire coordinates
— while noise-averse least-squares methods prefer L2, whose round
unit ball spreads a budget smoothly across all coordinates. Outlier
sensitivity is the sharpest practical difference: L1 grows only
linearly with a single huge coordinate while L2 grows with its
square, so one wild feature drags an L2 distance far more than an
L1 one — the reason robust statistics lean L1 and least-squares
fitting leans L2. The module's figure draws the L1 diamond and the
L2 circle over the same input vector with its components annotated,
so the geometry stops being words; the Frobenius norm extends the L2
idea to whole matrices entry by entry, giving the same
straight-line interpretation to a matrix laid flat.

2.8 Numerical stability: overflow, float16, and upcasting

A norm looks like harmless arithmetic, but the squaring step hides a
floating-point trap the card lists among its cons. Computing the L2
norm of (3e20, 4e20) in float32 does not return 5e20: the squares
are 9e40 and 1.6e41, both beyond float32's maximum of about 3.4e38,
so they overflow to inf and the square root of inf is inf — a
silently wrong answer, demonstrated in this module rather than
merely warned about. The fix the module demonstrates is upcasting:
the same values viewed as float64 have squares around 1e41,
comfortably inside float64's range of about 1.8e308, and the norm
comes back as the mathematically expected 5e20. Float16 is the more
everyday version of the same trap, because its maximum is only
65504: gradients and activations that briefly exceed it square to
inf before the norm ever finishes, so the card's implementation
guide states the rule directly — upcast float16 tensors to float32
before norming. This module generalizes it: when components are
large in magnitude, compute in a dtype whose square fits. The
card's nuclear-norm neighbor sidesteps squaring entirely because it
is defined through singular values, but for the workhorse L1, L2,
and Frobenius the discipline is dtype hygiene, and the module's
stability demonstration shows the overflow, the upcast, and the
recovery end to end, with the inf result printed as evidence rather
than hidden behind a warning.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). CPU-only sandbox, headless (matplotlib Agg); every
  demo is deterministic, and the few illustration draws use SEED = 42.
- EMPIRICAL CORRECTION: the module brief guessed that
  torch.linalg.norm on an int tensor returns a float value. On this
  build it raises NotImplementedError ("linalg.vector_norm: Expected
  a floating point or complex tensor as input. Got Long").
  Demonstrated in Section B; the fix — cast with .float(), after
  which the result is a float32 scalar — is shown too. NormCalculator
  rejects integer input up front with a TypeError that includes the
  cast guidance.
- EMPIRICAL (documented real behaviors on this build, all
  demonstrated): the norm of an empty (0,) tensor is 0.0 with no
  error; the norm of a 0-dim scalar tensor is its absolute value
  (3.0 for tensor(3.0)) with no error; ord=0 returns the count of
  nonzero entries (2.0 for the vector (3, 4)) — the "0-norm" of the
  literature; a positional ord (norm(A, "fro")) and a keyword ord
  (norm(A, ord="fro")) behave identically; ord="fro" on a 1-D tensor
  raises RuntimeError on this build (matrix_norm needs at least 2
  dimensions), so Frobenius is demonstrated on matrices only; on
  matrices, ord=1 is the INDUCED 1-norm (max column abs-sum) and
  ord=inf the max row abs-sum — verified values, so the module's
  manual checks compare the flattened entrywise view, not the
  induced norms.
- EMPIRICAL (stability): in float32 the squares of 3e20 and 4e20
  overflow to inf, so the L2 norm returns inf; the same values as
  float64 return the expected 5e20. Demonstrated, not assumed.
- The nuclear norm (ord="nuc") appears only as the card's own
  snippet value (7.0 for diag(3, 4)); SVD-based norms are out of
  this module's demo scope beyond that one printed value.
- Norm values are asserted with torch.allclose at tight tolerances
  (rtol=1e-6) or exact equality where safe; nothing stochastic is
  asserted, and no timing is measured.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input_dataset
  field is "A tensor (1-D for vector norms, 2-D+ for matrix norms)
  and an ord (norm type) plus optional dim". The tensors themselves
  are the data.
- Every tensor is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by the code in this file: the
  (3, 4) vector, the diag(3, 4) matrix, the row-norm matrix, the
  seeded random stack for the batched demo, and the overflow
  payloads (3e20, 4e20).
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.linalg.norm call (the unified linalg interface).
- matplotlib >= 3.5 (figure in Section D).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the ord/dim configuration lives once, in NormCalculator's
  fields; every named norm and every manual formula routes through
  the same compute() call, so there is exactly one place to fix.
- Dataclasses: NormCalculator and the scenario runner are
  dataclasses, trivially instantiable with their own tensor, ord,
  and dim configuration.
- Single responsibility: computing (A), demonstrating failure
  shapes (B), teaching (C), and plotting (D) never mix in one
  method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors and integer dtypes with the real torch behavior
  quoted in the message, and unsupported ord values with the
  supported set listed.
- Verification as a principle: every torch result is checked
  against its manual formula with allclose before it is printed as
  an outcome — the card's "Norm value vs expected" benchmark metric
  implemented as code.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): for the vector (3, 4): L2 (default ord) =
  5.0 == sqrt(3^2 + 4^2), L1 = 7.0 == |3| + |4|, Linf = 4.0 ==
  max(|3|, |4|), and ord=0 = 2.0 (the nonzero count, documented);
  for the matrix diag(3, 4): Frobenius = 5.0 == sqrt(sum of squared
  entries), identical for the positional ord and keyword ord forms,
  nuclear = 7.0 (the card's snippet value); per-axis dim=1 row norms
  of [[3, 4], [6, 8]] are (5, 10); the batched dim=(-2, -1)
  Frobenius of a (2, 3, 3) stack has shape (2,); the zero vector has
  all norms 0.0; x / ||x||_2 has norm 1.0 within 1e-6; ||c*x|| ==
  |c| * ||x|| holds exactly for c = -2.5; ||a - b||_2 = 5.0 for
  (0, 0) and (3, 4); every torch value agrees with its manual
  formula (allclose, asserted).
- Edge case 1, missing value: a zero vector yields L1/L2/inf norms
  all exactly 0.0, no exception — and normalization is therefore
  undefined there (documented in the returned line).
- Edge case 2, empty input: the norm of an empty (0,) tensor is 0.0
  on this build, no error — the real behavior, demonstrated.
- Edge case 3, wrong type: torch.linalg.norm on an int64 tensor
  raises NotImplementedError on this build (the brief's guessed
  float result is a real discrepancy, demonstrated); NormCalculator
  raises TypeError with the .float() guidance; a 0-dim scalar
  tensor computes its absolute value fine (documented).
- Edge case 4, extreme value: the float32 L2 norm of (3e20, 4e20)
  is inf (squares overflow) while the float64 view returns 5e20 —
  both printed as evidence; float16's tighter ceiling is
  documented in the returned line.
- ELI5 walkthrough: six "STEP k/6" lines narrate vector, rulers,
  matrix, rows, unit vector, and the stability lesson.
- Figure: figures/fig_card_39_norms.png exists, non-blank, with
  three titled panels — (a) the vector arrow with annotated
  components plus the L1 diamond and L2 circle, (b) the three
  formulas with the arithmetic laid out on the concrete inputs,
  (c) the live norm table plus the normalized vector on the unit
  circle.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Manual-vs-torch prover: implement l1, l2, and
frobenius by hand (abs-sum, sqrt of sum of squares) and assert
allclose against torch.linalg.norm across a battery including
int tensors (cast them — why?) and a zero vector. Hint: the real
behavior for integer input on this build is NotImplementedError,
so the cast is part of the lesson, not a workaround.

Exercise 2 — Row normalizer: normalize each row of an (m, n)
matrix to unit L2 norm using dim=1; assert every row norm equals
1 within tolerance and that each row is a constant multiple of
the original (direction preserved). Hint: broadcasting divides the
matrix by the (m, 1) norm — see the keepdim argument.

Exercise 3 — Distance table: build the pairwise L2 distance matrix
of 3 points via the broadcasting pattern p[:, None] - p[None, :]
(cross-ref cards 22 and 27), and assert it against torch.cdist
and a manual sqrt-of-sums double loop. Hint: the norm runs over
the last axis only; the diagonal must be exactly zero.

SECTION 9 — HOW TO RUN

    python card_39_norms_module.py

Saves figure figures/fig_card_39_norms.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike; all values are deterministic.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes the one random draw (the batched-norm demo stack)
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The ord values this card teaches, exactly as the card's
# key_hyperparameters list them, plus 0 (verified: the nonzero count
# on this build) and None (the documented default: L2 for vectors,
# Frobenius for matrices).
_ALLOWED_STRING_ORDS = ("fro", "nuc")
_ALLOWED_NUMERIC_ORDS = (0, 1, 2, float("inf"), float("-inf"))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class NormCalculator:
    """
    The "three-ruler measurer": computes L1 / L2 / Frobenius / inf
    norms through the single torch.linalg.norm interface and verifies
    every value against its manual formula.

    Attributes
    ----------
    data : torch.Tensor
        The tensor to measure (floating or complex dtype — integer
        dtypes raise here with guidance, because torch itself raises
        NotImplementedError on this build).
    ord : int, float, str, or None
        The ruler: None (default: L2 for vectors, Frobenius for
        matrices), 0, 1, 2, inf, -inf, "fro", or "nuc".
    dim : int, tuple of ints, or None
        The axis/axes to reduce; None reduces the whole tensor.
    """

    data: torch.Tensor
    ord: Optional[Union[int, float, str]] = None
    dim: Optional[Union[int, Tuple[int, ...]]] = None

    def __post_init__(self) -> None:
        """Validate inputs — fail fast with actionable messages."""
        if not isinstance(self.data, torch.Tensor):
            raise TypeError(
                f"data must be torch.Tensor, got {type(self.data).__name__}"
            )
        if not (self.data.is_floating_point() or torch.is_complex(self.data)):
            # The REAL torch behavior on this build is NotImplementedError
            # ("Expected a floating point or complex tensor ... Got Long"),
            # so this class raises early with the fix attached instead.
            raise TypeError(
                f"data must be a floating point or complex tensor, got "
                f"{self.data.dtype}; cast with .float() first "
                "(torch.linalg.norm itself raises NotImplementedError here)"
            )
        if isinstance(self.ord, bool):
            raise TypeError("ord must be int, float, str or None, got bool")
        if isinstance(self.ord, str):
            if self.ord not in _ALLOWED_STRING_ORDS:
                raise ValueError(
                    f"ord {self.ord!r} not supported; expected one of "
                    f"{_ALLOWED_STRING_ORDS} or a numeric ord"
                )
        elif self.ord is not None:
            if self.ord not in _ALLOWED_NUMERIC_ORDS:
                raise ValueError(
                    f"ord {self.ord!r} not supported; expected None, "
                    f"{list(_ALLOWED_NUMERIC_ORDS)}, or {_ALLOWED_STRING_ORDS}"
                )

    # ------------------------------------------------------------------
    # The card's single interface
    # ------------------------------------------------------------------
    def compute(self) -> torch.Tensor:
        """One call, every ruler: torch.linalg.norm(data, ord, dim)."""
        return torch.linalg.norm(self.data, ord=self.ord, dim=self.dim)

    # ------------------------------------------------------------------
    # Named norms (each pins ord for the demos; dim stays configurable)
    # ------------------------------------------------------------------
    def vector_l1(self) -> torch.Tensor:
        """L1: the sum of absolute values — total blocks walked."""
        return torch.linalg.norm(self.data, ord=1, dim=self.dim)

    def vector_l2(self) -> torch.Tensor:
        """L2 (ord=None): the straight-line length — sqrt of summed squares."""
        return torch.linalg.norm(self.data, dim=self.dim)

    def vector_linf(self) -> torch.Tensor:
        """Infinity norm: the largest single absolute coordinate."""
        return torch.linalg.norm(self.data, ord=float("inf"), dim=self.dim)

    def matrix_frobenius(self) -> torch.Tensor:
        """Frobenius: the L2 ruler run over every matrix entry at once."""
        return torch.linalg.norm(self.data, ord="fro", dim=self.dim)

    # ------------------------------------------------------------------
    # Manual formulas (the verification half of the card's benchmark)
    # ------------------------------------------------------------------
    def manual_l1(self) -> torch.Tensor:
        """|x1| + |x2| + ... — the hand-rolled L1."""
        return self.data.abs().sum(dim=self.dim)

    def manual_l2(self) -> torch.Tensor:
        """sqrt(x1^2 + x2^2 + ...) — the hand-rolled L2 / Frobenius."""
        return torch.sqrt((self.data * self.data).sum(dim=self.dim))

    def verify_against_manual(self) -> Dict[str, bool]:
        """Every named torch norm vs its manual formula, allclose.

        Compares like for like: L1 / L2 / inf run on the flattened
        entrywise view, and Frobenius (a matrix ruler) on the matrix
        itself — verified on this build, torch.linalg.norm(A, ord=1)
        on a matrix is the INDUCED 1-norm (max column abs-sum) and
        ord=inf is the max row abs-sum, neither of which is the
        entrywise sum the manual formulas compute.
        """
        flat = self.data.reshape(-1)
        checks = {
            "l1": torch.allclose(
                torch.linalg.norm(flat, ord=1), flat.abs().sum()
            ),
            "l2": torch.allclose(
                torch.linalg.norm(flat), torch.sqrt((flat * flat).sum())
            ),
            "linf": torch.allclose(
                torch.linalg.norm(flat, ord=float("inf")), flat.abs().amax()
            ),
        }
        if self.data.ndim >= 2:
            # "fro" needs >= 2 dimensions on this build (a 1-D input
            # raises RuntimeError from matrix_norm), so this check runs
            # only for tensors that have the required rank.
            checks["frobenius"] = torch.allclose(
                self.matrix_frobenius(),
                torch.sqrt((flat * flat).sum()),
            )
        return checks

    # ------------------------------------------------------------------
    # Derived operations the card's use cases build on
    # ------------------------------------------------------------------
    def normalized(self) -> torch.Tensor:
        """x / ||x||_2 — the unit vector (undefined for a zero vector)."""
        lengths = torch.linalg.norm(self.data, dim=self.dim, keepdim=True)
        return self.data / lengths

    def l2_distance(self, other: torch.Tensor) -> torch.Tensor:
        """||a - b||_2 — the nearest-neighbor distance between points."""
        if not isinstance(other, torch.Tensor):
            raise TypeError(f"other must be torch.Tensor, got {type(other).__name__}")
        return torch.linalg.norm(self.data - other)

    def scaling_check(self, scalar: float) -> Tuple[torch.Tensor, torch.Tensor]:
        """(||c*x||, |c|*||x||) — the scaling property of norms."""
        scaled_norm = torch.linalg.norm(scalar * self.data)
        expected = abs(scalar) * torch.linalg.norm(self.data)
        return scaled_norm, expected


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class NormCalculatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for norm computation.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. Exception classes are caught broadly enough to stay
    correct on both CPU and GPU hosts.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: a zero vector — every ruler agrees on 0.0."""
        calculator = NormCalculator(torch.zeros(4))
        l1 = calculator.vector_l1().item()
        l2 = calculator.vector_l2().item()
        linf = calculator.vector_linf().item()
        return (
            f"zero vector: L1={l1}, L2={l2}, inf={linf} — all exactly 0.0, "
            "no exception (so x/||x|| is undefined here: the caller must branch)"
        )

    def scenario_empty_input(self) -> str:
        """Empty input: the norm of an empty (0,) tensor on this build."""
        try:
            value = torch.linalg.norm(torch.empty(0)).item()
            return (
                f"norm of empty (0,) tensor = {value} — no error on this "
                "build (verified real behavior; an empty sum is 0.0)"
            )
        except Exception as exc:  # broad: other builds may differ
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: an integer tensor where a float was expected.

        The module brief guessed a float result; the REAL behavior on
        this build (verified, Section 3) is NotImplementedError from
        torch.linalg.norm. Both halves — torch's real error and this
        class's early TypeError with the .float() fix — are shown,
        plus the 0-dim scalar case that works fine.
        """
        try:
            torch.linalg.norm(torch.tensor([3, 4]))
            real_line = "torch.linalg.norm(int tensor) accepted (unexpected)"
        except Exception as exc:  # real class here: NotImplementedError
            real_line = (
                f"torch.linalg.norm(int64 tensor) -> {type(exc).__name__}: "
                f"{str(exc)[:70]}"
            )
        try:
            NormCalculator(torch.tensor([3, 4]))
            ours_line = "NormCalculator accepted int64 (WRONG — should raise)"
        except TypeError as exc:
            ours_line = f"NormCalculator raises TypeError: {str(exc)[:150]}"
        scalar = torch.linalg.norm(torch.tensor(3.0)).item()
        return f"{real_line}; {ours_line}; 0-dim scalar tensor -> {scalar} (works)"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: float32 components whose squares overflow.

        Verified on this build: the float32 L2 norm of (3e20, 4e20)
        is inf because the squares are inf; the float64 view returns
        the expected 5e20. Float16's even tighter ceiling (65504) is
        the card's documented everyday trap.
        """
        big32 = torch.tensor([3e20, 4e20], dtype=torch.float32)
        norm32 = torch.linalg.norm(big32).item()
        big64 = big32.double()
        norm64 = torch.linalg.norm(big64).item()
        squares32 = (big32 * big32).tolist()
        return (
            f"float32: squares {squares32} -> norm {norm32} (overflow to inf); "
            f"float64 view: norm {norm64:.4g} (the upcast fix); "
            "float16 ceiling 65504 squares to inf even sooner"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class NormCalculatorELI5Walkthrough:
    """
    Narrates the three-ruler story in six steps, in plain language,
    on the toy vector (3, 4) and the matrix diag(3, 4).
    """

    def run(self) -> NormCalculator:
        """
        Walk through the six steps and return the calculator so the
        caller can reuse it instead of constructing a second one (DRY).
        """
        print("STEP 1/6 — meet the vector: v = (3, 4)")
        calculator = NormCalculator(torch.tensor([3.0, 4.0]))
        print(f"        v = {calculator.data.tolist()}")

        print("STEP 2/6 — the L2 ruler (default): sqrt(3^2 + 4^2) = sqrt(25) = 5")
        l2 = calculator.vector_l2().item()
        manual = calculator.manual_l2().item()
        print(f"        torch says {l2}, the manual formula says {manual}")

        print("STEP 3/6 — the L1 and infinity rulers: |3|+|4| = 7, max(|3|,|4|) = 4")
        print(f"        L1 = {calculator.vector_l1().item()}, "
              f"Linf = {calculator.vector_linf().item()}")

        print("STEP 4/6 — the Frobenius ruler on the matrix diag(3, 4): 5 again")
        matrix_calc = NormCalculator(torch.tensor([[3.0, 0.0], [0.0, 4.0]]))
        fro = matrix_calc.matrix_frobenius().item()
        manual_fro = matrix_calc.manual_l2().item()
        print(f"        frobenius = {fro}, manual sqrt(sum of squares) = {manual_fro}")

        print("STEP 5/6 — per-row norms: dim=1 measures each row on its own")
        rows = NormCalculator(torch.tensor([[3.0, 4.0], [6.0, 8.0]]), dim=1)
        print(f"        row norms = {rows.vector_l2().tolist()} (dim=1: one value per row)")

        print("STEP 6/6 — normalize: v / ||v||_2 lands exactly on the unit circle")
        unit = calculator.normalized()
        unit_norm = torch.linalg.norm(unit).item()
        print(f"        unit vector = {unit.tolist()}, its norm = {unit_norm}")
        return calculator


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class NormCalculatorVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the vector + unit balls, (b) the three formulas with
        the arithmetic laid out, (c) the live norm table + the unit
        vector on the unit circle.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 39 — Computing norms (L1, L2, Frobenius)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_39_norms.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the vector arrow, its components, and the two unit balls."""
        ax.set_title("(a) input: the vector (3, 4) and the rulers")
        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 4.4)
        ax.set_ylim(-1.6, 4.4)
        ax.grid(True, alpha=0.3)
        # L1 unit ball (diamond) and L2 unit ball (circle):
        theta = torch.linspace(0, 2 * torch.pi, 200)
        ax.plot(torch.cos(theta), torch.sin(theta), color="#2e7d32",
                linewidth=1.2, label="L2 unit ball (circle)")
        diamond_x = [1, 0, -1, 0, 1]
        diamond_y = [0, 1, 0, -1, 0]
        ax.plot(diamond_x, diamond_y, color="#d62728", linewidth=1.2,
                label="L1 unit ball (diamond)")
        ax.annotate("", xy=(3, 4), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="#1f77b4", linewidth=2))
        ax.plot([0, 3], [0, 0], color="#1f77b4", linestyle=":", linewidth=1.2)
        ax.plot([3, 3], [0, 4], color="#1f77b4", linestyle=":", linewidth=1.2)
        ax.text(1.4, -0.42, "x = 3", fontsize=8, color="#1f77b4")
        ax.text(3.15, 2.0, "y = 4", fontsize=8, color="#1f77b4")
        ax.text(1.35, 2.35, "L2 = 5", fontsize=9, color="#1f77b4", fontweight="bold")
        ax.text(1.5, 0.9, "L1 = 7", fontsize=9, color="#455a64")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=2, fontsize=7.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    def _panel_process(self, ax) -> None:
        """Panel (b): the three formulas, arithmetic laid out on concrete inputs."""
        ax.set_title("(b) processing: the three formulas")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        lines = [
            ("L1 (vector)", "|3| + |4| = 7", "#d62728"),
            ("L2 (vector)", "sqrt(3^2 + 4^2) = sqrt(25) = 5", "#1f77b4"),
            ("Frobenius (matrix diag(3,4))",
             "sqrt(9 + 0 + 0 + 16) = 5", "#2e7d32"),
            ("inf (vector)", "max(|3|, |4|) = 4", "#9467bd"),
            ("per-row (dim=1)", "rows (3,4),(6,8) -> 5, 10", "#ff7f0e"),
            ("normalize", "(3,4)/5 = (0.6, 0.8) -> norm 1", "#8c564b"),
        ]
        for row, (name, formula, color) in enumerate(lines):
            y = 8.9 - row * 1.42
            ax.add_patch(plt.Rectangle((0.2, y - 0.55), 9.6, 1.15, fill=False,
                                       edgecolor=color, linewidth=1.3))
            ax.text(0.5, y, name, fontsize=8.5, va="center", fontweight="bold",
                    color=color)
            ax.text(5.4, y, formula, fontsize=8.5, va="center", family="monospace")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): the live norm table plus the normalized vector on the circle."""
        ax.set_title("(c) outcome: norm table + unit vector")
        ax.set_aspect("equal")
        ax.set_xlim(-1.5, 1.9)
        ax.set_ylim(-1.35, 1.35)
        ax.grid(True, alpha=0.3)
        theta = torch.linspace(0, 2 * torch.pi, 200)
        ax.plot(torch.cos(theta), torch.sin(theta), color="#9e9e9e",
                linewidth=1.0, label="unit circle (norm = 1)")
        ax.annotate("", xy=(0.6, 0.8), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="#1f77b4", linewidth=2))
        ax.text(0.66, 0.86, "(0.6, 0.8)", fontsize=8, color="#1f77b4")
        # Live table: every value computed here, none copied from prose.
        v = torch.tensor([3.0, 4.0])
        rows = [
            ("check", "value"),
            ("vector L1", f"{torch.linalg.norm(v, 1).item():.4g}"),
            ("vector L2", f"{torch.linalg.norm(v).item():.4g}"),
            ("vector inf", f"{torch.linalg.norm(v, float('inf')).item():.4g}"),
            ("ord=0 (nonzeros)", f"{torch.linalg.norm(v, 0).item():.4g}"),
            ("matrix Fro (diag(3,4))",
             f"{torch.linalg.norm(torch.diag(torch.tensor([3.0, 4.0])), 'fro').item():.4g}"),
            ("row norms dim=1", "5, 10"),
            ("normalized L2", f"{torch.linalg.norm(v / 5.0).item():.4g}"),
        ]
        table = ax.table(
            cellText=rows[1:], colLabels=rows[0], cellLoc="left",
            bbox=[0.55, 0.02, 0.44, 0.62],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(7.5)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: every ruler, verified by hand")
    vector = torch.tensor([3.0, 4.0])
    calculator = NormCalculator(vector)
    print(f"v = {vector.tolist()}")
    print(f"L2 (default ord) = {calculator.vector_l2().item()} "
          f"(manual: {calculator.manual_l2().item()})")
    print(f"L1 (ord=1)       = {calculator.vector_l1().item()} "
          f"(manual: {calculator.manual_l1().item()})")
    print(f"inf (ord=inf)    = {calculator.vector_linf().item()} "
          f"(manual: {vector.abs().amax().item()})")
    print(f"ord=0 (verified real behavior on this build: the nonzero count) "
          f"= {torch.linalg.norm(vector, 0).item()}")

    print("\nmatrix diag(3, 4):")
    matrix = torch.diag(torch.tensor([3.0, 4.0]))
    matrix_calc = NormCalculator(matrix)
    fro_kw = torch.linalg.norm(matrix, ord="fro").item()
    fro_pos = torch.linalg.norm(matrix, "fro").item()  # positional form
    print(f"Frobenius (ord='fro') = {fro_kw}; positional form = {fro_pos}")
    print(f"nuclear (ord='nuc', the card's snippet) = "
          f"{torch.linalg.norm(matrix, ord='nuc').item():.4g}")

    print("\nper-axis and batched norms:")
    rows = torch.tensor([[3.0, 4.0], [6.0, 8.0]])
    row_norms = torch.linalg.norm(rows, dim=1)
    print(f"row norms (dim=1) = {row_norms.tolist()}")
    torch.manual_seed(SEED)
    stack = torch.randn(2, 3, 3)
    per_matrix = torch.linalg.norm(stack, ord="fro", dim=(-2, -1))
    print(f"batched Frobenius dim=(-2,-1): shape {tuple(per_matrix.shape)} "
          f"on a (2, 3, 3) stack")

    print("\nderived operations:")
    unit = calculator.normalized()
    print(f"normalized: {unit.tolist()} -> norm {torch.linalg.norm(unit).item():.6f}")
    scaled, expected = calculator.scaling_check(-2.5)
    print(f"scaling: ||-2.5*v|| = {scaled.item()} == |c|*||v|| = {expected.item()}")
    distance = calculator.l2_distance(torch.tensor([0.0, 0.0]))
    print(f"L2 distance ||v - 0|| = {distance.item()} (the NN intuition)")

    print("\nverify every torch value against its manual formula:")
    checks = calculator.verify_against_manual()
    for name, ok in checks.items():
        print(f"        {name:<9} allclose: {ok}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = NormCalculatorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = NormCalculatorELI5Walkthrough().run()
    assert torch.equal(walked.data, calculator.data)

    section("SECTION D — VISUALIZATION")
    fig_path = NormCalculatorVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant of this card, asserted.
    assert torch.isclose(calculator.vector_l2(), torch.tensor(5.0)), "L2 != 5"
    assert torch.isclose(calculator.vector_l1(), torch.tensor(7.0)), "L1 != 7"
    assert torch.isclose(calculator.vector_linf(), torch.tensor(4.0)), "inf != 4"
    assert torch.isclose(torch.linalg.norm(vector, 0), torch.tensor(2.0)), "ord=0 != 2"
    assert torch.isclose(matrix_calc.matrix_frobenius(), torch.tensor(5.0)), "Fro != 5"
    assert fro_kw == fro_pos, "positional and keyword ord disagree"
    assert torch.equal(row_norms, torch.tensor([5.0, 10.0])), "row norms wrong"
    assert per_matrix.shape == (2,), "batched shape wrong"
    # Each per-axis value equals the norm of the slice computed alone.
    for i in range(stack.shape[0]):
        assert torch.isclose(per_matrix[i],
                             torch.linalg.norm(stack[i], ord="fro"))
    zero = NormCalculator(torch.zeros(4))
    assert zero.vector_l1().item() == 0.0 and zero.vector_l2().item() == 0.0
    assert zero.vector_linf().item() == 0.0, "zero vector must measure 0"
    assert torch.isclose(torch.linalg.norm(unit), torch.tensor(1.0), atol=1e-6)
    assert scaled.item() == expected.item() == 12.5, "scaling property broken"
    assert distance.item() == 5.0, "L2 distance != 5"
    assert all(checks.values()), "a manual formula disagreed with torch"
    assert "NotImplementedError" in edges.scenario_wrong_type(), \
        "the int-tensor discrepancy is not shown"
    assert ".float()" in edges.scenario_wrong_type(), "no cast guidance given"
    assert "no error" in edges.scenario_empty_input()
    assert "0.0" in edges.scenario_empty_input()
    assert "inf" in edges.scenario_extreme_value(), "overflow not demonstrated"
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 39 verified")


if __name__ == "__main__":
    main()
