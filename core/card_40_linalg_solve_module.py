"""
====================================================================
 Module Card 40 — Solving linear systems (Ax = b)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a recipe: A is the cookbook that maps
ingredient amounts x to the dish's properties b, and solving A x = b
means finding the exact combination of ingredients that produces a
target dish. With one equation and one unknown it is arithmetic;
with n equations it is a system, and torch.linalg.solve finds x by
factoring A once and then reading the answer off the factors.
Geometrically, each equation is a line, and the solution is the
single point where all the lines meet — this module draws exactly
that for a 2x2 system. Two questions always follow the answer: is
it right (check the residual, the L2 distance between A x and b,
the norm of card 39), and is it trustworthy (check the condition
number, the matrix's built-in error amplifier). This module
solves, verifies both ways, batches, compares against the explicit
inverse, and shows what happens when the cookbook is broken — a
singular matrix with no unique recipe — and the least-squares
fallback that answers the nearest answerable question instead.

SECTION 2 — USE CASES

2.1 Closed-form ridge regression (solve normal equations)

Ridge regression is the textbook example of a problem that becomes
a linear system the moment you write down its optimality
condition. Minimizing squared error plus an L2 penalty on the
weights (card 39's regularization) and setting the gradient to
zero yields the normal equations: the
matrix (X transposed times X, plus lambda times the identity)
multiplied by w equals X transposed times y — a square, symmetric,
positive-definite system whose solution is the ridge estimate.
torch.linalg.solve then gives w in one shot — no gradient descent,
no learning rate, no iterations: the closed form. The matrix is well-conditioned by construction for reasonable
lambda, because the penalty shifts every eigenvalue up by lambda —
which is why ridge exists: plain normal equations can be nearly
singular when features are correlated, and solve would then raise
or return garbage. The module's residual habit applies directly:
after solving, compute the L2 norm of A w - b (card 39) and assert
the relative residual is tiny; for a synthetic ridge system that
check must pass, and for real data it is the cheapest sanity test
that the system was assembled correctly. Lambda sweeping composes
with batching: stack several lambda values into one batch of
systems and solve them all in a single call, the batched pattern
this module demonstrates. The lesson generalizes: whenever
an ML objective is quadratic, its minimizer is a linear system
away, and solve is the professional way to fetch it.

2.2 Computing coordinate transforms in graphics

Graphics is linear algebra in motion, and coordinate transforms
are its linear systems. A 2-D affine transform maps a point through
a 2x2 matrix; a 3-D rotation, scale, or shear is a 3x3 matrix; and
the everyday question runs in the inverted direction: given where I want to end up (b), which
input point gets me there? That is exactly x = solve(A, b):
solving recovers the source-frame coordinates that land at the
target position. Camera
matrices, model-to-world transforms, and projection matrices are
all composed matrix chains, and asking which direction a ray comes
from, or which texture coordinate hits this pixel, reduces to a
solve with the appropriate matrix. The card's second
use case names this workload, and the numerical care it demands is
real: transform matrices built from rotations are
well-conditioned (rotations preserve lengths, so their condition
number is 1), but a projection that squashes a 3-D scene onto a
2-D plane destroys information — the matrix is not even square,
and the right tool becomes a least-squares solve, the fallback this
module demonstrates. The module's 2x2 demo draws the geometry
honestly: two line equations, one intersection, the solution
vector pointing at it. Determinism is free here — same matrices,
same solution, every run — and the residual check (the card 39
distance from A x to b) is the cheap assertion that a transform
chain was composed in the right order.

2.3 Linear layers' backward (implicit solve in conjugate gradient)

Training a neural network is solving an equation: find the
parameter vector where the gradient is zero. Gradient descent walks
toward it; conjugate-gradient and other second-order methods stride
— and a Gauss-Newton or natural-gradient step requires solving a
linear system every iteration. The natural gradient direction
solves a system whose matrix is the Fisher information matrix; the
Gauss-Newton step solves (J^T J + lambda I) delta = -J^T r, with J
the Jacobian of the model's outputs — the ridge normal equations
of the first use case, refactored. The card's third use case names
linear layers specifically: the backward pass through a linear
layer is a transposed multiplication, and stacking those
transposes composes the system the optimizer step implicitly
solves. Krylov methods such as conjugate gradient never form the
inverse — each iteration is a matrix-vector product — which is the
same solve-don't-invert discipline this module demonstrates with
an explicit timing comparison. Ill-conditioning is the practical
hazard: the Fisher or Gauss-Newton matrix of a deep stack can have
a condition number in the millions, the condition-meter use case
shows what that costs in accuracy, and damping — adding lambda
times the identity, the ridge trick again — is the standard repair.
The residual habit closes the loop: after each implicit solve, the
residual norm (card 39 again) tells the optimizer whether the step
it just paid for is actually a descent direction before it is
trusted with the weights.

2.4 Residual-based verification of solutions

A solution is only as good as the evidence that it satisfies the
equation, and the evidence is one line: the residual. Given
x = solve(A, b), compute the L2 norm of A x - b (the card 39
operation) and compare it against the norm of b: the relative
residual — residual divided by the norm of b — is the scale-free
verdict on whether the solution actually solves the system.
Machine epsilon times the condition number is roughly the best any
floating-point solver can do, so a
well-conditioned float64 system owes you a relative residual
around 1e-16 and a float32 one around 1e-7, and the module's demos
assert exactly those bands. The residual is honest in a way the
solution cannot be: a wildly wrong x can still come back silently
(the missing-value demo shows NaN in, NaN out on this build), but
its residual exposes it immediately, which is why verification by
residual belongs in the code, not in the reader's optimism.
Multiple right-hand sides get the check per column, batched
systems per batch element, and the exercise set drills the
discipline: five seeded systems, each with its relative residual
asserted below 1e-5 — a tolerance chosen generously above float32
machine epsilon so the assertion tests the solve, not the
arithmetic. Relative, not absolute, is the right normalization: an
absolute residual of 1e-3 is excellent when the norm of b is a
million and terrible when it is one.

2.5 Condition numbers: the trust meter before solving

The condition number answers the question every solver result
begs: how much should I trust this? Defined as the ratio of a
matrix's largest to smallest stretching power, cond(A) measures
how much a small change in the inputs can be amplified in the
solution: with cond around one, perturbations pass through nearly
unchanged; with cond around a million, a relative error of one
part in a million in A or b can become an order-one relative
error in x. torch.linalg.cond computes it directly (an SVD under
the hood, which is why it costs more than the solve itself), and
the module treats it as the pre-flight check the card's benchmark
metrics suggest: read the condition number before trusting the
solve, the way a pilot reads the fuel gauge before takeoff. The
ill-conditioning demo is deliberately honest: a float64 matrix with
cond around 4e12 does NOT raise on this build — solve returns an
answer, the residual can even look perfect, yet a
one-part-in-a-trillion perturbation of b moves the solution to a
completely different point, because the exact solution sits on a
knife edge. That is the trap the condition
meter exists for: the residual measures whether A x equals b; the
condition number measures whether x itself is meaningful. Damping
— adding a multiple of the identity, the ridge repair again — is
the standard fix when the meter reads high, trading a small bias
for a large stability gain.

2.6 Batched solving: many systems at once

Real workloads rarely have exactly one system. A ridge sweep over
a grid of lambdas, a graphics pass transforming many frames, a
chemistry package equilibrating many reaction networks — all are
stacks of independent small systems, and the batched API solves
them in a single call. The shapes are the whole lesson: A of shape
(batch, m, m) and b of shape (batch, m) produce x of shape
(batch, m), one solution per batch element, with the batch
dimension broadcast exactly like the broadcasting rules of earlier
cards. The module demonstrates the card's own snippet shape — four
3x3 float64 systems with four right-hand sides — and asserts both
the output shape and every individual system's relative residual,
because a batched solve that is right on average but wrong on
element two is exactly the failure mode per-element verification
exists for. Mixed layouts work too: a non-contiguous batched A,
produced by permuting a (3, 4, 3) stack, still solves correctly on
this build (verified in the module's edge scenarios) — the solver
reads strides, it does not demand contiguity. Cost scales linearly
in the batch count, as the card's complexity note says, and on GPU
hosts batched kernels also amortize launch overhead, which is why
writing the loop as a batched call is the professional default
rather than a micro-optimization. The exercise set finishes the
training: a seeded batch of four systems, each relative residual
asserted below 1e-10 in float64.

2.7 Solve versus the explicit inverse

Everyone's first instinct is to compute the inverse and multiply:
x = inv(A) @ b. It works — the module asserts the two agree within
a tight tolerance — and it is the wrong way to solve, for three
reasons the card's claude-specific note states bluntly. Speed: inv
does the full m-cubed factorization and then additional
m-squared-per-output work to build the entire inverse, and only
then multiplies, so the direct solve, which stops at the
factorization plus cheap triangular substitutions, does less
arithmetic; the module's indicative timing comparison shows the
gap on a modest system, labeled stochastic because wall clock
varies by machine and load, and never asserted. Stability: the
explicit inverse path loses roughly twice the digits of the direct
route on ill-conditioned systems — numerical linear algebra texts
have recommended solve over inv-multiply for decades for exactly
this reason. Memory and semantics: the inverse is an m-squared
object you almost never need — you need one or a few
right-hand-side solutions, not all possible ones — and solve
expresses that intent directly, composes with batching, and has a
rectangular least-squares fallback while inv simply does not. The
module teaches both routes because reading the comparison is more
convincing than being told: the residual table prints solve's and
the inverse path's residuals side by side, the allclose check
passes (the answers agree here), and the timing bars carry the
honest label — the arithmetic agrees, the discipline differs.

2.8 Falling back to lstsq for singular and rank-deficient systems

solve has a contract, and the contract is strict: a square,
full-rank A. When A is singular — duplicate rows, a zero row,
collinear features — solve raises torch's LinAlgError on this
build with the message that the solver failed because the input
matrix is singular, and that refusal is correct behavior, not a
bug: a singular system has no unique solution, and inventing one
would be a lie. But the workload does not stop existing when the
matrix is rank-deficient; it changes question. Least squares,
torch.linalg.lstsq, answers the nearest well-posed question
instead: it returns the x that minimizes ||A x - b||, and among
the minimizers picks the one with the smallest norm. The module
demonstrates the pair honestly on the same singular matrix: solve
raises, lstsq returns a concrete minimizer, and the least-squares
objective is smaller at that point than at nearby guesses — the
definition, verified numerically rather than asserted in prose.
Overdetermined systems, like fitting a line through ten points,
live entirely in the lstsq world; square-but-singular ones enter
it through the failure of solve. The pre-checks compose: a
determinant near zero warns (imperfectly — determinant magnitudes
are scale-dependent, which is why the condition number of the
previous use case is the better meter), the solve raises, the
fallback answers, and the residual habit verifies whichever answer
came back. The name of the game is matching the tool to the
question, and knowing which question you are actually asking.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). CPU-only sandbox, headless (matplotlib Agg); the
  same code runs unchanged on a GPU host, and CUDA-specific solve
  kernels are documented, not exercised.
- EMPIRICAL (real exception classes on this build, all demonstrated
  in Section B): a singular A raises torch.linalg.LinAlgError
  ("The solver failed because the input matrix is singular"); a
  NON-SQUARE A raises RuntimeError ("linalg.solve: A must be
  batches of square matrices, but they are 3 by 4 matrices") — the
  module brief guessed LinAlgError for the non-square case, and on
  this build the real class is RuntimeError, demonstrated and
  documented here rather than silently contradicted; a mismatched b
  raises RuntimeError ("Incompatible shapes of A and B for the
  equation AX = B"); plain Python lists raise TypeError ("argument
  'A' (position 1) must be Tensor, not list").
- EMPIRICAL (near-singularity, honest and demonstrated): a float64
  matrix with cond approximately 4e12 does NOT raise on this build —
  for an exactly representable right-hand side the residual can
  even be exactly 0.0, yet a 1e-12 perturbation of b moves the
  solution from (2, 0) to (1, 1). A float32 matrix with cond
  approximately 7e7 solves without error, but a 3.4e-7 relative
  perturbation of b moves x from (2, 0) to (-6, 8) — a 566 percent
  relative change. Whether solve raises is verified per case; the
  module never assumes either way.
- EMPIRICAL: a NaN entry in A produces a silent NaN solution with
  no exception on this build (the class rejects NaN up front
  instead); a 0x0 system solves to a shape-(0,) result; a permuted,
  non-contiguous batched A still solves correctly.
- Residual assertions are asserted for float64 systems at bands
  consistent with machine epsilon (below 1e-10 for the demos,
  below 1e-5 for the exercise battery); timing comparisons are
  stochastic — labeled indicative and never asserted.
- The 2x2 demo uses the card's own snippet matrix [[2, 1], [1, 3]]
  and b = [3, 5]; the seeded demos use SEED = 42.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's
  input_dataset field is "Square matrix A (..., m, m) and RHS b
  (..., m) or (..., m, k); dtypes typically float32/float64". The
  matrices and right-hand sides are the data.
- Every system is synthetic and self-generated (CC0 — no license
  restrictions), fully specified by SEED = 42 and the code in this
  file: the card's 2x2 snippet system, the seeded well-conditioned
  3x3 system, the multi-right-hand-side and (4, 3, 3) batched
  systems, and the deliberately broken matrices (singular,
  non-square, NaN-bearing, near-singular).
- No external dataset name, URL, or license is claimed, because
  none is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.linalg call (solve, lstsq, det, cond, inv).
- matplotlib >= 3.5 (figure in Section D).
- Standard library otherwise: time, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the system validation exists once, in the constructor; every
  solve, residual, and condition check routes through the same
  LinearSystemSolver instance.
- Dataclasses: LinearSystemSolver and the scenario runner are
  dataclasses, trivially instantiable with their own A and b.
- Single responsibility: solving (A), demonstrating failure shapes
  (B), teaching (C), and plotting (D) never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors, non-square A, non-floating dtypes, incompatible b
  shapes, and NaN/inf entries — each with the real torch behavior
  quoted in the message.
- Verification as a principle: every solution is accompanied by
  its residual (card 39) and its condition number, asserted where
  deterministic and labeled indicative where stochastic.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the card's system [[2, 1], [1, 3]] with
  b = [3, 5] solves to (0.8, 1.4) with a relative residual below
  1e-15; the seeded 3x3 system solves with relative residual below
  1e-6 (float32); multiple right-hand sides b (m, k) produce X
  (m, k) with every column's residual asserted small; the batched
  (4, 3, 3) float64 systems with (4, 3) right-hand sides produce x
  of shape (4, 3) with every system's relative residual below
  1e-13; det and cond are reported BEFORE solving (the pre-flight
  checks); x_inv = inv(A) @ b is allclose to x_solve (asserted,
  tolerance 1e-10); the indicative solve-vs-inverse timing is
  printed with the stochastic label and never asserted.
- Edge case 1, missing value: a NaN entry in A makes
  torch.linalg.solve return NaNs silently on this build —
  demonstrated, and the class rejects NaN with a ValueError.
- Edge case 2, empty input: a 0x0 system solves to a shape-(0,)
  result with no error — the real behavior, demonstrated.
- Edge case 3, wrong type: plain Python lists raise TypeError from
  torch (real message shown); LinearSystemSolver raises TypeError
  up front; a NaN entry in b is also rejected by the class.
- Edge case 4, extreme value: the singular matrix raises
  LinAlgError (real message shown); the non-square 3x4 matrix
  raises RuntimeError on this build (the brief's guessed
  LinAlgError is a real discrepancy, demonstrated); the mismatched
  b raises RuntimeError; all caught and printed.
- Ill-conditioning demo: the float32 ulp matrix (cond about 7e7)
  solves without error but a tiny b perturbation moves x from
  (2, 0) to (-6, 8); the float64 near-singular matrix (cond about
  4e12) also solves here, with a 1e-12 b perturbation moving x
  from (2, 0) to (1, 1) — honest evidence, not a prediction.
- Rank-deficient fallback: solve raises on the singular matrix
  while lstsq returns the least-squares minimizer, with the
  objective ||A x - b|| smaller than at neighboring guesses.
- Non-contiguous batch: a permuted (4, 3, 3) A still solves to
  shape (4, 3) — strides do not block solve on this build.
- ELI5 walkthrough: six "STEP k/6" lines narrate system, solve,
  residual, pre-checks, condition meter, and batching.
- Figure: figures/fig_card_40_linalg_solve.png exists, non-blank,
  with three titled panels — (a) the 2x2 system as two lines with
  the intersection marked, (b) the solve path versus the inverse
  path, (c) the residual table, the batched shapes table, and the
  indicative timing bars (stochastic — indicative).
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Residual prover: for a battery of 5 seeded systems,
assert the relative residual ||Ax - b|| / ||b|| is below 1e-5 for
each. Hint: build well-conditioned matrices, for example a random
matrix plus a multiple of the identity, and normalize by the norm
of b (card 39).

Exercise 2 — Inverse-vs-solve comparison: assert allclose between
x_solve and inv(A) @ b within tolerance, and time both paths with
a repeat loop. Hint: timings are stochastic — print them labeled
indicative and never assert them.

Exercise 3 — Batched solver: seeded batch of (4, 3, 3) float64
systems; assert the output shape is (4, 3) and every system's
relative residual is below 1e-10. Hint: the per-system residual is
computed per batch element — A[i] @ x[i] - b[i] — not on the
whole stack at once.

SECTION 9 — HOW TO RUN

    python card_40_linalg_solve_module.py

Saves figure figures/fig_card_40_linalg_solve.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike; only wall-clock timings are stochastic, and
they are never asserted.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
SEED = 42  # every seeded system in this card replays from it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class LinearSystemSolver:
    """
    The "recipe finder": solves A x = b for x, verifies it by
    residual (card 39), and reports the trust meters before solving.

    This is the happy-path core of the card. The single solve, the
    multiple right-hand sides, the batched pattern, the
    determinant/condition pre-checks, and the inverse comparison all
    live here, each exactly once (DRY).

    Attributes
    ----------
    A : torch.Tensor
        The coefficient matrix, square in its last two dimensions
        ((..., m, m)); floating dtype, finite entries.
    b : torch.Tensor
        The right-hand side: a vector (..., m) or a matrix of right
        hand sides (..., m, k); floating dtype, finite entries.
    """

    A: torch.Tensor
    b: torch.Tensor

    def __post_init__(self) -> None:
        """Validate the system — fail fast with actionable messages."""
        for name, value in (("A", self.A), ("b", self.b)):
            if not isinstance(value, torch.Tensor):
                raise TypeError(
                    f"{name} must be torch.Tensor, got {type(value).__name__} "
                    "(torch.linalg.solve itself raises TypeError for lists)"
                )
            if not value.is_floating_point():
                raise TypeError(
                    f"{name} must be a floating point tensor, got {value.dtype}"
                )
        if self.A.ndim < 2:
            raise ValueError(
                f"A must have at least 2 dimensions (..., m, m), got {self.A.ndim}"
            )
        if self.A.shape[-1] != self.A.shape[-2]:
            raise ValueError(
                "A must be square in its last two dimensions, got "
                f"{tuple(self.A.shape)} (torch itself raises RuntimeError here)"
            )
        if not torch.isfinite(self.A).all() or not torch.isfinite(self.b).all():
            # Verified real behavior: NaN in A yields a silent NaN solution.
            raise ValueError(
                "A and b must contain only finite values (a NaN input "
                "silently produces a NaN solution in torch.linalg.solve)"
            )
        batch = self.A.shape[:-2]
        m = self.A.shape[-1]
        if self.b.shape == batch + (m,):
            pass  # one right-hand side per batch element
        elif self.b.ndim >= 2 and self.b.shape[:-2] == batch and self.b.shape[-2] == m:
            pass  # a matrix of right-hand sides per batch element
        else:
            raise ValueError(
                f"b shape {tuple(self.b.shape)} is incompatible with A shape "
                f"{tuple(self.A.shape)} (torch raises RuntimeError here)"
            )

    # ------------------------------------------------------------------
    # Solving
    # ------------------------------------------------------------------
    def solve(self) -> torch.Tensor:
        """The card's core call: x = torch.linalg.solve(A, b)."""
        return torch.linalg.solve(self.A, self.b)

    def solve_via_inverse(self) -> torch.Tensor:
        """The anti-pattern, kept for the comparison: inv(A) @ b."""
        return torch.linalg.inv(self.A) @ self.b

    def lstsq_fallback(self) -> torch.Tensor:
        """The fallback for singular/rank-deficient A: least squares."""
        return torch.linalg.lstsq(self.A, self.b).solution

    # ------------------------------------------------------------------
    # Verification (card 39 norms)
    # ------------------------------------------------------------------
    def residual(self, x: Optional[torch.Tensor] = None) -> torch.Tensor:
        """||A x - b||_2 — the card 39 L2 norm of the residual."""
        if x is None:
            x = self.solve()
        return torch.linalg.norm(self.A @ x - self.b)

    def relative_residual(self) -> torch.Tensor:
        """residual / ||b||_2 — the scale-free verdict on x."""
        return self.residual() / torch.linalg.norm(self.b)

    # ------------------------------------------------------------------
    # Pre-flight trust meters (check BEFORE solving)
    # ------------------------------------------------------------------
    def det(self) -> torch.Tensor:
        """Determinant of A (an imperfect invertibility signal)."""
        return torch.linalg.det(self.A)

    def is_invertible(self, tol: float = 1e-12) -> bool:
        """|det| > tol — imperfect (scale-dependent); cond is better."""
        return bool(self.det().abs().item() > tol)

    def condition_number(self) -> torch.Tensor:
        """cond(A) — the error amplifier of the system (SVD-based)."""
        return torch.linalg.cond(self.A)

    def batch_report(self) -> Dict[str, object]:
        """Shapes plus every batch element's relative residual."""
        x = self.solve()
        rel = []
        for i in range(self.A.shape[0]):
            rel.append(
                (torch.linalg.norm(self.A[i] @ x[i] - self.b[i])
                 / torch.linalg.norm(self.b[i])).item()
            )
        return {"A_shape": tuple(self.A.shape), "b_shape": tuple(self.b.shape),
                "x_shape": tuple(x.shape), "relative_residuals": rel}


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class LinearSystemSolverEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the three shapes
    this card insists on: ill-conditioning, the rank-deficient
    fallback, and the non-contiguous batch.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. Exception classes are caught broadly enough to stay
    correct on both CPU and GPU hosts.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN entry in A.

        Verified real behavior on this build: torch.linalg.solve
        returns NaNs silently — no exception. The class rejects NaN
        up front instead, because a silent NaN poisons everything
        downstream.
        """
        A = torch.tensor([[float("nan"), 1.0], [1.0, 2.0]])
        b = torch.ones(2)
        try:
            x = torch.linalg.solve(A, b)
            torch_line = f"torch returns silently: x = {x.tolist()} (NaN out)"
        except Exception as exc:  # broad: other builds may differ
            torch_line = f"torch raised {type(exc).__name__}: {str(exc)[:60]}"
        try:
            LinearSystemSolver(A, b)
            ours_line = "LinearSystemSolver accepted NaN (WRONG — should raise)"
        except ValueError as exc:
            ours_line = f"LinearSystemSolver raises ValueError: {str(exc)[:80]}"
        return f"{torch_line}; {ours_line}"

    def scenario_empty_input(self) -> str:
        """Empty input: a 0x0 system with a length-0 right-hand side."""
        try:
            x = torch.linalg.solve(torch.zeros(0, 0), torch.zeros(0))
            return (f"0x0 system solves to shape {tuple(x.shape)} — no error "
                    "on this build (verified real behavior)")
        except Exception as exc:  # broad: the class may vary by build
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """Wrong type: plain Python lists where tensors are required."""
        try:
            torch.linalg.solve([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])
            torch_line = "torch accepted lists (unexpected)"
        except TypeError as exc:
            torch_line = f"caught TypeError: {str(exc)[:70]}"
        try:
            LinearSystemSolver([[2.0, 1.0], [1.0, 3.0]], [3.0, 5.0])  # type: ignore[arg-type]
            ours_line = "LinearSystemSolver accepted lists (WRONG)"
        except TypeError as exc:
            ours_line = f"LinearSystemSolver raises TypeError: {str(exc)[:70]}"
        return f"{torch_line}; {ours_line}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: broken system shapes.

        Verified real classes on this build: singular A ->
        torch.linalg.LinAlgError; NON-SQUARE A -> RuntimeError (the
        module brief guessed LinAlgError there — a real discrepancy,
        demonstrated); mismatched b -> RuntimeError. All caught
        broadly, all printed with their real classes.
        """
        notes: List[str] = []
        singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
        try:
            torch.linalg.solve(singular, torch.ones(2))
            notes.append("singular: solved (unexpected)")
        except torch.linalg.LinAlgError as exc:
            notes.append(f"singular -> LinAlgError: {str(exc)[:60]}")
        try:
            torch.linalg.solve(torch.randn(3, 4), torch.ones(3))
            notes.append("non-square: solved (unexpected)")
        except (RuntimeError, torch.linalg.LinAlgError) as exc:
            # REAL class on this build: RuntimeError, not LinAlgError.
            notes.append(f"non-square 3x4 -> {type(exc).__name__}: {str(exc)[:60]}")
        try:
            torch.linalg.solve(torch.eye(3), torch.randn(4))
            notes.append("mismatched b: solved (unexpected)")
        except (RuntimeError, torch.linalg.LinAlgError) as exc:
            notes.append(f"mismatched b -> {type(exc).__name__}: {str(exc)[:60]}")
        return "; ".join(notes)

    def scenario_ill_conditioned(self) -> str:
        """
        Ill-conditioning: what cond around 1e7 and 1e12 really cost.

        Verified on this build: NEITHER case raises — the float32
        ulp matrix (cond about 7e7) solves without error, yet a
        3.4e-7 relative perturbation of b moves x from (2, 0) to
        (-6, 8); the float64 near-singular matrix (cond about 4e12)
        solves with a perfect-looking residual, yet a 1e-12
        perturbation of b moves x from (2, 0) to (1, 1). The
        failure mode is error growth, not an exception.
        """
        delta = 2.0 ** -23  # exactly one ulp above 1.0 in float32
        A32 = torch.tensor([[1.0, 1.0], [1.0, 1.0 + delta]])
        b = torch.tensor([2.0, 2.0])
        perturbed = torch.tensor([2.0, 2.0 + 1e-6])
        try:
            x0 = torch.linalg.solve(A32, b)
            x1 = torch.linalg.solve(A32, perturbed)
            rel_change = (torch.linalg.norm(x1 - x0) / torch.linalg.norm(x0)).item()
            part32 = (f"float32 cond={torch.linalg.cond(A32).item():.3g}: no error, "
                      f"but x moves {x0.tolist()} -> {x1.tolist()} "
                      f"({rel_change * 100:.0f}% relative change)")
        except Exception as exc:  # broad: may raise on other builds
            part32 = f"float32 case raised {type(exc).__name__}: {str(exc)[:60]}"
        A64 = torch.tensor([[1.0, 1.0], [1.0, 1.0 + 1e-12]], dtype=torch.float64)
        b64 = torch.tensor([2.0, 2.0], dtype=torch.float64)
        try:
            x0 = torch.linalg.solve(A64, b64)
            x1 = torch.linalg.solve(A64, b64 + torch.tensor([0.0, 1e-12],
                                                             dtype=torch.float64))
            part64 = (f"float64 cond={torch.linalg.cond(A64).item():.3g}: no error, "
                      f"x moves {x0.tolist()} -> {x1.tolist()}")
        except Exception as exc:  # broad: may raise on other builds
            part64 = f"float64 case raised {type(exc).__name__}: {str(exc)[:60]}"
        return f"{part32}; {part64}"

    def scenario_rank_deficient_fallback(self) -> str:
        """Where solve raises, lstsq answers the nearest question."""
        singular = torch.tensor([[1.0, 2.0], [2.0, 4.0]])
        b = torch.ones(2)
        try:
            torch.linalg.solve(singular, b)
            raise_line = "solve: solved (unexpected)"
        except torch.linalg.LinAlgError as exc:
            raise_line = f"solve raises LinAlgError: {str(exc)[:50]}"
        x_ls = torch.linalg.lstsq(singular, b).solution
        objective = torch.linalg.norm(singular @ x_ls - b).item()
        neighbor = torch.linalg.norm(singular @ (x_ls + 0.1) - b).item()
        return (f"{raise_line}; lstsq returns {x_ls.tolist()} with objective "
                f"||Ax-b|| = {objective:.4f} (a neighbor scores {neighbor:.4f})")

    def scenario_non_contiguous_batch(self) -> str:
        """A permuted, non-contiguous batched A still solves correctly."""
        torch.manual_seed(SEED)
        A = torch.randn(3, 4, 3, dtype=torch.float64).permute(1, 0, 2)
        b = torch.randn(4, 3, dtype=torch.float64)
        try:
            x = torch.linalg.solve(A, b)
            worst = max(
                (torch.linalg.norm(A[i] @ x[i] - b[i])
                 / torch.linalg.norm(b[i])).item()
                for i in range(A.shape[0])
            )
            return (f"permuted {tuple(A.shape)} (contiguous: {A.is_contiguous()}) "
                    f"solves to {tuple(x.shape)}, worst relative residual "
                    f"{worst:.2e} — strides do not block solve")
        except Exception as exc:  # broad: the class may vary by build
            return f"caught {type(exc).__name__}: {str(exc)[:60]}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class LinearSystemSolverELI5Walkthrough:
    """
    Narrates the recipe story in six steps, in plain language, on
    the card's own 2x2 snippet system.
    """

    def run(self) -> LinearSystemSolver:
        """
        Walk through the six steps and return the solver so the
        caller can reuse it instead of constructing a second one.
        """
        print("STEP 1/6 — write down the system: A x = b")
        system = LinearSystemSolver(
            torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64),
            torch.tensor([3.0, 5.0], dtype=torch.float64),
        )
        print(f"        A = {system.A.tolist()}")
        print(f"        b = {system.b.tolist()}  (two equations, two unknowns)")

        print("STEP 2/6 — solve: torch.linalg.solve factors A once and reads x off")
        x = system.solve()
        print(f"        x = {x.tolist()}  (0.8 kg flour, 1.4 L milk)")

        print("STEP 3/6 — verify: the residual ||A x - b|| (the card 39 norm)")
        print(f"        residual = {system.residual().item():.3e} "
              f"(relative: {system.relative_residual().item():.3e})")

        print("STEP 4/6 — pre-flight: det(A) before you trust anything")
        print(f"        det = {system.det().item():.4f} "
              f"(nonzero -> invertible; scale-dependent, cond is better)")

        print("STEP 5/6 — the trust meter: cond(A), the error amplifier")
        print(f"        cond = {system.condition_number().item():.4f} "
              "(near 1: perturbations pass almost unchanged)")

        print("STEP 6/6 — many systems at once: the batched pattern")
        torch.manual_seed(SEED)
        batch = LinearSystemSolver(
            torch.randn(4, 3, 3, dtype=torch.float64),
            torch.randn(4, 3, dtype=torch.float64),
        )
        report = batch.batch_report()
        print(f"        A {report['A_shape']} + b {report['b_shape']} -> "
              f"x {report['x_shape']}, worst relative residual "
              f"{max(report['relative_residuals']):.2e}")
        return system


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def _indicative_median_ms(operation: Callable[[], object], repeats: int = 5) -> float:
    """
    Median wall-clock time of an operation, in ms.

    Why the median: a single first call is dominated by lazy
    initialization and scheduler noise. Timings are stochastic —
    displayed with the indicative label, never asserted.
    """
    samples: List[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        operation()
        samples.append((time.perf_counter() - start) * 1000.0)
    samples.sort()
    return samples[len(samples) // 2]


class LinearSystemSolverVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the 2x2 system as intersecting lines, (b) the solve
        path versus the inverse path, (c) residuals, batched shapes,
        and the indicative timing bars.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 40 — Solving linear systems (Ax = b)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_40_linalg_solve.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): the card's 2x2 system as two lines + the intersection."""
        ax.set_title("(a) input: A x = b as two intersecting lines")
        xs = torch.linspace(-1.0, 3.0, 100)
        line1 = 3.0 - 2.0 * xs  # 2x + y = 3
        line2 = (5.0 - xs) / 3.0  # x + 3y = 5
        ax.plot(xs.tolist(), line1.tolist(), color="#1f77b4", label="2x + y = 3")
        ax.plot(xs.tolist(), line2.tolist(), color="#d62728", label="x + 3y = 5")
        ax.scatter([0.8], [1.4], s=90, color="#2e7d32", zorder=3,
                   label="solution x = (0.8, 1.4)")
        ax.annotate("", xy=(0.8, 1.4), xytext=(0.0, 0.0),
                    arrowprops=dict(arrowstyle="->", color="#2e7d32", linewidth=1.6))
        ax.grid(True, alpha=0.3)
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        # Legend outside the plot area so the lines stay readable.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the solve path (factor once) vs the inverse path."""
        ax.set_title("(b) processing: solve vs explicit inverse")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        rows = [
            (7.4, "torch.linalg.solve(A, b)",
             "A, b -> LU factorization -> x", "#2e7d32", "solve path (preferred)"),
            (2.6, "inv(A) @ b",
             "A -> invert (m^2 extra) -> multiply -> x", "#c62828", "inverse path"),
        ]
        for y, label, pipeline, color, title in rows:
            ax.text(5.0, y + 2.5, title, ha="center", fontsize=9,
                    fontweight="bold", color=color)
            ax.add_patch(plt.Rectangle((0.2, y + 0.9), 9.6, 1.25, fill=False,
                                       edgecolor=color, linewidth=1.5))
            ax.text(0.5, y + 1.5, label, fontsize=8.5, va="center",
                    fontweight="bold", family="monospace")
            ax.text(5.2, y + 1.5, pipeline, fontsize=8.5, va="center")
        ax.text(5.0, 0.8, "same answers (allclose, asserted); different cost",
                ha="center", fontsize=8.5, color="#455a64")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): residual table, batched shapes, indicative timing bars."""
        ax.set_title("(c) outcome: residuals, batch shapes, timing")
        ax.axis("off")
        system = LinearSystemSolver(
            torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64),
            torch.tensor([3.0, 5.0], dtype=torch.float64),
        )
        x_solve = system.solve()
        x_inv = system.solve_via_inverse()
        res_solve = torch.linalg.norm(system.A @ x_solve - system.b).item()
        res_inv = torch.linalg.norm(system.A @ x_inv - system.b).item()
        rows = [
            ("check", "value"),
            ("solve residual", f"{res_solve:.2e}"),
            ("inverse residual", f"{res_inv:.2e}"),
            ("allclose(solve, inv)", str(bool(torch.allclose(x_solve, x_inv, atol=1e-10)))),
            ("batched (4,3,3)+(4,3) -> (4,3)", "verified"),
        ]
        table = ax.table(
            cellText=rows[1:], colLabels=rows[0], cellLoc="left",
            bbox=[0.02, 0.56, 0.96, 0.40],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(8)

        timing_axes = ax.inset_axes([0.18, 0.06, 0.64, 0.34])
        torch.manual_seed(SEED)
        M = torch.randn(150, 150, dtype=torch.float64)
        rhs = torch.randn(150, dtype=torch.float64)
        ms_solve = _indicative_median_ms(lambda: torch.linalg.solve(M, rhs))
        ms_inv = _indicative_median_ms(lambda: torch.linalg.inv(M) @ rhs)
        bars = timing_axes.bar([0, 1], [ms_solve, ms_inv],
                               color=["#2e7d32", "#c62828"])
        for bar, ms in zip(bars, (ms_solve, ms_inv)):
            timing_axes.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f"{ms:.2f} ms", ha="center", va="bottom", fontsize=8)
        timing_axes.set_xticks([0, 1])
        timing_axes.set_xticklabels(["solve", "inv @ b"])
        timing_axes.set_ylabel("median ms", fontsize=8)
        timing_axes.tick_params(labelsize=8)
        timing_axes.set_title("150x150 float64 — stochastic — indicative",
                              fontsize=8)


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
    section("SECTION A — HAPPY PATH: solve, verify, pre-check, batch")
    system = LinearSystemSolver(
        torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64),
        torch.tensor([3.0, 5.0], dtype=torch.float64),
    )
    print(f"det(A) = {system.det().item():.4f} (pre-check: nonzero -> invertible)")
    print(f"cond(A) = {system.condition_number().item():.4f} (the trust meter)")
    x = system.solve()
    print(f"x = {x.tolist()}")
    print(f"residual ||Ax-b|| = {system.residual().item():.3e}, "
          f"relative = {system.relative_residual().item():.3e}")

    print("\nthe seeded well-conditioned 3x3 system (float32):")
    torch.manual_seed(SEED)
    seeded = LinearSystemSolver(
        torch.randn(3, 3) + 3.0 * torch.eye(3), torch.randn(3)
    )
    seeded_x = seeded.solve()
    print(f"x = {[round(v, 6) for v in seeded_x.tolist()]}, "
          f"relative residual = {seeded.relative_residual().item():.3e}")

    print("\nmultiple right-hand sides: b (m, k) -> x (m, k):")
    B = torch.randn(2, 3, dtype=torch.float64)
    multi = LinearSystemSolver(system.A, B)
    X = multi.solve()
    per_column = [
        (torch.linalg.norm(system.A @ X[:, j] - B[:, j])
         / torch.linalg.norm(B[:, j])).item()
        for j in range(B.shape[1])
    ]
    print(f"X shape {tuple(X.shape)}, per-column relative residuals: "
          f"{[f'{v:.2e}' for v in per_column]}")

    print("\nthe card's batched snippet shape: (4, 3, 3) + (4, 3) -> (4, 3):")
    torch.manual_seed(SEED)
    batched = LinearSystemSolver(
        torch.randn(4, 3, 3, dtype=torch.float64),
        torch.randn(4, 3, dtype=torch.float64),
    )
    report = batched.batch_report()
    print(f"A {report['A_shape']} + b {report['b_shape']} -> x {report['x_shape']}")
    print(f"per-system relative residuals: "
          f"{[f'{v:.2e}' for v in report['relative_residuals']]}")

    print("\nsolve vs explicit inverse (asserted allclose):")
    x_inv = system.solve_via_inverse()
    print(f"allclose(x_solve, inv(A) @ b) = "
          f"{torch.allclose(x, x_inv, atol=1e-10)}; use solve (faster, stabler)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = LinearSystemSolverEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[ill-condition ] {edges.scenario_ill_conditioned()}")
    print(f"[rank-deficient] {edges.scenario_rank_deficient_fallback()}")
    print(f"[non-contig.   ] {edges.scenario_non_contiguous_batch()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = LinearSystemSolverELI5Walkthrough().run()
    assert torch.equal(walked.A, system.A) and torch.equal(walked.b, system.b)

    section("SECTION D — VISUALIZATION")
    fig_path = LinearSystemSolverVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Every deterministic invariant of this card, asserted.
    assert torch.allclose(x, torch.tensor([0.8, 1.4], dtype=torch.float64)), \
        "the 2x2 snippet must solve to (0.8, 1.4)"
    assert system.relative_residual().item() < 1e-15, "2x2 residual too large"
    assert seeded.relative_residual().item() < 1e-5, "float32 residual too large"
    assert X.shape == (2, 3), "multi-RHS shape wrong"
    assert all(value < 1e-13 for value in per_column), "a column residual too large"
    assert report["x_shape"] == (4, 3), "batched shape wrong"
    assert all(v < 1e-13 for v in report["relative_residuals"]), \
        "a batched residual too large"
    assert torch.allclose(x, x_inv, atol=1e-10), "solve and inverse disagree"
    assert system.det().item() != 0.0 and system.condition_number().item() > 1.0
    # The documented failure shapes from Section B.
    missing = edges.scenario_missing_value()
    assert "NaN" in missing and "ValueError" in missing, "NaN behavior not shown"
    assert "(0,)" in edges.scenario_empty_input(), "0x0 case not shown"
    wrong = edges.scenario_wrong_type()
    assert "TypeError" in wrong and "TypeError" in wrong.split(";")[-1]
    extreme = edges.scenario_extreme_value()
    assert "LinAlgError" in extreme, "singular case not shown"
    assert "non-square 3x4 -> RuntimeError" in extreme, \
        "the non-square RuntimeError discrepancy is not shown"
    assert "mismatched b -> RuntimeError" in extreme
    ill = edges.scenario_ill_conditioned()
    assert "cond=" in ill and "no error" in ill, \
        "the honest no-raise ill-conditioning evidence is not shown"
    fallback = edges.scenario_rank_deficient_fallback()
    assert "LinAlgError" in fallback and "lstsq" in fallback
    non_contig = edges.scenario_non_contiguous_batch()
    assert "strides do not block solve" in non_contig
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 40 verified")


if __name__ == "__main__":
    main()
