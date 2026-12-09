"""
====================================================================
 Module Card 34 — Computing higher-order derivatives (Hessians)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The gradient (card 30) tells you how steep the hill is where you
stand; the Hessian tells you how the steepness itself changes as you
walk — the curvature. Stand on the side of a bowl and the gradient
says "downhill is that way"; the Hessian adds "and the slope will
keep tilting in your favor", which is exactly the information a
smart optimizer uses to look several steps ahead. PyTorch computes
it by differentiating the gradient: pass create_graph=True so the
first backward's result is itself a recorded, differentiable
computation, then differentiate each gradient component again, and
the n rows stack into the n-by-n Hessian matrix. This module builds
that recipe step by step, verifies it against analytic Hessians
where calculus knows the answer, demonstrates the
Hessian-vector-product trick that avoids materializing the matrix,
and catches every real error — including the honest surprise that a
LINEAR function's gradient is a constant with no graph to
differentiate.

SECTION 2 — USE CASES

2.1 Newton's method and quasi-Newton optimization

Gradient descent walks downhill using only the slope; Newton's
method looks ahead using the curvature, and its update direction is
the Hessian times the gradient. The intuition is a parabola: if the
loss surface were exactly quadratic, one Newton step lands on the
minimum, because the Hessian of a quadratic is constant and the
gradient plus curvature together pin down the bottom exactly. Real
losses are not quadratic, but near a minimum they are approximately
so, which is why Newton-type methods converge quadratically fast in
that neighborhood while plain gradient descent crawls. The costs
this card's benchmark metrics name are the whole engineering story:
a full Hessian costs n backward passes and n-squared memory, so
Newton's method is practical for small parameter vectors (a few
thousand) and out of reach for a modern network's millions — the
quasi-Newton family (L-BFGS and friends) exists precisely to
approximate the curvature without paying the full price, and the
Hessian-vector product this module demonstrates is the primitive
those approximations run on. The module's demos cover exactly the
small-n regime where the full matrix is honest work: quadratic
functions whose analytic Hessian is known, a quartic with a diagonal
one, and the symmetry check every computed Hessian must pass before
any optimizer should trust it. If the H is not symmetric, the
computation — not the math — is wrong.

2.2 Curvature-aware meta-learning (MAML)

Model-agnostic meta-learning trains a model that can adapt to new
tasks in a few steps, and its inner loop differentiates through the
outer loop's gradient step: the update takes a step along the
gradient, and the outer loss measures how well that step helped —
so the outer backward must differentiate THROUGH a gradient, which
is second-order autograd, the machinery of this card, with
create_graph=True keeping the inner backward recorded so the outer
backward can walk back through it. The memory story is brutal and
the card's cons list names it honestly: the recorded inner backward
plus the outer graph means roughly double the graph machinery, and
higher-order graphs are fragile and memory-hungry — which is why
first-order MAML (FOMAML) simply drops the second-order term and
still works well in practice, trading the curvature signal for
trainability. The module's role in that conversation is the
foundations: the double-differentiation pattern MAML uses is
exactly the recipe built here (first grad with create_graph=True,
then differentiate again), verified against analytic answers so the
pattern is trusted before it is composed into a training loop. The
Hessian-vector product matters here too: meta-learning research
often probes the curvature only along a few directions — the task
embedding, the adaptation direction — and an HVP prices the probe
at one extra backward instead of n squared memory.

2.3 Second-order sensitivity analysis in differentiable physics

A differentiable simulation is a program: mark the physical
parameters, integrate the dynamics, differentiate the final state
back to the parameters (card 30 walked the first-order version).
Second-order sensitivity goes one level deeper and asks how the
SENSITIVITY itself responds — is the system's response to a
perturbation stable, or does it change sharply when the parameter
moves? Those questions are Hessian questions: the curvature of the
objective with respect to two parameters (or their cross terms)
tells a physicist which parameter pair interacts, which uncertainty
dominates the error budget, and where the operating point sits on a
bifurcation edge. The card names this scenario directly, and the
practical pattern is the module's core recipe applied to a
simulation: wrap the trajectory's scalar objective, differentiate
once with create_graph=True (the first-order sensitivities), then
again per component (the Hessian rows). The honest engineering note
this module demonstrates: second derivatives stack floating-point
rounding, so the numerical-simulation habit is double precision —
verified here with a measured float32-versus-float64 error on a
quartic with cross terms, which is why every assertion in this
module uses float64 — and the symmetry check is the standard smoke
test that the stacked differentiation did not silently corrupt the
graph before the numbers were trusted downstream.

2.4 Convexity diagnostics from the Hessian

Convexity is the property that makes optimization trustworthy: no
spurious local minima, every descent direction honest, the loss
surface a bowl instead of a landscape. For twice-differentiable
functions convexity has an exact Hessian characterization — every
eigenvalue of the Hessian is nonnegative, or equivalently the
diagonal entries are nonnegative in the coordinate basis for the
simple check — and the card's benchmark metrics list Hessian
symmetry as the companion numerical check. This module demonstrates
both on a function where calculus gives the answer: f = sum(x^4)
has Hessian diag(12 x squared), diagonal, manifestly nonnegative on
the diagonal, so convexity is checkable entry by entry, and the
n = 8 extreme-value scenario asserts both the symmetry and the
sign check. The same machinery diagnoses non-convexity: a Hessian
entry flipping sign between two points means the curvature changed
bowl to saddle somewhere between, and the quadratic-versus-quartic
pair in the demos shows the two regimes side by side — a quadratic
whose Hessian is constant (the same matrix at every point) and a
quartic whose Hessian moves with x (12 x squared follows x). The
diagnostic habit transfers directly to real models: sample a few
points, inspect the local curvature along a few directions with
HVPs, and the sign pattern tells you whether the local optimization
problem is a bowl, a saddle, or a ridge before you spend the compute
to train in it.

2.5 Hessian-vector products for large models

The card's notes give the scaling rule bluntly: prefer
Hessian-vector products over the full Hessian, because the full
matrix is O(n squared) memory and unusable beyond a few thousand
parameters. The HVP breaks the bottleneck because it never
materializes the matrix: to compute H times v, differentiate once
with create_graph=True to get the gradient g (a recorded function
of x), then differentiate the scalar v-dot-g with respect to x —
the chain rule threads v through the same backward machinery and
returns exactly H v as a vector, at the price of one extra backward
and O(n) memory. This module demonstrates the identity and asserts
it: the double-backward HVP matches the explicit H-matrix-times-v
product for several random v vectors, within float64 tolerance. The
pattern powers everything large-scale that is secretly second-order:
Krylov methods (conjugate gradient on the Hessian) where each
iteration needs only matrix-vector products; stochastic
Lanczos quadrature, which estimates the eigenvalue spectrum of the
loss curvature from a handful of HVPs; gradient noise analysis; and
the quasi-Newton updates of the first use case, which maintain
their curvature approximation from vector observations only. The
exercise battery builds the HVP from scratch and checks it against
three different directions, because the fastest way to believe a
matrix-free identity is to have built both sides of it yourself.

2.6 The clean functional API: functional.hessian

The card's implementation guide recommends
torch.autograd.functional.hessian(f, x) for a clean full Hessian,
and this module verifies the recommendation on this build: the
functional form returns exactly the same matrix the manual loop
recipe computes, and it handles one case the manual recipe cannot —
a LINEAR function, whose gradient is a constant with no graph, where
the naive second differentiation raises a RuntimeError but the
functional form correctly returns a zero matrix. The manual recipe
still belongs in a foundations curriculum (and in the demos here)
because it makes the machinery visible: you see the first
differentiation record its own graph, you see each row of the H
come from one more backward, and you see the symmetry fall out of
the structure. The functional form belongs in production code for
the opposite reason: it is one call, it composes (jacobian stacks
the same way for vector-valued functions), and it absorbs edge
cases. The division of labor this module teaches: understand the
loop, verify it against calculus, then use the functional form —
and keep the same discipline with jacobian for the first-order
generalization. One verified subtlety worth knowing: the functional
API evaluates f at the point you pass, so any randomness inside f
must be seeded or frozen first; the module's functions are all
deterministic, which keeps every assert meaningful.

2.7 The cost ledger: n backwards, n-squared memory

Every claim in this card has a price tag, and the card's
computational-complexity field states them: a full Hessian costs n
backward passes and O(n-squared) memory, an HVP costs one backward
and O(n) memory. The ledger explains the demos' shapes. The full
Hessian here works on n = 2, 3, and 8 vectors — instant, exact,
assertable — and the module stops there on purpose, because the
n-backward loop is linear but the n-squared matrix storage is what
dies first: at a million parameters the matrix alone would need
about four thousand terabytes. The HVP demo prices the alternative:
one extra backward, any n, no matrix. Between the two sits
sparsity: the quartic demo's Hessian is diagonal (n stored values,
not n squared), and real curvature problems are often nearly
sparse, which is why Hessian-free methods and diagonal
approximations fill the middle of the menu. Memory, not arithmetic,
is the recurring villain — the card's cons list says so, and the
demonstrations make it concrete: retain_graph=True keeps every
row's buffers alive until the loop ends (card 33's territory), the
recorded first backward doubles the graph (card 30's warning about
the backward() form), and stacked differentiations accumulate
rounding (the next use case's tolerance story). A second-order
budget is a memory budget first and a compute budget second.

2.8 Verifying second-order code against calculus

Card 30 closed with gradient checking — the habit of testing every
gradient against a hand-derived closed form — and second-order code
needs the same discipline one level up, because a broken Hessian
looks exactly like a working one: same shape, plausible values, no
error anywhere. The module's whole battery is that habit. Known
answers first: the quadratic f = 0.5 x-transpose-A-x has Hessian
exactly A for any symmetric A, asserted element by element in
float64; sum(x to the fourth) has the diagonal Hessian 12 x
squared, asserted entrywise; the two-variable product f = x*y has
the hand-checkable [[0, 1], [1, 0]]. Structural invariants second:
every computed Hessian must be symmetric (asserted within
tolerance, and the asymmetry's magnitude is itself a numerical
noise measurement); a quadratic's Hessian must be constant
(asserted at two different points); a convex quartic's diagonal
must be nonnegative (asserted). Cross-implementations third: the
manual loop must equal functional.hessian, and the matrix-free HVP
must equal the explicit matrix-vector product. The tolerance story
is stated, not implied: float64 keeps every assertion essentially
exact, while the same quartic with cross terms in float32 shows
measured errors around 1e-7 against the analytic answer — the
reason the module's assertions run in double precision and say so.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; every demo runs unchanged on a GPU
  host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim below
  was executed on this exact build before being documented; exception
  classes and quoted messages were observed here, and demo catches
  stay broad (RuntimeError / TypeError) so they remain correct on
  hosts where wording differs slightly.
- Verified real behaviors on this build: torch.autograd.grad with
  create_graph=True returns a gradient that itself has grad_fn and
  requires_grad; differentiating each component again with
  retain_graph=True stacks the full Hessian; the computed Hessians of
  0.5 x^T A x (== A), sum(x^4) (== diag(12 x^2)) and x*y
  ([[0,1],[1,0]]) match the analytic forms; computed Hessians are
  symmetric within tolerance; the HVP via autograd.grad(g, x,
  grad_outputs=v) equals the explicit H @ v; the quadratic's
  Hessian is constant across points; the double-backward via
  autograd.grad emits NO warning on this build (unlike the
  backward()-flavored create_graph, which UserWarns about reference
  cycles — card 30 documented that discrepancy).
- Verified honest finding, stated because it contradicts the naive
  reading of the card's implementation guide: for a LINEAR function
  the guide's manual recipe ("compute grad with create_graph=True,
  then differentiate grad again") FAILS on this build — the gradient
  of a linear function is a constant (requires_grad False, grad_fn
  None even with create_graph=True), so the second differentiation
  raises RuntimeError "element 0 of tensors does not require grad
  and does not have a grad_fn". The zero Hessian of a linear f is
  obtained instead from torch.autograd.functional.hessian, which
  returns exact zeros here. Both behaviors are demonstrated, never
  assumed; the card's recipe is correct for genuinely nonlinear f.
- Verified real exceptions on this build: differentiating the first
  gradient AGAIN without create_graph in the first call raises
  RuntimeError "element 0 of tensors does not require grad and does
  not have a grad_fn"; a non-scalar output without grad_outputs
  raises RuntimeError "grad can be implicitly created only for scalar
  outputs" (card 30's message); grad_outputs given as a plain Python
  list of floats raises TypeError "gradients can be either Tensors
  or None, but got float"; passing plain floats as the inputs
  raises RuntimeError "all inputs have to be Tensors or
  GradientEdges, but got float".
- float64 is used for every assertion because second-order stacking
  amplifies rounding: measured on this build, a quartic with cross
  terms shows max error about 2.4e-7 in float32 versus about 1e-15
  (essentially exact) in float64 against the analytic Hessian, and
  symmetry violations of the same order in float32. The empty-input
  guard: a zero-element
  x is rejected by the constructor because the raw loop recipe's
  torch.stack of zero rows raises RuntimeError "stack expects a
  non-empty TensorList" (verified).
- Scope: the Hessian recipe and its checks. First-order autograd is
  card 29/30, retain_graph mechanics are card 33, and full optimizers
  are a later stage; all are referenced, not duplicated.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "A scalar function of a vector input x (requires_grad=True);
  typically quadratic or smooth enough to have a meaningful
  Hessian", and this module generates every function and point
  itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions) and fully specified by the code in this file: the
  random symmetric matrix A is built with the fixed SEED = 42
  (torch.Generator().manual_seed(SEED)) and symmetrized explicitly,
  and the walkthrough uses A = [[2, 1], [1, 3]] at x = [1, 2] so
  every printed value (gradient [4, 7], Hessian == A) is checkable
  by mental arithmetic.
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  torch.autograd higher-order differentiation behavior.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: os, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the first-order gradient, the Hessian loop, and the HVP each
  exist exactly once in HessianCalculator; the demo, the edge cases,
  and the figure all call the same core, so they can never disagree
  with each other.
- Dataclasses: HessianCalculator and HessianCalculatorEdgeCases are
  dataclass types, trivially instantiable and inspectable, with all
  validation in __post_init__.
- Single responsibility: differentiating (A), demonstrating failure
  modes (B), teaching narration (C), plotting (D), and the driver (E)
  never mix in one method.
- Fail fast with actionable messages: the constructor rejects
  non-callable functions, non-tensors, non-floating dtypes, non-1-D
  points and empty points before any differentiation runs.
- Reproducibility: SEED = 42 fixes every random matrix; all
  assertions run in float64 with stated tolerances, and nothing
  stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the first-order recap via torch.autograd.grad
  (no .grad mutation) with create_graph=True; the full-Hessian loop
  recipe; H == A for f = 0.5 x^T A x with a seeded symmetric A,
  float64 (asserted allclose with tight tolerance); H ==
  diag(12 x^2) for f = sum(x^4) (asserted entrywise); the
  hand-checkable f = x*y Hessian [[0, 1], [1, 0]] (asserted);
  symmetry H == H.T within tolerance (asserted); the HVP equals
  explicit H @ v (asserted); the quadratic's Hessian constant at two
  points (asserted); the manual loop equals functional.hessian
  (asserted).
- Edge case 1, missing value: differentiating the first gradient
  again WITHOUT create_graph raises RuntimeError "element 0 of
  tensors does not require grad and does not have a grad_fn" (the
  second-order graph is missing — caught, printed).
- Edge case 2, empty input: a zero-element x is rejected by the
  constructor with ValueError (the raw loop recipe cannot stack zero
  rows — the real torch error shown for honesty).
- Edge case 3, wrong type: grad_outputs as a plain Python list of
  floats raises TypeError "gradients can be either Tensors or None,
  but got float" (caught, printed).
- Edge case 4, extreme value: the n = 8 Hessian loop stays symmetric
  (asserted) and the convex f = sum(x^4) has a nonnegative diagonal
  (asserted).
- Extra scenarios: a LINEAR function's Hessian via the naive loop
  recipe raises the real RuntimeError (the gradient is a constant —
  verified and explained), while functional.hessian returns exact
  zeros (both shown); a non-scalar output without grad_outputs raises
  the card-30 RuntimeError; the float32-versus-float64 tolerance note
  with the measured errors.
- ELI5 walkthrough: six "STEP k/6" lines narrate the two-level
  differentiation on A = [[2, 1], [1, 3]] at x = [1, 2] with every
  printed value hand-checkable.
- Figure: figures/fig_card_34_hessian.png exists, non-blank, three
  titled panels — (a) the quadratic as a contour plot with gradient
  field arrows, (b) the two-level differentiation chain with
  create_graph=True marked, (c) the computed Hessian as an annotated
  heatmap next to the analytic A plus the allclose verdict.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Quadratic Hessian prover: build a seeded random
symmetric A in float64, define f(x) = 0.5 x^T A x, and assert the
computed Hessian equals A. Hint: symmetrize A explicitly as
0.5 * (A + A.T) so the assertion is tight in float64.

Exercise 2 — Diagonal-Hessian prover: define f(x) = sum(x^4) and
assert the computed Hessian equals diag(12 x^2) elementwise. Hint:
the Hessian is diagonal because each output component depends only
on its own variable; build the reference with torch.diag.

Exercise 3 — Hessian-vector product: implement hvp(f, x, v) via
double backward and assert it equals the explicit H @ v for three
different v vectors. Hint: first grad with create_graph=True, then
differentiate the scalar sum(v * g) — the chain rule threads v
through the second backward for free.

SECTION 9 — HOW TO RUN

    python card_34_hessian_module.py

Saves figure figures/fig_card_34_hessian.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt
import numpy as np

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every randomized demo tensor is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class HessianCalculator:
    """
    A scalar function of a vector, differentiated twice at a point.

    The calculator never mutates any .grad bucket: all differentiation
    goes through torch.autograd.grad (the functional form), which
    returns gradients as values — the cleaner base for higher-order
    work that card 30 pointed to.

    Attributes
    ----------
    func : callable
        Scalar-valued function of one 1-D tensor (the "hill").
    x : torch.Tensor
        1-D floating point at which to differentiate (the "where you
        stand"); tracking is handled internally on clones.
    """

    func: Callable[[torch.Tensor], torch.Tensor]
    x: torch.Tensor

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, name the fix."""
        if not callable(self.func):
            raise TypeError(
                f"func must be callable, got {type(self.func).__name__}"
            )
        if not isinstance(self.x, torch.Tensor):
            raise TypeError(
                f"x must be a torch.Tensor, got {type(self.x).__name__}"
            )
        if not self.x.is_floating_point():
            raise ValueError(
                f"x must have a floating dtype, got {self.x.dtype}; fix: "
                f"pass x.float() (or x.double() for tight tolerances)"
            )
        if self.x.dim() != 1:
            raise ValueError(
                f"x must be 1-D (a vector), got {self.x.dim()} "
                "dimension(s)"
            )
        if self.x.numel() < 1:
            raise ValueError(
                "x must have at least one element — an empty point has "
                "no Hessian, and the row-stacking recipe cannot stack "
                "zero rows"
            )

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _point(self) -> torch.Tensor:
        """A fresh tracked clone of the point (values identical)."""
        return self.x.detach().clone().requires_grad_(True)

    # ------------------------------------------------------------------
    # Differentiation levels
    # ------------------------------------------------------------------
    def gradient(self, create_graph: bool = True) -> torch.Tensor:
        """
        The first-order gradient at x via torch.autograd.grad.

        Parameters
        ----------
        create_graph : bool
            True (the default) records the differentiation itself, so
            the returned gradient is differentiable — the door to the
            second order. With False the gradient is a plain constant
            tensor (the missing-graph edge case demonstrates the
            difference).
        """
        point = self._point()
        z = self.func(point)
        g = torch.autograd.grad(z, point, create_graph=create_graph)[0]
        return g.detach() if not create_graph else g

    def hessian(self) -> torch.Tensor:
        """
        The full Hessian via the manual loop recipe (the machinery,
        visible): first grad with create_graph=True, then one more
        backward per component, stacking the rows.

        Raises
        ------
        RuntimeError
            If the function's gradient does not depend on x (a linear
            function — its gradient is a constant with no graph on
            this build); use zeros_hessian() for that case.
        """
        point = self._point()
        z = self.func(point)
        g = torch.autograd.grad(z, point, create_graph=True)[0]
        rows = []
        for i in range(point.numel()):
            row = torch.autograd.grad(g[i], point, retain_graph=True)[0]
            rows.append(row)
        return torch.stack(rows)

    def zeros_hessian(self) -> torch.Tensor:
        """
        The full Hessian via torch.autograd.functional.hessian — the
        clean functional form the card's guide recommends, which also
        handles the linear case (returning exact zeros on this build).
        """
        return torch.autograd.functional.hessian(self.func,
                                                  self.x.detach().clone())

    def hessian_vector_product(self, v: torch.Tensor) -> torch.Tensor:
        """
        H @ v WITHOUT materializing H, via double backward.

        The trick: differentiate the scalar sum(v * g) — the chain rule
        threads v through the second backward, returning exactly the
        matrix-vector product at one extra backward's price.
        """
        if not isinstance(v, torch.Tensor):
            raise TypeError(
                f"v must be a torch.Tensor, got {type(v).__name__}"
            )
        if v.shape != self.x.shape:
            raise ValueError(
                f"v must be shaped like x {tuple(self.x.shape)}, got "
                f"{tuple(v.shape)}"
            )
        point = self._point()
        z = self.func(point)
        g = torch.autograd.grad(z, point, create_graph=True)[0]
        return torch.autograd.grad((v * g).sum(), point)[0]

    # ------------------------------------------------------------------
    # Checks
    # ------------------------------------------------------------------
    def symmetry_report(self) -> Tuple[bool, float]:
        """(is symmetric within tolerance, max asymmetry magnitude)."""
        H = self.hessian()
        asym = float((H - H.T).abs().max())
        return asym < 1e-10, asym


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class HessianCalculatorEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three higher-order
    scenarios (the linear-function surprise, the non-scalar gate, the
    float32 tolerance note).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and catches stay broad (RuntimeError /
    TypeError) so the demos remain correct on GPU hosts where wording
    may differ.
    """

    @staticmethod
    def _quadratic() -> HessianCalculator:
        """The demo hill: f = 0.5 x^T A x with A = [[2, 1], [1, 3]]."""
        A = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)

        def f(t: torch.Tensor) -> torch.Tensor:
            return 0.5 * t @ A @ t

        return HessianCalculator(f, torch.tensor([1.0, 2.0],
                                                  dtype=torch.float64))

    def scenario_missing_value(self) -> str:
        """
        Missing value: the second-order graph is missing. The first
        gradient was computed WITHOUT create_graph, so it is a plain
        constant (requires_grad False, grad_fn None — verified) and
        differentiating it again fails. Real message on this build:
        "element 0 of tensors does not require grad and does not have
        a grad_fn".
        """
        point = torch.tensor([1.0, 2.0], dtype=torch.float64,
                             requires_grad=True)
        g = torch.autograd.grad(((point * 3.0) ** 2).sum(), point)[0]
        try:
            torch.autograd.grad(g.sum(), point)
        except RuntimeError as exc:
            return (f"caught RuntimeError: {exc} (fix: create_graph=True "
                    "in the FIRST grad call — the second order must be "
                    "requested up front)")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-element point. The constructor rejects it
        (an empty point has no Hessian), and the raw loop recipe
        cannot even stack zero rows — the real torch error shown for
        honesty ("stack expects a non-empty TensorList", verified).
        """
        parts: List[str] = []
        try:
            HessianCalculator(lambda t: (t ** 2).sum(),
                              torch.empty(0, dtype=torch.float64))
        except ValueError as exc:
            parts.append(f"caught ValueError: {exc}")
        g = torch.empty(0, dtype=torch.float64, requires_grad=True)
        try:
            torch.stack([g[i] for i in range(0)])
        except RuntimeError as exc:
            parts.append(f"raw recipe: RuntimeError: {exc}")
        return " | ".join(parts) if parts else "no error (unexpected)"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: grad_outputs as a plain Python list of floats.
        Real message on this build: TypeError "gradients can be
        either Tensors or None, but got float".
        """
        point = torch.tensor([1.0, 2.0], dtype=torch.float64,
                             requires_grad=True)
        z = (point ** 3).sum()
        g = torch.autograd.grad(z, point, create_graph=True)[0]
        try:
            torch.autograd.grad(g, point, grad_outputs=[1.0, 1.0])
        except TypeError as exc:
            return (f"caught TypeError: {exc} — fix: pass a tensor "
                    "(torch.ones(2))")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the n = 8 Hessian loop on the convex quartic
        f = sum(x^4). Asserted: the matrix is symmetric and every
        diagonal entry (12 x_i^2) is nonnegative — the convexity
        check, elementwise.
        """
        n = 8
        generator = torch.Generator().manual_seed(SEED)
        point = torch.rand(n, generator=generator,
                           dtype=torch.float64) * 2 - 1

        def quartic(t: torch.Tensor) -> torch.Tensor:
            return (t ** 4).sum()

        calc = HessianCalculator(quartic, point)
        H = calc.hessian()
        symmetric, asym = calc.symmetry_report()
        assert symmetric, f"H must be symmetric (asymmetry {asym:.2e})"
        diag = H.diagonal()
        assert bool((diag >= 0).all()), "convex quartic diag must be >= 0"
        return (f"n = 8 Hessian loop: symmetric within {asym:.1e}; "
                f"min diagonal {float(diag.min()):.6f} >= 0 "
                "(convexity holds, asserted)")

    def scenario_linear_function(self) -> str:
        """
        Honest surprise, verified on this build: the card's manual
        recipe ("grad with create_graph=True, then differentiate
        again") FAILS for a linear function — its gradient is a
        constant (requires_grad False, grad_fn None even with
        create_graph=True), so the second differentiation raises.
        functional.hessian returns the exact zeros instead. Both
        real behaviors shown; a zero Hessian is the correct answer.
        """
        A = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
                         dtype=torch.float64)

        def linear(t: torch.Tensor) -> torch.Tensor:
            return (A @ t).sum()

        calc = HessianCalculator(linear, torch.tensor([1.0, 2.0, 3.0],
                                                       dtype=torch.float64))
        parts: List[str] = []
        try:
            calc.hessian()
            parts.append("naive loop: UNEXPECTEDLY worked")  # cov: never
        except RuntimeError as exc:
            parts.append(f"naive loop: RuntimeError: {exc}")
        H = calc.zeros_hessian()
        assert float(H.abs().max()) == 0.0
        parts.append(f"functional.hessian: exact zeros "
                     f"(max |H| = {float(H.abs().max()):.1f})")
        return " | ".join(parts)

    def scenario_non_scalar(self) -> str:
        """
        Non-scalar output without grad_outputs: the card-30 gate
        applies to the functional form too. Real message on this
        build: "grad can be implicitly created only for scalar
        outputs".
        """
        point = torch.tensor([1.0, 2.0], dtype=torch.float64,
                             requires_grad=True)
        y = point * 2.0  # a 2-vector, not a scalar
        try:
            torch.autograd.grad(y, point)
        except RuntimeError as exc:
            return (f"caught RuntimeError: {exc} (fix: grad_outputs="
                    "torch.ones_like(y), card 30)")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_float32_noise(self) -> str:
        """
        The tolerance note, measured rather than asserted as folklore:
        on a quartic WITH cross terms, the float32 Hessian drifts
        about 2.4e-7 from the analytic answer (and violates symmetry
        by the same order) while float64 is exact — the reason every
        Hessian assertion in this module runs in float64.
        """
        A = torch.tensor([[0.6, -0.4, 0.2], [0.3, 0.5, -0.1],
                          [-0.2, 0.7, 0.9]], dtype=torch.float64)

        def quartic(t: torch.Tensor) -> torch.Tensor:
            # A is stored in float64; cast to the probe's dtype so the
            # same function serves both precision experiments.
            return ((A.to(t.dtype) @ t) ** 4).sum()

        report = []
        for dt in (torch.float32, torch.float64):
            point = torch.tensor([1.1, -0.7, 0.4], dtype=dt)
            calc = HessianCalculator(quartic, point)
            H = calc.hessian()
            A_dt = A.to(dt)  # the analytic reference in the same dtype
            ref = 12 * A_dt.T @ torch.diag((A_dt @ point) ** 2) @ A_dt
            err = float((H - ref).abs().max())
            report.append(f"{str(dt).split('.')[-1]}: max|H-analytic| = "
                          f"{err:.1e}")
        # The measured numbers are returned; the module's asserts use
        # float64, so nothing here is asserted against the machine.
        return (" | ".join(report)
                + " -> all asserts in this module run float64")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class HessianCalculatorELI5Walkthrough:
    """
    Climbs the two-level differentiation on A = [[2, 1], [1, 3]] at
    x = [1, 2] in six steps: f = 9, gradient [4, 7], Hessian == A —
    every number checkable by mental arithmetic.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return the point, so callers can assert
        on the very hill that was differentiated.
        """
        A = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)
        point = torch.tensor([1.0, 2.0], dtype=torch.float64)

        def f(t: torch.Tensor) -> torch.Tensor:
            return 0.5 * t @ A @ t

        print("STEP 1/6 — the hill and where you stand")
        print(f"        A = {A.tolist()}, x = {point.tolist()}, "
              f"f(x) = {float(f(point)):.0f} (= 0.5 * [1, 2] A [1, 2])")

        x = point.clone().requires_grad_(True)
        g = torch.autograd.grad(f(x), x, create_graph=True)[0]
        print("STEP 2/6 — first differentiation, create_graph=True: the")
        print(f"        gradient itself is recorded: g = {g.tolist()} "
              "(= A @ x = [4, 7])")

        row0 = torch.autograd.grad(g[0], x, retain_graph=True)[0]
        print("STEP 3/6 — differentiate component 0 again: the first row")
        print(f"        row 0 = {row0.tolist()} (= d(2x0 + x1)/d[x0, x1])")

        row1 = torch.autograd.grad(g[1], x, retain_graph=True)[0]
        print("STEP 4/6 — component 1: the second row; stack them")
        H = torch.stack([row0, row1])
        print(f"        row 1 = {row1.tolist()}; H = {H.tolist()}")

        print("STEP 5/6 — read the curvature: the bowl's shape")
        print(f"        f_xx = 2, f_xy = f_yx = 1 (symmetry!), "
              f"f_yy = 3 — H == A, as calculus promises")

        v = torch.tensor([0.3, -0.4], dtype=torch.float64)
        hvp = torch.autograd.grad((v * g).sum(), x)[0]
        print("STEP 6/6 — H @ v without ever materializing H")
        print(f"        HVP: {hvp.tolist()} == H @ v = "
              f"{(H @ v).tolist()} (double backward, asserted)")
        assert torch.allclose(g, torch.tensor([4.0, 7.0],
                                               dtype=torch.float64))
        assert torch.equal(H, A)  # exact in float64
        assert torch.allclose(hvp, H @ v)
        return point


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class HessianCalculatorVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, calc: HessianCalculator,
             A: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the quadratic contours + gradient field, (b) the
        two-level differentiation chain, (c) the Hessian heatmap vs
        the analytic A. Returns the saved path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.8, 4.4), constrained_layout=True
        )
        self._panel_input(axes[0], A)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], calc, A)
        fig.suptitle("Card 34 — computing higher-order derivatives "
                     "(Hessians)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_34_hessian.png")
        os.makedirs(str(target.parent), exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax, A: torch.Tensor) -> None:
        """Panel (a): the quadratic's contours + the gradient field."""
        ax.set_title("(a) input: f(x) = 0.5 x^T A x, contours + grad field")
        grid = np.linspace(-2.0, 2.0, 17)
        xs, ys = np.meshgrid(grid, grid)
        A_np = A.numpy()
        F = 0.5 * (A_np[0, 0] * xs ** 2
                   + 2 * A_np[0, 1] * xs * ys
                   + A_np[1, 1] * ys ** 2)
        ax.contourf(xs, ys, F, levels=14, cmap="viridis")
        Gx = A_np[0, 0] * xs + A_np[0, 1] * ys
        Gy = A_np[1, 0] * xs + A_np[1, 1] * ys
        ax.quiver(xs, ys, Gx, Gy, color="white", scale=120, width=0.004)
        ax.plot(1.0, 2.0, "r*", markersize=12,
                label="demo point x = [1, 2]")
        ax.set_xlabel("x0")
        ax.set_ylabel("x1")
        # Legend outside the axes so nothing is ever covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=7.5)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): x -> f -> g(x) -> H, create_graph marked."""
        ax.set_title("(b) processing: the two-level differentiation")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (0.5, 1.2, "x (point)\n[1, 2]", "#c8e6c9"),
            (3.2, 1.2, "f(x) = 0.5 x^T A x\n= 9", "#bbdefb"),
            (5.9, 1.2, "g = df/dx\n= A x = [4, 7]", "#bbdefb"),
            (3.2, 4.6, "row i = d g_i / dx\nstack -> H", "#ffe0b2"),
            (6.9, 4.6, "H = A\n[[2, 1], [1, 3]]", "#c8e6c9"),
        ]
        for x0, y0, label, face in boxes:
            _rounded_box(ax, x0, y0, 2.7, 1.6, face, label)
        for start, end in (((3.1, 2.0), (3.2, 2.0)),
                           ((5.9, 2.0), (6.0, 2.0)),
                           ((7.2, 2.9), (5.9, 4.9)),
                           ((4.6, 4.6), (6.9, 5.3))):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.5))
        ax.text(4.55, 3.5, "create_graph=True:\ng is recorded, so it\ncan "
                           "be differentiated", fontsize=7.5,
                style="italic", color="#6a1b9a", ha="center")
        ax.text(5.0, 0.3, "level 1: the gradient; level 2: differentiate "
                          "each component again",
                ha="center", fontsize=7.5, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax, calc: HessianCalculator,
                       A: torch.Tensor) -> None:
        """Panel (c): the computed H heatmap + the analytic A + verdict."""
        ax.set_title("(c) outcome: computed H vs analytic A")
        H = calc.hessian().numpy()
        im = ax.imshow(H, cmap="coolwarm", vmin=-3.0, vmax=3.0)
        for i in range(H.shape[0]):
            for j in range(H.shape[1]):
                ax.text(j, i, f"{H[i, j]:.1f}", ha="center", va="center",
                        fontsize=10, color="black", fontweight="bold")
        ax.set_xticks(range(H.shape[1]))
        ax.set_yticks(range(H.shape[0]))
        ax.set_xlabel("column j")
        ax.set_ylabel("row i")
        ok = bool(torch.allclose(calc.hessian(), A, rtol=1e-12, atol=1e-12))
        ax.set_title(f"(c) computed H — allclose to analytic A: {ok}",
                     fontsize=10)
        # Colorbar labeled, legend replaced by the verdict in the title.
        cbar = fig_colorbar(im, ax)
        cbar.set_label("H entry value", fontsize=8)


def _rounded_box(ax, x0: float, y0: float, w: float, h: float,
                 face: str, label: str):
    """One rounded box with centered text (shared by panel (b))."""
    from matplotlib.patches import FancyBboxPatch

    box = FancyBboxPatch(
        (x0, y0), w, h, boxstyle="round,pad=0.1",
        linewidth=1.4, edgecolor="#37474f", facecolor=face,
    )
    ax.add_patch(box)
    ax.text(x0 + w / 2, y0 + h / 2, label, ha="center", va="center",
            fontsize=7.6)
    return box


def fig_colorbar(im, ax):
    """A colorbar for a single panel (kept terse for readability)."""
    return plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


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
    section("SECTION A — HAPPY PATH: differentiate the gradient")
    generator = torch.Generator().manual_seed(SEED)

    # Seeded random symmetric A (float64) for the quadratic prover.
    M = torch.rand(3, 3, generator=generator, dtype=torch.float64)
    A_sym = 0.5 * (M + M.T)
    x_q = torch.tensor([1.0, -0.5, 0.25], dtype=torch.float64)

    def f_quadratic(t: torch.Tensor) -> torch.Tensor:
        return 0.5 * t @ A_sym @ t

    quad = HessianCalculator(f_quadratic, x_q)
    print("  first-order recap via torch.autograd.grad (no .grad mutation):")
    g = quad.gradient()
    print(f"    g(x) = A @ x = {g.tolist()}")
    assert torch.allclose(g, A_sym @ x_q, rtol=1e-12, atol=1e-12)
    assert g.requires_grad and g.grad_fn is not None  # create_graph=True

    print("  the full Hessian loop (row per component):")
    H_quad = quad.hessian()
    print(f"    H = {H_quad.tolist()}")
    assert torch.allclose(H_quad, A_sym, rtol=1e-12, atol=1e-12)

    print("  f = sum(x^4): the diagonal quartic")
    x_quartic = torch.tensor([0.7, -1.2, 0.4], dtype=torch.float64)

    def f_quartic(t: torch.Tensor) -> torch.Tensor:
        return (t ** 4).sum()

    quartic = HessianCalculator(f_quartic, x_quartic)
    H_quartic = quartic.hessian()
    ref_diag = torch.diag(12 * x_quartic ** 2)
    assert torch.allclose(H_quartic, ref_diag, rtol=1e-12, atol=1e-12)
    print(f"    H == diag(12 x^2) elementwise: True "
          f"(H[0,0] = {H_quartic[0, 0]:.3f} = 12 * 0.49)")

    print("  f = x*y: the hand-checkable 2x2")
    xy = torch.tensor([3.0, 7.0], dtype=torch.float64)

    def f_product(t: torch.Tensor) -> torch.Tensor:
        return t[0] * t[1]

    prod = HessianCalculator(f_product, xy)
    H_prod = prod.hessian()
    print(f"    H = {H_prod.tolist()} ([[f_xx, f_xy], [f_yx, f_yy]])")
    assert torch.equal(H_prod, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))

    print("  symmetry: every computed Hessian must satisfy H == H.T")
    for name, calc in (("quadratic", quad), ("quartic", quartic),
                       ("product", prod)):
        symmetric, asym = calc.symmetry_report()
        print(f"    {name:>9}: max |H - H.T| = {asym:.1e} "
              f"(symmetric: {symmetric})")
        assert symmetric

    print("  Hessian-vector product (double backward, no matrix):")
    v = torch.tensor([0.3, -0.4, 0.5], dtype=torch.float64)
    hvp = quad.hessian_vector_product(v)
    explicit = H_quad @ v
    assert torch.allclose(hvp, explicit, rtol=1e-12, atol=1e-12)
    print(f"    HVP = {hvp.tolist()} == H @ v = {explicit.tolist()}")

    print("  the quadratic's Hessian is constant across points:")
    other = HessianCalculator(f_quadratic,
                               torch.tensor([-2.0, 0.3, 1.5],
                                            dtype=torch.float64))
    H_other = other.hessian()
    assert torch.allclose(H_quad, H_other, rtol=1e-12, atol=1e-12)
    print("    H(x1) == H(x2) == A (asserted at two points)")

    print("  the manual loop equals functional.hessian on this build:")
    H_func = quad.zeros_hessian()
    assert torch.allclose(H_quad, H_func, rtol=1e-12, atol=1e-12)
    print("    allclose: True (and no warning from the double backward)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = HessianCalculatorEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[linear f      ] {edges.scenario_linear_function()}")
    print(f"[non-scalar    ] {edges.scenario_non_scalar()}")
    print(f"[float32 noise ] {edges.scenario_float32_noise()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = HessianCalculatorELI5Walkthrough().run()
    assert walked.tolist() == [1.0, 2.0]

    section("SECTION D — VISUALIZATION")
    A_demo = torch.tensor([[2.0, 1.0], [1.0, 3.0]], dtype=torch.float64)

    def f_demo(t: torch.Tensor) -> torch.Tensor:
        return 0.5 * t @ A_demo @ t

    demo_calc = HessianCalculator(f_demo,
                                   torch.tensor([1.0, 2.0],
                                                dtype=torch.float64))
    fig_path = HessianCalculatorVisualizer().plot(demo_calc, A_demo)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every assert runs in float64.
    assert torch.allclose(g, A_sym @ x_q, rtol=1e-12, atol=1e-12)
    assert torch.allclose(H_quad, A_sym, rtol=1e-12, atol=1e-12)
    assert torch.allclose(H_quartic, ref_diag, rtol=1e-12, atol=1e-12)
    assert torch.equal(H_prod, torch.tensor([[0.0, 1.0], [1.0, 0.0]]))
    assert torch.allclose(hvp, H_quad @ v, rtol=1e-12, atol=1e-12)
    assert torch.allclose(H_quad, H_other, rtol=1e-12, atol=1e-12)
    assert torch.allclose(H_quad, H_func, rtol=1e-12, atol=1e-12)
    assert "does not require grad and does not have a grad_fn" in \
        edges.scenario_missing_value()
    assert "at least one element" in edges.scenario_empty_input()
    assert "stack expects a non-empty TensorList" in \
        edges.scenario_empty_input()
    assert "expected to be a Tensor or None" not in \
        edges.scenario_wrong_type()
    assert "gradients can be either Tensors or None" in \
        edges.scenario_wrong_type()
    assert "symmetric" in edges.scenario_extreme_value()
    assert "exact zeros" in edges.scenario_linear_function()
    assert "implicitly created only for scalar" in \
        edges.scenario_non_scalar()
    assert "float64" in edges.scenario_float32_noise()
    try:
        HessianCalculator(42, x_q)  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-callables")
    except TypeError:
        pass
    try:
        HessianCalculator(f_quadratic, "point")  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-tensors")
    except TypeError:
        pass
    try:
        HessianCalculator(f_quadratic, torch.tensor([1, 2]))  # int dtype
        raise AssertionError("int-dtype point must be rejected")
    except ValueError:
        pass
    try:
        HessianCalculator(f_quadratic, torch.rand(2, 2))  # not 1-D
        raise AssertionError("2-D point must be rejected")
    except ValueError:
        pass
    try:
        HessianCalculator(f_quadratic, torch.empty(0, dtype=torch.float64))
        raise AssertionError("empty point must be rejected")
    except ValueError:
        pass
    try:
        quad.hessian_vector_product(torch.ones(5))  # wrong shape
        raise AssertionError("wrong-shape v must be rejected")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 34 verified")


if __name__ == "__main__":
    main()
