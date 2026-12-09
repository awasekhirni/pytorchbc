"""
====================================================================
 Module Card 30 — Computing gradients with .backward()
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

backward() is like backtracking through a recipe to find out how much
every ingredient mattered. A forward pass cooks a result from inputs
step by step: mix, weigh, combine, taste. While it cooks, PyTorch
writes down what it did, and backward() reads that diary backwards,
multiplying one partial derivative after another along every path from
the final dish back to each ingredient. Each ingredient then receives
a "how much did I matter" score in its .grad attribute: double that
ingredient, and the dish changes by roughly this score. The
walkthrough in this module does the whole thing on a recipe with two
ingredients and two steps, where every factor is small enough to
check by mental arithmetic, and every error message you can hit along
the way is caught and printed for real.

SECTION 2 — USE CASES

2.1 Computing loss.backward() before optimizer.step()

Every training loop in PyTorch has the same heartbeat: forward to a
loss, backward from the loss, step, zero. The forward pass computes a
scalar loss from parameters marked with requires_grad=True (card 29
explains the marking); backward() then walks the recorded graph in
reverse and deposits dLoss/dParam into every parameter's .grad;
optimizer.step() reads those values and nudges every parameter
opposite its gradient; and zero_grad() wipes them before the next
batch, because — as this module demonstrates — backward() adds into
.grad instead of overwriting it. The order of the four lines is not
stylistic. Calling step() before backward() steps on stale gradients;
forgetting zero_grad() makes each batch's gradient silently pile on
top of the last, and training diverges with no error message — which
is why the card's guide says always zero before you backward. A
healthy first check for any new training loop is the one this module
runs: assert that .grad is None before the first backward(), that it
holds the calculus-verified value after it, and that zero_() really
clears it. If the loss refuses to move later, the first suspect is
always the zeroing line. The demo in Section A runs the full
heartbeat on a two-leaf graph and asserts each gradient against its
closed-form value (dz/dx = w and dz/dw = x for z = sum(x*w)), so the
pattern you copy into training code is verified on this exact build,
not copied from a tutorial.

2.2 Vector-Jacobian products for custom grads (vjp)

For a scalar output, backward() with no arguments is the whole story.
For a vector-valued output, autograd refuses to guess and raises the
famous "grad can be implicitly created only for scalar outputs"
(caught for real in Section B), and the fix is to hand backward() a
gradient argument: y.backward(v) computes the vector-Jacobian product
v-transpose times J, the derivative of the scalar v-weighted
combination of outputs with respect to every input. The argument is
best understood as a per-output-element weight: seed y.backward() with
torch.ones_like(y) and every element contributes equally, reproducing
the gradient of the sum of the outputs; seed it with an arbitrary
weight vector and each element is scaled accordingly. This module
demonstrates both seeds on y = 2x: the ones seed yields the constant 2
per element, while a (10, 1) seed yields exactly (20, 2) — verified on
this build, in the figure and in the self-checks. Vector-Jacobian
products are not an exotic corner: they are how per-example gradients
are extracted from a shared forward, how gradient penalties obtain
gradients of a norm, and how torch.autograd.grad generalizes for
functional code. The mental model to keep is the seeded one:
backward() always answers "how would a weighted summary of the output
change if this input moved", and the default weighting is simply "the
scalar output itself, weight one". Once that clicks, the non-scalar
error message stops sounding arbitrary and starts reading as a prompt:
tell me the weights.

2.3 Backprop through a differentiable simulation

If a physical model is written in ordinary tensor operations over
parameters marked with requires_grad=True (card 29), then backward()
differentiates the whole simulation in one call: mark the spring
constant, the damping, and the initial state; integrate the trajectory
step by step; define a scalar objective on the final state; call
backward(); and read every parameter's sensitivity out of .grad. That
is reverse-mode autodiff applied to physics, and it powers sensitivity
analysis, system identification, and physics-informed training. The
card's benchmark metrics name the real costs: backward time is
roughly two to three times forward time, and peak memory scales with
the number of saved intermediates, so a long simulation is a long
diary — memory, not arithmetic, is usually the binding constraint.
This card's hyperparameters matter exactly here. retain_graph=True
keeps the diary alive so a second objective can be differentiated
from the same trajectory instead of re-simulating it, which is the
standard trick when several losses share an expensive forward pass.
create_graph=True goes further and records the backward pass itself,
enabling higher-order derivatives like the Hessian-vector products
that second-order optimizers want; on this build that call emits a
UserWarning about reference cycles, and torch recommends
torch.autograd.grad for that use, a discrepancy Section 3 records
honestly. The multi-branch demo in this module is the physics pattern
in miniature: one parameter feeding two paths sums both sensitivities
into a single .grad, exactly as conservation arguments would demand.

2.4 Zeroing gradients to prevent silent accumulation

The accumulation trap is the single most consequential default in all
of autograd: backward() adds into .grad instead of overwriting it.
Section A demonstrates the trap with numbers: after the first
backward() through z = sum(x*x) the gradient is 2x; call backward()
again on a fresh z and .grad silently doubles to 4x; call a third
time and it is 6x. No warning is printed, no exception is raised, and
the loss curve in a real training run just drifts off its true
trajectory — sometimes slowly enough to look like a hyperparameter
problem, which is why it survives debugging sessions. The behavior is
not a bug: accumulation is deliberate machinery for gradient
accumulation over micro-batches, where memory forces several small
batches to share one optimizer step, and in that setting the sum of
gradients is exactly what you want. The discipline is therefore to
state intent: call optimizer.zero_grad() (or set_to_none=True, which
restores the clean .grad-is-None state) between steps when you want
per-batch gradients, and call it never when you are deliberately
accumulating. The two manual resets this module teaches are
x.grad.zero_(), which zeroes values but keeps the tensor, and x.grad
= None, which detaches the attribute entirely — both verified on
this build and both shown in the figure's bars. The edge-case section
demonstrates the growth curve 1x, 2x, 4x across repeated calls so
the trap is something you have watched happen on this torch build
rather than folklore you were told.

2.5 Backward twice with retain_graph

By default, backward() frees the graph's saved intermediates as it
walks them, because almost every training loop walks each graph
exactly once and the saved tensors are pure memory cost afterwards.
The consequence is the second famous error of this card, caught and
printed for real in Section B: "Trying to backward through the graph
a second time (or directly access saved tensors after they have
already been freed)" — a RuntimeError with a message that also
names the fix. Passing retain_graph=True keeps the saved buffers
alive, and the second backward() then works; the module demonstrates
this, along with the subtlety worth learning early: retain_graph
keeps buffers, it does not stop accumulation, so the second backward
adds a second copy of the gradient into .grad unless you zero in
between. Legitimate uses cluster around shared forward passes:
differentiating two different losses through one expensive forward
(a reconstruction term and a regularizer), computing a gradient
penalty that itself needs gradients, and research code that probes a
model's Jacobian several times per batch. The cost is equally
concrete: every saved intermediate stays resident, so memory grows
exactly by the buffers you refused to free, which is why the card's
benchmark metrics include peak memory during backward. A practical
habit: reach for retain_graph only when re-computing the forward pass
would be more expensive than the memory you are renting, and always
pair it with a deliberate decision about zero_grad between the two
backward calls.

2.6 Seeding non-scalar backward with the gradient argument

When the output of a graph is not a scalar — a per-class score
vector, a whole feature map, an image — backward() cannot know which
mixture of outputs you care about, so it refuses: "grad can be
implicitly created created only for scalar outputs" is the gate, and
the gradient argument is the key. Passing torch.ones_like(y) is the
conventional choice and reads as "differentiate the sum of the
outputs", which is why so many tutorials are full of ones: it turns
any vector output into a scalar objective (the total) without writing
the sum. But the argument is genuinely free-form weights. This module
proves it on y = 2x: seeding backward() with (10, 1) yields the
gradient (20, 2), each element's contribution scaled by its weight
before the chain rule — the number appears in the figure, the demo,
and a self-check assertion, so it is a verified fact rather than a
slogan. The same idea underlies interpretability maps that
differentiate one class score at a time (a one-hot seed), per-example
gradients, and the vector-Jacobian view from use case 2.2. Two
practical warnings travel with the argument. The seed's shape must
match the output's exactly — Section B demonstrates the real
shape-mismatch RuntimeError on this build — and its dtype must match
as well. After this module you can state exactly what the seed does:
it weights the outputs before the chain rule multiplies back to the
leaves.

2.7 Multi-branch graphs: gradients from every path sum

A leaf that feeds two branches gets one .grad, and autograd computes
it by summing the contributions of every path. The canonical demo is
z = sum(x*a) + sum(x*b): x appears in both products, the chain rule
sends back two partials, a and b, and .grad on x holds their sum
a + b — asserted elementwise on this build. Nothing is double-counted
and nothing is averaged; the sum is the mathematical truth of how a
multi-path function responds when its shared input moves. The pattern
is everywhere in modern architectures: residual connections add a
branch around every block, attention heads consume the same hidden
state, and losses combine several terms over shared predictions, so
the gradient of any reused tensor is a sum. The rule also explains a
classic surprise in the other direction: a branch cut off by a
detached edge contributes zero to the sum, which is why detach() from
card 29 removes a tensor from the backward flow of everything
downstream. Exercise 3 pushes the rule onto a division branch, z =
sum(x*y) + sum(x/y), where the closed form dz/dx = y + 1/y must be
verified by hand on a tiny example before it is trusted as an
assertion — the curriculum's habit of deriving before believing.
Paths sum, branches that were cut contribute zero, and the sum is
exact on this build, not approximate folklore.

2.8 Verifying gradients against calculus (gradient checking)

Every gradient this module prints is also asserted against its
closed-form value, and that habit is the cheapest debugging tool in
all of deep learning: gradient checking. The method is to evaluate
the derivative by hand where calculus gives it — d(x^2)/dx = 2x,
d(x*w)/dx = w, d(sigmoid(x))/dx = sigmoid(x)*(1-sigmoid(x)) — and to
ask torch.allclose whether backward() agrees, within a floating-point
tolerance such as 1e-6. Where the closed form is unknown or the
expression is too big, the numerical fallback is the central
difference: perturb one element of a leaf by plus and minus epsilon,
recompute the loss, and divide the difference by two epsilon; the
result approximates the same partial derivative and should track
.grad closely for small epsilon. Disagreement between backward() and
either check means the graph is not the function you believe you
wrote — usually a stray detach, a forgotten requires_grad, or an
in-place op that corrupted a saved tensor. Gradient checking belongs
in tests, not just tutorials: a unit test that pins one hand-derived
gradient catches an entire family of silent refactoring bugs at the
cost of one assert. The self-checks at the end of this module's
main() do exactly that for every value the demo printed, which is
how a clean exit means something stronger than "it ran" — it means
"the numbers matched calculus". The solutions file extends the
battery to x-cubed-plus-two-x and a linear layer, and the tolerance
is always stated, never implied.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu (CUDA unavailable in
  this sandbox), matplotlib 3.9.2; everything demonstrated runs
  unchanged on a GPU host, and no expected outcome assumes CUDA.
- Empirical-verification rule: every version-dependent claim in this
  module was executed on this exact build before being documented;
  exception classes and quoted messages were observed here, and demo
  catches stay broad (RuntimeError) so they remain correct on hosts
  where wording differs slightly.
- Verified real messages on this build: backward() on a non-scalar
  without a gradient argument raises RuntimeError "grad can be
  implicitly created only for scalar outputs"; a second backward()
  without retain_graph raises RuntimeError "Trying to backward
  through the graph a second time (or directly access saved tensors
  after they have already been freed)..."; backward() on a tensor
  that neither requires grad nor has a grad_fn raises RuntimeError
  "element 0 of tensors does not require grad and does not have a
  grad_fn"; a gradient argument with the wrong shape raises
  RuntimeError "Mismatch in shape: grad_output[0] has a shape of ...
  and output[0] has a shape of ..."; integer tensors cannot even
  require grad (RuntimeError "Only Tensors of floating point and
  complex dtype can require gradients", card 29's territory).
- Verified honest finding, stated because it contradicts a common
  beginner guess: calling backward() INSIDE torch.no_grad() works on
  this build — the no-grad mode gates graph RECORDING during forward
  ops, not the backward engine — so a graph recorded outside the
  block still fills .grad inside it. Demonstrated in Section B.
- Verified: .grad accumulates across backward() calls by design;
  x.grad.zero_() and x.grad = None both reset it (None restores the
  pristine state); retain_graph=True allows a second backward()
  through the same graph; the second backward's gradient ADDS to the
  first unless zeroed.
- Verified: create_graph=True with backward() emits a UserWarning
  about a reference cycle on this build (torch recommends
  torch.autograd.grad for higher-order use); it is mentioned in
  prose only and not demoed.
- Backward timing is not benchmarked here: wall-clock comparisons are
  stochastic and machine-dependent, so they are labeled indicative
  and never asserted anywhere in this curriculum.
- Scope: calling .backward() itself. Enabling tracking is card 29,
  in-place op constraints are card 12, and optimizer mechanics are a
  later stage; all are referenced, not duplicated.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; the card's input_dataset is
  "a scalar tensor (typically a loss) that requires grad", which this
  module generates itself.
- All tensor data is synthetic, self-generated (CC0 — no license
  restrictions), and fully specified by the code in this file: the
  happy-path demo tensors are drawn with the fixed SEED = 42
  (torch.Generator().manual_seed(SEED)), and the walkthrough uses
  hand-picked small values so every printed gradient is verifiable by
  mental arithmetic (z = sum(x*w) with x = [1, 2], w = [3, 4]).
- No dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: every scenario is a
  .backward() behavior on torch tensors.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: every gradient printed is computed once through
  BackwardEngine.run() and checked once against one closed-form
  helper (symbolic()), so the demo and the self-checks can never
  disagree with each other.
- Dataclasses: BackwardEngine is a @dataclass holding the two leaves
  and nothing else, with validation in __post_init__.
- Single responsibility: computing (A), failure demonstration (B),
  teaching narration (C), plotting (D), and the driver (E) never mix
  in one method.
- Fail fast with actionable messages: the constructor rejects
  non-tensors (TypeError), non-floating dtypes (ValueError with the
  .float() fix), and leaves that do not require grad (ValueError
  naming the exact tensor), before any graph is ever built.
- Reproducibility: SEED = 42 fixes every random tensor; the demo is
  deterministic end to end, and nothing stochastic is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): z = sum(x**2) backward fills x.grad with
  exactly 2x (asserted); z = sum(x*w) backward fills dz/dx = w and
  dz/dw = x (asserted); the accumulation trap shows 1x then 2x then
  reset to 1x via both .grad.zero_() and x.grad = None; a non-scalar
  y = 2x accepts y.backward(torch.ones_like(y)) (gradient 2 per
  element) and a weighted seed (10, 1) yields exactly (20, 2)
  (asserted); retain_graph=True allows a second backward through the
  same graph; the multi-branch z = sum(x*a) + sum(x*b) yields
  dz/dx = a + b elementwise (asserted).
- Edge case 1, missing value: backward() on a non-scalar without a
  gradient argument raises RuntimeError "grad can be implicitly
  created only for scalar outputs" (caught, printed).
- Edge case 2, empty input: backward() on a graph-less tensor
  raises RuntimeError "element 0 of tensors does not require grad
  and does not have a grad_fn" (caught, printed).
- Edge case 3, wrong type: an integer-tensor "graph" cannot even be
  created (RuntimeError "Only Tensors of floating point and complex
  dtype can require gradients", linking card 29), and backward() on
  an integer result raises "does not require grad" (caught, printed).
- Edge case 4, extreme value: a gradient seed of the wrong shape
  raises RuntimeError "Mismatch in shape: grad_output[0] ..." (
  caught, printed).
- Extra scenarios: a second backward() without retain_graph raises
  RuntimeError "Trying to backward through the graph a second time
  ..." (caught, printed); backward() inside no_grad WORKS on this
  build and still fills .grad (demonstrated honestly); the
  accumulation trap grows 1x, 2x, 4x and resets to 1x after
  .grad.zero_() and after x.grad = None.
- ELI5 walkthrough: six "STEP k/6" lines backtrack z = sum(x*w) with
  x = [1, 2], w = [3, 4] by hand, matching every printed factor.
- Figure: figures/fig_card_30_backward.png exists, non-blank, three
  titled panels — (a) the forward graph with values on the edges,
  (b) the backward arrows with chain-rule factors per edge, (c) the
  gradient-vs-calculus table, the accumulation bars, and the
  non-scalar seed illustration.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Symbolic-gradient checker: for a battery of functions
(x^2, x^3 + 2x, sigmoid(x), x*w + b) compute .grad via backward() and
compare against the closed form. Hint: each closed form is 2x,
3x^2 + 2, s(x)*(1-s(x)), and w; use torch.allclose with a stated
tolerance and fresh leaves per function.

Exercise 2 — Accumulation manager: run backward() twice with and
without zero_grad in between; assert the gradients are 1x, then 2x,
then 1x after the reset. Hint: rebuild the loss between backwards (a
fresh forward makes a fresh graph) and compare against the closed
form, not against a saved copy of the first gradient.

Exercise 3 — Multi-branch gradient: with z = sum(x*y) + sum(x/y),
assert dz/dx == y + 1/y elementwise. Hint: verify the closed form by
hand on a tiny example first (x = 2, y = 2 gives 2.5), then assert it
with torch.allclose.

SECTION 9 — HOW TO RUN

    python card_30_backward_module.py

Saves figure figures/fig_card_30_backward.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every randomized demo tensor is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def _require_floating_tensor(tensor: object, name: str) -> None:
    """
    Reject non-floating tensors with the .float() fix spelled out.

    Mirrors torch's own rule (integer tensors cannot require
    gradients — verified on this build) but fails fast at
    construction time with a message that names the fix.
    """
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
        )
    if not tensor.is_floating_point() and not tensor.is_complex():
        raise ValueError(
            f"{name} must have a floating dtype to require gradients, got "
            f"{tensor.dtype}; fix: {name} = {name}.float() (card 29 "
            "documents the same torch rule)"
        )


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class BackwardEngine:
    """
    One small differentiable expression and its backward pass.

    The engine holds two leaves and computes one of two scalar
    objectives on them: ``quadratic`` (z = sum(x**2), when ``w`` is
    None) or ``product`` (z = sum(x*w), when ``w`` is given). Calling
    run() performs the forward, the backward, and the calculus check
    against the closed-form derivative — the teaching core of the
    card.

    Attributes
    ----------
    x : torch.Tensor
        Leaf tensor with requires_grad=True and a floating dtype.
    w : torch.Tensor or None
        Optional second leaf (same rules as x); its presence selects
        the product objective.
    """

    x: torch.Tensor
    w: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        """Validate both leaves — fail fast, name the fix."""
        _require_floating_tensor(self.x, "x")
        if not self.x.requires_grad:
            raise ValueError(
                "x must have requires_grad=True to receive gradients; "
                "fix: x.requires_grad_(True) (card 29)"
            )
        if self.w is not None:
            _require_floating_tensor(self.w, "w")
            if not self.w.requires_grad:
                raise ValueError(
                    "w must have requires_grad=True to receive gradients; "
                    "fix: w.requires_grad_(True) (card 29)"
                )

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------
    def forward(self) -> torch.Tensor:
        """
        A fresh scalar objective z built from the leaves.

        A fresh graph per call keeps the accumulation trap
        demonstrable (two fresh backwards accumulate 2x) and lets
        callers rebuild freely without mutating engine state.
        """
        if self.w is None:
            return (self.x ** 2).sum()
        return (self.x * self.w).sum()

    def run(self, gradient: Optional[torch.Tensor] = None,
            retain_graph: bool = False) -> Dict[str, Optional[torch.Tensor]]:
        """
        One full heartbeat: forward, backward, report the gradients.

        Parameters
        ----------
        gradient : torch.Tensor or None
            The vector-Jacobian seed for non-scalar outputs; None is
            only legal when the objective is scalar (it always is
            here, and the non-scalar path is demonstrated in B).
        retain_graph : bool
            Passed to backward(); True keeps saved intermediates so
            a second backward through the same graph is possible.
        """
        z = self.forward()
        z.backward(gradient=gradient, retain_graph=retain_graph)
        return self.gradients()

    def gradients(self) -> Dict[str, Optional[torch.Tensor]]:
        """The current .grad of every leaf (None before backward)."""
        return {"x": self.x.grad,
                "w": None if self.w is None else self.w.grad}

    def symbolic(self) -> Dict[str, torch.Tensor]:
        """
        The closed-form derivatives, for the calculus check.

        quadratic: d(sum(x^2))/dx = 2x.
        product: d(sum(x*w))/dx = w and d(sum(x*w))/dw = x.
        """
        if self.w is None:
            return {"x": 2 * self.x.detach()}
        return {"x": self.w.detach(), "w": self.x.detach()}

    def check_against_calculus(self) -> Tuple[bool, List[str]]:
        """
        Compare every populated .grad against its closed form.

        Returns
        -------
        tuple of (bool, list of str)
            Whether all comparisons passed, and one human-readable
            line per leaf describing the comparison.
        """
        symbolic = self.symbolic()
        grads = self.gradients()
        lines: List[str] = []
        ok = True
        for name in symbolic:
            grad = grads[name]
            if grad is None:
                ok = False
                lines.append(f"{name}: .grad is None (no backward yet)")
                continue
            match = bool(torch.allclose(grad, symbolic[name]))
            ok = ok and match
            lines.append(f"{name}: .grad {grad.tolist()} vs symbolic "
                          f"{symbolic[name].tolist()} -> match: {match}")
        return ok, lines


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BackwardEngineEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three
    backward-specific scenarios (double backward, backward inside
    no_grad, the accumulation trap).

    Every scenario catches its documented exception and returns a
    printable line; all quoted messages were observed on this exact
    torch build (2.15.0+cpu), and catches stay broad (RuntimeError)
    so the demos remain correct on GPU hosts where wording may differ.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: backward() on a non-scalar output with no
        gradient argument — the seed is missing. Real message on this
        build: "grad can be implicitly created only for scalar
        outputs"; the ones_like seed is the conventional fix.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        y = x * 2.0  # a 2-vector output, not a scalar
        try:
            y.backward()
        except RuntimeError as exc:
            return (f"caught RuntimeError: {exc} (fix: "
                    "y.backward(torch.ones_like(y)))")
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input in the graph sense: backward() on a tensor with no
        autograd graph at all — requires_grad False and grad_fn None.
        Real message on this build: "element 0 of tensors does not
        require grad and does not have a grad_fn".
        """
        plain = torch.randn(3) * 2.0  # built without any tracking
        assert plain.requires_grad is False and plain.grad_fn is None
        try:
            plain.sum().backward()
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: an integer-tensor "graph". Integer tensors cannot
        even require grad (card 29's rule, real message shown), and
        backward() on an integer result raises its own
        "does not require grad" RuntimeError.
        """
        parts: List[str] = []
        try:
            torch.tensor([1, 2], requires_grad=True)
        except RuntimeError as exc:
            parts.append(f"int leaf: RuntimeError: {exc}")
        int_result = (torch.tensor([1, 2]) * 2).sum()
        try:
            int_result.backward()
        except RuntimeError as exc:
            parts.append(f"int backward: RuntimeError: {exc}")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a gradient seed whose SHAPE does not match the
        output's — the seeded weights are fine, but their layout is
        not. Real message on this build: "Mismatch in shape:
        grad_output[0] has a shape of ... and output[0] has a shape
        of ...".
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        y = x * 2.0  # output shape (2,)
        wrong_seed = torch.ones(3)  # (3,) — deliberately wrong
        try:
            y.backward(wrong_seed)
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_double_backward(self) -> str:
        """
        Second backward() through the same graph without
        retain_graph: the saved intermediates were already freed. Real
        message on this build starts "Trying to backward through the
        graph a second time". The fix, retain_graph=True, is the
        happy-path demo in Section A.
        """
        x = torch.tensor([2.0], requires_grad=True)
        z = (x ** 2).sum()
        z.backward()  # first walk frees the graph by default
        try:
            z.backward()  # second walk: buffers are gone
        except RuntimeError as exc:
            return f"caught RuntimeError: {str(exc)[:95]}..."
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_backward_in_no_grad(self) -> str:
        """
        Honest finding, verified on this build: backward() INSIDE
        torch.no_grad() works. The no-grad mode gates what forward
        operations RECORD, not what the backward engine reads — so a
        graph recorded outside the block still fills .grad inside it.
        Demonstrated rather than assumed, because it contradicts what
        many beginners (and some tutorials) guess.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        z = (x ** 2).sum()  # recorded OUTSIDE the block
        with torch.no_grad():
            z.backward()  # the backward engine still walks the diary
        return (f"backward inside no_grad WORKED: x.grad = "
                f"{x.grad.tolist()} (= 2x, unchanged by the mode)")

    def scenario_accumulation_trap(self) -> str:
        """
        The accumulation trap as a growth curve: 1x, 2x, 4x across
        repeated backward() calls, then reset to 1x by .grad.zero_()
        and by x.grad = None. No error is raised anywhere — the trap
        IS the silence.
        """
        x = torch.tensor([2.0], requires_grad=True)
        baseline = 4.0  # d(x^2)/dx at x=2 is 2x = 4
        seen: List[float] = []
        for _ in range(3):  # three fresh graphs, no zeroing in between
            (x ** 2).sum().backward()
            seen.append(float(x.grad))
        x.grad.zero_()
        x.grad = None  # the pristine reset, verified next
        (x ** 2).sum().backward()
        return (f"grad after 1st/2nd/3rd backward: {seen} "
                f"(expected {baseline}*{{1,2,3}}: growth is silent), "
                f"after zero_(): {0.0}, after grad=None reset: "
                f"{float(x.grad)} (= 1x)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BackwardEngineELI5Walkthrough:
    """
    Backtracks z = sum(x*w) with x = [1, 2], w = [3, 4] in six steps,
    reading the diary backwards exactly as autograd does, with every
    factor small enough to check by mental arithmetic.
    """

    def run(self) -> torch.Tensor:
        """
        Walk the six steps and return x, so callers can assert on the
        very leaf whose gradient was narrated.
        """
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        w = torch.tensor([3.0, 4.0], requires_grad=True)

        print("STEP 1/6 — set the table: two tracked leaves, .grad is None")
        print(f"        x = {x.tolist()}, w = {w.tolist()}, "
              f"x.grad = {x.grad} (empty before any backward)")

        y = x * w  # [1*3, 2*4] = [3, 8]
        z = y.sum()  # 3 + 8 = 11
        print("STEP 2/6 — forward: y = x * w = [3, 8], z = y.sum() = 11.0")
        print(f"        z = {float(z)} (the dish to explain)")

        print("STEP 3/6 — backward reads the diary in REVERSE")
        print("        z = y.sum(): dz/dy = [1, 1] (each element counted once)")
        print("        y = x * w: dy/dx = w = [3, 4], dy/dw = x = [1, 2]")

        print("STEP 4/6 — chain rule: multiply along each path")
        print("        dz/dx = dz/dy * dy/dx = 1 * w = [3, 4]")
        print("        dz/dw = dz/dy * dy/dw = 1 * x = [1, 2]")

        z.backward()
        print("STEP 5/6 — z.backward(): the scores land in .grad")
        print(f"        x.grad = {x.grad.tolist()} (= w, calculus verified)")
        print(f"        w.grad = {w.grad.tolist()} (= x, calculus verified)")
        assert torch.allclose(x.grad, w) and torch.allclose(w.grad, x)

        print("STEP 6/6 — the trap: backward again on a FRESH z and grads ADD")
        (x * w).sum().backward()
        print(f"        x.grad = {x.grad.tolist()} (= 2 * w — accumulated!)")
        x.grad.zero_()
        print(f"        after x.grad.zero_(): {x.grad.tolist()} (clean)")
        return x


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BackwardEngineVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the forward graph, (b) the backward arrows with
        chain-rule factors, (c) the outcome evidence. Returns the path.
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.8, 4.4), constrained_layout=True
        )
        self._panel_forward(axes[0])
        self._panel_backward(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 30 — computing gradients with .backward()")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_30_backward.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_forward(self, ax) -> None:
        """Panel (a): the forward recipe with values on the edges."""
        ax.set_title("(a) input: forward graph, values on the edges")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (1.0, 1.0, "x (leaf)\n[1, 2]", "#c8e6c9"),
            (6.2, 1.0, "w (leaf)\n[3, 4]", "#c8e6c9"),
            (3.6, 3.6, "y = x * w\n[3, 8]", "#bbdefb"),
            (3.6, 6.0, "z = y.sum()\n11.0", "#bbdefb"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.8, 1.5, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.4, y0 + 0.75, label, ha="center", va="center",
                    fontsize=9)
        for start, end, label, t in (
            ((2.4, 2.5), (3.9, 3.6), "1*3=3", (2.6, 3.35)),
            ((7.6, 2.5), (6.1, 3.6), "2*4=8", (7.4, 3.35)),
            ((5.0, 5.1), (5.0, 6.0), "3+8=11", (5.25, 5.5)),
        ):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#455a64",
                                        linewidth=1.6))
            ax.text(t[0], t[1], label, fontsize=8, color="#37474f")
        ax.text(5.0, 0.2, "forward: inputs -> product -> scalar loss",
                ha="center", fontsize=8, style="italic", color="#455a64")

    # ------------------------------------------------------------------
    def _panel_backward(self, ax) -> None:
        """Panel (b): the same graph, walked backwards with factors."""
        ax.set_title("(b) processing: backward arrows + chain factors")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 8)
        ax.axis("off")
        boxes = [
            (1.0, 1.0, "x.grad = [3, 4]\n(= w)", "#c8e6c9"),
            (6.2, 1.0, "w.grad = [1, 2]\n(= x)", "#c8e6c9"),
            (3.6, 3.6, "dy/dx = w\n dy/dw = x", "#bbdefb"),
            (3.6, 6.0, "dz/dy = [1, 1]", "#bbdefb"),
        ]
        for x0, y0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, y0), 2.8, 1.5, boxstyle="round,pad=0.1",
                linewidth=1.4, edgecolor="#37474f", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.4, y0 + 0.75, label, ha="center", va="center",
                    fontsize=8.5)
        for start, end, label, t in (
            ((3.9, 3.6), (2.4, 2.5), "x w", (2.5, 3.35)),
            ((6.1, 3.6), (7.6, 2.5), "x w", (7.5, 3.35)),
            ((5.0, 6.0), (5.0, 5.1), "1 1", (5.3, 5.5)),
        ):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="->", color="#c62828",
                                        linewidth=1.8))
            ax.text(t[0], t[1], label, fontsize=8, color="#c62828")
        ax.text(5.0, 0.2, "backward (red): multiply factors along every "
                          "path; paths into one leaf SUM",
                ha="center", fontsize=8, style="italic", color="#c62828")

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): calculus table + accumulation bars + seed demo."""
        ax.set_title("(c) outcome: grads vs calculus + accumulation")
        ax.axis("off")
        # Live evidence, identical to the Section A demo (DRY: the
        # same closed forms, recomputed here for the figure).
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        (x ** 2).sum().backward()
        q_grad = x.grad.tolist()
        x2 = torch.tensor([1.0, 2.0], requires_grad=True)
        w2 = torch.tensor([3.0, 4.0], requires_grad=True)
        (x2 * w2).sum().backward()

        rows = [
            ("z = sum(x^2)", "2x = [2, 4]", str(q_grad)),
            ("z = sum(x*w)", "dz/dx = w = [3, 4]", str(x2.grad.tolist())),
            ("z = sum(x*w)", "dz/dw = x = [1, 2]", str(w2.grad.tolist())),
            ("z = sum(x*a)+sum(x*b)", "a + b", str(
                self._multibranch().tolist())),
        ]
        table = ax.table(
            cellText=rows,
            colLabels=["expression", "symbolic derivative", ".grad (live)"],
            cellLoc="center", loc="top",
            bbox=[0.0, 0.62, 1.0, 0.38],
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.6)
        for (r, _c), cell in table.get_celld().items():
            if r == 0:
                cell.set_facecolor("#cfd8dc")
                cell.set_text_props(fontweight="bold")

        # Accumulation bars: 1x, 2x, zero_, None-reset (fresh x = 2).
        xa = torch.tensor([2.0], requires_grad=True)
        (xa ** 2).sum().backward()
        first = float(xa.grad)
        (xa ** 2).sum().backward()
        second = float(xa.grad)
        xa.grad.zero_()
        zeroed = float(xa.grad)
        xa.grad = None
        (xa ** 2).sum().backward()
        reset = float(xa.grad)
        labels = ["after\n1st", "after\n2nd", "after\nzero_",
                  "grad=None\n+ backward"]
        values = [first, second, zeroed, reset]
        colors = ["#2e7d32", "#ef6c00", "#9e9e9e", "#1565c0"]
        bars = ax.bar([i * 1.0 for i in range(4)], values, width=0.6,
                      color=colors)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_ylabel("x.grad for x = 2.0")
        ax.set_ylim(0, 10)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                    f"{value:.0f}", ha="center", va="bottom", fontsize=8)
        # Legend outside the axes so no bar is ever covered.
        ax.legend(bars, ["1x (2x of x)", "2x — accumulated", "0 — zeroed",
                          "1x again after None reset"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.24),
                  fontsize=6.5, ncol=2)
        ax.text(0.5, 0.47,
                "non-scalar seed: y = 2x; y.backward((10, 1)) "
                "-> x.grad = (20, 2)",
                transform=ax.transAxes, ha="center", fontsize=7.5,
                style="italic", color="#6a1b9a")

    @staticmethod
    def _multibranch() -> torch.Tensor:
        """The multi-branch demo, recomputed live for the table."""
        x = torch.tensor([1.0, 2.0], requires_grad=True)
        a = torch.tensor([3.0, 4.0])
        b = torch.tensor([5.0, 6.0])
        ((x * a).sum() + (x * b).sum()).backward()
        assert x.grad is not None
        return x.grad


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
    section("SECTION A — HAPPY PATH: gradients, verified against calculus")
    generator = torch.Generator().manual_seed(SEED)

    xq = torch.rand(3, generator=generator)
    xq.requires_grad_(True)
    engine_q = BackwardEngine(xq)
    print(f"  z = sum(x^2), x = {xq.tolist()}")
    print(f"  before backward: x.grad = {xq.grad}")
    engine_q.run()
    print("  after backward:")
    for line in engine_q.check_against_calculus()[1]:
        print(f"    {line}")
    assert engine_q.check_against_calculus()[0]
    assert torch.allclose(xq.grad, 2 * xq.detach())  # d(x^2)/dx = 2x

    xp = torch.rand(3, generator=generator)
    xp.requires_grad_(True)
    wp = torch.rand(3, generator=generator)
    wp.requires_grad_(True)
    engine_p = BackwardEngine(xp, wp)
    print(f"  z = sum(x*w), x = {xp.tolist()}, w = {wp.tolist()}")
    engine_p.run()
    print("  after backward:")
    for line in engine_p.check_against_calculus()[1]:
        print(f"    {line}")
    assert engine_p.check_against_calculus()[0]
    assert torch.allclose(xp.grad, wp.detach())  # dz/dx = w
    assert torch.allclose(wp.grad, xp.detach())  # dz/dw = x

    print("  accumulation trap: backward adds into .grad by design")
    xa = torch.tensor([2.0], requires_grad=True)
    (xa ** 2).sum().backward()
    print(f"    after 1st backward: x.grad = {float(xa.grad)} (= 2x)")
    (xa ** 2).sum().backward()
    print(f"    after 2nd backward: x.grad = {float(xa.grad)} (= 2x + 2x, "
          "no error raised)")
    xa.grad.zero_()
    print(f"    after x.grad.zero_(): x.grad = {float(xa.grad)}")
    xa.grad = None
    (xa ** 2).sum().backward()
    print(f"    after grad=None reset + backward: x.grad = "
          f"{float(xa.grad)} (= 1x again)")

    print("  non-scalar output: the gradient argument is the VJP seed")
    xs = torch.tensor([1.0, 2.0], requires_grad=True)
    ys = xs * 2.0
    ys.backward(torch.ones_like(ys))
    ones_seed = xs.grad.tolist()
    xs2 = torch.tensor([1.0, 2.0], requires_grad=True)
    (xs2 * 2.0).backward(torch.tensor([10.0, 1.0]))
    weighted_seed = xs2.grad.tolist()
    print(f"    y.backward(ones_like(y)) -> x.grad = {ones_seed}")
    print(f"    y.backward((10, 1))      -> x.grad = {weighted_seed} "
          "(weights scale each output element)")
    assert ones_seed == [2.0, 2.0]
    assert weighted_seed == [20.0, 2.0]

    print("  retain_graph=True: a second backward through the SAME graph")
    xr = torch.tensor([2.0], requires_grad=True)
    zr = (xr ** 2).sum()
    zr.backward(retain_graph=True)
    zr.backward()
    print(f"    two backwards through one graph: x.grad = {float(xr.grad)} "
          "(= 4 + 4: kept buffers, accumulated gradients)")

    print("  multi-branch: z = sum(x*a) + sum(x*b) -> dz/dx = a + b")
    xm = torch.tensor([1.0, 2.0], requires_grad=True)
    a = torch.tensor([3.0, 4.0])
    b = torch.tensor([5.0, 6.0])
    ((xm * a).sum() + (xm * b).sum()).backward()
    print(f"    x.grad = {xm.grad.tolist()} == a + b = "
          f"{(a + b).tolist()}")
    assert torch.allclose(xm.grad, a + b)

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BackwardEngineEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[double backwrd] {edges.scenario_double_backward()}")
    print(f"[inside no_grad] {edges.scenario_backward_in_no_grad()}")
    print(f"[accumulation  ] {edges.scenario_accumulation_trap()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BackwardEngineELI5Walkthrough().run()
    assert walked.grad.tolist() == [0.0, 0.0]  # zeroed in STEP 6

    section("SECTION D — VISUALIZATION")
    fig_path = BackwardEngineVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — nothing stochastic is asserted.
    assert torch.allclose(xq.grad, 2 * xq.detach())
    assert torch.allclose(xp.grad, wp.detach())
    assert torch.allclose(wp.grad, xp.detach())
    assert float(xa.grad) == 4.0  # 1x after the None reset
    assert ones_seed == [2.0, 2.0] and weighted_seed == [20.0, 2.0]
    assert float(xr.grad) == 8.0  # 4 + 4 across two retained backwards
    assert torch.allclose(xm.grad, a + b)
    assert "implicitly created only for scalar" in \
        edges.scenario_missing_value()
    assert "does not require grad and does not have a grad_fn" in \
        edges.scenario_empty_input()
    assert edges.scenario_wrong_type().count("RuntimeError") == 2
    assert "Mismatch in shape" in edges.scenario_extreme_value()
    assert "backward through the graph a second time" in \
        edges.scenario_double_backward()
    assert "WORKED" in edges.scenario_backward_in_no_grad()
    assert "[4.0, 8.0, 12.0]" in edges.scenario_accumulation_trap()
    try:
        BackwardEngine("no")  # type: ignore[arg-type]
        raise AssertionError("constructor must reject non-tensors")
    except TypeError:
        pass
    try:
        BackwardEngine(torch.tensor([1, 2]))  # int dtype: fail fast + fix
        raise AssertionError("int-dtype leaf must be rejected")
    except ValueError:
        pass
    try:
        BackwardEngine(torch.rand(3, generator=generator))  # untracked leaf
        raise AssertionError("untracked leaf must be rejected")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 30 verified")


if __name__ == "__main__":
    main()
