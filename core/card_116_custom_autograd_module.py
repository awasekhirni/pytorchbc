"""
====================================================================
 Module Card 116 — Writing custom autograd.Function (forward &
 backward)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Writing a custom autograd.Function is like owning a vending machine
instead of buying snacks from a shop. The forward pass is the
dispense lever: you program it to hand out exactly the result you
want, y from x. The backward pass is the refund slot: when the shop
upstream asks for its money back, your machine must compute exactly
how many coins to return to x, given how many arrived at y (that
incoming amount is grad_output). ctx.save_for_backward is the
machine's memory of what it will need at refund time, and apply()
is the only legal door into the machine — squeeze in through raw
forward() and the cash register (autograd) never sees you, a fact
this module demonstrates for real. This module builds one tiny
machine from scratch, watches real coins flow both ways, and
checks every refund against calculus.

SECTION 2 — USE CASES

2.1 Custom CUDA / Triton ops with autograd

The card's first scenario is the production reason this API
exists. Hand-written Triton or CUDA kernels fuse attention,
normalization, or dropout arithmetic into one pass, and a kernel
is invisible to autograd: it is just a function that eats
tensors and returns tensors, with no graph node behind it.
torch.autograd.Function is the official adapter. You subclass it,
write a static forward(ctx, x, ...) that calls the kernel, store
whatever the refund will need with ctx.save_for_backward, and
write a static backward(ctx, grad_output) that translates the
upstream gradient into an input gradient, returning one gradient
per forward argument that needs one. From then the kernel
composes with a training loop exactly like a built-in op:
parameters marked requires_grad=True (card 29) receive their
gradients, loss.backward() (card 30) routes through your refund
slot, and optimizers step as usual. The card's metadata names the
production extras this module only narrates: ctx.mark_dirty when a
kernel modifies its input in place, and ctx.needs_input_grad to
skip gradient work for arguments nobody differentiates against.
The verification habit matters most in this scenario: custom kernels
are exactly where incorrect backwards hide, so every custom
Function is checked against the analytic derivative and against
torch's own path through the same math, the two checks this module
automates. A FlashAttention kernel (card 102) or a fused dropout
block wrapped this way behaves like a first-class citizen — the
graph machinery of card 30 never needs to know a kernel is behind
the curtain.

2.2 Surrogate gradients for non-differentiable ops

The card's second scenario covers every interesting model with a
step inside it. Spiking neural networks fire or stay silent — a
step function whose true derivative is zero almost everywhere and
infinite at the threshold. Quantized networks round weights to a
grid, argmax picks one index, sampling (card 109) picks one token,
and the true derivative of each is zero almost everywhere, which
kills gradient descent. The custom-Function fix is the surrogate
gradient: keep the exact non-differentiable forward (the spike,
the rounding, the argmax) and replace the refund with a stand-in —
most famously the straight-through estimator, whose backward
simply passes grad_output through unchanged, pretending the step
was the identity. The machine dispenses integer snacks but refunds
real coins. The pattern is one short class: forward does the honest
op, ctx.save_for_backward stores what the refund needs (sometimes
nothing, and then backward ignores its storage entirely and just
returns grad_output), and the upstream loss trains through the
fiction. This module's worked example is differentiable, but the
machinery it teaches is identical: backward receives grad_output,
multiplies it by a chosen rule, and returns it. The honest caveat
belongs in every surrogate's docstring: the gradient is a designed
approximation, not calculus, so convergence is empirical and the
check is whether training works, not whether the derivative is
right — the opposite standard of the differentiable examples in
this module, where the refund must match the analytic formula
exactly (asserted in the self-checks).

2.3 Numerically stable custom math

The card's third scenario is the rescue op: math that is correct in
exact arithmetic and catastrophic in float32. The stable classics —
log-sum-exp, safe softmax, the log-domain losses — exist because
the naive form overflows, underflows, or cancels. A custom
autograd.Function lets the forward take the stable route while
the backward returns the exact derivative of the MATHEMATICAL
function, not of the floating-point contortions used to evaluate
it. This module's teaching example, y = c * sqrt(x), demonstrates
the honest numerics at both ends of the domain, verified on this
build rather than assumed: at x = 0 the forward is 0 and the
gradient c / (2 * sqrt(x)) is inf (torch's own sqrt backward
returns inf there too — both paths are shown), and for x < 0 the
forward is NaN, the square root of a negative number, with no
exception raised. A production stable op would clamp the
denominator or branch the backward, and the same discipline that
built the stable-loss habits of cards 59 and 60 applies here:
verify the guarded value, document the guard, and assert the
gradient where it is finite. The extreme-value scenario adds
the far end: at x = 1e12 the refund is about 1e-6, at x = 1e-12
it is about 1e6 — both finite, both asserted. Numerical stability is
never a style opinion; it is a set of measured behaviors, and this
module measures every one of them on this exact torch build.

2.4 Wrapping scientific and legacy library calls

The card's purpose statement names the whole category: ops "not
natively supported by autograd". A large fraction of real custom
Functions are not kernels at all but wrappers around a numerical
library — a scipy initial-value-problem solver, an FFTW plan, a
C++ physics engine, a proprietary pricing routine — that receive
arrays and return arrays with no notion of a computation graph.
The wrapper pattern is fixed: detach tensors into plain memory on
the way in (card 10), run the library call inside torch.no_grad()
(card 31) so no accidental tensor arithmetic builds a junk graph,
rebuild tensors on the way out, and hand-write the backward from
the library's documented derivative or Jacobian transpose, or a
finite-difference approximation when that is all the vendor
provides. The saved-tensor rule becomes a design constraint:
whatever the refund needs (input shapes, pivot
tables, LU factors, cached splines) must be stashed on the ctx at
dispense time, because backward receives nothing else. The
grad_output mechanism makes it compose:
upstream gradients arrive already weighted by everything downstream,
and the wrapper only multiplies by its local Jacobian, so a legacy
solver can sit mid-graph without
ever learning what the loss was. The module's flight recorder makes
that incoming weight visible — the aha moment of this card — and
the arity rule (one returned gradient per forward input that needs
one) is what keeps such wrappers honest when their forward takes
five arguments and only two are tensors.

2.5 Debugging and teaching autograd mechanics

A custom Function is also the best dissecting table for autograd
itself, the use case this module embodies. Because forward and
backward are YOUR functions, you can instrument them: this module's
ScaledSqrt keeps a class-level flight recorder that stores, on
every backward call, the exact grad_output it received, the saved
tensor as it arrived, and ctx.needs_input_grad — three facts that
built-in ops never show you. Playing the worked chain L = sum(2*y)
and watching the recorder print grad_output = [2, 2, 2, 2] turns
the abstract phrase "the gradient of the loss with respect to y"
into a number a beginner can see, multiply, and verify against
card 30's .grad bookkeeping. The same recorder settles arguments:
whether backward receives the upstream total or a per-sample
piece, whether a Python-float argument occupies a slot in the
returned tuple (it does — return None for it), and whether a
detached input is still tracked (the recorder's needs_input_grad
says (False, False) before backward is even called). For deeper
debugging, a backward written in differentiable torch ops can
itself be differentiated: with create_graph=True, double backward
flows through the refund slot, which is how the Hessian-vector
machinery of card 34 is reached from custom ops. On this build a
double backward through the module's ScaledSqrt works (verified,
minus one half at x = 1 for y = 2*sqrt(x)); it is not guaranteed
in general, which is precisely why the flight recorder earns its
keep.

2.6 Fusing op chains for speed and memory

The card's benchmark metrics read like a fusion checklist: forward
latency, peak memory, and gradient correctness. Every built-in op
in a chain costs a kernel launch and leaves a node plus saved
intermediates on the autograd graph, so a chain of four ops is
four launches and four saved-tensor sets, while one custom
Function wrapping the same math is one launch holding exactly
what the refund needs — nothing more, thanks to the explicit
ctx.save_for_backward list. The toy example makes the memory
story visible in miniature: torch's sqrt backward saves its
input; ScaledSqrt saves its input because the refund rule
c / (2 * sqrt(x)) needs it, and a refund rule that needed nothing
(a constant slope) would save nothing. Real fusion targets are
the fat elementwise sandwiches of modern architectures — scale,
shift, activation (card 57), a sinusoidal table build plus
projection (card 104's construction) — where the fused form also
lets the programmer pick a better evaluation order than the
graph builder would. The rule the card's notes insist on, and
this module enforces in its exercises, is the order of
operations: fuse, then prove the refund still matches the
analytic derivative and torch's unfused path with allclose,
because latency wins are worthless next to a silently wrong
gradient. The checks this module ships (analytic, built-in) are
the two halves of that proof, and both run in the demo and the
self-checks, so the workflow is rehearsed before it meets a real
kernel.

2.7 Training with a custom layer or loss

The card's outcome line — "output tensor whose backward is the
user-defined gradient function" — has to survive contact with a
real training loop, and that is its own use case. An nn.Module
wraps the Function: the module's forward calls ScaledSqrt.apply
(or a custom loss like a weighted MSE variant, card 60) on its
inputs, and from outside the module looks completely ordinary.
Parameters marked with requires_grad (card 29) flow through the
custom refund, loss.backward() (card 30) triggers it, zero_grad
wipes it, and any optimizer steps on it; nothing in the loop needs
to know a custom machine sits inside. The integration test is the
one this module runs: build a tiny tracked input, route a loss
through the custom op, backward, and assert the deposited .grad
equals the analytic derivative — plus the stronger
comparison against torch's own path through identical math, which
catches refund rules that are wrong in a way a single formula
check might miss. The detach/clone discipline (card 10) from card
30's world applies unchanged: leaves to be differentiated must be
cloned fresh per iteration in demos, or accumulation from a
previous backward silently doubles the refund. The module's worked
chain is deliberately the smallest honest training-shaped graph —
x, one custom op, one multiplier, a sum reduction (card 15) — so a
student can compare every intermediate by mental arithmetic before
graduating to real modules, where the same three checks (analytic,
built-in, integration) are the acceptance criteria.

2.8 Education: the smallest complete custom Function

The card's code snippet is a five-line custom ReLU; this module is
that snippet grown into a complete, self-verifying lesson, which
is its own use case. The teaching example, y = c * sqrt(x), was
chosen because every number is checkable by hand: perfect-square
inputs give integer forwards, the refund rule c / (2 * sqrt(x))
is one division, and the worked chain L = sum(2*y) makes the
incoming grad_output exactly 2, the multiplier the student typed.
Every claim about the machinery is verified rather than quoted
from documentation: the saved tensor round-trips into backward
(asserted with torch.equal), apply() builds a graph node while a
raw forward() call cannot (the real AttributeError from passing a
None ctx is caught and printed), a wrong-arity backward raises
the real RuntimeError with the exact expected-got wording, x = 0
gives an inf refund on both the custom and the built-in path, and
x < 0 gives a NaN forward on both. The exercises then hand over
the three prover skills a custom-op author uses daily: an
equivalence proof against torch.sqrt, a chain proof that the
received grad_output is the upstream derivative, and an arity
proof covering the graph/no-graph and error cases. The module
contains no randomness at all — every demo is pure math on fixed
tensors — so it is bit-identical on every run and every host, the
calmest possible baseline for a student's first modifications.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  on 2.15.0+cpu. The sandbox is CPU-only and headless; nothing here
  calls .cuda(), and every expected outcome holds on GPU hosts too
  (exception catches stay broad so wording differences cannot break
  the demos).
- VERIFIED on this build: calling MyFunc.forward(None, ...) directly
  — i.e. bypassing apply() — raises AttributeError the moment forward
  touches ctx ("'NoneType' object has no attribute 'save_for_backward'");
  torch hands forward a usable ctx only through apply(). A forward
  that never touches ctx CAN be called raw, but its output carries no
  node for the custom backward — any graph present belongs to the
  inner built-in ops, and with a no_grad body the output has no graph
  at all, so a downstream backward raises RuntimeError ("element 0 of
  tensors does not require grad and does not have a grad_fn").
- VERIFIED: a backward returning the wrong number of gradients raises
  RuntimeError at backward time — "function ...Backward returned an
  incorrect number of gradients (expected 1, got 2)" — not at apply()
  time. One gradient is required per forward input that needs one
  (a Python-float argument needs none: its slot returns None).
- VERIFIED: at x = 0 the custom sqrt refund is inf, and torch's own
  sqrt backward returns inf there too (both shown); for x < 0 the
  forward is NaN on both paths, no exception; the gradient at a
  negative entry is NaN.
- VERIFIED: detached inputs run forward fine, the output has
  requires_grad False and grad_fn None, ctx.needs_input_grad reads
  (False, False), backward on the graphless output raises the
  RuntimeError above, and a detached tensor inside a tracked graph
  simply receives no gradient (its .grad stays None) while tracked
  siblings do get theirs.
- VERIFIED: torch's built-in leaky_relu backward at exactly x = 0
  uses the negative slope (the x > 0 convention); the module's custom
  LeakyReLU matches forward and backward allclose INCLUDING x = 0 by
  using the same convention.
- VERIFIED: an empty floating tensor flows through forward and
  backward legally (empty gradient, sum 0.0); a raw Python list
  raises AttributeError inside forward (VERIFIED message on this
  build: "'list' object has no attribute 'detach'" — the first
  method this module's forward touches on x; a bare forward without
  the recorder would fail later at x.sqrt()); passing c = None
  raises TypeError ("unsupported operand type(s) for *:
  'NoneType' and 'Tensor'"); an integer tensor passes forward
  (sqrt returns float) but cannot require gradients.
- Scope, narrated honestly and NOT used in the demos: double
  backward and @once_differentiable (importable on this build as
  torch.autograd.function.once_differentiable), ctx.mark_dirty, and
  ctx.mark_non_differentiable. On this build a double backward
  through the module's ScaledSqrt works because its backward is
  written in differentiable torch ops (verified: the second
  derivative at x = 1 is -0.5 for y = 2*sqrt(x)); it is not
  guaranteed in general and is out of scope for this card.
  torch.autograd.gradcheck is the standard correctness tool and is
  exercised elsewhere in the curriculum.
- The module contains no stochastic code at all: every input is a
  fixed literal tensor, so every run is identical on any host.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is
  "tensors matching the custom forward signature". All inputs are
  synthetic, self-generated (CC0 — no license restrictions) and
  fully specified by the code in this file: fixed literal tensors
  (perfect squares [1, 4, 9, 16], boundary values 0 and -1, huge
  1e12 and tiny 1e-12 magnitudes) chosen so every forward, refund,
  and error message is checkable by hand. No randomness, no
  dataset name, no URL, no license is claimed, because none is
  used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (torch.autograd.Function,
  ctx.save_for_backward, autograd.grad, nn.functional.leaky_relu as
  the built-in reference).
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the refund rule c / (2 * sqrt(x)) exists once, in
  ScaledSqrt.backward; the analytic checks and the lab methods all
  reference the same formula, never a re-typed copy.
- Dataclasses: CustomAutogradLab is a @dataclass so its two knobs
  (the scale c and the leak slope) are trivially constructible and
  inspectable; the edge and walkthrough classes follow suit.
- Single responsibility: the Function classes hold the math, the
  lab holds the checks, Section B demonstrates failures, Section C
  narrates, Section D draws — never merged.
- Fail fast with actionable messages: the constructor validates c
  and negative_slope before any tensor exists; lab methods validate
  floating-tensor inputs before touching autograd.
- Reproducibility: no random draw exists anywhere in this module —
  every demo is deterministic math on fixed literals, identical on
  every host and every run.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): ScaledSqrt.apply(x, c) returns exactly
  c * sqrt(x) (allclose asserted against torch.sqrt); its gradient
  via autograd.grad equals the analytic c / (2 * sqrt(x)) AND
  torch's own path through c * torch.sqrt(x) (allclose, cross-ref
  card 30); ctx.save_for_backward's tensor round-trips into backward
  bit-for-bit (asserted with torch.equal); the worked chain
  L = sum(2*y) delivers grad_output = 2 at every position (printed
  and asserted) and the deposited x.grad equals the analytic
  2*c/(2*sqrt(x)); the custom LeakyReLU matches torch's built-in
  forward and backward allclose including x = 0; apply() produces
  the ScaledSqrtBackward node while raw .forward(None, ...) cannot.
- Edge cases (Section B): eight printed lines — missing value
  (c = None -> the real TypeError), empty input (legal: empty
  forward, empty backward, empty refund), wrong type (a list -> the
  lab's TypeError plus the raw op's real AttributeError), extreme
  value (x = 1e12 and x = 1e-12: finite refunds, asserted), x = 0
  (inf refund on both custom and built-in paths), x < 0 (NaN
  forward on both paths), detached input (needs_input_grad False,
  graphless backward raises the real RuntimeError), and wrong
  backward arity (the real "incorrect number of gradients"
  RuntimeError, caught).
- ELI5 walkthrough: eight "STEP k/8" lines narrate the vending
  machine on the perfect-square toy batch, from the dispense lever
  through apply(), the saved-tensor memory, the loss chain, the
  printed grad_output = 2, the refund math, the cross-check against
  torch's own path, to the door rule and the arity rule.
- Figure: figures/fig_card_116_custom_autograd.png exists,
  non-blank, with (a) the Function mechanism drawn (forward, ctx
  memory, backward with grad_output arrows), (b) the worked chain
  x -> y = c*sqrt(x) -> L = sum(2*y) with the 2 flowing back drawn,
  (c) custom versus built-in forward and gradient curves overlaid.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Equivalence prover: assert the custom scaled sqrt
equals torch.sqrt forward and gradient, entry by entry. Hint:
build x fresh with requires_grad_(True) for each path, compare
values with torch.allclose, and compare gradients obtained via
torch.autograd.grad (card 30) against BOTH the analytic formula
c / (2 * sqrt(x)) and torch's own c * torch.sqrt(x) path.

Exercise 2 — Chain prover: build L = sum(2 * y) over the custom op
and assert the grad_output backward RECEIVES equals dL/dy = 2
everywhere, then assert the deposited x.grad equals the analytic
dL/dx = 2 * c / (2 * sqrt(x)). Hint: use ScaledSqrt.reset_record()
before the backward, read ScaledSqrt.record["grad_output"], and
compare against torch.full_like(x, 2.0) with torch.equal.

Exercise 3 — Arity prover: assert that apply() builds a graph
node while a raw .forward(None, ...) call does not (the real
AttributeError, caught), and that a backward returning two
gradients for one input raises the real RuntimeError. Hint: read
type(y.grad_fn).__name__ before and after apply; catch
AttributeError for the raw call and RuntimeError with "incorrect
number of gradients" for the wrong arity.

SECTION 9 — HOW TO RUN

    python card_116_custom_autograd_module.py

Saves figure figures/fig_card_116_custom_autograd.png (Agg
backend — headless-safe, nothing is displayed). Works offline on
CPU-only and GPU hosts alike.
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.autograd
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # kept for interface parity across cards; this module is
# deterministic math on fixed literals and draws no randomness at all.
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# THE CUSTOM FUNCTIONS (the card's subject matter — Section A core)
# ======================================================================

class ScaledSqrt(torch.autograd.Function):
    """
    The teaching example: y = c * sqrt(x), refund dy/dx = c/(2*sqrt(x)).

    The "vending machine" of the module docstring. forward dispenses
    c * sqrt(x) and remembers x on the ctx (the machine's refund-time
    memory); backward receives grad_output (the coins that arrived at
    y from everything downstream) and returns one gradient per forward
    input: the scaled refund for x, and None for the Python-float c,
    which is not a tensor and never needs a gradient.

    A class-level flight recorder stores what each call saw. The ctx
    object is not reachable from user code after apply() returns, so
    the recorder is the honest teaching window into backward — and it
    is why the record must be reset before each demonstration.
    """

    # Class-level on purpose: the only shared mutable state is this
    # teaching recorder; everything else lives on ctx.
    record: Dict[str, object] = {}

    @staticmethod
    def forward(ctx, x, c):  # type: ignore[override]
        """
        Dispense: return c * sqrt(x); remember x for refund time.

        Parameters
        ----------
        ctx : torch.autograd.function.FunctionCtx
            The autograd-provided context; only apply() hands forward
            a usable one.
        x : torch.Tensor
            Positive floating input (sqrt's domain).
        c : float
            Constant scale (not a tensor: its gradient slot is None).
        """
        ctx.save_for_backward(x)  # the refund rule needs x
        ctx.c = c  # plain Python value — stored on ctx, not saved
        # Flight recorder: what forward stashed (a clone, so the
        # record is a snapshot, not a live view — card 10's clone).
        ScaledSqrt.record["forward_saved_x"] = x.detach().clone()
        ScaledSqrt.record["needs_input_grad_forward"] = tuple(
            ctx.needs_input_grad
        )
        return c * x.sqrt()

    @staticmethod
    def backward(ctx, grad_output):  # type: ignore[override]
        """
        Refund: grad_x = grad_output * c / (2 * sqrt(x)), None for c.

        grad_output IS dL/dy for whatever loss L sits downstream —
        the module's worked chain makes it visible as exactly 2.
        """
        (x,) = ctx.saved_tensors  # the round-trip from forward
        ScaledSqrt.record["grad_output"] = grad_output.detach().clone()
        ScaledSqrt.record["backward_saved_x"] = x.detach().clone()
        ScaledSqrt.record["needs_input_grad_backward"] = tuple(
            ctx.needs_input_grad
        )
        return grad_output * ctx.c / (2 * x.sqrt()), None

    @classmethod
    def reset_record(cls) -> None:
        """Clear the flight recorder (call before each demonstration)."""
        cls.record = {}


class CustomLeakyReLU(torch.autograd.Function):
    """
    A custom LeakyReLU, matching torch's built-in convention exactly.

    forward: x for x > 0, else slope * x. backward: grad_output * 1
    for x > 0, else grad_output * slope. VERIFIED on this build: torch's
    built-in leaky_relu backward uses the slope at exactly x = 0 (the
    x > 0 convention), so this class uses the same convention and the
    comparison holds allclose INCLUDING x = 0 — a version-dependent
    detail stated in the assumptions rather than guessed.
    """

    @staticmethod
    def forward(ctx, x, negative_slope):  # type: ignore[override]
        """Dispense the leaky ramp; remember x and the slope."""
        ctx.save_for_backward(x)
        ctx.negative_slope = negative_slope
        return torch.where(x > 0, x, negative_slope * x)

    @staticmethod
    def backward(ctx, grad_output):  # type: ignore[override]
        """Refund 1 where x > 0, the slope elsewhere (x = 0 -> slope)."""
        (x,) = ctx.saved_tensors
        mask = (x > 0).to(x.dtype)  # torch's convention, verified
        return grad_output * (mask + (1 - mask) * ctx.negative_slope), None


class WrongAritySqrt(torch.autograd.Function):
    """
    A deliberately BROKEN backward: two gradients for one input.

    Used only by the arity demonstrations (edge scenario and
    Exercise 3): its backward returns one gradient too many, and
    autograd raises the real RuntimeError at backward time —
    "function WrongAritySqrtBackward returned an incorrect number of
    gradients (expected 1, got 2)" — the exact message verified on
    this build.
    """

    @staticmethod
    def forward(ctx, x):  # type: ignore[override]
        """Dispense sqrt(x); the forward is fine — the arity is not."""
        ctx.save_for_backward(x)
        return x.sqrt()

    @staticmethod
    def backward(ctx, grad_output):  # type: ignore[override]
        """Return one gradient too many — the documented failure."""
        (x,) = ctx.saved_tensors
        return grad_output / (2 * x.sqrt()), grad_output * 0.5


class KernelSqrt(torch.autograd.Function):
    """
    A "kernel-style" op whose forward NEVER touches ctx.

    This simulates calling a raw numerical kernel by hand: the body
    runs under torch.no_grad() (card 31), so no inner torch op builds
    a graph either. Calling .forward(None, x) directly therefore RUNS
    (unlike the ctx-using ScaledSqrt) but returns an output with no
    graph at all — which is exactly the demonstration: raw forward
    calls bypass autograd entirely, whether or not they crash.
    No backward is defined because this class exists solely to be
    called raw; the graphless-output demo finishes with the real
    "does not require grad" RuntimeError.
    """

    @staticmethod
    def forward(ctx, x):  # type: ignore[override]
        """Dispense sqrt(x) with zero autograd bookkeeping."""
        with torch.no_grad():
            return x.sqrt().clone()


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class CustomAutogradLab:
    """
    The happy-path harness around the custom Functions.

    Owns the two knobs (the scale c of the teaching op and the leak
    slope of the custom activation) and runs the card's checks:
    forward equivalence, gradient equivalence against BOTH the
    analytic formula and torch's own path, the saved-tensor
    round-trip, the grad_output chain, the LeakyReLU comparison, and
    the apply-versus-raw-forward distinction.

    Attributes
    ----------
    c : float
        Scale of the teaching op y = c * sqrt(x) (must be > 0).
    negative_slope : float
        Slope of the custom LeakyReLU for x <= 0 (in (0, 1)).
    """

    c: float = 2.0
    negative_slope: float = 0.1

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        # bool is a subclass of int, so exclude it explicitly: True is a
        # bug here, not a scale or a slope.
        if isinstance(self.c, bool) or not isinstance(self.c, (int, float)):
            raise TypeError(f"c must be int or float, got {type(self.c).__name__}")
        if isinstance(self.negative_slope, bool) or not isinstance(
            self.negative_slope, (int, float)
        ):
            raise TypeError(
                "negative_slope must be int or float, got "
                f"{type(self.negative_slope).__name__}"
            )
        if self.c <= 0:
            raise ValueError(f"c must be > 0, got {self.c}")
        if not 0.0 < self.negative_slope < 1.0:
            raise ValueError(
                f"negative_slope must be in (0, 1), got {self.negative_slope}"
            )

    # ------------------------------------------------------------------
    # Shared validation
    # ------------------------------------------------------------------
    @staticmethod
    def _require_floating_tensor(tensor: object, name: str) -> None:
        """Reject non-tensors and non-float dtypes before autograd runs."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
            )

    # ------------------------------------------------------------------
    # The teaching op and its checks
    # ------------------------------------------------------------------
    def analytic_forward(self, x: torch.Tensor) -> torch.Tensor:
        """The mathematical specification: y = c * sqrt(x)."""
        self._require_floating_tensor(x, "x")
        return self.c * torch.sqrt(x.detach())

    def analytic_grad(self, x: torch.Tensor) -> torch.Tensor:
        """The mathematical refund: dy/dx = c / (2 * sqrt(x))."""
        self._require_floating_tensor(x, "x")
        return self.c / (2 * torch.sqrt(x.detach()))

    def check_forward(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Prove the dispense: custom forward == c * torch.sqrt(x).

        Returns
        -------
        dict
            custom / builtin values and the allclose verdict.
        """
        self._require_floating_tensor(x, "x")
        custom = ScaledSqrt.apply(x.detach(), self.c)
        builtin = self.c * torch.sqrt(x.detach())
        return {
            "custom": custom.detach(),
            "builtin": builtin.detach(),
            "matches": bool(torch.allclose(custom, builtin, atol=1e-6)),
        }

    def check_gradients(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Prove the refund two ways: analytic AND torch's own path.

        Both comparisons use torch.autograd.grad (card 30's functional
        form) on freshly cloned leaves, because a leaf can only be
        differentiated through one graph at a time.

        Returns
        -------
        dict
            custom_grad / analytic_grad / builtin_grad tensors and the
            two allclose verdicts.
        """
        self._require_floating_tensor(x, "x")
        leaf = x.detach().clone().requires_grad_(True)
        y = ScaledSqrt.apply(leaf, self.c)
        (custom_grad,) = torch.autograd.grad(y.sum(), leaf)

        ref = x.detach().clone().requires_grad_(True)
        y_ref = self.c * torch.sqrt(ref)
        (builtin_grad,) = torch.autograd.grad(y_ref.sum(), ref)

        analytic = self.analytic_grad(x)
        return {
            "custom_grad": custom_grad.detach(),
            "builtin_grad": builtin_grad.detach(),
            "analytic_grad": analytic,
            "matches_analytic": bool(
                torch.allclose(custom_grad, analytic, atol=1e-6)
            ),
            "matches_builtin": bool(
                torch.allclose(custom_grad, builtin_grad, atol=1e-6)
            ),
        }

    def saved_tensors_roundtrip(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Prove ctx.save_for_backward really round-trips into backward.

        Runs one tracked call, then reads the flight recorder: the
        tensor backward received must equal the forward input
        bit-for-bit (torch.equal), and needs_input_grad shows the
        float argument c needs no gradient.
        """
        self._require_floating_tensor(x, "x")
        ScaledSqrt.reset_record()
        leaf = x.detach().clone().requires_grad_(True)
        ScaledSqrt.apply(leaf, self.c).sum().backward()
        saved = ScaledSqrt.record["backward_saved_x"]
        return {
            "roundtrip": bool(torch.equal(saved, leaf.detach())),
            "saved_shape": tuple(saved.shape),
            "needs_input_grad": ScaledSqrt.record["needs_input_grad_backward"],
        }

    def worked_chain(self, x: torch.Tensor) -> Dict[str, object]:
        """
        The aha-moment chain: L = sum(2 * y), and backward RECEIVES 2.

        The multiplier 2 IS dL/dy, so the coins arriving at the
        machine must be exactly 2 at every position — printed and
        returned, then asserted by the caller. The deposited x.grad
        must equal the analytic dL/dx = 2 * c / (2 * sqrt(x)) and
        torch's own path through the same chain.
        """
        self._require_floating_tensor(x, "x")
        ScaledSqrt.reset_record()
        leaf = x.detach().clone().requires_grad_(True)
        y = ScaledSqrt.apply(leaf, self.c)
        loss = (2 * y).sum()  # the multiplier 2 is dL/dy (card 15's sum)
        loss.backward()
        received = ScaledSqrt.record["grad_output"]

        ref = x.detach().clone().requires_grad_(True)
        ref_loss = (2 * (self.c * torch.sqrt(ref))).sum()
        ref_loss.backward()

        return {
            "y": y.detach(),
            "received_grad_output": received,
            "expected_grad_output": torch.full_like(received, 2.0),
            "received_is_two": bool(
                torch.equal(received, torch.full_like(received, 2.0))
            ),
            "x_grad": leaf.grad.detach() if leaf.grad is not None else None,
            "analytic_dLdx": 2 * self.analytic_grad(x),
            "builtin_x_grad": ref.grad.detach() if ref.grad is not None else None,
            "needs_input_grad": ScaledSqrt.record["needs_input_grad_backward"],
        }

    def check_leaky_relu(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Custom LeakyReLU versus torch's built-in, forward AND backward.

        VERIFIED on this build: torch's built-in backward uses the
        negative slope at exactly x = 0, and the custom op matches it
        by using the same x > 0 convention — so the comparison holds
        allclose on inputs that INCLUDE 0.
        """
        self._require_floating_tensor(x, "x")
        custom_leaf = x.detach().clone().requires_grad_(True)
        custom_y = CustomLeakyReLU.apply(custom_leaf, self.negative_slope)
        custom_y.sum().backward()

        builtin_leaf = x.detach().clone().requires_grad_(True)
        builtin_y = F.leaky_relu(builtin_leaf, self.negative_slope)
        builtin_y.sum().backward()

        return {
            "custom_forward": custom_y.detach(),
            "builtin_forward": builtin_y.detach(),
            "forward_matches": bool(
                torch.allclose(custom_y, builtin_y.detach(), atol=1e-6)
            ),
            "custom_grad": custom_leaf.grad.detach(),
            "builtin_grad": builtin_leaf.grad.detach(),
            "grad_matches": bool(
                torch.allclose(custom_leaf.grad, builtin_leaf.grad, atol=1e-6)
            ),
        }

    def apply_vs_forward(self, x: torch.Tensor) -> Dict[str, object]:
        """
        The door rule, demonstrated for real: apply() vs raw forward().

        Three verified facts are collected: (1) apply() builds the
        custom graph node and the refund fires; (2) a raw
        .forward(None, ...) on the ctx-USING op crashes the moment
        forward touches ctx (the real AttributeError); (3) a raw
        .forward(None, ...) on the ctx-IGNORING kernel-style op RUNS
        but returns a graphless output, and a downstream backward
        raises the real "does not require grad" RuntimeError.
        """
        self._require_floating_tensor(x, "x")
        # (1) apply(): the only door into autograd
        ScaledSqrt.reset_record()
        leaf = x.detach().clone().requires_grad_(True)
        y = ScaledSqrt.apply(leaf, self.c)
        apply_node = type(y.grad_fn).__name__ if y.grad_fn is not None else None
        (grad,) = torch.autograd.grad(y.sum(), leaf)
        refund_fired = "grad_output" in ScaledSqrt.record

        # (2) raw forward on the ctx-using op: no ctx is provided
        raw_leaf = x.detach().clone().requires_grad_(True)
        try:
            ScaledSqrt.forward(None, raw_leaf, self.c)
            ctx_error = "no error (unexpected)"  # pragma: no cover
        except AttributeError as exc:
            ctx_error = f"caught AttributeError: {exc}"

        # (3) raw forward on the ctx-ignoring op: runs, but graphless
        kernel_leaf = x.detach().clone().requires_grad_(True)
        out = KernelSqrt.forward(None, kernel_leaf)
        raw_tracked = bool(out.requires_grad)
        try:
            (2 * out).sum().backward()
            graphless_error = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            graphless_error = f"caught RuntimeError: {exc}"

        return {
            "apply_node": apply_node,
            "apply_requires_grad": bool(y.requires_grad),
            "apply_grad": grad.detach(),
            "refund_fired": bool(refund_fired),
            "ctx_using_raw_error": ctx_error,
            "kernel_raw_requires_grad": raw_tracked,
            "kernel_raw_backward_error": graphless_error,
        }

# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CustomAutogradLabEdgeCases:
    """
    Demonstrates the failure shapes of custom autograd.Function.

    Four canonical scenarios (missing value, empty input, wrong type,
    extreme value) plus four autograd-specific ones (the x = 0 inf
    refund, the x < 0 NaN forward, detached inputs, and the wrong
    backward arity). Every scenario catches its documented exception
    and returns a printable line — the demo shows the failure, it
    never *is* the failure. All quoted messages were observed on this
    exact torch build (2.15.0+cpu); catches stay broad so the demos
    remain correct on GPU hosts where wording may differ.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: c = None. The raw op's real failure on this
        build is TypeError ("unsupported operand type(s) for *:
        'NoneType' and 'Tensor'") raised inside forward — the machine
        cannot dispense without its scale.
        """
        x = torch.tensor([1.0, 4.0], requires_grad=True)
        try:
            ScaledSqrt.apply(x, None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError (c is None): {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: an empty floating tensor. VERIFIED legal on this
        build — forward returns (0,), backward returns an empty
        refund, and the empty sum is 0.0. Every reduction over an
        empty axis is well defined, so the graph machinery is too.
        """
        leaf = torch.tensor([], requires_grad=True)
        y = ScaledSqrt.apply(leaf, 2.0)
        y.sum().backward()
        return (
            f"empty input is legal on this build: forward {tuple(y.shape)}, "
            f"refund {tuple(leaf.grad.shape)}, sum {y.sum().item():.1f} "
            f"(no error, nothing to dispense)"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: x as a nested Python list. Two real failures:
        the lab's fail-fast TypeError (validation before autograd)
        and the raw op's AttributeError (VERIFIED on this build:
        "'list' object has no attribute 'detach'", raised inside
        forward at the recorder's snapshot line — the first method
        forward touches on x) — plus the honest note that an
        INTEGER tensor passes forward fine (sqrt returns float) but
        can never require gradients.
        """
        parts: List[str] = []
        try:
            CustomAutogradLab().check_forward([[1.0, 4.0]])  # type: ignore[arg-type]
        except TypeError as exc:
            parts.append(f"lab guard TypeError: {exc}")
        else:  # pragma: no cover — unreachable by design
            parts.append("lab accepted a list (unexpected)")
        try:
            ScaledSqrt.apply([1.0, 4.0], 2.0)  # type: ignore[arg-type]
        except AttributeError as exc:
            parts.append(f"raw op AttributeError: {exc}")
        else:  # pragma: no cover
            parts.append("raw op accepted a list (unexpected)")
        try:
            torch.tensor([1, 4], requires_grad=True)
        except RuntimeError as exc:
            parts.append(f"int tensor cannot require grad: RuntimeError: {exc}")
        else:  # pragma: no cover — torch raises on this build
            parts.append("int tensor required grad (unexpected)")
        return " | ".join(parts)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: huge and tiny inputs, refunds asserted finite.

        VERIFIED on this build: at x = 1e12 the forward is 2e6 and the
        refund about 1e-6; at x = 1e-12 the forward is about 2e-6 and
        the refund 1e6. Both refunds are large-or-small but FINITE —
        only the exact zero (next scenario) overflows to inf.
        """
        lab = CustomAutogradLab()
        huge = torch.tensor([1e12], requires_grad=True)
        huge_y = ScaledSqrt.apply(huge, lab.c)
        huge_y.sum().backward()
        tiny = torch.tensor([1e-12], requires_grad=True)
        tiny_y = ScaledSqrt.apply(tiny, lab.c)
        tiny_y.sum().backward()
        assert bool(torch.isfinite(huge.grad).all()), "huge-input refund finite"
        assert bool(torch.isfinite(tiny.grad).all()), "tiny-input refund finite"
        return (
            f"x=1e12: forward {huge_y.item():.2e}, refund "
            f"{huge.grad.item():.2e}; x=1e-12: forward {tiny_y.item():.1e}, "
            f"refund {tiny.grad.item():.2e} — both refunds finite (asserted)"
        )

    def scenario_zero_input(self) -> str:
        """
        The non-differentiable point: x = 0. VERIFIED on this build:
        the forward is exactly 0 and the refund c / (2 * sqrt(0)) is
        inf — and torch's OWN sqrt backward returns inf there too,
        so the custom machine is no worse than the built-in one at
        the same point. Division by zero in float produces inf, not
        an exception; the honest fix (clamping the denominator) is
        production's job, and is narrated, not hidden.
        """
        lab = CustomAutogradLab()
        leaf = torch.tensor([0.0, 1.0], requires_grad=True)
        y = ScaledSqrt.apply(leaf, lab.c)
        y.sum().backward()
        custom_inf = bool(torch.isinf(leaf.grad[0]))
        ref = torch.tensor([0.0, 1.0], requires_grad=True)
        (lab.c * torch.sqrt(ref)).sum().backward()
        builtin_inf = bool(torch.isinf(ref.grad[0]))
        assert custom_inf and builtin_inf
        return (
            f"x=0: custom forward {y[0].item():.1f}, refund inf "
            f"(isinf {custom_inf}); torch's own sqrt refund is also inf "
            f"(isinf {builtin_inf}) — the honest non-differentiable point"
        )

    def scenario_negative_input(self) -> str:
        """
        Out of the domain: x < 0. VERIFIED on this build: the forward
        is NaN on BOTH the custom path and torch's own sqrt (sqrt of a
        negative number), with no exception raised, and the refund at
        the negative entry is NaN too. A domain check belongs in the
        wrapper (the lab validates dtype but, like torch itself, does
        not second-guess the math) — the failure is data's to fix.
        """
        lab = CustomAutogradLab()
        leaf = torch.tensor([-1.0, 4.0], requires_grad=True)
        y = ScaledSqrt.apply(leaf, lab.c)
        y.sum().backward()
        ref = torch.tensor([-1.0, 4.0], requires_grad=True)
        ref_y = torch.sqrt(ref)
        return (
            f"x=-1: custom forward {y[0].item()} (finite: "
            f"{bool(torch.isfinite(y[0]))}), torch's own sqrt forward "
            f"{ref_y[0].item()} (finite: {bool(torch.isfinite(ref_y[0]))}), "
            f"custom refund {leaf.grad[0].item()} — NaN everywhere, no "
            f"exception (out of sqrt's domain)"
        )

    def scenario_detached_input(self) -> str:
        """
        Detached inputs: the graph simply does not reach them.

        VERIFIED on this build: apply still runs forward, but the
        output has requires_grad False and grad_fn None, the recorder
        shows needs_input_grad (False, False) already at forward
        time, a backward on the graphless output raises the real
        RuntimeError, and in a mixed graph the tracked sibling gets
        its refund while the detached one's .grad stays None.
        """
        ScaledSqrt.reset_record()
        detached = torch.tensor([1.0, 4.0])  # never marked (card 29)
        y = ScaledSqrt.apply(detached, 2.0)
        needs = ScaledSqrt.record["needs_input_grad_forward"]
        try:
            y.sum().backward()
            untracked = "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            untracked = f"caught RuntimeError: {exc}"
        # mixed graph: one tracked leaf, one detached leaf
        tracked = torch.tensor([1.0, 4.0], requires_grad=True)
        detached2 = torch.tensor([1.0, 4.0], requires_grad=True)
        ya = ScaledSqrt.apply(tracked, 2.0)
        yb = ScaledSqrt.apply(detached2.detach(), 2.0)
        (ya.sum() + yb.sum()).backward()
        return (
            f"detached: apply runs, requires_grad {bool(y.requires_grad)}, "
            f"grad_fn None, needs_input_grad {needs}; backward -> {untracked}; "
            f"mixed graph: tracked refund {tracked.grad.tolist()}, "
            f"detached .grad {detached2.grad}"
        )

    def scenario_wrong_arity(self) -> str:
        """
        The arity rule: backward must return one gradient per forward
        input that needs one. VERIFIED real message on this build,
        raised at BACKWARD time (not at apply time): "function
        WrongAritySqrtBackward returned an incorrect number of
        gradients (expected 1, got 2)".
        """
        leaf = torch.tensor([1.0, 4.0], requires_grad=True)
        y = WrongAritySqrt.apply(leaf)
        apply_ok = f"apply() itself is fine (node {type(y.grad_fn).__name__})"
        try:
            y.sum().backward()
            return f"{apply_ok}; backward raised nothing (unexpected)"
        except RuntimeError as exc:
            return f"{apply_ok}; backward -> caught RuntimeError: {exc}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CustomAutogradLabELI5Walkthrough:
    """
    Narrates the vending-machine story in eight plain-language steps
    on the perfect-square toy batch [1, 4, 9, 16] — every forward and
    every refund is checkable by mental arithmetic.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the eight steps and return the facts the
        self-checks re-assert (the walkthrough must be right, not just
        look right).
        """
        lab = CustomAutogradLab(c=2.0)
        ScaledSqrt.reset_record()
        leaf = torch.tensor([1.0, 4.0, 9.0, 16.0]).requires_grad_(True)

        print("STEP 1/8 — meet the vending machine: forward dispenses "
              "y = c * sqrt(x)")
        y = ScaledSqrt.apply(leaf, lab.c)
        print(f"        x = {leaf.tolist()} -> y = {y.tolist()} "
              f"(c = {lab.c}: every entry is hand-checkable)")

        print("STEP 2/8 — enter through the only legal door, apply(): "
              "the graph gets a node for OUR machine")
        node = type(y.grad_fn).__name__
        print(f"        y.grad_fn = {node}; y.requires_grad = "
              f"{bool(y.requires_grad)}")

        print("STEP 3/8 — the machine's memory: ctx.save_for_backward(x) "
              "stores what refund time will need")
        roundtrip = lab.saved_tensors_roundtrip(leaf.detach())
        print(f"        the saved tensor arrived in backward intact: "
              f"{roundtrip['roundtrip']} (torch.equal); needs_input_grad "
              f"{roundtrip['needs_input_grad']} (the float c needs None)")

        print("STEP 4/8 — build the loss chain L = sum(2 * y): the "
              "multiplier 2 IS the upstream derivative dL/dy")
        ScaledSqrt.reset_record()
        chain = lab.worked_chain(leaf.detach())
        print(f"        y = {chain['y'].tolist()} so L = sum(2y) = "
              f"{float((2 * chain['y']).sum()):.0f}")

        print("STEP 5/8 — pull the refund lever: what backward RECEIVES "
              "is grad_output = dL/dy — exactly 2 everywhere")
        print(f"        received grad_output = "
              f"{chain['received_grad_output'].tolist()} — the aha moment")

        print("STEP 6/8 — the refund math: grad_x = grad_output * "
              "c / (2 * sqrt(x)) = the analytic dL/dx")
        print(f"        x.grad = {chain['x_grad'].tolist()}; analytic "
              f"c/sqrt(x) = {chain['analytic_dLdx'].tolist()}")

        print("STEP 7/8 — cross-check the refund against torch's own "
              "path through the same chain (card 30)")
        print(f"        built-in path x.grad = "
              f"{chain['builtin_x_grad'].tolist()} — identical "
              f"(allclose: {torch.allclose(chain['x_grad'], chain['builtin_x_grad'])})")

        print("STEP 8/8 — the two rules that keep refunds honest: the "
              "door rule (raw .forward bypasses autograd) and the arity "
              "rule (one grad per input)")
        doors = lab.apply_vs_forward(leaf.detach())
        arity = CustomAutogradLabEdgeCases().scenario_wrong_arity()
        print(f"        apply node {doors['apply_node']} vs raw ctx-call: "
              f"{doors['ctx_using_raw_error']}")
        print(f"        raw kernel call: requires_grad "
              f"{doors['kernel_raw_requires_grad']}; {arity}")

        return {
            "y": chain["y"],
            "node": node,
            "roundtrip": roundtrip["roundtrip"],
            "received_is_two": chain["received_is_two"],
            "grad_matches_analytic": bool(
                torch.allclose(chain["x_grad"], chain["analytic_dLdx"], atol=1e-6)
            ),
            "grad_matches_builtin": bool(
                torch.allclose(chain["x_grad"], chain["builtin_x_grad"], atol=1e-6)
            ),
            "apply_node": doors["apply_node"],
            "ctx_using_raw_error": doors["ctx_using_raw_error"],
            "kernel_raw_requires_grad": doors["kernel_raw_requires_grad"],
            "arity_error_raised": "incorrect number of gradients" in arity,
        }

# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CustomAutogradLabVisualizer:
    """
    Renders the card's story in three labelled panels: (a) the Function
    mechanism — forward, the ctx memory, and backward with its
    grad_output arrows; (b) the worked chain with the 2 flowing back;
    (c) the custom versus built-in forward and gradient curves.
    """

    def plot(self, lab: CustomAutogradLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw the three panels and return the saved path, so main()
        can assert the file exists and is non-empty.
        """
        fig = plt.figure(figsize=(13.2, 4.8), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        self._panel_mechanism(fig, grid[0], lab)
        self._panel_chain(fig, grid[1], lab)
        self._panel_curves(fig, grid[2], lab)
        fig.suptitle(
            "Card 116 — custom autograd.Function: the machine, the "
            "refund chain, and the equivalence"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_116_custom_autograd.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _box(self, ax, xy, wh, label, face="#e3f2fd", edge="#1565c0") -> None:
        """One rounded box with centered text (a diagram building block)."""
        box = FancyBboxPatch(
            xy, wh[0], wh[1], boxstyle="round,pad=0.06",
            linewidth=1.4, edgecolor=edge, facecolor=face,
        )
        ax.add_patch(box)
        ax.text(xy[0] + wh[0] / 2, xy[1] + wh[1] / 2, label,
                ha="center", va="center", fontsize=7.5)

    def _panel_mechanism(self, fig, sub, lab: CustomAutogradLab) -> None:
        """Panel (a): forward, ctx memory, backward, and the grad arrows."""
        ax = fig.add_subplot(sub)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        self._box(ax, (0.4, 4.2), (1.9, 1.6), "x\n(leaf,\nrequires_grad)")
        self._box(ax, (3.9, 6.4), (2.4, 1.8),
                  "forward(ctx, x)\ndispense\nc * sqrt(x)")
        self._box(ax, (7.7, 4.2), (1.9, 1.6), "y\n(graph output,\ngrad_fn set)")
        self._box(ax, (3.9, 2.4), (2.4, 1.8),
                  "ctx\nsave_for_backward(x)\n(memory)",
                  face="#fff3e0", edge="#ef6c00")
        self._box(ax, (3.9, 0.3), (2.4, 1.6),
                  "backward(ctx,\ngrad_output)\n(refund slot)",
                  face="#e8f5e9", edge="#2e7d32")
        # forward path (blue, left to right)
        ax.annotate("", xy=(3.8, 7.3), xytext=(2.4, 5.4),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#1565c0"))
        ax.annotate("", xy=(7.6, 5.2), xytext=(6.4, 7.0),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#1565c0"))
        ax.text(2.35, 6.9, "apply()", fontsize=7, color="#1565c0",
                fontweight="bold")
        # forward stores into ctx (dashed)
        ax.annotate("", xy=(5.1, 4.3), xytext=(5.1, 6.3),
                    arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                    linestyle="dashed", color="#ef6c00"))
        ax.text(5.25, 5.2, "stores x", fontsize=7, color="#ef6c00")
        # backward path (red, right to left)
        ax.annotate("", xy=(6.3, 3.4), xytext=(7.9, 4.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#c62828"))
        ax.annotate("", xy=(2.3, 4.4), xytext=(3.8, 2.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#c62828"))
        ax.text(7.6, 3.9, "grad_output\n= dL/dy arrives",
                fontsize=7, color="#c62828", ha="center")
        ax.text(2.0, 3.3, "grad_x = grad_output\n* c/(2*sqrt(x))\ndeposited to x.grad",
                fontsize=7, color="#c62828", ha="center")
        ax.set_title("(a) mechanism: forward, ctx memory, backward",
                     fontsize=9)

    # ------------------------------------------------------------------
    def _panel_chain(self, fig, sub, lab: CustomAutogradLab) -> None:
        """Panel (b): the worked chain x -> y -> L with the 2 flowing back."""
        ax = fig.add_subplot(sub)
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        self._box(ax, (0.3, 5.6), (2.4, 1.8), "x\n[1, 4, 9]")
        self._box(ax, (3.8, 5.6), (2.4, 1.8),
                  "y = c*sqrt(x)\n[2, 4, 6]")
        self._box(ax, (7.3, 5.6), (2.4, 1.8), "L = sum(2*y)\n= 24")
        # forward arrows
        ax.annotate("", xy=(3.7, 6.9), xytext=(2.8, 6.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#1565c0"))
        ax.annotate("", xy=(7.2, 6.9), xytext=(6.3, 6.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                    color="#1565c0"))
        ax.text(3.25, 7.3, "forward", fontsize=7, color="#1565c0",
                ha="center")
        ax.text(6.75, 7.3, "forward", fontsize=7, color="#1565c0",
                ha="center")
        # backward arrows (red, right to left)
        ax.annotate("", xy=(6.3, 5.9), xytext=(7.2, 5.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.8,
                                    color="#c62828"))
        ax.annotate("", xy=(2.8, 5.9), xytext=(3.7, 5.9),
                    arrowprops=dict(arrowstyle="->", linewidth=1.8,
                                    color="#c62828"))
        ax.text(6.75, 5.3, "backward:\ngrad_output = 2\n(= dL/dy) arrives",
                fontsize=7, color="#c62828", ha="center")
        ax.text(3.25, 4.5, "backward:\ngrad_x = 2 * c/(2*sqrt(x))\n= [2.0, 1.0, 0.67]",
                fontsize=7, color="#c62828", ha="center")
        ax.text(5.0, 2.2,
                "backward RECEIVES dL/dy and multiplies by the local\n"
                "derivative — the multiplier 2 you typed is what arrives",
                fontsize=7.5, ha="center",
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#f5f5f5",
                          edgecolor="#9e9e9e"))
        ax.set_title("(b) worked chain: the 2 flows back", fontsize=9)

    # ------------------------------------------------------------------
    def _panel_curves(self, fig, sub, lab: CustomAutogradLab) -> None:
        """Panel (c): custom vs built-in forward and gradient overlays."""
        ax = fig.add_subplot(sub)
        x = torch.linspace(0.25, 16.0, 120)
        custom_forward = ScaledSqrt.apply(x, lab.c).detach()
        builtin_forward = lab.c * torch.sqrt(x)
        leaf = x.clone().requires_grad_(True)
        (custom_grad,) = torch.autograd.grad(
            ScaledSqrt.apply(leaf, lab.c).sum(), leaf
        )
        ax.plot(x.tolist(), custom_forward.tolist(), color="#4C72B0",
                linewidth=2.0, label="custom forward c*sqrt(x)")
        ax.plot(x.tolist(), builtin_forward.tolist(), color="#4C72B0",
                linestyle="--", linewidth=1.4, alpha=0.85,
                label="built-in forward (torch.sqrt)")
        ax.plot(x.tolist(), custom_grad.tolist(), color="#DD8452",
                linewidth=2.0, label="custom gradient c/(2*sqrt(x))")
        ref = x.clone().requires_grad_(True)
        (builtin_grad,) = torch.autograd.grad(
            (lab.c * torch.sqrt(ref)).sum(), ref
        )
        ax.plot(x.tolist(), builtin_grad.tolist(), color="#DD8452",
                linestyle="--", linewidth=1.4, alpha=0.85,
                label="built-in gradient (autograd)")
        ax.set_xlabel("x")
        ax.set_ylabel("value")
        ax.set_title("(c) outcome: custom == built-in, forward and gradient",
                     fontsize=9)
        # Legend kept outside the plot area so the curves stay visible.
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.8)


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
    section("SECTION A — HAPPY PATH: the custom machine, checked every way")
    lab = CustomAutogradLab(c=2.0)
    x = torch.tensor([1.0, 4.0, 9.0, 16.0])

    forward = lab.check_forward(x)
    print(f"forward: custom {forward['custom'].tolist()} vs built-in "
          f"{forward['builtin'].tolist()} -> allclose {forward['matches']}")
    grads = lab.check_gradients(x)
    print(f"refund: custom {grads['custom_grad'].tolist()} vs analytic "
          f"{grads['analytic_grad'].tolist()} (allclose "
          f"{grads['matches_analytic']}) vs torch's own "
          f"{grads['builtin_grad'].tolist()} (allclose "
          f"{grads['matches_builtin']})")
    roundtrip = lab.saved_tensors_roundtrip(x)
    print(f"ctx memory: saved tensor round-trips into backward "
          f"({roundtrip['roundtrip']}); needs_input_grad "
          f"{roundtrip['needs_input_grad']} (c's slot is None)")
    chain = lab.worked_chain(x)
    print(f"worked chain L = sum(2*y): backward RECEIVED grad_output "
          f"{chain['received_grad_output'].tolist()} (all 2s: "
          f"{chain['received_is_two']}); x.grad "
          f"{chain['x_grad'].tolist()} == analytic "
          f"{chain['analytic_dLdx'].tolist()} == built-in "
          f"{chain['builtin_x_grad'].tolist()}")
    leaky = lab.check_leaky_relu(
        torch.tensor([-3.0, -0.5, 0.0, 0.5, 3.0])
    )
    print(f"custom LeakyReLU: forward match {leaky['forward_matches']}, "
          f"backward match {leaky['grad_matches']} (vs torch's built-in, "
          f"incl. x = 0 where torch uses the slope)")
    doors = lab.apply_vs_forward(x)
    print(f"door rule: apply() -> node {doors['apply_node']}, refund "
          f"fired {doors['refund_fired']}; raw ctx-call: "
          f"{doors['ctx_using_raw_error']}")
    print(f"        raw kernel-style call: requires_grad "
          f"{doors['kernel_raw_requires_grad']}; downstream backward: "
          f"{doors['kernel_raw_backward_error']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CustomAutogradLabEdgeCases()
    print(f"[missing value   ] {edges.scenario_missing_value()}")
    print(f"[empty input     ] {edges.scenario_empty_input()}")
    print(f"[wrong type      ] {edges.scenario_wrong_type()}")
    print(f"[extreme value   ] {edges.scenario_extreme_value()}")
    print(f"[x = 0           ] {edges.scenario_zero_input()}")
    print(f"[x < 0           ] {edges.scenario_negative_input()}")
    print(f"[detached input  ] {edges.scenario_detached_input()}")
    print(f"[wrong arity     ] {edges.scenario_wrong_arity()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CustomAutogradLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = CustomAutogradLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the dispense equals the specification --------------------------
    assert forward["matches"], "custom forward must equal c * torch.sqrt(x)"
    assert torch.allclose(forward["custom"],
                          torch.tensor([2.0, 4.0, 6.0, 8.0]))
    # --- the refund equals calculus, two ways ----------------------------
    assert grads["matches_analytic"], "refund must equal c/(2*sqrt(x))"
    assert grads["matches_builtin"], "refund must equal torch's own path"
    assert torch.allclose(grads["custom_grad"],
                          torch.tensor([1.0, 0.5, 1.0 / 3.0, 0.25]), atol=1e-6)
    # --- the ctx memory round-trips ---------------------------------------
    assert roundtrip["roundtrip"], "saved tensor must arrive in backward"
    assert roundtrip["needs_input_grad"] == (True, False)
    # --- the chain: grad_output IS dL/dy -----------------------------------
    assert chain["received_is_two"], "backward must receive exactly 2"
    assert torch.equal(chain["received_grad_output"],
                      torch.full_like(chain["received_grad_output"], 2.0))
    assert torch.allclose(chain["x_grad"], chain["analytic_dLdx"], atol=1e-6)
    assert torch.allclose(chain["x_grad"], chain["builtin_x_grad"], atol=1e-6)
    # --- the LeakyReLU matches torch, including x = 0 ----------------------
    assert leaky["forward_matches"] and leaky["grad_matches"]
    # --- the door rule ------------------------------------------------------
    assert doors["apply_node"] == "ScaledSqrtBackward"
    assert doors["apply_requires_grad"] and doors["refund_fired"]
    assert "save_for_backward" in doors["ctx_using_raw_error"]
    assert "caught AttributeError" in doors["ctx_using_raw_error"]
    assert doors["kernel_raw_requires_grad"] is False
    assert "does not require grad" in doors["kernel_raw_backward_error"]
    # --- the walkthrough's claims ---------------------------------------------
    assert walked["node"] == "ScaledSqrtBackward"
    assert walked["roundtrip"] and walked["received_is_two"]
    assert walked["grad_matches_analytic"] and walked["grad_matches_builtin"]
    assert walked["ctx_using_raw_error"] == doors["ctx_using_raw_error"]
    assert walked["kernel_raw_requires_grad"] is False
    assert walked["arity_error_raised"], "the arity error must be shown"
    # --- edge scenarios returned their documented lines ------------------------
    assert "caught TypeError" in edges.scenario_missing_value()
    assert "legal on this build" in edges.scenario_empty_input()
    wrong_type = edges.scenario_wrong_type()
    assert "lab guard TypeError" in wrong_type
    assert "'list' object has no attribute" in wrong_type
    assert "cannot require grad" in wrong_type
    assert "both refunds finite" in edges.scenario_extreme_value()
    zero = edges.scenario_zero_input()
    assert "refund inf (isinf True)" in zero
    assert "torch's own sqrt refund is also inf (isinf True)" in zero
    negative = edges.scenario_negative_input()
    assert "NaN everywhere, no exception" in negative
    detached = edges.scenario_detached_input()
    assert "needs_input_grad (False, False)" in detached
    assert "does not require grad" in detached
    assert "detached .grad None" in detached
    arity = edges.scenario_wrong_arity()
    assert "incorrect number of gradients" in arity
    assert "(expected 1, got 2)" in arity
    # --- the guards fire before any tensor is touched -----------------------------
    try:
        CustomAutogradLab(c=0.0)
        raise AssertionError("c=0 accepted")
    except ValueError:
        pass
    try:
        CustomAutogradLab(negative_slope=1.5)
        raise AssertionError("slope 1.5 accepted")
    except ValueError:
        pass
    try:
        lab.check_forward(torch.tensor([1, 4], dtype=torch.int32))
        raise AssertionError("int tensor accepted")
    except TypeError:
        pass
    # --- figure exists -----------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 116 verified")


if __name__ == "__main__":
    main()
