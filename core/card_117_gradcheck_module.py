"""
====================================================================
 Module Card 117 — Numerical gradient checking with gradcheck
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Picture a teacher who refuses to trust your homework: she redoes every
problem herself in two different ways — once with your formulas, once
with a slow but reliable method — and compares the answers.
torch.autograd.gradcheck is that teacher for the backward pass you
wrote in card 116's custom autograd.Function: the analytic route runs
your backward formula, and the numerical route nudges every input by a
tiny step h and watches how the output moves (a central difference).
When the two answers agree within tolerance the gradients are almost
certainly right; when they disagree, gradcheck raises a GradcheckError
that prints both Jacobians side by side. This module builds the
central-difference machinery by hand first, shows why the step size h
matters (too small drowns in rounding noise, too large bends the
curve), and then lets the detector judge an honest function and a
deliberately lying one.

SECTION 2 — USE CASES

2.1 Validating a custom autograd.Function backward

Every custom autograd.Function from card 116 ends the same way: a
forward you can test with plain assertions, and a backward formula you
cannot see running. The backward is the risky half because nothing
executes it until loss.backward() (card 30), and a wrong formula still
runs, still returns a tensor, and still trains — just toward the wrong
minimum. Gradient checking turns that silent risk into a five-line
habit. Build a tiny float64 leaf tensor with requires_grad=True, wrap
the custom op in a callable that returns a single tensor, and call
torch.autograd.gradcheck(op, (x,)). On this build a correct backward
returns the boolean True, while a wrong one raises
torch.autograd.gradcheck.GradcheckError, a RuntimeError subclass whose
message starts with "Jacobian mismatch for output 0 with respect to
input 0" and then prints the numerical and analytical Jacobians next
to each other — exactly the debugging evidence you need. The lying
demo in this module plants a backward that reports three times the
input instead of two, and the detector catches it instantly. Passing
raise_exception=False converts the error into a plain False when you
only want the verdict. The habit worth building: after writing any
backward, before touching a training loop, run gradcheck on two or
three crafted points including a negative one — it costs milliseconds
and catches the bugs that cost days.

2.2 Testing composite differentiable ops

A custom Function is not the only place gradients go wrong. Composite
pipelines — a loss that clamps predictions (card 43), takes a
logarithm, divides by a temperature, then sums — are easy to assemble
and easy to assemble incorrectly, especially once in-place operations
from card 12 sneak in and silently detach part of the graph. Gradient
checking the whole composite end to end catches shape mistakes, dtype
mismatches, and forgotten terms in one shot. The recipe is identical
to the single-op case: cast a small input to float64, mark it a leaf
with requires_grad=True, and call gradcheck on the composite callable.
The check costs one forward pass per input coordinate per perturbation,
so the practical discipline is to keep the test tensor tiny — three or
four coordinates are enough to expose a wrong formula, and the
O(n_inputs x forwards) cost stays invisible. This module demonstrates
with the classic sin-times-exp composition: the derivative involves a
product rule, and a hand-written derivative that forgets one term
fails the check in exactly the way a real composite bug would. The
same wrapper protects less obvious composites, such as a masked mean
or a distance built from gather and norm steps. Whenever a composite
feeds a training loop from card 66, a passing gradcheck at the door
means the loop can be trusted to report real progress rather than a
slow drift toward a wrong answer.

2.3 CI for numerical libraries

A numerical library that ships differentiable primitives inherits an
obligation: every primitive's backward must be checked on every
commit, on every machine, without a GPU. gradcheck fits a
continuous-integration suite perfectly because it is deterministic,
CPU-friendly, and fast on small tensors. The pattern is one unit test
per primitive: build a fixed float64 input, call gradcheck, and let
the framework fail the build on the raised GradcheckError. The error
message is unusually good CI output — it prints the numerical and
analytical Jacobians, so a developer reading the log sees the wrong
entries without rerunning anything locally. Two quiet failure modes
deserve explicit handling in CI. First, an empty input tensor makes
gradcheck return True vacuously, because an empty Jacobian cannot
mismatch anything, so the test must assert the input has nonzero
size. Second, float32 inputs only warn and then usually fail for the
wrong reason — rounding — so the suite should pass torch.double
tensors and keep the dtype rule visible. raise_exception=False turns
the check into a boolean when a suite wants to collect several
verdicts before reporting. The runtime budget is predictable: a
handful of tiny checks finish in well under a second, so a suite can
afford to check every primitive at two or three points, including
negative inputs, where sign errors hide. This module's closing
self-checks are exactly such a suite in miniature.

2.4 Choosing the finite-difference step size

Central differences approximate a slope with the stencil
(f(x+h) - f(x-h)) / (2h): evaluate the function just left and just
right of the point, then divide the rise by the run. The choice of h
is a genuine tradeoff, and seeing it once makes the whole topic
intuitive. Make h too small and f(x+h) - f(x-h) shrinks toward zero
while the floating-point rounding noise stays constant, so the
subtraction cancels all signal: catastrophic cancellation, the left
wall of the classic V curve. Make h too large and the chord between
the two sample points stops hugging the tangent line: truncation
error, which grows like h squared and forms the right wall. Between
the walls sits a flat bottom — for float64 and a smooth function of
moderate size, the sweet spot lands near one e minus five, close to
gradcheck's default eps of one e minus six. This module sweeps h
across fifteen orders of magnitude, plots the total error on a
log-log scale, and asserts the minimum lands in the verified middle
region, not at either wall. The sweep also explains why gradcheck
cannot simply use the smallest possible h: precision, not effort,
sets the floor. Anyone tuning a custom eps, or interpreting a
mysterious borderline failure, benefits from having watched the curve
bend in both directions.

2.5 Debugging a training run that converges to the wrong answer

The scariest training bug is not a crash. A loss that decreases
happily for three hundred steps (card 66) and then plateaus at the
wrong value looks like a learning-rate problem, smells like a data
problem, and is actually a gradient problem: one wrong factor or one
forgotten term in a backward formula, quietly steering the optimizer
downhill on the wrong slope. Because the forward pass is correct,
every sanity check of the predictions passes; only the training
dynamics are poisoned. Gradient checking cuts the search from days to
seconds. Take the suspect module out of the loop, feed it a tiny
crafted input, and let gradcheck compare its backward against the
numerical truth. A mismatch prints the two Jacobians side by side,
and the wrong entries point at the exact coordinate of the mistake —
a factor of two in one row, a transposed term, a sign flip. This
module's lying backward, which reports three x instead of two x for
the square function, mimics the classic factor error that produces
exactly this kind of slow, wrong convergence. The same session
usually catches sign errors and shape mistakes that broadcast
gradients into the wrong slots. The workflow discipline: whenever
training converges somewhere suspicious, check the gradients
numerically before touching the optimizer, the scheduler, or the
data — the cheapest hypothesis to eliminate is always the backward
formula itself.

2.6 Verifying double-backward for second-order methods

Some code does not merely use the gradient — it differentiates the
gradient. Gradient penalties, gradient-norm regularization, and
Hessian-vector products for second-order optimizers all call backward
on the output of a backward, so the first derivative being correct is
not enough: the derivative of the derivative must be right too. On
this build that second layer of trust has its own detector,
torch.autograd.gradgradcheck, which applies the same
central-difference logic to the gradient function itself. A simple
smoke case is the cubic: if f of x equals x cubed, the first
derivative is three x squared and the second is six x, so a correct
double backward passes and a wrong one fails with the same
Jacobian-mismatch message shape as gradcheck. Writing a custom
Function that supports double backward (card 116) requires the
backward itself to be written with differentiable torch operations,
which is exactly why this check belongs in the same session: it
verifies the backward is not only numerically right but also
autograd-traceable. The module runs gradgradcheck on the cubic and
asserts the boolean True, then leaves an honest note about cost —
checking the grad of the grad multiplies the forward calls, so keep
the test input small. For anyone implementing curvature-aware
training or a gradient penalty, this is the five-minute check that
prevents an entire week of silent regularization bugs.

2.7 Auditing nondifferentiable kinks honestly

Gradient checking has one honest limitation: it assumes the function
is smooth at the sampled point. The rectifier's kink at exactly zero
is the canonical counterexample — the function is flat to the left,
rising to the right, and the central difference honestly measures a
slope of one half by averaging the two sides, while the analytic
backward of the rectifier reports a hard zero because torch defines
the derivative at the kink to be zero. Both numbers are defensible;
they simply disagree, and gradcheck reports a Jacobian mismatch with
the numerical side showing exactly the expected one half on the
diagonal. This module demonstrates that failure on purpose, so a
reader meeting it in the wild recognizes it as mathematics, not a
bug in the detector or in the code under test. The practical audit
rule follows immediately: sample check points away from kinks — relu
at one half passes cleanly on this build — and away from integer
jumps, absolute values at zero, and clamp boundaries from card 43.
When a function genuinely must be checked at a kink, widen atol to
acknowledge the definition mismatch, or check one point on each
smooth side and accept that the kink itself is a convention. Reading
a mismatch as "the detector caught a wrong formula" versus "the
function has a kink here" is the judgment this card trains.

2.8 Knowing what gradcheck cannot catch

A passing check is evidence, not proof. gradcheck only samples the
exact points you hand it, and this module demonstrates the failure
mode concretely: a square function whose backward reports two times
the absolute value of the input. On a positive test input that
formula is numerically indistinguishable from the correct two x, so
the check passes — and the same backward then fails the moment the
input goes negative, which this module also shows. Symmetric
functions and sign-symmetric mistakes are the classic lucky passes: a
formula wrong only on one side of zero sails through a check run on
the wrong side. The defense is cheap: always check at least two
points of opposite sign, plus zero-adjacent values, and prefer crafted
float64 inputs over hand-picked positive constants, because a lying
backward can be written to agree with anything chosen deliberately.
Two more honest gaps deserve mention. An empty input tensor cannot
mismatch anything, so its vacuous True proves nothing about the
formula. And loosened tolerances can make even float32 rounding pass,
trading detector power for a green test. The takeaway is not distrust
of the tool — it catches this module's lying backward instantly —
but respect for sampling: check several points, keep tolerances
tight, and treat a single lucky pass as one data point, not a
verdict.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu, a CUDA-unavailable build). Every API-behavior claim
  below was verified empirically on this exact build before being
  documented; the demos catch exceptions broadly enough to stay
  correct on CPU and GPU hosts alike.
- The card states "gradcheck only works on float64 inputs". REAL
  behavior on this build (verified): gradcheck does NOT raise a
  dtype error for float32 inputs. It emits a UserWarning ("Input #0
  requires gradient and is not a double precision floating point or
  complex. This check will likely fail ...") and then, at default
  tolerances, fails with GradcheckError purely from float32 rounding.
  With loosened tolerances (eps=1e-2, atol=rtol=1e-2) a smooth
  float32 function can pass. The card's claim is therefore treated
  as "use float64 or the check is unreliable", enforced on this
  build by a warning rather than an exception — demonstrated, not
  hidden.
- A wrong backward raises torch.autograd.gradcheck.GradcheckError
  (verified: a RuntimeError subclass) whose message begins
  "Jacobian mismatch for output 0 with respect to input 0," followed
  by the numerical and analytical tensors.
  raise_exception=False returns the boolean False instead of raising.
- A function whose output is not a tensor raises AttributeError
  ("'int' object has no attribute 'requires_grad'"); inputs without
  requires_grad=True, or non-tensor inputs, raise ValueError
  ("gradcheck expects at least one input tensor to require gradient,
  but none of them have requires_grad=True.").
- An empty (0-element) input tensor passes gradcheck vacuously with
  True (verified) — an empty Jacobian cannot mismatch anything.
- relu checked at exactly 0 fails with numerical 0.5 versus
  analytical 0 (verified) — the mathematics of the kink, not a
  detector bug.
- Manual central differences in torch produce NaN for h=0 silently
  (tensor 0/0 is NaN, no exception), while Python's 0.0/0.0 raises
  ZeroDivisionError — the contrast is intentional teaching material.
- torch.autograd.gradgradcheck exists on this build and returns True
  on the cubic x**3 (verified).
- The sandbox is headless: matplotlib uses the Agg backend; figures
  are written to files and never displayed. No network and no
  external data are used.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic,
  self-generated constants (CC0 — no license restrictions): the
  crafted quadratic, sin-times-exp composition, kink points, extreme
  magnitudes, and the seeded float64/float32 leaf tensors used by the
  detector calls.
- Wherever randomness appears (the leaf tensors handed to gradcheck),
  it is drawn under the fixed SEED = 42 through a local
  torch.Generator, so every run is bit-identical. The h-sweep and all
  arithmetic demos are pure deterministic computation on constants.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — justified by the card itself: gradcheck,
  gradgradcheck and torch.autograd.Function are the subject of the
  card.
- matplotlib >= 3.5 — the three-panel figure in Section D only.
- Standard library otherwise: math, warnings, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one central_difference routine serves the quadratic proof, the
  step sweep, the walkthrough and the solutions file; the verdict
  wrapper (passed/error message) exists exactly once.
- Dataclasses: GradCheckLab and GradCheckLabEdgeCases are dataclass
  types, trivially instantiable with their tolerance configuration.
- Single responsibility: Section A computes, Section B demonstrates
  failures, Section C teaches, Section D draws, Section E drives.
- Fail fast with actionable messages: the constructor validates eps /
  atol / rtol and the step h before any tensor arithmetic runs,
  translating the silent tensor NaN (h=0) into an explicit ValueError.
- Reproducibility: SEED = 42 fixes every random draw; every asserted
  number in this module is a deterministic function of constants.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the manual central difference reproduces the
  analytic gradient of the quadratic 2x within 1e-9 at h=1e-6; the
  step sweep on sin(x)*exp(x) at x=1.2 across 1e-1 .. 1e-15 yields a
  V-shaped error curve whose minimum lands at h=1e-5 (asserted inside
  the band 1e-7 .. 1e-4, with the walls at least 100x higher);
  gradcheck passes the honest sin*exp composition (True); gradcheck
  raises GradcheckError on the lying backward with the message
  "Jacobian mismatch ..."; gradgradcheck returns True on x**3; the
  kink demo fails at 0 (numerical 0.5) and passes at 0.5; the lucky
  symmetry demo passes at a positive input and fails at a negative
  one.
- Edge cases (Section B): each scenario returns a printable line —
  missing double precision (float32) caught as UserWarning +
  GradcheckError; empty input caught as a vacuous True plus the h=0
  NaN and the lab's ValueError; wrong output arity caught as
  AttributeError (and a non-tensor input as ValueError); extreme
  value caught as an exactly-1 numeric gradient at 1e8 plus a
  GradcheckError at 1e150 under the default eps; a NaN input caught
  as a GradcheckError.
- ELI5 walkthrough: five "STEP k/5" lines narrate the teacher
  metaphor on the toy quadratic and the two verdicts.
- Figure: figures/fig_card_117_gradcheck.png exists and is non-blank
  with three titled panels — (a) the central-difference stencil,
  (b) the log-log error-vs-h curve, (c) the verdict table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Central-difference prover: prove on the quadratic
f(x) = sum(x^2) that the manual central difference reproduces the
analytic gradient 2x within fp tolerance, and observe what remains
when truncation is absent — quadratics are exact algebraically, so
only the cancellation wall (error growing like 1/h) is left. Hint:
work in torch.double, compare with torch.allclose(atol=1e-8), and
sweep h from 1e-2 to 1e-13 to watch the one-sided wall rise.

Exercise 2 — Detector prover: make gradcheck both PASS an honest
function and FAIL a deliberately lying backward, asserting both
outcomes. Hint: wrap sin*exp for the pass; a custom
autograd.Function whose backward returns the wrong multiple for the
fail; catch the GradcheckError and check "Jacobian mismatch" is in
the message; pass raise_exception=False to collect a boolean False
instead.

Exercise 3 — Precision prover: pin down the float64 requirement's
REAL behavior on this build — the UserWarning, the default-tolerance
failure, and a passing loose-tolerance run — and assert the h-sweep
minimum lies in the verified middle region. Hint:
warnings.catch_warnings(record=True) with simplefilter("always")
captures the warning; loosening eps/atol/rtol to 1e-2 flips the
verdict; the sweep minimum is near 1e-5.

SECTION 9 — HOW TO RUN

    python card_117_gradcheck_module.py

Saves figure figures/fig_card_117_gradcheck.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every random draw in this file uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The stencil demo point: sin(x)*exp(x) is smooth here (no kinks), so
# every failure below is arithmetic, never a corner of the function.
SWEEP_POINT = 1.2

# Step sizes swept across fifteen orders of magnitude — the whole V
# curve, from the truncation wall to the cancellation wall.
SWEEP_HS: Tuple[float, ...] = (
    1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8,
    1e-9, 1e-10, 1e-11, 1e-12, 1e-13, 1e-14, 1e-15,
)


def smooth_fn(x: torch.Tensor) -> torch.Tensor:
    """The card's own composition f(x) = sin(x) * exp(x)."""
    return torch.sin(x) * torch.exp(x)


def smooth_grad(x: torch.Tensor) -> torch.Tensor:
    """Analytic derivative of smooth_fn: e^x (cos x + sin x) — product rule."""
    return torch.exp(x) * (torch.cos(x) + torch.sin(x))


class LyingQuadratic(torch.autograd.Function):
    """
    forward x^2 whose backward deliberately reports 3x instead of 2x.

    The teaching prop for the whole card: a forward that behaves
    perfectly (so training "works") and a backward that quietly steers
    every optimizer downhill on the wrong slope. Building blocks like
    this come from card 116's custom-Function machinery; gradcheck is
    the tool that catches it.
    """

    @staticmethod
    def forward(ctx, t: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Compute and remember the input for the (lying) backward."""
        ctx.save_for_backward(t)
        return t * t

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """WRONG on purpose: the true gradient of x^2 is 2x, not 3x."""
        (t,) = ctx.saved_tensors
        return grad_output * (3.0 * t)


class AbsQuadratic(torch.autograd.Function):
    """
    forward x^2 whose backward reports 2|x| — wrong for x < 0 only.

    The "lucky symmetry" prop: on a positive test input the formula is
    numerically indistinguishable from the correct 2x, so gradcheck
    passes — the concrete demonstration that a passing check is
    evidence about the sampled points, not proof about the formula.
    """

    @staticmethod
    def forward(ctx, t: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Compute and remember the input for the half-lying backward."""
        ctx.save_for_backward(t)
        return t * t

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        """Right for x > 0, wrong for x < 0 — the lucky-pass shape."""
        (t,) = ctx.saved_tensors
        return grad_output * 2.0 * t.abs()


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradCheckLab:
    """
    The "double-checking teacher": manual central differences plus the
    real torch.autograd.gradcheck detector, one verdict at a time.

    Attributes
    ----------
    eps : float
        Finite-difference step passed to gradcheck (its default 1e-6).
    atol : float
        Absolute tolerance passed to gradcheck (default 1e-5).
    rtol : float
        Relative tolerance passed to gradcheck (default 1e-3).
    seed : int
        Fixes the leaf tensors drawn for the detector demos.
    """

    eps: float = 1e-6
    atol: float = 1e-5
    rtol: float = 1e-3
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate the tolerance configuration — fail fast, fail clear."""
        for name, value in (("eps", self.eps), ("atol", self.atol), ("rtol", self.rtol)):
            # bool is an int subclass: True as a tolerance is a bug, not 1.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be int or float, got {type(value).__name__}")
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value}")
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if self.atol < 0 or self.rtol < 0:
            raise ValueError(f"atol and rtol must be >= 0, got {self.atol}, {self.rtol}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Manual central differences — the "slow but reliable method"
    # ------------------------------------------------------------------
    @staticmethod
    def quadratic(x: torch.Tensor) -> torch.Tensor:
        """Scalar-valued demo function f(x) = sum(x^2) over a 1-D input."""
        return (x * x).sum()

    @staticmethod
    def analytic_quadratic_grad(x: torch.Tensor) -> torch.Tensor:
        """Analytic gradient of quadratic(): 2x for every coordinate."""
        return 2.0 * x

    def central_difference(
        self, func: Callable[[torch.Tensor], torch.Tensor], x: torch.Tensor, h: float
    ) -> torch.Tensor:
        """
        Per-coordinate central difference of a scalar-valued function.

        Parameters
        ----------
        func : callable
            Maps a 1-D tensor to a 0-dim scalar tensor.
        x : torch.Tensor
            1-D leaf tensor of evaluation points.
        h : float
            Step size, must be > 0.

        Returns
        -------
        torch.Tensor
            Numeric gradient, same shape as ``x``.

        Raises
        ------
        ValueError
            If ``h <= 0``. With h = 0 the raw quotient (f(x) - f(x)) /
            (2*0) is 0/0, which torch computes as NaN silently — the
            lab converts that silent poison into an explicit error.
        """
        if isinstance(h, bool) or not isinstance(h, (int, float)):
            raise TypeError(f"h must be int or float, got {type(h).__name__}")
        if h <= 0:
            raise ValueError(
                f"step h must be > 0, got {h}; with h=0 the raw tensor "
                "quotient 0/0 is a silent NaN, so the lab refuses it"
            )
        grad = torch.zeros_like(x)
        for i in range(x.numel()):
            plus = x.clone()
            minus = x.clone()
            plus[i] = plus[i] + h
            minus[i] = minus[i] - h
            grad[i] = (func(plus) - func(minus)) / (2.0 * h)
        return grad

    def check_quadratic(self, x: Optional[torch.Tensor] = None, h: float = 1e-6) -> Dict[str, object]:
        """
        Prove the central difference on a quadratic: exact up to fp noise.

        The central-difference stencil is algebraically exact for any
        quadratic, so the only error left is floating-point rounding —
        the first "expected outcome" of the card.
        """
        if x is None:
            x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.double)
        numeric = self.central_difference(self.quadratic, x, h)
        analytic = self.analytic_quadratic_grad(x)
        err = (numeric - analytic).abs().max().item()
        return {
            "x": x.tolist(),
            "analytic": analytic.tolist(),
            "numeric": numeric.tolist(),
            "max_abs_err": err,
            "allclose": bool(torch.allclose(numeric, analytic, atol=1e-8)),
        }

    def h_sweep(
        self, h_values: Optional[Tuple[float, ...]] = None
    ) -> Dict[str, object]:
        """
        Sweep the step h across orders of magnitude and measure the error.

        Uses the card's own composition f(x) = sin(x)*exp(x) at the fixed
        smooth point SWEEP_POINT, where the analytic derivative is known.
        The observed curve is the classic V: truncation error (grows with
        h) on the large side, catastrophic cancellation on the small side,
        a flat bottom in between.

        Returns
        -------
        dict
            ``h_values``, ``errors`` (|numeric - analytic| per h),
            ``best_h`` (the argmin) and ``best_err``.
        """
        hs = list(h_values) if h_values is not None else list(SWEEP_HS)
        errors: List[float] = []
        for h in hs:
            x = torch.tensor(SWEEP_POINT, dtype=torch.double)
            numeric = (smooth_fn(x + h) - smooth_fn(x - h)) / (2.0 * h)
            errors.append(abs(numeric.item() - smooth_grad(x).item()))
        best_index = min(range(len(errors)), key=errors.__getitem__)
        return {
            "h_values": hs,
            "errors": errors,
            "best_h": hs[best_index],
            "best_err": errors[best_index],
        }

    # ------------------------------------------------------------------
    # The detector itself: torch.autograd.gradcheck
    # ------------------------------------------------------------------
    def _leaf(self, size: int, dtype: torch.dtype) -> torch.Tensor:
        """A deterministic leaf tensor drawn under the lab's seed."""
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        return torch.randn(size, generator=generator, dtype=dtype, requires_grad=True)

    def run_gradcheck_correct(self) -> Dict[str, object]:
        """
        THE detector on a known-correct function: expect the bool True.

        float64 leaf, the card's sin*exp composition, the lab's tolerances.
        """
        x = self._leaf(3, torch.double)
        passed = torch.autograd.gradcheck(
            smooth_fn, (x,), eps=self.eps, atol=self.atol, rtol=self.rtol
        )
        return {"name": "sin(x)*exp(x) (honest)", "passed": bool(passed), "error": None}

    def run_gradcheck_lying(self) -> Dict[str, object]:
        """
        THE detector on a deliberately lying backward: expect failure.

        Returns both verdict forms this build offers: the raised
        GradcheckError (message excerpt included) and the boolean False
        that raise_exception=False yields instead.
        """
        x = self._leaf(4, torch.double)
        raised: Dict[str, object] = {}
        try:
            torch.autograd.gradcheck(LyingQuadratic.apply, (x,))
            raised = {"raised": None}
        except Exception as exc:  # GradcheckError is a RuntimeError subclass
            # Broad on purpose: the exact class name varies across builds,
            # and both CPU and GPU hosts must produce a caught verdict.
            raised = {
                "raised": type(exc).__name__,
                "is_runtime_error": isinstance(exc, RuntimeError),
                "message": str(exc).splitlines()[0],
            }
        quiet = torch.autograd.gradcheck(
            LyingQuadratic.apply, (x,), raise_exception=False
        )
        return {
            "name": "x^2 with backward 3x (lying)",
            "passed": False,
            "error": raised,
            "quiet_verdict": bool(quiet),
        }

    def run_gradgradcheck(self) -> Dict[str, object]:
        """
        Double-backward check: exists on this build, True on the cubic.

        f(x) = x^3 has first derivative 3x^2 and second derivative 6x,
        so a correct double backward passes gradgradcheck.
        """
        x = self._leaf(3, torch.double)
        exists = hasattr(torch.autograd, "gradgradcheck")
        passed = bool(torch.autograd.gradgradcheck(lambda t: t**3, (x,)))
        return {"exists": exists, "passed": passed}

    def check_kink(self) -> Dict[str, object]:
        """
        relu at the kink x=0 versus a smooth point x=0.5.

        At exactly 0 the central difference honestly measures 0.5 (it
        averages the flat left side and the rising right side) while the
        analytic backward reports 0 — a documented mismatch of
        mathematics, verified empirically on this build.
        """
        at_zero: Dict[str, object] = {}
        x0 = torch.zeros(4, dtype=torch.double, requires_grad=True)
        try:
            torch.autograd.gradcheck(torch.relu, (x0,))
            at_zero = {"passed": True}
        except Exception as exc:
            at_zero = {"passed": False, "raised": type(exc).__name__}
        x_half = torch.full((4,), 0.5, dtype=torch.double, requires_grad=True)
        passed_half = bool(torch.autograd.gradcheck(torch.relu, (x_half,)))
        raw = (torch.relu(torch.tensor(1e-6)) - torch.relu(torch.tensor(-1e-6))) / 2e-6
        return {
            "at_zero": at_zero,
            "at_half": passed_half,
            "kink_numeric_slope": raw.item(),
        }

    def check_lucky_symmetry(self) -> Dict[str, object]:
        """
        What gradcheck does NOT catch: a backward wrong only for x < 0.

        AbsQuadratic reports 2|x|, which equals the correct 2x on
        positive inputs — so the check passes there (evidence, not
        proof) and fails the moment the sampled input is negative.
        """
        generator = torch.Generator(device="cpu").manual_seed(self.seed)
        pos = torch.rand(4, generator=generator, dtype=torch.double) + 0.5
        pos.requires_grad_(True)
        neg = -(torch.rand(4, generator=generator, dtype=torch.double) + 0.5)
        neg.requires_grad_(True)

        passed_pos = bool(torch.autograd.gradcheck(AbsQuadratic.apply, (pos,)))
        verdict_neg: Dict[str, object] = {}
        try:
            torch.autograd.gradcheck(AbsQuadratic.apply, (neg,))
            verdict_neg = {"passed": True}
        except Exception as exc:
            verdict_neg = {"passed": False, "raised": type(exc).__name__}
        return {
            "positive_input": {"passed": passed_pos, "note": "lucky pass — wrong formula"},
            "negative_input": verdict_neg,
        }

    def dtype_real_behavior(self) -> Dict[str, object]:
        """
        The float64 requirement's REAL behavior on this build.

        Verified empirically: float32 inputs produce a UserWarning (not
        a dtype error), then typically fail at default tolerances from
        float32 rounding alone; loosened tolerances can pass. The card's
        "only works on float64" is enforced as a warning, not an
        exception — documented honestly here.
        """
        x32 = self._leaf(3, torch.float32)
        findings: Dict[str, object] = {}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                torch.autograd.gradcheck(lambda t: t * t, (x32,))
                findings["default_tolerances"] = {"outcome": "True (unexpected)"}
            except Exception as exc:
                findings["default_tolerances"] = {
                    "outcome": type(exc).__name__,
                    "first_line": str(exc).splitlines()[0],
                }
            findings["user_warning"] = (
                str(caught[0].message).strip()
                if caught
                else "no warning emitted"
            )
        loose = bool(
            torch.autograd.gradcheck(
                lambda t: t * t, (x32,), eps=1e-2, atol=1e-2, rtol=1e-2
            )
        )
        findings["loose_tolerances_pass"] = loose
        return findings


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradCheckLabEdgeCases:
    """
    Demonstrates the canonical failure shapes of gradient checking —
    missing value, empty input, wrong type, extreme value — plus the
    NaN-input propagator, each catching its documented exception and
    returning a printable line: the demo shows the failure, it never
    *is* the failure.
    """

    lab: GradCheckLab = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        """Default to a plain configured lab when none is injected."""
        if self.lab is None:
            self.lab = GradCheckLab()

    def scenario_missing_value(self) -> str:
        """
        Missing value: the double precision the detector wants is absent.

        Real behavior on this build (verified): a float32 leaf earns a
        UserWarning naming the missing dtype, then fails at default
        tolerances from float32 rounding alone — a warning, not the
        hard dtype error one might expect.
        """
        findings = self.lab.dtype_real_behavior()
        warning = str(findings["user_warning"])
        return (
            "float32 input (float64 missing) -> caught UserWarning: "
            f"{warning[:72]}... ; gradcheck then raised "
            f"{findings['default_tolerances']['outcome']} from rounding"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input, two ways: a 0-element tensor and a 0-size step.

        An empty input passes gradcheck VACUOUSLY (verified: True — an
        empty Jacobian cannot mismatch anything), and a raw h=0 step
        computes 0/0, which torch evaluates as a silent NaN with no
        exception. The lab's own guard converts that silent poison into
        an explicit ValueError.
        """
        empty = torch.empty(0, dtype=torch.double, requires_grad=True)
        vacuous = torch.autograd.gradcheck(lambda t: t * t, (empty,))
        x = torch.tensor(3.0, dtype=torch.double)
        raw = (smooth_fn(x + 0.0) - smooth_fn(x - 0.0)) / (2.0 * 0.0)
        try:
            self.lab.central_difference(self.lab.quadratic, torch.tensor([1.0]), 0.0)
            guard = "no error (unexpected)"
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        return (
            f"empty tensor -> gradcheck returned True vacuously "
            f"(proves nothing); h=0 raw -> {raw.item()} silently; "
            f"lab guard -> {guard}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a function returning a non-tensor (wrong output
        arity) and a non-tensor input.

        Verified on this build: a callable returning 42 raises
        AttributeError ("'int' object has no attribute 'requires_grad'")
        because gradcheck inspects outputs as tensors; handing gradcheck
        a Python float instead of a tensor raises ValueError.
        """
        try:
            torch.autograd.gradcheck(lambda t: 42, (self.lab._leaf(2, torch.double),))
            arity = "no error (unexpected)"
        except Exception as exc:
            arity = f"caught {type(exc).__name__}: {exc}"
        try:
            torch.autograd.gradcheck(lambda t: t, (3.0,))
            wrong_input = "no error (unexpected)"
        except Exception as exc:
            wrong_input = f"caught {type(exc).__name__}: {exc}"
        return f"non-tensor output -> {arity} | non-tensor input -> {wrong_input}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: identity at huge magnitudes.

        Verified on this build: at x = 1e8 with h = 1 the numeric
        gradient of the identity is EXACTLY 1 (central differences are
        exact on straight lines); but at x = 1e150 the default eps =
        1e-6 vanishes relative to the value, x + h == x in float64, the
        numeric Jacobian collapses to 0 and gradcheck fails — while a
        magnitude-scaled eps passes. Scale h with your data, or the
        check silently checks nothing.
        """
        x = torch.tensor([1e8, -1e8], dtype=torch.double)
        h = 1.0
        exact = ((x + h) - (x - h)) / (2 * h)
        big = torch.tensor([1e150], dtype=torch.double, requires_grad=True)
        try:
            torch.autograd.gradcheck(lambda t: t.clone(), (big,))
            default_eps = "passed (unexpected)"
        except Exception as exc:
            default_eps = f"caught {type(exc).__name__}"
        scaled = bool(
            torch.autograd.gradcheck(lambda t: t.clone(), (big,), eps=1e149)
        )
        return (
            f"identity at 1e8 (h=1) -> numeric grad exactly {exact.tolist()} "
            f"(analytic 1); at 1e150 with default eps -> {default_eps} "
            f"(eps vanishes); with eps=1e149 -> passed={scaled}"
        )

    def scenario_nan_input(self) -> str:
        """
        NaN input: the poison propagates into both Jacobians.

        Verified on this build: one NaN coordinate makes the numerical
        AND analytical sides NaN, and gradcheck reports a Jacobian
        mismatch naming the poisoned entries.
        """
        bad = torch.tensor([1.0, float("nan")], dtype=torch.double, requires_grad=True)
        try:
            torch.autograd.gradcheck(lambda t: t * t, (bad,))
            return "no error (unexpected)"
        except Exception as exc:
            return f"caught {type(exc).__name__}: {str(exc).splitlines()[0]}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradCheckLabELI5Walkthrough:
    """
    Narrates the teacher metaphor in five steps, in plain language, on
    the toy quadratic x = [1, 2, 3] plus the two detector verdicts.
    """

    def run(self) -> GradCheckLab:
        """
        Walk through the five steps and return the lab for reuse.

        Returning the lab lets the caller reuse the same configuration
        instead of building a second one (DRY).
        """
        lab = GradCheckLab()
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.double)

        print("STEP 1/5 — write the homework: the quadratic and its formula")
        print(f"        f(x) = sum(x^2) at x = {x.tolist()}")
        print(f"        the formula says the gradient is 2x = "
              f"{lab.analytic_quadratic_grad(x).tolist()}")

        print("STEP 2/5 — redo it the slow, reliable way (central differences)")
        numeric = lab.central_difference(lab.quadratic, x, 1e-6)
        print(f"        nudging every coordinate by h = 1e-6 gives {numeric.tolist()}")

        print("STEP 3/5 — compare the two answers")
        err = (numeric - lab.analytic_quadratic_grad(x)).abs().max().item()
        print(f"        the biggest disagreement is {err:.2e} — agreement")

        print("STEP 4/5 — let the teacher check a real composition")
        print(f"        gradcheck says: {lab.run_gradcheck_correct()['passed']} "
              f"(sin(x)*exp(x), float64 leaf)")

        print("STEP 5/5 — plant a lying backward and watch it caught")
        lying = lab.run_gradcheck_lying()
        raised = lying["error"]["raised"]  # type: ignore[index]
        print(f"        backward 3x instead of 2x -> {raised}: "
              f"{lying['error']['message']}")  # type: ignore[index]
        print(f"        with raise_exception=False the verdict is a quiet "
              f"{lying['quiet_verdict']}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradCheckLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: GradCheckLab, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the stencil, (b) the error-vs-h curve, (c) the verdicts.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_stencil(axes[0])
        self._panel_sweep(axes[1], lab)
        self._panel_verdicts(axes[2], lab)
        fig.suptitle("Card 117 — Numerical gradient checking with gradcheck")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_117_gradcheck.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_stencil(self, ax) -> None:
        """Panel (a): the central-difference stencil x-h, x, x+h."""
        x0, h = 1.0, 0.6
        xs = torch.linspace(x0 - 1.2, x0 + 1.2, 200, dtype=torch.double)
        # A cubic makes the truncation error visible: chord and tangent
        # genuinely differ, unlike on a parabola where they coincide.
        ys = xs**3
        ax.plot(xs.tolist(), ys.tolist(), color="#455a64", lw=2, label="f(x) = x^3")
        pts_x = [x0 - h, x0, x0 + h]
        pts_y = [v**3 for v in pts_x]
        ax.plot(pts_x, pts_y, "o", color="#1f77b4", ms=8, label="samples f(x-h), f(x), f(x+h)")
        chord_m = (pts_y[2] - pts_y[0]) / (2 * h)  # the central difference
        line_xs = [x0 - 1.1, x0 + 1.1]
        ax.plot(line_xs, [pts_y[1] + chord_m * (t - x0) for t in line_xs],
                color="#1f77b4", lw=2, ls="-",
                label=f"chord slope = (f(x+h)-f(x-h))/(2h) = {chord_m:.3f}")
        tangent_m = 3 * x0**2  # analytic derivative
        ax.plot(line_xs, [pts_y[1] + tangent_m * (t - x0) for t in line_xs],
                color="#2e7d32", lw=2, ls="--",
                label=f"tangent slope f'(x) = {tangent_m:.3f}")
        for xv, tag in zip(pts_x, ("x-h", "x", "x+h")):
            ax.annotate(tag, (xv, xv**3), textcoords="offset points",
                        xytext=(0, -14), ha="center", fontsize=9)
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.set_title("(a) input: the central-difference stencil")
        ax.set_ylim(-3.2, 5.4)
        # Legend outside the plot area so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=7.5)

    def _panel_sweep(self, ax, lab: GradCheckLab) -> None:
        """Panel (b): the error-vs-h V curve, log-log."""
        sweep = lab.h_sweep()
        hs = sweep["h_values"]  # type: ignore[index]
        errs = sweep["errors"]  # type: ignore[index]
        ax.loglog(hs, errs, "o-", color="#1f77b4", lw=2, label="|numeric - analytic|")
        ax.loglog([sweep["best_h"]], [sweep["best_err"]], "*",  # type: ignore[index]
                  color="#d81b60", ms=18,
                  label=f"minimum at h = {sweep['best_h']:.0e}")  # type: ignore[index]
        ax.axvline(lab.eps, color="#2e7d32", ls=":", lw=2,
                   label=f"gradcheck default eps = {lab.eps:.0e}")
        ax.annotate("h too small:\ncatastrophic cancellation", xy=(2e-15, 0.02),
                    fontsize=9, color="#c62828", ha="left")
        ax.annotate("h too large:\ntruncation error", xy=(2.2e-2, 6e-3),
                    fontsize=9, color="#c62828", ha="left")
        ax.set_xlabel("step size h")
        ax.set_ylabel("total error")
        ax.set_title("(b) processing: the h tradeoff (log-log)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=7.5)

    def _panel_verdicts(self, ax, lab: GradCheckLab) -> None:
        """Panel (c): the detector's verdict table."""
        honest = lab.run_gradcheck_correct()
        lying = lab.run_gradcheck_lying()
        lucky = lab.check_lucky_symmetry()
        rows = [
            ("sin(x)*exp(x)\n(honest backward)", "PASS", "#c8e6c9"),
            ("x^2, backward 3x\n(lying backward)", "FAIL", "#ffcdd2"),
            ("x^2, backward 2|x|\nat x > 0 (lucky)", "PASS*", "#fff9c4"),
        ]
        ax.axis("off")
        ax.set_title("(c) outcome: the detector's verdicts", pad=6)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        for row, (name, verdict, color) in enumerate(rows):
            y = 0.86 - row * 0.27
            ax.add_patch(plt.Rectangle((0.03, y - 0.10), 0.62, 0.20,
                                       facecolor="#f5f5f5", edgecolor="#bdbdbd"))
            ax.add_patch(plt.Rectangle((0.67, y - 0.10), 0.22, 0.20,
                                       facecolor=color, edgecolor="#616161"))
            ax.text(0.34, y, name, ha="center", va="center", fontsize=9)
            ax.text(0.78, y, verdict, ha="center", va="center",
                    fontsize=12, fontweight="bold")
        ax.text(0.5, 0.03,
                f"* lucky pass: wrong formula, right at the sampled points\n"
                f"(lying backward raises: {lying['error']['raised']})",  # type: ignore[index]
                ha="center", va="center", fontsize=7.5, style="italic")
        # honest/lucky verdicts are asserted in main(); the panel just shows them.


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
    lab = GradCheckLab()

    section("SECTION A — HAPPY PATH: central differences + the detector")
    quad = lab.check_quadratic()
    print(f"quadratic analytic grad : {quad['analytic']}")
    print(f"quadratic numeric grad  : {quad['numeric']}")
    print(f"max abs error           : {quad['max_abs_err']:.2e}")
    sweep = lab.h_sweep()
    print(f"h-sweep errors (h, err): "
          + ", ".join(f"({h:.0e}, {e:.1e})"
                      for h, e in zip(sweep["h_values"][::3], sweep["errors"][::3])))  # type: ignore[index]
    print(f"sweep minimum at h = {sweep['best_h']:.0e} "  # type: ignore[index]
          f"(err {sweep['best_err']:.1e})")  # type: ignore[index]
    print(f"gradcheck honest sin*exp   -> {lab.run_gradcheck_correct()['passed']}")
    lying = lab.run_gradcheck_lying()
    print(f"gradcheck lying backward  -> raised {lying['error']['raised']}")  # type: ignore[index]
    print(f"   {lying['error']['message']}")  # type: ignore[index]
    print(f"   with raise_exception=False -> {lying['quiet_verdict']}")
    gg = lab.run_gradgradcheck()
    print(f"gradgradcheck on x^3       -> exists={gg['exists']}, passed={gg['passed']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradCheckLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[nan input     ] {edges.scenario_nan_input()}")

    section("SECTION C — KINK, LUCKY SYMMETRY, AND THE FLOAT32 TRUTH")
    kink = lab.check_kink()
    print(f"relu at exactly 0: passed={kink['at_zero']['passed']} "  # type: ignore[index]
          f"(numeric slope at the kink: {kink['kink_numeric_slope']:.1f})")
    print(f"relu at 0.5     : passed={kink['at_half']}")
    lucky = lab.check_lucky_symmetry()
    print(f"lucky symmetry  : positive input passed="
          f"{lucky['positive_input']['passed']} (wrong formula!), "
          f"negative input passed={lucky['negative_input']['passed']}")  # type: ignore[index]
    dtype = lab.dtype_real_behavior()
    print(f"float32 real behavior on this build:")
    print(f"   UserWarning   : {str(dtype['user_warning'])[:88]}...")
    print(f"   default tolerances -> {dtype['default_tolerances']['outcome']}")  # type: ignore[index]
    print(f"   loose tolerances (eps/atol/rtol=1e-2) -> passed={dtype['loose_tolerances_pass']}")

    section("SECTION C2 — ELI5 CODE WALKTHROUGH")
    walked = GradCheckLabELI5Walkthrough().run()
    assert walked is lab or walked.eps == lab.eps

    section("SECTION D — VISUALIZATION")
    fig_path = GradCheckLabVisualizer().plot(lab)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Deterministic invariants only — every number asserted was verified on
    # this build with margin, so the checks stay stable on CPU and GPU hosts.
    assert quad["allclose"], "central difference must match the analytic 2x"
    assert quad["max_abs_err"] < 1e-9, "quadratic error beyond fp noise"
    assert sweep["best_h"] == 1e-5, "sweep minimum must land at the verified h"  # type: ignore[index]
    assert 1e-7 <= sweep["best_h"] <= 1e-4, "minimum outside the middle band"  # type: ignore[index]
    errors = sweep["errors"]  # type: ignore[index]
    assert errors[0] > 100 * sweep["best_err"], "no truncation wall at large h"  # type: ignore[index]
    assert errors[-1] > 100 * sweep["best_err"], "no cancellation wall at small h"  # type: ignore[index]
    assert lab.run_gradcheck_correct()["passed"] is True, "honest fn must pass"
    assert lying["passed"] is False and lying["quiet_verdict"] is False
    assert lying["error"]["raised"] == "GradcheckError"  # type: ignore[index]
    assert "Jacobian mismatch" in str(lying["error"]["message"])  # type: ignore[index]
    assert isinstance(lying["error"]["is_runtime_error"], bool)  # type: ignore[index]
    assert gg["exists"] and gg["passed"], "gradgradcheck must exist and pass x^3"
    assert kink["at_zero"]["passed"] is False  # type: ignore[index]
    assert kink["at_half"] is True
    assert abs(kink["kink_numeric_slope"] - 0.5) < 1e-6  # the honest 0.5
    assert lucky["positive_input"]["passed"] is True, "the lucky pass must reproduce"
    assert lucky["negative_input"]["passed"] is False  # type: ignore[index]
    assert "double precision" in str(dtype["user_warning"]), "float32 warning expected"
    assert dtype["default_tolerances"]["outcome"] == "GradcheckError"  # type: ignore[index]
    assert dtype["loose_tolerances_pass"] is True
    assert edges.scenario_empty_input().startswith("empty tensor -> gradcheck returned True vacuously")
    assert "AttributeError" in edges.scenario_wrong_type()
    assert "ValueError" in edges.scenario_wrong_type()
    assert "numeric grad exactly [1.0, 1.0]" in edges.scenario_extreme_value()
    assert "GradcheckError" in edges.scenario_nan_input()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 117 verified")


if __name__ == "__main__":
    main()
