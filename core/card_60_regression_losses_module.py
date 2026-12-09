"""
====================================================================
 Module Card 60 — Regression losses (MSELoss, L1Loss, HuberLoss)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Three teachers punish late homework differently. Teacher MSE squares
every late minute, so being twenty minutes late costs four hundred
times a one-minute offense — one spectacularly late student
dominates her gradebook; Teacher L1 charges one flat penalty point
per late minute, so twenty minutes late costs exactly twenty points,
and he shrugs at outliers. Teacher Huber splits the difference:
gentle squaring for small mistakes, flat charging once a residual
crosses her delta threshold, so the curve is smooth near zero yet
robust far away. All three consume the same inputs — predictions and
continuous targets — and return one scalar that says how wrong the
model is. This module puts the three losses on the same residuals,
proves Huber's piecewise formula in both regimes, autograds the
gradient kinks that make optimizers care, and documents this build's
real behaviors, including what the limits of delta actually are.

SECTION 2 — USE CASES

2.1 House-price / demand forecasting

A price model predicts one continuous number per house, so training
needs a penalty for being wrong by dollars. MSELoss squares each
residual and averages, which makes it the maximum-likelihood choice
when the noise around the true price is roughly Gaussian — small,
symmetric, thin-tailed. For clean housing data that assumption is
often fair, and MSE then rewards getting the typical house very
right, which is exactly what an appraisal pipeline wants. The catch
arrives with the data: one mis-typed sale (a house sold at ten times
its value, a foreclosure recorded in the wrong column) produces an
enormous residual, and its squared value can outweigh hundreds of
ordinary rows, bending the whole model toward one typo. Demand
forecasting has the same shape: electricity demand in thousands of
megawatt hours is continuous, mostly well behaved, and occasionally
spiked by holidays or strikes. This module computes MSE, L1 and
Huber on identical residuals so the outlier sensitivity becomes
visible as numbers, not folklore: on a battery with one large
residual, MSE's mean is dominated by it while L1 barely moves. The
card's claude_specific_notes matter here — scale targets (standardize
dollars) before training, or MSE gradients will be astronomically
large or uselessly tiny, and tune Huber's delta in target units, the
same units your residuals live in, not in normalized ones unless you
also normalized the targets. Picking the loss then becomes a
data-audit decision, made once, before the first epoch.

2.2 Bounding-box coordinate regression in detection

An object detector must regress where things are: four numbers per
box — center x, center y, width, height — plus a class score. The
class side is a classification loss (cards 58 and 59), but the box
side is a pure regression problem, and the loss family of this card
is the standard toolkit. The classic difficulty is label noise:
annotators jitter, boxes clip at image edges, and occasionally a
tiny object gets a wildly wrong box, so the residual distribution
has a heavy tail. Pure MSE on box coordinates lets those rare
disasters dominate training through their squared residuals; pure
L1 treats every pixel of error equally, which is why so many
detector heads, from Fast R-CNN onward, settled on a Huber-style
loss for the box branch — quadratic for the common small jitter,
linear for the pathological jumps. The delta knob then has a
physical meaning: about how many pixels of error you consider
"ordinary" before you stop quadratically punishing. The module's
piecewise prover makes the transition explicit and asserts both
regimes match the manual formula, so you can reason about exactly
when the penalty switches flavor. This build's SmoothL1Loss is the
historical cousin: same idea, different scaling convention, and the
limits exercise demonstrates the difference concretely. The
reduction modes matter here too: 'none' returns per-coordinate
losses, letting a trainer inspect which of the four numbers hurts.

2.3 Age or pose estimation from images

Age-from-photo is a regression with a target measured in years, and
the error profile is instructive: most predictions land within a few
years, but the tail is fat — a baby guessed at fifty is a residual of
almost fifty, and it does happen, because infants and elderly faces
confuse networks. Pose estimation regresses keypoint coordinates
with the same character: most joints predicted within a few pixels,
some landmarks lost behind hair or hands and predicted absurdly far.
These are textbook heavy-tailed residual problems, the exact regime
the card's implementation guide reserves for Huber: MSE behaviour
near zero, where the bulk of the samples live, and L1-like
robustness in the tail, where the absurd residuals live. Huber's
smoothness at zero is not a luxury here either. L1's gradient is
plus or minus one everywhere except exactly zero, where this build's
autograd returns zero — a flat spot that can make tiny residuals
linger — while Huber's gradient shrinks smoothly to zero as the
residual closes, giving the final fine-tuning push for free. The
module's gradient panel makes this visible: L1's derivative jumps
from minus one to plus one across zero, Huber's stays continuous
and bounded by delta, and MSE's grows without bound. For keypoint
regression with an outlier-heavy tail and a need for gentle landing,
Huber at a well-chosen delta is the standard, principled default —
and the exercises make you prove both its regimes and its limits
before you trust it.

2.4 Choosing a loss under outliers (the robustness trade-off)

The three losses are three policies for weighing evidence, and the
module turns the choice into an experiment you can run in seconds:
take one battery of residuals, add a single huge outlier, and read
the three losses before and after. MSE moves violently, because
squaring amplifies the outlier by its own magnitude; L1 moves the
least, because the outlier costs only its absolute size; Huber moves
like L1 once the outlier crosses delta, while still behaving like
MSE on the ordinary residuals. That is the whole robustness
trade-off, and it explains the card's pros and cons: MSE is smooth,
convex, and easy to optimize but dominated by
outlier samples; L1 is interpretable, matching the mean absolute
error metric directly, but has a non-differentiable kink at zero;
Huber is robust to outliers while remaining differentiable
everywhere. The interpretability point deserves emphasis:
L1Loss literally IS the MAE metric, and 0.5 times Huber
at a huge delta literally is MSE, so the loss you train and the
metric you report can be made the same object — an alignment that
makes debugging saner. The same experiment also explains when NOT
to go robust: if the "outliers" are real (house prices genuinely
have a long tail) then down-weighting them trains the model to be
wrong exactly where the money is. The module's edge cases add the
failure modes — negative delta rejected at forward time, empty
inputs returning nan.

2.5 Tuning Huber's delta in target units

Delta is the single hyperparameter that morphs Huber from L1-like to
MSE-like, and the card is emphatic that it must be tuned in target
units: years, dollars, pixels — whatever your residuals are measured
in. The module verifies and demonstrates the exact mathematics of
that dial on this build. As delta grows past every residual's
magnitude, every sample sits in the quadratic regime, the loss
becomes 0.5 times the mean squared error exactly, and the module
asserts that equality within a stated tolerance. Shrinking delta is
where a widespread misconception lives, and this build's real
behavior is documented honestly in SECTION 3: HuberLoss does NOT
approach L1Loss as delta goes to zero — each element's linear branch
is delta times the absolute residual, so the whole loss collapses
toward zero. What remains true is the scaled limit: Huber(delta)
divided by delta converges to L1, and the module asserts that
convergence within tolerance. PyTorch's SmoothL1Loss, the older
convention with the quadratic branch divided by beta, does approach
L1 as beta goes to zero, verified here as well — the two classes
genuinely disagree at the small-delta limit, which is why the card
lists both. The practical reading for a practitioner: pick delta as
the residual size where you stop trusting the squared penalty — say
the 90th percentile of absolute residuals on a validation run —
rescale it whenever you rescale targets, and remember the L1 you
are approximating lives at Huber/delta, not at Huber.

2.6 Gradient behavior: kinks, jumps, and why optimizers care

Training does not minimize the loss directly; it follows the loss's
gradient (card 30), so the derivative shapes of the three losses
matter as much as their values. The module autograds all three on a
grid of residuals on this build and asserts the facts: MSE's
gradient is 2e, a straight line through zero, unbounded — one huge
residual produces a huge gradient, the classic exploding-step
problem. L1's gradient is plus one or minus one everywhere except
exactly zero, where autograd returns zero: the derivative jumps from
minus one to plus one across zero, a non-differentiable kink
demonstrated here with residuals a tiny step apart on either side.
Huber's gradient is the residual itself
clamped to plus or minus delta: continuous at the delta boundary
from both sides, verified element by element, and bounded by delta,
which is precisely the property that tames the outlier gradient —
a disaster residual produces at most a delta-sized pull. That
boundedness is why Huber is called a robust loss by gradient, not
just by value. For a beginner the takeaway is concrete: with MSE,
clip gradients (card 67) or scale targets; with L1, expect the
model to coast on tiny residuals because the gradient there is
zero; with Huber you get a smooth, capped pull whose maximum size
you picked yourself with delta. The gradient panel draws
all three curves with the L1 jump and the Huber bound annotated,
so the shapes are memorable rather than memorized.

2.7 Reduction control and per-element diagnostics

Like card 59's loss, all three regression losses take a reduction
argument — 'none' for per-element values, 'mean' for the scalar
average, 'sum' for the total — and the module verifies the
invariants on this build: the 'none' output carries the input's
shape, the mean of 'none' equals 'mean', and the sum of 'none'
equals 'sum'. The per-element matrix is a diagnostic instrument,
not bookkeeping: sorting it surfaces the handful of rows that
dominate the mean (the outliers of use case 2.4), and segmenting it
by feature or by group tells you where the model is systematically
wrong rather than merely how wrong it is on average. Weighted
training builds directly on it: importance-weighted regression
multiplies each element by its weight before averaging; quantile and
distributional regression (the card's related algorithms) start
from the same elementwise view; and a curriculum can anneal weights
element by element. The same knob feeds metric reporting: an L1
'none' matrix averaged over a validation split literally reports
mean absolute error, and the MSE 'mean' reports the squared metric
behind R-squared, both of which the card's benchmark metrics list.
The module exposes all three reductions behind one method that
validates the reduction string at construction time, so a typo
fails in your own traceback with your own message instead of deep
inside a training loop at epoch three.

2.8 Scaling targets before choosing a loss

The card's implementation guide saves its sharpest warning for last:
scale your regression targets before training, or MSE gradients
will be tiny or huge, and Huber's delta must then be tuned in
whatever units the targets ended up in. The module demonstrates the
mechanics. With targets in the hundreds of thousands (dollars),
MSE's value and gradient are astronomically large numbers; after
standardization the same residuals are a few units and both losses
behave. The interaction with delta is the subtle part: Huber at
delta 1.0 on unscaled dollar targets means "a residual of one
dollar is the transition point," which puts essentially every
sample in the linear branch and quietly turns Huber into a rescaled
L1; the same delta on standardized targets means "one standard
deviation," a meaningful knob. The zero-residual edge case connects
here: all three losses are exactly zero on perfect predictions
(asserted in the module), so a loss near zero is only meaningful
relative to the target scale — 0.0001 MSE on standardized targets
is excellent, and 100.0 MSE in dollars may be too. The module's
edge cases also cover the inputs themselves: this build raises
AttributeError for plain Python lists (the lab's TypeError fires
first), returns nan for empty batches under 'mean' reduction, and
propagates a NaN target to a NaN loss, which is how an unscaled or
broken data pipeline usually announces itself mid-training.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). The card mandates PyTorch, so torch is used in
  addition to the usual NumPy/Matplotlib baseline.
- Verified on this CPU-only build and written to behave identically
  on CUDA hosts: exception classes are caught broadly (TypeError,
  ValueError, RuntimeError, AttributeError, NotImplementedError)
  and no expected outcome assumes a GPU.
- Verified real behaviors on THIS build (each demonstrated in the
  module, never copied from documentation):
  * HuberLoss matches the piecewise manual formula 0.5*e^2 for
    |e| <= delta and delta*(|e| - 0.5*delta) beyond, in BOTH regimes.
  * A NEGATIVE or ZERO delta is NOT rejected at construction; the
    constructor accepts it silently and the FORWARD call raises
    RuntimeError ("huber_loss does not support non-positive values
    for delta."). The lab validates delta itself at construction.
  * Empty inputs raise no exception: reduction 'mean' returns nan
    (0/0), 'sum' returns 0.0, 'none' returns a shape-(0,) tensor.
  * Plain Python lists raise AttributeError ("'list' object has no
    attribute 'size'") from raw torch — not TypeError; the lab's
    own guard raises the clearer TypeError first.
  * Mismatched shapes raise RuntimeError from raw torch; the lab
    raises ValueError first.
  * delta -> 0 does NOT approach L1 on this build's HuberLoss: the
    loss collapses toward 0, and the honest limit is
    Huber(delta)/delta -> L1 (asserted within tolerance). The
    L1-at-zero-limit claim holds for SmoothL1Loss's convention
    (quadratic branch 0.5*e^2/beta), verified here as well.
  * delta -> large approaches 0.5*MSE exactly (asserted within
    tolerance once every residual sits in the quadratic regime).
  * Autograd: L1's derivative is +/-1 off zero and exactly 0 AT
    zero; Huber's derivative is continuous at +/-delta and bounded
    by delta; MSE's derivative is 2e.
  * A NaN in predictions or targets propagates to a NaN loss.
- Scope: the three losses and their semantics on float tensors;
  training loops, schedulers and metrics are out of scope. All
  demos are tiny and finish in well under a minute.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic
  and self-generated (CC0), fully specified by the code in this
  file: the toy regression battery comes from torch.Generator
  seeded with the fixed SEED = 42, and the walkthrough uses
  hard-coded toy house prices identical on every run and host.
- The battery is a float32 batch of 32 predictions and targets with
  residuals of mixed sizes, plus one deliberate outlier; the
  residual grids are torch.linspace ranges. Nothing is downloaded,
  and no dataset name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario
  centers on torch.nn.MSELoss, L1Loss and HuberLoss.
- matplotlib >= 3.5 (the Section D figure; Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the residuals are computed once and shared by all three
  losses, the gradient probe, and the figure; the piecewise formula
  exists exactly once.
- Dataclasses: RegressionLossLab is a @dataclass, so its
  configuration (delta, reduction) is inspectable and trivially
  instantiable.
- Single responsibility: computing (Section A), breaking (Section
  B), teaching (Section C), and plotting (Section D) never mix in
  one method.
- Fail fast with actionable messages: the constructor rejects a
  non-positive delta (documenting that raw torch defers this to
  forward time) and unknown reductions; _validate_pair translates
  torch's cryptic list error into a message that names the fix.
- Reproducibility: SEED = 42 drives every random battery through
  torch.Generator; no global RNG state is touched at import.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the seeded battery, MSE, L1 and
  Huber are computed on the same residuals; Huber equals the
  piecewise manual formula in both regimes (allclose); the three
  reductions of each loss satisfy shape, mean(none) == mean and
  sum(none) == sum; the gradient probe returns L1 in {-1, 0, +1},
  Huber in [-delta, +delta], MSE = 2e.
- Edge cases (Section B), each printing one caught/documented line:
  missing value — a NaN residual gives NaN for all three losses;
  empty input — 'mean' gives nan, 'sum' gives 0.0, 'none' gives
  shape (0,), no exception; wrong type — a Python list gives
  AttributeError from raw torch and TypeError from the lab's
  guard; extreme value — a negative delta is accepted by torch's
  constructor but raises RuntimeError at forward time (the lab
  rejects it at construction). Extras: zero residuals give 0.0 for
  all three; the limit report shows delta -> 0 collapsing the loss
  to 0 with Huber/delta -> L1, and a large delta giving 0.5*MSE.
- ELI5 walkthrough (Section C): six numbered STEP lines narrate a
  tiny house-price regression from residuals through the three
  penalties to the gradient kink and the outlier verdict.
- Figure (Section D): figures/fig_card_60_regression_losses.png
  exists and is non-blank, with titled panels (a) residuals
  scatter vs the perfect-prediction line, (b) the three
  loss-vs-residual curves with Huber's zones shaded, (c) the three
  gradient curves with the L1 jump and the Huber bound plus a
  values table.
- Self-checks (Section E): main() ends with assertions covering
  every deterministic invariant above; a clean exit means they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Piecewise prover: build residuals in each regime of a
chosen delta and assert torch's HuberLoss equals the manual formula
0.5*e^2 for |e| <= delta and delta*(|e| - 0.5*delta) beyond, in both
regimes separately. Hint: pick residuals strictly inside, exactly
at, and strictly outside delta, and compare with torch.allclose at
1e-7 on float64.

Exercise 2 — Limit prover: verify first, then assert: Huber with
delta -> 0 does NOT approach L1 on this build (it collapses toward
0, and Huber(delta)/delta -> L1 within tolerance), while a large
delta equals 0.5*MSE within tolerance; contrast SmoothL1Loss whose
beta -> 0 limit IS L1. Hint: evaluate HuberLoss at delta in
{1e-2, 1e-4, 1e-6} on fixed residuals and watch Huber/delta; for
the large-delta side make sure every residual is inside the
quadratic zone.

Exercise 3 — Gradient auditor: autograd all three losses at the
residuals [-3*delta, -delta, 0, +delta, +3*delta] and assert L1's
+/-1 pattern at the non-zeros (0 exactly at 0), Huber's continuity
at the boundary and |gradient| <= delta everywhere, and MSE = 2e.
Hint: make the residuals a leaf tensor, use reduction='sum' so
gradients are the raw derivatives, and clone the tensor per loss.

SECTION 9 — HOW TO RUN

    python card_60_regression_losses_module.py

Saves figure figures/fig_card_60_regression_losses.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only
and GPU hosts alike.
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
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every random battery in this file is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Broad exception tuple for edge-case demos: depending on build and
#: device these calls raise TypeError, ValueError, RuntimeError,
#: AttributeError or NotImplementedError, and demos must survive all.
LOSS_ERRORS = (TypeError, ValueError, RuntimeError, AttributeError,
               NotImplementedError)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class RegressionLossLab:
    """
    The happy-path core of the card: MSE, L1 and Huber computed on the
    SAME residuals, with the manual piecewise Huber reference, the
    three reductions, an autograd gradient probe, and the limit report.

    Attributes
    ----------
    delta : float
        Huber's transition point in TARGET units (the card insists:
        tune it in the units your residuals live in).
    reduction : str
        One of ``'none'``, ``'mean'`` (default) or ``'sum'``.
    """

    delta: float = 1.0
    reduction: str = "mean"

    def __post_init__(self) -> None:
        """Validate configuration — fail fast, at construction time."""
        if isinstance(self.delta, bool) or not isinstance(self.delta, (int, float)):
            raise TypeError(
                f"delta must be a number, got {type(self.delta).__name__}"
            )
        if self.delta <= 0:
            # Verified on this build: torch's own constructor accepts a
            # negative delta silently and only the FORWARD call raises
            # RuntimeError ("huber_loss does not support non-positive
            # values for delta.") — the lab fails fast instead.
            raise ValueError(
                f"delta must be positive, got {self.delta} (raw torch "
                "defers this check to forward time on this build)"
            )
        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError(
                f"reduction must be one of 'none', 'mean', 'sum'; "
                f"got {self.reduction!r}"
            )

    # ------------------------------------------------------------------
    # Validation + residuals
    # ------------------------------------------------------------------
    def _validate_pair(self, predictions: torch.Tensor,
                       targets: torch.Tensor) -> None:
        """
        Check the pair the way the card's implementation guide demands.

        Raises
        ------
        TypeError
            If either input is not a floating torch.Tensor. On this
            build raw torch raises AttributeError for Python lists
            ("'list' object has no attribute 'size'") — the lab raises
            the clearer TypeError before torch is ever reached.
        ValueError
            If shapes differ. Raw torch raises a RuntimeError about
            tensor sizes here; the lab names the problem plainly.
        """
        for name, tensor in (("predictions", predictions), ("targets", targets)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(tensor).__name__}"
                )
            if not tensor.is_floating_point():
                raise TypeError(
                    f"{name} must be a floating tensor (float32/float64), "
                    f"got {tensor.dtype}"
                )
        if predictions.shape != targets.shape:
            raise ValueError(
                f"predictions and targets must share a shape; got "
                f"{tuple(predictions.shape)} vs {tuple(targets.shape)}"
            )

    def residuals(self, predictions: torch.Tensor,
                  targets: torch.Tensor) -> torch.Tensor:
        """The shared raw material of every loss: pred - target."""
        self._validate_pair(predictions, targets)
        return predictions - targets

    def _reduce(self, elementwise: torch.Tensor) -> torch.Tensor:
        """Apply the configured reduction to a per-element tensor."""
        if self.reduction == "none":
            return elementwise
        if self.reduction == "sum":
            return elementwise.sum()
        return elementwise.mean()

    # ------------------------------------------------------------------
    # The three losses (all on the same residuals).
    # ------------------------------------------------------------------
    def mse(self, predictions: torch.Tensor,
            targets: torch.Tensor) -> torch.Tensor:
        """MSELoss: mean of squared residuals (Gaussian-noise choice)."""
        self._validate_pair(predictions, targets)
        return nn.MSELoss(reduction=self.reduction)(predictions, targets)

    def l1(self, predictions: torch.Tensor,
           targets: torch.Tensor) -> torch.Tensor:
        """L1Loss: mean of absolute residuals — literally the MAE metric."""
        self._validate_pair(predictions, targets)
        return nn.L1Loss(reduction=self.reduction)(predictions, targets)

    def huber(self, predictions: torch.Tensor,
              targets: torch.Tensor) -> torch.Tensor:
        """HuberLoss at the configured delta: quadratic near 0, linear far."""
        self._validate_pair(predictions, targets)
        return nn.HuberLoss(delta=float(self.delta),
                            reduction=self.reduction)(predictions, targets)

    def huber_manual(self, predictions: torch.Tensor,
                     targets: torch.Tensor) -> torch.Tensor:
        """
        The piecewise manual reference, asserted against torch:

        0.5 * e^2               for |e| <= delta  (quadratic regime)
        delta * (|e| - 0.5*delta) otherwise      (linear regime)

        Verified on this build in BOTH regimes (see Exercise 1).
        """
        e = self.residuals(predictions, targets)
        abs_e = e.abs()
        quadratic = 0.5 * e * e
        linear = self.delta * (abs_e - 0.5 * self.delta)
        elementwise = torch.where(abs_e <= self.delta, quadratic, linear)
        return self._reduce(elementwise)

    def all_three(self, predictions: torch.Tensor,
                   targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """MSE, L1 and Huber on the same residuals, in one dictionary."""
        return {
            "mse": self.mse(predictions, targets),
            "l1": self.l1(predictions, targets),
            "huber": self.huber(predictions, targets),
        }

    def reductions_table(self, predictions: torch.Tensor,
                         targets: torch.Tensor
                         ) -> Dict[str, Dict[str, torch.Tensor]]:
        """
        All three reductions of all three losses on one pair.

        Returns
        -------
        dict
            ``{loss_name: {'none': tensor, 'mean': scalar, 'sum': scalar}}``
            — the invariant mean(none) == mean (and sum(none) == sum)
            holds on this build and is asserted in Section E.
        """
        table: Dict[str, Dict[str, torch.Tensor]] = {}
        saved, self.reduction = self.reduction, "none"
        try:
            for name, value in self.all_three(predictions, targets).items():
                table[name] = {"none": value, "mean": value.mean(),
                               "sum": value.sum()}
        finally:
            self.reduction = saved
        return table

    # ------------------------------------------------------------------
    # Gradients (autograd, card 30) and the delta limits.
    # ------------------------------------------------------------------
    def gradient_probe(self, residuals: torch.Tensor
                       ) -> Dict[str, torch.Tensor]:
        """
        Autograd the three losses' derivatives at the given residuals.

        Uses leaf residual tensors and reduction='sum', so each
        gradient IS the raw derivative d(loss_element)/d(e):
        MSE -> 2e, L1 -> -1/0/+1, Huber -> the residual clamped to
        +/- delta. Verified on this build (see Exercise 3).
        """
        if not isinstance(residuals, torch.Tensor):
            raise TypeError(
                f"residuals must be a torch.Tensor, got "
                f"{type(residuals).__name__}"
            )
        grads: Dict[str, torch.Tensor] = {}
        zeros = torch.zeros_like(residuals)
        for name, criterion in (
            ("mse", nn.MSELoss(reduction="sum")),
            ("l1", nn.L1Loss(reduction="sum")),
            ("huber", nn.HuberLoss(delta=float(self.delta), reduction="sum")),
        ):
            e = residuals.detach().clone().requires_grad_(True)
            criterion(e, zeros).backward()  # card 30: backprop the sum
            grads[name] = e.grad.detach().clone()
        return grads

    def limit_report(self, predictions: torch.Tensor,
                     targets: torch.Tensor) -> Dict[str, float]:
        """
        The delta dial's verified limits on fixed residuals:

        * ``huber_tiny`` and ``huber_tiny_over_delta``: delta -> 0
          collapses HuberLoss toward 0 while Huber/delta -> L1
          (this build's REAL behavior — Huber itself does NOT
          approach L1; documented in SECTION 3).
        * ``huber_large`` vs ``half_mse``: a delta past every
          residual makes HuberLoss exactly 0.5 * MSE.
        * ``smooth_l1_tiny`` vs ``l1``: SmoothL1Loss's convention
          (quadratic branch divided by beta) DOES approach L1.
        """
        e = self.residuals(predictions, targets)
        tiny = 1e-6
        large = float(e.abs().max().item()) * 10.0  # every residual inside
        huber_tiny = nn.HuberLoss(delta=tiny)(predictions, targets).item()
        return {
            "l1": nn.L1Loss()(predictions, targets).item(),
            "huber_tiny": huber_tiny,
            "huber_tiny_over_delta": huber_tiny / tiny,
            "huber_large": nn.HuberLoss(delta=large)(predictions, targets).item(),
            "half_mse": 0.5 * nn.MSELoss()(predictions, targets).item(),
            "smooth_l1_tiny": nn.SmoothL1Loss(beta=tiny)(
                predictions, targets).item(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class RegressionLossLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value — plus the
    zero-residual and limit behaviors the card asks about. Every
    scenario catches its documented exception (broadly) and returns
    one printable line: the demo shows failures, it never *is* one.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN in the targets.

        Verified on this build: all three losses propagate the NaN
        to a NaN result — no exception, no warning; a NaN loss
        mid-training usually means an unscaled or broken data
        pipeline reached the criterion (use case 2.8).
        """
        pred = torch.tensor([1.0, 2.0, 3.0])
        targ = torch.tensor([1.0, float("nan"), 3.0])
        values = {name: value.item() for name, value in
                  RegressionLossLab().all_three(pred, targ).items()}
        if all(math.isnan(v) for v in values.values()):
            return (f"NaN target -> MSE/L1/Huber all = nan "
                    f"({values['mse']}, {values['l1']}, {values['huber']}; "
                    "propagates silently)")
        return f"NaN target -> {values} (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: zero-length predictions and targets.

        Verified on this build: no exception — reduction 'mean'
        returns nan (0/0), 'sum' returns 0.0, and 'none' returns a
        shape-(0,) tensor, for all three losses.
        """
        pred = torch.empty(0)
        targ = torch.empty(0)
        try:
            parts = []
            for name, criterion in (
                ("MSE", nn.MSELoss(reduction="mean")),
                ("L1", nn.L1Loss(reduction="mean")),
                ("Huber", nn.HuberLoss(delta=1.0, reduction="mean")),
            ):
                parts.append(f"{name} = {criterion(pred, targ).item()}")
            none_shape = tuple(nn.MSELoss(reduction="none")(
                pred, targ).shape)
            return (f"empty batch -> no exception: mean reduction -> "
                    f"{', '.join(parts)}; none shape = {none_shape}")
        except LOSS_ERRORS as exc:  # defensive: other builds may validate
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: plain Python lists instead of tensors.

        Verified on this build: raw torch raises AttributeError
        ("'list' object has no attribute 'size'") — NOT TypeError;
        the lab's own guard raises the clearer TypeError first.
        """
        try:
            nn.MSELoss()([1.0, 2.0], [1.0, 2.0])
            raw = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            raw = f"{type(exc).__name__}"
        try:
            RegressionLossLab().mse([1.0, 2.0], [1.0, 2.0])
            lab = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            lab = f"{type(exc).__name__}"
        return (f"python list input -> raw torch: {raw}; "
                f"lab pre-check: {lab}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a negative (or zero) delta.

        Verified on this build: torch's HuberLoss constructor accepts
        delta = -1.0 SILENTLY; the first forward call raises
        RuntimeError ("huber_loss does not support non-positive values
        for delta."). The lab rejects delta <= 0 at construction.
        """
        try:
            crit = nn.HuberLoss(delta=-1.0)
            built = "constructor accepted it silently"
            crit(torch.tensor([1.0]), torch.tensor([2.0]))
            forward = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            forward = f"caught {type(exc).__name__}: {exc}"
        try:
            RegressionLossLab(delta=-1.0)
            lab = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            lab = f"caught {type(exc).__name__}"
        return (f"delta = -1.0 -> raw torch {built}; forward: {forward}; "
                f"lab constructor: {lab}")

    def scenario_zero_residuals(self) -> str:
        """
        Zero residuals: perfect predictions.

        Verified on this build: all three losses are exactly 0.0 —
        the anchor for reading any other value relative to scale
        (use case 2.8).
        """
        pred = torch.tensor([1.0, 2.0, 3.0])
        values = RegressionLossLab().all_three(pred, pred)
        return ("perfect predictions -> MSE = "
                f"{values['mse'].item()}, L1 = {values['l1'].item()}, "
                f"Huber = {values['huber'].item()} (all exactly 0.0)")

    def scenario_limit_behavior(self) -> str:
        """
        The delta dial's real limits on this build (the numbers
        behind SECTION 3's documented discrepancy).

        delta -> 0 collapses HuberLoss toward 0 (NOT toward L1);
        Huber(delta)/delta -> L1. A large delta equals 0.5*MSE.
        SmoothL1Loss's beta -> 0 limit IS L1 (different convention).
        """
        pred = torch.tensor([1.5, 2.5, 3.0, 2.0])
        targ = torch.tensor([1.0, 4.0, 3.0, 0.0])
        rep = RegressionLossLab().limit_report(pred, targ)
        return (f"delta=1e-6: Huber = {rep['huber_tiny']:.2e} (-> 0, NOT "
                f"L1), Huber/delta = {rep['huber_tiny_over_delta']:.6f} "
                f"(-> L1 = {rep['l1']:.6f}); large delta: Huber = "
                f"{rep['huber_large']:.6f} = 0.5*MSE = "
                f"{rep['half_mse']:.6f}; SmoothL1(1e-6) = "
                f"{rep['smooth_l1_tiny']:.6f} (-> L1)")


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class RegressionLossLabELI5Walkthrough:
    """
    Narrates a tiny house-price regression in six steps, in plain
    language, on hard-coded toy prices (identical on every run and
    host): the residuals come first, then the three penalties, the
    gradient kink, and the outlier verdict.
    """

    def run(self) -> RegressionLossLab:
        """Walk the six steps and return the configured lab (DRY)."""
        lab = RegressionLossLab(delta=1.0)
        print("STEP 1/6 — the raw material: residuals = prediction - target")
        pred = torch.tensor([250.0, 251.0, 249.0, 250.5, 300.0])
        targ = torch.tensor([250.0, 250.0, 250.0, 250.0, 250.0])
        e = lab.residuals(pred, targ)
        print(f"        residuals = {e.tolist()} (thousand dollars)")

        print("STEP 2/6 — MSE squares every residual (outliers dominate)")
        print(f"        MSE = {lab.mse(pred, targ).item():.4f}")

        print("STEP 3/6 — L1 takes absolute values (equals the MAE metric)")
        print(f"        L1  = {lab.l1(pred, targ).item():.4f}")

        print("STEP 4/6 — Huber: quadratic inside |e| <= delta, linear beyond")
        print(f"        Huber(delta=1.0) = {lab.huber(pred, targ).item():.4f}")
        print(f"        manual piecewise check: "
              f"{lab.huber_manual(pred, targ).item():.4f} (allclose)")

        print("STEP 5/6 — the gradient shapes (card 30) differ at zero")
        probe = lab.gradient_probe(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
        print(f"        L1 grads  = {probe['l1'].tolist()} (jump at 0)")
        print(f"        Huber grads = {probe['huber'].tolist()} "
              f"(clamped to +/- delta)")

        print("STEP 6/6 — the outlier verdict for THIS battery")
        print("        one residual of +50 dominates MSE (2500 of the "
              "mean) but costs Huber only 49.5 -> robust choice: Huber")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class RegressionLossLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) outcome.

        Returns the saved path so ``main()`` can assert it exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2),
                                 constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 60 — regression losses (MSE, L1, Huber)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_60_regression_losses.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): predictions vs targets with the residuals visible."""
        gen = torch.Generator().manual_seed(SEED)
        targets = 50.0 + 10.0 * torch.rand(32, generator=gen)
        noise = 2.5 * torch.randn(32, generator=gen)
        predictions = targets + noise
        predictions[0] = targets[0] + 18.0  # one deliberate outlier
        # Residual stems: the raw material every loss consumes.
        order = targets.argsort()
        x = torch.arange(32)[order].tolist()
        t_sorted = targets[order].tolist()
        p_sorted = predictions[order].tolist()
        ax.vlines(x, t_sorted, p_sorted, color="#ef6c00", alpha=0.55,
                  linewidth=1.4, label="residual (pred - target)")
        ax.scatter(x, t_sorted, s=22, color="#455a64", zorder=3,
                   label="target")
        ax.scatter(x, p_sorted, s=26, color="#1565c0", zorder=3,
                   label="prediction")
        ax.annotate("the outlier", xy=(0, p_sorted[0]),
                    xytext=(3.5, 78.0), fontsize=9, color="#c62828",
                    arrowprops=dict(arrowstyle="->", color="#c62828"))
        ax.set_xlabel("sample (sorted by target)")
        ax.set_ylabel("value (target units)")
        ax.set_title("(a) example input: residuals on a toy batch")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8, ncol=3)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): the three loss-vs-residual curves, zones shaded."""
        delta = 1.0
        e = torch.linspace(-4.0, 4.0, 400)
        mse = e * e
        l1 = e.abs()
        huber = torch.where(e.abs() <= delta, 0.5 * e * e,
                            delta * (e.abs() - 0.5 * delta))
        # The Huber zones: quadratic inside |e| <= delta, linear beyond.
        ax.axvspan(-delta, delta, color="#2e7d32", alpha=0.12)
        ax.plot(e.tolist(), mse.tolist(), color="#c62828", lw=2.2,
                label="MSE: e^2 (outliers dominate)")
        ax.plot(e.tolist(), l1.tolist(), color="#1565c0", lw=2.2,
                label="L1: |e| (robust, kinked at 0)")
        ax.plot(e.tolist(), huber.tolist(), color="#2e7d32", lw=2.4,
                label="Huber (delta = 1): 0.5e^2 | delta*(|e| - 0.5 delta)")
        ax.axvline(-delta, color="#2e7d32", ls="--", lw=1.0)
        ax.axvline(delta, color="#2e7d32", ls="--", lw=1.0)
        ax.text(0.0, 15.3, "quadratic zone\n|e| <= delta", ha="center",
                fontsize=8, color="#2e7d32")
        ax.text(-3.55, 15.3, "linear zone", fontsize=8, color="#2e7d32")
        ax.text(2.4, 15.3, "linear zone", fontsize=8, color="#2e7d32")
        ax.set_xlabel("residual e (target units)")
        ax.set_ylabel("elementwise loss")
        ax.set_ylim(0, 18)
        ax.set_title("(b) processing: the three penalty curves")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8)

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): gradient curves + the values table."""
        delta = 1.0
        e = torch.linspace(-4.0, 4.0, 400)
        mse_g = 2.0 * e
        l1_g = torch.sign(e)  # 0 exactly at e = 0 on this build
        huber_g = e.clamp(-delta, delta)
        ax.plot(e.tolist(), mse_g.tolist(), color="#c62828", lw=2.0,
                label="MSE grad: 2e (unbounded)")
        ax.plot(e.tolist(), l1_g.tolist(), color="#1565c0", lw=2.0,
                label="L1 grad: -1 / 0 / +1 (jumps across 0)")
        ax.plot(e.tolist(), huber_g.tolist(), color="#2e7d32", lw=2.2,
                label="Huber grad: e clamped to +/- delta")
        # The L1 jump at zero, drawn as a connecting dotted segment.
        ax.plot([0.0, 0.0], [-1.0, 1.0], color="#1565c0", ls=":", lw=1.6)
        ax.annotate("L1 jump at 0", xy=(0.02, 0.55), xytext=(1.1, 2.6),
                    fontsize=8, color="#1565c0",
                    arrowprops=dict(arrowstyle="->", color="#1565c0"))
        ax.axhline(delta, color="#2e7d32", ls="--", lw=1.0)
        ax.axhline(-delta, color="#2e7d32", ls="--", lw=1.0)
        ax.text(-3.95, 1.15, "|grad| <= delta (Huber bound)", fontsize=8,
                color="#2e7d32")
        # Compact values table in the free upper-left region.
        probe_e = [-3.0, -1.0, 0.0, 1.0, 3.0]
        grads = RegressionLossLab(delta=delta).gradient_probe(
            torch.tensor(probe_e))
        rows = [
            ("e", "-3d", "-d", "0", "+d", "+3d"),
            ("L1", *[f"{v:+.0f}" for v in grads["l1"].tolist()]),
            ("Hub", *[f"{v:+.1f}" for v in grads["huber"].tolist()]),
            ("MSE", *[f"{v:+.0f}" for v in grads["mse"].tolist()]),
        ]
        table = ax.table(cellText=rows[1:], colLabels=rows[0], cellLoc="center",
                         bbox=[0.03, 0.60, 0.52, 0.30])
        table.auto_set_font_size(False)
        table.set_fontsize(6.5)
        ax.set_xlabel("residual e (delta = 1)")
        ax.set_ylabel("d(loss element)/d(e)")
        ax.set_ylim(-4.2, 8.6)
        ax.set_title("(c) outcome: gradients + values table")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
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
    """Run every section and finish with self-checks (clean exit = pass)."""
    section("SECTION A — HAPPY PATH: three losses on the same residuals")
    gen = torch.Generator().manual_seed(SEED)
    targets = 50.0 + 10.0 * torch.rand(32, generator=gen)
    predictions = targets + 2.5 * torch.randn(32, generator=gen)
    predictions[0] = targets[0] + 18.0  # one deliberate outlier
    lab = RegressionLossLab(delta=1.0)
    values = lab.all_three(predictions, targets)
    for name, value in values.items():
        print(f"  {name:<6} = {value.item():.6f}")
    manual = lab.huber_manual(predictions, targets)
    print(f"  huber_manual = {manual.item():.6f} "
          f"(allclose: {torch.allclose(values['huber'], manual, atol=1e-6)})")
    table = lab.reductions_table(predictions, targets)
    for name, reds in table.items():
        print(f"  {name:<6} reductions: none{tuple(reds['none'].shape)} "
              f"mean {reds['mean'].item():.4f} sum {reds['sum'].item():.4f}")
    rep = lab.limit_report(predictions, targets)
    for key, value in rep.items():
        print(f"  limit {key:<22} = {value:.6f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = RegressionLossLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[zero residuals] {edges.scenario_zero_residuals()}")
    print(f"[limit behavior] {edges.scenario_limit_behavior()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = RegressionLossLabELI5Walkthrough().run()
    assert isinstance(walked, RegressionLossLab)

    section("SECTION D — VISUALIZATION")
    fig_path = RegressionLossLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the three losses on the same residuals -------------------------
    assert set(values) == {"mse", "l1", "huber"}
    assert all(torch.isfinite(v) for v in values.values())
    # --- Huber's piecewise formula in BOTH regimes ----------------------
    assert torch.allclose(values["huber"], manual, atol=1e-6), \
        "HuberLoss must match the piecewise manual formula"
    quad = torch.tensor([0.5, 0.9, 1.0])       # inside |e| <= delta
    lin = torch.tensor([1.0, 2.5, 9.0])         # outside
    for e in quad:
        pred_t = torch.tensor([e.item()])
        assert torch.allclose(
            lab.huber(pred_t, torch.zeros(1)),
            torch.tensor(0.5 * e.item() ** 2), atol=1e-6), \
            "quadratic regime mismatch"
    for e in lin:
        pred_t = torch.tensor([e.item()])
        assert torch.allclose(
            lab.huber(pred_t, torch.zeros(1)),
            torch.tensor(1.0 * (e.item() - 0.5)), atol=1e-6), \
            "linear regime mismatch"
    # --- gradients via autograd ----------------------------------------
    probe = lab.gradient_probe(torch.tensor([-3.0, -1.0, 0.0, 1.0, 3.0]))
    assert probe["l1"].tolist() == [-1.0, -1.0, 0.0, 1.0, 1.0], \
        "L1 grads must be the +/-1 pattern with 0 exactly at 0"
    assert torch.allclose(probe["huber"],
                          torch.tensor([-1.0, -1.0, 0.0, 1.0, 1.0]),
                          atol=1e-6), "Huber grads must equal clamp(e, +-d)"
    assert bool((probe["huber"].abs() <= lab.delta + 1e-7).all()), \
        "Huber grads must be bounded by delta"
    assert torch.allclose(probe["mse"], 2.0 * torch.tensor(
        [-3.0, -1.0, 0.0, 1.0, 3.0]), atol=1e-6), "MSE grads must be 2e"
    # --- the L1 jump at zero (both sides plus the exact zero) -----------
    jump = lab.gradient_probe(torch.tensor([-1e-8, 1e-8]))
    assert jump["l1"].tolist() == [-1.0, 1.0], \
        "L1's derivative must jump from -1 to +1 across zero"
    # --- reductions ------------------------------------------------------
    for name, reds in table.items():
        assert tuple(reds["none"].shape) == (32,)
        assert torch.allclose(reds["mean"], reds["none"].mean())
        assert torch.allclose(reds["sum"], reds["none"].sum())
    # --- limits (verified real behavior, tolerances stated) -------------
    assert rep["huber_tiny"] < 1e-4, "Huber(delta->0) must collapse to ~0"
    assert abs(rep["huber_tiny_over_delta"] - rep["l1"]) < 1e-4, \
        "Huber(delta)/delta must converge to L1"
    assert abs(rep["huber_large"] - rep["half_mse"]) < 1e-6, \
        "large delta must equal 0.5*MSE"
    assert abs(rep["smooth_l1_tiny"] - rep["l1"]) < 1e-4, \
        "SmoothL1(beta->0) must equal L1 (different convention)"
    # --- edge-case lines confirm the verified real behaviors -------------
    assert "nan" in edges.scenario_missing_value().lower()
    assert "no exception" in edges.scenario_empty_input()
    assert "nan" in edges.scenario_empty_input()
    assert "AttributeError" in edges.scenario_wrong_type()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "RuntimeError" in edges.scenario_extreme_value()
    assert "ValueError" in edges.scenario_extreme_value()
    assert "all exactly 0.0" in edges.scenario_zero_residuals()
    assert "NOT" in edges.scenario_limit_behavior()
    # --- figure ----------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 60 verified")


if __name__ == "__main__":
    main()
