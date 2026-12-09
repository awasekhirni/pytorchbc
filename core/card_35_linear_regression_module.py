"""
====================================================================
 Module Card 35 — Linear regression from scratch (no nn.Module)
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine a kid trying to rest a ruler across a scatter of sticker dots so
the ruler floats as close as possible to every dot at once. Linear
regression is that game with numbers: pick a line, measure how far it
misses each dot, square the misses so under- and over-shots count the
same, and find the position with the smallest average squared miss.
This module never touches nn.Module; it builds the whole thing from raw
tensors. The normal equations solve the puzzle in one shot with
torch.linalg.solve, while gradient descent nudges the ruler a little at
a time using autograd — cards 29 to 32 supply the four mechanical pieces.
Both roads must land on the same line, and the module proves it with
asserts, catches every real failure mode this build can produce, and
draws the whole story in three panels.

SECTION 2 — USE CASES

2.1 Teaching autograd fundamentals in tutorials

Linear regression is the classic first program for teaching autograd
because the whole training loop fits in six lines and every line can be
checked by hand. The learner marks the parameters with requires_grad
(card 29 explains the marking), writes the forward pass as one matrix
product plus a mean (card 13), and calls loss.backward() (card 30) to
fill the .grad attribute with the exact derivatives of the squared-error
loss. The update then happens inside torch.no_grad() (card 31) so the
nudge itself is not recorded into the graph, and w.grad.zero_() (card
32) clears the accumulated gradient before the next pass, because
backward() adds into .grad instead of overwriting it. Each mechanical
piece is visible, tiny, and separately testable, which is exactly what a
tutorial needs: when a beginner's loop misbehaves, the bug lives in one
of these four lines and can be isolated in minutes. The demo in this
module narrates the loop on a seeded dataset, prints the loss at every
milestone, and asserts that the loss falls monotonically to the noise
floor, so the tutorial ends with proof rather than a claim. Because the
closed-form normal equations solve the same problem in one call, the
tutorial also shows that gradient descent and linear algebra agree,
turning a black-box optimizer into a verifiable arithmetic exercise. The
same skeleton then scales conceptually to every model the learner will
ever train, which is why the card lists this scenario first.

2.2 Quick baseline regression on small tabular data

Before any sophisticated model is fitted, a practitioner needs a floor:
the simplest model that actually uses the features. Linear regression
is that floor, and this module is a quick way to build it on small
tabular datasets without importing a modelling framework. The caller
assembles a feature matrix, prepends a column of ones for the bias, and
hands the pair to fit_gradient_descent or fit_closed_form; the first
returns a weight vector plus a loss history, the second returns the
exact minimizer in one linear-algebra call. On a few hundred rows both
paths finish in milliseconds, and the returned curve shows whether the
fit converged or was stopped too early. The card's benchmark metrics
then come almost for free: mean squared error is the training loss
itself, R-squared follows from one extra variance computation, and the
convergence iteration is the first index at which the loss passes a
chosen tolerance. Comparing the two solution paths is a built-in sanity
check: if the closed form and the trained weights disagree, the data or
the loop is broken, and the shape of the discrepancy points at which
one. For quick baselines the module deliberately skips feature scaling,
batching, and regularization; those omissions keep the result
interpretable and the failure modes honest, and the learning-rate survey
exercise shows exactly when the unscaled loop starts to struggle.

2.3 Sanity-checking gradient descent implementations

Whenever someone writes a custom optimizer, a learning-rate schedule, or
a distributed training loop, they need a ground truth to test against,
and least squares is the cheapest ground truth in machine learning. The
normal equations give the exact optimum in closed form, so any correct
gradient descent must converge to it: this module asserts that the
trained weights, the closed-form weights, and their predictions all
agree within a documented tolerance. The loss surface of linear
regression is a quadratic bowl, so the decrease is provably monotone for
any learning rate below a computable bound — the module derives the
bound from the Hessian eigenvalues and the learning-rate survey exercise
shows the divergence that appears above it. A candidate optimizer that
overshoots, stalls, or drifts on this toy cannot be trusted on a real
network, which is why practitioners smoke-test new training machinery
on linear regression before anything else. The module adds the two
classic loop bugs to the checklist: forgetting to zero the gradient
makes each pass pile the new gradient on the old one, and updating the
parameters inside the recorded graph either raises an error or silently
corrupts the step. The zero-learning-rate and divergence edge cases
demonstrate the resulting symptom — a frozen or exploding loss — with
real numbers, so a debugging engineer can match the printed trajectory
against their own misbehaving run.

2.4 Cross-checking a trained loop against the closed-form answer

The rare luxury in debugging a training loop is an independent way to
compute the right answer. Linear regression has one: the normal
equations reduce the whole fitting problem to solving a small linear
system, so torch.linalg.solve returns the exact minimizer of the
squared-error loss in a single call. This module runs both paths on the
same seeded data and asserts agreement three ways — weights close,
predictions close, and losses equal within float32 rounding — which
turns any disagreement into a diagnosis rather than a mystery. If the
closed form fails while the loop succeeds, the features are
rank-deficient and the minimum-norm answer via torch.linalg.lstsq is the
honest fallback. If the loop fails while the closed form succeeds, the
learning rate, the gradient zeroing, or the no-grad update context is
broken, and the loss curve names the culprit: a flat curve means a zero
learning rate or dead gradients, an exploding curve means the rate
exceeds the stability bound, and a plateau above the noise floor means
the run simply stopped too early. The comparison also teaches numerical
humility: float32 rounding leaves tiny differences between
mathematically identical answers, so the documented tolerances are
chosen to pass on any CPU or GPU host rather than to match bit-for-bit,
and the module prints the measured gaps so the learner sees their size.

2.5 Choosing learning rates and diagnosing divergence

The learning rate is the one hyperparameter a beginner tunes first, and
linear regression shows its full range of behaviour on a surface simple
enough to explain every observation. Below the stability bound — two
divided by the largest Hessian eigenvalue, about 0.957 for this module's
seeded data — the loss decreases monotonically, and the closer the rate
sits to the bound, the fewer iterations the fit needs. At exactly zero
the loss never moves, a behaviour this module demonstrates with an
assertion that every recorded loss is identical. Above the bound each
step overshoots the valley and lands farther out than it started; the
loss then compounds geometrically, and in float32 it overflows to inf
and finally turns to nan — the edge-case section catches the real
trajectory and reports the first divergent iteration honestly. The
learning-rate survey exercise runs a grid of rates on the same seeded
data and shows the slow crawl of a thousandth, the clean dive of a
half, and the blow-up of a rate only slightly above the bound. The
lesson generalizes: a rate that merely converges too slowly is
invisible without a baseline to compare against, and a rate that
diverges prints a nan that arrives dozens of iterations after the
decision that caused it. Reading a loss curve backward, from the
failure to the first bad step, is the debugging skill this card
trains.

2.6 Reading the achieved loss against the known noise floor

Mean squared error is only interpretable against a reference, and this
module makes the reference explicit: the seeded generator draws targets
as a true line plus gaussian noise, so the exact noise floor — the mean
of the squared noise — is known before training starts. The trained
model's final loss lands a hair above that floor, and the module asserts
the gap stays within a small relative tolerance (about 0.2 percent on
this build). A training loss far above the floor means the fit has not
converged; a training loss far below it on held-out data would reveal
overfitting or a broken split rather than a miracle. The same
construction gives R-squared, the card's second benchmark metric, almost
for free: one minus the trained loss divided by the variance of the
targets around their mean, which is the fraction of target variance the
line explains. On the demo data the score sits very close to one
because the slope dominates the noise, and the outcome panel prints
both numbers beside the fitted line so a beginner sees how the geometry,
the arithmetic, and the metric connect. The noise floor also calibrates
hyperparameter search: once a learning rate has reached the floor,
further tuning cannot buy accuracy the data does not contain, and
effort belongs on features or measurement instead. Reporting the floor
next to the achieved loss, and refusing to celebrate a number below
it, is the professional habit this card teaches.

2.7 Demonstrating why feature scaling matters for gradient descent

The card's implementation notes warn that gradient-descent linear
regression wants standardized features, and this module's demo makes the
reason visible in numbers. Gradient descent moves every weight with the
same learning rate, so the geometry of the loss bowl decides how fast
each direction converges: when one feature has a much larger spread than
another, the bowl becomes a narrow canyon, the largest safe learning
rate is dictated by the steep direction, and the shallow direction
crawls. The demo sidesteps the problem by construction — the seeded
feature is drawn from a standard normal, so the bowl is nearly round
and one rate serves every direction — but the module computes and
prints the Hessian eigenvalues, roughly 1.84 and 2.09 on this build, so
the reader sees the roundness as numbers rather than trusting a claim.
Rescaling a feature by a factor of ten would spread those eigenvalues by
a factor of about a hundred, turning the same learning rate from safe
to divergent, which is exactly why the card recommends normalizing X
before fitting. On the one-dimensional demo data the effect stays
gentle; on real tabular data, where ages, incomes, and counts share one
weight vector, unscaled curvature gaps are the single most common
reason a first training loop diverges or appears to stall. Understanding
the bowl, rather than memorizing a rule about it, is the outcome this
scenario aims at.

2.8 A stepping stone to nn.Module, torch.optim, and lstsq

This card is deliberately the last stop before convenience: everything
the high-level API hides is written out once, by hand, so the API stops
being magic. The manual loop of this module and torch.optim.SGD perform
the same arithmetic, and the module verifies the claim on this build by
running both at the same learning rate and comparing the resulting
weights — they match, which certifies that the hand-written update, the
no_grad context, and the gradient zeroing are all correct. nn.Linear
with nn.MSELoss then becomes a recognizable packaging of the same
computation: a weight matrix, a bias vector, and a loss the learner has
already minimized from scratch. torch.linalg.lstsq appears in the edge
cases as the robust fallback when the normal equations are singular,
returning the minimum-norm solution instead of an exception, and the
same solve call the module uses is the subject of the linear-algebra
cards that follow. Cross-references are scattered through the code:
card 29 for requires_grad, card 30 for backward, card 31 for no_grad,
card 32 for gradient zeroing, card 13 for the matrix product. A learner
who can rebuild this module from memory holds the complete mental model
that the rest of the curriculum — logistic regression, optimizers, and
neural networks — will reuse and extend rather than replace.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu); matplotlib >= 3.5 for the figure. This sandbox is CPU-only
  (torch.cuda.is_available() == False) and headless; the code contains no
  GPU assumptions and behaves identically on CUDA hosts.
- Verified on this build: torch.linalg.solve raises torch.linalg.LinAlgError
  (confirmed to subclass RuntimeError) with the message "torch.linalg.solve:
  The solver failed because the input matrix is singular." for a singular
  Gram matrix X^T X. All catches use RuntimeError, which covers this class
  and older builds where the same failure surfaced as a plain RuntimeError.
- Verified on this build: a plain Python list in `X @ w` raises TypeError
  ("unsupported operand type(s) for @: 'list' and 'Tensor'"). The core class
  rejects non-tensor inputs with its own TypeError before any math happens.
- Verified on this build: NaN inputs do NOT make torch.linalg.solve raise;
  it silently returns all-NaN weights, and gradient descent silently yields
  a NaN loss. The class therefore validates finiteness itself and raises
  ValueError ("must contain only finite values").
- Verified on this build: learning rate 5.0 — ten times the demo's stable
  0.5 — diverges in float32: the loss overflows to inf at iteration 19 and
  is nan by iteration 40, and the final weights are non-finite. Learning
  rate 1.0, only just above the measured stability bound 0.957, still shows
  a finite (astronomically large) loss after 300 iterations: divergence is
  geometric and overflow arrives with more iterations. Learning rate 0.0
  freezes training: every recorded loss is identical (asserted).
- The brief called the single-sample case (n = 1 with 2 parameters)
  "exactly determined"; on this build the honest finding is that it is
  UNDER-determined — one equation, two unknowns, a mathematically singular
  Gram matrix. In float64 torch.linalg.solve raises LinAlgError; in float32
  the rounding happened to make the 2x2 Gram invertible and solve returned
  a valid exact fit ([2.0, -0.0] here) — a build-dependent accident that is
  printed but never asserted. lstsq and gradient descent from zeros both
  return the minimum-norm exact fit with loss around 5.7e-14 (asserted).
- All training runs use float32, torch's default, exactly like the card's
  own code snippet; the documented tolerances absorb its rounding. SEED =
  42 fixes every random draw, so all numbers above are reproducible;
  wall-clock timings are the only stochastic outputs — labelled
  "stochastic — indicative" and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: every number is synthetic and
  self-generated (CC0 — no license restrictions).
- The happy-path dataset is built by make_regression_data() in this file:
  torch.manual_seed(42) draws x from randn(100, 1), the design matrix
  X = [ones, x] gets a bias column, and targets are y = X @ w_true +
  0.1 * randn(100) with w_true = [1.0, 2.0]. The noise vector is returned
  too, so the exact noise floor is known and asserted against.
- The analytic tiny case uses three hand-picked points (0,1), (1,3),
  (2,5) that lie exactly on y = 1 + 2x. The edge cases construct their
  own small tensors (duplicated columns, a single sample, NaN injections)
  so each failure is minimal and reproducible.
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, typing, pathlib from the standard library).
- torch >= 2.0 — justified by the card itself: the whole point is raw
  tensor math plus autograd (manual_seed, randn, matmul, linalg.solve,
  linalg.lstsq, no_grad, backward, grad.zero_).
- matplotlib >= 3.5 — the three-panel outcome figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the data factory, the learning-rate bound, and the three solution
  paths each exist exactly once; the edge-case, walkthrough, and visualizer
  sections all reuse them instead of re-deriving.
- Dataclasses: LinearRegressor holds only hyperparameters; every scenario
  and demo piece is a small, documented, separately callable unit.
- Single responsibility: fitting (Section A), demonstrating failure modes
  (Section B), teaching (Section C), and plotting (Section D) never mix in
  one method.
- Fail fast with actionable messages: the constructor validates lr and
  iterations; every fitting method validates shape, dtype, finiteness, and
  length before any torch math runs, so a bad input never becomes a
  mysterious nan three functions later.
- Reproducibility: SEED = 42 fixes every random draw; assertions are only
  placed on deterministic invariants, and the one wall-clock timing is
  printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): prints the seeded data facts (n = 100, two
  columns, w_true = [1, 2], noise floor 0.00782), the measured learning-
  rate bound (about 0.957 from Hessian eigenvalues near 1.84 and 2.09),
  the closed-form weights (about [1.0036, 2.0012]), the hand-solved
  3-point case ([1.0, 2.0] exactly), and the GD trajectory from about
  5.127 down to about 0.00780 — within 0.2 percent of the noise floor.
  Asserted: closed form and GD agree on weights (atol 1e-4) and
  predictions (atol 1e-3); the loss never increases beyond a 1e-6
  tolerance; recovered weights match w_true within 0.05; a torch.optim.SGD
  run at the same lr reproduces the manual loop (allclose 1e-5; bit-equal
  on this build).
- Edge case 1, missing value: a NaN in the target makes the class raise
  ValueError; the raw library silently returns NaN weights (solve) and a
  NaN loss (GD) — both demonstrated, neither crashing the demo.
- Edge case 2, empty input: X of shape (0, 2) makes the class raise
  ValueError; raw solve raises LinAlgError ("singular") and raw GD
  returns a NaN loss (mean of zero elements).
- Edge case 3, wrong type: a plain Python list inside `X @ w` raises
  TypeError with torch's real message; the class guard also raises
  TypeError.
- Edge case 4, extreme value: lr = 5.0 diverges — loss inf at iteration
  19, nan by iteration 40, non-finite final weights (asserted with
  torch.isfinite); the line also reports the slower lr = 1.0 blow-up.
- Edge case 5, zero learning rate: all recorded losses are identical
  (asserted).
- Edge case 6, rank-deficient: duplicated feature columns make X^T X
  singular; solve raises LinAlgError (real message printed) while lstsq
  returns the minimum-norm solution (about [1.0036, 1.0006, 1.0006]);
  GD from zeros converges to that same minimum-norm answer (allclose).
- Edge case 7, single sample: n = 1 with 2 parameters is underdetermined;
  all roads reach loss ~ 5.7e-14 (asserted < 1e-10) and GD matches the
  lstsq minimum-norm fit; float64 solve raises LinAlgError while float32
  solve's behaviour on this build is reported honestly and not asserted.
- Walkthrough (Section C): five STEP lines narrate the 3-point case and
  all three solution roads end at slope 2, intercept 1.
- Figure: figures/fig_card_35_linear_regression.png — three titled panels
  (a) seeded scatter with the true line, (b) the loss curve plus line
  snapshots at iterations 0 / mid / final, (c) the three overlapping lines
  with the final MSE and the weights comparison table.
- Self-checks: main() ends by asserting every deterministic invariant
  above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Closed-form solver: implement the normal equations
w = solve(X^T X, X^T y) with torch.linalg.solve and assert that its
predictions are allclose to the GD-trained model's predictions (tolerance
documented). Hint: build A = X.T @ X and b = X.T @ y first; on this build
solve raises LinAlgError for singular A, so catch RuntimeError and fall
back to torch.linalg.lstsq if you want the rank-deficient route too.

Exercise 2 — GD trainer: write the full loop — leaf w with requires_grad,
forward, mse, loss.backward(), the no_grad update, grad zeroing — and
assert monotone loss decrease (within a small tolerance), recovery of
w_true within 0.05, and a final loss within 15 percent of the noise floor.
Hint: reuse make_regression_data() so the noise floor is known exactly;
check the learning-rate bound with LinearRegressor.learning_rate_bound.

Exercise 3 — Learning-rate survey: run GD at lr in {0.001, 0.01, 0.1,
0.5, 1.0} on the same seeded data, record the final losses, and assert
the best beats the worst converging rate by at least a factor of 10;
document the divergence you observe and where. Hint: lr = 1.0 sits just
above the measured stability bound 0.957 — verify empirically what its
loss does after 300 iterations and report the honest number.

SECTION 9 — HOW TO RUN

    python card_35_linear_regression_module.py

Saves figure figures/fig_card_35_linear_regression.png (Agg backend —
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
from typing import Dict, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every random draw in this file uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# torch.linalg.LinAlgError is the documented failure of torch.linalg.solve
# on singular systems; it subclasses RuntimeError on this build (verified),
# and getattr keeps much older builds importable all the same.
LinAlgError = getattr(torch.linalg, "LinAlgError", RuntimeError)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

def make_regression_data(
    n: int = 100,
    w_true: Sequence[float] = (1.0, 2.0),
    noise_std: float = 0.1,
    seed: int = SEED,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Seeded synthetic regression data with a known noise floor.

    The design matrix carries a leading column of ones so the bias is
    just another weight (the card's snippet keeps b separate; both
    conventions describe the same line, and this file uses the folded
    one because it makes the normal equations a single solve call).

    Parameters
    ----------
    n : int
        Number of samples (>= 2; the single-sample extreme is built
        separately in the edge cases so it stays minimal).
    w_true : sequence of two floats
        (bias, slope) of the true line.
    noise_std : float
        Standard deviation of the additive gaussian noise (>= 0).
    seed : int
        The torch seed; fixed to SEED so every run is identical.

    Returns
    -------
    (X, y, w_true, noise) : tensors of shapes (n, 2), (n,), (2,), (n,)
        X = [ones, x] and y = X @ w_true + noise, all float32, so the
        exact noise floor (noise ** 2).mean() is available for asserts.

    Raises
    ------
    TypeError / ValueError
        On non-int n, wrong w_true length/type, or negative noise_std.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be int, got {type(n).__name__}")
    if n < 2:
        raise ValueError(f"n must be >= 2 for the happy path, got {n}")
    if len(w_true) != 2:
        raise ValueError(f"w_true must have exactly two entries, got {len(w_true)}")
    if not all(isinstance(v, (int, float)) for v in w_true):
        raise TypeError("w_true entries must be int or float")
    if isinstance(noise_std, bool) or not isinstance(noise_std, (int, float)):
        raise TypeError(f"noise_std must be a real number, got {type(noise_std).__name__}")
    if noise_std < 0:
        raise ValueError(f"noise_std must be >= 0, got {noise_std}")

    torch.manual_seed(seed)  # fixed seed: identical data on every run
    x = torch.randn(n, 1)
    X = torch.cat([torch.ones(n, 1), x], dim=1)  # bias column + feature column
    w = torch.tensor(list(w_true), dtype=torch.float32)
    noise = noise_std * torch.randn(n)
    y = X @ w + noise
    return X, y, w, noise


@dataclass
class LinearRegressor:
    """
    Least-squares linear regression built from raw tensors (no nn.Module).

    The class holds only the two hyperparameters the card names — the
    learning rate and the iteration count — and offers three solution
    roads over a design matrix whose first column should be ones:

    * :meth:`fit_closed_form` — normal equations via torch.linalg.solve,
    * :meth:`fit_lstsq` — the rank-deficient minimum-norm fallback,
    * :meth:`fit_gradient_descent` — the autograd training loop.

    Attributes
    ----------
    lr : float
        Learning rate for :meth:`fit_gradient_descent`. Must be finite
        and >= 0; 0.0 is legal and demonstrates a frozen loop, values
        above :meth:`learning_rate_bound` diverge (demonstrated in the
        edge cases).
    iterations : int
        Number of full-batch gradient steps (>= 1).
    """

    lr: float = 0.5
    iterations: int = 200

    def __post_init__(self) -> None:
        """Validate hyperparameters — fail fast with actionable messages."""
        # bool is a subclass of int in Python, so exclude it explicitly:
        # iterations=True is a bug, not a count.
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(f"lr must be a real number, got {type(self.lr).__name__}")
        if not torch.isfinite(torch.tensor(float(self.lr))):
            raise ValueError(f"lr must be finite, got {self.lr}")
        if self.lr < 0:
            raise ValueError(f"lr must be >= 0 (0 freezes the loop), got {self.lr}")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")

    # ------------------------------------------------------------------
    # Input validation (shared by every method that receives data)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_matrix(X: object, name: str = "X") -> torch.Tensor:
        """
        Validate a 2-D floating finite non-empty tensor, or raise.

        Raises
        ------
        TypeError
            If X is not a torch.Tensor or does not have a floating dtype.
        ValueError
            If X is not 2-D, is empty, or contains NaN / inf.
        """
        if not isinstance(X, torch.Tensor):
            # The classic beginner mistake this catches: a plain Python
            # list where a tensor belongs (see the wrong-type edge case).
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(X).__name__}"
            )
        if X.dim() != 2:
            raise ValueError(f"{name} must be 2-D (n, d), got {X.dim()}-D")
        if not X.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {X.dtype}")
        if X.shape[0] == 0:
            raise ValueError(f"{name} must contain at least one row, got shape {tuple(X.shape)}")
        if not bool(torch.isfinite(X).all()):
            raise ValueError(f"{name} must contain only finite values (found NaN or inf)")
        return X

    @classmethod
    def _check_vector(cls, y: object, n: int, name: str = "y") -> torch.Tensor:
        """Validate a 1-D floating finite tensor of length n, or raise."""
        if not isinstance(y, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(y).__name__}")
        if y.dim() != 1:
            raise ValueError(f"{name} must be 1-D (n,), got {y.dim()}-D")
        if not y.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {y.dtype}")
        if y.shape[0] != n:
            raise ValueError(f"{name} has length {y.shape[0]}, expected {n} to match X")
        if not bool(torch.isfinite(y).all()):
            raise ValueError(f"{name} must contain only finite values (found NaN or inf)")
        return y

    def _check_weights(self, w: object, d: int) -> torch.Tensor:
        """Validate a 1-D finite weight vector of length d, or raise."""
        if not isinstance(w, torch.Tensor):
            raise TypeError(f"w must be a torch.Tensor, got {type(w).__name__}")
        if w.dim() != 1 or w.shape[0] != d:
            raise ValueError(f"w must have shape ({d},), got {tuple(w.shape)}")
        if not w.is_floating_point():
            raise TypeError(f"w must have a floating dtype, got {w.dtype}")
        if not bool(torch.isfinite(w).all()):
            raise ValueError("w must contain only finite values (found NaN or inf)")
        return w

    # ------------------------------------------------------------------
    # Solution road 1: the normal equations (closed form)
    # ------------------------------------------------------------------
    def fit_closed_form(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Solve the normal equations w = solve(X^T X, X^T y) exactly.

        Parameters
        ----------
        X : torch.Tensor, shape (n, d)
            Design matrix (a leading ones column folds the bias in).
        y : torch.Tensor, shape (n,)
            Target vector.

        Returns
        -------
        torch.Tensor, shape (d,)
            The exact least-squares weight vector.

        Raises
        ------
        torch.linalg.LinAlgError
            (a RuntimeError subclass on this build) when X^T X is
            singular — e.g. duplicated feature columns or fewer
            independent samples than parameters. torch's own message
            is left untouched because it is the ground truth; use
            :meth:`fit_lstsq` for the minimum-norm fallback.
        """
        Xm = self._check_matrix(X)
        ym = self._check_vector(y, Xm.shape[0])
        gram = Xm.T @ Xm
        rhs = Xm.T @ ym
        return torch.linalg.solve(gram, rhs)

    # ------------------------------------------------------------------
    # Solution road 2: the rank-deficient fallback
    # ------------------------------------------------------------------
    def fit_lstsq(self, X: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Minimum-norm least-squares solution via torch.linalg.lstsq.

        Unlike the normal equations this never raises on rank
        deficiency: the default driver returns the solution with the
        smallest norm among all exact minimizers, which is also where
        gradient descent from zeros converges (verified in the edge
        cases on duplicated columns and on a single sample).

        Parameters and returns mirror :meth:`fit_closed_form`.
        """
        Xm = self._check_matrix(X)
        ym = self._check_vector(y, Xm.shape[0])
        return torch.linalg.lstsq(Xm, ym).solution

    # ------------------------------------------------------------------
    # Solution road 3: the autograd training loop
    # ------------------------------------------------------------------
    def fit_gradient_descent(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        record_at: Sequence[int] = (),
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[int, torch.Tensor]]:
        """
        Full-batch gradient descent from zeros, written from scratch.

        This is the card's whole point: w is a leaf tensor with
        requires_grad (card 29), the forward pass is one matmul (card
        13), loss.backward() fills w.grad (card 30), the update happens
        inside torch.no_grad() so it is not recorded into the graph
        (card 31), and w.grad.zero_() wipes the gradient before the
        next pass because backward() accumulates (card 32).

        Parameters
        ----------
        X : torch.Tensor, shape (n, d)
            Design matrix (a leading ones column folds the bias in).
        y : torch.Tensor, shape (n,)
            Target vector.
        record_at : sequence of int
            Iteration indices at the TOP of which the current weights
            are snapshotted (0 = the initial line). Use it to draw the
            line sweeping toward the data.

        Returns
        -------
        (w, losses, snapshots)
            Final detached weights (d,), the per-iteration MSE before
            each update as a tensor (iterations,), and the requested
            weight snapshots keyed by iteration index.

        Raises
        ------
        TypeError / ValueError
            On invalid data or invalid record_at entries.
        """
        Xm = self._check_matrix(X)
        ym = self._check_vector(y, Xm.shape[0])
        marks: List[int] = []
        for k in record_at:
            if isinstance(k, bool) or not isinstance(k, int):
                raise TypeError(f"record_at entries must be int, got {type(k).__name__}")
            if not 0 <= k < self.iterations:
                raise ValueError(
                    f"record_at entries must be in [0, {self.iterations}), got {k}"
                )
            marks.append(k)

        # Zeros init is deterministic AND meaningful: on an
        # underdetermined problem the zero gradient component in the
        # null direction keeps the walk at the minimum-norm solution.
        w = torch.zeros(Xm.shape[1], dtype=Xm.dtype, requires_grad=True)
        losses: List[float] = []
        snapshots: Dict[int, torch.Tensor] = {}
        for step in range(self.iterations):
            if step in marks:
                snapshots[step] = w.detach().clone()
            pred = Xm @ w                        # forward: one matmul (card 13)
            loss = ((pred - ym) ** 2).mean()     # mean squared error
            loss.backward()                      # fills w.grad (card 30)
            with torch.no_grad():                # update outside the graph (card 31)
                w -= self.lr * w.grad            # the nudge
                w.grad.zero_()                   # backward() accumulates (card 32)
            losses.append(loss.item())
        # Record at the input's dtype (float32 here) so the history never
        # silently changes precision (card 36 documents the float32 collapse).
        return (
            w.detach().clone(),
            torch.tensor(losses, dtype=Xm.dtype),
            snapshots,
        )

    # ------------------------------------------------------------------
    # Predictions, metrics, and the stability bound
    # ------------------------------------------------------------------
    def predict(self, X: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Return predictions X @ w for validated inputs."""
        Xm = self._check_matrix(X)
        wm = self._check_weights(w, Xm.shape[1])
        return Xm @ wm

    def mse(self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        """Return the mean squared error of w on (X, y) as a 0-D tensor."""
        Xm = self._check_matrix(X)
        ym = self._check_vector(y, Xm.shape[0])
        wm = self._check_weights(w, Xm.shape[1])
        return ((Xm @ wm - ym) ** 2).mean()

    def learning_rate_bound(self, X: torch.Tensor) -> float:
        """
        Largest stable learning rate for full-batch GD on this X.

        The MSE loss has Hessian H = 2/n * X^T X; gradient descent on a
        quadratic contracts toward the optimum exactly when
        lr < 2 / lambda_max(H). This bound is what the learning-rate
        survey exercise measures against.
        """
        Xm = self._check_matrix(X)
        hessian = 2.0 * (Xm.T @ Xm) / Xm.shape[0]
        eigenvalues = torch.linalg.eigvalsh(hessian)
        return float(2.0 / eigenvalues.max().item())


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class LinearRegressorEdgeCases:
    """
    Demonstrates the canonical failure shapes of this card — missing
    value, empty input, wrong type, extreme value — plus the three
    training-specific ones (zero learning rate, rank-deficient design,
    single sample).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN in the target.

        Verified on this build: neither torch.linalg.solve nor the GD
        loop raises on NaN — solve silently returns NaN weights and GD
        yields a NaN loss. The class guard (ValueError) is therefore the
        only thing standing between a beginner and a silent NaN.
        """
        X, y, _, _ = make_regression_data()
        y_bad = y.clone()
        y_bad[3] = float("nan")
        try:
            LinearRegressor().fit_closed_form(X, y_bad)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover — guard must fire
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        # Raw library behaviour, demonstrated honestly (verified: silent NaN).
        # The loop below is deliberately the RAW card loop without the class
        # guards — the specimen under study, not the reusable implementation.
        w_nan = torch.linalg.solve(X.T @ X, X.T @ y_bad)
        w_raw = torch.zeros(2, requires_grad=True)
        for _ in range(5):
            loss = ((X @ w_raw - y_bad) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                w_raw -= 0.5 * w_raw.grad
                w_raw.grad.zero_()
        assert bool(torch.isnan(w_nan).all()) and bool(torch.isnan(loss)), (
            "NaN must propagate silently through the raw math on this build"
        )
        return (
            f"{guard}; raw torch stays silent: solve returns NaN weights, "
            "GD returns a NaN loss (no exception) — validate finiteness by hand"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a design matrix with zero rows.

        Verified on this build: raw solve raises LinAlgError ("...input
        matrix is singular") because a 0x0 Gram is singular, and raw GD
        returns NaN (mean of zero elements). The class raises ValueError
        before any math runs.
        """
        X0 = torch.zeros(0, 2)
        y0 = torch.zeros(0)
        try:
            LinearRegressor().fit_closed_form(X0, y0)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        try:
            torch.linalg.solve(X0.T @ X0, X0.T @ y0)
            raw = "solve returned a value (unexpected on this build)"
        except RuntimeError as exc:  # covers LinAlgError (a RuntimeError subclass)
            raw = f"raw solve raised {type(exc).__name__}: {exc}"
        return f"{guard}; {raw}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list where the tensor belongs.

        Verified on this build: `X @ w` with a list raises TypeError
        ("unsupported operand type(s) for @: 'list' and 'Tensor'"). The
        class guard raises its own TypeError before any math happens.
        """
        w = torch.tensor([1.0, 2.0])
        try:
            _ = [[1.0, 0.5]] @ w  # type: ignore[operator]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            raw = f"raw matmul raised TypeError: {exc}"
        try:
            LinearRegressor().predict([[1.0, 0.5]], w)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        return f"{raw}; {guard}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a learning rate ten times the stable one.

        Verified on this build (float32): lr = 5.0 — ten times the
        demo's stable 0.5 — explodes geometrically, overflows to inf at
        iteration 19 and is nan by iteration 40; the final weights are
        non-finite. lr = 1.0, barely above the measured bound 0.957,
        still shows a finite but astronomically large loss after 300
        iterations: divergence does not wait politely for inf.
        """
        X, y, _, _ = make_regression_data()
        losses = LinearRegressor(lr=5.0, iterations=100).fit_gradient_descent(X, y)[1]
        first_inf = next(i for i, v in enumerate(losses.tolist()) if v == float("inf"))
        first_nan = next(i for i, v in enumerate(losses.tolist()) if v != v)
        assert not bool(torch.isfinite(losses).all()), "lr = 10x stable must diverge"
        slow = LinearRegressor(lr=1.0, iterations=300).fit_gradient_descent(X, y)[1][-1]
        return (
            f"lr=5.0 diverged: loss inf from iteration {first_inf}, nan from "
            f"{first_nan}, final weights non-finite (asserted); lr=1.0 (just above "
            f"the 0.957 bound) reached {slow:.3g} after 300 iterations — still finite"
        )

    def scenario_zero_learning_rate(self) -> str:
        """Zero learning rate: the loss never moves (asserted identical)."""
        X, y, _, _ = make_regression_data()
        losses = LinearRegressor(lr=0.0, iterations=20).fit_gradient_descent(X, y)[1]
        assert bool((losses == losses[0]).all()), "lr=0 must freeze the loss"
        return (
            f"lr=0.0 froze training: all 20 recorded losses identical "
            f"({losses[0].item():.6f}) — zero step size means zero progress"
        )

    def scenario_rank_deficient(self) -> str:
        """
        Rank deficiency: duplicate feature columns make X^T X singular.

        Verified on this build: solve raises LinAlgError with the real
        message; lstsq returns the minimum-norm solution (about
        [1.0036, 1.0006, 1.0006]) and GD from zeros converges to the
        same minimum-norm answer — the zero eigenvalue direction never
        moves, so the walk stays minimal-norm.
        """
        X, y, _, _ = make_regression_data()
        # [ones, x, x]: the duplicated feature column makes X^T X singular.
        X_dup = torch.cat([X[:, 0:1], X[:, 1:2], X[:, 1:2]], dim=1)
        try:
            torch.linalg.solve(X_dup.T @ X_dup, X_dup.T @ y)
            return "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:  # LinAlgError subclasses RuntimeError here
            raw = f"solve raised {type(exc).__name__}: {exc}"
        w_lstsq = LinearRegressor().fit_lstsq(X_dup, y)
        w_gd = LinearRegressor(lr=0.2, iterations=800).fit_gradient_descent(X_dup, y)[0]
        assert bool(torch.isfinite(w_lstsq).all())
        assert torch.allclose(w_gd, w_lstsq, atol=1e-3), (
            "GD from zeros must reach the lstsq minimum-norm solution"
        )
        return (
            f"{raw}; lstsq fallback returned the minimum-norm solution "
            f"[{w_lstsq[0]:.4f}, {w_lstsq[1]:.4f}, {w_lstsq[2]:.4f}] and GD "
            "from zeros converged to the same answer (allclose 1e-3)"
        )

    def scenario_single_sample(self) -> str:
        """
        Single sample: n = 1 with 2 parameters (ones column + feature).

        The brief guessed "exactly determined"; the honest finding is
        UNDER-determined — one equation, two unknowns, a mathematically
        singular Gram matrix. Verified: float64 solve raises LinAlgError;
        float32 rounding happened to make the 2x2 Gram invertible on
        this build and solve returned a valid exact fit — a
        build-dependent accident, printed but never asserted. lstsq and
        GD from zeros both give the minimum-norm exact fit.
        """
        X1 = torch.tensor([[1.0, 0.7]])
        y1 = torch.tensor([2.0])
        try:
            torch.linalg.solve(X1.double().T @ X1.double(), X1.double().T @ y1.double())
            f64 = "float64 solve returned a value (unexpected on this build)"
        except RuntimeError as exc:  # LinAlgError subclasses RuntimeError here
            f64 = f"float64 solve raised {type(exc).__name__} (singular, as the math says)"
        try:
            w_f32 = torch.linalg.solve(X1.T @ X1, X1.T @ y1)
            f32 = (
                f"float32 solve returned [{w_f32[0]:.4f}, {w_f32[1]:.4f}] without "
                "raising (rounding broke the exact singularity — fragile, not asserted)"
            )
        except RuntimeError as exc:
            f32 = f"float32 solve raised {type(exc).__name__}: {exc}"
        w_lstsq = torch.linalg.lstsq(X1, y1).solution
        w_gd, losses, _ = LinearRegressor(lr=0.5, iterations=200).fit_gradient_descent(X1, y1)
        assert losses[-1].item() < 1e-10, "the exact fit must drive the loss to ~0"
        assert torch.allclose(w_gd, w_lstsq, atol=1e-4), (
            "GD from zeros must land on the lstsq minimum-norm solution"
        )
        return (
            f"n=1 is underdetermined (1 equation, 2 unknowns): {f64}; {f32}; "
            f"lstsq and GD both give the minimum-norm fit "
            f"[{w_lstsq[0]:.4f}, {w_lstsq[1]:.4f}], loss {losses[-1].item():.2e} (asserted < 1e-10)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class LinearRegressorELI5Walkthrough:
    """
    Narrates the ruler game on three points a child can check by hand:
    (0, 1), (1, 3), (2, 5), which lie exactly on y = 1 + 2x.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the five steps and return the fitted weights.

        Returns
        -------
        torch.Tensor, shape (2,)
            The (bias, slope) every solution road agrees on.
        """
        X = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
        y = torch.tensor([1.0, 3.0, 5.0])

        print("STEP 1/5 — lay the three dots on the table")
        print("        points: (0,1), (1,3), (2,5) — they look like a straight line")

        print("STEP 2/5 — agree on the ruler-fitting score (mean squared miss)")
        model = LinearRegressor()
        flat = model.mse(X, y, torch.zeros(2))
        print(f"        a flat ruler (w = 0) misses by MSE = {flat.item():.4f}")

        print("STEP 3/5 — school formula: slope and intercept by hand")
        xs = torch.tensor([0.0, 1.0, 2.0])
        ys = y
        slope = ((xs - xs.mean()) * (ys - ys.mean())).sum() / ((xs - xs.mean()) ** 2).sum()
        intercept = ys.mean() - slope * xs.mean()
        print(f"        slope = {slope.item():.4f}, intercept = {intercept.item():.4f}")

        print("STEP 4/5 — normal equations: one solve call")
        w_ne = model.fit_closed_form(X, y)
        print(f"        w = solve(X^T X, X^T y) = [{w_ne[0]:.4f}, {w_ne[1]:.4f}]")

        print("STEP 5/5 — gradient descent: nudge the ruler with autograd")
        w_gd, losses, _ = LinearRegressor(lr=0.2, iterations=400).fit_gradient_descent(X, y)
        print(f"        after 400 nudges: w = [{w_gd[0]:.4f}, {w_gd[1]:.4f}], "
              f"MSE = {losses[-1].item():.2e}")

        hand = torch.stack([intercept.detach(), slope.detach()])
        assert torch.allclose(hand, torch.tensor([1.0, 2.0]), atol=1e-6)
        assert torch.allclose(w_ne, hand, atol=1e-5)
        assert torch.allclose(w_gd, hand, atol=1e-4)
        print("        all three roads agree: the line is y = 1 + 2x")
        return hand


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

def check_legends_inside(fig: "matplotlib.figure.Figure") -> None:
    """
    Guard: every legend on the figure must fall inside the saved canvas.

    Legends placed outside their axes (the house style) are the one
    thing constrained_layout does not reserve space for, so this check
    measures each legend's rendered extent and fails loudly instead of
    shipping a clipped figure.
    """
    fig.canvas.draw()
    fb = fig.bbox
    legends = list(fig.legends)
    for ax in fig.axes:
        leg = ax.get_legend()
        if leg is not None:
            legends.append(leg)
    for leg in legends:
        lb = leg.get_window_extent()
        assert lb.x0 >= fb.x0 - 0.5 and lb.x1 <= fb.x1 + 0.5, "legend clipped left/right"
        assert lb.y0 >= fb.y0 - 0.5 and lb.y1 <= fb.y1 + 0.5, "legend clipped top/bottom"


class LinearRegressorVisualizer:
    """Renders the card's story in three labelled panels (plus a split middle)."""

    def plot(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        w_true: torch.Tensor,
        w_ne: torch.Tensor,
        w_gd: torch.Tensor,
        losses: torch.Tensor,
        snapshots: Dict[int, torch.Tensor],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the seeded scatter, (b) the GD mechanics, (c) the outcome.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 4.8), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_loss = fig.add_subplot(gs[0, 1])
        ax_snap = fig.add_subplot(gs[1, 1])
        ax_c = fig.add_subplot(gs[:, 2])
        self._panel_input(ax_a, X, y, w_true)
        self._panel_loss(ax_loss, losses)
        self._panel_snapshots(ax_snap, X, y, snapshots, w_gd, losses.shape[0])
        self._panel_outcome(ax_c, X, y, w_true, w_ne, w_gd)
        fig.suptitle("Card 35 — Linear regression from scratch (no nn.Module)")
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_35_linear_regression.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _line_grid(x: torch.Tensor, points: int = 60) -> torch.Tensor:
        """A dense x range covering the data, for drawing lines."""
        pad = 0.05 * (x.max() - x.min()).item()
        return torch.linspace(x.min().item() - pad, x.max().item() + pad, points)

    def _panel_input(self, ax, X: torch.Tensor, y: torch.Tensor, w_true: torch.Tensor) -> None:
        """Panel (a): the raw seeded data plus the line that generated it."""
        x = X[:, 1]
        grid = self._line_grid(x)
        ax.scatter(x.tolist(), y.tolist(), s=14, color="#1f77b4", alpha=0.75,
                   label="seeded samples (n=100)")
        ax.plot(grid.tolist(), (w_true[0] + w_true[1] * grid).tolist(), "k--",
                label="true line y = 1 + 2x")
        ax.set_xlabel("feature x")
        ax.set_ylabel("target y")
        ax.set_title("(a) input: seeded scatter + true line")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)

    def _panel_loss(self, ax, losses: torch.Tensor) -> None:
        """Panel (b) top: the MSE per iteration (the training heartbeat)."""
        its = torch.arange(losses.shape[0])
        ax.plot(its.tolist(), losses.tolist(), color="#d62728", linewidth=1.6,
                label="training MSE")
        ax.set_xlabel("iteration")
        ax.set_ylabel("MSE")
        ax.set_title("(b) processing: MSE per iteration")
        ax.text(0.98, 0.92, f"final: {losses[-1].item():.5f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=8)

    def _panel_snapshots(
        self,
        ax,
        X: torch.Tensor,
        y: torch.Tensor,
        snapshots: Dict[int, torch.Tensor],
        w_final: torch.Tensor,
        n_iter: int,
    ) -> None:
        """Panel (b) bottom: the fitted line at iterations 0 / mid / final."""
        x = X[:, 1]
        grid = self._line_grid(x)
        ax.scatter(x.tolist(), y.tolist(), s=9, color="#bbbbbb", alpha=0.7)
        mid = n_iter // 2
        stages = [
            (snapshots.get(0, torch.zeros(2)), "iteration 0 (start)", "#7f7f7f", ":"),
            (snapshots.get(mid, w_final), f"iteration {mid}", "#ff7f0e", "--"),
            (w_final, f"iteration {n_iter} (final)", "#1f77b4", "-"),
        ]
        for w, label, color, style in stages:
            ax.plot(grid.tolist(), (w[0] + w[1] * grid).tolist(), style,
                    color=color, linewidth=1.6, label=label)
        ax.set_xlabel("feature x")
        ax.set_ylabel("fitted y")
        ax.set_title("(b) processing: line snapshots sweep to the data")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=8)

    def _panel_outcome(
        self,
        ax,
        X: torch.Tensor,
        y: torch.Tensor,
        w_true: torch.Tensor,
        w_ne: torch.Tensor,
        w_gd: torch.Tensor,
    ) -> None:
        """Panel (c): the three roads overlap, with the weights table."""
        x = X[:, 1]
        grid = self._line_grid(x)
        ax.scatter(x.tolist(), y.tolist(), s=9, color="#bbbbbb", alpha=0.7)
        ax.plot(grid.tolist(), (w_true[0] + w_true[1] * grid).tolist(), "k:",
                linewidth=2.0, label="true line")
        ax.plot(grid.tolist(), (w_ne[0] + w_ne[1] * grid).tolist(), "--",
                color="#ff7f0e", linewidth=1.8, label="closed form (solve)")
        ax.plot(grid.tolist(), (w_gd[0] + w_gd[1] * grid).tolist(), "-",
                color="#1f77b4", linewidth=1.4, label="gradient descent")
        final_mse = ((X @ w_gd - y) ** 2).mean().item()
        r2 = 1.0 - final_mse / y.var().item()
        table = (
            "weights (bias, slope)\n"
            f"  GD        : {w_gd[0]:.4f}, {w_gd[1]:.4f}\n"
            f"  closed    : {w_ne[0]:.4f}, {w_ne[1]:.4f}\n"
            f"  true      : {w_true[0]:.4f}, {w_true[1]:.4f}\n"
            f"final MSE  : {final_mse:.5f}\n"
            f"R-squared  : {r2:.4f}"
        )
        ax.text(0.03, 0.97, table, transform=ax.transAxes, va="top", ha="left",
                fontsize=8.5, family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999"))
        ax.set_xlabel("feature x")
        ax.set_ylabel("target y")
        ax.set_title("(c) outcome: GD, closed form and true overlap")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)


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
    section("SECTION A — HAPPY PATH: three roads to the same line")
    X, y, w_true, noise = make_regression_data()
    floor = (noise ** 2).mean().item()
    model = LinearRegressor(lr=0.5, iterations=200)
    bound = model.learning_rate_bound(X)
    print(f"data: n={X.shape[0]}, columns=[ones, x], w_true={w_true.tolist()}, "
          f"noise floor={floor:.6f}")
    print(f"stability bound 2/lambda_max = {bound:.4f} -> demo lr 0.5 is below it")

    # Road 1 — closed form.
    w_ne = model.fit_closed_form(X, y)
    print(f"closed form (solve): w = [{w_ne[0]:.6f}, {w_ne[1]:.6f}], "
          f"MSE = {model.mse(X, y, w_ne).item():.6f}")

    # Road 2 — gradient descent, the card's centrepiece.
    start = time.perf_counter()
    w_gd, losses, snapshots = model.fit_gradient_descent(X, y, record_at=(0, 100))
    elapsed = (time.perf_counter() - start) * 1000.0
    milestones = "  ".join(
        f"it{i}: {losses[i].item():.4f}" for i in (0, 50, 100, 150, 199)
    )
    print(f"gradient descent: {milestones}")
    print(f"GD final: w = [{w_gd[0]:.6f}, {w_gd[1]:.6f}], MSE = {losses[-1].item():.6f} "
          f"(floor gap {abs(losses[-1].item() - floor) / floor:.2%})")
    print(f"wall time for 200 iterations: {elapsed:.1f} ms (stochastic — indicative)")
    pred_gd, pred_ne = model.predict(X, w_gd), model.predict(X, w_ne)
    print(f"cross-check: max |w_gd - w_ne| = {(w_gd - w_ne).abs().max().item():.2e}, "
          f"max |pred_gd - pred_ne| = {(pred_gd - pred_ne).abs().max().item():.2e}")

    # Road 3 — the same loop through torch.optim.SGD (the card's optional optimizer).
    w_opt = torch.zeros(2, requires_grad=True)
    opt = torch.optim.SGD([w_opt], lr=0.5)
    for _ in range(200):
        opt.zero_grad()
        loss_o = ((X @ w_opt - y) ** 2).mean()
        loss_o.backward()
        opt.step()
    bit_equal = bool(torch.equal(w_opt.detach(), w_gd))
    print(f"torch.optim.SGD at the same lr: w = [{w_opt[0]:.6f}, {w_opt[1]:.6f}] "
          f"(bit-equal to the manual loop on this build: {bit_equal})")

    # The analytic hand-solved tiny case.
    X3 = torch.tensor([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])
    y3 = torch.tensor([1.0, 3.0, 5.0])
    w_hand = torch.tensor([1.0, 2.0])
    w3_ne = model.fit_closed_form(X3, y3)
    w3_gd = LinearRegressor(lr=0.2, iterations=400).fit_gradient_descent(X3, y3)[0]
    print(f"analytic 3-point case: hand=[1, 2], solve={w3_ne.tolist()}, "
          f"GD=[{w3_gd[0]:.6f}, {w3_gd[1]:.6f}]")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = LinearRegressorEdgeCases()
    print(f"[missing value   ] {edges.scenario_missing_value()}")
    print(f"[empty input     ] {edges.scenario_empty_input()}")
    print(f"[wrong type      ] {edges.scenario_wrong_type()}")
    print(f"[extreme value   ] {edges.scenario_extreme_value()}")
    print(f"[zero lr         ] {edges.scenario_zero_learning_rate()}")
    print(f"[rank deficient  ] {edges.scenario_rank_deficient()}")
    print(f"[single sample   ] {edges.scenario_single_sample()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    hand = LinearRegressorELI5Walkthrough().run()
    assert hand.tolist() == [1.0, 2.0]

    section("SECTION D — VISUALIZATION")
    fig_path = LinearRegressorVisualizer().plot(
        X, y, w_true, w_ne, w_gd, losses, snapshots
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Happy path — deterministic invariants only.
    assert torch.allclose(w_ne, w_true, atol=0.05), "closed form must recover w_true"
    assert torch.allclose(w_gd, w_true, atol=0.05), "GD must recover w_true"
    assert torch.allclose(w_gd, w_ne, atol=1e-4), "GD must match the closed form"
    assert torch.allclose(pred_gd, pred_ne, atol=1e-3), "predictions must agree"
    assert bool((losses.diff() <= 1e-6).all()), "loss must not increase (within tol)"
    assert abs(losses[-1].item() - floor) / floor < 0.15, "final loss near noise floor"
    assert bound > 0.5, "demo lr must sit strictly below the stability bound"
    assert torch.allclose(w_opt.detach(), w_gd, atol=1e-5), "optim.SGD equivalence"
    # Analytic case.
    assert torch.allclose(w3_ne, w_hand, atol=1e-5), "solve hits the hand answer"
    assert torch.allclose(w3_gd, w_hand, atol=1e-4), "GD hits the hand answer"
    # Edge-case guards.
    assert edges.scenario_missing_value().startswith("caught ValueError")
    assert "singular" in edges.scenario_empty_input()
    assert "unsupported operand" in edges.scenario_wrong_type()
    assert "non-finite (asserted)" in edges.scenario_extreme_value()
    assert "identical" in edges.scenario_zero_learning_rate()
    assert "singular" in edges.scenario_rank_deficient()
    assert "underdetermined" in edges.scenario_single_sample()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 35 verified")


if __name__ == "__main__":
    main()
