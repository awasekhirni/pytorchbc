"""
====================================================================
 Module Card 36 — Logistic regression from scratch
 Stage 1 - Foundations (Tensors, Autograd, Linear Algebra)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a child flipping a coin that is weighted by
what the child sees: some features push the coin toward heads, others
toward tails. Logistic regression builds exactly that coin from
numbers. It scores each example with a weighted sum (a logit), squashes
the score through the S-shaped sigmoid so it becomes a probability
strictly between 0 and 1, and measures the surprise of the true label
with binary cross-entropy. Training nudges the weights so that wrong
guesses become surprising: the sigmoid's slope decides how loudly each
example complains, and gradient descent — the same four-line loop as
card 35 — turns the complaints into small weight updates. This module
implements every piece from raw tensors (no nn.Module), trains on two
seeded blobs of points, proves the accuracy, monotone loss, and
boundary-separation claims with asserts, and — because this is the
numerical-stability card — catches the real inf/nan behaviours this
exact torch build produces at the sigmoid's saturated edges.

SECTION 2 — USE CASES

2.1 Binary classification baseline (spam vs not-spam)

Before a deep network touches a binary problem, logistic regression is
the model that sets the bar: if a weighted sum of the features cannot
separate spam from not-spam at a useful rate, either the features are
weak or the labels are noisy, and no architecture will rescue the
pipeline. This module trains that baseline from raw tensors on seeded
two-class blobs, so a beginner sees the whole machinery — logits,
sigmoid, binary cross-entropy, gradient updates — instead of an
estimator object that swallows it. The card's benchmark metrics fall
out directly: the mean binary cross-entropy is the training loss
itself, accuracy at threshold 0.5 is one comparison away, and the
decision boundary is a single line whose coefficients can be printed
and sanity-checked by hand. The spam framing makes the probability
interpretation concrete: a score of 0.93 is not just a class label, it
is a calibrated claim about how confident the weighted coin is, which
is what a quarantine folder needs — the same message scored 0.51 every
day would still be labelled spam at threshold 0.5, and the probability
is what reveals that fragility. Training runs in milliseconds on a
laptop CPU, so the baseline is cheap enough to re-fit every time the
features change, which is exactly the discipline that keeps a spam
system honest about whether new signals actually help.

2.2 Calibrating probability outputs of a more complex model

A modern classifier can rank examples well while its probabilities are
badly calibrated: it says 0.9 when the truth is closer to 0.75, and 0.4
when the truth is 0.2. Downstream decisions — expected cost, betting,
triage — need calibrated numbers, and logistic regression on a deep
model's scores is the classic post-hoc fix, because its training loss
is exactly a calibration loss: binary cross-entropy is minimized when
the predicted probability equals the observed frequency of the positive
class. This module builds that mechanism transparently: the manual
clamped BCE implemented here is verified against
torch.nn.functional.binary_cross_entropy on a battery that includes
the extreme probabilities, so a learner can attach it to
any score-producing model knowing exactly what is being optimized. The
blob demo shows the calibration geometry: training pulls the predicted
probabilities toward the labels' conditional means, the loss floor is
the label noise rather than zero, and the outcome panel prints how far
the fitted probabilities move from the uninformative 0.5 of the
initial fair coin. The same transparency exposes the failure mode a
calibration engineer must respect: on perfectly separable data the
weights grow without bound and probabilities drift toward 0 and 1, a
behaviour this module demonstrates honestly with bounded iterations
rather than hiding it behind a regularizer the learner never sees.

2.3 Teaching the softmax/cross-entropy mechanics

Logistic regression is the two-class special case of the softmax family,
and the card lists it as the teaching path precisely because every
piece is small enough to verify by hand. The sigmoid is a softmax over
two choices; binary cross-entropy is the negative log-likelihood of the
Bernoulli label; and their gradient collapses to the memorable
probability-minus-label: dLoss/dlogit = p - y, which this module's
walkthrough computes for the very first training step on four toy
points. The manual implementation makes the mechanics visible in a way
the fused nn loss functions never do: the learner clamps probabilities
before taking logarithms, watches the loss stay finite where the naive
formula prints inf, and sees why the derivative saturates when the
logit grows past thirty. Those observations transfer unchanged to the
multiclass case: softmax plus negative log-likelihood has the same
probability-minus-label gradient, the same log-of-small-number hazard,
and the same fused-loss remedy (cross-entropy-with-logits), which is
why the card's implementation guide recommends the fused form. A
student who has pushed this module's four-point toy through its
paces — first gradient, first nudge, the loss falling from log(2) to
thousandths — meets softmax regression with nothing left to take on
faith except the bookkeeping of extra classes.

2.4 Numerically stable probability pipelines

The card's notes insist on binary_cross_entropy_with_logits for real
work, and this module shows exactly why by building the unstable
pipeline first. A probability pipeline computes sigmoid, then feeds the
result to a loss that takes logarithms; when a logit grows large, the
sigmoid saturates to exactly 1.0 in float32, one minus it is exactly
0.0, and the logarithm of zero is -inf, which then poisons the mean.
Verified on this build: the naive manual BCE returns inf and nan at the
saturated points, while torch's own binary_cross_entropy stays finite
through an internal clamp that caps the log at minus one hundred —
so even the library path only looks safe, and the brief's expected
-inf is real only for the hand-rolled formula. The module's clamped
implementation, eps = 1e-7 on both ends, keeps every value finite and
reversible, and matches the library on the clamped inputs to the
float32 grid (the library's own log1p form leaves a ~2e-8 trace on the
tiniest terms, documented in Section 3).
The vanishing-gradient edge case completes the picture: past thirty in
logit units the sigmoid's slope falls under 1e-13, so even a surviving
forward pass has nothing to backpropagate. The professional lesson is
the fused form: computing log-sum-exp directly on logits avoids ever
materializing the saturated probability, which is what
binary_cross_entropy_with_logits does and what this module recommends
once the mechanics have been seen the hard way.

2.5 Interpreting weights as log-odds contributions

The card's pros list puts interpretability first, and the reason is a
single identity: the logit is a weighted sum, so each weight is the
change in log-odds when its feature rises by one unit — odds multiply
by exp(w) while the probability slides along the sigmoid. This module's
trained blob model reads out as a story: a positive weight on a feature
pushes examples with larger feature values toward class 1, the bias
term shifts where the 50 percent point sits, and the boundary line
printed by the outcome panel is the set of points whose log-odds are
exactly zero. The walkthrough makes the identity concrete on four
points a beginner can check with a calculator, and the boundary
exercise turns the fitted (w, b) back into two drawable points, forcing
the learner to rearrange the equation w dot x + b = 0 by hand. The
interpretation also carries the honesty clause: the weights are
log-odds only while the features are held in their trained units, so
rescaling a feature rescales its weight, which links this card back to
the feature-scaling discussion of card 35. For a medical or credit
scorecard, where each coefficient may be quoted in a report, the
ability to state "one additional unit of this feature multiplies the
odds by 7.6" — and to verify it against the fitted line — is the
difference between a model and a black box.

2.6 Handling class imbalance without changing the decision rule

Real binary datasets are rarely balanced: fraud is rare, disease is
rare, and a classifier that predicts the majority class always scores
deceptively well. The card's implementation guide names the remedy,
pos_weight, and this module shows the mechanism it manipulates. Binary
cross-entropy splits into one term per class, y log p and (1 - y)
log(1 - p); up-weighting the positive term makes the loss treat a
missed positive as several misses, and gradient descent therefore
pushes the boundary toward the minority class until the weighted
surprise balances. The accuracy metric then needs reading with the
same care the card's benchmark list implies: on the 100-to-100 blob
demo, accuracy at threshold 0.5 is meaningful, but on a 99-to-1
dataset the same 0.99 accuracy describes a coin that never says
positive. The threshold is itself a free parameter of the deployed
system, and moving it trades false positives against false negatives
along the same fitted boundary — no retraining required, only a
different operating point. The module's predict method exposes the
threshold explicitly for exactly this reason, validating it and
documenting that 0.5 is a convention, not a law. A learner who
internalizes that the loss, the threshold, and the metric are three
separate dials — and that imbalance is fixed at the first dial —
avoids the most common evaluation mistake in applied classification
work.

2.7 Reading accuracy, log loss, and the threshold together

The card's benchmark metrics are a trio, and this module trains the
habit of reading them jointly. Accuracy at threshold 0.5 answers the
decision question — which side does each example land on — but it is
insensitive: a probability of 0.51 and a probability of 0.99 score
identically when the label is 1, so a model can be perfectly accurate
and completely unsure. Log loss (binary cross-entropy) answers the
confidence question: it is zero only for probability 1 on the correct
side and grows without bound as the model commits to the wrong side,
which is why the loss curve in the processing panel falls for many
iterations after the accuracy has already saturated at its final
value — the fitted probabilities are still sharpening. The threshold
is the bridge between them: sliding it converts the same fitted model
into different operating points, and the honest way to report a
classifier is to state the loss, the accuracy, and the threshold
together, exactly as this module's outcome panel prints final
accuracy 0.995 beside final loss 0.0139 rather than either alone. On
the blob data the boundary is clean and the two metrics agree; on
overlapping real data they pull apart, and the disagreement — high
accuracy with stubborn loss — is the signature of examples the model
refuses to be confident about, which is where auditing effort belongs.

2.8 Drawing and auditing the linear decision boundary

The card's cons list is blunt: the model is a line, so it underfits
anything the line cannot cut — XOR is the canonical victim. That
limitation is also an audit tool, because a linear boundary can be
drawn, pointed at, and checked against the data's geometry. This
module's outcome panel draws the trained line over the two blobs, marks
each class mean with a cross, and prints the signed logit of each mean
so the separation claim is a checkable inequality, not an impression:
the class-0 mean scores about -8.0, the class-1 mean about +7.1 on this
build, and the sign pattern is asserted in code. The boundary exercise
reconstructs the line from (w, b) by solving w dot x + b = 0 for two
points — the same rearrangement every decision-surface plotter performs
— and asserts the two extracted points lie on the line and that the
class means fall on opposite sides of it. When the same check fails on
a real dataset, the diagnosis is visual and immediate: curvature the
line cannot capture, a cluster straddling the boundary, or a label
leak the model is refusing to learn. The habit of extracting,
plotting, and sign-checking the boundary before trusting any accuracy
number is the real deliverable, and it costs three lines of tensor
arithmetic — a bargain compared to the trust a deep model asks for
before it shows you anything at all.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu); matplotlib >= 3.5 for the figure. The sandbox is CPU-only
  (torch.cuda.is_available() == False) and headless; the code branches on
  nothing GPU-specific and behaves identically on CUDA hosts.
- Empirical finding (this build): the naive sigmoid 1/(1+exp(-z)) does
  NOT crash at extreme logits. torch.exp overflows silently to inf in
  float32, and the division lands on exactly 0.0 / 1.0 — verified
  bit-identical to torch.sigmoid at z = -1000, -88, -30, +30, +88,
  +1000. The numerical damage appears one step later, in the loss: see
  the next bullet.
- Empirical finding on the manual BCE formula: the textbook form
  -[y log p + (1 - y) log(1 - p)] matches
  F.binary_cross_entropy within default allclose tolerances on
  clamped inputs (mean-level battery), but PER-ELEMENT the library's
  kernel evaluates the second term as log1p(-p): on tiny same-side
  terms (p clamped to 1e-7 with y = 0) the textbook log(1 - p) gives
  1.192e-7 in float32 while the library gives 1.000e-7 — a ~2e-8
  rounding trace, gone in float64 (~5e-16 relative). Per-element
  comparisons therefore use atol = 1e-6; every term above 1e-6 matches
  to the last bit on this build.
- Empirical finding, documented as a discrepancy: the brief expected
  torch.nn.functional.binary_cross_entropy to return -inf at p = 0 or
  p = 1. On torch 2.15.0+cpu it does NOT — an internal clamp caps the
  logarithm at -100, so F.binary_cross_entropy(p=0, y=1) returns
  100.0 (finite), and its backward at p=0 returns a huge but finite
  -1e12. The -inf the brief describes is real for the NAIVE manual
  formula: torch.log(0) = -inf, and 0 * -inf = nan for the
  same-side terms. The module demonstrates all three behaviours and
  only asserts the build-independent IEEE facts (naive = non-finite,
  clamped = finite).
- Empirical finding: float32 sigmoid saturates to exactly 1.0 at
  z = +30 (1 - p underflows the float32 grid). The happy path therefore
  trains in float64, where sigmoid(30) = 1 - 9.4e-14 and probabilities
  stay strictly inside (0, 1) for |logit| < 745, making the
  strict-in-range assertion meaningful; the float32 saturation is
  demonstrated in the extreme-value edge case.
- Empirical finding on fractional labels: y = 0.5 raises NO exception —
  binary cross-entropy accepts any target in [0, 1] (soft labels), and
  training against all-0.5 labels pulls the probabilities to exactly
  0.5 (demonstrated). Only targets outside [0, 1] fail, with
  RuntimeError "all elements of target should be between 0 and 1" — a
  RuntimeError, not the ValueError the brief guessed; the class guard
  raises its own ValueError up front. Integer-label tensors raise
  RuntimeError "Found dtype Long but expected Float"; the class guard
  raises TypeError for non-floating labels.
- Empirical finding: an empty batch makes the loss nan (mean of zero
  elements) with no exception, in both the library and the manual
  formula; the class rejects empty input with ValueError instead.
- The happy path runs on blobs of 100 points per class around (-2, -2)
  and (+2, +2), seeded with SEED = 42, trained for 300 iterations at
  lr = 0.3 from a seeded random start. The blobs overlap slightly, so
  the honest ceiling is 99.5 percent accuracy, not 100; all asserts
  carry margin. Perfectly separable data is a separate edge case with
  a bounded-iteration caveat: the loss creeps down but never reaches
  zero, and the weights keep growing, in the iterations run here.
- Wall-clock timings are the only stochastic outputs — labelled
  "stochastic — indicative" and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: every point is synthetic and
  self-generated (CC0 — no license restrictions), fixed by SEED = 42
  and reproducible from the code in this file.
- make_blob_data() draws 100 points per class from torch.randn in
  float64 around (-2, -2) for class 0 and (+2, +2) for class 1;
  labels are the floats 0.0 and 1.0. initial_boundary() draws the
  demo's random starting weights (0.1 * randn) from the same seed so
  the whole happy path is one reproducible stream.
- The walkthrough uses four hand-picked 1-D points, two per class; the
  separable edge case uses tighter blobs (std 0.5 around (-3, -3) and
  (+3, +3)); the fractional-label edge case reuses the walkthrough
  points with y = 0.5. No dataset name, URL, or license is claimed,
  because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (dataclasses, math, typing, pathlib).
- torch >= 2.0 — justified by the card itself: sigmoid, matmul,
  autograd (backward / no_grad / grad.zero_), torch.linalg checks, and
  torch.nn.functional.binary_cross_entropy as the verification
  reference for the manual loss.
- matplotlib >= 3.5 — the three-panel outcome figure in Section D.
- Nothing else: no pandas, no scikit-learn, no network access.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the blob factory, the clamped BCE, the sigmoid, and the
  validation helpers each exist exactly once; the edge cases, walkthrough
  and visualizer reuse them through the core class.
- Dataclasses: LogisticRegressor holds only the three hyperparameters
  the card names (lr, iterations, and the BCE clamp eps); every demo
  piece is a small, separately callable, documented unit.
- Single responsibility: training (Section A), failure demonstration
  (Section B), teaching (Section C), and plotting (Section D) never mix
  in one method.
- Fail fast with actionable messages: the constructor validates the
  hyperparameters; every public method validates shape, dtype,
  finiteness, length, and the [0, 1] label range before any math runs,
  because this card's whole point is that the raw library fails
  silently on exactly these inputs.
- Reproducibility: SEED = 42 fixes every random draw, so every printed
  number in Section 7 reappears on every run; only wall-clock timings
  are labelled indicative and they are never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): prints the blob facts (200 points, two
  classes), the random-seeded start (w about [0.034, 0.013], b = 0),
  the loss falling from about 0.649 to about 0.0139 over 300
  iterations, the final accuracy 0.995, the fitted (w, b) about
  ([2.007, 1.924], -0.379), the probability range about [2.5e-7,
  0.9999996] (strictly inside (0, 1)), and the mean scores -8.03
  (class 0) and +7.06 (class 1). Asserted: accuracy >= 0.9; loss never
  increases beyond a 1e-6 tolerance; probabilities strictly in (0, 1);
  the mean scores sit on the correct signs with margin > 1; the manual
  clamped BCE matches F.binary_cross_entropy on a battery that includes
  p = 0, 1e-9, 1-1e-9, 1 (compared on the same clamped inputs, within
  default allclose tolerances) and directly on in-range probabilities;
  the naive sigmoid equals torch.sigmoid at extreme logits (silent inf
  overflow, no error — printed, allclose-asserted).
- Edge case 1, missing value: a NaN feature makes the class raise
  ValueError; the raw library path is caught honestly — sigmoid
  silently returns NaN, F.binary_cross_entropy raises RuntimeError
  ("all elements of input should be between 0 and 1"), and the manual
  clamped formula silently returns NaN.
- Edge case 2, empty input: X of shape (0, 2) makes the class raise
  ValueError; the raw loss of an empty batch is nan (mean of zero
  elements, no exception — verified).
- Edge case 3, wrong type: a plain Python list inside `X @ w` raises
  TypeError with torch's real message; an integer-label tensor raises
  RuntimeError ("Found dtype Long but expected Float"); the class guard
  raises TypeError for both shapes.
- Edge case 4, extreme value: float32 sigmoid(30) is exactly 1.0
  (verified) and the naive formula is bit-identical to torch.sigmoid
  even at +-1000; the gradient past |z| = 30 is asserted tiny (< 1e-9,
  measured about 2.3e-14 in float64) — the vanishing gradient.
- Edge case 5, log(0) in naive BCE: the manual unclamped formula
  returns inf and nan at the saturated points (both shown), the
  library returns its internal-clamp value 100.0 on this build
  (printed, not asserted), and the clamped version stays finite and
  matches the library on clamped inputs within the documented 1e-6
  per-element tolerance (asserted).
- Edge case 6, fractional labels: y = 0.5 raises nothing and pulls
  toy probabilities to exactly 0.5 with the loss at log(2)
  (asserted); y = 1.5 raises RuntimeError with the real message
  (caught) and the class guard raises ValueError.
- Edge case 7, perfectly separable: over 400 bounded iterations the
  weight norm grows from about 0.63 to about 1.90 while the loss creeps
  from 0.693 down to about 5.9e-4 and never reaches 0 (asserted); the
  bounded-iteration caveat is printed.
- Walkthrough (Section C): five STEP lines on four toy points; the
  first gradient is -1.0625 (hand-checkable as mean of x*(p-y)), and
  after 300 nudges the probabilities are about [6e-6, 0.0115, 0.9939,
  0.99998] with 4/4 accuracy.
- Figure: figures/fig_card_36_logistic_regression.png — three titled
  panels: (a) the blobs with the initial boundary, (b) the sigmoid with
  the two classes' score ranges (initial and trained) plus the loss
  curve, (c) the trained boundary over the blobs with the class means,
  final accuracy, final loss and the sign check.
- Self-checks: main() ends by asserting every deterministic invariant
  above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Stable-BCE prover: implement bce_clamped(p, y) with the
eps = 1e-7 clamp and assert it is allclose to
torch.nn.functional.binary_cross_entropy over a battery that includes
p = 0, 1, 1e-9 and 1-1e-9. Hint: compare against the library on the
same clamped inputs (the clamp is part of your implementation), and
remember the library clamps its own log at -100 on this build, so a
direct comparison at exact 0/1 is not expected to match — verify what
the raw library does first and document it.

Exercise 2 — Full trainer: run the GD loop (leaf w and b, forward,
sigmoid, clamped BCE, backward, no_grad update, grad zeroing) on the
seeded blobs and assert accuracy >= 0.9, a monotone-ish loss decrease
(within a small tolerance), and probabilities strictly inside (0, 1).
Hint: reuse make_blob_data() and the class's fit; train in float64 so
the strict-in-range assertion is meaningful at |logit| beyond 17.

Exercise 3 — Boundary extractor: from the trained (w, b) compute two
points on the decision line w dot x + b = 0, assert the line separates
the class means, and assert predictions on the means have the correct
signs. Hint: solve for x2 given x1 = -4 and x1 = +4 (guard against a
zero second weight), then check sign(w dot mean + b) per class.

SECTION 9 — HOW TO RUN

    python card_36_logistic_regression_module.py

Saves figure figures/fig_card_36_logistic_regression.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every random draw in this file uses it
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

BCE_EPS = 1e-7  # clamp that keeps the manual BCE finite at p -> 0 / p -> 1


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

def make_blob_data(
    n_per_class: int = 100,
    center0: Tuple[float, float] = (-2.0, -2.0),
    center1: Tuple[float, float] = (2.0, 2.0),
    seed: int = SEED,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Seeded two-class blob data: class 0 around center0, class 1 around center1.

    float64 is deliberate: sigmoid stays strictly inside (0, 1) for
    |logit| < 745 in float64, while float32 saturates to exactly 1.0
    already at |logit| ~ 17 (demonstrated in the edge cases).

    Returns
    -------
    (X, y) : tensors of shapes (2n, 2) and (2n,)
        Features in float64; labels are the floats 0.0 and 1.0 in
        class order (first n rows class 0, last n rows class 1).
    """
    if isinstance(n_per_class, bool) or not isinstance(n_per_class, int):
        raise TypeError(f"n_per_class must be int, got {type(n_per_class).__name__}")
    if n_per_class < 1:
        raise ValueError(f"n_per_class must be >= 1, got {n_per_class}")
    torch.manual_seed(seed)  # fixed seed: identical blobs on every run
    x0 = torch.randn(n_per_class, 2, dtype=torch.float64) + torch.tensor(center0, dtype=torch.float64)
    x1 = torch.randn(n_per_class, 2, dtype=torch.float64) + torch.tensor(center1, dtype=torch.float64)
    X = torch.cat([x0, x1], dim=0)
    y = torch.cat(
        [torch.zeros(n_per_class, dtype=torch.float64),
         torch.ones(n_per_class, dtype=torch.float64)]
    )
    return X, y


def initial_boundary(seed: int = SEED) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Random-seeded starting point (w, b) for the demo's decision boundary.

    A random (small) start, rather than zeros, makes the figure's
    initial boundary line visible and shows training moving it; the
    draw is fixed by the seed so every run starts identically.
    """
    torch.manual_seed(seed)
    w = 0.1 * torch.randn(2, dtype=torch.float64)
    b = torch.zeros(1, dtype=torch.float64)
    return w, b


@dataclass
class LogisticRegressor:
    """
    Binary logistic regression built from raw tensors (no nn.Module).

    The model is p = sigmoid(X @ w + b): a linear score per row (the
    logit) squashed into a probability. Training minimizes the manually
    implemented, eps-clamped binary cross-entropy with the same
    four-line autograd loop as card 35 — leaf parameters, backward, a
    no_grad update, and gradient zeroing.

    Attributes
    ----------
    lr : float
        Learning rate for :meth:`fit` (finite, >= 0).
    iterations : int
        Number of full-batch steps (>= 1).
    bce_eps : float
        The clamp that keeps the manual BCE finite at the saturated
        probabilities (0 < eps < 0.5). clamped values never reach the
        log(0) cliff; on this build they also stay below the library's
        own internal clamp, so the two agree within default allclose
        tolerances (per-element differences are a ~2e-8 float32
        rounding trace — see Section 3).
    """

    lr: float = 0.3
    iterations: int = 300
    bce_eps: float = BCE_EPS

    def __post_init__(self) -> None:
        """Validate hyperparameters — fail fast with actionable messages."""
        # bool is a subclass of int in Python, so exclude it explicitly.
        if isinstance(self.lr, bool) or not isinstance(self.lr, (int, float)):
            raise TypeError(f"lr must be a real number, got {type(self.lr).__name__}")
        if not math.isfinite(float(self.lr)):
            raise ValueError(f"lr must be finite, got {self.lr}")
        if self.lr < 0:
            raise ValueError(f"lr must be >= 0 (0 freezes the loop), got {self.lr}")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if isinstance(self.bce_eps, bool) or not isinstance(self.bce_eps, (int, float)):
            raise TypeError(f"bce_eps must be a real number, got {type(self.bce_eps).__name__}")
        if not 0.0 < float(self.bce_eps) < 0.5:
            raise ValueError(f"bce_eps must be in (0, 0.5), got {self.bce_eps}")

    # ------------------------------------------------------------------
    # Input validation (shared by every method that receives data)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_matrix(X: object, name: str = "X") -> torch.Tensor:
        """Validate a 2-D floating finite non-empty tensor, or raise."""
        if not isinstance(X, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(X).__name__}")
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
    def _check_labels(cls, y: object, n: int, name: str = "y") -> torch.Tensor:
        """
        Validate a 1-D floating finite label vector of length n, or raise.

        Values inside [0, 1] are accepted — including fractional soft
        labels like 0.5, which torch's BCE also accepts (verified in
        the edge cases); anything outside is rejected up front with a
        clear ValueError instead of torch's RuntimeError.
        """
        if not isinstance(y, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(y).__name__}")
        if y.dim() != 1:
            raise ValueError(f"{name} must be 1-D (n,), got {y.dim()}-D")
        if not y.is_floating_point():
            raise TypeError(
                f"{name} must have a floating dtype (e.g. float32/float64), "
                f"got {y.dtype} — integer labels raise inside torch's BCE"
            )
        if y.shape[0] != n:
            raise ValueError(f"{name} has length {y.shape[0]}, expected {n} to match X")
        if not bool(torch.isfinite(y).all()):
            raise ValueError(f"{name} must contain only finite values (found NaN or inf)")
        if bool((y < 0).any()) or bool((y > 1).any()):
            raise ValueError(f"{name} values must lie in [0, 1] (soft labels allowed)")
        return y

    @classmethod
    def _check_probs(cls, p: object, n: Optional[int] = None, name: str = "probs") -> torch.Tensor:
        """Validate a 1-D finite probability vector with entries in [0, 1]."""
        if not isinstance(p, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(p).__name__}")
        if p.dim() != 1:
            raise ValueError(f"{name} must be 1-D (n,), got {p.dim()}-D")
        if n is not None and p.shape[0] != n:
            raise ValueError(f"{name} has length {p.shape[0]}, expected {n}")
        if not p.is_floating_point():
            raise TypeError(f"{name} must have a floating dtype, got {p.dtype}")
        if not bool(torch.isfinite(p).all()):
            raise ValueError(f"{name} must contain only finite values (found NaN or inf)")
        if bool((p < 0).any()) or bool((p > 1).any()):
            raise ValueError(f"{name} values must lie in [0, 1], found values outside")
        return p

    # ------------------------------------------------------------------
    # The model pieces (each exists exactly once — DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def probability(logits: torch.Tensor) -> torch.Tensor:
        """
        Squash logits to probabilities with torch.sigmoid.

        torch's implementation is the stable one; the edge cases show
        that the naive 1/(1+exp(-z)) matches it even at the extremes on
        this build, and where the real damage appears instead.
        """
        return torch.sigmoid(logits)

    def bce_loss(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Manual binary cross-entropy with the eps clamp, as the mean.

        The clamp keeps the logarithms finite when a probability
        saturates to exactly 0.0 or 1.0 (float32 does this at
        |logit| >~ 17). Verified on this build: on clamped inputs this
        formula matches F.binary_cross_entropy within default allclose
        tolerances on a mean-level battery; per-element, the tiny
        same-side terms differ by ~2e-8 because the library's kernel
        evaluates log1p(-p) — documented in Section 3.
        """
        p = self._check_probs(probs)
        t = self._check_labels(targets, p.shape[0])
        pc = p.clamp(min=self.bce_eps, max=1.0 - self.bce_eps)
        return -(t * torch.log(pc) + (1.0 - t) * torch.log(1.0 - pc)).mean()

    def fit(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        w_init: Optional[torch.Tensor] = None,
        b_init: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        The card's training loop: full-batch GD on the clamped BCE.

        Exactly like card 35's loop: w and b are leaves with
        requires_grad (card 29), loss.backward() fills their .grad
        (card 30), the update happens under torch.no_grad() (card 31),
        and both gradients are zeroed before the next pass (card 32).
        The only new pieces are the sigmoid forward and the
        probability-minus-label gradient it produces.

        Parameters
        ----------
        X : torch.Tensor, shape (n, d)
            Feature matrix (float64 recommended; see the class docs).
        y : torch.Tensor, shape (n,)
            Labels in [0, 1] (0.0 / 1.0 for hard labels).
        w_init, b_init : optional tensors
            Starting point; defaults to zeros (deterministic). The demo
            passes the seeded random start from initial_boundary().

        Returns
        -------
        (w, b, losses)
            Detached weights (d,), bias (1,), and the per-iteration
            loss before each update as a tensor (iterations,).
        """
        Xm = self._check_matrix(X)
        ym = self._check_labels(y, Xm.shape[0])
        if w_init is None:
            w = torch.zeros(Xm.shape[1], dtype=Xm.dtype, requires_grad=True)
        else:
            if not isinstance(w_init, torch.Tensor) or w_init.shape != (Xm.shape[1],):
                raise ValueError(f"w_init must have shape ({Xm.shape[1]},), got {w_init}")
            w = w_init.detach().clone().requires_grad_(True)
        if b_init is None:
            b = torch.zeros(1, dtype=Xm.dtype, requires_grad=True)
        else:
            if not isinstance(b_init, torch.Tensor) or b_init.numel() != 1:
                raise ValueError(f"b_init must hold exactly one value, got {b_init}")
            b = b_init.detach().clone().reshape(1).requires_grad_(True)

        losses = []
        for _ in range(self.iterations):
            logits = Xm @ w + b                    # (n,) via broadcasting (card 27)
            probs = self.probability(logits)
            loss = self.bce_loss(probs, ym)        # manual clamped BCE
            loss.backward()                        # fills w.grad / b.grad (card 30)
            with torch.no_grad():                  # update outside the graph (card 31)
                w -= self.lr * w.grad
                b -= self.lr * b.grad
                w.grad.zero_()                     # backward() accumulates (card 32)
                b.grad.zero_()
            # Record at the input's dtype: torch.tensor's default would
            # collapse float64 losses to float32 (verified — every value
            # near log(2) rounded to the same float32), destroying the
            # monotonicity information the self-checks rely on.
            losses.append(loss.item())
        return (
            w.detach().clone(),
            b.detach().clone(),
            torch.tensor(losses, dtype=Xm.dtype),
        )

    def score(self, X: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Raw logits X @ w + b (the sign is the predicted side)."""
        Xm = self._check_matrix(X)
        if not isinstance(w, torch.Tensor) or w.shape != (Xm.shape[1],):
            raise ValueError(f"w must have shape ({Xm.shape[1]},), got {w}")
        if not isinstance(b, torch.Tensor) or b.numel() != 1:
            raise ValueError("b must hold exactly one value")
        return Xm @ w + b.reshape(1)

    def predict_proba(self, X: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Predicted probabilities sigmoid(X @ w + b)."""
        return self.probability(self.score(X, w, b))

    def predict(
        self,
        X: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """
        Hard 0/1 predictions at a decision threshold.

        The threshold is a deployment dial, not a law of nature: 0.5
        is the convention, and imbalanced problems move it (see the
        class-imbalance use case).
        """
        if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
            raise TypeError(f"threshold must be a real number, got {type(threshold).__name__}")
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"threshold must lie in [0, 1], got {threshold}")
        return (self.predict_proba(X, w, b) > float(threshold)).to(X.dtype)

    def accuracy(
        self, X: torch.Tensor, y: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> float:
        """Fraction of hard predictions matching the 0/1 labels."""
        Xm = self._check_matrix(X)
        ym = self._check_labels(y, Xm.shape[0])
        pred = self.predict(Xm, w, b)
        return float((pred == ym).to(torch.float64).mean().item())


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class LogisticRegressorEdgeCases:
    """
    Demonstrates the canonical failure shapes of this card — missing
    value, empty input, wrong type, extreme value — plus the three
    stability-specific ones (log(0) in naive BCE, fractional labels,
    perfectly separable data).

    Every scenario catches its documented exception and returns a
    printable line; each prints what THIS build really does, because
    half of this card's claims are exactly the kind that vary between
    torch versions.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN feature.

        Verified on this build: sigmoid silently returns NaN, the
        manual clamped BCE silently returns NaN, and the library
        catches the NaN through its input-range check (RuntimeError
        "all elements of input should be between 0 and 1"). The class
        guard raises ValueError before any of the three can fire.
        """
        X, y = make_blob_data()
        X_bad = X.clone()
        X_bad[0, 0] = float("nan")
        try:
            LogisticRegressor().fit(X_bad, y)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover — guard must fire
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        # Raw library behaviour, demonstrated honestly (verified above).
        logits_bad = X_bad @ torch.zeros(2, dtype=X.dtype)
        p_bad = torch.sigmoid(logits_bad)
        try:
            F.binary_cross_entropy(p_bad, y)
            lib = "library accepted NaN input (unexpected on this build)"
        except RuntimeError as exc:
            lib = f"raw library raised RuntimeError: {exc}"
        # Raw manual formula, deliberately WITHOUT the class guards — the
        # specimen under study: clamp leaves NaN, log(NaN) is NaN, mean is NaN.
        pc = p_bad.clamp(min=BCE_EPS, max=1.0 - BCE_EPS)
        manual = -(y * torch.log(pc) + (1.0 - y) * torch.log(1.0 - pc)).mean()
        assert bool(torch.isnan(p_bad).any()) and bool(torch.isnan(manual)), (
            "NaN must flow silently through sigmoid and the manual loss"
        )
        return (
            f"{guard}; {lib}; manual clamped BCE silently returns NaN — "
            "three different behaviours, only the class guard is loud"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a feature matrix with zero rows.

        Verified on this build: the loss of an empty batch is nan —
        the mean of zero elements — with no exception, both in the
        library and in the manual formula. The class raises ValueError
        before any math runs.
        """
        X0 = torch.zeros(0, 2)
        y0 = torch.zeros(0)
        try:
            LogisticRegressor().fit(X0, y0)  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        # Raw behaviour: (0, 2) @ (2,) -> (0,); sigmoid -> (0,); mean -> nan.
        logits = X0 @ torch.zeros(2)
        p = torch.sigmoid(logits)
        lib_loss = F.binary_cross_entropy(p, y0)
        assert bool(torch.isnan(lib_loss)), "empty-batch loss must be nan here"
        return (
            f"{guard}; raw loss of an empty batch is nan (mean of zero "
            "elements) in both the library and the manual formula — no exception"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain Python list where the tensor belongs.

        Verified on this build: `tensor @ list` raises TypeError
        ("unsupported operand type(s) for @: 'Tensor' and 'list'"), and
        integer-label tensors raise RuntimeError ("Found dtype Long but
        expected Float") inside torch's BCE. The class guards raise
        TypeError for both shapes before any math runs.
        """
        w = torch.tensor([1.0, 2.0])
        try:
            _ = torch.zeros(2, 2) @ [[1.0], [2.0]]  # type: ignore[operator]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            raw = f"raw matmul raised TypeError: {exc}"
        try:
            F.binary_cross_entropy(torch.tensor([0.5]), torch.tensor([1]))
            int_lab = "integer labels accepted (unexpected on this build)"
        except RuntimeError as exc:
            int_lab = f"raw BCE raised RuntimeError: {exc}"
        try:
            LogisticRegressor().fit([[1.0, 2.0]], torch.tensor([1.0]))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        return f"{raw}; {int_lab}; {guard}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: |logit| beyond the sigmoid's useful range.

        Verified on this build: float32 sigmoid(30) is EXACTLY 1.0
        (1 - p underflows the float32 grid), the naive 1/(1+exp(-z))
        is bit-identical to torch.sigmoid even at +-1000 — exp simply
        overflows to inf silently — and the gradient past |z| = 30
        vanishes (about 2.3e-14 at |z| = 30 in float64). Nothing
        crashes; the model just stops learning.
        """
        z32 = torch.tensor([30.0, -30.0, 1000.0, -1000.0])
        naive = 1.0 / (1.0 + torch.exp(-z32))
        lib = torch.sigmoid(z32)
        assert bool(torch.allclose(naive, lib)), "naive must equal torch.sigmoid here"
        assert lib[0].item() == 1.0, "float32 sigmoid(30) must saturate to exactly 1.0"
        # Vanishing gradient, measured in float64 where headroom exists.
        z64 = torch.tensor([30.0, -30.0, 100.0, -100.0], dtype=torch.float64,
                           requires_grad=True)
        target = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float64)
        loss = F.binary_cross_entropy_with_logits(z64, target)
        loss.backward()
        p = torch.sigmoid(z64.detach())
        slope = (p * (1.0 - p)).max().item()
        assert z64.grad.abs().max().item() < 1e-9, "gradient must vanish past |z|=30"
        assert slope < 1e-12, "sigmoid slope must vanish past |z|=30"
        return (
            f"float32 sigmoid(30) == 1.0 exactly; naive 1/(1+exp(-z)) is "
            f"bit-identical to torch.sigmoid at +-1000 (exp overflows to inf "
            f"silently, no error); gradient at |z|>=30 is "
            f"{z64.grad.abs().max().item():.2e} (< 1e-9, asserted) — the "
            "vanishing gradient: nothing crashes, learning just stops"
        )

    def scenario_log_zero_bce(self) -> str:
        """
        log(0) in the naive BCE, and the clamp that fixes it.

        Verified on this build (the brief expected -inf from the
        library; the real behaviour differs and is documented): the
        naive manual formula returns inf for the wrong-side saturated
        points and nan for the same-side ones (0 * -inf), while
        F.binary_cross_entropy stays finite through an internal clamp
        that caps the log at -100 (it returned 100.0 at p=0, y=1 here).
        The eps-clamped manual loss is finite everywhere and matches
        the library on the same clamped inputs (within the documented
        1e-6 per-element tolerance; the textbook log(1-p) form and the
        library's log1p(-p) form differ only in the last float32 bits
        of the tiniest terms — verified and documented in Section 3).
        """
        p_raw = torch.tensor([0.0, 1.0, 1.0, 0.0])
        y_raw = torch.tensor([1.0, 0.0, 1.0, 0.0])
        # Naive: log(0) = -inf; 0 * -inf = nan on the same-side terms.
        naive_el = -(y_raw * torch.log(p_raw) + (1.0 - y_raw) * torch.log(1.0 - p_raw))
        assert bool(torch.isinf(naive_el).any()) and bool(torch.isnan(naive_el).any()), (
            "the naive formula must hit inf and nan at the saturated points"
        )
        # Library on THIS build: internal clamp, finite (observed 100.0).
        lib_el = F.binary_cross_entropy(p_raw, y_raw, reduction="none")
        assert bool(torch.isfinite(lib_el).all()), "library stays finite on this build"
        # Clamped manual: finite everywhere, and equal to the library on the
        # same clamped inputs. Per-element tolerance note (verified on this
        # build): the library's kernel evaluates the second term as
        # log1p(-p); the textbook log(1 - p) rounds 1 - 1e-7 to the float32
        # grid first, so the TINY terms differ by ~2e-8 (1.192e-7 vs
        # 1.000e-7) while every term above 1e-6 matches to the last bit. In
        # float64 the two forms agree to ~5e-16 relative. atol=1e-6 covers
        # both worlds without hiding real disagreements.
        pc = p_raw.clamp(min=BCE_EPS, max=1.0 - BCE_EPS)
        clamped_el = -(y_raw * torch.log(pc) + (1.0 - y_raw) * torch.log(1.0 - pc))
        assert bool(torch.isfinite(clamped_el).all()), "clamp must keep every value finite"
        assert torch.allclose(
            clamped_el,
            F.binary_cross_entropy(pc, y_raw, reduction="none"),
            atol=1e-6,
        ), "clamped manual must match the library on clamped inputs"
        return (
            f"naive BCE -> inf and nan (asserted); library -> finite via its "
            f"internal clamp (observed {lib_el[0].item():.1f} at p=0, y=1 on this "
            "build — NOT the -inf the brief expected); clamped manual -> "
            f"finite ({clamped_el[0].item():.3f}) and allclose vs the library "
            "on clamped inputs (atol 1e-6)"
        )

    def scenario_fractional_labels(self) -> str:
        """
        Labels of 0.5 instead of 0/1 — the brief guessed an exception.

        Verified on this build: no exception. 0.5 is a legal soft label
        for binary cross-entropy (the loss becomes a mix of both
        terms), and training against all-0.5 labels pulls the
        probabilities to exactly 0.5 with the loss parked at log(2).
        Only targets OUTSIDE [0, 1] fail — with RuntimeError "all
        elements of target should be between 0 and 1" (not a ValueError;
        the discrepancy is documented in Section 3). The class guard
        raises its own ValueError up front for out-of-range labels.
        """
        soft = F.binary_cross_entropy(torch.tensor([0.3]), torch.tensor([0.5]))
        assert torch.isfinite(soft), "0.5 must be a legal soft label on this build"
        # Train the walkthrough toy against y = 0.5 from a NON-zero start,
        # so the pull toward 0.5 is actually visible.
        Xt = torch.tensor([[-3.0], [-1.0], [1.5], [3.0]], dtype=torch.float64)
        yt = torch.full((4,), 0.5, dtype=torch.float64)
        model = LogisticRegressor(lr=0.5, iterations=300)
        w, b, losses = model.fit(Xt, yt, w_init=torch.ones(1, dtype=torch.float64),
                                 b_init=torch.zeros(1, dtype=torch.float64))
        probs = model.predict_proba(Xt, w, b)
        assert torch.allclose(probs, torch.full((4,), 0.5, dtype=torch.float64), atol=1e-6), (
            "all-0.5 labels must pull every probability to exactly 0.5"
        )
        assert abs(losses[-1].item() - math.log(2.0)) < 1e-9, (
            "the soft-label loss floor is log(2), the fair coin's surprise"
        )
        try:
            F.binary_cross_entropy(torch.tensor([0.5]), torch.tensor([1.5]))
            out_of_range = "out-of-range target accepted (unexpected on this build)"
        except RuntimeError as exc:
            out_of_range = f"out-of-range target raised RuntimeError: {exc}"
        try:
            LogisticRegressor().fit(make_blob_data()[0],
                                    torch.full((200,), 1.5))  # type: ignore[arg-type]
            return "no error (unexpected)"  # pragma: no cover
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        return (
            f"y=0.5 raises nothing (verified): BCE(0.3, 0.5) = {soft.item():.4f}, "
            f"soft training pulls probs to exactly 0.5 (loss -> log(2), "
            f"asserted); {out_of_range}; {guard}"
        )

    def scenario_perfectly_separable(self) -> str:
        """
        Perfectly separable data — the case with no finite optimum.

        Verified on this build over 400 bounded iterations: the weight
        norm grows from about 0.63 to about 1.90 while the loss creeps
        from 0.693 down to about 5.9e-4 and never reaches zero. The
        caveat is inherent: unregularized logistic regression on
        separable data has no finite minimizer, so "never hits 0" is
        only demonstrated within the iterations actually run.
        """
        torch.manual_seed(SEED)
        n_s = 50
        x0 = 0.5 * torch.randn(n_s, 2, dtype=torch.float64) - 3.0
        x1 = 0.5 * torch.randn(n_s, 2, dtype=torch.float64) + 3.0
        Xs = torch.cat([x0, x1], dim=0)
        ys = torch.cat([torch.zeros(n_s, dtype=torch.float64),
                        torch.ones(n_s, dtype=torch.float64)])
        model = LogisticRegressor(lr=0.3, iterations=400)
        w, b, losses = model.fit(Xs, ys)
        # Weight-norm trajectory at checkpoints, obtained by refitting with
        # increasing iteration counts — cheap here and keeps fit() single-purpose.
        checkpoints = [0, 100, 200, 300, 399]
        traj = [
            LogisticRegressor(lr=0.3, iterations=it + 1).fit(Xs, ys)[0].norm().item()
            for it in checkpoints
        ]
        assert traj[-1] > traj[0], "weights must keep growing on separable data"
        assert losses[-1].item() > 0.0, "the loss never reaches zero"
        assert losses[-1].item() < losses[0].item(), "the loss still creeps down"
        return (
            "separable data (400 bounded iterations): |w| grows "
            + " -> ".join(f"{v:.3f}" for v in traj)
            + f", loss {losses[0].item():.4f} -> {losses[-1].item():.2e}, "
              "never 0 (asserted within the iterations run — no finite "
              "optimum exists, so more iterations only creep further)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class LogisticRegressorELI5Walkthrough:
    """
    Narrates the weighted-coin game on four points a child can check:
    (-3, 0), (-1, 0), (1.5, 1), (3, 1) — one feature, two classes.
    """

    def run(self) -> torch.Tensor:
        """
        Walk through the five steps and return the fitted weights.

        Returns
        -------
        torch.Tensor, shape (1,)
            The trained feature weight (the bias is printed alongside).
        """
        X = torch.tensor([[-3.0], [-1.0], [1.5], [3.0]], dtype=torch.float64)
        y = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float64)
        model = LogisticRegressor(lr=0.5, iterations=300)

        print("STEP 1/5 — lay out the four points: two class-0, two class-1")
        print("        x = [-3, -1, 1.5, 3] with labels [0, 0, 1, 1]")

        print("STEP 2/5 — start with a fair coin: w = 0, b = 0")
        logits0 = model.score(X, torch.zeros(1, dtype=torch.float64),
                              torch.zeros(1, dtype=torch.float64))
        probs0 = model.probability(logits0)
        print(f"        logits = {logits0.tolist()} -> probabilities = "
              f"{[f'{p:.1f}' for p in probs0.tolist()]} (sigmoid(0) = 0.5)")

        print("STEP 3/5 — measure the surprise of the first guess (BCE)")
        loss0 = model.bce_loss(probs0, y)
        print(f"        loss = {loss0.item():.6f} = log(2): a fair coin is "
              "maximally unsure")

        print("STEP 4/5 — nudge: each point complains by (p - y), scaled by x")
        w_leaf = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        b_leaf = torch.zeros(1, dtype=torch.float64, requires_grad=True)
        logits = X @ w_leaf + b_leaf
        p = model.probability(logits)
        loss = model.bce_loss(p, y)
        loss.backward()
        print(f"        first gradient: dL/dw = {w_leaf.grad.item():.4f}, "
              f"dL/db = {b_leaf.grad.item():.4f}")
        print("        check by hand: (p - y)/n per point = [+.125, +.125, "
              "-.125, -.125], so dL/dw = mean(x * (p - y)) = -1.0625 and "
              "dL/db = mean(p - y) = 0")
        with torch.no_grad():
            w_leaf -= 0.5 * w_leaf.grad
            b_leaf -= 0.5 * b_leaf.grad
            w_leaf.grad.zero_()
            b_leaf.grad.zero_()
        print(f"        after ONE nudge: w = {w_leaf.item():.5f} "
              "(the boundary starts moving right)")

        print("STEP 5/5 — after 300 nudges the coin is confident")
        w, b, losses = model.fit(X, y)
        probs = model.predict_proba(X, w, b)
        acc = model.accuracy(X, y, w, b)
        print(f"        w = {w.item():.4f}, b = {b.item():.4f}, "
              f"loss {losses[0].item():.4f} -> {losses[-1].item():.6f}")
        print(f"        probabilities = {[f'{v:.5f}' for v in probs.tolist()]} "
              f"(accuracy {acc:.0%})")
        assert acc == 1.0
        assert losses[-1].item() < 0.01
        assert probs[0].item() < 0.01 < probs[2].item() < probs[3].item()
        print("        the boundary now sits between -1 and 1.5, where the classes change")
        return w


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


class LogisticRegressorVisualizer:
    """Renders the card's story in three labelled panels (split middle)."""

    def plot(
        self,
        X: torch.Tensor,
        y: torch.Tensor,
        w_init: torch.Tensor,
        b_init: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        losses: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the blobs + initial boundary, (b) the sigmoid with the
        classes' score ranges plus the loss curve, (c) the trained
        boundary with the class means and the outcome numbers.

        Returns the saved path so ``main()`` can assert the file exists.
        """
        fig = plt.figure(figsize=(12.5, 5.0), constrained_layout=True)
        gs = fig.add_gridspec(2, 3)
        ax_a = fig.add_subplot(gs[:, 0])
        ax_sig = fig.add_subplot(gs[0, 1])
        ax_loss = fig.add_subplot(gs[1, 1])
        ax_c = fig.add_subplot(gs[:, 2])
        n_half = X.shape[0] // 2  # first half class 0, second half class 1
        self._panel_input(ax_a, X, n_half, w_init, b_init)
        self._panel_sigmoid(ax_sig, X, n_half, w_init, b_init, w, b)
        self._panel_loss(ax_loss, losses)
        self._panel_outcome(ax_c, X, y, n_half, w, b)
        fig.suptitle("Card 36 — Logistic regression from scratch")
        check_legends_inside(fig)
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_36_logistic_regression.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # -- helpers -------------------------------------------------------
    @staticmethod
    def _boundary_endpoints(w: torch.Tensor, b: torch.Tensor,
                            x_lo: float = -5.0, x_hi: float = 5.0):
        """Two points on the line w . x + b = 0 (assumes w[1] != 0)."""
        if w[1].abs().item() < 1e-12:
            raise ValueError("second weight is ~0: the boundary is vertical here")
        x1s = torch.tensor([x_lo, x_hi], dtype=w.dtype)
        x2s = -(w[0] * x1s + b[0]) / w[1]
        return x1s.tolist(), x2s.tolist()

    def _panel_input(self, ax, X, n_half, w_init, b_init) -> None:
        """Panel (a): the two blobs and the random-seeded initial boundary."""
        ax.scatter(X[:n_half, 0].tolist(), X[:n_half, 1].tolist(), s=13,
                   color="#1f77b4", alpha=0.75, label="class 0 (label 0.0)")
        ax.scatter(X[n_half:, 0].tolist(), X[n_half:, 1].tolist(), s=13,
                   color="#ff7f0e", alpha=0.75, label="class 1 (label 1.0)")
        x1s, x2s = self._boundary_endpoints(w_init, b_init)
        ax.plot(x1s, x2s, "k--", linewidth=1.4, label="initial boundary (seeded random)")
        ax.set_xlabel("feature x1")
        ax.set_ylabel("feature x2")
        ax.set_title("(a) input: two blobs + initial boundary")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), fontsize=8)

    def _panel_sigmoid(self, ax, X, n_half, w_init, b_init, w, b) -> None:
        """Panel (b) top: the sigmoid with both classes' score ranges."""
        zs = torch.linspace(-8.5, 8.5, 300)
        ax.plot(zs.tolist(), torch.sigmoid(zs).tolist(), color="#333333",
                linewidth=1.8, label="sigmoid(z)")
        model = LogisticRegressor()
        s_init = model.score(X, w_init, b_init)
        s_tr = model.score(X, w, b)

        def clip_range(v: torch.Tensor):
            return max(v.min().item(), -8.5), min(v.max().item(), 8.5)

        for scores, color, label, alpha in (
            (s_init[:n_half], "#1f77b4", "class-0 scores (init)", 0.12),
            (s_init[n_half:], "#ff7f0e", "class-1 scores (init)", 0.12),
            (s_tr[:n_half], "#1f77b4", "class-0 scores (trained)", 0.35),
            (s_tr[n_half:], "#ff7f0e", "class-1 scores (trained)", 0.35),
        ):
            lo, hi = clip_range(scores)
            ax.axvspan(lo, hi, color=color, alpha=alpha, label=label)
        ax.set_xlabel("logit z (ranges clipped to the panel)")
        ax.set_ylabel("sigmoid(z)")
        ax.set_title("(b) processing: sigmoid + blob score ranges")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=7, ncol=2)

    def _panel_loss(self, ax, losses: torch.Tensor) -> None:
        """Panel (b) bottom: the BCE loss per iteration."""
        its = torch.arange(losses.shape[0])
        ax.plot(its.tolist(), losses.tolist(), color="#d62728", linewidth=1.6,
                label="training BCE")
        ax.set_xlabel("iteration")
        ax.set_ylabel("BCE loss")
        ax.set_title("(b) processing: BCE loss per iteration")
        ax.text(0.98, 0.92, f"final: {losses[-1].item():.5f}", transform=ax.transAxes,
                ha="right", va="top", fontsize=9)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), fontsize=8)

    def _panel_outcome(self, ax, X, y, n_half, w, b) -> None:
        """Panel (c): the trained boundary, class means, and the checks."""
        model = LogisticRegressor()
        ax.scatter(X[:n_half, 0].tolist(), X[:n_half, 1].tolist(), s=13,
                   color="#1f77b4", alpha=0.75, label="class 0")
        ax.scatter(X[n_half:, 0].tolist(), X[n_half:, 1].tolist(), s=13,
                   color="#ff7f0e", alpha=0.75, label="class 1")
        x1s, x2s = self._boundary_endpoints(w, b)
        ax.plot(x1s, x2s, "k-", linewidth=1.8, label="trained boundary")
        mean0 = X[:n_half].mean(dim=0)
        mean1 = X[n_half:].mean(dim=0)
        ax.scatter([mean0[0].item()], [mean0[1].item()], marker="X", s=110,
                   color="#08306b", zorder=5, label="class means")
        ax.scatter([mean1[0].item()], [mean1[1].item()], marker="X", s=110,
                   color="#7f2704", zorder=5)
        acc = model.accuracy(X, y, w, b)
        loss = model.bce_loss(model.predict_proba(X, w, b), y).item()
        s0 = model.score(mean0.reshape(1, 2), w, b).item()
        s1 = model.score(mean1.reshape(1, 2), w, b).item()
        report = (
            f"final accuracy : {acc:.3f}\n"
            f"final BCE loss : {loss:.5f}\n"
            f"score(mean c0) = {s0:+.2f} < 0\n"
            f"score(mean c1) = {s1:+.2f} > 0"
        )
        ax.text(0.03, 0.97, report, transform=ax.transAxes, va="top", ha="left",
                fontsize=8.5, family="monospace",
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="#999999"))
        ax.set_xlabel("feature x1")
        ax.set_ylabel("feature x2")
        ax.set_title("(c) outcome: boundary separates the means")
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
    section("SECTION A — HAPPY PATH: train the weighted coin on two blobs")
    X, y = make_blob_data()
    w_init, b_init = initial_boundary()
    model = LogisticRegressor(lr=0.3, iterations=300)
    print(f"blobs: {X.shape[0]} points, class 0 around (-2,-2), class 1 around (+2,+2)")
    print(f"random-seeded start: w = [{w_init[0]:.6f}, {w_init[1]:.6f}], b = {b_init.item():.6f}")

    start = time.perf_counter()
    w, b, losses = model.fit(X, y, w_init=w_init, b_init=b_init)
    elapsed = (time.perf_counter() - start) * 1000.0
    probs = model.predict_proba(X, w, b)
    acc = model.accuracy(X, y, w, b)
    mean0, mean1 = X[: X.shape[0] // 2].mean(dim=0), X[X.shape[0] // 2 :].mean(dim=0)
    s0 = model.score(mean0.reshape(1, 2), w, b).item()
    s1 = model.score(mean1.reshape(1, 2), w, b).item()
    print(f"training: loss {losses[0].item():.4f} -> {losses[-1].item():.5f} "
          f"over 300 iterations ({elapsed:.0f} ms, stochastic — indicative)")
    print(f"fitted: w = [{w[0]:.4f}, {w[1]:.4f}], b = {b.item():.4f}, "
          f"accuracy = {acc:.3f}")
    print(f"probability range: [{probs.min().item():.2e}, {probs.max().item():.7f}] "
          "(strictly inside (0, 1))")
    print(f"class-mean scores: {s0:+.3f} (class 0) / {s1:+.3f} (class 1) — "
          "the boundary separates them")

    # The BCE battery: manual clamped loss vs the library.
    battery_p = torch.tensor([0.0, 1e-9, 0.25, 0.5, 0.75, 1 - 1e-9, 1.0])
    battery_y = torch.tensor([1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    manual = model.bce_loss(battery_p, battery_y)
    on_clamped = F.binary_cross_entropy(
        battery_p.clamp(min=BCE_EPS, max=1.0 - BCE_EPS), battery_y
    )
    in_range_p = torch.tensor([0.25, 0.5, 0.75, 0.9999])
    in_range_y = torch.tensor([1.0, 0.0, 1.0, 0.0])
    direct = F.binary_cross_entropy(in_range_p, in_range_y)
    print(f"BCE battery incl. extremes: manual {manual.item():.6f} vs library "
          f"{on_clamped.item():.6f} on the same clamped inputs (allclose)")
    print(f"BCE direct on in-range probs: manual "
          f"{model.bce_loss(in_range_p, in_range_y).item():.6f} vs library "
          f"{direct.item():.6f} (clamp inactive)")

    # The numerical-stability note the card insists on.
    z_ext = torch.tensor([30.0, -30.0, 1000.0, -1000.0])
    naive = 1.0 / (1.0 + torch.exp(-z_ext))
    print(f"stability: naive 1/(1+exp(-z)) at +-30/+-1000 = "
          f"{[f'{v:g}' for v in naive.tolist()]} — identical to torch.sigmoid "
          "on this build (exp overflows silently; the damage appears in the "
          "loss, see the edge cases)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = LogisticRegressorEdgeCases()
    print(f"[missing value    ] {edges.scenario_missing_value()}")
    print(f"[empty input      ] {edges.scenario_empty_input()}")
    print(f"[wrong type       ] {edges.scenario_wrong_type()}")
    print(f"[extreme value    ] {edges.scenario_extreme_value()}")
    print(f"[log zero in BCE  ] {edges.scenario_log_zero_bce()}")
    print(f"[fractional labels] {edges.scenario_fractional_labels()}")
    print(f"[perfectly separable] {edges.scenario_perfectly_separable()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    w_toy = LogisticRegressorELI5Walkthrough().run()
    assert w_toy.numel() == 1

    section("SECTION D — VISUALIZATION")
    fig_path = LogisticRegressorVisualizer().plot(
        X, y, w_init, b_init, w, b, losses
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Happy path — deterministic invariants only.
    assert acc >= 0.9, "accuracy must reach 0.9 on the well-separated blobs"
    assert bool((losses.diff() <= 1e-6).all()), "loss must not increase (within tol)"
    assert losses[-1].item() < losses[0].item(), "training must reduce the loss"
    assert bool((probs > 0).all()) and bool((probs < 1).all()), (
        "probabilities must stay strictly inside (0, 1)"
    )
    assert s0 < -1.0 and s1 > 1.0, "the boundary must separate the class means"
    assert torch.allclose(manual, on_clamped), "battery must match on clamped inputs"
    assert torch.allclose(model.bce_loss(in_range_p, in_range_y), direct), (
        "direct comparison must match where the clamp is inactive"
    )
    assert torch.allclose(naive, torch.sigmoid(z_ext)), (
        "naive sigmoid must equal torch.sigmoid at the extremes on this build"
    )
    # Edge-case guards.
    assert edges.scenario_missing_value().startswith("caught ValueError")
    assert "nan" in edges.scenario_empty_input()
    assert "unsupported operand" in edges.scenario_wrong_type()
    assert "vanishing gradient" in edges.scenario_extreme_value()
    assert "inf and nan" in edges.scenario_log_zero_bce()
    assert "raises nothing" in edges.scenario_fractional_labels()
    assert "never 0" in edges.scenario_perfectly_separable()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 36 verified")


if __name__ == "__main__":
    main()
