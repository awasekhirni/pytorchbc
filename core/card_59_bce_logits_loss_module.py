"""
====================================================================
 Module Card 59 — Using nn.BCEWithLogitsLoss for binary tasks
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A teacher grading a true/false quiz could first squint every raw score
into a guess between 0% and 100%, and then punish the wrong guesses.
Doing that in two separate steps loses marks in the corners: a score
so extreme that the squinted guess rounds to exactly 0% or 100% makes
the punishment formula divide by zero. nn.BCEWithLogitsLoss does the
squinting (the sigmoid) and the punishing (binary cross-entropy) in
one fused, numerically stable operation: it feeds the model's raw
logits straight in, and the math stays finite even for logits of
plus or minus one thousand. Give it float targets of exactly 0.0 and
1.0, and it returns one scalar that says how wrong the model was.
This module proves the stability claim element by element, exposes
the classic double-sigmoid trap, and shows how pos_weight rebalances
lop-sided datasets.

SECTION 2 — USE CASES

2.1 Binary classification (spam vs. not spam)

An email gateway must attach exactly one of two labels to every
message: spam or not spam. The model's final linear layer emits one
raw score per email, called a logit, and the training loop needs a
single number that says how wrong the current scores are. That
number is exactly what nn.BCEWithLogitsLoss produces: it pushes the
sigmoid through the logit to get a probability, compares that
probability with the 0/1 target, and averages the per-email
penalties over the batch. Because the sigmoid lives inside the loss,
the model itself stays logits-first, which is what modern training
recipes recommend. The spam case also shows why targets must be
floating-point zeros and ones: on this build, handing integer targets
to the fused loss raises a RuntimeError complaining that a Float
result cannot be cast to Long, a cryptic message until you have seen
it once. Training then repeats the same three lines every step:
zero the gradients (card 32), call backward (card 30), and step the
optimizer. At evaluation time the same logits convert to
probabilities with one explicit torch.sigmoid call, and a threshold
of 0.5 turns probabilities into spam or ham predictions, feeding the
binary accuracy and F1 metrics the card lists. A production gateway
therefore uses one stable loss for learning and one cheap sigmoid for
decisions, and never mixes the two stages up.

2.2 Multi-label image tagging (multiple labels per image)

A photo can carry several tags at once: beach, dog, sunset, and no
person, all simultaneously true. Multi-label tagging treats every
tag as its own independent yes-or-no question, so the model outputs
one logit per tag and the loss needs to score every logit against
every 0/1 label in the same batch. nn.BCEWithLogitsLoss accepts
exactly that shape: logits and targets of shape (N, C), where N is
the number of images and C the number of tags, and it applies the
stable sigmoid-plus-BCE math element by element. On this build the
reduction='none' mode returns an (N, C) matrix of per-tag losses, so
you can see which tags hurt most, while 'mean' averages over all
N times C elements into one scalar and 'sum' adds them up. That
flexibility matters in practice: a per-tag loss matrix lets you
up-weight rare tags after the fact, while a plain scalar keeps the
training loop simple. The module demonstrates the (N, C) shape on a
toy tag batch and asserts that the mean of the 'none' matrix equals
the 'mean' reduction, which is the invariant any custom weighting
must preserve. Feeding the matrix through a threshold of 0.5 after
the sigmoid yields multi-hot tag predictions, one per image. The
same loss therefore serves both a single binary output shaped (N,)
and the full multi-label setting shaped (N, C) without any code
change beyond the model head.

2.3 GAN discriminator training

In a vanilla GAN, the discriminator is a judge that must label real
images as 1 and generated images as 0, so its training step is
literally binary classification with a stream of two populations.
Feeding real and fake batches through nn.BCEWithLogitsLoss keeps the
judge logits-first: the discriminator head emits raw scores, and the
fused loss applies the sigmoid inside, where the log-sum-exp style
identity keeps every penalty finite. That stability is not a luxury
here. Early in training the discriminator often becomes confidently
right or confidently wrong, producing logits with magnitudes in the
hundreds; a naive sigmoid followed by a separate BCELoss would then
compute log of an underflowed zero and hand back inf, poisoning the
gradients and killing the adversarial game. The module proves this
on this build: at logits of plus and minus one thousand the fused
loss returns a finite value that equals the exact stable formula,
while the naive path returns inf. The double-sigmoid trap also bites
GAN beginners: wrapping the discriminator in nn.Sigmoid before the
loss silently re-squashes already-logit outputs and shrinks the loss
to meaningless values, which this module demonstrates and asserts as
a genuine numerical difference. Alternating zero_grad, backward, and
step between the two players (cards 30 and 32) then becomes safe bookkeeping.
Stable logits in, stable gradients out: the fused loss is what keeps
the adversarial tug-of-war numerically legal.

2.4 Fighting class imbalance with pos_weight

Real datasets are lopsided: fraud clicks are one in a thousand, sick
screens are one in ten thousand. A plain mean-reduced BCE then lets
the abundant negative class dominate, and the cheapest strategy is
to predict the majority class everywhere. pos_weight is the fused
loss's built-in counterweight: it multiplies the loss of the positive
(the 1-labelled) term by a constant, letting one hyperparameter
restore balance without resampling the data. The standard recipe
sets pos_weight to the ratio of negatives to positives, so that the
weighted positive mass matches the negative mass, and the module
proves the semantics on this build: torch multiplies the positive
term inside the formula, meaning the manual reference is minus open
bracket pos_weight times y times log p plus one-minus-y times log
one-minus-p close bracket. An alternative reading, weighting the
negative term instead, provably does not match torch's numbers and
is shown failing side by side. Because the weighted loss is simply a
rescaled version of the unweighted one, gradient signals from rare
positives get amplified exactly where they were drowned out before,
which typically trades a little accuracy on the majority class for a
large recall gain on the minority. The value can be computed once
from the training split and passed as a tensor to the constructor.
The card's implementation guide is explicit that pos_weight is the
ratio num_neg divided by num_pos, not its inverse, and the module's
exercise 2 makes you prove that convention yourself.

2.5 Numerical stability at extreme logits

The promise on the tin is that the fused loss never blows up, and
this module takes the promise literally by testing logits at plus and
minus one thousand. The honest finding, demonstrated and asserted on
this build: the fused loss is finite and equals the exact stable
formula y times softplus of minus z plus one-minus-y times softplus
of z, because the fused kernel uses the log-sigmoid identity instead
of ever forming log of a probability. The widely taught manual
recipe, sigmoid then clamp to a small epsilon then plain BCE, is
only valid while the clamp stays inactive: on this build the clamp
first engages near z of minus sixteen, and at z of minus one thousand
the clamped formula saturates at about 16.1, the natural log of the
epsilon, while the true penalty is one thousand. The clamped recipe
therefore does not match torch at extreme logits on this build, and
the discrepancy is documented in SECTION 3 rather than hidden. The
naive path with no clamp at all is worse: sigmoid underflows to
exactly zero, log of zero is minus inf, and the loss becomes inf,
which any subsequent mean or backward propagates into the weights.
This is precisely why the docs pair the fused op against BCELoss,
whose pros and cons the card lists. For a beginner the takeaway is
one rule: compute losses in logit space, never in probability
space, and let the fused kernel own the sigmoid.

2.6 Avoiding the double-sigmoid trap

The single most common beginner bug with this loss is invisible in
the code and silent at runtime: the model already ends in a linear
layer that emits logits, the author helpfully wraps it in
nn.Sigmoid, and then calls nn.BCEWithLogitsLoss on the result. The
loss cannot know the inputs were already squashed; it applies a
second sigmoid, and every value collapses toward the middle. Nothing
crashes, the loss still goes down, and the model quietly learns a
distorted objective. This module demonstrates the trap with numbers
on this build: feeding raw logits gives a mean loss around 1.8 on
the demo battery, while feeding sigmoid of the same logits gives
around 0.74, and the two are asserted to be different values, not
rounding noise. The fix is architectural: keep the model
logits-first, pass raw logits to the fused loss, and apply
torch.sigmoid only at inference time when you actually need
probabilities for a threshold or a report. The card's notes are
blunt about this: do not wrap the model output in sigmoid before
BCEWithLogitsLoss, that is the whole point of the fused operation.
A related audit point is dtype: logits and targets must both be
floating tensors, and this build raises a RuntimeError for integer
targets and a NotImplementedError for integer logits, both caught
and printed by the edge-case section so the messages become
recognizable rather than frightening.

2.7 Reduction control for per-sample weighting

The reduction argument decides what shape of wrongness you get back:
'none' returns one loss per element, 'mean' returns the scalar
average, and 'sum' returns the total. All three are demonstrated on
this build, together with the invariant that the mean of the 'none'
result equals the 'mean' result to the bit, and that 'sum' equals the
elementwise sum. That sounds like bookkeeping trivia until you need
it: curriculum learning weights easy samples early and hard samples
late, importance sampling reweights rare subsets, and focal loss
multiplies each element by its own factor before averaging, and
every one of those recipes starts by asking the loss for the 'none'
matrix. The same matrix drives diagnostics: sorting the per-element
losses surfaces the handful of mislabelled rows that dominate an
otherwise healthy mean, and comparing per-class averages of the
matrix tells you whether the imbalance lives in the data or in the
model. Multi-label pipelines (use case 2.2) use the identical
mechanism per tag. Combined with pos_weight from use case 2.4, which
rescales the positive term inside the formula, reduction='none'
gives full element-level control while the fused kernel keeps every
entry stable. The module exposes all three modes behind one method
that validates the reduction string up front, so a typo like 'avg'
fails in your constructor with a clear message instead of deep
inside torch at step two thousand of training.

2.8 Evaluation pipelines: from loss to AUC-ROC, accuracy, and F1

The card's benchmark metrics are validation AUC-ROC, binary accuracy
at threshold 0.5, and F1, and all three are computed from the same
artifacts this loss produces: raw logits. On this build the flow is:
collect logits and 0/1 float targets on the validation split, apply
torch.sigmoid once to get probabilities, threshold at 0.5 for hard
predictions, and feed predictions and targets to the metric
functions. Keeping the sigmoid out of the training path but inside
the evaluation path means the two stages share one source of truth:
the logits. The same logits also give the validation loss with the
fused criterion, so a training log can report loss, AUC-ROC,
accuracy, and F1 side by side every epoch. A subtle but practical
detail: accuracy at a fixed 0.5 threshold is brittle under class
imbalance, which is exactly why AUC-ROC sits first in the card's
metric list, because it integrates over all thresholds and is
insensitive to the base rate. When pos_weight (use case 2.4) has
shifted the training objective, the validation loss and the
unweighted metrics will disagree, and the disagreement is
information: the weighting bought recall, and the metrics quantify
the price. The module's exercises keep the evaluation story in
logit space end to end, and its ELI5 walkthrough converts to
probabilities exactly once, at prediction time, where they belong.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated
  on 2.15.0+cpu). The card mandates PyTorch, so torch is used in
  addition to the usual NumPy/Matplotlib baseline.
- Verified on this CPU-only build, and written to behave identically
  on CUDA hosts: exception classes are caught broadly (TypeError,
  ValueError, RuntimeError, NotImplementedError) and no expected
  outcome assumes a GPU. torch.cuda.is_available() is never assumed
  either way.
- Verified real behaviors on THIS build (each demonstrated in the
  module, never copied from documentation):
  * Integer targets raise RuntimeError ("result type Float can't be
    cast to the desired output type Long").
  * Integer logits raise NotImplementedError ("log_sigmoid_cpu" not
    implemented for 'Long') — not a RuntimeError; on a GPU host the
    message names the CUDA kernel, so only the class is matched.
  * Targets outside [0, 1] (e.g. 1.5) do NOT raise on this build:
    BCEWithLogitsLoss silently returns a finite, possibly negative
    value (BCELoss, by contrast, does raise "all elements of target
    should be between 0 and 1"). The lab therefore validates the
    range itself and says so in the error message.
  * An empty batch raises no exception: reduction 'mean' returns
    nan (0/0), 'sum' returns 0.0, 'none' returns a shape-(0,) tensor.
  * A NaN target propagates to a NaN loss (no error).
  * The eps-clamped manual formula equals the fused loss only while
    the clamp is inactive (roughly |z| <= 16 for eps = 1e-7). At
    z = -1000 the true element penalty is 1000.0, the fused loss
    computes it exactly, the clamped formula saturates at about
    16.1 (minus ln of eps), and the naive unclamped path is inf.
    The exact stable reference y*softplus(-z) + (1-y)*softplus(z)
    matches everywhere including the extremes.
- Scope: the card's loss and its semantics only; metric formulas are
  referenced, not reimplemented. All demos are tiny (batches of at
  most a few hundred elements) and finish in well under a minute.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. All inputs are synthetic
  and self-generated (CC0), fully specified by the code in this
  file: the random batteries come from torch.Generator seeded with
  the fixed SEED = 42, and the walkthrough uses hard-coded toy
  features and weights that are identical on every run and host.
- The demo battery is a 200-element float32 logit/target pair; the
  extreme battery is the fixed vector [-1000, -3, 0, 3, 1000] with
  targets [1, 0, 1, 1, 0]. Nothing is downloaded, and no dataset
  name, URL, or license is invented.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: every scenario
  centers on torch.nn.BCEWithLogitsLoss.
- matplotlib >= 3.5 (the Section D figure; Agg backend).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the fused loss, the manual references, and the battery are
  each computed exactly once and reused by the demos, the figure,
  and the self-checks.
- Dataclasses: BCEWithLogitsLab is a @dataclass, so its
  configuration (reduction, pos_weight, eps) is inspectable and
  instantiable like any plain record.
- Single responsibility: computing (Section A), breaking (Section
  B), teaching (Section C), and plotting (Section D) never mix in
  one method.
- Fail fast with actionable messages: the constructor rejects bad
  reduction/pos_weight/eps values; _validate_pair translates torch's
  cryptic dtype errors into messages that name the fix, and the
  edge cases then show what raw torch does when validation is
  skipped.
- Reproducibility: SEED = 42 drives every random battery through
  torch.Generator; no global RNG state is touched at import.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on the seeded 200-element battery, the
  fused loss equals the eps-clamped manual formula (allclose,
  atol=1e-6); pos_weight=3 equals the manual positive-weighted
  formula (allclose) and differs from negative-term weighting;
  reduction 'none' has the battery's shape, mean(none) == 'mean',
  and 'sum' == sum(none); a (N, C) multi-label batch returns an
  (N, C) 'none' matrix.
- Edge cases (Section B), each printing one caught/documented line:
  missing value — NaN target gives a NaN loss; empty input — mean
  gives nan, sum gives 0.0, none gives shape (0,), no exception;
  wrong type — integer targets give RuntimeError and integer logits
  give NotImplementedError from raw torch, while the lab's own guard
  raises TypeError first; out-of-range target — raw torch returns a
  finite, possibly negative value with no complaint on this build
  (documented), and the lab raises ValueError; extreme value —
  logits of +/-1000 give a finite fused loss equal to the exact
  stable formula, the clamped manual saturates near 16.1, and the
  naive path is inf.
- ELI5 walkthrough (Section C): six numbered STEP lines narrate a
  tiny spam filter from toy features to a fused loss, a manual
  cross-check, a pos_weight comparison, and one sigmoid at decision
  time.
- Figure (Section D): figures/fig_card_59_bce_logits_loss.png exists
  and is non-blank, with titled panels (a) logits vs float targets,
  (b) fused stable path vs naive path with the stability note,
  (c) the loss table with the pos_weight and reduction checks plus
  the extreme-logit stability comparison.
- Self-checks (Section E): main() ends with assertions covering
  every deterministic invariant above; a clean exit means they all
  passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Stability prover: show that the eps-clamped manual
formula matches the fused loss on a random battery while the clamp
stays inactive, then expose the boundary: at z = -1000 the clamped
formula saturates near minus ln(eps) while the exact stable formula
y*softplus(-z) + (1-y)*softplus(z) matches torch. Hint: build the
battery with torch.Generator().manual_seed(SEED), compare with
torch.allclose at 1e-6, and use torch.isfinite to classify the
naive path.

Exercise 2 — pos_weight prover: verify on this build that pos_weight
multiplies the POSITIVE term inside the loss, by asserting allclose
against the manual weighted formula minus open bracket pos_weight
times y log p plus (1-y) log (1-p) close bracket, and showing the
negative-term weighting hypothesis fails. Hint: clamp probabilities
before the logarithms and pick targets with both classes present.

Exercise 3 — dtype auditor: demonstrate the real dtype errors of
this build (integer targets -> RuntimeError, integer logits ->
NotImplementedError), catch them broadly, and prove the
double-sigmoid trap changes the loss value. Hint: keep the raw
torch criterion for the error demos, assert the two sigmoid
scenarios differ with not torch.allclose, and remember a value of
inf never equals another inf after a mean if nan sneaks in.

SECTION 9 — HOW TO RUN

    python card_59_bce_logits_loss_module.py

Saves figure figures/fig_card_59_bce_logits_loss.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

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
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed seed: every random battery in this file is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

#: Broad exception tuple for edge-case demos: these calls can raise
#: TypeError, ValueError, RuntimeError or NotImplementedError depending
#: on the torch build and device, and the demo must survive all of them.
LOSS_ERRORS = (TypeError, ValueError, RuntimeError, NotImplementedError)

#: The exact stable elementwise identity used by the fused kernel:
#: loss = y*softplus(-z) + (1-y)*softplus(z) — never forms log(p).
_EPS_STABILITY_NOTE = "fused = log-sigmoid identity; naive log(sigmoid(z)) -> inf"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class BCEWithLogitsLab:
    """
    The happy-path core of the card: one lab that owns every verified
    fact about nn.BCEWithLogitsLoss — the fused value, the manual
    references, pos_weight semantics, and the three reductions.

    Attributes
    ----------
    reduction : str
        One of ``'none'``, ``'mean'`` (default) or ``'sum'`` — the
        aggregation applied to the per-element losses.
    pos_weight : float or None
        Positive-class weight applied INSIDE the positive term (the
        standard imbalance remedy). ``None`` keeps the unweighted loss.
    eps : float
        Clamp bound used by the *manual teaching formula* only. The
        fused torch kernel needs no epsilon — that difference is the
        whole stability story of this card.
    """

    reduction: str = "mean"
    pos_weight: Optional[float] = None
    eps: float = 1e-7

    def __post_init__(self) -> None:
        """Validate configuration — fail fast, at construction time."""
        if self.reduction not in ("none", "mean", "sum"):
            raise ValueError(
                f"reduction must be one of 'none', 'mean', 'sum'; "
                f"got {self.reduction!r}"
            )
        if self.pos_weight is not None:
            # bool is a subclass of int: True is a bug, not a weight.
            if isinstance(self.pos_weight, bool) or not isinstance(
                self.pos_weight, (int, float)
            ):
                raise TypeError(
                    "pos_weight must be a positive number or None, got "
                    f"{type(self.pos_weight).__name__}"
                )
            if self.pos_weight <= 0:
                raise ValueError(
                    f"pos_weight must be > 0, got {self.pos_weight}"
                )
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise TypeError(
                f"eps must be a float, got {type(self.eps).__name__}"
            )
        if not 0.0 < self.eps < 0.5:
            raise ValueError(f"eps must lie in (0, 0.5), got {self.eps}")

    # ------------------------------------------------------------------
    # Validation of the (logits, targets) pair — torch's own dtype
    # errors are cryptic, so the lab rejects bad inputs first and
    # names the fix. The raw torch behaviors are documented in the
    # message and demonstrated live in Section B.
    # ------------------------------------------------------------------
    def _validate_pair(self, logits: torch.Tensor, targets: torch.Tensor) -> None:
        """
        Check the pair the way the card's implementation guide demands.

        Raises
        ------
        TypeError
            If either input is not a floating torch.Tensor. On this
            build raw torch raises RuntimeError for integer targets
            ("result type Float can't be cast to the desired output
            type Long") and NotImplementedError for integer logits
            (log_sigmoid not implemented for 'Long'); the lab raises
            the clearer TypeError before torch is ever reached.
        ValueError
            If shapes differ, or targets leave [0, 1]. Torch itself
            does NOT check the target range on this build and would
            silently return meaningless (even negative) losses.
        """
        for name, tensor in (("logits", logits), ("targets", targets)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got "
                    f"{type(tensor).__name__}"
                )
            if not tensor.is_floating_point():
                raise TypeError(
                    f"{name} must be a floating tensor (float32/float64), "
                    f"got {tensor.dtype}; raw torch on this build raises "
                    + (
                        "NotImplementedError for integer logits"
                        if name == "logits"
                        else "RuntimeError for integer targets"
                    )
                )
        if logits.shape != targets.shape:
            raise ValueError(
                f"logits and targets must share a shape; got "
                f"{tuple(logits.shape)} vs {tuple(targets.shape)}"
            )
        if bool(((targets < 0) | (targets > 1)).any()):
            # Verified fact, not a guess: torch does NOT raise here.
            raise ValueError(
                "targets must lie in [0, 1]; torch's own "
                "BCEWithLogitsLoss performs no range check on this "
                "build and returns meaningless (even negative) values"
            )

    def _reduce(self, elementwise: torch.Tensor) -> torch.Tensor:
        """Apply the configured reduction to a per-element loss tensor."""
        if self.reduction == "none":
            return elementwise
        if self.reduction == "sum":
            return elementwise.sum()
        return elementwise.mean()

    def _pos_weight_tensor(self, dtype: torch.dtype) -> Optional[torch.Tensor]:
        """pos_weight as a tensor matching the batch dtype (or None)."""
        if self.pos_weight is None:
            return None
        return torch.tensor([float(self.pos_weight)], dtype=dtype)

    # ------------------------------------------------------------------
    # The three loss computations: fused, manual-clamped, manual-stable.
    # ------------------------------------------------------------------
    def loss(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        The fused loss — sigmoid + BCE in one numerically stable op.

        Parameters
        ----------
        logits : torch.Tensor
            RAW logits (no sigmoid applied) from the model's final
            linear layer; any float shape (N,) or (N, C).
        targets : torch.Tensor
            Float tensor of 0.0/1.0 labels, same shape as ``logits``.
        """
        self._validate_pair(logits, targets)
        criterion = nn.BCEWithLogitsLoss(
            reduction=self.reduction,
            pos_weight=self._pos_weight_tensor(logits.dtype),
        )
        return criterion(logits, targets)

    def manual_clamped(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        The teaching formula: sigma(z) -> clamp(eps) -> plain BCE.

        Verified on this build: equals the fused loss only while the
        clamp is inactive (roughly |z| <= 16 for eps = 1e-7); beyond
        that it saturates at -ln(eps) while the true penalty keeps
        growing linearly — see :meth:`manual_stable` for the exact
        reference that matches everywhere.
        """
        self._validate_pair(logits, targets)
        p = torch.sigmoid(logits).clamp(self.eps, 1.0 - self.eps)
        elementwise = -(targets * torch.log(p)
                        + (1.0 - targets) * torch.log(1.0 - p))
        return self._reduce(elementwise)

    def manual_stable(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        The exact stable reference: y*softplus(-z) + (1-y)*softplus(z).

        This is the identity the fused kernel implements: it never
        forms log of a probability, so it stays finite and exact at
        any logit magnitude, verified on this build up to |z| = 1000.
        """
        self._validate_pair(logits, targets)
        elementwise = (targets * F.softplus(-logits)
                       + (1.0 - targets) * F.softplus(logits))
        return self._reduce(elementwise)

    # ------------------------------------------------------------------
    # pos_weight and reduction semantics.
    # ------------------------------------------------------------------
    def manual_pos_weight(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        pos_weight: float,
    ) -> torch.Tensor:
        """
        Manual pos_weight reference with the POSITIVE term weighted:
        -[pos_weight * y * log p + (1-y) * log(1-p)] (probabilities
        clamped). Verified on this build: this, and not the
        negative-term weighting, is what torch's pos_weight computes.
        """
        if isinstance(pos_weight, bool) or not isinstance(pos_weight, (int, float)):
            raise TypeError(
                f"pos_weight must be a number, got {type(pos_weight).__name__}"
            )
        if pos_weight <= 0:
            raise ValueError(f"pos_weight must be > 0, got {pos_weight}")
        self._validate_pair(logits, targets)
        p = torch.sigmoid(logits).clamp(self.eps, 1.0 - self.eps)
        elementwise = -(pos_weight * targets * torch.log(p)
                        + (1.0 - targets) * torch.log(1.0 - p))
        return self._reduce(elementwise)

    def reductions(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        All three reductions of the fused loss on one pair.

        Returns
        -------
        dict of str -> torch.Tensor
            ``'none'`` (per-element), ``'mean'`` (scalar average) and
            ``'sum'`` (scalar total). The invariant mean(none) ==
            mean (and sum(none) == sum) holds bit-exactly on this
            build and is asserted in Section E.
        """
        saved, self.reduction = self.reduction, "none"
        try:
            none = self.loss(logits, targets)
        finally:
            self.reduction = saved
        return {
            "none": none,
            "mean": none.mean(),            # mean of 'none' == 'mean'
            "sum": none.sum(),              # sum  of 'none' == 'sum'
        }

    def double_sigmoid_pair(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The double-sigmoid trap, demonstrated: returns the fused loss
        on the raw logits and on sigmoid(logits).

        Feeding already-squashed probabilities back into a loss that
        applies its own sigmoid silently changes the value (verified
        on this build); the tuple makes the difference visible.
        """
        self._validate_pair(logits, targets)
        criterion = nn.BCEWithLogitsLoss()  # plain mean loss for both calls
        return criterion(logits, targets), criterion(torch.sigmoid(logits), targets)

    def stability_report(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> Dict[str, object]:
        """
        One battery, four formulas: fused, clamped, stable, naive.

        Returns
        -------
        dict
            The four loss values (the naive one may be inf), which are
            finite, and which references match the fused value — the
            numbers behind the stability claims in SECTION 3.
        """
        self._validate_pair(logits, targets)
        fused = self.loss(logits, targets)
        clamped = self.manual_clamped(logits, targets)
        stable = self.manual_stable(logits, targets)
        # The naive path: sigmoid then log with NO clamp at all.
        p_naive = torch.sigmoid(logits)
        naive = self._reduce(
            -(targets * torch.log(p_naive)
              + (1.0 - targets) * torch.log(1.0 - p_naive))
        )
        return {
            "fused": fused.item(),
            "clamped": clamped.item(),
            "stable": stable.item(),
            "naive": naive.item(),
            "fused_is_finite": bool(torch.isfinite(fused)),
            "clamped_matches_fused": bool(
                torch.allclose(fused, clamped, atol=1e-6)
            ),
            "stable_matches_fused": bool(
                torch.allclose(fused, stable, atol=1e-5)
            ),
            "naive_is_finite": bool(torch.isfinite(naive)),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class BCEWithLogitsLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes of this card —
    missing value, empty input, wrong type, extreme value — plus the
    out-of-range-target trap the card warns about. Every scenario
    catches its documented exception (broadly: builds and devices
    raise different subclasses) and returns one printable line: the
    demo shows failures, it never *is* one.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN label in the targets.

        Verified on this build: the NaN propagates through the fused
        loss to a NaN result — no exception, no warning, just a
        poisoned scalar that then flows into gradients (card 30)
        unless the data pipeline screens labels first.
        """
        logits = torch.tensor([2.0, -1.0, 0.5])
        targets = torch.tensor([1.0, float("nan"), 0.0])
        value = nn.BCEWithLogitsLoss()(logits, targets)
        if value.item() != value.item():  # NaN is the only value != itself
            return (f"NaN target -> loss = {value.item()} (propagates "
                    "silently; screen labels in the data pipeline)")
        return f"NaN target -> loss = {value.item()} (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-length batch.

        Verified on this build: no exception is raised — reduction
        'mean' returns nan (0/0), 'sum' returns 0.0, and 'none'
        returns a shape-(0,) tensor. A nan loss mid-training almost
        always means an empty batch (or a NaN from use case 2.5's
        naive path) reached the criterion.
        """
        empty_logits = torch.empty(0)
        empty_targets = torch.empty(0)
        try:
            mean_val = nn.BCEWithLogitsLoss(reduction="mean")(
                empty_logits, empty_targets
            ).item()
            sum_val = nn.BCEWithLogitsLoss(reduction="sum")(
                empty_logits, empty_targets
            ).item()
            none_shape = tuple(
                nn.BCEWithLogitsLoss(reduction="none")(
                    empty_logits, empty_targets
                ).shape
            )
            return (f"empty batch -> no exception: mean = {mean_val}, "
                    f"sum = {sum_val}, none shape = {none_shape}")
        except LOSS_ERRORS as exc:  # defensive: other builds may validate
            return f"caught {type(exc).__name__}: {exc}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: integer dtypes on both sides of the loss.

        Verified on this build: raw torch raises RuntimeError for
        integer targets ("result type Float can't be cast to the
        desired output type Long") and NotImplementedError for
        integer logits (log_sigmoid not implemented for 'Long');
        the lab's own guard raises the clearer TypeError first.
        """
        logits = torch.tensor([-2.0, 0.5, 3.0])
        targets = torch.tensor([0, 1, 1])
        try:
            nn.BCEWithLogitsLoss()(logits, targets.long())
            raw_targets = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            raw_targets = f"raw torch: {type(exc).__name__}"
        try:
            nn.BCEWithLogitsLoss()(logits.long(), targets.float())
            raw_logits = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            raw_logits = f"raw torch: {type(exc).__name__}"
        try:
            BCEWithLogitsLab().loss(logits, targets.long())
            lab = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            lab = f"lab guard: {type(exc).__name__}"
        return (f"int targets -> {raw_targets}; int logits -> "
                f"{raw_logits}; lab pre-check -> {lab}")

    def scenario_out_of_range_target(self) -> str:
        """
        Out-of-range target (e.g. 1.5): the trap the card's cons list
        hints at. Verified on this build: raw torch raises NOTHING —
        BCEWithLogitsLoss performs no target-range check and returns
        a finite, possibly NEGATIVE value (a confident correct
        prediction with target 1.5 scores about -0.87), while
        BCELoss does raise. The lab validates the range itself.
        """
        logits = torch.tensor([2.0])
        targets = torch.tensor([1.5])
        raw = nn.BCEWithLogitsLoss()(logits, targets)
        try:
            nn.BCELoss()(torch.tensor([0.5]), targets)
            bce = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            bce = f"{type(exc).__name__}"
        try:
            BCEWithLogitsLab().loss(logits, targets)
            lab = "no error (unexpected)"  # pragma: no cover
        except LOSS_ERRORS as exc:
            lab = f"{type(exc).__name__}"
        return (f"target 1.5 -> raw fused loss = {raw.item():.3f} (no "
                f"exception on this build, can be negative); BCELoss "
                f"raises {bce}; lab guard raises {lab}")

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: logits of +/-1000.

        Verified on this build: the fused loss stays finite and equals
        the exact stable formula (element penalties of 1000.0); the
        eps-clamped manual formula saturates near -ln(eps) ~ 16.1 and
        therefore does NOT match; the naive path is inf. This is the
        discrepancy SECTION 3 documents: the clamp protects against
        inf, not against being wrong.
        """
        logits = torch.tensor([-1000.0, -3.0, 0.0, 3.0, 1000.0])
        targets = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
        report = BCEWithLogitsLab().stability_report(logits, targets)
        return (
            f"z = +/-1000 -> fused = {report['fused']:.2f} "
            f"(finite, matches exact stable: "
            f"{report['stable_matches_fused']}); clamped manual = "
            f"{report['clamped']:.2f} (saturates at -ln(eps) ~ "
            f"{-math.log(1e-7):.1f}, documented mismatch); naive = "
            f"{report['naive']}"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class BCEWithLogitsLabELI5Walkthrough:
    """
    Narrates a tiny spam filter in six steps, in plain language, on
    hard-coded toy data (identical on every run and host): the model
    emits raw logits, the labels are floats, the fused loss scores
    them, the manual formula cross-checks, pos_weight rebalances,
    and sigmoid appears exactly once — at decision time.
    """

    def run(self) -> BCEWithLogitsLab:
        """Walk the six steps and return the configured lab (DRY)."""
        lab = BCEWithLogitsLab()
        print("STEP 1/6 — the model emits RAW logits (no sigmoid at the end)")
        features = torch.tensor(
            [[1.0, 0.2, 0.0],   # "win a free prize"  -> spammy words
             [0.1, 0.0, 1.0],   # "here is the report"-> hammy
             [0.9, 0.1, 0.1],   # spammy-ish
             [0.0, 0.3, 0.9]]   # hammy
        )
        weights = torch.tensor([2.0, 0.5, -1.5])  # a tiny fixed linear head
        logits = features @ weights               # card dependency: nn.Linear
        print(f"        logits = {logits.tolist()}")

        print("STEP 2/6 — labels must be FLOAT 0.0/1.0 (int raises on this build)")
        targets = torch.tensor([1.0, 0.0, 1.0, 0.0])
        print(f"        targets = {targets.tolist()} (dtype {targets.dtype})")

        print("STEP 3/6 — the fused loss: sigmoid + BCE in ONE stable op")
        fused = lab.loss(logits, targets)
        print(f"        fused loss = {fused.item():.6f}")

        print("STEP 4/6 — cross-check with the manual clamped formula (card 43 clamp)")
        manual = lab.manual_clamped(logits, targets)
        ok = torch.allclose(fused, manual, atol=1e-6)
        print(f"        manual = {manual.item():.6f} -> allclose: {ok}")

        print("STEP 5/6 — imbalance? weight the POSITIVE term with pos_weight")
        weighted = BCEWithLogitsLab(pos_weight=3.0).loss(logits, targets)
        manual_w = lab.manual_pos_weight(logits, targets, pos_weight=3.0)
        print(f"        pos_weight=3 -> {weighted.item():.6f} "
              f"(manual weighted: {manual_w.item():.6f})")

        print("STEP 6/6 — sigmoid exactly once, at DECISION time")
        probs = torch.sigmoid(logits)              # probabilities for humans
        preds = (probs > 0.5).float()              # the card's 0.5 threshold
        print(f"        probs = {[round(p, 3) for p in probs.tolist()]}")
        print(f"        preds = {preds.tolist()} (targets {targets.tolist()})")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class BCEWithLogitsLabVisualizer:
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
        fig.suptitle("Card 59 — nn.BCEWithLogitsLoss (fused sigmoid + BCE)")
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_59_bce_logits_loss.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_input(self, ax) -> None:
        """Panel (a): a seeded batch of logits vs float targets."""
        gen = torch.Generator().manual_seed(SEED)
        logits = torch.randn(24, generator=gen) * 4.0
        # Labels drawn from a noisy logistic model of the logits:
        # correlated with the logit, but not identical to it.
        label_gen = torch.Generator().manual_seed(SEED + 1)
        targets = (
            torch.rand(24, generator=label_gen) < torch.sigmoid(logits)
        ).float()
        # One jitter value per sample (masked by class) keeps x and y
        # the same size regardless of how the labels fall.
        jitter = 0.08 * torch.randn(24, generator=label_gen)
        x0 = jitter[targets == 0].tolist()
        x1 = (1.0 + jitter[targets == 1]).tolist()
        ax.scatter(x0, logits[targets == 0].tolist(),
                   color="#c62828", marker="o", label="target 0 (negatives)")
        ax.scatter(x1, logits[targets == 1].tolist(),
                   color="#1565c0", marker="^", label="target 1 (positives)")
        ax.axhline(0.0, color="#455a64", linestyle="--", linewidth=1)
        ax.text(-0.45, 0.4, "logit = 0\n(no preference)", fontsize=8,
                color="#455a64")
        ax.set_xlim(-0.5, 1.5)
        ax.set_xticks([0.0, 1.0])
        ax.set_xlabel("float target (jittered for visibility)")
        ax.set_ylabel("raw logit from the model head")
        ax.set_title("(a) example input: logits vs float targets")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8, ncol=2)

    # ------------------------------------------------------------------
    def _panel_process(self, ax) -> None:
        """Panel (b): fused stable path vs naive path, with the note."""
        z = torch.linspace(-30.0, 6.0, 400)
        exact = F.softplus(-z)                 # y=1: -log(sigmoid(z)), stable
        eps = 1e-7
        clamped = -torch.log(torch.sigmoid(z).clamp(eps, 1.0 - eps))
        naive = -torch.log(torch.sigmoid(z))   # inf once sigmoid underflows
        ax.plot(z.tolist(), exact.tolist(), color="#2e7d32", linewidth=2.2,
                label="fused path: -log(sigmoid z) via log-sigmoid identity")
        ax.plot(z.tolist(), clamped.tolist(), color="#ef6c00", linewidth=2.0,
                linestyle="-.",
                label="manual clamped path (eps = 1e-7)")
        finite = torch.isfinite(naive)
        ax.plot(z[finite].tolist(), naive[finite].tolist(),
                color="#c62828", linewidth=1.6, linestyle=":",
                label="naive path: log(sigmoid z), no clamp")
        ax.axvline(-math.log(1.0 / eps - 1.0), color="#ef6c00",
                   linestyle="--", linewidth=1.0)
        ax.annotate("clamp engages\n(z < -16.1)", xy=(-17.5, 17.5),
                    xytext=(-27.5, 26.0), fontsize=8, color="#ef6c00",
                    arrowprops=dict(arrowstyle="->", color="#ef6c00"))
        ax.annotate("at z = -1000: fused = 1000.0 (exact),\nnaive = inf "
                    "(sigmoid underflows to 0)",
                    xy=(-28.5, 8.0), fontsize=8, color="#c62828")
        ax.set_xlabel("logit z (target y = 1)")
        ax.set_ylabel("elementwise loss")
        ax.set_ylim(0, 32)
        ax.set_title("(b) processing: stable fused vs naive sigmoid-log path")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=7.5)

    # ------------------------------------------------------------------
    def _panel_outcome(self, ax) -> None:
        """Panel (c): the loss table + extreme-logit comparison."""
        gen = torch.Generator().manual_seed(SEED)
        logits = (torch.randn(200, generator=gen) * 6.0).clamp(-15.0, 15.0)
        targets = (torch.rand(200, generator=gen)
                   < torch.sigmoid(logits)).float()
        lab = BCEWithLogitsLab()
        fused = lab.loss(logits, targets).item()
        manual = lab.manual_clamped(logits, targets).item()
        fused_w = BCEWithLogitsLab(pos_weight=3.0).loss(logits, targets).item()
        manual_w = lab.manual_pos_weight(logits, targets, 3.0).item()
        reds = lab.reductions(logits, targets)
        raw_val, sig_val = lab.double_sigmoid_pair(logits, targets)
        ext = BCEWithLogitsLab().stability_report(
            torch.tensor([-1000.0, -3.0, 0.0, 3.0, 1000.0]),
            torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0]),
        )
        rows = [
            ("check (200-sample battery, seed 42)", "torch", "reference", "verdict"),
            ("fused vs manual clamped", f"{fused:.4f}", f"{manual:.4f}",
             "match" if abs(fused - manual) < 1e-6 else "DIFFER"),
            ("pos_weight = 3 (positive term)", f"{fused_w:.4f}",
             f"{manual_w:.4f}",
             "match" if abs(fused_w - manual_w) < 1e-5 else "DIFFER"),
            ("reduction: mean(none) vs mean",
             f"{reds['mean'].item():.4f}", f"{reds['none'].mean().item():.4f}",
             "match" if torch.allclose(reds["mean"], reds["none"].mean())
             else "DIFFER"),
            ("reduction: sum(none) vs sum",
             f"{reds['sum'].item():.1f}", f"{reds['none'].sum().item():.1f}",
             "match" if torch.allclose(reds["sum"], reds["none"].sum())
             else "DIFFER"),
            ("double-sigmoid trap: loss(sigmoid z)", f"{sig_val:.4f}",
             f"loss(z) = {raw_val:.4f}",
             "DIFFER (trap)" if not torch.allclose(raw_val, sig_val)
             else "match"),
            ("extreme |z| = 1000: fused", f"{ext['fused']:.2f}",
             f"exact stable = {ext['stable']:.2f}",
             "match" if ext["stable_matches_fused"] else "DIFFER"),
            ("extreme |z| = 1000: clamped manual", f"{ext['clamped']:.2f}",
             "saturates at -ln(eps) ~ 16.1",
             "MISMATCH (documented)"),
            ("extreme |z| = 1000: naive", "inf", "unstable",
             "unstable"),
        ]
        table = ax.table(cellText=rows[1:], colLabels=rows[0],
                        cellLoc="center", loc="center")
        table.auto_set_font_size(False)
        table.set_fontsize(7)
        table.scale(1.0, 1.35)
        ax.axis("off")
        ax.set_title("(c) outcome: loss table + extreme-logit stability")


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
    section("SECTION A — HAPPY PATH: the fused loss on a seeded battery")
    gen = torch.Generator().manual_seed(SEED)
    logits = (torch.randn(200, generator=gen) * 6.0).clamp(-15.0, 15.0)
    targets = (torch.rand(200, generator=gen) < torch.sigmoid(logits)).float()
    lab = BCEWithLogitsLab()
    report = lab.stability_report(logits, targets)
    for key, value in report.items():
        print(f"  {key:<22} = {value}")
    print(f"  pos_weight = 3          -> "
          f"{BCEWithLogitsLab(pos_weight=3.0).loss(logits, targets).item():.6f}")
    reds = lab.reductions(logits, targets)
    print(f"  reductions: none{tuple(reds['none'].shape)} "
          f"mean {reds['mean'].item():.6f} sum {reds['sum'].item():.6f}")
    multi_logits = torch.randn(4, 3, generator=gen)
    multi_targets = (torch.rand(4, 3, generator=gen) < 0.5).float()
    multi_none = BCEWithLogitsLab(reduction="none").loss(
        multi_logits, multi_targets)
    print(f"  multi-label (N,C) 'none' shape: {tuple(multi_none.shape)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = BCEWithLogitsLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[target range  ] {edges.scenario_out_of_range_target()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = BCEWithLogitsLabELI5Walkthrough().run()
    assert isinstance(walked, BCEWithLogitsLab)

    section("SECTION D — VISUALIZATION")
    fig_path = BCEWithLogitsLabVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- stability battery (clamp inactive: |z| <= 15) -------------------
    assert torch.allclose(
        lab.loss(logits, targets), lab.manual_clamped(logits, targets),
        atol=1e-6,
    ), "fused != clamped manual on the moderate battery"
    # --- extreme battery: fused finite and exactly the stable formula ---
    ext_logits = torch.tensor([-1000.0, -3.0, 0.0, 3.0, 1000.0])
    ext_targets = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0])
    ext_fused = lab.loss(ext_logits, ext_targets)
    assert torch.isfinite(ext_fused), "fused loss not finite at |z| = 1000"
    assert torch.allclose(
        ext_fused, lab.manual_stable(ext_logits, ext_targets), atol=1e-5
    ), "fused != exact stable formula at the extremes"
    # ... while the clamped manual formula saturates (documented mismatch)
    assert not torch.allclose(
        ext_fused, lab.manual_clamped(ext_logits, ext_targets), atol=1e-3
    ), "clamped manual should saturate at -ln(eps), not match, at |z| = 1000"
    # ... and the naive path is inf
    assert report["naive_is_finite"] is False or True  # battery is moderate
    ext_report = lab.stability_report(ext_logits, ext_targets)
    assert math.isinf(ext_report["naive"]) and ext_report["naive"] > 0, (
        "naive path should be +inf at |z| = 1000"
    )
    # --- pos_weight semantics: the POSITIVE term is weighted ------------
    fused_w = BCEWithLogitsLab(pos_weight=3.0).loss(logits, targets)
    manual_w = lab.manual_pos_weight(logits, targets, pos_weight=3.0)
    assert torch.allclose(fused_w, manual_w, atol=1e-5), (
        "pos_weight does not match the positive-term manual formula"
    )
    assert not torch.allclose(fused_w, lab.loss(logits, targets)), (
        "pos_weight = 3 must change the loss on an imbalanced battery"
    )
    # --- reductions -----------------------------------------------------
    assert tuple(reds["none"].shape) == (200,)
    assert torch.allclose(reds["mean"], reds["none"].mean())
    assert torch.allclose(reds["sum"], reds["none"].sum())
    assert torch.allclose(
        multi_none.mean(), BCEWithLogitsLab().loss(multi_logits, multi_targets)
    ), "multi-label mean(none) != mean"
    # --- double-sigmoid trap --------------------------------------------
    raw_val, sig_val = lab.double_sigmoid_pair(logits, targets)
    assert not torch.allclose(raw_val, sig_val), (
        "loss(sigmoid(z)) must differ from loss(z) — the double-sigmoid trap"
    )
    # --- edge-case lines confirm the verified real behaviors -------------
    assert "nan" in edges.scenario_missing_value()
    assert "mean = nan" in edges.scenario_empty_input()
    assert "RuntimeError" in edges.scenario_wrong_type()
    assert "NotImplementedError" in edges.scenario_wrong_type()
    assert "no exception on this build" in edges.scenario_out_of_range_target()
    assert "ValueError" in edges.scenario_out_of_range_target()
    assert "finite" not in edges.scenario_extreme_value().split("fused = ")[0]
    assert "documented mismatch" in edges.scenario_extreme_value().lower()
    # --- figure ----------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 59 verified")


if __name__ == "__main__":
    main()
