"""
====================================================================
 Module Card 112 — Implementing Dice Loss and Focal Loss for
 segmentation
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Two teachers grade a coloring contest differently, and this card
closes the loss-family tour that cards 58 to 60 opened. Cross-entropy,
the teacher from card 58, grades every PIXEL equally — and when 95% of
the picture is easy background, it spends almost all its attention
there, so a model that colors everything background still gets a
small loss. Dice loss grades by SHAPE OVERLAP: how much of the
predicted blob covers the true blob, exactly like grading two
colorings by how much ink they share. Focal loss is the second
teacher's rule: stop drilling the examples the student already finds
easy, and spend the lesson on the hard ones — each example's
cross-entropy is scaled down by a factor that shrinks as the model
gets it right. This module implements soft Dice from PROBABILITIES
(not hard predictions), proves the identity Dice = 2·IoU/(1+IoU),
builds focal loss with a numerically safe logarithm, shows the naive
log(0) failure it prevents, combines the two losses, and trains a
tiny seeded net on a 95%-background toy where plain cross-entropy
collapses to all-background and Dice does not.

SECTION 2 — USE CASES

2.1 Medical segmentation with rare foreground

The card's first scenario is the reason both losses exist. In medical
images the thing you want is usually tiny — a lesion a few dozen
pixels wide inside the 512x512 scans a card 111 U-Net segments,
so the foreground is one to five
percent of the pixels and the background is everything else. Train
that with plain cross-entropy and the optimizer discovers a lazy
shortcut: predict background everywhere. The mean pixel loss only
rises a little, pixel accuracy stays above ninety-five percent, and
the model has learned nothing a clinician needs. Dice loss refuses
the shortcut by construction: it normalizes per CLASS, not per pixel,
so the rare class counts as much as the common one, and predicting
nothing where the lesion is gives a foreground Dice near zero no
matter how few those pixels are. This module demonstrates both sides
on one synthetic 95%-background mask: the all-background prediction
scores a mean cross-entropy of only about 0.25 — it looks like
progress — while its foreground Dice is about 0.01, and its mean Dice
loss about 0.50, because Dice averages the two classes instead of the
1024 pixels. The training demo then makes the difference dynamic: a
tiny net trained with Dice reaches foreground IoU above 0.8 on the
imbalanced toy, while its cross-entropy twin sits in the
all-background basin at IoU 0.000 within the same budget. That
contrast — the card's whole purpose — is printed, and the Dice side
is asserted with margin.

2.2 Object detection with extreme imbalance

The card's second scenario moves from masks to boxes: in dense
detection, a detector evaluates thousands of candidate windows per
image and almost all of them are background — exactly the class
imbalance Dice and Focal were built to survive. Focal loss was
born in this setting — the detection paper cited by the card — as a
one-line change to cross-entropy: multiply each example's loss by
(1 - p_t)^gamma, where p_t is the model's probability for the correct
class. Easy background windows (p_t near 1) get their loss crushed
toward zero; the few hard or positive windows keep almost full
weight, so the gradient budget flows to where learning is still
needed. This module makes the mechanism measurable on crafted
examples: an easy window with p_t about 0.998 and a hard one with
p_t about 0.60 have a loss ratio of about 207 to 1 at gamma 0,
and the ratio grows to about five million at gamma 2 — the easy
example is not merely less important, it is effectively silenced.
The same table shows the counterfeit risk the card's cons list
warns about: gamma is sensitive to tune, and at gamma 5 the easy
loss is about 2e-16 — if your data is mostly easy examples and the
only supervision left is noise, the loss has thrown away the signal
too. Exercise 2 pins the whole story with asserts: gamma 0
reproduces weighted cross-entropy exactly, and the easy/hard ratio
strictly grows with gamma.

2.3 Boundary-sensitive segmentation training

The card's third scenario is the boundary itself: cell membranes,
vessel walls, organ contours — thin structures where being off by one
pixel is the whole error. Region losses like Dice treat a mask as one
blob and score its overlap, so a prediction that is perfect except
at the rim loses only the rim's worth of intersection and union.
Boundary F-score, one of the card's benchmark metrics, makes the
same trade explicit for evaluation: precision and recall computed on
pixels within a tolerance band of the true contour. This module
builds the training-side companion: soft Dice computed from
probabilities, so every pixel contributes a fractional, differentiable
amount and gradients (asserted finite and non-zero) can flow into
the logits of every boundary pixel — hard predictions (argmax) would
zero the gradient almost everywhere, which is precisely why the card
says to apply softmax before computing Dice. The module's soft Dice
sums the intersection p·g and the cardinality p+g over the spatial
dims, per class, then averages classes; on its synthetic
bright-region task the trained per-pixel probabilities sharpen until
the argmax mask nearly matches the true region, and the training
curve in the outcome figure shows the Dice loss falling to near zero
while the mean IoU of the predicted masks climbs past 0.8 — the
overlap the boundary was sharpened to maximize. Combined with Focal,
the pair is the standard recipe for boundary-critical training: Dice
supplies the region-level pressure, Focal keeps per-pixel pressure
on the uncertain rim.

2.4 The Dice identity: Dice = 2·IoU/(1+IoU)

The card's benchmark metrics list names mIoU and Dice side by side,
and they are not independent numbers: they are two readings of the
same overlap, connected by an exact identity this module proves
instead of quoting. For one class, soft Dice = 2|A∩B|/(|A|+|B|) and
IoU = |A∩B|/|A∪B|; a line of algebra gives Dice = 2·IoU/(1+IoU),
which this module asserts per class on crafted masks (two partially
overlapping squares) and on a seeded random batch, to a tight
allclose tolerance. The identity explains three practical facts. A
model at Dice 0.80 is only at IoU 0.667 — Dice flatters, because it
double-counts the intersection; publishing one as the other
exaggerates results, so papers must say which they mean. The map is
monotone: optimizing one optimizes the other, which is why training
with Dice loss and evaluating with IoU (card 96's classification
metric summed over pixels) is coherent. And the endpoints agree:
IoU 0 means Dice 0, IoU 1 means Dice 1. The module also shows where
the identity needs care: the derivation divides by |A|+|B|, and when
BOTH the prediction and the target are empty that denominator is
zero — the 0/0 of use case 2.5 — and the soft, probabilistic version
needs the same guard, which is exactly why the smooth term exists.
The identity prover is exercise 1, asserted, not eyeballed.

2.5 The smooth term and the empty mask

The card's implementation guide sets smooth=1.0 to avoid division by
zero, and this module verifies what actually happens at 0/0 on this
build rather than trusting folklore. Soft Dice for one class is
2·sum(p·g) / (sum(p) + sum(g)); when a mask has NO foreground pixels
anywhere and the model also predicts none, numerator and denominator
are both exactly zero, and torch's division of 0.0 by 0.0 yields
NaN — not an exception, a silent NaN that then poisons the loss, the
gradients, and by the next optimizer step the weights. The smooth
term changes the denominator to sum(p) + sum(g) + s: with s=1 the
empty-and-empty case becomes s/s = 1, perfect agreement, so the loss
is 0; the module asserts both facts. The convention has a second
face, also demonstrated: when the target is empty but the model
PREDICTS foreground, the raw ratio is 0/(sum of predictions), which
rewards the false alarms correctly with Dice 0, while the smoothed
version gives a small nonzero s/(sum+s) — the price of safety is
that tiny masks can never be scored exactly zero or exactly one. The
module also documents the flip side the card's own code snippet
relies on: the smooth term is added to numerator AND denominator, so
an all-background prediction against a real foreground target scores
about 0.02-0.03 rather than a clean 0 — negligible on real masks,
visible on toy ones, and the honest number is printed either way.

2.6 Focal loss and the safe logarithm

Focal loss is cross-entropy times (1 - p_t)^gamma, and the card's
snippet computes it from cross_entropy's own value via
p_t = exp(-CE) — a formulation this module verifies as SAFE.
The naive route takes the predicted probability and applies
torch.log. On this build, a wrong logit gap of 200 makes
float32 softmax emit an EXACT 0.0 for the true class; torch.log of
0.0 is -inf (no exception); the naive loss becomes inf,
and backpropagation turns the gradients into NaN — the model dies
silently. The built-in route computes CE from log-softmax
internally, staying finite (CE about 200), and p_t = exp(-200)
underflows harmlessly to 0.0, so the modulating factor (1-p_t)^gamma
is 1 and the loss is a finite 200. The module demonstrates all of
this with values and gradient checks, and exercise 2 pins the
recipe with asserts. The same discipline covers the reductions:
with gamma = 0 the modulating factor is identically 1 and focal must
reproduce cross-entropy exactly — plain and alpha-weighted — which
the module asserts with allclose, making gamma=0 the debugging
baseline the card's notes imply. The remaining dial, alpha,
balances classes inside focal; this module applies it with torch's
own weighted-mean convention (sum of weighted terms over sum of
weights) so the gamma=0 identity with F.cross_entropy(weight=...) is
exact, and validates alpha to [0, 1] up front — raw torch silently
accepts negative weights and returns a NEGATIVE loss (verified:
-0.175), which no validation anywhere catches but this module's
does.

2.7 Combining Dice and Focal — the common practice

The card's pros list calls the two losses complementary, and the
standard recipe in segmentation codebases is their weighted sum —
total = dice_loss + lambda · focal_loss — which this module
implements as one method and then audits. The two terms cover each
other's weaknesses. Dice operates per class over whole regions: it
cannot be gamed by frequency, but near-zero overlap its gradient
behavior is the non-smooth worst the card's cons list warns about.
Focal operates per pixel: it is smooth and well-behaved everywhere,
but on an imbalanced mask it inherits cross-entropy's weakness
unless gamma is large enough. Their sum keeps both pressures, and
the single most common bug in combining them is bookkeeping —
double-softmaxing (computing Dice on probabilities then feeding the
same logits through a softmax-expecting focal) or mixing loss scales
— which the module prevents by computing each term through exactly
one validated path and asserting that combined_loss equals
dice_weight·dice_loss + focal_weight·focal_loss evaluated
separately, to the last bit of float arithmetic. Gradients get the
same audit, in the spirit of card 30: after backward through the
combined loss on a seeded batch, every logit gradient is finite
(asserted), non-zero (asserted), and flows to BOTH classes — the
background through Dice's class normalization, the foreground
through focal's per-pixel terms. The imbalance demo of use case 2.1
then shows the combined objective doing its job on the 95%-background
toy, where the Dice term carries the rare class and the focal term
keeps the boundary pixels honest.

2.8 Tuning smooth, gamma, and alpha

The card's key hyperparameters are the three dials this
module's config exposes, and each has a defensible default the demos
ground in numbers. smooth (Dice) exists only to survive the 0/0 empty
mask of use case 2.5: it should be small relative to real masks
— the card's default 1.0 against masks of thousands of pixels
— because a large smooth term blurs small masks' scores toward
one-half and hides the rare objects the loss exists to
protect. gamma (Focal) sets how aggressively easy examples are
down-weighted: at 0 focal IS weighted cross-entropy (asserted),
at 2 — the card's safe default — the easy example's loss is crushed
by four orders of magnitude relative to a hard one, and at 10 it
is about 1e-24, effectively zero, the module's
extreme-value demo. The tuning risk is visible in the same table:
raise gamma too far and only a handful of pixels still contribute
signal, so the loss estimator becomes noisy — the card's cons list
calls it sensitive, and the module shows why. alpha (Focal) is the
class-weight dial; unlike gamma it changes the loss's fixed point
rather than its focus, and this module validates it to [0, 1] with
a clear ValueError, documents that raw torch accepts negative
weights and even returns a negative loss, and demonstrates
that the smoothed Dice path needs no alpha — per-class
averaging already balances the classes, which is why the
training demo trains the imbalanced toy with Dice and no weights.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  on 2.15.0+cpu. The sandbox is CPU-only and headless; no expected
  outcome assumes CUDA, and every assert holds with margin so GPU
  hosts (slightly different float rounding) also pass.
- VERIFIED on this build (never copied from docs): 0.0/0.0 division
  in torch yields NaN silently — 2·sum(p·g)/(sum(p)+sum(g)) with
  both sums zero is NaN, not an exception; with smooth=1.0 the same
  case scores dice 1.0, loss 0.0 (asserted).
- VERIFIED: with a logit gap of 200 (float32), softmax emits an
  EXACT 0.0 for the losing class; torch.log(0.0) = -inf; the naive
  focal -log(p_true) is therefore inf, and its backward pass
  produces NaN gradients. The logit-safe route (CE from
  F.cross_entropy, p_t = exp(-CE)) — the same keep-the-logits
  discipline as card 59's BCEWithLogitsLoss — stays finite at 200.0
  with gradients [-1, 1]. Both directions are demonstrated in Section B.
- VERIFIED: focal with gamma=0 reproduces F.cross_entropy exactly —
  plain (allclose) and alpha-weighted (allclose against
  F.cross_entropy(weight=alpha), whose mean is
  sum(w·CE)/sum(w) — the convention this module implements).
- VERIFIED: F.one_hot rejects float targets with RuntimeError
  "one_hot is only applicable to index tensor of type LongTensor."
  — the module's own validation raises a clearer TypeError first.
- VERIFIED: F.cross_entropy silently ACCEPTS negative class weights
  and can return a NEGATIVE loss (observed -0.175 with weight -1);
  the module therefore validates alpha to [0, 1] itself.
- VERIFIED: an empty (0, C, H, W) batch is a silent trap — soft Dice
  over empty sums scores every class a perfect 1.0 (loss 0.0), while
  focal's mean over zero terms is NaN. The module's validation
  rejects empty batches with its own ValueError; both raw behaviors
  are demonstrated in Section B.
- Imbalance story (deterministic, crafted tensors): a 32x32 mask
  with a 7x7 bright region (49 px, 4.79% foreground — about 95%
  background) and an all-background prediction (bg logit 5, fg
  logit 0) score mean CE about 0.246, background Dice about 0.97,
  foreground Dice about 0.012 raw (about 0.029 smoothed), mean Dice
  loss about 0.50. Asserted with margins (CE < 0.5, fg dice < 0.05,
  bg dice > 0.9, mean dice loss > 0.45).
- Training demo (deterministic under SEED = 42; 64 seeded 32x32
  images, noise std 0.5, one 5x5 bright region per image = 2.4%
  foreground; tiny 3-hidden-conv net — card 75's CNN shrunk to demo
  size; full-batch Adam lr 0.01,
  100 epochs): Dice-trained loss about 0.65 -> about 0.04, training
  IoU about 0.86, fresh-image IoU about 0.83 (asserted >= 0.70 and
  >= 0.75 respectively). The cross-entropy twin trained on the same
  data with the same budget sits in the all-background basin at
  IoU 0.000 (printed as observed, never asserted — given 150 epochs
  it eventually escapes to about 0.85, also printed honestly).
- The card's snippet normalizes Dice by num_classes via .mean();
  this module follows the same per-class-then-average convention, and
  computes Dice from softmax probabilities as the card's notes
  require (never from hard argmax predictions).
- No network access and no external datasets; everything is synthetic
  and seeded. Wall-clock timings are stochastic and never asserted.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: DiceFocalLossLab.make_imbalanced_dataset() draws single-
  channel 32x32 images, each containing one bright square region on
  a dark background plus gaussian noise, with the class-1 mask
  marking exactly the region; the default region side of 5 px makes
  the masks about 97.6% background, and a 7 px side (the imbalance
  story's crafted mask) about 95%.
- The training set is 64 images (generator seed 42); the fresh
  evaluation set is 64 images (generator seed 777) so "IoU on unseen
  images" is a real measurement, not a memorization score.
- Every random draw anywhere in the module (image noise, region
  positions, weight initialization) is fixed by SEED = 42 or a
  private torch.Generator, so every run is bit-identical. No
  external dataset name, URL, or license is claimed.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: its framework classes
  and dependencies are torch.nn.Module, F.softmax, F.cross_entropy,
  and F.one_hot; the only addition to the usual NumPy/Matplotlib
  baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one _validate_pair() guards every loss computation; one
  one-hot builder feeds Dice and the identity proofs; one train_toy()
  (the card 66 rhythm) trains both the Dice and the CE twin.
- Dataclasses: DiceFocalLossLab is a dataclass carrying the card's
  key hyperparameters (smooth, gamma, alpha, and the combination
  weights), validated in __post_init__ before any tensor exists.
- Single responsibility: Dice, focal, and the combined loss are
  separate methods; demonstrating failures (B), teaching (C), and
  plotting (D) never share a method.
- Fail fast with actionable messages: alpha outside [0, 1], smooth
  <= 0, negative gamma, wrong dtypes, and empty batches are rejected
  with messages that name the fix — raw torch accepts several of
  these silently (verified in Section 3).
- Reproducibility: SEED = 42 pins every draw; full-batch training
  without shuffling makes runs bit-identical, so convergence asserts
  carry margin instead of apology.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): on a seeded (2, 3, 8, 8) batch, per-class
  soft Dice equals 2·IoU/(1+IoU) (allclose, raw smooth=0); a
  near-one-hot prediction scores mean Dice loss < 0.01; the
  all-background prediction scores mean Dice loss about 0.51
  (> 0.45) with foreground dice about 0.012 (< 0.05).
- Focal: gamma=0 equals plain and alpha-weighted cross-entropy
  (allclose both); the easy/hard contrast table shows the ratio
  growing with gamma (about 207 at gamma 0, about 5.5 million at
  gamma 2 — asserted strictly increasing); gamma=10 on the easy
  example yields a loss < 1e-6.
- Combined loss: equals dice_weight·dice_loss + focal_weight·
  focal_loss exactly (asserted); gradients through dice, focal, and
  combined are all finite and non-zero (asserted), in the spirit of
  card 30.
- Imbalance story: the 95%-background crafted mask with the
  all-background prediction scores CE about 0.246 (< 0.5), background
  Dice about 0.97 (> 0.9), foreground Dice about 0.012 (< 0.05),
  mean Dice loss about 0.50 (> 0.45).
- Training (100 epochs, deterministic): Dice-trained loss about
  0.65 -> about 0.04, training IoU about 0.86 (asserted >= 0.75),
  fresh-image IoU about 0.83 (asserted >= 0.70); the CE twin's
  observed IoU 0.000 is printed, never asserted.
- Edge case 1, missing value: DiceFocalLossLab(smooth=None) raises
  TypeError naming the field; caught and printed.
- Edge case 2, empty input: an (0, 2, 8, 8) batch makes raw soft
  Dice silently score 0.0 loss and raw focal NaN (both verified),
  while the module's validation raises ValueError; all three shown.
- Edge case 3, wrong type: a float target raises the module's
  TypeError naming the expected long dtype; the raw F.one_hot
  message is demonstrated alongside.
- Edge case 4, extreme value: gamma=10 crushes the easy example's
  focal loss below 1e-6 (verified).
- Extra scenarios (all verified): alpha=1.5 raises ValueError
  while raw torch accepts negative weights and returns a negative
  loss (-0.175 observed); the naive -log(0) route yields inf loss
  and NaN gradients while the safe route yields 200.0 with finite
  gradients; the perfectly confident all-background prediction
  scores foreground Dice exactly 0.0 raw / 0.02 smoothed, and its
  bg-logit-5 twin about 0.012 raw / 0.029 smoothed, against a real
  foreground mask.
- ELI5 walkthrough: six "STEP k/6" lines narrate grading one toy
  prediction with every loss in the card.
- Figure: figures/fig_card_112_dice_focal_loss.png exists,
  non-blank, with three titled panels — (a) the Venn diagram with
  the Dice formula, (b) focal's (1-p)^gamma down-weighting curves
  with easy/hard examples marked, (c) the imbalance table plus the
  Dice/CE training curves.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Identity prover: on crafted hard masks and at least one
seeded soft batch, assert per-class Dice = 2·IoU/(1+IoU) with
torch.allclose. Hint: compute intersection, card, and union as sums
over the same dims; use smooth=0 so the identity is exact, and make
sure every class is present in the crafted targets.

Exercise 2 — Focal prover: assert focal(gamma=0) equals plain and
alpha-weighted F.cross_entropy (allclose), and assert the easy/hard
loss ratio strictly grows as gamma rises over at least three gamma
values. Hint: p_t = exp(-CE) keeps everything finite; the weighted
mean is sum(w·terms)/sum(w) — mirror F.cross_entropy's convention.

Exercise 3 — Trainer: train the seeded imbalanced toy with Dice loss
and assert fresh-image IoU >= 0.70 with margin, then print the
cross-entropy twin's IoU as the observed contrast. Hint:
DiceFocalLossLab.train_toy(kind="dice") is deterministic under
SEED = 42 — observe your numbers first, then assert with margin
below them.

SECTION 9 — HOW TO RUN

    python card_112_dice_focal_loss_module.py

Saves figure figures/fig_card_112_dice_focal_loss.png (Agg backend —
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
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes every data draw and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================


@dataclass
class DiceFocalLossLab:
    """
    The workbench: computes, proves, combines, and trains the card's
    two losses — the happy-path core of this card.

    Attributes
    ----------
    smooth : float
        Dice smoothing term added to numerator AND denominator; keeps
        the empty mask (0/0) finite instead of NaN.
    gamma : float
        Focal focusing exponent: 0 reproduces weighted cross-entropy,
        larger values down-weight easy examples harder.
    alpha : Optional[float]
        Per-class focal weight, applied with torch's weighted-mean
        convention; None means no weighting. Validated to [0, 1].
    dice_weight : float
        Multiplier of the Dice term in combined_loss (use case 2.7).
    focal_weight : float
        Multiplier of the Focal term in combined_loss.
    """

    smooth: float = 1.0
    gamma: float = 2.0
    alpha: Optional[float] = None
    dice_weight: float = 1.0
    focal_weight: float = 1.0

    def __post_init__(self) -> None:
        """Validate the card's key hyperparameters — fail fast."""
        for name, value in (
            ("smooth", self.smooth), ("gamma", self.gamma),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a real number, got "
                    f"{type(value).__name__}"
                )
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if self.smooth <= 0:
            raise ValueError(
                f"smooth must be > 0 to survive the empty-mask 0/0, "
                f"got {self.smooth}"
            )
        if self.gamma < 0:
            raise ValueError(f"gamma must be >= 0, got {self.gamma}")
        if self.alpha is not None:
            # Raw torch accepts negative weights silently and even
            # returns a NEGATIVE loss (verified, Section B) — reject
            # here with a message that names the valid range.
            if isinstance(self.alpha, bool) \
                    or not isinstance(self.alpha, (int, float)):
                raise TypeError(
                    f"alpha must be a real number or None, got "
                    f"{type(self.alpha).__name__}"
                )
            if not 0.0 <= float(self.alpha) <= 1.0:
                raise ValueError(
                    f"alpha must be in [0, 1], got {self.alpha}"
                )
        for name, value in (("dice_weight", self.dice_weight),
                            ("focal_weight", self.focal_weight)):
            if isinstance(value, bool) \
                    or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a real number, got "
                    f"{type(value).__name__}"
                )
            if value < 0:
                raise ValueError(f"{name} must be >= 0, got {value}")

    # ------------------------------------------------------------------
    # Input validation (one guard for every loss computation — DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_pair(
        logits: torch.Tensor, target: torch.Tensor
    ) -> int:
        """
        Validate a (logits, target) pair; return num_classes.

        Raises
        ------
        TypeError
            On non-tensor inputs or a non-long target (raw F.one_hot
            would complain later with a less helpful message).
        ValueError
            On wrong ranks, mismatched shapes, out-of-range class
            ids, or an EMPTY batch — a silent trap otherwise (raw
            soft Dice scores it a perfect 0.0 and raw focal returns
            NaN; verified in Section B).
        """
        if not isinstance(logits, torch.Tensor) \
                or not isinstance(target, torch.Tensor):
            raise TypeError(
                "logits and target must be torch tensors, got "
                f"{type(logits).__name__} and {type(target).__name__}"
            )
        if logits.dim() != 4:
            raise ValueError(
                f"logits must be 4D (batch, classes, height, width), "
                f"got {tuple(logits.shape)}"
            )
        if target.dim() != 3:
            raise ValueError(
                f"target must be 3D (batch, height, width), got "
                f"{tuple(target.shape)}"
            )
        if target.dtype != torch.long:
            raise TypeError(
                "target must be a long tensor of class indices, got "
                f"{target.dtype} (cast with target.long())"
            )
        if logits.shape[0] != target.shape[0] \
                or logits.shape[2:] != target.shape[1:]:
            raise ValueError(
                f"logits {tuple(logits.shape)} and target "
                f"{tuple(target.shape)} do not match: expected the same "
                "batch and spatial dims"
            )
        if logits.shape[0] == 0:
            raise ValueError(
                "empty batch: raw soft Dice would silently score a "
                "perfect 0.0 loss and raw focal would return NaN "
                "(verified in Section B)"
            )
        num_classes = logits.shape[1]
        if num_classes < 1:
            raise ValueError(f"num_classes must be >= 1, got {num_classes}")
        if target.numel() and (
            int(target.min()) < 0 or int(target.max()) >= num_classes
        ):
            raise ValueError(
                "target class ids must be in "
                f"[0, {num_classes}), got min {int(target.min())} max "
                f"{int(target.max())}"
            )
        return num_classes

    # ------------------------------------------------------------------
    # Dice machinery (use cases 2.1, 2.4, 2.5)
    # ------------------------------------------------------------------
    @staticmethod
    def one_hot(target: torch.Tensor, num_classes: int) -> torch.Tensor:
        """(B, H, W) class ids -> (B, C, H, W) float one-hot masks."""
        return F.one_hot(target, num_classes).permute(0, 3, 1, 2).float()

    @staticmethod
    def dice_scores(
        probs: torch.Tensor, onehot: torch.Tensor, smooth: float = 0.0
    ) -> torch.Tensor:
        """
        Per-class soft Dice from PROBABILITIES (never hard argmax):
        (2·sum(p·g) + s) / (sum(p) + sum(g) + s), sums over batch and
        spatial dims — the card's formula.

        smooth=0.0 gives the exact 2|A∩B|/(|A|+|B|) used by the
        identity proof; the empty-and-empty case is then 0/0 = NaN
        (verified in Section B), which is why the loss uses smooth>0.
        """
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        card = (probs + onehot).sum(dims)
        return (2 * inter + smooth) / (card + smooth)

    @staticmethod
    def iou_scores(probs: torch.Tensor, onehot: torch.Tensor) -> torch.Tensor:
        """Per-class soft IoU: |A∩B| / |A∪B| (card 96, summed over pixels)."""
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        union = (probs + onehot).sum(dims) - inter
        return inter / union

    def dice_loss(self, logits: torch.Tensor,
                  target: torch.Tensor) -> torch.Tensor:
        """
        1 - mean over classes of the smoothed soft Dice — the card's
        snippet, verbatim in spirit: softmax FIRST (never argmax),
        per-class scores, class mean.

        Raises
        ------
        TypeError / ValueError
            Via _validate_pair (wrong dtype, wrong shape, empty batch).
        """
        num_classes = self._validate_pair(logits, target)
        probs = F.softmax(logits, dim=1)
        onehot = self.one_hot(target, num_classes)
        return 1 - self.dice_scores(
            probs, onehot, self.smooth
        ).mean()

    # ------------------------------------------------------------------
    # The Dice identity (use case 2.4)
    # ------------------------------------------------------------------
    def dice_iou_identity(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, object]:
        """
        Prove Dice = 2·IoU/(1+IoU) per class, on the given pair.

        Uses the RAW dice (smooth=0) so the identity is exact; asserts
        allclose and returns the evidence (max deviation, per-class
        values). Every class must be present in the target so neither
        denominator degenerates.
        """
        num_classes = self._validate_pair(logits, target)
        probs = F.softmax(logits, dim=1)
        onehot = self.one_hot(target, num_classes)
        dice = self.dice_scores(probs, onehot, smooth=0.0)
        iou = self.iou_scores(probs, onehot)
        identity = 2 * iou / (1 + iou)
        ok = bool(torch.allclose(dice, identity, atol=1e-6))
        assert ok, {"dice": dice, "identity": identity}
        return {
            "dice": dice, "iou": iou, "identity": identity,
            "max_dev": (dice - identity).abs().max().item(),
            "allclose": ok,
        }

    # ------------------------------------------------------------------
    # Focal machinery (use cases 2.2, 2.6)
    # ------------------------------------------------------------------
    def focal_loss(self, logits: torch.Tensor,
                   target: torch.Tensor) -> torch.Tensor:
        """
        alpha · (1 - p_t)^gamma · CE, computed the SAFE way: CE from
        F.cross_entropy (log-softmax inside, finite for any logit
        gap), p_t = exp(-CE) — never -log(p) on a probability, which
        is inf once float32 softmax underflows to exactly 0.0
        (verified in Section B).

        alpha is applied with torch's weighted-mean convention
        (sum of weighted terms / sum of weights) so focal(gamma=0)
        equals F.cross_entropy(weight=alpha) exactly.
        """
        num_classes = self._validate_pair(logits, target)
        flat_logits = logits.permute(0, 2, 3, 1).reshape(-1, num_classes)
        flat_target = target.reshape(-1)
        # CE per element from the built-in logit-safe implementation.
        ce = F.cross_entropy(flat_logits, flat_target, reduction="none")
        pt = torch.exp(-ce)  # finite in [0, 1] even when p underflows
        terms = (1 - pt) ** self.gamma * ce
        if self.alpha is None:
            return terms.mean()
        weights = torch.full(
            (num_classes,), float(self.alpha), dtype=logits.dtype,
            device=logits.device,
        )
        # The OTHER classes share 1 - alpha; with two classes this is
        # the classic detection weighting, and gamma=0 still equals
        # F.cross_entropy(weight=alpha_vec) exactly either way.
        w = (1.0 - float(self.alpha)) / max(num_classes - 1, 1)
        weights = torch.where(
            torch.arange(num_classes, device=logits.device)
            == 0, torch.full_like(weights, float(self.alpha)),
            torch.full_like(weights, w),
        )
        sample_w = weights[flat_target]
        return (terms * sample_w).sum() / sample_w.sum()

    def focal_gamma_table(
        self,
        easy_logits: Optional[torch.Tensor] = None,
        hard_logits: Optional[torch.Tensor] = None,
        gammas: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 5.0),
    ) -> List[Dict[str, float]]:
        """
        The gamma dial on one easy and one hard example: focal loss and
        the hard/easy ratio per gamma, plus the assertion that the
        ratio strictly grows with gamma (easy examples get
        down-weighted harder — use case 2.2).
        """
        easy = easy_logits if easy_logits is not None \
            else torch.tensor([[6.0, 0.0]])
        hard = hard_logits if hard_logits is not None \
            else torch.tensor([[0.4, 0.0]])
        y = torch.tensor([0])
        rows: List[Dict[str, float]] = []
        for gamma in gammas:
            ce_e = F.cross_entropy(easy, y, reduction="none")
            ce_h = F.cross_entropy(hard, y, reduction="none")
            fl_e = ((1 - torch.exp(-ce_e)) ** gamma * ce_e).item()
            fl_h = ((1 - torch.exp(-ce_h)) ** gamma * ce_h).item()
            rows.append({
                "gamma": float(gamma), "easy": fl_e, "hard": fl_h,
                "ratio": fl_h / fl_e if fl_e > 0 else float("inf"),
            })
        ratios = [row["ratio"] for row in rows]
        assert all(
            later > earlier for earlier, later in zip(ratios, ratios[1:])
        ), ratios
        return rows

    # ------------------------------------------------------------------
    # The combined loss (use case 2.7)
    # ------------------------------------------------------------------
    def combined_loss(self, logits: torch.Tensor,
                      target: torch.Tensor) -> torch.Tensor:
        """dice_weight·Dice + focal_weight·Focal — the common practice."""
        return (self.dice_weight * self.dice_loss(logits, target)
                + self.focal_weight * self.focal_loss(logits, target))

    def gradient_report(
        self, logits: torch.Tensor, target: torch.Tensor
    ) -> Dict[str, Dict[str, object]]:
        """
        Backward through Dice, Focal, and the combined loss; assert
        every logit gradient is finite AND non-zero (card 30's
        discipline — a loss whose gradient is dead learns nothing).
        """
        num_classes = self._validate_pair(logits, target)
        report: Dict[str, Dict[str, object]] = {}
        for name, loss_fn in (
            ("dice", lambda l, t: self.dice_loss(l, t)),
            ("focal", lambda l, t: self.focal_loss(l, t)),
            ("combined", lambda l, t: self.combined_loss(l, t)),
        ):
            leaf = logits.detach().clone().requires_grad_(True)
            loss_fn(leaf, target).backward()
            grad = leaf.grad
            assert grad is not None
            assert bool(torch.isfinite(grad).all()), name
            assert bool((grad != 0).any()), name
            report[name] = {
                "finite": bool(torch.isfinite(grad).all()),
                "nonzero": bool((grad != 0).any()),
                "max_abs": grad.abs().max().item(),
                "num_classes": num_classes,
            }
        return report

    # ------------------------------------------------------------------
    # The imbalance story (use case 2.1 — crafted, fully assertable)
    # ------------------------------------------------------------------
    def imbalance_report(self, size: int = 32, region: int = 7) -> Dict[str, object]:
        """
        One 95%-background mask and one all-background prediction.

        The prediction confidently says background everywhere (bg
        logit 5, fg logit 0). Mean CE looks like progress (about
        0.25) because 95% of pixels are trivially right; the per-class
        Dice exposes the miss (foreground dice about 0.01) because it
        averages CLASSES, not pixels.
        """
        if region >= size:
            raise ValueError(f"region ({region}) must be smaller than size ({size})")
        mask = torch.zeros(1, size, size, dtype=torch.long)
        mask[:, 6 : 6 + region, 10 : 10 + region] = 1
        fg_fraction = mask.float().mean().item()
        logits = torch.zeros(1, 2, size, size)
        logits[:, 0] = 5.0  # confident background everywhere
        with torch.no_grad():
            ce = F.cross_entropy(logits, mask).item()
            probs = F.softmax(logits, dim=1)
            onehot = self.one_hot(mask, 2)
            dice_raw = self.dice_scores(probs, onehot, smooth=0.0)
            dice_smooth = self.dice_scores(probs, onehot, self.smooth)
        return {
            "fg_fraction": fg_fraction,
            "ce": ce,
            "dice_bg": dice_raw[0].item(),
            "dice_fg": dice_raw[1].item(),
            "dice_bg_smooth": dice_smooth[0].item(),
            "dice_fg_smooth": dice_smooth[1].item(),
            "mean_dice_loss": (1 - dice_smooth.mean()).item(),
        }

    # ------------------------------------------------------------------
    # Data, scoring, and the training demo (use case 2.1)
    # ------------------------------------------------------------------
    @staticmethod
    def make_imbalanced_dataset(
        n: int = 64,
        size: int = 32,
        noise: float = 0.5,
        region_side: int = 5,
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One bright square region per image — about 97.6% background
        at region_side=5 (the training demo) or about 95% at 7 (the
        story mask's ratio). A private generator fixes every draw.
        """
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        if size < 8:
            raise ValueError(f"size must be >= 8, got {size!r}")
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        if not 1 <= region_side < size:
            raise ValueError(
                f"region_side must be in [1, size), got {region_side}"
            )
        generator = torch.Generator().manual_seed(seed)
        images: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        for _ in range(n):
            image = torch.zeros(1, size, size)
            mask = torch.zeros(size, size, dtype=torch.long)
            top = int(torch.randint(0, size - region_side + 1, (1,),
                                    generator=generator))
            left = int(torch.randint(0, size - region_side + 1, (1,),
                                     generator=generator))
            image[:, top : top + region_side,
                  left : left + region_side] = 1.0
            mask[top : top + region_side, left : left + region_side] = 1
            images.append(
                image + noise * torch.randn(1, size, size,
                                            generator=generator)
            )
            masks.append(mask)
        return torch.stack(images), torch.stack(masks)

    @staticmethod
    def iou_score(pred: torch.Tensor, target: torch.Tensor) -> float:
        """Mean per-image foreground IoU (card 96's overlap fraction)."""
        if pred.shape != target.shape or pred.dim() != 3:
            raise ValueError(
                f"pred and target must share a (B, H, W) shape, got "
                f"{tuple(pred.shape)} and {tuple(target.shape)}"
            )
        pred = pred.long()
        target = target.long()
        inter = ((pred == 1) & (target == 1)).sum(dim=(1, 2)).float()
        union = ((pred == 1) | (target == 1)).sum(dim=(1, 2)).float()
        iou = torch.where(union > 0, inter / union, torch.ones_like(inter))
        return iou.mean().item()

    def train_toy(
        self,
        kind: str = "dice",
        epochs: int = 100,
        lr: float = 0.01,
        n_train: int = 64,
        n_fresh: int = 64,
        region_side: int = 5,
        fresh_seed: int = 777,
    ) -> Dict[str, object]:
        """
        Train the tiny segmentation CNN on the imbalanced toy with the
        chosen loss ("dice" or "ce") — the card 66 rhythm, full batch.

        Deterministic: the model is rebuilt from the pinned seed and
        the loop consumes no randomness, so every run is bit-identical.
        """
        if kind not in ("dice", "ce"):
            raise ValueError(f"kind must be 'dice' or 'ce', got {kind!r}")
        images, masks = self.make_imbalanced_dataset(
            n_train, region_side=region_side
        )
        fresh_images, fresh_masks = self.make_imbalanced_dataset(
            n_fresh, region_side=region_side, seed=fresh_seed
        )
        torch.manual_seed(SEED)  # same init for the dice and the CE twin
        model = TinySegCNN()
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()
            logits = model(images)
            loss = (self.dice_loss(logits, masks) if kind == "dice"
                    else F.cross_entropy(logits, masks))
            loss.backward()
            opt.step()
            history.append(loss.item())
        model.eval()  # inference mode for scoring (card 31)
        with torch.no_grad():
            train_iou = self.iou_score(
                model(images).argmax(dim=1), masks
            )
            fresh_iou = self.iou_score(
                model(fresh_images).argmax(dim=1), fresh_masks
            )
        return {
            "kind": kind,
            "model": model,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
            "train_iou": train_iou,
            "fresh_iou": fresh_iou,
        }


class TinySegCNN(nn.Module):
    """
    The toy's fully-convolutional net: three 3x3 hidden layers at
    full resolution plus a 1x1 head — deliberately tiny so the loss
    (not the architecture) is the only variable in the demos.
    """

    def __init__(self, channels: int = 16) -> None:
        """Three hidden convs and a per-pixel 2-class head."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, 1, H, W) -> (B, 2, H, W) per-pixel logits."""
        return self.net(x)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================


@dataclass
class DiceFocalLossLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the loss-specific
    traps this card is really about.

    Every scenario catches its documented failure and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All raw-torch behaviors below were VERIFIED on torch
    2.15.0+cpu (see Section 3 of the docstring).
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: smooth=None.

        The config rejects it with its own TypeError before any
        tensor exists; the message names the field and the expected
        type, which is exactly what a beginner needs to fix the call.
        """
        try:
            DiceFocalLossLab(smooth=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-image batch, the silent trap.

        VERIFIED: raw soft Dice over an (0, 2, 8, 8) batch sums to
        zeros, so every class scores a PERFECT dice of 1.0 and the
        loss is 0.0 — a broken data loader would look like a solved
        task; raw focal takes a mean over zero terms and returns NaN.
        The module's validation rejects empty batches instead.
        """
        lab = DiceFocalLossLab()
        try:
            lab.dice_loss(torch.zeros(0, 2, 8, 8),
                          torch.zeros(0, 8, 8, dtype=torch.long))
        except ValueError as exc:
            guard = f"module guard: ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        # The raw behavior, computed without the guard (Section 3).
        probs = torch.zeros(0, 2, 8, 8)
        onehot = torch.zeros(0, 2, 8, 8)
        raw_dice = lab.dice_scores(probs, onehot, smooth=1.0)
        raw_ce = F.cross_entropy(
            torch.zeros(0, 2), torch.zeros(0, dtype=torch.long)
        )
        return (
            f"{guard} | raw torch: empty batch scores dice "
            f"{raw_dice.tolist()} -> loss {(1 - raw_dice.mean()).item()}, "
            f"focal = mean of zero terms = {raw_ce.item()}"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a float target where class indices are required.

        The module's TypeError names the expected dtype and the fix;
        the raw one_hot route torch would take dies later with a
        less helpful message (verified quote).
        """
        lab = DiceFocalLossLab()
        logits = torch.randn(1, 3, 6, 6)
        try:
            lab.dice_loss(logits, torch.zeros(1, 6, 6))
        except TypeError as exc:
            guard = f"module guard: TypeError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            F.one_hot(torch.zeros(2, 4), 3)
        except RuntimeError as exc:
            raw = f"raw torch: RuntimeError: {exc}"
        return f"{guard} | {raw}"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: gamma=10 on an easy example.

        VERIFIED: with p_t about 0.9933 the modulating factor
        (1-p_t)^10 is about 1.8e-22, so the easy example's focal loss
        is about 1e-24 — effectively zero. Also the card's cons list
        in numbers: too much gamma throws away the easy signal too.
        """
        easy = torch.tensor([[5.0, 0.0]])
        y = torch.tensor([0])
        ce = F.cross_entropy(easy, y, reduction="none")
        focal_10 = ((1 - torch.exp(-ce)) ** 10.0 * ce).item()
        focal_0 = ((1 - torch.exp(-ce)) ** 0.0 * ce).item()
        assert focal_10 < 1e-6 and focal_10 > 0.0
        return (
            f"gamma=10 on an easy example: focal {focal_0:.4f} (gamma=0) "
            f"-> {focal_10:.2e} (gamma=10) — effectively zero, verified"
        )

    # -- Loss-specific traps (all VERIFIED on this build) --------------

    def scenario_naive_log_zero(self) -> str:
        """
        The log(0) NaN story: naive -log(p) versus the safe route.

        VERIFIED: a logit gap of 200 makes float32 softmax emit an
        EXACT 0.0; torch.log(0.0) is -inf with NO exception; the naive
        loss is inf and its gradients are NaN. The logit-safe route
        (CE built-in, p_t = exp(-CE)) stays at 200.0 with finite
        gradients [-1, 1].
        """
        logits = torch.tensor([[0.0, 200.0]])
        y_wrong = torch.tensor([0])  # the model is confidently wrong
        p = F.softmax(logits, dim=1)
        naive = -torch.log(p[0, y_wrong[0]])
        naive_focal = (1 - p[0, y_wrong[0]]) ** 2 * naive
        leaf = logits.clone().requires_grad_(True)
        pn = F.softmax(leaf, dim=1)
        ((1 - pn[0, y_wrong[0]]) ** 2 * -torch.log(pn[0, y_wrong[0]])) \
            .backward()
        grads_nan = bool(torch.isnan(leaf.grad).any())
        ce = F.cross_entropy(logits, y_wrong, reduction="none")
        pt = torch.exp(-ce)
        safe_focal = ((1 - pt) ** 2 * ce).item()
        # The safe route's own gradients, computed so the claim below is
        # demonstrated rather than quoted: with p_t = 0 the modulating
        # factor is 1, so focal IS cross-entropy and the gradient is
        # softmax minus one-hot — exactly [-1, 1].
        safe_leaf = logits.clone().requires_grad_(True)
        ce_g = F.cross_entropy(safe_leaf, y_wrong, reduction="none")
        ((1 - torch.exp(-ce_g)) ** 2 * ce_g).backward()
        safe_grads = safe_leaf.grad.tolist()
        return (
            f"naive -log(p) with p = 0.0 (exact): loss={naive_focal.item()},"
            f" grads NaN={grads_nan} | safe route: loss={safe_focal:.1f},"
            f" grads {safe_grads} — no exception anywhere, silent NaN only"
        )

    def scenario_alpha_out_of_range(self) -> str:
        """
        alpha outside [0, 1]: guarded here, silently accepted by torch.

        VERIFIED: F.cross_entropy with weight=-1 returns a NEGATIVE
        loss (observed -0.175 on the seeded demo batch) — no error,
        no warning; the module's ValueError is the only guard. The demo
        target is deliberately unbalanced: with equal class counts the
        sample weights [-1, 1, -1, 1] sum to exactly 0 and torch's
        weighted mean divides by zero (inf) — the silent trap hiding
        right next to the silent negative loss.
        """
        try:
            DiceFocalLossLab(alpha=1.5)
        except ValueError as exc:
            guard = f"module guard: ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        generator = torch.Generator().manual_seed(SEED)
        logits = torch.randn(4, 2, generator=generator)
        target = torch.tensor([0, 0, 0, 1])
        raw = F.cross_entropy(logits, target,
                              weight=torch.tensor([-1.0, 1.0]))
        return (
            f"{guard} | raw torch accepts weight=-1 silently and "
            f"returns loss {raw.item():.3f} — NEGATIVE, verified"
        )

    def scenario_all_background_prediction(self) -> str:
        """
        An all-background prediction against a real foreground mask.

        VERIFIED: a PERFECTLY confident all-background prediction has
        foreground probability exactly 0, so its raw foreground dice is
        EXACTLY 0.0 (2·0/(0+|fg|)); with smooth=1 it lifts to about
        0.02 — the smooth term's small price. The imbalance report's
        finite-confidence twin (bg logit 5, soft prob 0.0067) scores
        about 0.012 raw instead, and its mean CE is printed for the
        imbalance contrast.
        """
        report = DiceFocalLossLab().imbalance_report()
        # The perfectly confident prediction: fg probability EXACTLY
        # 0.0, so the raw dice has a zero numerator — the exact-0 case
        # the "exactly 0" claim is about (use case 2.5's flip side).
        size = 32
        mask = torch.zeros(1, size, size, dtype=torch.long)
        mask[:, 6:13, 10:17] = 1  # the imbalance story's 7x7 region
        probs = torch.zeros(1, 2, size, size)
        probs[:, 0] = 1.0
        onehot = DiceFocalLossLab.one_hot(mask, 2)
        raw_exact = DiceFocalLossLab.dice_scores(
            probs, onehot, smooth=0.0
        )[1].item()
        smooth_exact = DiceFocalLossLab.dice_scores(
            probs, onehot, smooth=1.0
        )[1].item()
        assert raw_exact == 0.0, raw_exact
        return (
            f"all-background pred vs 95%-bg mask: perfectly confident "
            f"fg dice raw {raw_exact:.6f} (exactly 0), smoothed "
            f"{smooth_exact:.4f} | bg-logit-5 twin: fg dice raw "
            f"{report['dice_fg']:.4f}, mean CE {report['ce']:.3f} (looks "
            f"like progress), mean dice loss "
            f"{report['mean_dice_loss']:.3f} (Dice disagrees)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================


class DiceFocalLossLabELI5Walkthrough:
    """
    Narrates grading ONE toy prediction with every loss in the card,
    in six steps, in plain language.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the score sheet.

        The toy: one 8x8 image, 3 classes arranged in horizontal
        bands, a decent-but-imperfect prediction, and every loss from
        the card applied to it.
        """
        lab = DiceFocalLossLab()

        print("STEP 1/6 — make one toy picture and its true bands")
        target = torch.zeros(1, 8, 8, dtype=torch.long)
        target[:, :3, :] = 0
        target[:, 3:5, :] = 1
        target[:, 5:, :] = 2
        print(f"        target bands 0/1/2 cover 24/16/24 of 64 pixels")

        print("STEP 2/6 — guess (logits), then probabilities")
        generator = torch.Generator().manual_seed(SEED)
        logits = 3.0 * (lab.one_hot(target, 3) - 0.5) \
            + 0.5 * torch.randn(1, 3, 8, 8, generator=generator)
        probs = F.softmax(logits, dim=1)
        print(f"        logits {tuple(logits.shape)} -> probs "
              f"{tuple(probs.shape)}, rows sum to "
              f"{probs.sum(dim=1)[0, 0, 0].item():.4f}")

        print("STEP 3/6 — grade by overlap: per-class soft Dice")
        onehot = lab.one_hot(target, 3)
        dice = lab.dice_scores(probs, onehot, smooth=0.0)
        iou = lab.iou_scores(probs, onehot)
        print(f"        dice per class {[round(d, 3) for d in dice.tolist()]}"
              f", mean dice loss {(1 - dice.mean()).item():.4f}")

        print("STEP 4/6 — check the identity Dice = 2·IoU/(1+IoU)")
        identity = lab.dice_iou_identity(logits, target)
        print(f"        max deviation from the identity "
              f"{identity['max_dev']:.2e} (allclose "
              f"{identity['allclose']})")

        print("STEP 5/6 — grade per pixel: focal on easy vs hard")
        easy = torch.tensor([[6.0, 0.0]])
        hard = torch.tensor([[0.4, 0.0]])
        y = torch.tensor([0])
        ce_e = F.cross_entropy(easy, y)
        ce_h = F.cross_entropy(hard, y)
        fl_e = ((1 - torch.exp(-ce_e)) ** 2.0 * ce_e).item()
        fl_h = ((1 - torch.exp(-ce_h)) ** 2.0 * ce_h).item()
        print(f"        easy: CE {ce_e.item():.4f} -> focal {fl_e:.2e} | "
              f"hard: CE {ce_h.item():.4f} -> focal {fl_h:.4f} "
              f"(ratio {fl_h / fl_e:,.0f}:1)")

        print("STEP 6/6 — combine, and check gradients flow (card 30)")
        combined = lab.combined_loss(logits, target)
        grads = lab.gradient_report(logits, target)
        print(f"        dice + focal = {combined.item():.4f}; grads "
              f"finite&nonzero: "
              f"{ {k: (v['finite'] and v['nonzero']) for k, v in grads.items()} }")
        return {"identity": identity, "combined": combined.item(),
                "grads": grads}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================


class DiceFocalLossLabVisualizer:
    """Renders the loss story in three labelled panels."""

    def plot(
        self,
        training: Dict[str, object],
        imbalance: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the Venn diagram + Dice formula, (b) focal's
        (1-p)^gamma down-weighting curves, (c) the imbalance table +
        the Dice/CE training curves.

        Reuses the Section A results instead of retraining (DRY).
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_venn(axes[0])
        self._panel_focal(axes[1])
        self._panel_outcome(axes[2], training, imbalance)
        fig.suptitle("Card 112 — Dice loss and Focal loss")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_112_dice_focal_loss.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_venn(self, ax) -> None:
        """Panel (a): the Venn diagram and the Dice formula."""
        ax.set_title("(a) input: two masks, one overlap to grade")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # Two overlapping circles: prediction A (left), target B (right).
        ax.add_patch(Circle((3.6, 6.2), 2.3, facecolor="#bbdefb",
                            edgecolor="#1565c0", alpha=0.75))
        ax.add_patch(Circle((6.4, 6.2), 2.3, facecolor="#c8e6c9",
                            edgecolor="#2e7d32", alpha=0.75))
        ax.text(2.4, 6.2, "prediction\n|A|", ha="center", va="center",
                fontsize=9)
        ax.text(7.6, 6.2, "target\n|B|", ha="center", va="center",
                fontsize=9)
        ax.text(5.0, 6.2, "|A∩B|", ha="center", va="center", fontsize=9,
                fontweight="bold")
        ax.annotate(
            "|A∪B| = |A| + |B| − |A∩B|", xy=(5.0, 4.0), ha="center",
            fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                      edgecolor="#9e9d24"),
        )
        ax.text(5.0, 2.6, "Dice = 2|A∩B| / (|A| + |B|)", ha="center",
                fontsize=10, fontweight="bold")
        ax.text(5.0, 1.5, "= 2·IoU / (1 + IoU)   (use case 2.4)",
                ha="center", fontsize=8.5, style="italic")
        ax.text(5.0, 0.5, "Focal = α(1−p_t)^γ · CE   (use case 2.6)",
                ha="center", fontsize=8.5, style="italic")

    def _panel_focal(self, ax) -> None:
        """Panel (b): the (1-p)^gamma modulating curves + easy/hard."""
        ax.set_title("(b) processing: focal's (1−p)^γ down-weighting")
        p = torch.linspace(0.0, 0.999, 300)
        for gamma, color in ((0.0, "#9e9e9e"), (1.0, "#1f77b4"),
                            (2.0, "#2e7d32"), (5.0, "#d97706")):
            ax.plot(p.tolist(), ((1 - p) ** gamma).tolist(),
                    color=color, linewidth=1.5, label=f"γ = {gamma:g}")
        # The easy and hard examples of use case 2.2, marked at their
        # true p_t: [6,0] -> p_t = 0.998, [0.4,0] -> p_t = 0.599.
        easy_p, hard_p = 0.9975, 0.5987
        for pp, name, color in ((easy_p, "easy", "#2e7d32"),
                                (hard_p, "hard", "#c62828")):
            ax.axvline(pp, color=color, linewidth=0.9, linestyle=":")
            ax.text(pp, 1.02, f"{name}\np={pp:.3f}", ha="center",
                    va="bottom", fontsize=7, color=color)
        ax.set_xlabel("p_t — model's probability for the true class")
        ax.set_ylabel("(1 − p_t)^γ  (loss multiplier)")
        ax.set_ylim(0.0, 1.12)
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18),
                  fontsize=8, ncol=4)
        ax.grid(True, alpha=0.3)

    def _panel_outcome(
        self, ax, training: Dict[str, object],
        imbalance: Dict[str, object],
    ) -> None:
        """Panel (c): the imbalance table + the training curves."""
        ax.set_title("(c) outcome: imbalance table + training")
        ax.axis("off")
        run_dice = training["dice"]  # type: ignore[index]
        run_ce = training["ce"]  # type: ignore[index]
        rows = [
            ("foreground fraction", f"{imbalance['fg_fraction']:.3f}"),
            ("all-bg prediction: mean CE", f"{imbalance['ce']:.3f}"),
            ("all-bg prediction: fg dice",
             f"{imbalance['dice_fg']:.4f}"),
            ("all-bg prediction: mean dice loss",
             f"{imbalance['mean_dice_loss']:.3f}"),
            ("trained IoU: dice / CE",
             f"{run_dice['fresh_iou']:.3f} / {run_ce['fresh_iou']:.3f}"),
        ]
        table = ax.table(
            cellText=rows, colLabels=("95%-background toy", "value"),
            loc="top", cellLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.8)
        table.scale(1.0, 1.35)
        # The training curves, inset below the table.
        inset = ax.inset_axes([0.08, 0.08, 0.86, 0.40])
        inset.plot(run_dice["loss_history"],  # type: ignore[index]
                   color="#1f77b4", linewidth=1.5, label="Dice loss")
        inset.plot(run_ce["loss_history"],  # type: ignore[index]
                   color="#d97706", linewidth=1.2, linestyle="--",
                   label="CE loss (twin)")
        inset.set_xlabel("epoch (full-batch Adam, lr 0.01)", fontsize=6.5)
        inset.set_ylabel("loss", fontsize=6.5)
        inset.tick_params(labelsize=6)
        inset.set_ylim(bottom=0.0)
        # Legend outside the inset so curves are never covered.
        inset.legend(loc="upper center", bbox_to_anchor=(0.5, -0.42),
                     fontsize=6, ncol=2)
        ax.text(0.5, -0.06, "Dice trains the rare class; the CE twin "
                "sits in the all-background basin", transform=ax.transAxes,
                ha="center", fontsize=6.8, style="italic")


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
    section("SECTION A — HAPPY PATH: dice, identity, focal, combine, train")
    lab = DiceFocalLossLab()

    # Soft Dice on a seeded batch, per class and averaged.
    generator = torch.Generator().manual_seed(SEED)
    logits = torch.randn(2, 3, 8, 8, generator=generator)
    bands = torch.zeros(2, 8, 8, dtype=torch.long)
    bands[:, :3, :] = 0
    bands[:, 3:5, :] = 1
    bands[:, 5:, :] = 2
    probs = F.softmax(logits, dim=1)
    onehot = lab.one_hot(bands, 3)
    dice = lab.dice_scores(probs, onehot, smooth=0.0)
    print(f"per-class soft dice: {[round(d, 4) for d in dice.tolist()]}")
    print(f"mean dice loss (smooth=1): "
          f"{lab.dice_loss(logits, bands).item():.4f}")

    # The identity, asserted inside the method.
    identity = lab.dice_iou_identity(logits, bands)
    print(f"dice vs 2·IoU/(1+IoU): max dev "
          f"{identity['max_dev']:.2e}, allclose {identity['allclose']}")

    # A near-perfect prediction vs the all-background prediction.
    perfect = 10.0 * lab.one_hot(bands, 3)
    print(f"near-one-hot prediction: dice loss "
          f"{lab.dice_loss(perfect, bands).item():.4f}")
    imbalance = lab.imbalance_report()
    print(f"imbalance (95% background): CE {imbalance['ce']:.4f}, "
          f"dice bg/fg {imbalance['dice_bg']:.4f}/"
          f"{imbalance['dice_fg']:.4f}, mean dice loss "
          f"{imbalance['mean_dice_loss']:.4f}")

    # Focal: the gamma=0 reduction and the gamma dial.
    ce_twin = F.cross_entropy(logits, bands)
    focal_g0 = DiceFocalLossLab(gamma=0.0).focal_loss(logits, bands)
    # The SAME vector focal_loss builds from alpha: class 0 gets
    # alpha, the other classes share 1 - alpha (use case 2.6) — the
    # gamma=0 identity is only exact against this convention.
    alpha = 0.2
    alpha_vec = torch.tensor(
        [alpha, (1.0 - alpha) / 2, (1.0 - alpha) / 2]
    )
    ce_weighted = F.cross_entropy(logits, bands, weight=alpha_vec)
    focal_g0_w = DiceFocalLossLab(gamma=0.0, alpha=alpha).focal_loss(
        logits, bands
    )
    print(f"gamma=0: focal {focal_g0.item():.6f} vs CE "
          f"{ce_twin.item():.6f} (allclose "
          f"{torch.allclose(focal_g0, ce_twin)})")
    print(f"gamma=0 + alpha: focal {focal_g0_w.item():.6f} vs weighted "
          f"CE {ce_weighted.item():.6f} (allclose "
          f"{torch.allclose(focal_g0_w, ce_weighted)})")
    rows = lab.focal_gamma_table()
    for row in rows:
        print(f"[gamma {row['gamma']:>4}] easy {row['easy']:.4e} hard "
              f"{row['hard']:.4f} ratio {row['ratio']:,.0f}:1")

    # Combined loss + gradients.
    combined = lab.combined_loss(logits, bands)
    parts = (lab.dice_loss(logits, bands) + lab.focal_loss(logits, bands))
    print(f"combined {combined.item():.6f} == dice + focal "
          f"{parts.item():.6f} (exact: {torch.equal(combined, parts)})")
    grads = lab.gradient_report(logits, bands)
    for name, rep in grads.items():
        print(f"[grads {name:>8}] finite {rep['finite']}, nonzero "
              f"{rep['nonzero']}, max |grad| {rep['max_abs']:.4f}")

    # The imbalanced training demo, plus the CE twin.
    run_dice = lab.train_toy(kind="dice", epochs=100)
    run_ce = lab.train_toy(kind="ce", epochs=100)
    for run in (run_dice, run_ce):
        print(f"[{run['kind']:>4}] loss {run['first_loss']:.4f} -> "
              f"{run['final_loss']:.4f}, train IoU {run['train_iou']:.4f},"
              f" fresh IoU {run['fresh_iou']:.4f}")
    print("(the CE twin's numbers are the observed contrast on this "
          "build — printed, never asserted)")
    # The honest footnote from Section 3: give the SAME twin 50% more
    # budget and it does escape the all-background basin — the point
    # is that Dice reaches 0.83 within the budget where CE sits at 0.
    run_ce_long = lab.train_toy(kind="ce", epochs=150)
    print(f"[ce/150] loss {run_ce_long['first_loss']:.4f} -> "
          f"{run_ce_long['final_loss']:.4f}, fresh IoU "
          f"{run_ce_long['fresh_iou']:.4f} (escapes only with the "
          "extra budget — observed, never asserted)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DiceFocalLossLabEdgeCases()
    print(f"[missing value     ] {edges.scenario_missing_value()}")
    print(f"[empty input       ] {edges.scenario_empty_input()}")
    print(f"[wrong type        ] {edges.scenario_wrong_type()}")
    print(f"[extreme value     ] {edges.scenario_extreme_value()}")
    print(f"[naive log(0)      ] {edges.scenario_naive_log_zero()}")
    print(f"[alpha out of range] {edges.scenario_alpha_out_of_range()}")
    print(f"[all-bg prediction ] {edges.scenario_all_background_prediction()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DiceFocalLossLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = DiceFocalLossLabVisualizer().plot(
        {"dice": run_dice, "ce": run_ce}, imbalance
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- the identity, asserted on crafted and soft tensors -----------
    assert identity["allclose"] and identity["max_dev"] < 1e-6
    crafted_p = torch.zeros(1, 1, 10, 10)
    crafted_p[:, :, 2:6, 2:6] = 1.0
    crafted_t = torch.zeros(1, 1, 10, 10)
    crafted_t[:, :, 4:8, 4:8] = 1.0
    inter = (crafted_p * crafted_t).sum().item()
    card_sum = crafted_p.sum().item() + crafted_t.sum().item()
    union = card_sum - inter
    dice = 2 * inter / card_sum
    iou = inter / union
    assert abs(dice - 2 * iou / (1 + iou)) < 1e-12
    # --- dice magnitudes: perfect vs all-background --------------------
    assert lab.dice_loss(perfect, bands).item() < 0.01
    assert 0.0 < lab.dice_loss(perfect, bands).item()
    assert imbalance["ce"] < 0.5, imbalance["ce"]
    assert imbalance["dice_fg"] < 0.05, imbalance["dice_fg"]
    assert imbalance["dice_bg"] > 0.9, imbalance["dice_bg"]
    assert imbalance["mean_dice_loss"] > 0.45, imbalance
    assert 0.04 < imbalance["fg_fraction"] < 0.06  # about 95% background
    # --- focal: gamma=0 == weighted CE; the gamma dial -----------------
    assert torch.allclose(focal_g0, ce_twin, atol=1e-6)
    assert torch.allclose(focal_g0_w, ce_weighted, atol=1e-6)
    ratios = [row["ratio"] for row in rows]
    assert all(b > a for a, b in zip(ratios, ratios[1:])), ratios
    assert ratios[0] < 1e3 and ratios[-1] > 1e6, ratios
    easy_row = [r for r in rows if r["gamma"] == 0.0][0]
    g5_row = [r for r in rows if r["gamma"] == 5.0][0]
    assert g5_row["easy"] < easy_row["easy"]  # easy down-weighted harder
    lab10 = DiceFocalLossLab(gamma=10.0)
    easy_pair = torch.tensor([[5.0, 0.0]])
    y0 = torch.tensor([0])
    ce_e = F.cross_entropy(easy_pair, y0, reduction="none")
    focal_10 = ((1 - torch.exp(-ce_e)) ** 10.0 * ce_e).item()
    assert 0.0 < focal_10 < 1e-6, focal_10
    # --- combined loss bookkeeping + gradients -------------------------
    assert torch.equal(combined, parts)
    for rep in grads.values():
        assert rep["finite"] and rep["nonzero"]
    assert walked["identity"]["allclose"]
    assert walked["combined"] > 0.0
    # --- training: dice converges with margin, CE twin printed ----------
    assert run_dice["first_loss"] > 0.4, run_dice["first_loss"]
    assert run_dice["final_loss"] < 0.1, run_dice["final_loss"]
    assert run_dice["train_iou"] >= 0.75, run_dice["train_iou"]
    assert run_dice["fresh_iou"] >= 0.70, run_dice["fresh_iou"]
    assert 0.0 <= run_ce["fresh_iou"] <= 1.0  # observed contrast only
    # --- the empty-mask convention --------------------------------------
    empty = torch.zeros(1, 1, 4, 4)
    raw_empty = lab.dice_scores(empty, empty, smooth=0.0)
    smooth_empty = lab.dice_scores(empty, empty, smooth=1.0)
    assert bool(torch.isnan(raw_empty))  # 0/0 without the smooth term
    assert smooth_empty.item() == 1.0    # perfect agreement with it
    assert lab.dice_scores(empty, empty, smooth=1.0).item() == 1.0
    fg_mask = torch.zeros(1, 1, 4, 4)
    fg_mask[:, :, 1:3, 1:3] = 1.0
    assert lab.dice_scores(empty, fg_mask, smooth=0.0).item() == 0.0
    assert lab.dice_scores(empty, fg_mask, smooth=1.0).item() < 0.25
    # --- edge scenarios returned their documented lines -----------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("module guard") and "NaN" in empty_line
    wrong = edges.scenario_wrong_type()
    assert wrong.startswith("module guard") \
        and "LongTensor" in wrong
    assert "gamma=10" in edges.scenario_extreme_value()
    naive = edges.scenario_naive_log_zero()
    assert "loss=inf" in naive and "grads NaN=True" in naive
    alpha_line = edges.scenario_alpha_out_of_range()
    assert alpha_line.startswith("module guard") \
        and "NEGATIVE" in alpha_line
    bg_line = edges.scenario_all_background_prediction()
    assert "exactly 0" in bg_line and "Dice disagrees" in bg_line
    # --- guards fire before any tensor is touched ----------------------
    for kwargs, pattern in (
        ({"smooth": 0.0}, "smooth must be > 0"),
        ({"smooth": float("nan")}, "must be finite"),
        ({"gamma": -1.0}, "gamma must be >= 0"),
        ({"alpha": 1.5}, "alpha must be in"),
        ({"alpha": -0.1}, "alpha must be in"),
        ({"dice_weight": -1.0}, "dice_weight must be >= 0"),
    ):
        try:
            DiceFocalLossLab(**kwargs)  # type: ignore[arg-type]
            raise AssertionError(f"{kwargs} was accepted")
        except ValueError as exc:
            assert pattern in str(exc), (kwargs, exc)
    # --- reproducibility: same seed, same trained numbers --------------
    twin = lab.train_toy(kind="dice", epochs=100)
    assert twin["loss_history"] == run_dice["loss_history"]
    assert twin["fresh_iou"] == run_dice["fresh_iou"]
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 112 verified")


if __name__ == "__main__":
    main()
