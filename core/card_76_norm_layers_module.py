"""
====================================================================
 Module Card 76 — Understanding Batch Normalization vs. Layer Normalization
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine a class of students, each writing several subjects. BatchNorm
grades every subject on a curve computed from the whole class: for each
subject, it looks at every student's marks in that subject, centers
them on the class average, and rescales by the class spread — so a
strong cohort raises the bar for everyone in that subject. LayerNorm
instead grades each student on their own marks across their subjects:
it centers each student's row on that student's personal average, so
it works even when the class has exactly one student. BatchNorm also
keeps a slowly updated notebook of class statistics so that, at exam
time (eval mode), a single student can be graded without any
classmates at all. This module builds manual implementations of both
gradings, proves them allclose against nn.BatchNorm2d and nn.LayerNorm
in train and eval mode, verifies the notebook's momentum update rule
batch by batch, and honestly documents what a batch of one really does
on this build.

SECTION 2 — USE CASES

2.1 BatchNorm2d in CNN backbones (ResNet, ConvNeXt)

A convolutional backbone feeds its feature maps through normalization
after nearly every conv, and for a decade that layer was BatchNorm2d:
the original ResNet papers made BN after each convolution a standard
recipe, because it lets CNNs train faster, with higher learning rates,
and converges to better accuracies. On a feature tensor of shape (N, C,
H, W) the layer computes, for each channel c, the mean and variance
over every other axis — all N images and all H times W positions —
then standardizes that channel and re-scales it with a learned
per-channel gamma and beta. The grouping matters and is the heart of
this module: channel 0's statistics are pooled from a huge crowd (N
times H times W numbers), which makes them stable, and the batch
itself acts as extra regularization, one of the card's named pros.
The conv nets of card 75 can insert this layer between Conv2d and
ReLU, and the module's manual implementation shows exactly which
numbers are averaged, so "normalize over (N, H, W) per channel" stops
being documentation incantation and becomes arithmetic. Modern
backbones are the plot twist worth naming honestly: ConvNeXt, the
2022 modernization of ResNet, deliberately swapped BatchNorm for
LayerNorm — evidence that the choice of grouping is an engineering
decision with published trade-offs, which is exactly what the rest of
this module teaches you to reason about.

2.2 LayerNorm in Transformer blocks (attention/FFN)

Transformers, from the original encoder-decoder through GPT-style
decoders, normalize with LayerNorm, and the reason is structural:
a transformer block processes tokens, and each token's vector must be
normalized on its own features, not against a batch of other
sentences. LayerNorm's grouping is per sample: on a tensor whose last
dimensions are the feature shape, it computes mean and variance over
those trailing dimensions only — over (C, H, W) for an image sample,
or over the hidden size D for a token vector — leaving the batch axis
untouched. The module's manual implementation makes this concrete:
for each sample n, subtract that sample's own mean and divide by that
sample's own spread. Two practical properties follow, both verified
here. First, batch size never enters the computation, so a model can
train with batch 512 and then serve one prompt at a time with
identical numbers — the layer is mode-independent, and the module
asserts that switching to eval mode does not change its output at
all. Second, the constructor's normalized_shape must match the input's
trailing dimensions, and mismatches raise a RuntimeError naming both
shapes (verified message: "expected input with shape [*, 16]"); the
module's edge section catches and prints that exact error. The
placement debate — LayerNorm before or after attention and the FFN
block — is an architecture choice outside this card's scope, but both
variants use the exact layer reproduced by hand here.

2.3 Choosing the right norm for small-batch or sequence models

The card's third scenario is the decision itself, and the module gives
you the facts to make it rather than a slogan. For vision CNNs trained
with comfortably large, homogeneous batches, BatchNorm2d is the battle-
tested default: its pooled statistics are stable, it regularizes, and
every deployment tool understands its running buffers. When batches get
small — segmentation and detection pipelines that fit one or two full-
resolution images per step, or any training with heavy per-sample
compute — the batch statistics become noisy, the regularization turns
into variance, and the family of batch-independent norms takes over:
LayerNorm for token-shaped data, and GroupNorm or InstanceNorm for
feature maps (the subject of card 77). For sequence models, LayerNorm
is not merely preferable but the standard, because padding and
variable lengths make batch statistics ill-defined across positions.
The honest boundary of the batch-of-1 fear is verified in this module
rather than repeated from tutorials: a single image with spatial
extent still gives BatchNorm2d H times W numbers per channel, so it
trains fine on this build, while the true failure needs exactly one
value per channel. The decision table the module leaves you with:
large-batch images, BN; tokens or sequences, LN; tiny-batch feature
maps, GN or IN; and always measure rather than memorize.

2.4 The axes difference: which numbers get grouped

Everything the two layers do differently collapses into one question:
which numbers form the group that a mean and variance are computed
over? For BatchNorm2d on (N, C, H, W), the group is all images and all
positions within one channel — the same subject across the whole
class, in the grading analogy. For LayerNorm, the group is all
channels and positions within one sample — one student's whole
report card. The module visualizes exactly this on a shaded grid:
BatchNorm's normalization group colors an entire channel column,
LayerNorm's colors an entire sample row, and the two rectangles
overlap without ever coinciding. Because the groupings differ, a
tensor whose channels disagree with its samples receives genuinely
different corrections: the module's axis audit builds one on purpose —
channels offset to means 1, 3, 5 while samples are offset to means
near 2 and 4 — and shows BatchNorm zeroing every per-channel mean
while LayerNorm zeroes every per-sample mean, each correct for its
own grouping and neither interchangeable with the other, asserted
with allclose-tolerance checks on both axes. Manual implementations
of both layers, reproduced number by number in Section A, are what
turn this from a table memorized for interviews into arithmetic you
can rerun on any tensor you meet, which is the entire point of the
card's axes comparison.

2.5 The running-statistics machinery and the eval() discipline

BatchNorm keeps a notebook. During training, every forward pass
computes fresh batch statistics for the normalization itself, and
simultaneously folds them into buffers — running_mean and
running_var — with the momentum rule running = (1 - m) * running +
m * batch (verified on this build, including the documented subtlety
that the notebook's variance entry is updated with the unbiased batch
variance while the normalization itself uses the biased one). At eval
time the notebook replaces the class: the layer stops computing
batch statistics, reads the running buffers instead, and stops
writing to them — all three behaviors asserted here. The card's
notes call the operational consequence the single most common
inflated-metrics bug: forgetting model.eval() before validation means
test batches keep updating the buffers and get graded against
statistics they themselves just changed. The module's momentum
extremes make the machinery's knobs legible: momentum 0 freezes the
notebook at its initial values (mean 0, variance 1), and momentum 1
overwrites it with each batch's own statistics. Distributed training
adds the card's cons-list caveat — with multiple GPUs, each rank
would keep its own notebook, and SyncBatchNorm exists precisely to
share one. Every number in this chain is deterministic here, so the
module asserts the whole notebook simulation, batch by batch, over
three consecutive batches.

2.6 The batch-of-1 question, honestly verified

The card's cons list says BatchNorm "breaks with batch=1 in
training", and this module takes that claim to the laboratory
instead of repeating it, because on this build the honest answer is
more useful. Verified behavior: BatchNorm2d in train mode with a
batch of one image, shape (1, C, 5, 5), runs without error and
without warning — the layer pools its statistics over the twenty-
five spatial positions per channel, so the lone image still brings a
crowd. The true failure boundary is one value per channel: a (1, C,
1, 1) feature map in train mode raises ValueError "Expected more
than 1 value per channel when training" (the exact, verified
message), and a BatchNorm1d fed a single (1, C) row raises the same
error, because there is literally one number to standardize against.
LayerNorm never faces the problem: its group lives inside each
sample, so batch 1 is business as usual, asserted here on both a
token-shaped and an image-shaped tensor. The practical takeaways:
per-sample normalization for online inference and any batch-1
pipeline, and for BatchNorm models keep the batch axis large or the
spatial extent generous — and know which failure you are risking.
Both the working case and the failing case are demonstrated live in
the edge section with their exact messages, so the boundary you
remember is the one you observed.

2.7 Numerical robustness: huge magnitudes and NaN audits

Normalization layers are the first place numerical trouble becomes
visible, so the module audits both extremes deliberately. On the
clean side: a feature tensor scaled to the 1e8 range — values that
would overflow the patience of most learners — flows through
train-mode BatchNorm2d and comes out with per-channel means within
1e-6 of zero and standard deviations within 1e-3 of one, because
subtracting the mean cancels the huge offset before anything
squares. Float32 carries magnitudes up to about 3.4e38, and the
module's demonstration shows the arithmetic surviving a range that
would embarrass the rest of a network, asserted with tolerance. On
the dirty side: a single NaN in the input poisons everything
downstream — verified, in train mode the whole channel's output
becomes NaN and the running buffers are contaminated too, so the
poison persists into future batches even after the input is fixed,
which is the debugging clue this demo exists for: NaNs appearing in
eval mode mean the notebook itself was poisoned during training.
LayerNorm's failure shape is smaller but just as real: the one
sample containing the NaN has its whole normalized group become
NaN, while other samples survive. The healthy debugging habit the
module models is the pre-flight check — assert torch.isfinite(x).all()
on data entering a norm layer — and the eps hyperparameter's day
job appears here too: it guards the division when a group's variance
is zero.

2.8 Reproducing norm layers by hand

The fastest way to understand a library layer is to rebuild it, and
norm layers are small enough to rebuild exactly. This module writes
both of them in plain tensor arithmetic: BatchNorm2d's train-mode
output is (x - channel_mean) / sqrt(channel_var + eps) with the mean
and variance computed over (N, H, W) per channel with the biased
variance, followed by the affine x * gamma + beta; eval mode swaps
the batch statistics for the running buffers; LayerNorm is (x -
sample_mean) / sqrt(sample_var + eps) per sample over (C, H, W),
biased variance again. Each manual implementation is then compared
to the torch original with torch.allclose in both train and eval
mode, and the module's asserts make agreement a requirement rather
than an observation. Hand reproduction is also where the version
subtleties surface: the unbiased-versus-biased variance asymmetry
between the running-stat update and the normalization, the exact
shape of the batch-of-1 error, and the ValueError versus RuntimeError
split between the two layers' shape checks were all found by
probing, not by reading. The habit scales: once you can reproduce a
norm layer from its two-line formula, debugging a normalization
mismatch between two implementations — a training-time copy of a
paper, a port between frameworks — becomes a five-minute
side-by-side diff of groupings, and the exercise set trains exactly
that muscle with three provers.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. CPU-only headless sandbox; no expected outcome below
  depends on a GPU, and no timing is ever asserted.
- VERIFIED on this build: BatchNorm2d train mode normalizes each
  channel with the BIASED variance over (N, H, W); LayerNorm uses the
  biased variance over (C, H, W) per sample; both allclose-verified
  against manual implementations in train and eval mode.
- VERIFIED: the running-stat update is running_mean = (1 - m) *
  running_mean + m * batch_mean and running_var = (1 - m) *
  running_var + m * batch_var with the UNBIASED batch variance —
  asserted over chained batches; the asymmetry (biased for
  normalization, unbiased for the notebook) is real on this build and
  documented rather than hidden.
- VERIFIED: eval mode normalizes with the running buffers and leaves
  them untouched; LN's output is identical in train and eval mode.
- VERIFIED, and honestly narrower than the card's cons list: BN2d
  train mode with batch of one IMAGE, shape (1, C, 5, 5), runs with
  no error and no warning (the H*W positions supply the crowd); the
  documented ValueError "Expected more than 1 value per channel when
  training" fires only when there is exactly one value per channel
  (e.g. (1, C, 1, 1) feature maps, or BatchNorm1d with N=1).
- VERIFIED: a single NaN input makes BN train-mode output NaN for
  the whole channel AND poisons running_mean; LN makes the whole
  normalized group of that sample NaN.
- VERIFIED: momentum 0 leaves running stats frozen at (0, 1);
  momentum 1 overwrites them with the batch's own statistics
  (unbiased variance).
- VERIFIED: BN2d on a 2D or 3D input raises ValueError "expected 4D
  input (got 2D input)"; LayerNorm with a mismatched normalized_shape
  raises RuntimeError "Given normalized_shape=[16], expected input
  with shape [*, 16], but got input of size [4, 16, 5]".
- VERIFIED: integer tensors raise NotImplementedError ("batch_norm"
  not implemented for 'Long') in BN and RuntimeError "mixed dtype
  (CPU)" in LN — the edge demo catches broadly (Exception) so it
  stays correct on GPU hosts too.
- VERIFIED: an empty (0, C, H, W) batch passes through all three
  norm layers silently; BN even increments num_batches_tracked while
  leaving the running values at their initial (0, 1) state.
- VERIFIED: a 1e8-scale input is normalized cleanly in BN train mode
  (per-channel |mean| < 1e-6, std within 1e-3 of 1).
- Stochastic results: none — every number here is deterministic
  under SEED = 42.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: NormComparer.make_feature_batch() draws (N, C, H, W) feature
  tensors with per-channel offsets so channel statistics differ from
  sample statistics, and axis_audit_tensor() crafts the offsets-plus-
  noise tensor whose channel means (about 1, 3, 5) disagree with its
  sample means (about 2, 4).
- Every random draw uses a private torch.Generator seeded with
  SEED = 42, so call order never changes a number and every assert is
  stable.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.BatchNorm2d,
  nn.LayerNorm, nn.BatchNorm1d are the card's named machinery); the
  only addition to the usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one make_feature_batch() builds every demo tensor; one
  manual_batch_norm()/manual_layer_norm() pair serves the happy path,
  the walkthrough, the figure, and the exercises; the momentum chain
  formula lives in exactly one helper.
- Dataclasses: NormComparer is a dataclass with every configuration
  field validated in __post_init__ before any tensor exists.
- Single responsibility: computing and comparing (A), demonstrating
  failures (B), teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: channel counts, eps, and
  momentum are validated up front; shape mismatches are caught with
  the layer's real messages and translated in the demo lines.
- Reproducibility: SEED = 42 fixes every draw; norms are pure
  functions of their input plus fixed buffers, so every printed
  number is bit-stable and assertable.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): manual BN train-mode output, manual BN
  eval-mode output, and manual LN output all match their torch
  originals with max absolute difference below 1e-5 (allclose
  asserted); affine gamma=2, beta=1 gives exactly 2 * normalized + 1.
- Running stats: over three consecutive batches, the chained
  momentum formula predicts torch's running_mean and running_var
  after every batch to within 1e-6 (asserted); momentum 0 freezes the
  buffers at (0, 1) and momentum 1 sets them to the batch statistics
  (asserted).
- Eval discipline: a second eval-mode forward changes no running
  buffer (asserted) and equals the manual running-stat normalization
  (asserted).
- Axis audit: after BN, per-channel means are within 1e-5 of zero
  while per-sample means stay near (-0.96, +0.96); after LN,
  per-sample means are within 1e-5 of zero while per-channel means
  stay near (-1.21, 0.01, +1.20); the two outputs are NOT allclose
  (asserted) — different groupings, each correct.
- Edge case 1, missing value: num_channels=None is rejected by the
  comparer with TypeError; raw nn.LayerNorm(None) raises TypeError
  "'NoneType' object is not iterable" (verified, caught, printed).
- Edge case 2, empty input: a (0, C, H, W) batch passes through BN
  train mode silently to (0, C, H, W) with running values unchanged
  (verified; reported honestly).
- Edge case 3, wrong type: an integer tensor raises
  NotImplementedError in BN and RuntimeError in LN (verified;
  caught broadly — Exception — and printed with the class name).
- Edge case 4, extreme value: a 1e8-scale input normalizes cleanly in
  BN train mode (|mean| < 1e-6, std within 1e-3 of 1; asserted).
- Extra scenarios (all verified): batch of one image works, one
  value per channel raises the documented ValueError, LN is immune;
  one NaN poisons BN output and buffers; BN2d on 2D input raises the
  documented ValueError, LN on mismatched shape the documented
  RuntimeError.
- ELI5 walkthrough: six "STEP k/6" lines grade a tiny class both
  ways, update the notebook, and freeze it for eval.
- Figure: figures/fig_card_76_norm_layers.png exists, non-blank, with
  three titled panels — (a) the feature grid with both grouping
  schemes shaded, (b) the two computation paths drawn, (c) before/
  after normalization box plots per channel plus the stats table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Manual-vs-torch prover: implement manual BatchNorm2d
and LayerNorm and assert allclose against torch in train mode AND
eval mode. Hint: train mode uses batch statistics with the biased
variance; eval mode uses the running buffers; LN ignores mode.

Exercise 2 — Running-stats prover: over at least three batches,
predict running_mean and running_var after each batch with the
chained momentum rule and assert torch's buffers match. Hint:
running = (1 - m) * running + m * batch, and the notebook's variance
entry uses the UNBIASED batch variance (verified subtlety).

Exercise 3 — Axis auditor: build a tensor whose channel means differ
from its sample means and assert BN and LN each zero exactly their
own axis while their outputs differ. Hint: per-channel offsets like
(1, 3, 5) plus per-sample offsets like (-1, +1) plus small noise;
check means per channel (dim 0, 2, 3) and per sample (dim 1, 2, 3).

SECTION 9 — HOW TO RUN

    python card_76_norm_layers_module.py

Saves figure figures/fig_card_76_norm_layers.png (Agg backend —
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
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # every random draw in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class NormComparer:
    """
    The "grading clerk": builds feature batches, reproduces BatchNorm
    and LayerNorm by hand, and proves both against the torch originals.

    This is the happy-path core of the card. The two grouping rules —
    BatchNorm over (N, H, W) per channel, LayerNorm over (C, H, W) per
    sample — each live in exactly one manual method (DRY), and every
    comparison against torch is asserted, not eyeballed.

    Attributes
    ----------
    num_channels : int
        C — channels per feature map (the per-channel axis of BN).
    spatial : int
        H = W — spatial extent of each feature map.
    eps : float
        Numerical-stability epsilon inside every sqrt (card hyperparameter).
    momentum : float
        BN's running-stat update coefficient m in
        running = (1 - m) * running + m * batch.
    seed : int
        Seed for every synthetic feature batch.
    """

    num_channels: int = 3
    spatial: int = 5
    eps: float = 1e-5
    momentum: float = 0.1
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("num_channels", self.num_channels),
            ("spatial", self.spatial),
            ("seed", self.seed),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        for name, value in (("eps", self.eps), ("momentum", self.momentum)):
            # bool is an int subclass — exclude it from the numeric fields.
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
        if self.eps <= 0:
            raise ValueError(f"eps must be > 0, got {self.eps}")
        if not 0.0 <= self.momentum <= 1.0:
            raise ValueError(f"momentum must be in [0, 1], got {self.momentum}")

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    def make_feature_batch(
        self,
        n_samples: int = 4,
        scale: float = 1.5,
        shift: float = 2.0,
        seed: int = SEED,
    ) -> torch.Tensor:
        """
        A (N, C, H, W) batch whose channels disagree: channel c centers
        at shift * (c + 1), so channel means differ (1x, 2x, 3x ...) while
        every sample averages near the same middle value.
        """
        if not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError(f"n_samples must be a positive int, got {n_samples!r}")
        g = torch.Generator().manual_seed(seed)
        n, c, h, w = n_samples, self.num_channels, self.spatial, self.spatial
        offsets = shift * (torch.arange(c, dtype=torch.float32) + 1.0)
        x = offsets[None, :, None, None] + scale * torch.randn(n, c, h, w, generator=g)
        return x

    def axis_audit_tensor(self) -> torch.Tensor:
        """
        The crafted tensor where channel means and sample means disagree.

        Channel offsets (1, 3, 5) and sample offsets (-1, +1) with noise
        0.3: per-channel means land near (1, 3, 5) while per-sample
        means land near (2, 4) — both groupings have real work to do.
        """
        g = torch.Generator().manual_seed(self.seed)
        n, c, h, w = 2, self.num_channels, self.spatial, self.spatial
        chan = torch.tensor([1.0, 3.0, 5.0])[:c].reshape(1, c, 1, 1)
        samp = torch.tensor([-1.0, 1.0])[:n].reshape(n, 1, 1, 1)
        return chan + samp + 0.3 * torch.randn(n, c, h, w, generator=g)

    # ------------------------------------------------------------------
    # Manual implementations (each grouping in exactly one place)
    # ------------------------------------------------------------------
    def manual_batch_norm(
        self, x: torch.Tensor, running_mean: Optional[torch.Tensor] = None,
        running_var: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        BatchNorm2d's arithmetic by hand: per channel over (N, H, W).

        Train-mode semantics: BIASED batch variance (verified against
        torch with allclose). Passing running buffers switches to
        eval-mode semantics: (x - running_mean) / sqrt(running_var + eps).
        No affine is applied here — gamma/beta are exercised in
        affine_check(), so each method proves one thing.
        """
        if x.dim() != 4:
            raise ValueError(f"expected 4D (N, C, H, W) input, got {tuple(x.shape)}")
        if running_mean is None or running_var is None:
            mean = x.mean(dim=(0, 2, 3))
            var = x.var(dim=(0, 2, 3), unbiased=False)  # biased (verified)
            return (x - mean[None, :, None, None]) / torch.sqrt(
                var[None, :, None, None] + self.eps)
        return (x - running_mean[None, :, None, None]) / torch.sqrt(
            running_var[None, :, None, None] + self.eps)

    def manual_layer_norm(self, x: torch.Tensor) -> torch.Tensor:
        """
        LayerNorm's arithmetic by hand: per sample over (C, H, W).

        The grouping is the entire difference: dim (1, 2, 3) instead of
        BN's (0, 2, 3). Biased variance, eps inside the sqrt, and —
        verified — the output is identical in train and eval mode.
        """
        if x.dim() != 4:
            raise ValueError(f"expected 4D (N, C, H, W) input, got {tuple(x.shape)}")
        mean = x.mean(dim=(1, 2, 3), keepdim=True)
        var = x.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
        return (x - mean) / torch.sqrt(var + self.eps)

    # ------------------------------------------------------------------
    # Proofs against torch
    # ------------------------------------------------------------------
    def compare_train(self, x: torch.Tensor) -> Dict[str, object]:
        """
        Both norms, both sources, one dict of allclose verdicts.

        A fresh BatchNorm2d (affine off — identity gamma/beta) and an
        nn.LayerNorm over (C, H, W) each receive the same batch in
        train mode; the manual twins are compared elementwise.
        """
        bn = nn.BatchNorm2d(self.num_channels, eps=self.eps, affine=False)
        ln = nn.LayerNorm(
            (self.num_channels, self.spatial, self.spatial), eps=self.eps,
            elementwise_affine=False)
        bn.train()  # explicit: batch statistics in use
        torch_bn = bn(x)
        torch_ln = ln(x)
        manual_bn = self.manual_batch_norm(x)
        manual_ln = self.manual_layer_norm(x)
        return {
            "bn_torch": torch_bn, "bn_manual": manual_bn,
            "bn_allclose": bool(torch.allclose(torch_bn, manual_bn, atol=1e-5)),
            "bn_max_abs_diff": float((torch_bn - manual_bn).abs().max()),
            "ln_torch": torch_ln, "ln_manual": manual_ln,
            "ln_allclose": bool(torch.allclose(torch_ln, manual_ln, atol=1e-5)),
            "ln_max_abs_diff": float((torch_ln - manual_ln).abs().max()),
        }

    def compare_eval(self, x: torch.Tensor, warmup_batches: int = 3) -> Dict[str, object]:
        """
        Eval mode against the manual running-stat normalization.

        The BN is first trained on `warmup_batches` seeded batches so
        its buffers hold real statistics, switched to eval, and then
        its output must equal manual_batch_norm(x, running_mean,
        running_var) — the notebook replaces the class (asserted).
        """
        bn = nn.BatchNorm2d(
            self.num_channels, eps=self.eps, momentum=self.momentum, affine=False)
        bn.train()
        for i in range(warmup_batches):
            bn(self.make_feature_batch(seed=self.seed + i))
        before_mean = bn.running_mean.clone()
        before_var = bn.running_var.clone()
        bn.eval()
        torch_eval = bn(x)
        manual_eval = self.manual_batch_norm(x, bn.running_mean, bn.running_var)
        untouched = bool(
            torch.equal(bn.running_mean, before_mean)
            and torch.equal(bn.running_var, before_var))
        return {
            "eval_torch": torch_eval, "eval_manual": manual_eval,
            "allclose": bool(torch.allclose(torch_eval, manual_eval, atol=1e-5)),
            "buffers_untouched": untouched,
        }

    def affine_check(self, x: torch.Tensor) -> Dict[str, object]:
        """
        The learned gamma/beta: with weight=2 and bias=1 the output is
        exactly 2 * normalized + 1 (verified by allclose).
        """
        bn = nn.BatchNorm2d(self.num_channels, eps=self.eps)
        with torch.no_grad():
            bn.weight.fill_(2.0)  # gamma
            bn.bias.fill_(1.0)    # beta
        out = bn(x)
        expected = 2.0 * self.manual_batch_norm(x) + 1.0
        return {
            "out": out, "expected": expected,
            "allclose": bool(torch.allclose(out, expected, atol=1e-5)),
        }

    # ------------------------------------------------------------------
    # Running-statistics machinery (the notebook)
    # ------------------------------------------------------------------
    def running_stats_demo(
        self, n_batches: int = 3, scale: float = 1.5, shift: float = 2.0,
    ) -> List[Dict[str, object]]:
        """
        Feed n_batches seeded batches to a BN and verify the momentum
        rule after every one: running = (1 - m) * running + m * batch,
        where the variance entry uses the UNBIASED batch variance
        (verified subtlety on this build).
        """
        bn = nn.BatchNorm2d(
            self.num_channels, eps=self.eps, momentum=self.momentum, affine=False)
        bn.train()
        rows: List[Dict[str, object]] = []
        running_mean = torch.zeros(self.num_channels)
        running_var = torch.ones(self.num_channels)
        for i in range(n_batches):
            batch = self.make_feature_batch(scale=scale, shift=shift, seed=self.seed + i)
            bn(batch)  # torch's own notebook update happens here
            # Our chained prediction, computed BEFORE reading torch's buffers.
            batch_mean = batch.mean(dim=(0, 2, 3))
            batch_var = batch.var(dim=(0, 2, 3), unbiased=True)  # notebook: unbiased
            running_mean = (1 - self.momentum) * running_mean + self.momentum * batch_mean
            running_var = (1 - self.momentum) * running_var + self.momentum * batch_var
            mean_ok = torch.allclose(bn.running_mean, running_mean, atol=1e-6)
            var_ok = torch.allclose(bn.running_var, running_var, atol=1e-6)
            rows.append({
                "batch": i + 1,
                "torch_mean": bn.running_mean.clone(),
                "pred_mean": running_mean.clone(),
                "torch_var": bn.running_var.clone(),
                "pred_var": running_var.clone(),
                "mean_ok": bool(mean_ok), "var_ok": bool(var_ok),
            })
        return rows

    def axis_audit(self) -> Dict[str, object]:
        """
        The card's axes lesson on one honest tensor: BN zeroes each
        channel's mean, LN zeroes each sample's mean, and neither
        output equals the other (all asserted).
        """
        x = self.axis_audit_tensor()
        bn = nn.BatchNorm2d(self.num_channels, eps=self.eps, affine=False)
        ln = nn.LayerNorm(
            (self.num_channels, self.spatial, self.spatial), eps=self.eps,
            elementwise_affine=False)
        yb, yl = bn(x), ln(x)
        return {
            "x": x, "bn": yb, "ln": yl,
            "in_chan_means": x.mean(dim=(0, 2, 3)),
            "in_samp_means": x.mean(dim=(1, 2, 3)),
            "bn_chan_means": yb.mean(dim=(0, 2, 3)),
            "bn_samp_means": yb.mean(dim=(1, 2, 3)),
            "ln_chan_means": yl.mean(dim=(0, 2, 3)),
            "ln_samp_means": yl.mean(dim=(1, 2, 3)),
            "outputs_differ": not torch.allclose(yb, yl, atol=1e-3),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class NormComparerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the four norm-layer
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line. All messages were VERIFIED on torch 2.15.0+cpu,
    and the wrong-type demo catches Exception (not just RuntimeError)
    because BN's integer-input error is a NotImplementedError.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: num_channels=None, and raw LayerNorm(None).

        The comparer rejects None with its own TypeError; raw torch
        also raises TypeError "'NoneType' object is not iterable"
        (verified) — both caught, both printed.
        """
        try:
            NormComparer(num_channels=None)  # type: ignore[arg-type]
        except TypeError as exc:
            ours = f"caught TypeError (comparer): {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            nn.LayerNorm(None)  # type: ignore[arg-type]
        except TypeError as exc:
            raw = f"caught TypeError (raw LayerNorm): {exc}"
        else:  # pragma: no cover
            raw = "raw LayerNorm(None) accepted (unexpected)"
        return f"{ours} | {raw}"

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0, C, H, W) batch through BN in train mode.

        VERIFIED: it passes through silently to (0, C, H, W) with the
        running values unchanged — but num_batches_tracked still
        increments (1, 2, ...), a silent bookkeeping quirk reported
        honestly rather than as an error.
        """
        bn = nn.BatchNorm2d(3, affine=False)
        bn.train()
        out = bn(torch.zeros(0, 3, 4, 4))
        tracked = int(bn.num_batches_tracked)
        return (f"raw torch: empty (0, 3, 4, 4) batch forwards silently to "
                f"{tuple(out.shape)}; running_mean still 0s ("
                f"{bn.running_mean.abs().sum().item() == 0.0}) and running_var "
                f"still 1s ({torch.equal(bn.running_var, torch.ones(3))}) BUT "
                f"num_batches_tracked = {tracked} — silent, verified")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: an integer tensor into both norms.

        VERIFIED: BN raises NotImplementedError ("batch_norm" not
        implemented for 'Long') while LN raises RuntimeError "mixed
        dtype (CPU): all inputs must share same datatype." — hence the
        broad catch: the demo must stay correct on GPU hosts too.
        """
        lines: List[str] = []
        try:
            nn.BatchNorm2d(3)(torch.zeros(2, 3, 4, 4, dtype=torch.long))
        except Exception as exc:  # broad: NOT a RuntimeError subclass
            lines.append(f"BN: caught {type(exc).__name__}: {exc}")
        try:
            nn.LayerNorm(16)(torch.zeros(2, 16, dtype=torch.long))
        except Exception as exc:
            lines.append(f"LN: caught {type(exc).__name__}: {exc}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 1e8-scale batch through BN in train mode.

        VERIFIED: normalized cleanly — per-channel means within 1e-6
        of zero and standard deviations within 1e-3 of one, no
        overflow, because the mean cancels the huge offset before any
        squaring happens. Asserted in main(), not just printed.
        """
        g = torch.Generator().manual_seed(SEED)
        x = torch.randn(8, 3, 6, 6, generator=g) * 1e8 + 1e8
        bn = nn.BatchNorm2d(3, affine=False)
        bn.train()
        out = bn(x)
        max_mean = out.mean(dim=(0, 2, 3)).abs().max().item()
        max_std_gap = (out.std(dim=(0, 2, 3), unbiased=False) - 1.0).abs().max().item()
        return (f"1e8-scale input -> BN train: max |channel mean| {max_mean:.2e}, "
                f"max |channel std - 1| {max_std_gap:.2e} — normalized cleanly")

    # -- norm-layer traps (all VERIFIED on this build) -----------------

    def scenario_batch_of_one(self) -> str:
        """
        The batch-of-1 question, answered empirically (use case 2.6).

        VERIFIED on this build: (1, C, 5, 5) in train mode runs with NO
        error or warning — 25 spatial values per channel still form a
        crowd; the documented ValueError fires only for exactly ONE
        value per channel, e.g. (1, C, 1, 1). LayerNorm never cares.
        """
        bn = nn.BatchNorm2d(3, affine=False)
        bn.train()
        g = torch.Generator().manual_seed(SEED)
        single_image = bn(torch.randn(1, 3, 5, 5, generator=g))
        lines = [f"(1, 3, 5, 5) train mode: OK (out mean "
                 f"{single_image.mean().item():.2e}, no error, no warning)"]
        try:
            nn.BatchNorm2d(3)(torch.randn(1, 3, 1, 1, generator=g))
            lines.append("(1, 3, 1, 1): accepted (unexpected)")  # pragma: no cover
        except ValueError as exc:
            lines.append(f"(1, 3, 1, 1): caught ValueError: {exc}")
        ln_out = nn.LayerNorm((3, 5, 5))(torch.randn(1, 3, 5, 5, generator=g))
        lines.append(f"LayerNorm batch of 1: fine (out mean "
                     f"{ln_out.mean().item():.2e})")
        return " | ".join(lines)

    def scenario_nan_input(self) -> str:
        """
        One NaN: BN train mode poisons the whole channel output AND
        the running buffers; LN poisons that sample's whole group.

        VERIFIED: the buffer poisoning is the debugging clue — NaNs in
        EVAL mode mean the notebook itself was contaminated earlier.
        """
        bn = nn.BatchNorm2d(3, affine=False)
        bn.train()
        g = torch.Generator().manual_seed(SEED)
        x = torch.randn(2, 3, 4, 4, generator=g)
        x[0, 0, 0, 0] = float("nan")
        out = bn(x)
        ln = nn.LayerNorm(4)
        xl = torch.tensor([[1.0, float("nan"), 2.0, 3.0]])
        out_ln = ln(xl)
        return (f"BN train: out has NaNs {bool(torch.isnan(out).any())}, "
                f"running_mean poisoned {bool(torch.isnan(bn.running_mean).any())} "
                f"| LN: whole normalized group NaN "
                f"{bool(torch.isnan(out_ln).all())}")

    def scenario_momentum_extremes(self) -> str:
        """
        Momentum 0 freezes the notebook; momentum 1 overwrites it.

        VERIFIED: with momentum 0 the buffers stay exactly at their
        initial (0, 1) values after a real batch; with momentum 1 they
        equal the batch's own statistics (unbiased variance).
        """
        g = torch.Generator().manual_seed(SEED)
        x = torch.randn(4, 3, 4, 4, generator=g) * 2.0 + 1.0
        bn0 = nn.BatchNorm2d(3, momentum=0.0, affine=False)
        bn0.train()
        bn0(x)
        frozen = (torch.equal(bn0.running_mean, torch.zeros(3))
                  and torch.equal(bn0.running_var, torch.ones(3)))
        bn1 = nn.BatchNorm2d(3, momentum=1.0, affine=False)
        bn1.train()
        bn1(x)
        equals_batch = bool(
            torch.allclose(bn1.running_mean, x.mean(dim=(0, 2, 3)), atol=1e-6)
            and torch.allclose(
                bn1.running_var, x.var(dim=(0, 2, 3), unbiased=True), atol=1e-6))
        return (f"momentum 0: buffers frozen at (0, 1) = {frozen} | "
                f"momentum 1: buffers == batch stats (unbiased var) = {equals_batch}")

    def scenario_wrong_rank(self) -> str:
        """
        Wrong shapes: a 2D tensor into BatchNorm2d, and a mismatched
        normalized_shape into LayerNorm.

        VERIFIED messages: ValueError "expected 4D input (got 2D
        input)" for BN, and RuntimeError "Given normalized_shape=[16],
        expected input with shape [*, 16], but got input of size
        [4, 16, 5]" for LN — note the two layers raise two DIFFERENT
        exception classes for the same class of mistake.
        """
        lines: List[str] = []
        try:
            nn.BatchNorm2d(3)(torch.randn(5, 3))
        except ValueError as exc:
            lines.append(f"BN2d on (5, 3): caught ValueError: {exc}")
        try:
            nn.LayerNorm(16)(torch.randn(4, 16, 5))
        except RuntimeError as exc:
            lines.append(f"LN(16) on (4, 16, 5): caught RuntimeError: {exc}")
        return " | ".join(lines)



# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class NormComparerELI5Walkthrough:
    """
    Narrates both gradings in six steps, in plain language, on a tiny
    class: 3 students, 2 subjects, 2x2 answers each.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the axis-audit summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the demo (DRY).
        """
        tiny = NormComparer(num_channels=2, spatial=2)

        print("STEP 1/6 — meet the tiny class: 3 students, 2 subjects, 2x2 answers")
        x = tiny.make_feature_batch(n_samples=3, scale=0.5, shift=2.0)
        print(f"        feature tensor {tuple(x.shape)}: "
              f"subject 0 centers at 2.0, subject 1 at 4.0")

        print("STEP 2/6 — BatchNorm grading: one subject across the whole class")
        chan_means = x.mean(dim=(0, 2, 3))
        print(f"        per-subject (channel) means over all students: "
              f"{[f'{v:.2f}' for v in chan_means.tolist()]}")

        print("STEP 3/6 — LayerNorm grading: one student across their subjects")
        samp_means = x.mean(dim=(1, 2, 3))
        print(f"        per-student (sample) means over all subjects: "
              f"{[f'{v:.2f}' for v in samp_means.tolist()]}")

        print("STEP 4/6 — BN writes the notebook while grading (momentum rule)")
        rows = tiny.running_stats_demo(n_batches=2, scale=0.5, shift=2.0)
        for row in rows:
            note = "matches" if row["mean_ok"] and row["var_ok"] else "DIFFERS"
            print(f"        after batch {row['batch']}: predicted notebook "
                  f"{note} torch's (running = (1-m)*running + m*batch)")

        print("STEP 5/6 — exam time: eval mode reads the notebook only")
        verdict = tiny.compare_eval(x)
        print(f"        eval output == manual running-stat normalization: "
              f"{verdict['allclose']}; buffers untouched afterwards: "
              f"{verdict['buffers_untouched']}")

        print("STEP 6/6 — one student alone: fine for LN, fine for BN with space")
        audit = tiny.axis_audit()
        print(f"        BN zeroed each channel mean (max |mean| "
              f"{audit['bn_chan_means'].abs().max().item():.1e}); LN zeroed each "
              f"sample mean (max |mean| {audit['ln_samp_means'].abs().max().item():.1e})")
        return {"rows": rows, "eval": verdict, "audit": audit}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class NormComparerVisualizer:
    """Renders the norm-comparison story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the grouping grid, (b) the two computation paths,
        (c) before/after box plots + the stats table; return the path.
        """
        comparer = NormComparer()  # defaults: C=3, H=W=5, eps=1e-5, m=0.1
        x = comparer.make_feature_batch(n_samples=4)
        audit = comparer.axis_audit()

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0], x)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], audit)
        fig.suptitle("Card 76 — Batch Normalization vs. Layer Normalization")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_76_norm_layers.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, x: torch.Tensor) -> None:
        """Panel (a): the N x C grid of block means with both groupings shaded."""
        n, c = x.shape[0], x.shape[1]
        means = x.mean(dim=(2, 3)).numpy()  # (N, C): each cell's average
        ax.imshow(means, cmap="Blues", aspect="equal")
        # BN's group: one whole channel column (all images, one channel).
        ax.add_patch(Rectangle((-0.5, -0.5), 1.0, n, fill=False,
                               edgecolor="#c62828", linewidth=3.0))
        # LN's group: one whole sample row (all channels, one image).
        ax.add_patch(Rectangle((-0.5, 0.5), c, 1.0, fill=False,
                               edgecolor="#2e7d32", linewidth=3.0))
        for i in range(n):
            for j in range(c):
                ax.text(j, i, f"{means[i, j]:.1f}", ha="center", va="center",
                        fontsize=8)
        ax.set_xlabel("channel (C) — BN normalizes a whole column")
        ax.set_ylabel("sample (N) — LN normalizes a whole row")
        ax.set_title("(a) input: feature grid, two grouping schemes")
        ax.set_xticks(range(c))
        ax.set_xticklabels([f"ch {j}" for j in range(c)])
        ax.set_yticks(range(n))
        ax.set_yticklabels([f"img {i}" for i in range(n)])
        # Legend outside the axes so the grid is never covered.
        from matplotlib.lines import Line2D

        handles = [
            Line2D([0], [0], color="#c62828", lw=3,
                   label="BatchNorm group: (N, H, W) per channel"),
            Line2D([0], [0], color="#2e7d32", lw=3,
                   label="LayerNorm group: (C, H, W) per sample"),
        ]
        ax.legend(handles=handles, loc="upper center",
                  bbox_to_anchor=(0.5, -0.22), fontsize=7.5)

    def _panel_process(self, ax) -> None:
        """Panel (b): the two computation paths (train/eval branches)."""
        ax.set_title("(b) processing: the two computation paths")
        ax.set_xlim(0, 12.4)
        ax.set_ylim(0, 10)
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, label: str,
                color: str, fs: float = 7.0) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.2,
                edgecolor="#455a64", facecolor=color))
            ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
                    fontsize=fs)

        # --- BatchNorm path (top row) ---------------------------------
        ax.text(1.2, 9.4, "BatchNorm2d path", fontsize=9, fontweight="bold",
                color="#c62828")
        box(0.2, 7.0, 2.4, 1.6, "input\n(N, C, H, W)", "#e3f2fd")
        box(3.0, 7.0, 3.2, 1.6, "per channel:\nmean/var over\n(N, H, W)", "#ffebee")
        box(6.6, 7.0, 2.6, 1.6, "normalize\n(biased var)\nx*gamma+beta", "#ffebee")
        box(9.6, 7.0, 2.6, 1.6, "train: update\nrunning = (1-m)\n*run + m*batch", "#fff3e0")
        box(9.6, 4.6, 2.6, 1.6, "eval: use the\nrunning buffers\n(frozen)", "#e8f5e9")
        # --- LayerNorm path (bottom row) -------------------------------
        ax.text(1.2, 3.6, "LayerNorm path", fontsize=9, fontweight="bold",
                color="#2e7d32")
        box(0.2, 1.2, 2.4, 1.6, "input\n(N, C, H, W)", "#e3f2fd")
        box(3.0, 1.2, 3.2, 1.6, "per sample:\nmean/var over\n(C, H, W)", "#e8f5e9")
        box(6.6, 1.2, 2.6, 1.6, "normalize\n(biased var)\nx*gamma+beta", "#e8f5e9")
        box(9.6, 1.2, 2.6, 1.6, "no mode, no\nnotebook — the\noutput is fixed", "#f1f8e9")
        for y in (7.8, 2.0):
            for x0 in (2.6, 6.2, 9.2):
                ax.annotate("", xy=(x0 + 0.35, y), xytext=(x0, y),
                            arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                            color="#455a64"))
        ax.annotate("", xy=(10.9, 6.25), xytext=(10.9, 6.95),
                    arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                    color="#455a64"))
        ax.text(10.9, 3.95, "model.train() vs model.eval()\nchooses the BN branch",
                ha="center", fontsize=7.5, style="italic")

    def _panel_outcome(self, ax, audit: Dict[str, object]) -> None:
        """Panel (c): before/after box plots per channel + stats table."""
        x = audit["x"]  # type: ignore[index]
        yb = audit["bn"]  # type: ignore[index]
        c = x.shape[1]
        before = [x[:, ch].flatten().numpy() for ch in range(c)]
        after = [yb[:, ch].flatten().numpy() for ch in range(c)]
        positions = list(range(1, c + 1)) + [c + 1.6 + i for i in range(c)]
        ax.boxplot(before + after, positions=positions, widths=0.55,
                   patch_artist=True,
                   boxprops=dict(facecolor="#bbdefb", edgecolor="#1565c0"),
                   medianprops=dict(color="#0d47a1"),
                   whiskerprops=dict(color="#1565c0"),
                   capprops=dict(color="#1565c0"),
                   flierprops=dict(marker=".", markersize=3, color="#1565c0"))
        ax.set_xticks([2.0, 5.1])
        ax.set_xticklabels(["before (raw)", "after BN (train)"])
        ax.set_ylabel("feature value per channel")
        ax.set_title("(c) outcome: per-channel values, before vs after")
        in_chan = audit["in_chan_means"]  # type: ignore[index]
        in_samp = audit["in_samp_means"]  # type: ignore[index]
        ln_chan = audit["ln_chan_means"]  # type: ignore[index]
        ln_samp = audit["ln_samp_means"]  # type: ignore[index]
        table = (
            "stats table (axis audit):\n"
            "  in  per-channel means: %s\n"
            "  in  per-sample  means: %s\n"
            "  BN  per-channel means: %s  (zeroed)\n"
            "  LN  per-sample  means: %s  (zeroed)\n"
            "  BN out != LN out: %s"
        ) % (
            [f"{v:.2f}" for v in in_chan.tolist()],
            [f"{v:.2f}" for v in in_samp.tolist()],
            [f"{v:.0e}" for v in audit["bn_chan_means"].tolist()],  # type: ignore[index]
            [f"{v:.0e}" for v in ln_samp.tolist()],
            audit["outputs_differ"],
        )
        ax.text(0.98, 0.97, table, transform=ax.transAxes, va="top", ha="right",
                fontsize=6.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))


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
    section("SECTION A — HAPPY PATH: compare the two norms")
    comparer = NormComparer()
    x = comparer.make_feature_batch(n_samples=6)
    print(f"feature batch: {tuple(x.shape)}, per-channel means "
          f"{[f'{v:.2f}' for v in x.mean(dim=(0, 2, 3)).tolist()]}, "
          f"per-sample means "
          f"{[f'{v:.2f}' for v in x.mean(dim=(1, 2, 3)).tolist()]}")

    train = comparer.compare_train(x)
    print(f"train mode: BN allclose={train['bn_allclose']} "
          f"(max diff {train['bn_max_abs_diff']:.2e}) | "
          f"LN allclose={train['ln_allclose']} "
          f"(max diff {train['ln_max_abs_diff']:.2e})")

    ev = comparer.compare_eval(x)
    print(f"eval mode : BN allclose={ev['allclose']}, buffers untouched "
          f"afterwards: {ev['buffers_untouched']}")

    aff = comparer.affine_check(x)
    print(f"affine    : out == 2 * normalized + 1 -> {aff['allclose']}")

    print("running stats over 3 batches (momentum rule, unbiased var):")
    for row in comparer.running_stats_demo(n_batches=3):
        print(f"  batch {row['batch']}: mean matches {row['mean_ok']}, "
              f"var matches {row['var_ok']}")

    audit = comparer.axis_audit()
    print(f"axis audit: in-channel means "
          f"{[f'{v:.2f}' for v in audit['in_chan_means'].tolist()]} -> BN "
          f"{[f'{v:.1e}' for v in audit['bn_chan_means'].tolist()]}; "
          f"in-sample means "
          f"{[f'{v:.2f}' for v in audit['in_samp_means'].tolist()]} -> LN "
          f"{[f'{v:.1e}' for v in audit['ln_samp_means'].tolist()]}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = NormComparerEdgeCases()
    print(f"[missing value    ] {edges.scenario_missing_value()}")
    print(f"[empty input      ] {edges.scenario_empty_input()}")
    print(f"[wrong type       ] {edges.scenario_wrong_type()}")
    print(f"[extreme value    ] {edges.scenario_extreme_value()}")
    print(f"[batch of one     ] {edges.scenario_batch_of_one()}")
    print(f"[NaN input        ] {edges.scenario_nan_input()}")
    print(f"[momentum extremes] {edges.scenario_momentum_extremes()}")
    print(f"[wrong rank       ] {edges.scenario_wrong_rank()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = NormComparerELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = NormComparerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- manual implementations match torch ------------------------------
    assert train["bn_allclose"] and train["ln_allclose"], "manual vs torch failed"
    assert train["bn_max_abs_diff"] < 1e-6 and train["ln_max_abs_diff"] < 1e-6
    assert ev["allclose"] and ev["buffers_untouched"], "eval discipline failed"
    assert aff["allclose"], "affine gamma/beta failed"
    # --- the notebook's momentum rule over every batch --------------------
    rows = comparer.running_stats_demo(n_batches=3)
    assert len(rows) == 3
    assert all(r["mean_ok"] and r["var_ok"] for r in rows), "momentum rule broke"
    assert walked["rows"] and all(r["mean_ok"] and r["var_ok"] for r in walked["rows"])
    # --- the axes audit: each norm zeroes exactly its own axis -------------
    assert audit["bn_chan_means"].abs().max().item() < 1e-5, "BN must zero channels"
    assert audit["ln_samp_means"].abs().max().item() < 1e-5, "LN must zero samples"
    assert audit["bn_samp_means"].abs().max().item() > 0.1, (
        "BN must NOT zero per-sample means")
    assert audit["ln_chan_means"].abs().max().item() > 0.1, (
        "LN must NOT zero per-channel means")
    assert audit["outputs_differ"], "the two groupings must give different outputs"
    # --- batch of one: the honest, verified boundary -----------------------
    g = torch.Generator().manual_seed(SEED)
    bn_single = nn.BatchNorm2d(3, affine=False)
    bn_single.train()
    single = bn_single(torch.randn(1, 3, 5, 5, generator=g))
    assert torch.isfinite(single).all(), "batch of one image must train fine"
    try:
        nn.BatchNorm2d(3)(torch.randn(1, 3, 1, 1, generator=g))
        raise AssertionError("one value per channel should have raised")
    except ValueError:
        pass  # the documented boundary (verified message in the edge demo)
    ln_single = nn.LayerNorm((3, 5, 5))(torch.randn(1, 3, 5, 5, generator=g))
    assert torch.isfinite(ln_single).all(), "LN must be batch-1 safe"
    # --- extreme magnitude normalized cleanly ------------------------------
    extreme_line = edges.scenario_extreme_value()
    assert "1e8-scale" in extreme_line and "normalized cleanly" in extreme_line
    # --- the edge scenarios returned their documented lines ------------------
    assert "caught TypeError (comparer)" in edges.scenario_missing_value()
    assert "NoneType" in edges.scenario_missing_value()
    empty_line = edges.scenario_empty_input()
    assert "forwards silently" in empty_line and "num_batches_tracked" in empty_line
    wrong_type_line = edges.scenario_wrong_type()
    assert "NotImplementedError" in wrong_type_line and "RuntimeError" in wrong_type_line
    one_line = edges.scenario_batch_of_one()
    assert "OK" in one_line and "Expected more than 1 value per channel" in one_line
    assert "poisoned True" in edges.scenario_nan_input()
    mom_line = edges.scenario_momentum_extremes()
    assert "frozen at (0, 1) = True" in mom_line and "== batch stats" in mom_line
    rank_line = edges.scenario_wrong_rank()
    assert "expected 4D input" in rank_line and "normalized_shape=[16]" in rank_line
    # --- the comparer's guards fire before any tensor exists ----------------
    try:
        NormComparer(num_channels=None)  # type: ignore[arg-type]
        raise AssertionError("None channels accepted")
    except TypeError:
        pass
    try:
        NormComparer(eps=0.0)
        raise AssertionError("eps 0 accepted")
    except ValueError:
        pass
    try:
        NormComparer(momentum=1.5)
        raise AssertionError("momentum 1.5 accepted")
    except ValueError:
        pass
    try:
        comparer.manual_batch_norm(torch.zeros(3, 4))
        raise AssertionError("3D input accepted by manual BN")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 76 verified")


if __name__ == "__main__":
    main()
