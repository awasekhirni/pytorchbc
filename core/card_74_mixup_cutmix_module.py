"""
====================================================================
 Module Card 74 — Data augmentation pipelines (MixUp and CutMix)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

MixUp is a double exposure: print two photos on the same sheet of
paper, with a mixing weight lambda deciding how much of each shows
through, and tell the model the sheet is, say, seventy percent cat
and thirty percent dog. CutMix is a collage instead: cut a rectangle
out of photo B, paste it onto photo A, and tell the model the label
is split by exactly the area of the pasted patch. Both tricks invent
new training samples out of pairs the dataset never contained, so
the model sees blurry blends and frankenstein composites and learns
smoother, humbler decision boundaries. The lab below builds both by
hand from one formula each, checks them against the built-in
torchvision implementations, and shows the labels they produce are
exactly the arithmetic you can do on a napkin.

SECTION 2 — USE CASES

2.1 Image classification regularization on small datasets

A small image dataset is a small school: the model meets the same few
students so often that it starts memorizing their faces instead of learning
what a student is. MixUp and CutMix fix that by inventing new classmates
from pairs of existing ones, multiplying the effective variety of the data.
Each training step draws a mixing weight lambda from a Beta distribution,
pairs every image with a partner, and produces a sample no epoch has ever
shown before, so the memorization strategy stops paying off. The
regularization is strong enough that the technical card lists a typical
gain of one to two percent validation accuracy for free, which on a small
benchmark is often the difference between a demo and a result. The module
demonstrates the mechanics at classroom scale: a batch of four tiny
synthetic images, a seeded lambda draw, a seeded partner permutation, and
the exact blended images and soft labels printed and asserted. The labels
deserve special attention for beginners: they stop being a single class
index and become a vector of weights that sums to one, which is precisely
the soft-target format the loss of card fifty-eight already understands, so
the training loop needs no new loss function at all. The honest caveat is
printed too: visually implausible blends can hurt very small datasets, so
the mixing strength must stay modest, which the survey exercise makes
concrete by showing how the alpha parameter concentrates or spreads the
mixing weight.

2.2 Training robust backbones that transfer well

A backbone trained only on clean single-class photographs learns
features that shatter the moment a deployment image contains two
things at once, an occlusion, or an unusual blend of lighting. MixUp
and CutMix are vaccinations against exactly that shattering: during
training the network is continuously asked about combinations and
compositions, so it is forced to keep class evidence distributed
across the image instead of betting everything on one distinctive
patch. The card lists this as a headline benefit — backbones trained
with these augmentations transfer measurably better to downstream
tasks — and the mechanism is visible in the two formulas. MixUp
blends every pixel of both images, so no single region is fully
trustworthy and features must stay global. CutMix is even more
targeted: it pastes a whole rectangle of one class onto another,
which teaches the model to recognize objects from a part, exactly
the skill occlusion and partial views demand in production. The
module demonstrates the geometry directly: the pasted patch is
verified pixel-for-pixel against the partner image, and the label
weight is verified to equal the patch area fraction to the last
digit, so the learner sees that CutMix is area accounting, not
approximation. The cross-reference to card forty-seven helps here:
a padded rectangle is exactly the tensor operation that cuts and
places the patch. Transfer learning then inherits the benefit for
free, because the augmentation happens at training time only and
the deployed model sees ordinary images.

2.3 Reducing overconfidence and improving calibration

An ordinary classifier that has only ever seen one-class labels learns to
answer with near-total confidence, and that overconfidence is exposed: it
declares ninety-nine percent cat for a photo that is plainly half cat, half
dog. Soft-label training is the cure. MixUp teaches the model to output
probabilities proportional to the mixing weights — seventy percent cat,
thirty percent dog — because that is literally the target it is fitted to
every step. The card's benchmark list names calibration, measured by
expected calibration error, as the metric this moves, and the reason is
arithmetic rather than magic: the target distribution is smoother, so the
fitted logits are smoother, and confidence tracks correctness. The module
demonstrates the loss side of that story with the linearity identity of
cross-entropy: the loss on a soft target lambda times one class plus one
minus lambda times another equals lambda times the first hard loss plus one
minus lambda times the second, verified to within rounding. That identity
explains why no special loss is needed — plain cross-entropy on soft
targets is already the weighted average of the two hard losses — and it
explains why the card warns against stacking label smoothing on top, which
would flatten the very targets you carefully built. For beginners the
practical takeaway is one printed line: the model is only as honest as the
labels it was fitted to, and soft labels are how you teach honesty.

2.4 Batch-level augmentation inside the training loop

Where per-image transforms from card seventy-three operate inside the data
loader, MixUp and CutMix operate on whole batches, and the placement rule
is precise: apply them after the per-sample transforms and before the
forward pass. The module's walkthrough narrates that sequence — build the
batch, draw one lambda from the Beta distribution, pair the samples, blend,
then hand the mixture to the model — because the ordering is not cosmetic.
Augmentation first would mean the random crop or flip of card seventy-three
runs again on already mixed images, and the model would never be asked
about the compositions it was told about; last would mean blending after
the forward pass, which is too late to change anything. Batch-level also
explains a subtlety verified on this build: the built-in torchvision
implementations draw one lambda per batch, not one per image, so every
image in a batch shares the same mixing strength, and the pairing is done
by a fixed consecutive-sample roll rather than a fresh permutation — the
library assumes your shuffle already randomized the neighbors, which the
documentation of this build states is an implementation detail, not a
guaranteed convention. The manual implementation here pairs with a seeded
torch.randperm instead, which keeps the demo deterministic and teaches the
paper's original formulation. The distinction matters in practice: if the
data loader shuffles every epoch, both pairing schemes see random pairs; if
it does not, the fixed roll pairs identical neighbors forever and silently
weakens the augmentation.

2.5 Training with soft labels under CrossEntropyLoss

The whole point is lost if the loss refuses the mixed label, so the label
format is where beginners get stuck. This module builds the soft target
explicitly: take the one-hot encoding of card forty-six, multiply the first
sample's row by lambda, the partner's row by one minus lambda, and add. The
resulting vector sums to one, which is exactly the format the cross-entropy
of card fifty-eight accepts for soft targets on this build — no special
loss class, no custom reduction. The module proves the compatibility three
ways. First it computes the loss on a soft target and asserts it is finite.
Second it verifies the linearity identity: the soft loss equals lambda
times the first hard loss plus one minus lambda times the second, which is
why the gradient of a mixed sample is the lambda-weighted average of the
two hard gradients — the mechanical reason MixUp trains smoothly between
two classes. Third it shows the two extremes: at lambda equal to one the
target is the pure original label, at lambda equal to zero it is the pure
partner label, and the loss in between interpolates continuously. The
card's note about label smoothing appears as a warning in the walkthrough
output: smoothing flattens soft targets toward uniform, which fights the
exact proportions mixing created, so enable one or the other, never both
blindly. Everything asserted here is deterministic under the fixed seed, so
the printed loss numbers are checkable rather than anecdotal.

2.6 Improving robustness to occluded and corrupted inputs

Production images arrive occluded, and partially visible, and a network
that never trained on partial evidence fails in ways benchmarks discover
after deployment. CutMix is targeted training for that failure mode: by
pasting a rectangle over a fraction of every training image, it
manufactures occlusion, and the model must classify from whatever remains
visible. The card's benchmark list names robustness to corrupted and
occluded inputs as the third metric these augmentations move, and the
related-algorithms note about Cutout and Random Erasing shows the family
resemblance: those methods hide pixels without introducing a second class,
while CutMix keeps every pixel informative and splits the label by area,
which is why it teaches recognition-under-occlusion rather than mere
tolerance of blank regions. The module makes the mechanism auditable rather
than folklore: after pasting, it locates the patch by comparing the output
against the untouched original, verifies the pasted pixels equal the
partner's pixels exactly inside the box and the original's pixels exactly
outside it, and confirms the partner's label weight equals the patch area
fraction computed from the box coordinates. That triple check is the
exercise a practitioner should internalize, because every CutMix bug in the
wild is one of those three identities quietly broken — wrong region, wrong
source, or a label weight that drifted from the area. Corrupted-input
robustness from MixUp is the smoother cousin: a linear blend is a mild,
structured corruption, and training against it thickens the decision
boundary in every direction at once.

2.7 Tuning alpha and the per-batch application probability

Two dials control how hard these augmentations push,: alpha, the
concentration of the Beta distribution, and the probability of applying the
transform to a batch at all. The module turns the first dial's folklore
into measured numbers. Lambda is drawn from Beta of alpha and alpha, which
is symmetric around one half; the survey measures five thousand draws for
each of three settings, all seeded. At alpha equal to 0.2 about forty-one
percent of draws land within one percent of either zero or one, so most
batches are almost pure original or almost pure partner — the aggressive
setting the card's hyperparameter notes suggest for strong regularization.
At alpha equal to 1.0 the distribution is uniform, every mixing weight
equally likely, the common default. At alpha equal to 5.0 the draws
concentrate tightly around 0.5 with a standard deviation near 0.15, meaning
gentle, balanced blends; push alpha higher and practically every batch
blends at half and half, which is a mild averaging effect with little
regularization pressure. The mean stays near one half in every setting —
measured 0.514, 0.496, and 0.501 — and those numbers are asserted within
tolerance, because they are seeded and identical on every run. The
application probability composes with torchvision's RandomChoice for
selecting between the two techniques, which exists on this build; the
honest guidance is to start with alpha around 0.2 to 1.0, validate, and let
the measurements, not the folklore, justify any change.

2.8 Choosing built-in v2 transforms over manual implementations

Torchvision ships native v2.MixUp and v2.CutMix on this build, and
a learner should know exactly what the built-ins buy, what they
assume, and where the manual version is clearer. The module uses
both and cross-checks them. The built-ins are batch transforms
constructed with num_classes and alpha, and they return the mixed
images together with soft labels in one call, handle one-hot or
index labels, and draw one lambda per batch from the same Beta
distribution used here. The module verifies the deep parity
assertion: reconstruct the mixing by hand from the lambda
extracted off the returned labels and the consecutive-sample roll
pairing this build uses internally, and the manual blend matches
the library output to within rounding — the strongest proof
possible that the paper's formula and the library agree. The
manual implementation earns its keep as documentation you can
read: it pairs with an explicit seeded permutation, names every
intermediate tensor, and makes the area accounting of CutMix
visible enough to assert on. The practical checklist closes the
use case: prefer the built-ins in production code for their
label-handling coverage, keep a manual prover in tests to guard
the arithmetic, remember the built-in pairing is consecutive-roll
so the data loader must shuffle, and never pass a non-positive
alpha — on this build the constructor accepts it and the call
fails with a distribution-constraint error the module catches
and prints.

SECTION 3 — ASSUMPTIONS

- Every version-dependent claim below was verified empirically on
  THIS build: torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy
  2.1.3, matplotlib 3.9.2, Python 3.12, CPU-only sandbox. The same
  code runs unchanged on CUDA hosts; no device is assumed.
- v2.MixUp and v2.CutMix EXIST on this build (signatures:
  (alpha=1.0, num_classes=None, labels_getter="default")) — the
  module uses them alongside the manual implementation.
- DISCREPANCY (build vs classic papers): the built-in pairing on
  this build is a fixed consecutive-sample roll (inpt.roll(1, 0)),
  documented in the installed source as an implementation detail
  with the expectation that the batch is shuffled externally —
  NOT the random permutation of the original papers. The manual
  implementation here pairs via seeded torch.randperm (verified
  deterministic) and states both facts.
- One lambda is drawn per BATCH by the built-ins (verified: the
  per-row original-class weights are all equal), from
  torch.distributions.Beta(alpha, alpha) at call time under the
  global RNG; torch.manual_seed makes it reproducible (verified).
  torch.beta does not exist on this build; Beta(...) does, and
  its .sample() takes no generator kwarg — hence global seeding.
- Verified label rules on this build: 1-D index labels must be
  int64 (float index labels raise RuntimeError from one_hot);
  2-D one-hot float labels are accepted directly; labels=None as
  the second positional raises ValueError; labels.ndim must be 1
  or 2.
- Verified edge behavior: an EMPTY batch passes through v2.MixUp
  without error, returning empty tensors (documented, not an
  error); a batch of one blends a sample with itself and returns
  a pure label; alpha <= 0 fails at call time with a Beta
  concentration ValueError (the constructor is lenient) — so the
  lambda = 0 and lambda = 1 extremes are demonstrated with the
  manual implementation, where they are exact by construction.
- CutMix on this build sets the partner-class label weight to the
  exact pasted-area fraction (verified to the last digit) and the
  patch pixels equal the partner's pixels exactly inside the box.
- CrossEntropyLoss accepts soft targets on this torch build
  (verified value), and the loss linearity identity holds within
  1e-7.
- Scale: batch-level mixing as defined by the card; the per-image
  transforms that run before it are card 73, the training loop is
  card 66, soft-target losses are card 58.

SECTION 4 — SOURCE DATASETS

- No external dataset is used (offline sandbox). All batches are
  synthetic and self-generated (CC0, no license restrictions):
  two distinct deterministic pattern images (a diagonal-gradient
  scene with a bright square, and a quadrant scene with a bright
  disc) built by make_source_images() in this file from pure
  tensor arithmetic, then replicated and stacked into batches.
- The fixed SEED = 42 governs every stochastic element — the Beta
  draws, the partner permutations, and the built-in transform
  calls (this build reads the global torch RNG) — so every printed
  lambda, patch, label vector and loss value is reproducible run
  for run.
- No dataset name, URL, or license is claimed beyond what this
  file itself generates.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch card; every formula is a
  torch op, and the soft-target cross-entropy behavior is a torch
  build property.
- torchvision >= 0.29 — supplies the built-in v2.MixUp and
  v2.CutMix cross-checked by the module.
- matplotlib >= 3.5 — the Section D figure (Agg backend,
  headless).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: alpha, num_classes and the seed exist once, as dataclass
  fields validated once; the Beta sampling, one-hot encoding and
  area accounting each live in exactly one method.
- Dataclasses: MixUpCutMixLab is a dataclass so it is trivially
  instantiable and inspectable; every exercise is a @dataclass
  with its own configuration.
- Single responsibility: Section A computes and proves, Section B
  fails on purpose, Section C teaches, Section D draws — never
  mixed.
- Fail fast with actionable messages: the constructor validates
  alpha positivity, num_classes and seed; mixup/cutmix validate
  image dtype and rank, lambda bounds, permutation validity and
  box geometry before touching a pixel.
- Reproducibility: SEED = 42 fixes every random draw through the
  global torch RNG (this build's v2 transforms and Distribution
  objects accept no generator kwarg); nothing wall-clock-dependent
  is measured or asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the manual mixup returns images equal
  to lambda * x + (1 - lambda) * x[perm] and labels equal to
  lambda * onehot(y) + (1 - lambda) * onehot(y[perm]), with rows
  summing to 1 and every lambda in [0, 1]. The manual cutmix
  returns images whose patch equals the partner's pixels exactly
  and whose partner-class label weight equals the patch area
  fraction exactly (within 1e-6). The built-in v2.MixUp output is
  reproduced by the manual formula from the extracted lambda and
  the roll(1) pairing (allclose, verified).
- Determinism: the same seed reproduces the same lambda, the same
  torch.randperm permutation and the same built-in outputs
  (asserted with torch.equal).
- Loss behavior: cross-entropy with soft targets is finite, and
  CE(z, lambda*y + (1-lambda)*y') equals lambda*CE(z, y) +
  (1-lambda)*CE(z, y') within 1e-6 (verified identity).
- Beta survey (Section A, seeded): for alpha in {0.2, 1.0, 5.0}
  over 5000 draws the mean lambda is within 0.03 of 0.5 (about
  0.514 / 0.496 / 0.501 on this build); the standard deviation
  shrinks monotonically (about 0.42 / 0.29 / 0.15); the fraction
  of draws within 0.01 of 0 or 1 is about 0.41 / 0.02 / 0.00 —
  small alpha concentrates lambda at the extremes, large alpha
  concentrates it near 0.5, documented honestly from the data.
- Edge cases (Section B): each scenario prints a line naming the
  verified behavior — missing labels -> ValueError; empty batch
  passes through and returns empty tensors (no error on this
  build); float index labels -> RuntimeError; alpha <= 0 ->
  ValueError at call time; lambda = 1 gives the pure original and
  lambda = 0 the pure partner (torch.equal, manual mixup).
- Walkthrough (Section C): seven "STEP k/7" lines narrate one
  batch through both recipes.
- Figure: figures/fig_card_74_mixup_cutmix.png exists and is
  non-blank, with panels (a) the two source images, (b) the
  mechanics, (c) the mixed images with their soft-label vectors.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies them.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — MixUp prover: prove the blended batch equals
lambda * x + (1 - lambda) * x[perm] pixel for pixel, that the soft
labels equal lambda * onehot(y) + (1 - lambda) * onehot(y[perm]]
with rows summing to 1, that lambda stays inside [0, 1], and that
lambda = 1 and lambda = 0 give the pure original and pure partner.
Hint: build one-hot rows with torch.eye(num_classes)[labels] and
compare with torch.equal; recover lambda from a label row via
row[labels[i]].

Exercise 2 — CutMix prover: prove the patch region equals the
partner's pixels exactly, the outside region equals the original
exactly, and the partner-class label weight equals the patch area
fraction (x2-x1)*(y2-y1)/(H*W) within 1e-6 for several boxes.
Hint: compare slices with torch.equal and build the label from
the area fraction, not from the drawn lambda.

Exercise 3 — Beta survey: for alpha in {0.2, 1.0, 5.0}, sample
5000 seeded lambdas each, assert every mean is within 0.03 of 0.5
and all samples lie in [0, 1], and document the spread honestly:
standard deviation shrinks and the near-extreme fraction collapses
as alpha grows. Hint: torch.distributions.Beta(alpha, alpha)
sampled after torch.manual_seed(SEED); measure the fraction of
draws below 0.01 or above 0.99.

SECTION 9 — HOW TO RUN

    python card_74_mixup_cutmix_module.py

Saves figure figures/fig_card_74_mixup_cutmix.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; every stochastic step is seeded with SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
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
from matplotlib.patches import FancyArrowPatch, Rectangle

import torch
import torch.nn.functional as F
import torchvision.transforms.v2 as v2

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every stochastic demo is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def make_source_images(size: int = 24) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build two distinct deterministic float source images in CHW layout.

    Image A: a diagonal gradient (a "sky") with a bright square.
    Image B: a quadrant pattern (a "flag") with a bright disc.
    Pure arithmetic, no RNG, so every run and every reader sees the
    identical pair — a double exposure of these two is easy to eyeball.

    Parameters
    ----------
    size : int
        Height and width of both images in pixels.

    Returns
    -------
    (torch.Tensor, torch.Tensor)
        Two float32 tensors of shape (3, size, size) with values in
        [0, 1].
    """
    axis = torch.linspace(0.0, 1.0, size)
    ramp = axis.unsqueeze(0) + axis.unsqueeze(1)  # diagonal ramp
    sky_r = ramp * 0.5
    sky_g = ramp * 0.3
    sky_b = (1.0 - ramp) * 0.9
    # A bright square on image A.
    lo, hi = size // 6, size // 2
    sky_r[lo:hi, lo:hi] = 1.0
    sky_g[lo:hi, lo:hi] = 0.85
    sky_b[lo:hi, lo:hi] = 0.1
    image_a = torch.stack([sky_r, sky_g, sky_b]).clamp(0.0, 1.0)

    half = size // 2
    flag_r = torch.zeros(size, size)
    flag_g = torch.zeros(size, size)
    flag_b = torch.zeros(size, size)
    # Four quadrants in distinct flat colors (a flag).
    flag_r[:half, :half] = 0.90
    flag_g[:half, half:] = 0.75
    flag_b[half:, :half] = 0.85
    flag_r[half:, half:] = 0.55
    flag_g[half:, half:] = 0.25
    flag_b[half:, half:] = 0.10
    # A bright cyan disc on image B.
    ys = torch.arange(size, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(size, dtype=torch.float32).unsqueeze(0)
    disc = ((ys - size * 0.35) ** 2 + (xs - size * 0.65) ** 2) <= (size / 5.0) ** 2
    flag_r = torch.where(disc, torch.zeros_like(flag_r), flag_r)
    flag_g = torch.where(disc, torch.full_like(flag_g, 0.85), flag_g)
    flag_b = torch.where(disc, torch.ones_like(flag_b), flag_b)
    image_b = torch.stack([flag_r, flag_g, flag_b]).clamp(0.0, 1.0)
    return image_a, image_b


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class MixUpCutMixLab:
    """
    The mixing workshop: one validated configuration, the two recipes
    (MixUp blend, CutMix patch) implemented by hand, and the provers
    that check both against the built-in torchvision transforms.

    Attributes
    ----------
    alpha : float
        Concentration of the symmetric Beta(alpha, alpha) distribution
        the mixing weight lambda is drawn from. Must be positive (the
        built-ins reject alpha <= 0 at call time on this build).
    num_classes : int
        Number of classes for one-hot soft labels.
    seed : int
        Seed for every stochastic element (this build's transforms and
        distributions read the global torch RNG — verified).
    """

    alpha: float = 0.4
    num_classes: int = 4
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with actionable messages."""
        if isinstance(self.alpha, bool) or not isinstance(self.alpha, (int, float)):
            raise TypeError(
                f"alpha must be a positive number, got {type(self.alpha).__name__}"
            )
        if not math.isfinite(float(self.alpha)) or self.alpha <= 0.0:
            raise ValueError(
                f"alpha must be a positive number (Beta concentration); "
                f"torchvision itself rejects alpha <= 0 at call time, got {self.alpha}"
            )
        if isinstance(self.num_classes, bool) or not isinstance(self.num_classes, int):
            raise TypeError(
                f"num_classes must be int, got {type(self.num_classes).__name__}"
            )
        if self.num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2 (mixing needs two classes), "
                f"got {self.num_classes}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Randomness: the lambda dial
    # ------------------------------------------------------------------
    def sample_lambda(self, n: int = 1) -> torch.Tensor:
        """
        Draw `n` mixing weights lambda ~ Beta(alpha, alpha), seeded.

        torch.beta does not exist on this build and Distribution
        objects take no generator kwarg, so determinism comes from
        seeding the global RNG first (verified reproducible).
        """
        torch.manual_seed(self.seed)
        dist = torch.distributions.Beta(
            torch.tensor(float(self.alpha)), torch.tensor(float(self.alpha))
        )
        return dist.sample((n,))

    def draw_perm(self, batch_size: int) -> torch.Tensor:
        """
        A seeded partner permutation (the classic-paper pairing).

        torch.randperm under this build's global RNG; the same seed
        always yields the same permutation (asserted in self-checks).
        Note: the BUILT-IN v2 transforms pair by a fixed consecutive
        roll instead — see reproduce_v2_mixup().
        """
        torch.manual_seed(self.seed)
        return torch.randperm(batch_size)

    # ------------------------------------------------------------------
    # The two recipes, by hand
    # ------------------------------------------------------------------
    def one_hot(self, labels: torch.Tensor) -> torch.Tensor:
        """
        One-hot label matrix (card 46): shape (N,) int64 -> (N, C) float.

        Float index labels are rejected with the same complaint the
        built-in raises on this build (one_hot needs LongTensor).
        """
        if not isinstance(labels, torch.Tensor):
            raise TypeError(
                f"labels must be a torch.Tensor, got {type(labels).__name__}"
            )
        if labels.ndim != 1 or labels.dtype != torch.int64:
            raise TypeError(
                "labels must be a 1-D int64 index tensor (F.one_hot rejects "
                f"other dtypes on this build), got shape {tuple(labels.shape)} "
                f"dtype {labels.dtype}"
            )
        if labels.numel() and (int(labels.min()) < 0 or int(labels.max()) >= self.num_classes):
            raise ValueError(
                f"labels must be in [0, {self.num_classes - 1}], "
                f"got [{int(labels.min())}, {int(labels.max())}]"
            )
        return F.one_hot(labels, num_classes=self.num_classes).float()

    def mixup(
        self, images: torch.Tensor, labels: torch.Tensor,
        lam: float, perm: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The MixUp recipe: x_tilde = lam * x + (1 - lam) * x[perm] and
        y_tilde = lam * onehot(y) + (1 - lam) * onehot(y[perm]).

        Parameters
        ----------
        images : torch.Tensor
            Float batch of shape (N, C, H, W) in [0, 1].
        labels : torch.Tensor
            1-D int64 class indices, shape (N,).
        lam : float
            Mixing weight in [0, 1] (the double-exposure ratio).
        perm : sequence of int
            Partner permutation of range(N).

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            Blended images (N, C, H, W) and soft labels (N, num_classes)
            whose rows sum to 1.
        """
        self._validate_batch(images, labels)
        if isinstance(lam, bool) or not isinstance(lam, (int, float)):
            raise TypeError(f"lam must be a number, got {type(lam).__name__}")
        if not 0.0 <= float(lam) <= 1.0:
            raise ValueError(f"lam must lie in [0, 1], got {lam}")
        perm_t = torch.as_tensor(perm, dtype=torch.long)
        if perm_t.ndim != 1 or perm_t.numel() != images.shape[0]:
            raise ValueError(
                f"perm must contain exactly one partner per sample "
                f"({images.shape[0]}), got {perm_t.numel()}"
            )
        if not torch.equal(perm_t.sort().values, torch.arange(images.shape[0])):
            raise ValueError(
                f"perm must be a permutation of 0..{images.shape[0] - 1}, "
                f"got {perm_t.tolist()}"
            )
        y = self.one_hot(labels)
        mixed_images = lam * images + (1.0 - lam) * images[perm_t]
        mixed_labels = lam * y + (1.0 - lam) * y[perm_t]
        return mixed_images, mixed_labels

    def cutmix(
        self, images: torch.Tensor, labels: torch.Tensor,
        box: Tuple[int, int, int, int], perm: Sequence[int],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The CutMix recipe: paste the patch box=(x1, y1, x2, y2) from
        each partner image into the same region of each image, and set
        the partner-class label weight to the patch area fraction.

        Returns
        -------
        (torch.Tensor, torch.Tensor)
            Patched images (N, C, H, W) and soft labels (N, num_classes)
            whose partner column equals (x2-x1)*(y2-y1)/(H*W) exactly.
        """
        self._validate_batch(images, labels)
        x1, y1, x2, y2 = self._validate_box(box, images.shape[-2], images.shape[-1])
        perm_t = torch.as_tensor(perm, dtype=torch.long)
        if perm_t.ndim != 1 or perm_t.numel() != images.shape[0]:
            raise ValueError("perm must contain exactly one partner per sample")
        if not torch.equal(perm_t.sort().values, torch.arange(images.shape[0])):
            raise ValueError(f"perm must be a permutation of 0..{images.shape[0] - 1}")
        patched = images.clone()
        # The paste itself: slicing + assignment (card 47 padding is the
        # same family of rectangle tensor ops).
        patched[..., y1:y2, x1:x2] = images[perm_t][..., y1:y2, x1:x2]
        area = (x2 - x1) * (y2 - y1) / (images.shape[-2] * images.shape[-1])
        y = self.one_hot(labels)
        mixed_labels = (1.0 - area) * y + area * y[perm_t]
        return patched, mixed_labels

    def random_box(self, lam: float, height: int, width: int) -> Tuple[int, int, int, int]:
        """
        The published box recipe: a uniform center, half-extents
        0.5 * sqrt(1 - lam) of each side, clamped to the image bounds
        (the same recipe the built-in uses on this build, seeded here).
        """
        if not 0.0 <= float(lam) <= 1.0:
            raise ValueError(f"lam must lie in [0, 1], got {lam}")
        torch.manual_seed(self.seed)
        cx = int(torch.randint(width, size=(1,)))
        cy = int(torch.randint(height, size=(1,)))
        half_w = int(0.5 * math.sqrt(1.0 - lam) * width)
        half_h = int(0.5 * math.sqrt(1.0 - lam) * height)
        x1, y1 = max(0, cx - half_w), max(0, cy - half_h)
        x2, y2 = min(width, cx + half_w), min(height, cy + half_h)
        return x1, y1, x2, y2

    # ------------------------------------------------------------------
    # Cross-checks against the built-in torchvision transforms
    # ------------------------------------------------------------------
    def v2_mixup(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the built-in v2.MixUp under this lab's seed."""
        torch.manual_seed(self.seed)
        mixer = v2.MixUp(num_classes=self.num_classes, alpha=self.alpha)
        return mixer(images, labels)

    def reproduce_v2_mixup(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> Dict[str, object]:
        """
        Prove the built-in output IS the paper formula on this build.

        Verified facts used here: the built-in shares ONE lambda across
        the batch (read it off any label row) and pairs samples with a
        consecutive roll (inpt.roll(1, 0)). The manual blend from that
        lambda and that roll matches the library output to rounding.
        """
        mixed_images, mixed_labels = self.v2_mixup(images, labels)
        lam = float(mixed_labels[0, labels[0]])
        y = self.one_hot(labels)
        manual_images = lam * images + (1.0 - lam) * images.roll(1, 0)
        manual_labels = lam * y + (1.0 - lam) * y.roll(1, 0)
        return {
            "lam": lam,
            "images_match": bool(torch.allclose(mixed_images, manual_images, atol=1e-6)),
            "labels_match": bool(torch.allclose(mixed_labels, manual_labels, atol=1e-6)),
            "shared_lam": bool(
                all(
                    torch.isclose(mixed_labels[i, labels[i]], mixed_labels[0, labels[0]])
                    for i in range(labels.shape[0])
                )
            ),
        }

    def v2_cutmix(
        self, images: torch.Tensor, labels: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run the built-in v2.CutMix under this lab's seed."""
        torch.manual_seed(self.seed)
        cutter = v2.CutMix(num_classes=self.num_classes, alpha=self.alpha)
        return cutter(images, labels)

    # ------------------------------------------------------------------
    # The loss side (card 58 cross-reference)
    # ------------------------------------------------------------------
    def soft_loss(self, logits: torch.Tensor, soft_targets: torch.Tensor) -> float:
        """Cross-entropy with soft targets (accepted on this build)."""
        return float(F.cross_entropy(logits, soft_targets))

    def loss_linearity(
        self, logits: torch.Tensor, y_a: torch.Tensor, y_b: torch.Tensor, lam: float
    ) -> float:
        """
        Max gap between CE(z, lam*y_a + (1-lam)*y_b) and
        lam*CE(z, y_a) + (1-lam)*CE(z, y_b) — the identity that makes
        soft-target training a weighted average of hard losses.
        """
        blended = float(F.cross_entropy(logits, lam * y_a + (1.0 - lam) * y_b))
        weighted = lam * float(F.cross_entropy(logits, y_a)) + (
            1.0 - lam
        ) * float(F.cross_entropy(logits, y_b))
        return abs(blended - weighted)

    # ------------------------------------------------------------------
    # The alpha dial, measured
    # ------------------------------------------------------------------
    def beta_survey(self, alphas: Sequence[float], n: int = 5000) -> Dict[float, Dict[str, float]]:
        """
        Measure lambda's distribution for each alpha over `n` seeded
        draws: mean, standard deviation, and the fraction of draws
        within 0.01 of either extreme (0 or 1).

        Deterministic per (alpha, n) because each survey re-seeds the
        global RNG before sampling.
        """
        survey: Dict[float, Dict[str, float]] = {}
        for alpha in alphas:
            torch.manual_seed(self.seed)
            dist = torch.distributions.Beta(
                torch.tensor(float(alpha)), torch.tensor(float(alpha))
            )
            draws = dist.sample((n,))
            survey[float(alpha)] = {
                "mean": float(draws.mean()),
                "std": float(draws.std()),
                "extreme_frac": float(((draws < 0.01) | (draws > 0.99)).float().mean()),
                "in_unit_interval": bool(((draws >= 0.0) & (draws <= 1.0)).all()),
            }
        return survey

    # ------------------------------------------------------------------
    # Validation helpers
    # ------------------------------------------------------------------
    def _validate_batch(self, images: torch.Tensor, labels: torch.Tensor) -> None:
        """Shared batch validation for both recipes (fail fast)."""
        if not isinstance(images, torch.Tensor):
            raise TypeError(
                f"images must be a torch.Tensor, got {type(images).__name__}"
            )
        if not images.dtype.is_floating_point:
            raise TypeError(
                f"images must be a float batch (mixing is fractional math), "
                f"got {images.dtype} — normalize/cast first (card 73)"
            )
        if images.ndim != 4:
            raise ValueError(
                f"images must be a batch of shape (N, C, H, W), got "
                f"{tuple(images.shape)} — these recipes run on whole batches"
            )
        if not isinstance(labels, torch.Tensor):
            raise TypeError(
                f"labels must be a torch.Tensor, got {type(labels).__name__}"
            )
        if labels.ndim != 1 or labels.shape[0] != images.shape[0]:
            raise ValueError(
                f"labels must be a 1-D index tensor with one entry per sample "
                f"({images.shape[0]}), got shape {tuple(labels.shape)}"
            )

    @staticmethod
    def _validate_box(
        box: Tuple[int, int, int, int], height: int, width: int
    ) -> Tuple[int, int, int, int]:
        """Validate a (x1, y1, x2, y2) patch box against the image."""
        if len(box) != 4 or not all(isinstance(v, int) and not isinstance(v, bool) for v in box):
            raise TypeError(f"box must be four ints (x1, y1, x2, y2), got {box!r}")
        x1, y1, x2, y2 = box
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(
                f"box must satisfy 0 <= x1 < x2 <= {width} and "
                f"0 <= y1 < y2 <= {height}, got {box}"
            )
        return x1, y1, x2, y2


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class MixUpCutMixLabEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value — plus the lambda extremes and
    the alpha-concentration behavior, all verified on this build.

    Every scenario returns a printable line: the demo shows the
    behavior, it never *is* the failure.
    """

    def _batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """A tiny batch for the scenarios (DRY helper)."""
        g = torch.Generator().manual_seed(7)
        images = torch.rand(4, 3, 8, 8, generator=g)
        labels = torch.arange(4)
        return images, labels

    def scenario_missing_value(self) -> str:
        """
        Missing value: no labels at all (labels=None passed to the
        built-in). Verified on this build: the default labels getter
        raises ValueError, complaining the input must be a two-tuple
        whose second item is a tensor.
        """
        images, _ = self._batch()
        try:
            v2.MixUp(num_classes=4, alpha=0.4)(images, None)
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: a batch of zero images. Verified on this build:
        the built-in MixUp passes it through WITHOUT error and returns
        empty tensors — the manual recipe is equally consistent, so
        an empty loader batch is silently a no-op, worth knowing.
        """
        images, _ = self._batch()
        empty_images = images[:0]
        empty_labels = torch.empty(0, dtype=torch.int64)
        try:
            out_images, out_labels = v2.MixUp(num_classes=4, alpha=0.4)(
                empty_images, empty_labels
            )
            note = (
                "empty batch passes through (verified on this build): "
                f"images {tuple(out_images.shape)}, labels {tuple(out_labels.shape)}"
            )
        except (ValueError, RuntimeError) as exc:  # broad: build-dependent
            note = f"caught {type(exc).__name__}: {exc}"
        return note

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: class indices as FLOATS. Verified on this build:
        the built-in tries F.one_hot on them and raises RuntimeError
        ("one_hot is only applicable to index tensor of type
        LongTensor") — index labels must be int64.
        """
        images, labels = self._batch()
        try:
            v2.MixUp(num_classes=4, alpha=0.4)(images, labels.float())
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: alpha <= 0. Verified on this build: the
        constructor ACCEPTS it silently, and the CALL fails with a
        Beta concentration ValueError — which is exactly why this
        lab validates alpha in its constructor instead.
        """
        images, labels = self._batch()
        try:
            bad = v2.MixUp(num_classes=4, alpha=0.0)  # constructs leniently
            bad(images, labels)
            note = "alpha=0 accepted (unexpected)"
        except ValueError as exc:
            note = f"caught ValueError (at call time, not construction): {exc}"
        return note

    def scenario_lambda_extremes(self) -> str:
        """
        The lambda extremes, exact by construction (manual recipe):
        lambda = 1 returns the pure original batch and lambda = 0
        the pure partner batch (torch.equal), with pure labels.
        """
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        images, labels = self._batch()
        perm = [1, 0, 3, 2]
        up_images, up_labels = lab.mixup(images, labels, lam=1.0, perm=perm)
        down_images, down_labels = lab.mixup(images, labels, lam=0.0, perm=perm)
        pure_one = torch.equal(up_images, images) and torch.equal(
            up_labels, lab.one_hot(labels)
        )
        pure_zero = torch.equal(down_images, images[torch.tensor(perm)]) and torch.equal(
            down_labels, lab.one_hot(labels[torch.tensor(perm)])
        )
        return (
            f"lam=1 -> pure original: {pure_one}; lam=0 -> pure partner: {pure_zero} "
            "(the built-ins share this algebra, but draw lam, not accept it)"
        )

    def scenario_alpha_concentration(self) -> str:
        """
        The alpha dial's extremes, measured honestly under the seed:
        small alpha (0.2) pushes about 41 percent of lambdas within
        0.01 of 0 or 1; large alpha (5.0) concentrates them near 0.5
        with standard deviation about 0.15 on this build.
        """
        lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
        survey = lab.beta_survey([0.2, 5.0], n=5000)
        s_small, s_large = survey[0.2], survey[5.0]
        return (
            f"alpha=0.2: {s_small['extreme_frac']:.0%} of lambdas within 0.01 of "
            f"0 or 1 (std {s_small['std']:.2f}); alpha=5.0: std {s_large['std']:.2f} "
            f"around mean {s_large['mean']:.3f} — almost no extremes "
            f"({s_large['extreme_frac']:.0%})"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class MixUpCutMixLabELI5Walkthrough:
    """
    Narrates one batch through both recipes in seven steps, in plain
    language, using the double-exposure and collage metaphors.
    """

    def run(self) -> MixUpCutMixLab:
        """
        Walk through the seven steps and return the lab (so the caller
        reuses the same configured object — DRY).
        """
        # seed 7: randperm(2) = [1, 0] — a real swap, not a self-pairing
        # (seed 42's randperm(2) is the identity, which mixes nobody).
        lab = MixUpCutMixLab(alpha=0.4, num_classes=2, seed=7)

        print("STEP 1/7 — the toy batch: two photos, class 0 and class 1")
        a_img, b_img = make_source_images(16)
        images = torch.stack([a_img, b_img])
        labels = torch.tensor([0, 1])
        print(f"        batch (N, C, H, W) = {tuple(images.shape)}, labels {labels.tolist()}")

        print("STEP 2/7 — roll the mixing die: lambda ~ Beta(0.4, 0.4)")
        lam = float(lab.sample_lambda())
        print(f"        lambda = {lam:.4f} (a number between 0 and 1, always)")

        print("STEP 3/7 — pair every photo with a partner (torch.randperm, seeded)")
        perm = lab.draw_perm(2)
        print(f"        permutation {perm.tolist()} — same seed, same partners")

        print("STEP 4/7 — MixUp: the double exposure")
        mixed_images, mixed_labels = lab.mixup(images, labels, lam, perm.tolist())
        print(f"        pixel [0, 0, 4, 4]: {float(images[0, 0, 4, 4]):.4f}*{lam:.2f} "
              f"+ {float(images[int(perm[0]), 0, 4, 4]):.4f}*{1 - lam:.2f} "
              f"= {float(mixed_images[0, 0, 4, 4]):.4f}")

        print("STEP 5/7 — the soft label: lambda-weighted blend of two one-hots")
        print(f"        row 0 = {mixed_labels[0].tolist()} (sums to "
              f"{float(mixed_labels[0].sum()):.1f})")

        print("STEP 6/7 — the loss with soft targets (card 58: plain cross-entropy)")
        logits = torch.tensor([[2.0, -1.0], [-0.5, 1.5]])
        loss = lab.soft_loss(logits, mixed_labels)
        gap = lab.loss_linearity(
            logits, lab.one_hot(labels), lab.one_hot(labels)[perm], lam
        )
        print(f"        CE(logits, soft) = {loss:.4f}; linearity gap "
              f"|blend - weighted avg| = {gap:.2e}")

        print("STEP 7/7 — CutMix: the collage (patch + area accounting)")
        box = (4, 5, 12, 13)
        cut_images, cut_labels = lab.cutmix(images, labels, box, perm.tolist())
        area = (12 - 4) * (13 - 5) / (16 * 16)
        partner_class = int(labels[int(perm[0])])
        print(f"        box {box} -> patch area fraction {area:.4f}; "
              f"partner (class {partner_class}) label weight "
              f"{float(cut_labels[0, partner_class]):.4f}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class MixUpCutMixLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: Optional[MixUpCutMixLab] = None) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) resulting
        outcome; return the saved path so main() can assert it exists.
        """
        lab = MixUpCutMixLab(alpha=0.4, num_classes=2) if lab is None else lab
        a_img, b_img = make_source_images(24)
        images = torch.stack([a_img, b_img])
        labels = torch.tensor([0, 1])
        torch.manual_seed(lab.seed)
        lam = float(
            torch.distributions.Beta(
                torch.tensor(lab.alpha), torch.tensor(lab.alpha)
            ).sample(())
        )
        perm = [1, 0]
        mixed_images, mixed_labels = lab.mixup(images, labels, lam, perm)
        box = (6, 4, 18, 15)
        cut_images, cut_labels = lab.cutmix(images, labels, box, perm)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.6), constrained_layout=True)
        self._panel_input(axes[0], images, labels)
        self._panel_process(axes[1], images, box, lam)
        self._panel_outcome(axes[2], mixed_images, mixed_labels,
                            cut_images, cut_labels, lam)
        fig.suptitle("Card 74 — Data augmentation pipelines (MixUp and CutMix)")
        target = FIGURES_DIR / "fig_card_74_mixup_cutmix.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, images: torch.Tensor, labels: torch.Tensor) -> None:
        """Panel (a): the two source photos and their one-hot labels."""
        size = images.shape[-1]
        gap = 2
        canvas = torch.ones(size, 2 * (size + gap) - gap, 3)
        for i in range(2):
            start = i * (size + gap)
            canvas[:, start:start + size, :] = images[i].permute(1, 2, 0)
        ax.imshow(canvas.numpy())
        ax.set_xticks([size / 2, size + gap + size / 2])
        ax.set_xticklabels(
            [f"image A — class {int(labels[0])}, one-hot [1, 0]",
             f"image B — class {int(labels[1])}, one-hot [0, 1]"],
            fontsize=8,
        )
        ax.set_yticks([])
        ax.set_title("(a) input: two source images + one-hot labels")

    def _panel_process(self, ax, images: torch.Tensor, box, lam: float) -> None:
        """Panel (b): the mechanics of both recipes."""
        ax.set_title("(b) processing: blend (MixUp) vs paste (CutMix)")
        ax.axis("off")
        # MixUp row (top): A and B thumbnails, arrows, blend.
        ax.imshow(images[0].permute(1, 2, 0).numpy(), extent=(0.3, 2.3, 8.0, 10.0))
        ax.imshow(images[1].permute(1, 2, 0).numpy(), extent=(2.7, 4.7, 8.0, 10.0))
        ax.imshow(
            (lam * images[0] + (1 - lam) * images[1]).permute(1, 2, 0).numpy(),
            extent=(6.3, 8.3, 8.0, 10.0),
        )
        for x0, x1 in ((2.35, 2.65), (4.75, 6.25)):
            ax.add_patch(FancyArrowPatch(
                (x0, 9.0), (x1, 9.0), arrowstyle="-|>", mutation_scale=12,
                linewidth=1.2, color="#455a64",
            ))
        ax.text(5.5, 10.35, "MixUp", ha="center", fontsize=9, fontweight="bold")
        ax.text(5.5, 7.55,
                f"x_mix = {lam:.2f}*A + {1 - lam:.2f}*B\n"
                f"y_mix = {lam:.2f}*[1,0] + {1 - lam:.2f}*[0,1]",
                ha="center", va="top", fontsize=8)
        # CutMix row (bottom): A, box outline, B, patched result.
        ax.imshow(images[0].permute(1, 2, 0).numpy(), extent=(0.3, 2.3, 3.2, 5.2))
        x1, y1, x2, y2 = box
        size = images.shape[-1]
        # Map the box from image pixels into the axes extent.
        fx = 2.0 / size
        ax.add_patch(Rectangle(
            (0.3 + x1 * fx, 3.2 + y1 * fx), (x2 - x1) * fx, (y2 - y1) * fx,
            linewidth=1.6, edgecolor="#ff3d00", facecolor="none",
        ))
        ax.imshow(images[1].permute(1, 2, 0).numpy(), extent=(2.7, 4.7, 3.2, 5.2))
        patched = images.clone()
        patched[..., y1:y2, x1:x2] = images[1][..., y1:y2, x1:x2]
        ax.imshow(patched[0].permute(1, 2, 0).numpy(), extent=(6.3, 8.3, 3.2, 5.2))
        ax.add_patch(Rectangle(
            (6.3 + x1 * fx, 3.2 + y1 * fx), (x2 - x1) * fx, (y2 - y1) * fx,
            linewidth=1.6, edgecolor="#ff3d00", facecolor="none",
        ))
        for x0, x1 in ((2.35, 2.65), (4.75, 6.25)):
            ax.add_patch(FancyArrowPatch(
                (x0, 4.2), (x1, 4.2), arrowstyle="-|>", mutation_scale=12,
                linewidth=1.2, color="#455a64",
            ))
        area = (x2 - x1) * (y2 - y1) / (size * size)
        ax.text(5.5, 5.55, "CutMix", ha="center", fontsize=9, fontweight="bold")
        ax.text(5.5, 2.75,
                f"patch = B[x1:x2, y1:y2] pasted into A\n"
                f"patch area = {area:.0%} -> label = [{1 - area:.2f}, {area:.2f}]",
                ha="center", va="top", fontsize=8)
        ax.text(4.3, 1.1,
                "MixUp blends every pixel; CutMix pastes a rectangle and\n"
                "splits the label by exact patch area",
                ha="center", va="top", fontsize=8, style="italic")
        # Limits set AFTER the imshows (imshow would otherwise autoscale
        # the axes to each thumbnail's extent and override these).
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")

    def _panel_outcome(
        self, ax, mixed_images, mixed_labels, cut_images, cut_labels, lam: float
    ) -> None:
        """Panel (c): the mixed images plus their soft-label vectors."""
        size = mixed_images.shape[-1]
        canvas = torch.ones(size * 2 + 2, size, 3)
        canvas[:size, :, :] = mixed_images[0].permute(1, 2, 0)
        canvas[size + 2:, :, :] = cut_images[0].permute(1, 2, 0)
        ax.imshow(canvas.numpy())
        ax.set_yticks([size / 2, size + 2 + size / 2])
        ax.set_yticklabels(["MixUp result", "CutMix result"], fontsize=8)
        ax.set_xticks([])
        # Soft-label vectors drawn as weighted class cells next to the
        # rows: cell color intensity = class weight, number printed inside.
        rows = [
            (0, size, mixed_labels[0], "y_mix"),
            (size + 2, 2 * size + 2, cut_labels[0], "y_cut"),
        ]
        for y0, y1, vec, name in rows:
            h = y1 - y0
            for k in range(vec.shape[0]):
                weight = float(vec[k])
                color = (0.86 * (1 - weight) + 0.1, 0.36 * weight + 0.2, 0.9)
                ax.add_patch(Rectangle(
                    (size + 0.6, y0 + k * (h / 2) + 0.1), 2.4, h / 2 - 0.2,
                    facecolor=color, edgecolor="#37474f", linewidth=0.8,
                ))
                ax.text(
                    size + 1.8, y0 + k * (h / 2) + h / 4, f"{weight:.2f}",
                    ha="center", va="center", fontsize=8,
                    color="white" if weight > 0.5 else "black",
                )
            ax.text(size + 4.2, (y0 + y1) / 2, f"{name}\n(sums to 1)",
                    ha="left", va="center", fontsize=8)
        ax.set_xlim(0, size + 8.5)
        ax.set_ylim(2 * size + 2, -2)
        ax.set_title(f"(c) outcome: mixed images + soft labels (lam = {lam:.2f})")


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
    section("SECTION A — HAPPY PATH: the mixing workshop")
    lab = MixUpCutMixLab(alpha=0.4, num_classes=4)
    a_img, b_img = make_source_images(16)
    images = torch.stack([a_img, b_img, a_img.flip(-1), b_img.flip(-1)])
    labels = torch.tensor([0, 1, 2, 3])

    lam = float(lab.sample_lambda())
    perm = lab.draw_perm(4).tolist()
    mixed_images, mixed_labels = lab.mixup(images, labels, lam, perm)
    print(f"lambda (seeded) = {lam:.4f}, perm = {perm}")
    print(f"mixup row 0 = {[round(float(v), 4) for v in mixed_labels[0]]}, "
          f"row sum {float(mixed_labels[0].sum()):.4f}")

    box = (4, 5, 12, 13)
    cut_images, cut_labels = lab.cutmix(images, labels, box, perm)
    area = (box[2] - box[0]) * (box[3] - box[1]) / (16 * 16)
    partner_class = int(labels[perm[0]])
    print(f"cutmix box {box}: area fraction {area:.4f}, "
          f"partner weight {float(cut_labels[0, partner_class]):.4f}")

    parity = lab.reproduce_v2_mixup(images, labels)
    print(f"built-in v2.MixUp: lam {parity['lam']:.4f} shared={parity['shared_lam']}, "
          f"manual match: images={parity['images_match']}, labels={parity['labels_match']}")

    torch.manual_seed(SEED)
    logits = torch.randn(4, 4) * 0.5  # mild demo logits, seeded
    soft_loss = lab.soft_loss(logits, mixed_labels)
    lin_gap = lab.loss_linearity(
        logits, lab.one_hot(labels), lab.one_hot(labels)[torch.tensor(perm)], lam
    )
    print(f"CE(logits, soft labels) = {soft_loss:.4f} (finite), "
          f"linearity gap {lin_gap:.2e}")

    survey = lab.beta_survey([0.2, 1.0, 5.0])
    for alpha, stats in survey.items():
        print(f"alpha={alpha}: mean {stats['mean']:.4f}, std {stats['std']:.4f}, "
              f"extreme-frac {stats['extreme_frac']:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = MixUpCutMixLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[lambda extremes] {edges.scenario_lambda_extremes()}")
    print(f"[alpha dial    ] {edges.scenario_alpha_concentration()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = MixUpCutMixLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = MixUpCutMixLabVisualizer().plot(walked)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- lambda bounds + determinism ---------------------------------------
    lams = lab.sample_lambda(1000)
    assert bool(((lams >= 0.0) & (lams <= 1.0)).all()), "lambda must stay in [0, 1]"
    assert torch.equal(lab.sample_lambda(1000), lams), "seeded draws must repeat"
    assert torch.equal(lab.draw_perm(4), torch.tensor(perm)), "seeded perm must repeat"
    # -- mixup algebra (exact by construction + library parity) -------------
    manual = lam * images + (1.0 - lam) * images[torch.tensor(perm)]
    assert torch.equal(mixed_images, manual), "mixup images must equal the formula"
    y = lab.one_hot(labels)
    assert torch.equal(mixed_labels, lam * y + (1.0 - lam) * y[torch.tensor(perm)])
    assert bool(torch.allclose(mixed_labels.sum(1), torch.ones(4), atol=1e-6)), \
        "soft label rows must sum to 1"
    assert parity["images_match"] and parity["labels_match"] and parity["shared_lam"], \
        "built-in v2.MixUp must match the manual formula (roll pairing)"
    # -- cutmix geometry + area accounting ----------------------------------
    x1, y1, x2, y2 = box
    assert torch.equal(
        cut_images[..., y1:y2, x1:x2],
        images[torch.tensor(perm)][..., y1:y2, x1:x2],
    ), "patch pixels must be the partner's, exactly"
    outside = cut_images.clone()
    outside[..., y1:y2, x1:x2] = 0.0
    original = images.clone()
    original[..., y1:y2, x1:x2] = 0.0
    assert torch.equal(outside, original), "outside the patch must be original, exactly"
    assert abs(float(cut_labels[0, int(labels[perm[0]])]) - area) < 1e-6, \
        "partner label weight must equal the patch area fraction"
    assert bool(torch.allclose(cut_labels.sum(1), torch.ones(4), atol=1e-6))
    # -- built-in v2.CutMix: patch equality + area label --------------------
    v2_images, v2_labels = lab.v2_cutmix(images, labels)
    # Locate the pasted box from the changed pixels (exact: outside the
    # box the built-in leaves the batch untouched, verified on this build).
    diff = (v2_images - images).abs().sum(dim=(0, 1))  # (H, W)
    rows = (diff.sum(dim=1) > 1e-12).nonzero().flatten()  # H indices
    cols = (diff.sum(dim=0) > 1e-12).nonzero().flatten()  # W indices
    assert rows.numel() > 0 and cols.numel() > 0, "seeded built-in cut must paste a box"
    by1, by2 = int(rows.min()), int(rows.max()) + 1
    bx1, bx2 = int(cols.min()), int(cols.max()) + 1
    v2_area = (bx2 - bx1) * (by2 - by1) / (16 * 16)
    # The built-in pairs by a consecutive roll: partner of 0 is 3 here.
    # Read the partner column off the label row itself (robust to any
    # pairing the build chooses).
    row = v2_labels[0].clone()
    row[int(labels[0])] = 0.0  # mask the original class
    partner_weight = float(row.max())
    assert abs(partner_weight - v2_area) < 1e-6, \
        "built-in cutmix label must equal the actual pasted area"
    # -- loss behavior -------------------------------------------------------
    assert math.isfinite(soft_loss), "soft CE must be finite"
    assert lin_gap < 1e-6, "soft-target CE must be the lambda-weighted average"
    # -- beta survey (seeded, deterministic) ---------------------------------
    for alpha, stats in survey.items():
        assert abs(stats["mean"] - 0.5) <= 0.03, f"alpha={alpha} mean drifted"
        assert stats["in_unit_interval"], "lambda out of [0, 1]"
    assert survey[5.0]["std"] < survey[1.0]["std"] < survey[0.2]["std"], \
        "larger alpha must concentrate lambda"
    assert survey[0.2]["extreme_frac"] > 0.3, "small alpha must hit the extremes"
    assert survey[5.0]["extreme_frac"] < 0.005, "large alpha must avoid extremes"
    # -- edge cases -----------------------------------------------------------
    assert "caught ValueError" in edges.scenario_missing_value()
    assert "passes through" in edges.scenario_empty_input()
    assert "caught RuntimeError" in edges.scenario_wrong_type()
    assert "caught ValueError" in edges.scenario_extreme_value()
    assert "pure original: True" in edges.scenario_lambda_extremes()
    assert "pure partner: True" in edges.scenario_lambda_extremes()
    # -- figure ---------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 74 verified")


if __name__ == "__main__":
    main()
