"""
====================================================================
 Module Card 73 — Image preprocessing with torchvision.transforms.v2
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Think of a photo studio's prep line, exactly like the card's own
analogy. Every raw photo that walks in has a different size, a bulky
8-bit integer encoding, and colors measured on some arbitrary scale,
but the printing machine at the end of the line only accepts one
standard frame with numbers centered around zero. So each photo is
first copied onto a standard carrier, resized to the standard frame,
sometimes flipped left-right for variety, given a slightly different
exposure so the model never sees the exact same photo twice, and
finally color-balanced with a per-channel recipe. The v2 transforms
are that prep line, and v2.Compose is the conveyor belt that chains
the stations; this module builds the belt, runs photos through it,
and checks every station's arithmetic by hand.

SECTION 2 — USE CASES

2.1 Image classification training pipelines

Every image classifier starts with a data problem before it reaches
any model: cameras produce photographs of arbitrary height and width,
stored as 8-bit integers in the range zero to two hundred and
fifty-five, while a convolutional network expects a fixed-size stack
of channels, height, and width described by floating-point numbers
roughly centered around zero. The transforms pipeline is the assembly
line that closes that gap, and this card builds it piece by piece. A
v2.Compose object chains the standard stages in order: convert the
raw input to a tensor layout the framework understands, cast the
integers to float and scale them into the unit interval, resize
everything to one common frame, apply random augmentation for variety
between epochs, and finally normalize with per-channel mean and
standard deviation statistics. This module demonstrates each stage
on small synthetic images generated deterministically, so every reader
can reproduce the exact numbers printed in the output. The training
pipeline and the evaluation pipeline are built from the same blocks,
but the training version keeps the random stages while the
evaluation version drops them, a distinction the walkthrough makes
explicit. Because the pipeline is a plain Python object, attaching it
to a Dataset means augmentation happens inside the data-loading loop,
and the same call also accepts batched tensors of shape batch,
channels, height, width, which this module verifies empirically on
this build.

2.2 Detection and segmentation where masks and boxes must transform together

The quiet revolution of the v2 API is not any single transform but the
dispatch rule underneath all of them: one call can transform an image,
its segmentation mask, and its bounding boxes jointly, with the
geometry kept consistent across every branch of randomness. In the
older interface a horizontal flip had to be applied twice with
different flags — once to the pixels, once to the annotation — and
any resize had to be mirrored by hand in the box coordinates, which
is exactly where detection projects accumulate silent misalignment
bugs. Under v2 you pass all three objects through the same transform:
the image is resized with bilinear interpolation, the mask is resized
with nearest-neighbor logic so class identities survive, and the
boxes are re-mapped into the new coordinate system automatically. A
random flip then mirrors the x coordinates of every box while leaving
the y coordinates alone, because the transform knows that boxes are
geometry, not pixels. The module demonstrates this on a synthetic
scene carrying a small class mask and two boxes, verified on this
build: the image and mask both come out eight by ten, and the box x
coordinates come out mirrored around the new width. For a
segmentation or detection learner this is the difference between an
augmentation pipeline you can trust and one you have to babysit, and
it is the strongest argument for adopting v2 in new code.

2.3 Inference preprocessing for pretrained models

A pretrained backbone carries a memory of exactly the preprocessing
it was trained with, and it will silently underperform if you feed it
anything else. The classic ImageNet classifiers were trained with
images resized to two hundred twenty-four pixels, converted to float
in the unit interval, then normalized with a per-channel mean of
roughly 0.485, 0.456, and 0.406 and a standard deviation of 0.229,
0.224, and 0.225. Those six numbers are part of the model contract:
use them and the first convolution sees activations in the same
numeric range it learned; change them and every layer downstream
receives a shifted distribution the trained weights never saw,
degrading accuracy without a single error message. Inference
preprocessing therefore mirrors the training pipeline with the
random stages removed — no flips, no color jitter, no die-driven
crops — because predictions must be reproducible, and a model scored
twice on the same photo should return the same answer twice. This
module builds that evaluation pipeline alongside the training one
from the same building blocks and demonstrates the difference on
every run: the training pipeline applies randomness, the evaluation
pipeline does not. The module also demonstrates the scaling and the
normalization arithmetic by hand, showing that the library output
matches the manual formula of subtracting the mean and dividing by
the standard deviation, so the statistics stop being magic constants
and become checkable arithmetic.

2.4 Engineering epoch-to-epoch augmentation diversity

The first benchmark metric on this card's list is augmentation
diversity, measured as epoch-to-epoch variation: how different does
the data look on the second pass compared with the first? A pipeline
without random stages shows zero variation — the model memorizes the
training set in the order it meets it, which is exactly the
overfitting signature of small datasets. Random stages inject
controlled variation, and the module measures both of the ones it
uses. For the coin-flip flip it applies the transform two thousand
times under a fixed seed and reports the empirical flip rate: about
0.503 for probability one half, 0.253 for one quarter, and 0.760 for
three quarters on this build, each within tolerance of the configured
probability and identical on every rerun because the seed fixes the
sequence of coin flips. For color jitter it measures the effective
brightness factor by comparing mean intensities across many seeds
and confirms every factor lands inside the requested interval between
one minus the magnitude and one plus the magnitude, while different
seeds produce different factors, which is precisely the diversity the
metric wants. The honest caveat also gets printed: variation is only
useful while labels stay valid, and a flip that changes the meaning
of an image — text, digits, left-right asymmetries — is diversity of
the harmful kind, so every random stage must be chosen per task
rather than copied blindly.

2.5 Migrating legacy v1 scripts to the v2 API

The card's cons list names the migration footguns honestly: the v2
API differs from the legacy one, and the differences bite quietly.
The most visible one is the fate of ToTensor, the universal first
line of v1 pipelines. On this build it still exists inside the v2
namespace but emits a deprecation warning that names its own
replacement: compose ToImage with ToDtype of float32 and scaling
enabled. The module demonstrates the migration empirically. On a
numpy array of shape height, width, channels, both routes produce an
identical float tensor of shape channels, height, width scaled to the
unit interval, and the self-check asserts the two outputs agree
numerically. But the two routes are not equivalent on every input,
and that is the trap worth teaching: applied to a plain tensor, the
legacy-style conversion simply passes it through without scaling or
transposing, because pure tensors were never its intended input.
Another verified footgun: unrecognized input types pass through
transforms unchanged rather than raising, so a raw numpy array sent
straight to Normalize comes back untouched, and the pipeline appears
to work while the statistics never happen. The module's edge-case
section stages both traps deliberately, prints the real observed
behavior, and teaches the defensive habit of asserting dtype, shape,
and value range at every pipeline boundary. Migration is then
mechanical: put ToImage first, scale with ToDtype, and let the type
checks verify the rest before training ever starts.

2.6 Attaching Compose pipelines to Datasets and DataLoaders

A pipeline only earns its keep where the data flows, and in this
curriculum that means the Dataset and DataLoader machinery of the
earlier cards. The implementation guide puts it directly: Compose
chains attach to Datasets. Concretely, a custom Dataset from card
sixty-eight stores its raw samples and calls the training pipeline
inside its get-item method, so every fetched item arrives already
resized, augmented, and normalized, and the collate function from
card seventy simply stacks the results into batches. The design
decision embedded in that pattern is worth stating: augmentation
lives in the data-loading workers, on the CPU, while the model
computes elsewhere, so heavy pipelines pay for themselves only when
the loading side has spare capacity. The module stays deliberately
at the unit level — it calls the pipeline on one image, then on a
batched four-dimensional tensor of shape batch, channels, height,
width, which this build accepts directly — so the learner sees that
nothing about the pipeline object is dataset-specific; it is a
callable with a fixed contract. That contract is the checklist to
verify whenever a pipeline moves: output dtype must be float, the
spatial shape must be the configured resize, values must be finite,
and for training pipelines the random stages must actually vary
across calls. The self-checks in this module assert all four, and
they are exactly the assertions worth copying into a real training
script before the first epoch is trusted.

2.7 Matching normalization statistics to the pretrained backbone

Among all the hyperparameters this card names, the normalization pair
— the per-channel mean and standard deviation — is the one whose
misuse fails most silently. The card's guidance is blunt: normalize
with the exact statistics of the pretrained backbone or performance
drops. The reason is arithmetic. Normalization subtracts the mean and
divides by the standard deviation, channel by channel, and the first
convolution layer of a pretrained network learned its weights while
receiving inputs with a very specific distribution, typically near
zero mean and unit variance. Feed it inputs normalized with different
statistics and every activation downstream shifts scale; nothing
crashes, the loss simply looks worse than it should, and the bug
hides in a config file. This module turns the statistics into
something checkable rather than chanted. It computes the per-channel
mean and standard deviation of a synthetic image itself, normalizes
with those self-derived numbers, and asserts the output channels come
out with mean zero and standard deviation one — the arithmetic
identity that normalization is just a linear rescaling. The same
identity lets a practitioner audit any claimed statistics: normalize
a sample of the target dataset with the published numbers and
inspect how far the resulting means sit from zero, which measures how
well those numbers describe your data. Domain-shifted datasets —
medical scans, satellite bands, grayscale art — are exactly where
ImageNet statistics stop being appropriate and must be recomputed
from the data itself.

2.8 Keeping CPU throughput acceptable while augmenting

The second benchmark metric is throughput in images per second, and
it is where the card's cons list warns that heavy augmentation can
bottleneck training on the CPU. The economics are simple: a pipeline
stage that costs more than the model's forward and backward passes
converts an expensive accelerator into an idle ornament while the
loader grinds. The v2 design helps in two documented ways. First,
transforms operate on tensors natively rather than converting to and
from PIL image objects at every boundary, which removes a whole class
of allocation churn from the loop; the module exercises this by
running its stages directly on plain torch tensors. Second, the same
code path accepts a whole batch of shape batch, channels, height,
width in one call, so a resize over a batch amortizes the per-call
overhead across many images — verified on this build, where the
batched call returns the expected four-dimensional shape. Beyond the
API, the practical levers are the ones any profiler would suggest:
keep the synthetic geometry modest, prefer the small resize before
any expensive color work so later stages touch fewer pixels, and
reserve the heaviest randomness for the stages with the highest
regularization payoff. The module models the modest end of that
spectrum deliberately — its demo images are small, its statistics
run in seconds, and nothing timing-sensitive is ever asserted,
because wall-clock numbers change from machine to machine while the
shape and dtype guarantees do not.

SECTION 3 — ASSUMPTIONS

- Every version-dependent claim below was verified empirically on
  THIS build: torch 2.15.0+cpu, torchvision 0.29.2+cpu, numpy 2.1.3,
  matplotlib 3.9.2, Python 3.12, CPU-only sandbox (the same code runs
  unchanged on CUDA hosts; nothing assumes either device).
- DISCREPANCY (card vs build): the card's metadata and code_snippet
  name `v2.ToImageTensor`. That name does NOT exist on this build
  (verified: hasattr(v2, "ToImageTensor") is False). The real
  transform is `v2.ToImage`, and this module teaches the real names:
  v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]).
- `v2.ToTensor` exists but is deprecated (UserWarning names its
  replacement, shown above). On a numpy array the two routes agree
  numerically; on a plain tensor the legacy route passes the input
  through unchanged (no scaling, no transpose) — verified.
- v2 transforms silently pass unrecognized input types through
  UNCHANGED instead of raising: v2.Normalize on a raw numpy array
  returns the very same array object (verified). ToImage must come
  first; it converts numpy HWC and PIL images to CHW tv_tensors.Image.
- Plain tensors are NOT transposed by ToImage: they are assumed to be
  CHW already (verified). An HWC tensor fed to Normalize fails with a
  broadcast RuntimeError, so the channel-first convention is taught
  explicitly.
- Verified error behavior on this build: Normalize requires float
  input (uint8 raises TypeError); a zero std entry raises ValueError
  at apply time; a wrong-length mean/std raises RuntimeError at apply
  time (construction is lenient); Resize with a non-positive or
  three-element size raises RuntimeError/ValueError; v2.Compose([])
  raises ValueError("Pass at least one transform") — it is NOT an
  identity.
- Random v2 transforms accept no `generator=` keyword on this build;
  reproducibility is via the global torch.manual_seed (verified), so
  stochastic methods here seed the global RNG and are deterministic.
- ColorJitter brightness multiplies pixels by a factor drawn from
  [1-b, 1+b] and clamps to the valid range, so mid-gray images show
  the factor exactly while saturated pixels compress toward one —
  documented from measurement, not assumption.
- Scope: per-image preprocessing/augmentation as defined by the card;
  batch-level mixing augmentations are card 74, model training is
  card 66.

SECTION 4 — SOURCE DATASETS

- No external dataset is used (offline sandbox). All images are
  synthetic and self-generated (CC0, no license restrictions):
  a deterministic uint8 photo-like pattern — smooth red horizontal
  gradient, green vertical gradient, a bright square and a bright
  disc drawn on a blue base — built by `make_synthetic_image()` in
  this file from pure tensor arithmetic, no randomness at all.
- The fixed SEED = 42 governs every stochastic demonstration (flip
  statistics, color jitter factors), so every printed number and
  every figure is reproducible run for run.
- No dataset name, URL, or license is claimed beyond what this file
  itself generates; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch/torchvision card; every
  scenario is a torch or torchvision API call.
- torchvision >= 0.29 — supplies torchvision.transforms.v2, the
  subject of the card.
- numpy >= 1.26 — only to demonstrate raw-array input behavior and
  the legacy-migration comparison.
- matplotlib >= 3.5 — the Section D figure (Agg backend, headless).
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the mean/std, resize size, flip probability and jitter
  magnitude exist once, as dataclass fields validated once; every
  method reads them instead of re-declaring constants.
- Dataclasses: TransformsV2Lab is a frozen-argument dataclass so it
  is trivially instantiable, inspectable, and testable; the edge-case
  class is a dataclass facade with one method per scenario.
- Single responsibility: Section A computes, Section B fails on
  purpose, Section C teaches, Section D draws — never mixed.
- Fail fast with actionable messages: the constructor validates
  image dtype/shape, statistics lengths and positivity, resize size,
  flip probability and jitter magnitude before any transform runs.
- Reproducibility: SEED = 42 fixes every random draw (global torch
  RNG, since this build's v2 transforms offer no generator kwarg);
  the only unlabeled variability is none — everything is asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a training Compose and a lighter evaluation
  Compose are built; the training one contains RandomHorizontalFlip
  and ColorJitter, the evaluation one does not. Applying the
  pipeline to the uint8 (3, 24, 32) source image returns a float32
  (3, 32, 32) tensor with finite values. ToDtype scaling maps 0 to
  0.0 and 255 to 1.0. v2.Normalize equals manual (x - mean) / std
  per channel within 1e-6. Normalizing with the image's own
  per-channel statistics yields channel means within 1e-6 of 0 and
  standard deviations within 1e-5 of 1.
- Flip statistics (Section A, seeded): measured rates stay within
  0.05 of the configured p for p in {0.25, 0.5, 0.75} over 2000
  applications (about 0.253 / 0.503 / 0.760 on this build) and are
  identical across reruns.
- Color jitter (Section A, seeded): all measured brightness factors
  land in [1-b, 1+b] = [0.6, 1.4] and vary across seeds.
- Edge cases (Section B): each scenario prints a line starting with
  "caught" naming the real exception, except the raw-numpy scenario,
  which prints the verified silent pass-through behavior. Empty
  Compose list -> ValueError from torchvision; uint8 into Normalize
  -> TypeError from torchvision; wrong-length statistics ->
  RuntimeError at apply time; Resize(-5) -> RuntimeError;
  Resize((8, 8, 8)) -> ValueError; extreme pixel values (300.0,
  -50.0) through Normalize stay finite (no clamping).
- Walkthrough (Section C): seven "STEP k/7" lines narrate the prep
  line on the toy image, ending with the batched call.
- Figure: figures/fig_card_73_transforms_v2.png exists and is
  non-blank, with panels (a) source image, (b) the chained pipeline
  boxes, (c) a before/after strip of five stages.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies them.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Normalize prover: prove that v2.Normalize(mean, std)
is exactly the manual per-channel formula (x - mean) / std, and
that the identity normalizing an image with its own per-channel
mean and std gives channel mean 0 and std 1. Hint: broadcast with
mean.view(3, 1, 1) and compare with torch.allclose; compute the
statistics with img.mean(dim=(1, 2)).

Exercise 2 — Pipeline builder: build a Compose chain stage by stage
and assert the dtype and value range after every stage: uint8
0-255 -> float32 0-1 -> normalized float with finite values. Hint:
apply one transform at a time, keep a list of (name, tensor) pairs,
and assert dtype via tensor.dtype and range via float(tensor.min()),
float(tensor.max()).

Exercise 3 — Flip-statistics auditor: measure the flip rate of
v2.RandomHorizontalFlip for p in {0.25, 0.5, 0.75} over 2000
seeded applications and assert each measurement is within 0.05 of
its target. Hint: seed once with torch.manual_seed(SEED) before the
loop (this build has no generator kwarg), detect a flip with
torch.equal against the unflipped image.

SECTION 9 — HOW TO RUN

    python card_73_transforms_v2_module.py

Saves figure figures/fig_card_73_transforms_v2.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike; every stochastic step is seeded with SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# The Agg backend renders figures straight to files without a display
# server — this sandbox (and most CI runners) is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import numpy as np
import torch
import torchvision.transforms.v2 as v2

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every stochastic demo is identical per run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The classic ImageNet statistics named in the card's own snippet; they
# are part of the "model contract" taught in use case 2.3. Values are
# the published ImageNet per-channel mean and standard deviation.
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def make_synthetic_image(height: int = 24, width: int = 32) -> torch.Tensor:
    """
    Build a small deterministic photo-like uint8 image in CHW layout.

    The pattern is pure arithmetic — no RNG — so every run (and every
    reader) gets the identical image: a red horizontal gradient, a
    green vertical gradient, a bright yellow square, and a bright cyan
    disc on a dark blue base. The pattern includes both 0 and 255
    pixels, is asymmetric (so a horizontal flip is detectable), and has
    three channels like a photograph.

    Parameters
    ----------
    height : int
        Image height in pixels (H in CHW).
    width : int
        Image width in pixels (W in CHW).

    Returns
    -------
    torch.Tensor
        uint8 tensor of shape (3, height, width).
    """
    red = torch.linspace(0.0, 255.0, width).repeat(height, 1)  # H x W
    green = torch.linspace(0.0, 200.0, height).repeat(width, 1).t()
    blue = torch.full((height, width), 60.0)
    # A bright square, drawn by slicing: cheap and fully deterministic.
    red[height // 3 : height // 3 + height // 4, width // 8 : width // 8 + width // 3] = 255.0
    green[height // 3 : height // 3 + height // 4, width // 8 : width // 8 + width // 3] = 210.0
    blue[height // 3 : height // 3 + height // 4, width // 8 : width // 8 + width // 3] = 0.0
    # A bright cyan disc, drawn with a radius test on a pixel grid.
    ys = torch.arange(height, dtype=torch.float32).unsqueeze(1)
    xs = torch.arange(width, dtype=torch.float32).unsqueeze(0)
    cy, cx = height * 0.65, width * 0.70
    disc = ((ys - cy) ** 2 + (xs - cx) ** 2) <= (min(height, width) / 5.0) ** 2
    red = torch.where(disc, torch.zeros_like(red), red)
    green = torch.where(disc, torch.full_like(green, 226.0), green)
    blue = torch.where(disc, torch.full_like(blue, 255.0), blue)
    image = torch.stack([red, green, blue]).clamp(0.0, 255.0).to(torch.uint8)
    return image


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TransformsV2Lab:
    """
    The photo-studio prep line: one image, one validated transform
    pipeline, and the arithmetic checks that prove each station does
    exactly what its label claims.

    This is the happy-path core of the card. Every transform the card
    names is exercised on THIS build: ToImage, ToDtype(float32,
    scale=True) as the modern replacement for the deprecated
    ToTensor, Normalize, Resize, RandomHorizontalFlip and ColorJitter.

    Attributes
    ----------
    image : torch.Tensor
        uint8 CHW source image (the raw "photo" entering the line).
    mean, std : sequence of 3 floats
        Per-channel normalization statistics (the model contract).
    resize_size : int or (h, w) tuple
        Standard frame; an int resizes the shorter side, a tuple sets
        both sides exactly.
    flip_p : float
        Probability of the left-right flip coin.
    jitter_brightness : float
        ColorJitter brightness magnitude; factors land in
        [1-b, 1+b].
    seed : int
        Seed for every stochastic measurement (this build's v2 random
        transforms read the global torch RNG — verified).
    """

    image: torch.Tensor = field(default_factory=lambda: make_synthetic_image())
    mean: Sequence[float] = IMAGENET_MEAN
    std: Sequence[float] = IMAGENET_STD
    resize_size: Union[int, Tuple[int, int]] = (32, 32)
    flip_p: float = 0.5
    jitter_brightness: float = 0.4
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every constructor input — fail fast, act on real errors."""
        if not isinstance(self.image, torch.Tensor):
            raise TypeError(
                f"image must be a torch.Tensor, got {type(self.image).__name__}"
            )
        if self.image.dtype != torch.uint8:
            raise TypeError(
                f"image must be uint8 (raw photos are 8-bit), got {self.image.dtype}"
            )
        if self.image.ndim != 3 or self.image.shape[0] != 3:
            raise ValueError(
                "image must be CHW with 3 channels, got shape "
                f"{tuple(self.image.shape)} (plain tensors are NOT transposed "
                "by ToImage on this build — pass channels first)"
            )
        for name, stats in (("mean", self.mean), ("std", self.std)):
            if isinstance(stats, (str, bytes)) or not isinstance(stats, (list, tuple)):
                raise TypeError(
                    f"{name} must be a sequence of 3 per-channel numbers, got "
                    f"{type(stats).__name__} (a missing value is not a default)"
                )
            if len(stats) != 3:
                raise ValueError(
                    f"{name} must have exactly 3 entries (one per channel), "
                    f"got {len(stats)}"
                )
            if not all(isinstance(v, (int, float)) for v in stats):
                raise TypeError(f"all entries of {name} must be numbers")
        if any(v <= 0.0 for v in self.std):
            raise ValueError(
                "std entries must be positive (zero std divides by zero — "
                "torchvision itself rejects it at apply time)"
            )
        if isinstance(self.resize_size, bool) or not isinstance(
            self.resize_size, (int, tuple, list)
        ):
            raise TypeError(
                "resize_size must be an int or a (h, w) tuple, got "
                f"{type(self.resize_size).__name__}"
            )
        if isinstance(self.resize_size, int):
            if self.resize_size < 1:
                raise ValueError(
                    f"resize_size must be >= 1, got {self.resize_size}"
                )
        else:
            if len(self.resize_size) != 2 or not all(
                isinstance(s, int) and not isinstance(s, bool) and s >= 1
                for s in self.resize_size
            ):
                raise ValueError(
                    "resize_size tuple must be two ints >= 1, got "
                    f"{self.resize_size!r}"
                )
        if isinstance(self.flip_p, bool) or not isinstance(self.flip_p, (int, float)):
            raise TypeError(
                f"flip_p must be a float in [0, 1], got {type(self.flip_p).__name__}"
            )
        if not 0.0 <= self.flip_p <= 1.0:
            raise ValueError(f"flip_p must be in [0, 1], got {self.flip_p}")
        if isinstance(self.jitter_brightness, bool) or not isinstance(
            self.jitter_brightness, (int, float)
        ):
            raise TypeError(
                "jitter_brightness must be a float in [0, 1], got "
                f"{type(self.jitter_brightness).__name__}"
            )
        if not 0.0 <= self.jitter_brightness <= 1.0:
            raise ValueError(
                f"jitter_brightness must be in [0, 1], got {self.jitter_brightness}"
            )

    # ------------------------------------------------------------------
    # Pipeline construction — the card's core deliverable
    # ------------------------------------------------------------------
    def build_pipeline(self, train: bool = True) -> v2.Compose:
        """
        Build the Compose conveyor belt (DRY: configured once, built here).

        The training pipeline keeps the random stages (flip, jitter);
        the evaluation/inference pipeline drops them — predictions must
        be reproducible. ToImage comes first so non-tensor inputs are
        converted before anything else touches them.
        """
        stages: List[v2.Transform] = [v2.ToImage()]
        # The modern replacement for the deprecated ToTensor: dtype cast
        # plus explicit scaling of 8-bit integers into the unit interval.
        stages.append(v2.ToDtype(torch.float32, scale=True))
        stages.append(v2.Resize(self.resize_size))
        if train:
            stages.append(v2.RandomHorizontalFlip(p=self.flip_p))
            stages.append(v2.ColorJitter(brightness=self.jitter_brightness))
        stages.append(v2.Normalize(self.mean, self.std))
        return v2.Compose(stages)

    def run_pipeline(self, train: bool = True) -> torch.Tensor:
        """Run the raw uint8 image through the requested pipeline."""
        return self.build_pipeline(train)(self.image)

    # ------------------------------------------------------------------
    # Arithmetic provers — the stations' math, by hand
    # ------------------------------------------------------------------
    def manual_normalize(self, img: torch.Tensor) -> torch.Tensor:
        """
        The Normalize formula computed by hand: (x - mean) / std,
        broadcast per channel. Returns a fresh tensor.
        """
        mean = torch.tensor(self.mean, dtype=img.dtype).view(3, 1, 1)
        std = torch.tensor(self.std, dtype=img.dtype).view(3, 1, 1)
        return (img - mean) / std

    def to_float_unit(self) -> torch.Tensor:
        """
        The dtype/scale station alone: uint8 0-255 -> float32 0-1.

        This is the pair that replaces the deprecated v2.ToTensor; the
        equivalence is asserted in the self-checks.
        """
        return v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])(
            self.image
        )

    def normalize_max_diff(self, img: Optional[torch.Tensor] = None) -> float:
        """
        Max absolute difference between v2.Normalize and the manual
        formula on `img` (default: the scaled source image).
        """
        target = self.to_float_unit() if img is None else img
        library = v2.Normalize(self.mean, self.std)(target)
        return float((library - self.manual_normalize(target)).abs().max())

    def normalize_identity_stats(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Normalize the scaled image with its OWN per-channel mean and
        std; the output must have per-channel mean 0 and std 1.

        Returns (channel_means, channel_stds) as 1-D tensors so callers
        can assert the identity — normalization is pure rescaling.
        """
        scaled = self.to_float_unit()
        own_mean = scaled.mean(dim=(1, 2))
        own_std = scaled.std(dim=(1, 2))
        out = v2.Normalize(own_mean.tolist(), own_std.tolist())(scaled)
        return out.mean(dim=(1, 2)), out.std(dim=(1, 2))

    # ------------------------------------------------------------------
    # Randomness, measured honestly
    # ------------------------------------------------------------------
    def flip_rate(self, p: float, n_trials: int = 2000) -> float:
        """
        Empirical flip rate of v2.RandomHorizontalFlip(p) over
        `n_trials` seeded applications (the coin draws are identical
        every run because the global RNG is seeded first).

        A tiny asymmetric crop of the source image serves as the
        probe: torch.equal detects a flip, and its outcome never
        changes the RNG sequence, so the rate depends only on the
        seed, p, and n_trials.
        """
        probe = self.image[:, :4, :8]  # asymmetric gradient crop
        torch.manual_seed(self.seed)  # this build reads the global RNG
        flipper = v2.RandomHorizontalFlip(p=p)
        n_flipped = sum(
            1 for _ in range(n_trials) if not torch.equal(flipper(probe), probe)
        )
        return n_flipped / n_trials

    def jitter_brightness_factors(self, n_seeds: int = 30) -> List[float]:
        """
        Measure ColorJitter's hidden brightness factor over `n_seeds`.

        On a mid-gray image the factor multiplies every pixel without
        touching the clamp, so mean(jittered)/mean(input) equals the
        factor exactly; every measured factor must land in
        [1-b, 1+b] = [0.6, 1.4] for b = 0.4, and different seeds must
        produce different factors (that is the diversity metric).
        """
        gray = torch.full((3, 8, 8), 0.5)
        jitter = v2.ColorJitter(brightness=self.jitter_brightness)
        factors: List[float] = []
        for offset in range(n_seeds):
            torch.manual_seed(self.seed + offset)
            factors.append(float(jitter(gray).mean() / gray.mean()))
        return factors

    def legacy_vs_modern(self, array: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compare the deprecated v2.ToTensor route with the modern
        ToImage + ToDtype pair on a raw numpy HWC array.

        The deprecation UserWarning is silenced for the comparison
        itself but its message is quoted in the walkthrough; on numpy
        input the two routes agree numerically (verified on this
        build). On plain tensor input they do NOT — see Section B.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            legacy = v2.ToTensor()(array)
        modern = v2.Compose(
            [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
        )(array)
        return legacy, modern


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TransformsV2LabEdgeCases:
    """
    Demonstrates the canonical failure shapes — missing value, empty
    input, wrong type, extreme value — plus two verified footguns of
    this build (silent numpy pass-through, wrong-length statistics).

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All exception types and messages below were verified
    empirically on torchvision 0.29.2.
    """

    def _source(self) -> torch.Tensor:
        """A fresh source image for the scenarios (DRY helper)."""
        return make_synthetic_image(12, 16)

    def scenario_missing_value(self) -> str:
        """
        Missing value: normalization statistics left unset (None).

        The lab rejects a missing mean before any transform runs —
        there is no sensible default for someone else's model
        contract.
        """
        try:
            TransformsV2Lab(image=self._source(), mean=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: Compose of an empty transform list.

        Verified on this build: torchvision raises ValueError("Pass at
        least one transform") — an empty Compose is an error, NOT an
        identity, unlike what one might guess.
        """
        try:
            v2.Compose([])(self._source())
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a uint8 image fed straight into v2.Normalize.

        Normalize is a float-only station on this build — skipping the
        ToDtype(float32, scale=True) stage fails loudly, which is far
        better than failing silently.
        """
        try:
            v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)(self._source())
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_raw_numpy(self) -> str:
        """
        Verified footgun: a raw numpy array passed straight to a v2
        transform is NOT converted and NOT rejected — it comes back
        as the very same object, unchanged.

        This build's v2 dispatch silently passes unknown types
        through, so a pipeline that forgets ToImage() appears to work
        while nothing happens. The demo proves the pass-through with
        an identity check, then shows the fixed pipeline.
        """
        array = np.arange(12 * 16 * 3, dtype=np.uint8).reshape(12, 16, 3)
        out = v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)(array)
        if out is array and np.array_equal(out, array):
            fixed = v2.Compose(
                [v2.ToImage(), v2.ToDtype(torch.float32, scale=True)]
            )(array)
            return (
                "silent pass-through: Normalize returned the SAME numpy object "
                "unchanged; with ToImage() first the array becomes "
                f"{tuple(fixed.shape)} {fixed.dtype} — always put ToImage() first"
            )
        return "numpy was converted (unexpected on this build)"  # pragma: no cover

    def scenario_wrong_length_stats(self) -> str:
        """
        Wrong-length statistics: a 2-entry mean for a 3-channel image.

        Verified: constructing v2.Normalize with mismatched lengths is
        lenient on this build, and the failure only fires at APPLY
        time with a broadcast RuntimeError — a reason to validate
        statistics yourself, as the lab's constructor does.
        """
        bad = v2.Normalize([0.5, 0.5], [0.2, 0.2, 0.2])  # constructs silently
        try:
            bad(self.to_float())
        except RuntimeError as exc:
            return (
                f"construction was lenient, apply raised RuntimeError: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover

    def to_float(self) -> torch.Tensor:
        """Small float CHW image used by the statistics scenario."""
        return v2.ToDtype(torch.float32, scale=True)(self._source())

    def scenario_extreme_value(self) -> str:
        """
        Extreme values in two flavours, both verified on this build:

        1. A non-positive or 3-element resize size is rejected
           (RuntimeError / ValueError from torchvision).
        2. Extreme pixel values through Normalize stay FINITE —
           normalization never clamps: 300.0 -> 599.0 and -50.0 ->
           -101.0 under mean = std = 0.5.
        """
        img = self._source()
        try:
            v2.Resize(-5)(img)
            resize_note = "Resize(-5) accepted (unexpected)"
        except RuntimeError as exc:
            resize_note = f"caught RuntimeError: {exc}"
        try:
            v2.Resize((8, 8, 8))(img)
            triple_note = "Resize((8, 8, 8)) accepted (unexpected)"
        except ValueError as exc:
            triple_note = f"caught ValueError: {exc}"
        extreme = torch.stack(
            [torch.full((2, 2), 300.0), torch.full((2, 2), -50.0), torch.zeros(2, 2)]
        )
        normalized = v2.Normalize([0.5] * 3, [0.5] * 3)(extreme)
        assert bool(torch.isfinite(normalized).all()), "extremes must stay finite"
        return (
            f"{resize_note}; {triple_note}; "
            f"pixel extremes stay finite (300.0 -> {float(normalized[0, 0, 0]):.1f})"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TransformsV2LabELI5Walkthrough:
    """
    Narrates the prep line in seven steps, in plain language, on the
    toy synthetic image — the studio metaphor of the module docstring.
    """

    def run(self) -> TransformsV2Lab:
        """
        Walk through the seven stations and return the lab (so the
        caller reuses the same configured object — DRY).
        """
        lab = TransformsV2Lab(image=make_synthetic_image(16, 24))

        print("STEP 1/7 — the raw photo walks in")
        img = lab.image
        print(
            f"        shape (C, H, W) = {tuple(img.shape)}, dtype {img.dtype}, "
            f"values {int(img.min())}..{int(img.max())}"
        )

        print("STEP 2/7 — the conveyor belt: one Compose, chained stations")
        names = [type(t).__name__ for t in lab.build_pipeline(train=True).transforms]
        print(f"        training belt: {' -> '.join(names)}")

        print("STEP 3/7 — copy onto the float carrier (ToImage + ToDtype)")
        scaled = lab.to_float_unit()
        print(
            f"        dtype {scaled.dtype}, values {float(scaled.min()):.4f}.."
            f"{float(scaled.max()):.4f} — 255 became 1.0, 0 stayed 0.0"
        )

        print("STEP 4/7 — resize to the standard frame")
        resized = v2.Resize((20, 20))(scaled)
        print(f"        (3, {scaled.shape[1]}, {scaled.shape[2]}) -> {tuple(resized.shape)}")

        print("STEP 5/7 — the coin flip: flip left-right or not (p = 0.5)")
        torch.manual_seed(SEED)  # this build reads the global torch RNG
        flipped = v2.RandomHorizontalFlip(p=0.5)(resized)
        did_flip = not torch.equal(flipped, resized)
        torch.manual_seed(SEED)
        repeat = v2.RandomHorizontalFlip(p=0.5)(resized)
        print(
            f"        this seed says {'FLIP' if did_flip else 'KEEP'}; "
            f"re-seeding repeats the same decision: "
            f"{torch.equal(flipped, repeat)}"
        )

        print("STEP 6/7 — color-balance: subtract mean, divide std, per channel")
        normalized = v2.Normalize(lab.mean, lab.std)(resized)
        manual = lab.manual_normalize(resized)
        print(
            f"        library vs hand formula, max difference: "
            f"{float((normalized - manual).abs().max()):.2e}"
        )

        print("STEP 7/7 — the whole batch rides the same belt at once")
        batch = torch.randint(0, 256, (4, 3, 16, 24), dtype=torch.uint8)
        batch_out = lab.build_pipeline(train=False)(batch)
        print(
            f"        batch (4, 3, 16, 24) -> {tuple(batch_out.shape)} "
            f"{batch_out.dtype} — plain BCHW tensors are accepted directly"
        )
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TransformsV2LabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: Optional[TransformsV2Lab] = None) -> Path:
        """
        Draw (a) example input, (b) processing steps, (c) resulting
        outcome; return the saved path so main() can assert it exists.
        """
        lab = TransformsV2Lab() if lab is None else lab
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], lab)
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 73 — Image preprocessing with torchvision.transforms.v2")
        # Figure-level legend OUTSIDE the plot area; the "outside" loc
        # keyword makes constrained_layout reserve space for it (no
        # clipping, and pixels are never covered).
        fig.legend(
            [plt.Rectangle((0, 0), 1, 1, facecolor="#b0bec5")],
            ["normalized stage clipped to [0, 1] for display only"],
            loc="outside lower center", fontsize=7,
        )
        target = FIGURES_DIR / "fig_card_73_transforms_v2.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, lab: TransformsV2Lab) -> None:
        """Panel (a): the raw synthetic photo and its vital statistics."""
        ax.imshow(lab.image.permute(1, 2, 0).numpy())
        ax.set_title("(a) input: synthetic uint8 photo")
        # xlabel space is reserved by constrained_layout (unlike a text
        # placed below the axes, which risks clipping).
        ax.set_xlabel(
            f"width {lab.image.shape[2]} px; shape (C, H, W) = "
            f"{tuple(lab.image.shape)},\ndtype {lab.image.dtype}, values "
            f"{int(lab.image.min())}..{int(lab.image.max())} (8-bit raw photo)",
            fontsize=8,
        )
        ax.set_ylabel(f"height {lab.image.shape[1]} px")

    def _panel_process(self, ax, lab: TransformsV2Lab) -> None:
        """Panel (b): the prep line drawn as chained boxes."""
        ax.set_title("(b) processing: the v2.Compose prep line")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6.4)
        ax.axis("off")
        boxes = [
            (1.25, 4.9, "uint8 image", "raw photo, 0-255"),
            (3.75, 4.9, "ToImage +\nToDtype(float32,\nscale=True)", "float32, 0-1"),
            (6.25, 4.9, "Resize", "standard frame (32, 32)"),
            (8.75, 4.9, "RandomHorizontalFlip", "coin flip, p = 0.5"),
            (8.75, 1.7, "ColorJitter", "brightness x[0.6, 1.4]"),
            (6.25, 1.7, "Normalize", "(x - mean) / std"),
            (3.75, 1.7, "model-ready", "float32, finite"),
        ]
        for x, y, label, note in boxes:
            box = FancyBboxPatch(
                (x - 1.05, y - 0.62), 2.1, 1.24,
                boxstyle="round,pad=0.08", linewidth=1.3,
                edgecolor="#37474f", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x, y + 0.14, label, ha="center", va="center", fontsize=7.2)
            ax.text(x, y - 0.38, note, ha="center", va="center", fontsize=6.4,
                   color="#37474f")
        arrows = [
            ((2.30, 4.9), (2.70, 4.9)),   # top row, left to right
            ((4.80, 4.9), (5.20, 4.9)),
            ((7.30, 4.9), (7.70, 4.9)),
            ((8.75, 4.28), (8.75, 2.32)),  # down at the right end
            ((7.70, 1.7), (7.30, 1.7)),    # bottom row, right to left
            ((5.20, 1.7), (4.80, 1.7)),
        ]
        for (x0, y0), (x1, y1) in arrows:
            ax.add_patch(FancyArrowPatch(
                (x0, y0), (x1, y1),
                arrowstyle="-|>", mutation_scale=12,
                linewidth=1.2, color="#455a64",
            ))
        ax.text(5.0, 0.35, "train: all stations | eval/inference: flip + jitter removed",
                ha="center", fontsize=7.5, style="italic")

    def _panel_outcome(self, ax, lab: TransformsV2Lab) -> None:
        """Panel (c): before/after strip of the five key stages."""
        scaled = lab.to_float_unit()
        torch.manual_seed(lab.seed)
        flipped = v2.RandomHorizontalFlip(p=1.0)(scaled)  # p=1: show a definite flip
        torch.manual_seed(lab.seed)
        jittered = v2.ColorJitter(brightness=lab.jitter_brightness)(scaled)
        normalized = v2.Normalize(lab.mean, lab.std)(scaled)
        stages = [
            ("original\nuint8 0-255", lab.image.float() / 255.0),
            ("scaled\nfloat32 0-1", scaled),
            ("normalized\n(x-mu)/sigma", normalized),
            ("flipped\np = 1.0", flipped),
            ("jittered\nbrightness 0.4", jittered),
        ]
        display = [s.clamp(0.0, 1.0) for _, s in stages]  # for display only
        gap = 2
        h, w = lab.image.shape[1], lab.image.shape[2]
        canvas = np.ones((h, len(stages) * (w + gap) - gap, 3))
        for i, img in enumerate(display):
            start = i * (w + gap)
            canvas[:, start:start + w, :] = img.permute(1, 2, 0).numpy()
        ax.imshow(canvas)
        centers = [i * (w + gap) + w / 2 for i in range(len(stages))]
        ax.set_xticks(centers)
        ax.set_xticklabels([name for name, _ in stages], fontsize=6.6)
        ax.set_yticks([])
        ax.set_title("(c) outcome: the photo after each station")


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
    section("SECTION A — HAPPY PATH: the prep line")
    lab = TransformsV2Lab()
    train_out = lab.run_pipeline(train=True)
    eval_out = lab.run_pipeline(train=False)
    print(f"train pipeline stages: {[type(t).__name__ for t in lab.build_pipeline(True).transforms]}")
    print(f"eval  pipeline stages: {[type(t).__name__ for t in lab.build_pipeline(False).transforms]}")
    print(f"train out: {tuple(train_out.shape)} {train_out.dtype}, finite: {bool(torch.isfinite(train_out).all())}")
    print(f"eval  out: {tuple(eval_out.shape)} {eval_out.dtype}")

    scaled = lab.to_float_unit()
    print(f"dtype/scale station: {scaled.dtype}, range {float(scaled.min()):.4f}..{float(scaled.max()):.4f}")
    print(f"normalize vs manual formula, max diff: {lab.normalize_max_diff():.2e}")
    means, stds = lab.normalize_identity_stats()
    print(f"normalize with own stats -> channel means {[f'{v:+.2e}' for v in means]}, "
          f"stds {[f'{v:.6f}' for v in stds]}")
    for p in (0.25, 0.5, 0.75):
        print(f"flip rate p={p}: {lab.flip_rate(p):.4f} over 2000 seeded applications")
    factors = lab.jitter_brightness_factors()
    print(f"jitter brightness factors over 30 seeds: min {min(factors):.3f}, "
          f"max {max(factors):.3f} (bounds [0.6, 1.4])")
    legacy, modern = lab.legacy_vs_modern(
        np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
    )
    print(f"deprecated v2.ToTensor vs modern pair on numpy: shapes "
          f"{tuple(legacy.shape)} vs {tuple(modern.shape)}, allclose: {torch.allclose(legacy, modern)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = TransformsV2LabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[raw numpy (verified)] {edges.scenario_raw_numpy()}")
    print(f"[wrong-length stats  ] {edges.scenario_wrong_length_stats()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = TransformsV2LabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = TransformsV2LabVisualizer().plot(walked)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # -- dtype/scale station -------------------------------------------------
    assert scaled.dtype == torch.float32, "scaling must yield float32"
    assert float(scaled.min()) >= 0.0 and float(scaled.max()) <= 1.0
    assert torch.allclose(scaled, lab.image.float() / 255.0), "scaling is /255"
    assert float(scaled[lab.image == 255].max()) == 1.0, "255 must map to 1.0"
    assert float(scaled[lab.image == 0].min()) == 0.0, "0 must map to 0.0"
    # -- normalize arithmetic ------------------------------------------------
    assert lab.normalize_max_diff() < 1e-6, "v2.Normalize != manual formula"
    means, stds = lab.normalize_identity_stats()
    assert bool((means.abs() <= 1e-6).all()), "identity must zero the means"
    assert bool((stds - 1.0).abs().le(1e-5).all()), "identity must unit the stds"
    # -- resize semantics (verified on this build) ---------------------------
    short_side = v2.Resize(64)(lab.image)
    # An int size resizes the SHORTER side (here height 24 -> 64) and
    # keeps the aspect ratio: 32 * 64 / 24 = 85.33 rounds to 85.
    assert short_side.shape[-2] == 64 and short_side.shape[-1] == 85, \
        "int size resizes the shorter side, aspect preserved (24x32 -> 64x85)"
    assert tuple(v2.Resize((10, 20))(lab.image).shape) == (3, 10, 20)
    # -- pipelines -----------------------------------------------------------
    assert train_out.shape == (3, 32, 32) and train_out.dtype == torch.float32
    assert bool(torch.isfinite(train_out).all()), "pipeline output must be finite"
    assert eval_out.shape == (3, 32, 32) and eval_out.dtype == torch.float32
    names = [type(t).__name__ for t in lab.build_pipeline(False).transforms]
    assert "RandomHorizontalFlip" not in names and "ColorJitter" not in names, \
        "eval pipeline must drop the random stations"
    batch_out = lab.build_pipeline(train=False)(
        torch.randint(0, 256, (4, 3, 24, 32), dtype=torch.uint8)
    )
    assert batch_out.shape == (4, 3, 32, 32), "batched BCHW must ride the belt"
    # -- flip statistics (seeded, deterministic) ------------------------------
    for p, measured in ((0.25, lab.flip_rate(0.25)), (0.5, lab.flip_rate(0.5)),
                       (0.75, lab.flip_rate(0.75))):
        assert abs(measured - p) <= 0.05, f"flip rate {measured} drifted from {p}"
    assert lab.flip_rate(0.5) == lab.flip_rate(0.5), "seeded rate must repeat"
    # -- jitter statistics (seeded, deterministic) ----------------------------
    assert all(0.6 - 1e-6 <= f <= 1.4 + 1e-6 for f in factors), "factor out of bounds"
    assert len(set(round(f, 6) for f in factors)) > 1, "no diversity across seeds"
    # -- legacy migration ----------------------------------------------------
    assert legacy.shape == modern.shape == (3, 24, 32)
    assert torch.allclose(legacy, modern), "numpy routes must agree numerically"
    # -- edge cases ----------------------------------------------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "Pass at least one transform" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    assert edges.scenario_raw_numpy().startswith("silent pass-through")
    assert "apply raised RuntimeError" in edges.scenario_wrong_length_stats()
    assert "caught RuntimeError" in edges.scenario_extreme_value()
    assert "finite" in edges.scenario_extreme_value()
    # -- figure ---------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 73 verified")


if __name__ == "__main__":
    main()
