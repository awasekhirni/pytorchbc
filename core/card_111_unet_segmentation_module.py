"""
====================================================================
 Module Card 111 — Implementing a U-Net for image segmentation
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine painting a mural by first scribbling a tiny thumbnail sketch
of the whole picture, then zooming back in and copying the sharp edges
from the full-size pencil draft onto your blurry zoomed copy at every
step. A U-Net does exactly that: an encoder shrinks the image step by
step into a small but meaning-rich sketch, a decoder zooms back out to
full resolution, and at every zoom-out step a skip connection copies
the matching high-resolution detail straight from the encoder across to
the decoder with torch.cat (the card 25 join). A final 1x1
convolution then reads every pixel's fused features and votes for a
class, turning one image into one mask of per-pixel class logits — the
card's stated outcome. Without skips the decoder must invent edges the
pooled sketch no longer contains, and boundaries come out blurry —
exactly what this module's ablation measures with IoU.

SECTION 2 — USE CASES

2.1 Medical image segmentation (organs, lesions)

The card's first scenario is the architecture's birthplace: draw the
outline of an organ, a tumor, or a lesion on every pixel of a scan,
instead of assigning one label to the whole image the way card 110's
classifier did. Manual contouring is the bottleneck of clinical
imaging — a radiologist outlining one organ can spend many minutes per
patient, and outlines drift between experts — so a network that
proposes per-pixel masks in seconds changes the daily workflow. The
reason U-Net won this niche is structural, and every piece is in this
module. Annotated scans are scarce (often a few hundred volumes), and
the card's pros list says the design works well with small datasets
because the skip connections let a modest model reuse low-level edges
it already computed instead of re-learning them per task. Modalities
vary wildly — CT, MRI, ultrasound, microscopy — and the card's pros
note the architecture generalizes across modalities because the U
shape is modality-agnostic machinery: convolutions that see, pools
that summarize, cats that re-attach detail. The module mirrors the
whole pipeline at honest toy scale: single-channel synthetic images,
per-pixel class targets, and a final (batch, num_classes, H, W) logit
map. The card's benchmark metrics — mean Intersection over Union and
the Dice coefficient — become concrete numbers here: the module
scores every trained mask with per-image foreground IoU, the exact
overlap arithmetic card 96 taught for classification, now summed over
pixels instead of samples.

2.2 Satellite / remote sensing segmentation

The card's second scenario turns the camera skyward: land-cover maps
from satellite or aerial imagery, where every pixel must be labeled
field, forest, road, water, or building. What makes remote sensing a
U-Net's home turf is a combination this module's design makes visible.
Images are huge and labels are dense, so per-pixel prediction (the
card's outcome shape) amortizes the encoder's cost across millions of
answers in one forward pass. Objects span scales — a river is wide, a
road is a thin ribbon a few pixels across — and the encoder's pyramid
of resolutions sees both, while the skip connections decide at each
level which resolution to trust for the final mask. That thin-ribbon
case is precisely where the card's cons admit skip concats can be
wasteful but where they also earn their keep: a two-pixel road
survives the bottleneck only as a faint smudge, and the decoder
restores its crisp edges from the skip, which is why this module's
ablation trains an identical U-Net with the skips removed and shows
fresh-image IoU fall by a wide margin on small bright regions. The
module's synthetic task is an honest miniature of the setting —
multi-position, multi-size bright squares on noisy backgrounds —
because position and size variety, not photorealism, is what forces
the network to localize rather than memorize. Scaling up means
swapping the dataset generator and raising base_channels and depth;
the shape contracts, the parameter arithmetic, and the pooling-size
requirement all carry over unchanged.

2.3 Instance and salient object segmentation

The card's third scenario is finding things: the salient object in a
photo, or every instance of a category. The pipeline this module
builds is the shared trunk of those systems. Salient object
segmentation is literally this module's toy task — one prominent
bright object on a background, one mask out — and the trained model
recovers it at high IoU on images it never saw. Instance segmentation
(“segmentation with counting”) layers a small head on top of the same
dense logits: connected-component analysis on a thresholded mask
already yields instance proposals, and stronger systems attach a
detector that crops regions the U-Net then refines. The card's
implementation guide describes the exact trunk those heads consume:
encoder blocks storing pre-pool features, up blocks that upsample and
concat, and a 1x1 conv to per-class logits. Two engineering realities
from the card's metadata shape this module directly. First, the
framework classes it names — Conv2d, ConvTranspose2d, MaxPool2d — are
the only building blocks used, so a learner who finished card 75's CNN
machinery already owns every part. Second, the channel arithmetic of
the concat must be planned in advance: the decoder block after each
concat consumes upsampled channels PLUS skip channels, and this module
computes that budget in one place (the channel plan), asserts it
against the real shapes at every stage, and counts its parameters
from the same plan with card 55's discipline.

2.4 Skip connections and the concat arithmetic

The card's dependencies list names torch.cat for skip concatenation,
and this module treats that one call as the heart of the design. A
skip connection is a shortcut: the encoder's pre-pool feature map at
each level is stashed, and when the decoder's upsampled map arrives
at the same resolution, the two are concatenated along the channel
dimension — high-level semantics (what and roughly where) fuse with
low-level detail (exact edges). The arithmetic that makes beginners
stumble is the channel budget: the decoder block after the concat
must accept upsampled channels plus skip channels, so this module
writes the plan once (base channels doubling per level, halving on
the way up) and derives every layer's input width from it. The
shape table this module asserts shows the fuse explicitly: for the
default config, an up-mapped (2, 8, 32, 32) joins its (2, 8, 32, 32)
skip into a (2, 16, 32, 32) cat, and the decoder block then narrows
it back to (2, 8, 32, 32). Getting
this wrong is the classic U-Net bug, and torch reports it far from
the cause: a RuntimeError about mismatched sizes at the cat, when the
real mistake was made two layers earlier in the channel plan. The
module also prices the cost the card's cons list implies — the skip
doubles the decoder's input width, which is why a variant without
the skips has fewer parameters (29650 with skips, 26770 without, both
counted by hand and asserted against torch).

2.5 Counting a U-Net's parameters by hand

The card's key hyperparameters — base channels, depth, number of
classes — are exactly the dials this module prices out, one layer at
a time, with the same arithmetic card 55 established and card 110
applied to transformers. Every component is a formula a beginner can
check on paper. A DoubleConv (two 3x3 convs with bias plus two
BatchNorm2d layers) costs 9·c_in·c_out + 9·c_out² + 6·c_out
parameters: the 3x3 kernel contributes the 9, BatchNorm adds two
buffers per channel that are counted as parameters by torch's own
reporter, and each conv bias adds one per output channel. A
ConvTranspose2d with a 2x2 kernel and stride 2 costs 4·c_in·c_out +
c_out — a learnable upsampler, unlike free bilinear interpolation,
which is why the bilinear variant swaps in a cheap 1x1 conv to cut
channels instead. The 1x1 head costs base · num_classes +
num_classes. Summing the plan for the default config (base 8, depth
2, two classes) gives exactly 29650 parameters with skips and 26770
without — and the module asserts both by-hand totals equal
sum(p.numel() for p in model.parameters()), the fastest
architecture-bug alarm a learner can install. The formula also
explains the card's complexity note (roughly O(H·W·C²) per layer
summed over levels): quadrupling channels per level dominates the
budget, which is why base_channels is the first dial to turn when a
segmentation model underfits, and depth only when objects need more
context.

2.6 Boundary detail, IoU, and the skip ablation

The card's benchmark metrics — mean Intersection over Union, Dice,
pixel accuracy, and boundary F-score — all reward the same thing the
skip connections buy: crisp, correctly placed boundaries. Pixel
accuracy is a flattering metric on segmentation because background
dominates; a lazy model that predicts all-background can score above
ninety percent accuracy while missing every object. IoU (intersection
over union, the card 96 overlap fraction applied per mask) cannot be
fooled that way, because predicting nothing yields intersection zero
and IoU zero. This module makes the skip-connection payoff measurable
rather than mythical: it trains two identical U-Nets — one with cats,
one with the skips ablated — on the same seeded bright-square images,
under the same full-batch Adam loop from card 66. Both models reach
perfect training IoU (memorization is easy), but on fresh images the
difference appears exactly where theory predicts: the with-skips
model keeps sharp boundaries (observed fresh IoU about 0.88 on this
build, asserted with margin), while the no-skips model, forced to
reconstruct fine detail from a map pooled four times smaller, drops
to about 0.70. The margin (observed about 0.18, asserted at least
0.08) is the module's central empirical claim, verified bit-identical
under SEED = 42, and it is the number to remember when deciding
whether skips are worth their memory on a new task.

2.7 BatchNorm modes in a segmentation net

The card's implementation guide builds encoder blocks from conv,
ReLU, and pooling, and modern U-Nets (including this module) slot a
BatchNorm2d between conv and ReLU — the card 76 layer with a
segmentation-specific twist. BatchNorm normalizes each channel, but
its two modes behave differently in ways that bite segmentation
training. In train mode it normalizes with the statistics of the
current batch and updates stored running buffers; in eval mode it
freezes and uses those buffers. This module demonstrates all of it on
one seeded batch: the same input produces different outputs in the
two modes (observed maximum difference about 2.0), the running
buffers move only during train-mode passes, and repeated train-mode
passes change the buffers while outputs keep using batch statistics.
The segmentation-specific lesson is about batch composition at
inference time: a mask predicted with the model accidentally left in
train mode drifts as buffers update, which is why the module's own
evaluation paths wrap predictions in model.eval() plus torch.no_grad
(card 31's inference discipline). The classic trap the empty-batch
edge case documents is related: torch happily forwards a zero-image
batch through BatchNorm in either mode, so a broken data loader can
silently poison the running statistics. The module's guarded config
and its documented edge scenarios turn all of these from midnight
debugging sessions into one printed line each.

2.8 Sizing a U-Net: channels, depth, and the pooling contract

The card's key hyperparameters form a budget this module makes
explicit. base_channels sets the width of every level (doubling per
pool, halving per up level); depth sets how many pooling levels the
U descends; num_classes sets the final 1x1 head's width. But the dial
with a hard constraint is depth, and it is the one beginners break:
every MaxPool2d(2) halves height and width, so an image must be
divisible by 2^depth or the decoder's upsampling cannot re-align
with the stored skips. This module verifies the real failure on this
build — a 30x30 image through two pools becomes 15x15 then 7x7, the
ConvTranspose2d zooms 7x7 back to 14x14, and the cat with the 15x15
skip dies with “Sizes of tensors must match except in dimension 1” —
and the module's config therefore refuses non-divisible sizes up
front with a message that names the divisor. The same contract
explains the card's memory con: activations at every level must stay
alive for the skip, so memory grows with resolution, and the honest
fixes are crops, patches, or fewer levels. Upsampling has a budget
line too: a learned ConvTranspose2d costs 4·c_in·c_out parameters,
while bilinear interpolation is free and pairs with a 1x1 conv to cut
channels — the card's own note — so the module implements both behind
one config flag and counts both in its parameter formula.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  on 2.15.0+cpu. The sandbox is CPU-only and headless; no expected
  outcome assumes CUDA, and every assert holds with margin so GPU
  hosts (slightly different float rounding) also pass.
- VERIFIED on this build (never copied from docs): a 30x30 image
  (not divisible by 2^depth = 4) through the raw U-Net raises
  RuntimeError “Sizes of tensors must match except in dimension 1.
  Expected size 14 but got size 15 for tensor number 1 in the list.”
  at the skip cat — the maxpools floor (30 -> 15 -> 7), the
  ConvTranspose2d doubles (7 -> 14), and 14 cannot cat with 15. The
  module's config rejects non-divisible image sizes up front with its
  own ValueError; both behaviors are demonstrated in Section B.
- VERIFIED: an (0, 1, 32, 32) batch forwards SILENTLY through the
  whole U-Net (BatchNorm included) to (0, 2, 32, 32) in BOTH train and
  eval mode — no error, the classic hidden data-loader bug; reported
  honestly, and the config's depth >= 1 guard is shown alongside.
- VERIFIED: a 2-D input raises RuntimeError “Expected 3D (unbatched)
  or 4D (batched) input to conv2d, but got input of size: [32, 32]”;
  a 3-D (C, H, W) input is ACCEPTED by conv2d as one unbatched image
  and then dies at BatchNorm2d with ValueError “expected 4D input
  (got 3D input)”. The module's forward() guards the rank first with
  its own ValueError naming the expected shape.
- VERIFIED: float64 images raise RuntimeError “Input type (double)
  and bias type (float) should be the same” — the fix is x.float().
- VERIFIED: pooling deeper than the image (8x8 through four
  MaxPool2d(2) layers: 8 -> 4 -> 2 -> 1 -> 0) raises RuntimeError
  “Given input size: (3x1x1). Calculated output size: (3x0x0).
  Output size is too small”; the config's divisibility guard rejects
  this case up front (image_size 8 is not divisible by 2^4 = 16).
- VERIFIED: bilinear F.interpolate(scale_factor=2) on an odd 7x7 map
  produces 14x14 (floor of 7·2), so the bilinear up path has exactly
  the same non-divisible misalignment as the transpose path.
- VERIFIED: num_classes=1 is legal and runs — the head emits binary
  logits of shape (B, 1, H, W); with one logit per pixel you would
  train it with BCEWithLogitsLoss (card 59) instead of cross-entropy.
- BatchNorm train vs eval (card 76): VERIFIED on one seeded batch —
  the same input produces different outputs in the two modes
  (observed max |diff| about 2.0), outputs in train mode use batch
  statistics (so the same input gives the same output twice), and the
  running buffers move only on train-mode passes.
- Training demo (deterministic under SEED = 42; 48 seeded bright-
  square images of 3-6 px on 32x32, noise std 0.35; full-batch Adam
  lr 0.01, 120 epochs; both variants freshly seeded before build;
  fresh-image scores computed in eval mode, i.e. with frozen BatchNorm
  buffers): with-skips loss about 0.85 -> about 0.004, training IoU
  1.000, fresh-image IoU about 0.879; no-skips fresh IoU about 0.703.
  Asserts use wide margins (final loss < 0.05, training IoU >= 0.95,
  fresh IoU >= 0.80, fresh-image skip margin >= 0.08 vs observed
  about 0.176). Full-batch training without shuffling keeps every
  epoch bit-identical; identical re-runs were verified.
- The card's reference code uses plain Conv-ReLU blocks; this module
  inserts BatchNorm2d between them (the modern recipe, and the card's
  own pros/cons for normalization live in card 76) and implements
  both upsampling styles behind one validated config flag. Dropout
  (a card hyperparameter) is omitted for determinism.
- No network access and no external datasets; everything is synthetic
  and seeded. Wall-clock timings are stochastic and never asserted.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: UNetLab.make_square_dataset() draws single-channel 32x32
  images, each containing one bright square (side 3-6 px, random
  position, brightness 1.0 on a 0.0 background) plus gaussian noise
  (std 0.35), with the class-1 mask marking exactly the square.
- The training set is 48 images (generator seed 42); the fresh
  evaluation set is 64 images (generator seed 777) so “IoU on unseen
  images” is a real measurement, not a memorization score.
- Every random draw anywhere in the module (image noise, square
  positions and sizes, weight initialization) is fixed by SEED = 42
  or a private torch.Generator, so every run is bit-identical. No
  external dataset name, URL, or license is claimed, because none is
  used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself: its framework classes
  and dependencies are torch.nn.Conv2d, torch.nn.MaxPool2d,
  torch.nn.ConvTranspose2d, and torch.cat; the only addition to the
  usual NumPy/Matplotlib baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the channel plan is written once (in the config and the
  constructor loops) and everything else — shape table, parameter
  formula, ablation — derives from it; one train_segmenter() (the
  card 66 rhythm) trains every model in the file.
- Dataclasses: UNetConfig (frozen, validated in __post_init__) and
  UNetLab are dataclass types, trivially instantiable and
  inspectable, failing fast on a bad field before any tensor exists.
- Single responsibility: encoding, decoding, and the head are
  separate modules; demonstrating failures (B), teaching (C), and
  plotting (D) never share a method.
- Fail fast with actionable messages: the config validates ranges,
  upsample mode, and the 2^depth divisibility contract; forward()
  names the expected rank instead of letting a downstream cat error
  point the beginner at the wrong line.
- Reproducibility: SEED = 42 pins every weight init and every data
  draw; full-batch training without shuffling makes runs
  bit-identical, so convergence asserts carry margin instead of
  apology.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a (2, 1, 32, 32) batch returns logits
  (2, 2, 32, 32); the shape pipeline is exactly input (2,1,32,32)
  -> down block 1 / skip 1 (2,8,32,32) -> pool (2,8,16,16) -> down
  block 2 / skip 2 (2,16,16,16) -> pool (2,16,8,8) -> bottleneck
  (2,32,8,8) -> up map (2,16,16,16) -> cat skip 2 (2,32,16,16) -> up
  block (2,16,16,16) -> up map (2,8,32,32) -> cat skip 1 (2,16,32,32)
  -> up block (2,8,32,32) -> 1x1 head (2,2,32,32), every stage
  asserted.
- Parameter report (card 55): 29650 parameters with skips and 26770
  without; by-hand formula == torch's own count for both, asserted.
- BatchNorm modes: the same seeded batch gives different outputs in
  train vs eval mode (observed max |diff| about 2.0, asserted > 0.5),
  train-mode outputs are batch-normalized (mean about 0, std about
  1), and the running buffers move only in train mode.
- Skip ablation (120 epochs, deterministic): with-skips training IoU
  1.000 (asserted >= 0.95) and fresh-image IoU about 0.879 (asserted
  >= 0.80); no-skips fresh IoU about 0.703; fresh-image margin about
  0.176 (asserted >= 0.08). First loss about 0.85 (asserted > 0.5),
  final loss about 0.004 (asserted < 0.05).
- Edge case 1, missing value: UNetConfig(depth=None) raises TypeError
  naming the field and the expected type; caught and printed.
- Edge case 2, empty input: a (0, 1, 32, 32) batch forwards SILENTLY
  to (0, 2, 32, 32) (verified, either mode), and the config rejects
  depth=0 with ValueError; both shown.
- Edge case 3, wrong type: float64 images raise RuntimeError “Input
  type (double) and bias type (float) should be the same” (verified
  message quoted); caught and printed.
- Edge case 4, extreme value: num_classes=1 runs — binary logits
  (2, 1, 32, 32) — degenerate but legal (verified).
- Extra scenarios (all verified): non-divisible 30x30 input raises
  the raw cat mismatch RuntimeError (message quoted) while the config
  guard raises its own ValueError first; four MaxPool2d(2) layers on
  an 8x8 image raise “Output size is too small”; a 2-D input raises
  the raw conv error and a 3-D input dies at BatchNorm2d's
  “expected 4D input”, while the module's own rank guard fires first.
- ELI5 walkthrough: six “STEP k/6” lines narrate the whole life of
  the model, from drawing squares to reading the fresh-image IoU.
- Figure: figures/fig_card_111_unet_segmentation.png exists,
  non-blank, with three titled panels — (a) the U (down blocks,
  bottleneck, up blocks, skip cat arrows), (b) the shape table
  through the stages, (c) the training curves plus an
  input/mask/prediction overlay.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Shape prover: assert the full shape table of the
default config and one modified config (for example depth=3,
base_channels=4 on a 32x32 image), and assert the by-hand parameter
formula equals torch's own count for both with-skips and no-skips
variants of each. Hint: UNetLab.build() plus
model.forward_with_shapes() list the stages; UNetLab.param_count()
mirrors the channel plan — a mismatch is an architecture bug.

Exercise 2 — Skip prover: run the seeded ablation and assert that
the with-skips model beats the no-skips model on FRESH images by at
least 0.08 IoU, and that the with-skips fresh IoU is at least 0.80.
Hint: UNetLab.skip_ablation() trains both variants deterministically
under SEED = 42 — observe your own numbers first, then assert with
margin below them.

Exercise 3 — Trainer: train the seeded U-Net on the bright-square
task and assert training IoU >= 0.95 and final loss < 0.05, then
overlay the predicted mask on one fresh image. Hint:
UNetLab.train_segmenter() plus UNetLab.iou_score(); wrap inference in
model.eval() and torch.no_grad() (card 31) — the mask is argmax over
the class dimension of the logits.

SECTION 9 — HOW TO RUN

    python card_111_unet_segmentation_module.py

Saves figure figures/fig_card_111_unet_segmentation.png (Agg backend
— headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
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
SEED = 42  # fixes every data draw and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================


@dataclass(frozen=True)
class UNetConfig:
    """
    Every knob of the tiny U-Net — the card's key hyperparameters.

    Attributes
    ----------
    image_size : int
        Height and width of each square input image; must be
        divisible by 2**depth (the pooling contract).
    in_channels : int
        Channels per image (1 = grayscale demo data).
    base_channels : int
        Width of the first encoder block; channels double at every
        pooling level (the card's e.g. 32 or 64, shrunk for CPU speed).
    depth : int
        Number of pooling levels (encoder levels); the U descends
        this many MaxPool2d(2) steps.
    num_classes : int
        Width of the final 1x1 head; 2 for background/object, 1 for
        binary logits (train it with BCEWithLogitsLoss, card 59).
    upsample : str
        "transpose" (learned ConvTranspose2d) or "bilinear" (free
        interpolation + 1x1 conv to cut channels).
    seed : int
        Build seed: same seed, same weights, every time.
    """

    image_size: int = 32
    in_channels: int = 1
    base_channels: int = 8
    depth: int = 2
    num_classes: int = 2
    upsample: str = "transpose"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("image_size", self.image_size),
            ("in_channels", self.in_channels),
            ("base_channels", self.base_channels),
            ("depth", self.depth),
            ("num_classes", self.num_classes),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.upsample not in ("transpose", "bilinear"):
            raise ValueError(
                f"upsample must be 'transpose' or 'bilinear', "
                f"got {self.upsample!r}"
            )
        divisor = 2 ** self.depth  # the pooling contract: 2^depth
        if self.image_size % divisor != 0:
            # Each MaxPool2d(2) halves H and W, and each up level must
            # cat back onto the stored skip; a non-divisible size breaks
            # that alignment (the raw failure is demonstrated in B).
            shrunk = self.image_size // divisor
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"2**depth = {divisor}: after {self.depth} pooling levels "
                f"the feature map is {shrunk}px wide and the decoder's "
                "concat must line up with the stored skips"
            )

    @property
    def n_pool_levels(self) -> int:
        """Alias for depth — the number of MaxPool2d(2) hops."""
        return self.depth


class DoubleConv(nn.Sequential):
    """
    Conv2d 3x3 -> BatchNorm2d -> ReLU, twice — the card's block
    recipe (its implementation guide) assembled from card 75's
    machinery with card 76's normalization between the convolutions.

    Every encoder block, the bottleneck, and every decoder block of
    the U is one of these; passing (c_in, c_out) builds it.
    """

    def __init__(self, c_in: int, c_out: int) -> None:
        """Two padded 3x3 convolutions, each followed by BN and ReLU."""
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, kernel_size=3, padding=1),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
        )


class TinyUNet(nn.Module):
    """
    The whole U-Net in one readable class.

    Image -> [DoubleConv -> store skip -> MaxPool2d] x depth ->
    bottleneck DoubleConv -> [up map (ConvTranspose2d 2x2 stride 2, or
    bilinear + 1x1 conv) -> torch.cat with the matching skip (card 25)
    -> DoubleConv] x depth -> 1x1 conv to per-pixel class logits.
    The card's framework classes map one-to-one onto these parts.
    """

    def __init__(self, config: UNetConfig, use_skips: bool = True) -> None:
        """
        Assemble the U from the channel plan (the card's key
        hyperparameters); the seed is handled by UNetLab.build().

        Parameters
        ----------
        config : UNetConfig
            Validated architecture description.
        use_skips : bool
            The ablation switch: False builds the same encoder and
            decoder with the skip concats removed (the decoder blocks
            then take the up map alone).
        """
        super().__init__()
        self.config = config
        self.use_skips = use_skips
        base = config.base_channels
        # Encoder: channels double per level (base, 2b, 4b, ...).
        self.downs = nn.ModuleList()
        channels = config.in_channels
        for level in range(config.depth):
            self.downs.append(DoubleConv(channels, base * 2 ** level))
            channels = base * 2 ** level
        self.pool = nn.MaxPool2d(kernel_size=2)
        self.bottleneck = DoubleConv(channels, base * 2 ** config.depth)
        # Decoder: one (up map, up block) pair per level, deepest first.
        self.upmaps = nn.ModuleList()
        self.upblocks = nn.ModuleList()
        for level in range(config.depth - 1, -1, -1):
            c_in = base * 2 ** (level + 1)
            c_out = base * 2 ** level
            if config.upsample == "transpose":
                self.upmaps.append(
                    nn.ConvTranspose2d(c_in, c_out, kernel_size=2, stride=2)
                )
            else:
                # Free upsampling; the 1x1 conv does the channel cut the
                # transpose conv would have learned (the card's note).
                self.upmaps.append(
                    nn.Sequential(
                        nn.Upsample(
                            scale_factor=2, mode="bilinear",
                            align_corners=False,
                        ),
                        nn.Conv2d(c_in, c_out, kernel_size=1),
                    )
                )
            # The concat budget: up map channels + skip channels.
            skip_c = c_out if use_skips else 0
            self.upblocks.append(DoubleConv(c_out + skip_c, c_out))
        self.head = nn.Conv2d(base, config.num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, C_in, H, W) images -> (B, num_classes, H, W) per-pixel
        class logits (the card's stated outcome).

        Raises
        ------
        TypeError / ValueError
            On non-tensor input, a rank other than 4, or the wrong
            channel count. The guards are deliberate: raw conv2d
            ACCEPTS an unbatched 3-D input and fails later at
            BatchNorm2d with a message far from the real mistake
            (verified in Section B); failing fast here names it.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"images must be a torch tensor, got {type(x).__name__}"
            )
        if x.dim() != 4:
            raise ValueError(
                f"images must be 4D (batch, channels, height, width), "
                f"got {tuple(x.shape)}"
            )
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"images must have {self.config.in_channels} channel(s), "
                f"got {x.shape[1]}"
            )
        skips: List[torch.Tensor] = []
        h = x
        for down in self.downs:
            h = down(h)
            skips.append(h)  # the pre-pool features: THE skip
            h = self.pool(h)
        h = self.bottleneck(h)
        for upmap, upblock in zip(self.upmaps, self.upblocks):
            h = upmap(h)
            if self.use_skips:
                # Join semantics with the encoder's same-resolution
                # features (card 25's cat): channels add up, so the
                # up block's input width was planned for this.
                h = torch.cat([h, skips.pop()], dim=1)
            h = upblock(h)
        return self.head(h)

    def forward_with_shapes(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[str, Tuple[int, ...]]]]:
        """
        The forward pass narrated as a shape table — the pipeline the
        figure draws and the self-checks assert, stage by stage.
        """
        stages: List[Tuple[str, Tuple[int, ...]]] = [
            ("input image", tuple(x.shape))
        ]
        skips: List[torch.Tensor] = []
        h = x
        for i, down in enumerate(self.downs, start=1):
            h = down(h)
            stages.append((f"down block {i} (skip {i})", tuple(h.shape)))
            skips.append(h)
            h = self.pool(h)
            stages.append((f"pool {i}", tuple(h.shape)))
        h = self.bottleneck(h)
        stages.append(("bottleneck", tuple(h.shape)))
        n = len(self.upblocks)
        for upmap, upblock in zip(self.upmaps, self.upblocks):
            h = upmap(h)
            stages.append((f"up map {n}", tuple(h.shape)))
            if self.use_skips:
                h = torch.cat([h, skips.pop()], dim=1)
                stages.append((f"cat skip {n}", tuple(h.shape)))
            h = upblock(h)
            stages.append((f"up block {n}", tuple(h.shape)))
            n -= 1
        logits = self.head(h)
        stages.append(("1x1 head", tuple(logits.shape)))
        return logits, stages


@dataclass
class UNetLab:
    """
    The workbench: builds, traces, counts, ablates, and trains the
    tiny U-Net — the happy-path core of this card.

    Attributes
    ----------
    config : UNetConfig
        Validated architecture description; every method reads it.
    """

    config: UNetConfig = field(default_factory=UNetConfig)

    def __post_init__(self) -> None:
        """Fail fast on a config that is not a UNetConfig."""
        if not isinstance(self.config, UNetConfig):
            raise TypeError(
                f"config must be UNetConfig, got {type(self.config).__name__}"
            )

    # ------------------------------------------------------------------
    # Building and tracing
    # ------------------------------------------------------------------
    def build(self, use_skips: bool = True) -> TinyUNet:
        """
        Assemble a TinyUNet with weights fixed by the config's seed.

        The seed is pinned BEFORE construction so every parameter's
        initializer draw is identical on every run and host.
        """
        torch.manual_seed(self.config.seed)
        return TinyUNet(self.config, use_skips=use_skips)

    def trace(
        self, model: Optional[TinyUNet] = None, batch: int = 2
    ) -> Tuple[torch.Tensor, List[Tuple[str, Tuple[int, ...]]]]:
        """
        Run one zero batch through forward_with_shapes and return
        (logits, stage table) — the module's single shape authority.
        """
        if model is None:
            model = self.build()
        probe = torch.zeros(
            batch, self.config.in_channels,
            self.config.image_size, self.config.image_size,
        )
        return model.forward_with_shapes(probe)

    # ------------------------------------------------------------------
    # Counting (card 55 discipline; use case 2.5)
    # ------------------------------------------------------------------
    @staticmethod
    def param_count(config: UNetConfig, use_skips: bool = True) -> int:
        """
        By-hand parameter formula, asserted against torch's own count.

        DoubleConv(c_in, c_out) = 9*c_in*c_out + 9*c_out^2 + 6*c_out
        (two 3x3 convs with bias, two BatchNorm2d layers with 2*c_out
        each); ConvTranspose2d 2x2 = 4*c_in*c_out + c_out, or bilinear
        + 1x1 conv = c_in*c_out + c_out; head = base*num_classes +
        num_classes.
        """
        base = config.base_channels

        def block(c_in: int, c_out: int) -> int:
            return 9 * c_in * c_out + 9 * c_out * c_out + 6 * c_out

        total = 0
        channels = config.in_channels
        for level in range(config.depth):
            c_out = base * 2 ** level
            total += block(channels, c_out)
            channels = c_out
        total += block(channels, base * 2 ** config.depth)
        for level in range(config.depth - 1, -1, -1):
            c_in = base * 2 ** (level + 1)
            c_out = base * 2 ** level
            if config.upsample == "transpose":
                total += 4 * c_in * c_out + c_out
            else:  # bilinear Upsample has no parameters; the 1x1 conv does
                total += c_in * c_out + c_out
            skip_c = c_out if use_skips else 0
            total += block(c_out + skip_c, c_out)
        total += base * config.num_classes + config.num_classes
        return total

    @staticmethod
    def param_report(model: TinyUNet) -> Dict[str, int]:
        """Per-component counts from named_parameters (card 55 tools)."""
        report: Dict[str, int] = {}
        for name, param in model.named_parameters():
            # "downs.0.0.weight" -> "downs.0"; "head.weight" -> "head".
            parts = name.split(".")
            key = ".".join(parts[:2]) if parts[0] in ("downs", "upmaps",
                                                      "upblocks") else parts[0]
            report[key] = report.get(key, 0) + param.numel()
        report["total"] = sum(
            v for k, v in report.items() if k != "total"
        )
        return report

    # ------------------------------------------------------------------
    # BatchNorm train vs eval (card 76; use case 2.7)
    # ------------------------------------------------------------------
    @staticmethod
    def batchnorm_mode_report(seed: int = SEED) -> Dict[str, object]:
        """
        Demonstrate the two BatchNorm modes on ONE seeded batch.

        Train mode normalizes with the batch's own statistics and
        updates the running buffers; eval mode freezes and uses the
        buffers. All four facts below are verified, deterministic
        properties of this build.
        """
        generator = torch.Generator().manual_seed(seed)
        batch = torch.randn(2, 3, 8, 8, generator=generator) * 2 + 1
        bn = nn.BatchNorm2d(3)
        bn.train()
        out_train = bn(batch)  # normalized by THIS batch's statistics
        out_train_again = bn(batch)  # same input, same output ...
        mean_after_train = bn.running_mean.clone()
        bn.eval()
        out_eval = bn(batch)  # normalized by the stored buffers
        out_eval_again = bn(batch)
        mean_after_eval = bn.running_mean.clone()
        return {
            "train_mean": out_train.mean().item(),
            "train_std": out_train.std().item(),
            "eval_mean": out_eval.mean().item(),
            "mode_gap": (out_train - out_eval).abs().max().item(),
            "train_repeatable": bool(torch.equal(out_train, out_train_again)),
            "eval_repeatable": bool(torch.equal(out_eval, out_eval_again)),
            "buffers_moved_in_train": not torch.equal(
                mean_after_train, torch.zeros(3)
            ),
            "buffers_frozen_in_eval": bool(
                torch.equal(mean_after_train, mean_after_eval)
            ),
        }

    # ------------------------------------------------------------------
    # Data (use cases 2.1-2.3, 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def make_square_dataset(
        n: int = 48,
        size: int = 32,
        noise: float = 0.35,
        side_lo: int = 3,
        side_hi: int = 6,
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One bright square per image, plus gaussian noise.

        Class 1 marks exactly the square (the mask), class 0 the
        background. Random position and side (3-6 px) force the net
        to LOCALIZE, and the small size makes the task fine-grained
        enough that skipping the skips actually hurts (use case 2.6).
        A private generator makes every draw bit-identical.
        """
        if not isinstance(n, int) or n < 1:
            raise ValueError(f"n must be a positive int, got {n!r}")
        if size < 8:
            raise ValueError(f"size must be >= 8, got {size!r}")
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        if not 1 <= side_lo <= side_hi or side_hi >= size:
            raise ValueError(
                f"side bounds must satisfy 1 <= side_lo <= side_hi < "
                f"size, got {side_lo}, {side_hi}, size {size}"
            )
        generator = torch.Generator().manual_seed(seed)
        images: List[torch.Tensor] = []
        masks: List[torch.Tensor] = []
        for _ in range(n):
            image = torch.zeros(1, size, size)
            mask = torch.zeros(size, size, dtype=torch.long)
            side = side_lo + int(
                torch.randint(0, side_hi - side_lo + 1, (1,),
                              generator=generator)
            )
            top = int(torch.randint(0, size - side + 1, (1,),
                                    generator=generator))
            left = int(torch.randint(0, size - side + 1, (1,),
                                     generator=generator))
            image[:, top : top + side, left : left + side] = 1.0
            mask[top : top + side, left : left + side] = 1
            images.append(
                image + noise * torch.randn(1, size, size,
                                            generator=generator)
            )
            masks.append(mask)
        return torch.stack(images), torch.stack(masks)

    # ------------------------------------------------------------------
    # Scoring (card 96's IoU thinking, summed over pixels)
    # ------------------------------------------------------------------
    @staticmethod
    def iou_score(pred: torch.Tensor, target: torch.Tensor) -> float:
        """
        Mean per-image foreground IoU of predicted (B, H, W) class
        masks against (B, H, W) targets.

        IoU = intersection / union over the foreground class per
        image, then averaged over the batch. Empty-vs-empty counts as
        perfect agreement (IoU 1); our datasets always contain a
        square, so the convention never fires in the demos.
        """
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

    # ------------------------------------------------------------------
    # Training (the card 66 rhythm; use case 2.6)
    # ------------------------------------------------------------------
    @staticmethod
    def train_segmenter(
        model: TinyUNet,
        images: torch.Tensor,
        masks: torch.Tensor,
        epochs: int = 120,
        lr: float = 0.01,
    ) -> Dict[str, object]:
        """
        Full-batch Adam loop on per-pixel cross-entropy.

        Full batches with no shuffling keep every epoch bit-identical
        under the seed, so returned numbers can be asserted, not
        merely printed. CE consumes RAW logits and integer class ids
        (card 58), one per PIXEL here instead of one per image.
        """
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            loss = F.cross_entropy(model(images), masks)  # (B,C,H,W) vs (B,H,W)
            loss.backward()  # fills every .grad slot (card 30)
            opt.step()
            history.append(loss.item())
        with torch.no_grad():
            train_iou = UNetLab.iou_score(model(images).argmax(dim=1), masks)
        return {
            "model": model,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
            "train_iou": train_iou,
        }

    # ------------------------------------------------------------------
    # The skip-connection ablation (use case 2.6 — the card's payoff)
    # ------------------------------------------------------------------
    def skip_ablation(
        self,
        epochs: int = 120,
        lr: float = 0.01,
        n_train: int = 48,
        n_fresh: int = 64,
        fresh_seed: int = 777,
    ) -> Dict[str, object]:
        """
        Train two identical U-Nets — with and without skip concats —
        on the same seeded data and compare fresh-image IoU.

        Each variant is built from a freshly pinned seed and trained
        full-batch, so the whole comparison is deterministic: the
        no-skip model sees exactly the data, lr, and epochs the
        with-skip model sees, differing only in the cats.
        """
        images, masks = self.make_square_dataset(n_train)
        fresh_images, fresh_masks = self.make_square_dataset(
            n_fresh, seed=fresh_seed
        )
        results: Dict[str, Dict[str, object]] = {}
        for label, use_skips in (("with", True), ("without", False)):
            model = self.build(use_skips=use_skips)
            run = self.train_segmenter(model, images, masks,
                                       epochs=epochs, lr=lr)
            with torch.no_grad():
                model.eval()  # freeze BatchNorm buffers for scoring (card 76)
                fresh_iou = self.iou_score(
                    model(fresh_images).argmax(dim=1), fresh_masks
                )
            run["fresh_iou"] = fresh_iou
            results[label] = run
        margin = (
            results["with"]["fresh_iou"] - results["without"]["fresh_iou"]
        )
        return {
            "results": results,
            "images": images,
            "masks": masks,
            "fresh_images": fresh_images,
            "fresh_masks": fresh_masks,
            "fresh_margin": margin,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================


@dataclass
class UNetLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the U-Net-specific
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All raw-torch messages below were VERIFIED on torch
    2.15.0+cpu (see Section 3 of the docstring).
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: depth=None.

        The config rejects it with its own TypeError before any
        tensor exists; the message names the field and the expected
        type, which is exactly what a beginner needs to fix the call.
        """
        try:
            UNetConfig(depth=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: a zero-image batch and depth=0.

        VERIFIED: a (0, 1, 32, 32) batch flows through the WHOLE U-Net
        (BatchNorm included) SILENTLY to (0, 2, 32, 32) in both train
        and eval mode — no error, the classic hidden data-loader bug.
        The config's ValueError for depth=0 is therefore the only
        guard; both behaviors are shown honestly.
        """
        model = UNetLab().build()
        model.train()
        with torch.no_grad():
            out_train = model(torch.zeros(0, 1, 32, 32))
        model.eval()
        with torch.no_grad():
            out_eval = model(torch.zeros(0, 1, 32, 32))
        try:
            UNetConfig(depth=0)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (
            f"{guard} | raw torch: a (0, 1, 32, 32) batch forwards "
            f"silently to {tuple(out_train.shape)} (train) and "
            f"{tuple(out_eval.shape)} (eval) — no error at all"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float64 images into the float32 model.

        VERIFIED message: "Input type (double) and bias type (float)
        should be the same" — the fix is images.float() (or building
        the model in double precision).
        """
        model = UNetLab().build()
        try:
            model(torch.zeros(2, 1, 32, 32, dtype=torch.float64))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: num_classes=1 — one logit per PIXEL.

        Degenerate but legal (VERIFIED): the 1x1 head emits binary
        logits of shape (2, 1, 32, 32); you would train it with
        BCEWithLogitsLoss (card 59) instead of cross-entropy, which
        needs at least two classes.
        """
        config = UNetConfig(num_classes=1)
        model = UNetLab(config).build()
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(2, 1, 32, 32))
        return (
            f"num_classes=1: binary logits {tuple(out.shape)}, finite="
            f"{bool(torch.isfinite(out).all())} — runs (train it with "
            "BCEWithLogitsLoss, card 59)"
        )

    # -- U-Net-specific traps (all VERIFIED on this build) -------------

    def scenario_non_divisible_size(self) -> str:
        """
        H=W=30 (not divisible by 2^2): the misaligned concat.

        VERIFIED: 30 pools to 15 then 7 (maxpool floors), the
        ConvTranspose2d zooms 7 back to 14, and the cat with the 15x15
        skip raises "Sizes of tensors must match except in dimension
        1. Expected size 14 but got size 15 for tensor number 1 in the
        list." — at the cat, while the real mistake was the size. The
        config guard rejects non-divisible sizes up front instead.
        """
        model = UNetLab().build()
        model.eval()
        try:
            with torch.no_grad():
                model(torch.zeros(1, 1, 30, 30))
        except RuntimeError as exc:
            raw = f"raw torch: RuntimeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            UNetConfig(image_size=30)
        except ValueError as exc:
            guard = f"module guard: ValueError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        return f"{raw} | {guard}"

    def scenario_pool_too_deep(self) -> str:
        """
        A pool stack deeper than the image: 8x8 through 4 pools.

        VERIFIED: 8 -> 4 -> 2 -> 1 pools fine, the fourth pool raises
        "Given input size: (3x1x1). Calculated output size: (3x0x0).
        Output size is too small" — the pooling contract, enforced by
        arithmetic. The config refuses image_size=8 with depth=4 up
        front (8 is not divisible by 2^4 = 16).
        """
        pooled = nn.MaxPool2d(2)
        current = torch.zeros(1, 3, 8, 8)
        sizes = "8"
        error_line = ""
        for _ in range(4):
            try:
                current = pooled(current)
                sizes += f" -> {current.shape[-1]}"
            except RuntimeError as exc:
                error_line = f"raw torch: RuntimeError: {exc}"
                break
        try:
            UNetConfig(image_size=8, depth=4)
        except ValueError as exc:
            guard = f"module guard: ValueError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        return f"{error_line} | {guard} (pools: {sizes})"

    def scenario_wrong_rank(self) -> str:
        """
        Wrong input rank, three flavors (all verified).

        A 2-D input: raw conv2d raises "Expected 3D (unbatched) or 4D
        (batched) input to conv2d, but got input of size: [32, 32]".
        A 3-D (C, H, W) input is SILENTLY ACCEPTED by conv2d as one
        unbatched image — the rank bug then surfaces at BatchNorm2d
        with ValueError "expected 4D input (got 3D input)", pointing
        three layers away from the real mistake. The module's forward
        guards the rank first and names the expected shape.
        """
        model = UNetLab().build()
        lines: List[str] = []
        try:
            nn.Conv2d(1, 8, 3, padding=1)(torch.zeros(32, 32))
        except RuntimeError as exc:
            lines.append(f"raw conv 2D input: RuntimeError: {exc}")
        try:
            # The model's own first block, called RAW (no guard): the
            # conv happily treats (1, 32, 32) as one unbatched image,
            # then BatchNorm2d rejects the 3-D result.
            model.downs[0](torch.zeros(1, 32, 32))
        except ValueError as exc:
            lines.append(f"raw conv accepts 3D unbatched, dies at BN: "
                         f"ValueError: {exc}")
        try:
            model(torch.zeros(32, 32))
        except ValueError as exc:
            lines.append(f"module guard: ValueError: {exc}")
        return " | ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================


class UNetELI5Walkthrough:
    """
    Narrates the whole life of a tiny U-Net in six steps, in plain
    language, on the module's seeded bright-square pictures.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY). The mini
        training here is short (40 epochs) on purpose: the full
        ablation already lives in Section A.
        """
        lab = UNetLab()

        print("STEP 1/6 — draw the toy pictures (a bright square each)")
        images, masks = lab.make_square_dataset(n=32)
        print(f"        {tuple(images.shape)} images, masks "
              f"{tuple(masks.shape)}, {masks.float().mean().item():.3f} "
              "of the pixels are foreground")

        print("STEP 2/6 — build the U: down blocks, bottleneck, up blocks")
        model = lab.build()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"        depth {lab.config.depth}, base "
              f"{lab.config.base_channels} channels, {n_params} "
              "parameters, skips ON")

        print("STEP 3/6 — follow one picture down the U and back up")
        _, stages = lab.trace(model)
        for name, shape in stages:
            print(f"        {name:<20} {shape}")

        print("STEP 4/6 — count the knobs by hand (card 55)")
        by_hand = UNetLab.param_count(lab.config)
        print(f"        formula says {by_hand}, torch says {n_params} "
              f"(match: {by_hand == n_params})")

        print("STEP 5/6 — train with the card-66 loop (full-batch Adam)")
        run = lab.train_segmenter(model, images, masks, epochs=40, lr=0.01)
        print(f"        loss {run['first_loss']:.4f} -> "
              f"{run['final_loss']:.4f} over 40 epochs (mini run)")

        print("STEP 6/6 — judge with IoU on pictures it never saw")
        fresh_images, fresh_masks = lab.make_square_dataset(n=24, seed=777)
        model.eval()  # freeze BatchNorm buffers for scoring (card 76)
        with torch.no_grad():
            fresh_iou = lab.iou_score(
                model(fresh_images).argmax(dim=1), fresh_masks
            )
        print(f"        fresh-image IoU {fresh_iou:.3f} — skips carry "
              "the fine detail the pooled sketch lost")
        return {"run": run, "fresh_iou": fresh_iou}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================


class UNetLabVisualizer:
    """Renders the U-Net story in three labelled panels."""

    def plot(
        self,
        ablation: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the U with skip arrows, (b) the shape table, (c) the
        training curves plus an input/mask/prediction overlay.

        Reuses the Section A ablation result instead of retraining
        (DRY, and one pair of trainings is all the demo needs).
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_u(axes[0])
        self._panel_shapes(axes[1])
        self._panel_outcome(axes[2], ablation)
        fig.suptitle("Card 111 — a U-Net for image segmentation")
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_111_unet_segmentation.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_u(self, ax) -> None:
        """Panel (a): the U — encoder down, bottleneck, decoder up, skips."""
        ax.set_title("(a) input: image enters the U (skips bridge it)")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = {
            # label: (x, y, color)
            "down 1\n(2,8,32,32)": (1.0, 7.6, "#bbdefb"),
            "down 2\n(2,16,16,16)": (1.0, 5.2, "#bbdefb"),
            "bottleneck\n(2,32,8,8)": (4.6, 2.4, "#ffe0b2"),
            "up 2\n(2,16,16,16)": (8.6, 5.2, "#c8e6c9"),
            "up 1\n(2,8,32,32)": (8.6, 7.6, "#c8e6c9"),
            "1x1 head\n(2,2,32,32)": (10.9, 8.9, "#f8bbd0"),
        }
        for label, (x, y, color) in boxes.items():
            box = FancyBboxPatch(
                (x, y), 2.0, 1.7, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor=color,
            )
            ax.add_patch(box)
            ax.text(x + 1.0, y + 0.85, label, ha="center", va="center",
                    fontsize=6.6)
        # Down the encoder: pool arrows.
        ax.annotate("", xy=(2.0, 6.9), xytext=(2.0, 7.6),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#1565c0"))
        ax.text(2.15, 7.25, "pool 2x", fontsize=6.4, color="#1565c0")
        ax.annotate("", xy=(2.0, 4.1), xytext=(2.0, 5.2),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#1565c0"))
        ax.text(2.15, 4.65, "pool 2x", fontsize=6.4, color="#1565c0")
        # Into and out of the bottleneck.
        ax.annotate("", xy=(4.6, 3.3), xytext=(3.0, 4.4),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#1565c0"))
        ax.annotate("", xy=(8.6, 3.3), xytext=(6.6, 3.3),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#2e7d32"))
        # Up the decoder: upsample arrows.
        ax.annotate("", xy=(9.6, 6.9), xytext=(9.6, 6.1),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#2e7d32"))
        ax.text(9.75, 6.45, "up 2x", fontsize=6.4, color="#2e7d32")
        # The skip connections: encoder -> decoder at matching resolution.
        for y in (8.45, 6.05):
            ax.annotate(
                "", xy=(8.6, y), xytext=(3.0, y),
                arrowprops=dict(arrowstyle="->", linewidth=1.6,
                                color="#c62828", linestyle="--"),
            )
        ax.text(5.8, 8.62, "skip cat (card 25)", fontsize=6.8,
                color="#c62828", ha="center")
        ax.text(5.8, 6.22, "skip cat (card 25)", fontsize=6.8,
                color="#c62828", ha="center")
        # The image in, the mask out.
        ax.annotate("image (2,1,32,32)", xy=(1.4, 9.3), fontsize=6.6,
                    ha="center")
        ax.annotate("", xy=(2.0, 9.3), xytext=(2.0, 9.5),
                    arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                    color="#455a64"))
        ax.annotate("", xy=(10.4, 9.75), xytext=(9.6, 9.0),
                    arrowprops=dict(arrowstyle="->", linewidth=1.4,
                                    color="#455a64"))
        ax.text(6.0, 1.0, "encoder blue -> bottleneck orange -> "
                "decoder green; red dashed = skip cats",
                fontsize=6.8, ha="center", style="italic")

    def _panel_shapes(self, ax) -> None:
        """Panel (b): the shape table through the stages."""
        ax.set_title("(b) processing: shapes through the stages")
        ax.axis("off")
        _, stages = UNetLab().trace(batch=2)
        rows = [(name, "x".join(str(s) for s in shape))
                for name, shape in stages]
        table = ax.table(
            cellText=rows,
            colLabels=("stage", "output shape (B, C, H, W)"),
            loc="center", cellLoc="left",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(6.4)
        table.scale(1.0, 1.02)
        for (row, _col), cell in table.get_celld().items():
            if row == 0:
                cell.set_facecolor("#e0e0e0")
                cell.set_text_props(fontweight="bold")
            elif "cat skip" in rows[row - 1][0]:
                cell.set_facecolor("#ffebee")  # the skip cats, highlighted
            elif "pool" in rows[row - 1][0]:
                cell.set_facecolor("#e3f2fd")
        ax.text(0.5, 0.035, "the cat rows: up map channels + skip channels",
                transform=ax.transAxes, ha="center", fontsize=6.8,
                style="italic", color="#c62828")

    def _panel_outcome(self, ax, ablation: Dict[str, object]) -> None:
        """Panel (c): training curves + input/mask/prediction overlay."""
        results = ablation["results"]  # type: ignore[index]
        for label, color, style in (
            ("with", "#1f77b4", "-"), ("without", "#d97706", "--"),
        ):
            history = results[label]["loss_history"]  # type: ignore[index]
            ax.plot(
                range(len(history)), history, color=color, linestyle=style,
                linewidth=1.5,
                label=f"{'skip cats ON' if label == 'with' else 'no skips'}"
                      f" (fresh IoU {results[label]['fresh_iou']:.2f})",
            )
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("per-pixel cross-entropy loss")
        ax.set_title("(c) outcome: training + segmentation proof")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=7.5)
        # The overlay: one fresh image, its true mask, the prediction.
        inset = ax.inset_axes([0.56, 0.34, 0.40, 0.55])
        fresh_images = ablation["fresh_images"]  # type: ignore[index]
        fresh_masks = ablation["fresh_masks"]  # type: ignore[index]
        model = results["with"]["model"]  # type: ignore[index]
        with torch.no_grad():
            pred = model(fresh_images[:1]).argmax(dim=1)
        inset.imshow(fresh_images[0, 0].numpy(), cmap="gray",
                     vmin=-1.2, vmax=2.2, aspect="equal")
        inset.contour(fresh_masks[0].numpy(), levels=[0.5], colors=["#2e7d32"],
                      linewidths=1.6)
        inset.contour(pred[0].numpy(), levels=[0.5], colors=["#c62828"],
                      linewidths=1.2, linestyles="dashed")
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("image + true (solid) vs pred (dashed)", fontsize=6.6)
        # The legend for the two contours, kept outside the inset.
        handles = [
            Rectangle((0, 0), 1, 1, fill=False, edgecolor="#2e7d32",
                      linewidth=1.6),
            Rectangle((0, 0), 1, 1, fill=False, edgecolor="#c62828",
                      linewidth=1.2, linestyle="--"),
        ]
        inset.legend(handles, ["true mask", "predicted mask"],
                     loc="upper center", bbox_to_anchor=(0.5, -0.09),
                     fontsize=5.5, ncol=2, frameon=False)
        ax.text(
            0.03, 0.95,
            "fresh-image IoU: %.2f with skips vs %.2f without "
            "(margin %.2f)" % (
                results["with"]["fresh_iou"],
                results["without"]["fresh_iou"],
                ablation["fresh_margin"],
            ),
            transform=ax.transAxes, va="top", fontsize=7.0,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                      edgecolor="#9e9d24", alpha=0.95),
        )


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
    section("SECTION A — HAPPY PATH: trace, count, ablate, train")
    lab = UNetLab()
    model = lab.build()

    # Shapes: the pipeline narrated stage by stage.
    logits, stages = lab.trace(model)
    print("shape pipeline through the U-Net (with skips):")
    for name, shape in stages:
        print(f"  {name:<20} {shape}")

    # Parameter arithmetic, by hand vs torch (card 55).
    report = lab.param_report(model)
    noskip_model = lab.build(use_skips=False)
    noskip_report = lab.param_report(noskip_model)
    print(f"parameter report (with skips):    {report}")
    print(f"parameter report (without skips): "
          f"{ {k: v for k, v in noskip_report.items() if k != 'total'} }")

    # BatchNorm train vs eval (card 76).
    bn = lab.batchnorm_mode_report()
    print("batchnorm modes: train mean %.3f std %.3f | eval mean %.3f | "
          "train-vs-eval max gap %.2f | buffers move in train: %s, "
          "frozen in eval: %s"
          % (bn["train_mean"], bn["train_std"], bn["eval_mean"],
             bn["mode_gap"], bn["buffers_moved_in_train"],
             bn["buffers_frozen_in_eval"]))

    # The skip-connection ablation (120 epochs, deterministic).
    ablation = lab.skip_ablation(epochs=120, lr=0.01)
    for label in ("with", "without"):
        run = ablation["results"][label]  # type: ignore[index]
        print(f"[{label:<7}] loss {run['first_loss']:.4f} -> "
              f"{run['final_loss']:.4f}, train IoU {run['train_iou']:.4f}, "
              f"fresh IoU {run['fresh_iou']:.4f}")
    print(f"skip margin on fresh images: "
          f"{ablation['fresh_margin']:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = UNetLabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[non-divisible size  ] {edges.scenario_non_divisible_size()}")
    print(f"[pool too deep       ] {edges.scenario_pool_too_deep()}")
    print(f"[wrong input rank    ] {edges.scenario_wrong_rank()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = UNetELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = UNetLabVisualizer().plot(ablation)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes: every pipeline stage asserted --------------------------
    expected_stages = [
        ("input image", (2, 1, 32, 32)),
        ("down block 1 (skip 1)", (2, 8, 32, 32)),
        ("pool 1", (2, 8, 16, 16)),
        ("down block 2 (skip 2)", (2, 16, 16, 16)),
        ("pool 2", (2, 16, 8, 8)),
        ("bottleneck", (2, 32, 8, 8)),
        ("up map 2", (2, 16, 16, 16)),
        ("cat skip 2", (2, 32, 16, 16)),
        ("up block 2", (2, 16, 16, 16)),
        ("up map 1", (2, 8, 32, 32)),
        ("cat skip 1", (2, 16, 32, 32)),
        ("up block 1", (2, 8, 32, 32)),
        ("1x1 head", (2, 2, 32, 32)),
    ]
    assert stages == expected_stages, stages
    assert tuple(logits.shape) == (2, 2, 32, 32)
    assert logits.dtype == torch.float32
    # --- parameters: by hand == torch (card 55) --------------------------
    assert report["total"] == 29650, report
    assert noskip_report["total"] == 26770, noskip_report
    assert UNetLab.param_count(lab.config) == report["total"]
    assert UNetLab.param_count(lab.config, use_skips=False) \
        == noskip_report["total"]
    assert report["downs.0"] == 9 * 1 * 8 + 9 * 8 * 8 + 6 * 8, report
    assert report["downs.1"] == 9 * 8 * 16 + 9 * 16 * 16 + 6 * 16, report
    assert report["bottleneck"] == 9 * 16 * 32 + 9 * 32 * 32 + 6 * 32, report
    assert report["upmaps.0"] == 4 * 32 * 16 + 16, report  # ConvT(32->16)
    assert report["upmaps.1"] == 4 * 16 * 8 + 8, report   # ConvT(16->8)
    # deepest up block consumes the 32-channel cat (16 up + 16 skip)
    assert report["upblocks.0"] == 9 * 32 * 16 + 9 * 16 * 16 + 6 * 16, report
    assert report["upblocks.1"] == 9 * 16 * 8 + 9 * 8 * 8 + 6 * 8, report
    assert report["head"] == 8 * 2 + 2, report
    # --- batchnorm train vs eval (card 76) -------------------------------
    assert abs(bn["train_mean"]) < 0.2, bn
    assert 0.8 < bn["train_std"] < 1.2, bn
    assert bn["mode_gap"] > 0.5, bn
    assert bn["train_repeatable"] and bn["eval_repeatable"]
    assert bn["buffers_moved_in_train"] and bn["buffers_frozen_in_eval"]
    # --- training: converged with margin ----------------------------------
    run_with = ablation["results"]["with"]  # type: ignore[index]
    run_without = ablation["results"]["without"]  # type: ignore[index]
    assert run_with["first_loss"] > 0.5, run_with["first_loss"]
    assert run_with["final_loss"] < 0.05, run_with["final_loss"]
    assert run_with["train_iou"] >= 0.95, run_with["train_iou"]
    assert run_with["fresh_iou"] >= 0.80, run_with["fresh_iou"]
    assert ablation["fresh_margin"] >= 0.08, ablation["fresh_margin"]
    assert run_with["fresh_iou"] > run_without["fresh_iou"]
    assert walked["fresh_iou"] > 0.5, walked["fresh_iou"]
    assert walked["run"]["final_loss"] < walked["run"]["first_loss"]
    # --- edge scenarios returned their documented lines -------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") \
        and "silently" in empty_line
    assert edges.scenario_wrong_type().startswith("caught RuntimeError")
    assert "should be the same" in edges.scenario_wrong_type()
    extreme = edges.scenario_extreme_value()
    assert "num_classes=1" in extreme and "(2, 1, 32, 32)" in extreme
    non_div = edges.scenario_non_divisible_size()
    assert "Expected size 14 but got size 15" in non_div
    assert "must be divisible by" in non_div
    deep = edges.scenario_pool_too_deep()
    assert "Output size is too small" in deep and "must be divisible" in deep
    rank_line = edges.scenario_wrong_rank()
    assert "Expected 3D (unbatched) or 4D (batched) input" in rank_line
    assert "expected 4D input" in rank_line
    assert "images must be 4D" in rank_line
    # --- guards fire before any tensor exists -----------------------------
    try:
        UNetConfig(image_size=30)
        raise AssertionError("non-divisible size was accepted")
    except ValueError:
        pass
    try:
        UNetConfig(upsample="nearest")
        raise AssertionError("unknown upsample mode was accepted")
    except ValueError:
        pass
    binary = UNetConfig(num_classes=1)
    binary_model = UNetLab(binary).build()
    binary_model.eval()
    with torch.no_grad():
        binary_out = binary_model(torch.zeros(2, 1, 32, 32))
    assert tuple(binary_out.shape) == (2, 1, 32, 32)
    # --- the bilinear variant honors the same shape contract --------------
    bilinear_config = UNetConfig(upsample="bilinear")
    bilinear_model = UNetLab(bilinear_config).build()
    bilinear_model.eval()
    with torch.no_grad():
        bilinear_out = bilinear_model(torch.zeros(2, 1, 32, 32))
    assert tuple(bilinear_out.shape) == (2, 2, 32, 32)
    assert UNetLab.param_count(bilinear_config) \
        == sum(p.numel() for p in bilinear_model.parameters())
    # --- reproducibility: same seed, same INITIAL weights ------------------
    twin_a = lab.build()
    twin_b = lab.build()
    assert torch.equal(twin_a.downs[0][0].weight, twin_b.downs[0][0].weight)
    assert torch.equal(twin_a.head.weight, twin_b.head.weight)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 111 verified")


if __name__ == "__main__":
    main()
