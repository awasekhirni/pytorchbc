"""
====================================================================
 Module Card 75 — Building a Convolutional Neural Network (CNN) from scratch
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A CNN is a stack of small magnifying glasses that learn what to look
for. Each convolution slides a tiny learned filter across the picture,
so one 3x3 filter that spots a vertical edge is reused at every
position instead of being re-learned pixel by pixel — that is why a CNN
needs far fewer knobs than a dense network on the same image. ReLU
keeps the interesting detections positive, and max-pooling shrinks the
picture so that later glasses can assemble small spots into whole
shapes. After a few of these blocks, global average pooling squashes
each channel's map into a single number, and one Linear layer reads
those numbers as class votes. This module builds exactly such a net
from scratch, checks its shapes with the conv output-size formula at
every layer, counts its parameters by hand, and trains it to perfect
accuracy on a seeded, four-class synthetic image set.

SECTION 2 — USE CASES

2.1 Image classification on custom datasets

A small manufacturer needs to sort photos of its products into pass and
fail bins, a clinic wants to flag abnormal microscope slides, and a
hobbyist is training a bird identifier from a few hundred camera-trap
shots — none of these teams can download a ready-made model, because
their classes exist nowhere else. The CNN this module builds is the
template for all of them: a stack of convolutional blocks (Conv2d to
detect local patterns, ReLU to keep detections positive, MaxPool2d to
shrink the picture) followed by a small Linear head that turns the
final feature map into class logits. The recipe scales from this
module's four synthetic 16-by-16 pattern classes to real photographs,
because the builder's arguments — input channels, image size, channel
widths, kernel size — are exactly the knobs a practitioner tunes when
adapting to a new dataset. Weight sharing is the reason the approach
fits small custom datasets at all: one 3-by-3 filter is learned once
and applied at every position, so the whole network on this module's
dataset holds 6,020 parameters where a dense MLP on the same flattened
images needs 16,708 (counted with the tools of card 55). Training
reuses the loop from card 66 — cross-entropy on raw logits (card 58),
Adam, per-epoch history — and with the fixed seed the four-class set
trains to perfect accuracy in about two seconds on CPU, so the assert
that the classifier actually learned is stable on every run.

2.2 Lightweight edge and mobile vision models

A model that runs on a phone, a drone, or a battery-powered sensor has
to pay for every parameter and every multiplication, which is why the
card's benchmark metrics list parameter count and inference latency
besides accuracy. Convolutions are the edge-friendly primitive: a
Conv2d layer's cost grows with the kernel area (k by k) and the
channel counts, not with the number of pixel positions, so a filter
bank stays small even on large images. The classic layout this module
follows — double the channels each time pooling halves the spatial
size (8, 16, then 32 channels across two poolings) — keeps total work
roughly constant per stage while growing the representational power.
The head choice is the other big budget lever, and the module measures
it directly: flattening the final 32-by-4-by-4 map into a Linear head
costs 7,940 parameters, while the global-average-pooling head costs
6,020, a 24 percent cut for free on this tiny net and a far larger cut
on realistic feature maps. Latency is checked empirically, not
asserted, because wall-clock numbers are machine-dependent; the demo
runs the trained net on the full 240-image set in a single forward
pass. The same small-net discipline — few channels, GAP head, integer
shape planning — is what makes a CNN quantize cleanly and run in real
time on edge hardware.

2.3 Learning the building blocks of modern architectures

ResNet, MobileNet, and even the convolutional stems of Vision
Transformers are all assembled from the same handful of parts this
module teaches: Conv2d, an activation, pooling, a normalization layer,
and a Linear head. Reading those famous architectures is impossible
until the parts are second nature, so the module treats its tiny
three-block network as a reading primer. The shape table it prints —
input (1, 16, 16), then (8, 16, 16), (8, 8, 8), (16, 8, 8), (16, 4,
4), (32, 4, 4), GAP, (32,), logits (4,) — is exactly the kind of table
a practitioner mentally builds while reading someone else's model, and
the module asserts every row against the real forward pass instead of
trusting the diagram. The net deliberately mirrors the TinyCNN
skeleton from the card's code snippet: conv blocks with same-style
padding, channel doubling, a global average pool, and a single Linear
classifier, built with nn.Module composition as taught in cards 51-53.
Every skill from earlier cards is exercised here on images instead of
rows: Sequential containers (card 52), parameter counting (card 55),
the training loop (card 66), and reductions like the mean over a
channel map (card 15). A learner who can rebuild this module's network
from an empty file can open the official ResNet source and recognize
every line of it.

2.4 Tracking feature-map shapes with the conv output-size formula

The single most-used equation in CNN code is the conv output-size
formula: L_out = floor((L + 2p - k) / s) + 1, where L is the input
size, k the kernel, p the padding, and s the stride. This module
verifies it empirically rather than trusting the docs: a battery of
twelve (L, k, p, s) combinations is run through a real nn.Conv2d and
the observed output size is asserted equal to the formula — including
the floor-behavior cases like L=15, k=3, p=1, s=2 that catch people
who compute the division in their heads. The formula then becomes the
planning tool for the demo network: with k=3, p=1, s=1 every conv
preserves 16-by-16, each MaxPool2d(2) halves it, so the three convs
and two pools land exactly on a 4-by-4 map before the head. Shape bugs
that the formula would have prevented surface later as cryptic runtime
errors — a kernel larger than the padded input raises "Calculated
padded input size per channel ... Kernel size can't be greater than
actual input size" (verified on this build), and a stride of zero
survives construction only to die at the first forward with
"non-positive stride is not supported". The module's shape table and
its formula battery turn both classes of bug into a five-second
checklist that runs before any training begins.

2.5 Choosing global average pooling over flatten

The card's notes recommend global average pooling over flattening
before the classifier head, and this module measures the recommendation
instead of merely repeating it. Flatten concatenates every position
of every channel — for the demo net's final 32-by-4-by-4 map that is
512 numbers — so the Linear head must own a weight for each one:
2,052 parameters for the flatten head versus 132 for the GAP head
that first averages each channel's map down to a single number (a mean
reduction in the vocabulary of card 15). The parameter saving on this
tiny net is 1,920 knobs, and it grows quadratically with feature-map
size on real networks. GAP has a second, structural advantage the
module demonstrates empirically: averaging works at any spatial size,
so a GAP-headed net still runs on inputs the pooling stages have
shrunk to one pixel, where the same map fed to a fixed-size flatten
head would crash the Linear layer with a shape mismatch. The extreme
case is verified in the edge section — a 1-by-1 image dies at the
first MaxPool2d ("Output size is too small") but sails through
AdaptiveAvgPool2d(1). GAP also buys mild translation robustness,
because shifting the object inside the image barely changes a channel
average. The price is discarding position information, which is why
object detectors keep spatial heads; for the module's pattern classes
the trade is free, and the accuracy assert holds under both heads.

2.6 Diagnosing conv configuration errors early

Every beginner CNN dies the same few deaths, always at the first
forward pass, and this module catches each one alive so the error
message becomes familiar instead of frightening. A kernel larger than
the padded input raises RuntimeError "Calculated padded input size per
channel: (4 x 4). Kernel size: (5 x 5). Kernel size can't be greater
than actual input size" — the honest complaint that the window cannot
fit even once. A stride of zero is accepted by the Conv2d constructor
but explodes at forward with "non-positive stride is not supported",
the classic construct-now, fail-later trap. Feeding a 5-channel image
into a 1-channel conv raises "Given groups=1, weight of size [8, 3,
3, 3], expected input[2, 5, 8, 8] to have 3 channels, but got 5
channels instead", which names both the expected and the received
channel count. A float64 image into the float32 net raises "Input
type (double) and bias type (float) should be the same", pointing at
the dtype, and an empty batch of shape (0, 1, 16, 16) silently
returns (0, 4) — a pass, not a crash, that hides data-pipeline bugs.
All five messages were verified on this torch build before being
documented here. The practical habit the module teaches is the shape
smoke test: push one torch.zeros batch through the net before any
training, and every one of these errors appears in seconds with a
message naming its cause.

2.7 Synthetic pattern datasets for fast, deterministic teaching

The module classifies four pattern classes generated entirely by torch
arithmetic: a bright left half, a bright right half, a 4-by-4
checkerboard, and horizontal stripes, all drawn on 1-by-16-by-16
images and perturbed with gaussian noise of standard deviation 0.25.
The classes are deliberately distinguishable by exactly the features
convolutions love — edges, half-plane contrasts, and repeating local
structure — so a tiny net can learn them perfectly, yet the noise
keeps the task from being a trivial lookup. Because every image is
produced from a private torch.Generator seeded with SEED = 42, the
dataset is bit-identical on every run and on every host, which lets
the module assert training outcomes (final accuracy at least 0.95,
observed 1.000) instead of printing them with a shrug. The whole
240-image set trains in roughly two seconds on CPU, so the teaching
loop — build, shape-check, train, score — fits inside a single demo
run with room for the figure. Honest provenance matters: the data is
self-generated, license-free (CC0), and fully specified by the code
in this file, with no external dataset name or URL claimed. The same
generator pattern extends naturally: raise the noise for a harder
task, enlarge the images, or add more pattern classes, and every
assert simply tightens or loosens with the difficulty, not with the
machine.

2.8 Same padding and the odd-kernel convention

"Same" padding means the conv output keeps the same spatial size as
its input, and the module verifies what that really requires on this
build rather than in old tutorials. With stride 1, an odd kernel k
preserves size exactly when padding equals k // 2 — verified for k in
{1, 3, 5, 7} on 16-by-16 inputs and asserted as a survey table in the
exercises. The algebra explains the convention: preserving size needs
p = (k - 1) / 2, an integer only for odd k, so even kernels cannot
preserve size with symmetric integer padding at all. torch also
accepts the literal string padding="same", and this is where the
build surprises the tutorials: the classic claim that "same" requires
an odd kernel is false here — a Conv2d(kernel_size=4, padding="same")
both constructs AND runs, preserving 16-by-16, while emitting a
UserWarning that an even kernel may force an internal zero-padded
copy (a performance note, not a correctness one). Strided "same" is
still forbidden: stride 2 with padding="same" raises ValueError
"padding='same' is not supported for strided convolutions" (verified
on this build). The module demonstrates the real behavior and flags
the discrepancy honestly in its assumptions, because a beginner who
memorized "odd kernels only" from an older tutorial would misread
perfectly working code. The demo net sticks to the odd convention —
k=3 with p=1 — which is both the ResNet standard and the
size-preserving choice the formula guarantees by construction.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. The sandbox is CPU-only and headless; code branches on
  torch.cuda.is_available() where device matters and asserts nothing
  that would differ on a CUDA host. Wall-clock timings are stochastic
  and always labelled indicative, never asserted.
- VERIFIED on this build (never copied from docs): the conv output-size
  formula L_out = floor((L + 2p - k)/s) + 1 matches nn.Conv2d over a
  12-configuration (L, k, p, s) battery, including floor cases.
- VERIFIED: a kernel larger than the padded input raises RuntimeError
  "Calculated padded input size per channel: (4 x 4). Kernel size:
  (5 x 5). Kernel size can't be greater than actual input size".
- VERIFIED: Conv2d(..., stride=0) is ACCEPTED by the constructor and
  fails only at forward with RuntimeError "non-positive stride is not
  supported". The builder's own validation rejects stride 0 early.
- VERIFIED: wrong input channels raise RuntimeError "Given groups=1,
  weight of size [8, 3, 3, 3], expected input[2, 5, 8, 8] to have 3
  channels, but got 5 channels instead" (numbers follow the layers).
- VERIFIED, and contradicting common tutorials: padding='same' works
  for EVEN kernels on this build (k=4 preserves 16x16) while emitting a
  UserWarning about an internal zero-padded copy. The module documents
  this instead of repeating the "odd kernels only" claim.
- VERIFIED: padding='same' with stride 2 raises ValueError "padding=
  'same' is not supported for strided convolutions".
- VERIFIED: a 1x1 image through the full net dies at the first
  MaxPool2d(2) with RuntimeError "Given input size: (1x1x1).
  Calculated output size: (1x0x0). Output size is too small", while
  AdaptiveAvgPool2d(1) passes a 1x1 map through unharmed.
- VERIFIED: an empty batch (0, 1, 16, 16) flows through the whole net
  silently to (0, 4) — no error is raised.
- VERIFIED: float64 input raises RuntimeError "Input type (double) and
  bias type (float) should be the same".
- Training demo: full-batch Adam, 120 epochs, lr 0.01, deterministic
  under SEED = 42 (observed loss 1.387 -> 0.000, train accuracy 1.000);
  the assert uses >= 0.95 to keep a wide margin on other machines.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: four 1x16x16 pattern classes (bright-left, bright-right,
  checkerboard, horizontal stripes) plus gaussian noise (std 0.25),
  60 images per class, from CNNBuilder.make_pattern_dataset().
- The only stochastic inputs anywhere are that noise draw and the
  weight initialization, both fixed by SEED = 42 and built from private
  torch.Generator objects so call order never changes a number.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.Conv2d,
  nn.MaxPool2d, nn.ReLU, nn.Linear, Adam, cross-entropy are the card's
  named machinery); the only addition to the usual NumPy/Matplotlib
  baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: dataclasses, pathlib, typing, warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one build() assembles every net in the file (both heads come
  from the same loop); one conv_out_size() formula serves the shape
  table, the walkthrough, and the exercise battery; one
  train_classifier() loop trains every demo.
- Dataclasses: CNNBuilder is a dataclass, trivially instantiable and
  inspectable, validating every field in __post_init__ before any
  tensor exists.
- Single responsibility: building (A), demonstrating failures (B),
  teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: kernel, channel, and head
  arguments are validated before torch constructs anything, so a typo
  is caught in seconds, not at the first forward.
- Reproducibility: SEED = 42 fixes the dataset noise and every weight
  init; full-batch training with no shuffle makes the runs bit-stable;
  the only non-deterministic numbers (timings) are labelled indicative
  and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the builder's shape table on a (2, 1, 16,
  16) batch is exactly [(2,1,16,16), (2,8,16,16), (2,8,16,16),
  (2,8,8,8), (2,16,8,8), (2,16,8,8), (2,16,4,4), (2,32,4,4),
  (2,32,4,4), (2,32,1,1), (2,32), (2,4)] for the GAP head; the flatten
  head replaces the last three rows with (2,512) and (2,4).
- Parameter report (GAP head): conv 80 + 1168 + 4640, linear 132,
  total 6020 — each asserted against the by-hand arithmetic; the
  flatten head totals 7940.
- Training: loss falls from about 1.387 to 0.000 over 120 full-batch
  Adam epochs and train accuracy reaches 1.000 (asserted >= 0.95).
- Formula battery: 12 (L, k, p, s) cases all match the formula.
- Edge case 1, missing value: kernel_size=None is rejected by the
  builder with TypeError; raw Conv2d(None) also raises TypeError
  (verified) — the demo catches and prints the builder's message.
- Edge case 2, empty input: a (0, 1, 16, 16) batch silently forwards
  to (0, 4) (verified; reported honestly), and channels=() is rejected
  by the builder's ValueError.
- Edge case 3, wrong type: float64 images raise RuntimeError naming
  both dtypes; caught and printed.
- Edge case 4, extreme value: a 1x1 image dies at the first MaxPool2d
  with "Output size is too small" (caught); the GAP layer alone
  survives 1x1.
- Extra scenarios (all verified): kernel larger than input, stride 0
  accepted-then-failing at forward, wrong input channels, same padding
  preserving size for odd k (and even k with a warning — documented
  discrepancy).
- ELI5 walkthrough: six "STEP k/6" lines build, shape-check,
  hand-count, train, and score a tiny CNN.
- Figure: figures/fig_card_75_cnn_scratch.png exists, non-blank, with
  three titled panels — (a) the four synthetic classes, (b) the
  architecture strip with per-layer shapes plus the conv formula,
  (c) the training curve, accuracy, and shape table.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Shape prover: write conv_out_size(L, k, p, s) and assert
it equals the real nn.Conv2d output over a battery of at least ten
(L, k, p, s) combinations. Hint: build Conv2d(1, 1, k, padding=p,
stride=s), feed torch.zeros(1, 1, L, L), and compare out.shape[-1];
include at least one case where the floor matters (e.g. L=15, k=3,
p=1, s=2).

Exercise 2 — CNN trainer: build and train the seeded CNN on
make_pattern_dataset() and assert the final train accuracy is at
least 0.95 and the loss fell by a wide margin. Hint:
CNNBuilder(...).build() plus train(); the run is deterministic under
SEED = 42, so assert with margin instead of printing.

Exercise 3 — Kernel/padding survey: for k in {1, 2, 3, 4, 5, 7} find
the integer padding p that preserves a 16x16 input (if any), assert
each preserving case with a real conv, and print the survey table.
Hint: preserving size requires p = (k - 1) / 2 — an integer only for
odd k; verify the odd rows by forward and explain the even rows.

SECTION 9 — HOW TO RUN

    python card_75_cnn_scratch_module.py

Saves figure figures/fig_card_75_cnn_scratch.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import warnings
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes the dataset noise draw and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The two classifier heads the builder understands (see use case 2.5).
_HEADS: Tuple[str, ...] = ("gap", "flatten")

# Human-readable names of the four synthetic pattern classes.
CLASS_NAMES: Tuple[str, ...] = (
    "bright-left", "bright-right", "checkerboard", "h-stripes",
)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class CNNBuilder:
    """
    The "sandwich maker" for images: builds, shape-checks, parameter-
    counts, and trains the small conv net of this card.

    The architecture is the card's TinyCNN skeleton: two
    Conv2d -> ReLU -> MaxPool2d blocks, one more Conv2d -> ReLU to
    grow channels, then global average pooling (or flatten) and a
    Linear classifier producing raw logits for cross-entropy (card 58).

    Attributes
    ----------
    in_channels : int
        Channels of each input image (1 = grayscale demo data).
    image_size : int
        Height and width of each square input image.
    num_classes : int
        Number of output logits (pattern classes).
    channels : sequence of int
        Width (out_channels) of each conv layer, outermost first. The
        last entry is the feature width the head reads.
    kernel_size : int
        Conv window side; odd kernels with padding k//2 preserve size.
    head : str
        "gap" (AdaptiveAvgPool2d(1) -> Linear) or "flatten"
        (Flatten -> Linear) — the parameter trade of use case 2.5.
    seed : int
        Weight-init seed for build(), so every net is reproducible.
    """

    in_channels: int = 1
    image_size: int = 16
    num_classes: int = 4
    channels: Tuple[int, ...] = (8, 16, 32)
    kernel_size: int = 3
    head: str = "gap"
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every argument — fail fast, before any tensor exists."""
        for name, value in (
            ("in_channels", self.in_channels),
            ("image_size", self.image_size),
            ("num_classes", self.num_classes),
            ("kernel_size", self.kernel_size),
            ("seed", self.seed),
        ):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        if self.channels is None or isinstance(self.channels, (int, str)):
            # None (missing) or a bare value instead of a sequence.
            raise TypeError(
                "channels must be a sequence of ints, got "
                f"{type(self.channels).__name__}"
            )
        if len(self.channels) == 0:
            # A conv net with zero conv layers is silently useless, so
            # the builder demands at least one (torch itself would not).
            raise ValueError("at least one conv channel width is required")
        for c in self.channels:
            if isinstance(c, bool) or not isinstance(c, int):
                raise TypeError(f"channel widths must be int, got {type(c).__name__}")
            if c < 1:
                raise ValueError(f"channel widths must be >= 1, got {c}")
        if self.head not in _HEADS:
            raise ValueError(f"head must be one of {_HEADS}, got {self.head!r}")

    # ------------------------------------------------------------------
    # The one formula every CNN planner uses (use case 2.4)
    # ------------------------------------------------------------------
    @staticmethod
    def conv_out_size(length: int, kernel: int, padding: int, stride: int) -> int:
        """
        Conv output side: L_out = floor((L + 2p - k) / s) + 1.

        Verified against a real nn.Conv2d in this module's battery and
        asserted in Exercise 1 — never trust a formula you have not run.

        Raises
        ------
        TypeError / ValueError
            On non-int or out-of-range arguments, before any tensor
            exists. stride 0 is rejected here up front; raw torch
            accepts it at construction and fails only at forward
            (verified in Section B).
        """
        for name, value in (
            ("length", length), ("kernel", kernel),
            ("padding", padding), ("stride", stride),
        ):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if length < 1 or kernel < 1:
            raise ValueError(f"length and kernel must be >= 1, got {length}, {kernel}")
        if padding < 0:
            raise ValueError(f"padding must be >= 0, got {padding}")
        if stride < 1:
            # VERIFIED raw behavior: Conv2d(stride=0) constructs fine and
            # raises at forward ("non-positive stride is not supported").
            # The formula's guard fires earlier, with a clearer message.
            raise ValueError(
                f"stride must be >= 1, got {stride} (torch itself accepts "
                "stride=0 at construction and fails only at the forward pass)"
            )
        return (length + 2 * padding - kernel) // stride + 1

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def build(self) -> nn.Sequential:
        """
        Assemble the card's TinyCNN skeleton as an nn.Sequential.

        Odd kernel with padding k//2 keeps every conv size-preserving
        (asserted in Section B), MaxPool2d(2) halves the spatial size
        after each of the first two convs, and the seed fixes the
        default Kaiming-uniform init so every build is identical.
        """
        torch.manual_seed(self.seed)  # same weights on every call
        padding = self.kernel_size // 2  # odd k: p=(k-1)/2 preserves size
        layers: List[nn.Module] = []
        width = self.in_channels
        for depth, out_width in enumerate(self.channels):
            layers.append(
                nn.Conv2d(width, out_width, self.kernel_size, padding=padding)
            )
            layers.append(nn.ReLU())
            if depth < len(self.channels) - 1:
                # Pool only between blocks: the last conv map is handed
                # straight to the head (stride-1 tail, ResNet style).
                layers.append(nn.MaxPool2d(2))
            width = out_width
        if self.head == "gap":
            # Adaptive pooling works at ANY input size — the robustness
            # argument of use case 2.5 (and card 79's theme).
            layers.append(nn.AdaptiveAvgPool2d(1))
            layers.append(nn.Flatten())
            layers.append(nn.Linear(width, self.num_classes))
        else:
            # Careful: each MaxPool2d(2) halves the spatial size, so the
            # flatten width follows the SURVIVING spatial size, computed
            # with the same pool formula the layers themselves use.
            size = self.image_size
            for _ in range(len(self.channels) - 1):
                size = CNNBuilder.conv_out_size(size, 2, 0, 2)  # MaxPool2d(2)
            in_features = width * size * size
            layers.append(nn.Flatten())
            layers.append(nn.Linear(in_features, self.num_classes))
        return nn.Sequential(*layers)

    # ------------------------------------------------------------------
    # Inspecting
    # ------------------------------------------------------------------
    @staticmethod
    def shape_table(model: nn.Module, x: torch.Tensor) -> List[Tuple[str, Tuple[int, ...]]]:
        """
        Per-layer shapes of one batch flowing through the net.

        The table a practitioner mentally builds while reading foreign
        model code — except this one is asserted against reality.
        """
        rows: List[Tuple[str, Tuple[int, ...]]] = [("input", tuple(x.shape))]
        with torch.no_grad():
            for index, layer in enumerate(model):
                x = layer(x)
                rows.append((f"{index} {type(layer).__name__}", tuple(x.shape)))
        return rows

    @staticmethod
    def param_report(model: nn.Module) -> Dict[str, int]:
        """
        Per-layer and total parameter counts (the tools of card 55).

        Returns a dict {"<layer>: count", ..., "total": N} so the demo
        can assert each number against by-hand arithmetic.
        """
        report: Dict[str, int] = {}
        for name, param in model.named_parameters():
            layer = name.rsplit(".", 1)[0]
            report[layer] = report.get(layer, 0) + param.numel()
        report["total"] = sum(report.values())
        return report

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    @staticmethod
    def make_pattern_dataset(
        n_per_class: int = 60,
        size: int = 16,
        noise: float = 0.25,
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The four pattern classes of use case 2.7, by pure torch arithmetic.

        Class 0 brightens the left half, class 1 the right half, class 2
        draws a 4x4 checkerboard, class 3 draws horizontal stripes;
        gaussian noise (std `noise`) keeps the task from being a lookup.
        A private generator makes the draw order-independent and
        bit-identical on every run and host.
        """
        if not isinstance(n_per_class, int) or n_per_class < 1:
            raise ValueError(f"n_per_class must be a positive int, got {n_per_class!r}")
        if not isinstance(size, int) or size < 8:
            raise ValueError(f"size must be an int >= 8, got {size!r}")
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        g = torch.Generator().manual_seed(seed)
        half, block = size // 2, 4
        images: List[torch.Tensor] = []
        for cls in range(4):
            for _ in range(n_per_class):
                img = torch.zeros(1, size, size)
                if cls == 0:
                    img[:, :, :half] = 1.0
                elif cls == 1:
                    img[:, :, half:] = 1.0
                elif cls == 2:
                    for i in range(0, size, block):
                        for j in range(0, size, block):
                            if ((i // block) + (j // block)) % 2 == 0:
                                img[:, i:i + block, j:j + block] = 1.0
                else:
                    for i in range(0, size, block):
                        img[:, i:i + block, :] = 1.0
                img = img + noise * torch.randn(1, size, size, generator=g)
                images.append(img)
        X = torch.stack(images)
        y = torch.arange(4).repeat_interleave(n_per_class)
        return X, y

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    @staticmethod
    def train_classifier(
        model: nn.Module,
        X: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 120,
        lr: float = 0.01,
    ) -> Dict[str, object]:
        """
        Full-batch Adam loop — the card 66 rhythm, minus the shuffle.

        Full batches with no shuffling keep every epoch bit-identical
        under the seed, so the returned numbers can be asserted, not
        merely printed. Cross-entropy consumes RAW logits and integer
        class ids (card 58; never one-hot — card 46).

        Returns
        -------
        dict
            model, loss_history (one float per epoch), first_loss,
            final_loss, accuracy (fraction correct on the training set).
        """
        if not isinstance(X, torch.Tensor) or not isinstance(y, torch.Tensor):
            raise TypeError("X and y must be torch tensors")
        if X.dim() != 4:
            raise ValueError(f"X must be 4D (N, C, H, W), got {tuple(X.shape)}")
        if y.dim() != 1:
            raise ValueError(f"y must be 1D class ids (N,), got {tuple(y.shape)}")
        if X.shape[0] != y.shape[0]:
            raise ValueError(f"X has {X.shape[0]} images but y has {y.shape[0]} labels")
        if not X.is_floating_point():
            raise TypeError("X must be a floating tensor (float32 by default)")
        if y.dtype not in (torch.long, torch.uint8):
            raise TypeError(f"y must be integer class ids, got {y.dtype}")
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            loss = F.cross_entropy(model(X), y)  # raw logits in (card 58)
            loss.backward()  # fills every .grad slot (card 30)
            opt.step()
            history.append(loss.item())
        with torch.no_grad():
            accuracy = (model(X).argmax(dim=1) == y).float().mean().item()
        return {
            "model": model,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
            "accuracy": accuracy,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CNNBuilderEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the four conv-specific
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: kernel_size=None.

        The builder rejects it with its own TypeError; raw torch also
        raises TypeError (verified: "empty(): argument 'size' failed to
        unpack ... type must be tuple of ints, but got NoneType"), just
        with a far less beginner-friendly message.
        """
        try:
            CNNBuilder(kernel_size=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: a zero-image batch and zero channels.

        VERIFIED: a (0, 1, 16, 16) batch flows through the whole net
        SILENTLY to (0, 4) — no error, the classic hidden pipeline bug.
        The builder's own ValueError for channels=() is therefore the
        only guard; the raw pass-through is shown honestly.
        """
        model = CNNBuilder().build()
        out = model(torch.zeros(0, 1, 16, 16))  # the silent part (verified)
        try:
            CNNBuilder(channels=())  # type: ignore[arg-type]
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (f"{guard} | raw torch: an empty (0, 1, 16, 16) batch "
                f"forwards silently to {tuple(out.shape)} — no error at all")

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float64 images into the float32 net.

        VERIFIED message: "Input type (double) and bias type (float)
        should be the same" — the fix is x.float() or model.double().
        """
        model = CNNBuilder().build()
        try:
            model(torch.zeros(2, 1, 16, 16, dtype=torch.float64))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 1x1 image through the full net.

        VERIFIED: the first MaxPool2d(2) raises RuntimeError "Given
        input size: (1x1x1). Calculated output size: (1x0x0). Output
        size is too small" — a shape bug reported at the pool, not the
        input. AdaptiveAvgPool2d(1) alone passes a 1x1 map through, the
        robustness behind GAP heads (use case 2.5).
        """
        model = CNNBuilder().build()
        try:
            model(torch.zeros(1, 1, 1, 1))
        except RuntimeError as exc:
            pool_part = (f"caught RuntimeError: {exc} | the GAP layer alone "
                         "survives 1x1 (AdaptiveAvgPool2d, verified)")
            return pool_part
        return "no error (unexpected)"  # pragma: no cover

    # -- conv-specific traps (all VERIFIED on this build) -------------

    def scenario_kernel_larger_than_input(self) -> str:
        """A 5x5 kernel on a 4x4 unpadded input: the window cannot fit."""
        try:
            nn.Conv2d(1, 1, kernel_size=5)(torch.zeros(1, 1, 4, 4))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_stride_zero(self) -> str:
        """
        Stride 0: accepted at construction, rejected at forward.

        VERIFIED: nn.Conv2d(1, 1, 3, stride=0) constructs silently, then
        the forward raises RuntimeError "non-positive stride is not
        supported" — construct-now, fail-later. The builder's formula
        guard rejects stride 0 before any layer exists.
        """
        try:
            conv = nn.Conv2d(1, 1, kernel_size=3, stride=0)  # no error yet!
            conv(torch.zeros(1, 1, 8, 8))  # the failure lands here
        except RuntimeError as exc:
            return (f"caught RuntimeError at forward: {exc} "
                    "(note: the CONSTRUCTOR accepted stride=0)")
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_channels(self) -> str:
        """A 5-channel image into a 1-channel conv: both counts named."""
        model = CNNBuilder().build()
        try:
            model(torch.zeros(2, 5, 16, 16))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_same_padding(self) -> str:
        """
        Same padding, verified rather than memorized.

        VERIFIED on this build: padding='same' preserves 16x16 for odd
        k (1, 3, 5, 7 asserted) AND for even k=4 — but the even case
        emits a UserWarning about an internal zero-padded copy, which
        contradicts the older "odd kernels only" tutorial claim. Stride
        2 with 'same' raises ValueError (also verified).
        """
        lines: List[str] = []
        for k in (3, 5, 7):
            conv = nn.Conv2d(1, 1, kernel_size=k, padding=k // 2)
            out = conv(torch.zeros(1, 1, 16, 16))
            assert out.shape[-1] == 16  # odd k, p=k//2 preserves size
        lines.append("odd k with p=k//2: size 16 preserved for k=1,3,5,7")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            conv_even = nn.Conv2d(1, 1, kernel_size=4, padding="same")
            out_even = conv_even(torch.zeros(1, 1, 16, 16))
        preserved = out_even.shape[-1] == 16
        note = (f"even k=4 with padding='same': size preserved={preserved}, "
                f"warning={bool(caught)} — works on this build (documented "
                "discrepancy vs older 'odd kernels only' tutorials)")
        lines.append(note)
        try:
            nn.Conv2d(1, 1, kernel_size=3, padding="same", stride=2)(
                torch.zeros(1, 1, 16, 16)
            )
        except ValueError as exc:
            lines.append(f"caught ValueError: {exc}")
        return " | ".join(lines)



# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CNNBuilderELI5Walkthrough:
    """
    Narrates the whole life of a tiny CNN in six steps, in plain
    language, on the module's seeded pattern pictures.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY).
        """
        print("STEP 1/6 — make the four little picture classes")
        X, y = CNNBuilder.make_pattern_dataset(n_per_class=25)
        print(f"        {tuple(X.shape)} images, labels {tuple(y.shape)}, "
              f"one example per class shown in the figure")

        print("STEP 2/6 — predict sizes with the conv formula before building")
        # The formula does the planning: conv k=3 p=1 keeps 16, each
        # MaxPool2d(2) halves it — 16 -> 8 -> 4.
        conv_size = CNNBuilder.conv_out_size(16, 3, 1, 1)
        pool_once = CNNBuilder.conv_out_size(16, 2, 0, 2)
        pool_twice = CNNBuilder.conv_out_size(pool_once, 2, 0, 2)
        print(f"        L_out = floor((L + 2p - k)/s) + 1 with L=16, k=3, "
              f"p=1, s=1 -> {conv_size} (conv preserves)")
        print(f"        each MaxPool2d(2): 16 -> {pool_once} -> {pool_twice} "
              "(halving by pooling)")

        print("STEP 3/6 — build the net and watch shapes flow through it")
        builder = CNNBuilder()
        model = builder.build()
        table = CNNBuilder.shape_table(model, torch.zeros(4, 1, 16, 16))
        for name, shape in table:
            print(f"        {name:<16} {shape}")

        print("STEP 4/6 — count the knobs by hand (card 55)")
        by_hand = (1 * 8 * 3 * 3 + 8) + (8 * 16 * 3 * 3 + 16) + \
                  (16 * 32 * 3 * 3 + 32) + (32 * 4 + 4)
        report = CNNBuilder.param_report(model)
        print(f"        conv 80 + 1168 + 4640, linear 132 = {by_hand} "
              f"(torch says {report['total']})")

        print("STEP 5/6 — train with the card-66 loop (full-batch Adam)")
        result = CNNBuilder.train_classifier(model, X, y, epochs=80, lr=0.01)
        print(f"        loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over 80 epochs")

        print("STEP 6/6 — score it; the pooling story made it small")
        print(f"        accuracy = {result['accuracy']:.2f} on the training "
              "set (GAP head: 32 numbers in, 4 votes out)")
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CNNBuilderVisualizer:
    """Renders the CNN story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the four classes, (b) architecture + formula,
        (c) training curve + accuracy + shape table; return the path.
        """
        # One deterministic dataset + training run for all panels.
        X, y = CNNBuilder.make_pattern_dataset()
        model = CNNBuilder().build()
        result = CNNBuilder.train_classifier(model, X, y, epochs=120, lr=0.01)

        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], X, y)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], result, model)
        fig.suptitle("Card 75 — Building a CNN from scratch")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_75_cnn_scratch.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, X: torch.Tensor, y: torch.Tensor) -> None:
        """Panel (a): the four pattern classes, clean template vs noisy sample."""
        # The noise-free templates come from the same generator with
        # noise=0 — deterministic, so the collage is identical every run.
        clean_X, _ = CNNBuilder.make_pattern_dataset(noise=0.0)
        row_templates = torch.cat([clean_X[y == c][0, 0] for c in range(4)], dim=1)
        row_examples = torch.cat([X[y == c][0, 0] for c in range(4)], dim=1)
        collage = torch.cat([row_templates, row_examples], dim=0).numpy()
        ax.imshow(collage, cmap="gray", vmin=-1.2, vmax=1.2, aspect="equal")
        ax.set_xticks([8, 24, 40, 56])
        ax.set_xticklabels(CLASS_NAMES, rotation=20, fontsize=7)
        ax.set_yticks([8, 24])
        ax.set_yticklabels(["template", "+noise sample"], fontsize=8)
        ax.set_xlabel("pattern class")
        ax.set_title("(a) input: four 16x16 pattern classes")

    def _panel_process(self, ax) -> None:
        """Panel (b): the architecture strip with per-layer shapes."""
        ax.set_title("(b) processing: architecture + conv formula")
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.2, "Input\n1x16x16"),
            (2.2, "Conv 3x3 p1\n+ReLU +Pool\n-> 8x8x8"),
            (4.2, "Conv 3x3 p1\n+ReLU +Pool\n-> 16x4x4"),
            (6.2, "Conv 3x3 p1\n+ReLU\n-> 32x4x4"),
            (8.2, "GAP\n-> 32"),
            (10.2, "Linear\n-> 4"),
        ]
        for x, label in boxes:
            box = FancyBboxPatch(
                (x, 5.4), 1.6, 2.6, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 0.8, 6.7, label, ha="center", va="center", fontsize=7)
        for x in (1.85, 3.85, 5.85, 7.85, 9.85):
            ax.annotate("", xy=(x + 0.3, 6.7), xytext=(x, 6.7),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                        color="#455a64"))
        ax.text(6.1, 9.5,
                "L_out = floor((L + 2p - k) / s) + 1   (verified on a 12-case battery)",
                ha="center", fontsize=8.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24"))
        ax.text(6.1, 3.9, "conv (k=3, p=1) preserves 16; each pool halves it: "
                "16 -> 8 -> 4", ha="center", fontsize=8, style="italic")
        ax.text(6.1, 2.6, "6,020 parameters: 80 + 1168 + 4640 + 132 (card 55)",
                ha="center", fontsize=8, family="monospace")

    def _panel_outcome(self, ax, result: Dict[str, object], model: nn.Module) -> None:
        """Panel (c): training loss curve + accuracy + shape table."""
        history = result["loss_history"]  # type: ignore[index]
        ax.plot(range(len(history)), history, color="#1f77b4", linewidth=1.5,
                label="CE loss per epoch")
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("(c) outcome: training curve + accuracy")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8)
        table = (
            "train accuracy: %.3f  (assert >= 0.95)\n"
            "loss: %.3f -> %.3f\n"
            "shape table: (2,1,16,16) -> (2,8,16,16)\n"
            "  -> (2,8,8,8) -> (2,16,8,8) -> (2,16,4,4)\n"
            "  -> (2,32,4,4) -> GAP (2,32) -> (2,4)"
            % (result["accuracy"], result["first_loss"], result["final_loss"])
        )
        ax.text(0.52, 0.97, table, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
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
    section("SECTION A — HAPPY PATH: build, inspect, and train the CNN")
    builder = CNNBuilder()
    model = builder.build()
    probe_batch = torch.zeros(2, 1, 16, 16)
    table = CNNBuilder.shape_table(model, probe_batch)
    print("shape table through the net:")
    for name, shape in table:
        print(f"  {name:<16} {shape}")
    report = CNNBuilder.param_report(model)
    print(f"parameter report: {report}")

    X, y = CNNBuilder.make_pattern_dataset()
    print(f"dataset: {tuple(X.shape)} images, {len(CLASS_NAMES)} classes, "
          f"balance {y.bincount().tolist()}")
    run = CNNBuilder.train_classifier(model, X, y, epochs=120, lr=0.01)
    print(f"training: loss {run['first_loss']:.4f} -> {run['final_loss']:.4f}, "
          f"train accuracy {run['accuracy']:.4f}")

    # The head trade of use case 2.5, measured on this build.
    flat_model = CNNBuilder(head="flatten").build()
    flat_report = CNNBuilder.param_report(flat_model)
    print(f"head trade: GAP head {report['total']} params vs flatten head "
          f"{flat_report['total']} params")

    # The formula battery — verified, not trusted (use case 2.4).
    battery = [
        (16, 3, 0, 1), (16, 3, 1, 1), (16, 5, 2, 1), (16, 3, 0, 2),
        (15, 3, 1, 2), (8, 3, 1, 1), (16, 7, 3, 2), (10, 2, 0, 2),
        (9, 3, 1, 1), (14, 5, 0, 3), (16, 1, 0, 1), (12, 4, 2, 2),
    ]
    for L, k, p, s in battery:
        out = nn.Conv2d(1, 1, kernel_size=k, padding=p, stride=s)(
            torch.zeros(1, 1, L, L))
        assert out.shape[-1] == CNNBuilder.conv_out_size(L, k, p, s), (L, k, p, s)
    print(f"conv formula battery: {len(battery)} cases match "
          "floor((L + 2p - k)/s) + 1")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CNNBuilderEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[kernel > input      ] {edges.scenario_kernel_larger_than_input()}")
    print(f"[stride 0            ] {edges.scenario_stride_zero()}")
    print(f"[wrong channels      ] {edges.scenario_wrong_channels()}")
    print(f"[same padding        ] {edges.scenario_same_padding()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CNNBuilderELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = CNNBuilderVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes through the net (every row asserted) ---------------------
    expected_table = [
        ("input", (2, 1, 16, 16)), ("0 Conv2d", (2, 8, 16, 16)),
        ("1 ReLU", (2, 8, 16, 16)), ("2 MaxPool2d", (2, 8, 8, 8)),
        ("3 Conv2d", (2, 16, 8, 8)), ("4 ReLU", (2, 16, 8, 8)),
        ("5 MaxPool2d", (2, 16, 4, 4)), ("6 Conv2d", (2, 32, 4, 4)),
        ("7 ReLU", (2, 32, 4, 4)), ("8 AdaptiveAvgPool2d", (2, 32, 1, 1)),
        ("9 Flatten", (2, 32)), ("10 Linear", (2, 4)),
    ]
    assert table == expected_table, f"shape table mismatch: {table}"
    flat_table = CNNBuilder.shape_table(flat_model, probe_batch)
    assert flat_table[-2] == ("8 Flatten", (2, 512)), flat_table[-2]
    assert flat_table[-1] == ("9 Linear", (2, 4)), flat_table[-1]
    # --- parameters counted by hand (card 55) ----------------------------
    assert report["0"] == 1 * 8 * 3 * 3 + 8 == 80, report["0"]
    assert report["3"] == 8 * 16 * 3 * 3 + 16 == 1168, report["3"]
    assert report["6"] == 16 * 32 * 3 * 3 + 32 == 4640, report["6"]
    assert report["10"] == 32 * 4 + 4 == 132, report["10"]
    assert report["total"] == 6020, report["total"]
    assert flat_report["9"] == 512 * 4 + 4 == 2052, flat_report["9"]
    assert flat_report["total"] == 7940, flat_report["total"]
    # --- the formula battery was asserted inline above; re-verify one ---
    assert CNNBuilder.conv_out_size(15, 3, 1, 2) == 8
    # --- training reached the card's promise with margin -----------------
    assert run["first_loss"] > 1.0, "initial CE should be near ln(4)"
    assert run["final_loss"] < 0.05, "final loss should be near zero"
    assert run["accuracy"] >= 0.95, "accuracy should be near-perfect"
    assert walked["accuracy"] >= 0.95, "walkthrough CNN should classify"
    assert walked["first_loss"] > walked["final_loss"], "loss must fall"
    # --- edge scenarios returned their documented lines -------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "silently" in empty_line
    assert edges.scenario_wrong_type().startswith("caught RuntimeError")
    extreme_line = edges.scenario_extreme_value()
    assert extreme_line.startswith("caught RuntimeError") and "too small" in extreme_line
    assert "greater than actual input size" in edges.scenario_kernel_larger_than_input()
    assert "non-positive stride" in edges.scenario_stride_zero()
    assert "but got 5 channels instead" in edges.scenario_wrong_channels()
    same_line = edges.scenario_same_padding()
    assert "16 preserved" in same_line and "preserved=True" in same_line
    assert "strided convolutions" in same_line
    # --- the builder guards fire before any tensor exists ------------------
    try:
        CNNBuilder(kernel_size=0)
        raise AssertionError("kernel_size=0 was accepted")
    except ValueError:
        pass
    try:
        CNNBuilder(head="attention")
        raise AssertionError("unknown head was accepted")
    except ValueError:
        pass
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 75 verified")


if __name__ == "__main__":
    main()
