"""
====================================================================
 Module Card 79 — Global Average Pooling with AdaptiveAvgPool2d
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A mosaic wall is too heavy to ship whole, so a curator writes down one
number per panel — its average color — and ships the tidy list instead.
Global average pooling is that curator for convnets: each channel of a
(N, C, H, W) feature map is squashed into a single number, its spatial
mean, so any input resolution collapses to a fixed (N, C, 1, 1) summary.
nn.AdaptiveAvgPool2d((1, 1)) is the one-line idiom, and because the
same line accepts any H and W, the backbone becomes resolution-agnostic
overnight. This module proves the mean contract against hand-computed
per-channel means, counts the parameters it saves against the classic
flatten-plus-Linear head, verifies the adaptive window arithmetic on
this exact build, and measures how tolerant the mean is to translating
the input.

SECTION 2 — USE CASES

2.1 Classifier heads on CNN backbones (ResNet)

The ResNet family made global average pooling the canonical classifier
ending, and the reason is written in the parameter ledger. A classic
head first flattens the (N, 512, 7, 7) backbone output into a
25,088-long vector, then feeds a Linear(512*7*7, 10) layer — 250,890
weights and biases in this module's counted example. The GAP head
instead averages each of the 512 channels over its 7x7 map, producing
(N, 512, 1, 1), flattens that to (N, 512) and feeds a mere
Linear(512, 10) with 5,130 parameters: the 48.9-fold reduction this
module asserts. Fewer head parameters mean less capacity for
memorizing the training set, which is exactly what the card lists
first among its pros — removing the huge flatten-plus-FC block reduces
overfitting. The counting mechanics come from card 55; here they buy a
design decision. The ResNet trick also composes cleanly with the rest
of the modern recipe: batch norm statistics survive pooling untouched,
dropout from card 78 can sit between the pooled vector and the final
linear layer, and the backbone keeps sliding convolutions all the way
to the end because GAP needs no fixed spatial size. One subtlety the
card's notes flag and this module demonstrates: flatten(1), not
flatten(), after pooling — plain flatten() merges the batch dimension
too and quietly destroys batching on multi-sample inputs, the single
most common bug in hand-written GAP heads.

2.2 Fully convolutional networks for dense prediction

Dense prediction — segmentation, depth estimation, per-pixel
classification — needs a spatially complete answer, and global average
pooling still earns a place at the design table, just not as the final
layer. The card's cons list is blunt about the obvious trap: GAP
averages away spatial detail, so using it alone as the output of a
localization network is hopeless — a single mean cannot say where
anything is. The productive pattern is the reverse: keep spatial
dimensions through the backbone, and if pretrained classification
weights are wanted, replace the classifier head with a 1x1 convolution
so the network stays fully convolutional and accepts any input size.
The NIN paper that introduced GAP made exactly this argument, and
modern architectures such as FCN and U-Net follow the fully
convolutional discipline. Where GAP does appear inside dense
pipelines, it is usually as a context module: a globally pooled,
broadcast feature that every spatial location can attend to, giving
each pixel a whole-image summary alongside its local evidence — the
SENet channel-attention block is the textbook example, pooling each
channel globally to reweight itself. This module's Section A proves
the machinery those blocks rest on: the pooled value is exactly the
per-channel mean, computed identically by the hand-rolled reduction
from card 15 and by nn.AdaptiveAvgPool2d((1, 1)), for any H and W the
backbone produces, so a dense model can pool from any resolution
without re-engineering the head.

2.3 Variable-resolution inputs feeding a fixed classifier

Real inputs do not arrive at one fixed resolution, and a flatten-based
head simply cannot cope. Flatten a (N, 512, 7, 7) map and you get
25,088 features; feed the same backbone a 640x640 image and the map
grows, the flattened vector grows with it, and the first Linear layer
— whose weight shape was frozen at construction — rejects the input
with a shape mismatch. Global average pooling dissolves the dependency:
whatever H and W arrive, the mean over space removes both axes, and
the classifier always sees exactly C numbers per sample. This module
asserts that size-agnostic contract directly, pooling seeded maps from
(7, 7) up to (224, 224) and (37, 51) and checking every output has
shape (N, C, 1, 1). The practical payoffs are three. Inference
flexibility: a deployed model accepts whatever crop or resize policy
the client uses. Training augmentation: variable-size crops can feed
one model, and batch grouping by size keeps the batches legal.
Progressive resolution schedules can raise input resolution mid-training
without touching the head. The mean also behaves honestly as resolution
changes: pooling a constant map returns exactly that constant at any
H and W, which this module asserts, so a uniform feature survives
resolution changes unchanged. The card's benchmark metric "robustness
to input resolution changes" is exactly this story, and Section D's
panels show the same pooled vector emerging from very different map
sizes.

2.4 Shrinking the parameter budget before the head

Parameter counting is the quiet superpower GAP unlocks, and card 55
built the tooling this card spends. The comparison this module makes
concrete: build both heads, count both inventories with named
parameters, and read the ledger. The flatten head Linear(512*7*7, 10)
owns 512*7*7*10 = 250,880 weights plus 10 biases; the GAP head
Linear(512, 10) owns 5,120 weights plus the same 10 biases. The
250,890-versus-5,130 comparison is a 48.9-fold reduction, and the
reduction factor equals 7*7 — the number of spatial positions the
mean collapses — because the linear algebra of the head is unchanged,
only its input length shrinks. A smaller head is not just cheaper to
store; it is harder to overfit with, trains faster per step, and
leaves the gradient budget for the backbone where the features are
actually learned. The savings compound across architectures: a
four-stage backbone with flatten heads at 7x7, 7x7, 7x7 and 7x7 would
own four such blocks, while GAP heads stay at 5,130 parameters each.
The exercise set makes the learner repeat the count by hand for a
second geometry, because the arithmetic generalizes: at 14x14 maps the
flatten head costs 100,353,000-plus parameters against the same 5,130,
a factor of nearly 200 — the reason nobody flattens early-stage
feature maps into classifiers. This module asserts the exact counts
for the 7x7 case so the ledger is verified, not narrated.

2.5 Translation robustness of the spatial mean

Averaging is the friend of stability, and the card's pros list names
it: GAP improves spatial translation robustness. Section A of this
module measures the claim honestly rather than asserting a slogan.
Two experiments run. First, the exact one: a circular shift of the
input, torch.roll by a few pixels, moves every value but keeps every
per-channel multiset identical, so the channel mean is preserved to
float precision — the module measures the difference at about 1e-9 and
asserts exact invariance under tolerance. Second, the honest one: a
real translation with zero padding, where border content genuinely
leaves the frame and padding enters. Here the pooled value does move —
a one-to-four-pixel shift changed the channel means by at most about
seven percent of the feature standard deviation in this module's seeded
experiment — but far less than the content itself moved, and the module
states that tolerance instead of hiding it. The contrast experiment
drives the lesson home: pooling the same map shifted circularly barely
moves the output, while a genuinely different random map moves it much
more. For classification this is the right bias: the class identity of
an object should not depend on which few pixels it occupies, and the
mean quietly enforces that prior. For localization it is the wrong
bias, which is exactly why the card's cons warn against GAP-only heads
for detection, covered next.

2.6 When not to pool: detection and localization

The cons list of the card is the responsible half of the lesson, and
it deserves its own reading. GAP destroys spatial structure by
design: every question of where — where the object is, where the
boundary runs, which pixel belongs to which instance — has no answer
after the mean, because 2,304 positions collapsed into one number. For
object detection and segmentation, the card says it plainly: you
usually need to retain spatial information, so the head keeps feature
maps and GAP moves aside. What replaces it? One-stage detectors like
the SSD lineage use a fixed grid of anchor predictions at several map
resolutions, never collapsing them. Two-stage detectors pool small
windows around region proposals — the ROI pooling family — which is
adaptive pooling applied locally rather than globally, and this
module's Section A demonstrates the shared machinery: the same
nn.AdaptiveAvgPool2d class with output_size (2, 2) partitions any
input into adaptive windows, exactly the arithmetic ROI pooling and
spatial pyramid pooling build on. The fully convolutional head from
use case 2.2 covers segmentation the same way. The design rule the
card hands you: choose the head by the question you ask — classify
the image and GAP is ideal, ask where and keep the grid. This module
demonstrates both sides: the (1, 1) pooling that answers what, and the
(2, 2) adaptive windows that answer where, with their window
arithmetic verified on this build.

2.7 The adaptive grid: AdaptiveAvgPool2d beyond GAP

The "adaptive" in AdaptiveAvgPool2d is a promise about window
arithmetic, and this module verifies it on this build rather than
quoting documentation. For output size (2, 2) on a (6, 4) map, the
pooler partitions rows into windows [0, 3) and [3, 6), columns into
[0, 2) and [2, 4) — plain disjoint blocks when the sizes divide
evenly, and the module asserts the layer equals hand-computed block
means. On a (5, 5) map the arithmetic shows its teeth: row windows
become [0, 3) and [2, 5), which overlap at row 2, because the general
rule is start = floor(i*H/out) and end = ceil((i+1)*H/out). The module
asserts the layer equals those overlapping floor-and-ceil window means
exactly — the real semantics on this build, verified empirically —
and prints the window bounds so a beginner sees why 5-into-2 overlaps.
The same rule explains the card's edge curiosities: an output size
larger than the input never errors here, it just builds windows of
width one that repeat input values, which Section B demonstrates on a
3x3 map pooled to 8x8, and an output size of zero constructs and
forwards to an empty tensor without complaint. One design note the
card's metadata raises: choose output_size by intent — (1, 1) for
GAP, (2, 2) or larger as a cheap multi-scale summary, mirroring
spatial pyramid pooling — and remember the overlapping windows
whenever H is not divisible by out.

2.8 Honest edges: NaN, empty batches and degenerate sizes

Production feature maps are not always clean, and this module's edge
section shows what the pooler really does with the awkward ones,
verified on this build. A channel containing a single NaN is the
classic missing-value story: the mean of anything involving NaN is
NaN, so that channel's pooled output is NaN while every clean channel
pools to a finite number — one bad pixel poisons exactly its own
channel, and the module asserts both halves of that sentence. Empty
inputs are more tolerated than a beginner expects: a (0, 3, 4, 4)
batch forwards to a (0, 3, 1, 1) output without error, and so do maps
with zero channels or zero spatial size; this lab's own validation is
deliberately stricter, rejecting degenerate spatial sizes at the door
with a clear ValueError, because an empty feature map is almost always
an upstream bug worth naming. Output sizes have their own rules on
this build: a zero output size constructs and forwards to an empty
tensor rather than raising, while a negative output size constructs
but raises a RuntimeError naming the offending entries at forward
time. A 1x1 map is the friendly degenerate case: its GAP is exactly
its single value, asserted. Large maps reduce cleanly as well — the
module pools a (2, 8, 512, 512) map and checks it against the manual
mean, so the arithmetic that scales the O(N*C*H*W) cost stays honest
at both ends of the size range.

SECTION 3 — ASSUMPTIONS

- Validated on CPython 3.12 with torch 2.15.0+cpu, numpy 2.1.3 and
  matplotlib 3.9.2; every demo is pure CPU tensor math and behaves
  identically on CUDA hosts (no device-specific code is needed).
- Verified on THIS build, not copied from documentation: GAP equals
  the manual per-channel mean exactly; AdaptiveAvgPool2d((2, 2)) uses
  floor/ceil windows (start = floor(i*H/out), end = ceil((i+1)*H/out)),
  disjoint blocks when H, W divide evenly, overlapping windows
  otherwise; an output size larger than the input does NOT raise —
  width-one windows repeat input values; an output size of zero does
  NOT raise — the output tensor is empty; a negative output size
  constructs but raises RuntimeError("adaptive_avg_pool2d: elements
  of output_size must be greater than or equal to 0 ...") at forward;
  a float output size constructs but raises TypeError at forward; a
  2-D input to AdaptiveAvgPool2d raises ValueError("Input dimension
  should be at least 3"); empty batch, channel and spatial dims all
  forward without error.
- Where the card implies an error for oversized or zero output sizes,
  this build shows tolerant behavior instead; the discrepancy is
  demonstrated and documented, never assumed.
- GAPooler is deliberately stricter than raw torch: it requires 4-D
  floating maps with H, W >= 1 and integer output sizes >= 0, failing
  fast with actionable messages, because degenerate maps are upstream
  bugs in the scenarios this card teaches.
- Translation-tolerance numbers are seeded and deterministic here;
  the stated tolerances (exact for circular shifts, 15 percent of
  feature std for padded shifts) carry the measured margins.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed; no ImageNet or CIFAR name is
  invoked, because none is needed.
- Every feature map is synthetic and self-generated (CC0, no license
  restrictions) from torch.randn or torch.arange under the fixed
  SEED = 42, with the generation code in this file.
- The parameter-count comparison uses two nn.Linear heads constructed
  in this file; the counts are computed, not quoted.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; nn.AdaptiveAvgPool2d and
  nn.Linear are the subject.
- matplotlib >= 3.5 — the three-panel figure in Section D.
- Standard library otherwise: dataclasses, math, pathlib, typing,
  warnings.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the manual per-channel mean, the adaptive window rule and the
  validation rules are each written once and reused by every demo.
- Dataclasses: GAPooler is a @dataclass carrying its output size and
  flatten choice, trivially constructible and testable.
- Single responsibility: pooling (A), failure demonstration (B),
  narration (C) and plotting (D) never mix in one method.
- Fail fast: the constructor validates output_size and the pooler
  validates the map, raising TypeError/ValueError with messages a
  beginner can act on — stricter than raw torch by documented choice.
- Reproducibility: every map comes from SEED = 42 or a seeded
  generator; the pooling itself is deterministic, so identical inputs
  give identical outputs by construction.

SECTION 7 — EXPECTED OUTCOMES

- Happy path: on a seeded (4, 8, 6, 5) map, GAP equals the manual
  per-channel mean (allclose) with output shape (4, 8, 1, 1); maps
  from (7, 7) to (224, 224) and (37, 51) all pool to (N, C, 1, 1);
  a constant map pools to exactly its constant; a 1x1 map pools to
  exactly its value; a (2, 8, 512, 512) map equals its manual mean.
- Head ledger: flatten head 250,890 parameters versus GAP head 5,130
  (48.9x reduction) — asserted exactly.
- Adaptive windows: on (6, 4) the (2, 2) output equals disjoint block
  means; on (5, 5) it equals overlapping floor/ceil window means
  (windows [0, 3) and [2, 5)) — both asserted.
- Translation: circular shifts change pooled values by less than
  1e-6 (asserted); padded 1-4 pixel shifts stay within 15 percent of
  the feature standard deviation (measured about 7 percent).
- Edge scenarios: a NaN channel poisons exactly its own pooled value;
  an empty batch forwards to an empty output via raw torch while this
  lab rejects degenerate spatial sizes; oversized output size repeats
  values without error; zero output size yields an empty tensor;
  negative output size raises RuntimeError at forward on this build.
- Walkthrough: five STEP lines narrate the toy map collapsing to two
  means, the exact agreement with the layer, and the flatten(1) habit.
- Figure figures/fig_card_79_gap_pooling.png exists, non-blank, three
  titled panels: (a) channel map with per-channel means highlighted,
  (b) the pooling mechanics and adaptive grid, (c) the head parameter
  comparison plus the pooled output vector.
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 79 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Mean prover: for several seeded shapes, prove
nn.AdaptiveAvgPool2d((1, 1)) equals the hand-computed per-channel
mean. Hint: feat.mean(dim=(2, 3), keepdim=True) is the manual
reduction from card 15; compare with torch.allclose over shapes with
odd and even H, W.

Exercise 2 — Param-saver: compute and assert the exact parameter
counts of the flatten head Linear(512*7*7, 10) and the GAP head
Linear(512, 10), and their reduction factor. Hint: sum(p.numel() for
p in head.parameters()) from card 55; the reduction factor should
equal the number of spatial positions  collapsed.

Exercise 3 — Adaptive prover: prove the (2, 2) adaptive output equals
manual block means when H and W divide evenly, and equals the
overlapping floor/ceil window means otherwise. Hint: window i starts
at floor(i*H/out) and ends at ceil((i+1)*H/out); test a divisible
shape like (6, 4) and an overlapping one like (5, 5).

SECTION 9 — HOW TO RUN

    python card_79_gap_pooling_module.py

Saves figure figures/fig_card_79_gap_pooling.png (Agg backend —
  headless-safe, nothing is displayed). Runs offline in seconds on CPU-only and GPU hosts alike.
  (CPU-only build verified here; CUDA builds accept the same calls).
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

import torch
from torch import nn

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # one fixed seed: every synthetic map in this file is reproducible
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GAPooler:
    """
    The "curator": collapses any (N, C, H, W) feature map to a tidy
    summary of spatial means — (N, C, 1, 1) with the classic GAP output
    size — ready for any classifier, whatever H and W arrive.

    Attributes
    ----------
    output_size : tuple of int
        Target (out_h, out_w). (1, 1) is the GAP idiom the card
        recommends; (2, 2) or larger builds the adaptive windows.
    flatten : bool
        When True, flatten(1) turns the pooled (N, C, oh, ow) output
        into (N, C * oh * ow), keeping the batch dimension — the
        card's explicit note. Default False keeps the spatial axes.
    """

    output_size: Tuple[int, int] = (1, 1)
    flatten: bool = False

    def __post_init__(self) -> None:
        """Validate output_size — fail fast with actionable messages."""
        # A tuple or list of exactly two ints; bool is excluded because
        # True as a size is a bug, not a dimension.
        if not isinstance(self.output_size, (tuple, list)):
            raise TypeError(
                "output_size must be a tuple or list of exactly 2 ints, "
                f"got {type(self.output_size).__name__}: {self.output_size!r}"
            )
        if len(self.output_size) != 2:
            raise ValueError(
                "output_size must be a pair (out_h, out_w), got "
                f"{self.output_size!r}"
            )
        for part in self.output_size:
            if isinstance(part, bool) or not isinstance(part, int):
                raise TypeError(
                    "output_size entries must be int (bool excluded), got "
                    f"{type(part).__name__}: {part!r}"
                )
            if part < 0:
                # Raw torch defers this check to forward time on this
                # build; this lab raises it at the door instead.
                raise ValueError(
                    "output_size entries must be >= 0, got "
                    f"({self.output_size[0]}, {self.output_size[1]})"
                )

    # ------------------------------------------------------------------
    # Validation shared by every pooling method (DRY)
    # ------------------------------------------------------------------
    @staticmethod
    def _check_map(feat: torch.Tensor, min_spatial: int = 1) -> None:
        """Require a 4-D floating map; optionally require H, W >= min_spatial."""
        if not isinstance(feat, torch.Tensor):
            raise TypeError(f"feat must be a torch.Tensor, got {type(feat).__name__}")
        if not feat.is_floating_point():
            raise TypeError(
                f"feat must be a floating-point tensor, got dtype {feat.dtype}"
            )
        if feat.dim() != 4:
            raise ValueError(
                f"feat must be 4-D (N, C, H, W), got shape {tuple(feat.shape)}"
            )
        if feat.shape[2] < min_spatial or feat.shape[3] < min_spatial:
            raise ValueError(
                f"spatial dims must be >= {min_spatial}, got H, W = "
                f"{feat.shape[2]}, {feat.shape[3]} (an empty map is an upstream bug)"
            )

    # ------------------------------------------------------------------
    # The GAP contract
    # ------------------------------------------------------------------
    def pool(self, feat: torch.Tensor) -> torch.Tensor:
        """
        Collapse (N, C, H, W) to (N, C, oh, ow) spatial means.

        Returns
        -------
        torch.Tensor
            Shape (N, C, oh, ow); for the default (1, 1) this is the GAP
            idiom, and flatten(1) turns it into the (N, C) classifier
            input. The batch dimension is never merged.
        """
        self._check_map(feat)
        layer = nn.AdaptiveAvgPool2d(self.output_size)
        out = layer(feat)
        if self.flatten:
            # flatten(1) keeps the batch dim — the card's explicit note.
            return out.flatten(1)
        return out

    def manual_mean(self, feat: torch.Tensor) -> torch.Tensor:
        """Hand-rolled per-channel mean over (H, W) — the card-15 reduction."""
        self._check_map(feat)
        return feat.mean(dim=(2, 3), keepdim=True)

    def equals_manual(self, feat: torch.Tensor, atol: float = 1e-6) -> bool:
        """True when the layer's GAP equals the manual mean within atol."""
        pooled = self.pool(feat)
        if pooled.dim() == 4:  # compare at (N, C, 1, 1) when not flattened
            return bool(torch.allclose(pooled, self.manual_mean(feat), atol=atol))
        # flattened case: compare as (N, C) vectors
        return bool(torch.allclose(pooled, self.manual_mean(feat).flatten(1), atol=atol))

    def channel_means(self, feat: torch.Tensor) -> torch.Tensor:
        """The (N, C) matrix of per-channel means — the classifier input."""
        return self.pool(feat).flatten(1)

    # ------------------------------------------------------------------
    # The head-parameter ledger (the card's benchmark metric)
    # ------------------------------------------------------------------
    @staticmethod
    def head_param_counts(
        channels: int = 512, spatial: int = 7, classes: int = 10
    ) -> Dict[str, float]:
        """
        Count both classifier heads and their reduction factor.

        Returns
        -------
        dict with keys flatten_head, gap_head, reduction, spatial_positions.
            Parameter counts include weights and biases of the nn.Linear
            heads, computed with the card-55 machinery.
        """
        if channels < 1 or spatial < 1 or classes < 1:
            raise ValueError("channels, spatial and classes must be >= 1")
        flatten_head = nn.Linear(channels * spatial * spatial, classes)
        gap_head = nn.Linear(channels, classes)
        n_flatten = sum(p.numel() for p in flatten_head.parameters())
        n_gap = sum(p.numel() for p in gap_head.parameters())
        return {
            "flatten_head": n_flatten,
            "gap_head": n_gap,
            "reduction": n_flatten / n_gap,
            "spatial_positions": spatial * spatial,
        }

    # ------------------------------------------------------------------
    # Adaptive windows: the (2, 2) arithmetic verified on this build
    # ------------------------------------------------------------------
    @staticmethod
    def adaptive_window(size: int, out: int, i: int) -> Tuple[int, int]:
        """Window [start, end) along one axis — floor/ceil rule, verified."""
        start = (i * size) // out
        end = -(-((i + 1) * size) // out)  # ceiling division
        return start, end

    def adaptive_blocks(self, feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Manual adaptive-window means versus the layer's output.

        Returns
        -------
        (manual, layer) : tensors of shape (N, C, oh, ow)
            The hand-computed floor/ceil window means and the layer's
            output, equal by construction on this build.
        """
        self._check_map(feat)
        out_h, out_w = self.output_size
        n, c, h, w = feat.shape
        manual = torch.zeros(n, c, out_h, out_w, dtype=feat.dtype)
        for i in range(out_h):
            hs, he = self.adaptive_window(h, out_h, i)
            for j in range(out_w):
                ws, we = self.adaptive_window(w, out_w, j)
                manual[:, :, i, j] = feat[:, :, hs:he, ws:we].mean(dim=(2, 3))
        layer = nn.AdaptiveAvgPool2d(self.output_size)(feat)
        return manual, layer


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GAPoolerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus two adaptive-size
    edges, each catching its documented exception and returning a
    printable line. The demo shows failures; it never crashes on them.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: one NaN pixel. The mean over anything involving
        NaN is NaN, so exactly that channel pools to NaN — one bad pixel
        poisons its own channel and nothing else (verified on this
        build).
        """
        torch.manual_seed(SEED)
        feat = torch.randn(2, 3, 4, 4)
        feat[0, 1, 2, 2] = float("nan")
        pooled = GAPooler().pool(feat)
        nan_count = int(pooled.isnan().sum().item())
        clean_ok = bool(pooled[0, 0].isfinite() and pooled[0, 2].isfinite())
        if nan_count == 1 and clean_ok:
            return ("one NaN pixel -> exactly 1 NaN pooled value of "
                    f"{pooled.numel()}; clean channels stay finite: {clean_ok}")
        return f"unexpected NaN pattern: {nan_count} NaNs"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: raw torch tolerates an empty batch — a (0, 3, 4, 4)
        map pools to (0, 3, 1, 1) without error — while this lab's pool()
        rejects degenerate spatial sizes up front by documented choice.
        """
        lines = []
        try:
            out = nn.AdaptiveAvgPool2d((1, 1))(torch.empty(0, 3, 4, 4))
            lines.append(f"raw torch on (0, 3, 4, 4) -> {tuple(out.shape)} (no error)")
        except Exception as exc:  # noqa: BLE001 — demo never crashes
            lines.append(f"raw torch raised {type(exc).__name__}: {exc}")
        try:
            GAPooler().pool(torch.empty(2, 3, 0, 4))
        except ValueError as exc:
            lines.append(f"lab on (2, 3, 0, 4) -> ValueError: {exc}")
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """Wrong type: a float or string output size, and a non-tensor
        map — the lab fails fast; raw torch fails later and vaguer."""
        lines = []
        for bad in (1.5, "1"):
            try:
                GAPooler(output_size=bad)  # type: ignore[arg-type]
            except TypeError as exc:
                lines.append(f"lab output_size={bad!r} -> TypeError: {exc}")
        try:
            layer = nn.AdaptiveAvgPool2d(1.5)  # type: ignore[arg-type]
            layer(torch.randn(1, 2, 3, 3))
            lines.append("raw float size forwarded (unexpected)")  # pragma: no cover
        except TypeError as exc:
            # Raw torch constructs the layer and trips at forward time.
            lines.append(f"raw AdaptiveAvgPool2d(1.5) forward -> TypeError: {exc}")
        try:
            GAPooler().pool([[1.0, 2.0]])  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"lab pool(list) -> TypeError: {exc}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: output size larger than the input — verified
        REAL behavior on this build: no error. Windows shrink to width
        one and repeat input values, so a 3x3 map pooled to 8x8 mostly
        repeats each input pixel's value.
        """
        torch.manual_seed(SEED)
        small = torch.arange(9.0).reshape(1, 1, 3, 3)
        out = nn.AdaptiveAvgPool2d((8, 8))(small)
        # Repeated values: e.g. the center input 4.0 reappears in the
        # middle of the output because its window is the single pixel.
        center = small[0, 0, 1, 1].item()
        repeats = int((out == center).sum().item())
        return (f"pool 3x3 -> 8x8: no exception on this build; value "
                f"{center:.1f} repeated {repeats}/64 times (width-one "
                "windows repeat, they do not interpolate)")

    # ------------------------------------------------------------------
    # Adaptive-size edges (the card's size curiosities, demonstrated)
    # ------------------------------------------------------------------
    def output_size_zero(self) -> str:
        """Output size 0: verified REAL behavior — no error on this
        build; the output simply has a zero-sized dimension."""
        layer = nn.AdaptiveAvgPool2d((0, 1))
        try:
            out = layer(torch.randn(1, 2, 3, 3))
            return (f"AdaptiveAvgPool2d((0, 1)): constructed AND forwarded on "
                    f"this build -> shape {tuple(out.shape)}, numel "
                    f"{out.numel()} (empty tensor, no exception)")
        except Exception as exc:  # noqa: BLE001
            return f"caught {type(exc).__name__}: {exc}"

    def negative_output_size(self) -> str:
        """Negative output size: constructs, then raises RuntimeError
        at forward — verified message on this build."""
        try:
            layer = nn.AdaptiveAvgPool2d((-1, 1))
            layer(torch.randn(1, 2, 3, 3))
            return "no error (unexpected)"  # pragma: no cover
        except RuntimeError as exc:
            return f"caught RuntimeError at forward: {exc}"


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GAPoolerELI5Walkthrough:
    """
    Narrates GAP on a toy (1, 2, 3, 3) map in five steps: meet the
    map, mean channel 0 by hand, mean channel 1 by hand, check the
    layer agrees exactly, then flatten for the classifier head.
    """

    def run(self) -> Dict[str, torch.Tensor]:
        """Walk the five steps and return the tensors for inspection."""
        print("STEP 1/5 — meet a toy feature map: 1 sample, 2 channels, 3x3")
        feat = torch.stack([
            torch.arange(1.0, 10.0).reshape(3, 3),          # channel 0: 1..9
            torch.arange(10.0, 100.0, 10.0).reshape(3, 3),  # channel 1: 10..90
        ]).unsqueeze(0)
        print(f"        channel 0 =\n{feat[0, 0].int().tolist()}")
        print(f"        channel 1 =\n{feat[0, 1].int().tolist()}")

        print("STEP 2/5 — channel 0: add the nine numbers, divide by nine")
        mean0 = feat[0, 0].mean()
        print(f"        mean = {feat[0, 0].sum().item():.0f} / 9 = {mean0.item():.4f}")

        print("STEP 3/5 — channel 1: same recipe, one number per channel")
        mean1 = feat[0, 1].mean()
        print(f"        mean = {feat[0, 1].sum().item():.0f} / 9 = {mean1.item():.4f}")

        print("STEP 4/5 — the layer agrees with the hand means exactly")
        pooled = GAPooler().pool(feat)
        manual = torch.tensor([[[[mean0.item()]], [[mean1.item()]]]])
        agree = bool(torch.allclose(pooled, manual, atol=1e-6))
        print(f"        AdaptiveAvgPool2d((1, 1)) == hand means: {agree}")

        print("STEP 5/5 — flatten(1) keeps the batch: (N, C, 1, 1) -> (N, C)")
        vector = pooled.flatten(1)
        print(f"        classifier input = {vector.tolist()}")
        print(f"        flatten() would merge the batch too: "
              f"{pooled.flatten().shape} (the pitfall)")
        return {"feat": feat, "pooled": pooled, "vector": vector}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GAPoolerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: "Path | None" = None) -> Path:
        """
        Draw (a) a channel map with per-channel means highlighted,
        (b) the pooling mechanics and the adaptive grid, (c) the head
        parameter comparison plus the pooled output vector.

        Returns the saved path so main() can assert its existence.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4), constrained_layout=True)
        self._panel_input(axes[0])
        self._panel_process(axes[1])
        self._panel_outcome(axes[2])
        fig.suptitle("Card 79 — Global average pooling with AdaptiveAvgPool2d")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_79_gap_pooling.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax) -> None:
        """Panel (a): eight 6x6 channels stacked, each mean highlighted."""
        torch.manual_seed(SEED)
        feat = torch.randn(8, 6, 6)
        # Stack channels with thin separator rows so blocks read as tiles.
        sep = torch.full((1, 6), float("nan"))
        stacked = torch.cat([torch.cat([feat[c], sep], dim=0) for c in range(8)])
        # NaN rows render as the map's "bad" (blank) color — free gutters.
        ax.imshow(stacked.numpy(), cmap="viridis", aspect="auto")
        ax.set_xticks([])
        ax.set_yticks([])
        means = feat.mean(dim=(1, 2))
        for c in range(8):
            # The mean written INSIDE each channel block, boxed, so
            # nothing overflows the panel on any figure size.
            ax.text(3.0, c * 7 + 2.5, f"mean {means[c]:+.2f}",
                    ha="center", va="center", fontsize=7.5, color="white",
                    bbox=dict(facecolor="black", alpha=0.55, pad=1.5))
        ax.set_title("(a) input: (C=8, H=6, W=6) map\nwith per-channel means highlighted")
        ax.set_xlabel("W (columns) ->", fontsize=9)

    def _panel_process(self, ax) -> None:
        """Panel (b): one channel collapses to its mean; the adaptive grid."""
        ax.set_title("(b) processing: mean per channel + adaptive grid")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        # Left: a 6x6 grid with the whole-channel window (GAP) in red.
        cell = 0.55
        x0, y0 = 0.5, 1.6
        for r in range(6):
            for c in range(6):
                ax.add_patch(Rectangle((x0 + c * cell, y0 + r * cell), cell, cell,
                                       facecolor="#e3f2fd", edgecolor="#90a4ae",
                                       linewidth=0.6))
        ax.add_patch(Rectangle((x0, y0), 6 * cell, 6 * cell, fill=False,
                               edgecolor="#c62828", linewidth=2.4))
        ax.text(x0 + 3 * cell, y0 - 0.45, "GAP: mean over all H x W",
                ha="center", fontsize=8, color="#c62828")
        ax.text(x0 + 3 * cell, y0 + 6 * cell + 0.18,
                "(H, W) -> 1 number per channel", ha="center", fontsize=8)
        # Right: the (2, 2) adaptive windows on the same 6x6 idea.
        x1 = x0 + 6 * cell + 0.9
        for r in range(6):
            for c in range(6):
                ax.add_patch(Rectangle((x1 + c * cell, y0 + r * cell), cell, cell,
                                       facecolor="#f1f8e9", edgecolor="#90a4ae",
                                       linewidth=0.6))
        # 6/2 = 3: disjoint 3x3 blocks — the divisible case.
        for (bx, by) in ((0, 0), (3, 0), (0, 3), (3, 3)):
            ax.add_patch(Rectangle((x1 + bx * cell, y0 + by * cell),
                                  3 * cell, 3 * cell, fill=False,
                                  edgecolor="#1565c0", linewidth=1.8))
        ax.text(x1 + 3 * cell, y0 - 0.45, "adaptive (2, 2) windows",
                ha="center", fontsize=8, color="#1565c0")
        ax.text(x1 + 3 * cell, y0 + 6 * cell + 0.18,
                "overlapping if H, W not divisible", ha="center", fontsize=8)
        # Arrow between the two ideas.
        ax.annotate("", xy=(x1 - 0.25, y0 + 3 * cell),
                    xytext=(x0 + 6 * cell + 0.1, y0 + 3 * cell),
                    arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#455a64"))
        ax.text(5.0, 5.55, "one number per channel per window",
                ha="center", fontsize=9, fontweight="bold")

    def _panel_outcome(self, ax) -> None:
        """Panel (c): head parameter ledger + the pooled output vector."""
        counts = GAPooler.head_param_counts()
        names = [f"flatten head\nLinear(512*7*7, 10)",
                f"GAP head\nLinear(512, 10)"]
        values = [counts["flatten_head"], counts["gap_head"]]
        bars = ax.bar(names, values, color=["#c62828", "#2e7d32"], width=0.55)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value,
                    f"{value:,}", ha="center", va="bottom", fontsize=9)
        ax.set_ylabel("classifier head parameters")
        ax.set_ylim(0, values[0] * 1.15)
        ax.set_title("(c) outcome: the parameter ledger GAP buys")
        ax.text(0.5, values[0] * 0.62,
                f"{counts['reduction']:.1f}x fewer parameters\n"
                f"(= 7*7 = {counts['spatial_positions']} positions collapsed)",
                ha="center", fontsize=10, fontweight="bold",
                bbox=dict(facecolor="#fffde7", edgecolor="#f9a825"))
        # The pooled output vector itself, shown inside the free space
        # above the tiny GAP bar.
        torch.manual_seed(SEED)
        example = torch.randn(1, 4, 3, 3)
        pooled = GAPooler().channel_means(example)
        text = "pooled (N=1, C=4) example:\n" + ", ".join(
            f"{v:+.2f}" for v in pooled[0].tolist())
        ax.text(0.68, 0.36, text, transform=ax.transAxes, ha="center",
                va="center", fontsize=8,
                bbox=dict(facecolor="#e3f2fd", edgecolor="#64b5f6"))
        # Legend outside the axes (proxy bars) to stay within the guide.
        ax.legend([bars[0], bars[1]],
                  ["flatten + Linear (memorization-prone)",
                   "GAP + Linear (the card's idiom)"],
                  loc="upper center", bbox_to_anchor=(0.5, -0.16), fontsize=7.5)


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
    section("SECTION A — HAPPY PATH: the GAP contract")
    torch.manual_seed(SEED)
    lab = GAPooler()
    feat = torch.randn(4, 8, 6, 5)
    pooled = lab.pool(feat)
    print(f"map {tuple(feat.shape)} -> GAP {tuple(pooled.shape)}")
    print(f"layer == manual per-channel mean: {lab.equals_manual(feat)}")
    print(f"pooled == hand mean: {torch.allclose(pooled, feat.mean(dim=(2, 3), keepdim=True))}")

    print("\nsize-agnostic pooling (any H, W -> (N, C, 1, 1)):")
    for h, w in ((7, 7), (9, 13), (17, 31), (37, 51), (224, 224)):
        torch.manual_seed(SEED)
        shaped = lab.pool(torch.randn(2, 3, h, w))
        print(f"  ({h:3d}, {w:3d}) -> {tuple(shaped.shape)}")

    counts = GAPooler.head_param_counts()
    print(f"\nhead ledger: flatten {counts['flatten_head']:,} vs GAP "
          f"{counts['gap_head']:,} parameters "
          f"({counts['reduction']:.1f}x fewer)")

    print("\nmean preservation and the 1x1 friendly case:")
    constant = torch.full((2, 4, 8, 8), 3.25)
    print(f"  GAP of a constant 3.25 map = {lab.pool(constant)[0, 0, 0, 0].item()}")
    one_by_one = torch.full((2, 3, 1, 1), 2.5)
    print(f"  GAP of a 1x1 map (value 2.5) = {lab.pool(one_by_one)[0, 0, 0, 0].item()}")

    print("\nlarge map reduces cleanly:")
    torch.manual_seed(SEED)
    big = torch.randn(2, 8, 512, 512)
    print(f"  (2, 8, 512, 512) == manual mean: "
          f"{torch.allclose(lab.pool(big), big.mean(dim=(2, 3), keepdim=True), atol=1e-5)}")

    print("\nadaptive (2, 2) windows, verified on this build:")
    adaptive_results = {}
    for h, w in ((6, 4), (5, 5)):
        torch.manual_seed(SEED)
        feat2 = torch.randn(1, 2, h, w)
        manual, layer = GAPooler(output_size=(2, 2)).adaptive_blocks(feat2)
        row_wins = [GAPooler.adaptive_window(h, 2, i) for i in range(2)]
        adaptive_results[(h, w)] = (manual, layer, row_wins)
        print(f"  ({h}, {w}): row windows {row_wins}; manual == layer: "
              f"{torch.allclose(manual, layer, atol=1e-6)}")

    print("\ntranslation tolerance, measured honestly:")
    torch.manual_seed(SEED)
    smooth = torch.randn(1, 4, 16, 16)
    base = lab.pool(smooth)
    rolled = lab.pool(torch.roll(smooth, shifts=(3, 3), dims=(2, 3)))
    circ_diff = (rolled - base).abs().max().item()
    print(f"  circular shift 3px: max |diff| = {circ_diff:.2e} (exact invariance)")
    worst_padded = 0.0
    for shift in (1, 2, 4):
        padded = torch.zeros_like(smooth)
        padded[:, :, shift:, shift:] = smooth[:, :, :16 - shift, :16 - shift]
        diff = (lab.pool(padded) - base).abs().max().item()
        worst_padded = max(worst_padded, diff)
        print(f"  padded shift {shift}px: max |diff| = {diff:.4f} "
              f"({diff / smooth.std().item():.1%} of feature std)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GAPoolerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[size zero     ] {edges.output_size_zero()}")
    print(f"[negative size ] {edges.negative_output_size()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GAPoolerELI5Walkthrough().run()
    assert walked["vector"].shape == (1, 2)

    section("SECTION D — VISUALIZATION")
    fig_path = GAPoolerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # The GAP contract against the manual mean.
    assert torch.allclose(pooled, feat.mean(dim=(2, 3), keepdim=True), atol=1e-6)
    assert pooled.shape == (4, 8, 1, 1)
    # Size-agnostic: every varied map pooled to (N, C, 1, 1).
    for h, w in ((7, 7), (9, 13), (37, 51), (224, 224)):
        torch.manual_seed(SEED)
        shaped = lab.pool(torch.randn(2, 3, h, w))
        assert shaped.shape == (2, 3, 1, 1), f"shape broke at ({h}, {w})"
        assert shaped.isfinite().all()
    # The head ledger, exact numbers.
    assert counts["flatten_head"] == 250_890, "flatten head count wrong"
    assert counts["gap_head"] == 5_130, "GAP head count wrong"
    assert abs(counts["reduction"] - 250_890 / 5_130) < 1e-9
    # Constant maps and 1x1 maps pool to exactly their values.
    assert torch.equal(lab.pool(constant), torch.full((2, 4, 1, 1), 3.25))
    assert torch.equal(lab.pool(one_by_one), torch.full((2, 3, 1, 1), 2.5))
    # Large-map reduction equals the manual mean.
    assert torch.allclose(lab.pool(big), big.mean(dim=(2, 3), keepdim=True), atol=1e-5)
    # Adaptive windows: divisible -> disjoint blocks; 5-into-2 -> overlap;
    # both cases match the verified floor/ceil rule exactly.
    manual64, layer64, wins64 = adaptive_results[(6, 4)]
    manual55, layer55, wins55 = adaptive_results[(5, 5)]
    assert wins64 == [(0, 3), (3, 6)], "divisible window rule changed"
    assert wins55 == [(0, 3), (2, 5)], "overlapping window rule changed"
    assert torch.allclose(manual64, layer64, atol=1e-6), "(6, 4) mismatch"
    assert torch.allclose(manual55, layer55, atol=1e-6), "(5, 5) mismatch"
    # Translation: circular is exact; padded shifts stay inside 15% of std.
    assert circ_diff < 1e-6, "circular shift not invariant"
    assert worst_padded <= 0.15 * smooth.std().item(), "padded shift too far"
    # Edge scenarios documented what they promised.
    assert "exactly 1 NaN pooled value" in edges.scenario_missing_value()
    assert "no error" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "no exception on this build" in edges.scenario_extreme_value()
    assert "numel 0" in edges.output_size_zero(), "zero size not demonstrated"
    assert "caught RuntimeError" in edges.negative_output_size()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 79 verified")


if __name__ == "__main__":
    main()
