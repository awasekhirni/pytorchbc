"""
====================================================================
 Module Card 98 — Visualizing CNN feature maps and filters
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A CNN is like a chain of photo labs: each layer develops the picture it
received into a new stack of pictures. Forward hooks are little taps you
screw into that chain — each tap copies one layer's picture out so you
can look at it, without changing a single wire of the network. This
module x-rays a tiny CNN: it taps the first and second conv layers,
prints what each picture looks like (edges in layer 1, mushier mixtures
in layer 2), peeks at the learned filter stamps that produced them, and
proves the tapped copy is bit-for-bit identical to what the layer really
computed.

SECTION 2 — USE CASES

2.1 Interpreting what each layer detects (edges, textures, parts)

A convolutional network is a chain of picture-to-picture transforms,
and the fastest way to understand what it learned is to look at the
intermediate pictures themselves. A forward hook taps any layer and
saves the tensor it produced, so you can display, layer by layer, what
the network currently sees. On the tiny CNN built in this module the
effect is visible at two depths. The first layer's four maps are
directly readable because their filters are hand-built: the
vertical-edge channel lights up along vertical boundaries in the input,
the horizontal-edge channel along horizontal ones, the center-surround
channel at isolated bright points. The second layer's maps are mixtures
of pooled first-layer responses, and they are already harder to name.
That observation is the honest, weakened form of the classic depth story
on a two-layer network: early maps stay pixel-aligned with image
structure, deeper maps grow denser and less concentrated, and genuine
object-part abstraction needs far more depth than sixteen-pixel toy
images can show. The module therefore measures the progression instead
of asserting it: the column-energy concentration around a boundary
falls from about 2.13 in the first layer to about 0.80 in the second,
while the active fraction after ReLU rises from about 6.5 percent to
about 34.8 percent. Reading maps this way turns a black box into an
ordered gallery of detectors, and the exact same technique scales
unchanged to pretrained networks with hundreds of channels.

2.2 Debugging dead or uninformative feature maps

When a CNN quietly stops learning, the feature maps usually know before
the loss curve does. A dead channel — one whose map is zero everywhere —
contributes nothing downstream, and a layer where most channels are
dead has effectively lost capacity no matter what the optimizer reports.
This module ships the two instruments that find such damage quickly.
The first is the statistics report: per layer, the mean, the standard
deviation, and the active fraction (the share of positions that survive
ReLU, card 43) turn an unreadable grid of floats into three numbers you
can scan across runs and compare against the expected bands asserted in
the self-checks. The second is the visual zoo: a grid of the first
layer's maps next to the filters that produced them, so a channel that
is flat while its siblings light up is caught by the eye in seconds.
The module also proves the arithmetic identity behind one classic false
alarm: an all-zero input makes the first layer's output equal to the
bias tile exactly (the conv sum itself is zero before bias), verified
with torch.equal on this build, so a map full of one constant value is
the bias leaking, not structure. Empty inputs are refused up front with
a clear ValueError because torch's mean of an empty tensor is NaN —
verified here — and one NaN silently poisons every downstream report
it touches, from dashboards to experiment trackers.

2.3 Model interpretability for reports and demos

For any audience — a reviewer, a client, a classroom — a grid of feature
maps explains a CNN faster than any equation, because the audience
already knows how to read pictures. The module's deliverable is a
designed artifact, not a screenshot: a three-panel figure that shows
(a) the input image and the layer stack drawn as a flow, (b) the hook
mechanics as a diagram — forward pass, the tap on the conv layer, the
captured tensor, the handle being removed — and (c) the resulting zoo of
feature maps beside the first-layer filters. Everything is
reproducible: the input is generated from SEED = 42, the CNN is built by
the same seeded code every run, and the printed numbers (shapes,
statistics, argmax positions) are deterministic on this build, so a
caption stays true when the figure is regenerated months later. That
determinism is what separates an interpretability demo from an anecdote.
The matplotlib Agg backend renders headlessly, so the same figure comes
out of a laptop, a CI job, or a GPU server, and the file lands in
build/figures with a contract name that pipelines can pin. The module
also models honest captioning: it states which claims are measured
(concentration, active fraction) and which are illustrative (a
two-layer net cannot show true high-level abstraction), a habit that
keeps interpretability reports credible. For class-level questions —
which region drove a label — the natural follow-up is Grad-CAM, the
subject of card 99.

2.4 Inspecting first-layer filters as images

A feature map answers where a channel fired; the filter answers what
that channel was looking for, and both pictures belong side by side. In
PyTorch a conv layer stores its filters in weight, a tensor of shape
(out_channels, in_channels, k, k): one learned k-by-k stamp per output
channel, one slice per input channel. For a grayscale net the idiom
conv.weight[:, :1] takes the first input-channel slice of every filter,
yielding (out_ch, 1, k, k) — a grid of images ready to plot, and the
same idiom works on RGB nets, showing the red, green, and blue copies
of each detector separately. This module asserts the slice's shape on
every run because a wrong shape there is almost always a wiring bug:
a transposed or channel-swapped layer still runs and still trains, it
just learns a distorted view of the input that nobody notices until
someone looks. The demo makes the filters readable by construction: the
four hand-set kernels are a Sobel-x vertical edge, a Sobel-y horizontal
edge, a center-surround blob detector, and a diagonal detector, so the
filter grid doubles as a legend for the map grid — each map is the
cross-correlation of the stamp above it with the input image, the
windowed patch operation card 48 shows as unfold. On trained networks
the same grid shows the famous statistics: edge and color-blob
detectors dominate early layers, which is why filter inspection is the
standard first sanity check before believing anything a fine-tune
produced.

2.5 Proving a hook captured exactly what the layer computed

A debugging tool earns trust the same way an instrument does: by
re-measuring something you can compute by hand. The prover pattern in
this module does exactly that for forward hooks. It runs the hooked
model once, captures the conv layer's output through the hook, then
recomputes the very same layer manually on the same input — calling the
layer object directly — and compares the two tensors with torch.equal,
the strictest comparison PyTorch offers: same shape, same dtype, every
element identical. On this CPU build the two paths agree bit-for-bit,
which is not a lucky accident: both evaluate the same deterministic
conv kernel on the same detached values (the capture runs under
torch.no_grad, card 31, and detaches immediately so no autograd
bookkeeping differs). The prover catches a whole family of silent
mistakes at once: hooking the wrong layer, a hook that fires twice and
keeps only the stale copy, an accidental in-place modification between
capture and comparison, and a model whose forward method reorders
layers relative to the module list you tapped. The self-checks assert
the equality for both conv layers, and Exercise 1 extends the proof to
a two-stage manual forward where the prover must chain layer calls in
the right order or fail loudly. If a host ever disagrees (for example a
GPU build selecting different conv algorithms), the exercise hint shows
the honest fallback: torch.allclose with a tight tolerance, stated in
the report rather than hidden.

2.6 Preventing hook leaks across runs

register_forward_hook returns a RemovableHandle, and every registration
must be balanced by a handle.remove() — the card says so, and the reason
is worth seeing rather than trusting. A forgotten hook is silent: it
keeps firing on every later forward, capturing tensors nobody reads, so
memory grows and, worse, a capture dictionary keyed by layer name gets
quietly overwritten or doubled depending on who registered it. This
module demonstrates the lifecycle with a counted hook: one handle fires
exactly once per forward; the same hook registered twice fires twice
per forward (each handle owns an independent registration); after one
remove() only one fire remains; after both, zero. The build also
exposed a trap the card only hints at, verified empirically: torch
2.15.0+cpu accepts a NON-callable hook object at registration time —
register_forward_hook(42) returns a valid handle without any complaint —
and raises TypeError only when the NEXT forward tries to call it, long
after the buggy line scrolled away. Two rules follow. Always store the
handle the moment it is returned, and remove it in a finally block so
even a crashed run cannot leak registrations, which is exactly how the
capture method in Section A is written. And always smoke-test hook
plumbing with one counted forward before wiring hooks into a training
loop, because the failure is deferred by design, not immediate. The
same discipline carries to the backward hooks of card 99's Grad-CAM
lab, where a leaked hook silently doubles captured gradients.

2.7 Tracing one channel's response to a moving stimulus

To find out what a single channel detects, move the stimulus and watch
the response. This module plants one bright pixel in an otherwise black
image, slides it to a chosen position, taps the first conv layer, and
reads out where the center-surround channel's response map peaks. The
result on this build is exact tracking: for every position tested, the
argmax of the response sits on the very pixel that carries the stimulus,
so the peak follows the patch like a spotlight. That is a hands-on
definition of a receptive field — the input region a channel listens
to, here the three-by-three patch its kernel covers — and of a
detector's preference: a channel that tracks a moving dot is a dot
detector, whatever its weights look like. Applied to many channels and
richer stimuli, the same sweep is how systems neuroscience characterized
the simple and complex cells of visual cortex, and it is two lines of
PyTorch with a forward hook. Reading the argmax off a flattened map
uses the divmod idiom (row, col) that card 16 introduced and card 19's
gather exercises rehearsed, and the assertion in the self-checks —
argmax exactly equals the stimulus position across a sweep — is a
margin-free invariant you can only state because the input is synthetic
and the kernel hand-built. On real networks the same technique becomes
activation maximization's cheap cousin: probe a channel with controlled
stimuli before running optimization to see what it prefers.

2.8 Auditing activation statistics across depth

Beside every picture, keep the numbers. For each hooked layer this
module reports three statistics summarizing a map's health in one
glance: the mean (where the layer centers its activity), the standard
deviation (how widely it spreads), and the active fraction — the share
of positions that survive ReLU, the zero-floor behavior card 43 drilled.
On the toy CNN the expected bands are part of the module's contract and
are asserted, not eyeballed: every mean is finite, every standard
deviation is non-negative, and every active fraction lies strictly
between 0 and 1 — with layer one sparse and local (about 6.5 percent
active) and layer two denser (about 34.8 percent), the measurable
beginning of use case 2.1's abstraction ladder. The audit habit pays off
at scale. Comparing one layer's stats across training runs catches drift
such as a schedule change silently saturating a layer; comparing stats
across depth localizes the damage to one block. Statistics also guard
the tooling: the module refuses empty captures because torch computes
the mean of an empty tensor as NaN on this build (verified), and one
NaN spreads through every average built on it. The three numbers are
deliberately cheap — one forward pass under no_grad already produced
the tensors — so there is no
excuse for skipping the audit, and the same three stats are exactly
what the Class Activation Map weights of card 99 are built from.

SECTION 3 — ASSUMPTIONS

- Python 3.12, torch 2.15.0+cpu (CUDA unavailable in this sandbox);
  verified empirically. Code behaves identically on CPU-only and GPU
  hosts: no .cuda() calls, no device literals, every assertion is
  device-agnostic.
- Verified on this build: register_forward_hook's callback receives
  (module, input, output); the returned RemovableHandle removes exactly
  its own registration; a hook does not fire after remove().
- Verified on this build (a trap the card does not spell out):
  register_forward_hook(42) accepts a NON-callable hook at registration
  and raises TypeError("'int' object is not callable") only at the next
  forward. Demonstrated in Section B, not assumed away.
- Verified on this build: Conv2d does NOT raise on a 0-size batch — an
  input (0, 1, 16, 16) forward returns (0, C_out, H, W) and the hook
  captures (0, C_out, H, W). The explorer therefore fail-fasts with
  ValueError, because torch's mean/std of an empty tensor are NaN (std
  also warns about degrees of freedom).
- Verified on this build: a 2D or 5D input raises RuntimeError
  ("Expected 3D (unbatched) or 4D (batched) input to conv2d, ..."), but
  a 3D tensor is ACCEPTED by Conv2d itself as an unbatched (C, H, W)
  input. The explorer demands rank 4 with its own ValueError (clearer
  than the addmm failure a pooled head would raise later), and this
  discrepancy against the naive "wrong rank always raises" reading is
  documented here rather than hidden.
- Verified on this build: the first conv's output on an all-zero input
  equals the bias broadcast exactly (torch.equal True) — the card's
  "maps all zero before bias" statement holds with the bias accounted
  for as an additive tile.
- torch.equal (bitwise) is used for the hook prover and is verified on
  this CPU build; on any host where two separate forwards ever disagreed
  (different conv algorithm selection), torch.allclose is the documented
  fallback, stated in Exercise 1.
- The demo CNN is intentionally NOT trained: its first layer is hand
  built from four named kernels (roles known by construction) and its
  second layer is seeded random, so map interpretation is honest without
  training. Training belongs to cards 75 and 99.
- The early-simple / deeper-abstract progression is demonstrated in a
  weakened, measured form (energy concentration and active fraction
  shift between two layers); no claim of high-level abstraction is made
  for a 2-layer, 16x16-pixel network.
- Headless environment: matplotlib Agg; figures saved, never shown.
- All stochastic code paths (conv2's default init) are fixed by
  torch.manual_seed(SEED) inside build_cnn(); every printed number is
  deterministic on this build.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. All inputs are synthetic and
  self-generated (CC0 — no license restrictions): (a) the quadrant
  image — a 16x16 black canvas with a bright top-left quadrant — built
  by make_quadrant_image(); (b) the single-pixel stimulus images built
  by stimulus_response(); (c) the all-zero image of Section B. The
  generation code lives in this file and re-runs identically under
  SEED = 42.
- The CNN's first-layer filters are four hand-written 3x3 kernels
  (Sobel-x, Sobel-y, center-surround, diagonal) defined in this file;
  the second layer's weights are torch's default init under the seed.
- No dataset name, URL, or license is claimed beyond the above, because
  nothing else is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; nn.Conv2d, hooks, ReLU,
  MaxPool2d and torch.equal are the subject matter.
- matplotlib >= 3.5 — the figure in Section D (Agg backend).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: hook registration/removal and eval-mode handling exist once, in
  capture(); every demo, stat, and figure panel calls it.
- Dataclasses: FeatureMapExplorer and the edge-case class are
  dataclasses, trivially instantiable and inspectable.
- Single responsibility: capture (A), failure demonstration (B),
  narrated teaching (C), plotting (D), and the driver (E) never merge.
- Fail fast: every public method validates its inputs before any tensor
  op, with TypeError for types and ValueError for shapes/ranks.
- Reproducibility: SEED = 42 fixes the only random draw (conv2's init);
  everything else is deterministic arithmetic, so asserts carry margin.

SECTION 7 — EXPECTED OUTCOMES

- Happy path: capture() returns the conv1 output with shape
  (1, 4, 16, 16) and the conv2 output with shape (1, 8, 8, 8) —
  (batch, out_ch, H', W'); both equal manual forwards (torch.equal);
  captured tensors have grad_fn None (captured under no_grad, card 31).
- filter_slices() returns shape (4, 1, 3, 3); the four filters are the
  hand-built kernels (vertical edge, horizontal edge, center-surround,
  diagonal edge).
- activation_stats(): conv1 mean/std finite, active fraction after ReLU
  about 0.065; conv2 active fraction about 0.348; all fractions within
  (0, 1).
- structure_alignment(): the |vertical-edge| channel's interior argmax
  lands on the internal boundary column 7 (within 1.5 of 7.5), the
  horizontal-edge channel on boundary row 7, the center-surround channel
  at the quadrant's inner corner (7, 7), the diagonal channel on the
  boundary cross — all deterministic for this seed and image.
- layer_character(): first-layer column-energy concentration about
  2.13, second layer about 0.80 (assert c1 > 2 * c2); active fractions
  assert c2 > 3 * c1.
- stimulus_response(): the center-surround channel's argmax equals the
  stimulus position exactly for every tested position.
- hook_lifecycle(): one handle -> 1 fire per forward; after remove() ->
  0; the same hook registered twice -> 2 fires.
- Edge cases: missing hook target (None) -> AttributeError
  "'NoneType' object has no attribute 'register_forward_hook'"; empty
  batch -> raw torch returns a 0-size batch (documented) and the
  explorer raises ValueError; wrong type (a non-module, or a
  non-callable hook) -> AttributeError at registration or TypeError at
  the next forward (verified, documented); all-zero input -> conv1
  output equals the bias tile exactly.
- Walkthrough: six numbered steps narrate build, capture, proof, stats,
  stimulus tracking, and cleanup.
- Figure: figures/fig_card_98_feature_maps.png — three titled panels
  (a) input + CNN stack, (b) hook mechanics, (c) feature maps + filters
  grid; non-blank, deterministic.
- Self-checks: main() ends with assertions over every invariant above;
  a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Hook prover: register a forward hook on the SECOND conv
layer (index 3), run the model, and assert the captured tensor is
torch.equal to a manual two-stage forward (the prefix model[:3] applied
to the image, then layer 3 applied to that result). Hint: the sequential
prefix model[:3] is itself callable; compare under torch.no_grad, and if
your host ever fails bitwise equality, fall back to torch.allclose and
say so.

Exercise 2 — Filter prover: assert filter_slices() has shape (4, 1, 3,
3), assert the vertical-edge slice equals the hand-built Sobel-x kernel
with torch.equal, and save a labeled filter grid figure. Hint: compare
against a fresh tensor built with torch.tensor([[...]]) — do not slice
the model's own weight twice and call it independent.

Exercise 3 — Stimulus prover: sweep a single bright pixel over at least
six positions and assert the center-surround channel's argmax equals
the stimulus position exactly for every one; plot argmax against true
position. Hint: convert flat argmax to (row, col) with divmod; keep
positions at least one pixel inside the border so zero-padding cannot
create a competing corner response.

SECTION 9 — HOW TO RUN

    python card_98_feature_maps_module.py

Saves figure figures/fig_card_98_feature_maps.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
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
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes conv2's default init so every build_cnn() is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Layer indices inside the nn.Sequential built by build_cnn().
CONV1_INDEX = 0  # conv1 -> ReLU -> MaxPool2d -> conv2 -> ReLU
CONV2_INDEX = 3

# Roles of the four hand-built first-layer kernels (indices 0..3).
FILTER_NAMES: Tuple[str, ...] = (
    "vertical edge",
    "horizontal edge",
    "center-surround",
    "diagonal edge",
)
CENTER_CHANNEL = 2  # the center-surround detector used by the stimulus demo


def _hand_filters() -> torch.Tensor:
    """
    The four 3x3 teaching kernels of the first layer, stacked (4, 1, 3, 3).

    Hand-built on purpose: interpretation is honest without training when
    we KNOW each filter's role by construction (training is cards 75/99).
    """
    return torch.stack(
        [
            torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]),
            torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]),
            torch.tensor([[-1.0, -1.0, -1.0], [-1.0, 8.0, -1.0], [-1.0, -1.0, -1.0]]),
            torch.tensor([[0.0, 1.0, 2.0], [-1.0, 0.0, 1.0], [-2.0, -1.0, 0.0]]),
        ]
    ).unsqueeze(1)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class FeatureMapExplorer:
    """
    The "x-ray machine": taps conv layers with forward hooks, captures
    their feature maps, exposes filters and statistics, and proves the
    captures are exact.

    Attributes
    ----------
    image_size : int
        Side length of the square demo images (>= 8 so pooling and the
        structural assertions keep their margins).
    seed : int
        Seed for build_cnn()'s random second layer; identical on every
        build so all printed numbers are deterministic.
    """

    image_size: int = 16
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        for name, value in (("image_size", self.image_size), ("seed", self.seed)):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if self.image_size < 8:
            raise ValueError(
                f"image_size must be >= 8 so pooled maps stay meaningful, "
                f"got {self.image_size}"
            )
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")

    # ------------------------------------------------------------------
    # The tiny CNN and its toy inputs
    # ------------------------------------------------------------------
    def build_cnn(self) -> nn.Sequential:
        """
        Assemble the two-conv teaching CNN.

        Layer 1: four HAND-BUILT 3x3 kernels (bias 0) — the interpretable
        detectors of the zoo. Layer 2: a seeded default-init conv, the
        "already harder to name" mixture layer of use case 2.1. MaxPool
        halves the spatial size between them, mirroring card 75's shape
        arithmetic: (1,1,16,16) -> (1,4,16,16) -> (1,4,8,8) -> (1,8,8,8).
        """
        torch.manual_seed(self.seed)  # same conv2 init on every call
        conv1 = nn.Conv2d(1, 4, 3, padding=1, bias=True)
        with torch.no_grad():
            conv1.weight.copy_(_hand_filters())
            # Zero bias: an all-zero input then produces all-zero maps,
            # which Section B verifies against the bias-tile identity.
            conv1.bias.zero_()
        conv2 = nn.Conv2d(4, 8, 3, padding=1, bias=True)
        return nn.Sequential(
            conv1,            # index 0  (CONV1_INDEX)
            nn.ReLU(),        # index 1
            nn.MaxPool2d(2),  # index 2
            conv2,            # index 3  (CONV2_INDEX)
            nn.ReLU(),        # index 4
        )

    def make_quadrant_image(self) -> torch.Tensor:
        """
        The demo input: 16x16 black canvas, bright top-left quadrant.

        Deterministic (no randomness at all), and full of readable
        structure: one internal vertical boundary, one horizontal one,
        and four corners — exactly the structures the hand-built
        first-layer kernels respond to.
        """
        image = torch.zeros(1, 1, self.image_size, self.image_size)
        half = self.image_size // 2
        image[..., :half, :half] = 1.0
        return image

    # ------------------------------------------------------------------
    # Input validation (shared by every public method that takes an x)
    # ------------------------------------------------------------------
    def _validate_image(self, x: object) -> torch.Tensor:
        """
        Reject bad inputs before any torch op runs.

        Raises
        ------
        TypeError
            If x is not a torch.Tensor at all.
        ValueError
            If the rank is not 4, the batch is empty, the channel count
            is not 1, or the dtype is not floating. Raw torch's own
            behavior differs subtly (a 3D input is accepted by conv2d as
            UNBATCHED, an empty batch is accepted silently) — verified in
            Section B — so the explorer fail-fasts with clearer errors.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(f"x must be a torch.Tensor, got {type(x).__name__}")
        if x.dim() != 4:
            raise ValueError(
                f"x must have rank 4 (N, C, H, W), got rank {x.dim()} with "
                f"shape {tuple(x.shape)}"
            )
        if x.shape[0] < 1:
            raise ValueError(
                f"x must contain at least one image, got batch size {x.shape[0]} "
                "(torch itself would forward a 0-size batch silently — "
                "the stats would be NaN)"
            )
        if x.shape[1] != 1:
            raise ValueError(
                f"this CNN takes 1-channel images, got {x.shape[1]} channels"
            )
        if not x.is_floating_point():
            raise ValueError(
                f"x must have a floating dtype, got {x.dtype} "
                "(conv weights are float)"
            )
        return x

    # ------------------------------------------------------------------
    # The hook machinery (the card's core API)
    # ------------------------------------------------------------------
    def capture(
        self, model: nn.Module, x: torch.Tensor, layer: nn.Module
    ) -> torch.Tensor:
        """
        Run one forward pass and return the hooked layer's output.

        The registration is ALWAYS balanced: the handle is removed in a
        finally block, so even a crashed forward cannot leak the hook
        (use case 2.6). The forward runs under torch.no_grad (card 31),
        in eval mode, and the hook detaches — so the returned map is a
        plain value with grad_fn None, ready for inspection and plotting.

        Raises
        ------
        TypeError
            If layer is not an nn.Module (torch itself would raise
            AttributeError on the missing method — Section B shows it).
        ValueError
            If x is not a valid image (see _validate_image) or the hooked
            layer never ran (not part of this model's forward path).
        """
        x = self._validate_image(x)
        if not isinstance(layer, nn.Module):
            raise TypeError(
                "layer must be an nn.Module to hook, got "
                f"{type(layer).__name__}"
            )
        captured: List[torch.Tensor] = []

        def _hook(_module: nn.Module, _inputs: tuple, output: torch.Tensor) -> None:
            captured.append(output.detach())

        handle = layer.register_forward_hook(_hook)
        was_training = model.training
        model.eval()  # inspect maps the way the card prescribes
        try:
            with torch.no_grad():
                model(x)
        finally:
            handle.remove()  # the leak-proof counterpart to registration
            model.train(was_training)
        if not captured:
            raise ValueError(
                "the hooked layer produced no output — is it actually part "
                "of this model's forward path?"
            )
        return captured[0]

    def manual_forward(
        self, model: nn.Module, x: torch.Tensor, layer: nn.Module
    ) -> torch.Tensor:
        """
        Recompute the layer's output by hand: walk the model's own module
        chain, feeding each child the previous output, until the target
        layer is reached — then call it directly (Exercise 1 builds the
        same two-stage computation by hand).

        Runs under the same no_grad discipline so the prover compares
        pure values. Falls back to layer(x) when the target is not part
        of the model's direct child chain (e.g. a bare module); walking
        nested sub-modules generically is impossible without knowing the
        forward order, and this module's models are flat Sequentials.
        """
        x = self._validate_image(x)
        with torch.no_grad():
            current = x
            for module in model.children():
                if module is layer:
                    return layer(current)
                current = module(current)
        return layer(x)

    def capture_matches_manual(
        self, model: nn.Module, x: torch.Tensor, layer: nn.Module
    ) -> bool:
        """
        The prover of use case 2.5: torch.equal(hook capture, manual).

        torch.equal is bitwise — the strictest comparison available. It
        is verified on this CPU build; Exercise 1 carries the allclose
        fallback for hosts whose conv algorithm selection may differ.
        """
        hooked = self.capture(model, x, layer)
        manual = self.manual_forward(model, x, layer)
        return torch.equal(hooked, manual)

    # ------------------------------------------------------------------
    # Filters and statistics
    # ------------------------------------------------------------------
    def filter_slices(self, model: nn.Module) -> torch.Tensor:
        """
        The first conv layer's filters as a (out_ch, 1, k, k) image grid.

        conv.weight has shape (out_ch, in_ch, k, k); the [:, :1] slice
        takes the first INPUT channel of every filter — the standard
        idiom for plotting, which for RGB nets would show one panel per
        color channel per filter.
        """
        convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
        if not convs:
            raise ValueError("model contains no nn.Conv2d layer to inspect")
        return convs[0].weight.detach()[:, :1]

    def activation_stats(
        self, maps: Dict[str, torch.Tensor]
    ) -> Dict[str, Dict[str, float]]:
        """
        Per-layer mean, std, and the ReLU active fraction (use case 2.8).

        Raises
        ------
        ValueError
            If any map is empty (torch's mean/std of an empty tensor are
            NaN on this build — verified — and NaN would silently poison
            every downstream report) or not a floating tensor.
        """
        stats: Dict[str, Dict[str, float]] = {}
        for name, tensor in maps.items():
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"map {name!r} must be a Tensor, got {type(tensor).__name__}")
            if tensor.numel() == 0:
                raise ValueError(
                    f"map {name!r} is empty — stats would be NaN (verified: "
                    "torch returns nan for mean/std of an empty tensor)"
                )
            if not tensor.is_floating_point():
                raise ValueError(f"map {name!r} must be floating, got {tensor.dtype}")
            stats[name] = {
                "mean": tensor.mean().item(),
                "std": tensor.std().item(),
                # The fraction of positions ReLU keeps (card 43): the
                # "is this channel alive" health number.
                "active_fraction": (F.relu(tensor) > 0).float().mean().item(),
            }
        return stats

    # ------------------------------------------------------------------
    # The demos the card demands
    # ------------------------------------------------------------------
    def stimulus_response(
        self, model: nn.Module, row: int, col: int
    ) -> Tuple[int, int]:
        """
        Plant a bright pixel at (row, col); return where the
        center-surround channel's response peaks.

        The receptive-field demo of use case 2.7: the peak should sit
        exactly on the stimulus, so a moving pixel drags the response
        peak with it like a spotlight.

        Raises
        ------
        ValueError
            If (row, col) falls outside the image.
        """
        for name, value in (("row", row), ("col", col)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if not 0 <= value < self.image_size:
                raise ValueError(
                    f"{name} must be in [0, {self.image_size}), got {value}"
                )
        image = torch.zeros(1, 1, self.image_size, self.image_size)
        image[0, 0, row, col] = 1.0
        response = self.capture(model, image, model[CONV1_INDEX])
        channel = response[0, CENTER_CHANNEL]
        flat = int(channel.argmax())
        return divmod(flat, channel.shape[-1])

    def structure_alignment(
        self, model: nn.Module, x: torch.Tensor
    ) -> Dict[str, Dict[str, object]]:
        """
        Where each hand-built channel peaks on the quadrant image.

        The conv1 capture is PRE-ReLU, so both edge polarities are
        present; magnitude |map| is the edge-strength surface. The
        1-pixel pad border is cropped first, because zero-padding makes
        the image frame itself look like an edge (an honest artifact
        worth teaching, but not part of the image's structure).

        Returns a dict per channel: its interior argmax position and
        whether it sits on the structural element that channel is
        supposed to detect (boundary line for the edge/diagonal
        detectors, the quadrant's inner corner for center-surround).
        """
        raw = self.capture(model, x, model[CONV1_INDEX])
        interior = raw[0, :, 1:-1, 1:-1]  # crop the pad-artifact border
        width = interior.shape[-1]
        half = self.image_size // 2
        boundary = half - 0.5  # the internal edge sits between cols/rows 7|8
        corner = (half - 1, half - 1)  # the quadrant's inner corner
        report: Dict[str, Dict[str, object]] = {}
        for ch, name in enumerate(FILTER_NAMES):
            magnitude = interior[ch].abs()
            flat = int(magnitude.argmax())
            r, c = divmod(flat, width)
            r += 1  # map cropped coordinates back to image coordinates
            c += 1
            if name == "vertical edge":
                ok = abs(c - boundary) <= 1.5
            elif name == "horizontal edge":
                ok = abs(r - boundary) <= 1.5
            elif name == "center-surround":
                ok = max(abs(r - corner[0]), abs(c - corner[1])) <= 1.5
            else:  # diagonal edge: on the boundary cross is enough
                ok = min(abs(c - boundary), abs(r - boundary)) <= 1.5
            report[name] = {"argmax": (r, c), "aligned": ok}
        return report

    def layer_character(
        self, model: nn.Module, x: torch.Tensor
    ) -> Dict[str, float]:
        """
        The measured early-vs-deeper story of use case 2.1 (honest form).

        Two hooks, ONE forward pass (the pattern from the card's code
        snippet). Reports, per layer: the column-energy concentration of
        the vertical-edge evidence around the image's internal boundary,
        and the post-ReLU active fraction. Layer 1 keeps its energy in a
        tight band on the structure; layer 2 (mixtures + bias) spreads
        it out and activates more of the map.
        """
        maps: Dict[str, torch.Tensor] = {}
        handles = [
            model[CONV1_INDEX].register_forward_hook(
                lambda m, i, o: maps.__setitem__("layer1", o.detach())
            ),
            model[CONV2_INDEX].register_forward_hook(
                lambda m, i, o: maps.__setitem__("layer2", o.detach())
            ),
        ]
        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                model(x)
        finally:
            for handle in handles:
                handle.remove()
            model.train(was_training)

        def _concentration(mag: torch.Tensor, band_lo: int, band_hi: int) -> float:
            # fraction of column-energy inside the boundary band,
            # normalized by the band's share of columns: 1.0 = spread
            # evenly, >1 = concentrated on the structure.
            profile = (mag ** 2).sum(dim=-2)
            profile = profile / profile.sum()
            band_share = (band_hi - band_lo) / mag.shape[-1]
            return (profile[band_lo:band_hi].sum() / band_share).item()

        half = self.image_size // 2
        l1_mag = maps["layer1"][0, 0].abs()          # vertical-edge channel
        l2_band_lo, l2_band_hi = half // 2 - 1, half // 2 + 2
        l2_values = [
            _concentration(maps["layer2"][0, ch].abs(), l2_band_lo, l2_band_hi)
            for ch in range(maps["layer2"].shape[1])
        ]
        post1 = F.relu(maps["layer1"])
        post2 = F.relu(maps["layer2"])
        return {
            "layer1_concentration": _concentration(l1_mag, half - 2, half + 3),
            "layer2_concentration": sum(l2_values) / len(l2_values),
            "layer1_active_fraction": (post1 > 0).float().mean().item(),
            "layer2_active_fraction": (post2 > 0).float().mean().item(),
        }

    def hook_lifecycle(
        self, model: nn.Module, x: torch.Tensor
    ) -> Dict[str, int]:
        """
        The counted-fire demonstration of use case 2.6.

        Returns how many times a hook fired per forward pass: with one
        registration (expect 1), after remove() (expect 0), and with the
        same hook registered twice (expect 2 — each handle owns its own
        registration, which is exactly why leaked handles double-capture).
        """
        self._validate_image(x)
        fires: List[int] = []

        def _hook(_module: nn.Module, _inputs: tuple, _output: torch.Tensor) -> None:
            fires.append(1)

        h1 = model[CONV1_INDEX].register_forward_hook(_hook)
        try:
            with torch.no_grad():
                model(x)
            one = len(fires)
        finally:
            h1.remove()
        fires.clear()
        with torch.no_grad():
            model(x)
        after_remove = len(fires)

        h2 = model[CONV1_INDEX].register_forward_hook(_hook)
        h3 = model[CONV1_INDEX].register_forward_hook(_hook)
        try:
            fires.clear()
            with torch.no_grad():
                model(x)
            double = len(fires)
        finally:
            h2.remove()
            h3.remove()
        return {
            "fired_with_one_handle": one,
            "fired_after_remove": after_remove,
            "fired_with_two_handles": double,
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class FeatureMapExplorerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — each catching its documented
    exception and returning a printable line. The demo shows failures;
    it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the hook target is None (a layer that is absent).

        Verified on this build: AttributeError fires at the attribute
        lookup, before any tensor exists.
        """
        try:
            None.register_forward_hook(  # type: ignore[attr-defined]
                lambda _module, _inputs, _output: None
            )
        except AttributeError as exc:
            return f"caught AttributeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_empty_input(self) -> str:
        """
        Empty input: a 0-size batch.

        Verified on this build: raw torch does NOT raise — Conv2d happily
        returns a (0, C_out, H, W) batch, and the hook captures (0, C, H,
        W) too. The trap is downstream: the mean of an empty tensor is
        NaN (std even warns about degrees of freedom). The explorer
        therefore fail-fasts with ValueError instead of letting NaN out.
        """
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        empty = torch.zeros(0, 1, explorer.image_size, explorer.image_size)
        with torch.no_grad():
            raw_out = model(empty)  # VERIFIED: no exception here
        nan_mean = raw_out.mean().item()  # VERIFIED: nan on this build
        try:
            explorer.capture(model, empty, model[CONV1_INDEX])
        except ValueError as exc:
            return (
                f"raw torch forwards a 0-size batch silently "
                f"(shape {tuple(raw_out.shape)}, mean={nan_mean}); "
                f"the explorer refuses it: caught ValueError: {exc}"
            )
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type, twice over.

        (1) Hooking a non-module: a string raises AttributeError on this
        build (torch looks up the method, finds none). (2) The sneakier
        one, VERIFIED on this build: register_forward_hook(42) accepts a
        NON-CALLABLE hook at registration — a valid handle comes back,
        no complaint — and TypeError fires only when the NEXT forward
        tries to call it. Deferred failure is why hook bugs feel random.
        """
        lines: List[str] = []
        try:
            "conv1".register_forward_hook(  # type: ignore[attr-defined]
                lambda _module, _inputs, _output: None
            )
        except AttributeError as exc:
            lines.append(f"non-module: caught AttributeError: {exc}")
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        handle = model[CONV1_INDEX].register_forward_hook(42)  # type: ignore[arg-type]
        try:
            try:
                with torch.no_grad():
                    model(explorer.make_quadrant_image())
            except TypeError as exc:
                lines.append(
                    "non-callable hook: registered silently, then at the "
                    f"next forward caught TypeError: {exc}"
                )
        finally:
            handle.remove()  # even the bad registration is balanced
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: an all-zero input.

        The card's claim, made precise and verified with torch.equal on
        this build: the conv sum ("before bias") is exactly zero, so the
        first layer's output equals the bias tile broadcast — with this
        CNN's zero bias, the maps are all zero. Not an error: an identity
        worth knowing when you wonder why a layer "died".
        """
        explorer = FeatureMapExplorer()
        model = explorer.build_cnn()
        zeros = torch.zeros(1, 1, explorer.image_size, explorer.image_size)
        with torch.no_grad():
            out = model[CONV1_INDEX](zeros)
        bias = model[CONV1_INDEX].bias.detach()
        equals_bias = torch.equal(out, bias.view(1, -1, 1, 1).expand_as(out))
        return (
            f"all-zero input: conv1 output == bias tile exactly "
            f"(torch.equal={equals_bias}); with the zero bias of this CNN "
            "the maps are all zero (the pre-bias sum is exactly 0)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class FeatureMapExplorerELI5Walkthrough:
    """
    Narrates the whole card in six plain-language steps on toy data, as
    if explaining to a five-year-old: build the machine, shine a picture
    through it, tap one layer, prove the tap, read the numbers, unscrew
    the tap again.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps; return the artifacts for reuse
        (the model and image feed Sections D and E — DRY).
        """
        explorer = FeatureMapExplorer()

        print("STEP 1/6 — build the tiny CNN")
        model = explorer.build_cnn()
        print("        4 hand-built detectors in layer 1, 8 seeded mixtures in layer 2")

        print("STEP 2/6 — make a picture with obvious structure")
        image = explorer.make_quadrant_image()
        print(f"        a {explorer.image_size}x{explorer.image_size} canvas, "
              "bright in the top-left quadrant")

        print("STEP 3/6 — screw a tap (forward hook) onto layer 1 and look")
        layer1_map = explorer.capture(model, image, model[CONV1_INDEX])
        print(f"        captured shape: {tuple(layer1_map.shape)} "
              "(batch, channels, height, width)")

        print("STEP 4/6 — prove the tap caught the truth")
        proved = explorer.capture_matches_manual(model, image, model[CONV1_INDEX])
        print(f"        captured == manual forward, torch.equal: {proved}")

        print("STEP 5/6 — read the health numbers")
        layer2_map = explorer.capture(model, image, model[CONV2_INDEX])
        stats = explorer.activation_stats(
            {"layer1 (pre-ReLU)": layer1_map, "layer2 (pre-ReLU)": layer2_map}
        )
        for name, s in stats.items():
            print(f"        {name}: mean {s['mean']:+.4f}, std {s['std']:.4f}, "
                  f"active(ReLU>0) {s['active_fraction']:.4f}")

        print("STEP 6/6 — sweep a bright pixel; the center detector follows it")
        for pos in (3, 9, 13):
            r, c = explorer.stimulus_response(model, pos, pos)
            print(f"        stimulus at ({pos}, {pos}) -> response peak at ({r}, {c})")

        return {"model": model, "image": image, "layer1_map": layer1_map,
                "layer2_map": layer2_map, "stats": stats, "proved": proved}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class FeatureMapExplorerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        model: nn.Sequential,
        image: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input + CNN stack, (b) the hook mechanics,
        (c) the feature-map zoo + first-layer filters.

        Returns the saved path so main() can assert the file exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], model, image)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], model, image)
        fig.suptitle("Card 98 — Visualizing CNN feature maps and filters")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_98_feature_maps.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, model: nn.Sequential, image: torch.Tensor) -> None:
        """Panel (a): the quadrant image and the layer stack beside it."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("(a) input: quadrant image + CNN stack")
        # the image itself, as an inset on the left of the panel
        inset = ax.inset_axes([0.04, 0.28, 0.34, 0.52])
        inset.imshow(image[0, 0].numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_xlabel(f"{image.shape[-1]}x{image.shape[-1]} px", fontsize=8)
        # the stack of layers with their output shapes (card 75 arithmetic)
        stack = [
            ("conv1  (4 filters)", "(1, 4, 16, 16)"),
            ("ReLU", "(1, 4, 16, 16)"),
            ("MaxPool2d(2)", "(1, 4, 8, 8)"),
            ("conv2  (8 filters)", "(1, 8, 8, 8)"),
            ("ReLU", "(1, 8, 8, 8)"),
        ]
        for i, (name, shape) in enumerate(stack):
            y = 8.3 - i * 1.55
            box = FancyBboxPatch(
                (4.4, y - 0.55), 4.9, 1.1, boxstyle="round,pad=0.08",
                linewidth=1.3, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(4.65, y + 0.16, name, fontsize=8.5, va="center")
            ax.text(4.65, y - 0.28, f"out {shape}", fontsize=7.5,
                    va="center", color="#37474f")
            if i > 0:
                ax.annotate(
                    "", xy=(6.8, y + 0.5), xytext=(6.8, y + 1.02),
                    arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#455a64"),
                )

    def _panel_process(self, ax) -> None:
        """Panel (b): the hook mechanics — forward pass, tap, capture, remove."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("(b) process: a forward hook taps layer 1")
        boxes = [
            (1.0, 7.6, "input x\n(1, 1, 16, 16)"),
            (4.0, 7.6, "conv1\nforward"),
            (7.4, 7.6, "ReLU, pool,\nconv2 ..."),
        ]
        for x, y, label in boxes:
            box = FancyBboxPatch(
                (x, y - 0.8), 2.1, 1.6, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 1.05, y, label, ha="center", va="center", fontsize=8)
        for x0 in (3.1, 6.1):
            ax.annotate(
                "", xy=(x0 + 0.9, 7.6), xytext=(x0, 7.6),
                arrowprops=dict(arrowstyle="->", linewidth=1.3, color="#455a64"),
            )
        # the tap: hook fires AFTER conv1 returns its output
        ax.annotate(
            "", xy=(5.05, 4.3), xytext=(5.05, 6.75),
            arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#c62828"),
        )
        ax.text(5.3, 5.5, "hook(module, input, output)\nfires right after conv1",
                fontsize=8, color="#c62828")
        capture = FancyBboxPatch(
            (2.6, 2.3), 4.9, 1.6, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#2e7d32", facecolor="#c8e6c9",
        )
        ax.add_patch(capture)
        ax.text(5.05, 3.1, "captured.append(output.detach())\nplain values, grad_fn=None (card 31)",
                ha="center", va="center", fontsize=8)
        remove = FancyBboxPatch(
            (2.6, 0.3), 4.9, 1.3, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#6a1b9a", facecolor="#e1bee7",
        )
        ax.add_patch(remove)
        ax.text(5.05, 0.95, "handle.remove() when done —\nleaked hooks double-capture later runs",
                ha="center", va="center", fontsize=8, color="#4a148c")

    def _panel_outcome(self, ax, model: nn.Sequential, image: torch.Tensor) -> None:
        """Panel (c): the feature-map zoo + the first-layer filters."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("(c) outcome: first-layer filters + feature maps")
        explorer = FeatureMapExplorer()
        filters = explorer.filter_slices(model)
        raw = explorer.capture(model, image, model[CONV1_INDEX])
        symmetric = float(filters.abs().max())
        for i, name in enumerate(FILTER_NAMES):
            col = 0.35 + i * 2.42
            # filter stamp (what the channel looks for)
            kf = ax.inset_axes([col / 10, 0.60, 0.20, 0.32])
            kf.imshow(filters[i, 0].numpy(), cmap="RdBu_r",
                      vmin=-symmetric, vmax=symmetric, interpolation="nearest")
            kf.set_xticks([])
            kf.set_yticks([])
            kf.set_title(f"{name}", fontsize=7)
            # feature map (where it fired) — pre-ReLU, both polarities
            km = ax.inset_axes([col / 10, 0.12, 0.20, 0.32])
            km.imshow(raw[0, i].numpy(), cmap="RdBu_r",
                      vmin=-symmetric, vmax=symmetric, interpolation="nearest")
            km.set_xticks([])
            km.set_yticks([])
        ax.text(0.02, 0.965, "top row: filters conv1.weight[:, :1]",
                transform=ax.transAxes, fontsize=7.5, va="top")
        ax.text(0.02, 0.485, "bottom row: captured maps (pre-ReLU; red +, blue -)",
                transform=ax.transAxes, fontsize=7.5, va="top")
        # a legend that stays outside the plot area (style-guide rule)
        ax.legend(
            [plt.Line2D([0], [0], color="#c62828", lw=2),
             plt.Line2D([0], [0], color="#1565c0", lw=2)],
            ["positive response", "negative response"],
            loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=7, ncol=2,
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
    section("SECTION A — HAPPY PATH: capture feature maps and filters")
    explorer = FeatureMapExplorer()
    model = explorer.build_cnn()
    image = explorer.make_quadrant_image()
    map1 = explorer.capture(model, image, model[CONV1_INDEX])
    map2 = explorer.capture(model, image, model[CONV2_INDEX])
    print(f"conv1 map shape: {tuple(map1.shape)}  (batch, out_ch, H', W')")
    print(f"conv2 map shape: {tuple(map2.shape)}  (batch, out_ch, H', W')")
    print(f"hook prover (torch.equal): conv1="
          f"{explorer.capture_matches_manual(model, image, model[CONV1_INDEX])}, "
          f"conv2={explorer.capture_matches_manual(model, image, model[CONV2_INDEX])}")
    print(f"captured under no_grad: grad_fn={map1.grad_fn} (card 31)")
    filters = explorer.filter_slices(model)
    print(f"filter slice shape: {tuple(filters.shape)}  (out_ch, in_ch, k, k)")
    stats = explorer.activation_stats(
        {"layer1 (pre-ReLU)": map1, "layer2 (pre-ReLU)": map2}
    )
    for name, s in stats.items():
        print(f"{name}: mean {s['mean']:+.4f}, std {s['std']:.4f}, "
              f"active(ReLU>0) {s['active_fraction']:.4f}")
    character = explorer.layer_character(model, image)
    print(f"depth character: concentration L1={character['layer1_concentration']:.3f} "
          f"L2={character['layer2_concentration']:.3f}; "
          f"active L1={character['layer1_active_fraction']:.4f} "
          f"L2={character['layer2_active_fraction']:.4f}")
    for name, info in explorer.structure_alignment(model, image).items():
        print(f"structure: {name:<17} argmax {info['argmax']}  aligned={info['aligned']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = FeatureMapExplorerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = FeatureMapExplorerELI5Walkthrough().run()
    assert walked["proved"] is True

    section("SECTION D — VISUALIZATION")
    fig_path = FeatureMapExplorerVisualizer().plot(model, image)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- capture semantics ------------------------------------------------
    assert map1.shape == (1, 4, 16, 16), "conv1 map shape wrong"
    assert map2.shape == (1, 8, 8, 8), "conv2 map shape wrong"
    assert map1.grad_fn is None and not map1.requires_grad, "capture not detached"
    assert explorer.capture_matches_manual(model, image, model[CONV1_INDEX])
    assert explorer.capture_matches_manual(model, image, model[CONV2_INDEX])
    # --- filters ------------------------------------------------------------
    assert filters.shape == (4, 1, 3, 3), "filter slice shape wrong"
    assert torch.equal(filters[0, 0], _hand_filters()[0, 0]), "Sobel-x filter lost"
    # --- statistics (deterministic bands with margin) ---------------------
    a1 = stats["layer1 (pre-ReLU)"]["active_fraction"]
    a2 = stats["layer2 (pre-ReLU)"]["active_fraction"]
    for s in stats.values():
        assert 0.0 < s["active_fraction"] < 1.0, "active fraction out of (0, 1)"
        assert s["mean"] == s["mean"], "NaN mean"  # NaN != NaN catches it
        assert s["std"] >= 0.0
    assert 0.02 < a1 < 0.2, f"layer1 active fraction {a1} outside band"
    assert a2 > 3 * a1, "depth density story broken"
    assert character["layer1_concentration"] > 2 * character["layer2_concentration"], (
        "layer1 must concentrate on the boundary far more than layer2"
    )
    # --- structural alignment (verified values, stated with tolerance) -----
    alignment = explorer.structure_alignment(model, image)
    assert all(info["aligned"] for info in alignment.values()), alignment
    assert alignment["center-surround"]["argmax"] == (7, 7)
    # --- stimulus tracking (exact, margin-free by construction) ------------
    for pos in (3, 9, 13):
        assert explorer.stimulus_response(model, pos, pos) == (pos, pos)
    assert explorer.stimulus_response(model, 2, 12) == (2, 12)
    # --- hook lifecycle -----------------------------------------------------
    life = explorer.hook_lifecycle(model, image)
    assert life == {"fired_with_one_handle": 1, "fired_after_remove": 0,
                    "fired_with_two_handles": 2}, life
    # --- edge scenarios -----------------------------------------------------
    assert edges.scenario_missing_value().startswith("caught AttributeError")
    assert "ValueError" in edges.scenario_empty_input() and "NaN" in (
        edges.scenario_empty_input()
    )
    assert "non-callable" in edges.scenario_wrong_type()
    assert "torch.equal=True" in edges.scenario_extreme_value()
    # --- reproducibility ----------------------------------------------------
    rebuilt = FeatureMapExplorer().build_cnn()
    assert torch.equal(
        model[CONV2_INDEX].weight.detach(), rebuilt[CONV2_INDEX].weight.detach()
    ), "build_cnn not reproducible under SEED"
    # --- figure -------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 98 verified")


if __name__ == "__main__":
    main()
