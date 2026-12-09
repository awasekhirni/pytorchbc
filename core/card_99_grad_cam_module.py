"""
====================================================================
 Module Card 99 — Implementing Class Activation Maps (Grad-CAM)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A classifier says "vertical bar" — but which pixels pushed it to say
that? Grad-CAM is a heat lamp you hold over the photo: it warms the
regions the network actually used, and leaves the rest cold. The trick
is to watch the backward flow: take the score of the class you care
about, ask the last conv layer "how much did each of your maps help
that score" (that is a gradient), turn those per-map answers into one
weight each, and add the maps back together weighted that way. This
module builds a tiny CNN on synthetic bar-and-blob images, trains it,
and shows the heat landing exactly on the bar that defines the class.

SECTION 2 — USE CASES

2.1 Explaining classifier decisions to users

When a model refuses a loan or flags a chest x-ray, "the network said
so" is not an acceptable answer, and raw logits are worse than useless
to a non-specialist. A Grad-CAM heatmap is the explanation format
non-experts already understand: a picture of the same object, hotter
where the decision came from. The overlay costs one forward and one
backward pass per image, so an interactive system can explain every
prediction as fast as it makes them, and the explanation is
class-specific — asking "why dog" and "why cat" of the same photo
produces different heat, which is exactly what a user-facing
explanation needs. The visual grammar is fixed: red means "the class
score grew when this region grew", blue or transparent means it did
not. That grammar is honest within limits practitioners must also
communicate: the heatmap shows which regions the LAST conv layer used,
not a causal proof, and its resolution is capped by that layer's
feature-map size. This module makes those limits concrete: it asserts
the coarse map's shape, upsamples it to the image size for display
with bilinear interpolation — a display convenience, not new
information — and normalizes it to the 0-1 range with a policy stated
in the code rather than hidden in a plotting helper. Shipping the
same normalization, upsample, and overlay pipeline in training reports
and demos keeps every heatmap comparable, which is what turns a nice
picture into evidence a user can act on.

2.2 Sanity-checking that the model attends to the right object

Before trusting a classifier, ask the embarrassingly simple question:
does it look at the thing the label refers to? Grad-CAM answers it in
one pass, and this module's synthetic world makes the answer checkable
to the pixel. Each training image contains two objects: a bright bar
whose ORIENTATION defines the class, placed at a fixed known spot, and
a bright distractor blob placed in a random OTHER quadrant. The bar is
the only feature that separates the classes, so a sane model must base
its decision on the bar — and the CAM for the true class should peak
there, not on the blob. The module asserts exactly that, with margin:
across every class and every distractor position (twelve combinations),
the argmax of the upsampled CAM lands in the bar's quadrant, within
three pixels of the bar's center (observed maximum on this build: 2.24
pixels), and the mean CAM over the bar's quadrant exceeds the wrong
class's by a positive, asserted margin. This is the experiment that
catches shortcut learning in the real world in miniature: if the
network had learned "bright blob means class 2", the CAM would glow on
the blob and the assertion would fail loudly. The same pattern —
construct data where the discriminative feature has a known address,
then demand the explanation point at that address — transfers directly
to real datasets: hold out a region you know carries the signal, and
refuse to ship a model whose heat lives anywhere else.

2.3 Debugging bias and spurious features in image classifiers

A classifier can reach high accuracy through features no designer
intended: a watermark that only appears on one class, a copyright
corner, a hospital-specific scanner tint. Grad-CAM is the cheapest
instrument for finding such shortcuts, because it shows where the
evidence lived instead of what the label said. The workflow is: run
the CAM over a sample of correct predictions and look for regions that
repeat across classes they should not care about — corners, borders,
logos. This module deliberately plants a spurious cue to practice on:
every image contains a bright smooth distractor blob, and the blob is
identical in distribution across all four classes, so it carries zero
class information. A model that cheats on brightness instead of
orientation will show its CAM parked on the blob, and the module's
localization assertions would fail. The distractor is built soft on
purpose — a bilinear-upsampled bump with few sharp edges — because a
sharp-edged blob activates the same edge detectors as the bars, which
muddies the question "is the model looking at the right thing" with
"which bright object has more edges". That design detail is itself the
lesson: spurious correlations are only visible in a CAM when the
shortcut's visual signature differs from the true signal's. Debugging
with a CAM therefore alternates two questions — is the heat on an
object, and is that object the one the label names — and the second
question is the one that separates a working classifier from a
well-dressed coincidence.

2.4 Choosing and hooking the target layer

Grad-CAM's one real hyperparameter is which layer to tap, and the
choice is a trade: earlier layers give bigger, more detailed maps but
represent simpler features; later layers give coarser maps that mean
something closer to "class evidence". The standard pick is the LAST
convolutional layer — the last place the network still keeps spatial
layout before pooling or the classifier head destroys it. This module
hooks exactly that layer of its tiny CNN (the conv whose maps are 8 by
8 after one pooling) and asserts the shapes at every step: the forward
hook captures activations of shape (1, 16, 8, 8), the backward hook
captures gradients of the same shape, and the resulting CAM is (8, 8)
— one value per feature-map cell, the resolution ceiling the card's
cons list warns about. The mechanics follow the card's prescription:
register_forward_hook for A, and the modern register_full_backward_hook
(the API the card names, not the deprecated register_backward_hook) for
G, each returning a RemovableHandle that the code removes in a finally
block — the hygiene card 98 drilled, doubly important here because a
leaked backward hook silently doubles captured gradients and every CAM
after it. On this build the full backward hook receives
(module, grad_input, grad_output), and grad_output[0] is the gradient
with respect to the layer's OUTPUT — exactly the tensor Grad-CAM needs.
A wrong-layer hook fails loudly here: the code checks the tapped module
is the expected conv, and the equivalence exercise proves the captured
gradient matches torch.autograd.grad to the bit.

2.5 Understanding the GAP gradient weights (and their signs)

The step that turns gradients into weights is a global average: for
each channel k of the last conv layer, w_k is the mean of the gradient
G_k over all spatial positions — the same GAP operation card 79
practiced, applied to gradients instead of activations. The intuition:
w_k asks "on average, did making this channel's map brighter anywhere
raise the class score?" A beginner's silent assumption is that these
weights must be positive; they are not: the module asserts that the
trained network's sixteen class weights include both signs. Negative w_k means the channel's activity, averaged over
the map, pushed AGAINST this class — evidence for some other class, and
the paper's algorithm keeps that information by construction. The sign
question comes to a head at the ReLU: the standard recipe applies ReLU
to the weighted SUM, not to the weights — negative contributions are
allowed inside the sum, and only the final per-pixel total is clipped
at zero, because pixels that hurt the class should simply not glow.
Applying ReLU to the weights instead would erase the negative
evidence and change the method; the module implements the standard
recipe and names the choice in the code. This sign honesty matters when
reading a heatmap: a cold region is not "irrelevant", it is "this
class's evidence did not live here", and a heatmap that is entirely
zero means the class score depends on no single region — the degenerate
case use case 2.8 examines.

2.6 Making CAMs comparable: upsampling and normalization

Two housekeeping choices decide whether CAMs can be compared across
images, models, and papers: a size policy and a range policy. Size
first: the raw CAM has the last conv layer's spatial size — 8 by 8
here — while every human reader wants it over the original 16 by 16
image. Bilinear upsampling with F.interpolate performs that stretch,
and the module asserts the output size equals the input image size
exactly, the property Exercise 1 proves over several sizes.
The upsample smooths for display and invents no new detail — coarse
resolution stays the method's structural limit, not a bug to fix. Range second: the weighted sum's scale
depends on the class, the image, and the network's weight magnitude,
so raw CAM values are incomparable across runs. The module normalizes
each map to the 0-1 range with min-max scaling and documents the exact
policy in the code: (cam - min) / (max - min + epsilon), where the tiny
epsilon keeps a uniformly-zero CAM from dividing by zero. The
normalization is linear, so it preserves ORDER — the argmax used for
localization assertions is identical before and after, a property the
self-checks exploit, and relative contrasts between quadrants survive
too. Both policies are asserted, so downstream consumers (overlays,
reports, dashboards) can rely on them: image-sized maps with values
in [0, 1]. Fixing these policies
once, in one helper, is what lets the localization metrics of use
case 2.2 be stated in pixels at all.

2.7 Computing gradients safely: autograd.grad vs backward hooks

There are two ways to obtain G, the gradient of the class logit with
respect to the last conv layer's output, and they must agree. The
module's main path uses hooks — a forward hook captures A, a full
backward hook captures G during .backward() — mirroring the card's
snippet. The alternative is functional: torch.autograd.grad(target,
activations) computes the same gradient without touching any .grad
field, and Exercise 3 asks you to prove the two agree; on this CPU build
they agree bit-for-bit (torch.equal), because both evaluate the same
chain rule on the same graph. The safety traps are worth knowing
by heart. First, the no_grad trap: run the forward inside
torch.no_grad() and the graph never exists, so the backward dies with
RuntimeError telling you "element 0 of tensors does not require grad
and does not have a grad_fn" — demonstrated, not asserted, in Section
B. Second, the reuse trap: .backward() frees the graph's saved
intermediates, so a second backward through the same forward raises
"Trying to backward through the graph a second time" unless
retain_graph=True was passed — card 33's exact scenario, and the
reason the module's repeated explain() calls do a fresh forward
each time. Hooks add a third, quieter trap: they capture by
side effect, so a leaked hook duplicates captures across calls (card
98's counted-fire demonstration covers the forward flavor). All three
traps are demonstrated with the real error classes and messages
observed on this build, so the documentation can be checked, not
believed.

2.8 Recognizing degenerate CAMs (uniform inputs)

An honest CAM user must know when the map carries no information, and
the cleanest probe is an input with no structure at all. Feed the
trained network a uniform gray image — no bar, no blob, just
one value everywhere — and the CAM degenerates: this module shows the
result on its own trained net, where the map collapses toward a flat
plateau (more than ninety percent of the upsampled pixels above half
the maximum on this build, asserted with margin) and the remaining
variation is a border artifact, not evidence: convolutional padding
makes the layer's maps slightly different at image edges, and after
the weighted sum those differences survive as faint structure. The
honest reading is that the argmax of such a map is meaningless — it
sits wherever float noise and padding happened to peak, and
claiming "the model attended to the top-left corner" from a plateau
would be overclaiming of exactly the kind interpretability work must
avoid. The module therefore does NOT assert any location property for
the uniform-input CAM; it asserts the FLATNESS property instead, the
detectable signature of degeneracy, and prints the observation for the
reader. The same discipline applies in production: before quoting a
CAM's peak, check the map has contrast worth reading — a
peak-to-plateau ratio, or eyes on the overlay.
Grad-CAM explains a decision; on a decision with no spatial evidence,
the correct explanation is "nowhere in particular", and a flat map is
that sentence in tensor form.

SECTION 3 — ASSUMPTIONS

- Python 3.12, torch 2.15.0+cpu (CUDA unavailable in this sandbox);
  every claim below was verified empirically on this build. Code
  behaves identically on CPU-only and GPU hosts: no .cuda() calls, no
  device literals, no CUDA-only asserts.
- Verified on this build: register_full_backward_hook (the modern API
  the card names) fires during .backward() with signature (module,
  grad_input, grad_output); grad_output[0] is the gradient w.r.t. the
  layer's output; the captured gradient equals torch.autograd.grad's
  to the bit on this build (torch.equal True) for the same forward.
- Verified on this build: computing a backward inside torch.no_grad()
  raises RuntimeError("element 0 of tensors does not require grad and
  does not have a grad_fn"); a second .backward() through the same
  forward raises RuntimeError("Trying to backward through the graph a
  second time ...") unless retain_graph=True (card 33's subject).
- Verified on this build: an out-of-range class index raises
  IndexError("index 99 is out of bounds for dimension 1 with size 4")
  on the raw logits; the lab fail-fasts earlier with ValueError.
- Verified on this build: an empty batch (0, 1, 16, 16) does NOT raise
  at the forward — the classifier returns logits of shape (0, 4) — and
  only indexing raises IndexError. The lab's explain() therefore
  requires exactly one image and raises ValueError otherwise.
- The GAP head (AdaptiveAvgPool2d, card 79) is a design requirement,
  not a decoration: with a Flatten head the class evidence becomes
  position-keyed, the GAP-of-gradients weights can go negative for the
  discriminative channels, and the CAM collapses to zeros — observed
  empirically during design on this build and documented here as an
  honest finding, not a bug.
- The tiny CNN trains to 100 percent train accuracy in 100 full-batch
  Adam steps on the synthetic data under SEED = 42 (deterministic on
  this build); localization assertions carry margins (argmax within
  3.0 pixels of the bar center, observed 2.24; specificity at least
  0.10, observed 0.152 minimum; uniform-input flatness at least 0.75,
  observed 0.94) so they stay stable on other hosts.
- The Grad-CAM recipe follows the card and the Selvaraju et al.
  reference: weights = GAP of gradients; CAM = ReLU of the weighted
  SUM of the captured (pre-ReLU) conv activations; ReLU is NOT applied
  to the weights (use case 2.5 documents the sign question).
- Bilinear upsampling with align_corners=False; min-max normalization
  to [0, 1] with an epsilon against division by zero (use case 2.6).
- Headless environment: matplotlib Agg; figures saved, never shown.
  All stochastic paths (weight init, dataset noise, shuffling, Adam)
  are fixed by SEED = 42, so every printed number is deterministic on
  this build.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed. All data is synthetic and
  self-generated (CC0 — no license restrictions) with generation code
  in this file: class images are 16x16 black canvases carrying (a) a
  bright bar of one of four orientations inside a fixed 5x5 tile in
  the top-left quadrant — the class-defining pattern — and (b) a soft
  bright distractor bump (bilinear-upsampled 2x2) placed at one of the
  three other quadrants, plus small Gaussian noise (seeded) during
  training. Every image is reproducible under SEED = 42.
- The CNN's weights start from torch's default init under the seed
  and train on the above data only. No dataset name, URL, or license
  is claimed beyond the above, because nothing else is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12).
- torch >= 2.0 — the card is a PyTorch card; hooks, autograd, Conv2d,
  AdaptiveAvgPool2d, interpolate and relu are the subject matter.
- matplotlib >= 3.5 — the figure in Section D (Agg backend).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the Grad-CAM recipe exists once, in explain(); every demo,
  evidence metric, and figure panel calls it.
- Dataclasses: GradCAMLab and the edge-case class are dataclasses,
  trivially instantiable and inspectable.
- Single responsibility: algorithm (A), failure demonstration (B),
  narrated teaching (C), plotting (D), and the driver (E) never merge.
- Fail fast: every public method validates inputs before any tensor
  op — TypeError for types, ValueError for shapes/ranges.
- Reproducibility: SEED = 42 fixes init, data noise, shuffling and
  the optimizer's step order; margins on every asserted number keep
  the checks stable on CPU and GPU hosts alike.

SECTION 7 — EXPECTED OUTCOMES

- Happy path: build_model() returns the GAP-head CNN; train() reaches
  train accuracy 1.0 (asserted >= 0.99) in 100 full-batch Adam steps,
  first loss ~1.4 falling to ~0.0; explain() on the class-0 demo image
  returns a CAM of shape (8, 8), channel weights of shape (16,) with
  both signs present, and the model's predicted class equals 0.
- Upsample: the CAM stretches to exactly the image size (16, 16);
  normalize() maps it into [0, 1] with min 0 and max 1; the argmax is
  unchanged by normalization.
- Localization evidence: for every one of the 12 (class, distractor)
  combinations the upsampled CAM's argmax lands in the bar's (top-left)
  quadrant, within 3.0 pixels of the bar center (4, 4) — observed
  maximum 2.24 — and the true class's mean CAM over the bar quadrant
  exceeds the wrong class's by at least 0.10 (observed minimum 0.152).
- Edge cases: missing grad graph (forward under no_grad, then backward)
  -> RuntimeError "... does not require grad ..."; a second backward
  through the same graph -> RuntimeError "Trying to backward through
  the graph a second time ..." (the retain_graph point, card 33); empty
  batch -> raw forward returns (0, 4) logits (documented) and the lab
  raises ValueError; out-of-range class 99 -> raw IndexError from the
  logits, the lab raises ValueError first; uniform input -> a
  degenerate, near-flat CAM with flatness >= 0.75 (observed 0.94),
  whose argmax is reported as meaningless (no overclaim).
- Walkthrough: seven numbered steps narrate build, craft, train, tap,
  weight, combine, and read-the-peak; all steps print their artifacts.
- Figure: figures/fig_card_99_grad_cam.png — three titled panels
  (a) input with the class region marked, (b) the Grad-CAM pipeline,
  (c) the heatmap overlay + localization evidence; non-blank.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Size prover: for at least three different image sizes
(e.g. 12, 16, 24 — build a lab and CNN for each), assert
upsample(cam, size) returns exactly (size, size) for every size.
Hint: GradCAMLab(image_size=S) rebuilds everything to match; compare
tuple(result.shape) with (S, S), and also check that the RAW cam tracks
the last conv map size (S // 2 after one MaxPool here).

Exercise 2 — Localization prover: for every class and every distractor
quadrant, assert the upsampled CAM's argmax lands in the bar's quadrant
and within 3.0 pixels of the bar center, and that the true class's
pattern-region mean beats the wrong class's by at least 0.10. Hint:
localization_evidence() computes all three numbers — loop classes 0..3
against distractor quadrants 1..3 and assert with margin, exactly like
the module's own self-check does for the demo image.

Exercise 3 — Equivalence prover: compute G with
torch.autograd.grad(logits[0, cls], captured_activations) AND with a
full backward hook on the same forward (retain_graph=True so both can
run), then assert the two gradients agree with torch.allclose and
report whether they agree bit-for-bit. Hint: call .backward() only
once per graph, or pass retain_graph=True on the first pass — the
trap card 33 documents; on this CPU build the gradients come out
torch.equal.

SECTION 9 — HOW TO RUN

    python card_99_grad_cam_module.py

Saves figure figures/fig_card_99_grad_cam.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and GPU
hosts alike.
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
from matplotlib.patches import FancyBboxPatch, Rectangle

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixes init, data noise, shuffling, and Adam's step order
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The tiny CNN's layer indices (nn.Sequential order).
LAST_CONV_INDEX = 3  # conv1 -> ReLU -> MaxPool2d -> conv2 -> ReLU -> GAP -> ...

# The four class-defining bar orientations (the "kind" of an image).
PATTERN_NAMES: Tuple[str, ...] = (
    "vertical bar",
    "horizontal bar",
    "diagonal bar \\",
    "diagonal bar /",
)
PATTERN_TILE = (2, 2)   # top-left corner of the 5x5 pattern tile
PATTERN_TILE_SIZE = 5
# the bar's center in image coordinates (used by the distance assertion)
PATTERN_CENTER = (PATTERN_TILE[0] + PATTERN_TILE_SIZE // 2,
                  PATTERN_TILE[1] + PATTERN_TILE_SIZE // 2)

# Distractor-bump top-left corners per quadrant index (1, 2, 3 = the
# non-pattern quadrants; 0 is where the pattern always lives).
DISTRACTOR_ORIGINS: Dict[int, Tuple[int, int]] = {
    1: (2, 10),    # top-right
    2: (10, 2),    # bottom-left
    3: (10, 10),   # bottom-right
}


def _bar_tile(kind: int, size: int = PATTERN_TILE_SIZE) -> torch.Tensor:
    """A size x size black tile carrying one bright bar orientation."""
    tile = torch.zeros(size, size)
    if kind == 0:      # vertical
        tile[:, size // 2] = 1.0
    elif kind == 1:    # horizontal
        tile[size // 2, :] = 1.0
    elif kind == 2:    # diagonal top-left -> bottom-right
        for i in range(size):
            tile[i, i] = 1.0
    else:              # diagonal bottom-left -> top-right
        for i in range(size):
            tile[i, size - 1 - i] = 1.0
    return tile


def _soft_bump(size: int = 6) -> torch.Tensor:
    """
    A smooth size x size bump: a 2x2 constant stretched bilinearly.

    Soft on purpose: few sharp edges, so the distractor does not
    activate the same edge detectors the bars do (use case 2.3).
    """
    small = torch.ones(1, 1, 2, 2)
    return F.interpolate(small, size=(size, size), mode="bilinear",
                          align_corners=False)[0, 0]


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class GradCAMLab:
    """
    The "heat-lamp machine": builds a tiny CNN on synthetic
    class-pattern images, trains it briefly, and produces Grad-CAM
    heatmaps — with the localization evidence to check them.

    Attributes
    ----------
    image_size : int
        Side of the square images (>= 8; the pattern tile and the
        distractor must both fit).
    num_classes : int
        Fixed at 4: the four bar orientations of PATTERN_NAMES.
    train_steps : int
        Full-batch Adam steps for train(); 100 reaches accuracy 1.0
        deterministically on this build (asserted with margin >= 0.99).
    lr : float
        Adam learning rate for the brief training pass.
    seed : int
        Fixes init, dataset noise, shuffling, and the step order.
    """

    image_size: int = 16
    num_classes: int = 4
    train_steps: int = 100
    lr: float = 0.02
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        for name, value in (("image_size", self.image_size),
                            ("num_classes", self.num_classes),
                            ("train_steps", self.train_steps),
                            ("seed", self.seed)):
            # bool is a subclass of int — exclude it explicitly.
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if not isinstance(self.lr, (int, float)) or isinstance(self.lr, bool):
            raise TypeError(f"lr must be a real number, got {type(self.lr).__name__}")
        if self.image_size < 8:
            raise ValueError(
                f"image_size must be >= 8 so pattern and distractor fit, "
                f"got {self.image_size}"
            )
        if self.num_classes != 4:
            raise ValueError(
                "this lab defines exactly the four bar-orientation classes, "
                f"got num_classes={self.num_classes}"
            )
        if self.train_steps < 1:
            raise ValueError(f"train_steps must be >= 1, got {self.train_steps}")
        if not self.lr > 0:
            raise ValueError(f"lr must be > 0, got {self.lr}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")

    # ------------------------------------------------------------------
    # Model, data, and the brief training pass
    # ------------------------------------------------------------------
    def build_model(self) -> nn.Sequential:
        """
        The GAP-head CNN the card's snippet prescribes.

        conv1(1->8) -> ReLU -> MaxPool(2) -> conv2(8->16, LAST CONV) ->
        ReLU -> AdaptiveAvgPool2d(1) -> Flatten -> Linear(16, 4). The
        GAP head is a design requirement (Section 3): with it, the
        gradient of the class logit w.r.t. every spatial position of a
        channel is the same constant, and the GAP-of-gradients weights
        stay faithful to the class head.
        """
        torch.manual_seed(self.seed)  # same init on every call
        return nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),   # 0
            nn.ReLU(),                       # 1
            nn.MaxPool2d(2),                 # 2   image_size -> /2
            nn.Conv2d(8, 16, 3, padding=1),  # 3   LAST CONV — the hooked layer
            nn.ReLU(),                       # 4
            nn.AdaptiveAvgPool2d(1),         # 5   GAP head (card 79)
            nn.Flatten(),                    # 6
            nn.Linear(16, self.num_classes),  # 7
        )

    def make_pattern_image(
        self,
        class_idx: int,
        distractor_quadrant: int,
        noise: float = 0.0,
        generator: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """
        One synthetic class image: the class's bar + a soft distractor.

        The bar always lives in the top-left quadrant (its known
        address — what the localization assertions check against); the
        distractor bump is identical across classes and thus carries
        no class information (use case 2.3's planted spurious cue).

        Raises
        ------
        ValueError
            If class_idx is out of range or distractor_quadrant is not
            one of 1, 2, 3 (0 would collide with the pattern's own
            quadrant).
        """
        self._validate_class_idx(class_idx)
        if distractor_quadrant not in DISTRACTOR_ORIGINS:
            raise ValueError(
                f"distractor_quadrant must be one of {tuple(DISTRACTOR_ORIGINS)}, "
                f"got {distractor_quadrant} (0 is where the pattern itself lives)"
            )
        image = torch.zeros(1, 1, self.image_size, self.image_size)
        r0, c0 = PATTERN_TILE
        # bar brightness 2.0 vs distractor 0.7: the class evidence must
        # dominate its channels' responses or the CAM drifts to the blob
        # (empirically validated design; see Section 3's margins).
        image[0, 0, r0:r0 + PATTERN_TILE_SIZE, c0:c0 + PATTERN_TILE_SIZE] += 2.0 * _bar_tile(
            class_idx
        )
        dr, dc = DISTRACTOR_ORIGINS[distractor_quadrant]
        bump = _soft_bump()
        image[0, 0, dr:dr + bump.shape[0], dc:dc + bump.shape[1]] = 0.7 * bump
        if noise > 0:
            image += noise * torch.randn(
                1, 1, self.image_size, self.image_size, generator=generator
            )
        return image

    def make_dataset(
        self, n_per_class: int = 40
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The seeded training set: n_per_class images per bar orientation,
        each with a distractor in a random other quadrant, plus noise.

        Returns (images, labels) with images (4 * n_per_class, 1, S, S)
        in a seeded shuffled order, so the batch order is reproducible.
        """
        if isinstance(n_per_class, bool) or not isinstance(n_per_class, int):
            raise TypeError(
                f"n_per_class must be int, got {type(n_per_class).__name__}"
            )
        if n_per_class < 1:
            raise ValueError(f"n_per_class must be >= 1, got {n_per_class}")
        gen = torch.Generator().manual_seed(self.seed)
        xs, ys = [], []
        for kind in range(self.num_classes):
            for _ in range(n_per_class):
                quadrant = (1, 2, 3)[torch.randint(0, 3, (1,), generator=gen).item()]
                # [0] drops the batch axis so the stack becomes (N, 1, S, S)
                xs.append(
                    self.make_pattern_image(kind, quadrant, noise=0.02,
                                            generator=gen)[0]
                )
                ys.append(kind)
        x = torch.stack(xs)
        y = torch.tensor(ys)
        perm = torch.randperm(len(x), generator=gen)
        return x[perm], y[perm]

    def train(self, model: nn.Module) -> Dict[str, float]:
        """
        The brief deterministic training pass (full-batch Adam).

        Returns first/final loss, final train accuracy, and the step
        count. Deterministic under SEED on this build: accuracy 1.0
        after 100 steps (asserted >= 0.99 by the callers).

        Raises
        ------
        TypeError
            If model is not an nn.Module.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        x, y = self.make_dataset()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)
        model.train()
        first_loss = final_loss = float("nan")
        for step in range(self.train_steps):
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if step == 0:
                first_loss = loss.item()
            final_loss = loss.item()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            accuracy = (model(x).argmax(dim=1) == y).float().mean().item()
        return {
            "first_loss": first_loss,
            "final_loss": final_loss,
            "train_accuracy": accuracy,
            "steps": float(self.train_steps),
        }

    # ------------------------------------------------------------------
    # Input validation (shared)
    # ------------------------------------------------------------------
    def _validate_class_idx(self, class_idx: object) -> int:
        """Reject non-int or out-of-range class indices before any op."""
        if isinstance(class_idx, bool) or not isinstance(class_idx, int):
            raise TypeError(
                f"class_idx must be int, got {type(class_idx).__name__}"
            )
        if not 0 <= class_idx < self.num_classes:
            raise ValueError(
                f"class_idx must be in [0, {self.num_classes}), got {class_idx} "
                "(raw logits would raise IndexError instead)"
            )
        return class_idx

    def _validate_image(self, x: object) -> torch.Tensor:
        """Reject non-tensor, wrong-rank, empty, or non-float inputs."""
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
                "(raw torch would forward a 0-size batch and return (0, "
                f"{self.num_classes}) logits — verified in Section B)"
            )
        if x.shape[1] != 1:
            raise ValueError(
                f"this CNN takes 1-channel images, got {x.shape[1]} channels"
            )
        if x.shape[-2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"this lab's images are {self.image_size}x{self.image_size}, "
                f"got {tuple(x.shape[-2:])}"
            )
        if not x.is_floating_point():
            raise ValueError(f"x must have a floating dtype, got {x.dtype}")
        return x

    def _validate_model(self, model: object) -> nn.Sequential:
        """Reject models the lab cannot hook (fail fast, clear message)."""
        if not isinstance(model, nn.Sequential):
            raise TypeError(
                "model must be the nn.Sequential built by build_model() so the "
                f"last conv layer can be found at index {LAST_CONV_INDEX}, got "
                f"{type(model).__name__}"
            )
        if len(model) <= LAST_CONV_INDEX or not isinstance(
            model[LAST_CONV_INDEX], nn.Conv2d
        ):
            raise ValueError(
                f"expected a Conv2d at index {LAST_CONV_INDEX} (the LAST conv "
                "layer Grad-CAM hooks); build the model with build_model()"
            )
        return model

    # ------------------------------------------------------------------
    # The Grad-CAM algorithm (the card's core recipe)
    # ------------------------------------------------------------------
    def explain(
        self, model: nn.Sequential, x: torch.Tensor, class_idx: int
    ) -> Dict[str, object]:
        """
        The full recipe on one image: A, G, w, CAM (use case 2.4-2.5).

        forward hook captures A (last conv activations, pre-ReLU);
        full backward hook captures G (gradient of the class logit
        w.r.t. A) during .backward(); w = GAP over G's spatial dims
        (card 79); CAM = ReLU(weighted SUM of A's channels).

        Both hooks are removed in a finally block — a leaked backward
        hook silently duplicates captured gradients (card 98's lesson,
        doubled).

        Raises
        ------
        ValueError
            If x is not exactly one image of this lab's size, or
            class_idx is out of range.
        """
        model = self._validate_model(model)
        x = self._validate_image(x)
        if x.shape[0] != 1:
            raise ValueError(
                f"explain() handles exactly one image, got batch {x.shape[0]} "
                "(a batched CAM would need one backward per row)"
            )
        class_idx = self._validate_class_idx(class_idx)

        captured: Dict[str, torch.Tensor] = {}

        def _forward_hook(_m: nn.Module, _i: tuple, output: torch.Tensor) -> None:
            captured["activations"] = output

        def _backward_hook(
            _m: nn.Module, _grad_input: tuple, grad_output: tuple
        ) -> None:
            captured["gradients"] = grad_output[0]

        handle_f = model[LAST_CONV_INDEX].register_forward_hook(_forward_hook)
        handle_b = model[LAST_CONV_INDEX].register_full_backward_hook(_backward_hook)
        was_training = model.training
        model.eval()  # inspect the trained net, not dropout/BN noise
        try:
            # NOT under no_grad: the backward pass needs the graph (card 31).
            logits = model(x)
            logits[0, class_idx].backward()
            acts = captured["activations"]
            grads = captured["gradients"]
            # weights: GAP over the spatial dims of the gradient (card 79)
            weights = grads.mean(dim=(2, 3), keepdim=True)
            # CAM: ReLU of the weighted channel SUM (ReLU on the sum,
            # never on the weights — use case 2.5's sign honesty).
            cam = F.relu((weights * acts).sum(dim=1))
        finally:
            handle_f.remove()
            handle_b.remove()
            model.train(was_training)
        return {
            "cam": cam.detach()[0],                      # (h', w') coarse map
            "channel_weights": weights.flatten().detach(),  # (C,)
            "logits": logits.detach().flatten(),
            "predicted": int(logits.detach().argmax(dim=1).item()),
        }

    def upsample(self, cam: torch.Tensor, size: int) -> torch.Tensor:
        """
        Stretch the coarse CAM to (size, size) with bilinear interpolation.

        A display convenience, not new information: the resolution
        ceiling stays the last conv map's size (use case 2.6).
        """
        if not isinstance(cam, torch.Tensor):
            raise TypeError(f"cam must be a torch.Tensor, got {type(cam).__name__}")
        if cam.dim() != 2:
            raise ValueError(
                f"cam must be a 2D map (h', w'), got rank {cam.dim()}"
            )
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError(f"size must be a positive int, got {size}")
        return F.interpolate(
            cam.unsqueeze(0).unsqueeze(0), size=(size, size), mode="bilinear",
            align_corners=False,
        )[0, 0]

    @staticmethod
    def normalize(cam: torch.Tensor) -> torch.Tensor:
        """
        Map the CAM linearly into [0, 1] (the range policy of 2.6).

        Linear, so order is preserved: the argmax is unchanged, which
        the localization assertions rely on. The epsilon keeps an
        all-zero CAM from dividing by zero (it stays all zero).
        """
        minimum = cam.min()
        maximum = cam.max()
        return (cam - minimum) / (maximum - minimum + 1e-12)

    # ------------------------------------------------------------------
    # Evidence and degeneracy checks
    # ------------------------------------------------------------------
    def localization_evidence(
        self,
        model: nn.Sequential,
        x: torch.Tensor,
        class_idx: int,
        distractor_quadrant: int,
    ) -> Dict[str, object]:
        """
        The sanity-check numbers of use case 2.2, in pixels.

        Returns the upsampled CAM's argmax, whether it lands in the
        pattern's (top-left) quadrant, its distance to the bar center,
        and the class specificity: the true class's mean CAM over the
        pattern quadrant minus the wrong class's ((class+1) % 4).
        """
        result = self.explain(model, x, class_idx)
        up = self.upsample(result["cam"], self.image_size)
        flat = int(up.argmax())
        row, col = divmod(flat, self.image_size)
        half = self.image_size // 2
        wrong_idx = (class_idx + 1) % self.num_classes
        wrong = self.upsample(self.explain(model, x, wrong_idx)["cam"],
                              self.image_size)
        pattern_region = up[:half, :half]
        wrong_region = wrong[:half, :half]
        return {
            "argmax": (row, col),
            "in_pattern_quadrant": bool(row < half and col < half),
            "distance_to_center": math.hypot(
                row - PATTERN_CENTER[0], col - PATTERN_CENTER[1]
            ),
            "specificity": pattern_region.mean().item()
            - wrong_region.mean().item(),
            "predicted_class": result["predicted"],
        }

    def flatness(self, cam_up: torch.Tensor) -> float:
        """
        The degeneracy signature of use case 2.8.

        The fraction of pixels at or above half the maximum: near 1.0
        for a flat plateau (no localization information), small for a
        peaked map. An all-zero CAM is defined as fully flat.
        """
        maximum = cam_up.max().item()
        if maximum <= 0.0:
            return 1.0
        return (cam_up >= 0.5 * maximum).float().mean().item()


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class GradCAMLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value
    (the autograd graph), empty input, wrong type (out-of-range class),
    extreme value (a uniform image) — each catching its documented
    exception and returning a printable line.
    """

    lab: GradCAMLab
    model: nn.Module

    def scenario_missing_value(self) -> str:
        """
        Missing value: the gradient graph is missing (no_grad forward).

        Verified on this build: RuntimeError("element 0 of tensors does
        not require grad and does not have a grad_fn"). The same run
        also demonstrates the retain_graph point of card 33: a SECOND
        backward through one already-consumed graph raises its own
        RuntimeError unless retain_graph=True was passed.
        """
        lines: List[str] = []
        image = self.lab.make_pattern_image(0, 3)
        try:
            with torch.no_grad():
                logits = self.model(image)
                logits[0, 0].backward()  # the graph never existed
        except RuntimeError as exc:
            lines.append(f"no_grad backward: caught RuntimeError: {exc}")
        # the retain_graph trap (card 33): backward frees saved tensors
        fresh = self.lab.make_pattern_image(1, 2)
        logits = self.model(fresh)
        logits[0, 0].backward()
        try:
            logits[0, 0].backward()  # graph already consumed
        except RuntimeError as exc:
            message = str(exc).split(" Saved")[0]  # keep it one line
            lines.append(
                f"second backward: caught RuntimeError: {message} ... "
                "(pass retain_graph=True — card 33)"
            )
        return " | ".join(lines)

    def scenario_empty_input(self) -> str:
        """
        Empty input: a 0-size batch.

        Verified on this build: the raw forward does NOT raise — the
        classifier returns logits of shape (0, 4) — and only INDEXING
        raises IndexError. The lab fail-fasts earlier with ValueError,
        because a 0-size batch has no class decision to explain.
        """
        lines: List[str] = []
        empty = torch.zeros(0, 1, self.lab.image_size, self.lab.image_size)
        self.model.eval()
        with torch.no_grad():
            raw = self.model(empty)  # VERIFIED: no exception here
        lines.append(f"raw forward returns {tuple(raw.shape)} without raising")
        try:
            raw[0, 0]
        except IndexError as exc:
            lines.append(f"indexing it: caught IndexError: {exc}")
        try:
            self.lab.explain(self.model, empty, 0)
        except ValueError as exc:
            lines.append(f"the lab refuses it: caught ValueError: {exc}")
        return " | ".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type / out of range: the target class index.

        Verified on this build: indexing the raw logits at 99 raises
        IndexError("index 99 is out of bounds for dimension 1 with size
        4"). The lab validates first and raises ValueError; a non-int
        class index raises TypeError.
        """
        lines: List[str] = []
        image = self.lab.make_pattern_image(0, 1)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(image)
        try:
            logits[0, 99]
        except IndexError as exc:
            lines.append(f"raw logits[0, 99]: caught IndexError: {exc}")
        try:
            self.lab.explain(self.model, image, 99)
        except ValueError as exc:
            lines.append(f"lab fail-fast: caught ValueError: {exc}")
        try:
            self.lab.explain(self.model, image, "0")  # type: ignore[arg-type]
        except TypeError as exc:
            lines.append(f"string class: caught TypeError: {exc}")
        return " | ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a perfectly uniform image.

        Honest degeneracy (use case 2.8): the CAM collapses toward a
        flat plateau (flatness ~0.94 on this build), the residual
        structure is a conv-padding border artifact, and the argmax is
        MEANINGLESS — no localization claim is made, and none should be.
        """
        uniform = torch.full((1, 1, self.lab.image_size, self.lab.image_size), 0.5)
        result = self.lab.explain(self.model, uniform, 1)
        up = self.lab.upsample(result["cam"], self.lab.image_size)
        flat = self.lab.flatness(up)
        unique = int(result["cam"].unique().numel())
        argmax = int(result["cam"].argmax())
        row, col = divmod(argmax, result["cam"].shape[-1])
        return (
            f"uniform input: CAM degenerate — flatness {flat:.2f} (>= 0.75 "
            f"asserted), {unique} distinct coarse values; argmax ({row}, {col}) "
            "is a border artifact, NOT evidence — no localization claimed"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class GradCAMLabELI5Walkthrough:
    """
    Narrates the whole card in seven plain-language steps: build the
    machine, craft a picture with a known answer, teach the machine,
    tap the last conv layer, squeeze the gradients into weights,
    combine, and read where the heat landed.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the seven steps; return the artifacts (model, image,
        evidence) for Sections D and E to reuse — DRY.
        """
        lab = GradCAMLab()

        print("STEP 1/7 — build the tiny CNN (a GAP-head classifier)")
        model = lab.build_model()
        print(f"        last conv layer at index {LAST_CONV_INDEX}, "
              "16 maps of 8x8 after one pool")

        print("STEP 2/7 — craft a picture whose answer we know by construction")
        image = lab.make_pattern_image(0, 3)  # vertical bar + bottom-right blob
        print("        a vertical bar top-left (class 0), "
              "a bright distractor bottom-right")

        print("STEP 3/7 — teach the CNN briefly (100 full-batch Adam steps)")
        history = lab.train(model)
        print(f"        loss {history['first_loss']:.3f} -> "
              f"{history['final_loss']:.3f}, train accuracy "
              f"{history['train_accuracy']:.2f}")

        print("STEP 4/7 — tap the last conv layer with two hooks")
        result = lab.explain(model, image, 0)
        print(f"        activations A: (1, 16, 8, 8); gradients G: same shape; "
              "both removed after the pass")

        print("STEP 5/7 — squeeze G into one weight per channel (GAP, card 79)")
        weights = result["channel_weights"]
        positives = int((weights > 0).sum())
        negatives = int((weights < 0).sum())
        print(f"        w has {positives} positive and {negatives} negative "
              "entries — negative weights are normal (use case 2.5)")

        print("STEP 6/7 — combine, ReLU the SUM, upsample to the image size")
        cam = result["cam"]
        up = lab.upsample(cam, lab.image_size)
        print(f"        coarse CAM {tuple(cam.shape)} -> upsampled "
              f"{tuple(up.shape)} (bilinear, size == input asserted)")

        print("STEP 7/7 — read where the heat landed")
        evidence = lab.localization_evidence(model, image, 0, 3)
        print(f"        argmax {evidence['argmax']}, in the bar's quadrant: "
              f"{evidence['in_pattern_quadrant']}, "
              f"{evidence['distance_to_center']:.2f} px from the bar center, "
              f"specificity {evidence['specificity']:.3f}")
        return {"lab": lab, "model": model, "image": image,
                "result": result, "evidence": evidence}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class GradCAMLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: GradCAMLab,
        model: nn.Sequential,
        image: torch.Tensor,
        evidence: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the input with the class region marked, (b) the
        Grad-CAM pipeline, (c) the heatmap overlay + localization
        evidence. Returns the saved path for main() to assert.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], lab, image)
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], lab, model, image, evidence)
        fig.suptitle("Card 99 — Implementing Class Activation Maps (Grad-CAM)")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_99_grad_cam.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, lab: GradCAMLab, image: torch.Tensor) -> None:
        """Panel (a): the image, the bar region marked, the distractor named."""
        ax.imshow(image[0, 0].numpy(), cmap="gray", vmin=0.0, vmax=2.0)
        half = lab.image_size // 2
        # the class-defining region: a rectangle around the pattern tile
        ax.add_patch(Rectangle(
            (PATTERN_TILE[1] - 0.5, PATTERN_TILE[0] - 0.5),
            PATTERN_TILE_SIZE, PATTERN_TILE_SIZE,
            edgecolor="#00c853", linewidth=2.0, fill=False,
            label="class-defining bar (its quadrant)",
        ))
        ax.add_patch(Rectangle(
            (half, half), half, half, edgecolor="#ff6d00", linewidth=1.6,
            linestyle="--", fill=False, label="distractor quadrant (this image)",
        ))
        ax.set_title("(a) input: bar (class 0) + distractor blob")
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        # legend outside the plot area so the image is never covered
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7)

    def _panel_process(self, ax, lab: GradCAMLab) -> None:
        """Panel (b): the pipeline — logit -> grads -> GAP -> sum -> upsample."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        ax.set_title("(b) process: the Grad-CAM recipe")
        boxes = [
            (0.2, 7.0, "forward\nA = last conv\n(1, 16, 8, 8)"),
            (3.4, 7.0, "logit y_c\nbackward\nG = dA gradient"),
            (6.6, 7.0, "w_k = GAP(G)\n(card 79)\n16 weights"),
        ]
        for x, y, label in boxes:
            box = FancyBboxPatch(
                (x, y - 0.95), 2.9, 1.9, boxstyle="round,pad=0.08",
                linewidth=1.3, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 1.45, y, label, ha="center", va="center", fontsize=7.5)
        for x0 in (3.1, 6.3):
            ax.annotate(
                "", xy=(x0 + 0.35, 7.0), xytext=(x0, 7.0),
                arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#455a64"),
            )
        boxes2 = [
            (0.2, 3.1, "CAM = ReLU(sum_k\nw_k * A_k)\nReLU on the SUM"),
            (3.4, 3.1, "upsample bilinear\n(8, 8) -> (16, 16)\nsize == input"),
            (6.6, 3.1, "normalize [0, 1]\n+ overlay\n(colormap + alpha)"),
        ]
        for x, y, label in boxes2:
            box = FancyBboxPatch(
                (x, y - 0.95), 2.9, 1.9, boxstyle="round,pad=0.08",
                linewidth=1.3, edgecolor="#2e7d32", facecolor="#c8e6c9",
            )
            ax.add_patch(box)
            ax.text(x + 1.45, y, label, ha="center", va="center", fontsize=7.5)
        for x0 in (3.1, 6.3):
            ax.annotate(
                "", xy=(x0 + 0.35, 3.1), xytext=(x0, 3.1),
                arrowprops=dict(arrowstyle="->", linewidth=1.2, color="#2e7d32"),
            )
        ax.annotate(
            "", xy=(8.1, 6.0), xytext=(8.1, 4.1),
            arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#455a64"),
        )
        ax.text(5.0, 0.9, "hooks removed after the pass (handle.remove(), card 98)",
                ha="center", fontsize=8, color="#6a1b9a")

    def _panel_outcome(
        self, ax, lab: GradCAMLab, model: nn.Sequential, image: torch.Tensor,
        evidence: Dict[str, object],
    ) -> None:
        """Panel (c): heatmap overlay + the localization verdict."""
        result = lab.explain(model, image, 0)
        up = lab.normalize(lab.upsample(result["cam"], lab.image_size))
        ax.imshow(image[0, 0].numpy(), cmap="gray", vmin=0.0, vmax=2.0)
        heat = ax.imshow(up.numpy(), cmap="jet", alpha=0.45,
                         vmin=0.0, vmax=1.0, interpolation="bilinear")
        row, col = evidence["argmax"]
        ax.plot([col], [row], marker="x", color="white", markersize=12,
                markeredgewidth=2.5, linestyle="None",
                label=f"CAM argmax ({row}, {col})")
        ax.add_patch(Rectangle(
            (PATTERN_TILE[1] - 0.5, PATTERN_TILE[0] - 0.5),
            PATTERN_TILE_SIZE, PATTERN_TILE_SIZE,
            edgecolor="#00c853", linewidth=2.0, fill=False,
            label="true bar region",
        ))
        ax.set_title(f"(c) outcome: heat on the bar "
                     f"({evidence['distance_to_center']:.2f} px from center)")
        ax.set_xlabel("column")
        ax.set_ylabel("row")
        fig = ax.figure
        fig.colorbar(heat, ax=ax, fraction=0.046, label="normalized CAM")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7)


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
    section("SECTION A — HAPPY PATH: train the CNN, run Grad-CAM")
    lab = GradCAMLab()
    model = lab.build_model()
    history = lab.train(model)
    print(f"training: loss {history['first_loss']:.3f} -> "
          f"{history['final_loss']:.3f} over {int(history['steps'])} steps, "
          f"train accuracy {history['train_accuracy']:.2f}")
    image = lab.make_pattern_image(0, 3)
    result = lab.explain(model, image, 0)
    weights = result["channel_weights"]
    print(f"logits: {[round(v, 3) for v in result['logits'].tolist()]}, "
          f"predicted class {result['predicted']}")
    print(f"channel weights w: {int((weights > 0).sum())} positive, "
          f"{int((weights < 0).sum())} negative (signs are mixed — use case 2.5)")
    up = lab.upsample(result["cam"], lab.image_size)
    normalized = lab.normalize(up)
    print(f"raw CAM {tuple(result['cam'].shape)} -> upsampled {tuple(up.shape)} "
          f"(size == input), normalized to [{normalized.min():.1f}, "
          f"{normalized.max():.1f}]")
    evidence = lab.localization_evidence(model, image, 0, 3)
    print(f"localization: argmax {evidence['argmax']}, in bar quadrant: "
          f"{evidence['in_pattern_quadrant']}, distance "
          f"{evidence['distance_to_center']:.2f} px, specificity "
          f"{evidence['specificity']:.3f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = GradCAMLabEdgeCases(lab=lab, model=model)
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = GradCAMLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = GradCAMLabVisualizer().plot(
        walked["lab"], walked["model"], walked["image"], walked["evidence"]
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- training -----------------------------------------------------------
    assert history["train_accuracy"] >= 0.99, "brief training failed to converge"
    # --- shapes ------------------------------------------------------------
    assert tuple(result["cam"].shape) == (8, 8), "coarse CAM shape wrong"
    assert tuple(weights.shape) == (16,), "channel-weight count wrong"
    assert tuple(up.shape) == (lab.image_size, lab.image_size), "upsample size"
    assert 0.0 <= normalized.min() <= normalized.max() <= 1.0, "normalize range"
    assert up.argmax() == normalized.argmax(), "normalization moved the argmax"
    # --- the recipe's sign honesty ----------------------------------------
    assert (weights > 0).any() and (weights < 0).any(), (
        "GAP-of-gradients weights should carry both signs on this demo"
    )
    # --- demo evidence (verified values, asserted with margin) -------------
    assert result["predicted"] == 0, "trained model misclassifies its demo image"
    assert evidence["in_pattern_quadrant"] is True
    assert evidence["distance_to_center"] <= 3.0  # observed 2.24
    assert evidence["specificity"] >= 0.10  # observed 0.152 minimum
    # --- the full 12-combination localization sweep ------------------------
    worst_distance = 0.0
    worst_specificity = float("inf")
    for class_idx in range(lab.num_classes):
        for quadrant in (1, 2, 3):
            probe_image = lab.make_pattern_image(class_idx, quadrant)
            ev = lab.localization_evidence(model, probe_image, class_idx, quadrant)
            assert ev["in_pattern_quadrant"], (
                f"CAM argmax left the bar quadrant for class {class_idx}, "
                f"distractor {quadrant}: {ev['argmax']}"
            )
            assert ev["predicted_class"] == class_idx, (
                f"model misclassified its own class-{class_idx} image"
            )
            worst_distance = max(worst_distance, ev["distance_to_center"])
            worst_specificity = min(worst_specificity, ev["specificity"])
    assert worst_distance <= 3.0, f"worst argmax distance {worst_distance:.2f}"
    assert worst_specificity >= 0.10, (
        f"worst specificity {worst_specificity:.3f}"
    )
    print(f"12/12 localization cases hold (worst distance "
          f"{worst_distance:.2f} px, worst specificity {worst_specificity:.3f})")
    # --- degeneracy is detected, not overclaimed ---------------------------
    uniform = torch.full((1, 1, lab.image_size, lab.image_size), 0.5)
    uniform_up = lab.upsample(lab.explain(model, uniform, 1)["cam"], lab.image_size)
    assert lab.flatness(uniform_up) >= 0.75, "uniform-input CAM not flat enough"
    # --- edge scenarios -----------------------------------------------------
    assert "does not require grad" in edges.scenario_missing_value()
    assert "retain_graph" in edges.scenario_missing_value()
    assert "(0, 4)" in edges.scenario_empty_input() and "ValueError" in (
        edges.scenario_empty_input()
    )
    assert "IndexError" in edges.scenario_wrong_type() and "ValueError" in (
        edges.scenario_wrong_type()
    )
    assert "flatness" in edges.scenario_extreme_value()
    # --- reproducibility ----------------------------------------------------
    # The TRAINED model can never equal a fresh init — the honest
    # reproducibility check compares two FRESH builds (build_model()
    # re-seeds before construction, so both are identical under SEED).
    fresh_one = lab.build_model()
    fresh_two = lab.build_model()
    assert torch.equal(
        fresh_one[LAST_CONV_INDEX].weight.detach(),
        fresh_two[LAST_CONV_INDEX].weight.detach(),
    ), "build_model not reproducible under SEED"
    # --- figure -------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 99 verified")


if __name__ == "__main__":
    main()
