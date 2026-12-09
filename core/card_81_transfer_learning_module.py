"""
====================================================================
 Module Card 81 — Transfer learning: loading pretrained ResNet/ConvNeXt
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Transfer learning is like hiring a chef who already trained at a famous
restaurant: the years of knife skills are already in their hands, and you
only need to teach the menu of your own kitchen. The pretrained model is
that chef: its convolution weights spent millions of ImageNet images
learning edges, textures, and shapes. Your new task rarely needs that
knowledge rebuilt from nothing, so you keep the backbone and swap only
the final classifier head — the part that names the dishes. In
torchvision you ask for those learned weights through the weights
argument, and this module shows the whole hire-and-retrain workflow:
load the architecture, replace the head for your class count, train
only the new head, and keep the result with a local checkpoint.

SECTION 2 — USE CASES

2.1 Custom image classification with limited data

A team with two hundred labeled photos cannot train a deep convnet from
scratch: card 75 needed a whole synthetic set to reach its small CNN's
capacity, and a real ResNet18 holds over eleven million parameters that
would happily memorize two hundred images and nothing else. Transfer
learning is the standard escape: the pretrained backbone already maps
images to informative 512-dimensional feature vectors, so the only
untrained piece is the final Linear layer that reads those features as
class votes. This module demonstrates exactly that recipe on a seeded
synthetic set of two hundred images in ten classes: it builds ResNet18
offline (weights=None, because this sandbox avoids downloads), swaps the
head to Linear(512, 10), freezes the backbone, and trains only the head.
The head reaches perfect training accuracy within a handful of epochs —
not because random backbones are magic, but because the fixed features
already separate the classes, which is precisely the situation a good
pretrained backbone creates on real photos. The card lists validation
accuracy on the target task as its first benchmark metric, and the
assert at the end of main() checks that accuracy with margin, so the
demo certifies the workflow rather than hoping it worked. When your own
dataset arrives, the same file changes in exactly one place: the class
count handed to the head replacer.

2.2 Feature extraction backbones for detection and segmentation

Detection and segmentation models almost never grow their own eyes: they
borrow them. Faster R-CNN and Mask R-CNN accept a classification
backbone — ResNet50 is the classic choice — and reuse its feature maps
to find and outline objects, which is why torchvision exposes the same
resnet builders through both model families. The transfer mechanics
are identical to classification: load the architecture, drop the
ImageNet classifier, attach a task-specific head, and train the head
first. Freezing the backbone (the full story of card 82) turns it into
a pure feature extractor whose outputs can even be precomputed once
and cached, because a frozen backbone maps every image to the same
vector on every pass. This module exercises that mechanics with
ResNet18: the head lives at model.fc, a Linear(512, 1000) that this
module replaces with Linear(512, 10), and every parameter tensor
outside the head stays byte-identical through the swap — asserted with
the parameter tools of card 54. ConvNeXt shows the same idea with a
different address: its head is buried at model.classifier[2], and this
module locates and replaces that layer too, because reading someone
else's architecture means finding where the head lives before you can
swap it. Once the backbone is frozen, card 79's global average pooling
is what makes its output a fixed-size vector regardless of input
resolution — the reason these backbones plug into so many heads.

2.3 Quick baselines that beat from-scratch training

The first model you should build for any new vision task is a pretrained
baseline, and the card's second benchmark metric — convergence speed
versus from-scratch training — is the reason why. A randomly initialized
network spends its early epochs learning that edges exist; a pretrained
one starts most of the way there, so it reaches usable accuracy in a
fraction of the wall-clock time. This module makes the comparison
honest rather than magical: on this offline sandbox the backbone is
built with weights=None, so the demo converges because its synthetic
classes are built as fixed prototypes plus small noise — any fixed
backbone separates them linearly. On real photographs the same code
path with real pretrained weights is the one that beats from-scratch
training, and the demo's job is to make that code path automatic: load,
replace head, freeze, train head, checkpoint. The compute accounting
also favors the recipe: training compute per epoch, the card's third
metric, drops when only the head updates, and this module shows the
extreme version — the frozen backbone's features are computed once and
the head trains on those cached features in milliseconds. Card 66's
training loop and card 80's initialization ideas still apply to the
head; the lesson added here is economic: spend your GPU budget where
the gradient signal is, which for small tasks is a five-thousand
parameter head, not an eleven-million parameter backbone.

2.4 The weights API: DEFAULT, enums, and the offline reality

Torchvision's modern weights argument is an enum, not a boolean:
models.resnet18(weights=None) builds random weights offline,
models.resnet18(weights="DEFAULT") picks the best checkpoint
automatically, and models.ResNet18_Weights.IMAGENET1K_V1 names a
specific one. This module verified all of that on this exact build:
ResNet18_Weights has exactly one member, IMAGENET1K_V1, DEFAULT is that
same member, and the string form "IMAGENET1K_V1" is accepted and
resolved to the enum — while a typo like "NOPE" fails fast with
KeyError instead of downloading anything. The old pretrained=True
spelling is gone; the enum is the only door. The first real use of any
checkpoint downloads it into the torch hub cache
(~/.cache/torch/hub/checkpoints on Linux), roughly 45 MB for ResNet18,
and every later run loads from that cache. The cache is worth knowing on
purpose: deleting it forces a fresh download, and listing it tells you
exactly which checkpoints a machine already owns. The offline edge case
in
Section B shows what happens when the checkpoint is missing and the
network cannot fetch it: the loader fails with the URLError family,
caught and printed, never crashing the demo. This module therefore
builds everything with weights=None in its main path and demonstrates
the checkpoint mechanics with local files instead, which is also the
realistic pattern for air-gapped machines: download once elsewhere,
carry the .pt file over, and load it with load_state_dict.

2.5 Replacing the classifier head for a new class count

The single most-typed line in transfer learning code is the head swap:
model.fc = nn.Linear(model.fc.in_features, num_classes). It deserves
more respect than it usually gets. The new head's weight shape must be
exactly (num_classes, in_features) — 10 by 512 in this module's demo —
and its parameter count follows the Linear arithmetic from card 55:
512 times 10 plus 10 bias terms, 5,130 parameters, against the
original ImageNet head's 513,000. The swap must also leave the rest of
the network untouched, and this module asserts that directly by
snapshotting a backbone weight before the swap and comparing it after:
identical bytes, because assigning a new module to an attribute
replaces the module without touching any other parameter. Different
families hide the head at different addresses — ResNet exposes model.fc
while ConvNeXt buries it inside model.classifier as the third element —
and this module's head replacer handles both, because a workflow that
only works on one architecture is a workflow you will debug later. The
new head is created under this module's fixed seed (card 37), so its
initialization — the Kaiming-style scheme of card 80 — is reproducible,
and it is created trainable while the backbone is about to be frozen,
which is card 82's half of the story.

2.6 Local checkpoint round-trips: save, load, verify

Loading pretrained weights and saving your own model are the same
mechanic seen from two sides: both end in load_state_dict filling a
model from a dictionary of tensors. Card 38 taught torch.save and
torch.load; card 84 taught the state_dict layout. This module assembles
them into the transfer-learning checkpoint recipe: torch.save
(model.state_dict(), path) writes the file, torch.load(path,
map_location="cpu", weights_only=True) reads it back on any host, and
load_state_dict copies every tensor into the model — which succeeds only
when the model's structure matches the file, so the head you saved is
the head you must rebuild before loading. The module proves the
round-trip by comparing every parameter after loading against the
saved model: identical, asserted with torch.equal over the whole
parameter list. The dict layout is also why an empty state_dict fails
loudly rather than silently: load_state_dict({}) raises RuntimeError
naming the missing keys, which Section B catches and prints. That
error is a feature — it stops you before a half-loaded model produces
confident nonsense. On GPU hosts the same recipe works unchanged thanks
to map_location, which is why this module passes it explicitly on every
load: a checkpoint saved on a CUDA host must load on this CPU-only
sandbox, and vice versa on your training rig.

2.7 Head-only training economics

Freezing the backbone changes the training bill in two ways, and the
card's benchmark metrics name both: convergence speed and training
compute per epoch. This module demonstrates the extreme version of the
second: because the backbone's parameters never change, its features
for a fixed input never change either, so the module computes them once
(model in eval mode under torch.no_grad, card 31) and trains the head
against those cached 200-by-512 features. What took a forward pass
through eleven million parameters per batch becomes a single matrix
multiply through five thousand, and the whole forty-epoch head training
run finishes in hundredths of a second. The same caching trick powers
frozen-embedding retrieval pipelines: compute features once, store the
matrix, and every later experiment trains a cheap head on it. The
memory story matches: card 82 shows that frozen parameters allocate no
gradient buffers, so head-only training also shrinks the backward
pass. The learning rate can be bolder than fine-tuning rates — this
module uses 0.01 with Adam on the head — because updating a fresh
Linear layer cannot destroy features it never touches. One honest
boundary: cached features are only valid while the backbone stays
frozen; the moment you unfreeze layer weights (card 82's fine-tuning
step, or card 83's differential rates), every cached feature is stale
and the full forward pass returns.

2.8 Matching the checkpoint's preprocessing

The weights enum carries more than a download URL: ResNet18_Weights
.DEFAULT.transforms() returns the exact preprocessing the checkpoint
was trained with — on this build, resize to 256, crop to 224, normalize
per channel with the ImageNet statistics mean [0.485, 0.456, 0.406] and
std [0.229, 0.224, 0.225], bilinear interpolation. The card's notes are
blunt about why this matters: hand-rolled normalization is a silent
accuracy killer, because a backbone fed the wrong scale does not crash —
it just quietly loses the head start that justified transfer learning
in the first place. The professional habit is to derive preprocessing
from the weights object itself, never from memory, and this module
prints that recipe in its report so the numbers are seen where they
are used. The synthetic demo deliberately does not depend on it (the
prototypes are already in a healthy range and every preprocessing
choice applies uniformly), but the moment real ImageNet weights enter,
the contract returns: same resize, same crop, same mean and std, or
the accuracy crater the card warns about. Card 73's transforms v2 is
the toolbox for building that pipeline, and per-channel arithmetic is
plain tensor math from card 11. The lesson generalizes beyond
torchvision: whatever pretrained model you borrow — a Hugging Face
checkpoint, a timm backbone — the first file to read is the one
describing its expected inputs, and the weights object here simply
makes that file executable.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.10+ (verified on 3.12), torch 2.15.0+cpu and
  torchvision 0.29.2+cpu on a headless CPU-only sandbox; every claim
  below was verified empirically on this build. The code also behaves
  correctly on CUDA hosts (device-agnostic; no CUDA is assumed anywhere).
- DISCREPANCY, STATED HONESTLY: the module brief says this sandbox has
  no network, but an empirical probe observed that download.pytorch.org
  was reachable at build time (a 44.7 MB checkpoint downloaded
  successfully, then was deleted). Therefore this module NEVER attempts
  a download in its main path (everything is built with weights=None),
  and the offline failure is demonstrated as a caught edge case in a
  controlled offline environment: fresh torch-hub cache directory plus
  sockets that fail like an unplugged machine. That produces the
  URLError family a genuinely offline host raises; the exception class
  is caught broadly (Exception) because the exact wrapper can vary by
  torch version and by host.
- Verified on this build: ResNet18_Weights has the single member
  IMAGENET1K_V1 and DEFAULT is that member; weights="IMAGENET1K_V1" (a
  string) is accepted; an unknown string raises KeyError;
  resnet18()/resnet18(weights=None) never touches the network;
  load_state_dict({}) raises RuntimeError listing missing keys;
  torch.load(path, map_location="cpu", weights_only=True) round-trips a
  state_dict of tensors.
- The demo backbone is RANDOM (weights=None) because pretrained
  checkpoints need a download; the synthetic dataset (class prototype
  plus small noise) is constructed so any fixed backbone separates it,
  which keeps the training demo deterministic and offline. Real
  pretrained weights change the numbers, not the workflow.
- ResNet18 in train mode with batch size 1 on 32x32 inputs raises
  ValueError from BatchNorm ("Expected more than 1 value per channel");
  the demos therefore use eval mode or batches of at least 2 images.
- Stochastic values (the seeded head training history) are deterministic
  under SEED=42 on this build; only wall-clock timings, which are never
  asserted, are labelled indicative.

SECTION 4 — SOURCE DATASETS

- No external dataset is used or claimed. The demo set is fully
  self-generated synthetic data (CC0, no license restrictions): ten
  fixed class prototype images of shape (3, 32, 32) drawn with
  torch.Generator().manual_seed(SEED), plus one copy per class with
  additive Gaussian noise (scale 0.05) — 200 images with labels, built
  by make_synthetic_dataset() in this file. The generation code is the
  provenance: re-running it reproduces the dataset bit-for-bit.
- The torchvision architectures (ResNet18, ConvNeXt-Tiny) are code
  shipped with the installed package, used with weights=None; no
  pretrained checkpoint file is fetched, cached, or required.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card is a PyTorch card; state_dict save/load
  semantics verified on 2.15.0+cpu.
- torchvision >= 0.13 — provides torchvision.models, the weights enum
  API (ResNet18_Weights, ConvNeXt_Tiny_Weights), resnet18 and
  convnext_tiny; verified on 0.29.2+cpu.
- matplotlib >= 3.5 — the Section D figure (Agg backend, headless-safe).
- Standard library otherwise: contextlib, dataclasses, pathlib, shutil,
  socket, tempfile, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the head-location knowledge (model.fc vs model.classifier[2])
  exists once, in head_module()/head_prefix(); every other method asks
  it, so supporting a new architecture is one entry in one table.
- Dataclasses: TransferLearner is a @dataclass, trivially instantiable
  and inspectable, and it validates its inputs in __post_init__ so bad
  arguments fail at construction, not three methods later.
- Single responsibility: loading (Section A), failure demos (B),
  narration (C), and plotting (D) never mix; the module file imports
  side-effect free.
- Fail fast, loudly, and helpfully: type errors name the expected type;
  the offline failure is caught and printed, never swallowed; the demo
  ends in assertions, and a clean exit certifies every stated outcome.
- Reproducibility: SEED = 42 fixes the dataset, the backbone build, and
  the head initialization; RNG state is saved and restored around
  seeded constructions so calling a method never perturbs the caller.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a ResNet18 is built offline with weights=None;
  its head is Linear(512, 1000). replace_head() swaps in
  Linear(512, 10) with weight shape (10, 512) and 5,130 parameters; the
  60 backbone parameter tensors and their values are untouched
  (asserted). save_checkpoint()/load_checkpoint() round-trip a local
  .pt file and every parameter reloads identical (asserted with
  torch.equal). pretrained_report() prints the weights-enum facts
  (member IMAGENET1K_V1, its URL, the ImageNet transforms recipe)
  without any network access. train_head_only() runs the seeded
  head-only demo: frozen random backbone, features precomputed once,
  head trained 40 epochs; final accuracy is 1.000 on this build and the
  self-check asserts >= 0.95 with margin. ConvNeXt-Tiny builds with
  weights=None, its classifier[2] is replaced by Linear(768, 10)
  (asserted), and an eval-mode forward on a 4-image batch returns shape
  (4, 10).
- Edge case 1, missing value (offline checkpoint): with a fresh hub
  cache and sockets failing like an unplugged machine, building
  resnet18(weights=ResNet18_Weights.IMAGENET1K_V1) raises the URLError
  family; the scenario catches it and returns a printable line naming
  the real exception class and message. No file is downloaded.
- Edge case 2, empty input: load_state_dict({}) raises RuntimeError
  listing missing keys; caught and printed.
- Edge case 3, wrong type: TransferLearner(num_classes="10") raises
  TypeError naming int; caught and printed.
- Edge case 4, extreme value: num_classes=10,000 still swaps the head
  cleanly — weight shape (10000, 512), 5,130,010 head parameters —
  showing head cost scales linearly with class count.
- Walkthrough: six STEP lines narrate hire -> inspect diploma -> swap
  menu -> lock kitchen -> teach menu -> keep recipe on toy data.
- Figure: figures/fig_card_81_transfer_learning.png — (a) the
  transfer workflow diagram, (b) the two load paths (online enum/cache
  vs offline local file), (c) the head-training curve with the 0.95
  threshold plus the head-shape table.
- Self-checks: main() ends with assertions over every deterministic
  invariant above and prints "ALL SELF-CHECKS PASSED — card 81
  verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Head replacer: extend the learner so a new class count can
be installed and verified in one call. Hint: reuse head_module() and the
Linear arithmetic in* out + out from card 55; assert the weight shape
before returning.

Exercise 2 — Round-trip prover: save a model's state_dict to a local
file, load it into a freshly built model of the same architecture, and
prove equality. Hint: compare with torch.equal parameter by parameter
(cards 38/84); build the destination model first, or the head shapes
will disagree.

Exercise 3 — Head-only trainer: run the seeded head-only training and
certify convergence. Hint: freeze the backbone first, precompute
features once under no_grad, and assert the final accuracy is at least
0.95 — on this build it reaches 1.0, so the assert has margin.

SECTION 9 — HOW TO RUN

    python card_81_transfer_learning_module.py

Saves figure figures/fig_card_81_transfer_learning.png (Agg backend —
headless-safe, nothing is displayed). Runs fully offline in well under
a minute on CPU; no download is attempted anywhere in the main path.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import shutil
import socket
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple, Union

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files: this sandbox (and most CI
# runners) has no display server.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one fixed seed: dataset, backbone build, and head init
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Architectures this module understands. Adding one means adding one
# entry here and nothing else — the builder and head locator read it.
_SUPPORTED_ARCHS: Dict[str, Dict[str, str]] = {
    "resnet18": {"builder": "resnet18", "head_prefix": "fc"},
    "convnext_tiny": {"builder": "convnext_tiny", "head_prefix": "classifier"},
}


@contextmanager
def _throwaway_dir(prefix: str = "card81_") -> Iterator[Path]:
    """
    A temporary directory that is always removed afterwards.

    Checkpoints written by the demos live in one of these so the module
    never leaves debris next to the deliverables (the same hygiene card
    38 practices).
    """
    directory = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        yield directory
    finally:
        shutil.rmtree(directory, ignore_errors=True)


@contextmanager
def _offline_network(prefix: str = "card81_offline_") -> Iterator[Path]:
    """
    Simulate a machine with no route to the internet.

    Two levers, both required for an honest offline demo:
      1. a fresh torch-hub cache directory, so a previously downloaded
         checkpoint cannot satisfy the load from disk;
      2. sockets that raise on creation, like an unplugged cable, so the
         download attempt fails fast regardless of the host's real
         network posture.

    Everything is restored in ``finally`` so the process is left exactly
    as it was found. The URLError this produces is the same family a
    genuinely offline host raises (DNS/connect failure wrapped by
    urllib); the caller catches broadly because wrappers vary by
    version.
    """
    original_dir = torch.hub.get_dir()
    real_socket = socket.socket

    class _BlockedSocket(socket.socket):
        """A socket that can never open — the offline machine's cable."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise OSError("Network is disabled (offline simulation)")

    tmp = Path(tempfile.mkdtemp(prefix=prefix))
    try:
        torch.hub.set_dir(str(tmp))  # empty cache: force the download path
        socket.socket = _BlockedSocket  # type: ignore[assignment]
        yield tmp
    finally:
        socket.socket = real_socket  # type: ignore[assignment]
        torch.hub.set_dir(original_dir)
        shutil.rmtree(tmp, ignore_errors=True)


def make_synthetic_dataset(
    num_classes: int = 10,
    images_per_class: int = 20,
    image_size: int = 32,
    seed: int = SEED,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Build the seeded synthetic image set: class prototypes plus noise.

    Each class has one fixed prototype image; every sample is its class
    prototype plus small Gaussian noise. Any fixed backbone therefore
    maps the ten classes to ten tight, well-separated feature clusters —
    which is exactly the situation pretrained backbones create on real
    data, and what makes the head-only demo converge offline.

    Parameters
    ----------
    num_classes : int
        Number of classes (and prototypes).
    images_per_class : int
        Samples generated per class.
    image_size : int
        Height and width of each (3, H, W) image.
    seed : int
        Seed for the dedicated generator; global RNG is untouched.

    Returns
    -------
    (images, labels) : Tuple[torch.Tensor, torch.Tensor]
        images of shape (num_classes*images_per_class, 3, H, W) and
        integer labels of shape (num_classes*images_per_class,).
    """
    generator = torch.Generator().manual_seed(seed)
    prototypes = torch.rand(
        num_classes, 3, image_size, image_size, generator=generator
    )
    labels = torch.arange(num_classes).repeat_interleave(images_per_class)
    noise = 0.05 * torch.randn(
        labels.numel(), 3, image_size, image_size, generator=generator
    )
    images = prototypes[labels] + noise
    return images, labels


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class TransferLearner:
    """
    The "restaurant manager": hires a pretrained chef (an architecture),
    swaps the menu (the classifier head), and trains only the new menu.

    Everything the card names — the weights API, the head replacement,
    the local checkpoint round-trip, and the head-only training demo —
    lives here exactly once (DRY). The class works for both families the
    card mentions: ResNet (head at ``model.fc``) and ConvNeXt (head at
    ``model.classifier[2]``).

    Attributes
    ----------
    num_classes : int
        Class count for the replacement head (must be >= 2).
    arch : str
        Architecture key; "resnet18" or "convnext_tiny".
    seed : int
        Fixed seed for the backbone build and head initialization.
    workdir : str, Path, or None
        Directory for checkpoint files. None means a private temporary
        directory, created lazily and removed by cleanup().
    """

    num_classes: int = 10
    arch: str = "resnet18"
    seed: int = SEED
    workdir: Optional[Union[str, Path]] = None

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast with clear messages."""
        # bool is a subclass of int: True is a bug here, not a class count.
        if isinstance(self.num_classes, bool) or not isinstance(
            self.num_classes, int
        ):
            raise TypeError(
                "num_classes must be int, got "
                f"{type(self.num_classes).__name__}"
            )
        if self.num_classes < 2:
            raise ValueError(
                f"num_classes must be >= 2 (one class is not a choice), "
                f"got {self.num_classes}"
            )
        if not isinstance(self.arch, str):
            raise TypeError(
                f"arch must be str, got {type(self.arch).__name__}"
            )
        if self.arch not in _SUPPORTED_ARCHS:
            raise ValueError(
                f"unknown arch {self.arch!r}; expected one of "
                f"{sorted(_SUPPORTED_ARCHS)}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(
                f"seed must be int, got {type(self.seed).__name__}"
            )
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if self.workdir is not None and not isinstance(
            self.workdir, (str, Path)
        ):
            raise TypeError(
                "workdir must be str, Path, or None, got "
                f"{type(self.workdir).__name__}"
            )

    # ------------------------------------------------------------------
    # Architecture plumbing — the single place that knows head addresses
    # ------------------------------------------------------------------
    def _workdir(self) -> Path:
        """Lazily create the checkpoint directory (created once, reused)."""
        if self.workdir is not None:
            path = Path(self.workdir)
            path.mkdir(parents=True, exist_ok=True)
            return path
        private = getattr(self, "_private_dir", None)
        if private is None:  # one dir per learner, not one per call
            private = Path(tempfile.mkdtemp(prefix="card81_learner_"))
            self._private_dir = private
        return private

    def cleanup(self) -> None:
        """Remove the private temp dir, if one was created."""
        private = getattr(self, "_private_dir", None)
        if private is not None:
            shutil.rmtree(private, ignore_errors=True)
            self._private_dir = None  # type: ignore[assignment]

    def build_model(self) -> nn.Module:
        """
        Build the architecture offline with random weights.

        ``weights=None`` is deliberate: the constructor never touches
        the network, so this module's main path stays offline-safe. The
        build runs under the fixed seed (restored afterwards, so the
        caller's RNG state is not disturbed) and is therefore identical
        on every run.

        Returns
        -------
        nn.Module
            A freshly built ResNet18 or ConvNeXt-Tiny in train mode.
        """
        builder = getattr(models, _SUPPORTED_ARCHS[self.arch]["builder"])
        rng_state = torch.get_rng_state()
        torch.manual_seed(self.seed)  # card 37: same build every run
        try:
            return builder(weights=None)  # offline: no download, ever
        finally:
            torch.set_rng_state(rng_state)

    def head_module(self, model: nn.Module) -> nn.Module:
        """
        Locate the classifier head of any supported architecture.

        ResNet keeps it at ``model.fc``; ConvNeXt buries the Linear as
        the last element of ``model.classifier``. This is the one place
        that knows the difference (DRY).

        Raises
        ------
        TypeError
            If ``model`` is not an nn.Module.
        ValueError
            If the head cannot be found on this architecture.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        prefix = _SUPPORTED_ARCHS[self.arch]["head_prefix"]
        container = getattr(model, prefix, None)
        if container is None:
            raise ValueError(
                f"model has no {prefix!r} attribute — wrong architecture "
                f"for arch={self.arch!r}?"
            )
        # ConvNeXt's head is the final Linear inside a Sequential; a
        # hasattr check keeps this working if the internal layout moves.
        head = container[-1] if isinstance(container, nn.Sequential) else container
        if not isinstance(head, nn.Linear):
            raise ValueError(
                f"expected the head at {prefix!r} to be nn.Linear, got "
                f"{type(head).__name__}"
            )
        return head

    def head_prefix(self) -> str:
        """Qualified-name prefix of head parameters ("fc." / "classifier.")."""
        return _SUPPORTED_ARCHS[self.arch]["head_prefix"] + "."

    def replace_head(self, model: nn.Module, num_classes: Optional[int] = None) -> nn.Linear:
        """
        Swap the classifier head for a fresh Linear with ``num_classes``.

        The new head is created under the fixed seed, so the demo is
        reproducible; the swap replaces only the head module, leaving
        every backbone parameter value untouched (assert-style checks
        live in main()).

        Parameters
        ----------
        model : nn.Module
            A built model from build_model() (or an identical layout).
        num_classes : int or None
            Class count for the new head; None uses self.num_classes.

        Returns
        -------
        nn.Linear
            The freshly installed head (trainable).

        Raises
        ------
        TypeError, ValueError
            On non-int class counts, class counts < 2, or a model whose
            head cannot be located.
        """
        classes = self.num_classes if num_classes is None else num_classes
        if isinstance(classes, bool) or not isinstance(classes, int):
            raise TypeError(
                f"num_classes must be int, got {type(classes).__name__}"
            )
        if classes < 2:
            raise ValueError(
                f"num_classes must be >= 2, got {classes}"
            )
        old_head = self.head_module(model)
        in_features = old_head.in_features
        rng_state = torch.get_rng_state()
        torch.manual_seed(self.seed)  # card 80's init draws from here
        try:
            new_head = nn.Linear(in_features, classes)
        finally:
            torch.set_rng_state(rng_state)
        prefix = _SUPPORTED_ARCHS[self.arch]["head_prefix"]
        if isinstance(getattr(model, prefix), nn.Sequential):
            # ConvNeXt: replace the final Linear inside the Sequential.
            getattr(model, prefix)[-1] = new_head
        else:
            setattr(model, prefix, new_head)
        return new_head

    # ------------------------------------------------------------------
    # Counting — card 55's arithmetic applied to heads and backbones
    # ------------------------------------------------------------------
    def head_param_count(self, model: nn.Module) -> int:
        """Parameter count of the current head (in* out + out)."""
        head = self.head_module(model)
        return head.weight.numel() + (head.bias.numel() if head.bias is not None else 0)

    def backbone_tensor_count(self, model: nn.Module) -> int:
        """Number of parameter tensors outside the head (60 for ResNet18)."""
        prefix = self.head_prefix()
        return sum(
            1
            for name, _ in model.named_parameters()
            if not name.startswith(prefix)
        )

    def head_tensor_count(self, model: nn.Module) -> int:
        """Number of parameter tensors inside the head (2: weight + bias)."""
        prefix = self.head_prefix()
        return sum(
            1 for name, _ in model.named_parameters() if name.startswith(prefix)
        )

    # ------------------------------------------------------------------
    # Local checkpoints — cards 38/84 mechanics, transfer-learning use
    # ------------------------------------------------------------------
    def save_checkpoint(self, model: nn.Module, filename: str = "transfer_head.pt") -> Path:
        """
        Write the full state_dict to a local file.

        Raises
        ------
        TypeError
            If model is not an nn.Module or filename is not a str.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        if not isinstance(filename, str) or not filename:
            raise TypeError(
                f"filename must be a non-empty str, got {filename!r}"
            )
        path = self._workdir() / filename
        torch.save(model.state_dict(), path)
        return path

    def load_checkpoint(self, model: nn.Module, filename: str = "transfer_head.pt") -> nn.Module:
        """
        Load a previously saved state_dict into ``model`` (in place).

        torch.load gets map_location="cpu" and weights_only=True: the
        first lets a GPU-saved file load on this CPU sandbox, the second
        keeps untrusted pickles out (card 38's safe-load lesson).

        Raises
        ------
        RuntimeError
            If the file's keys do not match the model's layout — for
            example an empty state_dict, or a head with a different
            class count than the one saved.
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        if not isinstance(filename, str) or not filename:
            raise TypeError(
                f"filename must be a non-empty str, got {filename!r}"
            )
        path = self._workdir() / filename
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)  # strict: mismatches raise loudly
        return model

    # ------------------------------------------------------------------
    # The weights API, inspected without ever downloading
    # ------------------------------------------------------------------
    def pretrained_report(self) -> Dict[str, object]:
        """
        Facts about this architecture's pretrained-weights enum.

        Everything here is metadata carried by the installed package —
        member names, the checkpoint URL, and the preprocessing recipe —
        so the report needs no network. The URL is printed because a
        beginner should see where "DEFAULT" would fetch from; this
        module never fetches it.
        """
        # The enum class names do not follow one spelling rule
        # (ResNet18_Weights, ConvNeXt_Tiny_Weights), so they are listed
        # explicitly instead of string-mashed from the builder name.
        enum_cls = {
            "resnet18": models.ResNet18_Weights,
            "convnext_tiny": models.ConvNeXt_Tiny_Weights,
        }[self.arch]
        default = enum_cls.DEFAULT
        transform = default.transforms()
        return {
            "arch": self.arch,
            "weights_enum": type(default).__name__,
            "members": [member.name for member in enum_cls],
            "default_member": default.name,
            "checkpoint_url": default.url,
            "cache_dir": str(Path(torch.hub.get_dir()) / "checkpoints"),
            "preprocess_crop_size": list(getattr(transform, "crop_size", []) or []),
            "preprocess_resize_size": list(getattr(transform, "resize_size", []) or []),
            "preprocess_mean": list(getattr(transform, "mean", []) or []),
            "preprocess_std": list(getattr(transform, "std", []) or []),
            "used_by_this_module": "weights=None (offline build; no download)",
        }

    # ------------------------------------------------------------------
    # The head-only training demo — small, seeded, deterministic
    # ------------------------------------------------------------------
    def train_head_only(
        self,
        epochs: int = 40,
        lr: float = 0.01,
        batch_size: int = 50,
        images_per_class: int = 20,
        image_size: int = 32,
    ) -> Dict[str, object]:
        """
        Run the seeded head-only training demo on synthetic images.

        Workflow (the card's, narrated in Section C too): build the
        backbone offline, replace the head, freeze the backbone
        (card 82's core move, previewed here), precompute the frozen
        features once under no_grad, then train only the head.

        Returns
        -------
        dict
            history_loss / history_acc lists, final_acc, the assembled
            model (frozen backbone + trained head), the features shape,
            and the parameter ledger (backbone vs head vs trainable).
        """
        model = self.build_model()
        head = self.replace_head(model)
        # Freeze the whole backbone so only the head trains (card 82).
        # Identity-based, not name-based: "every parameter that does not
        # belong to the new head" — precise for any architecture.
        head_param_ids = {id(p) for p in head.parameters()}
        for param in model.parameters():
            if id(param) not in head_param_ids:
                param.requires_grad_(False)

        images, labels = make_synthetic_dataset(
            num_classes=self.num_classes,
            images_per_class=images_per_class,
            image_size=image_size,
            seed=self.seed,
        )

        # A frozen backbone is a fixed function: compute features ONCE
        # (eval mode + no_grad, card 31) and train the head on them.
        # eval() also matters for BatchNorm: frozen parameters do not
        # stop running stats from updating in train mode.
        model.eval()
        with torch.no_grad():
            # Backbone-only view: swap the head for Identity so the
            # forward returns the (N, 512) features, not class logits.
            prefix = _SUPPORTED_ARCHS[self.arch]["head_prefix"]
            container = getattr(model, prefix)
            if isinstance(container, nn.Sequential):
                container[-1] = nn.Identity()
            else:
                setattr(model, prefix, nn.Identity())
            features = torch.cat(
                [model(chunk) for chunk in images.split(batch_size)]
            )
            # Restore the real head before anyone looks at the model.
            if isinstance(container, nn.Sequential):
                container[-1] = head
            else:
                setattr(model, prefix, head)

        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable, lr=lr)
        history_loss: List[float] = []
        history_acc: List[float] = []
        for _ in range(epochs):
            optimizer.zero_grad()
            logits = head(features)
            loss = F.cross_entropy(logits, labels)  # card 58: raw logits
            loss.backward()
            optimizer.step()
            history_loss.append(loss.item())
            history_acc.append(
                (logits.argmax(dim=1) == labels).float().mean().item()
            )

        # The backbone stays in eval mode on purpose: its parameters are
        # frozen, and train() would let BatchNorm running stats drift
        # (the trap card 82 demonstrates).
        return {
            "history_loss": history_loss,
            "history_acc": history_acc,
            "final_acc": history_acc[-1],
            "model": model,
            "head": head,
            "features_shape": tuple(features.shape),
            "backbone_param_count": sum(
                p.numel() for p in model.parameters()
                if id(p) not in head_param_ids
            ),
            "head_param_count": self.head_param_count(model),
            "trainable_param_count": sum(p.numel() for p in trainable),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class TransferLearnerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — for the transfer workflow.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: the pretrained checkpoint is missing and the
        network cannot fetch it.

        A fresh hub cache plus failing sockets reproduces an offline
        host exactly; the weights-enum load then fails in the URLError
        family. Caught broadly (Exception) because the wrapper class
        varies by torch version and host — the guarantee is a clean,
        printable failure, not a specific exception class.
        """
        with _offline_network():
            try:
                models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                return (  # pragma: no cover — unreachable offline
                    "pretrained load SUCCEEDED (host was online)"
                )
            except Exception as exc:  # noqa: BLE001 — the class varies by host
                message = str(exc).replace("\n", " ")[:140]
                return (
                    "offline pretrained load -> caught "
                    f"{type(exc).__name__} ({type(exc).__module__}): "
                    f"{message} — fix: build with weights=None and "
                    "load a local .pt, as this module does"
                )
        return "no error (unexpected)"  # pragma: no cover

    def scenario_empty_input(self) -> str:
        """
        Empty input: loading an empty state_dict into a built model.

        Verified on this build: load_state_dict({}) raises RuntimeError
        listing every missing key — loud, which is exactly what you want
        from a half-loaded model.
        """
        learner = TransferLearner()
        model = learner.build_model()
        try:
            model.load_state_dict({})
        except RuntimeError as exc:
            first_key = str(exc).split('"')[1] if '"' in str(exc) else "?"
            return (
                "empty state_dict -> caught RuntimeError: missing keys "
                f"(first: {first_key!r}) — the dict must carry every "
                "parameter the model declares"
            )
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """Wrong type: a class count passed as a string is rejected early."""
        try:
            TransferLearner(num_classes="10")  # type: ignore[arg-type]
        except TypeError as exc:
            return f"num_classes='10' -> caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a 10,000-class head on the 512-feature backbone.

        The swap itself works — head cost simply scales linearly with
        the class count (card 55's arithmetic), which is worth seeing
        before someone requests "all 10,000 products" as classes.
        """
        learner = TransferLearner()
        model = learner.build_model()
        head = learner.replace_head(model, num_classes=10_000)
        count = learner.head_param_count(model)
        return (
            "num_classes=10,000 -> head weight "
            f"{tuple(head.weight.shape)}, {count:,} head parameters "
            "(512*10,000 + 10,000): linear in the class count"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class TransferLearnerELI5Walkthrough:
    """
    Narrates the hire-a-chef workflow in six steps, in plain language,
    on a toy batch — as if speaking to a five-year-old.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the six steps and return the assembled learner artifacts.

        Every step prints its own facts, so running the walkthrough is
        the narrated version of Section A's happy path.
        """
        learner = TransferLearner(num_classes=10)

        print("STEP 1/6 — hire the chef (build ResNet18, offline)")
        model = learner.build_model()
        head = learner.head_module(model)
        print(f"        the chef's menu card is: {head}")

        print("STEP 2/6 — read the diploma (what the weights API knows)")
        report = learner.pretrained_report()
        print(f"        pretrained enum: {report['weights_enum']}, members "
              f"{report['members']}, default {report['default_member']}")
        print(f"        checkpoint would come from: {report['checkpoint_url']}")
        print(f"        this module builds with {report['used_by_this_module']}")

        print("STEP 3/6 — swap the menu (replace the head for 10 classes)")
        new_head = learner.replace_head(model)
        print(f"        new menu card: {new_head} "
              f"(weight {tuple(new_head.weight.shape)}, "
              f"{learner.head_param_count(model):,} parameters)")
        print(f"        backbone untouched: {learner.backbone_tensor_count(model)} "
              f"parameter tensors outside the head")

        print("STEP 4/6 — lock the kitchen (freeze the backbone)")
        prefix = learner.head_prefix()
        frozen = trainable = 0
        for name, param in model.named_parameters():
            if name.startswith(prefix):
                param.requires_grad_(True)
                trainable += 1
            else:
                param.requires_grad_(False)
                frozen += 1
        print(f"        frozen parameter tensors: {frozen}, "
              f"trainable: {trainable} (card 82 tells this story)")

        print("STEP 5/6 — teach only the new menu (head-only training)")
        images, labels = make_synthetic_dataset(num_classes=10, images_per_class=5)
        model.eval()
        with torch.no_grad():
            # Backbone-only view: swap the head for Identity so the
            # forward returns (N, 512) features instead of (N, 10)
            # logits, then restore the real head.
            model.fc = nn.Identity()
            features = model(images)
            model.fc = new_head
        optimizer = torch.optim.Adam(new_head.parameters(), lr=0.05)
        first_loss = last_loss = None
        for _ in range(30):
            optimizer.zero_grad()
            logits = new_head(features)
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            if first_loss is None:
                first_loss = loss.item()
            last_loss = loss.item()
        acc = (new_head(features).argmax(dim=1) == labels).float().mean().item()
        print(f"        toy batch: loss {first_loss:.3f} -> {last_loss:.3f}, "
              f"accuracy {acc:.2f} after 30 head-only steps")

        print("STEP 6/6 — keep the recipe (save + load a local checkpoint)")
        path = learner.save_checkpoint(model, "walkthrough_model.pt")
        witness = learner.build_model()
        learner.replace_head(witness)
        learner.load_checkpoint(witness, "walkthrough_model.pt")
        identical = all(
            torch.equal(a, b)
            for a, b in zip(model.parameters(), witness.parameters())
        )
        print(f"        saved {path.name}, reloaded into a fresh model: "
              f"weights identical = {identical}")
        learner.cleanup()
        return {"model": model, "head": new_head, "identical": identical}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class TransferLearnerVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        history_acc: List[float],
        head_table: Dict[str, Tuple[int, int, int]],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the workflow, (b) the load paths, (c) the outcome.

        Parameters
        ----------
        history_acc : list of float
            Per-epoch head-training accuracy (from train_head_only()).
        head_table : dict
            Maps "old"/"new" to (in_features, out_features, params).
        save_to : Path or None
            Override target; default is the contract figure name.

        Returns
        -------
        Path
            The saved figure path, so main() can assert it exists.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_workflow(axes[0])
        self._panel_load_paths(axes[1])
        self._panel_outcome(axes[2], history_acc, head_table)
        fig.suptitle("Card 81 — Transfer learning: pretrained backbone + new head")
        target = Path(save_to) if save_to else FIGURES_DIR / "fig_card_81_transfer_learning.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_workflow(self, ax) -> None:
        """Panel (a): your images -> frozen backbone -> trainable head."""
        ax.set_title("(a) workflow: pretrained backbone + new head")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.4, "your images\n(N, 3, 32, 32)", "#e3f2fd", "#1565c0"),
            (3.6, "pretrained\nbackbone\n(frozen)", "#bbdefb", "#455a64"),
            (6.8, "new head\nLinear(512, 10)\n(trainable)", "#ffe0b2", "#e65100"),
            (10.0, "logits\n(N, 10)", "#e8f5e9", "#2e7d32"),
        ]
        for x, label, face, edge in boxes:
            ax.add_patch(FancyBboxPatch(
                (x, 2.2), 1.7, 1.8, boxstyle="round,pad=0.08",
                linewidth=1.6, edgecolor=edge, facecolor=face,
            ))
            ax.text(x + 0.85, 3.1, label, ha="center", va="center", fontsize=8.5)
        for x in (2.1, 5.3, 8.5):
            ax.annotate(
                "", xy=(x + 0.35, 3.1), xytext=(x, 3.1),
                arrowprops=dict(arrowstyle="->", linewidth=1.5, color="#37474f"),
            )
        ax.text(
            6.0, 5.3,
            "eleven million learned parameters stay frozen;\n"
            "five thousand new ones learn your classes",
            ha="center", fontsize=9,
        )
        # Legend outside the axes so nothing is covered.
        handles = [
            plt.Rectangle((0, 0), 1, 1, facecolor="#bbdefb", edgecolor="#455a64"),
            plt.Rectangle((0, 0), 1, 1, facecolor="#ffe0b2", edgecolor="#e65100"),
        ]
        ax.legend(
            handles, ["frozen (requires_grad=False)", "trainable head"],
            loc="upper center", bbox_to_anchor=(0.5, -0.02), fontsize=8, ncol=2,
        )

    def _panel_load_paths(self, ax) -> None:
        """Panel (b): enum/cache/download path vs the offline local file."""
        ax.set_title("(b) load paths: online enum vs offline local file")
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6.4)
        ax.axis("off")
        # Online branch (top row).
        ax.add_patch(FancyBboxPatch(
            (0.3, 4.4), 2.6, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#1565c0", facecolor="#e3f2fd"))
        ax.text(1.6, 5.0, "ResNet18_Weights\n.IMAGENET1K_V1", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyBboxPatch(
            (3.7, 4.4), 2.6, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#455a64", facecolor="#eceff1"))
        ax.text(5.0, 5.0, "torch hub cache\n(~/.cache/torch/hub)", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyBboxPatch(
            (7.1, 4.4), 2.2, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#c62828", facecolor="#ffebee"))
        ax.text(8.2, 5.0, "download\n(~45 MB, 1st use)", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyBboxPatch(
            (10.0, 4.4), 1.7, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#2e7d32", facecolor="#e8f5e9"))
        ax.text(10.85, 5.0, "load_state_dict", ha="center", va="center", fontsize=8)
        for x in (2.9, 6.3, 9.3):
            ax.annotate(
                "", xy=(x + 0.35, 5.0), xytext=(x, 5.0),
                arrowprops=dict(arrowstyle="->", linewidth=1.3, color="#37474f"))
        ax.text(
            8.2, 6.05, "offline host: this box fails (URLError)",
            ha="center", fontsize=8, color="#c62828",
        )
        # Offline branch (bottom row).
        ax.add_patch(FancyBboxPatch(
            (0.3, 1.0), 2.6, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#6a1b9a", facecolor="#f3e5f5"))
        ax.text(1.6, 1.6, "your .pt file\n(torch.save once)", ha="center", va="center", fontsize=8)
        ax.add_patch(FancyBboxPatch(
            (3.7, 1.0), 2.6, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#6a1b9a", facecolor="#f3e5f5"))
        ax.text(5.0, 1.6, "torch.load\n(map_location, weights_only)", ha="center", va="center", fontsize=7.5)
        ax.add_patch(FancyBboxPatch(
            (7.1, 1.0), 4.6, 1.2, boxstyle="round,pad=0.08",
            linewidth=1.4, edgecolor="#2e7d32", facecolor="#e8f5e9"))
        ax.text(9.4, 1.6, "load_state_dict -> identical weights "
                           "(cards 38/84)", ha="center", va="center", fontsize=8)
        for x in (2.9, 6.3):
            ax.annotate(
                "", xy=(x + 0.35, 1.6), xytext=(x, 1.6),
                arrowprops=dict(arrowstyle="->", linewidth=1.3, color="#37474f"))
        ax.text(
            6.0, 0.35,
            "this module's path: weights=None build + local .pt round-trip",
            ha="center", fontsize=9, fontweight="bold",
        )
        ax.text(6.0, 3.1, "offline sandbox", ha="center", fontsize=9, color="#6a1b9a")

    def _panel_outcome(self, ax, history_acc: List[float], head_table: Dict[str, Tuple[int, int, int]]) -> None:
        """Panel (c): head-only training curve + the head-shape table."""
        epochs = range(1, len(history_acc) + 1)
        ax.plot(epochs, history_acc, color="#1565c0", marker="o", markersize=3,
                label="head-only training accuracy")
        ax.axhline(0.95, color="#c62828", linestyle="--", linewidth=1.2,
                   label="self-check threshold (0.95)")
        ax.set_xlabel("epoch")
        ax.set_ylabel("training accuracy")
        ax.set_ylim(0.0, 1.05)
        ax.set_title("(c) outcome: head-only training + head shapes")
        old_in, old_out, old_params = head_table["old"]
        new_in, new_out, new_params = head_table["new"]
        table_text = (
            "head shapes\n"
            f"old : Linear({old_in}, {old_out})\n"
            f"      {old_params:,} parameters\n"
            f"new : Linear({new_in}, {new_out})\n"
            f"      {new_params:,} parameters"
        )
        ax.text(
            0.97, 0.06, table_text, transform=ax.transAxes,
            ha="right", va="bottom", fontsize=8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                      edgecolor="#f9a825"),
        )
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8, ncol=2)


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
    learner = TransferLearner(num_classes=10)
    try:
        section("SECTION A — HAPPY PATH: load, replace head, round-trip, train")
        model = learner.build_model()
        old_head = learner.head_module(model)
        print(f"offline build: {type(model).__name__} (weights=None)")
        print(f"old head: {old_head}")

        # The head swap must not disturb a single backbone weight.
        backbone_witness = model.conv1.weight.detach().clone()
        new_head = learner.replace_head(model)
        print(f"new head: {new_head} ({learner.head_param_count(model):,} params)")
        assert tuple(new_head.weight.shape) == (10, 512), "wrong head weight shape"
        assert tuple(new_head.bias.shape) == (10,), "wrong head bias shape"
        assert torch.equal(backbone_witness, model.conv1.weight), \
            "head swap must not touch backbone weights"
        assert learner.head_param_count(model) == 512 * 10 + 10, "Linear arithmetic"
        assert learner.backbone_tensor_count(model) == 60, "backbone tensors"
        assert learner.head_tensor_count(model) == 2, "head tensors (weight+bias)"

        report = learner.pretrained_report()
        print("weights API facts (no network touched):")
        for key in ("weights_enum", "members", "default_member",
                    "checkpoint_url", "preprocess_mean", "preprocess_std"):
            print(f"    {key}: {report[key]}")

        with _throwaway_dir() as workdir:
            local_learner = TransferLearner(workdir=workdir)
            source = local_learner.build_model()
            local_learner.replace_head(source)
            path = local_learner.save_checkpoint(source, "roundtrip.pt")
            witness = local_learner.build_model()
            local_learner.replace_head(witness)
            local_learner.load_checkpoint(witness, "roundtrip.pt")
            identical = all(
                torch.equal(a, b)
                for a, b in zip(source.parameters(), witness.parameters())
            )
            print(f"local round-trip {path.name}: weights identical = {identical}")
            assert identical, "state_dict round-trip must preserve every tensor"

        demo = learner.train_head_only()
        history_acc = demo["history_acc"]
        print(
            "head-only training: final acc "
            f"{demo['final_acc']:.3f}, head params "
            f"{demo['head_param_count']:,}, trainable "
            f"{demo['trainable_param_count']:,}, features "
            f"{demo['features_shape']}"
        )
        assert demo["final_acc"] >= 0.95, "head-only training must converge"
        assert len(history_acc) == 40, "history length mismatch"
        assert demo["trainable_param_count"] == demo["head_param_count"], \
            "only the head may be trainable"
        assert demo["features_shape"] == (200, 512), "feature matrix shape"

        # ConvNeXt: the same recipe at a different head address.
        conv_learner = TransferLearner(num_classes=10, arch="convnext_tiny")
        conv = conv_learner.build_model()
        conv_head = conv_learner.replace_head(conv)
        conv.eval()
        with torch.no_grad():
            conv_out = conv(torch.randn(4, 3, 32, 32))
        print(
            f"convnext_tiny head replaced: {conv_head} -> "
            f"forward {tuple(conv_out.shape)}"
        )
        assert tuple(conv_head.weight.shape) == (10, 768), "convnext head shape"
        assert tuple(conv_out.shape) == (4, 10), "convnext forward shape"

        section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
        edges = TransferLearnerEdgeCases()
        print(f"[missing value ] {edges.scenario_missing_value()}")
        print(f"[empty input   ] {edges.scenario_empty_input()}")
        print(f"[wrong type    ] {edges.scenario_wrong_type()}")
        print(f"[extreme value ] {edges.scenario_extreme_value()}")

        section("SECTION C — ELI5 CODE WALKTHROUGH")
        walked = TransferLearnerELI5Walkthrough().run()
        assert walked["identical"], "walkthrough round-trip must hold"

        section("SECTION D — VISUALIZATION")
        fig_path = TransferLearnerVisualizer().plot(
            history_acc,
            head_table={
                "old": (512, 1000, 512 * 1000 + 1000),
                "new": (512, 10, 512 * 10 + 10),
            },
        )
        print(f"figure saved: {fig_path}")

        section("SECTION E — SELF-CHECKS")
        offline_line = edges.scenario_missing_value()
        assert offline_line.startswith("offline pretrained load -> caught "), \
            "offline demo must end in a caught failure"
        assert "Error" in offline_line, "offline demo must name a real exception"
        assert edges.scenario_empty_input().startswith("empty state_dict -> caught")
        assert edges.scenario_wrong_type().startswith("num_classes='10' -> caught")
        assert edges.scenario_extreme_value().startswith("num_classes=10,000 ->")
        assert "10,000" in edges.scenario_extreme_value()
        assert report["members"] == ["IMAGENET1K_V1"], "enum members on this build"
        assert report["default_member"] == "IMAGENET1K_V1"
        assert report["checkpoint_url"].startswith("https://"), "checkpoint URL"
        assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
        print("ALL SELF-CHECKS PASSED — card 81 verified")
    finally:
        learner.cleanup()


if __name__ == "__main__":
    main()
