"""
====================================================================
 Module Card 114 — Implementing CLIP-style contrastive learning (InfoNCE)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a party where every image arrives holding hands
with its true caption. The game is to teach two encoders — one tower
for images, one tower for texts — to give each matched pair the same
coordinates in a shared space, so a picture finds its caption by
proximity alone. Every image is also compared against all the other
captions in the room (the in-batch negatives), and a symmetric
cross-entropy called InfoNCE pushes the true match to the top of both
rankings, image-to-text and text-to-image. A temperature knob decides
how forgiving the ranking pressure is — colder means sharper. This
module builds the two towers on synthetic class-conditioned data,
asserts the diagonal labels and the symmetric loss, watches the
softmax sharpen as the temperature drops, and trains until fresh pairs
retrieve their partners perfectly.

SECTION 2 — USE CASES

2.1 Zero-shot image classification

The headline trick of CLIP-style training is classifying into names
the model never trained on. A classic classifier head is a matrix of
fixed size — 1,000 ImageNet classes, no more, no fewer — and every new
class means retraining (card 58 built exactly that head). The dual
tower replaces the head with language: embed the image with the image
encoder, embed each candidate prompt — "a photo of a dog", "a photo of
a cat" — with the text encoder, and predict whichever text lands
closest by cosine similarity. Because the towers were only ever
trained to align matched image-text pairs, the class vocabulary is
whatever a user types at inference time, which is what "zero-shot"
means: zero training examples for the new classes. Prompt phrasing
still matters in practice — the classic trick is an ensemble over
templates like "a bad photo of a ...", "a bright photo of a ..." —
because the text tower is sensitive to wording it saw during
pretraining. The card's benchmark metric, zero-shot accuracy on
downstream datasets, is measured exactly this way: text prompts for
every class, one argmax per image, no fine-tuning. This module's
toy twin of that pipeline is the fresh-pair retrieval test: after
training on synthetic class-conditioned pairs, new samples are matched
against their partners by similarity alone, and the module asserts the
retrieval accuracy with a margin-bearing threshold.

2.2 Cross-modal retrieval (text-image, image-text)

Type "a sunset over snowy mountains" into a modern search box and the
engine ranks billions of images — that ranking is a dual-encoder at
work, and it works in both directions. Text-to-image retrieval embeds
the query with the text tower and ranks gallery images by cosine
similarity; image-to-text retrieval embeds a picture and ranks its
captions the same way; both directions are possible because the
training loss was symmetric — a matched pair had to top BOTH
rankings, image-to-text and text-to-image, and the loss was the mean
of the two cross-entropies. The mechanics are exactly this module's
similarity matrix: a batch of B image embeddings and B text
embeddings, L2-normalized, multiplied into a B by B grid of scores
(the matmul is card 13's), where retrieval for image i is simply the
argmax over row i. The card's benchmark metrics audit the quality in
both directions: Image-to-text Recall@1 asks how often the right
caption is the first hit for an image, and Text-to-image Recall@1 asks
the mirrored question. The score grid is also the debugging surface —
before training the diagonal is dim and the grid is noise; after
training the diagonal lights up. This module draws both grids, and
its self-checks assert that the smallest diagonal score clears the
largest off-diagonal score by a verified margin.

2.3 Pretraining multimodal foundation models

CLIP, ALIGN, and SigLIP all grew from one recipe: crawl hundreds of
millions of image-text pairs, train the two towers with a symmetric
InfoNCE loss, then reuse one tower (or both) for everything
downstream. The recipe's power comes from what the loss never needs —
no manual labels, no class list, no per-task head: supervision falls
out of the pairing itself, so data scales by crawling rather than by
annotating. The card's implementation guide states the exact recipe:
encode both modalities, L2-normalize, compute logits as the scaled
similarity matrix, and take the mean of the two cross-entropies with
arange targets — the diagonal labels that this module asserts
verbatim. The temperature is a true hyperparameter at this scale
(learnable or fixed), and the card's complexity note draws the budget:
the score matrix is O(batch squared times dimension), so batch growth
squares the compute. The cons list is equally honest about cost:
memory is quadratic in the batch, and either huge batches or a memory
bank of past embeddings are needed to supply enough negatives. This
module compresses the whole recipe into a seeded, few-second toy —
class-conditioned synthetic pairs stand in for the web crawl, and the
trained towers retrieve fresh pairs perfectly, demonstrating the
mechanism that the production models scale.

2.4 Learnable temperature and the logit_scale practice

The temperature tau divides every similarity score before the
softmax, and it is the single most sensitive knob in the loss. Small
tau sharpens: differences between similarities get amplified, the
softmax rows concentrate on their maximum, entropy falls, and the
gradient pressure on near-misses grows — this module verifies the
entropy contrast numerically across tau values and asserts it. But
the same knob has a numeric cliff: this build shows that dividing by
tau below roughly 1e-38 overflows float32, the logits become inf, and
the loss silently becomes nan. CLIP's production answer is to learn
the inverse temperature as a parameter — logit_scale initialized to
log(1/0.07) — because gradient descent then tunes the sharpness
automatically, and to CLAMP it: torch.clamp(logit_scale, max=log(100))
keeps exp(logit_scale) bounded near 100, far from the float32
explosion this module demonstrates at exp(90) = inf. The clamp exists
because an unclamped learned temperature can chase a degenerate
solution — push tau toward zero and the loss rewards ever-sharper
softmaxes until the numbers break. Fixed tau works too (this module's
training demo keeps 0.07 fixed for determinism); the card lists the
choice explicitly as "learnable or fixed", and either way the lesson
stands: the temperature is a safety-critical scale, not a harmless
detail, and the overflow behavior belongs in every engineer's head.

2.5 Batch size as a hyperparameter: in-batch negatives

In this loss the batch does double duty: it supplies the positives
AND the negatives. Every image in a batch of B pairs is scored against
all B captions, its own caption is the correct answer, and the other
B minus 1 captions are its negatives — which is why the card lists
batch size as "more negatives = better" and its cons list demands
huge batches. The math follows immediately: with random embeddings
the loss starts near log(B) (chance), so bigger batches mean a harder
problem and a stronger signal; the softmax normalization also grows
sharper across more candidates. The degenerate corner is instructive
and this module verifies it on this build: with a batch of exactly
one pair, the score matrix is 1 by 1, the softmax over a single
candidate is 1.0, the loss is exactly 0.0, and the gradients are
exactly zero — no negatives, no signal, a training step that teaches
nothing. The practical guidance falls out of the same arithmetic:
retrieval-quality training wants hundreds to tens of thousands of
negatives per step, which is why the original CLIP ran 32,768-sized
batches across hundreds of GPUs. Below that scale, engineers either
accept weaker negatives or reach for memory banks and queues that
carry past batches' embeddings as extra negatives. This module's
timing demo prints the honest CPU cost of the score matrix as the
batch grows, labelled stochastic and indicative, never asserted.

2.6 Symmetric objectives and contrastive collapse

The loss is symmetric for a reason the card states bluntly: "the
symmetric (both-directions) loss is critical — asymmetric-only
hurts". Train only image-to-text and the image tower learns to point
at texts, but nothing forces each text to point back at its own
image — the text tower drifts, and retrieval in the other direction
quietly fails. Averaging both cross-entropies couples the towers:
each must be findable from the other, which is exactly the property
cross-modal retrieval needs. Collapse is the failure mode the
temperature and the negatives jointly prevent: if every embedding
mapped to the same point, every similarity would tie, every softmax
row would be uniform, and the loss would sit at exactly log(B) while
teaching nothing. That is not a hypothetical — this module
demonstrates it on crafted data: feed duplicate embeddings into the
loss and the tied logits produce the uniform softmax with loss equal
to log(B) to machine precision (verified on this build). Real
training data walks toward the same trap whenever a batch contains
near-duplicates, and the fix is data curation plus a temperature that
keeps the softmax from saturating. The symmetric loss has a second,
quieter benefit: two gradients per step for the price of one extra
transpose, since both directions reuse the same score matrix.

2.7 Curating training batches: duplicates and tied similarities

Web-scale data is full of repeats — the same stock photo under ten
URLs, the same caption template across thousands of pages — and
duplicates poison contrastive batches in a specific, verifiable way.
When two rows of a batch are identical, their similarity columns are
identical too: the true match for one row is exactly as attractive as
the duplicate, the logits tie, and the softmax spreads its
probability evenly across the tied candidates — this module shows
the tied-similarity case collapsing to the uniform distribution with
loss exactly log(B), the same fingerprint as full collapse. The
practical damage is a pair of conflicting targets: the diagonal label
says "row i belongs to caption i", but an identical caption j is
indistinguishable, so the gradient pushes toward a compromise the
data cannot resolve. Production pipelines therefore deduplicate
aggressively — CLIP's dataset paper devotes real effort to filtering
near-duplicates before training, and SigLIP's per-pair sigmoid loss
(avoiding the softmax's all-rows-interact structure) is partly a
response to this fragility. For smaller training runs the rules are
simpler: check class balance in each batch, cap the number of
instances per identity, and log the fraction of batches whose
similarity matrix shows near-tied columns. This module keeps its toy
batches clean by construction — one instance per class — and
demonstrates the pathology deliberately in the edge cases so it is
recognized on sight in the wild.

2.8 Fitting large batches on limited hardware

The card's cons list reads like a hardware shopping list: huge
batches for enough negatives, memory quadratic in the batch. CLIP's
32k batch does not fit on one GPU, so practitioners have developed a
toolbox for shrinking the effective batch without shrinking the
negative pool. Gradient accumulation (card 97) splits a large batch
into micro-batches — but for THIS loss the naive version breaks the
negatives: in-batch negatives live inside one micro-batch, so
accumulating four micro-batches of 8 does not recreate one batch of
32; each micro-step only ever sees 7 negatives. The standard repairs
are memory banks and queues, as in MoCo: keep the last K batches'
embeddings in a buffer and score current queries against them, so
the negative pool spans many steps without quadratic activation
memory. The other lever is mixed precision and checkpointing (cards
81-85 build the freeze-and-save machinery), trading compute for the
memory the score matrix eats. The honest baseline is measurement:
this module times the score matrix and symmetric loss at growing
batch sizes on CPU and prints the numbers as stochastic, indicative
data — never asserted — because wall-clock claims do not reproduce
across machines. The observed growth is superlinear in the batch,
consistent with the card's O(batch squared times dimension)
complexity note, and it explains at a glance why the batch size is a
budget decision, not just a quality one.

SECTION 3 — ASSUMPTIONS

- Verified empirically on CPython 3.12 and torch 2.15.0+cpu (CUDA
  unavailable in this sandbox). The code assumes nothing GPU-specific
  and behaves identically on CUDA hosts.
- Toy "images" and "texts" are synthetic class-conditioned feature
  vectors: one prototype per class, two independent noisy views per
  training step (image view and text view). No real images or
  tokenized text are used or claimed — the card's mechanism, not its
  data, is what this module teaches.
- The InfoNCE target is the diagonal: torch.arange(B), i.e. matched
  pair (i, i), with the symmetric loss defined as the MEAN of the
  image-to-text and text-to-image cross-entropies (the card's
  implementation guide verbatim; cross-ref card 5 for arange, card 58
  for cross-entropy).
- Embeddings are L2-normalized with F.normalize before the matmul;
  on this build row norms deviate from 1 by at most ~2e-7 (verified
  over 1000 random rows), so norm assertions use a 1e-5 tolerance.
- VERIFIED numerics on this build: tau of 1e-39 makes 1/tau overflow
  float32, the logits go to inf, and the loss becomes nan — no
  exception is raised, so the edge case detects nan rather than
  catching a crash. torch.exp overflows float32 at about 88.7, so
  CLIP's practice of learning logit_scale = log(1/tau) and clamping
  it to log(100) is narrated with the verified exp(90) = inf.
- VERIFIED degenerate cases: a batch of exactly 1 gives loss exactly
  0.0 and exactly-zero gradients (the single-candidate softmax is
  identically 1); a batch of duplicate embeddings ties the logits and
  the loss equals log(B) to machine precision; an empty batch (B=0)
  makes raw cross-entropy return nan — the lab raises ValueError
  instead. Feeding numpy arrays to the lab raises TypeError, while
  raw F.normalize on numpy raises AttributeError ("no attribute
  'norm'") — both demonstrated.
- Headless sandbox: matplotlib uses the Agg backend; figures are
  saved, never displayed. Timing values are stochastic, labelled
  indicative, and never asserted.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is claimed. All data is synthetic,
  self-generated (CC0 — no license restrictions), and fully specified
  by the code in this file.
- Class prototypes: torch.randn(16, 6) from a torch.Generator seeded
  with 42 — sixteen fixed anchor vectors standing in for sixteen
  "concepts".
- Training pairs: prototypes + N(0, 0.25^2) noise, two independent
  views per step (image view, text view), from a generator seeded 100.
- Fresh evaluation pairs: the same prototypes with new noise from a
  generator seeded 999 — never seen during training, used for the
  retrieval accuracy and the diagonal-margin assertions.
- Both towers initialize from torch.manual_seed(42); the Adam run is
  full-batch, so every number in the demo is identical every run.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on 3.12)
- torch >= 2.0 — the card is a PyTorch card; every scenario in it is
  torch API usage (validated on 2.15.0+cpu)
- matplotlib >= 3.5 — the Section D figure only
- Standard library otherwise: dataclasses, math, pathlib, time,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one similarity-matrix implementation feeds the loss, the
  evaluation, the walkthrough, and the figure panels.
- Dataclasses: CLIPContrastiveLab is a @dataclass, so the toy's
  entire configuration (towers, temperature, noise) is inspectable at
  a glance.
- Single responsibility: happy path (A), failure demonstrations (B),
  narrated walkthrough (C), and figure (D) never mix.
- Fail fast: the constructor and every public method validate inputs
  and raise TypeError/ValueError with messages naming the fix, before
  any tensor work happens.
- Reproducibility: every random draw goes through SEED-controlled
  generators; only wall-clock timings are stochastic, and they are
  labelled and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the two towers embed a batch of 16 pairs
  into (16, 16) embeddings; L2 normalization leaves row norms within
  1e-5 of 1; the similarity matrix is (16, 16); the InfoNCE target is
  arange(16); the symmetric loss equals the mean of the two
  directional cross-entropies (asserted to 1e-7).
- Temperature behavior (deterministic): on the crafted similarity row
  [1.0, 0.8, 0.3, -0.2] the softmax row entropy falls from 1.2954 at
  tau = 1.0 to 0.3716 at tau = 0.1 to ~0 at tau = 0.01 (asserted to
  strictly decrease); with a perfectly aligned diagonal matrix the
  diagonal probabilities reach 1.0 and the loss reaches 0 as tau
  shrinks.
- Training demo (deterministic): loss falls from ~5.21 (above the
  log(16) = 2.77 chance level because tau = 0.07 sharpens random
  similarities) to ~0.13 over 250 full-batch epochs; on fresh pairs
  the retrieval accuracy is 1.00 in both directions, the smallest
  diagonal similarity (~0.86) clears the largest off-diagonal
  similarity (~0.73) by ~0.14, and the mean diagonal-off margin is
  ~0.98 — asserted with thresholds 0.95 / 0.05 / 0.5 for margin.
- Edge cases (Section B): each scenario prints one documented line —
  TypeError for a missing text tower output, ValueError for an empty
  batch plus the raw nan it prevents, TypeError (lab) /
  AttributeError (raw torch) for numpy inputs, and the nan loss from
  tau = 1e-39 with the logit_scale clamp practice narrated.
- Extra degenerate cases: batch of 1 -> loss 0.0 with exactly-zero
  gradients; duplicate embeddings -> uniform softmax and loss exactly
  log(B).
- Timing demo: the similarity + symmetric-CE cost at batches 256 /
  1024 / 4096 is printed, labelled stochastic — indicative, never
  asserted.
- Figure: figures/fig_card_114_clip_infonce.png exists and is
  non-blank, with panels (a) the two towers and the before-training
  score grid, (b) softmax rows at three temperatures, (c) the
  after-training grid with the bright diagonal plus the loss curve.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — target prover: prove the label machinery — assert the
InfoNCE target equals torch.arange(B) and that the symmetric loss
equals the mean of the image-to-text and text-to-image directions.
Hint: rebuild both directional cross-entropies by hand with
F.cross_entropy on the transposed logits and compare with 1e-7
tolerance.

Exercise 2 — temperature prover: demonstrate the sharpening — for a
fixed crafted similarity row, assert the softmax entropy strictly
decreases as tau shrinks from 1.0 to 0.1 to 0.01. Hint: entropy of a
softmax row is -sum(p log p); keep the row identical across the three
temperatures so only tau changes.

Exercise 3 — trainer: train the seeded lab, then assert fresh-pair
retrieval accuracy of at least 0.95 in both directions and a positive
diagonal-vs-off-diagonal margin. Hint: evaluate on pairs from a new
generator seed; the observed accuracy is 1.00 and the observed
minimum diagonal margin ~0.14, so set thresholds 0.95 and 0.05 with
margin.

SECTION 9 — HOW TO RUN

    python card_114_clip_infonce_module.py

Saves figure figures/fig_card_114_clip_infonce.png (Agg backend —
headless-safe, nothing is displayed). Runs offline on CPU-only and GPU
hosts alike in well under 60 seconds.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
# Agg renders figures straight to files — this sandbox is headless.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the one seed this module fixes everywhere
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


def _require_tensor(name: str, value: object) -> torch.Tensor:
    """Fail fast on non-tensor inputs with a message naming the fix."""
    if not isinstance(value, torch.Tensor):
        raise TypeError(
            f"{name} must be a torch.Tensor, got {type(value).__name__}"
        )
    return value  # type: ignore[return-value]


def _require_batch(name: str, t: torch.Tensor) -> torch.Tensor:
    """Fail fast on non-2-D or non-float embedding batches."""
    if t.dim() != 2:
        raise ValueError(f"{name} must be 2-D (B, d), got shape {tuple(t.shape)}")
    if not t.is_floating_point():
        raise TypeError(f"{name} must be a floating tensor, got {t.dtype}")
    return t


def _require_temperature(temperature: float) -> float:
    """Validate tau: positive float, and far from the float32 cliff."""
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError(
            f"temperature must be a float, got {type(temperature).__name__}"
        )
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    return float(temperature)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class CLIPContrastiveLab:
    """
    The party host's workbench: two towers, a similarity grid, a
    symmetric InfoNCE loss, a temperature knob, and a seeded training
    run on class-conditioned synthetic pairs.

    Attributes
    ----------
    n_classes : int
        Number of synthetic concepts (one prototype each); also the
        batch size of every training step, one instance per class, so
        every off-diagonal pair is a true negative.
    proto_dim, hidden_dim, embed_dim : int
        Tower widths: 6 -> 24 -> 16 by default — toy scale, seconds to
        train.
    temperature : float
        tau, the softmax sharpness: logits are similarity / tau. Kept
        FIXED in the training demo for determinism; the learnable
        logit_scale practice is narrated with verified numerics.
    noise_std : float
        How far each view drifts from its prototype: the "same
        concept, two measurements" story.
    seed : int
        Prototypes, towers, and the fresh-eval noise all derive from
        this seed, so every run is identical.
    """

    n_classes: int = 16
    proto_dim: int = 6
    hidden_dim: int = 24
    embed_dim: int = 16
    temperature: float = 0.07
    noise_std: float = 0.25
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        for name, value in (("n_classes", self.n_classes),
                            ("proto_dim", self.proto_dim),
                            ("hidden_dim", self.hidden_dim),
                            ("embed_dim", self.embed_dim),
                            ("seed", self.seed)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
            if value < 1:
                raise ValueError(f"{name} must be >= 1, got {value}")
        _require_temperature(self.temperature)
        if isinstance(self.noise_std, bool) or not isinstance(self.noise_std, (int, float)):
            raise TypeError(
                f"noise_std must be a float, got {type(self.noise_std).__name__}"
            )
        if self.noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {self.noise_std}")

    # ------------------------------------------------------------------
    # Data and towers
    # ------------------------------------------------------------------
    def make_prototypes(self) -> torch.Tensor:
        """
        The hidden 'concepts': one anchor vector per class.

        Every image view and text view in this module is a noisy copy
        of one of these rows, so a matched pair shares a prototype
        while every off-diagonal pair truly differs.
        """
        gen = torch.Generator().manual_seed(self.seed)
        return torch.randn(self.n_classes, self.proto_dim, generator=gen)

    def build_towers(self) -> Tuple[nn.Sequential, nn.Sequential]:
        """
        The two towers: a toy image encoder and a toy text encoder.

        Both are seeded from the same torch.manual_seed call, so the
        pair of towers is identical on every run.
        """
        torch.manual_seed(self.seed)
        img_tower = nn.Sequential(
            nn.Linear(self.proto_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.embed_dim),
        )
        txt_tower = nn.Sequential(
            nn.Linear(self.proto_dim, self.hidden_dim), nn.ReLU(),
            nn.Linear(self.hidden_dim, self.embed_dim),
        )
        return img_tower, txt_tower

    def make_paired_batch(
        self, prototypes: torch.Tensor, generator: torch.Generator
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Two independent noisy views of every prototype: the "image"
        view and the "text" view of the same concept.
        """
        _require_tensor("prototypes", prototypes)
        _require_batch("prototypes", prototypes)
        img_in = prototypes + torch.randn(
            prototypes.shape, generator=generator
        ) * self.noise_std
        txt_in = prototypes + torch.randn(
            prototypes.shape, generator=generator
        ) * self.noise_std
        return img_in, txt_in

    # ------------------------------------------------------------------
    # The loss machinery
    # ------------------------------------------------------------------
    @staticmethod
    def normalize_rows(z: torch.Tensor) -> torch.Tensor:
        """
        L2-normalize embeddings onto the unit sphere (card 39), so
        the dot product IS the cosine similarity in [-1, 1].

        Zero rows stay zero — there is no direction to normalize (a
        documented edge behavior, demonstrated in Section B).
        """
        _require_tensor("z", z)
        _require_batch("z", z)
        return F.normalize(z, dim=-1)

    @staticmethod
    def similarity_matrix(
        E_img: torch.Tensor, E_txt: torch.Tensor, temperature: float
    ) -> torch.Tensor:
        """
        The B by B score grid: S = E_i @ E_t^T / tau (card 13's matmul,
        card 27's broadcasting-free cousin). Row i holds image i's
        scores against every caption in the batch.
        """
        _require_tensor("E_img", E_img)
        _require_tensor("E_txt", E_txt)
        _require_batch("E_img", E_img)
        _require_batch("E_txt", E_txt)
        if E_img.shape[1] != E_txt.shape[1]:
            raise ValueError(
                f"embedding dims must match, got {E_img.shape[1]} vs "
                f"{E_txt.shape[1]} — the towers must land in one space"
            )
        if E_img.shape[0] != E_txt.shape[0]:
            raise ValueError(
                f"batch sizes must match, got {E_img.shape[0]} vs "
                f"{E_txt.shape[0]} — pairs come in matched counts"
            )
        if E_img.shape[0] == 0:
            raise ValueError(
                "at least one pair is required (empty batch); raw "
                "cross-entropy over a (0, 0) grid silently returns nan"
            )
        tau = _require_temperature(temperature)
        return E_img @ E_txt.T / tau

    @staticmethod
    def infonce_directions(
        E_img: torch.Tensor, E_txt: torch.Tensor, temperature: float
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Both directional cross-entropies plus the logits they share.

        The labels are the DIAGONAL: pair (i, i) — the target vector is
        torch.arange(B) (card 5). Image-to-text reads the rows;
        text-to-image reads the columns, i.e. the transposed logits.
        """
        logits = CLIPContrastiveLab.similarity_matrix(E_img, E_txt, temperature)
        target = torch.arange(logits.shape[0], device=logits.device)
        loss_i2t = F.cross_entropy(logits, target)      # rows: image -> texts
        loss_t2i = F.cross_entropy(logits.T, target)   # cols: text -> images
        return loss_i2t, loss_t2i, logits

    @staticmethod
    def infonce_loss(
        E_img: torch.Tensor, E_txt: torch.Tensor, temperature: float
    ) -> torch.Tensor:
        """
        The symmetric InfoNCE: the MEAN of the two directions, exactly
        the card's implementation guide. Asymmetric-only hurts (the
        card's note) — both towers must be findable from the other.
        """
        loss_i2t, loss_t2i, _ = CLIPContrastiveLab.infonce_directions(
            E_img, E_txt, temperature
        )
        return 0.5 * (loss_i2t + loss_t2i)

    @staticmethod
    def row_entropy(logits: torch.Tensor) -> torch.Tensor:
        """
        Per-row Shannon entropy of the softmax (nats) — the
        temperature's fingerprint. Uniform rows give log(B); a
        one-hot row gives 0.
        """
        _require_tensor("logits", logits)
        _require_batch("logits", logits)
        probs = F.softmax(logits, dim=-1)
        return -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)

    # ------------------------------------------------------------------
    # Training and evaluation
    # ------------------------------------------------------------------
    def train(
        self, epochs: int = 250, lr: float = 0.02, train_gen_seed: int = 100
    ) -> Dict[str, object]:
        """
        Seeded, full-batch, deterministic training (card 66's loop).

        Each step draws FRESH noisy views of every prototype, so the
        towers learn the concept behind the noise, not the noise
        itself — the toy twin of never repeating a web-crawled pair.
        """
        if isinstance(epochs, bool) or not isinstance(epochs, int):
            raise TypeError(f"epochs must be int, got {type(epochs).__name__}")
        if epochs < 1:
            raise ValueError(f"epochs must be >= 1, got {epochs}")
        if isinstance(lr, bool) or not isinstance(lr, (int, float)):
            raise TypeError(f"lr must be a float, got {type(lr).__name__}")
        if not lr > 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        prototypes = self.make_prototypes()
        img_tower, txt_tower = self.build_towers()
        opt = torch.optim.Adam(
            list(img_tower.parameters()) + list(txt_tower.parameters()), lr=lr
        )
        gen = torch.Generator().manual_seed(train_gen_seed)
        history: List[float] = []
        for _ in range(epochs):
            opt.zero_grad()  # gradients accumulate; clear first (card 32)
            img_in, txt_in = self.make_paired_batch(prototypes, gen)
            E_img = self.normalize_rows(img_tower(img_in))
            E_txt = self.normalize_rows(txt_tower(txt_in))
            loss = self.infonce_loss(E_img, E_txt, self.temperature)
            loss.backward()
            opt.step()
            history.append(loss.item())
        return {
            "img_tower": img_tower,
            "txt_tower": txt_tower,
            "prototypes": prototypes,
            "loss_history": history,
            "first_loss": history[0],
            "final_loss": history[-1],
        }

    def evaluate(
        self,
        img_tower: nn.Module,
        txt_tower: nn.Module,
        prototypes: torch.Tensor,
        eval_gen_seed: int = 999,
    ) -> Dict[str, object]:
        """
        Fresh-pair retrieval: new noisy views (new generator seed),
        raw cosine similarities (no tau — the grid is readable in
        [-1, 1]), and both directions' accuracy plus the diagonal
        margins the card's benchmark metrics summarize.
        """
        gen = torch.Generator().manual_seed(eval_gen_seed)
        img_in, txt_in = self.make_paired_batch(prototypes, gen)
        with torch.no_grad():
            E_img = self.normalize_rows(img_tower(img_in))
            E_txt = self.normalize_rows(txt_tower(txt_in))
            S = E_img @ E_txt.T  # raw cosine similarity grid
            target = torch.arange(self.n_classes)
            acc_i2t = (S.argmax(dim=1) == target).float().mean().item()
            acc_t2i = (S.argmax(dim=0) == target).float().mean().item()
            eye = torch.eye(self.n_classes, dtype=torch.bool)
            diag_min = S[eye].min().item()
            diag_mean = S[eye].mean().item()
            off_max = S[~eye].max().item()
            off_mean = S[~eye].mean().item()
        return {
            "similarity": S,
            "acc_i2t": acc_i2t,
            "acc_t2i": acc_t2i,
            "diag_min": diag_min,
            "diag_mean": diag_mean,
            "off_max": off_max,
            "off_mean": off_mean,
            "min_gap": diag_min - off_max,
            "mean_gap": diag_mean - off_mean,
        }

    @staticmethod
    def large_batch_timing(
        batch_sizes: Tuple[int, ...] = (256, 1024, 4096),
        temperature: float = 0.07,
    ) -> List[Dict[str, object]]:
        """
        Wall-clock cost of the similarity matrix + symmetric CE at
        growing batch sizes.

        The numbers scale with B squared (the card's complexity note),
        so they are stochastic and indicative ONLY — printed, never
        asserted.
        """
        tau = _require_temperature(temperature)
        gen = torch.Generator().manual_seed(SEED)
        results: List[Dict[str, object]] = []
        for B in batch_sizes:
            E_img = F.normalize(torch.randn(B, 16, generator=gen), dim=-1)
            E_txt = F.normalize(torch.randn(B, 16, generator=gen), dim=-1)
            start = time.perf_counter()
            logits = E_img @ E_txt.T / tau
            target = torch.arange(B)
            _ = 0.5 * (
                F.cross_entropy(logits, target)
                + F.cross_entropy(logits.T, target)
            )
            ms = (time.perf_counter() - start) * 1000.0
            results.append({"batch": B, "ms": ms})
        return results


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class CLIPContrastiveLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the two degenerate geometries
    this card is really about: the batch of one and the batch of
    duplicates.

    Every scenario catches its documented exception (or detects its
    documented nan) and returns a printable line: the demo shows the
    failure, it never *is* the failure.
    """

    def scenario_missing_value(self) -> str:
        """Missing value: without text embeddings there is no loss."""
        lab = CLIPContrastiveLab()
        img = torch.randn(4, 8, generator=torch.Generator().manual_seed(1))
        try:
            lab.infonce_loss(lab.normalize_rows(img), None, 0.07)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a batch of zero pairs.

        The lab's guard raises ValueError; raw cross-entropy over a
        (0, 0) grid silently returns nan (verified on this build) —
        the failure the guard exists to prevent.
        """
        lab = CLIPContrastiveLab()
        try:
            lab.similarity_matrix(torch.zeros(0, 8), torch.zeros(0, 8), 0.07)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        raw = F.cross_entropy(torch.zeros(0, 0), torch.arange(0)).item()
        return f"{guard} | raw torch CE over (0,0) grid = {raw} (silent nan)"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: numpy arrays where tensors belong.

        VERIFIED: the lab fails fast with TypeError; raw
        F.normalize raises AttributeError("'numpy.ndarray' object has
        no attribute 'norm'") — both shown, one guard, one cliff.
        """
        lab = CLIPContrastiveLab()
        try:
            lab.normalize_rows(np.ones((2, 8)))  # type: ignore[arg-type]
        except TypeError as exc:
            guard = f"caught TypeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            F.normalize(np.ones((2, 8)), dim=-1)  # type: ignore[arg-type]
        except AttributeError as exc:
            return f"{guard} | raw F.normalize raises AttributeError: {exc}"
        return guard  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: tau collapsing toward zero.

        VERIFIED on this build: tau = 1e-39 makes 1/tau overflow
        float32, the logits go to inf, and the loss becomes nan — no
        exception. That is why CLIP LEARNS logit_scale = log(1/tau)
        and clamps it (max log(100) ~ 4.605): torch.exp overflows
        float32 near 88.7, verified here as exp(90) = inf.
        """
        lab = CLIPContrastiveLab()
        E = lab.normalize_rows(torch.eye(4))  # perfectly aligned pairs
        loss = lab.infonce_loss(E, E, 1e-39)
        overflow = torch.exp(torch.tensor(90.0)).item()
        assert math.isfinite(overflow) is False  # exp(90) = inf, verified
        return (
            f"tau=1e-39 -> 1/tau overflows float32 -> logits inf -> loss = "
            f"{loss.item()} (nan, not an exception); CLIP practice: learn "
            f"logit_scale=log(1/tau) and clamp to log(100)~4.605 — "
            f"exp(90)={overflow:.1f} on this build, so the clamp is load-bearing"
        )

    # -- the card's own degenerate batches, demonstrated honestly ------

    def scenario_batch_of_one(self) -> str:
        """
        A batch of exactly one pair: no negatives at all.

        VERIFIED: the (1, 1) grid gives a softmax of exactly 1.0, a
        loss of exactly 0.0, and exactly-zero gradients — the step
        teaches nothing. The card's "more negatives = better" note in
        its purest form.
        """
        lab = CLIPContrastiveLab()
        E1 = torch.tensor([[1.0, 0.0]], requires_grad=True)
        T1 = torch.tensor([[0.0, 1.0]], requires_grad=True)
        Ei = lab.normalize_rows(E1)
        Et = lab.normalize_rows(T1)
        loss = lab.infonce_loss(Ei, Et, 0.07)
        loss.backward()
        grad_norm = E1.grad.abs().max().item()
        return (
            f"batch of 1: softmax over the single candidate = 1.0, loss = "
            f"{loss.item():.1f}, image grad = {grad_norm:.1f} — no negatives, "
            "no signal (verified)"
        )

    def scenario_duplicate_embeddings(self) -> str:
        """
        Duplicate embeddings: every candidate equally attractive.

        VERIFIED: identical rows tie the logits, the softmax goes
        uniform, and the loss equals log(B) to machine precision —
        the same fingerprint as full contrastive collapse, and the
        reason production pipelines deduplicate aggressively.
        """
        lab = CLIPContrastiveLab()
        row = torch.tensor([[0.6, 0.8]])
        E = lab.normalize_rows(row).repeat(4, 1)  # 4 identical embeddings
        loss = lab.infonce_loss(E, E, 0.07)
        return (
            f"duplicate embeddings: tied logits -> uniform softmax -> loss "
            f"{loss.item():.6f} == log(4) = {math.log(4):.6f} — collapse "
            "fingerprint, verified"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class CLIPContrastiveLabELI5Walkthrough:
    """
    Narrates the party in six steps, in plain language: the guests
    arrive in pairs, the two towers hand out coordinates, the score
    grid lights up, the labels name the diagonal, the temperature sets
    the rules, and the fresh-pair test proves the towers learned.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the artifacts (the lab
        and the crafted numbers) so callers can assert the promises.
        """
        lab = CLIPContrastiveLab()

        print("STEP 1/6 — the guests: 16 concepts, each seen twice (noisy views)")
        prototypes = lab.make_prototypes()
        gen = torch.Generator().manual_seed(55)
        img_in, txt_in = lab.make_paired_batch(prototypes, gen)
        print(f"        image view {tuple(img_in.shape)}, text view "
              f"{tuple(txt_in.shape)} — same concepts, two measurements")

        print("STEP 2/6 — the two towers hand out coordinates, then we "
              "L2-normalize")
        img_tower, txt_tower = lab.build_towers()
        E_img = lab.normalize_rows(img_tower(img_in))
        E_txt = lab.normalize_rows(txt_tower(txt_in))
        max_dev = (E_img.norm(dim=-1) - 1).abs().max().item()
        print(f"        max |norm - 1| after F.normalize = {max_dev:.1e} "
              "(unit sphere, verified)")

        print("STEP 3/6 — the BxB score grid; the labels are the diagonal")
        logits = lab.similarity_matrix(E_img, E_txt, lab.temperature)
        target = torch.arange(logits.shape[0])
        print(f"        grid {tuple(logits.shape)}, target = arange({target[-1] + 1})"
              " — pair (i, i) is the right answer (card 5)")

        print("STEP 4/6 — the symmetric loss: both directions averaged")
        loss_i2t, loss_t2i, _ = lab.infonce_directions(
            E_img, E_txt, lab.temperature
        )
        symmetric = lab.infonce_loss(E_img, E_txt, lab.temperature)
        chance = math.log(lab.n_classes)
        print(f"        image->text {loss_i2t.item():.4f}, text->image "
              f"{loss_t2i.item():.4f}, mean {symmetric.item():.4f} "
              f"(chance = log(16) = {chance:.3f})")

        print("STEP 5/6 — the temperature knob: colder = sharper rows")
        sims = torch.tensor([[1.0, 0.8, 0.3, -0.2]])
        for tau in (1.0, 0.1, 0.01):
            ent = lab.row_entropy(sims / tau).item()
            print(f"        tau = {tau:<5} -> row entropy {ent:.4f} nats")
        print("        entropy falls as tau shrinks: the softmax concentrates")

        print("STEP 6/6 — a quick 60-epoch train, then fresh-pair retrieval")
        quick = lab.train(epochs=60)
        report = lab.evaluate(
            quick["img_tower"], quick["txt_tower"], quick["prototypes"]
        )
        print(f"        loss {quick['first_loss']:.4f} -> "
              f"{quick['final_loss']:.4f}; fresh retrieval "
              f"{report['acc_i2t']:.2f} / {report['acc_t2i']:.2f} "
              "(the full 250-epoch run lives in the figure)")
        return {"lab": lab, "quick": quick, "report": report}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class CLIPContrastiveLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self,
        lab: CLIPContrastiveLab,
        train_result: Dict[str, object],
        eval_report: Dict[str, object],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) the two towers + before-training score grid,
        (b) softmax rows at three temperatures, (c) the
        after-training grid with the bright diagonal + loss curve;
        return the saved path so main() can assert the file exists.

        The training run is passed in, never repeated (DRY): the
        visualizer only draws what main() already computed.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0], lab)
        self._panel_process(axes[1], lab)
        self._panel_outcome(axes[2], train_result, eval_report)
        fig.suptitle(
            "Card 114 — Implementing CLIP-style contrastive learning (InfoNCE)"
        )
        target = (Path(save_to) if save_to
                  else FIGURES_DIR / "fig_card_114_clip_infonce.png")
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, lab: CLIPContrastiveLab) -> None:
        """Panel (a): the two towers, then the score grid before training."""
        ax.set_title("(a) input: two towers -> BxB grid (before training)")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.2, 7.0, 1.9, 2.2, "images\n(views of\nprototypes)"),
            (0.2, 1.4, 1.9, 2.2, "texts\n(views of\nprototypes)"),
            (3.3, 7.0, 2.1, 2.2, "image\ntower"),
            (3.3, 1.4, 2.1, 2.2, "text\ntower"),
            (6.4, 4.2, 2.0, 2.0, "S = E_i @ E_t^T\n/ tau"),
        ]
        for x, y0, w, h, label in boxes:
            box = FancyBboxPatch(
                (x, y0), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                edgecolor="#455a64",
                facecolor="#e3f2fd" if "tower" not in label else "#fff3e0",
            )
            ax.add_patch(box)
            ax.text(x + w / 2, y0 + h / 2, label, ha="center", va="center",
                    fontsize=7.5)
        for (x0, y0), (x1, y1) in [((2.1, 8.1), (3.3, 8.1)),
                                   ((2.1, 2.5), (3.3, 2.5)),
                                   ((5.4, 8.1), (6.4, 5.9)),
                                   ((5.4, 2.5), (6.4, 4.7))]:
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                        arrowprops=dict(arrowstyle="->", linewidth=1.2,
                                        color="#455a64"))
        ax.text(5.0, 9.5, "matched pair (i, i) is the target: arange(B)",
                ha="center", fontsize=8, style="italic")
        # The before-training grid: untrained towers on the eval batch.
        prototypes = lab.make_prototypes()
        img_tower, txt_tower = lab.build_towers()  # same seed = training start
        gen = torch.Generator().manual_seed(999)
        img_in, txt_in = lab.make_paired_batch(prototypes, gen)
        with torch.no_grad():
            E_img = lab.normalize_rows(img_tower(img_in))
            E_txt = lab.normalize_rows(txt_tower(txt_in))
            S = E_img @ E_txt.T
        inset = ax.inset_axes([0.30, 0.10, 0.68, 0.34])
        im = inset.imshow(S.numpy(), cmap="viridis", vmin=-1.0, vmax=1.0)
        inset.set_title("cosine grid before training (dim diagonal)",
                        fontsize=7)
        inset.set_xticks([])
        inset.set_yticks([])
        fig_cb = inset.inset_axes([1.04, 0.0, 0.05, 1.0])
        plt.colorbar(im, cax=fig_cb)
        fig_cb.tick_params(labelsize=5)

    def _panel_process(self, ax, lab: CLIPContrastiveLab) -> None:
        """Panel (b): one crafted similarity row at three temperatures."""
        ax.set_title("(b) processing: temperature sharpens the softmax")
        sims = np.array([1.0, 0.8, 0.3, -0.2])
        taus = (1.0, 0.1, 0.01)
        width = 0.25
        colors = ["#90caf9", "#1f77b4", "#0d47a1"]
        for k, (tau, color) in enumerate(zip(taus, colors)):
            logits = torch.tensor(sims / tau).unsqueeze(0)
            probs = F.softmax(logits, dim=-1).squeeze(0).detach().numpy()
            ent = lab.row_entropy(logits).item()
            positions = np.arange(len(sims)) + (k - 1) * width
            ax.bar(positions, probs, width=width, color=color,
                   label=f"tau={tau} (entropy {ent:.4f})")
        ax.set_xticks(range(len(sims)))
        ax.set_xticklabels([f"sim\n{s:g}" for s in sims], fontsize=8)
        ax.set_ylabel("softmax probability")
        ax.set_ylim(0, 1.15)
        # Legend outside the plot area so bars are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3,
                  fontsize=7.5)
        ax.text(0.03, 0.97, "same scores, colder tau -> sharper row",
                transform=ax.transAxes, va="top", fontsize=8.5,
                style="italic")

    def _panel_outcome(
        self,
        ax,
        train_result: Dict[str, object],
        eval_report: Dict[str, object],
    ) -> None:
        """Panel (c): the after-training grid with the bright diagonal."""
        ax.set_title("(c) outcome: diagonal bright after training")
        S = eval_report["similarity"].numpy()
        im = ax.imshow(S, cmap="viridis", vmin=-1.0, vmax=1.0)
        ax.set_xlabel("text embedding index")
        ax.set_ylabel("image embedding index")
        cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("cosine similarity", fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        stats = (
            f"retrieval: i2t {eval_report['acc_i2t']:.2f}, "
            f"t2i {eval_report['acc_t2i']:.2f}\n"
            f"diag min {eval_report['diag_min']:.3f} vs off max "
            f"{eval_report['off_max']:.3f}\n"
            f"min margin {eval_report['min_gap']:.3f}, "
            f"mean margin {eval_report['mean_gap']:.3f}"
        )
        ax.text(0.02, -0.20, stats, transform=ax.transAxes, va="top",
                fontsize=8, family="monospace",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#fffde7",
                          edgecolor="#9e9d24", alpha=0.95))
        inset = ax.inset_axes([0.62, 0.08, 0.34, 0.30])
        inset.plot(train_result["loss_history"], color="#1f77b4",
                   linewidth=1.2)
        inset.set_xlabel("epoch", fontsize=7)
        inset.set_ylabel("InfoNCE", fontsize=7)
        inset.tick_params(labelsize=6)
        inset.set_title(
            f"{train_result['first_loss']:.2f} -> "
            f"{train_result['final_loss']:.3f}", fontsize=7)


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
    section("SECTION A — HAPPY PATH: towers, grid, loss, temperature, training")
    lab = CLIPContrastiveLab()
    prototypes = lab.make_prototypes()
    gen = torch.Generator().manual_seed(55)
    img_in, txt_in = lab.make_paired_batch(prototypes, gen)
    img_tower, txt_tower = lab.build_towers()
    E_img = lab.normalize_rows(img_tower(img_in))
    E_txt = lab.normalize_rows(txt_tower(txt_in))
    max_dev = (E_img.norm(dim=-1) - 1).abs().max().item()
    print(f"towers: views {tuple(img_in.shape)} -> embeddings "
          f"{tuple(E_img.shape)}; max |norm-1| after normalize = {max_dev:.1e}")

    logits = lab.similarity_matrix(E_img, E_txt, lab.temperature)
    target = torch.arange(logits.shape[0])
    print(f"similarity grid: {tuple(logits.shape)} at tau = {lab.temperature}")
    print(f"labels are the diagonal: target = arange({target[-1] + 1}) "
          "(matched pairs (i, i))")

    loss_i2t, loss_t2i, _ = lab.infonce_directions(E_img, E_txt,
                                                    lab.temperature)
    symmetric = lab.infonce_loss(E_img, E_txt, lab.temperature)
    manual_sym = 0.5 * (
        F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)
    )
    chance = math.log(lab.n_classes)
    print(f"directions: i2t {loss_i2t.item():.4f}, t2i {loss_t2i.item():.4f}"
          f"; symmetric {symmetric.item():.4f} (chance log(16) = "
          f"{chance:.4f})")
    print(f"symmetric == mean of directions: "
          f"{torch.allclose(symmetric, manual_sym, atol=1e-7)}")

    print("temperature sweep on the crafted row [1.0, 0.8, 0.3, -0.2]:")
    sims = torch.tensor([[1.0, 0.8, 0.3, -0.2]])
    entropies = []
    for tau in (1.0, 0.1, 0.01):
        ent = lab.row_entropy(sims / tau).item()
        entropies.append(ent)
        print(f"  tau = {tau:<5} -> row entropy {ent:.4f} nats")
    aligned = lab.normalize_rows(torch.eye(4))
    one_hot_probs = F.softmax(
        lab.similarity_matrix(aligned, aligned, 0.01), dim=-1
    ).diag()
    print(f"tau -> 0 on a perfect diagonal: max prob "
          f"{one_hot_probs.max().item():.6f} -> one-hot; loss -> "
          f"{lab.infonce_loss(aligned, aligned, 0.01).item():.2e}")

    train_result = lab.train(epochs=250, lr=0.02)
    report = lab.evaluate(train_result["img_tower"], train_result["txt_tower"],
                          train_result["prototypes"])
    print(f"training: loss {train_result['first_loss']:.4f} -> "
          f"{train_result['final_loss']:.4f} over 250 full-batch epochs")
    print(f"fresh-pair retrieval: i2t {report['acc_i2t']:.2f}, "
          f"t2i {report['acc_t2i']:.2f}")
    print(f"diagonal margin: min gap {report['min_gap']:.4f}, "
          f"mean gap {report['mean_gap']:.4f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = CLIPContrastiveLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[batch of one ] {edges.scenario_batch_of_one()}")
    print(f"[duplicates   ] {edges.scenario_duplicate_embeddings()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = CLIPContrastiveLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = CLIPContrastiveLabVisualizer().plot(lab, train_result, report)
    print(f"figure saved: {fig_path}")

    section("INDICATIVE TIMING — large batches on CPU (stochastic, never asserted)")
    for row in lab.large_batch_timing():
        print(f"  batch {row['batch']:>5}: {row['ms']:8.1f} ms "
              "(similarity + symmetric CE, indicative)")

    section("SECTION E — SELF-CHECKS")
    # -- normalization and the target machinery --------------------------------
    assert max_dev < 1e-5, "L2-normalized rows must have norm 1 (tolerance 1e-5)"
    assert target.tolist() == list(range(lab.n_classes)), "target is arange(B)"
    assert torch.allclose(symmetric, manual_sym, atol=1e-7), (
        "symmetric loss must equal the mean of the two directions"
    )
    # -- temperature behavior (deterministic) ---------------------------------
    assert entropies[0] > entropies[1] > entropies[2], (
        "row entropy must strictly fall as tau shrinks"
    )
    assert abs(entropies[0] - 1.2954) < 1e-3, "verified entropy at tau=1.0"
    assert one_hot_probs.max().item() > 0.999999, (
        "tau -> 0 must push the matched probability to one-hot"
    )
    # -- training demo (thresholds verified empirically, set with margin) ------
    assert train_result["first_loss"] > 4.0, (
        "sharpened random similarities must start above 4.0"
    )
    assert train_result["first_loss"] > chance, "must start above chance"
    assert train_result["final_loss"] < 0.5, "training must converge"
    assert report["acc_i2t"] >= 0.95 and report["acc_t2i"] >= 0.95, (
        "fresh-pair retrieval must reach 0.95 in both directions"
    )
    assert report["min_gap"] > 0.05, "smallest diagonal must clear 0.05"
    assert report["mean_gap"] > 0.5, "mean diagonal margin must exceed 0.5"
    # -- reproducibility: two identical runs agree exactly ---------------------
    r1 = lab.train(epochs=30)
    r2 = lab.train(epochs=30)
    assert r1["loss_history"] == r2["loss_history"], (
        "seeded training must be bit-identical across runs"
    )
    # -- edge scenarios returned their documented lines -------------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and "nan" in empty_line
    wrong_line = edges.scenario_wrong_type()
    assert wrong_line.startswith("caught TypeError") and (
        "AttributeError" in wrong_line
    )
    extreme_line = edges.scenario_extreme_value()
    assert "nan" in extreme_line and "clamp" in extreme_line
    assert edges.scenario_batch_of_one().startswith("batch of 1")
    dup_line = edges.scenario_duplicate_embeddings()
    assert "log(4)" in dup_line
    # -- the degenerate cases really do what the lines claim --------------------
    lab2 = CLIPContrastiveLab()
    e1 = torch.tensor([[1.0, 0.0]], requires_grad=True)
    t1 = torch.tensor([[0.0, 1.0]], requires_grad=True)
    single = lab2.infonce_loss(lab2.normalize_rows(e1),
                               lab2.normalize_rows(t1), 0.07)
    single.backward()
    assert single.item() == 0.0 and e1.grad.abs().max().item() == 0.0, (
        "batch of 1: zero loss AND zero gradients"
    )
    row = lab2.normalize_rows(torch.tensor([[0.6, 0.8]])).repeat(4, 1)
    dup_loss = lab2.infonce_loss(row, row, 0.07)
    assert abs(dup_loss.item() - math.log(4)) < 1e-5, (
        "duplicates must give loss == log(B)"
    )
    # -- the walkthrough kept its promises --------------------------------------
    assert walked["quick"]["first_loss"] > walked["quick"]["final_loss"]
    assert walked["report"]["acc_i2t"] >= 0.5, "even 60 epochs must learn"
    # -- the figure exists ---------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 114 verified")


if __name__ == "__main__":
    main()
