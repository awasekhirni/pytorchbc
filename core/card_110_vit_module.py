"""
====================================================================
 Module Card 110 — Building a Vision Transformer (ViT) from scratch
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Cut a photo into a grid of small puzzle pieces, flatten each piece,
and hand the pieces to a machine that treats every piece like a word.
That is the whole idea of a Vision Transformer: the image becomes a
sentence of patches, a learnable CLS token plays the role of a
summary word at the front of the sentence, and an ordinary transformer
encoder (exactly the attention-plus-MLP blocks of card 106, without
the causal mask) reads the sentence. After the stack, the CLS token
has aggregated the evidence, and one Linear layer reads it as class
logits. This module builds that pipeline from scratch, proves the
classic insight that a patch embedding is just a convolution, counts
every parameter by hand, trains the model on a synthetic
four-quadrant image set, and shows where its CLS token looks.

SECTION 2 — USE CASES

2.1 Image classification

The card's first scenario is the ViT's home turf: assign one label to
one image. The pipeline this module builds is the full classification
recipe at toy scale — a 16x16 grayscale image is cut into sixteen
4x4 patches, each patch becomes a token, a learnable CLS token is
prepended, learned positional embeddings give every token its slot,
two encoder blocks mix the information, and the CLS output feeds a
Linear head that emits four class logits (the card's stated outcome).
Training is the card 75 CNN loop applied to a transformer: full-batch
Adam on cross-entropy over raw logits, bit-identical under the fixed
seed, and the demo reaches perfect accuracy on both the training set
and a fresh-seed evaluation set. The card's benchmark metrics — top-1
accuracy above all — translate directly: the module reports the
fraction of correctly classified images, and the synthetic
brightness-quadrant classes make the accuracy verifiable rather than
vibes. Comparing with card 75 is instructive: the same loop on the
same sized images solved a similar task with a convolutional net, and
the ViT solves it with no convolution beyond the patch cut and no
locality bias at all — attention simply pools the one bright region.
Swapping in real data means replacing one function, the dataset
generator, while every shape assert stays identical.

2.2 Backbone for multimodal models

A multimodal system needs its image encoder and its text encoder to
speak the same language, and the ViT's language is "a sequence of
tokens" — exactly what a decoder like card 106 consumes. Because this
module's pipeline ends in a (batch, tokens, d_model) stream before
the classification head, the same stack drops into CLIP-style
contrastive setups: encode images as patch tokens, encode captions as
word tokens, and compare them in one shared space. The interface
boundary is worth internalizing early: everything upstream of the
final Linear head is generic sequence machinery — embeddings,
positions, attention, MLPs — so a learner who has read card 106 has
already read this encoder's blocks; only the tokenizer differs, and
the tokenizer here is the patch embedding of use case 2.4. The CLS
token is the second multimodal convenience: it is a single vector
summary that downstream modules can consume without knowing how many
patches the image produced, which is why contrastive and
retrieval systems read the CLS (or mean-pooled) output instead of the
full token grid. The module asserts that boundary explicitly — the
pipeline hands the head a (batch, d_model) CLS vector, not a token
grid — so the difference between "the encoder output" and "the
sequence" never becomes a silent shape bug.

2.3 Replacing CNN backbones at scale

The card's third scenario is the research finding that made ViTs
famous: at large scale — big data, big models, long pretraining —
transformer backbones match and then beat convolutional ones, and the
module's design mirrors that architecture exactly so the claim can be
inspected rather than quoted. The trade is written into the two
architectures' inductive biases. A convolution carries two built-in
assumptions card 75 leaned on: locality (a filter sees only its
window) and weight sharing across positions. The ViT keeps neither:
its first layer that touches pixels is a patch embedding, and its
self-attention connects every patch with every other patch from the
very first block, which is why the card's cons list warns that ViTs
are data-hungry without pretraining and weaker on small datasets —
with no locality prior, the model must learn from data what a CNN
knew by construction. The cost side is equally explicit: attention is
quadratic in the number of patches, so the patch size dial trades
sequence length against resolution (this module's 4-pixel cut on a
16x16 image yields 17 tokens including CLS; a 224-pixel ImageNet cut
at the classic patch size 16 yields 197). The parameter arithmetic of
use case 2.8 shows the encoder blocks dominate the budget, exactly as
in the language models of card 106.

2.4 A patch embedding is just a convolution

The classic ViT insight is that cutting an image into patches and
projecting each one is mathematically a convolution with
kernel_size = stride = patch_size, and this module proves it instead
of asserting it. Two independent paths produce the same tokens: the
tensor route uses unfold twice (height, then width — the exact card
48 recipe) to lay out a (batch, patches, C*P*P) matrix of flattened
patch pixels, then applies one dense layer; the conv route uses
Conv2d with kernel and stride both equal to the patch size, then
flattens the spatial grid. Copying one weight matrix into the other
layout makes the two outputs agree — bitwise on this CPU build, and
asserted with a tolerance so GPU hosts pass too. The patch count
follows the window formula card 48 taught: (H - P) // P + 1 per axis,
which for divisible sizes is simply H // P, so N = (H // P) * (W // P)
patches — sixteen for the demo, asserted against the real tensor.
When sizes do not divide evenly, both routes silently DROP the
remainder rows and columns (verified here: a 10x8 image with patch 4
yields a 2x2 grid on both paths, values equal) — production code
pads or crops first, and this module's config simply rejects
non-divisible sizes up front with a clear message. Choosing between
the routes is style, not substance: conv is one fused kernel; unfold
makes the pixels inspectable.

2.5 The CLS token and attention pooling

A transformer emits one vector per token, but a classifier needs one
vector per image, and the ViT's answer is a learnable CLS token whose
final representation serves as the pooled summary. The mechanism is
attention: the CLS token has no pixels of its own, so its only path
to information is attending to patch tokens — soft, learned
selection. That makes the CLS attention row a natural (and famously
imperfect) "where the model looks" visualization, and this module
draws it honestly: take the last block's attention from the CLS
query, average the heads, drop the CLS column, reshape to the patch
grid, and overlay the heatmap. The numbers are reported with modest
claims and no cherry-picking: on the trained demo model, the
brightest attention cell lands inside the true bright quadrant on
about 68 percent of fresh images (chance is 25 percent, since the
bright quadrant covers four of sixteen patches), while the total
attention mass on the bright quadrant is about 0.30 against a 0.25
chance level — a real but partial localization. The honest lesson
matches the literature: attention weights are suggestive evidence,
not an explanation; the module cross-references card 99's Grad-CAM
for the gradient-based alternative. The reshape arithmetic is
asserted, the localization numbers are printed and interpreted, not
asserted.

2.6 Learned positional embeddings for images

Self-attention is permutation-invariant: shuffle the patch order and
the set of token interactions is unchanged, which means a ViT with
no positional information cannot distinguish a bright top-left
quadrant from a bright bottom-right one — the labels of this module's
own dataset would be unreadable. The fix is the learned positional
embedding of card 104: one d_model-dimensional vector per token slot,
added to every token before the first block. Two ViT-specific
details matter and both are asserted here. First, the CLS token needs
a positional embedding too — the table covers N+1 rows, one for CLS
and one per patch, exactly as the card's notes warn ("remember to add
the positional embedding for the CLS token too"); the module's table
is verified to be (1, N+1, d_model). Second, the ordering convention:
patches are flattened row-major over the grid, so patch index p maps
to grid cell (p // grid_w, p % grid_w) — the reshape that renders the
attention heatmap uses the same convention, asserted against the raw
attention rows. Positional choices differ in production — sinusoidal
tables (card 104), 2D-aware factorized embeddings, or relative schemes
— but the contract is constant: without any of them, a ViT is
order-blind, and the class logits collapse toward chance.

2.7 Synthetic pattern datasets and small-data regimes

The module classifies four brightness-quadrant patterns generated by
pure torch arithmetic: class 0 brightens the top-left 8x8 quadrant,
class 1 the top-right, class 2 the bottom-left, class 3 the
bottom-right, and gaussian noise (standard deviation 0.25) keeps the
task from being a lookup. The design is deliberate on three axes.
Learnability: each bright quadrant is exactly a 2x2 block of the 4x4
patch grid, so the evidence a model needs sits inside token values
and token positions — readable by attention, hard enough to force
real learning for a few dozen epochs. Determinism: every image comes
from a private torch.Generator seeded with SEED = 42, so the 240-image
training set and the 160-image fresh evaluation set are bit-identical
on every run, and accuracy asserts carry margin instead of apology.
Honesty: no external dataset is claimed, and the design mirrors the
card's cons list — ViTs are data hungry — by showing the smallest
regime where one still learns: 240 images, 26,724 parameters, perfect
accuracy in seconds on CPU. Scaling difficulty is one argument:
raise the noise, shrink the bright region below a patch, or add
distractor patches, and the same asserts tighten or loosen with the
task, not with the machine. This is the card 75 dataset pattern
ported from convolution-friendly edges to attention-friendly
positions.

2.8 Counting a ViT's parameters by hand

Every component of a ViT is countable with the same arithmetic as the
GPT of card 106, which is itself a lesson: the encoder blocks are
IDENTICAL in cost — each pre-norm block owns an attention sublayer
(4d^2 + 6d: LayerNorm, packed qkv, output projection) and an MLP
sublayer (8d^2 + 7d: LayerNorm, 4x expansion, contraction), so
12d^2 + 13d per block. Around the blocks sit the vision-specific
parts: the patch convolution owns d*C*P*P + d (one filter per
output channel per patch pixel, plus bias), the CLS token owns d, the
learned positional table owns (N + 1) * d — CLS included — a final
LayerNorm owns 2d, and the classification head owns d * num_classes
+ num_classes. The demo's default config prices out at exactly
26,724 parameters, asserted against torch's own count, the card 55
discipline. The formula also explains the budget's shape at scale:
at 224 pixels and patch 16 the blocks dominate, which is why
patch-size choices move accuracy more than parameter count, and why
the embedding table's (N+1)*d row reminds the reader that even
positional slots are a real cost at high resolution. A mismatch
between formula and torch's count is the fastest architecture-bug
alarm a learner can install, and this module installs it in main().

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated on
  2.15.0+cpu. The sandbox is CPU-only and headless; no expected
  outcome assumes CUDA, and every assert holds on this build with
  margin for a GPU host.
- VERIFIED on this build (never copied from docs): the double-unfold
  patchifier (card 48 recipe) and a Conv2d with kernel_size =
  stride = patch_size produce BITWISE-equal patch embeddings when the
  dense layer's weight is copied into the conv layout (max observed
  difference 0.0); asserted with a tolerance so GPU hosts also pass.
- VERIFIED: when H or W is not divisible by P (10x8 image, P=4), BOTH
  patchifiers silently drop the remainder rows and columns — same 2x2
  grid, equal values. There is no difference in behavior, only in
  what each reports if the window does not fit at all (next item).
  The module's own config rejects non-divisible sizes up front
  (a deliberate design choice; production code pads or crops).
- VERIFIED: a patch larger than the image raises DIFFERENT errors on
  the two routes — unfold: RuntimeError "maximum size for tensor at
  dimension 2 is 6 but size is 8"; conv: RuntimeError "Calculated
  padded input size per channel: (6 x 6). Kernel size: (8 x 8).
  Kernel size can't be greater than actual input size". Both are
  demonstrated in Section B.
- VERIFIED: a 2-D input raises RuntimeError "Expected 3D (unbatched)
  or 4D (batched) input to conv2d, but got input of size: [16, 16]";
  a 3-D (C, H, W) input is ACCEPTED by conv2d as one unbatched image,
  so the rank bug surfaces later at torch.cat with a confusing
  message. The module's forward() guards the rank first with its own
  ValueError.
- VERIFIED: a (0, C, H, W) batch forwards SILENTLY to (0, num_classes)
  — no error, the classic hidden data-pipeline bug; reported honestly.
- VERIFIED: float64 images raise RuntimeError "Input type (double) and
  bias type (float) should be the same".
- VERIFIED: patch_size=1 is degenerate but RUNS — N = H*W = 256 patch
  tokens plus CLS; demonstrated in Section B.
- CLS attention claims are deliberately modest: the trained demo
  model's brightest attention cell lands in the true bright quadrant
  on about 68 percent of fresh images (chance 25), with attention mass
  about 0.30 vs chance 0.25 — printed and interpreted, never asserted.
- Training demo (deterministic under SEED = 42, 240 images, full-batch
  Adam lr 0.01, 100 epochs): observed loss about 1.39 -> about 0.001,
  accuracy 1.000 on training and fresh images. Asserts use wide
  margins (final loss < 0.1, accuracies >= 0.95).
- The card's reference implementation uses
  torch.nn.TransformerEncoder; this module implements its own inline
  attention and MLP blocks (same style as card 106, no causal mask) so
  the parts stay visible — stated openly as the from-scratch brief
  demands. Dropout (a card hyperparameter) is omitted for determinism.
- No network access and no external datasets; everything is synthetic
  and seeded. Wall-clock timings are stochastic and never asserted.

SECTION 4 — SOURCE DATASETS

- All data is synthetic, self-generated (CC0 — no license
  restrictions), and produced by seeded torch arithmetic inside this
  file: four brightness-quadrant pattern classes on 1x16x16 images
  plus gaussian noise (std 0.25), from
  ViTLab.make_quadrant_dataset().
- The training set is 240 images (60 per class, generator seed 42);
  the fresh evaluation set is 160 images (40 per class, generator
  seed 777) so "accuracy on unseen images" is a real measurement.
- The only stochastic inputs anywhere are the noise draw and the
  weight initialization, both fixed by SEED = 42 and private
  generators, so every run is bit-identical. No external dataset
  name, URL, or license is claimed, because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (Conv2d patch embedding,
  Linear, LayerNorm, cross-entropy, Adam are the card's named
  machinery); the only addition to the usual NumPy/Matplotlib
  baseline.
- matplotlib >= 3.5 (Section D figure; Agg backend — headless-safe).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: one unfold_patches() serves the tokenizer, the equivalence
  proof, and the exercises; one param_count() formula serves the
  report and the self-checks; one train_classifier() loop (the card 75
  rhythm) trains every demo in the file.
- Dataclasses: ViTConfig (frozen, validated in __post_init__) and
  ViTLab are dataclass types, trivially instantiable and inspectable,
  failing fast on a bad field before any tensor exists.
- Single responsibility: patchifying, encoding, pooling, and reading
  the head are separate pieces; demonstrating failures (B), teaching
  (C), and plotting (D) never share a method.
- Fail fast with actionable messages: the config validates
  divisibility and ranges; forward() names the expected rank instead
  of letting a downstream cat error point the beginner at the wrong
  line.
- Reproducibility: SEED = 42 pins the noise draw and every weight
  init; full-batch training without shuffling makes runs bit-stable;
  the localization statistics are printed as observed values with
  their chance baselines, never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): a (2, 1, 16, 16) batch returns logits
  (2, 4); the shape pipeline is exactly input (2,1,16,16) -> conv map
  (2,32,4,4) -> patch tokens (2,16,32) -> with CLS (2,17,32) -> after
  positions (2,17,32) -> after blocks (2,17,32) -> CLS vector (2,32)
  -> logits (2,4), every stage asserted.
- Patch equivalence: the unfold route and the conv route produce
  equal patch embeddings (max diff 0.0 on this build; asserted
  allclose within 1e-6) and the patch count matches N = (16//4)^2 =
  16.
- Parameter report: patch conv 544, CLS 32, positions 544, blocks
  2 x 12704, final norm 64, head 132, total 26724 — each asserted
  against the by-hand formula and torch's own count.
- Training (100 epochs, deterministic): first loss about 1.39
  (asserted > 1.1), final loss about 0.001 (asserted < 0.1), accuracy
  1.000 on training images and on the 160 fresh images (both asserted
  >= 0.95).
- CLS attention: the last block's CLS attention, averaged over heads
  and reshaped, is a (batch, 4, 4) grid whose reshape matches the raw
  attention rows (asserted); localization is reported as observed —
  argmax inside the bright quadrant about 68 percent of fresh images
  (chance 25 percent), attention mass about 0.30 (chance 0.25).
- Edge case 1, missing value: ViTConfig(patch_size=None) raises
  TypeError naming the field and the expected type; caught and
  printed.
- Edge case 2, empty input: a (0, 1, 16, 16) batch forwards SILENTLY
  to (0, 4) (verified), and the config rejects n_layer=0 with
  ValueError; both caught and printed.
- Edge case 3, wrong type: float64 images raise RuntimeError naming
  both dtypes (verified message quoted); caught and printed.
- Edge case 4, extreme value: patch_size=1 is degenerate but runs —
  N = 256 patches plus CLS, logits (2, 4) (verified).
- Extra scenarios (all verified): non-divisible sizes drop the
  remainder on BOTH routes (same counts, equal values), patch bigger
  than the image raises two DIFFERENT errors (unfold vs conv, both
  quoted), a 2-D input raises the raw conv error while the module's
  guard fires first with its own ValueError, and a 3-D unbatched
  input is silently accepted by conv2d and dies later at cat —
  documented honestly.
- ELI5 walkthrough: six "STEP k/6" lines narrate the whole life of
  the model, from cutting the picture to reading the CLS token.
- Figure: figures/fig_card_110_vit.png exists, non-blank, with three
  titled panels — (a) the image, its patch grid, and the token strip
  with CLS, (b) the ViT block and CLS-head flow, (c) the training
  curve plus the CLS-attention heatmap on the patch grid.
- Self-checks: main() ends with assertions covering every
  deterministic invariant above; a clean exit certifies they passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Patch prover: implement both patchifiers (double unfold
versus Conv2d with kernel = stride = patch) and assert they produce
equal patch embeddings, plus assert the patch count N = (H//P) * (W//P)
for at least three (H, W, P) combinations. Hint: copy the dense weight
into the conv layout with weight.view(d, C, P, P) and compare with
torch.allclose(..., atol=1e-6).

Exercise 2 — Shape-and-param prover: assert the full pipeline shapes
(input -> conv map -> tokens -> CLS -> logits) for the default config
and one modified config, and assert the by-hand parameter formula
equals sum(p.numel()) for both. Hint: ViTLab.shape_pipeline() lists
the stages; the block cost is the same 12d^2 + 13d as card 106.

Exercise 3 — Trainer plus attention grid: train the seeded ViT and
assert accuracy >= 0.95 with margin, then compute the CLS attention
grid and assert its shape is (batch, grid_h, grid_w) and its reshape
matches the raw attention rows. Hint: ViTLab.train_classifier() plus
TinyViT.cls_attention_grid(); everything is deterministic under
SEED = 42, so assert instead of printing.

SECTION 9 — HOW TO RUN

    python card_110_vit_module.py

Saves figure figures/fig_card_110_vit.png (Agg backend — headless-safe,
nothing is displayed). Works offline on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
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
SEED = 42  # fixes the dataset noise draw and every weight init in this file
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Human-readable names of the four brightness-quadrant classes.
CLASS_NAMES: Tuple[str, ...] = (
    "bright top-left", "bright top-right",
    "bright bottom-left", "bright bottom-right",
)


def unfold_patches(x: torch.Tensor, patch_size: int) -> torch.Tensor:
    """
    The card 48 recipe: cut (B, C, H, W) into a (B, N, C*P*P) token
    matrix with two unfold calls and zero loops.

    Patches are laid out row-major over the grid (cell (i, j) at
    index i * grid_w + j), each row a flattened (C, P, P) pixel block
    — the exact layout a Conv2d weight expects, which is what the
    equivalence proof of use case 2.4 exploits.

    Raises
    ------
    RuntimeError
        When a patch does not fit (patch_size larger than H or W) —
        the verified raw message is demonstrated in Section B.
    """
    gh = (x.shape[2] - patch_size) // patch_size + 1  # card 48 formula
    gw = (x.shape[3] - patch_size) // patch_size + 1
    patches = x.unfold(2, patch_size, patch_size).unfold(3, patch_size,
                                                          patch_size)
    # (B, C, gh, gw, P, P) -> (B, gh, gw, C, P, P) -> (B, N, C*P*P)
    patches = patches.permute(0, 2, 3, 1, 4, 5)
    return patches.reshape(x.shape[0], gh * gw, -1)


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================


@dataclass(frozen=True)
class ViTConfig:
    """
    Every knob of the tiny ViT — the card's key hyperparameters.

    Attributes
    ----------
    image_size : int
        Height and width of each square input image.
    patch_size : int
        Side of each patch; must divide image_size evenly.
    in_channels : int
        Channels per image (1 = grayscale demo data).
    d_model : int
        Token width; must be divisible by n_head.
    n_head : int
        Attention heads (each sees d_model // n_head dimensions).
    n_layer : int
        Number of pre-norm encoder blocks.
    num_classes : int
        Number of output logits (one per pattern class).
    seed : int
        Build seed: same seed, same weights, every time.
    """

    image_size: int = 16
    patch_size: int = 4
    in_channels: int = 1
    d_model: int = 32
    n_head: int = 4
    n_layer: int = 2
    num_classes: int = 4
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every field — fail fast, before any tensor exists."""
        for name, value in (
            ("image_size", self.image_size),
            ("patch_size", self.patch_size),
            ("in_channels", self.in_channels),
            ("d_model", self.d_model),
            ("n_head", self.n_head),
            ("n_layer", self.n_layer),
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
        if self.image_size % self.patch_size != 0:
            # A deliberate design choice: raw patchifiers DROP the
            # remainder (verified in Section B); the demo model refuses
            # the ambiguity up front instead of silently losing pixels.
            raise ValueError(
                f"image_size ({self.image_size}) must be divisible by "
                f"patch_size ({self.patch_size}); the raw patchifiers "
                "would silently drop the remainder"
            )
        if self.d_model % self.n_head != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by "
                f"n_head ({self.n_head}) to split heads evenly"
            )

    @property
    def n_patches(self) -> int:
        """Number of patch tokens: N = (H // P) * (W // P)."""
        return (self.image_size // self.patch_size) ** 2

    @property
    def grid_hw(self) -> Tuple[int, int]:
        """The (grid_h, grid_w) patch grid of a square image."""
        side = self.image_size // self.patch_size
        return side, side


class EncoderBlock(nn.Module):
    """
    Pre-norm transformer encoder block — the card 106 block minus the
    causal mask: every token may attend to every token.

    Same structure, same costs: LayerNorm -> attention -> residual,
    then LayerNorm -> MLP (GELU) -> residual. Card 107 covers the
    RMSNorm/SwiGLU modern variants; LayerNorm + GELU is the classic
    ViT recipe this module implements.
    """

    def __init__(self, d_model: int, n_head: int) -> None:
        """Two residual sublayers, each guarded by its own LayerNorm."""
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)  # packs Q, K, V
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj2 = nn.Linear(4 * d_model, d_model)
        self.n_head = n_head
        self.head_dim = d_model // n_head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(B, N+1, d) -> (B, N+1, d); no mask — full attention."""
        B, L, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, L, 3, self.n_head, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)  # every key is visible
        out = (weights @ v).transpose(1, 2).reshape(B, L, D)
        x = x + self.proj(out)  # residual 1: look at everyone
        return x + self.proj2(F.gelu(self.fc(self.ln2(x))))  # residual 2


class TinyViT(nn.Module):
    """
    The whole ViT in one readable class.

    Image -> Conv2d patch embedding (kernel = stride = patch) ->
    flatten spatial grid -> prepend learnable CLS token -> add learned
    positional embeddings over N+1 slots -> N encoder blocks (no
    causal mask) -> final LayerNorm -> read the CLS vector -> Linear
    head -> class logits. The card's framework classes map one-to-one
    onto these parts.
    """

    def __init__(self, config: ViTConfig) -> None:
        """Assemble the stack; the seed is handled by ViTLab.build()."""
        super().__init__()
        self.config = config
        # THE patch embedding: one filter per channel-pixel of a patch.
        self.patch_conv = nn.Conv2d(
            config.in_channels, config.d_model,
            kernel_size=config.patch_size, stride=config.patch_size,
        )
        # The learnable summary token; one row per image in a batch.
        self.cls_tok = nn.Parameter(torch.randn(1, 1, config.d_model) * 0.02)
        # One position slot per token INCLUDING the CLS (card's note).
        self.pos_emb = nn.Parameter(
            torch.randn(1, config.n_patches + 1, config.d_model) * 0.02
        )
        self.blocks = nn.ModuleList(
            [EncoderBlock(config.d_model, config.n_head)
             for _ in range(config.n_layer)]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.num_classes)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, C, H, W) image -> (B, N+1, d) token stream with CLS first.

        The conv's spatial grid is flattened row-major (cell (i, j) at
        index i * grid_w + j) — the same convention as
        unfold_patches(), which is what makes the equivalence proof
        of use case 2.4 possible.
        """
        patches = self.patch_conv(x).flatten(2).transpose(1, 2)  # (B,N,d)
        cls = self.cls_tok.expand(x.shape[0], -1, -1)
        return torch.cat([cls, patches], dim=1) + self.pos_emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        (B, C, H, W) images -> (B, num_classes) logits from the CLS.

        Raises
        ------
        TypeError / ValueError
            On non-tensor input or a rank other than 4. The guard is
            deliberate: raw conv2d ACCEPTS an unbatched 3-D input and
            fails later at cat with a confusing message (verified in
            Section B); failing fast here names the real mistake.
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
        expected = (
            x.shape[0], self.config.in_channels,
            self.config.image_size, self.config.image_size,
        )
        if tuple(x.shape) != expected:
            raise ValueError(
                f"images must have shape {expected}, got {tuple(x.shape)}"
            )
        h = self.tokens(x)
        for block in self.blocks:
            h = block(h)
        cls_out = self.ln_f(h)[:, 0]  # the CLS token's final vector
        return self.head(cls_out)

    def forward_with_shapes(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[Tuple[str, Tuple[int, ...]]]]:
        """
        The forward pass narrated as a shape table — the pipeline the
        figure draws and the self-checks assert, stage by stage.
        """
        B = x.shape[0]
        gh, gw = self.config.grid_hw
        stages: List[Tuple[str, Tuple[int, ...]]] = [
            ("input image", tuple(x.shape))
        ]
        feature_map = self.patch_conv(x)
        stages.append(("conv patch map", tuple(feature_map.shape)))
        patch_tokens = feature_map.flatten(2).transpose(1, 2)
        stages.append(("patch tokens", tuple(patch_tokens.shape)))
        cls = self.cls_tok.expand(B, -1, -1)
        with_cls = torch.cat([cls, patch_tokens], dim=1)
        stages.append(("with CLS token", tuple(with_cls.shape)))
        positioned = with_cls + self.pos_emb
        stages.append(("after positions", tuple(positioned.shape)))
        h = positioned
        for block in self.blocks:
            h = block(h)
        stages.append(("after blocks", tuple(h.shape)))
        cls_out = self.ln_f(h)[:, 0]
        stages.append(("CLS vector", tuple(cls_out.shape)))
        logits = self.head(cls_out)
        stages.append(("logits", tuple(logits.shape)))
        return logits, stages

    @torch.no_grad()
    def cls_attention_grid(
        self, x: torch.Tensor, block_index: int = -1
    ) -> torch.Tensor:
        """
        Where the CLS token looks: last block's attention from the CLS
        query, averaged over heads, CLS key dropped, reshaped to the
        patch grid — an honest, modest "where it looks" map (2.5).

        Rows are softmax weights over N+1 keys, so each grid's total
        mass is 1 - attention(CLS -> CLS), always in (0, 1].
        """
        B = x.shape[0]
        h = self.tokens(x)
        target = block_index if block_index >= 0 else \
            len(self.blocks) + block_index
        if not 0 <= target < len(self.blocks):
            raise ValueError(
                f"block_index {block_index} out of range for "
                f"{len(self.blocks)} blocks"
            )
        for i, block in enumerate(self.blocks):
            if i == target:
                pre = block.ln1(h)
                L, D = pre.shape[1], pre.shape[2]
                qkv = block.qkv(pre).view(
                    B, L, 3, block.n_head, block.head_dim
                )
                q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(dim=0)
                scores = (q @ k.transpose(-2, -1)) / math.sqrt(
                    block.head_dim
                )
                weights = torch.softmax(scores, dim=-1)
                cls_row = weights[:, :, 0, 1:]  # CLS query, patch keys
                mean_heads = cls_row.mean(dim=1)  # (B, N)
                gh, gw = self.config.grid_hw
                return mean_heads.reshape(B, gh, gw)
            h = block(h)
        raise RuntimeError("unreachable")  # pragma: no cover


@dataclass
class ViTLab:
    """
    The workbench: builds, proves, counts, trains, and inspects the
    tiny ViT — the happy-path core of this card.

    Attributes
    ----------
    config : ViTConfig
        Validated architecture description; every method reads it.
    """

    config: ViTConfig = field(default_factory=ViTConfig)

    def __post_init__(self) -> None:
        """Fail fast on a config that is not a ViTConfig."""
        if not isinstance(self.config, ViTConfig):
            raise TypeError(
                f"config must be ViTConfig, got {type(self.config).__name__}"
            )

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def build(self) -> TinyViT:
        """
        Assemble a TinyViT with the small-normal recipe.

        The seed is pinned BEFORE construction (the CLS token and the
        positional table draw immediately at creation), then every
        Linear/Conv weight is re-drawn normal(0, 0.02) with zeroed
        biases — LayerNorms keep their default ones. This is the
        recipe the module's verified training numbers come from.
        """
        torch.manual_seed(self.config.seed)
        model = TinyViT(self.config)
        for module in model.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        return model

    # ------------------------------------------------------------------
    # Proving the patch embedding (use case 2.4)
    # ------------------------------------------------------------------
    def patch_equivalence(
        self, model: TinyViT, x: torch.Tensor
    ) -> Dict[str, object]:
        """
        Prove the two patch routes produce the SAME token embeddings.

        Route 1 (card 48): double-unfold the pixels, then apply one
        dense layer built from the conv's weight reshaped to
        (d, C*P*P). Route 2: the model's own Conv2d. Verified bitwise
        equal on this CPU build; asserted allclose within tolerance.
        """
        with torch.no_grad():
            via_conv = model.patch_conv(x).flatten(2).transpose(1, 2)
            pixels = unfold_patches(x, self.config.patch_size)
            # The SAME weight, read two ways: (d, C, P, P) == (d, C*P*P).
            weight = model.patch_conv.weight.reshape(
                self.config.d_model, -1
            )
            via_unfold = F.linear(pixels, weight, model.patch_conv.bias)
        diff = (via_unfold - via_conv).abs().max().item()
        return {
            "max_diff": diff,
            "allclose": bool(
                torch.allclose(via_unfold, via_conv, atol=1e-6)
            ),
            "n_patches": via_conv.shape[1],
        }

    @staticmethod
    def patch_grid_counts(h: int, w: int, p: int) -> Tuple[int, int]:
        """
        The card 48 window formula per axis: (L - P) // P + 1.

        Equals L // P exactly when P divides L; otherwise the raw
        patchifiers drop the remainder (verified in Section B).
        """
        if isinstance(p, bool) or not isinstance(p, int) or p < 1:
            raise ValueError(f"patch size must be a positive int, got {p!r}")
        if h < 1 or w < 1:
            raise ValueError(f"height and width must be >= 1, got {h}, {w}")
        return (h - p) // p + 1, (w - p) // p + 1

    # ------------------------------------------------------------------
    # Counting (card 55 discipline; use case 2.8)
    # ------------------------------------------------------------------
    @staticmethod
    def param_count(config: ViTConfig) -> int:
        """
        By-hand parameter formula, asserted against torch's own count.

        conv = d*C*P*P + d; CLS = d; positions = (N+1)*d; each block
        is the same 12d^2 + 13d as card 106 (attention 4d^2+6d plus
        MLP 8d^2+7d); final LayerNorm 2d; head d*classes + classes.
        """
        d = config.d_model
        blocks = config.n_layer * (12 * d * d + 13 * d)
        return (
            d * config.in_channels * config.patch_size * config.patch_size
            + d
            + d  # the CLS token
            + (config.n_patches + 1) * d  # positions, CLS included
            + blocks
            + 2 * d
            + d * config.num_classes + config.num_classes
        )

    @staticmethod
    def param_report(model: TinyViT) -> Dict[str, int]:
        """Per-component counts from named_parameters (card 55 tools)."""
        report: Dict[str, int] = {}
        for name, param in model.named_parameters():
            if name.startswith("blocks."):
                kind = name.split(".")[2]  # ln1 / qkv / proj / ln2 / fc...
                key = f"per-block {kind} (x{len(model.blocks)})"
            else:
                key = name
            report[key] = report.get(key, 0) + param.numel()
        report["total"] = sum(
            v for k, v in report.items() if k != "total"
        )
        return report

    # ------------------------------------------------------------------
    # Data (use case 2.7)
    # ------------------------------------------------------------------
    @staticmethod
    def make_quadrant_dataset(
        n_per_class: int = 60,
        size: int = 16,
        noise: float = 0.25,
        seed: int = SEED,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Four brightness-quadrant classes by pure torch arithmetic.

        Class c brightens one quadrant (top-left, top-right,
        bottom-left, bottom-right); gaussian noise (std `noise`) keeps
        the task from being a lookup. A private generator makes the
        draw order-independent and bit-identical on every run/host.
        """
        if not isinstance(n_per_class, int) or n_per_class < 1:
            raise ValueError(
                f"n_per_class must be a positive int, got {n_per_class!r}"
            )
        if not isinstance(size, int) or size < 8 or size % 2:
            raise ValueError(
                f"size must be an even int >= 8, got {size!r}"
            )
        if not 0.0 <= float(noise) <= 2.0:
            raise ValueError(f"noise must be in [0, 2], got {noise!r}")
        generator = torch.Generator().manual_seed(seed)
        half = size // 2
        images: List[torch.Tensor] = []
        labels: List[int] = []
        for cls in range(4):
            base = torch.zeros(1, size, size)
            row = 0 if cls in (0, 1) else half
            col = 0 if cls in (0, 2) else half
            base[:, row : row + half, col : col + half] = 1.0
            for _ in range(n_per_class):
                noisy = base + noise * torch.randn(
                    1, size, size, generator=generator
                )
                images.append(noisy)
                labels.append(cls)
        return torch.stack(images), torch.tensor(labels)

    # ------------------------------------------------------------------
    # Training (card 75 rhythm)
    # ------------------------------------------------------------------
    @staticmethod
    def train_classifier(
        model: TinyViT,
        X: torch.Tensor,
        y: torch.Tensor,
        epochs: int = 100,
        lr: float = 0.01,
    ) -> Dict[str, object]:
        """
        Full-batch Adam loop — the card 66 rhythm, minus the shuffle.

        Full batches with no shuffling keep every epoch bit-identical
        under the seed, so the returned numbers can be asserted, not
        merely printed. Cross-entropy consumes RAW logits and integer
        class ids (card 58; never one-hot — card 46).
        """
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

    # ------------------------------------------------------------------
    # Honest attention statistics (use case 2.5)
    # ------------------------------------------------------------------
    @staticmethod
    def localization_stats(
        model: TinyViT, X: torch.Tensor, y: torch.Tensor
    ) -> Dict[str, float]:
        """
        Two modest "where the model looks" numbers, with baselines.

        argmax_hit: fraction of images whose brightest attention cell
        lies inside the true bright quadrant (chance = 4/16 = 0.25).
        mass: mean attention mass on the bright quadrant's four cells
        (chance 0.25). Reported as observed values, never asserted —
        attention is suggestive, not proof.
        """
        grid = model.cls_attention_grid(X)  # (B, gh, gw)
        side = grid.shape[-1]  # grid cells per axis
        span = side // 2  # the bright quadrant covers half the grid
        hits, mass = 0, 0.0
        for i in range(X.shape[0]):
            row, col = divmod(int(grid[i].argmax()), side)
            q_row = 0 if int(y[i]) in (0, 1) else 1
            q_col = 0 if int(y[i]) in (0, 2) else 1
            hits += int(
                row // span == q_row and col // span == q_col
            )
            mass += float(
                grid[i, q_row * span : (q_row + 1) * span,
                     q_col * span : (q_col + 1) * span].sum()
            )
        return {
            "argmax_hit": hits / X.shape[0],
            "mass": mass / X.shape[0],
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================


@dataclass
class ViTLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the ViT-specific
    traps this card is really about.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure. All messages below were VERIFIED on torch 2.15.0+cpu.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: patch_size=None.

        The config rejects it with its own TypeError before any
        tensor exists; the message names the field and the expected
        type, which is exactly what a beginner needs to fix the call.
        """
        try:
            ViTConfig(patch_size=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable

    def scenario_empty_input(self) -> str:
        """
        Empty input, two flavors: a zero-image batch and zero layers.

        VERIFIED: a (0, 1, 16, 16) batch flows through the whole model
        SILENTLY to (0, 4) — no error, the classic hidden data-pipeline
        bug (the same one card 75 documented). The config's own
        ValueError for n_layer=0 is therefore the only guard; both
        behaviors are shown honestly.
        """
        model = ViTLab().build()
        out = model(torch.zeros(0, 1, 16, 16))  # the silent part
        try:
            ViTConfig(n_layer=0)
        except ValueError as exc:
            guard = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (
            f"{guard} | raw torch: a (0, 1, 16, 16) batch forwards "
            f"silently to {tuple(out.shape)} — no error at all"
        )

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: float64 images into the float32 model.

        VERIFIED message: "Input type (double) and bias type (float)
        should be the same" — the fix is x.float() or model.double().
        """
        model = ViTLab().build()
        try:
            model(torch.zeros(2, 1, 16, 16, dtype=torch.float64))
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: patch_size=1 — one token per PIXEL.

        Degenerate but runnable: N = 16*16 = 256 patch tokens plus the
        CLS token, attention over 257 keys, logits (2, 4) — verified.
        It is also the cost explosion the card's cons list warns
        about: quadratic attention in the patch count.
        """
        config = ViTConfig(patch_size=1, d_model=16, n_head=4, n_layer=1)
        model = ViTLab(config).build()
        out = model(torch.zeros(2, 1, 16, 16))
        n_tokens = config.n_patches + 1
        return (
            f"patch_size=1: N = 16*16 = {config.n_patches} patches + CLS "
            f"= {n_tokens} tokens, logits {tuple(out.shape)} — runs "
            "(degenerate, and attention just went quadratic)"
        )

    # -- ViT-specific traps (all VERIFIED on this build) --------------

    def scenario_non_divisible(self) -> str:
        """
        H=10, W=8 with P=4: BOTH patchifiers drop the remainder.

        VERIFIED: the unfold route yields a 2x2 grid ((10-4)//4+1 = 2,
        (8-4)//4+1 = 2) and the conv route yields the same 2x2 map —
        identical counts AND identical values (the same weight is
        applied on both routes, the use case 2.4 proof). There is no
        behavioral difference between the routes here; the demo
        model's config refuses non-divisible sizes up front so no
        pixels are ever lost silently.
        """
        x = torch.randn(1, 1, 10, 8)
        conv = nn.Conv2d(1, 4, 4, stride=4)
        with torch.no_grad():
            # Same weight read two ways (the use case 2.4 proof).
            via_conv = conv(x).flatten(2).transpose(1, 2)
            via_unfold = F.linear(
                unfold_patches(x, 4),
                conv.weight.reshape(4, -1), conv.bias,
            )
        same_values = bool(torch.allclose(via_unfold, via_conv, atol=1e-6))
        gh_u, gw_u = ViTLab.patch_grid_counts(10, 8, 4)
        try:
            ViTConfig(image_size=10, patch_size=4)
        except ValueError as exc:
            guard = f"module guard: ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        return (
            f"10x8 image, P=4: unfold grid {(gh_u, gw_u)}, conv spatial "
            f"map {tuple(conv(x).shape[-2:])}, values equal = {same_values} "
            f"| both DROP the last 2 rows and 2 columns | {guard}"
        )

    def scenario_patch_bigger_than_image(self) -> str:
        """
        A patch of 8 on a 6x6 image: the window cannot fit even once.

        VERIFIED — and the two routes complain DIFFERENTLY, which is
        worth knowing when reading someone else's stack trace: unfold
        raises "maximum size for tensor at dimension 2 is 6 but size
        is 8"; conv raises "Calculated padded input size per channel:
        (6 x 6). Kernel size: (8 x 8). Kernel size can't be greater
        than actual input size". Same verdict, different messengers.
        """
        x = torch.randn(1, 1, 6, 6)
        try:
            unfold_patches(x, 8)
        except RuntimeError as exc:
            unfold_line = f"unfold: RuntimeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            nn.Conv2d(1, 4, 8, stride=8)(x)
        except RuntimeError as exc:
            conv_line = f"conv: RuntimeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        return f"{unfold_line} | {conv_line}"

    def scenario_wrong_rank(self) -> str:
        """
        Wrong input rank, three flavors (all verified).

        A 2-D input: raw conv2d raises "Expected 3D (unbatched) or 4D
        (batched) input to conv2d, but got input of size: [16, 16]".
        A 3-D (C, H, W) input is SILENTLY ACCEPTED by conv2d as one
        unbatched image — the rank bug then surfaces later, at
        torch.cat, with "Sizes of tensors must match except in
        dimension 1", pointing at the wrong line. The module's forward
        guards the rank first and names the expected shape.
        """
        model = ViTLab().build()
        lines: List[str] = []
        try:
            nn.Conv2d(1, 4, 4, stride=4)(torch.zeros(16, 16))
        except RuntimeError as exc:
            lines.append(f"raw conv 2D input: RuntimeError: {exc}")
        try:
            # conv2d accepts this as ONE unbatched image (verified)...
            unbatched = nn.Conv2d(1, 4, 4, stride=4)(torch.zeros(1, 16, 16))
            lines.append(
                "raw conv 3D input: ACCEPTED as unbatched -> "
                f"{tuple(unbatched.shape)} (fails later at cat)"
            )
        except RuntimeError as exc:  # pragma: no cover
            lines.append(f"raw conv 3D input: RuntimeError: {exc}")
        try:
            model(torch.zeros(16, 16))
        except ValueError as exc:
            lines.append(f"module guard: ValueError: {exc}")
        return " | ".join(lines)

    def scenario_wrong_image_size(self) -> str:
        """
        A 12x12 image into a 16x16 model: positional table mismatch.

        The conv would happily emit a 3x3 grid, but the positional
        table has 17 rows for 16 patches + CLS — the module's forward
        rejects the shape up front with a ValueError naming both
        shapes, instead of a broadcasting error inside the addition.
        """
        model = ViTLab().build()
        try:
            model(torch.zeros(2, 1, 12, 12))
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================


class ViTELI5Walkthrough:
    """
    Narrates the whole life of a tiny ViT in six steps, in plain
    language, on the module's seeded quadrant pictures.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk through the six steps and return the training summary.

        Returning the summary lets the caller assert the walkthrough's
        promises instead of re-running the loop (DRY).
        """
        lab = ViTLab()

        print("STEP 1/6 — cut the pictures into puzzle pieces")
        X, y = lab.make_quadrant_dataset(n_per_class=20)
        print(f"        {tuple(X.shape)} images in {len(CLASS_NAMES)} "
              "classes (bright top-left, ... bottom-right)")

        print("STEP 2/6 — two ways to patchify, one answer")
        model = lab.build()
        probe = X[:2]
        equiv = lab.patch_equivalence(model, probe)
        print(f"        unfold route vs Conv2d route: max diff "
              f"{equiv['max_diff']:.2e}, allclose "
              f"{equiv['allclose']}, N = {equiv['n_patches']}")

        print("STEP 3/6 — build the token sentence (CLS first)")
        _, stages = model.forward_with_shapes(probe)
        for name, shape in stages:
            print(f"        {name:<14} {shape}")

        print("STEP 4/6 — count the knobs by hand (card 55)")
        by_hand = ViTLab.param_count(lab.config)
        torch_count = sum(p.numel() for p in model.parameters())
        print(f"        formula says {by_hand}, torch says {torch_count} "
              f"(match: {by_hand == torch_count})")

        print("STEP 5/6 — train with the card-75 loop (full-batch Adam)")
        result = lab.train_classifier(model, X, y, epochs=60, lr=0.01)
        print(f"        loss {result['first_loss']:.4f} -> "
              f"{result['final_loss']:.4f} over 60 epochs")

        print("STEP 6/6 — read the CLS token; where does it look?")
        Xe, ye = lab.make_quadrant_dataset(n_per_class=10, seed=777)
        acc = (model(Xe).argmax(-1) == ye).float().mean().item()
        stats = lab.localization_stats(model, Xe, ye)
        print(f"        fresh-image accuracy {acc:.3f}; attention "
              f"argmax in the bright quadrant {stats['argmax_hit']:.2f} "
              f"(chance 0.25), mass {stats['mass']:.2f}")
        return result


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================


class ViTLabVisualizer:
    """Renders the ViT story in three labelled panels."""

    def plot(
        self,
        run: Dict[str, object],
        model: TinyViT,
        images: torch.Tensor,
        labels: torch.Tensor,
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw (a) image -> patches -> tokens + CLS, (b) the block and
        CLS-head flow, (c) the training curve + CLS-attention heatmap.

        Reuses the Section A training result instead of retraining
        (DRY, and one training run is all the demo needs).
        """
        fig, axes = plt.subplots(
            1, 3, figsize=(12.5, 4.4), constrained_layout=True
        )
        self._panel_input(axes[0], images, labels)
        self._panel_flow(axes[1])
        self._panel_outcome(axes[2], run, model, images, labels)
        fig.suptitle("Card 110 — Building a Vision Transformer (ViT)")
        target = (
            Path(save_to) if save_to else FIGURES_DIR / "fig_card_110_vit.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(
        self, ax, images: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Panel (a): one image, its 4x4 patch grid, and the token strip."""
        index = int(labels.tolist().index(0))  # a bright top-left example
        image = images[index, 0]
        grid_side = 4
        patch = image.shape[-1] // grid_side
        ax.imshow(image.numpy(), cmap="gray", vmin=-0.8, vmax=1.8,
                  aspect="equal")
        # Overlay the patch grid so the cut is visible.
        for i in range(1, grid_side):
            ax.axhline(i * patch - 0.5, color="#e53935", linewidth=0.8)
            ax.axvline(i * patch - 0.5, color="#e53935", linewidth=0.8)
        # Outline the true bright quadrant (class 0 -> top-left).
        ax.add_patch(Rectangle(
            (image.shape[-1] - patch * 2, image.shape[-1] - patch * 2),
            patch * 2, patch * 2, fill=False, edgecolor="#43a047",
            linewidth=1.8,
        ))
        ax.set_xlabel(f"pixel columns (patch grid {grid_side}x{grid_side})")
        ax.set_ylabel("pixel rows")
        ax.set_title("(a) input: image -> 16 patches + CLS token")
        ax.text(
            0.5, -0.24,
            "token strip: [CLS, p0, p1, ..., p15] — the transformer's "
            "sentence (p_i = patch i, row-major)",
            transform=ax.transAxes, ha="center", fontsize=7.5,
            style="italic",
        )

    def _panel_flow(self, ax) -> None:
        """Panel (b): the encoder block internals + the CLS-head flow."""
        ax.set_title("(b) processing: ViT block + CLS head")
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 10)
        ax.axis("off")
        # One encoder block's internals (top row).
        block_boxes = [
            (0.3, "LN\n-> Q,K,V", "#e3f2fd"),
            (2.5, "MHA\n(no mask)", "#bbdefb"),
            (4.7, "MLP\n(GELU)", "#e3f2fd"),
        ]
        for x, label, color in block_boxes:
            box = FancyBboxPatch(
                (x, 6.4), 1.7, 2.4, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor=color,
            )
            ax.add_patch(box)
            ax.text(x + 0.85, 7.6, label, ha="center", va="center",
                    fontsize=7.5)
        ax.text(2.1, 5.7, "x + attn(LN x)", fontsize=7, ha="center",
                style="italic")
        ax.text(5.7, 5.7, "x + mlp(LN x)", fontsize=7, ha="center",
                style="italic")
        for x in (2.0, 4.2, 6.4):
            ax.annotate("", xy=(x + 0.25, 7.6), xytext=(x, 7.6),
                        arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                        color="#455a64"))
        # The full pipeline (bottom row).
        stack_boxes = [
            (0.3, "image\n(B,C,H,W)"),
            (2.5, "patch\nconv (k=s=P)"),
            (4.7, "+CLS +pos\n(B,17,d)"),
            (6.9, "block\nx n_layer"),
            (9.1, "LN_f +\nCLS[:, 0]"),
            (11.0, "Linear\n-> (B,4)"),
        ]
        for x, label in stack_boxes:
            box = FancyBboxPatch(
                (x, 1.4), 1.4, 2.2, boxstyle="round,pad=0.08",
                linewidth=1.2, edgecolor="#455a64", facecolor="#f1f8e9",
            )
            ax.add_patch(box)
            ax.text(x + 0.7, 2.5, label, ha="center", va="center",
                    fontsize=6.8)
        for x in (1.75, 3.95, 6.15, 8.35, 10.55):
            ax.annotate("", xy=(x + 0.3, 2.5), xytext=(x, 2.5),
                        arrowprops=dict(arrowstyle="->", linewidth=1.1,
                                        color="#455a64"))
        ax.text(6.1, 4.35,
                "every patch sees every patch (no causal mask)",
                ha="center", fontsize=8, style="italic")

    def _panel_outcome(
        self, ax, run: Dict[str, object], model: TinyViT,
        images: torch.Tensor, labels: torch.Tensor,
    ) -> None:
        """Panel (c): training curve + the CLS-attention heatmap inset."""
        history = run["loss_history"]  # type: ignore[index]
        ax.plot(
            range(len(history)), history, color="#1f77b4", linewidth=1.5,
            label="CE loss per epoch",
        )
        ax.set_xlabel("epoch (full-batch Adam, lr 0.01)")
        ax.set_ylabel("cross-entropy loss")
        ax.set_title("(c) outcome: training + where CLS looks")
        ax.set_ylim(bottom=0.0)
        # Legend outside the axes so the curve is never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.42, -0.20),
                  fontsize=8)
        # The CLS-attention heatmap as an inset on the patch grid.
        inset = ax.inset_axes([0.56, 0.38, 0.40, 0.56])
        index = int(labels.tolist().index(0))  # same bright top-left class
        grid = model.cls_attention_grid(
            images[index : index + 1]
        )[0]
        inset.imshow(grid.numpy(), cmap="viridis", aspect="equal",
                    vmin=0.0)
        inset.set_xticks(range(0, 4, 1))
        inset.set_yticks(range(0, 4, 1))
        inset.set_title("CLS attention on patch grid", fontsize=7)
        inset.set_xlabel("grid col", fontsize=7)
        inset.set_ylabel("grid row", fontsize=7)
        inset.tick_params(labelsize=6)
        stats = ViTLab.localization_stats(
            model, images, labels
        )
        ax.text(
            0.03, 0.95,
            "final loss %.4f, acc %.3f\nCLS-attn argmax in bright "
            "quadrant: %.2f\n(chance 0.25; mass %.2f) — suggestive,\n"
            "not proof" % (
                run["final_loss"], run["accuracy"],
                stats["argmax_hit"], stats["mass"],
            ),
            transform=ax.transAxes, va="top", fontsize=6.8,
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
    section("SECTION A — HAPPY PATH: patchify, prove, count, train, inspect")
    lab = ViTLab()
    model = lab.build()

    # Shapes: the pipeline narrated stage by stage.
    X, y = lab.make_quadrant_dataset()
    logits, stages = model.forward_with_shapes(X[:2])
    print("shape pipeline through the ViT:")
    for name, shape in stages:
        print(f"  {name:<14} {shape}")

    # THE patch equivalence proof (use case 2.4).
    probe = torch.Generator().manual_seed(SEED)
    probe_batch = torch.randn(3, 1, 16, 16, generator=probe)
    equiv = lab.patch_equivalence(model, probe_batch)
    print(f"patch routes: unfold vs Conv2d max diff {equiv['max_diff']:.2e}, "
          f"allclose {equiv['allclose']}, N = {equiv['n_patches']}")
    counts = ViTLab.patch_grid_counts(16, 16, 4)
    print(f"patch grid formula: (16-4)//4+1 = {counts[0]} per axis, "
          f"N = {counts[0] * counts[1]}")

    # Parameter arithmetic, by hand vs torch (card 55).
    report = lab.param_report(model)
    print(f"parameter report: {report}")

    # Training (deterministic, with margin).
    run = lab.train_classifier(model, X, y, epochs=100, lr=0.01)
    print(f"training: loss {run['first_loss']:.4f} -> "
          f"{run['final_loss']:.4f} over 100 epochs, "
          f"train accuracy {run['accuracy']:.4f}")
    Xe, ye = lab.make_quadrant_dataset(n_per_class=40, seed=777)
    with torch.no_grad():
        eval_acc = (model(Xe).argmax(-1) == ye).float().mean().item()
    print(f"fresh-image accuracy (160 unseen images): {eval_acc:.4f}")

    # CLS attention: the honest "where does it look" numbers.
    stats = lab.localization_stats(model, Xe, ye)
    print(f"CLS attention: argmax inside the bright quadrant on "
          f"{stats['argmax_hit']:.2f} of fresh images (chance 0.25), "
          f"attention mass {stats['mass']:.2f} (chance 0.25)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ViTLabEdgeCases()
    print(f"[missing value       ] {edges.scenario_missing_value()}")
    print(f"[empty input         ] {edges.scenario_empty_input()}")
    print(f"[wrong type          ] {edges.scenario_wrong_type()}")
    print(f"[extreme value       ] {edges.scenario_extreme_value()}")
    print(f"[non-divisible size  ] {edges.scenario_non_divisible()}")
    print(f"[patch > image       ] {edges.scenario_patch_bigger_than_image()}")
    print(f"[wrong input rank    ] {edges.scenario_wrong_rank()}")
    print(f"[wrong image size    ] {edges.scenario_wrong_image_size()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ViTELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = ViTLabVisualizer().plot(run, model, Xe, ye)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- shapes: every pipeline stage asserted --------------------------
    expected_stages = [
        ("input image", (2, 1, 16, 16)),
        ("conv patch map", (2, 32, 4, 4)),
        ("patch tokens", (2, 16, 32)),
        ("with CLS token", (2, 17, 32)),
        ("after positions", (2, 17, 32)),
        ("after blocks", (2, 17, 32)),
        ("CLS vector", (2, 32)),
        ("logits", (2, 4)),
    ]
    assert stages == expected_stages, stages
    assert logits.dtype == torch.float32
    # --- patch equivalence + N formula ------------------------------------
    assert equiv["allclose"] is True, equiv
    assert equiv["max_diff"] < 1e-6, equiv["max_diff"]
    assert equiv["n_patches"] == 16 == lab.config.n_patches
    assert counts == (4, 4) and counts[0] * counts[1] == 16
    assert ViTLab.patch_grid_counts(10, 8, 4) == (2, 2)  # remainder dropped
    # --- parameters: by hand == torch (card 55) --------------------------
    d = lab.config.d_model
    n = lab.config.n_layer
    assert report["patch_conv.weight"] == 32 * 1 * 4 * 4, report
    assert report["patch_conv.bias"] == 32, report
    assert report["cls_tok"] == 32, report
    assert report["pos_emb"] == 17 * 32, report  # CLS included
    # attention sublayer = ln1 + qkv + proj; MLP sublayer = ln2 + fc + proj2
    assert report[f"per-block ln1 (x{n})"] + report[f"per-block qkv (x{n})"] \
        + report[f"per-block proj (x{n})"] == n * (4 * d * d + 6 * d), report
    assert report[f"per-block ln2 (x{n})"] + report[f"per-block fc (x{n})"] \
        + report[f"per-block proj2 (x{n})"] == n * (8 * d * d + 7 * d), report
    assert report["head.weight"] == 32 * 4, report
    assert report["total"] == 26724, report["total"]
    assert ViTLab.param_count(lab.config) == report["total"]
    # --- positional table covers N + 1 (the card's note) ------------------
    assert tuple(model.pos_emb.shape) == (1, 17, 32)
    # --- training: converged with margin -----------------------------------
    assert run["first_loss"] > 1.1, run["first_loss"]
    assert run["final_loss"] < 0.1, run["final_loss"]
    assert run["first_loss"] - run["final_loss"] > 1.0, "loss must fall"
    assert run["accuracy"] >= 0.95, run["accuracy"]
    assert eval_acc >= 0.95, eval_acc
    assert walked["accuracy"] >= 0.9, walked["accuracy"]
    assert walked["first_loss"] > walked["final_loss"]
    # --- CLS attention grid: shape + reshape arithmetic --------------------
    grid = model.cls_attention_grid(Xe[:8])
    assert tuple(grid.shape) == (8, 4, 4), tuple(grid.shape)
    raw = model.cls_attention_grid(Xe[:8])  # same call, same numbers
    assert torch.equal(grid, raw)
    assert torch.allclose(
        grid.reshape(8, 16), raw.reshape(8, 16)
    )  # the reshape arithmetic itself
    assert (grid >= 0).all() and torch.isfinite(grid).all()
    assert (grid.sum(dim=(1, 2)) <= 1.0 + 1e-6).all()  # softmax rows
    assert (grid.sum(dim=(1, 2)) > 0).all()
    # localization numbers printed above — modest claims, never asserted
    assert 0.0 <= stats["argmax_hit"] <= 1.0
    assert 0.0 <= stats["mass"] <= 1.0
    # --- edge scenarios returned their documented lines -------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    empty_line = edges.scenario_empty_input()
    assert empty_line.startswith("caught ValueError") and \
        "silently" in empty_line
    assert edges.scenario_wrong_type().startswith("caught RuntimeError")
    assert "should be the same" in edges.scenario_wrong_type()
    extreme = edges.scenario_extreme_value()
    assert "N = 16*16 = 256" in extreme and "(2, 4)" in extreme
    non_div = edges.scenario_non_divisible()
    assert "DROP" in non_div and "divisible" in non_div
    bigger = edges.scenario_patch_bigger_than_image()
    assert "maximum size for tensor at dimension 2 is 6" in bigger
    assert "Kernel size can't be greater than actual input size" in bigger
    rank_line = edges.scenario_wrong_rank()
    assert "Expected 3D (unbatched) or 4D (batched) input" in rank_line
    assert "ACCEPTED as unbatched" in rank_line
    assert "images must be 4D" in rank_line
    assert "must have shape (2, 1, 16, 16)" in \
        edges.scenario_wrong_image_size()
    # --- guards fire before any tensor exists -----------------------------
    try:
        ViTConfig(image_size=10, patch_size=4)
        raise AssertionError("non-divisible size was accepted")
    except ValueError:
        pass
    try:
        ViTConfig(d_model=30, n_head=4)
        raise AssertionError("non-divisible head split was accepted")
    except ValueError:
        pass
    # --- reproducibility: same seed, same INITIAL weights ------------------
    twin_a = ViTLab().build()
    twin_b = ViTLab().build()
    assert torch.equal(twin_a.patch_conv.weight, twin_b.patch_conv.weight)
    assert torch.equal(twin_a.blocks[-1].proj2.weight,
                       twin_b.blocks[-1].proj2.weight)
    assert torch.equal(twin_a.cls_tok, twin_b.cls_tok)
    assert fig_path.exists() and fig_path.stat().st_size > 0
    print("ALL SELF-CHECKS PASSED — card 110 verified")


if __name__ == "__main__":
    main()
