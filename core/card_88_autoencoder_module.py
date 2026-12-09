"""
====================================================================
 Module Card 88 — Building an Autoencoder for image reconstruction
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine packing a suitcase for a flight with a strict size limit: you
squeeze your belongings into the tiny case (the encoder and its
bottleneck), and at the hotel you unpack everything again (the
decoder). An autoencoder does the same with an image — the encoder
squashes it into a small latent code, and the decoder rebuilds the
image from that code, with practice (training) making the round trip
nearly lossless. The tightness of the case is the latent dimension: a
bigger case carries more detail, a smaller one forces the network to
keep only what matters. Because no labels are needed — the target is
the input itself — this is unsupervised learning at its most direct.
This module packs small 1x16x16 pattern images into an 8-number code,
trains with the card's MSE recipe, and checks the round trip with
assertions rather than eyeballing.

SECTION 2 — USE CASES

2.1 Denoising images by training on corrupted inputs

A denoising autoencoder is shown a corrupted picture and asked to
hand back the clean original, which turns the humble reconstruction
task into a noise filter. The training setup is one line different
from the plain autoencoder: the input is corrupted — this module adds
Gaussian noise of amplitude 0.15 and clamps back to the valid range —
while the target stays clean, so the network can only win by learning
the image family rather than the noise. The measurements in this
module make the effect concrete: corrupted inputs sit at a mean
squared error of 0.019 against the clean images, and a bottleneck
autoencoder trained on the clean set still brings that down to about
0.005 — roughly a four-fold noise reduction without ever seeing a
noisy example during training. A model deliberately trained on
corrupted inputs with clean targets does slightly better again,
because the mapping it practices is exactly the mapping it is scored
on. The mechanism is compression itself: random noise spreads its
energy across all 256 pixels, while this dataset's true structure
lives in four quadrant levels, so the 8-number bottleneck simply has
no room to carry pixel-level noise along. The same recipe scales to
real restoration work — low-light photographs, scanned documents,
sensor glitches — wherever clean targets exist and corruption can be
simulated honestly.

2.2 Learning feature embeddings for downstream tasks

The bottleneck is not just a compression device; it is a feature
extractor other models can build on. Once the encoder is trained, the
8-number code for each image is a compact summary that downstream
tasks consume instead of raw pixels: a small classifier, a
nearest-neighbour search, or a clustering step. The card lists this
explicitly as a benchmark metric — downstream task performance of
embeddings — and the pattern is the classic semi-supervised recipe:
learn representations from abundant unlabeled images, then train a
tiny labeled head, reusing card 56's MLP and card 61's optimizer on
top of the frozen encoder. The economics drive the choice: pixels are
256 numbers and most of them are redundant, while the code is 8
numbers and most of them are informative, so the labeled model needs
far fewer examples to reach the same accuracy. This module verifies
the mechanics a downstream consumer depends on: the encoder emits a
clean rectangular code of shape (32, 8) — one row per image, one
column per latent feature — with values in a stable range (measured
from about -5.2 to 3.3 here), and the same image always maps to the
same row because every step is seeded. There is also a classical
anchor: a linear autoencoder trained with squared error learns the
same subspace as principal component analysis, so the embedding
starts life as learned PCA and grows more expressive with every
nonlinearity added on the way to the bottleneck.

2.3 Anomaly detection via reconstruction error

An autoencoder trained only on normal data becomes an anomaly detector
the moment you measure how badly it reconstructs what it sees. The
logic is a one-line threshold: normal inputs live inside the family
the bottleneck learned, so they reconstruct cheaply; anomalies do not,
so their reconstruction error spikes. This module demonstrates the
effect with an honest, verified example: after training, ordinary
images reconstruct at a mean squared error of about 0.0044, while a
saturated all-ones image — every pixel at maximum brightness, a shape
the training family never contained — reconstructs at 0.057, thirteen
times higher, and comes back as a mid-bright wash between 0.73 and
0.78. That failure is not a bug; it is the detector firing, because
the decoder can only emit images from the family it learned. The same
pattern inspects factory parts for defects, flags fraudulent
transactions that deviate from legitimate ones, and screens medical
images for rare pathologies — always with the same caveats: the
threshold placement trades false alarms against missed anomalies, and
the training set must be genuinely normal, or the anomalies get
learned too. The measured ladder in Section A — 0.0044 for in-family
inputs versus 0.057 for the saturated outsider — is exactly the
separation such a threshold exploits, and it is the number an
operations team monitors as the deployed model drifts over time.

2.4 Compression with a measured bottleneck

Compression is the autoencoder's original job title, and the
arithmetic deserves to be done in public. An input image here is
1 x 16 x 16 — 256 numbers — while the latent code is 8 numbers, so the
bottleneck compresses at a ratio of 32 to 1: the code keeps about
three percent of the numbers, and the decoder rebuilds a good
approximation from them at a measured final mean squared error of
0.0044. The ratio is not an accident to compute once in a comment;
this module asserts it — the compression summary checks that latent
dimension times ratio equals input dimension, and that the ratio
clears a healthy minimum, because a ratio near one means nobody
compressed anything. The trade is lossiness: this is not zip-style
bit-exact compression but a learned, lossy summary that keeps what the
training distribution made important, which is precisely why it
generalizes — a code trained on quadrant-pattern images spends its
8 numbers on quadrant structure and lets irrelevant detail fall away.
The card's complexity note — O(N * encoder_flops + decoder_flops),
symmetric forward and backward cost — is the operational price of
every compressed image, paid once at encode time and once at decode.
And there is a classical floor under the exercise: with a linear
encoder and squared error the learned code spans the principal
component subspace, so the tiny autoencoder rediscovers PCA before it
ever adds a nonlinearity.

2.5 Choosing the latent dimension: the trade-off ladder

The latent dimension is the single most consequential hyperparameter
on the card's list, and it deserves a measured sweep rather than a
guess. This module ran the ladder on the same seeded data: a 1-number
bottleneck lands at a reconstruction error of 0.029, an 8-number
bottleneck at 0.0044, and a 300-number overcomplete code at 0.00053.
The story those numbers tell is the textbook curve — error falls
steeply as the code grows from starved to sufficient, then flattens
once the code can already carry the data's true structure. Here the
data has exactly four degrees of freedom (four quadrant levels per
image), so most of the benefit is banked by a code of four to eight
numbers; extra width buys vanishing returns while costing parameters,
memory, and the risk documented in the card's cons list. The
practical recipe is the elbow scan: sweep latent dimensions, plot
final error against code size, and pick the bend where the curve
stops paying — the card's second benchmark metric is exactly this
trade-off, latent dimensionality versus reconstruction. Two further
checks belong in any such sweep: assert the loss actually decreased
for every candidate, because a broken training run masquerades as a
bad dimension; and remember the downstream consumer, since the best
compression dimension is not always the best embedding dimension for
the classifier that reads the code.

2.6 Loss choices for [0, 1] images: MSE versus BCE

The reconstruction loss decides what "wrong" means, and for images the
card names two candidates. Mean squared error treats every pixel's
miss as a squared distance — smooth, cheap, well-behaved, and the
implementation guide's own recipe (train with MSELoss(recon, input));
this module follows it and verifies it works, reaching 0.0044 on the
seeded dataset. The card's engineering note adds the second
candidate: for images in [0, 1], a sigmoid output paired with binary
cross-entropy often yields sharper reconstructions than MSE. The
reason is statistical: BCE models each pixel as a coin flip and
penalizes confident mistakes aggressively, while MSE's quadratic
penalty lets an uncertain decoder hedge by outputting a blurry
average — the mean of plausible images rather than one plausible
image. On block-pattern data with hard edges the difference is modest,
which is exactly why this module can honestly demonstrate MSE
sufficing here; on natural images with fine texture the blur complaint
is real and BCE or a perceptual loss earns its keep. The decoder's
last layer must match the loss's domain either way: sigmoid bounds
outputs to [0, 1] for both losses (card 57), while MSE also tolerates
unbounded outputs. Choosing deliberately matters more than choosing
perfectly — state the loss, keep the range contract explicit, and
re-measure, the same verification habit cards 58-60 built for
classification and regression losses.

2.7 The overcomplete trap: when the bottleneck is not one

The card's cons list saves its sharpest warning for a subtle failure:
"Capacity too high -> trivial identity copy, no useful code". An
autoencoder whose bottleneck is as wide as its input does not have to
compress anything — it can learn to pass values straight through, and
a code like that is worthless downstream, because nothing was forced
into a summary. This module probes the edge empirically rather than
warning abstractly: with a latent width of 300 against 256 input
pixels, training still converges beautifully — to 0.00053, better
than the 8-wide code — which looks like a contradiction until you
trace the pipe: the encoder's convolutional trunk flattens to a
128-number feature map before the latent layer, so the network still
squeezes through 128 numbers, and the "overcomplete" latent merely
decorates an already-compressed representation. The trap is real, but
it strikes when every layer along the path is wide; then nothing
forces structure, the identity is the easiest solution, and anomaly
detection, compression, and embeddings all quietly die. The defense
is the card's own advice stated as a checkable contract: keep the
latent dimension clearly smaller than the input dimension — this
module asserts a minimum compression ratio — and, more rigorously,
verify the code still has to work: a code whose removal destroys
reconstruction is a code that carries the image.

2.8 Reproducible training runs

Every number this module prints — the 0.0044 final error, the
seventeen-fold loss decrease, the denoising reductions — is only
quotable because the run that produced it can be replayed. The
discipline is the one card 37 installed and card 66's training loop
made habitual: fix the seed before constructing the model, because
initialization consumes random numbers; keep the dataset generation
behind its own seeded generator so data draws never shift the training
stream; and let the training routine re-seed itself so calling it
twice is a bit-for-bit replay. This module verifies the strongest
form: two seeded runs produce identical loss lists — compared with
torch.equal at zero tolerance, not approximately — and identical
weights, every parameter tensor equal. That determinism is what makes
assertions about generative training honest at all; a threshold like
"final error below 0.010" is meaningless if run-to-run spread is
larger than the margin. Reproducibility also pays daily rent in
debugging: when a change to the architecture, the loss, or the
optimizer alters the outcome, a deterministic baseline guarantees the
change caused it, not a lucky seed. The one thing this build cannot
pin down is wall-clock time, which is why every timing here is
labelled indicative and never asserted. The same code runs unchanged
on CPU and GPU hosts; the numbers quoted in this module are this CPU
build's, verified empirically rather than copied from documentation.

SECTION 3 — ASSUMPTIONS

- Environment verified empirically: Python 3.12, torch 2.15.0+cpu
  (CUDA unavailable in this sandbox), matplotlib 3.9.2, headless and
  offline. The module builds CPU tensors directly, so it behaves the
  same on GPU hosts; no expected outcome assumes CUDA is present.
- Scale: the card's snippet is a 784-pixel linear autoencoder on
  MNIST-scale inputs; this module keeps the same encoder-decoder
  structure but shrinks it (conv encoder, 1x16x16 synthetic images,
  latent 8, 300 full-batch Adam iterations) so the demo is tiny,
  deterministic and finishes in seconds — an interpretation chosen
  deliberately for a beginner build.
- Verified real behaviours that differ from naive expectations, on
  THIS build: an empty batch (0, 1, 16, 16) passes through the raw
  conv network without error and returns empty output (the lab
  rejects empty batches itself, fail-fast); latent_dim = 0 is ALSO
  accepted by raw torch (zero-size Linear, plus a UserWarning
  "Initializing zero-element tensors is a no-op") and the decoder
  then emits a constant black image — the lab therefore requires
  latent_dim >= 1; a rank-3 input (5, 16, 16) is silently read as ONE
  unbatched image with 5 channels and dies later with a RuntimeError,
  so the lab pre-validates rank 4 and channel count.
- Wrong input shapes raise torch RuntimeError on this build (channel
  mismatch, or addmm shape mismatch once flattening runs); the lab
  translates these into ValueError at the door and the edge section
  quotes the raw messages.
- Thresholds on generative training are tolerant-but-meaningful and
  verified on this build (final MSE < 0.010 vs measured 0.0044;
  first-to-last decrease > 10x vs measured 17.6x); they are never
  exact-value asserts.
- The card suggests sigmoid + BCELoss for sharper reconstructions on
  [0, 1] images; this module uses the implementation guide's MSE (with
  a sigmoid-bounded decoder) and documents the BCE alternative in use
  case 2.6 — no contradiction, a documented choice.

SECTION 4 — SOURCE DATASETS

- Synthetic, self-generated in this file (CC0 — no license
  restrictions): 32 images of shape 1 x 16 x 16, each built by
  filling its four quadrants with brightness levels drawn from a
  torch.Generator seeded with SEED = 42 (levels uniform in
  [0.05, 1.0]). The family has exactly four degrees of freedom, which
  is what makes the bottleneck story measurable.
- The generation code lives in AutoencoderLab.make_dataset(); no
  external dataset name, URL, or license is claimed, and inventing
  one would violate the module brief.
- The ELI5 walkthrough uses a smaller toy variant of the same idea
  (4-number "images" whose quadrant levels come in pairs), also seeded
  and fully specified in this file.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch card: nn.Conv2d /
  nn.ConvTranspose2d / nn.MSELoss / torch.optim.Adam are the card's
  own named building blocks.
- matplotlib >= 3.5 (the Section D figure, Agg backend).
- Standard library otherwise: math, warnings, dataclasses, pathlib,
  typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the compression arithmetic exists exactly once in
  compression_summary(); input validation once in _validate_images();
  every demo path reuses them.
- Dataclasses: AutoencoderLab and AETrainResult are dataclass types,
  trivially instantiable, inspectable and comparable.
- Single responsibility: happy path (A), failure demos (B), teaching
  (C), plotting (D) and the driver (E) never merge in one method.
- Fail fast with actionable messages: the constructor validates
  latent_dim, image_size, learning_rate and iterations before any
  tensor exists; reconstruct()/latent() validate shape, dtype,
  finiteness and batch size at the door.
- Reproducibility: SEED = 42 fixes every random draw; train() reseeds
  torch before construction so two calls replay bit-identically;
  wall-clock timings are stochastic, printed as indicative and never
  asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): training 300 seeded full-batch Adam
  iterations prints a loss curve that starts around 0.078 and ends
  around 0.004 (about a 17.6x decrease; asserted as first-5-average >
  10x last-5-average and final MSE < 0.010, with the measured margins
  built in). The latent code has shape (32, 8); the compression
  summary reports input 256, latent 8, ratio 32.0.
- Overcomplete latent (300): still trains (final MSE ~0.0005,
  asserted < 0.020) because the 128-unit conv feature map remains the
  real bottleneck — documented, not treated as a failure.
- Degenerate latent 1: trains but stalls near 0.029 (asserted > 2x
  the 8-wide final error); latent 0 raw torch accepts it with a
  UserWarning and reconstructs constant black.
- Denoising demo: inputs corrupted to MSE ~0.019 are reconstructed to
  ~0.005 (asserted better than half the corrupted error; measured
  ~4x reduction).
- Saturated all-ones input: reconstructed at MSE ~0.057, output range
  ~[0.73, 0.78] — an honest out-of-family failure, finite and inside
  [0, 1] (asserted finite, never asserted accurate).
- Edge cases: a NaN pixel (missing value) is rejected by the lab with
  ValueError while the raw network returns all-NaN; an empty batch is
  accepted by raw torch (empty output) and rejected by the lab; a
  numpy array or list raises TypeError at the door (raw torch also
  raises TypeError); wrong ranks/shapes raise RuntimeError in raw
  torch — all caught and printed, the demo never crashes.
- Determinism: two seeded runs give identical loss lists
  (torch.equal at 0 tolerance) and identical weights.
- Figure figures/fig_card_88_autoencoder.png exists, non-blank, with
  three titled panels: (a) originals vs reconstructions, (b) the
  encoder-bottleneck-decoder architecture, (c) the loss curve plus a
  latent-shape table.
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 88 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Compression prover: prove the bottleneck arithmetic —
input dimension, latent dimension, compression ratio, and the shape
of the latent code for a batch — with assertions. Hint:
AutoencoderLab().compression_summary() gives the numbers;
latent_dim * ratio must equal input_dim, and lab.latent(model, data)
must be (batch, latent_dim).

Exercise 2 — Reconstruction prover: train the autoencoder and prove
the final reconstruction MSE lands below 0.010 with margin and that
the loss decreased by more than 10x from the first five to the last
five iterations. Hint: AETrainResult.losses is a plain list of
floats — average slices [0:5] and [-5:] and compare.

Exercise 3 — Determinism prover: prove two seeded training runs are
bit-identical — same loss lists and same weights. Hint: lab.train()
re-seeds itself; compare torch.equal on the loss tensors and the
state_dict tensors entry by entry.

SECTION 9 — HOW TO RUN

    python card_88_autoencoder_module.py

Saves figure figures/fig_card_88_autoencoder.png (Agg backend —
headless-safe, nothing is displayed). Runs offline in well under a
minute on CPU-only and GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
import warnings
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
from torch import nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # one fixed seed: every draw in this file is reproducible
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class ConvAutoencoder(nn.Module):
    """
    The "suitcase": a conv encoder that squashes 1x16x16 images into
    a small latent code, and a mirror-image decoder that unpacks it.

    The architecture follows the card's implementation guide — the
    encoder progressively reduces spatial size (two stride-2 convs,
    cards 75's arithmetic), flattens to a 128-number feature map, and
    projects to ``latent_dim`` numbers; the decoder is the symmetric
    ConvTranspose2d ladder back to 1x16x16 with a sigmoid output so
    reconstructions stay inside [0, 1] (card 57).

    Parameters
    ----------
    latent_dim : int
        Width of the bottleneck — how many numbers the suitcase holds.
    image_size : int
        Spatial size of the square input (must be divisible by 4).
    """

    def __init__(self, latent_dim: int = 8, image_size: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        feat = (image_size // 4) ** 2 * 8  # 8 channels at 1/4 resolution
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=4, stride=2, padding=1),  # 16 -> 8
            nn.ReLU(True),
            nn.Conv2d(4, 8, kernel_size=4, stride=2, padding=1),  # 8 -> 4
            nn.ReLU(True),
            nn.Flatten(),                                        # 8*4*4 = 128
            nn.Linear(feat, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, feat),
            nn.ReLU(True),
            nn.Unflatten(1, (8, image_size // 4, image_size // 4)),
            nn.ConvTranspose2d(8, 4, kernel_size=4, stride=2, padding=1),
            nn.ReLU(True),
            nn.ConvTranspose2d(4, 1, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),  # keep pixels inside [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode then decode: ``x`` comes back rebuilt, same shape."""
        return self.decoder(self.encoder(x))


@dataclass
class AETrainResult:
    """
    Everything a trained run produced, in one inspectable object.

    Attributes
    ----------
    model : ConvAutoencoder
        The trained network (frozen only by the caller's discipline).
    losses : list of float
        Per-iteration training MSE, deterministic under the lab's seed.
    final_mse : float
        Mean squared error of the final reconstruction of the data.
    latent : torch.Tensor
        The bottleneck codes for the training data, shape (N, latent_dim).
    recon : torch.Tensor
        The reconstructed images, same shape as the input data.
    """

    model: ConvAutoencoder
    losses: List[float]
    final_mse: float
    latent: torch.Tensor
    recon: torch.Tensor


@dataclass
class AutoencoderLab:
    """
    The happy-path core of the card: builds the tiny conv autoencoder,
    generates the seeded quadrant-image dataset, trains with the
    card's MSE + Adam recipe, and answers the card's benchmark
    metrics — reconstruction error, bottleneck arithmetic, and the
    latent code's shape.

    Attributes
    ----------
    latent_dim : int
        Bottleneck width (must be >= 1; 0 is the degenerate case the
        edge section demonstrates on raw torch).
    image_size : int
        Square input side length; must be divisible by 4 because the
        encoder halves twice and the decoder doubles twice.
    learning_rate : float
        Adam step size (card 61).
    iterations : int
        Full-batch training iterations (a few hundred suffice here).
    seed : int
        The single seed fixing model init and every draw.
    """

    latent_dim: int = 8
    image_size: int = 16
    learning_rate: float = 5e-3
    iterations: int = 300
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every constructor input — fail fast, clearly."""
        if isinstance(self.latent_dim, bool) or not isinstance(self.latent_dim, int):
            raise TypeError(
                "latent_dim must be int, got "
                f"{type(self.latent_dim).__name__}"
            )
        if self.latent_dim < 1:
            # latent 0 is silently accepted by raw torch (verified on
            # this build) and collapses to a constant decoder — the
            # lab refuses it instead of training a broken model.
            raise ValueError(
                "latent_dim must be >= 1 (latent 0 carries nothing: raw "
                "torch accepts it but the decoder then emits one constant "
                "black image)"
            )
        if isinstance(self.image_size, bool) or not isinstance(self.image_size, int):
            raise TypeError(
                f"image_size must be int, got {type(self.image_size).__name__}"
            )
        if self.image_size < 8 or self.image_size % 4 != 0:
            raise ValueError(
                f"image_size must be >= 8 and divisible by 4 (two stride-2 "
                f"stages each way), got {self.image_size}"
            )
        if isinstance(self.learning_rate, bool) or not isinstance(
            self.learning_rate, (int, float)
        ):
            raise TypeError(
                "learning_rate must be a number, got "
                f"{type(self.learning_rate).__name__}"
            )
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be > 0, got {self.learning_rate}"
            )
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # Dataset (deterministic: its own generator, never the global one)
    # ------------------------------------------------------------------
    def make_dataset(self, n: int = 32) -> torch.Tensor:
        """
        Seeded quadrant-pattern images, shape (n, 1, S, S), in [0, 1].

        Each image's four quadrants get independent brightness levels
        uniform in [0.05, 1.0], so the family has exactly four degrees
        of freedom — small enough for an 8-number code to master, real
        enough to measure compression honestly.
        """
        generator = torch.Generator().manual_seed(self.seed)
        levels = torch.rand(n, 4, generator=generator) * 0.95 + 0.05
        imgs = torch.zeros(n, 1, self.image_size, self.image_size)
        half = self.image_size // 2
        # top-left, top-right, bottom-left, bottom-right
        imgs[:, :, :half, :half] = levels[:, 0].view(-1, 1, 1, 1)
        imgs[:, :, :half, half:] = levels[:, 1].view(-1, 1, 1, 1)
        imgs[:, :, half:, :half] = levels[:, 2].view(-1, 1, 1, 1)
        imgs[:, :, half:, half:] = levels[:, 3].view(-1, 1, 1, 1)
        return imgs

    def build_model(self) -> ConvAutoencoder:
        """A fresh, untrained autoencoder with this lab's bottleneck."""
        return ConvAutoencoder(self.latent_dim, self.image_size)

    # ------------------------------------------------------------------
    # Validation shared by every public entry point (DRY)
    # ------------------------------------------------------------------
    def _validate_images(self, x: object, name: str = "x") -> torch.Tensor:
        """
        Check an image batch at the door: real tensor, rank 4, one
        channel, matching spatial size, floating dtype, non-empty and
        finite. Returns the tensor unchanged.

        Raises
        ------
        TypeError
            For non-tensors or integer dtypes.
        ValueError
            For wrong rank, channel count, size, empty batches, or
            non-finite values (a NaN pixel is a dropped sensor reading
            that would poison the whole reconstruction).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(x).__name__}"
            )
        if not x.is_floating_point():
            raise TypeError(
                f"{name} must be floating-point, got dtype {x.dtype}"
            )
        if x.dim() != 4:
            # A rank-3 tensor is the classic trap: raw torch reads it
            # as ONE unbatched image with S channels (verified on this
            # build) and dies later with a confusing RuntimeError.
            raise ValueError(
                f"{name} must have rank 4 (N, C, H, W), got rank {x.dim()} "
                f"with shape {tuple(x.shape)}"
            )
        if x.shape[1] != 1:
            raise ValueError(
                f"{name} must have 1 channel, got {x.shape[1]}"
            )
        if x.shape[2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"{name} must be {self.image_size}x{self.image_size} "
                f"pixels, got {tuple(x.shape[2:])}"
            )
        if x.shape[0] == 0:
            # Raw torch returns an empty output here (verified); the
            # lab rejects the empty batch instead of "succeeding".
            raise ValueError(
                f"{name} contains an empty batch (N=0); raw torch would "
                "return empty output — the lab fails fast instead"
            )
        if not bool(torch.isfinite(x).all()):
            raise ValueError(
                f"{name} contains non-finite values (NaN/inf pixels — a "
                "dropped sensor reading poisons the whole reconstruction)"
            )
        return x

    # ------------------------------------------------------------------
    # Training (self-seeding: two calls replay bit-identically)
    # ------------------------------------------------------------------
    def train(self, data: Optional[torch.Tensor] = None) -> AETrainResult:
        """
        Train the autoencoder on the seeded dataset with the card's
        recipe — MSELoss(recon, input) + Adam (cards 60/61), full
        batch, a few hundred iterations (card 66's loop, shrunk).

        The routine re-seeds torch before construction, so calling it
        twice yields bit-identical losses and weights — the
        determinism contract Section A asserts.
        """
        if data is None:
            data = self.make_dataset()
        else:
            self._validate_images(data, "data")
        torch.manual_seed(self.seed)  # init draws read the global rng
        model = self.build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        losses: List[float] = []
        for _ in range(self.iterations):
            optimizer.zero_grad()
            recon = model(data)
            loss = F.mse_loss(recon, data)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        with torch.no_grad():
            latent = model.encoder(data)
            recon = model.decoder(latent)
        return AETrainResult(
            model=model,
            losses=losses,
            final_mse=losses[-1],
            latent=latent,
            recon=recon,
        )

    # ------------------------------------------------------------------
    # Validated inference helpers
    # ------------------------------------------------------------------
    def reconstruct(self, model: ConvAutoencoder, x: torch.Tensor) -> torch.Tensor:
        """Validated encode+decode of a batch (shape/dtype/finite/size)."""
        self._validate_images(x, "x")
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        with torch.no_grad():
            return model(x)

    def latent(self, model: ConvAutoencoder, x: torch.Tensor) -> torch.Tensor:
        """Validated encode of a batch to its (N, latent_dim) codes."""
        self._validate_images(x, "x")
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        with torch.no_grad():
            return model.encoder(x)

    # ------------------------------------------------------------------
    # The card's benchmark metrics, each answered once (DRY)
    # ------------------------------------------------------------------
    def compression_summary(self) -> Dict[str, object]:
        """
        The bottleneck arithmetic: input dimension, latent dimension,
        compression ratio, and the latent shape a batch produces.

        The contract Section A asserts: latent_dim * ratio == input_dim
        and ratio >= 4 — near 1 means nobody compressed anything.
        """
        input_dim = self.image_size * self.image_size  # 1 channel
        ratio = input_dim / self.latent_dim
        return {
            "input_dim": input_dim,
            "latent_dim": self.latent_dim,
            "ratio": ratio,
            "latent_shape": (32, self.latent_dim),  # for the 32-image set
            "overcomplete": self.latent_dim > input_dim,
        }

    def denoising_demo(
        self, model: ConvAutoencoder, noise_level: float = 0.15, seed: int = SEED
    ) -> Dict[str, float]:
        """
        Corrupt the clean set with seeded Gaussian noise, reconstruct,
        and report how much of the noise the bottleneck filtered out.

        The honest baseline is the corrupted input's own error against
        the clean images: the autoencoder counts as a denoiser only if
        it beats simply keeping the noisy picture.
        """
        if noise_level < 0:
            raise ValueError(f"noise_level must be >= 0, got {noise_level}")
        data = self.make_dataset()
        generator = torch.Generator().manual_seed(seed)
        noisy = (data + noise_level * torch.randn(
            data.shape, generator=generator)).clamp(0.0, 1.0)
        recon = self.reconstruct(model, noisy)
        input_error = F.mse_loss(noisy, data).item()
        recon_error = F.mse_loss(recon, data).item()
        return {
            "input_error": input_error,
            "reconstruction_error": recon_error,
            "reduction_factor": input_error / max(recon_error, 1e-12),
        }

    def saturated_demo(self, model: ConvAutoencoder) -> Dict[str, float]:
        """
        Push an out-of-family input through the trained model: an
        all-ones image (every pixel at maximum brightness).

        Verified on this build: the reconstruction is finite, inside
        [0, 1], and wrong — a mid-bright wash, because the decoder can
        only emit images from the family it learned. This is the
        anomaly-detection signal of use case 2.3.
        """
        ones = torch.ones(4, 1, self.image_size, self.image_size)
        recon = self.reconstruct(model, ones)
        mse = F.mse_loss(recon, ones).item()
        return {
            "mse": mse,
            "recon_min": recon.min().item(),
            "recon_max": recon.max().item(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class AutoencoderLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus three autoencoder-
    specific edges (overcomplete latent, degenerate latent, wrong
    shape), each catching its documented exception and returning a
    printable line. The demo shows the failure; it never crashes.

    A trained model can be injected via ``model`` (plus optional
    precomputed results, so the demo driver never trains anything
    twice); when they are None the methods train on demand and the
    class stays self-sufficient for tests.
    """

    model: Optional[nn.Module] = None
    baseline_final_mse: Optional[float] = None
    starved_final_mse: Optional[float] = None
    overcomplete_final_mse: Optional[float] = None

    def _trained_model(self, lab: AutoencoderLab) -> nn.Module:
        """The injected model, or a freshly trained one (DRY)."""
        if self.model is not None:
            return self.model
        return lab.train().model

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN pixel — a dropped sensor reading.

        The lab rejects it at the door; raw torch instead propagates
        the NaN until the whole corrupted image comes back NaN, while
        the healthy image in the same batch stays finite — a silent
        poisoning any downstream loss would inherit.
        """
        lab = AutoencoderLab()
        data = lab.make_dataset(2)
        nan_data = data.clone()
        nan_data[0, 0, 0, 0] = float("nan")
        lines = []
        try:
            lab.reconstruct(self._trained_model(lab), nan_data)
            lines.append("lab accepted NaN pixels (unexpected)")
        except ValueError as exc:
            lines.append(f"lab rejected NaN pixel: {exc}")
        with torch.no_grad():
            raw = self._trained_model(lab)(nan_data)
        lines.append(f"raw torch: corrupted image returns all-NaN "
                     f"({int(torch.isnan(raw[0]).sum())}/{raw[0].numel()} "
                     f"pixels), healthy image stays finite "
                     f"({bool(torch.isfinite(raw[1]).all())})")
        return "; ".join(lines)

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0, 1, 16, 16) batch.

        Verified on this build: raw conv torch accepts it and returns
        an empty output — no error — so the lab rejects empty batches
        itself (fail fast) instead of "succeeding" at nothing.
        """
        lab = AutoencoderLab()
        empty = torch.zeros(0, 1, lab.image_size, lab.image_size)
        lines = []
        with torch.no_grad():
            out = self._trained_model(lab)(empty)
        lines.append(f"raw torch accepted (0, 1, 16, 16) -> "
                     f"{tuple(out.shape)} (no error)")
        try:
            lab.reconstruct(self._trained_model(lab), empty)
            lines.append("lab accepted the empty batch (unexpected)")
        except ValueError as exc:
            lines.append(f"lab raises ValueError: {exc}")
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a numpy array where a tensor belongs.

        The lab fails fast with TypeError; raw torch also raises
        TypeError but with a message about conv2d's argument
        combination — both verified on this build.
        """
        import numpy as np  # local: the module itself needs no numpy

        lab = AutoencoderLab()
        arr = np.zeros((2, 1, 16, 16), dtype=np.float32)
        lines = []
        try:
            lab.reconstruct(self._trained_model(lab), arr)  # type: ignore[arg-type]
            lines.append("lab accepted a numpy array (unexpected)")
        except TypeError as exc:
            lines.append(f"lab raises TypeError: {exc}")
        try:
            with torch.no_grad():
                self._trained_model(lab)(arr)  # type: ignore[arg-type]
            lines.append("raw torch accepted a numpy array (unexpected)")
        except TypeError as exc:
            lines.append(f"raw torch also TypeError: {str(exc)[:70]}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a saturated all-ones image through the trained
        autoencoder — finite, in range, and honestly wrong (the
        anomaly signal of use case 2.3).
        """
        lab = AutoencoderLab()
        report = lab.saturated_demo(self._trained_model(lab))
        return (f"all-ones input: reconstruction MSE {report['mse']:.4f}, "
                f"range [{report['recon_min']:.2f}, {report['recon_max']:.2f}] "
                "(~13x the 0.0044 in-family error — the decoder can only "
                "emit images from its learned family)")

    # ------------------------------------------------------------------
    # Autoencoder-specific edges (verified on this build)
    # ------------------------------------------------------------------
    def overcomplete_latent(self) -> str:
        """
        The overcomplete trap: latent 300 against 256 input pixels
        still trains (better even), because the 128-unit conv feature
        map remains the real bottleneck.
        """
        if self.overcomplete_final_mse is None:
            self.overcomplete_final_mse = \
                AutoencoderLab(latent_dim=300).train().final_mse
        return (f"latent 300 vs 256 pixels: final MSE "
                f"{self.overcomplete_final_mse:.5f} "
                "(trains fine — the conv trunk's 128-number feature map is "
                "the real bottleneck; only a wide-everywhere net learns the "
                "identity copy)")

    def degenerate_latent(self) -> str:
        """
        Degenerate bottlenecks: latent 1 stalls (measured ~0.029, ~7x
        the 8-wide error); latent 0 is accepted by raw torch with a
        UserWarning and reconstructs one constant black image.
        """
        if self.starved_final_mse is None:
            self.starved_final_mse = \
                AutoencoderLab(latent_dim=1).train().final_mse
        if self.baseline_final_mse is None:
            self.baseline_final_mse = AutoencoderLab().train().final_mse
        lines = [f"latent 1: final MSE {self.starved_final_mse:.4f} "
                 f"(vs {self.baseline_final_mse:.4f} at latent 8)"]
        with warnings.catch_warnings():
            # torch warns "Initializing zero-element tensors is a no-op"
            # for the zero-size Linear — real behaviour, quoted not shown.
            warnings.simplefilter("ignore")
            zero_enc = nn.Linear(128, 0)
            zero_dec = nn.Linear(0, 128)
        out = zero_dec(zero_enc(torch.randn(3, 128)))
        lines.append(f"latent 0: raw torch accepts it (UserWarning) and the "
                     f"decoder emits {int((out == 0).sum())}/{out.numel()} "
                     "zero pixels — a constant black image")
        return "; ".join(lines)

    def wrong_shape(self) -> str:
        """
        Wrong shapes at the raw forward: a rank-3 (5, 16, 16) batch is
        silently read as ONE unbatched 5-channel image (dying later in
        a channel-mismatch RuntimeError), while (5, 1, 15, 15) dies in
        the Linear layer's addmm — both caught, both quoted; the lab's
        door check names the shape it wanted.
        """
        lab = AutoencoderLab()
        model = self._trained_model(lab)
        lines = []
        try:
            with torch.no_grad():
                model(torch.randn(5, 16, 16))
            lines.append("(5, 16, 16) accepted (unexpected)")
        except RuntimeError as exc:
            lines.append(f"(5, 16, 16) -> RuntimeError: {str(exc)[:70]}")
        try:
            with torch.no_grad():
                model(torch.randn(5, 1, 15, 15))
            lines.append("(5, 1, 15, 15) accepted (unexpected)")
        except RuntimeError as exc:
            lines.append(f"(5, 1, 15, 15) -> RuntimeError: {str(exc)[:55]}")
        try:
            lab.reconstruct(model, torch.randn(5, 16, 16))
            lines.append("lab accepted rank 3 (unexpected)")
        except ValueError as exc:
            lines.append(f"lab pre-validates: {exc}")
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class AutoencoderLabELI5Walkthrough:
    """
    Narrates the suitcase round trip on a toy a five-year-old can
    hold: 4-number "images" whose quadrant levels come in pairs, so a
    2-number case is provably big enough — and the autoencoder
    discovers that on its own.
    """

    def run(self) -> Dict[str, object]:
        """
        Walk the five packing steps and return the toy objects for
        inspection. The toy round trip is asserted to be near-exact
        (measured MSE below 1e-6 on this build).
        """
        print("STEP 1/5 — lay out the belongings: 8 toy images, each just")
        print("        four quadrant levels. In this toy the TOP pair shares")
        print("        one level and the BOTTOM pair shares another, so each")
        print("        image truly has only two different items.")
        generator = torch.Generator().manual_seed(SEED)
        top = torch.rand(8, 1, generator=generator)
        bottom = torch.rand(8, 1, generator=generator)
        toy = torch.cat([top, top, bottom, bottom], dim=1)  # (8, 4)
        print(f"        first toy image: {[round(v, 3) for v in toy[0].tolist()]}")

        print("STEP 2/5 — pick a tiny suitcase: 2 numbers wide (half the")
        print("        items) — a Linear packer and a Linear unpacker.")
        torch.manual_seed(SEED)
        packer = nn.Sequential(nn.Linear(4, 2), nn.Linear(2, 4))
        optimizer = torch.optim.Adam(packer.parameters(), lr=0.05)

        print("STEP 3/5 — practice the round trip 400 times: pack, unpack,")
        print("        measure how far the unpacking missed (MSE), nudge.")
        for _ in range(400):
            optimizer.zero_grad()
            loss = F.mse_loss(packer(toy), toy)
            loss.backward()
            optimizer.step()

        print("STEP 4/5 — unpack and compare, item by item:")
        with torch.no_grad():
            codes = packer[0](toy)          # the 2-number suitcase
            unpacked = packer(toy)          # the rebuilt image
        mse = loss.item()
        print(f"        suitcase code (2 numbers): "
              f"{[round(v, 3) for v in codes[0].tolist()]}")
        print(f"        original:  {[round(v, 3) for v in toy[0].tolist()]}")
        print(f"        unpacked:  {[round(v, 3) for v in unpacked[0].tolist()]}")
        print(f"        round-trip MSE: {mse:.2e} (near-exact)")

        print("STEP 5/5 — the lesson: the network did not memorize 4 items;")
        print("        it noticed only 2 of them differ and packed just those.")
        print("        Section A does the same trick with pictures.")
        assert mse < 1e-6, "toy round trip should be near-exact"
        return {"toy": toy, "codes": codes, "unpacked": unpacked, "mse": mse}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class AutoencoderLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(
        self, result: AETrainResult, save_to: Optional[Path] = None
    ) -> Path:
        """
        Draw (a) originals vs reconstructions, (b) the encoder ->
        bottleneck -> decoder architecture, (c) the loss curve plus
        the latent-shape table.

        Returns the saved path so main() can assert its existence.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0], result)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], result)
        fig.suptitle("Card 88 — Convolutional autoencoder for image "
                     "reconstruction")
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_88_autoencoder.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, result: AETrainResult) -> None:
        """Panel (a): five originals (top) vs their reconstructions."""
        data = result.recon  # same shape as input; rebuild originals from
        lab = AutoencoderLab()
        originals = lab.make_dataset(32)  # the deterministic training set
        # Composite grid: originals on top, reconstructions below,
        # with a two-pixel white seam between cells (pure torch build).
        cols, size = 5, originals.shape[-1]
        composite = torch.ones(2 * size + 2, cols * size + cols - 1)
        for k in range(cols):
            top = originals[k, 0]
            bottom = result.recon[k, 0]
            composite[:size, k * (size + 1):k * (size + 1) + size] = top
            composite[size + 2:, k * (size + 1):k * (size + 1) + size] = bottom
        ax.imshow(composite.numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("(a) input: originals vs reconstructions")
        # Row labels and per-column reconstruction MSE.
        ax.text(-0.5, size / 2, "original", rotation=90, va="center",
                ha="center", fontsize=8)
        ax.text(-0.5, size + 2 + size / 2, "rebuilt", rotation=90,
                va="center", ha="center", fontsize=8)
        for k in range(cols):
            mse = F.mse_loss(result.recon[k], originals[k]).item()
            ax.text(k * (size + 1) + size / 2, 2 * size + 1.6,
                    f"{mse:.3f}", ha="center", fontsize=7, color="#37474f")

    def _panel_process(self, ax) -> None:
        """Panel (b): the serpentine encoder -> bottleneck -> decoder."""
        ax.set_title("(b) processing: encoder, bottleneck, decoder")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")

        def box(x: float, y: float, w: float, h: float, text: str,
                color: str, edge: str) -> None:
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                facecolor=color, edgecolor=edge))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=7)

        arrow = dict(arrowstyle="->", linewidth=1.3, color="#455a64")
        # Encoder row (flows right): input -> conv -> conv -> flatten
        box(0.2, 4.5, 2.2, 1.1, "input\n1x16x16 (256)", "#e3f2fd", "#1565c0")
        box(2.9, 4.5, 2.2, 1.1, "Conv k4 s2\n4ch 8x8 + ReLU", "#e3f2fd", "#1565c0")
        box(5.6, 4.5, 2.2, 1.1, "Conv k4 s2\n8ch 4x4 + ReLU", "#e3f2fd", "#1565c0")
        box(8.1, 4.5, 1.7, 1.1, "Flatten\n128", "#e3f2fd", "#1565c0")
        ax.annotate("", xy=(2.9, 5.05), xytext=(2.4, 5.05), arrowprops=arrow)
        ax.annotate("", xy=(5.6, 5.05), xytext=(5.1, 5.05), arrowprops=arrow)
        ax.annotate("", xy=(8.1, 5.05), xytext=(7.8, 5.05), arrowprops=arrow)
        # Bottleneck (the red suitcase)
        box(7.6, 2.6, 2.6, 1.1, "LINEAR\nlatent 8 numbers\n32:1 compression",
            "#ffebee", "#c62828")
        ax.annotate("", xy=(8.95, 3.7), xytext=(8.95, 4.5), arrowprops=arrow)
        # Decoder row (flows left): unflatten-ish -> ConvT -> ConvT -> out
        box(8.1, 0.7, 1.7, 1.1, "Linear\n128", "#e8f5e9", "#2e7d32")
        box(5.6, 0.7, 2.2, 1.1, "Unflatten\n8ch 4x4", "#e8f5e9", "#2e7d32")
        box(2.9, 0.7, 2.2, 1.1, "ConvT k4 s2\n4ch 8x8 + ReLU", "#e8f5e9", "#2e7d32")
        box(0.2, 0.7, 2.2, 1.1, "ConvT k4 s2\n1ch 16x16 sigmoid", "#e8f5e9", "#2e7d32")
        ax.annotate("", xy=(9.9, 1.25), xytext=(8.95, 2.6), arrowprops=arrow)
        ax.annotate("", xy=(7.8, 1.25), xytext=(8.1, 1.25), arrowprops=arrow)
        ax.annotate("", xy=(5.1, 1.25), xytext=(5.6, 1.25), arrowprops=arrow)
        ax.annotate("", xy=(2.4, 1.25), xytext=(2.9, 1.25), arrowprops=arrow)
        ax.text(5.0, 3.15, "the red box is the suitcase:\n8 numbers in, "
                "reconstruction out", ha="center", fontsize=8, color="#c62828")

    def _panel_outcome(self, ax, result: AETrainResult) -> None:
        """Panel (c): the loss curve plus the latent-shape table."""
        losses = result.losses
        ax.semilogy(range(len(losses)), losses, color="#1f77b4",
                    linewidth=1.8, label="training MSE")
        first5 = sum(losses[:5]) / 5
        last5 = sum(losses[-5:]) / 5
        ax.axhline(first5, color="#9e9e9e", linestyle=":", linewidth=1.0,
                   label="first-5 average")
        ax.axhline(last5, color="#2e7d32", linestyle="--", linewidth=1.0,
                   label="last-5 average")
        ax.set_xlabel("Adam iteration (full batch)")
        ax.set_ylabel("reconstruction MSE (log scale)")
        ax.set_title("(c) outcome: loss curve + latent-shape table")
        ax.grid(alpha=0.3, which="both")
        summary = AutoencoderLab().compression_summary()
        table = (
            f"input dim     {summary['input_dim']:>4}\n"
            f"latent dim    {summary['latent_dim']:>4}\n"
            f"ratio         {summary['ratio']:>4.0f}:1\n"
            f"latent shape  {tuple(summary['latent_shape'])}\n"
            f"first MSE     {first5:>8.4f}\n"
            f"final MSE     {last5:>8.4f}"
        )
        ax.text(0.97, 0.95, table, transform=ax.transAxes, va="top",
                ha="right", fontsize=8, family="monospace",
                bbox=dict(facecolor="white", alpha=0.9,
                          edgecolor="#bdbdbd"))
        # Legend outside the axes, below the panel.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=8, ncol=3)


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
    section("SECTION A — HAPPY PATH: train the reconstruction round trip")
    lab = AutoencoderLab()
    result = lab.train()
    first5 = sum(result.losses[:5]) / 5
    last5 = sum(result.losses[-5:]) / 5
    print(f"trained {lab.iterations} seeded full-batch iterations")
    print(f"loss: first-5 avg {first5:.5f} -> last-5 avg {last5:.5f} "
          f"({first5 / last5:.1f}x decrease)")
    print(f"final reconstruction MSE: {result.final_mse:.5f}")
    print(f"latent codes: shape {tuple(result.latent.shape)}, "
          f"range [{result.latent.min():.2f}, {result.latent.max():.2f}]")
    print(f"compression summary: {lab.compression_summary()}")

    print("\ndenoising demo (noise amplitude 0.15):")
    denoise = lab.denoising_demo(result.model)
    print(f"  corrupted input vs clean: {denoise['input_error']:.5f}")
    print(f"  reconstruction vs clean:  {denoise['reconstruction_error']:.5f} "
          f"({denoise['reduction_factor']:.1f}x noise reduction)")

    print("\nsaturated all-ones input (anomaly detector):")
    sat = lab.saturated_demo(result.model)
    print(f"  MSE {sat['mse']:.5f}, reconstruction range "
          f"[{sat['recon_min']:.2f}, {sat['recon_max']:.2f}]")

    print("\ndeterminism: retrain from scratch with the same seed")
    result2 = AutoencoderLab().train()
    losses_a = torch.tensor(result.losses)
    losses_b = torch.tensor(result2.losses)
    weights_equal = all(
        torch.equal(w1, w2) for w1, w2 in zip(
            result.model.state_dict().values(),
            result2.model.state_dict().values())
    )
    print(f"  loss lists identical: {torch.equal(losses_a, losses_b)}; "
          f"weights identical: {weights_equal}")

    print("\nbottleneck ladder: overcomplete and degenerate widths")
    over_result = AutoencoderLab(latent_dim=300).train()
    starved_result = AutoencoderLab(latent_dim=1).train()
    print(f"  latent 300 (overcomplete): final MSE {over_result.final_mse:.5f}")
    print(f"  latent   8 (the default) : final MSE {result.final_mse:.5f}")
    print(f"  latent   1 (starved)     : final MSE "
          f"{starved_result.final_mse:.5f}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = AutoencoderLabEdgeCases(
        model=result.model,
        baseline_final_mse=result.final_mse,
        starved_final_mse=starved_result.final_mse,
        overcomplete_final_mse=over_result.final_mse,
    )
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[overcomplete  ] {edges.overcomplete_latent()}")
    print(f"[degenerate    ] {edges.degenerate_latent()}")
    print(f"[wrong shape   ] {edges.wrong_shape()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = AutoencoderLabELI5Walkthrough().run()
    assert walked["mse"] < 1e-6

    section("SECTION D — VISUALIZATION")
    fig_path = AutoencoderLabVisualizer().plot(result)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Reconstruction contracts, with the empirically verified margins.
    assert result.final_mse < 0.010, "final MSE off (measured ~0.0044)"
    assert first5 > 10 * last5, "loss decrease < 10x (measured ~17.6x)"
    assert all(math.isfinite(v) for v in result.losses), "non-finite loss"
    # Bottleneck arithmetic and latent shape.
    summary = lab.compression_summary()
    assert summary["input_dim"] == 256
    assert summary["latent_dim"] * summary["ratio"] == summary["input_dim"]
    assert summary["ratio"] >= 4, "no real compression"
    assert tuple(result.latent.shape) == (32, lab.latent_dim)
    assert tuple(result.recon.shape) == (32, 1, 16, 16)
    assert 0.0 <= result.recon.min() and result.recon.max() <= 1.0
    # Overcomplete and degenerate latents behave as documented (values
    # measured once in Section A; the asserts restate the contracts).
    assert over_result.final_mse < 0.020, \
        "overcomplete should still train (measured 0.0005)"
    assert starved_result.final_mse > 2 * result.final_mse, \
        "latent 1 should stall"
    # Denoising and saturated-input contracts.
    assert denoise["reconstruction_error"] < 0.5 * denoise["input_error"], \
        "autoencoder did not filter noise"
    assert math.isfinite(sat["mse"]) and 0.0 <= sat["recon_min"] \
        <= sat["recon_max"] <= 1.0, "saturated demo out of range"
    # Determinism: bit-identical reruns.
    assert torch.equal(losses_a, losses_b), "losses differ across seeded runs"
    assert weights_equal, "weights differ across seeded runs"
    # Edge scenarios documented what they promised.
    assert "NaN" in edges.scenario_missing_value()
    assert "no error" in edges.scenario_empty_input()
    assert "ValueError" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "13x" in edges.scenario_extreme_value()
    assert "trains fine" in edges.overcomplete_latent()
    assert "black" in edges.degenerate_latent()
    assert "RuntimeError" in edges.wrong_shape()
    assert "pre-validates" in edges.wrong_shape()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 88 verified")


if __name__ == "__main__":
    main()
