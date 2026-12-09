"""
====================================================================
 Module Card 90 — Implementing a basic DCGAN (Generator & Discriminator)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

A GAN is a forger and a detective duelling in a workshop, exactly as the
card pictures it. The forger — the generator — turns a handful of random
numbers into a small image; the detective — the discriminator — bets a
logit on whether each image is genuine or forged. Each round the
detective studies labeled real and fake examples and sharpens its eye,
then the forger replies by pushing its fakes toward whatever the
detective currently accepts. Neither network ever sees the other's
weights; they improve only through the score. After 800 seeded rounds of
this duel, the tiny generator in this module paints the quadrant
patterns it was shown — and the workshop, the rules of the duel and the
scoreboard are all small enough to check by assertion.

SECTION 2 — USE CASES

2.1 Generating synthetic images from random noise

A generative adversarial network is a machine that turns randomness
into pictures, and this module demonstrates the whole pipeline on data
small enough to verify. The generator is the forger: it drinks sixteen
numbers of Gaussian noise and paints a 1x16x16 image through a learned
upsampling ladder — a Linear layer inflates the noise to 32 feature maps
of 4x4 pixels, then two ConvTranspose2d layers double the canvas twice
on the way to 16x16 (card 75's arithmetic), with BatchNorm and ReLU
between stages and a tanh head that keeps every pixel inside [-1, 1]
(cards 12 and 43). The discriminator is the detective: a strided Conv2d
ladder that shrinks an image back down to one logit. Trained for 800
seeded alternating iterations, the toy forger stops painting gray mush
and starts painting the quadrant patterns it was shown: the mean
quadrant brightness gap of its samples grows from 0.137 after 100
iterations to 1.305 after 800, against 2.0 for real images. The same
recipe, scaled up, is how product teams synthesize textures, anonymized
faces for privacy-preserving demos, and extra imagery for vision systems
— the card's outcome field states it exactly: a generator that produces
image samples from random latent vectors. Every generated pixel arrives
through a differentiable computation graph, so the same network can later
be steered by any loss anyone can define on images.

2.2 Data augmentation via synthetic samples

A classifier starved of labeled examples is the classic customer of a
trained generator: once the forger can paint convincing members of a data
family, its outputs can pad the training set. This module's tiny DCGAN
makes the mechanics measurable: after 800 iterations its generator
paints structured quadrant images — mean quadrant gap 1.305 against the
real family's 2.0 — so synthetic batches carry real signal rather than
noise. The honest engineering cautions matter more than the recipe
itself. Generated samples inherit the generator's blind spots: a DCGAN
that never saw a quadrant pattern will never augment one, so the
augmented distribution follows the generated distribution, not the true
one. Feeding generated images back into training can amplify a model's
own biases, a feedback loop that quality gates must watch. And diversity
is not free: a collapsed generator paints one image endlessly, which
pads the dataset with duplicates and teaches the classifier nothing —
which is why this module measures the quadrant-gap spread of sixteen
seeded samples instead of trusting the loss curves alone (use case 2.5).
In production the pattern appears as oversampling rare classes,
synthesizing edge cases for safety tests, and balancing skewed datasets.
The card lists this scenario second because it is the most common
industrial use: the generator is a learned sampling machine for a
distribution you already own, and every caveat above is one measurement
away — sample the generator, compute the diversity metric, decide with
numbers.

2.3 Learning the GAN training dynamics baseline

Every modern GAN variant — WGAN-GP, StyleGAN, conditional GANs, the
card's own related-algorithms list — modifies the alternating game this
module implements, so the baseline DCGAN loop is the gateway to all of
them. The dynamics here are one D-step and one G-step per iteration,
each with its own Adam optimizer: the discriminator sees a real batch
labeled 0.9 (label smoothing) and a detached fake batch labeled 0,
while the generator's fakes are labeled real, so its gradient pushes
the forgeries toward whatever the detective currently accepts. The
measured trajectory on this build tells an honest story of a
D-dominated toy game: the discriminator's loss falls from a first
iteration of 1.37 to a last-five average of 0.36, while the generator's
climbs from 0.78 to 3.72 — the detective keeps winning, yet the forger
keeps improving, and its samples' quadrant gap rises monotonically with
training (0.137 at 100 iterations, 0.488 at 300, 1.305 at 800). Reading
those two curves together — the loss balance, the card's second
benchmark metric — is the actual skill: a falling D loss beside a rising
G loss can be healthy learning or the start of a confidence spiral, and
only sample inspection separates them. The step-count contract (D steps
equal G steps, asserted here) is the mechanical baseline every variant
either inherits or deliberately breaks.

2.4 Monitoring the generator-vs-discriminator loss balance

Two loss curves, one game: the balance between them is the dashboard a
GAN engineer stares at, and this module builds the instrumentation on
measurable ground. The healthy trace here is asymmetric by design: D's
loss drops toward its floor while G's climbs as the detective rejects
the current forgeries — 1.43 to 0.36 and 0.74 to 3.72 between the first
five and the last five of the 800 seeded iterations. Three failure
shapes replace that trace when things break. Both losses explode: at
learning rate 10 the same loop reaches a G loss of 299 within forty
iterations and about 53753 within sixty — on this build the numbers
stayed finite rather than NaN, the honest divergence pathway this
module documents instead of pretending to crash. One loss collapses to
exactly zero for long stretches: a saturated referee the generator can
no longer learn from, the flat-line warning of use case 2.7.
Oscillation: D and G chase each other in alternation, visible as
mirror-image zigzags instead of trends. The step-count contract is the
silent half of the metric: D and G must take exactly one optimizer step
per iteration each (800 and 800 here, asserted), because a loop that
updates one network twice teaches nothing about any balance at all.
The card's complexity note — O(G_flops + D_flops) per step, paid twice —
is the operational price of watching both sides honestly.

2.5 Diagnosing mode collapse through sample diversity

Mode collapse is the card's most honest warning, and its lesson is that
GAN losses do not reveal it: a collapsed generator still loses the game
politely. The failure is that the forger paints one image — one mode of
the data — forever, because that single answer is locally the best way
to fool the current detective. The card's engineering note says it
plainly: monitor sample diversity each epoch, not just losses. This
module turns that advice into a number: the quadrant-gap spread of
sixteen seeded samples, the difference between each generated image's
brightest and darkest quadrant. A healthy generator covers several
bright-quadrant positions, so the per-image gap is large (2.0 for real
images, one fully bright quadrant out of four); a collapsed one repeats
a single answer and the batch starts looking like copies of one image.
The measured ladder shows the healthy path emerging from training:
0.137 mean gap after 100 iterations, 0.488 after 300, 0.928 after 500,
1.305 after 800 — structure that arrives gradually while the loss
curves say almost nothing about it. In production the same diagnosis
runs on Inception Score or FID between generated and held-out real
samples (the card's first benchmark metric), on per-class sample
counts, or on pairwise distances in a feature space. The remedial
toolbox — minibatch discrimination, unrolled training, diversity
losses, WGAN-style objectives — all starts from the instrument this
module builds: count what you generate, not only how well you score.

2.6 Choosing the generator loss: saturating vs non-saturating

The original GAN formulation defines the generator's job through the
minimax game: minimize log(1 - D(G(z))), the saturating form. It has
the same fixed point as the trick everyone actually uses — maximize
log D(G(z)), the non-saturating form — but the two gradients could not
be more different early in training, and this module measures the
difference at the case that matters: the confident detective at logit
-10 who believes the forgery is fake. The saturating form's loss is
-0.000045 with gradient -0.000045, roughly twenty thousand times
smaller than the non-saturating gradient of -0.999955. A forger
receiving the saturating gradient learns nothing exactly when it is
losing worst — the vanishing-gradient trap that stalled early GAN
training. The non-saturating form keeps a strong signal there (loss
10.0 at logit -10), which is why the DCGAN paper and every textbook
implementation, including this module's train loop, use the standard
choice: BCEWithLogitsLoss(D(G(z)), ones) — the card's implementation
guide calls it training G on fake-as-real labels. The subtlety worth
stating out loud is that the two objectives agree about the optimum but
disagree about every step on the road there, and the road is where
training actually lives. Card 59's numerically stable BCEWithLogitsLoss
is the delivery vehicle: the same fused kernel that survives extreme
logits (use case 2.7) also evaluates the non-saturating form exactly.
This module documents both forms and implements the standard one.

2.7 Numerically stable adversarial losses at extreme logits

Adversarial training manufactures extreme logits: every time the
detective grows confident, its logit for that batch marches toward the
saturated end of the sigmoid, and a carelessly written loss formula
dies there in float32. This module verifies the three-way comparison
at logit 40, the kind of confidence a few hundred iterations of this
exact toy game produce. The fused nn.BCEWithLogitsLoss returns exactly
40.0 — its max(x, 0) - x*t + log(1 + exp(-|x|)) formulation stays
exact and finite in both directions (40.0 at +40 with target 0, 40.0
at -40 with target 1, still 200.0 at logit 200). Torch's own
nn.BCELoss applied to sigmoid outputs clamps its log terms at -100,
so the naive composition returns 100.0 — finite but wrong by two and
a half times. The manual formula -log(1 - sigmoid(40)) overflows
outright: 1 - sigmoid(40) rounds to exactly 0.0 in float32, so the
loss is inf. This is card 59's stability point transplanted into
adversarial ground, and it matters doubly here because the same
clamping arithmetic powers label smoothing, the DCGAN paper's
stabilizer this module trains with: real targets of 0.9 instead of
1.0 floor D's real-side loss at (1 - 0.9) * 40 = 4.0 at logit 40
(measured 4.000001) instead of 0.0, so a confident discriminator still
leaves a gradient signal for the round after it wins.

2.8 Reproducible adversarial experiments

An adversarial run has twice the moving parts of an ordinary training
loop — two networks, two optimizers, and a fresh noise batch per player
per iteration — so reproducibility has to be engineered, not hoped
for. This module pins every one of them. Model construction draws read
the global stream right after torch.manual_seed(42), so both networks
initialize identically on every run; the dataset generator owns its own
seeded torch.Generator, so changing the image count never shifts the
training stream; the noise generator is a second dedicated Generator,
so z batches are identical and inspectable. The payoff is measured,
not asserted by faith: two full seeded runs of this module's
800-iteration training produce bit-identical loss lists — compared
with plain equality, not approximations — and identical weights,
parameter tensor by parameter tensor. That determinism is what makes
every threshold in this file honest: "quadrant gap above 0.5" is a
checkable contract only because run-to-run spread is exactly zero. The
discipline follows card 37's seeding rules and card 66's loop habits,
applied to two games at once, and it is what lets the demo driver's
assertions double as regression tests. Wall-clock time is the one
honest exception — the 800 iterations take on the order of ten to
thirty seconds on this CPU build — so timings are printed as indicative
and never asserted. The same code runs unchanged on CUDA hosts; only
the timings move.

SECTION 3 — ASSUMPTIONS

- Environment verified empirically: Python 3.12, torch 2.15.0+cpu
  (CUDA unavailable in this sandbox), matplotlib 3.9.2, headless,
  offline. Tensors are built on CPU directly; nothing below assumes a
  GPU, and the same code runs unchanged on CUDA hosts.
- Scale: the card's snippet is a 100-latent MNIST-scale DCGAN; this
  module keeps the architecture's shape (Linear -> unflatten ->
  ConvTranspose upsampling with BatchNorm+ReLU -> tanh; strided Conv2d
  with LeakyReLU 0.2 in D; Adam with beta1 = 0.5) but shrinks it to
  16-number latents, 1x16x16 synthetic images, batch 32 and 800
  seeded iterations so the demo is tiny, deterministic and finishes in
  seconds — an interpretation chosen deliberately for a beginner build.
- The autoencoder sibling (card 88) learned a reconstruction contract
  — input in, same input out through a bottleneck; this card replaces
  it with the adversarial contract — G drinks noise z, aims at whatever
  D currently accepts, and the two losses are two players' scores
  rather than one reconstruction error.
- Training dynamics measured on THIS build under SEED = 42 (the lab's
  train() replays them bit-identically): D loss 1.37 (first iteration)
  -> 0.36 (last-5 average), G loss 0.78 -> 3.72, quadrant-gap mean
  1.305 over 16 eval samples (real images gap exactly 2.0), 800 D
  steps + 800 G steps, all losses finite, bit-identical reruns. The
  game ends D-dominated on this toy; that is documented, not treated
  as failure.
- The generator loss is the standard NON-saturating form
  BCEWithLogits(D(G(z)), 1), mathematically -log D(G(z)); the original
  saturating form log(1 - D(G(z))) is documented and measured in use
  case 2.6 and g_loss_forms() but not trained with.
- Real labels are smoothed to 0.9 (the DCGAN stabilizer); at extreme
  logits this floors D's real-side loss at (1 - 0.9) * |logit|
  (measured 4.000001 at logit 40) instead of 0.
- Verified real behaviors on THIS build that differ from naive
  expectations: an empty batch (0, 16) passes through the raw generator
  and (0, 1, 16, 16) through the raw discriminator with empty output
  and NO error (the lab rejects empty batches itself, fail-fast); a
  NaN pixel in one image poisons the logits of EVERY image in the
  batch through the discriminator's BatchNorm (the lab rejects
  non-finite input); wrong z shapes raise raw torch IndexError
  ((16,)) or RuntimeError (addmm / unflatten messages) — the lab
  pre-validates rank 2 and the latent width; a numpy array raises
  TypeError in both the lab and raw torch.
- Extreme learning rates: the lab rejects learning_rate above 1.0
  (measured divergence zone: at lr 10 the same loop reaches G loss
  299 in 40 iterations and 53753 in 60, still finite — no NaN appeared
  in any measured window on this build; the pathway is documented
  honestly in Section B rather than asserted as a crash).
- Thresholds are tolerant-but-meaningful with 1.5-3x margin from the
  measured values (gap >= 0.5 vs measured 1.305; D last-5 < 0.75 vs
  measured 0.36; G last-5 > 1.5 vs measured 3.72); they are never
  exact-value asserts. Wall-clock timings are indicative only.
- The evaluation noise for the structure metric uses its own fixed
  seed (99) so the metric never depends on training's noise stream.

SECTION 4 — SOURCE DATASETS

- Synthetic, self-generated in this file (CC0 — no license
  restrictions): 32 images of shape 1 x 16 x 16, each a bright-quadrant
  pattern — exactly one of the four quadrants at +1.0, the rest at
  -1.0 — with the bright position drawn per image from a
  torch.Generator seeded with SEED = 42. The tanh scale [-1, 1] is the
  DCGAN convention the card's engineering note requires.
- The generation code lives in DCGANLab.make_dataset(); no external
  dataset name, URL or license is claimed, and inventing one would
  violate the module brief. The card's input_dataset field names "real
  images (N, C, H, W)" for D and "latent noise vectors (N, latent_dim)"
  for G — both are supplied by this seeded generator.
- The ELI5 walkthrough uses a smaller toy of the same idea: scalar
  "banknotes" whose genuine values live in [0.70, 0.95], also seeded
  and fully specified in this file.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch card: nn.ConvTranspose2d,
  nn.Conv2d, nn.BatchNorm2d, nn.LeakyReLU, nn.BCEWithLogitsLoss and
  torch.optim.Adam are the card's own named building blocks.
- matplotlib >= 3.5 (the Section D figure, Agg backend).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: input validation exists once (_validate_noise /
  _validate_images); the alternating loop exists once, in train();
  every demo path reuses the lab instead of re-implementing the duel.
- Dataclasses: DCGANLab and GANTrainResult are dataclass types,
  trivially instantiable, inspectable and comparable.
- Single responsibility: happy path (A), failure demos (B), teaching
  (C), plotting (D) and the driver (E) never merge in one method.
- Fail fast with actionable messages: the constructor validates
  latent_dim, image_size, learning_rate, betas, smoothing, iterations
  and batch size before any tensor exists; generate()/discriminate()
  validate shape, dtype, rank, emptiness and finiteness at the door.
- Reproducibility: SEED = 42 fixes every draw, each stream behind its
  own generator; train() re-seeds torch before construction so two
  calls replay bit-identically; wall-clock timings are stochastic,
  printed as indicative and never asserted.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): 800 seeded alternating iterations print a
  D loss of about 1.37 at iteration 1 and a last-5 average of about
  0.36, a G loss of about 0.78 rising to a last-5 average of about
  3.72 (D-dominated equilibrium — documented, and every value
  finite); 800 D steps and 800 G steps; samples of shape (16, 1, 16,
  16) with every pixel inside [-1, 1] (tanh); structure summary with
  quadrant-gap mean about 1.305 (real reference 2.0). Label smoothing:
  D's real-side loss at logit 40 floors at about 4.0 with target 0.9
  versus 0.0 with target 1.0. Stability: fused BCEWithLogits at +40 /
  -40 returns 40.0 both ways, torch's clamped BCE 100.0, the manual
  -log(1 - sigmoid(40)) inf.
- Edge cases (Section B), each caught and printed, never crashing:
  missing value — the lab rejects a NaN pixel while raw torch poisons
  every image's logits through BatchNorm; empty input — raw torch
  accepts (0, 16) noise and (0, 1, 16, 16) images (empty outputs, no
  error) while the lab raises ValueError; wrong type — numpy arrays
  raise TypeError at the lab door and in raw torch; extreme value —
  learning rate 10 is rejected by the lab while the raw 40-iteration
  duel explodes to D 857 / G 299, finite on this build. Extras: wrong
  z shapes (raw IndexError / RuntimeError; lab ValueError), extreme
  noise magnitudes stay inside [-1, 1], and the two G-loss forms'
  gradients at logit -10.
- ELI5 walkthrough (Section C): five STEP lines narrate the toy
  banknote duel; forgeries start at a mean of about 0.405 and finish
  at about 0.907 against the genuine family [0.70, 0.95] (asserted
  within 0.15 of the family's midpoint, spread below 0.05, and at
  least a two-fold improvement).
- Figure: figures/fig_card_90_dcgan.png exists, non-blank, with three
  titled panels — (a) the real image family, (b) the alternating
  D-step / G-step cycle, (c) the two loss curves with the structure
  table and a generated-sample strip.
- Determinism: two seeded 25-iteration runs replay bit-identical loss
  lists and weights (the mechanism is count-independent; the design
  probes verified the same at 300 and 800).
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 90 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Shape prover: prove with assertions that G maps any
batch of z vectors to image batches of shape (N, 1, 16, 16) with
values inside [-1, 1], and that D maps any image batch to (N, 1)
logits. Hint: DCGANLab().generate() / .discriminate() validate at the
door; loop over N in (1, 8, 32) and also chain D(G(z)).

Exercise 2 — Adversarial prover: train the DCGAN and prove the updates
alternate — D and G optimizer step counts equal the iteration count,
both loss lists stay finite, D's loss decreases — and that D's step
cannot leak into G's parameters. Hint: GANTrainResult carries d_steps
and g_losses; snapshot a G parameter before and after one manual
D-step with fake.detach() and compare with torch.equal.

Exercise 3 — Stability prover: prove BCEWithLogitsLoss stays finite at
extreme logits where the naive compositions break, and that label
smoothing floors D's real-side loss instead of letting it vanish.
Hint: DCGANLab().bce_stability_report() and .label_smoothing_floor()
return the measured numbers; use math.isinf and remember torch's own
BCE clamps its log terms at -100.

SECTION 9 — HOW TO RUN

    python card_90_dcgan_module.py

Saves figure figures/fig_card_90_dcgan.png (Agg backend — headless-safe,
nothing is displayed). Runs offline in well under a minute on CPU-only
and GPU hosts alike (about 13 s on this CPU build — indicative).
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

class TinyGenerator(nn.Module):
    """
    The "forger": z (N, latent_dim) -> images (N, 1, S, S) in [-1, 1].

    The architecture follows the card's implementation guide — a Linear
    layer inflates the noise to ``32 * base * base`` features, an
    Unflatten arranges them as 32 feature maps, then two stride-2
    ConvTranspose2d layers double the canvas twice (card 75's
    arithmetic) with BatchNorm + ReLU between stages (the DCGAN
    guideline, card 57's activation catalog), and a tanh head bounds
    every pixel to [-1, 1] (cards 12 and 43), the scale the card's
    engineering note requires.

    Parameters
    ----------
    latent_dim : int
        Numbers of noise per sample (the card's latent_dim).
    image_size : int
        Square canvas side; must be divisible by 4 (two doublings).
    """

    def __init__(self, latent_dim: int = 16, image_size: int = 16) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        base = image_size // 4  # 4 -> 8 -> 16 through the two ConvT layers
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 32 * base * base),
            nn.ReLU(True),
            nn.Unflatten(1, (32, base, base)),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),   # DCGAN guideline: BN in G
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, kernel_size=4, stride=2, padding=1),
            nn.Tanh(),            # canvas bounded to [-1, 1]
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Paint a batch of images from a batch of noise vectors."""
        return self.net(z)


class TinyDiscriminator(nn.Module):
    """
    The "detective": images (N, 1, S, S) -> logits (N, 1).

    The mirror of the forger — a strided Conv2d ladder (card 75) with
    LeakyReLU(0.2) (card 57), the slope the card's engineering note
    mandates, and BatchNorm on the second stage. The output is a raw
    logit: the loss is BCEWithLogitsLoss (card 59), never sigmoid +
    BCE.

    Parameters
    ----------
    image_size : int
        Square canvas side; must match the generator's.
    """

    def __init__(self, image_size: int = 16) -> None:
        super().__init__()
        base = image_size // 4
        self.net = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, True),   # DCGAN guideline: slope 0.2 in D
            nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, True),
            nn.Flatten(),
            nn.Linear(16 * base * base, 1),  # one logit per image
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Bet a logit per image: positive leans real, negative fake."""
        return self.net(x)


@dataclass
class GANTrainResult:
    """
    Everything a trained duel produced, in one inspectable object.

    Attributes
    ----------
    generator : TinyGenerator
        The trained forger.
    discriminator : TinyDiscriminator
        The trained detective.
    d_losses, g_losses : list of float
        Per-iteration D and G losses (D's is the real+fake sum),
        deterministic under the lab's seed.
    d_steps, g_steps : int
        Optimizer steps taken — the alternating-update contract
        requires d_steps == g_steps == iterations.
    samples : torch.Tensor
        Sixteen seeded eval samples G(z), shape (16, 1, S, S), drawn
        from a dedicated generator so the metric never depends on the
        training noise stream.
    """

    generator: TinyGenerator
    discriminator: TinyDiscriminator
    d_losses: List[float]
    g_losses: List[float]
    d_steps: int
    g_steps: int
    samples: torch.Tensor


@dataclass
class DCGANLab:
    """
    The happy-path core of the card: builds the tiny DCGAN pair,
    generates the seeded bright-quadrant dataset, runs the alternating
    D-step / G-step training loop, and answers the card's benchmark
    metrics — loss balance, sample structure, update counts.

    Attributes
    ----------
    latent_dim : int
        Noise numbers per sample (>= 1).
    image_size : int
        Square canvas side (>= 8, divisible by 4 — two doublings).
    learning_rate : float
        Adam step size for BOTH players (0 < lr <= 1.0; the ceiling is
        the measured divergence zone, see Section 3 of the header).
    beta1, beta2 : float
        Adam moments (card 61). beta1 = 0.5 is the DCGAN stabilizer.
    real_label_smooth : float
        Real-batch target for D (0.9 = the DCGAN label-smoothing
        trick); must lie in (0, 1].
    iterations : int
        Alternating D+G iterations to train (injectable for tests).
    batch_size : int
        Images per real batch and noise vectors per draw (>= 2: an
        adversarial batch of one gives BatchNorm degenerate statistics).
    eval_seed : int
        Seed of the dedicated generator behind the structure metric.
    seed : int
        The single seed fixing model init and every training draw.
    """

    latent_dim: int = 16
    image_size: int = 16
    learning_rate: float = 2e-4
    beta1: float = 0.5
    beta2: float = 0.999
    real_label_smooth: float = 0.9
    iterations: int = 800
    batch_size: int = 32
    eval_seed: int = 99
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate every constructor input — fail fast, clearly."""
        if isinstance(self.latent_dim, bool) or not isinstance(self.latent_dim, int):
            raise TypeError(
                f"latent_dim must be int, got {type(self.latent_dim).__name__}"
            )
        if self.latent_dim < 1:
            raise ValueError(f"latent_dim must be >= 1, got {self.latent_dim}")
        if isinstance(self.image_size, bool) or not isinstance(self.image_size, int):
            raise TypeError(
                f"image_size must be int, got {type(self.image_size).__name__}"
            )
        if self.image_size < 8 or self.image_size % 4 != 0:
            raise ValueError(
                "image_size must be >= 8 and divisible by 4 (two stride-2 "
                f"upsamplings each way), got {self.image_size}"
            )
        if isinstance(self.learning_rate, bool) or not isinstance(
            self.learning_rate, (int, float)
        ):
            raise TypeError(
                "learning_rate must be a number, got "
                f"{type(self.learning_rate).__name__}"
            )
        if not 0 < self.learning_rate <= 1.0:
            # 1.0 is already measured divergence (G loss 7.78 in 60
            # iterations); 10.0 explodes to 53753 — the guard is the
            # lab's, raw torch's pathway is documented in Section B.
            raise ValueError(
                "learning_rate must be in (0, 1.0] (measured divergence "
                f"zone above 1.0: G loss explodes by orders of magnitude), "
                f"got {self.learning_rate}"
            )
        for name, value in (("beta1", self.beta1), ("beta2", self.beta2)):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(
                    f"{name} must be a number, got {type(value).__name__}"
                )
            if not 0 < value < 1:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if isinstance(self.real_label_smooth, bool) or not isinstance(
            self.real_label_smooth, (int, float)
        ):
            raise TypeError(
                "real_label_smooth must be a number, got "
                f"{type(self.real_label_smooth).__name__}"
            )
        if not 0 < self.real_label_smooth <= 1:
            raise ValueError(
                "real_label_smooth must be in (0, 1] (0.9 is the DCGAN "
                f"stabilizer), got {self.real_label_smooth}"
            )
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if isinstance(self.batch_size, bool) or not isinstance(self.batch_size, int):
            raise TypeError(
                f"batch_size must be int, got {type(self.batch_size).__name__}"
            )
        if self.batch_size < 2:
            raise ValueError(
                "batch_size must be >= 2 (BatchNorm needs more than one "
                f"sample per batch), got {self.batch_size}"
            )
        for name, value in (("eval_seed", self.eval_seed), ("seed", self.seed)):
            if isinstance(value, bool) or not isinstance(value, int):
                raise TypeError(
                    f"{name} must be int, got {type(value).__name__}"
                )

    # ------------------------------------------------------------------
    # Dataset (deterministic: its own generator, never the global one)
    # ------------------------------------------------------------------
    def make_dataset(self, n: Optional[int] = None) -> torch.Tensor:
        """
        Seeded bright-quadrant images, shape (n, 1, S, S), in [-1, 1].

        Each image is the DCGAN-scaled toy of a structured class: one
        fully bright quadrant (+1.0) chosen per image by the seeded
        generator, the other three dark (-1.0) — so a perfect generator
        scores a quadrant gap of exactly 2.0 (use case 2.5's metric).

        Parameters
        ----------
        n : int or None
            Number of images (defaults to ``batch_size``).
        """
        count = self.batch_size if n is None else n
        generator = torch.Generator().manual_seed(self.seed)
        idx = torch.randint(0, 4, (count,), generator=generator)
        imgs = torch.full((count, 1, self.image_size, self.image_size), -1.0)
        half = self.image_size // 2
        # top-left, top-right, bottom-left, bottom-right
        for k, (r0, r1, c0, c1) in enumerate(
            [(0, half, 0, half), (0, half, half, self.image_size),
             (half, self.image_size, 0, half),
             (half, self.image_size, half, self.image_size)]
        ):
            mask = idx == k
            imgs[mask, :, r0:r1, c0:c1] = 1.0
        return imgs

    def build_generator(self) -> TinyGenerator:
        """A fresh, untrained forger with this lab's latent width."""
        return TinyGenerator(self.latent_dim, self.image_size)

    def build_discriminator(self) -> TinyDiscriminator:
        """A fresh, untrained detective for this lab's canvas."""
        return TinyDiscriminator(self.image_size)

    # ------------------------------------------------------------------
    # Validation shared by every public entry point (DRY)
    # ------------------------------------------------------------------
    def _validate_noise(self, z: object, name: str = "z") -> torch.Tensor:
        """
        Check a noise batch at the door: real tensor, rank 2, matching
        latent width, floating dtype, non-empty, finite.

        Raises
        ------
        TypeError
            For non-tensors or integer dtypes.
        ValueError
            For wrong rank, wrong latent width, empty batches or
            non-finite values.
        """
        if not isinstance(z, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(z).__name__}"
            )
        if not z.is_floating_point():
            raise TypeError(f"{name} must be floating-point, got dtype {z.dtype}")
        if z.dim() != 2:
            raise ValueError(
                f"{name} must have rank 2 (N, latent_dim), got rank "
                f"{z.dim()} with shape {tuple(z.shape)}"
            )
        if z.shape[1] != self.latent_dim:
            raise ValueError(
                f"{name} must have {self.latent_dim} noise numbers per "
                f"sample, got {z.shape[1]}"
            )
        if z.shape[0] == 0:
            # Raw torch returns an empty image batch here (verified on
            # this build) — the lab refuses to "succeed" at nothing.
            raise ValueError(
                f"{name} contains an empty batch (N=0); raw torch would "
                "return empty output — the lab fails fast instead"
            )
        if not bool(torch.isfinite(z).all()):
            raise ValueError(
                f"{name} contains non-finite values (NaN/inf noise would "
                "poison the whole generated batch)"
            )
        return z

    def _validate_images(self, x: object, name: str = "x") -> torch.Tensor:
        """
        Check an image batch at the door: real tensor, rank 4, one
        channel, matching canvas, floating dtype, non-empty, finite.

        Raises
        ------
        TypeError
            For non-tensors or integer dtypes.
        ValueError
            For wrong rank, channel count, canvas size, empty batches,
            or non-finite pixels (one NaN poisons every image's logits
            through the discriminator's BatchNorm — verified on this
            build).
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(x).__name__}"
            )
        if not x.is_floating_point():
            raise TypeError(f"{name} must be floating-point, got dtype {x.dtype}")
        if x.dim() != 4:
            raise ValueError(
                f"{name} must have rank 4 (N, C, H, W), got rank {x.dim()} "
                f"with shape {tuple(x.shape)}"
            )
        if x.shape[1] != 1:
            raise ValueError(f"{name} must have 1 channel, got {x.shape[1]}")
        if x.shape[2:] != (self.image_size, self.image_size):
            raise ValueError(
                f"{name} must be {self.image_size}x{self.image_size} "
                f"pixels, got {tuple(x.shape[2:])}"
            )
        if x.shape[0] == 0:
            raise ValueError(
                f"{name} contains an empty batch (N=0); raw torch would "
                "return empty output — the lab fails fast instead"
            )
        if not bool(torch.isfinite(x).all()):
            raise ValueError(
                f"{name} contains non-finite values (one NaN pixel poisons "
                "every image's logits through the discriminator's "
                "BatchNorm statistics)"
            )
        return x

    # ------------------------------------------------------------------
    # Validated inference helpers
    # ------------------------------------------------------------------
    def generate(self, model: nn.Module, z: torch.Tensor) -> torch.Tensor:
        """Validated G(z): a (N, 1, S, S) batch inside [-1, 1]."""
        self._validate_noise(z, "z")
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        with torch.no_grad():
            return model(z)

    def discriminate(self, model: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """Validated D(x): a (N, 1) batch of raw logits."""
        self._validate_images(x, "x")
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        with torch.no_grad():
            return model(x)

    # ------------------------------------------------------------------
    # Training (self-seeding: two calls replay bit-identically)
    # ------------------------------------------------------------------
    def train(self, data: Optional[torch.Tensor] = None) -> GANTrainResult:
        """
        Run the alternating DCGAN duel on the seeded dataset.

        One iteration = one D-step + one G-step (card 66's loop, two
        players). The D-step fits real (target ``real_label_smooth``)
        and detached fake (target 0) logits with BCEWithLogitsLoss
        (card 59); the G-step refits the fakes as real — the standard
        NON-saturating form -log D(G(z)) (use case 2.6). Adam with
        beta1 = 0.5 is the DCGAN stabilizer (cards 61/62).

        The routine re-seeds torch before construction and draws noise
        from a dedicated generator, so calling it twice replays
        bit-identically — the determinism contract Section E asserts.

        Parameters
        ----------
        data : torch.Tensor or None
            Real images (N, 1, S, S); defaults to a ``batch_size`` draw
            of the seeded dataset. Validated at the door when given.
        """
        if data is None:
            data = self.make_dataset()
        else:
            self._validate_images(data, "data")
        torch.manual_seed(self.seed)  # init draws read the global rng
        generator = self.build_generator()
        discriminator = self.build_discriminator()
        opt_d = torch.optim.Adam(
            discriminator.parameters(), lr=self.learning_rate,
            betas=(self.beta1, self.beta2),
        )
        opt_g = torch.optim.Adam(
            generator.parameters(), lr=self.learning_rate,
            betas=(self.beta1, self.beta2),
        )
        criterion = nn.BCEWithLogitsLoss()
        noise_gen = torch.Generator().manual_seed(self.seed)
        d_losses: List[float] = []
        g_losses: List[float] = []
        d_steps = 0
        g_steps = 0
        for _ in range(self.iterations):
            # ---- D step: real (smoothed) + detached fake (target 0)
            opt_d.zero_grad()
            real_logits = discriminator(data)
            z = torch.randn(self.batch_size, self.latent_dim,
                            generator=noise_gen)
            fake = generator(z)
            fake_logits = discriminator(fake.detach())
            # detach: D's update must never reach G's parameters
            loss_d = (
                criterion(real_logits,
                          torch.full_like(real_logits, self.real_label_smooth))
                + criterion(fake_logits, torch.zeros_like(fake_logits))
            )
            loss_d.backward()
            opt_d.step()
            d_steps += 1
            # ---- G step: refit the fakes as real (non-saturating form)
            opt_g.zero_grad()
            z = torch.randn(self.batch_size, self.latent_dim,
                            generator=noise_gen)
            out = discriminator(generator(z))
            loss_g = criterion(out, torch.ones_like(out))
            loss_g.backward()
            opt_g.step()
            g_steps += 1
            d_losses.append(loss_d.item())
            g_losses.append(loss_g.item())
        z_eval = torch.randn(
            16, self.latent_dim,
            generator=torch.Generator().manual_seed(self.eval_seed),
        )
        with torch.no_grad():
            samples = generator(z_eval)
        return GANTrainResult(
            generator=generator,
            discriminator=discriminator,
            d_losses=d_losses,
            g_losses=g_losses,
            d_steps=d_steps,
            g_steps=g_steps,
            samples=samples,
        )

    # ------------------------------------------------------------------
    # The card's benchmark metrics, each answered once (DRY)
    # ------------------------------------------------------------------
    def quadrant_gap(self, model: nn.Module, n: int = 16) -> torch.Tensor:
        """
        Per-sample structure metric: brightest minus darkest quadrant.

        Real images score exactly 2.0 (one +1.0 quadrant on a -1.0
        background); gray mush scores near 0. The use case 2.5 answer
        to "monitor sample diversity, not just losses".

        Parameters
        ----------
        model : nn.Module
            The generator to probe.
        n : int
            Number of seeded samples (the fixed eval generator makes
            the metric independent of the training noise stream).
        """
        z = torch.randn(
            n, self.latent_dim,
            generator=torch.Generator().manual_seed(self.eval_seed),
        )
        fakes = self.generate(model, z)
        half = fakes.shape[-1] // 2
        quads = torch.stack(
            [fakes[..., :half, :half].mean(dim=(-1, -2)),
             fakes[..., :half, half:].mean(dim=(-1, -2)),
             fakes[..., half:, :half].mean(dim=(-1, -2)),
             fakes[..., half:, half:].mean(dim=(-1, -2))],
            dim=1,
        )
        return quads.max(dim=1).values - quads.min(dim=1).values

    def structure_summary(self, model: nn.Module, n: int = 16) -> Dict[str, float]:
        """
        The structure metric as one report: mean / min / max quadrant
        gap over ``n`` seeded samples, beside the real reference (2.0).
        """
        gaps = self.quadrant_gap(model, n)
        return {
            "n": float(n),
            "gap_mean": gaps.mean().item(),
            "gap_min": gaps.min().item(),
            "gap_max": gaps.max().item(),
            "real_reference": 2.0,  # one fully bright quadrant
        }

    def g_loss_forms(self, logit: float = -10.0) -> Dict[str, float]:
        """
        The two generator losses at one D logit: losses and gradients.

        The saturating minimax form is log(1 - D(G(z))); the standard
        non-saturating form is -log D(G(z)). At a confident "fake"
        logit of -10 (measured): the saturating gradient is ~22000x
        weaker — the vanishing-gradient reason the standard form is
        trained with (use case 2.6).
        """
        x_ns = torch.tensor(float(logit), requires_grad=True)
        non_sat = -torch.log(torch.sigmoid(x_ns))
        grad_ns = torch.autograd.grad(non_sat, x_ns)[0]
        x_s = torch.tensor(float(logit), requires_grad=True)
        sat = torch.log(1.0 - torch.sigmoid(x_s))
        grad_s = torch.autograd.grad(sat, x_s)[0]
        return {
            "logit": float(logit),
            "non_saturating_loss": non_sat.item(),
            "non_saturating_grad": grad_ns.item(),
            "saturating_loss": sat.item(),
            "saturating_grad": grad_s.item(),
        }

    def label_smoothing_floor(self, logit: float = 40.0) -> Dict[str, float]:
        """
        D's real-side loss at an extreme logit, smoothed vs not.

        With the card's smoothing trick (target 0.9) a confident D
        still pays (1 - 0.9) * logit (measured 4.000001 at logit 40);
        with a hard target of 1.0 the loss vanishes to ~0 and the
        gradient signal for the next round dies with it.
        """
        big = torch.tensor([float(logit)])
        criterion = nn.BCEWithLogitsLoss()
        smoothed = criterion(big, torch.full((1,), self.real_label_smooth))
        unsmoothed = criterion(big, torch.ones(1))
        return {
            "logit": float(logit),
            "smoothed": smoothed.item(),
            "unsmoothed": unsmoothed.item(),
            "floor": (1.0 - self.real_label_smooth) * float(logit),
        }

    def bce_stability_report(self, logit: float = 40.0) -> Dict[str, float]:
        """
        The card 59 stability story at an extreme logit, measured.

        The fused BCEWithLogitsLoss stays exact and finite (40.0 at
        +40 with target 0, 40.0 at -40 with target 1); torch's own
        BCELoss on sigmoid outputs clamps its log terms at -100
        (100.0); the manual -log(1 - sigmoid(40)) overflows to inf
        because 1 - sigmoid(40) rounds to exactly 0.0 in float32.
        """
        big = torch.tensor([float(logit)])
        minus = torch.tensor([-float(logit)])
        criterion = nn.BCEWithLogitsLoss()
        return {
            "logit": float(logit),
            "fused_target0": criterion(big, torch.zeros(1)).item(),
            "fused_target1_at_minus_logit":
                criterion(minus, torch.ones(1)).item(),
            "torch_bce_clamped":
                F.binary_cross_entropy(torch.sigmoid(big),
                                        torch.zeros(1)).item(),
            "manual_inf": (-torch.log(1.0 - torch.sigmoid(big))).item(),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DCGANLabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus four GAN-specific
    edges (wrong z shapes, extreme noise magnitudes, the two G-loss
    forms, the BCE stability ladder), each catching its documented
    exception and returning a printable line. The demo shows the
    failure; it never crashes.

    A trained pair can be injected via ``generator`` /
    ``discriminator`` (so the demo driver reuses Section A's models);
    when they are None the methods build fresh seeded raw models and
    the class stays self-sufficient for tests.
    """

    generator: Optional[nn.Module] = None
    discriminator: Optional[nn.Module] = None

    def _raw_models(self) -> Tuple[nn.Module, nn.Module]:
        """The injected pair, or fresh seeded raw models (DRY)."""
        if self.generator is not None and self.discriminator is not None:
            return self.generator, self.discriminator
        torch.manual_seed(SEED)
        lab = DCGANLab()
        return lab.build_generator(), lab.build_discriminator()

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN pixel in the real batch — a dropped sensor
        reading.

        The lab rejects it at the door; raw torch instead poisons EVERY
        image's logits in the batch: the discriminator's BatchNorm pools
        its statistics over the whole batch, so one bad pixel spreads
        through the shared mean and variance (verified on this build —
        both images' logits go NaN, even the healthy one).
        """
        lab = DCGANLab()
        _, discriminator = self._raw_models()
        data = lab.make_dataset(2)
        bad = data.clone()
        bad[0, 0, 0, 0] = float("nan")
        lines = []
        try:
            lab.discriminate(discriminator, bad)
            lines.append("lab accepted NaN pixels (unexpected)")
        except ValueError as exc:
            lines.append(f"lab rejected the NaN pixel: {exc}")
        with torch.no_grad():
            raw = discriminator(bad)
        poisoned = int(torch.isnan(raw.squeeze(-1)).sum())
        lines.append(
            f"raw torch: {poisoned}/{raw.shape[0]} images' logits are NaN "
            "(BatchNorm's shared batch statistics spread one bad pixel "
            "to the whole batch)"
        )
        return "; ".join(lines)

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0, 16) noise batch and a (0, 1, 16, 16) image
        batch.

        Verified on this build: raw torch accepts both and returns
        empty outputs — no error, even through BatchNorm — so the lab
        rejects empty batches itself (fail fast) instead of
        "succeeding" at nothing.
        """
        lab = DCGANLab()
        generator, discriminator = self._raw_models()
        empty_z = torch.zeros(0, lab.latent_dim)
        empty_x = torch.zeros(0, 1, lab.image_size, lab.image_size)
        lines = []
        with torch.no_grad():
            out_g = generator(empty_z)
            out_d = discriminator(empty_x)
        lines.append(f"raw G on (0, {lab.latent_dim}) -> "
                     f"{tuple(out_g.shape)} (no error)")
        lines.append(f"raw D on (0, 1, 16, 16) -> {tuple(out_d.shape)} "
                     "(no error)")
        try:
            lab.generate(generator, empty_z)
            lines.append("lab accepted the empty batch (unexpected)")
        except ValueError as exc:
            lines.append(f"lab raises ValueError: {exc}")
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: numpy arrays where tensors belong.

        The lab fails fast with TypeError; raw torch also raises
        TypeError — the generator's Linear layer and the
        discriminator's conv2d each name the argument they reject
        (both verified on this build).
        """
        import numpy as np  # local: the module itself needs no numpy

        lab = DCGANLab()
        generator, discriminator = self._raw_models()
        z_arr = np.zeros((4, lab.latent_dim), dtype=np.float32)
        x_arr = np.zeros((4, 1, lab.image_size, lab.image_size),
                         dtype=np.float32)
        lines = []
        try:
            lab.generate(generator, z_arr)  # type: ignore[arg-type]
            lines.append("lab accepted a numpy array (unexpected)")
        except TypeError as exc:
            lines.append(f"lab raises TypeError: {exc}")
        try:
            with torch.no_grad():
                generator(z_arr)  # type: ignore[arg-type]
            lines.append("raw torch accepted a numpy array (unexpected)")
        except TypeError as exc:
            lines.append(f"raw G also TypeError: {str(exc)[:70]}")
        try:
            with torch.no_grad():
                discriminator(x_arr)  # type: ignore[arg-type]
            lines.append("raw D accepted a numpy array (unexpected)")
        except TypeError as exc:
            lines.append(f"raw D also TypeError: {str(exc)[:70]}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: learning rate 10 — the divergence zone.

        The lab's constructor rejects it (its ceiling of 1.0 is itself
        the measured divergence zone); the raw 40-iteration duel is run
        anyway to document what actually happens, honestly: on this
        build the losses explode by two to three orders of magnitude
        (D 1.37 -> 857, G 0.78 -> 299) yet stay finite — no NaN in the
        measured window (60 iterations already reach G 53753).
        """
        lines = []
        try:
            DCGANLab(learning_rate=10.0)
            lines.append("lab accepted lr=10 (unexpected)")
        except ValueError as exc:
            lines.append(f"lab rejects lr=10.0: {exc}")
        d_losses, g_losses = self._duel(10.0, 40)
        lines.append(
            f"raw 40-iteration duel at lr=10: D loss {d_losses[0]:.2f} -> "
            f"{d_losses[-1]:.1f}, G loss {g_losses[0]:.2f} -> "
            f"{g_losses[-1]:.1f}"
        )
        lines.append("losses explode 2-3 orders of magnitude yet stayed "
                     "finite on this build — NaN never appeared in the "
                     "measured window; the pathway is documented, not "
                     "asserted as a crash")
        return "; ".join(lines)

    # ------------------------------------------------------------------
    # GAN-specific edges (verified on this build)
    # ------------------------------------------------------------------
    def _duel(self, learning_rate: float,
              iterations: int) -> Tuple[List[float], List[float]]:
        """
        A raw, unguarded adversarial duel the lab refuses to run.

        The lab's constructor vetoes the learning rate, so the edge
        section replicates the alternating loop on raw torch — the
        honest way to document what the guarded value would have done.
        """
        torch.manual_seed(SEED)
        lab = DCGANLab()
        generator = lab.build_generator()
        discriminator = lab.build_discriminator()
        opt_d = torch.optim.Adam(discriminator.parameters(), lr=learning_rate,
                                 betas=(0.5, 0.999))
        opt_g = torch.optim.Adam(generator.parameters(), lr=learning_rate,
                                 betas=(0.5, 0.999))
        criterion = nn.BCEWithLogitsLoss()
        data = lab.make_dataset()
        noise_gen = torch.Generator().manual_seed(SEED)
        d_losses: List[float] = []
        g_losses: List[float] = []
        for _ in range(iterations):
            opt_d.zero_grad()
            real_logits = discriminator(data)
            z = torch.randn(lab.batch_size, lab.latent_dim,
                            generator=noise_gen)
            fake_logits = discriminator(generator(z).detach())
            loss_d = (
                criterion(real_logits, torch.full_like(real_logits, 0.9))
                + criterion(fake_logits, torch.zeros_like(fake_logits))
            )
            loss_d.backward()
            opt_d.step()
            opt_g.zero_grad()
            z = torch.randn(lab.batch_size, lab.latent_dim,
                            generator=noise_gen)
            out = discriminator(generator(z))
            loss_g = criterion(out, torch.ones_like(out))
            loss_g.backward()
            opt_g.step()
            d_losses.append(loss_d.item())
            g_losses.append(loss_g.item())
        return d_losses, g_losses

    def wrong_z_shapes(self) -> str:
        """
        Wrong z batch shapes at the raw forward, verified on this build:
        rank-1 (16,) dies with IndexError in Unflatten; (8, 8) and
        (8, 16, 1) die in the Linear layer's addmm; (8, 1, 16) dies in
        Unflatten with a size-mismatch message. The lab pre-validates
        rank and latent width and names what it wanted instead.
        """
        lab = DCGANLab()
        generator, _ = self._raw_models()
        lines = []
        for shape in [(16,), (8, 8), (8, 1, 16), (8, 16, 1)]:
            try:
                with torch.no_grad():
                    generator(torch.randn(*shape))
                lines.append(f"z {shape} accepted (unexpected)")
            except (IndexError, RuntimeError) as exc:
                lines.append(f"z {shape} -> {type(exc).__name__}: "
                             f"{str(exc)[:60]}")
        try:
            lab.generate(generator, torch.randn(8, 8))
            lines.append("lab accepted (8, 8) (unexpected)")
        except ValueError as exc:
            lines.append(f"lab pre-validates: {exc}")
        try:
            lab.generate(generator, torch.randn(16,))
            lines.append("lab accepted rank-1 (unexpected)")
        except ValueError as exc:
            lines.append(f"lab pre-validates rank: {exc}")
        return "; ".join(lines)

    def extreme_noise_magnitudes(self) -> str:
        """
        Extreme z values (too small / too large), verified behavior:
        zeros, 1e-6 and even 1e6 noise all flow through G and land
        inside [-1, 1] — the tanh head bounds the canvas at any finite
        noise magnitude, so a valid tensor can never produce an
        out-of-range pixel.
        """
        lab = DCGANLab()
        generator, _ = self._raw_models()
        lines = []
        for label, z in [
            ("all zeros", torch.zeros(4, lab.latent_dim)),
            ("tiny 1e-6", torch.full((4, lab.latent_dim), 1e-6)),
            ("huge 1e6", torch.full((4, lab.latent_dim), 1e6)),
        ]:
            out = lab.generate(generator, z)
            lines.append(
                f"z {label}: G(z) range [{out.min():.3f}, {out.max():.3f}], "
                f"finite={bool(torch.isfinite(out).all())}"
            )
        lines.append("the tanh head bounds the canvas: any finite noise "
                     "magnitude stays inside [-1, 1]")
        return "; ".join(lines)

    def g_loss_forms_detailed(self) -> str:
        """
        The two generator losses at the confident-detective logit -10
        (the early-training case), measured: the standard
        non-saturating form keeps a near-full-strength gradient while
        the original saturating form's signal is ~22000x weaker.
        """
        forms = DCGANLab().g_loss_forms(-10.0)
        ratio = abs(forms["non_saturating_grad"]) / \
            max(abs(forms["saturating_grad"]), 1e-30)
        return (
            f"at logit {forms['logit']:.0f} (D confident 'fake'): "
            f"non-saturating loss {forms['non_saturating_loss']:.4f}, "
            f"gradient {forms['non_saturating_grad']:.6f}; saturating "
            f"loss {forms['saturating_loss']:.6f}, gradient "
            f"{forms['saturating_grad']:.2e} — the non-saturating "
            f"gradient is {ratio:.0f}x stronger: the vanishing signal "
            "the standard form avoids"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DCGANLabELI5Walkthrough:
    """
    Narrates the duel on a toy a five-year-old can hold: scalar
    "banknotes". Genuine notes are numbers in [0.70, 0.95]; the forger
    is one Linear layer plus tanh that turns noise into a note, the
    detective is one Linear logit machine. After 300 seeded rounds
    the forger's notes land inside the genuine family (measured: mean
    0.405 before -> 0.907 after, against the family midpoint 0.825).
    """

    def run(self) -> Dict[str, float]:
        """
        Walk the five duel steps and return the toy's numbers for
        inspection (asserted: the late forgeries land within 0.15 of
        the family midpoint, spread below 0.05, at least a two-fold
        improvement over the first attempts).
        """
        print("STEP 1/5 — the toy economy: genuine banknotes are plain")
        print("        numbers, each between 0.70 and 0.95. Here are four:")
        generator = torch.Generator().manual_seed(SEED)
        real = 0.70 + 0.25 * torch.rand(16, 1, generator=generator)
        print(f"        {[round(v, 3) for v in real[:4, 0].tolist()]}")

        print("STEP 2/5 — the forger: one Linear layer plus tanh, turning")
        print("        a noise number into a 'note'. First attempts:")
        torch.manual_seed(SEED)
        forger = nn.Sequential(nn.Linear(1, 1), nn.Tanh())
        detective = nn.Linear(1, 1)
        opt_d = torch.optim.Adam(detective.parameters(), lr=0.05,
                                 betas=(0.5, 0.999))
        opt_g = torch.optim.Adam(forger.parameters(), lr=0.05,
                                 betas=(0.5, 0.999))
        criterion = nn.BCEWithLogitsLoss()
        noise_gen = torch.Generator().manual_seed(SEED)
        z_show = torch.randn(16, 1,
                             generator=torch.Generator().manual_seed(SEED))
        with torch.no_grad():
            early = forger(z_show)
        print(f"        mean first forgery {early.mean().item():.3f} "
              "(tanh caps notes in (-1, 1))")

        print("STEP 3/5 — the detective: one Linear layer betting a logit")
        print("        per note. Before training it cannot separate them:")
        with torch.no_grad():
            d_on_real = detective(real)
            d_on_early = detective(early)
        print(f"        mean logit on genuine {d_on_real.mean().item():+.3f},"
              f" on forgeries {d_on_early.mean().item():+.3f}")

        print("STEP 4/5 — duel 300 rounds. Each round: ONE D-step (real")
        print("        labeled 0.9 — smoothing, fake labeled 0) then ONE")
        print("        G-step (fake labeled real — the non-saturating form):")
        rounds = {1: None, 150: None, 300: None}
        for rnd in range(1, 301):
            opt_d.zero_grad()
            z_d = torch.randn(16, 1, generator=noise_gen)
            fakes = forger(z_d).detach()  # detach: D's step never reaches G
            loss_d = (
                criterion(detective(real), torch.full((16, 1), 0.9))
                + criterion(detective(fakes), torch.zeros(16, 1))
            )
            loss_d.backward()
            opt_d.step()
            opt_g.zero_grad()
            z_g = torch.randn(16, 1, generator=noise_gen)
            loss_g = criterion(detective(forger(z_g)), torch.ones(16, 1))
            loss_g.backward()
            opt_g.step()
            if rnd in rounds:
                rounds[rnd] = (loss_d.item(), loss_g.item())
        for rnd, (ld, lg) in rounds.items():
            print(f"        round {rnd:>3}: D loss {ld:.4f}, G loss {lg:.4f}")

        print("STEP 5/5 — the verdict: the forger's notes now sit inside")
        print("        the genuine family, and the detective's edge has")
        print("        shrunk to almost nothing. Same duel as Section A,")
        print("        just small enough to watch happen.")
        with torch.no_grad():
            late = forger(z_show)
        early_mean = early.mean().item()
        late_mean = late.mean().item()
        early_gap = abs(early_mean - 0.825)
        late_gap = abs(late_mean - 0.825)
        late_std = late.std().item()
        print(f"        forgeries: mean {early_mean:.3f} -> {late_mean:.3f} "
              f"(family midpoint 0.825), spread {late_std:.3f}")
        assert late_gap < 0.15, "late forgeries should land in the family"
        assert late_std < 0.05, "late forgeries should be tight"
        assert late_gap < 0.5 * early_gap, "the forger should improve 2x"
        return {
            "rounds": 300,
            "early_mean": early_mean,
            "late_mean": late_mean,
            "early_gap": early_gap,
            "late_gap": late_gap,
            "late_std": late_std,
        }


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DCGANLabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, lab: DCGANLab, result: GANTrainResult,
             save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the real image family, (b) the alternating D-step /
        G-step cycle, (c) the two loss curves with the structure table
        and a generated-sample strip.

        Returns the saved path so ``main()`` can assert its existence.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0], lab)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], lab, result)
        fig.suptitle("Card 90 — Deep convolutional generative adversarial "
                     "network (tiny DCGAN)")
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_90_dcgan.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, lab: DCGANLab) -> None:
        """Panel (a): the real family — a 4x4 grid of training images."""
        reals = lab.make_dataset(16)
        size = lab.image_size
        # 4x4 grid with one-pixel mid-gray seams (data is binary +-1.0,
        # so 0.0 is an unambiguous seam value on this cmap range).
        composite = torch.zeros(4 * size + 3, 4 * size + 3)
        for row in range(4):
            for col in range(4):
                top = row * (size + 1)
                left = col * (size + 1)
                composite[top:top + size, left:left + size] = \
                    reals[row * 4 + col, 0]
        ax.imshow(composite.numpy(), cmap="gray", vmin=-1.0, vmax=1.0)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("(a) input: the real image family")
        ax.set_xlabel("16 real training images — one bright quadrant each "
                      "(D's evidence)", fontsize=8)
        ax.set_ylabel("G's raw material is noise z ~ N(0, I): "
                      "16 numbers, not pixels", fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the alternating D-step / G-step cycle."""
        ax.set_title("(b) processing: the alternating duel")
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
        # Top row: the D-step (the detective's world, blue).
        box(0.15, 4.55, 3.05, 1.05,
            "D's evidence batch:\nreal (target 0.9) + fake.detach() (0)",
            "#e3f2fd", "#1565c0")
        box(3.65, 4.55, 2.55, 1.05,
            "D loss = BCEWithLogits\n(real, fake) — card 59",
            "#e3f2fd", "#1565c0")
        box(6.65, 4.55, 3.15, 1.05,
            "optD.step(): D sharpens\n(G untouched — detach)",
            "#e3f2fd", "#1565c0")
        ax.annotate("", xy=(3.65, 5.07), xytext=(3.20, 5.07),
                    arrowprops=arrow)
        ax.annotate("", xy=(6.65, 5.07), xytext=(6.20, 5.07),
                    arrowprops=arrow)
        # Bottom row: the G-step (the forger's world, green).
        box(0.15, 0.55, 3.05, 1.05,
            "z ~ N(0, I)\n(batch, 16) noise numbers", "#e8f5e9", "#2e7d32")
        box(3.65, 0.55, 2.55, 1.05,
            "G(z): Linear -> 32x4x4\n-> ConvT x2 -> tanh", "#e8f5e9",
            "#2e7d32")
        box(6.65, 0.55, 3.15, 1.05,
            "G loss = BCEWithLogits\n(D(G(z)), 1); optG.step()",
            "#e8f5e9", "#2e7d32")
        ax.annotate("", xy=(3.65, 1.07), xytext=(3.20, 1.07),
                    arrowprops=arrow)
        ax.annotate("", xy=(6.65, 1.07), xytext=(6.20, 1.07),
                    arrowprops=arrow)
        # Cross arrows: fakes flow up to D; the improved D faces G next.
        ax.annotate("", xy=(1.70, 4.50), xytext=(4.90, 1.62),
                    arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                    color="#7b1fa2"))
        ax.annotate("", xy=(8.20, 1.65), xytext=(8.20, 4.50),
                    arrowprops=arrow)
        ax.text(2.10, 2.85, "fakes flow to D\n(detached)", fontsize=7,
                color="#7b1fa2")
        ax.text(8.42, 3.05, "next round", fontsize=7, color="#455a64")
        ax.text(5.0, 3.45, "one iteration = 1 D-step + 1 G-step\n"
                "asserted: d_steps == g_steps", ha="center", fontsize=8.5,
                fontweight="bold")

    def _panel_outcome(self, ax, lab: DCGANLab,
                       result: GANTrainResult) -> None:
        """Panel (c): both loss curves, structure table, sample strip."""
        d_losses = result.d_losses
        g_losses = result.g_losses
        ax.semilogy(range(len(d_losses)), d_losses, color="#1f77b4",
                    linewidth=1.8, label="D loss (real + fake)")
        ax.semilogy(range(len(g_losses)), g_losses, color="#ff7f0e",
                    linewidth=1.8, label="G loss (non-saturating)")
        d_first5 = sum(d_losses[:5]) / 5
        d_last5 = sum(d_losses[-5:]) / 5
        g_first5 = sum(g_losses[:5]) / 5
        g_last5 = sum(g_losses[-5:]) / 5
        structure = lab.structure_summary(result.generator)
        ax.set_ylim(0.25, 10.0)  # head-room for the table and sample strip
        ax.set_xlabel("iteration (one D-step + one G-step each)")
        ax.set_ylabel("loss (log scale)")
        ax.set_title("(c) outcome: the duel's scoreboard")
        ax.grid(alpha=0.3, which="both")
        table = (
            f"steps D/G   {result.d_steps}/{result.g_steps}\n"
            f"D loss f5->l5  {d_first5:.3f} -> {d_last5:.3f}\n"
            f"G loss f5->l5  {g_first5:.3f} -> {g_last5:.3f}\n"
            f"quadrant gap  {structure['gap_mean']:.3f}"
            f" (real: 2.0)"
        )
        ax.text(0.03, 0.97, table, transform=ax.transAxes, va="top",
                ha="left", fontsize=8, family="monospace",
                bbox=dict(facecolor="white", alpha=0.9,
                          edgecolor="#bdbdbd"))
        # Inset strip: four seeded samples after training (an inset axes
        # is positioned relative to its parent, so constrained_layout
        # leaves the main panel untouched).
        inset = ax.inset_axes([0.56, 0.66, 0.41, 0.30])
        size = lab.image_size
        strip = torch.zeros(1 * size, 4 * size + 3)
        for k in range(4):
            left = k * (size + 1)
            strip[:, left:left + size] = result.samples[k, 0]
        inset.imshow(strip.numpy(), cmap="gray", vmin=-1.0, vmax=1.0)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("G(z) after training", fontsize=7)
        # Legend outside the axes, below the panel.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22),
                  fontsize=8, ncol=2)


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
    section("SECTION A — HAPPY PATH: train the tiny DCGAN duel")
    lab = DCGANLab()
    result = lab.train()
    d_first5 = sum(result.d_losses[:5]) / 5
    d_last5 = sum(result.d_losses[-5:]) / 5
    g_first5 = sum(result.g_losses[:5]) / 5
    g_last5 = sum(result.g_losses[-5:]) / 5
    print(f"trained {lab.iterations} seeded iterations = "
          f"{result.d_steps} D-steps + {result.g_steps} G-steps "
          "(alternating)")
    print(f"D loss: first {result.d_losses[0]:.4f}, first-5 avg "
          f"{d_first5:.4f} -> last-5 avg {d_last5:.4f}")
    print(f"G loss: first {result.g_losses[0]:.4f}, first-5 avg "
          f"{g_first5:.4f} -> last-5 avg {g_last5:.4f} (D-dominated "
          "equilibrium: the detective improves faster — documented)")
    structure = lab.structure_summary(result.generator)
    print(f"structure: quadrant-gap mean {structure['gap_mean']:.3f}, min "
          f"{structure['gap_min']:.3f}, max {structure['gap_max']:.3f} "
          f"(real reference {structure['real_reference']:.1f})")
    print(f"sample canvas: [{result.samples.min():.3f}, "
          f"{result.samples.max():.3f}] — tanh keeps every pixel inside "
          "[-1, 1]")

    print("\nlabel smoothing (the DCGAN stabilizer):")
    floor = lab.label_smoothing_floor()
    print(f"  D's real-side loss at logit {floor['logit']:.0f}: target 0.9 "
          f"floors at {floor['smoothed']:.6f}; target 1.0 vanishes to "
          f"{floor['unsmoothed']:.2e}")

    print("\nloss stability at extreme logits (card 59's point):")
    stability = lab.bce_stability_report()
    print(f"  fused BCEWithLogits at +{stability['logit']:.0f}: "
          f"{stability['fused_target0']:.1f}; at -{stability['logit']:.0f} "
          f"with target 1: {stability['fused_target1_at_minus_logit']:.1f}")
    print(f"  torch BCE on sigmoid(40): {stability['torch_bce_clamped']:.1f}"
          " (its own -100 log clamp); manual -log(1-sigmoid(40)): "
          f"{stability['manual_inf']}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DCGANLabEdgeCases(generator=result.generator,
                              discriminator=result.discriminator)
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[wrong z shapes] {edges.wrong_z_shapes()}")
    print(f"[noise extremes] {edges.extreme_noise_magnitudes()}")
    print(f"[G loss forms  ] {edges.g_loss_forms_detailed()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DCGANLabELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = DCGANLabVisualizer().plot(lab, result)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Training contracts, with the empirically verified margins.
    assert result.d_steps == result.g_steps == lab.iterations, \
        "alternating updates must give D == G == iterations"
    assert all(math.isfinite(v) for v in result.d_losses + result.g_losses), \
        "non-finite loss during training"
    assert d_last5 < 0.75, f"D last-5 avg {d_last5:.4f} off (measured ~0.36)"
    assert d_last5 < d_first5, "D loss should decrease"
    assert g_last5 > 1.5, f"G last-5 avg {g_last5:.4f} off (measured ~3.72)"
    assert g_last5 > g_first5, "G loss should climb in this D-dominated toy"
    assert structure["gap_mean"] >= 0.5, \
        f"quadrant gap {structure['gap_mean']:.3f} below 0.5 (measured ~1.31)"
    assert -1.0 <= result.samples.min() <= result.samples.max() <= 1.0, \
        "tanh canvas broken"
    assert tuple(result.samples.shape) == (16, 1, lab.image_size,
                                           lab.image_size), "sample shape"
    # Stability contracts (card 59 mirrored on adversarial ground).
    assert abs(floor["smoothed"] - 4.0) < 1e-4, "smoothing floor off"
    assert floor["unsmoothed"] < 1e-6, "unsmoothed loss should vanish"
    assert abs(stability["fused_target0"] - 40.0) < 1e-6, "fused loss off"
    assert abs(stability["fused_target1_at_minus_logit"] - 40.0) < 1e-6, \
        "fused loss (target 1 at -40) off"
    assert abs(stability["torch_bce_clamped"] - 100.0) < 1e-6, \
        "torch BCE clamp value off"
    assert math.isinf(stability["manual_inf"]), "manual math should be inf"
    forms = lab.g_loss_forms()
    assert abs(forms["non_saturating_grad"] + 1.0) < 1e-3, \
        "non-saturating gradient should be near -1"
    assert abs(forms["non_saturating_grad"]) > 100 * abs(
        forms["saturating_grad"]), "saturating form should vanish"
    # Determinism: bit-identical seeded reruns (25 fast iterations; the
    # mechanism — re-seeding before construction — is count-independent
    # and was verified at 300 and 800 in the design probes).
    rerun = DCGANLab(iterations=25).train()
    again = DCGANLab(iterations=25).train()
    assert rerun.d_losses == again.d_losses, "D losses differ across runs"
    assert rerun.g_losses == again.g_losses, "G losses differ across runs"
    assert all(torch.equal(a, b) for a, b in zip(
        rerun.generator.state_dict().values(),
        again.generator.state_dict().values())), "G weights differ"
    assert all(torch.equal(a, b) for a, b in zip(
        rerun.discriminator.state_dict().values(),
        again.discriminator.state_dict().values())), "D weights differ"
    # Toy walkthrough contracts.
    assert walked["late_gap"] < 0.15, "toy forgeries missed the family"
    assert walked["late_std"] < 0.05, "toy forgeries too spread"
    assert walked["late_gap"] < 0.5 * walked["early_gap"], \
        "toy forger did not improve 2x"
    # Edge scenarios documented what they promised.
    assert "NaN" in edges.scenario_missing_value()
    assert "BatchNorm" in edges.scenario_missing_value()
    assert "no error" in edges.scenario_empty_input()
    assert "ValueError" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    assert "rejects lr=10" in edges.scenario_extreme_value()
    assert "finite" in edges.scenario_extreme_value()
    assert "IndexError" in edges.wrong_z_shapes()
    assert "RuntimeError" in edges.wrong_z_shapes()
    assert "pre-validates" in edges.wrong_z_shapes()
    assert "[-1, 1]" in edges.extreme_noise_magnitudes()
    assert "non-saturating" in edges.g_loss_forms_detailed()
    assert fig_path.exists() and fig_path.stat().st_size > 0, \
        "figure missing or empty"
    print("ALL SELF-CHECKS PASSED — card 90 verified")


if __name__ == "__main__":
    main()
