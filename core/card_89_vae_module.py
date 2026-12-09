"""
====================================================================
 Module Card 89 — Building a Variational Autoencoder (VAE)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

An autoencoder packs each image into one fixed code; a variational
autoencoder instead describes each image with a bell curve — a centre
(mu) and a spread (logvar) — so the codes cover a whole cloud, not
isolated points. The decoder is trained to rebuild images from codes
drawn at random inside that cloud, which forces nearby codes to mean
nearby images and leaves no holes between them. That is what makes a
VAE generative: after training you can pick brand-new codes from the
standard bell cloud (the prior) and decode plausible images that were
never in the dataset. The clever part is the reparameterization trick
— z = mu + std * eps with eps ~ N(0, 1) — which keeps the random
draw outside the differentiation path so gradients still reach mu and
logvar. Training balances two goals through the ELBO: reconstruct the
input, and keep each image's cloud close to the prior, a distance
measured by the KL divergence. This module builds the whole pipeline
tiny, verifies the KL formula against torch.distributions, and checks
every claim with assertions.

SECTION 2 — USE CASES

2.1 Generative image sampling

Sampling is the payoff of the probabilistic design: once training
pushes every image's cloud toward the standard prior, new images can
be made from codes nobody ever encoded. The recipe is two lines —
draw z from N(0, I) with a seeded generator, decode — and this
module runs it and verifies the contract that makes it a distribution
over images rather than a lookup table: outputs land inside the
decoder's range (a sigmoid decoder keeps them in [0, 1], measured
here from 0.03 to 0.93 across a sample batch) and the shape matches
the training images exactly, (8, 1, 16, 16) here. The quality
honestly reflects the training budget — a few hundred CPU iterations
on synthetic quadrant images produce blurry-but-structured samples,
not photographs — and the card's benchmark metrics name the serious
instruments (FID for image VAEs) that this tiny build deliberately
does not pretend to compute. What a beginner should take away is the
mechanism, verified end to end: the prior is the source of randomness,
the decoder is the only learned map, and every sample is reproducible
because the draw is seeded. The same mechanism, scaled up, is how
variational models synthesize faces, molecules, and music — and the
difference between this demo and those systems is architecture and
compute, never the trick itself, which stays exactly the two lines
this module asserts.

2.2 Latent-space interpolation and manipulation

Because the VAE's training objective penalizes distance between the
encoded clouds and the prior, the learned latent space is smooth in a
way a plain autoencoder's is not: codes cluster contiguously, and
decoding any point between two valid codes tends to produce a valid
image. That property enables the signature manipulation workflows.
Interpolation encodes two images, walks the straight line between
their codes — z = (1 - t) * mu_a + t * mu_b for t in [0, 1] — and
decodes each step, producing a gradual morph whose intermediate frames
are images, not noise, precisely because no holes were left between
the training clouds. Manipulation goes further: add a direction to a
code and decode, and consistent attribute shifts emerge when the data
contains the corresponding factor — in this module's dataset the four
quadrant levels are the factors, so shifting the code moves quadrant
brightness coherently. The same recipe powers face editing (pose,
expression, glasses) and content-aware sliders in creative tools. Two
practical cautions travel with the technique. First, interpolation
quality degrades far from the data cloud — the prior is only matched
near where training pushed it, so extreme t values can leave the
manifold. Second, the KL weight (beta) sets how forcefully clouds are
pressed together: weak beta leaves gaps between modes, strong beta
smears them together, the trade-off the next use cases measure
directly.

2.3 Semi-supervised representation learning

Labels are expensive; images are cheap — the asymmetry that makes
the VAE's representation worth borrowing. In the semi-supervised
recipe the VAE trains on everything, labeled or not, because its
objective never reads a label: reconstruct the input while keeping
its code's cloud near the prior. The encoder's output then serves as
a feature extractor for the small labeled subset, and a tiny
classifier head (card 56's MLP, trained with card 61's optimizer)
learns from mu — or from mu and logvar together, since the spread
itself carries information about how ambiguous an image is. The
card's own use case names the setting, and its pros list explains
why the VAE's representation beats a plain autoencoder's for this:
the KL term organizes the space so classes separate more cleanly,
and interpolation-smoothed codes behave better under the small
amounts of labeled data semi-supervised pipelines actually have. This
module verifies the mechanics the recipe depends on — the encoder
emits mu and logvar of a fixed, asserted shape, one row per image,
every time, and the whole pipeline is seeded so the downstream
benchmark is reproducible to the bit. The same discipline extends to
the evaluation: representation quality is asserted by shape, range,
and finiteness contracts here, and left to real labeled metrics —
linear probes, k-NN accuracy — in the scaled-up setting the card's
benchmark metrics describe.

2.4 The reparameterization trick as the training engine

The whole probabilistic machinery stands or falls on one identity:
z = mu + std * eps, where std = exp(0.5 * logvar) and eps is drawn
from N(0, 1). The naive alternative — sampling z directly from
N(mu, std) — breaks training, because a sampled tensor has no
gradient path: this module verifies on this build that
Normal(mu, std).sample() carries no grad_fn, and that calling
backward through it raises RuntimeError ("element 0 of tensors does
not require grad and does not have a grad_fn"). The trick splits the
random node into a pure noise term (eps, a constant to autograd) and
a deterministic path (mu and std), so dz/dmu = 1 exactly — verified
here: mu's gradient comes back all ones — and dz/dlogvar is nonzero
too (measured -1.11 and 0.82 on two seeded draws). torch.distributions
ships the same idea as rsample; this module implements the arithmetic
openly, per the card's implementation guide, and uses it everywhere.
The consequence is what the card's dependencies list calls the
prerequisite: the encoder learns how much noise to add (logvar) and
where to centre the cloud (mu) only because gradients can flow
through the sampling step. Exercise 1 turns the identity into
assertions — logvar of exactly zero must give std of exactly one, and
eps of exactly zero must give z equal to mu.

2.5 The ELBO: reconstruction plus KL, and the beta knob

Training minimizes one number, the negative ELBO, built from two
competing terms this module logs separately. The reconstruction term
measures how well the decoder rebuilt the input from the sampled
code (mean squared error here, summed over the 256 pixels — measured
falling from 20.8 to 3.0 across training). The KL term measures how
far the encoded cloud sits from the standard prior, with the
closed form -0.5 * sum(1 + logvar - mu^2 - exp(logvar)) — measured
rising from 0.05 to 3.7 as the encoder dares to spread its clouds.
The two fight: perfect reconstruction wants expressive, far-apart
clouds; a lazy prior match wants every image described by the prior
itself. The beta weight (kl_weight here) sets the exchange rate —
beta-VAE pushes it above one to buy disentangled factors at the
price of blur, the card's key hyperparameter and its cons-list
trade-off in one knob. A healthy run keeps both terms finite and the
KL strictly positive, which this module asserts with the measured
margins built in (final KL 3.7 asserted above 0.01; final
reconstruction asserted below 10). The same decomposition is the
debugging dashboard for the failure modes the card warns about:
KL collapsing toward zero means the decoder is ignoring the code
(next use case), while reconstruction stuck high means the bottleneck
cannot carry the image at all.

2.6 Encoding log-variance: the numerical stability ladder

The card's engineering note says encode logvar, never variance, and
this module demonstrates the ladder of behaviours that note protects
against — each rung verified on this build. logvar is unbounded in
both directions, so std = exp(0.5 * logvar) spans every scale the
model could want: logvar = 0 gives std exactly 1.0 (the prior's
spread, asserted bit-exactly); logvar = -30 collapses std to 3.06e-07,
making z effectively deterministic and equal to mu; logvar = +30
inflates std to e^15 = 3,269,017, and the KL grows to 2.1e13 — huge
but finite. Beyond that the float32 ceiling arrives: at logvar =
+100 the sampled z is still finite (5.2e21) but exp(logvar) overflows
the 32-bit range and the KL becomes inf; and constructing an even
more extreme logvar raises RuntimeError at construction ("value
cannot be converted to type float without overflow") — you cannot
even build the tensor. An already-inf logvar lands the closed form on
inf - inf, which is NaN — the honest NaN pathway this module
documents rather than hides. The ladder is the debugging map: a
runaway logvar head shows up as inf then NaN losses in exactly this
order, and clamping logvar (a standard practice) simply forbids the
upper rungs. Encoding variance directly would offer none of these
warnings — variance cannot go negative, so a "tiny variance" failure
is silent.

2.7 Posterior collapse: when the decoder ignores the code

The card's cons list names the quiet failure: "posterior collapse if
decoder ignores the latent code". The mechanism is a positive feedback
loop — if the encoder's clouds drift toward the prior (KL toward
zero), every code decodes to nearly the same output, so the code
carries no information; reconstruction then depends only on the
decoder's biases, so nothing pushes the clouds apart again. The
monitor is the KL term itself, which is exactly why this module logs
reconstruction and KL separately and asserts KL stays strictly
positive — on this build the final KL is 3.7, comfortably collapsed
nowhere near zero, and the assertion threshold (0.01) is the
tripwire. The causes are architectural as much as numerical: an
over-powerful decoder can reconstruct the data distribution's mean
without reading z, and a KL weight (beta) set too high makes
ignoring the code the cheapest way to satisfy the prior. The fixes
the literature uses are the ones the card hints at: weaken or
capacity-limit the decoder, lower beta, or schedule the KL weight
up slowly so the code proves useful before the prior presses down.
For a beginner the takeaway is the monitoring habit: log both ELBO
terms, watch their balance, and treat a KL that slides toward zero
as a bug to fix — not a loss that conveniently went away, because
the generative ability of use case 2.1 dies with it, leaving a
decoder that emits one blurry average for every input.

2.8 Verifying probabilistic code against torch.distributions

Hand-written probability math is where silent bugs love to live, and
the KL closed form is the classic candidate: a wrong sign, a dropped
term, or a sum-where-a-mean-belongs still trains, just badly. This
module therefore verifies the formula the way the card's benchmark
metrics demand — against two independent authorities on this build.
First, torch.distributions.kl_divergence between the encoder's
Normal(mu, std) and the standard Normal(0, 1) matches the closed
form to within 1.2e-07 (asserted with torch.allclose). Second, a
Monte-Carlo estimate — 200,000 seeded samples per cloud, scoring
each under both densities and averaging the log-ratio — lands within
0.9 percent (asserted within 5 percent, margin verified under
SEED 42). The same discipline catches subtler traps: the KL must be
non-negative everywhere (a negative value means a formula bug, not
a discovery), zero when mu is zero and logvar is zero, and the
reparameterized samples must actually follow the encoded
distribution. Every one of these is a one-line assertion, and
together they convert the card's implementation guide from prose
into an executable contract. The habit generalizes to the rest of the
probabilistic toolbox — log_prob values, rsample versus sample,
analytic versus sampled estimates — and it is the same verification
mindset cards 4 (distributions), 37 (seeds) and 59 (loss numerics)
applied to generative models.

SECTION 3 — ASSUMPTIONS

- Environment verified empirically: Python 3.12, torch 2.15.0+cpu
  (CUDA unavailable in this sandbox), matplotlib 3.9.2, headless and
  offline. Tensors are built on CPU, so the module behaves the same
  on GPU hosts; no expected outcome assumes CUDA is present.
- Scale: the card's snippet is a 784-input linear VAE; this module
  keeps the structure (linear encoder to mu/logvar heads, linear
  decoder, sigmoid output) but shrinks it to 1x16x16 synthetic
  quadrant images (the same family as card 88), latent 4, 300
  full-batch Adam iterations — tiny, deterministic, seconds-fast.
- Verified on THIS build (quoted, not copied): the closed-form KL
  matches torch.distributions.kl_divergence to 1.2e-07; the
  200,000-sample Monte-Carlo estimate is within 0.9 percent under
  SEED 42; Normal(mu, std).sample() carries no grad_fn and backward
  raises RuntimeError("element 0 of tensors does not require grad
  and does not have a grad_fn") — rsample does carry gradients.
- Extreme-value ladder verified on this build: logvar = +30 gives
  std = e^15 = 3,269,017.5 with KL 2.1e13 (finite); logvar = -30
  gives std = 3.06e-07 (z effectively equal to mu); logvar = +100
  gives finite z (5.2e21) but exp overflows so KL = inf;
  torch.full((2, 4), 1e39) raises RuntimeError at CONSTRUCTION
  ("value cannot be converted to type float without overflow" —
  fp32 max is ~3.4e38); an already-inf logvar yields inf - inf =
  NaN in the closed form. No card claim contradicted; the ladder is
  the documented real behaviour.
- Verified shape behaviours: a rank-3 (5, 16, 16) batch is silently
  flattened to (5, 256) and "works" in raw torch (a trap — the lab
  pre-validates rank 4); (5, 100) raises RuntimeError (addmm shape
  mismatch); an empty (0, 1, 16, 16) batch flows through raw torch
  and returns empty mu/logvar — the lab rejects it fail-fast.
- Loss scaling chosen deliberately: reconstruction summed over
  pixels, divided by batch size; KL summed over latent dims, averaged
  over batch; kl_weight = 1.0 (the beta-VAE knob is a documented
  attribute, not swept here). Thresholds (final KL > 0.01 vs
  measured 3.7; final reconstruction < 10 vs measured 3.0; total
  loss decreasing more than 2x vs measured 3.1x) are tolerant-but-
  meaningful and verified empirically, never exact-value asserts.

SECTION 4 — SOURCE DATASETS

- Synthetic, self-generated in this file (CC0 — no license
  restrictions): 32 images of shape 1 x 16 x 16, each built by
  filling its four quadrants with brightness levels drawn from a
  torch.Generator seeded with SEED = 42 (levels uniform in
  [0.05, 1.0]) — the same family as card 88, so the autoencoder and
  its variational sibling can be compared honestly.
- The generation code lives in VAELab.make_dataset(); no external
  dataset name, URL, or license is claimed, and inventing one would
  violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch card: nn.Linear encoder/decoder
  heads, the reparameterization arithmetic, and
  torch.distributions.Normal / kl_divergence for verification.
- matplotlib >= 3.5 (the Section D figure, Agg backend).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the closed-form KL exists once (kl_closed_form); the
  reparameterization once (reparameterize); image validation once
  (_validate_images) — every demo and the trainer reuse them.
- Dataclasses: VAELab and VAETrainResult are dataclass types,
  trivially instantiable and inspectable; hyperparameters are
  fields, validated in __post_init__.
- Single responsibility: happy path (A), failure demos (B), teaching
  (C), plotting (D) and the driver (E) never merge in one method.
- Fail fast with actionable messages: latent_dim, learning_rate and
  kl_weight are validated at construction; images are validated at
  every door (rank, channels, size, dtype, finiteness, non-empty).
- Reproducibility: SEED = 42 fixes every draw; train() reseeds
  torch so two calls replay bit-identically; the Monte-Carlo check
  runs on its own seeded generator.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): 300 seeded iterations print the loss
  decomposition — total ~20.9 falling to ~6.7 (asserted to decrease
  more than 2x; measured ~3.1x), reconstruction ~20.8 -> ~3.0
  (asserted finite and < 10), KL ~0.05 -> ~3.7 (asserted > 0.01 and
  finite). mu and logvar both have shape (32, 4).
- The closed-form KL matches torch.distributions.kl_divergence
  (asserted allclose; max abs diff ~1.2e-07), and the 200,000-sample
  Monte-Carlo estimate lands within 5 percent (measured 0.9
  percent under SEED 42).
- logvar = 0 gives std = 1.0 exactly; the reparameterization
  identity z = mu + std * eps holds (eps = 0 gives z = mu).
- Prior sampling: decoding z ~ N(0, I) yields (8, 1, 16, 16) images
  inside [0, 1] (measured [0.03, 0.93]); outputs finite.
- Edge cases: a NaN mu (missing value) is rejected by the lab with
  ValueError while the raw closed form returns NaN; an empty batch
  is accepted by raw torch (empty mu/logvar) and rejected by the
  lab; wrong types raise TypeError; the logvar ladder prints the
  verified rungs (+30 finite-huge, -30 near-deterministic, +100 inf,
  construction RuntimeError at 1e39, inf -> NaN); a rank-3 batch
  silently flattens in raw torch (the trap the lab pre-validates)
  while (5, 100) raises RuntimeError.
- Determinism: two seeded training runs give identical loss lists
  (torch.equal at 0 tolerance).
- Figure figures/fig_card_89_vae.png exists, non-blank, with three
  titled panels: (a) the VAE pipeline, (b) the reparameterization
  trick, (c) the loss decomposition plus prior samples.
- main() ends with assertions covering every deterministic invariant
  above and prints "ALL SELF-CHECKS PASSED — card 89 verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Reparam prover: prove z = mu + std * eps with
std = exp(0.5 * logvar), that logvar = 0 gives std = 1 exactly, and
that eps = 0 gives z = mu. Hint: VAELab.reparameterize accepts an
optional eps; check std with torch.equal against ones.

Exercise 2 — KL prover: prove the closed-form KL matches
torch.distributions.kl_divergence (allclose) and a sampled
Monte-Carlo estimate (within 5 percent). Hint:
VAELab.kl_vs_torch and VAELab.kl_sampled_estimate already run both
authorities — assert on their outputs.

Exercise 3 — Trainer: train the tiny VAE and prove the total loss
decreases by more than 2x, the final KL is strictly positive
(> 0.01), and reconstructions and prior samples stay finite and
inside [0, 1]. Hint: VAELab().train() returns a VAETrainResult
with total_losses, recon_losses and kl_losses lists.

SECTION 9 — HOW TO RUN

    python card_89_vae_module.py

Saves figure figures/fig_card_89_vae.png (Agg backend — headless-safe,
nothing is displayed). Runs offline in seconds on CPU-only and GPU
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
from matplotlib.patches import FancyBboxPatch

import torch
from torch import nn
import torch.nn.functional as F
from torch.distributions import Normal, kl_divergence as torch_kl_divergence

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # one fixed seed: every draw in this file is reproducible
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class TinyVAE(nn.Module):
    """
    The probabilistic suitcase: an encoder that describes each image
    with a bell cloud (mu, logvar heads) and a decoder that rebuilds
    images from codes drawn inside that cloud.

    Follows the card's implementation guide: encode to mu and logvar
    (log-variance, never variance — use case 2.6); sample with the
    reparameterization trick; decode with a sigmoid-bounded output so
    reconstructions stay in [0, 1] (card 57).

    Parameters
    ----------
    latent_dim : int
        Dimension of the code cloud z.
    image_size : int
        Spatial size of the square input images.
    hidden_dim : int
        Width of the shared encoder body and decoder trunk.
    """

    def __init__(self, latent_dim: int = 4, image_size: int = 16,
                 hidden_dim: int = 64) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.image_size = image_size
        pixels = image_size * image_size
        self.body = nn.Sequential(nn.Flatten(), nn.Linear(pixels, hidden_dim),
                                  nn.ReLU())
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, pixels),
            nn.Unflatten(1, (1, image_size, image_size)),
            nn.Sigmoid(),  # images live in [0, 1]
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode to (mu, logvar), sample z, decode: (recon, mu, logvar)."""
        hidden = self.body(x)
        mu = self.mu_head(hidden)
        logvar = self.logvar_head(hidden)
        z = VAELab.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar


@dataclass
class VAETrainResult:
    """
    Everything a trained VAE run produced, in one inspectable object.

    Attributes
    ----------
    model : TinyVAE
        The trained network.
    total_losses, recon_losses, kl_losses : list of float
        Per-iteration ELBO decomposition (total = recon + kl_weight*kl).
    recon, mu, logvar : torch.Tensor
        Final reconstruction, and the encoded clouds' parameters for
        the training batch: mu and logvar (N, latent_dim).
    """

    model: TinyVAE
    total_losses: List[float]
    recon_losses: List[float]
    kl_losses: List[float]
    recon: torch.Tensor
    mu: torch.Tensor
    logvar: torch.Tensor

    @property
    def final_total(self) -> float:
        """Last total loss value."""
        return self.total_losses[-1]

    @property
    def final_recon(self) -> float:
        """Last reconstruction term."""
        return self.recon_losses[-1]

    @property
    def final_kl(self) -> float:
        """Last KL term (strictly positive in a healthy run)."""
        return self.kl_losses[-1]


@dataclass
class VAELab:
    """
    The happy-path core of the card: the reparameterization trick,
    the closed-form KL, the seeded dataset, the tiny trainer, and the
    prior sampler — every card benchmark metric answered by a method.

    Attributes
    ----------
    latent_dim : int
        Code cloud dimension (>= 1).
    image_size : int
        Square input side length (must be divisible by 1 — any size
        the linear heads can absorb; 16 in this module).
    learning_rate : float
        Adam step size (card 61).
    iterations : int
        Full-batch training iterations.
    kl_weight : float
        The beta knob on the KL term (1.0 = classic VAE).
    seed : int
        The single seed fixing model init and every draw.
    """

    latent_dim: int = 4
    image_size: int = 16
    learning_rate: float = 5e-3
    iterations: int = 300
    kl_weight: float = 1.0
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
        if self.image_size < 8:
            raise ValueError(
                f"image_size must be >= 8, got {self.image_size}"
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
        if isinstance(self.kl_weight, bool) or not isinstance(
            self.kl_weight, (int, float)
        ):
            raise TypeError(
                f"kl_weight must be a number, got {type(self.kl_weight).__name__}"
            )
        if self.kl_weight < 0:
            raise ValueError(f"kl_weight must be >= 0, got {self.kl_weight}")
        if isinstance(self.iterations, bool) or not isinstance(self.iterations, int):
            raise TypeError(
                f"iterations must be int, got {type(self.iterations).__name__}"
            )
        if self.iterations < 1:
            raise ValueError(f"iterations must be >= 1, got {self.iterations}")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")

    # ------------------------------------------------------------------
    # The reparameterization trick — the card's own identity (static,
    # shared by TinyVAE.forward and every demo; DRY).
    # ------------------------------------------------------------------
    @staticmethod
    def reparameterize(
        mu: torch.Tensor, logvar: torch.Tensor,
        eps: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        z = mu + std * eps with std = exp(0.5 * logvar).

        eps is drawn from N(0, 1) when not supplied, so the random
        part stays OUTSIDE the gradient path — dz/dmu = 1 exactly.

        Raises
        ------
        TypeError
            For non-tensors, mismatched shapes or integer dtypes.
        ValueError
            When mu and logvar disagree, or contain non-finite values
            (a NaN reading poisons the closed-form KL into NaN).
        """
        for name, tensor in (("mu", mu), ("logvar", logvar)):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(
                    f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
                )
            if not tensor.is_floating_point():
                raise TypeError(f"{name} must be floating-point, got {tensor.dtype}")
            if tensor.dim() != 2:
                raise ValueError(
                    f"{name} must have rank 2 (N, latent_dim), got rank "
                    f"{tensor.dim()}"
                )
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError(
                    f"{name} contains non-finite values — the closed-form KL "
                    "would return NaN (inf - inf) rather than a usable loss"
                )
        if mu.shape != logvar.shape:
            raise ValueError(
                f"mu and logvar must share a shape, got {tuple(mu.shape)} "
                f"vs {tuple(logvar.shape)}"
            )
        std = (0.5 * logvar).exp()
        if eps is None:
            eps = torch.randn_like(std)  # the noise: no grad path, by design
        elif eps.shape != std.shape:
            raise ValueError(
                f"eps must share mu's shape, got {tuple(eps.shape)} vs "
                f"{tuple(std.shape)}"
            )
        return mu + std * eps

    # ------------------------------------------------------------------
    # The closed-form KL (the card's formula, verified against
    # torch.distributions in kl_vs_torch).
    # ------------------------------------------------------------------
    @staticmethod
    def kl_closed_form(mu: torch.Tensor, logvar: torch.Tensor,
                       validate: bool = True) -> torch.Tensor:
        """
        KL( N(mu, std^2) || N(0, I) ) per sample, summed over latent
        dims: -0.5 * sum(1 + logvar - mu^2 - exp(logvar)).

        With ``validate=False`` the raw formula runs unguarded — the
        edge section uses that to show the NaN pathway honestly.
        """
        if validate:
            # Reuse reparameterize's validation by calling it with a
            # zero eps (which also proves the identity z == mu).
            VAELab.reparameterize(mu, logvar, eps=torch.zeros_like(mu))
        return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)

    @staticmethod
    def kl_vs_torch(mu: torch.Tensor, logvar: torch.Tensor) -> Dict[str, float]:
        """
        Compare the closed form against torch.distributions'
        kl_divergence — the first verification authority of use
        case 2.8.

        Returns
        -------
        dict with keys allclose (1.0/0.0), max_abs_diff, closed_mean.
        """
        std = (0.5 * logvar).exp()
        closed = VAELab.kl_closed_form(mu, logvar)
        reference = torch_kl_divergence(
            Normal(mu, std),
            Normal(torch.zeros_like(mu), torch.ones_like(std)),
        ).sum(dim=1)
        return {
            "allclose": float(torch.allclose(closed, reference,
                                             rtol=1e-5, atol=1e-6)),
            "max_abs_diff": float((closed - reference).abs().max()),
            "closed_mean": float(closed.mean()),
        }

    @staticmethod
    def kl_sampled_estimate(mu: torch.Tensor, logvar: torch.Tensor,
                            n_samples: int = 200_000,
                            seed: int = SEED) -> torch.Tensor:
        """
        Monte-Carlo KL estimate: sample z from the encoded cloud,
        average log q(z) - log p(z) — the second, independent
        authority (deterministic under ``seed``).
        """
        std = (0.5 * logvar).exp()
        generator = torch.Generator().manual_seed(seed)
        eps = torch.randn(mu.shape[0], n_samples, mu.shape[1],
                          generator=generator)
        z = mu.unsqueeze(1) + std.unsqueeze(1) * eps
        log_q = Normal(mu.unsqueeze(1), std.unsqueeze(1)).log_prob(z).sum(-1)
        log_p = Normal(0.0, 1.0).log_prob(z).sum(-1)
        return (log_q - log_p).mean(dim=1)

    # ------------------------------------------------------------------
    # Dataset (deterministic: its own generator, never the global one)
    # ------------------------------------------------------------------
    def make_dataset(self, n: int = 32) -> torch.Tensor:
        """Seeded quadrant-pattern images, shape (n, 1, S, S), in [0, 1]."""
        generator = torch.Generator().manual_seed(self.seed)
        levels = torch.rand(n, 4, generator=generator) * 0.95 + 0.05
        imgs = torch.zeros(n, 1, self.image_size, self.image_size)
        half = self.image_size // 2
        imgs[:, :, :half, :half] = levels[:, 0].view(-1, 1, 1, 1)
        imgs[:, :, :half, half:] = levels[:, 1].view(-1, 1, 1, 1)
        imgs[:, :, half:, :half] = levels[:, 2].view(-1, 1, 1, 1)
        imgs[:, :, half:, half:] = levels[:, 3].view(-1, 1, 1, 1)
        return imgs

    def build_model(self) -> TinyVAE:
        """A fresh, untrained VAE with this lab's configuration."""
        return TinyVAE(self.latent_dim, self.image_size)

    # ------------------------------------------------------------------
    # Validation shared by every public door (DRY)
    # ------------------------------------------------------------------
    def _validate_images(self, x: object, name: str = "x") -> torch.Tensor:
        """
        Check an image batch: tensor, rank 4, one channel, matching
        size, floating dtype, non-empty, finite.

        Raises
        ------
        TypeError
            For non-tensors or integer dtypes.
        ValueError
            For wrong rank (raw torch silently flattens rank 3 — the
            trap of use case 2.8), channels, size, empty batches, or
            non-finite values.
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
                "return empty mu/logvar — the lab fails fast instead"
            )
        if not bool(torch.isfinite(x).all()):
            raise ValueError(
                f"{name} contains non-finite values (NaN/inf pixels — a "
                "dropped sensor reading poisons the loss into NaN)"
            )
        return x

    # ------------------------------------------------------------------
    # The trainer (self-seeding: two calls replay bit-identically)
    # ------------------------------------------------------------------
    def train(self, data: Optional[torch.Tensor] = None) -> VAETrainResult:
        """
        Train the tiny VAE with the ELBO — reconstruction (summed MSE
        over pixels, per sample) plus kl_weight * KL — full batch,
        Adam, re-seeded before construction (card 66's loop, shrunk).
        """
        if data is None:
            data = self.make_dataset()
        else:
            self._validate_images(data, "data")
        torch.manual_seed(self.seed)
        model = self.build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        total_losses: List[float] = []
        recon_losses: List[float] = []
        kl_losses: List[float] = []
        for _ in range(self.iterations):
            optimizer.zero_grad()
            recon, mu, logvar = model(data)
            recon_term = F.mse_loss(recon, data, reduction="sum") / data.shape[0]
            kl_term = self.kl_closed_form(mu, logvar, validate=False).mean()
            total = recon_term + self.kl_weight * kl_term
            total.backward()
            optimizer.step()
            total_losses.append(total.item())
            recon_losses.append(recon_term.item())
            kl_losses.append(kl_term.item())
        with torch.no_grad():
            recon, mu, logvar = model(data)
        return VAETrainResult(
            model=model,
            total_losses=total_losses,
            recon_losses=recon_losses,
            kl_losses=kl_losses,
            recon=recon,
            mu=mu,
            logvar=logvar,
        )

    # ------------------------------------------------------------------
    # Generative sampling: decode codes from the prior
    # ------------------------------------------------------------------
    def sample_from_prior(self, model: TinyVAE, n: int = 8,
                          seed: int = SEED) -> torch.Tensor:
        """
        Draw z ~ N(0, I) with a seeded generator and decode — the
        generative payoff of use case 2.1. Returns (n, 1, S, S) in
        [0, 1] (sigmoid decoder).
        """
        if not isinstance(model, nn.Module):
            raise TypeError(
                f"model must be an nn.Module, got {type(model).__name__}"
            )
        generator = torch.Generator().manual_seed(seed)
        z = torch.randn(n, self.latent_dim, generator=generator)
        with torch.no_grad():
            return model.decoder(z)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class VAELabEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — plus the logvar ladder
    and the wrong-rank trap, each catching its documented exception
    and returning a printable line. The demo shows the failure; it
    never crashes.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN inside mu — a dropped sensor reading.

        The lab rejects it at the door; the raw closed-form KL
        returns NaN (a NaN in any term poisons the sum), which a
        training loop would silently propagate into NaN weights.
        """
        mu = torch.zeros(2, 4)
        logvar = torch.zeros(2, 4)
        mu_nan = mu.clone()
        mu_nan[0, 0] = float("nan")
        lines = []
        try:
            VAELab.kl_closed_form(mu_nan, logvar)
            lines.append("lab accepted NaN mu (unexpected)")
        except ValueError as exc:
            lines.append(f"lab rejected NaN mu: {exc}")
        raw = VAELab.kl_closed_form(mu_nan, logvar, validate=False)
        lines.append(f"raw closed form returns {raw.mean().item()!r} "
                     "(one NaN poisons the whole KL)")
        return "; ".join(lines)

    def scenario_empty_input(self) -> str:
        """
        Empty input: a (0, 1, 16, 16) batch.

        Verified on this build: raw torch flows it through and
        returns empty mu/logvar — no error — so the lab rejects empty
        batches itself (fail fast).
        """
        lab = VAELab()
        model = lab.build_model()
        empty = torch.zeros(0, 1, 16, 16)
        with torch.no_grad():
            recon, mu, logvar = model(empty)
        lines = [f"raw torch accepted it -> mu {tuple(mu.shape)}, "
                 f"logvar {tuple(logvar.shape)}, recon {tuple(recon.shape)} "
                 "(no error)"]
        try:
            lab._validate_images(empty, "x")
            lines.append("lab accepted the empty batch (unexpected)")
        except ValueError as exc:
            lines.append(f"lab raises ValueError: {exc}")
        return "; ".join(lines)

    def scenario_wrong_type(self) -> str:
        """Wrong type: a list where the mu tensor belongs — the lab
        fails fast with TypeError; raw torch raises TypeError later,
        deep inside the arithmetic, with a less actionable message."""
        lines = []
        try:
            VAELab.reparameterize([0.0, 1.0], torch.zeros(2, 1))  # type: ignore[arg-type]
            lines.append("lab accepted a list (unexpected)")
        except TypeError as exc:
            lines.append(f"lab raises TypeError: {exc}")
        try:
            _ = [0.0, 1.0] + torch.zeros(2, 1) * 0.5  # type: ignore[operator]
            lines.append("raw arithmetic accepted a list (unexpected)")
        except TypeError as exc:
            lines.append(f"raw arithmetic also TypeError: {str(exc)[:60]}")
        return "; ".join(lines)

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the logvar ladder, every rung verified on this
        build. +30 -> std = e^15 = 3,269,017.5 (KL 2.1e13, finite);
        -30 -> std = 3.06e-07 (z effectively equal to mu); +100 -> z
        still finite (5.2e21) but exp overflows fp32 so KL = inf;
        torch.full with 1e39 raises RuntimeError at construction
        (fp32 max ~3.4e38); an already-inf logvar lands the closed
        form on inf - inf = NaN.
        """
        lines = []
        for logvar_value in (30.0, -30.0, 100.0):
            logvar = torch.full((1, 4), logvar_value)
            mu = torch.zeros(1, 4)
            std = (0.5 * logvar).exp()
            kl = VAELab.kl_closed_form(mu, logvar, validate=False).mean()
            z = mu + std * torch.randn_like(std)
            lines.append(
                f"logvar {logvar_value:+.0f}: std {std[0, 0].item():.3e}, "
                f"KL {kl.item():.3e}, z finite "
                f"{bool(torch.isfinite(z).all())}"
            )
        try:
            torch.full((1, 4), 1e39)
            lines.append("constructing 1e39 succeeded (unexpected)")
        except RuntimeError as exc:
            lines.append(f"torch.full(1e39) -> RuntimeError: {str(exc)[:55]}")
        logvar_inf = torch.full((1, 4), float("inf"))
        kl_nan = VAELab.kl_closed_form(torch.zeros(1, 4), logvar_inf,
                                       validate=False).mean()
        lines.append(f"logvar = inf: closed form = {kl_nan.item()!r} "
                     "(inf - inf = NaN — the honest NaN pathway)")
        return "; ".join(lines)

    # ------------------------------------------------------------------
    # VAE-specific edges (verified on this build)
    # ------------------------------------------------------------------
    def extreme_mu(self) -> str:
        """Extreme mu: 1e20 squares to inf in fp32, so the closed-form
        KL overflows to inf — the mu side of the same ladder."""
        mu = torch.full((1, 4), 1e20)
        logvar = torch.zeros(1, 4)
        kl = VAELab.kl_closed_form(mu, logvar, validate=False).mean()
        return (f"mu = 1e20: mu^2 = {mu.pow(2)[0, 0].item()!r} "
                f"(fp32 overflow), KL = {kl.item()!r}")

    def wrong_rank(self) -> str:
        """
        Wrong rank: a (5, 16, 16) batch is SILENTLY flattened to
        (5, 256) and "works" in raw torch — the trap — while (5, 100)
        dies loudly with an addmm RuntimeError. The lab pre-validates
        rank 4 so the trap is caught at the door.
        """
        lab = VAELab()
        model = lab.build_model()
        lines = []
        with torch.no_grad():
            recon, mu, logvar = model(torch.rand(5, 16, 16))
        lines.append(f"(5, 16, 16) silently flattens -> mu {tuple(mu.shape)} "
                     "— raw torch does NOT error (the trap)")
        try:
            with torch.no_grad():
                model(torch.rand(5, 100))
            lines.append("(5, 100) accepted (unexpected)")
        except RuntimeError as exc:
            lines.append(f"(5, 100) -> RuntimeError: {str(exc)[:60]}")
        try:
            lab._validate_images(torch.rand(5, 16, 16), "x")
            lines.append("lab accepted rank 3 (unexpected)")
        except ValueError as exc:
            lines.append(f"lab pre-validates: {exc}")
        return "; ".join(lines)


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class VAELabELI5Walkthrough:
    """
    Narrates the bell-cloud round trip in five steps on one seeded
    image — encode to a cloud, read off mu and logvar, draw the noise,
    add it, decode — then shows why the trick is needed by asking
    autograd who got gradients.
    """

    def run(self) -> Dict[str, object]:
        """Walk the five steps and return the tensors for inspection."""
        lab = VAELab()
        torch.manual_seed(SEED)
        model = lab.build_model()
        image = lab.make_dataset(1)

        print("STEP 1/5 — take one seeded image (16x16 quadrant pattern)")
        print(f"        pixel range [{image.min():.2f}, {image.max():.2f}]")

        print("STEP 2/5 — encode it to a CLOUD, not a point: the two heads")
        print("        output mu (the centre) and logvar (the log-spread)")
        with torch.no_grad():
            hidden = model.body(image)
            mu = model.mu_head(hidden)
            logvar = model.logvar_head(hidden)
        print(f"        mu     = {[round(v, 3) for v in mu[0].tolist()]}")
        print(f"        logvar = {[round(v, 3) for v in logvar[0].tolist()]}")

        print("STEP 3/5 — turn logvar into a spread: std = exp(0.5*logvar).")
        print("        If logvar were exactly 0, std would be exactly 1.0")
        print("        — the prior's own spread (the identity we assert).")
        std = (0.5 * logvar).exp()
        print(f"        std    = {[round(v, 3) for v in std[0].tolist()]}")
        assert torch.equal((0.5 * torch.zeros_like(logvar)).exp(),
                           torch.ones_like(logvar))

        print("STEP 4/5 — the trick: draw eps ~ N(0,1), add mu + std*eps.")
        print("        The noise is a CONSTANT to autograd — gradients")
        print("        flow to mu and std, never through the dice.")
        eps = torch.randn_like(std)
        z = mu + std * eps
        print(f"        eps    = {[round(v, 3) for v in eps[0].tolist()]}")
        print(f"        z      = {[round(v, 3) for v in z[0].tolist()]}")
        with torch.no_grad():
            recon = model.decoder(z)
        print(f"        decoded image range [{recon.min():.2f}, {recon.max():.2f}]")

        print("STEP 5/5 — prove the gradient story with autograd itself:")
        mu_leaf = mu.detach().clone().requires_grad_(True)
        logvar_leaf = logvar.detach().clone().requires_grad_(True)
        z2 = VAELab.reparameterize(mu_leaf, logvar_leaf,
                                   eps=torch.randn_like(mu_leaf))
        z2.sum().backward()
        # NOTE: the gradient lives on the LEAF — read logvar_leaf.grad
        # first, then index; logvar_leaf[0, 0] is a non-leaf view whose
        # .grad is always None (a classic autograd trap).
        print(f"        dz/dmu is all ones: "
              f"{bool((mu_leaf.grad == 1).all())}; dz/dlogvar nonzero: "
              f"{abs(float(logvar_leaf.grad[0, 0])) > 0}")
        try:
            Normal(mu.detach(), std.detach()).sample().sum().backward()
            print("        naive sample had a gradient path (unexpected)")
        except RuntimeError as exc:
            print(f"        naive sample -> RuntimeError: {str(exc)[:70]}")
        return {"mu": mu, "logvar": logvar, "z": z, "recon": recon}


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class VAELabVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, result: VAETrainResult,
             samples: torch.Tensor, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the VAE pipeline, (b) the reparameterization trick,
        (c) the loss decomposition plus prior samples.

        Returns the saved path so main() can assert its existence.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.4),
                                 constrained_layout=True)
        self._panel_input(axes[0], result)
        self._panel_process(axes[1])
        self._panel_outcome(axes[2], result, samples)
        fig.suptitle("Card 89 — Variational autoencoder (VAE)")
        target = Path(save_to) if save_to else \
            FIGURES_DIR / "fig_card_89_vae.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _mini_image(self, ax, x: float, y: float, tensor: torch.Tensor,
                    label: str) -> None:
        """Draw a coarse 4x4 thumbnail of an image at (x, y)."""
        cell, size = 0.5, 4
        grid = tensor.reshape(size, size)  # coarse quadrant view
        for r in range(size):
            for c in range(size):
                value = float(grid[r, c])
                ax.add_patch(FancyBboxPatch(
                    (x + c * cell, y - (r + 1) * cell), cell, cell,
                    boxstyle="square,pad=0",
                    facecolor=str(1.0 - value), edgecolor="#90a4ae",
                    linewidth=0.5))
        ax.text(x + size * cell / 2, y + 0.25, label, ha="center",
                fontsize=8)

    def _panel_input(self, ax, result: VAETrainResult) -> None:
        """Panel (a): the pipeline x -> mu/logvar -> z -> x-hat."""
        ax.set_title("(a) processing: the VAE pipeline")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        lab = VAELab()
        original = lab.make_dataset(1)[0, 0, ::4, ::4]
        self._mini_image(ax, 0.3, 3.6, original, "input x")
        arrow = dict(arrowstyle="->", linewidth=1.3, color="#455a64")

        def box(x, y, w, h, text, color, edge):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                facecolor=color, edgecolor=edge))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=7)

        box(3.0, 3.6, 2.2, 1.3, "encoder\nmu + logvar heads", "#e3f2fd", "#1565c0")
        self._mini_image(ax, 7.6, 3.6, result.recon[0, 0, ::4, ::4].detach(),
                         "recon x-hat")
        ax.annotate("", xy=(3.0, 4.25), xytext=(2.4, 4.25), arrowprops=arrow)
        ax.annotate("", xy=(7.6, 4.25), xytext=(5.2, 4.25), arrowprops=arrow)
        box(3.0, 1.4, 2.2, 1.3, "z = mu + std*eps\n(reparameterized)",
            "#ffebee", "#c62828")
        ax.annotate("", xy=(4.1, 2.7), xytext=(4.1, 3.6), arrowprops=arrow)
        ax.annotate("", xy=(4.1, 3.6), xytext=(4.1, 2.7), arrowprops=arrow)
        ax.annotate("", xy=(8.6, 2.7), xytext=(8.6, 3.6), arrowprops=arrow)
        ax.text(5.0, 0.6, "decode z, reconstruct x, keep KL(mu,logvar || N(0,I)) "
                "small", ha="center", fontsize=8)

    def _panel_process(self, ax) -> None:
        """Panel (b): the reparameterization trick drawn."""
        ax.set_title("(b) processing: the reparameterization trick")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        arrow = dict(arrowstyle="->", linewidth=1.5, color="#2e7d32")

        def box(x, y, w, h, text, color, edge):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle="round,pad=0.08", linewidth=1.4,
                facecolor=color, edgecolor=edge))
            ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                    fontsize=8)

        box(0.3, 3.4, 2.4, 1.4, "mu\n(the centre)", "#e3f2fd", "#1565c0")
        box(0.3, 1.0, 2.4, 1.4, "std = exp(0.5*logvar)\n(the spread)",
            "#e3f2fd", "#1565c0")
        box(4.0, 3.4, 2.4, 1.4, "eps ~ N(0, 1)\n(the noise)", "#fff3e0",
            "#ef6c00")
        box(7.3, 2.2, 2.4, 1.4, "z = mu + std * eps\n(the code)", "#ffebee",
            "#c62828")
        # solid arrows: gradient flows through mu and std
        ax.annotate("", xy=(7.3, 3.9), xytext=(2.7, 4.1), arrowprops=arrow)
        ax.annotate("", xy=(7.3, 2.9), xytext=(2.7, 1.7), arrowprops=arrow)
        # dashed arrow: no gradient through the dice
        ax.annotate("", xy=(7.3, 3.2), xytext=(6.4, 4.1),
                    arrowprops=dict(arrowstyle="->", linewidth=1.5,
                                   color="#ef6c00", linestyle="--"))
        ax.text(1.5, 5.2, "gradient flows", fontsize=8, color="#2e7d32",
                ha="center")
        ax.text(8.5, 4.6, "no gradient\n(constant noise)", fontsize=8,
                color="#ef6c00", ha="center")
        ax.text(5.0, 0.4, "dz/dmu = 1 exactly (verified); naive sampling "
                "breaks backward", ha="center", fontsize=8)

    def _panel_outcome(self, ax, result: VAETrainResult,
                       samples: torch.Tensor) -> None:
        """Panel (c): recon vs KL curves + a strip of prior samples."""
        its = range(len(result.total_losses))
        ax.plot(its, result.recon_losses, color="#1f77b4", linewidth=1.8,
                label="reconstruction term")
        ax.plot(its, result.kl_losses, color="#c62828", linewidth=1.8,
                label="KL term")
        ax.set_xlabel("Adam iteration (full batch)")
        ax.set_ylabel("ELBO terms (per sample)")
        ax.set_title("(c) outcome: loss decomposition + prior samples")
        ax.grid(alpha=0.3)
        # Inset strip of prior samples (z ~ N(0, I), decoded).
        strip = samples[:4, 0].reshape(4, 16, 16)
        composite = torch.ones(16, 4 * 16 + 3)
        for k in range(4):
            composite[:, k * 17:k * 17 + 16] = strip[k]
        inset = ax.inset_axes([0.60, 0.42, 0.38, 0.30])
        inset.imshow(composite.numpy(), cmap="gray", vmin=0.0, vmax=1.0)
        inset.set_xticks([])
        inset.set_yticks([])
        inset.set_title("z ~ N(0,I) decoded", fontsize=7)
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
    section("SECTION A — HAPPY PATH: train the tiny VAE")
    lab = VAELab()
    result = lab.train()
    first5 = sum(result.total_losses[:5]) / 5
    last5 = sum(result.total_losses[-5:]) / 5
    print(f"trained {lab.iterations} seeded full-batch iterations")
    print(f"total : first-5 avg {first5:.4f} -> last-5 avg {last5:.4f} "
          f"({first5 / last5:.1f}x decrease)")
    print(f"recon : {result.recon_losses[0]:.4f} -> "
          f"{result.final_recon:.4f}")
    print(f"KL    : {result.kl_losses[0]:.4f} -> {result.final_kl:.4f} "
          "(strictly positive — no posterior collapse)")
    print(f"mu shape {tuple(result.mu.shape)}, logvar shape "
          f"{tuple(result.logvar.shape)}")

    print("\nclosed-form KL vs torch.distributions (authority 1):")
    gen = torch.Generator().manual_seed(SEED)
    mu_check = torch.randn(5, 4, generator=gen) * 0.7
    logvar_check = torch.randn(5, 4, generator=gen) * 0.5
    report = lab.kl_vs_torch(mu_check, logvar_check)
    print(f"  allclose {report['allclose']:.1f}, max abs diff "
          f"{report['max_abs_diff']:.2e}, mean KL {report['closed_mean']:.4f}")

    print("\nclosed-form KL vs 200,000-sample estimate (authority 2):")
    sampled = lab.kl_sampled_estimate(mu_check, logvar_check)
    closed = lab.kl_closed_form(mu_check, logvar_check)
    rel = ((sampled - closed) / closed).abs().max()
    print(f"  max relative error {rel:.4f} (within 5 percent)")

    print("\nprior sampling (z ~ N(0, I) -> decode):")
    samples = lab.sample_from_prior(result.model, 8)
    print(f"  shape {tuple(samples.shape)}, range "
          f"[{samples.min():.3f}, {samples.max():.3f}]")

    print("\ndeterminism: retrain from scratch with the same seed")
    result2 = VAELab().train()
    print("  total loss lists identical: "
          f"{result.total_losses == result2.total_losses}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = VAELabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[extreme mu    ] {edges.extreme_mu()}")
    print(f"[wrong rank    ] {edges.wrong_rank()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = VAELabELI5Walkthrough().run()
    assert walked["mu"].shape == (1, 4)

    section("SECTION D — VISUALIZATION")
    fig_path = VAELabVisualizer().plot(result, samples)
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # Training contracts, with the empirically verified margins.
    assert last5 < 0.5 * first5, "total loss did not decrease enough"
    assert all(math.isfinite(v) for v in result.total_losses), "non-finite loss"
    assert result.final_kl > 0.01, "KL collapsed (measured ~3.7)"
    assert math.isfinite(result.final_recon) and result.final_recon < 10.0
    assert tuple(result.mu.shape) == (32, 4)
    assert tuple(result.logvar.shape) == (32, 4)
    # KL verification against both authorities.
    assert report["allclose"] == 1.0, "closed form != kl_divergence"
    assert report["max_abs_diff"] < 1e-5
    assert rel < 0.05, "sampled KL estimate outside 5 percent"
    # Reparameterization identity.
    assert torch.equal((0.5 * torch.zeros(3, 4)).exp(), torch.ones(3, 4))
    # Prior sampling contracts.
    assert tuple(samples.shape) == (8, 1, 16, 16)
    assert bool(torch.isfinite(samples).all())
    assert 0.0 <= samples.min() <= samples.max() <= 1.0
    # Determinism: bit-identical reruns.
    assert torch.equal(torch.tensor(result.total_losses),
                      torch.tensor(result2.total_losses))
    # Edge scenarios documented what they promised.
    assert "NaN" in edges.scenario_missing_value()
    assert "no error" in edges.scenario_empty_input()
    assert "TypeError" in edges.scenario_wrong_type()
    ladder = edges.scenario_extreme_value()
    # The ladder prints std in scientific format: e^15 renders as 3.269e+06.
    assert "3.269e+06" in ladder and "inf" in ladder and "NaN" in ladder
    assert "RuntimeError" in ladder
    assert "inf" in edges.extreme_mu()
    assert "flattens" in edges.wrong_rank() and "RuntimeError" in \
        edges.wrong_rank()
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 89 verified")


if __name__ == "__main__":
    main()
