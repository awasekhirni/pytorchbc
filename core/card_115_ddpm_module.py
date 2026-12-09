"""
====================================================================
 Module Card 115 — Building a Denoising Diffusion Probabilistic
 Model (DDPM)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

Imagine restoring a photo that got dirty in many small stages: every
day a little more dust settled on it. A denoising diffusion
probabilistic model, or DDPM, learns the cleaning process in reverse.
During training we take a clean image, add measured amounts of dust
(Gaussian noise) at timesteps t = 0, 1, 2, and teach a small network
to name the exact dust it sees. Once the network can name dust at any
dirtiness level, we start from a fully dusty image and repeatedly ask
it to remove one thin layer at a time, walking t backwards from full
noise to a clean, freshly invented picture. This module builds the
whole machine on toy two-dimensional data, small enough to check
every number by hand.

SECTION 2 — USE CASES

2.1 Unconditional image generation

Unconditional generation is the card's first scenario and the purest
statement of what a DDPM is for: sample images that look like the
training set without any input at all. The recipe has two halves. The
forward half destroys: at training time we draw a clean image x_0, a
random timestep t, and a fixed Gaussian dust vector eps, then form
the noised x_t with the closed-form blend x_t = sqrt(alpha_bar_t)
times x_0 plus sqrt(1 - alpha_bar_t) times eps. The network sees only
(x_t, t) and is trained with a plain mean-squared-error loss (card
60) to predict eps, and backward() (card 30) updates it.
The reverse half creates: starting from pure standard-normal noise,
the sampler asks the same network to estimate eps at every timestep
and peels one layer of dust off after another. Because the training
signal is a simple regression target, training is stable without the
adversarial games of GANs (a card-listed pro). This
module is that exact pipeline in miniature: two-dimensional points
instead of images, twelve timesteps instead of a thousand, and a
small MLP instead of a U-Net, so the whole life cycle from schedule
to samples runs and converges on a CPU in
seconds. The quality benchmarks the card names, FID and Inception
Score, are image-model metrics that need deep feature extractors;
on this toy the honest equivalents are the loss drop and how close
generated points land to the true data clusters, both asserted in
the self-checks.

2.2 Text-to-image generation (with conditioning)

The card's second scenario extends the same machine with a steering
wheel. In text-to-image diffusion the eps-predictor receives a third
input besides (x_t, t): a conditioning vector describing what the
picture should contain, typically a CLIP text embedding produced by
a contrastive encoder (card 114 built that family of encoders). The
U-Net backbone injects the text vector through cross-attention
layers, so every denoising step is guided by the prompt, and the
forward noising process stays exactly the machinery of this module,
unchanged. Classifier-free guidance is the training trick that makes
the conditioning sharp: during training the text conditioning is
randomly dropped, so the network learns both a conditional and an
unconditional score, and at sampling time the difference between the
two predictions is exaggerated along the text direction. Latent
diffusion models such as Stable Diffusion, which the card lists as a
related algorithm, push the same idea one level up by running the
entire diffusion process in the compressed latent space of a frozen
autoencoder (card 88 built that compression idea), which is what
makes consumer-GPU text-to-image practical. The key insight a
beginner should keep: conditioning changes what the network predicts
eps WITH, never HOW the schedule, the closed-form blend, or the
reverse loop work. Every piece of this module therefore still
applies; the toy trainer here is the unconditional limit of the same
code path, which is exactly why mastering it first pays off when the
conditioning machinery arrives.

2.3 Image inpainting and super-resolution

The card's third scenario reuses the reverse process as a repair
shop instead of a factory. For inpainting, some pixels of a real
image are missing or damaged; for super-resolution, the whole image
exists but at a low resolution. Diffusion solves both the same way:
the known region acts as a conditioning input to the eps-predictor,
and during the reverse loop each proposed x_t is re-blended so the
known pixels stay fixed to the conditioning data while the unknown
pixels evolve freely from noise. The classic recipe keeps a binary
mask, applies this module's forward closed form to the known
region at every reverse step, and combines it with the sampler's
estimate for the unknown region, so the mask boundary stays
smooth because both regions share the same alpha_bar schedule. The
SR3 model the card family references does super-resolution the same
way with the low-resolution image as the conditioning input and a
U-Net that concatenates it to x_t. Diffusion beats a single
deterministic pass here because the reverse process
models a distribution of plausible repairs: run it twice with
different noise and you get two different, equally valid completions,
the diversity the card lists in its pros. This
module's generation check is the smallest honest version of that
claim: the reverse sampler, started from different noise draws,
produces different point clouds that both land on the two true data
clusters, and the self-checks assert the generated samples'
statistical distance to the cluster means.

2.4 Anomaly detection from diffusion reconstruction error

A trained diffusion model is also a measuring instrument, a use the
card's purpose statement ("reverse a Markov diffusion process")
naturally supports. The idea: the eps-predictor learned what normal
data looks like at every noise level, so if we forward-noise a test
sample to some timestep and ask the network to denoise it back, the
reconstruction error concentrates exactly where the sample deviates
from the training distribution. In industrial inspection this gives
per-pixel defect maps: run the reverse process conditioned on the
input image, subtract the reconstruction from the input, and the
difference map highlights scratches, dents, and contamination that
never appeared in training, with an error-magnitude threshold
separating pass from fail. The same recipe powers medical screening
and fraud detection on tabular data, where the two-cluster toy of
this module is the actual data
shape: a point far from both clusters reconstructs badly, exactly
like the outlier it is. The noise schedule then becomes a
sensitivity dial: more noising destroys fine local detail
while preserving coarse structure, so sweeping the conditioning
timestep t localizes defects at different scales. The per-sample
error uses the same squared-difference reduction as the training
loss (cards 15 and 60), so the machinery carries
over unchanged. Diffusion is competitive against
autoencoder-based anomaly detectors because no compressed
bottleneck has to be designed; the model sees the raw input at every
scale, and the only design choices are the ones this module already
exposes: T, the beta schedule, and the reverse-step count.

2.5 Synthetic data generation for small datasets

When a dataset has only a few hundred rows, every machine-learning
model trained on it overfits, and one honest remedy is to train a
generative model on the real rows and sample synthetic rows from it,
keeping the real rows untouched (a clone, card 10) while the
synthetic ones pad the training set. Diffusion is currently the
strongest family for this on tabular and low-dimensional data
because it trains stably on small batches with a plain regression
loss (card 60) and has no mode-dropping failure modes like GANs.
The two-cluster dataset of this module is the tabular case in its
smallest form: two Gaussian customer segments, two features each,
256 real rows. The demo trains the eps-predictor, runs the reverse
sampler, and checks that synthetic rows land on the true segments,
with the self-check asserting the mean distance of generated points
to the nearest cluster mean and the fraction of points inside a
one-unit radius. Balance matters as much as location: if the
sampler collapsed onto one cluster, the synthetic dataset would
silently delete a customer segment, so the demo also counts
generated points per cluster and asserts both clusters receive a
healthy share. That check is what practitioners should steal:
distributional quality is not one number but a small battery of
cheap, decidable assertions, run under a fixed seed so every rerun
of the data-augmentation pipeline is reproducible and auditable
before any synthetic row reaches a training set.

2.6 Benchmarking beta schedules and the NFE-quality tradeoff

The card's benchmark metrics list pairs quality scores (FID, IS)
with the number of function evaluations (NFE), because diffusion
models live on a quality-versus-compute curve whose two main knobs
are the beta schedule and the sampling step count. This scenario is
the engineering habit of measuring that curve instead of guessing
it. On the schedule axis, the linear ramp from small to large beta
is the classic baseline of Ho et al., while the cosine schedule of
Nichol and Dhariwal, recommended by the card's notes for quality,
reshapes alpha_bar to decay like a cosine so information survives
longer at mid timesteps; the schedule prover built into this module
makes such comparisons auditable, because it
verifies the cumprod construction, the strict monotone decrease of
alpha_bar, and the crossover timestep where the signal coefficient
sqrt(alpha_bar_t) hands dominance to the noise coefficient
sqrt(1 - alpha_bar_t). On the NFE axis, plain DDPM sampling spends
one network evaluation per trained timestep, so a thousand-step
model costs a thousand forwards per image, the card's listed con of
slow sampling; DDIM, the card's related fast
sampler, reuses the same trained network to cut that to roughly
fifty deterministic steps. This module's sampler is the plain DDPM
loop with noise re-injection between steps and none at t = 0, and
its honest small-scale analogue of the NFE study is watching
which timestep band the generated points stabilize in, visible in
the reverse trajectories of the figure.

2.7 Auditing the forward-process math on CPU

Every production diffusion codebase carries a handful of silent
arithmetic assumptions, and this module is the audit kit that
checks them on hardware anyone owns (a scenario grounded in the
card's implementation guide). The first audit item is torch.cumprod:
alpha_bar is defined as the cumulative product of (1 - beta), and on
this exact build the module verifies that the vectorized
cumprod matches an explicit sequential product to within one float32
unit in the last place but is not bit-identical, so the assertion
uses allclose with a tolerance instead of equality, a finding
recorded in the assumptions section. The second item is
monotonicity: with strictly positive betas, alpha_bar must decrease
strictly, a one-line check with the all() reduction (card 15) that
catches sign errors in hand-rolled schedules before training
wastes a GPU-week. The third is the closed-form blend itself: given
a fixed eps, x_t is an exact affine function of x_0, so recovering
eps from (x_t, t, x_0) must reproduce the original to float
round-off, and the one-step Markov chain must agree with the closed
form only in distribution, never per-sample, a distinction the
module demonstrates. Boundary timesteps
are audited the same way: at t = 0 the signal coefficient is
nearly one, and at t = T - 1 the marginals of x_t must sit in a
band around the standard normal. Running this audit on a CPU before
every GPU port is the cheapest regression test a
diffusion codebase can have.

2.8 Education: the smallest complete DDPM a beginner can hold

The card's dependency list names three components, a noise schedule,
a timestep embedding, and a denoising backbone, and this module is
the smallest assembly of all three that still trains, samples, and
passes hard assertions, its own use case in a curriculum.
Every production-sized choice is scaled down but preserved in kind:
the thousand timesteps become twelve, the U-Net becomes a
three-layer MLP with a sinusoidal timestep embedding re-derived
inline exactly as card 104 built for positions, and the image
batch becomes a two-dimensional two-cluster point cloud, chosen
because generated quality is checkable with a ruler, not a
neural judge. The pedagogy runs on verification rather than trust:
the loss drop from initial to final is asserted with margin, the
generated samples' distances to the true cluster means are asserted
with margin, and the determinism of the whole pipeline under
SEED = 42 is asserted with torch.equal, so a student who reruns the
module sees identical numbers and can compare their own
modifications against a fixed baseline. The exercise track
hands over the three prover skills a diffusion engineer actually
uses: schedule proofs, loss-equivalence proofs, and a full
train-and-sample run whose thresholds the student verifies
empirically first, exactly the workflow this module's author
followed to calibrate its own assertions. Nothing here needs a GPU,
a dataset download, or a deep feature extractor; only the
fixed seed and a CPU, which is precisely what makes it a reliable
first lesson in modern generative modeling.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0, validated
  on 2.15.0+cpu. The sandbox is CPU-only and headless; the demo
  never calls .cuda() and every expected outcome below holds on any
  host, CPU or GPU (thresholds keep at least a 40 percent margin so
  GPU float nondeterminism cannot flip them).
- VERIFIED on this build: torch.cumprod(1 - betas, dim=0) equals an
  explicit sequential float32 running product to within one unit in
  the last place (max 3e-8) but is NOT bit-identical
  (torch.equal is False). The schedule checks therefore assert
  allclose with atol 1e-7 and never equality, and the discrepancy is
  documented here rather than hidden.
- VERIFIED: with strictly positive betas, alpha_bar is strictly
  decreasing (checked with the all() reduction, card 15); with the
  default schedule (T = 12, betas 0.02 to 0.5) the signal and noise
  coefficients cross at t = 5 (alpha_bar_5 about 0.427, alpha_bar_4
  about 0.560).
- VERIFIED: given a fixed eps, the closed form is an exact affine
  map; recovering eps from (x_t, t, x_0) reproduces eps to 5e-7.
  The one-step Markov chain with fresh noise per step differs from
  the closed form per-sample; the two agree only in distribution,
  and the module never claims otherwise.
- VERIFIED: beta = 0 everywhere leaves alpha_bar exactly 1 and x_t
  bit-identical to x_0; beta = 1 everywhere collapses alpha_bar to
  exactly 0, the square roots stay finite, and x_T equals eps
  exactly, but the reverse step's x0_hat estimate divides by
  sqrt(alpha_bar) = 0 and yields NaN — the real numerics of a
  collapsed schedule, demonstrated rather than hidden. Betas
  outside [0, 1] are rejected at construction (fail fast) because
  1 - beta would go negative and sqrt(alpha_bar) would be NaN.
- VERIFIED: the classic table-based timestep embedding
  nn.Embedding(T, dim) raises IndexError "index out of range in
  self" for t = T and for t = -1 alike; the sinusoidal formula
  embedding used by this module's predictor is defined for any
  integer t and never raises. The lab itself fails fast with
  ValueError on out-of-range t before any tensor is indexed.
- VERIFIED: at t = T - 1 the marginals of x_t sit in a band around
  the standard normal (mean per dim within 0.3 of zero, std within
  0.9 to 1.15, measured over 20,000 samples); the small residual
  mean shift equals sqrt(alpha_bar_T) times the cluster center,
  about 0.26 here, and is stated rather than hidden.
- Scope: data is 2-D (two Gaussian clusters), the eps-predictor is
  a small MLP with a sinusoidal t-embedding (card 104), T = 12, 600
  training iterations; the card's thousand-step U-Net image
  pipeline and cosine schedule are narrated in the use cases but
  deliberately not rebuilt, to keep the module deterministic, CPU
  fast, and under a minute of wall time.
- Training and sampling numbers are deterministic under SEED = 42
  on CPU (verified by rerun); they are honest fixed-seed statistics,
  not distributional guarantees, and are always labeled as such.
  Any wall-clock numbers are stochastic — indicative only.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is needed: the card's input is
  "clean images of shape (batch, C, H, W)", and the module's toy
  instantiation is two-dimensional point data. All inputs are
  synthetic, self-generated (CC0 — no license restrictions) and
  fully specified by the code in this file: two Gaussian clusters
  of shape (N, 2) drawn with torch.Generator seeded from the fixed
  SEED = 42 (cluster centers at (+1.8, +1.8) and (-1.8, -1.8),
  per-coordinate std 0.3), plus the Gaussian noise vectors and
  uniform timesteps of the training loop, all drawn from explicitly
  seeded generators. No dataset name, URL, or license is claimed,
  because none is used.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — the card mandates PyTorch (torch.cumprod for
  alpha_bar, torch.nn for the eps-predictor MLP, torch.optim for
  training, torch.Generator for determinism).
- matplotlib >= 3.5 (Section D figure only).
- Standard library otherwise: math, dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the beta schedule exists once in betas(), alpha_bar is
  always its cumulative product, and every coefficient in the
  forward blend, the training loop, and the reverse sampler is
  derived from that single table.
- Dataclasses: DDPMLab is a @dataclass so a configuration is
  trivially constructible, inspectable, and comparable; the edge
  and walkthrough classes follow suit.
- Single responsibility: forward math (Section A), failure
  demonstration (Section B), teaching narration (Section C), and
  plotting (Section D) never share a method.
- Fail fast with actionable messages: the constructor validates T,
  the beta range and the embedding widths before any tensor
  exists; q_sample validates x0, eps and t and names the legal
  timestep range in the error message.
- Reproducibility: every random draw comes from an explicit
  torch.Generator seeded from SEED, the model is initialized under
  torch.manual_seed(SEED), and the whole pipeline is verified
  bit-stable under reruns; wall-clock times are the only
  stochastic output and are labeled indicative.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): betas() returns a (12,) float tensor from
  0.02 to 0.5; alpha_bar() returns the cumulative product, strictly
  decreasing from 0.98 to about 0.0208; check_schedule() reports
  the cumprod-vs-loop max difference <= 1e-7 and the crossover
  t = 5; q_sample with a fixed eps reproduces the closed-form blend
  and eps is recovered to <= 1e-6; at t = 0 the signal coefficient
  sqrt(alpha_bar_0) is about 0.990; at t = T - 1 the x_t marginals
  sit within the verified band around N(0, 1); the two algebraic
  forms of the reverse posterior mean agree to <= 1e-6; training
  runs 600 seeded iterations with the initial loss about 0.87 and
  the final loss about 0.27 (asserted: final < 0.5 x initial and
  final < 0.45); sampling generates 100 points whose mean distance
  to the nearest cluster mean is about 0.4 (asserted < 0.8) with
  at least 80 percent of points within 1.0, and both clusters
  receive at least 20 points; a second run with the same seed is
  bit-identical (torch.equal).
- Edge cases (Section B): seven printed lines — missing value
  (beta_start=None -> TypeError), empty input (a (0, 2) batch is
  legal on this build, verified), wrong type (x0 as a nested list
  -> TypeError), extreme value (beta = 1 collapses alpha_bar to
  exactly 0: forward finite, x_T == eps, reverse x0_hat NaN;
  beta > 1 rejected with ValueError), beta = 0 (identity forward,
  x_t bit-identical to x_0), t out of range (the lab's ValueError
  fail-fast plus the real nn.Embedding IndexError "index out of
  range in self"), and the t boundary behaviors (t = 0 no-noise
  step, t = T - 1 near-standard-normal band).
- ELI5 walkthrough: eight "STEP k/8" lines narrate the dust-removal
  story on a seeded toy batch, from the schedule table through the
  exact blend, the crossover, the training loss drop, the reverse
  loop, to the generation check and determinism.
- Figure: figures/fig_card_115_ddpm.png exists, non-blank, with
  (a) forward threads from data to noise plus reverse threads from
  noise back to generated points, (b) the beta and alpha_bar
  schedule with the sqrt blending curves and the crossover
  marked, (c) the training loss curve plus the before/after
  scatter of real clusters against generated samples.
- Self-checks: main() ends with assertions over every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Schedule prover: assert that alpha_bar is the strictly
decreasing cumulative product of (1 - beta) by comparing against an
explicit sequential product, and that the closed-form x_t is exact
under a fixed eps. Hint: build the running product in a Python loop
over betas and compare with torch.allclose (cumprod is not
bit-identical on this build); recover eps with the inverse affine
map and check the max absolute error.

Exercise 2 — Loss prover: assert that the epsilon-prediction
training loss equals the squared error between the true noise and
the predicted noise on crafted tensors. Hint: compare
F.mse_loss(pred, eps) with ((eps - pred) ** 2).mean() and with the
per-sample row sums ((eps - pred) ** 2).sum(dim=1) (cards 15 and
60); craft pred = eps + delta so every entry of the per-sample view
is a known constant.

Exercise 3 — Trainer plus sampler: run the seeded training and the
reverse sampler, then assert the loss drop and the generated-sample
quality with margins you verified first. Hint: use DDPMLab.train()
and DDPMLab.sample(); print the initial and final losses and the
generated distances BEFORE choosing thresholds (the module's own
margins were calibrated exactly that way), then assert final loss
< 0.5 x initial and mean distance to the nearest cluster mean
< 0.8.

SECTION 9 — HOW TO RUN

    python card_115_ddpm_module.py

Saves figure figures/fig_card_115_ddpm.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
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

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # fixed random seed: every run of the demo is identical
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Toy-data geometry (2-D two-cluster data): cluster centers sit at
# +/- CLUSTER_CENTER on every coordinate, so the nearest-mean distance
# of a random point is large enough to make the generation check honest.
CLUSTER_CENTER = 1.8
CLUSTER_STD = 0.3


def sinusoidal_timestep_embedding(
    t: torch.Tensor, dim: int, base: float = 10000.0
) -> torch.Tensor:
    """
    Sinusoidal timestep embedding, re-derived inline.

    The same ladder card 104 built for sequence positions, applied to
    diffusion timesteps: frequency w_i = base^(-2i/dim), even output
    channels hold sin(t * w_i), odd channels hold cos(t * w_i). The
    convention for odd dim follows card 104: sin fills all ceil(dim/2)
    even channels with all ceil(dim/2) frequencies; cos fills the
    floor(dim/2) odd channels with the first floor(dim/2) frequencies.

    Parameters
    ----------
    t : torch.Tensor
        Integer timestep indices of shape (N,).
    dim : int
        Embedding width (>= 2).
    base : float
        Frequency base (> 1 so the ladder decreases geometrically).

    Returns
    -------
    torch.Tensor
        Float tensor of shape (N, dim), every entry inside [-1, 1].

    Raises
    ------
    TypeError
        If t is not a torch.Tensor of integer dtype.
    ValueError
        If dim < 2 or base <= 1.
    """
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"t must be a torch.Tensor, got {type(t).__name__}")
    if not (t.dtype == torch.long or not t.is_floating_point()):
        # integer/boolean dtypes are fine; floats are not timesteps
        if t.is_floating_point():
            raise TypeError(f"t must be an integer tensor, got {t.dtype}")
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"dim must be int, got {type(dim).__name__}")
    if dim < 2:
        raise ValueError(f"dim must be >= 2, got {dim}")
    if base <= 1.0:
        raise ValueError(f"base must be > 1, got {base}")
    half = (dim + 1) // 2
    k = torch.arange(half, dtype=torch.float32)
    freqs = torch.exp(k * (-math.log(base) / dim))  # stable ladder
    angles = t.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.zeros(t.shape[0], dim)
    emb[:, 0::2] = torch.sin(angles)
    emb[:, 1::2] = torch.cos(angles[:, : dim // 2])
    return emb


class EpsNet(nn.Module):
    """
    The eps-predictor: a small time-conditioned MLP.

    The card's U-Net backbone scaled down to a three-layer MLP. It
    receives the noised batch x_t and the integer timesteps t, embeds
    each t with the sinusoidal formula of
    :func:`sinusoidal_timestep_embedding` (card 104's construction),
    concatenates embedding and input, and predicts the noise eps that
    produced x_t — the "predict noise, not x0" choice the card's
    notes recommend for stable training.

    The formula embedding is defined for ANY integer t; a table-based
    nn.Embedding alternative raises IndexError beyond T instead (the
    real failure the edge section demonstrates).

    Parameters
    ----------
    data_dim : int
        Feature dimension of the data (2 for the toy clusters).
    t_dim : int
        Width of the sinusoidal timestep embedding.
    hidden : int
        Hidden width of the MLP.
    """

    def __init__(self, data_dim: int = 2, t_dim: int = 16, hidden: int = 64) -> None:
        super().__init__()
        self.t_dim = t_dim
        self.net = nn.Sequential(
            nn.Linear(data_dim + t_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, data_dim),
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Predict eps from (x_t, t).

        Parameters
        ----------
        x : torch.Tensor
            Noised batch of shape (N, data_dim), float dtype.
        t : torch.Tensor
            Integer timesteps of shape (N,) — or any shape, which is
            broadcast against x's first dimension.

        Returns
        -------
        torch.Tensor
            Predicted noise, same shape as x.
        """
        if not isinstance(t, torch.Tensor):
            # accept a plain int by expanding it to the batch size
            if isinstance(t, bool) or not isinstance(t, int):
                raise TypeError(f"t must be int or torch.Tensor, got {type(t).__name__}")
            t = torch.full((x.shape[0],), t, dtype=torch.long)
        emb = sinusoidal_timestep_embedding(t, self.t_dim)
        return self.net(torch.cat([x, emb], dim=1))


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class DDPMLab:
    """
    A denoising diffusion probabilistic model in miniature.

    The "dust-removal inspector": it owns the noise schedule (the
    betas and their cumulative product alpha_bar), the closed-form
    forward blend q(x_t | x_0), the seeded trainer for the
    eps-predictor, and the reverse sampler that walks a batch from
    pure noise back to data. Everything the card's implementation
    guide names — schedule, closed-form noising, eps-prediction MSE
    training, and the reverse update — lives here exactly once (DRY).

    Attributes
    ----------
    T : int
        Number of diffusion timesteps (0 .. T-1).
    beta_start : float
        First beta of the linear schedule.
    beta_end : float
        Last beta of the linear schedule.
    t_embed_dim : int
        Width of the sinusoidal timestep embedding.
    hidden_dim : int
        Hidden width of the eps-predictor MLP.
    seed : int
        Seed for every generator in training and sampling, so the
        demo is bit-reproducible.
    """

    T: int = 12
    beta_start: float = 0.02
    beta_end: float = 0.5
    t_embed_dim: int = 16
    hidden_dim: int = 64
    seed: int = SEED

    def __post_init__(self) -> None:
        """Validate constructor inputs — fail fast, before any tensor exists."""
        # bool is a subclass of int, so exclude it explicitly: True is a
        # bug here, not a timestep count or a width.
        if isinstance(self.T, bool) or not isinstance(self.T, int):
            raise TypeError(f"T must be int, got {type(self.T).__name__}")
        if isinstance(self.beta_start, bool) or not isinstance(
            self.beta_start, (int, float)
        ):
            raise TypeError(
                f"beta_start must be int or float, got {type(self.beta_start).__name__}"
            )
        if isinstance(self.beta_end, bool) or not isinstance(
            self.beta_end, (int, float)
        ):
            raise TypeError(
                f"beta_end must be int or float, got {type(self.beta_end).__name__}"
            )
        if isinstance(self.t_embed_dim, bool) or not isinstance(self.t_embed_dim, int):
            raise TypeError(
                f"t_embed_dim must be int, got {type(self.t_embed_dim).__name__}"
            )
        if isinstance(self.hidden_dim, bool) or not isinstance(self.hidden_dim, int):
            raise TypeError(
                f"hidden_dim must be int, got {type(self.hidden_dim).__name__}"
            )
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be int, got {type(self.seed).__name__}")
        if self.T < 2:
            raise ValueError(f"T must be >= 2, got {self.T}")
        # betas outside [0, 1] make 1 - beta negative and alpha_bar's
        # square root NaN — reject at the door with a clear reason.
        if not 0.0 <= self.beta_start <= self.beta_end <= 1.0:
            raise ValueError(
                "betas must satisfy 0 <= beta_start <= beta_end <= 1 "
                f"(got {self.beta_start} .. {self.beta_end}); outside this "
                "range 1 - beta goes negative and sqrt(alpha_bar) is NaN"
            )
        if self.t_embed_dim < 2:
            raise ValueError(f"t_embed_dim must be >= 2, got {self.t_embed_dim}")
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")

    # ------------------------------------------------------------------
    # The noise schedule
    # ------------------------------------------------------------------
    def betas(self) -> torch.Tensor:
        """
        The linear beta schedule: T values from beta_start to beta_end.

        beta_t is the per-step noise intensity; alpha_t = 1 - beta_t is
        the per-step signal retention. The card's notes mention the
        cosine schedule as the quality upgrade; the linear ramp is
        kept here because every coefficient is checkable by hand.
        """
        return torch.linspace(self.beta_start, self.beta_end, self.T)

    def alpha_bar(self) -> torch.Tensor:
        """
        alpha_bar_t = cumprod of (1 - beta), the retained-signal table.

        alpha_bar_t is the TOTAL signal that survives from x_0 to x_t,
        so 1 - alpha_bar_t is the total noise variance. Verified on
        this build: torch.cumprod matches a sequential product to one
        unit in the last place but is not bit-identical — callers
        compare with allclose, never torch.equal (see Section 3).
        """
        return torch.cumprod(1.0 - self.betas(), dim=0)

    def check_schedule(self) -> Dict[str, object]:
        """
        Audit the schedule: cumprod vs loop, monotonicity, crossover.

        Returns
        -------
        dict
            strict : bool — alpha_bar strictly decreasing (positive
                betas), checked with the all() reduction (card 15);
            cumprod_vs_loop_max_diff : float — largest absolute
                difference against an explicit sequential product;
            crossover_t : int or None — first t where the signal
                coefficient sqrt(alpha_bar_t) hands dominance to the
                noise coefficient sqrt(1 - alpha_bar_t), i.e. the
                first t with alpha_bar_t <= 0.5 (None when the
                schedule never crosses, e.g. all betas zero);
            crossover_bracket_ok : bool — alpha_bar halves around 0.5;
            signal_coeffs, noise_coeffs : lists — the two blending
                coefficients over t.
        """
        betas = self.betas()
        ab = self.alpha_bar()
        # Explicit sequential product: the definition of cumprod, done
        # the slow way on purpose so the vectorized op is audited.
        running: List[torch.Tensor] = []
        acc = torch.ones((), dtype=torch.float32)
        for t in range(self.T):
            acc = acc * (1.0 - betas[t])
            running.append(acc.clone())
        loop = torch.stack(running)
        signal = ab.sqrt()
        noise = (1.0 - ab).sqrt()
        below = (signal <= noise).nonzero()
        crossover = int(below[0].item()) if below.numel() > 0 else None
        bracket_ok = crossover is None or (
            bool(ab[crossover] <= 0.5) and bool(ab[crossover - 1] > 0.5)
        )
        return {
            "strict": bool((ab[1:] < ab[:-1]).all()) if self.T > 1 else True,
            "cumprod_vs_loop_max_diff": float((ab - loop).abs().max()),
            "crossover_t": crossover,
            "crossover_bracket_ok": bracket_ok,
            "signal_coeffs": signal.tolist(),
            "noise_coeffs": noise.tolist(),
        }

    # ------------------------------------------------------------------
    # The forward (noising) process
    # ------------------------------------------------------------------
    def _validate_pair(self, tensor: object, name: str, eps: bool = False) -> None:
        """Shared shape/dtype validation for x0 and eps tensors."""
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor, got {type(tensor).__name__}"
            )
        if not tensor.is_floating_point():
            raise TypeError(
                f"{name} must be a floating-point tensor, got dtype {tensor.dtype}"
            )
        if tensor.dim() < 1:
            raise ValueError(
                f"{name} must have at least one dimension, got shape "
                f"{tuple(tensor.shape)}"
            )
        if eps and tensor.shape == torch.Size([0]):
            return  # an empty batch carries no values to check further

    def _validate_t(self, t: object) -> None:
        """Fail fast on timesteps outside the legal range [0, T-1]."""
        if isinstance(t, bool) or not isinstance(t, (int, torch.Tensor)):
            raise TypeError(
                f"t must be int or an integer torch.Tensor, got {type(t).__name__}"
            )
        if isinstance(t, int):
            if not 0 <= t < self.T:
                raise ValueError(f"t must be in [0, {self.T - 1}], got {t}")
            return
        if t.is_floating_point():
            raise TypeError(f"t must be an integer tensor, got {t.dtype}")
        if t.numel() > 0:
            bad = (t < 0) | (t >= self.T)
            if bool(bad.any()):
                raise ValueError(
                    f"t must be in [0, {self.T - 1}]; got out-of-range values "
                    f"at {int(bad.sum().item())} position(s)"
                )

    def q_sample(self, x0: torch.Tensor, t: object, eps: torch.Tensor) -> torch.Tensor:
        """
        The closed-form forward sample x_t ~ q(x_t | x_0).

        With mean sqrt(alpha_bar_t) * x_0 and variance
        (1 - alpha_bar_t), the reparameterized draw is the exact
        affine blend

            x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps

        — exact for a FIXED eps, so the inverse map recovers eps up to
        float round-off (asserted in the demo). Batched t (shape (N,))
        is supported for training; scalar t is supported for teaching.

        Parameters
        ----------
        x0 : torch.Tensor
            Clean data, floating, shape (N, D) or any (N, ...) batch.
        t : int or torch.Tensor
            Timestep index in [0, T-1], or an integer tensor (N,).
        eps : torch.Tensor
            The fixed Gaussian noise, same shape as x0.

        Returns
        -------
        torch.Tensor
            The noised batch, same shape as x0.

        Raises
        ------
        TypeError, ValueError
            On non-tensor inputs, non-float x0/eps, mismatched shapes,
            or t outside [0, T-1].
        """
        self._validate_pair(x0, "x0")
        self._validate_pair(eps, "eps", eps=True)
        if eps.shape != x0.shape:
            raise ValueError(
                f"eps must have the same shape as x0; got {tuple(eps.shape)} "
                f"vs {tuple(x0.shape)}"
            )
        self._validate_t(t)
        ab = self.alpha_bar()
        if isinstance(t, torch.Tensor):
            # (N,) timesteps -> (N, 1, 1, ...) so broadcasting follows
            # the batch dimension of any (N, ...) input.
            s = ab[t].view(-1, *([1] * (x0.dim() - 1)))
        else:
            s = ab[t]  # 0-dim scalar broadcasts over the whole batch
        return s.sqrt() * x0 + (1.0 - s).sqrt() * eps

    def forward_chain(
        self, x0: torch.Tensor, generator: Optional[torch.Generator] = None
    ) -> torch.Tensor:
        """
        The one-step Markov chain, as a full trajectory.

        x_{t} = sqrt(alpha_t) * x_{t-1} + sqrt(beta_t) * fresh noise,
        iterated from t = 1 to T-1. This is the "dust settles one day
        at a time" view: it agrees with :meth:`q_sample` in
        DISTRIBUTION at every t, but never per-sample, because each
        step draws fresh noise (the demo states this distinction).

        Returns
        -------
        torch.Tensor
            Trajectory of shape (T, N, D): row t is x_t, row 0 is x_0.
        """
        self._validate_pair(x0, "x0")
        if generator is None:
            generator = torch.Generator().manual_seed(self.seed)
        betas = self.betas()
        states = [x0]
        x = x0
        for t in range(1, self.T):
            fresh = torch.randn(x.shape, generator=generator)
            x = (1.0 - betas[t]).sqrt() * x + betas[t].sqrt() * fresh
            states.append(x)
        return torch.stack(states)

    # ------------------------------------------------------------------
    # Toy data and the eps-predictor
    # ------------------------------------------------------------------
    def make_two_clusters(
        self,
        n_points: int = 256,
        center: float = CLUSTER_CENTER,
        std: float = CLUSTER_STD,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        The synthetic dataset: two well-separated Gaussian clusters.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            data of shape (n_points, 2) — half the points around
            (+center, +center), half around (-center, -center) — and
            the (2, 2) tensor of the two cluster means, in that order.
        """
        if generator is None:
            generator = torch.Generator().manual_seed(self.seed)
        if n_points < 2:
            raise ValueError(f"n_points must be >= 2, got {n_points}")
        half = n_points // 2
        first = torch.randn((half, 2), generator=generator) * std + center
        second = torch.randn((n_points - half, 2), generator=generator) * std - center
        data = torch.cat([first, second])
        means = torch.tensor([[center, center], [-center, -center]])
        return data, means

    def time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """The lab's timestep embedding — delegates to the shared formula (DRY)."""
        return sinusoidal_timestep_embedding(t, self.t_embed_dim)

    def build_predictor(self) -> EpsNet:
        """
        A freshly initialized eps-predictor, deterministically.

        The MLP layers draw their initial weights from the global RNG,
        so the global seed is set HERE (at call time, never at import
        time) to keep every run identical.
        """
        torch.manual_seed(self.seed)
        return EpsNet(t_dim=self.t_embed_dim, hidden=self.hidden_dim)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        data: Optional[torch.Tensor] = None,
        iterations: int = 600,
        lr: float = 3e-3,
        batch_size: int = 128,
    ) -> Dict[str, object]:
        """
        Train the eps-predictor with the card's simple objective.

        Each iteration draws a batch of clean points, random
        timesteps t ~ U{0..T-1}, and fixed noise eps; forms x_t with
        the closed-form blend; and minimizes the MSE between the
        prediction and eps (card 60) via Adam. Gradients flow because
        the model's parameters carry requires_grad=True (card 29) and
        each loss.backward() walks the graph (card 30).

        Returns
        -------
        dict
            model : EpsNet — the trained predictor;
            losses : list of float — the per-iteration MSE;
            init_loss : float — mean of the first 10 losses;
            final_loss : float — mean of the last 20 losses.
        """
        if data is None:
            data, _ = self.make_two_clusters()
        self._validate_pair(data, "data")
        if data.shape[0] == 0:
            raise ValueError("cannot train on an empty dataset")
        generator = torch.Generator().manual_seed(self.seed)
        model = self.build_predictor()
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        ab = self.alpha_bar()
        n = data.shape[0]
        losses: List[float] = []
        model.train()
        for _ in range(iterations):
            idx = torch.randint(0, n, (batch_size,), generator=generator)
            x0 = data[idx]
            t = torch.randint(0, self.T, (batch_size,), generator=generator)
            eps = torch.randn(x0.shape, generator=generator)
            x_t = self.q_sample(x0, t, eps)
            loss = F.mse_loss(model(x_t, t), eps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        return {
            "model": model,
            "losses": losses,
            "init_loss": sum(losses[:10]) / min(10, len(losses)),
            "final_loss": sum(losses[-20:]) / min(20, len(losses)),
        }

    # ------------------------------------------------------------------
    # The reverse (denoising) process
    # ------------------------------------------------------------------
    def reverse_step(
        self, x_t: torch.Tensor, t: int, eps_hat: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One closed-form reverse update, using the predicted eps.

        First the predictor's eps_hat is translated into an estimate
        of the clean data,

            x0_hat = (x_t - sqrt(1 - alpha_bar_t) * eps_hat)
                     / sqrt(alpha_bar_t)

        then the closed-form posterior mean of q(x_{t-1} | x_t, x_0)
        is evaluated at x0_hat (with alpha_bar_{-1} := 1),

            mean = [sqrt(alpha_bar_{t-1}) * beta_t / (1 - alpha_bar_t)]
                   * x0_hat
                 + [sqrt(alpha_t) * (1 - alpha_bar_{t-1})
                    / (1 - alpha_bar_t)] * x_t

        and the posterior standard deviation is

            sigma_t = sqrt((1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
                           * beta_t).

        This x0_hat form is algebraically identical to the direct
        eps form mean = (x_t - beta_t / sqrt(1 - alpha_bar_t) *
        eps_hat) / sqrt(alpha_t); the demo asserts the equivalence.

        Returns
        -------
        tuple of (torch.Tensor, torch.Tensor)
            (mean, sigma) — sigma is a 0-dim tensor, exactly zero at
            t = 0 so the LAST step adds no noise (the sampler relies
            on this).
        """
        self._validate_t(t)
        betas = self.betas()
        ab = self.alpha_bar()
        ab_prev = ab[t - 1] if t > 0 else torch.tensor(1.0)
        x0_hat = (x_t - (1.0 - ab[t]).sqrt() * eps_hat) / ab[t].sqrt()
        coef_x0 = ab_prev.sqrt() * betas[t] / (1.0 - ab[t])
        coef_xt = (1.0 - betas[t]).sqrt() * (1.0 - ab_prev) / (1.0 - ab[t])
        mean = coef_x0 * x0_hat + coef_xt * x_t
        if t > 0:
            variance = (1.0 - ab_prev) / (1.0 - ab[t]) * betas[t]
            sigma = variance.sqrt()
        else:
            sigma = torch.tensor(0.0)  # no noise at t = 0, by design
        return mean, sigma

    def reverse_step_eps_form(
        self, x_t: torch.Tensor, t: int, eps_hat: torch.Tensor
    ) -> torch.Tensor:
        """
        The same posterior mean in the direct eps form (for the
        algebra-equivalence check the demo asserts).
        """
        self._validate_t(t)
        betas = self.betas()
        ab = self.alpha_bar()
        return (x_t - betas[t] / (1.0 - ab[t]).sqrt() * eps_hat) / (
            1.0 - betas[t]
        ).sqrt()

    @torch.no_grad()  # sampling is inference: never build a graph here (card 31)
    def sample(
        self,
        model: nn.Module,
        n_samples: int = 100,
        seed: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Generate data by running the reverse process from pure noise.

        The loop runs t = T-1 down to 0. At each step the predictor
        estimates eps, :meth:`reverse_step` forms the posterior mean,
        and STANDARD GAUSSIAN NOISE IS RE-INJECTED between steps —
        the stochasticity the theory needs — EXCEPT at t = 0, where
        sigma is exactly zero and the final step is noise-free.

        Parameters
        ----------
        model : nn.Module
            A trained eps-predictor (called as model(x_t, t)).
        n_samples : int
            How many points to generate.
        seed : int or None
            Seed for the sampler's generator; defaults to self.seed.

        Returns
        -------
        dict
            samples : torch.Tensor — shape (n_samples, 2);
            trajectory : torch.Tensor — shape (T + 1, n_samples, 2),
                row 0 is the starting noise x_T, row T the result.
        """
        if n_samples < 1:
            raise ValueError(f"n_samples must be >= 1, got {n_samples}")
        generator_seed = self.seed if seed is None else seed
        generator = torch.Generator().manual_seed(generator_seed)
        x = torch.randn((n_samples, 2), generator=generator)
        trajectory = [x.clone()]  # clone: store a snapshot, not a view (card 10)
        model.eval()
        for t in range(self.T - 1, -1, -1):
            t_batch = torch.full((n_samples,), t, dtype=torch.long)
            eps_hat = model(x, t_batch)
            mean, sigma = self.reverse_step(x, t, eps_hat)
            if t > 0:
                z = torch.randn(x.shape, generator=generator)
                x = mean + sigma * z  # re-inject noise between steps
            else:
                x = mean  # never at t = 0 — the final step is noise-free
            trajectory.append(x.clone())
        return {"samples": x, "trajectory": torch.stack(trajectory)}

    def generation_report(
        self,
        samples: torch.Tensor,
        means: torch.Tensor,
        radius: float = 1.0,
    ) -> Dict[str, object]:
        """
        The honest statistical check of generated-sample quality.

        Computes each sample's distance to its NEAREST cluster mean
        and reports mean / max / 90th-percentile distance, the
        fraction of samples inside `radius` of a cluster mean, and the
        per-cluster counts (a sampler that collapsed onto one cluster
        would fail a balance check, not just a distance check).

        These are fixed-seed statistics: deterministic under SEED, and
        stated as such rather than as distributional guarantees.
        """
        self._validate_pair(samples, "samples")
        if samples.shape[0] == 0:
            raise ValueError("cannot report on an empty sample set")
        distances = torch.cdist(samples, means).min(dim=1).values
        nearest = torch.cdist(samples, means).argmin(dim=1)
        counts = torch.bincount(nearest, minlength=means.shape[0])
        return {
            "mean_distance": float(distances.mean()),
            "max_distance": float(distances.max()),
            "p90_distance": float(distances.quantile(0.9)),
            "frac_within_radius": float((distances < radius).float().mean()),
            "cluster_counts": counts.tolist(),
            "radius": radius,
        }

# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class DDPMLabEdgeCases:
    """
    Demonstrates the failure shapes of a diffusion pipeline.

    Four canonical scenarios (missing value, empty input, wrong type,
    extreme value) plus three diffusion-specific ones (the beta = 0
    identity schedule, timesteps out of range, and the two boundary
    timesteps). Every scenario catches its documented exception and
    returns a printable line — the demo shows the failure, it never
    *is* the failure. All quoted messages were observed on this exact
    torch build (2.15.0+cpu); catches stay broad (TypeError /
    ValueError / IndexError / RuntimeError) so the demos remain
    correct on GPU hosts where wording may differ.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a schedule with no beta at all. beta_start=None
        is not a noise intensity, and the constructor rejects it before
        any tensor exists.
        """
        try:
            DDPMLab(beta_start=None)  # type: ignore[arg-type]
        except TypeError as exc:
            return f"caught TypeError (missing beta_start): {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-point batch. VERIFIED on this build to be
        legal — (0, 2) in, (0, 2) out, for the closed-form blend and
        for the predictor's forward, no error — because every
        coefficient broadcast degenerates cleanly on empty shapes.
        """
        lab = DDPMLab()
        generator = torch.Generator().manual_seed(SEED)
        x0 = torch.randn((0, 2), generator=generator)
        eps = torch.randn((0, 2), generator=generator)
        x_t = lab.q_sample(x0, 5, eps)
        model = lab.build_predictor()
        pred = model(x_t, torch.zeros((0,), dtype=torch.long))
        return (
            f"(0, 2) batch is legal on this build: q_sample -> "
            f"{tuple(x_t.shape)}, eps-predictor -> {tuple(pred.shape)} "
            f"(no error, nothing to noise)"
        )

    def scenario_wrong_type(self) -> str:
        """Wrong type: x0 passed as a nested Python list, not a tensor."""
        try:
            DDPMLab().q_sample([[1.0, 2.0]], 3, torch.zeros(1, 2))
        except TypeError as exc:
            return f"caught TypeError (x0 is not a tensor): {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: the hugest legal beta, beta = 1 everywhere.

        VERIFIED on this build: alpha_bar collapses to EXACTLY 0, the
        square roots stay finite (sqrt(0) = 0 and sqrt(1) = 1), and x_T
        equals eps bit-for-bit — the forward process is pure noise, as
        designed. The reverse step, however, must divide by
        sqrt(alpha_bar) = 0 to estimate x0_hat, and 0/0 yields NaN:
        the honest numerics of a collapsed schedule, demonstrated
        rather than hidden. Betas beyond 1 never get that far — the
        constructor rejects them, because 1 - beta would go negative
        and sqrt(alpha_bar) would be NaN.
        """
        lab = DDPMLab(beta_start=1.0, beta_end=1.0)
        ab = lab.alpha_bar()
        generator = torch.Generator().manual_seed(SEED)
        x0 = torch.randn((4, 2), generator=generator)
        eps = torch.randn((4, 2), generator=generator)
        x_t = lab.q_sample(x0, lab.T - 1, eps)
        with torch.no_grad():
            mean, sigma = lab.reverse_step(x_t, lab.T - 1, eps)
        finite_forward = bool(torch.isfinite(x_t).all())
        nan_reverse = not bool(torch.isfinite(mean).all())
        try:
            DDPMLab(beta_start=0.0, beta_end=1.5)  # type: ignore[arg-type]
        except ValueError as exc:
            rejected = f"caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            rejected = "beta 1.5 accepted (unexpected)"
        return (
            f"beta=1: alpha_bar collapses to exactly {ab[-1].item()}, forward "
            f"finite ({finite_forward}), x_T == eps "
            f"({torch.equal(x_t, eps)}); reverse mean NaN ({nan_reverse}) — "
            f"division by sqrt(alpha_bar)=0; beta>1: {rejected}"
        )

    def scenario_beta_zero(self) -> str:
        """
        The degenerate schedule beta = 0 everywhere: the identity
        forward process. VERIFIED on this build: alpha_bar stays
        EXACTLY 1 at every t and x_t is bit-identical to x_0, because
        the blend reduces to 1 * x_0 + 0 * eps. (The lab forbids an
        all-zero schedule only implicitly — alpha_bar simply stops
        being strictly decreasing, which the schedule audit reports.)
        """
        lab = DDPMLab(beta_start=0.0, beta_end=0.0)
        ab = lab.alpha_bar()
        generator = torch.Generator().manual_seed(SEED)
        x0 = torch.randn((4, 2), generator=generator)
        eps = torch.randn((4, 2), generator=generator)
        x_t = lab.q_sample(x0, lab.T - 1, eps)
        return (
            f"beta=0: alpha_bar stays exactly 1 at every t "
            f"({bool((ab == 1.0).all())}); x_t is bit-identical to x_0 "
            f"({torch.equal(x_t, x0)}) — the identity forward process"
        )

    def scenario_t_out_of_range(self) -> str:
        """
        Timesteps outside [0, T-1]. Two real failures are shown: the
        lab's own fail-fast ValueError, and — the classic table-based
        timestep embedding from the card's own code snippet
        (nn.Embedding(T, dim)) — the REAL IndexError it raises at
        t = T and at t = -1 alike. This module's sinusoidal formula
        embedding (card 104's construction) never raises: it is
        defined for any integer t, which is exactly why the formula
        replaced the lookup table in modern codebases.
        """
        lab = DDPMLab()
        x0 = torch.zeros(2, 2)
        eps = torch.zeros(2, 2)
        try:
            lab.q_sample(x0, lab.T, eps)
        except ValueError as exc:
            guard = f"lab guard ValueError: {exc}"
        else:  # pragma: no cover
            guard = "lab accepted t=T (unexpected)"
        embedding = nn.Embedding(lab.T, 8)
        try:
            embedding(torch.tensor([lab.T]))
        except IndexError as exc:
            lookup = f"nn.Embedding(T, 8) at t=T -> IndexError: {exc}"
        else:  # pragma: no cover
            lookup = "no error (unexpected)"
        try:
            embedding(torch.tensor([-1]))
        except IndexError as exc:
            negative = f"at t=-1 -> IndexError: {exc}"
        else:  # pragma: no cover
            negative = "no error (unexpected)"
        return f"{guard} | table lookup: {lookup} | {negative}"

    def scenario_t_boundaries(self) -> str:
        """
        The two boundary timesteps, verified on toy data.

        At t = 0 the retained-signal coefficient sqrt(alpha_bar_0) is
        nearly 1 (0.9899 for the default schedule), so x_0 survives
        almost untouched; at t = T - 1 the marginals of x_t must sit in
        a band around the standard normal, because the data's
        contribution has been crushed to sqrt(alpha_bar_T) ~ 0.14 times
        the cluster center. The sampler's last step adds no noise at
        all (sigma_0 = 0 by construction — the no-noise guarantee the
        demo verifies on the boundary).
        """
        lab = DDPMLab()
        ab = lab.alpha_bar()
        generator = torch.Generator().manual_seed(SEED)
        data, _ = lab.make_two_clusters(n_points=20000, generator=generator)
        eps = torch.randn(data.shape, generator=generator)
        x_last = lab.q_sample(data, lab.T - 1, eps)
        mean = x_last.mean(dim=0)
        std = x_last.std(dim=0)
        with torch.no_grad():
            mean_step, sigma_step = lab.reverse_step(x_last[:4], 0, eps[:4])
        return (
            f"t=0: sqrt(alpha_bar_0) = {ab[0].sqrt():.4f} (nearly 1, x_0 "
            f"survives); t=T-1: x_t mean per dim "
            f"[{mean[0]:+.3f}, {mean[1]:+.3f}], std [{std[0]:.3f}, "
            f"{std[1]:.3f}] (near N(0,1)); sampler sigma at t=0 = "
            f"{sigma_step.item():.1f} (no-noise final step)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class DDPMELI5Walkthrough:
    """
    Narrates the dust-removal story in eight plain-language steps on a
    tiny seeded batch: from the schedule table, through the exact
    blend and its crossover, through training and the reverse loop,
    to the generation check and its determinism.
    """

    def run(self, iterations: int = 300) -> Dict[str, object]:
        """
        Walk through the eight steps and return the facts that the
        self-checks re-assert (the walkthrough must be right, not just
        look right).

        Parameters
        ----------
        iterations : int
            Training iterations for the narrated (lighter) run; the
            full 600-iteration demo lives in Section A / main().
        """
        lab = DDPMLab()
        generator = torch.Generator().manual_seed(SEED)

        print("STEP 1/8 — write the schedule: each beta_t is one day's "
              "dust, alpha_bar_t is the signal that survives so far")
        betas = lab.betas()
        ab = lab.alpha_bar()
        print(f"        betas: [{betas[0]:.3f}, {betas[1]:.3f}, ... "
              f"{betas[-2]:.3f}, {betas[-1]:.3f}] (T = {lab.T} steps)")
        print(f"        alpha_bar: [{ab[0]:.4f}, ... {ab[-1]:.5f}] "
              f"(cumprod of 1 - beta; strictly decreasing)")

        print("STEP 2/8 — pick 6 clean points from the two clusters and "
              "ONE fixed dust vector eps")
        data, means = lab.make_two_clusters(n_points=6, generator=generator)
        eps = torch.randn(data.shape, generator=generator)
        print(f"        first clean point: [{data[0, 0]:+.3f}, "
              f"{data[0, 1]:+.3f}]; cluster means at "
              f"(+/-{means[0, 0]:.1f}, +/-{means[0, 1]:.1f})")

        print("STEP 3/8 — blend: x_t = sqrt(alpha_bar_t)*x_0 + "
              "sqrt(1-alpha_bar_t)*eps — dust measured, not guessed")
        x_early = lab.q_sample(data, 0, eps)
        x_late = lab.q_sample(data, lab.T - 1, eps)
        print(f"        at t=0 x_t is nearly the clean point "
              f"([{x_early[0, 0]:+.3f}, {x_early[0, 1]:+.3f}]); at t=T-1 "
              f"it is nearly pure eps ([{x_late[0, 0]:+.3f}, "
              f"{x_late[0, 1]:+.3f}])")

        print("STEP 4/8 — exactness: the blend is affine, so given "
              "(x_t, t, x_0) we recover the SAME eps back")
        recovered = (x_late - ab[-1].sqrt() * data) / (1.0 - ab[-1]).sqrt()
        round_trip = float((recovered - eps).abs().max())
        print(f"        max |recovered - eps| = {round_trip:.1e} "
              f"(float round-off only — the map is exact)")

        print("STEP 5/8 — the crossover: sqrt(alpha_bar_t) fades 1 -> 0 "
              "while sqrt(1-alpha_bar_t) grows 0 -> 1; they cross once")
        sched = lab.check_schedule()
        cross = sched["crossover_t"]
        print(f"        crossover at t = {cross}: signal "
              f"{sched['signal_coeffs'][cross]:.3f} vs noise "
              f"{sched['noise_coeffs'][cross]:.3f} "
              f"(alpha_bar crosses 0.5 exactly there)")

        print("STEP 6/8 — train the eps-predictor: an MLP that sees "
              "(x_t, t) through a sinusoidal t-embedding (card 104) "
              "and guesses eps; loss = MSE (card 60)")
        result = lab.train(data=None, iterations=iterations)
        print(f"        seeded training, {iterations} iterations: loss "
              f"{result['init_loss']:.3f} -> {result['final_loss']:.3f} "
              f"(dropped to {result['final_loss'] / result['init_loss']:.2f}x "
              f"of the start)")

        print("STEP 7/8 — reverse: start from pure noise and peel one "
              "dust layer per step, t = T-1 down to 0; fresh noise is "
              "re-injected between steps but NEVER at t = 0")
        sampled = lab.sample(result["model"], n_samples=100)
        print(f"        100 points generated from N(0, I) in {lab.T} "
              f"reverse steps (trajectory "
              f"{tuple(sampled['trajectory'].shape)})")

        print("STEP 8/8 — check and repeat: distances to the true "
              "cluster means, then the SAME seed again — identical?")
        report = lab.generation_report(sampled["samples"], means)
        again = lab.sample(result["model"], n_samples=100)
        identical = torch.equal(sampled["samples"], again["samples"])
        print(f"        mean distance {report['mean_distance']:.3f} "
              f"(max {report['max_distance']:.3f}), "
              f"{report['frac_within_radius'] * 100:.0f}% within 1.0; "
              f"cluster counts {report['cluster_counts']}; same seed "
              f"twice -> identical: {identical}")
        return {
            "strict_schedule": bool(sched["strict"]),
            "crossover_t": cross,
            "round_trip_max_err": round_trip,
            "init_loss": float(result["init_loss"]),
            "final_loss": float(result["final_loss"]),
            "loss_ratio": float(result["final_loss"] / result["init_loss"]),
            "mean_distance": report["mean_distance"],
            "frac_within_radius": report["frac_within_radius"],
            "deterministic": bool(identical),
            "n_trajectory_steps": int(sampled["trajectory"].shape[0]),
        }

# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class DDPMLabVisualizer:
    """
    Renders the card's story in three labelled panels: (a) the forward
    process threading real data into noise and the reverse sampler
    threading noise back to generated points, (b) the beta / alpha_bar
    schedule with the two blending coefficients and their crossover,
    (c) the training loss curve and the before/after scatter of real
    clusters against generated samples.
    """

    def plot(
        self,
        lab: DDPMLab,
        data: torch.Tensor,
        means: torch.Tensor,
        model: nn.Module,
        losses: List[float],
        sampled: Dict[str, torch.Tensor],
        save_to: Optional[Path] = None,
    ) -> Path:
        """
        Draw the three panels and return the saved path, so main()
        can assert the file exists and is non-empty.
        """
        fig = plt.figure(figsize=(13.2, 5.0), constrained_layout=True)
        grid = fig.add_gridspec(1, 3)
        self._panel_process(fig, grid[0], lab, data, model, sampled)
        self._panel_schedule(fig, grid[1], lab)
        self._panel_outcome(fig, grid[2], lab, data, means, losses, sampled)
        fig.suptitle(
            "Card 115 — denoising diffusion: forward noising, "
            "reverse sampling, and the trained result"
        )
        target = (
            Path(save_to) if save_to
            else FIGURES_DIR / "fig_card_115_ddpm.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    # ------------------------------------------------------------------
    def _panel_process(self, fig, sub, lab: DDPMLab, data: torch.Tensor,
                       model: nn.Module, sampled: Dict[str, torch.Tensor]) -> None:
        """Panel (a): forward threads into noise, reverse threads back."""
        ax = fig.add_subplot(sub)
        generator = torch.Generator().manual_seed(SEED)
        chain = lab.forward_chain(data[:12], generator=generator)  # (T, N, 2)
        t_axis = torch.arange(lab.T)
        for i in range(chain.shape[1]):
            ax.plot(t_axis.tolist(), chain[:, i, 0].tolist(), color="#4C72B0",
                    linewidth=1.1, alpha=0.65,
                    label="forward: data -> noise" if i == 0 else None)
        trajectory = sampled["trajectory"]  # (T+1, N, 2): row 0 = x_T
        reverse_t = [lab.T - 1 - step for step in range(lab.T + 1)]
        for i in range(12):
            ax.plot(reverse_t, trajectory[:, i, 0].tolist(), color="#DD8452",
                    linestyle="--", linewidth=1.1, alpha=0.8,
                    label="reverse: noise -> sample" if i == 0 else None)
        ax.scatter([0] * 12, chain[0, :12, 0].tolist(), color="#4C72B0",
                   s=26, zorder=3, label="x_0 (real data)")
        ax.scatter([lab.T - 1] * 12, chain[-1, :12, 0].tolist(), color="#9e9e9e",
                   s=26, zorder=3, label="x_T (pure noise)")
        ax.scatter([0] * 12, trajectory[-1, :12, 0].tolist(), color="#DD8452",
                   marker="D", s=30, zorder=3, label="generated x_0")
        ax.set_xlabel("timestep t")
        ax.set_ylabel("first coordinate")
        ax.set_title("(a) process: forward noising vs reverse sampling",
                     fontsize=9)
        # Legend kept outside the plot area so the threads stay visible.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
                  fontsize=6.8, ncol=2)

    # ------------------------------------------------------------------
    def _panel_schedule(self, fig, sub, lab: DDPMLab) -> None:
        """Panel (b): the schedule (top) and the blending coefficients (bottom)."""
        rows = sub.subgridspec(2, 1)
        betas = lab.betas()
        ab = lab.alpha_bar()
        t_axis = torch.arange(lab.T).tolist()

        top = fig.add_subplot(rows[0])
        top.plot(t_axis, betas.tolist(), marker="o", markersize=3,
                 color="#C44E52", label="beta_t (noise added per step)")
        top.plot(t_axis, ab.tolist(), marker="s", markersize=3,
                 color="#4C72B0", label="alpha_bar_t (signal kept, cumprod)")
        top.set_xlabel("timestep t", fontsize=8)
        top.set_ylabel("value", fontsize=8)
        top.set_title("(b) schedule: beta / alpha_bar and the "
                      "blending coefficients", fontsize=9)
        top.tick_params(labelsize=7)
        top.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.8)

        bottom = fig.add_subplot(rows[1])
        sched = lab.check_schedule()
        signal = sched["signal_coeffs"]
        noise = sched["noise_coeffs"]
        bottom.plot(t_axis, signal, color="#4C72B0", marker="o",
                    markersize=3, label="sqrt(alpha_bar_t): data weight")
        bottom.plot(t_axis, noise, color="#DD8452", marker="s",
                    markersize=3, label="sqrt(1-alpha_bar_t): noise weight")
        cross = sched["crossover_t"]
        if cross is not None:
            bottom.axvline(cross, color="#55A868", linestyle="--", linewidth=1.2)
            bottom.annotate(f"crossover t={cross}\n(alpha_bar=0.5)",
                            xy=(cross, 0.75), fontsize=7, color="#55A868",
                            ha="left")
        bottom.set_xlabel("timestep t", fontsize=8)
        bottom.set_ylabel("blend coefficient", fontsize=8)
        bottom.tick_params(labelsize=7)
        bottom.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=6.8)

    # ------------------------------------------------------------------
    def _panel_outcome(self, fig, sub, lab: DDPMLab, data: torch.Tensor,
                       means: torch.Tensor, losses: List[float],
                       sampled: Dict[str, torch.Tensor]) -> None:
        """Panel (c): the training curve and the before/after scatter."""
        rows = sub.subgridspec(2, 1)
        top = fig.add_subplot(rows[0])
        top.plot(range(len(losses)), losses, color="#4C72B0", linewidth=1.2)
        init_loss = sum(losses[:10]) / 10
        final_loss = sum(losses[-20:]) / 20
        top.axhline(init_loss, color="#C44E52", linestyle=":", linewidth=1.0)
        top.axhline(final_loss, color="#55A868", linestyle=":", linewidth=1.0)
        top.annotate(f"initial {init_loss:.2f}", xy=(len(losses) * 0.72, init_loss),
                     fontsize=7, color="#C44E52", va="bottom")
        top.annotate(f"final {final_loss:.2f}", xy=(len(losses) * 0.72, final_loss),
                     fontsize=7, color="#55A868", va="bottom")
        top.set_xlabel("training iteration", fontsize=8)
        top.set_ylabel("eps-MSE loss", fontsize=8)
        top.set_title("(c) outcome: training curve and generated vs real "
                      "points", fontsize=9)
        top.tick_params(labelsize=7)

        bottom = fig.add_subplot(rows[1])
        bottom.scatter(data[:, 0].tolist(), data[:, 1].tolist(),
                       color="#4C72B0", s=10, alpha=0.45,
                       label="training data (two clusters)")
        samples = sampled["samples"]
        bottom.scatter(samples[:, 0].tolist(), samples[:, 1].tolist(),
                       color="#DD8452", marker="D", s=26,
                       label="generated samples (reverse process)")
        bottom.scatter(means[:, 0].tolist(), means[:, 1].tolist(),
                       color="black", marker="X", s=70,
                       label="true cluster means")
        bottom.set_xlabel("coordinate 1", fontsize=8)
        bottom.set_ylabel("coordinate 2", fontsize=8)
        bottom.tick_params(labelsize=7)
        bottom.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30),
                      fontsize=6.8, ncol=2)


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
    section("SECTION A — HAPPY PATH: schedule, forward process, training, sampling")
    lab = DDPMLab()
    betas = lab.betas()
    ab = lab.alpha_bar()
    sched = lab.check_schedule()
    print(f"schedule: T={lab.T} steps, betas {betas[0]:.3f} -> {betas[-1]:.3f}")
    print(f"        alpha_bar: {ab[0]:.4f} -> ... -> {ab[-1]:.5f} "
          f"(strictly decreasing: {sched['strict']})")
    print(f"        cumprod vs sequential product: max diff "
          f"{sched['cumprod_vs_loop_max_diff']:.1e} (not bit-identical on "
          f"this build — asserted with tolerance)")
    print(f"        crossover at t={sched['crossover_t']}: signal "
          f"{sched['signal_coeffs'][sched['crossover_t']]:.3f} meets noise "
          f"{sched['noise_coeffs'][sched['crossover_t']]:.3f}")

    generator = torch.Generator().manual_seed(SEED)
    data, means = lab.make_two_clusters(generator=generator)
    eps = torch.randn(data.shape, generator=generator)
    x_last = lab.q_sample(data, lab.T - 1, eps)
    recovered = (x_last - ab[-1].sqrt() * data) / (1.0 - ab[-1]).sqrt()
    round_trip = float((recovered - eps).abs().max())
    # A large sample for the marginal band check: the empirical std of a
    # small sample is itself noisy (the 256-point set can read ~1.15), so
    # the band is judged over 20,000 draws, like the boundary scenario.
    stats_gen = torch.Generator().manual_seed(SEED)
    data_stats, _ = lab.make_two_clusters(n_points=20000, generator=stats_gen)
    eps_stats = torch.randn(data_stats.shape, generator=stats_gen)
    x_stats = lab.q_sample(data_stats, lab.T - 1, eps_stats)
    print(f"forward at t=T-1 over 20,000 points: mean per dim "
          f"[{x_stats[:, 0].mean():+.3f}, {x_stats[:, 1].mean():+.3f}], std "
          f"[{x_stats[:, 0].std():.3f}, {x_stats[:, 1].std():.3f}] "
          f"(target band around N(0,1))")
    print(f"        exactness: recovering eps from x_t -> max error "
          f"{round_trip:.1e}")
    mean_x0, _ = lab.reverse_step(x_last[:4], lab.T - 1, eps[:4])
    mean_eps = lab.reverse_step_eps_form(x_last[:4], lab.T - 1, eps[:4])
    forms_match = torch.allclose(mean_x0, mean_eps, atol=1e-6)
    print(f"        posterior mean, x0-hat form vs eps form agree: "
          f"{forms_match}")

    result = lab.train(data=data)
    model = result["model"]
    print(f"training: {len(result['losses'])} seeded iterations, loss "
          f"{result['init_loss']:.4f} -> {result['final_loss']:.4f} "
          f"({result['final_loss'] / result['init_loss']:.2f}x)")

    sampled = lab.sample(model, n_samples=100)
    again = lab.sample(model, n_samples=100)
    report = lab.generation_report(sampled["samples"], means)
    print(f"sampling: 100 points from N(0, I); mean distance to nearest "
          f"cluster mean {report['mean_distance']:.3f} "
          f"(p90 {report['p90_distance']:.3f}), "
          f"{report['frac_within_radius'] * 100:.0f}% within 1.0, "
          f"cluster counts {report['cluster_counts']}")
    print(f"        determinism: same seed twice -> bit-identical "
          f"{torch.equal(sampled['samples'], again['samples'])}")
    # The final reverse step adds no noise: the last trajectory row is
    # exactly the posterior mean at t = 0 (verified, not assumed).
    with torch.no_grad():
        eps_hat0 = model(sampled["trajectory"][-2],
                         torch.zeros(100, dtype=torch.long))
        mean0, sigma0 = lab.reverse_step(sampled["trajectory"][-2], 0, eps_hat0)
    print(f"        last reverse step: sigma_0 = {sigma0.item():.1f} "
          f"(no noise at t=0), final row == posterior mean: "
          f"{torch.equal(sampled['trajectory'][-1], mean0)}")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = DDPMLabEdgeCases()
    print(f"[missing value  ] {edges.scenario_missing_value()}")
    print(f"[empty input    ] {edges.scenario_empty_input()}")
    print(f"[wrong type     ] {edges.scenario_wrong_type()}")
    print(f"[extreme value  ] {edges.scenario_extreme_value()}")
    print(f"[beta = 0       ] {edges.scenario_beta_zero()}")
    print(f"[t out of range ] {edges.scenario_t_out_of_range()}")
    print(f"[t boundaries   ] {edges.scenario_t_boundaries()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = DDPMELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = DDPMLabVisualizer().plot(
        lab, data, means, model, result["losses"], sampled
    )
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- schedule invariants (deterministic) ----------------------------
    assert sched["strict"], "alpha_bar must be strictly decreasing"
    assert sched["cumprod_vs_loop_max_diff"] <= 1e-7, \
        "cumprod must match the sequential product to float32 round-off"
    assert sched["crossover_bracket_ok"] and sched["crossover_t"] is not None
    assert ab[0] > 0.95, "alpha_bar_0 must stay near 1 (t=0 boundary)"
    assert ab[-1] < 0.05, "alpha_bar_T must be small (near-pure noise)"
    # --- the closed form is exact under a fixed eps ----------------------
    assert round_trip <= 1e-6, "eps must be recoverable to float round-off"
    # --- the near-standard-normal boundary band --------------------------
    assert abs(float(x_stats[:, 0].mean())) < 0.3
    assert abs(float(x_stats[:, 1].mean())) < 0.3
    assert 0.9 <= float(x_stats[:, 0].std()) <= 1.15
    assert 0.9 <= float(x_stats[:, 1].std()) <= 1.15
    # --- the two reverse-update forms agree -------------------------------
    assert forms_match, "x0-hat form and eps form must be the same mean"
    # --- the no-noise final step, verified not assumed ---------------------
    assert sigma0.item() == 0.0, "sigma at t=0 must be exactly zero"
    assert torch.equal(sampled["trajectory"][-1], mean0), \
        "the final trajectory row must be the exact posterior mean"
    # --- training convergence, thresholds verified with margin -------------
    assert result["init_loss"] > 0.7, "initial loss must be near Var(eps)"
    assert result["final_loss"] < 0.5 * result["init_loss"], \
        "final loss must be substantially below the initial loss"
    assert result["final_loss"] < 0.45, "final loss must be well under 1"
    # --- generation quality: honest fixed-seed statistics ------------------
    assert report["mean_distance"] < 0.8, \
        "generated points must land near the cluster means"
    assert report["frac_within_radius"] > 0.8, \
        "at least 80% of generated points must be within 1.0 of a mean"
    assert min(report["cluster_counts"]) >= 20, \
        "the sampler must not collapse onto a single cluster"
    # --- determinism ---------------------------------------------------------
    assert torch.equal(sampled["samples"], again["samples"]), \
        "the same seed must reproduce the samples bit-for-bit"
    # --- the walkthrough's claims ---------------------------------------------
    assert walked["strict_schedule"] and walked["round_trip_max_err"] <= 1e-6
    assert walked["crossover_t"] == sched["crossover_t"]
    assert walked["loss_ratio"] < 0.75, "the narrated training must improve"
    assert walked["mean_distance"] < 0.9, "narrated run must also generate well"
    assert walked["frac_within_radius"] > 0.7
    assert walked["deterministic"], "the narrated run must be deterministic"
    assert walked["n_trajectory_steps"] == lab.T + 1
    # --- edge scenarios returned their documented lines ------------------------
    assert edges.scenario_missing_value().startswith("caught TypeError")
    assert "legal on this build" in edges.scenario_empty_input()
    assert edges.scenario_wrong_type().startswith("caught TypeError")
    extreme = edges.scenario_extreme_value()
    assert "alpha_bar collapses to exactly 0" in extreme
    assert "reverse mean NaN (True)" in extreme
    assert "caught ValueError" in extreme
    identity = edges.scenario_beta_zero()
    assert "stays exactly 1 at every t (True)" in identity
    assert "bit-identical to x_0 (True)" in identity
    out_of_range = edges.scenario_t_out_of_range()
    assert "lab guard ValueError" in out_of_range
    assert "index out of range in self" in out_of_range
    boundaries = edges.scenario_t_boundaries()
    assert "sigma at t=0 = 0.0 (no-noise final step)" in boundaries
    # --- the guards fire before any tensor is indexed ---------------------------
    try:
        DDPMLab(T=1)
        raise AssertionError("T=1 accepted")
    except ValueError:
        pass
    try:
        DDPMLab(beta_start=0.9, beta_end=0.2)
        raise AssertionError("decreasing schedule accepted")
    except ValueError:
        pass
    try:
        lab.q_sample(data, lab.T, eps)
        raise AssertionError("t=T accepted")
    except ValueError:
        pass
    try:
        lab.q_sample(data, 3, torch.zeros(3, 2))
        raise AssertionError("mismatched eps shape accepted")
    except ValueError:
        pass
    # --- figure exists ------------------------------------------------------------
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 115 verified")


if __name__ == "__main__":
    main()
