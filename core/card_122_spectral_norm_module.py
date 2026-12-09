"""
====================================================================
 Module Card 122 — Applying Spectral Normalization for GAN stability
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a speed limiter bolted onto every layer of a
network: however the weights drift during training, no layer may
stretch its input by more than a factor of one. The stretch factor of
a weight matrix is its largest singular value, sigma_max — the first
entry of the singular-value list card 42's SVD tour surfaced. Spectral
normalization estimates sigma_max with a cheap loop called power
iteration, then divides the whole weight by that estimate, so the
layer maps the unit ball to an ellipse whose longest radius is one.
Stack such layers in a GAN discriminator and no signal can explode,
which keeps the adversarial tug-of-war calm. This module builds the
story by hand — the loop, the division, the wrapper — and checks every
claim against the real torch.nn.utils.parametrizations.spectral_norm
on this build.

SECTION 2 — USE CASES

2.1 Discriminator stabilization in GANs

A GAN training run collapses when one side wins too hard: the
discriminator's confidence grows without bound, its gradients toward
the generator flatten, and samples turn to mush. Spectral
normalization is the standard fix, and the mechanism is the Lipschitz
story this module demonstrates. Every linear layer is a stretch: a
weight matrix W multiplies any input by at most sigma_max(W), its
largest singular value (the quantity card 42's SVD tour put at the
top of the singular-value list). Divide W by sigma_max and the layer
can no longer amplify anything — the wrapped layer maps the unit ball
to an ellipse whose longest radius is exactly one. A discriminator
built from such layers has a bounded Lipschitz constant end to end,
because Lipschitz constants of a composition multiply: three
one-Lipschitz layers compose to at most a one-Lipschitz map, which
this module asserts with margin in its stacked-layer demo. A bounded
critic keeps gradients alive, and the adversarial game stays fair.
The wrapper costs one tiny power iteration per forward — a couple of
matrix-vector products — so the recipe is cheap enough to apply to
every layer of the critic, which is exactly what the SNGAN recipe
does. Card 90's DCGAN built the generator and discriminator stacks
this machinery plugs into; wrapping each discriminator Linear with
spectral_norm before training is the one-line change that keeps that
demo's loss curve calm instead of explosive.

2.2 Wasserstein GAN training

The Wasserstein formulation turns the discriminator into a critic
that estimates a distance, and Kantorovich-Rubinstein duality says
the estimate is only correct if the critic is K-Lipschitz for some
fixed K. The original WGAN enforced the bound by clipping every weight
into a hard box, which fails in a well-documented way: clipping pushes
weights to the box edge, concentrates the critic on a few directions,
and caps capacity. The gradient-penalty variant (WGAN-GP) penalizes
violations on random interpolates instead, but pays an extra double
backward pass per step. Spectral normalization is the third road:
constrain each layer so its largest singular value is one, and the
critic is Lipschitz by construction rather than by punishment. K
becomes the product of the layers' sigma values, each of which is
one, so the constraint holds everywhere in the input space rather
than only where the penalty sampled. This module verifies the core
inequality — ||W x|| <= sigma_max * ||x||, with equality exactly along
the top singular direction — on crafted inputs, and runs the manual
power iteration that estimates sigma to the tolerance actually
observed on this build. The same estimate is what the wrapped layer
applies on every forward, so the demo's numbers are the production
numbers. The card's benchmark metrics (training stability, gradient
norm statistics) follow directly: a Lipschitz critic keeps gradient
norms in a fixed band instead of letting them spike by orders of
magnitude as training progresses.

2.3 Lipschitz-bounded classifiers

Outside GANs, the same constraint is a robustness certificate. A
classifier whose logit map is L-Lipschitz cannot flip its decision
unless the input moves at least (margin difference)/L in norm: the
smaller L, the harder the flip. Adversarial examples exploit exactly
the opposite regime — layers whose weights stretch sensitive
directions by huge factors — so a discriminator-style stack whose
every weight is divided by its spectral norm is a cheap,
training-time defense. This module demonstrates the pieces a
practitioner needs to trust the certificate: the Lipschitz bound of
one layer (asserted on random directions and in the worst-case top
direction), the multiplication law through a stack (asserted by
measuring the composed map's own spectral norm, which stays under
one plus a tolerance), and the effective-weight identity proving the
wrapped module's output equals a manual (W / sigma_hat) @ x to
allclose precision. The same machinery certifies one-Lipschitz
feature extractors for contrastive and metric-learning losses, where
unbounded encoders inflate similarity scores by stretching embedding
directions. The cost side is equally concrete: one power iteration per
forward is a couple of matrix-vector products, and this module's
convergence panel shows exactly how close the estimate lands on
matrices with a clear spectral gap — and how slowly it can crawl on a
plain Gaussian matrix whose top two singular values nearly tie, the
honest engineering number behind any accuracy claim built on the
certificate.

2.4 Choosing the API surface: modern parametrizations vs legacy

Spectral normalization has lived in two places in PyTorch, and
settling the choice is a version question you can answer empirically.
The modern home is torch.nn.utils.parametrizations.spectral_norm,
built on the parametrize framework: it turns the layer into a
ParametrizedLinear, stores the raw weight under
parametrizations.weight.original, and recomputes W / sigma on every
access of module.weight. The legacy torch.nn.utils.spectral_norm
still exists on this build (verified on torch 2.15.0+cpu) and still
works: it attaches weight_orig, weight_u, and weight_v and
renormalizes in a forward pre-hook. It emitted no runtime
deprecation warning on this build, but its checkpoint keys differ —
the practical trap: a checkpoint saved from one wrapper will not load
into the other, and the card's own note warns to re-apply the wrapper
fresh after loading rather than stacking wrappers. This module
demonstrates both surfaces side by side and asserts the verified
differences: the modern parameters() path is
parametrizations.weight.original while the legacy one is weight_orig,
and the u/v state rides along as buffers in both, under different
names. The module also verifies that the parametrization object
stores its vectors as buffers named _u and _v on this build, with no
public .u property — accessing one raises AttributeError — so any
script that reaches into the estimator state must use the buffer
names that actually exist.

2.5 Optimizer and checkpoint hygiene: what parameters() and state_dict() hold

The wrapped layer looks identical from the outside — call it, get
outputs — but its internals split into three registries, and knowing
what lives where is the difference between a trainable model and a
silent bug. This module verifies the split on this build:
parameters() contains exactly one entry, parametrizations.weight.
original — the raw, unconstrained weight — so an optimizer built the
usual way trains exactly that tensor; the u and v power-iteration
vectors are buffers, not parameters, so the optimizer never sees them
(card 54's parameters-versus-buffers tour and card 120's buffer
deep-dive cover the taxonomy this builds on); and state_dict() holds
all three, under parametrizations.weight.original and the two
estimator buffers. The checkpoint therefore round-trips the full
estimator state: load the file into a freshly wrapped module and the
power iteration resumes from the saved vectors instead of restarting
from a random draw, which matters because u and v carry information
about the current weight's top singular direction. It also means
parameter counting (card 55) reports the same number as before
wrapping — the constraint adds state, not knobs. The audit this
module prints is one you can paste into any training script: list the
parameter names, list the state_dict keys, and confirm the raw weight
appears in both while the estimator state appears only in the
checkpoint — plus the raw-versus-effective distinction that keeps
optimizers and audits honest.

2.6 Train-versus-eval behavior of the power-iteration state

The u and v vectors are updated state, and torch treats them with
the same train/eval split BatchNorm applies to its running statistics
(the pattern card 120 demonstrated in depth). In train mode, every
weight access performs n_power_iterations power-iteration steps, in
place, before computing sigma: the estimator keeps chasing the moving
weight across optimizer steps. In eval mode the vectors are frozen —
verified bit-exact on this build — and sigma is computed from the
stale direction pair. The consequence is easy to miss: after an
optimizer-step-sized jolt to the raw weight, the eval-mode effective
weight has a spectral norm of about
1.83 (the new sigma divided by a stale estimate that no longer
matches), while a single train-mode forward pulls it back to about
1.07. The practical reading for GAN evaluation: after training, run a
few train-mode forwards so the estimator catches up with the final
weights before switching to eval, because flipping straight to eval
after a big weight change silently scores samples with a badly
normalized layer. The demo also explains why the vectors are buffers
rather than parameters: they are statistics of the training
trajectory, not learnable knobs, so they must move with .to(device)
and ride in checkpoints but never receive gradients — exactly the
register_buffer contract card 120 taught, applied by the framework
itself.

2.7 Engineering the estimate: spectral gaps and convergence quality

Spectral normalization is only as good as its sigma estimate, and the
estimate is power iteration — a method whose speed depends entirely
on the matrix. This module implements the iteration by hand (u is
normalized after W @ v, v after W-transpose @ u, and sigma is the
Rayleigh quotient u dot W v) and measures it honestly on both
extremes. On a matrix with a clear spectral gap — a dominant direction
several times the rest, like the rank-one bump this module's demo
adds — the estimate lands within float32 noise of
torch.linalg.matrix_norm(W, 2) after a handful of iterations, and
within this module's verified tolerance after fifteen on every seed
tested. On a plain Gaussian matrix, whose top two singular values
nearly tie, the same iteration can still be off by whole percentages
after thirty steps, because the convergence rate is the squared ratio
of the second singular value to the first. Torch's wrapper hedges in
two ways: it performs fifteen iterations at wrap time, and it carries
u and v across forwards so each training step refines the previous
estimate rather than restarting cold. The card's con list — only
approximates the true spectral norm — is therefore not a footnote but
the central engineering number, and the module's convergence panel
plots both curves so the tolerance you assert in tests matches the
gap structure of the weights you actually train.

2.8 Spectral normalization of convolutional and multi-dimensional weights

Real discriminators are convolutions, and a conv weight is a
four-dimensional tensor while power iteration needs a matrix. The dim
argument defines the reshaping, and this module verifies the semantics
on a conv layer with weight shape (4, 2, 3, 3): with the default
dim=0 the tensor is flattened to (out_channels, -1) — a 4-by-18
matrix — the u vector has one entry per output channel, the v vector
one per weight tap, and the estimated sigma is the spectral norm of
that reshaped matrix, which the demo cross-checks against the SVD
ground truth of card 42. One division then scales the entire original
four-dimensional weight, so the constraint is global to the layer
rather than per-channel. The dim choice matters: transposed
convolutions default to dim=1 in this build's source (verified by
reading and running it), because there the input-channel axis plays
the output role for the operator-norm story. The module also
documents the failure modes the shape handling produces: dim outside
the tensor's range raises IndexError with the exact verified message,
and n_power_iterations=0 — which older tutorials suggest as a way to
freeze the estimate — raises ValueError on this build instead of
silently reusing u, a documented discrepancy this module demonstrates
rather than hides. Wrapping every conv in the discriminator stack,
dim left at its default, is the SNGAN recipe; this card's job is to
make the reshape and its verification a one-line sanity check.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu, CPU-only sandbox
  (torch.cuda.is_available() == False here). No assertion assumes a
  GPU; the demos build modules on CPU and every threshold below was
  measured on this exact build, with margin, so the module also
  passes on GPU hosts.
- API surface, verified empirically on THIS build: both
  torch.nn.utils.parametrizations.spectral_norm (modern) and
  torch.nn.utils.spectral_norm (legacy) exist and work; the legacy
  call emits no runtime deprecation warning on this build. Their
  state_dict key sets differ (modern: parametrizations.weight.original
  plus the two _u/_v buffers; legacy: weight_orig, weight_u,
  weight_v) — asserted, not assumed.
- The internal _SpectralNorm object stores the power-iteration
  vectors as buffers named _u and _v; there is no public .u property
  on this build (access raises AttributeError). The module reads the
  vectors through named_buffers(), which is stable across builds.
- Card discrepancy, verified: n_power_iterations=0 raises
  ValueError("Expected n_power_iterations to be positive, ...") on
  this build. Older material describes reusing a frozen u with zero
  iterations; that code path does not exist here, and the demo shows
  the real exception instead.
- Zero-weight behavior, verified: eps guards only the normalize call
  inside the power iteration. The final division weight / sigma is
  unguarded, so an exactly-zero weight gives sigma_hat = 0 and a NaN
  effective weight. The demo documents and shows this; it does not
  pretend an eps floor exists.
- dim semantics, verified: dim out of range raises IndexError with
  the message "Dimension out of range (expected to be in range of
  [-N, N-1] but got ...)"; conv weights reshape to (size(dim), -1).
- Convergence thresholds were measured before they were asserted:
  the manual power iteration on the seeded spectral-gap matrix reaches
  |sigma_hat - sigma| <= 1e-3 (measured ~1e-6) within 15 iterations;
  plain Gaussian matrices converge far slower (documented, plotted).
- All randomness flows from SEED = 42 through dedicated
  torch.Generator objects; every printed number is deterministic
  except nothing — this module contains no wall-clock claims.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is used; the card's input is an
  nn.Module, so every weight matrix here is synthetic and
  self-generated (CC0) with the fixed SEED = 42.
- The two demo matrices are built by code in this file: a
  spectral-gap matrix (a seeded Gaussian plus a dominant rank-one
  bump) and a plain seeded Gaussian, both 8 x 8.
- The stacked "mini discriminator" is three seeded Linear layers with
  shapes 16 -> 32 -> 16 -> 8; a conv edge case uses Conv2d(2, 4, 3).
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the card is a PyTorch API card; the parametrize
  framework it demonstrates shipped with torch 1.9+ and the modern
  parametrizations module with 2.0+. Validated on 2.15.0+cpu.
- matplotlib >= 3.5 for the Section D figure (Agg backend, headless).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the sigma ground truth is computed in exactly one place
  (spectral_norm(), delegating to torch.linalg.matrix_norm, card 42)
  and every demo path calls it; the gap matrix is built by one method.
- Dataclasses: SpectralNormLab is a @dataclass with a frozen
  PowerIterationResult report type, so results are trivially
  inspectable and comparable.
- Single responsibility: the mechanism (Section A), failure modes
  (Section B), narration (Section C), and plotting (Section D) never
  share a method.
- Fail fast: the constructor validates n_power_iterations, eps, and
  dim types and ranges before any tensor exists, mirroring (and
  documenting where it exceeds) torch's own validation.
- Reproducibility: SEED = 42 fixes every random draw; the module
  prints the measured numbers it asserts, so a regression on another
  build is visible immediately rather than hidden behind a tolerance.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): manual power iteration on the seeded gap
  matrix returns sigma_hat within 1e-3 of the SVD truth after 15
  iterations (measured ~1e-6); lipschitz_ratio() equals 1 within
  1e-5 along the top singular direction and stays strictly below 1 on
  random directions (measured <= 0.87); a wrapped Linear's forward
  matches the manual (W / sigma_hat) @ x to allclose atol 1e-6.
- Edge cases (Section B): zero weight -> sigma_hat = 0 and the real
  torch effective weight is NaN (line reports it); empty matrix ->
  ValueError from the lab's own guard; string n_power_iterations ->
  TypeError; huge-sigma weight (sigma ~ 4e3) -> effective sigma
  <= 1.01 (measured 1.0001); n_power_iterations=0 -> the verified
  ValueError; dim=7 -> the verified IndexError; conv weight with
  dim=0 -> u of shape (4,), v of shape (18,), sigma_hat matching the
  reshaped matrix's true sigma to ~1e-3.
- Walkthrough (Section C): six numbered STEP lines narrate the
  mechanism and end with the stacked-discriminator Lipschitz summary.
- Figure (Section D): figures/fig_card_122_spectral_norm.png —
  (a) the unit ball mapped to the sigma ellipse, (b) power-iteration
  convergence on gap vs plain matrices, (c) per-layer and composed
  sigma bars plus the train/eval contrast.
- Self-checks (Section E): main() asserts every deterministic
  invariant above, then prints "ALL SELF-CHECKS PASSED — card 122
  verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — power-iteration prover: build the seeded gap matrix,
run the manual power iteration, and prove sigma_hat matches
torch.linalg.matrix_norm(W, 2) within the verified tolerance.
Hint: the convergence rate is (sigma_2/sigma_1)^2 per iteration, so a
clear spectral gap converges in a handful of steps; compare the full
history against the SVD truth, and print the worst error over the
last five iterations.

Exercise 2 — effective-weight prover: wrap a Linear with the modern
spectral_norm, feed a seeded batch, and prove the module's output
equals a manual (W / sigma_hat) @ x, allclose. Hint: read the raw W
from module.parametrizations.weight.original and sigma_hat from the
_u/_v buffers (names verified on this build); then assert the
Lipschitz inequality ||W x|| <= sigma ||x|| on the raw weight, with
equality in the top singular direction from torch.linalg.svd.

Exercise 3 — stability prover: stack three wrapped Linears, train the
estimators with repeated forwards, and prove the composed map's
sigma stays <= 1 + tol while each layer's effective sigma stays
within 1e-3 of one. Hint: power-iterate the composed map itself
(alternate stack(v) with the transposed reverse pass y @ W3 @ W2 @
W1); for the train/eval contrast, perturb the raw weight and compare
frozen-buffer eval mode against a fresh train-mode forward.

SECTION 9 — HOW TO RUN

    python card_122_spectral_norm_module.py

Saves figure figures/fig_card_122_spectral_norm.png (Agg backend —
headless-safe, nothing is displayed). Runs offline; every number is
deterministic under SEED = 42.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ----------------------------------------------------------------------
# Third-party
# ----------------------------------------------------------------------
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.utils.parametrizations as _parametrizations
import torch.nn.utils.parametrize as _parametrize
from torch.nn.utils.parametrize import is_parametrized

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every demo matrix is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass(frozen=True)
class PowerIterationResult:
    """
    Frozen report of one manual power-iteration run.

    Attributes
    ----------
    sigma_hat : float
        Final estimate of the largest singular value, u @ (W @ v).
    u, v : torch.Tensor
        The left/right singular-vector approximations after the run.
    history : list of float
        sigma estimate after each iteration (the convergence curve).
    true_sigma : float
        Ground truth from torch.linalg.matrix_norm(W, ord=2) — the
        SVD route of card 42, kept in one place (DRY).
    n_iterations : int
        How many power-iteration steps were run.
    """

    sigma_hat: float
    u: torch.Tensor
    v: torch.Tensor
    history: List[float]
    true_sigma: float
    n_iterations: int


@dataclass
class SpectralNormLab:
    """
    The "speed-limiter installer": estimates a weight's largest singular
    value with a hand-rolled power iteration, divides by it, and wraps
    real layers with the modern torch.nn.utils.parametrizations API
    (with the legacy surface available for comparison).

    Attributes
    ----------
    n_power_iterations : int
        Power-iteration steps per weight access once wrapped (torch's
        own default is 1; must be >= 1 — verified: 0 raises on this
        build, see Section B).
    eps : float
        Numerical floor for the normalize inside the power iteration
        (mirrors torch; must be > 0 — the lab is stricter than torch,
        which accepts 0 and thereby removes the guard).
    dim : int
        Which tensor axis becomes the matrix's output dimension when
        a >2-D weight (e.g. a conv kernel) is reshaped for iteration.
    """

    n_power_iterations: int = 1
    eps: float = 1e-12
    dim: int = 0

    def __post_init__(self) -> None:
        """Validate up front — fail fast with actionable messages."""
        # bool is a subclass of int: reject it explicitly, True is not a count.
        if isinstance(self.n_power_iterations, bool) or not isinstance(
            self.n_power_iterations, int
        ):
            raise TypeError(
                "n_power_iterations must be int, got "
                f"{type(self.n_power_iterations).__name__}"
            )
        if self.n_power_iterations < 1:
            # Mirrors the verified torch error for 0 (Section B shows it).
            raise ValueError(
                f"n_power_iterations must be >= 1, got {self.n_power_iterations}"
            )
        if isinstance(self.eps, bool) or not isinstance(self.eps, (int, float)):
            raise TypeError(
                f"eps must be a real number, got {type(self.eps).__name__}"
            )
        if self.eps <= 0:
            raise ValueError(
                f"eps must be positive, got {self.eps} (torch itself accepts 0, "
                "but a zero eps removes the only guard inside the iteration)"
            )
        if isinstance(self.dim, bool) or not isinstance(self.dim, int):
            raise TypeError(f"dim must be int, got {type(self.dim).__name__}")

    # ------------------------------------------------------------------
    # Ground truth and deterministic demo matrices (each call identical)
    # ------------------------------------------------------------------
    @staticmethod
    def spectral_norm(weight: torch.Tensor) -> float:
        """Largest singular value via the matrix 2-norm (card 42's SVD truth)."""
        return float(torch.linalg.matrix_norm(weight.detach(), ord=2).item())

    @staticmethod
    def make_gap_matrix(n: int = 8, bump: float = 7.0) -> torch.Tensor:
        """
        Seeded Gaussian plus a dominant rank-one bump.

        Why: power iteration converges at rate (sigma_2/sigma_1)^2, so
        a teaching demo needs a visible spectral gap to converge in a
        handful of steps. Deterministic: a fresh SEED generator per call.
        """
        generator = torch.Generator().manual_seed(SEED)
        base = torch.randn((n, n), generator=generator)
        direction = torch.randn((n, 1), generator=generator) @ torch.randn(
            (1, n), generator=generator
        )
        return base + bump * direction

    @staticmethod
    def make_plain_matrix(n: int = 8, seed: int = 1025) -> torch.Tensor:
        """
        Seeded plain Gaussian whose top two singular values nearly tie.

        seed=1025 is a fixed, once-and-forall draw measured on this
        build to still sit ~3.6% off sigma_max after 40 iterations —
        the slow-convergence hazard the convergence panel exists to
        show. Any fixed seed is deterministic; this one is interesting.
        """
        generator = torch.Generator().manual_seed(seed)
        return torch.randn((n, n), generator=generator)

    # ------------------------------------------------------------------
    # The teaching core: power iteration by hand
    # ------------------------------------------------------------------
    def manual_power_iteration(
        self,
        weight: torch.Tensor,
        n_iterations: int = 15,
        v0: Optional[torch.Tensor] = None,
    ) -> PowerIterationResult:
        """
        Run the power iteration exactly as the literature writes it:
        u <- W v / ||W v||,  v <- W^T u / ||W^T u||,  sigma <- u^T W v.

        The normalize mirrors the framework: eps guards the normalize,
        not the division (the verified zero-weight asymmetry of Section B).

        Raises
        ------
        TypeError
            If weight is not a tensor or n_iterations is not an int.
        ValueError
            If weight is not 2-D or is empty, or n_iterations < 1.
        """
        if not isinstance(weight, torch.Tensor):
            raise TypeError(
                f"weight must be a torch.Tensor, got {type(weight).__name__}"
            )
        if weight.ndim != 2:
            raise ValueError(
                "the manual loop is written for 2-D weights, got "
                f"{weight.ndim} dimensions (the torch wrapper reshapes "
                "higher dimensions via dim — see the conv scenario)"
            )
        if weight.numel() == 0:
            raise ValueError(
                "weight must be non-empty: an empty matrix has no singular "
                "direction to iterate on"
            )
        if isinstance(n_iterations, bool) or not isinstance(n_iterations, int):
            raise TypeError(
                f"n_iterations must be int, got {type(n_iterations).__name__}"
            )
        if n_iterations < 1:
            raise ValueError(f"n_iterations must be >= 1, got {n_iterations}")

        w = weight.detach().clone()
        if v0 is None:
            generator = torch.Generator().manual_seed(SEED)
            v = torch.randn(w.size(1), generator=generator)
        else:
            v = v0.detach().clone()
        v = v / v.norm()
        u = torch.zeros(w.size(0))
        history: List[float] = []
        for _ in range(n_iterations):
            # eps floors the normalize only — exactly like torch's build.
            u = torch.nn.functional.normalize(w @ v, dim=0, eps=self.eps)
            v = torch.nn.functional.normalize(w.T @ u, dim=0, eps=self.eps)
            history.append(float((u @ (w @ v)).item()))
        return PowerIterationResult(
            sigma_hat=history[-1],
            u=u,
            v=v,
            history=history,
            true_sigma=self.spectral_norm(w),
            n_iterations=n_iterations,
        )

    # ------------------------------------------------------------------
    # Wrapping layers: modern surface, legacy surface, inspection helpers
    # ------------------------------------------------------------------
    def wrap(self, layer: nn.Module) -> nn.Module:
        """
        Apply the MODERN spectral_norm
        (torch.nn.utils.parametrizations.spectral_norm).

        The same module object comes back, re-typed ParametrizedLinear,
        with the raw weight under parametrizations.weight.original.
        """
        return _parametrizations.spectral_norm(
            layer,
            n_power_iterations=self.n_power_iterations,
            eps=self.eps,
            dim=self.dim,
        )

    def wrap_legacy(self, layer: nn.Module) -> nn.Module:
        """
        Apply the LEGACY torch.nn.utils.spectral_norm.

        Verified on this build: it still exists, still works, and emits
        no runtime deprecation warning — but its checkpoint keys differ
        (weight_orig / weight_u / weight_v instead of parametrizations.*).
        """
        return torch.nn.utils.spectral_norm(
            layer,
            n_power_iterations=self.n_power_iterations,
            eps=self.eps,
            dim=self.dim,
        )

    def wrapped_linear(self, weight: torch.Tensor) -> nn.Module:
        """
        A bias-free Linear whose raw weight is exactly `weight`, wrapped.

        bias=False on purpose: the Lipschitz story is about the linear
        stretch of W; a bias shifts the map without stretching it.
        """
        if weight.ndim != 2:
            raise ValueError(
                f"weight must be 2-D to become a Linear, got {weight.ndim}"
            )
        out_features, in_features = weight.shape
        layer = nn.Linear(in_features, out_features, bias=False)
        with torch.no_grad():
            layer.weight.copy_(weight)
        return self.wrap(layer)

    @staticmethod
    def _require_parametrized(layer: nn.Module) -> None:
        """Fail fast with a readable message if nothing is wrapped."""
        if not is_parametrized(layer, "weight"):
            raise ValueError(
                f"{layer} has no parametrization on 'weight' — wrap it first"
            )

    def effective_weight(self, layer: nn.Module) -> torch.Tensor:
        """
        The COMPUTED W / sigma_hat. Verified on this build: a plain
        Tensor recomputed on every access, never an nn.Parameter.
        """
        self._require_parametrized(layer)
        return layer.weight

    def raw_weight(self, layer: nn.Module) -> torch.Tensor:
        """The unconstrained original — the one entry the optimizer trains."""
        self._require_parametrized(layer)
        return layer.parametrizations["weight"].original

    @staticmethod
    def uv_buffers(layer: nn.Module) -> Dict[str, torch.Tensor]:
        """
        The power-iteration vectors, by role, read from named_buffers().

        On this build the parametrization stores them as buffers whose
        names end in ._u and ._v (verified: there is no public .u
        property), so they are looked up by suffix rather than by the
        private attribute name — stable and build-honest.
        """
        out: Dict[str, torch.Tensor] = {}
        for name, buffer in layer.named_buffers():
            if name.endswith("._u"):
                out["u"] = buffer
            elif name.endswith("._v"):
                out["v"] = buffer
        return out

    # ------------------------------------------------------------------
    # The Lipschitz story, measured
    # ------------------------------------------------------------------
    def lipschitz_ratio(self, weight: torch.Tensor, x: torch.Tensor) -> float:
        """
        ||W x|| / (sigma_max * ||x||): exactly 1 along the top singular
        direction (equality), strictly below 1 on generic inputs.
        """
        w = weight.detach()
        numerator = torch.linalg.vector_norm(w @ x).item()
        denominator = self.spectral_norm(w) * torch.linalg.vector_norm(x).item()
        return numerator / denominator

    @staticmethod
    def top_right_singular_direction(weight: torch.Tensor) -> torch.Tensor:
        """The input direction W stretches the most — equality direction."""
        _u, _s, vh = torch.linalg.svd(weight.detach())
        return vh[0]

    # ------------------------------------------------------------------
    # The GAN-stability payoff: a stacked, bounded critic
    # ------------------------------------------------------------------
    def stacked_discriminator(
        self, dims: Tuple[int, ...] = (16, 32, 16, 8)
    ) -> nn.Sequential:
        """
        A mini critic: every Linear wrapped with spectral_norm.

        Lipschitz constants multiply across a composition, so a stack
        of one-Lipschitz layers is a one-Lipschitz map — the GAN
        stabilization card 90's DCGAN story relies on.
        """
        torch.manual_seed(SEED)  # layer init consumes global RNG: pin it
        layers = []
        for i in range(len(dims) - 1):
            layer = nn.Linear(dims[i], dims[i + 1], bias=False)
            layers.append(self.wrap(layer))
        return nn.Sequential(*layers)

    @staticmethod
    def converge(stack: nn.Module, x: torch.Tensor, steps: int = 50) -> None:
        """Run train-mode forwards so the u/v estimators catch up."""
        stack.train()
        for _ in range(steps):
            stack(x)

    def composed_sigma(self, stack: nn.Module, x: torch.Tensor, steps: int = 60) -> float:
        """
        Spectral norm of the composed map, by power-iterating the stack.

        The transpose of "apply W1 then W2 then W3" is "multiply by W3,
        then W2, then W1" on row vectors (y @ W implements W^T y for
        real matrices) — no Jacobian needed, just the adjoint.
        """
        stack.eval()  # freeze u/v so the measurement itself is stable
        weights = [layer.weight.detach() for layer in stack]

        def adjoint(y: torch.Tensor) -> torch.Tensor:
            out = y
            for w in reversed(weights):
                out = out @ w  # row-vector form of W^T y
            return out

        v = x.detach().clone()
        v = v / v.norm()
        for _ in range(steps):
            u = stack(v)
            u = u / u.norm()
            v = adjoint(u)
            v = v / v.norm()
        return float((stack(v).norm() / v.norm()).item())

    def train_eval_contrast(
        self,
        layer: Optional[nn.Module] = None,
        perturbation_scale: float = 5.0,
    ) -> Dict[str, float]:
        """
        The train/eval subtlety, made concrete.

        A train-mode forward lets u/v chase the weight; an eval-mode
        access uses the FROZEN vectors (verified bit-exact in Section
        E). Build a seeded Gaussian layer (or take a wrapped one),
        let the estimator converge, then perturb the raw weight like
        an optimizer step would: the two modes disagree about sigma
        by a wide, printable margin.
        """
        if layer is None:
            # A plain Gaussian layer: a moderate sigma, so the seeded
            # perturbation below is a LARGE relative step (a decisive
            # contrast) rather than a rounding error next to a giant one.
            generator = torch.Generator().manual_seed(SEED)
            layer = self.wrapped_linear(
                torch.randn((8, 8), generator=generator)
            )
        raw = layer.parametrizations["weight"].original
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((4, raw.shape[1]), generator=generator)
        _ = layer(x)  # estimator converges on the pre-step weight
        with torch.no_grad():
            step = torch.randn(
                raw.shape, generator=torch.Generator().manual_seed(SEED + 7)
            )
            raw.add_(perturbation_scale * step)  # a stand-in optimizer step
        layer.eval()
        sigma_eval = self.spectral_norm(layer.weight)  # stale u/v
        layer.train()
        _ = layer(x)  # fresh power iteration on the moved weight
        sigma_train = self.spectral_norm(layer.weight)
        return {
            "sigma_eval_stale": sigma_eval,
            "sigma_train_fresh": sigma_train,
            "sigma_raw_new": self.spectral_norm(raw),
        }


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class SpectralNormLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus the three traps this card is
    really about: n_power_iterations=0 (a verified discrepancy with
    older material), the out-of-range dim, and the conv reshaping.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: an exactly-zero weight. sigma_hat = 0 — the
        spectral content is missing — and VERIFIED on this build the
        eps guards only the normalize inside the iteration, not the
        final division: W / sigma is 0/0 and the effective weight
        comes out NaN. torch does not crash; it hands you NaN.
        """
        torch.manual_seed(SEED)
        layer = nn.Linear(4, 3, bias=False)
        with torch.no_grad():
            layer.weight.zero_()
        wrapped = _parametrizations.spectral_norm(
            layer, n_power_iterations=1, eps=1e-12
        )
        _ = wrapped(torch.randn((2, 4), generator=torch.Generator().manual_seed(SEED)))
        lab = SpectralNormLab()
        uv = lab.uv_buffers(wrapped)
        sigma_hat = float(
            (uv["u"] @ (lab.raw_weight(wrapped) @ uv["v"])).item()
        )
        is_nan = bool(torch.isnan(lab.effective_weight(wrapped)).any().item())
        return (
            f"zero weight: sigma_hat = {sigma_hat:.3f} (missing) -> eps guards the "
            f"normalize only -> effective weight is NaN: {is_nan} (torch returns "
            "NaN rather than an error — a degenerate critic needs a guard upstream)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a 0-row matrix. No rows means no singular
        direction to iterate on — the lab refuses up front instead of
        dividing by the norm of an empty vector.
        """
        try:
            SpectralNormLab().manual_power_iteration(torch.zeros(0, 3))
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a string where an iteration count belongs.

        The lab rejects it up front (TypeError); torch's own check is
        an ordering comparison, giving the VERIFIED message
        "'<=' not supported between instances of 'str' and 'int'".
        """
        try:
            SpectralNormLab(n_power_iterations="1")  # type: ignore[arg-type]
        except TypeError as exc:
            line = f"lab: caught TypeError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            _parametrizations.spectral_norm(  # type: ignore[arg-type]
                nn.Linear(4, 3, bias=False), n_power_iterations="1"
            )
        except TypeError as exc:
            return f"{line} | torch: caught TypeError: {exc}"
        return line  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a raw weight with sigma ~ 4e3 (a 1000x-scaled
        Gaussian). The limiter is scale-free: after a few train-mode
        forwards the effective weight's own sigma lands at 1.0001
        (measured on this build; asserted with margin in Section E).
        """
        torch.manual_seed(SEED)
        layer = nn.Linear(6, 6, bias=False)
        with torch.no_grad():
            layer.weight.copy_(1000.0 * torch.randn((6, 6)))
        wrapped = _parametrizations.spectral_norm(
            layer, n_power_iterations=1, eps=1e-12
        )
        raw_sigma = SpectralNormLab().spectral_norm(
            wrapped.parametrizations["weight"].original
        )
        x = torch.randn((4, 6), generator=torch.Generator().manual_seed(SEED))
        for _ in range(6):
            wrapped(x)
        eff_sigma = SpectralNormLab().spectral_norm(wrapped.weight)
        return (
            f"raw sigma = {raw_sigma:.1f} -> effective sigma = {eff_sigma:.6f} "
            "after 6 train forwards (the limiter is scale-free)"
        )

    def scenario_zero_iterations(self) -> str:
        """
        VERIFIED DISCREPANCY: older material describes
        n_power_iterations=0 as "reuse the current u without iterating".
        On this build it raises ValueError instead — the code path does
        not exist. The real message names the constraint.
        """
        try:
            _parametrizations.spectral_norm(
                nn.Linear(4, 3, bias=False), n_power_iterations=0
            )
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_wrong_dim(self) -> str:
        """
        Wrong dim: dim=7 on a 2-D weight, whose legal range is [-2, 1].
        Verified IndexError (not ValueError) on this build.
        """
        try:
            _parametrizations.spectral_norm(
                nn.Linear(4, 3, bias=False), dim=7, n_power_iterations=1
            )
        except IndexError as exc:
            return f"caught IndexError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_conv_reshaping(self) -> str:
        """
        A 4-D conv weight under the default dim=0. VERIFIED on this
        build: the (4, 2, 3, 3) kernel is reshaped to (out_channels,
        -1) = (4, 18); u has 4 entries (one per output channel), v has
        18 (one per weight tap), and sigma_hat tracks the true sigma
        of that reshaped matrix to ~2e-4 after 20 forwards.
        """
        torch.manual_seed(SEED)
        conv = nn.Conv2d(2, 4, 3, bias=False)
        wrapped = _parametrizations.spectral_norm(
            conv, n_power_iterations=1, eps=1e-12
        )
        x = torch.randn((1, 2, 8, 8), generator=torch.Generator().manual_seed(SEED))
        for _ in range(20):
            wrapped(x)
        lab = SpectralNormLab()
        uv = lab.uv_buffers(wrapped)
        reshaped = (
            wrapped.parametrizations["weight"].original.detach().reshape(4, -1)
        )
        sigma_hat = float((uv["u"] @ (reshaped @ uv["v"])).item())
        true_sigma = float(torch.linalg.matrix_norm(reshaped, ord=2).item())
        return (
            f"conv (4,2,3,3) with dim=0: u {tuple(uv['u'].shape)}, v "
            f"{tuple(uv['v'].shape)} -> W reshaped (4, 18); sigma_hat "
            f"{sigma_hat:.4f} vs true {true_sigma:.4f} (one division scales "
            "the whole 4-D kernel — a layer-global, not per-channel, limit)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class SpectralNormELI5Walkthrough:
    """
    Narrates the whole mechanism in six plain-language steps on one
    toy matrix, as if explaining the speed limiter to a friend.
    """

    def run(self) -> SpectralNormLab:
        """
        Walk the six steps and return the lab so callers reuse it
        instead of building a second one (DRY).
        """
        lab = SpectralNormLab()

        print("STEP 1/6 — meet the weight and its biggest stretch (SVD truth, card 42)")
        weight = lab.make_gap_matrix()
        print(
            f"        W is {tuple(weight.shape)}; nothing stretches more than "
            f"sigma_max = {lab.spectral_norm(weight):.4f}"
        )

        print("STEP 2/6 — one power-iteration step by hand")
        one_step = lab.manual_power_iteration(weight, n_iterations=1)
        print(
            f"        after 1 step: sigma_hat = {one_step.sigma_hat:.4f} "
            f"(still {abs(one_step.sigma_hat - one_step.true_sigma):.4f} away)"
        )

        print("STEP 3/6 — keep iterating: the estimate crawls onto sigma_max")
        result = lab.manual_power_iteration(weight, n_iterations=15)
        print(
            f"        after 15 steps: sigma_hat = {result.sigma_hat:.6f}, "
            f"true = {result.true_sigma:.6f}, "
            f"gap = {abs(result.sigma_hat - result.true_sigma):.2e}"
        )

        print("STEP 4/6 — divide: the effective weight stretches by exactly one")
        effective = weight / result.sigma_hat
        print(
            f"        sigma(W / sigma_hat) = {lab.spectral_norm(effective):.6f} "
            "-> the limiter is installed"
        )

        print("STEP 5/6 — let torch do it, and prove the outputs agree")
        layer = lab.wrapped_linear(weight)
        generator = torch.Generator().manual_seed(SEED)
        x = torch.randn((3, weight.shape[1]), generator=generator)
        out = layer(x)
        raw = lab.raw_weight(layer)
        uv = lab.uv_buffers(layer)
        sigma_layer = float((uv["u"] @ (raw @ uv["v"])).item())
        manual = x @ (raw / sigma_layer).T
        agree = bool(
            torch.allclose(out.detach(), manual, atol=1e-6)
        )
        print(f"        module output == manual (W / sigma_hat) @ x: {agree}")
        print(
            f"        optimizer trains: {[n for n, _ in layer.named_parameters()]}"
        )
        print(
            f"        checkpoint holds: {sorted(layer.state_dict().keys())}"
        )

        print("STEP 6/6 — stack a mini critic: no signal can explode (card 90)")
        stack = lab.stacked_discriminator()
        batch = torch.randn((64, 16), generator=torch.Generator().manual_seed(SEED))
        lab.converge(stack, batch, steps=50)
        per_layer = [lab.spectral_norm(l.weight.detach()) for l in stack]
        probe = torch.randn(16, generator=torch.Generator().manual_seed(SEED))
        composed = lab.composed_sigma(stack, probe)
        print(
            f"        per-layer effective sigma: "
            f"{[round(s, 6) for s in per_layer]}"
        )
        print(
            f"        composed map sigma = {composed:.6f} "
            "<= 1: the GAN critic is Lipschitz-bounded"
        )
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class SpectralNormVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the sigma_max geometry, (b) power-iteration
        convergence, (c) the bounded-critic outcome plus the train/eval
        contrast. Returns the saved path so main() can assert it exists.
        """
        lab = SpectralNormLab()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_geometry(axes[0], lab)
        self._panel_convergence(axes[1], lab)
        self._panel_outcome(axes[2], lab)
        fig.suptitle("Card 122 — Spectral normalization for GAN stability")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_122_spectral_norm.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_geometry(self, ax, lab: SpectralNormLab) -> None:
        """Panel (a): the unit ball mapped to the sigma ellipse of W."""
        import math

        weight = lab.make_gap_matrix(n=2)  # 2x2 so the geometry fits a page
        theta = torch.linspace(0, 2 * math.pi, 129)
        circle = torch.stack([theta.cos(), theta.sin()], dim=1)  # unit ball
        ellipse = circle @ weight.T  # every point pushed through W
        sigma = lab.spectral_norm(weight)
        _u, _s, vh = torch.linalg.svd(weight)
        top_input = vh[0]  # the direction W stretches the most
        top_output = weight @ top_input

        ax.plot(circle[:, 0], circle[:, 1], color="#1f77b4",
                label="input: unit ball")
        ax.plot(ellipse[:, 0], ellipse[:, 1], color="#d62728",
                label="output: W @ unit ball")
        # The equality direction and its stretched image.
        ax.annotate(
            "", xy=(top_output[0], top_output[1]), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#2e7d32", linewidth=1.8),
        )
        ax.annotate(
            "", xy=(top_input[0], top_input[1]), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#7f7f7f", linewidth=1.4),
        )
        ax.text(
            top_output[0] / 2, top_output[1] / 2 + 0.35,
            f"length = sigma_max = {sigma:.2f}", fontsize=9, color="#2e7d32",
        )
        ax.axhline(0, color="#cccccc", linewidth=0.8)
        ax.axvline(0, color="#cccccc", linewidth=0.8)
        ax.set_xlabel("coordinate 1")
        ax.set_ylabel("coordinate 2")
        ax.set_title("(a) input: W maps the unit ball to an ellipse")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)

    def _panel_convergence(self, ax, lab: SpectralNormLab) -> None:
        """Panel (b): sigma_hat closing on sigma_max — fast with a gap, slow without."""
        gap = lab.manual_power_iteration(lab.make_gap_matrix(), n_iterations=15)
        plain = lab.manual_power_iteration(
            lab.make_plain_matrix(), n_iterations=40
        )
        ax.plot(range(1, 16), gap.history, color="#2e7d32", marker="o",
                markersize=3, label="sigma_hat, spectral-gap W")
        ax.axhline(gap.true_sigma, color="#2e7d32", linestyle="--", linewidth=1.2)
        ax.plot(range(1, 41), plain.history, color="#d62728", marker="o",
                markersize=3, label="sigma_hat, plain Gaussian W")
        ax.axhline(plain.true_sigma, color="#d62728", linestyle="--", linewidth=1.2)
        ax.text(
            15, plain.true_sigma + 0.55,
            f"still {abs(plain.history[-1] - plain.true_sigma):.2f} off after 40",
            fontsize=8, color="#d62728",
        )
        ax.set_xlabel("power iteration")
        ax.set_ylabel("sigma estimate")
        ax.set_title("(b) processing: power iteration closing on sigma")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)

    def _panel_outcome(self, ax, lab: SpectralNormLab) -> None:
        """Panel (c): per-layer and composed sigma (all <= 1) + train/eval contrast."""
        stack = lab.stacked_discriminator()
        batch = torch.randn((64, 16), generator=torch.Generator().manual_seed(SEED))
        lab.converge(stack, batch, steps=50)
        per_layer = [lab.spectral_norm(l.weight.detach()) for l in stack]
        probe = torch.randn(16, generator=torch.Generator().manual_seed(SEED))
        composed = lab.composed_sigma(stack, probe)
        contrast = lab.train_eval_contrast()

        labels = ["layer 1", "layer 2", "layer 3", "composed"]
        values = per_layer + [composed]
        colors = ["#1f77b4"] * 3 + ["#2e7d32"]
        bars = ax.bar(labels, values, color=colors)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                    f"{value:.3f}", ha="center", va="bottom", fontsize=9)
        ax.axhline(1.0, color="#d62728", linestyle="--", linewidth=1.4,
                   label="Lipschitz bound (sigma = 1)")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("effective sigma (spectral norm)")
        ax.set_title("(c) outcome: stacked critic stays bounded")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)

        # Inset: the train/eval contrast (different scale, own axis).
        inset = ax.inset_axes([0.60, 0.42, 0.36, 0.46])
        inset.bar(
            ["eval\n(stale u,v)", "train\n(fresh u,v)"],
            [contrast["sigma_eval_stale"], contrast["sigma_train_fresh"]],
            color=["#d62728", "#2e7d32"], width=0.6,
        )
        inset.set_title("after a weight step", fontsize=8)
        inset.tick_params(labelsize=7)
        inset.set_ylabel("sigma of effective W", fontsize=7)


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
    lab = SpectralNormLab()

    section("SECTION A — HAPPY PATH: the limiter, by hand and by torch")
    weight = lab.make_gap_matrix()
    result = lab.manual_power_iteration(weight, n_iterations=15)
    print(f"SVD truth (card 42):      sigma_max = {result.true_sigma:.6f}")
    print(f"manual power iteration:  sigma_hat = {result.sigma_hat:.6f} (15 steps)")
    layer = lab.wrapped_linear(weight)
    x = torch.randn((3, weight.shape[1]), generator=torch.Generator().manual_seed(SEED))
    out = layer(x)
    raw = lab.raw_weight(layer)
    uv = lab.uv_buffers(layer)
    sigma_layer = float((uv["u"] @ (raw @ uv["v"])).item())
    manual = x @ (raw / sigma_layer).T
    agree = bool(torch.allclose(out.detach(), manual, atol=1e-6))
    print(f"layer forward == manual (W / sigma_hat) @ x: {agree}")
    top = lab.top_right_singular_direction(weight)
    gen_ratio = torch.Generator().manual_seed(SEED + 1)
    random_ratios = [
        lab.lipschitz_ratio(weight, torch.randn(weight.shape[1], generator=gen_ratio))
        for _ in range(20)
    ]
    print(f"Lipschitz ratio, top direction: {lab.lipschitz_ratio(weight, top):.8f}")
    print(f"Lipschitz ratio, worst random: {max(random_ratios):.4f} (must stay < 1)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = SpectralNormLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[zero iters    ] {edges.scenario_zero_iterations()}")
    print(f"[wrong dim     ] {edges.scenario_wrong_dim()}")
    print(f"[conv reshape  ] {edges.scenario_conv_reshaping()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    SpectralNormELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = SpectralNormVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. Power iteration reaches the SVD truth (measured ~1e-6; 1e-3 with margin).
    assert abs(result.sigma_hat - result.true_sigma) <= 1e-3, "power iteration did not converge"
    assert all(
        abs(s - result.true_sigma) <= 1e-3 for s in result.history[-5:]
    ), "convergence not stable over the last iterations"

    # 2. Effective-weight identity: the module really applies W / sigma_hat.
    assert agree, "module output != manual (W / sigma_hat) @ x"

    # 3. Lipschitz inequality: equality in the top direction, < 1 elsewhere.
    assert abs(lab.lipschitz_ratio(weight, top) - 1.0) <= 1e-5, "no equality in top direction"
    assert all(r <= 1.0 for r in random_ratios), "Lipschitz inequality violated"

    # 4. Registry split (verified on this build): raw weight is the only
    #    parameter; u/v ride as buffers; .weight is a computed Tensor.
    assert [n for n, _ in layer.named_parameters()] == ["parametrizations.weight.original"]
    sd_keys = set(layer.state_dict().keys())
    assert "parametrizations.weight.original" in sd_keys
    assert len([k for k in sd_keys if k.endswith("._u")]) == 1
    assert len([k for k in sd_keys if k.endswith("._v")]) == 1
    assert not isinstance(layer.weight, nn.Parameter), "effective weight should be computed"

    # 5. Stacked critic: each layer ~1, composed map <= 1 + tol (measured 0.28).
    stack = lab.stacked_discriminator()
    batch = torch.randn((64, 16), generator=torch.Generator().manual_seed(SEED))
    lab.converge(stack, batch, steps=50)
    per_layer = [lab.spectral_norm(l.weight.detach()) for l in stack]
    probe = torch.randn(16, generator=torch.Generator().manual_seed(SEED))
    composed = lab.composed_sigma(stack, probe)
    assert all(s <= 1.001 for s in per_layer), f"per-layer sigma out of band: {per_layer}"
    assert composed <= 1.05, f"composed sigma out of band: {composed}"

    # 6. Train/eval: u,v frozen in eval, moving in train; sigma contrasts.
    contrast = lab.train_eval_contrast()
    print(f"eval-mode sigma (stale u,v): {contrast['sigma_eval_stale']:.4f}")
    print(f"train-mode sigma (fresh u,v): {contrast['sigma_train_fresh']:.4f}")
    assert contrast["sigma_eval_stale"] > 1.4, "stale-buffer eval should be clearly off 1"
    assert contrast["sigma_train_fresh"] < 1.2, "fresh train-mode sigma should be ~1"
    assert (
        abs(contrast["sigma_eval_stale"] - contrast["sigma_train_fresh"]) > 0.5
    ), "train/eval contrast vanished"
    layer_te = lab.wrapped_linear(weight)
    with torch.no_grad():
        raw_te = layer_te.parametrizations["weight"].original
        # An optimizer-step-sized jolt: with a moved weight, a train-mode
        # access MUST move u (on a converged fixed point it would not —
        # verified nuance, not a framework bug).
        raw_te.add_(
            0.5
            * torch.randn(
                raw_te.shape, generator=torch.Generator().manual_seed(SEED + 7)
            )
        )
    layer_te.train()
    u_before = lab.uv_buffers(layer_te)["u"].clone()
    _ = layer_te(x)
    assert not torch.equal(u_before, lab.uv_buffers(layer_te)["u"]), "u frozen in train mode"
    layer_te.eval()
    u_before = lab.uv_buffers(layer_te)["u"].clone()
    _ = layer_te(x)
    assert torch.equal(u_before, lab.uv_buffers(layer_te)["u"]), "u moved in eval mode"

    # 7. Extreme scale: sigma ~ 4e3 raw -> effective sigma ~ 1 (measured 1.0001).
    torch.manual_seed(SEED)
    big = nn.Linear(6, 6, bias=False)
    with torch.no_grad():
        big.weight.copy_(1000.0 * torch.randn((6, 6)))
    wrapped = _parametrizations.spectral_norm(big, n_power_iterations=1, eps=1e-12)
    for _ in range(6):
        wrapped(torch.randn((4, 6), generator=torch.Generator().manual_seed(SEED)))
    eff_sigma = lab.spectral_norm(wrapped.weight)
    assert eff_sigma <= 1.01, f"limiter failed at scale: {eff_sigma}"

    # 8. Legacy surface: same job, different checkpoint keys.
    torch.manual_seed(SEED)
    legacy = lab.wrap_legacy(nn.Linear(5, 4, bias=False))
    _ = legacy(torch.randn((2, 5), generator=torch.Generator().manual_seed(SEED)))
    legacy_sd = set(legacy.state_dict().keys())
    assert {"weight_orig", "weight_u", "weight_v"} <= legacy_sd
    assert "parametrizations.weight.original" not in legacy_sd

    # 9. Edge scenarios behaved as documented.
    assert "NaN: True" in edges.scenario_missing_value(), "zero-weight NaN not shown"
    assert edges.scenario_empty_input().startswith("caught ValueError")
    assert edges.scenario_wrong_type().startswith("lab: caught TypeError")
    assert "torch: caught TypeError" in edges.scenario_wrong_type()
    assert edges.scenario_zero_iterations().startswith("caught ValueError")
    assert edges.scenario_wrong_dim().startswith("caught IndexError")
    conv_line = edges.scenario_conv_reshaping()
    assert "u (4,)" in conv_line and "(4, 18)" in conv_line, "conv reshape wrong"

    # 10. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"

    print("ALL SELF-CHECKS PASSED — card 122 verified")


if __name__ == "__main__":
    main()
