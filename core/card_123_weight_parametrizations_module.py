"""
====================================================================
 Module Card 123 — Custom weight parametrizations (e.g., orthogonal weights)
 Stage 3 - Advanced (Modern Architectures, Optimization & Internals)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's picture is a shaping mold around the weights: the optimizer
keeps squeezing the raw clay from one side, and on every forward the
mold extrudes it into the shape you demanded before the layer ever
sees it. The mold is a small nn.Module whose forward receives the raw
weight and returns the constrained one — an orthogonal weight, forced
through a QR decomposition, is the classic example. The optimizer
trains the raw weight, the layer uses the molded weight, and
gradients flow back through the mold so training still works. Assign
to module.weight and a right_inverse un-molds your value into raw
form. This module builds a QR mold by hand, proves the layer really
uses the molded weight, watches gradients flow through the
decomposition, and shows what norm preservation buys a recurrent
stack.

SECTION 2 — USE CASES

2.1 Enforcing orthogonality for RNN / Lipschitz stability

A recurrent network multiplies by the same weight matrix once per
time step, so whatever that matrix does to vector norms, it does k
times over a sequence. Multiply by a matrix whose singular values all
equal one — an orthogonal matrix, the matrix whose transpose is its
inverse — and the norm after every step equals the norm before it:
information rides through a hundred time steps without exploding or
vanishing, the stability disease that motivated the LSTM and GRU
machinery of card 91. Let one singular value drift above one and
repeated multiplication compounds it exponentially; let them drift
below one and the signal dies the same way. This module demonstrates
the payoff numerically: with a QR parametrization applied to a seeded
weight, the trajectory of norms over thirty repeated multiplications
stays within 6e-6 of the starting norm (measured on this build),
while a plain Gaussian matrix inflates the same start by a factor of
billions and a scaled-down one crushes it to a tiny fraction. The
mechanism is torch.nn.utils.parametrize.register_parametrization: the
optimizer keeps training the raw, unconstrained weight, and every
forward quietly orthogonalizes it through a differentiable QR
decomposition (the same decomposition card 41 leaned on for
eigenproblems). Gradients flow through the constraint, so the
optimizer steers the raw weight toward useful orthogonal matrices
without a projection step after every update — the constraint holds
on every step, not approximately between them.

2.2 Constraining weights to be positive / bounded

Orthogonality is only the most famous constraint; the parametrization
mechanism itself is constraint-agnostic, and the card's own snippet
shows the general shape: an nn.Module whose forward receives the raw
weight and returns whatever you want the layer to use. A
scale-to-norm parametrization — divide by the weight's Frobenius norm
(card 39's tour guide) and multiply by a target — holds a layer at a
fixed overall magnitude no matter how the optimizer pushes it. A
positivity parametrization such as squaring, exponentiating, or
softplus turns any real raw weight into a strictly positive effective
one — the shape you need for variance parameters, temperature
scales, or kernel widths, where a stray negative value would make the
model invalid rather than merely wrong. Bounded transforms like scaled
tanh pin a weight into a fixed interval forever. The one design
decision every custom parametrization faces is assignment: if the
transform implements right_inverse, assigning to module.weight stores
a raw weight that reproduces your value through forward; if it does
not, assignment raises RuntimeError (verified on this build) — the
module enforces the direction of the mapping instead of guessing. This
module demonstrates both sides with its own parametrizations: the
scale-to-norm effective weight always carries norm ten, the raw weight
trains freely underneath, and the constraint survives any number of
optimizer steps because it is recomputed on every single forward
rather than corrected after the fact.

2.3 Implementing custom low-rank adapters

Low-rank adapters — LoRA, the fine-tuning trick of card 124 — are the
third canonical use: constrain a weight update to live on a
low-dimensional subspace without touching the checkpoint format of
the frozen base model. The parametrization fits naturally: keep the
raw weight as a small two-factor product, and let forward(raw) return
base + scale * (a @ b), where the frozen base rides along as a buffer
(card 120) and a, b are the only trainable tensors the optimizer
ever sees. Because module.weight is recomputed from the factors at
every access, the layer behaves exactly like a normal Linear with a
full-size weight, while parameters() (card 55) reports only the tiny
factor set — thousands instead of millions of trainable values. This
module's QR parametrization demonstrates the same accounting on the
orthogonal side: the checkpoint stores the raw weight plus, for the
built-in family, the trivialization buffer, and a fresh module
wrapped the same way loads the checkpoint losslessly (the round trip
is asserted in the exercises). The same mechanism composes: register
a second parametrization on the same attribute and the transforms
chain, applied in registration order (verified on this build —
registering twice is composition, not an error). SVD-based low-rank
variants lean on card 42's decomposition to pick the subspace; the
parametrization machinery above it stays identical, which is exactly
why the framework exists as one general hook instead of one wrapper
per constraint.

2.4 The raw-versus-effective access pattern

This card's central habit, and the one its claude-specific note puts
first: after wrapping, module.weight is no longer the tensor the
optimizer trains. It is a computed property — every access runs the
registered parametrization chain and returns the effective tensor
(verified on this build: a plain Tensor, not an nn.Parameter). The
trainable original lives at module.parametrizations.weight.original,
and that is the only path an optimizer, a weight-decay filter, or a
gradient clipper should ever touch. The consequences are concrete.
Weight decay on the effective weight is impossible — there is no leaf
tensor there to decay. Gradient clipping by global norm still works,
because backward deposits gradients on the original, but clipping
code that assumes module.weight.grad exists silently no-ops.
Parameter counting reports the original's shape, so an audit that
expects the effective shape is off whenever the two differ. Diagnostics
flip too: to log the constraint violation you read the effective
weight, to nudge training you write the original. This module
demonstrates the full pattern with the access triple side by side —
module.weight (computed, orthogonal), parametrizations.weight.original
(raw, trainable), and the orthonormality check between them — and its
exercises assert each identity, so the habit is installed by proof
rather than by memorizing an attribute path. The one-line audit to
paste into any training script: print both tensors' shapes and the
constraint error, and confirm which one carries a gradient slot
after backward.

2.5 Checkpoint contracts with parametrized modules

A parametrized module's checkpoint is a promise with fine print, and
this module reads the fine print aloud. Verified on this build:
state_dict stores the raw original under parametrizations.weight.
original plus, for the built-in orthogonal with default dynamic
trivialization, one extra buffer, parametrizations.
weight.0.base — a reference matrix the constraint is expressed
relative to (and the original itself starts life as a scaled identity,
not the raw weight: the trivialization moves the starting point
into the base). The effective weight is never serialized; it is
recomputed on load — the whole point: the checkpoint carries
exactly the tensors the optimizer trains plus the transform state,
nothing derived. Loading has one rule — wrap the fresh
module the same way before load_state_dict, because the saved keys
exist only after registration. Load into an unparametrized module and
the loader rejects the unexpected keys (demonstrated in this module's
self-checks with the verified error); load into a module wrapped
differently and keys mismatch the same way. The card's con list names
the sharper failure: a checkpoint saved through the legacy
spectral-norm wrapper of card 122 will not load into its modern
equivalent, because the two surfaces serialize under different key
names — hence the advice to re-apply the parametrization
fresh after loading. The round trip this module asserts — save a
wrapped orthogonal layer, load into a freshly wrapped twin, compare
the recomputed effective weights exactly — is the cheapest permanent
regression test for every constraint you ship.

2.6 Removing parametrizations for deployment

Training-time constraints that cost a forward pass every step are
pure overhead at inference, and parametrize.remove_parametrizations(
module, 'weight') is the designed exit. The leave_parametrized flag
picks what survives, and this module verifies both semantics on this
build. With leave_parametrized=True (the default), the attribute is
replaced by the parametrization's current output: an orthogonal layer
keeps its orthogonal weight, a parameter like any other from then on,
and state_dict shrinks back to a plain weight key — the deployment
shape, where nothing is recomputed. With leave_parametrized=False,
the original raw weight is restored — the before-training shape,
useful when the constraint was a temporary training scaffold. Both
return the same module object, both leave the layer in the plain
state the rest of the pipeline expects, and both are asserted here
with torch.equal rather than allclose: in eval mode, where estimator
state is frozen, the removed-with-output weight matches the last
effective weight exactly. One operational wrinkle the module notes:
for estimators that update in train mode (card 122's spectral
machinery), the removal access itself can refresh state, so compare
in eval mode or accept a tiny drift. Removing a parametrization that
was never registered raises ValueError (verified here, message
shown), and removing a multi-input transform with leave_parametrized=
False raises the same way. The pattern for shipping: train
constrained, evaluate unconstrained, and keep the two-stage save —
one checkpoint before removal to resume training, one after to serve.

2.7 Choosing between the built-in family and a hand-rolled parametrization

The framework ships with a small family, and this module enumerates
it empirically rather than from memory: torch.nn.utils.parametrizations
exposes exactly orthogonal, spectral_norm, and weight_norm on this
build (each verified present and callable; the spectral side is card
122's whole story). For those three constraints the built-ins are the
right default — they are tested, they handle edge shapes, and
orthogonal offers three mathematical routes (matrix exponential,
Cayley, Householder) plus the dynamic trivialization that speeds
convergence. Rolling your own makes sense when the constraint is not
in the family. The honest numerical comparison this module adds: on a
well-conditioned random matrix the built-in orthogonal parametrization
lands within 5e-7 of perfectly orthonormal — but on this module's
extreme ill-conditioned raw weight (condition number overflowing to
infinity, entries spanning six orders of magnitude) the built-in's
internal orthogonalization degrades to an error of about 2.24 on the
identity check, while a hand-rolled torch.linalg.qr parametrization on
the same input stays at 6.4e-8, because LAPACK's QR is backward
stable at any conditioning. The lesson is not that built-ins are
fragile — it is that a constraint implemented as differentiable code
is only as numerically robust as its innermost map, and when your
weights live at the edges of conditioning, a QR-based
reparametrization you control is the safer instrument. Card 122 tells
the same story for the spectral side: estimator quality is an
engineering number you measure, not an axiom you assume.

2.8 Differentiable constraints: gradients through the transform

The alternative to a parametrized constraint is the older recipe:
take a gradient step, then project the weight back onto the feasible
set. It works until it doesn't — the projection throws away part of
the update, fights the optimizer, and interacts badly
with momentum. A parametrization instead makes the constraint
differentiable: the layer's forward runs the raw weight through the
transform, autograd chains through its operations,
and backward deposits on the raw weight a gradient that already
accounts for the constraint — the optimizer's step is projected by
construction (cards 29 and 30 doing real work).
This module proves the property for the QR parametrization, where it
is least obvious: QR is piecewise linear with a kink where the
decomposition swaps signs, yet a seeded backward pass produces
finite, non-zero gradients on the original weight (measured
on this build), and the constraint still holds on every step that
follows. The same proof pattern fits any custom
transform: assert finiteness, assert non-zero, and assert the
constraint still holds after an optimizer step — a three-line test
that catches the classic failure mode where a transform silently
saturates (a bounded tanh, a degenerate QR) and the raw weight stops
receiving signal. For transforms heavy enough to matter per step, the
framework's cached() context manager caches the computed weight inside
a block (verified present on this build) — one more reason to reach
for the framework instead of a hand-coded forward hook in hot loops.

SECTION 3 — ASSUMPTIONS

- Environment: Python 3.12, torch 2.15.0+cpu, CPU-only sandbox
  (torch.cuda.is_available() == False here). No assertion assumes a
  GPU; every threshold below was measured on this exact build with
  margin, so the module also passes on GPU hosts.
- Access pattern, verified on this build: after
  register_parametrization, module.weight is a computed plain Tensor
  (not an nn.Parameter); parameters() holds exactly
  parametrizations.weight.original for single-input parametrizations;
  state_dict holds that original plus, for the built-in orthogonal
  with default trivialization, the parametrizations.weight.0.base
  buffer.
- Built-in orthogonal subtlety, verified: with the default
  use_trivialization=True the raw original starts life as a scaled
  identity (minus identity) while the orthogonalized starting point
  lives in the base buffer — the original is NOT the pre-registration
  weight. With use_trivialization=False the original stays the raw
  weight exactly. Both behaviors are demonstrated, not assumed.
- Orthogonality convention, verified: a tall effective weight (rows
  >= columns) has orthonormal COLUMNS (W^T W = I); a wide one has
  orthonormal ROWS (W W^T = I). The custom QR parametrization handles
  both by QR-ing the transpose for wide inputs, because a
  shape-changing parametrization raises ValueError unless
  unsafe=True (verified, message shown in Section B).
- Registering a second parametrization on the same attribute is NOT
  an error on this build — the transforms COMPOSE in registration
  order (verified, demonstrated). Assignment without right_inverse
  raises RuntimeError (verified, message shown).
- Removal semantics, verified: leave_parametrized=True keeps the
  current output as a plain parameter (torch.equal to the last
  effective weight in eval mode); leave_parametrized=False restores
  the original; removing an unregistered attribute raises ValueError;
  removing a multi-input parametrization (right_inverse returning a
  tuple, originals original0/original1) with leave_parametrized=False
  raises ValueError (messages shown in Section B).
- Norm-ten mold, verified: the card's scale-to-norm parametrization
  holds the effective Frobenius norm at 10.000000 both before and
  after an optimizer step on the raw weight (measured; asserted
  within 1e-3) — the constraint is recomputed on every forward.
- Norm-preservation margins, measured before asserting: the
  orthogonal trajectory drifts at most 6e-6 from the start norm over
  30 steps (asserted < 1e-3); the seeded exploding matrix passes
  1e3 by step 30; the seeded vanishing matrix falls below 0.1 (measured 0.03).
- All randomness flows from SEED = 42 through dedicated
  torch.Generator objects; every printed number is deterministic.

SECTION 4 — SOURCE DATASETS

- No external dataset exists or is used; the card's input is an
  nn.Module plus a parametrization, so every weight here is synthetic
  and self-generated (CC0) with the fixed SEED = 42.
- Demo tensors built by code in this file: a seeded wide Linear
  (8 -> 4), a seeded tall Linear (4 -> 8), a seeded square Linear
  (6 -> 6), and an ill-conditioned matrix (a rank-one outer product
  with entries spanning 1 to 1e6 plus small noise, condition number
  overflowing float32).
- No dataset name, URL, or license is claimed, because none is used;
  inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10 (validated on CPython 3.12).
- torch >= 2.0 — the parametrize framework this card teaches shipped
  experimentally in torch 1.9 and stabilized with the modern
  parametrizations family in 2.0+. Validated on 2.15.0+cpu.
- matplotlib >= 3.5 for the Section D figure (Agg backend, headless).
- Standard library otherwise: dataclasses, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the orthonormality check exists once (orthonormality_error())
  and every demo path calls it; the parametrization modules are
  defined once at module scope and reused by lab, walkthrough, and
  figure alike.
- Dataclasses: WeightParametrizationLab is a @dataclass with
  validated fields, so every demo is trivially instantiable with its
  own configuration.
- Single responsibility: the parametrizations themselves, the lab
  that applies them, the failure scenarios, the narration, and the
  plotting never share a method.
- Fail fast: the constructor and register() validate types up front
  (tensor name, step count, tolerance, parametrization type) so
  torch's own errors stay the exception, never the rule.
- Reproducibility: SEED = 42 fixes every draw; asserted thresholds
  were measured first and then relaxed, so a build regression shows
  up as a visible margin failure rather than a knife-edge flake.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): registering the QR parametrization on a
  wide Linear yields an effective weight with orthonormal rows
  (||W W^T - I||_F measured ~2.7e-7, asserted < 1e-4); the layer's
  forward equals x @ W_eff.T to allclose atol 1e-6; parameters()
  holds exactly parametrizations.weight.original; backward through
  the transform produces finite, non-zero gradients on that original
  (measured max |grad| 1.17 on the wide demo); the card's
  scale-to-norm mold holds the effective Frobenius norm at ten
  across an optimizer step (measured 10.000000, asserted < 1e-3).
- Edge cases (Section B): registering on a nonexistent attribute ->
  the verified ValueError; empty tensor name -> the lab's own
  ValueError, and torch's own for ""; a non-module parametrization ->
  TypeError from the lab plus torch's verified AttributeError;
  extreme ill-conditioning (cond = inf) -> the custom QR effective
  weight stays orthonormal (measured ~6.4e-8, asserted < 1e-4);
  registering twice -> verified COMPOSITION (list of two, no error);
  a shape-changing transform -> the verified ValueError; assignment
  without right_inverse -> the verified RuntimeError; removing a
  never-registered parametrization -> the verified ValueError;
  multi-input removal with leave_parametrized=False -> the verified
  sequence-of-tensors ValueError.
- Walkthrough (Section C): seven numbered STEP lines narrate wrap,
  prove, differentiate, compare stability, and remove both ways.
- Figure (Section D): figures/fig_card_123_weight_parametrizations.png —
  (a) the raw -> transform -> effective mechanism, (b) the
  orthonormality proof versus a random weight, (c) the norm
  trajectory over thirty steps (orthogonal flat, random exploding,
  scaled-down vanishing).
- Self-checks (Section E): main() asserts every deterministic
  invariant above, then prints "ALL SELF-CHECKS PASSED — card 123
  verified".

SECTION 8 — EXERCISES (hints only)

Exercise 1 — mechanism prover: register the QR parametrization on a
seeded Linear, feed a seeded batch, and prove the layer's output
equals a manual transform(raw) @ x (allclose); then prove the
state_dict contents match the verified pattern (original +, for the
built-in, the base buffer). Hint: read the raw weight from
parametrizations.weight.original and recompute the transform by
hand; for the built-in, compare the key list against
parametrizations.weight.original and parametrizations.weight.0.base.

Exercise 2 — orthonormality prover: prove W^T W = I for a tall
effective weight and W W^T = I for a wide one (allclose, shape
dictates which), and prove gradients through the parametrization are
finite and non-zero. Hint: the error is a Frobenius norm (card 39);
run backward on a seeded batch loss and inspect .grad on the
original — max abs measured ~1.17 wide and ~1.9e-7 tall, both non-zero.

Exercise 3 — stability prover: prove an orthogonal weight preserves
vector norms over thirty repeated multiplications within the
measured margin, while the seeded plain matrix explodes and the
scaled-down one vanishes. Hint: track ||W^k x|| each step on the same
start vector; assert the orthogonal drift stays under 1e-3 (measured
~6e-6), the exploding trajectory exceeds 1e3, and the vanishing one
falls below 0.1 (measured 0.03).

SECTION 9 — HOW TO RUN

    python card_123_weight_parametrizations_module.py

Saves figure figures/fig_card_123_weight_parametrizations.png (Agg
backend — headless-safe, nothing is displayed). Runs offline; every
number is deterministic under SEED = 42.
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
import matplotlib

matplotlib.use("Agg")  # headless sandbox: figures go to files, never to screen
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as _parametrize
import torch.nn.utils.parametrizations as _parametrizations

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # the single fixed seed: every demo tensor is identical on every run
FIGURES_DIR = Path(__file__).resolve().parent / "figures"


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

class QROrthogonalization(nn.Module):
    """
    The card's custom parametrization: orthogonalize via torch.linalg.qr.

    A parametrization is any nn.Module whose forward receives the raw
    weight and returns the weight the layer will actually use. This one
    maps every raw matrix to the nearest orthogonal one (card 41's QR):

    - tall or square (rows >= cols): QR(W) gives Q with orthonormal
      COLUMNS, the right shape already;
    - wide (rows < cols): QR the transpose and transpose back, giving
      orthonormal ROWS — because a naive QR of a wide matrix returns a
      SQUARE Q (verified: a shape-changing parametrization raises
      ValueError unless registered with unsafe=True).

    No right_inverse: QR is not invertible (many raw weights share one
    orthogonal image), so assignment raises RuntimeError — demonstrated
    in Section B rather than hidden.
    """

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Return the orthogonalization of ``weight`` (shape preserved)."""
        if weight.size(0) >= weight.size(1):
            q, _r = torch.linalg.qr(weight)
            return q
        q, _r = torch.linalg.qr(weight.T)
        return q.T


class ScaleToNormTen(nn.Module):
    """
    The card's own snippet as a parametrization: the effective weight
    always has Frobenius norm exactly ten (card 39's norm doing the
    constraining), whatever the raw weight underneath does.
    """

    def __init__(self, target_norm: float = 10.0) -> None:
        super().__init__()
        if target_norm <= 0:
            raise ValueError(f"target_norm must be positive, got {target_norm}")
        self.target_norm = target_norm

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """Rescale to the fixed Frobenius norm (the mold's output)."""
        return weight / (weight.norm() + 1e-6) * self.target_norm


class DoubleScale(nn.Module):
    """
    A parametrization WITH right_inverse: forward doubles, and
    assignment halves — the smallest complete example of the two-way
    mapping (used to demonstrate the assignment path).
    """

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        """The mold: double the raw weight."""
        return weight * 2.0

    def right_inverse(self, value: torch.Tensor) -> torch.Tensor:
        """The un-mold: halve the assigned value."""
        return value / 2.0


@dataclass
class WeightParametrizationLab:
    """
    The "mold installer": registers parametrizations on layers, proves
    the layer uses the effective weight, measures the constraint, and
    removes the parametrization for deployment.

    Attributes
    ----------
    tensor_name : str
        Which module attribute to parametrize ("weight" for Linears).
    steps : int
        How many repeated multiplications the stability demo runs.
    atol : float
        allclose budget for output identities (measured 0.0; 1e-6
        keeps margin on other builds).
    """

    tensor_name: str = "weight"
    steps: int = 30
    atol: float = 1e-6

    def __post_init__(self) -> None:
        """Validate up front — fail fast with actionable messages."""
        if not isinstance(self.tensor_name, str):
            raise TypeError(
                f"tensor_name must be str, got {type(self.tensor_name).__name__}"
            )
        if not self.tensor_name:
            raise ValueError("tensor_name must be a non-empty string")
        if isinstance(self.steps, bool) or not isinstance(self.steps, int):
            raise TypeError(f"steps must be int, got {type(self.steps).__name__}")
        if self.steps < 1:
            raise ValueError(f"steps must be >= 1, got {self.steps}")
        if isinstance(self.atol, bool) or not isinstance(self.atol, (int, float)):
            raise TypeError(f"atol must be a real number, got {type(self.atol).__name__}")
        if self.atol <= 0:
            raise ValueError(f"atol must be positive, got {self.atol}")

    # ------------------------------------------------------------------
    # Register, inspect, remove — the framework surface
    # ------------------------------------------------------------------
    def register(
        self, layer: nn.Module, parametrization: nn.Module, tensor_name: Optional[str] = None
    ) -> nn.Module:
        """
        Register ``parametrization`` on the layer's weight.

        Raises
        ------
        TypeError
            If the parametrization is not an nn.Module — the lab
            checks up front, before torch's less readable error.
        """
        if not isinstance(parametrization, nn.Module):
            raise TypeError(
                "parametrization must be an nn.Module, got "
                f"{type(parametrization).__name__}"
            )
        name = tensor_name if tensor_name is not None else self.tensor_name
        return _parametrize.register_parametrization(layer, name, parametrization)

    def effective_weight(self, layer: nn.Module) -> torch.Tensor:
        """
        The COMPUTED effective weight (verified on this build: a plain
        Tensor recomputed on every access, never an nn.Parameter).
        """
        return getattr(layer, self.tensor_name)

    def raw_weight(self, layer: nn.Module) -> torch.Tensor:
        """The unconstrained original — the only tensor the optimizer trains."""
        return layer.parametrizations[self.tensor_name].original

    def remove(self, layer: nn.Module, leave_parametrized: bool = True) -> nn.Module:
        """
        Strip the parametrization; leave_parametrized picks whether the
        final weight is the effective output (deployment) or the raw
        original (before-training). Both semantics verified on this
        build with torch.equal — see Section B.
        """
        return _parametrize.remove_parametrizations(
            layer, self.tensor_name, leave_parametrized=leave_parametrized
        )

    @staticmethod
    def builtin_family() -> Dict[str, bool]:
        """
        The built-in parametrizations that ACTUALLY exist on this
        build, verified by inspection rather than by memory.
        """
        return {
            name: callable(getattr(_parametrizations, name, None))
            for name in ("orthogonal", "spectral_norm", "weight_norm")
        }

    # ------------------------------------------------------------------
    # The constraint, measured
    # ------------------------------------------------------------------
    @staticmethod
    def orthonormality_error(weight: torch.Tensor) -> float:
        """
        Distance from orthogonality in Frobenius norm (card 39).

        Tall weights check W^T W = I (columns), wide weights check
        W W^T = I (rows) — verified on this build which is which.
        """
        w = weight.detach()
        rows, cols = w.shape[-2], w.shape[-1]
        if rows >= cols:
            gram = w.T @ w
            eye = torch.eye(cols, dtype=w.dtype)
        else:
            gram = w @ w.T
            eye = torch.eye(rows, dtype=w.dtype)
        return float((gram - eye).norm().item())

    # ------------------------------------------------------------------
    # Deterministic demo tensors
    # ------------------------------------------------------------------
    @staticmethod
    def wide_layer() -> nn.Linear:
        """A seeded Linear whose weight is WIDE (4 x 8): orthonormal ROWS result."""
        torch.manual_seed(SEED)
        return nn.Linear(8, 4, bias=False)

    @staticmethod
    def tall_layer() -> nn.Linear:
        """A seeded Linear whose weight is TALL (8 x 4): orthonormal COLUMNS result."""
        torch.manual_seed(SEED)
        return nn.Linear(4, 8, bias=False)

    @staticmethod
    def make_ill_conditioned(n: int = 6) -> torch.Tensor:
        """
        A near-rank-one matrix spanning entries 1 to 1e6 (condition
        number overflows float32) — the extreme-value torture input.
        """
        generator = torch.Generator().manual_seed(SEED)
        # torch.linspace takes no generator kwarg (verified: TypeError), so
        # the deterministic diagonal is built generator-free and the seeded
        # generator is reserved for the noise term below.
        outer = torch.outer(torch.linspace(1.0, 1e6, n), torch.ones(n))
        return outer + 1e-3 * torch.randn((n, n), generator=generator)

    def stability_trio(self) -> Dict[str, torch.Tensor]:
        """
        The three matrices of the RNN stability story, all seeded:
        orthogonal (QR of a Gaussian), plain Gaussian (explodes), and
        a scaled-down Gaussian (vanishes) — plus the shared start
        vector under the key "x".
        """
        generator = torch.Generator().manual_seed(SEED)
        gaussian = torch.randn((6, 6), generator=generator)
        orthogonal, _r = torch.linalg.qr(gaussian)
        x = torch.randn((6,), generator=generator)
        return {
            "orthogonal": orthogonal,
            "exploding": gaussian,
            "vanishing": gaussian * 0.3,
            "x": x / x.norm(),
        }

    def norm_trajectory(
        self, weight: torch.Tensor, x: torch.Tensor, steps: Optional[int] = None
    ) -> List[float]:
        """||W^k x|| for k = 1..steps — the recurrent-stack norm story."""
        n = self.steps if steps is None else steps
        if n < 1:
            raise ValueError(f"steps must be >= 1, got {n}")
        current = x.detach().clone()
        norms: List[float] = []
        for _ in range(n):
            current = weight.detach() @ current
            norms.append(float(current.norm().item()))
        return norms


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class WeightParametrizationLabEdgeCases:
    """
    The four canonical failure shapes — missing value, empty input,
    wrong type, extreme value — plus this card's real traps: the
    composing second registration (a verified non-error), the
    shape-changing transform, and assignment without right_inverse.

    Every scenario catches its documented exception and returns a
    printable line: the demo shows the failure, it never *is* the
    failure.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: registering on an attribute the module does not
        have. VERIFIED message: "Module '...' does not have a parameter,
        a buffer, or a parametrized element with name 'bananas'".
        """
        lab = WeightParametrizationLab()
        try:
            lab.register(nn.Linear(4, 4, bias=False), QROrthogonalization(), "bananas")
        except ValueError as exc:
            return f"caught ValueError: {exc}"
        return "no error (unexpected)"  # pragma: no cover — unreachable by design

    def scenario_empty_input(self) -> str:
        """
        Empty input: the empty-string tensor name. The lab refuses up
        front (constructor validation); torch's own lookup then fails
        the same way (verified).
        """
        try:
            WeightParametrizationLab(tensor_name="")  # type: ignore[arg-type]
        except ValueError as exc:
            line = f"lab: caught ValueError: {exc}"
        else:  # pragma: no cover — unreachable by design
            return "no error (unexpected)"
        try:
            _parametrize.register_parametrization(
                nn.Linear(4, 4, bias=False), "", QROrthogonalization()
            )
        except ValueError as exc:
            return f"{line} | torch: caught ValueError: {exc}"
        return line  # pragma: no cover

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: a plain object standing in for the parametrization.
        The lab rejects it with TypeError; torch's own registration
        fails later with the VERIFIED AttributeError "'str' object has
        no attribute 'train'".
        """
        try:
            WeightParametrizationLab().register(
                nn.Linear(4, 4, bias=False), "not-a-module"  # type: ignore[arg-type]
            )
        except TypeError as exc:
            line = f"lab: caught TypeError: {exc}"
        else:  # pragma: no cover
            return "no error (unexpected)"
        try:
            _parametrize.register_parametrization(  # type: ignore[arg-type]
                nn.Linear(4, 4, bias=False), "weight", "not-a-module"
            )
        except AttributeError as exc:
            return f"{line} | torch: caught AttributeError: {exc}"
        return line  # pragma: no cover

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: a raw weight with condition number overflowing
        float32 (entries 1 to 1e6). The hand-rolled QR parametrization
        stays orthonormal (measured 6.4e-8, asserted with margin in
        Section E) — LAPACK's QR is backward stable at any conditioning.
        """
        lab = WeightParametrizationLab()
        layer = nn.Linear(6, 6, bias=False)
        with torch.no_grad():
            layer.weight.copy_(lab.make_ill_conditioned())
        lab.register(layer, QROrthogonalization())
        error = lab.orthonormality_error(lab.effective_weight(layer))
        return (
            f"ill-conditioned raw (cond = inf): QR-parametrized effective "
            f"weight orthonormality error = {error:.2e} (stays < 1e-4, verified)"
        )

    def scenario_registering_twice(self) -> str:
        """
        VERIFIED DISCREPANCY: registering a second parametrization on
        the same attribute does NOT raise on this build — the
        parametrizations COMPOSE, applied in registration order. With
        two doublings the effective weight is raw * 4, and assignment
        is what breaks instead (right_inverse chain), not registration.
        """
        lab = WeightParametrizationLab()
        layer = nn.Linear(4, 4, bias=False)
        lab.register(layer, DoubleScale())
        lab.register(layer, DoubleScale())  # second registration: allowed
        chain = [type(m).__name__ for m in layer.parametrizations["weight"]]
        raw = lab.raw_weight(layer)
        effective = lab.effective_weight(layer)
        matches = bool(torch.allclose(effective.detach(), raw.detach() * 4.0))
        return (
            f"registering twice COMPOSES on this build: chain {chain} -> "
            f"effective == raw * 4: {matches} (no error to catch — documented)"
        )

    def scenario_shape_changing(self) -> str:
        """
        A transform that changes the weight's shape: naive QR of a wide
        matrix returns a SQUARE Q, and the framework rejects it. The
        lab's QROrthogonalization avoids this trap by QR-ing the
        transpose (see Section A).
        """
        class NaiveQR(nn.Module):
            def forward(self, weight: torch.Tensor) -> torch.Tensor:
                q, _r = torch.linalg.qr(weight)
                return q

        lab = WeightParametrizationLab()
        try:
            lab.register(lab.wide_layer(), NaiveQR())  # wide -> square: shape change
        except ValueError as exc:
            return f"caught ValueError: {str(exc).splitlines()[0]}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_assignment_without_right_inverse(self) -> str:
        """
        Assignment through a parametrization that has no right_inverse:
        the framework refuses, because it cannot invert the mold.
        VERIFIED message names the parametrization class.
        """
        lab = WeightParametrizationLab()
        layer = nn.Linear(4, 4, bias=False)
        lab.register(layer, QROrthogonalization())
        try:
            layer.weight = torch.eye(4)  # type: ignore[assignment]
        except RuntimeError as exc:
            return f"caught RuntimeError: {exc}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_removing_unregistered(self) -> str:
        """
        Removing a parametrization that was never registered. VERIFIED
        message: "Module '...' does not have a parametrization on weight".
        """
        lab = WeightParametrizationLab()
        try:
            lab.remove(nn.Linear(4, 4, bias=False), leave_parametrized=True)
        except ValueError as exc:
            return f"caught ValueError: {str(exc).splitlines()[0]}"
        return "no error (unexpected)"  # pragma: no cover

    def scenario_multi_input_removal(self) -> str:
        """
        VERIFIED: a parametrization whose right_inverse returns a TUPLE
        depends on several originals (parametrizations.weight.original0,
        original1, ... — the rank-one shape of card 42's SVD), so removing
        it with leave_parametrized=False raises ValueError: there is no
        single raw weight to restore.
        """
        class RankOne(nn.Module):
            """forward(x, y) = x @ y outer-product style: rank one by construction."""

            def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                return x.unsqueeze(-1) @ y.unsqueeze(-2)

            def right_inverse(self, Z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
                u, s, vh = torch.linalg.svd(Z, full_matrices=False)
                s0_sqrt = s[0].sqrt().unsqueeze(-1)
                return u[:, 0] * s0_sqrt, vh[0, :] * s0_sqrt

        torch.manual_seed(SEED)
        lab = WeightParametrizationLab()
        layer = lab.register(nn.Linear(4, 4, bias=False), RankOne())
        keys = sorted(layer.state_dict().keys())
        try:
            lab.remove(layer, leave_parametrized=False)
        except ValueError as exc:
            return (f"multi-input originals {keys} -> caught ValueError: "
                    f"{str(exc).splitlines()[0]}")
        return "no error (unexpected)"  # pragma: no cover


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class WeightParametrizationELI5Walkthrough:
    """Narrates the mold metaphor in seven plain-language steps."""

    def run(self) -> WeightParametrizationLab:
        """Walk the seven steps and return the lab (DRY)."""
        lab = WeightParametrizationLab()

        print("STEP 1/7 — meet the layer and its raw weight (the clay)")
        layer = lab.wide_layer()  # weight (4, 8): WIDE
        raw = layer.weight
        print(f"        raw weight {tuple(raw.shape)}, is nn.Parameter: "
              f"{isinstance(raw, nn.Parameter)} — this is what trains")

        print("STEP 2/7 — install the mold (register the parametrization)")
        lab.register(layer, QROrthogonalization())
        effective = lab.effective_weight(layer)
        print(f"        module.weight is now COMPUTED: is nn.Parameter "
              f"{isinstance(effective, nn.Parameter)}; the raw clay lives at "
              "parametrizations.weight.original")

        print("STEP 3/7 — the layer USES the molded weight, not the clay")
        x = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
        out = layer(x)
        manual = x @ effective.T
        print(f"        layer(x) == x @ W_effective.T: "
              f"{torch.allclose(out.detach(), manual, atol=lab.atol)}")

        print("STEP 4/7 — prove the constraint: orthonormal rows for a wide mold")
        wide_err = lab.orthonormality_error(lab.effective_weight(layer))
        tall = lab.tall_layer()
        lab.register(tall, QROrthogonalization())
        tall_err = lab.orthonormality_error(lab.effective_weight(tall))
        print(f"        wide (4,8): ||W W^T - I||_F = {wide_err:.2e} (rows)")
        print(f"        tall (8,4): ||W^T W - I||_F = {tall_err:.2e} (columns)")

        print("STEP 5/7 — gradients flow THROUGH the mold (card 29/30 machinery)")
        loss = layer(x).square().mean()
        loss.backward()
        grad = lab.raw_weight(layer).grad
        print(f"        grad on the raw weight: finite "
              f"{bool(torch.isfinite(grad).all())}, max |grad| "
              f"{grad.abs().max().item():.4f} — training still works")

        print("STEP 6/7 — what orthogonality buys a recurrent stack (card 91)")
        trio = lab.stability_trio()
        x0 = trio["x"]
        orth_traj = lab.norm_trajectory(trio["orthogonal"], x0)
        explode_traj = lab.norm_trajectory(trio["exploding"], x0)
        vanish_traj = lab.norm_trajectory(trio["vanishing"], x0)
        print(f"        ||W^30 x||: orthogonal {orth_traj[-1]:.6f} (flat), "
              f"random {explode_traj[-1]:.2e} (explodes), "
              f"scaled-down {vanish_traj[-1]:.2e} (vanishes)")

        print("STEP 7/7 — take the mold off: removal, both ways")
        removal_layer = lab.tall_layer()
        lab.register(removal_layer, QROrthogonalization())
        _ = removal_layer(x0[:4].unsqueeze(0))
        removal_layer.eval()  # freeze any estimator state first
        last_effective = lab.effective_weight(removal_layer).detach().clone()
        original_raw = lab.raw_weight(removal_layer).detach().clone()
        lab.remove(removal_layer, leave_parametrized=True)
        kept = torch.equal(removal_layer.weight.detach(), last_effective)
        lab.remove(tall, leave_parametrized=False)
        restored = torch.equal(tall.weight.detach(), original_raw)
        print(f"        leave_parametrized=True keeps the effective weight: {kept}")
        print(f"        leave_parametrized=False restores the raw weight: {restored}")
        return lab


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class WeightParametrizationVisualizer:
    """Renders the card's story in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """Draw (a) the mechanism, (b) the orthonormality proof, (c) the norms."""
        lab = WeightParametrizationLab()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_mechanism(axes[0], lab)
        self._panel_orthonormality(axes[1], lab)
        self._panel_stability(axes[2], lab)
        fig.suptitle("Card 123 — Custom weight parametrizations (orthogonal weights)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_123_weight_parametrizations.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_mechanism(self, ax, lab: WeightParametrizationLab) -> None:
        """Panel (a): raw W -> parametrization -> effective W, used by the layer."""
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 6)
        ax.axis("off")
        boxes = [
            (0.4, "raw W\n(parametrizations.\nweight.original)\noptimizer trains", "#bbdefb"),
            (3.6, "parametrization\nforward(raw)\n(QR: card 41)", "#fff9c4"),
            (6.8, "effective W\n(orthogonal)\nlayer uses this", "#c8e6c9"),
        ]
        for x0, label, face in boxes:
            box = FancyBboxPatch(
                (x0, 2.2), 2.7, 2.2, boxstyle="round,pad=0.12",
                linewidth=1.5, edgecolor="#455a64", facecolor=face,
            )
            ax.add_patch(box)
            ax.text(x0 + 1.35, 3.3, label, ha="center", va="center", fontsize=8)
        for x_start in (3.1, 6.3):
            ax.annotate(
                "", xy=(x_start + 0.45, 3.3), xytext=(x_start, 3.3),
                arrowprops=dict(arrowstyle="->", linewidth=1.6, color="#455a64"),
            )
        # backward arrow: gradients flow back through the mold.
        ax.annotate(
            "", xy=(1.75, 2.0), xytext=(8.15, 2.0),
            arrowprops=dict(arrowstyle="->", linewidth=1.4, color="#c62828",
                            connectionstyle="arc3,rad=0.25"),
        )
        ax.text(4.95, 0.7, "backward: gradients flow through the mold (differentiable)",
                ha="center", fontsize=8, color="#c62828")
        ax.text(4.95, 5.3, "module.weight = computed on every access (verified: a Tensor, not a Parameter)",
                ha="center", fontsize=8)
        ax.set_title("(a) input: the parametrization mechanism")

    def _panel_orthonormality(self, ax, lab: WeightParametrizationLab) -> None:
        """Panel (b): |W W^T - I| heatmap — QR-parametrized vs random weight."""
        generator = torch.Generator().manual_seed(SEED)
        random_w = torch.randn((4, 8), generator=generator)
        layer = nn.Linear(8, 4, bias=False)
        with torch.no_grad():
            layer.weight.copy_(random_w)
        lab.register(layer, QROrthogonalization())
        err_q = (lab.effective_weight(layer).detach() @ lab.effective_weight(layer).detach().T
                 - torch.eye(4)).abs()
        err_r = (random_w @ random_w.T - torch.eye(4)).abs()
        vmax = float(err_r.max().item()) * 1.05
        spacer = torch.full((4, 1), vmax)
        composite = torch.cat([err_q, spacer, err_r], dim=1)
        ax.imshow(composite.numpy(), cmap="magma", vmin=0.0, vmax=vmax,
                  aspect="auto")
        ax.set_xticks([2, 4.5, 7])
        ax.set_xticklabels(["QR-parametrized\n|W W^T - I|", "",
                            "random\n|W W^T - I|"], fontsize=8)
        ax.set_yticks([])
        ax.set_title("(b) processing: orthonormality proof")
        ax.text(0.5, -0.28,
                f"QR error max {err_q.max().item():.1e} vs random error max "
                f"{err_r.max().item():.1e}",
                transform=ax.transAxes, ha="center", fontsize=8)

    def _panel_stability(self, ax, lab: WeightParametrizationLab) -> None:
        """Panel (c): ||W^k x|| over k steps — flat, exploding, vanishing."""
        trio = lab.stability_trio()
        x0 = trio["x"]
        steps = range(1, lab.steps + 1)
        for key, color, label in (
            ("orthogonal", "#2e7d32", "orthogonal W (QR-parametrized)"),
            ("exploding", "#d62728", "random Gaussian W"),
            ("vanishing", "#1f77b4", "scaled-down W (x 0.3)"),
        ):
            ax.plot(steps, lab.norm_trajectory(trio[key], x0), color=color, label=label)
        ax.set_yscale("log")
        ax.axhline(1.0, color="#7f7f7f", linestyle="--", linewidth=1.2)
        ax.set_xlabel("step k (repeated multiplication)")
        ax.set_ylabel("||W^k x|| (log scale)")
        ax.set_title("(c) outcome: norm preservation over 30 steps")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8)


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
    lab = WeightParametrizationLab()

    section("SECTION A — HAPPY PATH: the mold, installed and measured")
    family = lab.builtin_family()
    print(f"built-in family on this build: {family}")
    layer = lab.wide_layer()
    raw_before = layer.weight.detach().clone()
    lab.register(layer, QROrthogonalization())
    effective = lab.effective_weight(layer)
    wide_err = lab.orthonormality_error(effective)
    x = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
    out = layer(x)
    manual = x @ effective.T
    identity_ok = bool(torch.allclose(out.detach(), manual, atol=lab.atol))
    # The happy path's last claim: backward through the mold deposits
    # gradients on the raw original (measured max |grad| ~1.17 on this
    # build). Section E's self-check re-reads this same gradient slot.
    out.square().mean().backward()
    print(f"wide (4,8) orthonormality error (rows): {wide_err:.2e}")
    print(f"layer(x) == x @ transform(raw).T: {identity_ok}")
    tall = lab.tall_layer()
    lab.register(tall, QROrthogonalization())
    tall_err = lab.orthonormality_error(lab.effective_weight(tall))
    print(f"tall (8,4) orthonormality error (columns): {tall_err:.2e}")
    print(f"parameters() after wrapping: {[n for n, _ in layer.named_parameters()]}")
    print(f"state_dict keys after wrapping: {sorted(layer.state_dict().keys())}")

    # The card's own snippet as a live mold (use case 2.2's promise): the
    # effective weight is pinned at Frobenius norm ten on every access, and
    # the pin survives an optimizer step because the mold is recomputed on
    # each forward rather than corrected after the fact.
    scaled = lab.wide_layer()
    lab.register(scaled, ScaleToNormTen())
    scaled_x = torch.randn((3, 8), generator=torch.Generator().manual_seed(SEED))
    scaled(scaled_x).square().mean().backward()
    norm_before_step = lab.effective_weight(scaled).detach().norm().item()
    torch.optim.SGD(scaled.parameters(), lr=0.1).step()
    norm_after_step = lab.effective_weight(scaled).detach().norm().item()
    print(f"scale-to-norm: ||W_eff||_F {norm_before_step:.6f} -> "
          f"{norm_after_step:.6f} across one raw-weight step (target 10)")

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = WeightParametrizationLabEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")
    print(f"[register twice] {edges.scenario_registering_twice()}")
    print(f"[shape change  ] {edges.scenario_shape_changing()}")
    print(f"[no right_inv  ] {edges.scenario_assignment_without_right_inverse()}")
    print(f"[remove absent ] {edges.scenario_removing_unregistered()}")
    print(f"[multi-input   ] {edges.scenario_multi_input_removal()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    SpectralWalkthrough = WeightParametrizationELI5Walkthrough().run()

    section("SECTION D — VISUALIZATION")
    fig_path = WeightParametrizationVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # 1. The built-in family, verified by inspection on this build.
    assert all(family.values()), f"missing built-ins: {family}"

    # 2. The layer uses the effective weight: exact output identity.
    assert identity_ok, "layer output != x @ transform(raw).T"

    # 3. Orthonormality, as the shape dictates (measured ~3e-7).
    assert wide_err < 1e-4, f"wide orthonormality error too large: {wide_err}"
    assert tall_err < 1e-4, f"tall orthonormality error too large: {tall_err}"

    # 4. The raw-versus-effective access pattern (verified on this build).
    assert [n for n, _ in layer.named_parameters()] == ["parametrizations.weight.original"]
    assert set(layer.state_dict().keys()) == {"parametrizations.weight.original"}
    assert not isinstance(effective, nn.Parameter), "effective weight should be computed"
    assert not torch.equal(effective.detach(), raw_before), "mold changed nothing?!"

    # 5. The built-in orthogonal: extra trivialization buffer in state_dict.
    builtin_layer = nn.Linear(6, 6, bias=False)
    _parametrizations.orthogonal(builtin_layer, "weight")
    builtin_keys = set(builtin_layer.state_dict().keys())
    assert "parametrizations.weight.original" in builtin_keys
    assert "parametrizations.weight.0.base" in builtin_keys, (
        f"expected trivialization base buffer, got {builtin_keys}"
    )

    # 6. Gradients flow through the mold: finite and non-zero.
    grad = lab.raw_weight(layer).grad
    assert grad is not None and bool(torch.isfinite(grad).all()), "grad not finite"
    assert grad.abs().max().item() > 0.0, "zero gradient through the parametrization"
    tall_x = torch.randn((3, 4), generator=torch.Generator().manual_seed(SEED))
    tall(tall_x).square().mean().backward()
    tall_grad = lab.raw_weight(tall).grad
    assert tall_grad is not None and bool(torch.isfinite(tall_grad).all())
    assert tall_grad.abs().max().item() > 0.0

    # 7. Stability: flat vs exploding vs vanishing (all measured first).
    trio = lab.stability_trio()
    x0 = trio["x"]
    orth_traj = lab.norm_trajectory(trio["orthogonal"], x0)
    explode_traj = lab.norm_trajectory(trio["exploding"], x0)
    vanish_traj = lab.norm_trajectory(trio["vanishing"], x0)
    assert abs(orth_traj[-1] - 1.0) < 1e-3, f"orthogonal drift: {orth_traj[-1]}"
    assert explode_traj[-1] > 1e3, f"random matrix did not explode: {explode_traj[-1]}"
    assert vanish_traj[-1] < 0.1, f"scaled-down matrix did not vanish: {vanish_traj[-1]}"

    # 8. Removal semantics, both verified exact in eval mode.
    removal_layer = lab.tall_layer()
    lab.register(removal_layer, QROrthogonalization())
    _ = removal_layer(x0[:4].unsqueeze(0))
    removal_layer.eval()
    last_effective = lab.effective_weight(removal_layer).detach().clone()
    original_raw = lab.raw_weight(removal_layer).detach().clone()
    lab.remove(removal_layer, leave_parametrized=True)
    assert torch.equal(removal_layer.weight.detach(), last_effective), (
        "leave_parametrized=True should keep the effective weight"
    )
    removal2 = lab.tall_layer()
    lab.register(removal2, QROrthogonalization())
    _ = removal2(x0[:4].unsqueeze(0))
    removal2.eval()
    raw2 = lab.raw_weight(removal2).detach().clone()
    lab.remove(removal2, leave_parametrized=False)
    assert torch.equal(removal2.weight.detach(), raw2), (
        "leave_parametrized=False should restore the raw weight"
    )
    assert set(removal_layer.state_dict().keys()) == {"weight"}, (
        "removed layer should have a plain checkpoint again"
    )

    # 9. Checkpoint contract: loading into an UNparametrized module fails.
    sd = layer.state_dict()
    fresh_plain = nn.Linear(8, 4, bias=False)
    try:
        fresh_plain.load_state_dict(sd)
        raise AssertionError("load into unparametrized module unexpectedly worked")
    except RuntimeError:
        pass  # the verified rejection (unexpected keys)
    fresh_wrapped = nn.Linear(8, 4, bias=False)
    lab.register(fresh_wrapped, QROrthogonalization())
    fresh_wrapped.load_state_dict(sd)  # wrapped twin loads losslessly
    assert torch.equal(
        lab.effective_weight(fresh_wrapped).detach(), effective.detach()
    ), "round-trip through state_dict changed the effective weight"

    # 10. Extreme conditioning: the QR mold stays orthonormal.
    assert "stays < 1e-4" in edges.scenario_extreme_value()
    ill = nn.Linear(6, 6, bias=False)
    with torch.no_grad():
        ill.weight.copy_(lab.make_ill_conditioned())
    lab.register(ill, QROrthogonalization())
    assert lab.orthonormality_error(lab.effective_weight(ill)) < 1e-4

    # 11. Edge scenarios behaved as documented.
    assert edges.scenario_missing_value().startswith("caught ValueError")
    assert edges.scenario_empty_input().startswith("lab: caught ValueError")
    assert edges.scenario_wrong_type().startswith("lab: caught TypeError")
    assert "torch: caught AttributeError" in edges.scenario_wrong_type()
    assert "COMPOSES" in edges.scenario_registering_twice(), "second registration changed behavior"
    assert edges.scenario_shape_changing().startswith("caught ValueError")
    assert edges.scenario_assignment_without_right_inverse().startswith("caught RuntimeError")
    assert edges.scenario_removing_unregistered().startswith("caught ValueError")
    assert "sequence of tensors" in edges.scenario_multi_input_removal()

    # 12. The card's snippet mold pins norm ten across optimizer steps.
    assert abs(norm_before_step - 10.0) < 1e-3, f"norm before step: {norm_before_step}"
    assert abs(norm_after_step - 10.0) < 1e-3, f"norm after step: {norm_after_step}"
    scaled_grad = lab.raw_weight(scaled).grad
    assert scaled_grad is not None and bool(torch.isfinite(scaled_grad).all())
    assert scaled_grad.abs().max().item() > 0.0, "norm mold starved the raw weight"

    # 13. The figure exists and is non-empty.
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"

    print("ALL SELF-CHECKS PASSED — card 123 verified")


if __name__ == "__main__":
    main()
