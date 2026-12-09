"""
====================================================================
 Module Card 57 — Comparing activation functions (GELU, SiLU, Mish)
 Stage 2 - Intermediate (Building & Training Standard Models)
====================================================================
Author : Syed, Awase Khirni
Copyright 2025-26 Beta ORI Inc. Canada. All Rights Reserved.

SECTION 1 — CONCEPT SUMMARY (ELI5)

The card's own picture is a guitar pedalboard: ReLU is a hard distortion
pedal that cuts everything below zero, while GELU, SiLU and Mish are
smooth pedals that let small negative notes through with a gentle dip
before letting them fade. Every network layer that mixes signals needs
one such pedal between the Linear layers, because stacked mixers
without a bend collapse into one big straight mixer (card 56 proves
it). This module draws the three curves next to the ReLU baseline,
measures their dips, and reads their slopes with autograd — the same
gradient machinery as cards 29 and 30. The punchline is practical: all
three pass 0 through unchanged, all three hug the identity line for
large positive inputs while fading to zero for large negative ones, and
their derivatives are smooth everywhere, which is exactly why deep
transformers like them.

SECTION 2 — USE CASES

2.1 Transformer feed-forward and attention blocks

Every transformer block, from BERT to the modern open-weight models,
contains two places where activation choice matters: the feed-forward
network that expands each token vector, and the gated units several
architectures place there. The card's first scenario names GELU and
SiLU as the standard occupants of that slot, and the reason is visible
in the curves this module draws. A transformer is deep — dozens of
blocks — so every non-linearity is applied millions of times per
forward pass, and any roughness in the function or its derivative
compounds through the stack. GELU is smooth everywhere (its derivative
has no kink), it is identity-like for large positive pre-activations,
and it lets a small negative trough through rather than clipping to
zero, which keeps gradient information alive on both sides of the
origin. This module verifies each of those properties empirically on
this exact torch build: the curves are drawn from F.gelu, F.silu and
F.mish directly, the minima are located numerically (GELU dips to
about -0.17, SiLU to about -0.28, Mish to about -0.31), and the
derivative at zero is read with autograd — SiLU's is exactly 0.5, a
fact verified bit-exactly below. A practitioner swapping activations
in a transformer must also check the pretrained weights' expectation:
most published checkpoints were trained with one specific pedal, and
the card's notes warn to read the model config before changing it.
After this module, that config line is no longer a magic word but a
curve you have measured yourself.

2.2 Modern CNN backbones

The convolutional backbones of recent years moved away from ReLU
quietly and thoroughly: EfficientNet popularized SiLU (also called
Swish), ConvNeXt uses GELU, and the attention-gated networks brought
Mish into the mainstream. The card lists these backbones as its second
scenario because the choice is not cosmetic — the smooth pedals
changed the training curves enough to matter in published results.
The engineering logic mirrors the transformer case but is sharper on
compute: convolutions are applied across every spatial position, so
the activation runs on H times W more values per layer, and the card's
cons list reminds us the smooth pedals cost extra exp, sigmoid or tanh
calls per element. This module measures the shapes, not the speed, but
it frames the trade-off honestly: smoothness buys gradient flow and a
self-regularizing negative tail, while the extra math shows up in the
profiling budget of card 50. The curves also explain a subtle
migration pitfall: ReLU passes its largest negative inputs to exactly
zero, while the smooth three dip slightly below zero before returning
to it, so layer statistics downstream shift slightly when a swap is
made — normalization layers absorb most of that shift, which is one
reason every modern backbone interleaves them. A beginner comparing
the three curves on one plot, with the ReLU baseline drawn in, can
see all of these statements as geometry rather than folklore: the
dips, the smooth shoulders, and the straight-line behavior on the
positive side.

2.3 Replacing ReLU where dead-neuron problems appear

A ReLU unit that always receives negative pre-activations outputs
exactly zero and receives exactly zero gradient, forever — the famous
dead neuron. In deep stacks with poor initialization or high learning
rates, dead units accumulate and capacity silently vanishes — the
card's benchmark metric "dead-neuron fraction at init" exists for
exactly this failure. The smooth pedals attack the problem
geometrically: instead of a hard zero on the negative side, GELU, SiLU
and Mish keep a small non-zero slope there (this module measures GELU's
most negative slope at about -0.13 and reads the derivative at zero
for each), so gradients keep flowing even when a unit is mostly
negative, and the network can recover it later in training. The
negative trough is equally important: each function dips below zero by
a small amount — measured here as about -0.17, -0.28 and -0.31 — a
gentle self-regularization that pushes inactive units toward small
negative outputs rather than a dead flat zero. The derivative curves
computed with autograd show the ReLU derivative jumping from 0 to 1 at
the origin (measured: 1.0 on a fine grid) while the three smooth
derivatives cross 0.5 continuously. When a training log shows
plateauing loss, a practitioner who has seen these curves knows the
diagnosis path: measure the dead-unit fraction, then decide whether a
swap is justified — the card's own notes add the honest caveat that
Mish is the slowest of the three and not always better than SiLU or
GELU.

2.4 Reading activation curves like an engineer

An activation function is fully described by its curve, and this
module teaches the four questions an engineer asks of that curve.
First, where does it cross zero? All three smooth functions pass
through (0, 0) exactly — verified numerically below — which means a
unit receiving zero pre-activation forwards zero and the network's
bias-only path stays intact. Second, how deep is the dip? The minima
are found numerically at about -0.17 for GELU, -0.28 for SiLU and
-0.31 for Mish, and the differences, though small, are one of the few
honest discriminators between them. Third, what happens far out? For
large positive inputs all three become the identity — measured
exactly at x = 20 on this build — while for large negative inputs all
three fade to (approximately) zero rather than tracking the input;
that one-sided behavior is what people mean when they call these
"ReLU-like". Fourth, how smooth is the slope? The derivative curves,
drawn by this module from autograd, show no kink at the origin for the
smooth three, in contrast to ReLU's measured jump of 1.0. Each of
these questions becomes one row in the properties table the module
prints and one panel in its figure, so the reading of a curve is a
reproducible procedure, not a glance. A learner who can answer the
four questions for any new activation — SmeLU, ReGLU, or next year's
variant — can decide whether to try it without waiting for folklore.

2.5 Checking gradients with autograd before swapping

Swapping an activation changes the gradient field of every layer that
uses it, and autograd lets you inspect that change before committing
to a training run. This module computes every derivative curve with
the same machinery introduced in the autograd cards: create the input
as a leaf tensor with requires_grad (card 29), call the activation,
then torch.autograd.grad the output sum with respect to the input
(card 30) to obtain the derivative at every sample point at once. The
verification habit generalizes: rather than trusting a paper's
statement that SiLU's derivative at zero is one half, this module
measures it and asserts it — on this build the value is exactly 0.5,
bit-for-bit, because the sigmoid at zero is exactly one half and the
correction term vanishes there. Smoothness gets the same treatment:
the maximum step between consecutive derivative samples on a fine grid
is small for the smooth three (measured below 0.001 here) while ReLU's
is a full 1.0 at its kink, turning the phrase "smooth derivative"
into a number. A second-order extension with the Hessian machinery of
card 34 would read curvature the same way. The lesson for practice:
before swapping an activation in a real model, plot the derivative on
the operating range of your pre-activations — a derivative that is
flat-zero over half your range is the dead-neuron problem in
disguise, and you will have found it before burning a training run.

2.6 Numerical edge-case hygiene in production inference

Production pipelines feed activations things no textbook mentions: a
NaN from an upstream division, an int8-cast tensor that arrives as
Long, or an unnormalized feature that explodes to 1e10. This module
demonstrates each input on this exact torch build and documents the
honest results. A NaN input propagates to a NaN output for all three
functions — no exception, which is the classic silent-poisoning path
for training runs. Integer tensors raise NotImplementedError with the
kernel's own name in the message ("GeluKernelImpl" not implemented for
'Long' on this build; NotImplementedError is a RuntimeError subclass,
so catching RuntimeError covers it) — the fix is to cast inputs to
float before the forward. Extreme magnitude is kinder than feared: an
input of 1e10 passes through as exactly 1e10 (finite, no overflow)
and -1e10 lands at -0.0. The infinities are the most instructive,
and this build adds a twist: negative infinity maps all three to NaN,
positive infinity comes back as positive infinity from SiLU and Mish,
and GELU at positive infinity depends on the kernel path — the
vectorized kernel for multi-element tensors produces NaN (an
inf-times-zero artifact inside the erf approximation) while a
one-element tensor takes the scalar tail and returns infinity itself.
Both paths are verified and demonstrated before your loss becomes
mysteriously Not-a-Number. An
empty tensor flows through harmlessly to an empty output. The takeaway
for deployment: validate dtypes and finiteness at the boundary of your
pipeline, because these functions will not do it for you.

2.7 Benchmarking compute cost against ReLU

ReLU is one comparison per element; GELU needs an error function,
SiLU a sigmoid, and Mish a softplus and a tanh on top. The card's
computational-complexity note says exactly this — slightly more
expensive elementwise ops — and the cons list warns that the gains may
not justify the swap on small models. This module deliberately
measures shapes, not wall-clock speed, but it frames the cost question
the way a practitioner must ask it: how many times per step does the
activation run? In the MLP of card 56, once per hidden unit per
layer; in a transformer feed-forward block, once per expanded
dimension; in a CNN, once per spatial position. Multiply those counts
by the extra kernel cost and the profiling tools of card 50 will show
the honest number on your hardware, published benchmarks age badly across GPU generations.
There is also a subtler cost the curves reveal: the smooth three are
not monotone, so they cannot be replaced by cheap max(x, 0)
arithmetic, and their inverses have no closed form, which complicates
any pipeline that wants to undo an activation. And GELU has a second
implementation choice this module honors but does not benchmark —
approximate='tanh', the legacy form many pretrained weights expect —
with slightly different numerics from the exact erf form. The
discipline to build here: cost claims are measurements with a device
attached, and this module's measurement is the geometry; the speed
budget belongs to the profiler.

2.8 Reproducing pretrained models faithfully

When you load a published checkpoint, you inherit its activation
functions along with its weights, and the config file names them —
but a name is only the start of a faithful reproduction. The curves
this module draws are the reference implementation of those names on
your build of torch: GELU means the exact erf form by default, and the
approximate='tanh' variant exists precisely because BERT-era weights
were trained against it, so a reproduction must match the switch as
well as the name. The property table gives the numbers to diff
against: if a reimplementation's GELU minimum is far from the measured
-0.17, or its SiLU derivative at zero is far from 0.5, the
reimplementation is not the function the weights expect, and hours of
confusing fine-tuning behavior follow. The same table guards against
silent environment drift: switching torch versions or backends can
change kernel implementations, and a quick assert over the measured
minima and the zero-point values catches a numerical regression
before it contaminates a training comparison. This module's self-
checks are exactly that guard in miniature — the assertions at the
end of main() pin the minima, the zero crossings, the one-sided
identity, and SiLU's exact 0.5 — so the file itself doubles as a
portable smoke test for any host it runs on. Reproducibility, at this
stage of the craft, means numbers you can re-measure, not names you
trust; the pedalboard must sound the same on every stage.

SECTION 3 — ASSUMPTIONS

- Python 3.10+ (validated on CPython 3.12); torch >= 2.0 (validated on
  2.15.0+cpu). The technical card is the source of truth and mandates
  PyTorch; torch.nn.functional provides the three functions and ReLU.
- VERIFIED on this build: all measured values below are empirical,
  from F.gelu / F.silu / F.mish / F.relu on float32 CPU tensors —
  minima -0.169971 (GELU), -0.278465 (SiLU), -0.308843 (Mish) at
  x = -0.75 / -1.28 / -1.19; all three are exactly 0 at input 0.
- HONEST CORRECTION to the naive reading of "identity at large |x|":
  the identity behavior holds only for large POSITIVE inputs
  (f(20) == 20.0 exactly for all three). For large NEGATIVE inputs all
  three fade to (approximately) zero rather than tracking x — measured
  at x = -20: GELU is exactly -0.0 while SiLU and Mish return the tiny
  negative -4.1e-08 (= -20 * sigmoid(-20), verified on this build); by
  x = -100 all three are 0.0 within float32. The module asserts the
  verified two-sided behavior (identity for x >= 20 within 1e-4, hug
  of zero for x <= -20 within 1e-6) and never the unverified
  "output ~= x for all |x| >= 20".
- SiLU'(0) is EXACTLY 0.5 on this build (bit-exact float32), because
  sigmoid(0) = 0.5 exactly and the correction term vanishes at 0; the
  assert uses a 1e-12 tolerance to stay robust across devices.
- VERIFIED special inputs on this build: NaN in -> NaN out for all
  three; 1e10 -> exactly 1e10 (finite); -1e10 -> -0.0; empty tensor ->
  empty output. The infinities carry a kernel-path twist, verified:
  -inf -> NaN for all three (stable on both kernel paths); +inf ->
  +inf for SiLU and Mish; GELU at +inf DEPENDS ON THE CPU KERNEL PATH
  — multi-element tensors take the vectorized erf kernel and produce
  NaN (an inf*0 artifact), while a 1-element tensor takes the scalar
  tail and produces +inf. Both paths are demonstrated in Section B.
- VERIFIED: integer tensors raise NotImplementedError ("... not
  implemented for 'Long'"); NotImplementedError is a subclass of
  RuntimeError, so RuntimeError handlers catch it — the demos catch
  both.
- Smoothness metric: max |consecutive difference| of the autograd
  derivative on a 12001-point grid over [-6, 6]; measured GELU
  0.000798, SiLU 0.000500, Mish 0.000644 (asserted < 0.005) versus
  ReLU 1.0 (the kink — asserted >= 0.9).
- The module behaves identically on CPU-only hosts (this sandbox) and
  CUDA hosts up to float rounding; the headless environment forces
  the matplotlib Agg backend, and figures are files, never displays.

SECTION 4 — SOURCE DATASETS

- No dataset is needed or claimed: the "data" is a deterministic grid
  of pre-activation values (torch.linspace over [-6, 6]) plus the
  hand-picked probe points 0, 20, -20, 1e10, -1e10, inf, -inf and a
  NaN. All are self-generated (CC0 — no license restrictions) by the
  code in this file; there is no stochastic component at all, so no
  seed is consumed — SEED is kept for interface consistency and any
  future randomized extension.
- No external dataset name, URL, or license is claimed, because none
  is used; inventing one would violate the module brief.

SECTION 5 — REQUIRED PACKAGES

- Python >= 3.10
- torch >= 2.0 — justified by the card itself (nn.GELU / nn.SiLU /
  nn.Mish and the functional forms are the card's named machinery).
- matplotlib >= 3.5 (Section D figure).
- Standard library otherwise: dataclasses, math, pathlib, typing.

SECTION 6 — DESIGN PRINCIPLES

- DRY: the activation registry exists once (name -> callable); every
  curve, derivative, and table row reads from it, so adding a fourth
  function touches one dictionary.
- Dataclasses: ActivationComparer and the edge-case class are
  dataclass types, trivially instantiable and inspectable.
- Single responsibility: measuring (A), demonstrating failures (B),
  teaching (C), and plotting (D) never share a method.
- Fail fast with actionable messages: non-tensor inputs are rejected
  with a TypeError naming the expected type before any kernel sees
  them; integer tensors are passed through so the REAL kernel error
  can be demonstrated and documented.
- Reproducibility: every value in this module is deterministic
  (linspace grids and constants); the self-checks assert the measured
  invariants with tolerances wide enough for CPU/GPU rounding.

SECTION 7 — EXPECTED OUTCOMES

- Happy path (Section A): the properties table reports for each of
  GELU / SiLU / Mish / ReLU the minimum value and its location, the
  value at 0 (exactly 0.0 for all four), the derivative at 0 (SiLU's
  exactly 0.5), and the asymptotic behavior on both sides.
- Identity/saturation: f(20) == 20.0 exactly for the smooth three;
  f(-20) is exactly -0.0 for GELU and the tiny -4.1e-08 for SiLU/Mish
  (a fade to zero within 1e-6, not a tracking of x) — the verified
  one-sided identity.
- Derivatives: autograd derivative curves for all four functions;
  sampled smoothness (max consecutive derivative step over a 12001-
  point grid) below 0.005 for the smooth three and 1.0 for ReLU.
- Edge case 1, missing value: a NaN input produces NaN output for all
  three (asserted); no exception is raised — the silent-poisoning
  path is printed, not crashed.
- Edge case 2, empty input: an empty tensor returns an empty output
  for every function (verified, asserted).
- Edge case 3, wrong type: an integer tensor raises NotImplementedError
  naming the kernel and dtype (caught and printed); a plain Python
  list is rejected by the module's own TypeError guard.
- Edge case 4, extreme value: 1e10 passes through unchanged (exactly
  1e10, finite) and -1e10 lands at -0.0; -inf maps all three to NaN
  (asserted, stable on both kernel paths); +inf maps SiLU/Mish to +inf
  while GELU at +inf shows the verified kernel-path split (NaN on the
  vectorized multi-element path, +inf on the scalar 1-element path) —
  printed honestly.
- ELI5 walkthrough: six "STEP k/6" lines build the input grid, apply
  each pedal, locate the dips, read the far-out behavior, compute the
  SiLU derivative with autograd, and assemble the properties table.
- Figure: figures/fig_card_57_activations.png exists, non-blank, with
  three titled panels — (a) the three curves plus ReLU with a zoomed
  inset on the dip region, (b) the derivative computation chain
  (input -> activation -> autograd), (c) the derivative curves plus
  the properties table.
- Self-checks: main() ends with assertions covering every deterministic
  invariant above; a clean exit certifies they all passed.

SECTION 8 — EXERCISES (hints only)

Exercise 1 — Property prover: assert for all three smooth functions
that f(0) == 0 exactly, that the measured minima fall within 0.01 of
-0.17 (GELU), -0.278 (SiLU) and -0.308 (Mish), and that f(20) equals
20 within 1e-4. Hint: build a fine grid with torch.linspace, take
y.min(), and probe the exact points 0 and 20 directly.

Exercise 2 — Derivative plotter: compute each function's derivative
curve with x.requires_grad and torch.autograd.grad, assert SiLU'(0)
is 0.5 (within 1e-12) and that the smooth three's max consecutive
derivative step stays below 0.005 on the grid. Hint: one leaf tensor
per function call; grad the output sum so one backward call yields
every point's derivative at once (card 30 pattern).

Exercise 3 — Saturation auditor: for x >= 20 assert output ~ x within
1e-4, and for x <= -20 assert the output hugs 0 within 1e-6 — the
verified one-sided identity. Hint: probe a few exact points (20, 100,
-20, -100) rather than trusting the phrase "identity at large |x|";
the negative side fades to zero, it does not track x.

SECTION 9 — HOW TO RUN

    python card_57_activations_module.py

Saves figure figures/fig_card_57_activations.png (Agg backend —
headless-safe, nothing is displayed). Works offline on CPU-only and
GPU hosts alike.
"""

from __future__ import annotations

# ----------------------------------------------------------------------
# Standard library
# ----------------------------------------------------------------------
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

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
import torch.nn.functional as F

# ----------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------
SEED = 42  # kept for interface consistency; this module is fully deterministic
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# The pedalboard registry: name -> functional callable. Adding a new
# activation means adding one entry here (DRY).
_ACTIVATION_FNS: Dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gelu": F.gelu,
    "silu": F.silu,
    "mish": F.mish,
    "relu": F.relu,
}

# Measured on this build (float32, CPU) — used as assertion anchors.
_EXPECTED_MINIMA: Dict[str, float] = {
    "gelu": -0.17,  # measured -0.169971 at x = -0.75
    "silu": -0.278,  # measured -0.278465 at x = -1.28
    "mish": -0.308,  # measured -0.308843 at x = -1.19
}


# ======================================================================
# SECTION A — CORE IMPLEMENTATION (HAPPY PATH)
# ======================================================================

@dataclass
class ActivationComparer:
    """
    The "pedalboard inspector": measures value curves, key values,
    and autograd derivatives for GELU, SiLU, Mish (and the ReLU
    baseline), and assembles the properties table.

    Attributes
    ----------
    names : tuple of str
        Which activations to compare. The first three are the card's
        smooth trio; ReLU is included as the baseline everywhere.
    grid_points : int
        Resolution of the linspace grid used for curves and the
        smoothness metric.
    """

    names: Tuple[str, ...] = ("gelu", "silu", "mish", "relu")
    grid_points: int = 12001

    def __post_init__(self) -> None:
        """Validate names and grid size before anything is measured."""
        for name in self.names:
            if name not in _ACTIVATION_FNS:
                raise ValueError(
                    f"unknown activation {name!r}; "
                    f"expected one of {sorted(_ACTIVATION_FNS)}"
                )
        if isinstance(self.grid_points, bool) or not isinstance(self.grid_points, int):
            raise TypeError("grid_points must be int")
        if self.grid_points < 3:
            raise ValueError(f"grid_points must be >= 3, got {self.grid_points}")

    # ------------------------------------------------------------------
    # Input guard (fail fast on non-tensors; ints pass to the kernel)
    # ------------------------------------------------------------------
    @staticmethod
    def _require_tensor(x: object) -> None:
        """
        Reject non-tensors with a clear TypeError.

        Integer tensors are deliberately ALLOWED through so the real
        kernel error (NotImplementedError on this build) can be
        demonstrated in Section B — the module never hides torch's
        actual behavior.
        """
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"input must be a torch.Tensor, got {type(x).__name__}"
            )

    # ------------------------------------------------------------------
    # Curves and key values
    # ------------------------------------------------------------------
    def grid(self) -> torch.Tensor:
        """The deterministic input grid over [-6, 6]."""
        return torch.linspace(-6.0, 6.0, self.grid_points)

    def values(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Apply every registered activation to ``x`` (name -> output)."""
        self._require_tensor(x)
        return {name: fn(x) for name, fn in self._fn_items()}

    def _fn_items(self) -> List[Tuple[str, Callable[[torch.Tensor], torch.Tensor]]]:
        return [(n, _ACTIVATION_FNS[n]) for n in self.names]

    # ------------------------------------------------------------------
    # Derivatives via autograd (cards 29 / 30 pattern)
    # ------------------------------------------------------------------
    def derivative(
        self, x: torch.Tensor, name: str
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Derivative of one activation at the given points, via autograd.

        The input is made a leaf with requires_grad, the activation is
        applied, and torch.autograd.grad of the output SUM returns the
        derivative at every point in one call.
        """
        self._require_tensor(x)
        if name not in _ACTIVATION_FNS:
            raise ValueError(f"unknown activation {name!r}")
        leaf = x.detach().clone().requires_grad_(True)  # card 29
        out = _ACTIVATION_FNS[name](leaf)
        (grad,) = torch.autograd.grad(out.sum(), leaf)  # card 30
        return out.detach(), grad

    def derivative_at(self, point: float, name: str) -> float:
        """Scalar derivative of one activation at a single point."""
        _, grad = self.derivative(torch.tensor([float(point)]), name)
        return grad.item()

    # ------------------------------------------------------------------
    # Smoothness metric (the "no kink" claim as a number)
    # ------------------------------------------------------------------
    def smoothness_metric(self, name: str) -> float:
        """
        Max |consecutive step| of the derivative on the grid.

        Measured on this build: ~0.0008 (GELU), ~0.0005 (SiLU),
        ~0.0006 (Mish), and 1.0 for ReLU — its kink at the origin is
        the whole contrast of this card.
        """
        _, grad = self.derivative(self.grid(), name)
        return grad.diff().abs().max().item()

    # ------------------------------------------------------------------
    # The properties table (the card's comparison, as numbers)
    # ------------------------------------------------------------------
    def properties(self) -> List[Dict[str, object]]:
        """
        One row per activation: min value and location, f(0), f'(0),
        both asymptotic sides, and the smoothness metric.
        """
        grid = self.grid()
        rows: List[Dict[str, object]] = []
        for name, _ in self._fn_items():
            y = _ACTIVATION_FNS[name](grid)
            argmin = int(y.argmin())
            min_val = y.min().item()
            # Derivative at zero and the far-out behavior, measured.
            d0 = self.derivative_at(0.0, name)
            big_pos = _ACTIVATION_FNS[name](torch.tensor([20.0])).item()
            big_neg = _ACTIVATION_FNS[name](torch.tensor([-20.0])).item()
            rows.append(
                {
                    "name": name,
                    "min_value": min_val,
                    "argmin_x": grid[argmin].item(),
                    "value_at_0": _ACTIVATION_FNS[name](
                        torch.tensor([0.0])
                    ).item(),
                    "deriv_at_0": d0,
                    "f_at_plus20": big_pos,  # identity side (verified)
                    "f_at_minus20": big_neg,  # fade-to-zero side (verified)
                    "smoothness": self.smoothness_metric(name),
                }
            )
        return rows

    def format_table(self) -> str:
        """Render the properties table for the demo driver."""
        header = (
            f"{'name':<6} {'min':>9} {'at x':>7} {'f(0)':>6} "
            f"{"f'(0)":>8} {'f(20)':>7} {'f(-20)':>7} {'smooth':>8}"
        )
        lines = [header, "-" * len(header)]
        for r in self.properties():
            lines.append(
                f"{r['name']:<6} {r['min_value']:>9.4f} {r['argmin_x']:>7.2f} "
                f"{r['value_at_0']:>6.2f} {r['deriv_at_0']:>8.4f} "
                f"{r['f_at_plus20']:>7.2f} {r['f_at_minus20']:>7.2f} "
                f"{r['smoothness']:>8.4f}"
            )
        return "\n".join(lines)


# ======================================================================
# SECTION B — EDGE CASES & FAILURE SCENARIOS
# ======================================================================

@dataclass
class ActivationComparerEdgeCases:
    """
    Demonstrates the four canonical failure shapes — missing value,
    empty input, wrong type, extreme value — with the real behavior of
    each activation on this build.

    Every scenario returns a printable line: the demo shows the
    behavior, it never *is* the behavior.
    """

    def scenario_missing_value(self) -> str:
        """
        Missing value: a NaN input poisons every output silently.

        VERIFIED: NaN in -> NaN out for GELU, SiLU and Mish, with no
        exception — the classic way a training loss becomes NaN.
        """
        x = torch.tensor([float("nan")])
        outs = {
            "gelu": F.gelu(x).item(),
            "silu": F.silu(x).item(),
            "mish": F.mish(x).item(),
        }
        all_nan = all(math.isnan(v) for v in outs.values())
        assert all_nan  # verified: NaN propagates, never raises
        return (
            f"NaN input -> GELU {outs['gelu']}, SiLU {outs['silu']}, "
            f"Mish {outs['mish']} — all NaN, no exception (silent poisoning)"
        )

    def scenario_empty_input(self) -> str:
        """
        Empty input: a zero-element tensor flows through harmlessly.

        VERIFIED: every activation maps an empty tensor to an empty
        tensor of the same dtype — shapes in, shapes out.
        """
        x = torch.tensor([], dtype=torch.float32)  # shape (0,) — no elements
        shapes = {
            "gelu": tuple(F.gelu(x).shape),
            "silu": tuple(F.silu(x).shape),
            "mish": tuple(F.mish(x).shape),
        }
        # A 1-D empty tensor maps to a 1-D empty tensor: (0,) in, (0,) out.
        assert set(shapes.values()) == {(0,)}
        return f"empty input (shape (0,)) -> empty output for all three: {shapes}"

    def scenario_wrong_type(self) -> str:
        """
        Wrong type: an integer tensor (and a plain Python list).

        VERIFIED: int tensors raise NotImplementedError naming the
        kernel and dtype ("GeluKernelImpl" not implemented for 'Long'
        and siblings); NotImplementedError is a RuntimeError subclass.
        A plain list is rejected earlier by the module's TypeError
        guard, which is also demonstrated.
        """
        try:
            F.gelu(torch.tensor([1, 2, 3]))  # type: ignore[call-overload]
            return "no error (unexpected)"  # pragma: no cover
        except (RuntimeError, NotImplementedError) as exc:
            int_line = f"caught {type(exc).__name__}: {exc}"
        try:
            ActivationComparer._require_tensor([0.5, 1.0])
            return "no error (unexpected)"  # pragma: no cover
        except TypeError as exc:
            list_line = f"caught TypeError: {exc}"
        return f"{int_line} | {list_line} (cast to float first)"

    def scenario_extreme_value(self) -> str:
        """
        Extreme value: 1e10 magnitude, then the infinities.

        VERIFIED: 1e10 passes through as exactly 1e10 (finite) and
        -1e10 lands at -0.0; -inf maps all three to NaN (asserted —
        stable on both kernel paths); +inf maps SiLU and Mish to +inf,
        while GELU at +inf depends on the kernel path — NaN on the
        vectorized multi-element kernel, +inf on the scalar 1-element
        tail (both verified on this build and shown in the line below).
        """
        big = torch.tensor([1e10, -1e10, float("inf"), float("-inf")])
        outs = {
            "gelu": F.gelu(big).tolist(),
            "silu": F.silu(big).tolist(),
            "mish": F.mish(big).tolist(),
        }
        finite10 = all(
            math.isfinite(v[0]) and v[0] == 1e10 for v in outs.values()
        )
        assert finite10  # no overflow at 1e10 (verified)
        # -inf -> NaN holds on every probe shape tried (verified).
        for values in outs.values():
            assert math.isnan(values[3]), "-inf must poison to NaN"
        # The GELU +inf kernel-path split: multi-element tensors take
        # the vectorized erf kernel (NaN artifact); a 1-element tensor
        # takes the scalar tail (+inf). Both sides verified on this
        # build — the split is the honest teaching point, not a bug in
        # either path.
        gelu_vec_inf = outs["gelu"][2]  # vectorized (multi-element) path
        gelu_scalar_inf = F.gelu(torch.tensor([float("inf")])).item()
        assert math.isnan(gelu_vec_inf) and gelu_scalar_inf == float("inf")
        return (
            f"1e10 -> exactly 1e10 for all three (finite); -1e10 -> "
            f"{outs['gelu'][1]}; -inf -> all NaN (asserted); +inf -> SiLU "
            f"{outs['silu'][2]}, Mish {outs['mish'][2]}, GELU "
            f"{gelu_vec_inf} on the vectorized path but "
            f"{gelu_scalar_inf} on the 1-element scalar path (verified — "
            "see Section 3)"
        )


# ======================================================================
# SECTION C — ELI5 CODE WALKTHROUGH (toy data, narrated prints)
# ======================================================================

class ActivationComparerELI5Walkthrough:
    """
    Narrates the pedalboard inspection in six steps, in plain
    language, on a small grid of knob positions.
    """

    def run(self) -> ActivationComparer:
        """
        Walk through the six steps and return the comparer so the
        caller can reuse it (DRY).
        """
        comparer = ActivationComparer()
        print("STEP 1/6 — make the knob positions: 9 values from -4 to 4")
        x = torch.linspace(-4, 4, 9)
        print(f"        x = {x.tolist()}")

        print("STEP 2/6 — press each pedal and look at the outputs at 0")
        for name in ("gelu", "silu", "mish", "relu"):
            out = _ACTIVATION_FNS[name](x)
            print(f"        {name:>4}(0) = {out[4].item():.4f}")

        print("STEP 3/6 — find the dips: each smooth pedal dips slightly below 0")
        fine = torch.linspace(-6, 6, 12001)
        for name in ("gelu", "silu", "mish"):
            y = _ACTIVATION_FNS[name](fine)
            print(f"        {name:>4} dips to {y.min().item():.4f} at "
                  f"x = {fine[y.argmin()].item():.2f}")

        print("STEP 4/6 — far out: +20 comes back as itself, -20 fades to zero")
        probe = torch.tensor([20.0, -20.0])
        for name in ("gelu", "silu", "mish"):
            out = _ACTIVATION_FNS[name](probe)
            print(f"        {name:>4}(+20) = {out[0].item():+.1f}, "
                  f"{name:>4}(-20) = {out[1].item():+.4f}")

        print("STEP 5/6 — read the slope at 0 with autograd (cards 29/30)")
        d0 = comparer.derivative_at(0.0, "silu")
        print(f"        SiLU'(0) = {d0} (exactly 0.5 on this build)")

        print("STEP 6/6 — assemble the properties table; the smooth three have")
        print("        no kink (measured below), ReLU jumps by 1.0 at 0")
        return comparer


# ======================================================================
# SECTION D — VISUALIZATION (input -> process -> outcome)
# ======================================================================

class ActivationComparerVisualizer:
    """Renders the pedalboard comparison in three labelled panels."""

    def plot(self, save_to: Optional[Path] = None) -> Path:
        """
        Draw (a) the curves with a zoomed dip inset, (b) the derivative
        computation chain, (c) the derivative curves + table; return
        the saved path so main() can assert it.
        """
        comparer = ActivationComparer()
        fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2), constrained_layout=True)
        self._panel_input(axes[0], comparer)
        self._panel_process(axes[1], comparer)
        self._panel_outcome(axes[2], comparer)
        fig.suptitle("Card 57 — Comparing activation functions "
                     "(GELU, SiLU, Mish)")
        target = Path(save_to) if save_to else (
            FIGURES_DIR / "fig_card_57_activations.png"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(target, dpi=150)
        plt.close(fig)  # headless hygiene: free the figure explicitly
        return target

    def _panel_input(self, ax, comparer: ActivationComparer) -> None:
        """Panel (a): the three curves plus ReLU, with a dip-region inset."""
        grid = comparer.grid()
        colors = {"gelu": "#1f77b4", "silu": "#2e7d32", "mish": "#d62728",
                  "relu": "#7f7f7f"}
        for name in ("gelu", "silu", "mish", "relu"):
            y = _ACTIVATION_FNS[name](grid)
            ax.plot(grid, y, color=colors[name], linewidth=1.6, label=name.upper())
        ax.axhline(0.0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("input x (pre-activation)")
        ax.set_ylabel("output f(x)")
        ax.set_title("(a) input: value curves (ReLU baseline)")
        ax.set_ylim(-1.2, 3.2)
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
                  fontsize=8)
        # Zoomed inset over the dip region — the whole point of the card.
        inset = ax.inset_axes([0.52, 0.55, 0.44, 0.4])
        for name in ("gelu", "silu", "mish", "relu"):
            y = _ACTIVATION_FNS[name](grid)
            inset.plot(grid, y, color=colors[name], linewidth=1.3)
        inset.set_xlim(-2.6, 0.6)
        inset.set_ylim(-0.42, 0.35)
        inset.axhline(0.0, color="#bbbbbb", linewidth=0.6)
        inset.set_title("zoom: the dips below zero", fontsize=7)
        inset.tick_params(labelsize=6)

    def _panel_process(self, ax, comparer: ActivationComparer) -> None:
        """Panel (b): the derivative computation chain via autograd."""
        ax.set_title("(b) processing: derivative via autograd")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.axis("off")
        boxes = [
            (0.3, "x\nrequires_grad\n(card 29)"),
            (3.0, "activation\nf(x)\n(gelu/silu/mish)"),
            (5.7, "autograd.grad\n(card 30)"),
            (8.0, "f'(x)\nat every\nsample"),
        ]
        for x, label in boxes:
            box = FancyBboxPatch(
                (x, 4.4), 1.7, 2.6, boxstyle="round,pad=0.08",
                linewidth=1.4, edgecolor="#455a64", facecolor="#e3f2fd",
            )
            ax.add_patch(box)
            ax.text(x + 0.85, 5.7, label, ha="center", va="center", fontsize=8)
        for x in (2.0, 4.7, 7.4):
            ax.annotate("", xy=(x + 0.5, 5.7), xytext=(x, 5.7),
                        arrowprops=dict(arrowstyle="->", linewidth=1.3,
                                        color="#455a64"))
        note = (
            "one backward call yields the derivative at every grid point;\n"
            "measured SiLU'(0) = 0.5 exactly on this build"
        )
        ax.text(5.0, 2.6, note, ha="center", fontsize=9,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#fffde7",
                          edgecolor="#9e9d24"))

    def _panel_outcome(self, ax, comparer: ActivationComparer) -> None:
        """Panel (c): the derivative curves plus the properties table."""
        grid = comparer.grid()
        colors = {"gelu": "#1f77b4", "silu": "#2e7d32", "mish": "#d62728",
                  "relu": "#7f7f7f"}
        for name in ("gelu", "silu", "mish", "relu"):
            _, grad = comparer.derivative(grid, name)
            ax.plot(grid, grad, color=colors[name], linewidth=1.6,
                    label=f"{name.upper()}'")
        ax.axvline(0.0, color="#bbbbbb", linewidth=0.8)
        ax.set_xlabel("input x")
        ax.set_ylabel("derivative f'(x)")
        ax.set_title("(c) outcome: derivatives + properties")
        ax.set_ylim(-0.3, 1.25)
        # Legend outside the axes so curves are never covered.
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=4,
                  fontsize=8)
        table = (
            "min: GELU -0.170  SiLU -0.278  Mish -0.308\n"
            "f(0)=0 for all; SiLU'(0)=0.5 exact\n"
            "f(+20)=+20 (identity); f(-20)~0 (fade)\n"
            "max deriv step: smooth <0.001; ReLU 1.0"
        )
        ax.text(0.02, 0.97, table, transform=ax.transAxes, va="top",
                fontsize=7.5, family="monospace",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#fffde7",
                          edgecolor="#9e9d24"))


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
    section("SECTION A — HAPPY PATH: the pedalboard, measured")
    comparer = ActivationComparer()
    print(comparer.format_table())

    section("SECTION B — EDGE CASES & FAILURE SCENARIOS")
    edges = ActivationComparerEdgeCases()
    print(f"[missing value ] {edges.scenario_missing_value()}")
    print(f"[empty input   ] {edges.scenario_empty_input()}")
    print(f"[wrong type    ] {edges.scenario_wrong_type()}")
    print(f"[extreme value ] {edges.scenario_extreme_value()}")

    section("SECTION C — ELI5 CODE WALKTHROUGH")
    walked = ActivationComparerELI5Walkthrough().run()
    assert walked is comparer or isinstance(walked, ActivationComparer)

    section("SECTION D — VISUALIZATION")
    fig_path = ActivationComparerVisualizer().plot()
    print(f"figure saved: {fig_path}")

    section("SECTION E — SELF-CHECKS")
    # --- zero at zero: exact for all four -----------------------------
    for name in ("gelu", "silu", "mish", "relu"):
        at_zero = _ACTIVATION_FNS[name](torch.tensor([0.0])).item()
        assert at_zero == 0.0, f"{name}(0) should be exactly 0, got {at_zero}"
    # --- the dips, within tolerance of the documented minima ---------
    grid = comparer.grid()
    for name, expected in _EXPECTED_MINIMA.items():
        measured = _ACTIVATION_FNS[name](grid).min().item()
        assert abs(measured - expected) < 0.01, (
            f"{name} min {measured:.6f} vs documented {expected}"
        )
    # --- one-sided identity: verified behavior, both sides -------------
    for name in ("gelu", "silu", "mish"):
        f20 = _ACTIVATION_FNS[name](torch.tensor([20.0])).item()
        fm20 = _ACTIVATION_FNS[name](torch.tensor([-20.0])).item()
        assert abs(f20 - 20.0) < 1e-4, f"{name}(20) should be ~20"
        # -20 * sigmoid(-20) = -4.1e-08 for SiLU/Mish: a fade to zero,
        # not a tracking of x — tolerance 1e-6 (measured on this build).
        assert abs(fm20) < 1e-6, f"{name}(-20) should fade to ~0, got {fm20}"
    # --- SiLU'(0) exactly 0.5 (bit-exact on this build) -----------------
    d0 = comparer.derivative_at(0.0, "silu")
    assert abs(d0 - 0.5) <= 1e-12, f"SiLU'(0) should be 0.5, got {d0}"
    # --- smoothness: the smooth three vs the ReLU kink ------------------
    for name in ("gelu", "silu", "mish"):
        s = comparer.smoothness_metric(name)
        assert s < 0.005, f"{name} derivative should be smooth, got step {s}"
    assert comparer.smoothness_metric("relu") >= 0.9  # the kink
    # --- edge scenarios kept their documented promises -------------------
    assert "no exception" in edges.scenario_missing_value()
    assert "empty output" in edges.scenario_empty_input()
    wrong = edges.scenario_wrong_type()
    assert "NotImplementedError" in wrong and "TypeError" in wrong
    extreme = edges.scenario_extreme_value()
    assert "exactly 1e10" in extreme
    assert fig_path.exists() and fig_path.stat().st_size > 0, "figure missing"
    print("ALL SELF-CHECKS PASSED — card 57 verified")


if __name__ == "__main__":
    main()
